/*
 *	MP3 huffman table selecting and bit counting
 *
 *	Copyright (c) 1999 Takehiro TOMINAGA
 *	Copyright (c) 2001,2002,2003 gogo-developer
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.	 See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! Ported from `engine/takehiro.c`.
//!
//! Upstream has two sets of the region-division functions; the `*_cashing`
//! set is behind `BEST_HUFFMAN_DEVIDE_WITH_CASHING`, which upstream leaves
//! undefined, so the plain set is the one ported here.

use crate::api::{MU_T_AVX2, MU_T_AVX512F, MU_T_MMX, MU_T_SSE, MU_T_SSE2};
use crate::quantize_pvt::LARGE_BITS;
use crate::state::{
    GrInfo, IXMAX_VAL, IiiScalefac, IiiSideInfo, NORM_TYPE, Ro, SBMAX_L, SBPSY_L, SBPSY_S,
    SHORT_TYPE,
};
use crate::tables::{
    HT, LARGETBL, NR_OF_SFB_BLOCK, PRETAB, SLEN1_TAB, SLEN2_TAB, T32_L, T33_L, TABLE23, TABLE56,
};

/// The functions of takehiro.c that upstream calls through the pointers of
/// `vfta.h`.
#[derive(Clone, Copy)]
pub struct Fns {
    /// `choose_table`; the slice is upstream's `ix..end`.
    pub choose_table: fn(&[i32], &mut i32) -> i32,
    /// `quantize_xrpow_ISO`; upstream passes a pointer to `istep`.
    pub quantize_xrpow_iso: fn(&Ro, &[f32; 576], &mut [i32; 576], f32),
}

impl Fns {
    /// What `setup_choose_table()` and `setup_quantize_xrpow_ISO()` choose
    /// when the CPU has no extension. For `quantize_xrpow_ISO` upstream has
    /// only an x87 routine in that case; see [`quantize_xrpow_iso_c`].
    pub fn scalar() -> Self {
        Self {
            choose_table: choose_table_c,
            quantize_xrpow_iso: quantize_xrpow_iso_c,
        }
    }
}

/// The unit bits of the extensions that `choose_table_avx512` and
/// `quantize_xrpow_iso_avx512` are compiled for: AVX-512F alone.
const AVX512_BITS: u32 = MU_T_AVX512F;

/// Ported from `setup_choose_table()` in takehiro.c. The versions for
/// AVX-512 and AVX2 come first; upstream has none.
pub fn setup_choose_table(ro: &mut Ro, unit: u32) {
    ro.fns.huff.choose_table = if unit & AVX512_BITS == AVX512_BITS {
        avx::choose_table_avx512
    } else if unit & MU_T_AVX2 != 0 {
        avx::choose_table_avx2
    } else if unit & MU_T_MMX != 0 {
        simd::choose_table_mmx
    } else {
        choose_table_c
    };
}

/// Ported from `setup_quantize_xrpow_ISO()` in takehiro.c. The versions for
/// AVX-512 and AVX2 come first; upstream has none.
///
/// Upstream's two branches for a CPU with 3DNow! (`quantize_xrpow_ISO_3DN`)
/// are left out: `have_unit()` never reports 3DNow!.
pub fn setup_quantize_xrpow_iso(ro: &mut Ro, unit: u32) {
    ro.fns.huff.quantize_xrpow_iso = if unit & AVX512_BITS == AVX512_BITS {
        avx::quantize_xrpow_iso_avx512
    } else if unit & MU_T_AVX2 != 0 {
        avx::quantize_xrpow_iso_avx2
    } else if unit & MU_T_SSE2 != 0 {
        simd::quantize_xrpow_iso_sse2
    } else if unit & MU_T_SSE != 0 {
        simd::quantize_xrpow_iso_sse
    } else if unit & MU_T_MMX != 0 {
        // Upstream installs its x87 routine for every unit without SSE,
        // also for one with no extension at all. rgogo's version without
        // extensions is the scalar version, whose reference is upstream's
        // C-only build, and that build runs the C body. So the x87 routine
        // stands only where a ported path remains: MMX without SSE.
        quantize_xrpow_iso_fpu
    } else {
        quantize_xrpow_iso_c
    };
}

/*
 * The function quantize_xrpow_iso_fpu below and the routines of the module
 * simd after it are ported from engine/i386/quantizea.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 1999-2003 gogo-developer
 *
 *   with these signatures on the routines ported here:
 *
 *   quantize_xrpow_ISO_SSE:
 *       shigeo
 *   quantize_xrpow_ISO_FPU:
 *       by shigeo
 *
 * and from engine/i386/choose_table.nas:
 *
 * new count bit routine
 *
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 1999-2003 shigeo
 *       Copyright (c) 2001,2002,2003 gogo-developer
 *
 *       modified by Keiichi SAKAI
 */

/// `quantize_xrpow_ISO` as upstream's x87 routine computes it: the product
/// and the sum in double precision, with the offset 0.4054 as a float, and
/// every value converted (no shortcut for the values that come out as 0).
///
/// The routine sets the x87 control word to 53-bit precision and rounding
/// toward zero. The product of two floats is exact in a double, and so is
/// the sum for every value the quantizer can produce, so the rounding mode
/// only shows in the conversion, which truncates as `as i32` does.
///
/// Ported from `quantize_xrpow_ISO_FPU` in quantizea.nas.
pub fn quantize_xrpow_iso_fpu(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
    let ixend = ro.ixend as usize;
    let istep = istep as f64;
    for (ix, &xr) in ix[..ixend].iter_mut().zip(&xr[..ixend]) {
        *ix = (xr as f64 * istep + 0.4054f32 as f64) as i32;
    }
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// functions never choose these; the names stand for the scalar versions to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod simd {
    pub use super::choose_table_c as choose_table_mmx;
    pub use super::quantize_xrpow_iso_c as quantize_xrpow_iso_sse;
    pub use super::quantize_xrpow_iso_c as quantize_xrpow_iso_sse2;
}

/// The versions of `choose_table` and `quantize_xrpow_ISO` that upstream has
/// in assembly for x86 extensions.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{HT, LARGETBL, Ro, TABLE23, TABLE56, count_bit_noesc};

    // Rust has no MMX intrinsics, so what upstream does in MMX registers is
    // done with SSE2 integer instructions here, also for a unit without SSE2
    // (the unit only says which of upstream's routines to reproduce). That
    // needs SSE2 on every CPU the build runs on.
    const _: () = assert!(
        cfg!(target_feature = "sse2"),
        "rgogo needs a target with SSE2 in its baseline"
    );

    #[target_feature(enable = "sse2")]
    fn load_i32(ix: &[i32]) -> __m128i {
        let ix: &[i32; 4] = ix.first_chunk().expect("four values");
        // SAFETY: `ix` points at four ints, and the load needs no alignment.
        unsafe { _mm_loadu_si128(ix.as_ptr().cast()) }
    }

    #[target_feature(enable = "sse2")]
    fn to_array(v: __m128i) -> [i32; 4] {
        let mut out = [0i32; 4];
        // SAFETY: `out` has room for four ints, and the store needs no
        // alignment.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) };
        out
    }

    /// The largest value of `ix` the way the assembly finds it, with
    /// unsigned 16-bit arithmetic (`psubusw`, `paddw`): the largest low word
    /// below the largest high word. That is the maximum for every value the
    /// quantizer can produce.
    #[target_feature(enable = "sse2")]
    fn ix_max(ix: &[i32]) -> u32 {
        let mut max = _mm_setzero_si128();
        let mut quads = ix.chunks_exact(4);
        for quad in &mut quads {
            let v = load_i32(quad);
            max = _mm_add_epi16(max, _mm_subs_epu16(v, max));
        }
        if let [x, y] = *quads.remainder() {
            let v = _mm_set_epi32(0, 0, y, x);
            max = _mm_add_epi16(max, _mm_subs_epu16(v, max));
        }
        let high = _mm_unpackhi_epi64(max, max);
        max = _mm_add_epi16(max, _mm_subs_epu16(high, max));
        let high = _mm_shuffle_epi32(max, 1);
        max = _mm_add_epi16(max, _mm_subs_epu16(high, max));
        _mm_cvtsi128_si32(max) as u32
    }

    /// Up to eight values from `ix[at..]` as 16-bit words (`packssdw`), with
    /// zeros for the ones past the end.
    #[target_feature(enable = "sse2")]
    fn words_at(ix: &[i32], at: usize) -> __m128i {
        let rest = &ix[at..];
        let mut padded = [0i32; 8];
        let group = match rest.first_chunk::<8>() {
            Some(group) => group,
            None => {
                padded[..rest.len()].copy_from_slice(rest);
                &padded
            }
        };
        _mm_packs_epi32(load_i32(&group[..4]), load_i32(&group[4..]))
    }

    /// How many of the four pairs of `words_at(ix, at)` belong to `ix`.
    fn pairs_at(ix: &[i32], at: usize) -> usize {
        ((ix.len() - at) / 2).min(4)
    }

    /// The multiplier of `pmaddwd` that turns the words of a pair `(x, y)`
    /// into the table index `x * xlen + y`.
    #[target_feature(enable = "sse2")]
    fn mul_add(xlen: i32) -> __m128i {
        _mm_set1_epi32(0x0001_0000 | xlen)
    }

    /// Tables 2 and 3, or 5 and 6: the cases `.L_case_2` and `.L_case_3` of
    /// `choose_table_MMX`.
    #[target_feature(enable = "sse2")]
    fn count_bit_noesc_from2(ix: &[i32], t1: i32, s: &mut i32) -> i32 {
        let mul_add = mul_add(HT[t1 as usize].xlen);
        let hlen: &[u32] = if t1 == 2 { &TABLE23 } else { &TABLE56 };
        let mut sum: u32 = 0;

        for at in (0..ix.len()).step_by(8) {
            let index = to_array(_mm_madd_epi16(words_at(ix, at), mul_add));
            for &i in &index[..pairs_at(ix, at)] {
                sum = sum.wrapping_add(hlen[i as usize]);
            }
        }

        let sum2 = sum & 0xffff;
        let mut sum1 = sum >> 16;
        let mut t = t1;
        if sum1 > sum2 {
            sum1 = sum2;
            t += 1;
        }
        *s = s.wrapping_add(sum1 as i32);
        t
    }

    /// Three tables from `t1` on: the cases `.L_case_45`, `.L_case_67` and
    /// `.L_case_8_15` of `choose_table_MMX`. The assembly reads the three
    /// lengths of a pair from one entry of a private, repacked table; the
    /// lengths are those of `ht`.
    #[target_feature(enable = "sse2")]
    fn count_bit_noesc_from3(ix: &[i32], t1: i32, s: &mut i32) -> i32 {
        let mul_add = mul_add(HT[t1 as usize].xlen);
        let hlen1 = HT[t1 as usize].hlen;
        let hlen2 = HT[t1 as usize + 1].hlen;
        let hlen3 = HT[t1 as usize + 2].hlen;
        let mut sum1: i32 = 0;
        let mut sum2: i32 = 0;
        let mut sum3: i32 = 0;

        for at in (0..ix.len()).step_by(8) {
            let index = to_array(_mm_madd_epi16(words_at(ix, at), mul_add));
            for &i in &index[..pairs_at(ix, at)] {
                let i = i as usize;
                sum1 += hlen1[i] as i32;
                sum2 += hlen2[i] as i32;
                sum3 += hlen3[i] as i32;
            }
        }

        let mut t = t1;
        if sum1 > sum2 {
            sum1 = sum2;
            t += 1;
        }
        if sum1 > sum3 {
            sum1 = sum3;
            t = t1 + 2;
        }
        *s += sum1;
        t
    }

    /// `choose_table_H` of choose_table.nas: the two tables with linbits to
    /// compare, in the low and the high byte, by the position of the highest
    /// set bit of the largest value minus 15.
    static CHOOSE_TABLE_H: [u16; 13] = [
        0x1810, 0x1811, 0x1812, 0x1813, 0x1914, 0x1a14, 0x1b15, 0x1c15, 0x1d16, 0x1e16, 0x1e17,
        0x1f17, 0x1f17,
    ];

    /// The tables with linbits: the part `.with_ESC` of `choose_table_MMX`.
    /// `max` is 16 ..= `IXMAX_VAL`.
    #[target_feature(enable = "sse2")]
    fn count_bit_esc(ix: &[i32], max: u32, s: &mut i32) -> i32 {
        let tables = CHOOSE_TABLE_H[(max - 15).ilog2() as usize];
        let t1 = (tables & 0xff) as i32;
        let t2 = (tables >> 8) as i32;
        // For these tables xlen holds the number of linbits.
        let linbits = (HT[t1 as usize].xlen * 65536 + HT[t2 as usize].xlen) as u32;

        let fourteen = _mm_set1_epi16(14);
        // Saturating at 0xffff leaves min(x, 15) - 16 in each word.
        let clamp = _mm_set1_epi16(0xfff0_u16 as i16);
        let mul_add = mul_add(16);
        let mut over = _mm_setzero_si128();
        let mut sum: u32 = 0;

        for at in (0..ix.len()).step_by(8) {
            let words = words_at(ix, at);
            // one counter per word of the values above 14
            over = _mm_sub_epi16(over, _mm_cmpgt_epi16(words, fourteen));
            let index = to_array(_mm_madd_epi16(_mm_adds_epu16(words, clamp), mul_add));
            for &i in &index[..pairs_at(ix, at)] {
                sum = sum.wrapping_add(LARGETBL[(i + 16 * 16 + 16) as usize]);
            }
        }
        let over: i32 = to_array(_mm_madd_epi16(over, _mm_set1_epi16(1)))
            .iter()
            .sum();
        sum = sum.wrapping_add((over as u32).wrapping_mul(linbits));

        // The upper half of the sum counts the bits with table t1, the lower
        // half with table t2.
        let sum2 = sum & 0xffff;
        let mut sum1 = sum >> 16;
        let mut t = t1;
        if sum1 > sum2 {
            sum1 = sum2;
            t = t2;
        }
        *s += sum1 as i32;
        t
    }

    #[target_feature(enable = "sse2")]
    fn choose_table_sse2(ix: &[i32], s: &mut i32) -> i32 {
        debug_assert!(!ix.is_empty() && ix.len().is_multiple_of(2));
        let max = ix_max(ix);
        match max {
            0 => 0,
            1 => count_bit_noesc(ix, s),
            2 => count_bit_noesc_from2(ix, 2, s),
            3 => count_bit_noesc_from2(ix, 5, s),
            4 | 5 => count_bit_noesc_from3(ix, 7, s),
            6 | 7 => count_bit_noesc_from3(ix, 10, s),
            8..=15 => count_bit_noesc_from3(ix, 13, s),
            16..=8206 => count_bit_esc(ix, max, s),
            _ => {
                // Above IXMAX_VAL the assembly stores what it found as the
                // maximum where the C version stores LARGE_BITS. The callers
                // quantize only when no value can get there.
                *s = max as i32;
                -1
            }
        }
    }

    /// `choose_table` for a unit with MMX: the same table and the same bits
    /// as [`super::choose_table_c`] for every range the encoder can pass.
    ///
    /// Ported from `choose_table_MMX` in choose_table.nas, with SSE2 integer
    /// instructions on twice as many values in place of its MMX ones. Like
    /// the assembly it finds the maximum with word arithmetic and the table
    /// indexes of the pairs with `packssdw` and `pmaddwd`; the bit lengths
    /// come from the tables of the C version instead of the assembly's
    /// repacked copies of them.
    pub fn choose_table_mmx(ix: &[i32], s: &mut i32) -> i32 {
        // SAFETY: every target this is compiled for has SSE2 (asserted
        // above); `setup_choose_table()` installs it for a unit with MMX.
        unsafe { choose_table_sse2(ix, s) }
    }

    /// Both of upstream's routines do this; they differ only in the
    /// instruction that converts.
    #[target_feature(enable = "sse2")]
    fn quantize_xrpow_iso(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
        let ixend = ro.ixend as usize;
        // The assembly works on blocks of 8 and 16 values.
        debug_assert!(ixend.is_multiple_of(8));
        let istep = _mm_set1_ps(istep);
        let offset = _mm_set1_ps(0.4054);

        for (ix, xr) in ix[..ixend]
            .chunks_exact_mut(4)
            .zip(xr[..ixend].chunks_exact(4))
        {
            // SAFETY: `xr` is a chunk of four floats, and the load needs no
            // alignment.
            let x = unsafe { _mm_loadu_ps(xr.as_ptr()) };
            let v = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(x, istep), offset));
            // SAFETY: `ix` is a chunk of four ints, and the store needs no
            // alignment.
            unsafe { _mm_storeu_si128(ix.as_mut_ptr().cast(), v) };
        }
    }

    /// `quantize_xrpow_ISO` for a unit with SSE but without SSE2:
    /// `ix = trunc(xr * istep + 0.4054)` in single precision, where the C
    /// version adds in double precision.
    ///
    /// Ported from `quantize_xrpow_ISO_SSE` in quantizea.nas. Its
    /// `cvttps2pi` into MMX registers is the `cvttps2dq` of the SSE2 routine
    /// here, which converts the same way.
    pub fn quantize_xrpow_iso_sse(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
        // SAFETY: every target this is compiled for has SSE2 (asserted
        // above); `setup_quantize_xrpow_iso()` installs it for a unit with
        // SSE.
        unsafe { quantize_xrpow_iso(ro, xr, ix, istep) }
    }

    /// `quantize_xrpow_ISO` for a unit with SSE2; the same results as
    /// [`quantize_xrpow_iso_sse`].
    ///
    /// Ported from `quantize_xrpow_ISO_SSE2` in quantizea.nas.
    pub fn quantize_xrpow_iso_sse2(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
        // SAFETY: `setup_quantize_xrpow_iso()` installs it only for a unit
        // with SSE2, which is set only when detection found SSE2.
        unsafe { quantize_xrpow_iso(ro, xr, ix, istep) }
    }
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// functions never choose these; the names stand for the scalar versions to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod avx {
    pub use super::choose_table_c as choose_table_avx2;
    pub use super::choose_table_c as choose_table_avx512;
    pub use super::quantize_xrpow_iso_c as quantize_xrpow_iso_avx2;
    pub use super::quantize_xrpow_iso_c as quantize_xrpow_iso_avx512;
}

/// The versions of `choose_table` and `quantize_xrpow_ISO` for AVX2 and
/// AVX-512. Upstream has none. They give the results of the C versions,
/// but for the quantizer for AVX2, which gives those of upstream's SSE
/// routines.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{HT, IXMAX_VAL, LARGETBL, Ro, TABLE23, TABLE56, choose_table_c};

    /// The width of a field of the tables below, and its mask.
    const FIELD_BITS: u32 = 10;
    const FIELD: u32 = (1 << FIELD_BITS) - 1;

    /// The most pairs one lane of a vector of sums takes in: the 288 pairs
    /// of a granule over 8 lanes.
    const PAIRS_PER_LANE: u32 = 36;

    /// A table to look pairs up in: entry `x * xlen + y` holds the code
    /// lengths of the pair `(x, y)` in up to three Huffman tables,
    /// [`FIELD_BITS`] bits each, so that one vector addition counts the bits
    /// of all three.
    type Lengths = [u32; 256];

    /// The lengths of the tables `first` .. `first + count` of `ht`.
    const fn lengths(first: usize, count: usize) -> Lengths {
        let mut out = [0u32; 256];
        let mut t = 0;
        while t < count {
            let hlen = HT[first + t].hlen;
            let mut i = 0;
            while i < HT[first].hlen.len() {
                out[i] |= (hlen[i] as u32) << (t as u32 * FIELD_BITS);
                i += 1;
            }
            t += 1;
        }
        out
    }

    /// The two lengths that `table` holds in the halves of its entries.
    const fn halves<const N: usize>(table: &[u32; N]) -> Lengths {
        let mut out = [0u32; 256];
        let mut i = 0;
        while i < N {
            out[i] = (table[i] >> 16) | (table[i] & 0xffff) << FIELD_BITS;
            i += 1;
        }
        out
    }

    static LENGTHS_1: Lengths = lengths(1, 1);
    static LENGTHS_2: Lengths = halves(&TABLE23);
    static LENGTHS_5: Lengths = halves(&TABLE56);
    static LENGTHS_7: Lengths = lengths(7, 3);
    static LENGTHS_10: Lengths = lengths(10, 3);
    static LENGTHS_13: Lengths = lengths(13, 3);
    static LENGTHS_ESC: Lengths = halves(&LARGETBL);

    // No field of a lane's sum may run into the next one.
    const _: () = {
        let tables = [
            &LENGTHS_1,
            &LENGTHS_2,
            &LENGTHS_5,
            &LENGTHS_7,
            &LENGTHS_10,
            &LENGTHS_13,
            &LENGTHS_ESC,
        ];
        let mut t = 0;
        while t < tables.len() {
            let mut i = 0;
            while i < 256 {
                let mut field = 0;
                while field < 3 {
                    let len = (tables[t][i] >> (field * FIELD_BITS)) & FIELD;
                    assert!(len * PAIRS_PER_LANE <= FIELD);
                    field += 1;
                }
                i += 1;
            }
            t += 1;
        }
    };

    /// What to count for a range whose largest value is known.
    struct Plan {
        lengths: &'static Lengths,
        /// The row length of `lengths`.
        xlen: i32,
        /// The tables whose lengths the fields hold, and how many there are.
        tables: [i32; 3],
        count: usize,
        /// Tables with linbits: values above 14 count as 15 and are
        /// counted, to add the linbits.
        esc: bool,
    }

    /// The plan for a range with the largest value `max`, as
    /// `choose_table_C()` chooses the tables to compare. `None` when the
    /// vector code does not apply: `any_bits`, the OR of all values, shows a
    /// negative value, or `max` is above `IXMAX_VAL`.
    fn plan(max: i32, any_bits: i32) -> Option<Plan> {
        let noesc = |lengths, xlen, first, count| Plan {
            lengths,
            xlen,
            tables: [first, first + 1, first + 2],
            count,
            esc: false,
        };
        if any_bits < 0 {
            return None;
        }
        Some(match max {
            1 => noesc(&LENGTHS_1, 2, 1, 1),
            2 => noesc(&LENGTHS_2, 3, 2, 2),
            3 => noesc(&LENGTHS_5, 4, 5, 2),
            4 | 5 => noesc(&LENGTHS_7, 6, 7, 3),
            6 | 7 => noesc(&LENGTHS_10, 8, 10, 3),
            8..=15 => noesc(&LENGTHS_13, 16, 13, 3),
            _ if max > IXMAX_VAL as i32 || max < 1 => return None,
            _ => {
                // The first table of each group with enough linbits; the
                // last of each group holds IXMAX_VAL - 15.
                let max = max - 15;
                let mut choice2 = 24;
                while choice2 < 31 && HT[choice2 as usize].linmax < max {
                    choice2 += 1;
                }
                let mut choice = choice2 - 8;
                while choice < 23 && HT[choice as usize].linmax < max {
                    choice += 1;
                }
                Plan {
                    lengths: &LENGTHS_ESC,
                    xlen: 16,
                    tables: [choice, choice2, 0],
                    count: 2,
                    esc: true,
                }
            }
        })
    }

    /// Chooses among the tables of `plan` by their bit counts `sums`, the
    /// first of the cheapest as the C functions do. `over` is the number of
    /// values above 14.
    fn finish(plan: &Plan, mut sums: [u32; 3], over: u32, s: &mut i32) -> i32 {
        if plan.esc {
            // For these tables xlen holds the number of linbits.
            sums[0] += over * HT[plan.tables[0] as usize].xlen as u32;
            sums[1] += over * HT[plan.tables[1] as usize].xlen as u32;
        }
        let mut best = 0;
        for i in 1..plan.count {
            if sums[best] > sums[i] {
                best = i;
            }
        }
        *s = s.wrapping_add(sums[best] as i32);
        plan.tables[best]
    }

    /// The pairs that do not fill a vector, counted one by one.
    fn add_tail(plan: &Plan, tail: &[i32], sums: &mut [u32; 3], over: &mut u32) {
        for pair in tail.chunks_exact(2) {
            let (mut x, mut y) = (pair[0], pair[1]);
            if plan.esc {
                *over += (x > 14) as u32 + (y > 14) as u32;
                x = x.min(15);
                y = y.min(15);
            }
            let lengths = plan.lengths[(x * plan.xlen + y) as usize];
            for (field, sum) in sums.iter_mut().enumerate() {
                *sum += (lengths >> (field as u32 * FIELD_BITS)) & FIELD;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn load8(ix: &[i32]) -> __m256i {
        let ix: &[i32; 8] = ix.first_chunk().expect("eight values");
        // SAFETY: `ix` points at eight ints, and the load needs no alignment.
        unsafe { _mm256_loadu_si256(ix.as_ptr().cast()) }
    }

    /// The sum of the eight lanes.
    #[target_feature(enable = "avx2")]
    fn hsum(v: __m256i) -> u32 {
        let v = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
        let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01));
        _mm_cvtsi128_si32(v) as u32
    }

    /// The largest value of `ix`, or 0 if none is positive, and the OR of
    /// all values.
    #[target_feature(enable = "avx2")]
    fn max_and_bits_avx2(ix: &[i32]) -> (i32, i32) {
        let mut max = _mm256_setzero_si256();
        let mut bits = _mm256_setzero_si256();
        let mut chunks = ix.chunks_exact(8);
        for chunk in &mut chunks {
            let v = load8(chunk);
            max = _mm256_max_epi32(max, v);
            bits = _mm256_or_si256(bits, v);
        }
        let mut lanes = [0i32; 16];
        // SAFETY: `lanes` has room for the two vectors, and the stores need
        // no alignment.
        unsafe {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), max);
            _mm256_storeu_si256(lanes[8..].as_mut_ptr().cast(), bits);
        }
        let mut max = lanes[..8].iter().fold(0, |m, &v| m.max(v));
        let mut bits = lanes[8..].iter().fold(0, |b, &v| b | v);
        for &v in chunks.remainder() {
            max = max.max(v);
            bits |= v;
        }
        (max, bits)
    }

    /// The bit counts of `ix` with the tables of `plan`, and the number of
    /// values above 14. Every value must be 0 ..= 15, or not negative for a
    /// plan with `esc`.
    #[target_feature(enable = "avx2")]
    fn sums_avx2(ix: &[i32], plan: &Plan) -> ([u32; 3], u32) {
        // the words (xlen, 1): pmaddwd turns the words (x, y) into the index
        let to_index = _mm256_set1_epi32(0x0001_0000 | plan.xlen);
        let fourteen = _mm256_set1_epi32(14);
        let fifteen = _mm256_set1_epi32(15);
        let mut sum = _mm256_setzero_si256();
        let mut over = _mm256_setzero_si256();

        let mut chunks = ix.chunks_exact(16);
        for chunk in &mut chunks {
            let mut a = load8(chunk);
            let mut b = load8(&chunk[8..]);
            if plan.esc {
                // a comparison gives -1 for each value above 14
                over = _mm256_sub_epi32(over, _mm256_cmpgt_epi32(a, fourteen));
                over = _mm256_sub_epi32(over, _mm256_cmpgt_epi32(b, fourteen));
                a = _mm256_min_epi32(a, fifteen);
                b = _mm256_min_epi32(b, fifteen);
            }
            // The pairs come out in another order, which a sum does not
            // mind.
            let index = _mm256_madd_epi16(_mm256_packs_epi32(a, b), to_index);
            // SAFETY: with every value in 0 ..= 15 an index is at most 255,
            // inside the table.
            let lengths =
                unsafe { _mm256_i32gather_epi32::<4>(plan.lengths.as_ptr().cast(), index) };
            sum = _mm256_add_epi32(sum, lengths);
        }

        let field = _mm256_set1_epi32(FIELD as i32);
        let mut sums = [
            hsum(_mm256_and_si256(sum, field)),
            hsum(_mm256_and_si256(
                _mm256_srli_epi32(sum, FIELD_BITS as i32),
                field,
            )),
            hsum(_mm256_srli_epi32(sum, 2 * FIELD_BITS as i32)),
        ];
        let mut over = hsum(over);
        add_tail(plan, chunks.remainder(), &mut sums, &mut over);
        (sums, over)
    }

    #[target_feature(enable = "avx2")]
    fn choose_table_avx2_impl(ix: &[i32], s: &mut i32) -> i32 {
        debug_assert!(!ix.is_empty() && ix.len().is_multiple_of(2));
        let (max, bits) = max_and_bits_avx2(ix);
        if max == 0 && bits == 0 {
            return 0;
        }
        let Some(plan) = plan(max, bits) else {
            return choose_table_c(ix, s);
        };
        let (sums, over) = sums_avx2(ix, &plan);
        finish(&plan, sums, over, s)
    }

    /// `choose_table` for a unit with AVX2: the table and the bits of
    /// [`super::choose_table_c`]. The code lengths of 8 pairs at a time are
    /// gathered from tables that hold the lengths of all candidate tables
    /// in one entry.
    pub fn choose_table_avx2(ix: &[i32], s: &mut i32) -> i32 {
        // SAFETY: `setup_choose_table()` installs it only for a unit with
        // AVX2, which is set only when detection found AVX2.
        unsafe { choose_table_avx2_impl(ix, s) }
    }

    /// The first `n` of 16 lanes; `n` is 1 ..= 16.
    fn first_lanes(n: usize) -> __mmask16 {
        (0xffff_u32 >> (16 - n)) as __mmask16
    }

    /// Up to 16 values from the start of `ix`, with zeros after its end.
    #[target_feature(enable = "avx512f")]
    fn load16_or_less(ix: &[i32]) -> __m512i {
        if ix.is_empty() {
            return _mm512_setzero_si512();
        }
        // SAFETY: the mask keeps the load inside `ix`.
        unsafe { _mm512_maskz_loadu_epi32(first_lanes(ix.len().min(16)), ix.as_ptr()) }
    }

    #[target_feature(enable = "avx512f")]
    fn max_and_bits_avx512(ix: &[i32]) -> (i32, i32) {
        let mut max = _mm512_setzero_si512();
        let mut bits = _mm512_setzero_si512();
        for chunk in ix.chunks(16) {
            let v = load16_or_less(chunk);
            max = _mm512_max_epi32(max, v);
            bits = _mm512_or_si512(bits, v);
        }
        (_mm512_reduce_max_epi32(max), _mm512_reduce_or_epi32(bits))
    }

    /// The 16 entries of a table from `16 * row` on.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn table_row(lengths: &Lengths, row: usize) -> __m512i {
        let entries: &[u32; 16] = lengths[16 * row..]
            .first_chunk()
            .expect("a row of the table");
        // SAFETY: `entries` points at 16 32-bit values, and the load needs
        // no alignment.
        unsafe { _mm512_loadu_si512(entries.as_ptr().cast()) }
    }

    /// The entries `index` (0 ..= 63 in each lane) of the 64 that the four
    /// rows hold.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn lookup64(rows: &[__m512i], index: __m512i) -> __m512i {
        // A permutation takes the entry from two rows by the low five bits
        // of the index.
        let low = _mm512_permutex2var_epi32(rows[0], index, rows[1]);
        let high = _mm512_permutex2var_epi32(rows[2], index, rows[3]);
        let in_high = _mm512_test_epi32_mask(index, _mm512_set1_epi32(32));
        _mm512_mask_blend_epi32(in_high, low, high)
    }

    /// The entries `index` (0 ..= 255 in each lane) of a whole table.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn lookup256(rows: &[__m512i; 16], index: __m512i) -> __m512i {
        let bit6 = _mm512_test_epi32_mask(index, _mm512_set1_epi32(64));
        let bit7 = _mm512_test_epi32_mask(index, _mm512_set1_epi32(128));
        let low = _mm512_mask_blend_epi32(
            bit6,
            lookup64(&rows[0..4], index),
            lookup64(&rows[4..8], index),
        );
        let high = _mm512_mask_blend_epi32(
            bit6,
            lookup64(&rows[8..12], index),
            lookup64(&rows[12..16], index),
        );
        _mm512_mask_blend_epi32(bit7, low, high)
    }

    /// As [`sums_avx2`], 16 pairs at a time, the last ones under a mask.
    /// `lookup` gives the entries of the plan's table for 16 indexes.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn sums_avx512_by(
        ix: &[i32],
        plan: &Plan,
        lookup: impl Fn(__m512i) -> __m512i,
    ) -> ([u32; 3], u32) {
        let xlen = _mm512_set1_epi32(plan.xlen);
        let fourteen = _mm512_set1_epi32(14);
        let fifteen = _mm512_set1_epi32(15);
        // the first and the second value of each pair of two vectors
        #[rustfmt::skip]
        let firsts = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        );
        #[rustfmt::skip]
        let seconds = _mm512_setr_epi32(
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
        );
        let mut sum = _mm512_setzero_si512();
        let mut over = 0;

        let mut add = |a: __m512i, b: __m512i, pairs: __mmask16| {
            let mut x = _mm512_permutex2var_epi32(a, firsts, b);
            let mut y = _mm512_permutex2var_epi32(a, seconds, b);
            if plan.esc {
                over += _mm512_cmpgt_epi32_mask(x, fourteen).count_ones()
                    + _mm512_cmpgt_epi32_mask(y, fourteen).count_ones();
                x = _mm512_min_epi32(x, fifteen);
                y = _mm512_min_epi32(y, fifteen);
            }
            let index = _mm512_add_epi32(_mm512_mullo_epi32(x, xlen), y);
            // Lanes past the end of `ix` hold the pair (0, 0), whose entry
            // must not count.
            sum = _mm512_mask_add_epi32(sum, pairs, sum, lookup(index));
        };
        let mut chunks = ix.chunks_exact(32);
        for chunk in &mut chunks {
            // SAFETY: `chunk` holds 32 ints, and the loads need no
            // alignment.
            let (a, b) = unsafe {
                (
                    _mm512_loadu_si512(chunk.as_ptr().cast()),
                    _mm512_loadu_si512(chunk[16..].as_ptr().cast()),
                )
            };
            add(a, b, 0xffff);
        }
        let tail = chunks.remainder();
        if tail.len() >= 2 {
            let a = load16_or_less(tail);
            let b = load16_or_less(tail.get(16..).unwrap_or(&[]));
            add(a, b, first_lanes(tail.len() / 2));
        }

        let field = _mm512_set1_epi32(FIELD as i32);
        let sums = [
            _mm512_reduce_add_epi32(_mm512_and_si512(sum, field)) as u32,
            _mm512_reduce_add_epi32(_mm512_and_si512(_mm512_srli_epi32(sum, FIELD_BITS), field))
                as u32,
            _mm512_reduce_add_epi32(_mm512_srli_epi32(sum, 2 * FIELD_BITS)) as u32,
        ];
        (sums, over)
    }

    /// The bit counts of `ix` with the tables of `plan`, and the number of
    /// values above 14, as [`sums_avx2`] gives them.
    ///
    /// The table is held in registers and read with permutations instead
    /// of a gather, which is slow where a CPU splits 512-bit operations.
    #[target_feature(enable = "avx512f")]
    fn sums_avx512(ix: &[i32], plan: &Plan) -> ([u32; 3], u32) {
        let lengths = plan.lengths;
        match plan.xlen {
            // up to 16 entries
            2..=4 => {
                let row = table_row(lengths, 0);
                sums_avx512_by(ix, plan, |index| _mm512_permutexvar_epi32(index, row))
            }
            // 36 or 64 entries
            6 | 8 => {
                let rows = [0, 1, 2, 3].map(|row| table_row(lengths, row));
                sums_avx512_by(ix, plan, |index| lookup64(&rows, index))
            }
            _ => {
                let mut rows = [_mm512_setzero_si512(); 16];
                for (i, row) in rows.iter_mut().enumerate() {
                    *row = table_row(lengths, i);
                }
                sums_avx512_by(ix, plan, |index| lookup256(&rows, index))
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    fn choose_table_avx512_impl(ix: &[i32], s: &mut i32) -> i32 {
        debug_assert!(!ix.is_empty() && ix.len().is_multiple_of(2));
        let (max, bits) = max_and_bits_avx512(ix);
        if max == 0 && bits == 0 {
            return 0;
        }
        let Some(plan) = plan(max, bits) else {
            return choose_table_c(ix, s);
        };
        let (sums, over) = sums_avx512(ix, &plan);
        finish(&plan, sums, over, s)
    }

    /// `choose_table` for a unit with AVX-512F: the table and the bits of
    /// [`super::choose_table_c`], counted like [`choose_table_avx2`] with
    /// 16 pairs at a time.
    pub fn choose_table_avx512(ix: &[i32], s: &mut i32) -> i32 {
        // SAFETY: `setup_choose_table()` installs it only for a unit with
        // AVX-512F, which is set only when detection found it.
        unsafe { choose_table_avx512_impl(ix, s) }
    }

    /// The offset of upstream's SSE routines: 0.4054 as a float.
    ///
    /// The C version adds 0.4054 to the float product p in double precision
    /// and truncates. Wherever the result is not 0, p is at least 0.5, so
    /// its fraction is a multiple of 2^-24, and the sum reaches the next
    /// integer when the fraction is at least [`ROUND_UP_FROM`], 1 - 0.4054
    /// rounded up to such a multiple: 1 - 0.4054 lies 0.63 of a step above
    /// one multiple and 0.37 below the next, and for p below 2^29 the
    /// rounding of the double sum moves it by less than that. 1 - `OFFSET`
    /// lies in the same step, so the exact sum p + `OFFSET` reaches the next
    /// integer for the same products. The float sum does not when it is
    /// rounded to nearest, as the SSE routines round it; rounded toward
    /// zero it truncates to the integer of the exact sum.
    const OFFSET: f32 = 0.4054;
    const ROUND_UP_FROM: f64 = 9_975_733.0 / 16_777_216.0;
    const _: () = assert!(
        ROUND_UP_FROM - 1.0 / 16_777_216.0 < 1.0 - 0.4054
            && 1.0 - 0.4054 <= ROUND_UP_FROM
            && ROUND_UP_FROM - 1.0 / 16_777_216.0 < 1.0 - OFFSET as f64
            && 1.0 - OFFSET as f64 <= ROUND_UP_FROM
    );

    #[target_feature(enable = "avx2")]
    fn quantize_avx2(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
        let ixend = ro.ixend as usize;
        // `RO.ixend` is a multiple of 8, as upstream's assembly needs it.
        debug_assert!(ixend.is_multiple_of(8));
        let istep = _mm256_set1_ps(istep);
        let offset = _mm256_set1_ps(OFFSET);

        for (ix, xr) in ix[..ixend]
            .chunks_exact_mut(8)
            .zip(xr[..ixend].chunks_exact(8))
        {
            // SAFETY: `xr` is a chunk of eight floats and `ix` one of eight
            // ints; the load and the store need no alignment.
            unsafe {
                let p = _mm256_mul_ps(istep, _mm256_loadu_ps(xr.as_ptr()));
                let v = _mm256_cvttps_epi32(_mm256_add_ps(p, offset));
                _mm256_storeu_si256(ix.as_mut_ptr().cast(), v);
            }
        }
    }

    /// `quantize_xrpow_ISO` for a unit with AVX2: the operations of
    /// upstream's SSE routines (see [`super::simd::quantize_xrpow_iso_sse`])
    /// on eight values at a time, with their integers, which are those of
    /// [`super::quantize_xrpow_iso_c`] or one off.
    ///
    /// The integers of the C version take AVX2 five more operations per
    /// vector (the fraction of the product compared with [`ROUND_UP_FROM`],
    /// and the C version's zero for values below `compareval0`), which
    /// measured slower than the SSE2 routine.
    pub fn quantize_xrpow_iso_avx2(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
        // SAFETY: `setup_quantize_xrpow_iso()` installs it only for a unit
        // with AVX2, which is set only when detection found AVX2.
        unsafe { quantize_avx2(ro, xr, ix, istep) }
    }

    /// The bits of `compareval0` of the C version: below it the result is 0.
    ///
    /// The comparison is one of the bit patterns as integers, which for the
    /// powered values, never negative, is the comparison of the floats.
    fn compareval0_bits(istep: f32) -> i32 {
        (((1.0f64 - 0.4054) / istep as f64) as f32).to_bits() as i32
    }

    /// The integers of the C version for 16 values.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn quantize16(x: __m512, istep: __m512, below: __m512i) -> __m512i {
        let p = _mm512_mul_ps(istep, x);
        let sum = _mm512_add_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(
            p,
            _mm512_set1_ps(OFFSET),
        );
        let keep = _mm512_cmpge_epi32_mask(_mm512_castps_si512(x), below);
        _mm512_maskz_cvttps_epi32(keep, sum)
    }

    #[target_feature(enable = "avx512f")]
    fn quantize_avx512(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
        let ixend = ro.ixend as usize;
        let below = _mm512_set1_epi32(compareval0_bits(istep));
        let istep = _mm512_set1_ps(istep);

        let mut chunks = ix[..ixend].chunks_exact_mut(16);
        for (ix, xr) in (&mut chunks).zip(xr.chunks_exact(16)) {
            // SAFETY: `xr` is a chunk of 16 floats and `ix` one of 16 ints;
            // the load and the store need no alignment.
            unsafe {
                let v = quantize16(_mm512_loadu_ps(xr.as_ptr()), istep, below);
                _mm512_storeu_si512(ix.as_mut_ptr().cast(), v);
            }
        }
        let tail = chunks.into_remainder();
        if !tail.is_empty() {
            let lanes = first_lanes(tail.len());
            let xr = &xr[ixend - tail.len()..ixend];
            // SAFETY: the mask keeps the load inside `xr` and the store
            // inside `tail`, which have the same length.
            unsafe {
                let v = quantize16(_mm512_maskz_loadu_ps(lanes, xr.as_ptr()), istep, below);
                _mm512_mask_storeu_epi32(tail.as_mut_ptr(), lanes, v);
            }
        }
    }

    /// `quantize_xrpow_ISO` for a unit with AVX-512F: the integers of
    /// [`super::quantize_xrpow_iso_c`] (see [`OFFSET`]), 16 values at a
    /// time, for the values the quantizer is called with: `xr` not negative
    /// and products up to `IXMAX_VAL`.
    pub fn quantize_xrpow_iso_avx512(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
        // SAFETY: `setup_quantize_xrpow_iso()` installs it only for a unit
        // with AVX-512F, which is set only when detection found it.
        unsafe { quantize_avx512(ro, xr, ix, istep) }
    }
}

/// One entry of `subdv_table` in takehiro.c.
struct Subdv {
    region0_count: i32,
    region1_count: i32,
}

const fn subdv(region0_count: i32, region1_count: i32) -> Subdv {
    Subdv {
        region0_count,
        region1_count,
    }
}

/// `subdv_table` in takehiro.c, indexed by the number of scalefactor bands.
static SUBDV_TABLE: [Subdv; 23] = [
    subdv(0, 0), // 0 bands
    subdv(0, 0), // 1 bands
    subdv(0, 0), // 2 bands
    subdv(0, 0), // 3 bands
    subdv(0, 0), // 4 bands
    subdv(0, 1), // 5 bands
    subdv(1, 1), // 6 bands
    subdv(1, 1), // 7 bands
    subdv(1, 2), // 8 bands
    subdv(2, 2), // 9 bands
    subdv(2, 3), // 10 bands
    subdv(2, 3), // 11 bands
    subdv(3, 4), // 12 bands
    subdv(3, 4), // 13 bands
    subdv(3, 4), // 14 bands
    subdv(4, 5), // 15 bands
    subdv(4, 5), // 16 bands
    subdv(4, 6), // 17 bands
    subdv(5, 6), // 18 bands
    subdv(5, 6), // 19 bands
    subdv(5, 7), // 20 bands
    subdv(6, 7), // 21 bands
    subdv(6, 7), // 22 bands
];

/// Ported from `ix_max()` in takehiro.c.
///
/// Upstream's loops over `ix..end` in this file are `do { } while (ix < end)`
/// over pairs: they would read one pair of an empty range. Every caller
/// passes a range that is not empty and has an even length, so iterating over
/// the pairs of the slice is the same.
fn ix_max(ix: &[i32]) -> i32 {
    debug_assert!(!ix.is_empty() && ix.len().is_multiple_of(2));
    let mut max1 = 0;
    let mut max2 = 0;

    for pair in ix.chunks_exact(2) {
        let x1 = pair[0];
        let x2 = pair[1];
        if max1 < x1 {
            max1 = x1;
        }
        if max2 < x2 {
            max2 = x2;
        }
    }
    if max1 < max2 {
        max1 = max2;
    }
    max1
}

/// Ported from `count_bit_ESC()` in takehiro.c.
fn count_bit_esc(ix: &[i32], t1: i32, t2: i32, s: &mut i32) -> i32 {
    // ESC-table is used
    let linbits = HT[t1 as usize].xlen * 65536 + HT[t2 as usize].xlen;
    let mut sum: i32 = 0;

    for pair in ix.chunks_exact(2) {
        let mut x = pair[0];
        let mut y = pair[1];

        if x != 0 {
            if x > 14 {
                x = 15;
                sum += linbits;
            }
            x *= 16;
        }

        if y != 0 {
            if y > 14 {
                y = 15;
                sum += linbits;
            }
            x += y;
        }

        sum += LARGETBL[x as usize] as i32;
    }

    // The upper half of the sum counts the bits with table t1, the lower half
    // with table t2.
    let sum2 = sum & 0xffff;
    sum >>= 16;

    let mut t1 = t1;
    if sum > sum2 {
        sum = sum2;
        t1 = t2;
    }

    *s += sum;
    t1
}

/// Ported from `count_bit_noESC()` in takehiro.c.
fn count_bit_noesc(ix: &[i32], s: &mut i32) -> i32 {
    // No ESC-words
    let mut sum1: i32 = 0;
    let hlen1 = HT[1].hlen;

    for pair in ix.chunks_exact(2) {
        let x = pair[0] * 2 + pair[1];
        sum1 += hlen1[x as usize] as i32;
    }

    *s += sum1;
    1
}

/// Ported from `count_bit_noESC_from2()` in takehiro.c.
fn count_bit_noesc_from2(ix: &[i32], t1: i32, s: &mut i32) -> i32 {
    // No ESC-words
    let mut sum: u32 = 0;
    let xlen = HT[t1 as usize].xlen;
    let hlen: &[u32] = if t1 == 2 { &TABLE23 } else { &TABLE56 };

    for pair in ix.chunks_exact(2) {
        let x = pair[0] * xlen + pair[1];
        sum = sum.wrapping_add(hlen[x as usize]);
    }

    let sum2 = sum & 0xffff;
    sum >>= 16;

    let mut t1 = t1;
    if sum > sum2 {
        sum = sum2;
        t1 += 1;
    }

    *s = s.wrapping_add(sum as i32);
    t1
}

/// Ported from `count_bit_noESC_from3()` in takehiro.c.
///
/// With `t1` = 13 the second candidate is entry 14 of `ht`, which is not a
/// table of the standard: its lengths are those of table 16, including its
/// one linbit, for values up to 15. The bitstream writer turns a choice of
/// 14 into table 16.
fn count_bit_noesc_from3(ix: &[i32], t1: i32, s: &mut i32) -> i32 {
    // No ESC-words
    let mut sum1: i32 = 0;
    let mut sum2: i32 = 0;
    let mut sum3: i32 = 0;
    let xlen = HT[t1 as usize].xlen;
    let hlen1 = HT[t1 as usize].hlen;
    let hlen2 = HT[t1 as usize + 1].hlen;
    let hlen3 = HT[t1 as usize + 2].hlen;

    for pair in ix.chunks_exact(2) {
        let x = (pair[0] * xlen + pair[1]) as usize;
        sum1 += hlen1[x] as i32;
        sum2 += hlen2[x] as i32;
        sum3 += hlen3[x] as i32;
    }

    let mut t = t1;
    if sum1 > sum2 {
        sum1 = sum2;
        t += 1;
    }
    if sum1 > sum3 {
        sum1 = sum3;
        t = t1 + 2;
    }
    *s += sum1;

    t
}

/// Choose the Huffman table that will encode `ix` with the fewest bits; adds
/// the bits to `s` and returns the table.
///
/// Note: This code contains knowledge about the sizes and characteristics
/// of the Huffman tables as defined in the IS (Table B.7), and will not work
/// with any arbitrary tables.
///
/// Ported from `choose_table_C()` in takehiro.c. Upstream takes the range as
/// two pointers, `ix` and `end`; it is never empty and has an even length.
pub fn choose_table_c(ix: &[i32], s: &mut i32) -> i32 {
    const HUF_TBL_NOESC: [i32; 15] = [1, 2, 5, 7, 7, 10, 10, 13, 13, 13, 13, 13, 13, 13, 13];

    let mut max = ix_max(ix);

    match max {
        0 => max,
        1 => count_bit_noesc(ix, s),
        2 | 3 => count_bit_noesc_from2(ix, HUF_TBL_NOESC[max as usize - 1], s),
        4..=15 => count_bit_noesc_from3(ix, HUF_TBL_NOESC[max as usize - 1], s),
        _ => {
            // try tables with linbits
            if max > IXMAX_VAL as i32 {
                *s = LARGE_BITS;
                return -1;
            }
            max -= 15;
            // Both searches end inside their group of tables, because the
            // last table of each group holds IXMAX_VAL - 15.
            let mut choice2: i32 = 24;
            while choice2 < 32 {
                if HT[choice2 as usize].linmax >= max {
                    break;
                }
                choice2 += 1;
            }

            let mut choice = choice2 - 8;
            while choice < 24 {
                if HT[choice as usize].linmax >= max {
                    break;
                }
                choice += 1;
            }
            count_bit_esc(ix, choice, choice2, s)
        }
    }
}

/// Count the number of bits necessary to code the subregion; sets the
/// count1 and big_values members, the region counts and the table choices
/// of `gi`.
///
/// Ported from `count_bits_long()` in takehiro.c.
pub fn count_bits_long(ro: &Ro, ix: &[i32; 576], gi: &mut GrInfo) -> i32 {
    let at = |k: i32| ix[k as usize];
    let choose_table = ro.fns.huff.choose_table;

    let mut i = ro.ixend;
    // Determine count1 region
    while i > 1 {
        if (at(i - 1) | at(i - 2)) != 0 {
            break;
        }
        i -= 2;
    }
    gi.count1 = i;

    // Determines the number of bits to encode the quadruples.
    let mut a1: i32 = 0;
    let mut a2: i32 = 0;
    while i > 3 {
        // hack to check if all values <= 1
        if (at(i - 1) | at(i - 2) | at(i - 3) | at(i - 4)) as u32 > 1 {
            break;
        }

        let p = (((at(i - 4) * 2 + at(i - 3)) * 2 + at(i - 2)) * 2 + at(i - 1)) as usize;
        a1 += T32_L[p] as i32;
        a2 += T33_L[p] as i32;
        i -= 4;
    }

    let mut bits = a1;
    gi.count1table_select = 0;
    if a1 > a2 {
        bits = a2;
        gi.count1table_select = 1;
    }

    gi.count1bits = bits;
    gi.big_values = i;
    if i == 0 {
        return bits;
    }

    if gi.block_type == SHORT_TYPE {
        a1 = 3 * ro.scalefac_band.s[3];
        if a1 > gi.big_values {
            a1 = gi.big_values;
        }
        a2 = gi.big_values;
    } else if gi.block_type == NORM_TYPE {
        debug_assert!(i <= 576); // bv_scf has 576 entries (0..575)
        a1 = ro.bv_scf[i as usize - 2] as i32;
        gi.region0_count = a1;
        a2 = ro.bv_scf[i as usize - 1] as i32;
        gi.region1_count = a2;

        debug_assert!(a1 + a2 + 2 < SBPSY_L as i32);
        a2 = ro.scalefac_band.l[(a1 + a2 + 2) as usize];
        a1 = ro.scalefac_band.l[(a1 + 1) as usize];
        if a2 < i {
            gi.table_select[2] = choose_table(&ix[a2 as usize..i as usize], &mut bits);
        }
    } else {
        gi.region0_count = 7;
        gi.region1_count = SBMAX_L as i32 - 1 - 7 - 1;
        a1 = ro.scalefac_band.l[7 + 1];
        a2 = i;
        if a1 > a2 {
            a1 = a2;
        }
    }

    // have to allow for the case when bigvalues < region0 < region1
    // (and region0, region1 are ignored)
    a1 = if a1 < i { a1 } else { i };
    a2 = if a2 < i { a2 } else { i };

    debug_assert!(a1 >= 0);
    debug_assert!(a2 >= 0);

    // Count the number of bits necessary to code the bigvalues region.
    if 0 < a1 {
        gi.table_select[0] = choose_table(&ix[..a1 as usize], &mut bits);
    }
    if a1 < a2 {
        gi.table_select[1] = choose_table(&ix[a1 as usize..a2 as usize], &mut bits);
    }
    bits
}

/// Quantize on xr^(3/4) instead of xr: `xr` holds the powered values and
/// `istep` the inverse step size. Writes `ix[..ro.ixend]`.
///
/// Ported from `quantize_xrpow_ISO_C()` in takehiro.c. Upstream compiles that
/// function only for CPUs other than x86; on x86 without SIMD it calls the
/// x87 assembly routine `quantize_xrpow_ISO_FPU` instead. The C-only
/// reference build, which this version matches, uses the body of
/// `quantize_xrpow_ISO_C` in its place.
pub fn quantize_xrpow_iso_c(ro: &Ro, xr: &[f32; 576], ix: &mut [i32; 576], istep: f32) {
    let compareval0: f32 = ((1.0f64 - 0.4054) / istep as f64) as f32;
    let ixend = ro.ixend as usize;

    for (ix, &xr) in ix[..ixend].iter_mut().zip(&xr[..ixend]) {
        if compareval0 > xr {
            *ix = 0;
        } else {
            // The callers quantize only when the largest xr times istep is
            // at most IXMAX_VAL, so the conversion never leaves the range of
            // an int, where C and Rust would differ.
            *ix = ((istep * xr) as f64 + 0.4054) as i32;
        }
    }
}

/// The table for each sum of region0 and region1 bands that
/// [`recalc_divide_init`] fills in for [`recalc_divide_sub`].
struct DivideCache {
    r01_bits: [i32; 7 + 15 + 1],
    r01_div: [i32; 7 + 15 + 1],
    r0_tbl: [i32; 7 + 15 + 1],
    r1_tbl: [i32; 7 + 15 + 1],
}

/// Ported from `recalc_divide_init()` in takehiro.c.
fn recalc_divide_init(ro: &Ro, cod_info: &GrInfo, ix: &[i32; 576], cache: &mut DivideCache) {
    let choose_table = ro.fns.huff.choose_table;
    let bigv = cod_info.big_values;

    cache.r01_bits.fill(LARGE_BITS);

    for r0 in 0..16 {
        let a1 = ro.scalefac_band.l[r0 + 1];
        if a1 >= bigv {
            break;
        }
        let mut r0bits = cod_info.part2_length;
        let r0t = choose_table(&ix[..a1 as usize], &mut r0bits);

        for r1 in 0..8 {
            // r0 + r1 + 2 could pass the end of the table by its bounds, but
            // the last band edge is 576 and stops the loop before that.
            let a2 = ro.scalefac_band.l[r0 + r1 + 2];
            if a2 >= bigv {
                break;
            }

            let mut bits = r0bits;
            let r1t = choose_table(&ix[a1 as usize..a2 as usize], &mut bits);
            if cache.r01_bits[r0 + r1] > bits {
                cache.r01_bits[r0 + r1] = bits;
                cache.r01_div[r0 + r1] = r0 as i32;
                cache.r0_tbl[r0 + r1] = r0t;
                cache.r1_tbl[r0 + r1] = r1t;
            }
        }
    }
}

/// Ported from `recalc_divide_sub()` in takehiro.c.
fn recalc_divide_sub(
    ro: &Ro,
    cod_info2: &GrInfo,
    gi: &mut GrInfo,
    ix: &[i32; 576],
    cache: &DivideCache,
) {
    let choose_table = ro.fns.huff.choose_table;
    let bigv = cod_info2.big_values;

    for r2 in 2..SBMAX_L + 1 {
        let a2 = ro.scalefac_band.l[r2];
        if a2 >= bigv {
            break;
        }

        // Entries of the cache that recalc_divide_init() did not fill hold
        // LARGE_BITS and end the loop here, so the other tables are only
        // read where they were written.
        let mut bits = cache.r01_bits[r2 - 2] + cod_info2.count1bits;
        if gi.part2_3_length <= bits {
            break;
        }

        let r2t = choose_table(&ix[a2 as usize..bigv as usize], &mut bits);
        if gi.part2_3_length <= bits {
            continue;
        }

        *gi = *cod_info2;
        gi.part2_3_length = bits;
        gi.region0_count = cache.r01_div[r2 - 2];
        gi.region1_count = r2 as i32 - 2 - cache.r01_div[r2 - 2];
        gi.table_select[0] = cache.r0_tbl[r2 - 2];
        gi.table_select[1] = cache.r1_tbl[r2 - 2];
        gi.table_select[2] = r2t;
    }
}

/// Re-divide the big_values region and move the border between big_values
/// and count1, keeping whatever needs the fewest bits. `ix` is only read;
/// upstream's parameter is not const either.
///
/// Ported from `best_huffman_divide()` in takehiro.c (the definition without
/// `BEST_HUFFMAN_DEVIDE_WITH_CASHING`).
pub fn best_huffman_divide(ro: &Ro, gi: &mut GrInfo, ix: &mut [i32; 576]) {
    let ix: &[i32; 576] = ix;
    let choose_table = ro.fns.huff.choose_table;

    // SHORT BLOCK stuff fails for MPEG2
    if gi.block_type == SHORT_TYPE && ro.mode_gr == 1 {
        return;
    }

    let mut cache = DivideCache {
        r01_bits: [0; 7 + 15 + 1],
        r01_div: [0; 7 + 15 + 1],
        r0_tbl: [0; 7 + 15 + 1],
        r1_tbl: [0; 7 + 15 + 1],
    };

    let mut cod_info2 = *gi;
    if gi.block_type == NORM_TYPE {
        recalc_divide_init(ro, &cod_info2, ix, &mut cache);
        recalc_divide_sub(ro, &cod_info2, gi, ix, &cache);
    }

    let mut i = cod_info2.big_values;
    if i == 0 || (ix[i as usize - 2] | ix[i as usize - 1]) as u32 > 1 {
        return;
    }

    i = gi.count1 + 2;
    if i > 576 {
        return;
    }

    // Determines the number of bits to encode the quadruples.
    cod_info2 = *gi;
    cod_info2.count1 = i;
    let mut a1: i32 = 0;
    let mut a2: i32 = 0;

    debug_assert!(i <= 576);

    // The quadruples from the new count1 down to the pair below big_values.
    // The pair at count1 can lie at or above ro.ixend, where ix is zero.
    while i > cod_info2.big_values {
        let k = i as usize;
        let p = (((ix[k - 4] * 2 + ix[k - 3]) * 2 + ix[k - 2]) * 2 + ix[k - 1]) as usize;
        a1 += T32_L[p] as i32;
        a2 += T33_L[p] as i32;
        i -= 4;
    }
    cod_info2.big_values = i;

    cod_info2.count1table_select = 0;
    if a1 > a2 {
        a1 = a2;
        cod_info2.count1table_select = 1;
    }

    cod_info2.count1bits = a1;
    cod_info2.part2_3_length = a1 + cod_info2.part2_length;

    if cod_info2.block_type == NORM_TYPE {
        recalc_divide_sub(ro, &cod_info2, gi, ix, &cache);
    } else {
        // Count the number of bits necessary to code the bigvalues region.
        a1 = ro.scalefac_band.l[7 + 1];
        if a1 > i {
            a1 = i;
        }
        if a1 > 0 {
            cod_info2.table_select[0] =
                choose_table(&ix[..a1 as usize], &mut cod_info2.part2_3_length);
        }
        if i > a1 {
            cod_info2.table_select[1] =
                choose_table(&ix[a1 as usize..i as usize], &mut cod_info2.part2_3_length);
        }
        if gi.part2_3_length > cod_info2.part2_3_length {
            *gi = cod_info2;
        }
    }
}

/// `slen1_n` in takehiro.c.
static SLEN1_N: [i32; 16] = [1, 1, 1, 1, 8, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16];
/// `slen2_n` in takehiro.c.
static SLEN2_N: [i32; 16] = [1, 2, 4, 8, 1, 2, 4, 8, 2, 4, 8, 2, 4, 8, 4, 8];

/// Re-calculate the best scalefac_compress using scfsi; the saved bits are
/// kept in the bit reservoir.
///
/// Ported from `scfsi_calc()` in takehiro.c.
fn scfsi_calc(ch: usize, l3_side: &mut IiiSideInfo, scalefac: &mut [[IiiScalefac; 2]; 2]) {
    const SCFSI_BAND: [usize; 5] = [0, 6, 11, 16, 21];

    l3_side.scfsi[ch] = [0; 4];

    let sf0 = scalefac[0][ch];
    let sf1 = &mut scalefac[1][ch];

    for i in 0..SCFSI_BAND.len() - 1 {
        let band = SCFSI_BAND[i]..SCFSI_BAND[i + 1];
        if sf0.l[band.clone()] == sf1.l[band.clone()] {
            // -1 marks a scalefactor that granule 1 takes from granule 0.
            sf1.l[band].fill(-1);
            l3_side.scfsi[ch][i] = 1;
        }
    }

    let mut s1: i32 = 0;
    let mut c1: i32 = 0;
    for &sf in &sf1.l[..11] {
        if sf < 0 {
            continue;
        }
        c1 += 1;
        if s1 < sf {
            s1 = sf;
        }
    }

    let mut s2: i32 = 0;
    let mut c2: i32 = 0;
    for &sf in &sf1.l[11..SBPSY_L] {
        if sf < 0 {
            continue;
        }
        c2 += 1;
        if s2 < sf {
            s2 = sf;
        }
    }

    let gi = &mut l3_side.tt[1][ch];
    for i in 0..16 {
        if s1 < SLEN1_N[i] && s2 < SLEN2_N[i] {
            let c = SLEN1_TAB[i] * c1 + SLEN2_TAB[i] * c2;
            if gi.part2_length > c {
                gi.part2_length = c;
                gi.scalefac_compress = i as i32;
            }
        }
    }
}

/// Find the optimal way to store the scalefactors. Only call this routine
/// after final scalefactors have been chosen and the channel/granule will
/// not be re-encoded. `l3_enc` is only read.
///
/// Ported from `best_scalefac_store()` in takehiro.c.
pub fn best_scalefac_store(
    ro: &Ro,
    gr: usize,
    ch: usize,
    l3_enc: &mut [[[i32; 576]; 2]; 2],
    l3_side: &mut IiiSideInfo,
    scalefac: &mut [[IiiScalefac; 2]; 2],
) {
    let ixend = ro.ixend;
    let enc = &l3_enc[gr][ch];
    {
        let gi = &mut l3_side.tt[gr][ch];
        let sf = &mut scalefac[gr][ch];

        // remove scalefacs from bands with ix=0. This idea comes
        // from the AAC ISO docs. added mt 3/00
        for sfb in 0..gi.sfb_lmax {
            let sfb = sfb as usize;
            if sf.l[sfb] == 0 {
                continue;
            }
            let start = ro.scalefac_band.l[sfb];
            if start >= ixend {
                sf.l[sfb] = 0;
                continue;
            }
            let mut end = ro.scalefac_band.l[sfb + 1];
            if end > ixend {
                end = ixend;
            }
            if enc[start as usize..end as usize].iter().all(|&v| v == 0) {
                sf.l[sfb] = 0;
            }
        }

        // j follows the position of the current window in ix. Upstream
        // starts it at 0 whatever sfb_smin is, which is right because
        // sfb_smin is either 0 (short blocks) or SBPSY_s (no short bands).
        let mut j: i32 = 0;
        for sfb in gi.sfb_smin..SBPSY_S as i32 {
            let sfb = sfb as usize;
            let start = ro.scalefac_band.s[sfb];
            let end = ro.scalefac_band.s[sfb + 1];
            if start * 3 >= ixend {
                sf.s[sfb] = [0; 3];
                continue;
            }
            for i in 0..3 {
                if sf.s[sfb][i] > 0 {
                    let mut j2 = j;
                    let mut l = start;
                    // When the window crosses ixend, the search stops there
                    // without reaching `end`, and the scalefactor is kept
                    // even if every value below ixend is zero.
                    while l < end && j2 < ixend {
                        let v = enc[j2 as usize];
                        j2 += 1;
                        if v != 0 {
                            break;
                        }
                        l += 1;
                    }
                    if l == end {
                        sf.s[sfb][i] = 0;
                    }
                }
                j += end - start;
            }
        }

        gi.part2_3_length -= gi.part2_length;
        // use scalefac_scale if we can
        if gi.scalefac_scale == 0 && gi.preflag == 0 {
            let mut s: i32 = 0;
            for sfb in 0..gi.sfb_lmax {
                s |= sf.l[sfb as usize];
            }

            for sfb in gi.sfb_smin..SBPSY_S as i32 {
                for b in 0..3 {
                    s |= sf.s[sfb as usize][b];
                }
            }

            if (s & 1) == 0 && s != 0 {
                for sfb in 0..gi.sfb_lmax {
                    sf.l[sfb as usize] /= 2;
                }
                for sfb in gi.sfb_smin..SBPSY_S as i32 {
                    for b in 0..3 {
                        sf.s[sfb as usize][b] /= 2;
                    }
                }

                gi.scalefac_scale = 1;
                gi.part2_length = 99999999;
                if ro.mode_gr == 2 {
                    scale_bitcount(ro, sf, gi);
                } else {
                    scale_bitcount_lsf(ro, sf, gi);
                }
            }
        }
    }

    l3_side.scfsi[ch] = [0; 4];

    if ro.mode_gr == 2
        && gr == 1
        && l3_side.tt[0][ch].block_type != SHORT_TYPE
        && l3_side.tt[1][ch].block_type != SHORT_TYPE
    {
        scfsi_calc(ch, l3_side, scalefac);
    }
    let gi = &mut l3_side.tt[gr][ch];
    gi.part2_3_length += gi.part2_length;
}

// number of bits used to encode scalefacs

/// `scale_short` in takehiro.c: 18*slen1_tab[i] + 18*slen2_tab[i].
static SCALE_SHORT: [i32; 16] = [
    0, 18, 36, 54, 54, 36, 54, 72, 54, 72, 90, 72, 90, 108, 108, 126,
];

/// `scale_long` in takehiro.c: 11*slen1_tab[i] + 10*slen2_tab[i].
static SCALE_LONG: [i32; 16] = [
    0, 10, 20, 30, 33, 21, 31, 41, 32, 42, 52, 43, 53, 63, 64, 74,
];

/// Calculates the number of bits necessary to code the scalefactors (MPEG-1)
/// and sets `part2_length` and `scalefac_compress`; may switch on `preflag`
/// and take the preemphasis out of the scalefactors. Returns 0 if a
/// `scalefac_compress` fits the scalefactors, 2 if they are too large.
///
/// Ported from `scale_bitcount()` in takehiro.c.
pub fn scale_bitcount(_ro: &Ro, scalefac: &mut IiiScalefac, cod_info: &mut GrInfo) -> i32 {
    let mut max_slen1: i32 = 0;
    let mut max_slen2: i32 = 0;
    let mut ep = 2;

    // maximum values
    let tab: &[i32; 16];

    if cod_info.block_type == SHORT_TYPE {
        tab = &SCALE_SHORT;

        for i in 0..3 {
            for sfb in cod_info.sfb_smin..6 {
                if max_slen1 < scalefac.s[sfb as usize][i] {
                    max_slen1 = scalefac.s[sfb as usize][i];
                }
            }
            for sfb in 6..SBPSY_S {
                if max_slen2 < scalefac.s[sfb][i] {
                    max_slen2 = scalefac.s[sfb][i];
                }
            }
        }
    } else {
        // block_type == 1,2,or 3
        tab = &SCALE_LONG;
        for &sf in &scalefac.l[..11] {
            if sf > max_slen1 {
                max_slen1 = sf;
            }
        }

        if cod_info.preflag == 0 {
            let all_reach_pretab = scalefac.l[11..SBPSY_L]
                .iter()
                .zip(&PRETAB[11..SBPSY_L])
                .all(|(&sf, &pre)| sf >= pre);

            if all_reach_pretab {
                cod_info.preflag = 1;
                for (sf, &pre) in scalefac.l[11..SBPSY_L].iter_mut().zip(&PRETAB[11..SBPSY_L]) {
                    *sf -= pre;
                }
            }
        }

        for &sf in &scalefac.l[11..SBPSY_L] {
            if sf > max_slen2 {
                max_slen2 = sf;
            }
        }
    }

    // from Takehiro TOMINAGA <tominaga@isoternet.org> 10/99
    // loop over *all* posible values of scalefac_compress to find the
    // one which uses the smallest number of bits. ISO would stop
    // at first valid index
    cod_info.part2_length = LARGE_BITS;
    for k in 0..16 {
        if max_slen1 < SLEN1_N[k] && max_slen2 < SLEN2_N[k] && cod_info.part2_length > tab[k] {
            cod_info.part2_length = tab[k];
            cod_info.scalefac_compress = k as i32;
            ep = 0; // we found a suitable scalefac_compress
        }
    }
    ep
}

/// `max_range_sfac_tab` in takehiro.c: table of largest scalefactor values
/// for MPEG2.
static MAX_RANGE_SFAC_TAB: [[i32; 4]; 6] = [
    [15, 15, 7, 7],
    [15, 15, 7, 0],
    [7, 3, 0, 0],
    [15, 31, 31, 0],
    [7, 7, 7, 0],
    [3, 3, 0, 0],
];

/// Also counts the number of bits to encode the scalefacs but for MPEG 2
/// lower sampling frequencies (24, 22.05 and 16 kHz). Returns the number of
/// partitions whose scalefactors are too large; when it is 0, sets
/// `sfb_partition_table`, `slen`, `scalefac_compress` and `part2_length`.
/// `scalefac` is only read.
///
/// This is reverse-engineered from section 2.4.3.2 of the MPEG2 IS,
/// "Audio Decoding Layer III".
///
/// Ported from `scale_bitcount_lsf()` in takehiro.c.
pub fn scale_bitcount_lsf(_ro: &Ro, scalefac: &mut IiiScalefac, cod_info: &mut GrInfo) -> i32 {
    // Set partition table. Note that should try to use table one,
    // but do not yet...
    let table_number: usize = if cod_info.preflag != 0 { 2 } else { 0 };

    let mut max_sfac = [0i32; 4];
    let row_in_table: usize;

    if cod_info.block_type == SHORT_TYPE {
        row_in_table = 1;
        let partition_table = &NR_OF_SFB_BLOCK[table_number][row_in_table];
        let mut sfb = 0;
        for partition in 0..4 {
            let nr_sfb = partition_table[partition] / 3;
            for _ in 0..nr_sfb {
                for window in 0..3 {
                    if scalefac.s[sfb][window] > max_sfac[partition] {
                        max_sfac[partition] = scalefac.s[sfb][window];
                    }
                }
                sfb += 1;
            }
        }
    } else {
        row_in_table = 0;
        let partition_table = &NR_OF_SFB_BLOCK[table_number][row_in_table];
        let mut sfb = 0;
        for partition in 0..4 {
            let nr_sfb = partition_table[partition];
            for _ in 0..nr_sfb {
                if scalefac.l[sfb] > max_sfac[partition] {
                    max_sfac[partition] = scalefac.l[sfb];
                }
                sfb += 1;
            }
        }
    }

    let mut over = 0;
    for partition in 0..4 {
        if max_sfac[partition] > MAX_RANGE_SFAC_TAB[table_number][partition] {
            over += 1;
        }
    }
    if over == 0 {
        // Since no bands have been over-amplified, we can set
        // scalefac_compress and slen[] for the formatter
        const LOG2TAB: [i32; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];

        let partition_table: &'static [i32; 4] = &NR_OF_SFB_BLOCK[table_number][row_in_table];
        cod_info.sfb_partition_table = Some(partition_table);
        for partition in 0..4 {
            cod_info.slen[partition] = LOG2TAB[max_sfac[partition] as usize];
        }

        // set scalefac_compress
        let [slen1, slen2, slen3, slen4] = cod_info.slen;

        // Upstream also has the formula of table 1 and a message for the
        // intensity stereo tables; table_number is 0 or 2, so neither can be
        // reached.
        if table_number == 0 {
            cod_info.scalefac_compress = (((slen1 * 5) + slen2) << 4) + (slen3 << 2) + slen4;
        } else {
            cod_info.scalefac_compress = 500 + (slen1 * 3) + slen2;
        }

        cod_info.part2_length = 0;
        for (&slen, &nr_sfb) in cod_info.slen.iter().zip(partition_table) {
            cod_info.part2_length += slen * nr_sfb;
        }
    }
    over
}

/// Fills `ro.bv_scf` (upstream's `RW.bv_scf`): for each even number of big
/// values, the region0 and region1 counts that [`count_bits_long`] uses for
/// normal blocks. Needs `ro.scalefac_band`.
///
/// Ported from `huffman_init()` in takehiro.c.
pub fn huffman_init(ro: &mut Ro) {
    let l = ro.scalefac_band.l;

    for i in (2..=576).step_by(2) {
        let bigv = i as i32;
        let mut scfb_anz: usize = 1;
        while l[scfb_anz] < bigv {
            scfb_anz += 1;
        }

        // Both searches below can run down to index -1 (the second one to
        // -2); they stop there at the latest, because the band edge they
        // then read is l[0] = 0.
        let mut index = SUBDV_TABLE[scfb_anz].region0_count;
        while l[(index + 1) as usize] > bigv {
            index -= 1;
        }

        if index < 0 {
            // this is an indication that everything is going to
            // be encoded as region0: bigvalues < region0 < region1
            // so lets set region0, region1 to some value larger
            // than bigvalues
            index = SUBDV_TABLE[scfb_anz].region0_count;
        }

        let region0 = index;
        ro.bv_scf[i - 2] = region0 as i8;

        index = SUBDV_TABLE[scfb_anz].region1_count;
        while l[(index + region0 + 2) as usize] > bigv {
            index -= 1;
        }

        if index < 0 {
            index = SUBDV_TABLE[scfb_anz].region1_count;
        }

        ro.bv_scf[i - 1] = index as i8;
    }
}

/// Timing for the `bench_*` tests of the versions for the instruction-set
/// extensions.
#[cfg(test)]
pub(crate) mod bench {
    use std::time::Instant;

    /// The least time of a call of `f` in ns, over several runs of as many
    /// calls as take about 5 ms.
    pub fn ns_per_call(mut f: impl FnMut()) -> f64 {
        let start = Instant::now();
        let mut calls = 0u32;
        while start.elapsed().as_micros() < 5000 {
            f();
            calls += 1;
        }
        let mut best = f64::INFINITY;
        for _ in 0..15 {
            let start = Instant::now();
            for _ in 0..calls {
                f();
            }
            best = best.min(start.elapsed().as_nanos() as f64 / calls as f64);
        }
        best
    }
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(test)]
mod tests {
    use std::hint::black_box;

    use super::*;
    use crate::tables::SF_BAND_INDEX;

    fn test_ro(sfb_index: usize, mode_gr: i32) -> Ro {
        let mut ro = Ro::zeroed();
        ro.ixend = 576;
        ro.mode_gr = mode_gr;
        ro.scalefac_band = SF_BAND_INDEX[sfb_index];
        huffman_init(&mut ro);
        ro
    }

    /// xorshift32, as in the test signals.
    struct Rng(u32);

    impl Rng {
        fn next(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }
    }

    /// The tables upstream chooses among when the largest value is `top`.
    /// 14 stands for table 16 used without ESC values.
    fn candidates(top: i32) -> Vec<usize> {
        match top {
            1 => vec![1],
            2 => vec![2, 3],
            3 => vec![5, 6],
            4 | 5 => vec![7, 8, 9],
            6 | 7 => vec![10, 11, 12],
            8..=15 => vec![13, 14, 15],
            _ => (16..32).collect(),
        }
    }

    /// The bits `table` needs for `ix`, straight from the definition of the
    /// tables; `None` if the table cannot hold the values.
    fn table_bits(ix: &[i32], table: usize) -> Option<i32> {
        let h = &HT[if table == 14 { 16 } else { table }];
        let table = if table == 14 { 16 } else { table };
        let mut bits = 0;
        for pair in ix.chunks_exact(2) {
            let (mut x, mut y) = (pair[0], pair[1]);
            if table < 16 {
                if x >= h.xlen || y >= h.xlen {
                    return None;
                }
                bits += h.hlen[(x * h.xlen + y) as usize] as i32;
            } else {
                // For these tables xlen holds the number of linbits.
                if x > 14 {
                    if x - 15 > h.linmax {
                        return None;
                    }
                    x = 15;
                    bits += h.xlen;
                }
                if y > 14 {
                    if y - 15 > h.linmax {
                        return None;
                    }
                    y = 15;
                    bits += h.xlen;
                }
                bits += h.hlen[(x * 16 + y) as usize] as i32;
            }
        }
        Some(bits)
    }

    #[test]
    fn choose_table_counts_the_bits_of_the_table_it_returns() {
        let mut rng = Rng(0x2545_F491);
        let mut seen = [false; 32];
        for max in [
            1u32, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 17, 30, 100, 300, 1000, 5000, 8206,
        ] {
            for len in [2usize, 4, 18, 64, 576] {
                // Uniform values, values that are mostly small, and values
                // that are mostly zero.
                for shape in 0..3 {
                    let ix: Vec<i32> = (0..len)
                        .map(|_| {
                            let v = rng.next() % (max + 1);
                            let w = rng.next() % (max + 1);
                            let v = match shape {
                                0 => v,
                                1 => v * w / max,
                                _ if w.is_multiple_of(4) => v,
                                _ => 0,
                            };
                            v as i32
                        })
                        .collect();
                    let mut s = 1000;
                    let t = choose_table_c(&ix, &mut s);
                    let top = ix.iter().copied().max().unwrap();
                    if top == 0 {
                        assert_eq!((t, s), (0, 1000));
                        continue;
                    }
                    seen[t as usize] = true;
                    let bits = table_bits(&ix, t as usize).expect("table too small");
                    assert_eq!(s - 1000, bits, "max {max} len {len} table {t}");
                    let candidates = candidates(top);
                    assert!(candidates.contains(&(t as usize)));
                    for other in candidates {
                        if let Some(other_bits) = table_bits(&ix, other) {
                            assert!(bits <= other_bits, "max {max} len {len}: {t} vs {other}");
                        }
                    }
                }
            }
        }
        // Table 8 does not come up with these values; the replay tests
        // reach every table.
        for t in [1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15] {
            assert!(seen[t], "table {t} never chosen");
        }
        assert!(seen[16..24].iter().any(|&s| s) && seen[24..32].iter().any(|&s| s));
        assert!(!seen[0] && !seen[4]);
    }

    #[test]
    fn choose_table_rejects_values_above_ixmax() {
        let mut s = 123;
        assert_eq!(choose_table_c(&[0, 8207, 3, 1], &mut s), -1);
        assert_eq!(s, LARGE_BITS);
        let mut s = 123;
        assert_eq!(choose_table_c(&[0, 0, 0, 0], &mut s), 0);
        assert_eq!(s, 123);
    }

    #[test]
    fn huffman_init_gives_regions_inside_the_tables() {
        for (index, sfb) in SF_BAND_INDEX.iter().enumerate() {
            let ro = test_ro(index, 2);
            for i in (2..=576).step_by(2) {
                let r0 = ro.bv_scf[i - 2] as i32;
                let r1 = ro.bv_scf[i - 1] as i32;
                assert!((0..16).contains(&r0) && (0..8).contains(&r1));
                assert!(r0 + r1 + 2 < SBPSY_L as i32);
                // Where a region border fits below the big values, it does.
                if sfb.l[1] <= i as i32 {
                    assert!(sfb.l[r0 as usize + 1] <= i as i32, "table {index} i {i}");
                }
            }
        }
    }

    #[test]
    fn quantize_rounds_with_the_iso_offset() {
        let mut ro = Ro::zeroed();
        ro.ixend = 8;
        let mut xr = [0.0f32; 576];
        xr[..10].copy_from_slice(&[0.0, 0.59, 0.6, 1.59, 1.6, 100.3, 8205.7, 0.7, 5.0, 5.0]);
        let mut ix = [-1i32; 576];
        quantize_xrpow_iso_c(&ro, &xr, &mut ix, 1.0);
        assert_eq!(ix[..10], [0, 0, 1, 1, 2, 100, 8206, 1, -1, -1]);
        quantize_xrpow_iso_c(&ro, &xr, &mut ix, 0.5);
        assert_eq!(ix[..10], [0, 0, 0, 1, 1, 50, 4103, 0, -1, -1]);
    }

    #[test]
    fn count_bits_long_of_silence_and_of_ones() {
        let ro = test_ro(3, 2);
        let mut gi = GrInfo::ZERO;
        let ix = [0i32; 576];
        assert_eq!(count_bits_long(&ro, &ix, &mut gi), 0);
        assert_eq!((gi.count1, gi.big_values, gi.count1bits), (0, 0, 0));

        // Eight values of 1: two quadruples of count1 (table B needs 8 bits
        // each, table A 10).
        let mut ix = [0i32; 576];
        ix[..8].fill(1);
        let mut gi = GrInfo::ZERO;
        assert_eq!(count_bits_long(&ro, &ix, &mut gi), 16);
        assert_eq!((gi.count1, gi.big_values), (8, 0));
        assert_eq!((gi.count1table_select, gi.count1bits), (1, 16));

        // A big value in front of them.
        ix[0] = 5;
        let mut gi = GrInfo::ZERO;
        let bits = count_bits_long(&ro, &ix, &mut gi);
        assert_eq!((gi.count1, gi.big_values), (8, 4));
        let mut want = gi.count1bits;
        let table = choose_table_c(&ix[..4], &mut want);
        assert_eq!((bits, gi.table_select[0]), (want, table));
    }

    #[test]
    fn scale_bitcount_picks_the_cheapest_compress() {
        let ro = test_ro(3, 2);
        let mut sf = IiiScalefac::ZERO;
        let mut gi = GrInfo::ZERO;
        assert_eq!(scale_bitcount(&ro, &mut sf, &mut gi), 0);
        assert_eq!(
            (gi.part2_length, gi.scalefac_compress, gi.preflag),
            (0, 0, 0)
        );

        // slen1 = 2 bits, slen2 = 1 bit: compress 8, 11*2 + 10*1 bits.
        sf.l[3] = 3;
        sf.l[15] = 1;
        let mut gi = GrInfo::ZERO;
        assert_eq!(scale_bitcount(&ro, &mut sf, &mut gi), 0);
        assert_eq!((gi.part2_length, gi.scalefac_compress), (32, 8));

        // Too large for any slen1.
        sf.l[3] = 16;
        let mut gi = GrInfo::ZERO;
        assert_eq!(scale_bitcount(&ro, &mut sf, &mut gi), 2);
        assert_eq!(gi.part2_length, LARGE_BITS);

        // Scalefactors that all reach the preemphasis table switch it on.
        let mut sf = IiiScalefac::ZERO;
        sf.l[11..SBPSY_L].copy_from_slice(&PRETAB[11..SBPSY_L]);
        let mut gi = GrInfo::ZERO;
        assert_eq!(scale_bitcount(&ro, &mut sf, &mut gi), 0);
        assert_eq!((gi.preflag, gi.part2_length), (1, 0));
        assert_eq!(sf, IiiScalefac::ZERO);
    }

    #[test]
    fn scale_bitcount_lsf_sets_the_partition_table() {
        let ro = test_ro(0, 1);
        let mut sf = IiiScalefac::ZERO;
        sf.l[0] = 9; // partition 0: 4 bits
        sf.l[7] = 2; // partition 1: 2 bits
        sf.l[20] = 1; // partition 3: 1 bit
        let mut gi = GrInfo::ZERO;
        assert_eq!(scale_bitcount_lsf(&ro, &mut sf, &mut gi), 0);
        assert_eq!(gi.slen, [4, 2, 0, 1]);
        assert_eq!(gi.scalefac_compress, ((4 * 5 + 2) << 4) + 1);
        assert_eq!(gi.part2_length, 4 * 6 + 2 * 5 + 5);
        assert!(std::ptr::eq(
            gi.sfb_partition_table.unwrap(),
            &NR_OF_SFB_BLOCK[0][0]
        ));

        sf.l[12] = 8; // partition 2 holds at most 7
        let mut gi = GrInfo::ZERO;
        gi.part2_length = 77;
        assert_eq!(scale_bitcount_lsf(&ro, &mut sf, &mut gi), 1);
        assert_eq!(gi.part2_length, 77);
        assert!(gi.sfb_partition_table.is_none());

        // With preflag: table 2, whose long-block row is 11 + 10 bands with
        // at most 7 and 3. Upstream never gets here, because only
        // scale_bitcount() sets preflag.
        let mut sf = IiiScalefac::ZERO;
        sf.l[10] = 5;
        sf.l[11] = 3;
        let mut gi = GrInfo::ZERO;
        gi.preflag = 1;
        assert_eq!(scale_bitcount_lsf(&ro, &mut sf, &mut gi), 0);
        assert_eq!(gi.slen, [3, 2, 0, 0]);
        assert_eq!(gi.scalefac_compress, 500 + 3 * 3 + 2);
        assert_eq!(gi.part2_length, 3 * 11 + 2 * 10);
        assert!(std::ptr::eq(
            gi.sfb_partition_table.unwrap(),
            &NR_OF_SFB_BLOCK[2][0]
        ));

        // Short blocks: row 1, three windows per band.
        let mut sf = IiiScalefac::ZERO;
        sf.s[2][1] = 1; // partition 0 (bands 0..3)
        sf.s[11][2] = 7; // partition 3 (bands 9..12)
        let mut gi = GrInfo::ZERO;
        gi.block_type = SHORT_TYPE;
        assert_eq!(scale_bitcount_lsf(&ro, &mut sf, &mut gi), 0);
        assert_eq!(gi.slen, [1, 0, 0, 3]);
        assert_eq!(gi.part2_length, 9 + 3 * 9);
        assert!(std::ptr::eq(
            gi.sfb_partition_table.unwrap(),
            &NR_OF_SFB_BLOCK[0][1]
        ));
    }

    /// Ranges of quantized values for every version of `choose_table`: each
    /// case of the largest value, lengths that are and are not a multiple of
    /// the vector widths, and values that are uniform, mostly small, or
    /// mostly zero.
    fn choose_table_inputs() -> Vec<Vec<i32>> {
        let mut rng = Rng(0x1234_5678);
        let mut inputs = Vec::new();
        for max in [
            0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 30, 31, 46, 47, 79, 143, 271, 527,
            1039, 2063, 4111, 8205, 8206,
        ] {
            for len in [
                2usize, 4, 6, 8, 10, 14, 16, 18, 22, 30, 32, 34, 62, 64, 66, 126, 576,
            ] {
                for shape in 0..3 {
                    let mut ix: Vec<i32> = (0..len)
                        .map(|_| {
                            let v = rng.next() % (max + 1);
                            let w = rng.next() % (max + 1);
                            let v = match shape {
                                0 => v,
                                1 => v * w / max.max(1),
                                _ if w.is_multiple_of(4) => v,
                                _ => 0,
                            };
                            v as i32
                        })
                        .collect();
                    // The largest value itself, at any place.
                    let at = rng.next() as usize % len;
                    ix[at] = max as i32;
                    inputs.push(ix);
                }
            }
        }
        inputs
    }

    #[test]
    fn choose_table_versions_agree_with_the_c_version() {
        let mut tables = [0usize; 32];
        for ix in choose_table_inputs() {
            let mut s_c = 1000;
            let want = choose_table_c(&ix, &mut s_c);
            for (name, choose_table) in choose_table_versions() {
                let mut s = 1000;
                let got = choose_table(&ix, &mut s);
                assert_eq!((got, s), (want, s_c), "{name}: {ix:?}");
            }
            tables[want as usize] += 1;
        }
        // Table 8 and some of the tables with linbits do not come up with
        // these values; the replay tests reach every table.
        for t in [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15] {
            assert!(tables[t] > 0, "table {t} never chosen");
        }
        assert!(tables[16..24].iter().filter(|&&n| n > 0).count() >= 4);
        assert!(tables[24..32].iter().filter(|&&n| n > 0).count() >= 4);
    }

    pub(super) type ChooseTableFn = fn(&[i32], &mut i32) -> i32;
    pub(super) type QuantizeFn = fn(&Ro, &[f32; 576], &mut [i32; 576], f32);

    /// The versions of `choose_table` for AVX2 and AVX-512 that this CPU
    /// can run.
    fn choose_table_avx_versions() -> Vec<(&'static str, ChooseTableFn)> {
        let mut versions: Vec<(&'static str, ChooseTableFn)> = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                versions.push(("AVX2", avx::choose_table_avx2));
            }
            if is_x86_feature_detected!("avx512f") {
                versions.push(("AVX-512", avx::choose_table_avx512));
            }
        }
        versions
    }

    /// Every version of `choose_table` but the C version that this CPU can
    /// run.
    pub(super) fn choose_table_versions() -> Vec<(&'static str, ChooseTableFn)> {
        let mut versions = choose_table_avx_versions();
        versions.push(("MMX", simd::choose_table_mmx));
        versions
    }

    /// The versions of `quantize_xrpow_ISO` for AVX2 and AVX-512 that this
    /// CPU can run, each with the version whose integers it gives: the SSE
    /// versions for AVX2, the C version for AVX-512.
    pub(super) fn quantize_avx_versions() -> Vec<(&'static str, QuantizeFn, QuantizeFn)> {
        let mut versions: Vec<(&'static str, QuantizeFn, QuantizeFn)> = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                versions.push((
                    "AVX2",
                    avx::quantize_xrpow_iso_avx2,
                    simd::quantize_xrpow_iso_sse2,
                ));
            }
            if is_x86_feature_detected!("avx512f") {
                versions.push((
                    "AVX-512",
                    avx::quantize_xrpow_iso_avx512,
                    quantize_xrpow_iso_c,
                ));
            }
        }
        versions
    }

    /// The x87 routine's results are those of the C version or one off: it
    /// adds to the exact product, the C version to the product rounded to
    /// a float.
    #[test]
    fn quantize_fpu_gives_the_integers_of_c_or_one_off() {
        let (mut same, mut other) = (0, 0);
        for ixend in [576usize, 408, 304, 120, 8] {
            let mut ro = Ro::zeroed();
            ro.ixend = ixend as i32;
            for (xr, istep) in quantize_inputs() {
                let mut c = [-1i32; 576];
                let mut fpu = [-1i32; 576];
                quantize_xrpow_iso_c(&ro, &xr, &mut c, istep);
                quantize_xrpow_iso_fpu(&ro, &xr, &mut fpu, istep);
                for i in 0..576 {
                    if i >= ixend {
                        assert_eq!(fpu[i], -1, "past ixend at {i}");
                        continue;
                    }
                    let want = (xr[i] as f64 * istep as f64 + 0.4054f32 as f64) as i32;
                    assert_eq!(fpu[i], want, "istep {istep} xr[{i}] {:e}", xr[i]);
                    assert!(
                        (fpu[i] - c[i]).abs() <= 1,
                        "istep {istep} xr[{i}] {:e}: {}, C {}",
                        xr[i],
                        fpu[i],
                        c[i]
                    );
                    same += (fpu[i] == c[i]) as usize;
                    other += (fpu[i] != c[i]) as usize;
                }
            }
        }
        // The inputs sit close enough to the steps to tell the two apart.
        assert!(other > 0 && same > 10 * other, "{same} as C, {other} not");
    }

    /// A spectrum that falls with the frequency as music does, raised to
    /// the power 3/4, for the `bench_*` tests.
    fn bench_xrpow() -> [f32; 576] {
        let mut rng = Rng(0x0C0F_FEE5);
        let mut xrpow = [0.0f32; 576];
        for (i, x) in xrpow.iter_mut().enumerate() {
            let amplitude = 20000.0 / (1.0 + i as f32 / 8.0);
            let v = (rng.next() >> 8) as f32 / (1u32 << 24) as f32 * amplitude;
            *x = v.sqrt() * v.sqrt().sqrt();
        }
        xrpow
    }

    /// The inverse step sizes of the `bench_*` tests: one that leaves few
    /// zeros, and one that leaves many.
    const BENCH_ISTEPS: [f32; 2] = [0.12, 0.006];

    #[test]
    #[ignore]
    fn bench_quantize_xrpow_iso() {
        let mut versions: Vec<(&str, QuantizeFn)> = vec![
            ("scalar", quantize_xrpow_iso_c),
            ("x87 formula", quantize_xrpow_iso_fpu),
        ];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("sse") {
                versions.push(("SSE", simd::quantize_xrpow_iso_sse));
            }
            if is_x86_feature_detected!("sse2") {
                versions.push(("SSE2", simd::quantize_xrpow_iso_sse2));
            }
        }
        versions.extend(
            quantize_avx_versions()
                .into_iter()
                .map(|(name, f, _)| (name, f)),
        );
        let mut ro = Ro::zeroed();
        ro.ixend = 576;
        let xrpow = bench_xrpow();
        let mut ix = [0i32; 576];
        println!("quantize_xrpow_ISO, 576 values: ns per call");
        for (name, quantize) in versions {
            let ns = bench::ns_per_call(|| {
                for istep in BENCH_ISTEPS {
                    quantize(black_box(&ro), black_box(&xrpow), &mut ix, black_box(istep));
                    black_box(&mut ix);
                }
            });
            println!("  {name:12} {:8.1}", ns / BENCH_ISTEPS.len() as f64);
        }
    }

    #[test]
    #[ignore]
    fn bench_choose_table() {
        let mut versions: Vec<(&str, ChooseTableFn)> = vec![("scalar", choose_table_c)];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("sse2") {
            versions.push(("MMX (SSE2)", simd::choose_table_mmx));
        }
        versions.extend(choose_table_avx_versions());
        let mut ro = Ro::zeroed();
        ro.ixend = 576;
        let xrpow = bench_xrpow();
        let spectra = BENCH_ISTEPS.map(|istep| {
            let mut ix = [0i32; 576];
            quantize_xrpow_iso_c(&ro, &xrpow, &mut ix, istep);
            ix
        });
        // the three regions of a granule: bands of 44.1 kHz
        for (region, range) in [
            ("region 0", 0..36),
            ("region 1", 36..116),
            ("region 2", 116..418),
        ] {
            println!(
                "choose_table, {region} ({} values, largest {:?}): ns per call",
                range.len(),
                spectra.map(|ix| ix[range.clone()].iter().copied().max().unwrap())
            );
            for (name, choose_table) in &versions {
                let ns = bench::ns_per_call(|| {
                    for ix in &spectra {
                        let mut s = 0;
                        black_box(choose_table(black_box(&ix[range.clone()]), &mut s));
                        black_box(s);
                    }
                });
                println!("  {name:12} {:8.1}", ns / spectra.len() as f64);
            }
        }
    }

    /// Above `IXMAX_VAL` the versions for AVX2 and AVX-512 do what the C
    /// version does.
    #[test]
    fn choose_table_avx_rejects_values_above_ixmax() {
        for (name, choose_table) in choose_table_avx_versions() {
            for len in [4usize, 8, 16, 18, 32, 34, 64, 576] {
                for at in [0, 1, len / 2, len - 1] {
                    let mut ix = vec![3i32; len];
                    ix[at] = IXMAX_VAL as i32 + 1;
                    let mut s = 123;
                    assert_eq!(choose_table(&ix, &mut s), -1, "{name}");
                    assert_eq!(s, LARGE_BITS, "{name}");
                    ix[at] = IXMAX_VAL as i32;
                    let (mut s, mut s_c) = (123, 123);
                    let want = choose_table_c(&ix, &mut s_c);
                    assert_eq!((choose_table(&ix, &mut s), s), (want, s_c), "{name}");
                }
            }
            let mut s = 123;
            assert_eq!(choose_table(&[0; 34], &mut s), 0, "{name}");
            assert_eq!(s, 123, "{name}");
        }
    }

    /// The version for AVX-512 gives the integers of the C version, also
    /// where the SSE versions do not; the version for AVX2 gives those of
    /// the SSE versions. Lengths that do not fill the vectors are among
    /// the values of `ixend`.
    #[test]
    fn quantize_avx_gives_the_integers_of_its_model() {
        for ixend in [576usize, 408, 304, 120, 8] {
            let mut ro = Ro::zeroed();
            ro.ixend = ixend as i32;
            for (xr, istep) in quantize_inputs() {
                for (name, quantize, model) in quantize_avx_versions() {
                    let mut want = [-1i32; 576];
                    model(&ro, &xr, &mut want, istep);
                    let mut got = [-1i32; 576];
                    quantize(&ro, &xr, &mut got, istep);
                    for i in 0..576 {
                        assert_eq!(
                            got[i], want[i],
                            "{name}: ixend {ixend} istep {istep} xr[{i}] {:e}",
                            xr[i]
                        );
                    }
                }
            }
        }
    }

    /// Products next to every place where the result changes, from both
    /// sides: the float nearest to `k + 1 - 0.4054` and its neighbours, for
    /// every k the quantizer can produce, and values around `compareval0`.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn quantize_avx_gives_the_integers_of_its_model_at_the_steps() {
        let mut ro = Ro::zeroed();
        ro.ixend = 576;
        let mut sse_differs_from_c = 0;
        for istep in [1.0f32, 0.75, 0.037_162_72, 3.363_586, 181.019_33] {
            let mut k = 0u32;
            while k <= IXMAX_VAL as u32 {
                let mut xr = [0.0f32; 576];
                for (i, x) in xr.iter_mut().enumerate() {
                    // 9 neighbouring floats around the step of k + i / 9
                    let step = ((k + (i / 9) as u32) as f64 + 1.0 - 0.4054) as f32;
                    let p = f32::from_bits((step.to_bits() as i32 + (i % 9) as i32 - 4) as u32);
                    *x = p / istep;
                }
                for (name, quantize, model) in quantize_avx_versions() {
                    let mut want = [-1i32; 576];
                    model(&ro, &xr, &mut want, istep);
                    let mut got = [-1i32; 576];
                    quantize(&ro, &xr, &mut got, istep);
                    assert!(got == want, "{name}: istep {istep}, k from {k}");
                }
                let mut c = [-1i32; 576];
                let mut sse = [-1i32; 576];
                quantize_xrpow_iso_c(&ro, &xr, &mut c, istep);
                simd::quantize_xrpow_iso_sse2(&ro, &xr, &mut sse, istep);
                sse_differs_from_c += (sse != c) as usize;
                k += 64;
            }
        }
        // These inputs tell the C rounding from the single-precision one.
        assert!(sse_differs_from_c > 0);
    }

    /// Above `IXMAX_VAL` both versions return -1, and the assembly leaves
    /// the largest value in `*s` where the C version leaves `LARGE_BITS`.
    /// The encoder never gets there: it quantizes only when the largest
    /// value fits.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn choose_table_mmx_rejects_values_above_ixmax() {
        let mut s = 123;
        assert_eq!(simd::choose_table_mmx(&[0, 8207, 3, 1], &mut s), -1);
        assert_eq!(s, 8207);
        let mut s = 123;
        assert_eq!(simd::choose_table_mmx(&[0, 1, 3, 8206], &mut s), 31);
        let mut s = 123;
        assert_eq!(simd::choose_table_mmx(&[0, 0, 0, 0], &mut s), 0);
        assert_eq!(s, 123);
    }

    /// Powered values and inverse step sizes for every version of
    /// `quantize_xrpow_ISO`: results from 0 up to `IXMAX_VAL`, many of them
    /// close to where the result changes.
    fn quantize_inputs() -> Vec<([f32; 576], f32)> {
        let mut rng = Rng(0x0BAD_5EED);
        let mut inputs = Vec::new();
        for (round, istep) in [
            1.0f32,
            0.5,
            0.037_162_72,
            3.363_586,
            0.000_976_562_5,
            11.313_708,
        ]
        .into_iter()
        .enumerate()
        {
            let mut xr = [0.0f32; 576];
            for (i, x) in xr.iter_mut().enumerate() {
                let top = [2.0f32, 20.0, 300.0, 8206.0][(i + round) % 4];
                let target = match rng.next() % 3 {
                    // just below, at, or just above a step of the result
                    0 => {
                        let k = (rng.next() % top as u32) as f32;
                        let nudge = (rng.next() % 5) as f32 - 2.0;
                        (k + 1.0 - 0.4054) * (1.0 + nudge * f32::EPSILON)
                    }
                    _ => (rng.next() >> 8) as f32 / (1u32 << 24) as f32 * top,
                };
                *x = target / istep;
            }
            inputs.push((xr, istep));
        }
        inputs
    }

    /// The two routines add the offset in single precision and convert
    /// every value; the C version adds in double precision.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn quantize_sse_rounds_in_single_precision() {
        let mut differs_from_c = 0;
        for ixend in [576usize, 408, 304, 120, 8] {
            let mut ro = Ro::zeroed();
            ro.ixend = ixend as i32;
            for (xr, istep) in quantize_inputs() {
                let mut sse = [-1i32; 576];
                let mut sse2 = [-1i32; 576];
                let mut c = [-1i32; 576];
                simd::quantize_xrpow_iso_sse(&ro, &xr, &mut sse, istep);
                simd::quantize_xrpow_iso_sse2(&ro, &xr, &mut sse2, istep);
                quantize_xrpow_iso_c(&ro, &xr, &mut c, istep);
                for i in 0..576 {
                    let want = if i < ixend {
                        (xr[i] * istep + 0.4054f32) as i32
                    } else {
                        -1
                    };
                    assert_eq!(sse[i], want, "SSE: istep {istep} xr[{i}] {:e}", xr[i]);
                    assert_eq!(sse2[i], want, "SSE2: istep {istep} xr[{i}] {:e}", xr[i]);
                    assert!((sse[i] - c[i]).abs() <= 1);
                    differs_from_c += (sse[i] != c[i]) as usize;
                }
            }
        }
        // The inputs sit close enough to the steps to tell the versions
        // apart.
        assert!(differs_from_c > 0);
    }
}
