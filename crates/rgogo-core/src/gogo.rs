/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The hot functions of `engine/gogo.c`. The API functions of that file
//! (`MPGE_*`) are in [`crate::mpge`].

use std::f64::consts::SQRT_2;

use crate::api::{MU_T_AVX2, MU_T_AVX512F, MU_T_SSE};
use crate::state::{Ro, SB_LEN};

/// The unit bits of the extensions that the AVX-512 versions in this file
/// are compiled for: AVX-512F alone.
const AVX512_BITS: u32 = MU_T_AVX512F;

/// `pow075`: `(ro, xr, xrpow, xr_sign)` -> `(sum, max)`.
pub type Pow075Fn = fn(&Ro, &mut [f32; 576], &mut [f32; 576], &mut [u32; 576]) -> (f32, f32);

/// The function pointers `pow075`, `ms_convert` and `shiftoutpfb` of vfta.h.
#[derive(Clone, Copy)]
pub struct Fns {
    pub pow075: Pow075Fn,
    /// `(srcl, srcr, n)`; `n` is a multiple of 8.
    pub ms_convert: fn(&mut [f32; 576], &mut [f32; 576], usize),
    /// `(dest, subband_buf, src)`.
    pub shiftoutpfb: fn(&mut [f32; SB_LEN], &mut [f32; SB_LEN], &[f32; SB_LEN]),
}

impl Fns {
    pub fn scalar() -> Self {
        Self {
            pow075: pow075_c,
            ms_convert: ms_convert_c,
            shiftoutpfb: shiftoutpfb_c,
        }
    }
}

/// Splits `xr` into magnitude (left in `xr`) and sign (`xr_sign`, all ones
/// for negative), stores `|xr|^(3/4)` in `xrpow`, and returns the sum of the
/// magnitudes and the largest `xrpow`. Only the first `RO.ixend` entries are
/// touched.
///
/// Ported from `pow075_C()` in gogo.c.
pub fn pow075_c(
    ro: &Ro,
    xr: &mut [f32; 576],
    xrpow: &mut [f32; 576],
    xr_sign: &mut [u32; 576],
) -> (f32, f32) {
    let mut srpow_sum: f32 = 0.0;
    let mut xrpow_max: f32 = 0.0;
    let n = ro.ixend as usize;
    for i in 0..n {
        // The sign bit, so -0.0 counts as negative.
        xr_sign[i] = ((xr[i].to_bits() as i32) >> 31) as u32;
        let tmp = xr[i].abs(); // the sign is in xr_sign
        xr[i] = tmp;
        srpow_sum += tmp;
        // Upstream turned its table-driven approximation off: it was wrong
        // too often when small values kept coming out as 0.
        xrpow[i] = (tmp as f64 * (tmp as f64).sqrt()).sqrt() as f32;
        if xrpow_max < xrpow[i] {
            xrpow_max = xrpow[i];
        }
    }
    (srpow_sum, xrpow_max)
}

/// Ported from `setup_pow075()` in gogo.c. The tables `init_powM0p25()`
/// fills there are only read by code upstream has disabled, so they are not
/// ported.
///
/// Upstream's branches for a CPU with 3DNow! (`pow075_E3DN_FAST`,
/// `pow075_3DN_FAST`, `pow075_E3DN_HI`, `pow075_3DN_HI`) are left out:
/// `have_unit()` never reports 3DNow!. The versions for AVX-512 and AVX2
/// come first; upstream has none.
pub fn setup_pow075(ro: &mut Ro, unit: u32) {
    ro.fns.gogo.pow075 = if unit & AVX512_BITS == AVX512_BITS {
        avx::pow075_avx512
    } else if unit & MU_T_AVX2 != 0 {
        avx::pow075_avx2
    } else if unit & MU_T_SSE != 0 {
        simd::pow075_sse
    } else {
        pow075_c
    };
}

// The signature on ms_convert_C() in gogo.c:
//      2002-01-20 psymodel.c の ms_convert_short, ms_convert_long と統合
//             2.55kclk@K7-500 by kei

/// Converts from L/R to Mid/Side in place.
///
/// Ported from `ms_convert_C()` in gogo.c.
pub fn ms_convert_c(srcl: &mut [f32; 576], srcr: &mut [f32; 576], n: usize) {
    for i in 0..n {
        let l0 = srcl[i];
        let r0 = srcr[i];
        srcl[i] = (l0 + r0) * MS_SCALE;
        srcr[i] = (l0 - r0) * MS_SCALE;
    }
}

/// `(FLOAT8)(SQRT2*0.5)` of `ms_convert_C()`.
const MS_SCALE: f32 = (SQRT_2 * 0.5) as f32;

/// Ported from `setup_ms_convert()` in gogo.c.
///
/// Upstream's branch for a CPU with 3DNow! (`ms_convert_3DN`) is left out:
/// `have_unit()` never reports 3DNow!. The versions for AVX-512 and AVX2
/// come first; upstream has none.
pub fn setup_ms_convert(ro: &mut Ro, unit: u32) {
    ro.fns.gogo.ms_convert = if unit & AVX512_BITS == AVX512_BITS {
        avx::ms_convert_avx512
    } else if unit & MU_T_AVX2 != 0 {
        avx::ms_convert_avx2
    } else if unit & MU_T_SSE != 0 {
        simd::ms_convert_sse
    } else {
        ms_convert_c
    };
}

/// Hands the subband samples the previous frame left in `RW.subband_buf` to
/// this frame (`dest`), and leaves this frame's last granule (`src`) there
/// for the next frame.
///
/// Ported from `shiftoutpfb_C()` in gogo.c.
pub fn shiftoutpfb_c(
    dest: &mut [f32; SB_LEN],
    subband_buf: &mut [f32; SB_LEN],
    src: &[f32; SB_LEN],
) {
    dest.copy_from_slice(subband_buf);
    subband_buf.copy_from_slice(src);
}

/// Ported from `setup_shiftoutpfb()` in gogo.c.
///
/// Upstream's branch for a CPU with 3DNow! (`shiftoutpfb_E3DN`) is left out:
/// `have_unit()` never reports 3DNow!. The version for AVX-512 comes first;
/// upstream has none.
pub fn setup_shiftoutpfb(ro: &mut Ro, unit: u32) {
    // No version for AVX2: measured, it is not faster than the two copies
    // of the C version.
    ro.fns.gogo.shiftoutpfb = if unit & AVX512_BITS == AVX512_BITS {
        avx::shiftoutpfb_avx512
    } else if unit & MU_T_SSE != 0 {
        simd::shiftoutpfb_sse
    } else {
        shiftoutpfb_c
    };
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// functions never choose these; the names stand for the scalar versions to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod simd {
    pub use super::ms_convert_c as ms_convert_sse;
    pub use super::pow075_c as pow075_sse;
    pub use super::shiftoutpfb_c as shiftoutpfb_sse;
}

/*
 * The routines of the module below are ported from
 * engine/i386/quantizea.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 1999-2003 gogo-developer
 *
 *   with these signatures on the routines ported here:
 *
 *   shiftoutpfb_SSE:
 *       2002/02/27 init ver. 8.5Kclk@Pen4-1.7G-dual(C版 15Kclk) by kei
 *       2003/07/03 メモリアクセス順序の変更。by sakai
 *   pow075_SSE:
 *       Init. version by shigeo
 *       2002/1/19 12.6Kclk => 4250clk(うるりさんの近似計算 for SSE2を借用)
 *   ms_convert_SSE:
 *       2004/01/05      Init. version 1510clk@P4-2.4G by kei
 *       2004/01/06      1480clk@P4-2.4G by kei
 */

/// The versions of `pow075`, `ms_convert` and `shiftoutpfb` that upstream
/// has in assembly for SSE.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{Ro, SB_LEN};

    #[target_feature(enable = "sse")]
    fn load(src: &[f32]) -> __m128 {
        let src: &[f32; 4] = src.first_chunk().expect("four values");
        // SAFETY: `src` points at four floats, and the load needs no
        // alignment.
        unsafe { _mm_loadu_ps(src.as_ptr()) }
    }

    #[target_feature(enable = "sse")]
    fn store(dest: &mut [f32], v: __m128) {
        let dest: &mut [f32; 4] = dest.first_chunk_mut().expect("room for four values");
        // SAFETY: `dest` points at four floats, and the store needs no
        // alignment.
        unsafe { _mm_storeu_ps(dest.as_mut_ptr(), v) }
    }

    /// Four floats given as bit patterns.
    #[target_feature(enable = "sse")]
    fn load_bits(src: &[u32; 4]) -> __m128 {
        // SAFETY: `src` points at four 32-bit values, every bit pattern is
        // a float, and the load needs no alignment.
        unsafe { _mm_loadu_ps(src.as_ptr().cast()) }
    }

    /// Stores the bit patterns of four floats.
    #[target_feature(enable = "sse")]
    fn store_bits(dest: &mut [u32], v: __m128) {
        let dest: &mut [u32; 4] = dest.first_chunk_mut().expect("room for four values");
        // SAFETY: `dest` points at four 32-bit values, and the store needs
        // no alignment.
        unsafe { _mm_storeu_ps(dest.as_mut_ptr().cast(), v) }
    }

    #[target_feature(enable = "sse")]
    fn pow075(
        ro: &Ro,
        xr: &mut [f32; 576],
        xrpow: &mut [f32; 576],
        xr_sign: &mut [u32; 576],
    ) -> (f32, f32) {
        let n = ro.ixend as usize;
        // The assembly works on blocks of 8 values.
        debug_assert!(n.is_multiple_of(8));
        let abs = load_bits(&[0x7fff_ffff; 4]);
        let zero = _mm_setzero_ps();
        let m0p25 = _mm_set1_ps(-0.25);
        let p1p25 = _mm_set1_ps(1.25);
        let mut sum = _mm_setzero_ps();
        let mut max = _mm_setzero_ps();

        for i in (0..n).step_by(4) {
            let signed = load(&xr[i..]);
            let x = _mm_and_ps(signed, abs);
            // A comparison, not the sign bit: -0.0 does not count as
            // negative here.
            let sign = _mm_cmplt_ps(signed, zero);
            store(&mut xr[i..], x);
            sum = _mm_add_ps(sum, x);
            store_bits(&mut xr_sign[i..], sign);

            // y = x^(-1/4) roughly, then one Newton step for x^(3/4):
            // x * y * (5/4 - x/4 * y^4)
            let y = _mm_rcp_ps(_mm_rsqrt_ps(_mm_rsqrt_ps(x)));
            let t = _mm_mul_ps(x, m0p25);
            let y2 = _mm_mul_ps(y, y);
            let xy = _mm_mul_ps(x, y);
            let t = _mm_mul_ps(t, y2);
            let t = _mm_mul_ps(t, y2);
            let t = _mm_add_ps(t, p1p25);
            let pow = _mm_mul_ps(xy, t);
            // x = 0 gives NaN, which maxps replaces by its second operand.
            let pow = _mm_max_ps(pow, zero);

            max = _mm_max_ps(max, pow);
            store(&mut xrpow[i..], pow);
        }

        // lanes 2 and 3 onto lanes 0 and 1, then lane 1 onto lane 0
        let sum = _mm_add_ps(_mm_movehl_ps(zero, sum), sum);
        let max = _mm_max_ps(_mm_movehl_ps(zero, max), max);
        let sum = _mm_add_ps(_mm_shuffle_ps(sum, sum, 0b01_01_01_01), sum);
        let max = _mm_max_ps(_mm_shuffle_ps(max, max, 0b01_01_01_01), max);
        (_mm_cvtss_f32(sum), _mm_cvtss_f32(max))
    }

    /// `pow075` for a unit with SSE. It differs from [`super::pow075_c`]:
    /// the power is an approximation (`rsqrtps`, `rcpps` and one Newton
    /// step, in single precision), the sum is added up in four lanes, and
    /// `xr_sign` of -0.0 is 0.
    ///
    /// `rsqrtps` and `rcpps` do not give the same bits on every CPU (AMD and
    /// Intel differ), so neither do the results; the reference outputs for
    /// the SSE paths were made on an AMD Zen 4.
    ///
    /// Ported from `pow075_SSE` in quantizea.nas.
    pub fn pow075_sse(
        ro: &Ro,
        xr: &mut [f32; 576],
        xrpow: &mut [f32; 576],
        xr_sign: &mut [u32; 576],
    ) -> (f32, f32) {
        // SAFETY: `setup_pow075()` installs it only for a unit with SSE,
        // which is set only when detection found SSE.
        unsafe { pow075(ro, xr, xrpow, xr_sign) }
    }

    #[target_feature(enable = "sse")]
    fn ms_convert(srcl: &mut [f32; 576], srcr: &mut [f32; 576], n: usize) {
        // The assembly works on blocks of 8 values.
        debug_assert!(n.is_multiple_of(8));
        // The assembly's constant, 0.7071067811, is this float.
        let scale = _mm_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
        for i in (0..n).step_by(4) {
            let r = load(&srcr[i..]);
            let l = load(&srcl[i..]);
            let mid = _mm_mul_ps(_mm_add_ps(r, l), scale);
            let side = _mm_mul_ps(_mm_sub_ps(l, r), scale);
            store(&mut srcl[i..], mid);
            store(&mut srcr[i..], side);
        }
    }

    /// `ms_convert` for a unit with SSE; the same results as
    /// [`super::ms_convert_c`].
    ///
    /// Ported from `ms_convert_SSE` in quantizea.nas.
    pub fn ms_convert_sse(srcl: &mut [f32; 576], srcr: &mut [f32; 576], n: usize) {
        // SAFETY: `setup_ms_convert()` installs it only for a unit with SSE,
        // which is set only when detection found SSE.
        unsafe { ms_convert(srcl, srcr, n) }
    }

    #[target_feature(enable = "sse")]
    fn shiftoutpfb(dest: &mut [f32; SB_LEN], subband_buf: &mut [f32; SB_LEN], src: &[f32; SB_LEN]) {
        for i in (0..SB_LEN).step_by(4) {
            let old = load(&subband_buf[i..]);
            let new = load(&src[i..]);
            store(&mut dest[i..], old);
            store(&mut subband_buf[i..], new);
        }
    }

    /// `shiftoutpfb` for a unit with SSE: the same two copies as
    /// [`super::shiftoutpfb_c`], made in one pass.
    ///
    /// Ported from `shiftoutpfb_SSE` in quantizea.nas, without its
    /// `prefetchnta` hints, which change no value.
    pub fn shiftoutpfb_sse(
        dest: &mut [f32; SB_LEN],
        subband_buf: &mut [f32; SB_LEN],
        src: &[f32; SB_LEN],
    ) {
        // SAFETY: `setup_shiftoutpfb()` installs it only for a unit with
        // SSE, which is set only when detection found SSE.
        unsafe { shiftoutpfb(dest, subband_buf, src) }
    }
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// functions never choose these; the names stand for the scalar versions to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod avx {
    pub use super::ms_convert_c as ms_convert_avx2;
    pub use super::ms_convert_c as ms_convert_avx512;
    pub use super::pow075_c as pow075_avx2;
    pub use super::pow075_c as pow075_avx512;
    pub use super::shiftoutpfb_c as shiftoutpfb_avx512;
}

/// The versions of `pow075`, `ms_convert` and `shiftoutpfb` for AVX2 and
/// AVX-512, which upstream does not have.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{Ro, SB_LEN};

    #[target_feature(enable = "avx2")]
    fn load8(src: &[f32]) -> __m256 {
        let src: &[f32; 8] = src.first_chunk().expect("eight values");
        // SAFETY: `src` points at eight floats, and the load needs no
        // alignment.
        unsafe { _mm256_loadu_ps(src.as_ptr()) }
    }

    #[target_feature(enable = "avx2")]
    fn store8(dest: &mut [f32], v: __m256) {
        let dest: &mut [f32; 8] = dest.first_chunk_mut().expect("room for eight values");
        // SAFETY: `dest` points at eight floats, and the store needs no
        // alignment.
        unsafe { _mm256_storeu_ps(dest.as_mut_ptr(), v) }
    }

    #[target_feature(enable = "avx512f")]
    fn load16(src: &[f32]) -> __m512 {
        let src: &[f32; 16] = src.first_chunk().expect("16 values");
        // SAFETY: `src` points at 16 floats, and the load needs no
        // alignment.
        unsafe { _mm512_loadu_ps(src.as_ptr()) }
    }

    #[target_feature(enable = "avx512f")]
    fn store16(dest: &mut [f32], v: __m512) {
        let dest: &mut [f32; 16] = dest.first_chunk_mut().expect("room for 16 values");
        // SAFETY: `dest` points at 16 floats, and the store needs no
        // alignment.
        unsafe { _mm512_storeu_ps(dest.as_mut_ptr(), v) }
    }

    /// The first values of `src`, up to 16, with zeros in the other lanes.
    #[target_feature(enable = "avx512f")]
    fn load16_or_less(src: &[f32]) -> __m512 {
        // SAFETY: the mask keeps the load inside `src`.
        unsafe { _mm512_maskz_loadu_ps(first_lanes(src.len()), src.as_ptr()) }
    }

    /// Stores the first lanes of `v`, as many as `dest` is long.
    #[target_feature(enable = "avx512f")]
    fn store16_or_less(dest: &mut [f32], v: __m512) {
        // SAFETY: the mask keeps the store inside `dest`.
        unsafe { _mm512_mask_storeu_ps(dest.as_mut_ptr(), first_lanes(dest.len()), v) }
    }

    /// The first `n` of 16 lanes; `n` is 1 ..= 16.
    fn first_lanes(n: usize) -> __mmask16 {
        (0xffff_u32 >> (16 - n.min(16))) as __mmask16
    }

    // `pow075` for AVX2 and AVX-512 takes x^(3/4) as sqrt(x) * sqrt(sqrt(x))
    // in single precision. The C version takes sqrt(x * sqrt(x)) in double
    // precision, which measured more than twice as slow as upstream's SSE
    // routine; that routine's approximations (`rsqrtps`, `rcpps`) are
    // faster than two square roots, but differ between CPUs, and these
    // operations do not. The three roundings leave up to two units in the
    // last place of difference from the C version. The product of the two
    // roots, unlike the root of x * sqrt(x), neither underflows nor
    // overflows before the result does.

    #[target_feature(enable = "avx2")]
    fn pow075_avx2_impl(
        ro: &Ro,
        xr: &mut [f32; 576],
        xrpow: &mut [f32; 576],
        xr_sign: &mut [u32; 576],
    ) -> (f32, f32) {
        let n = ro.ixend as usize;
        // `RO.ixend` is a multiple of 8, as upstream's assembly needs it.
        debug_assert!(n.is_multiple_of(8));
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let mut sum = _mm256_setzero_ps();
        let mut max = _mm256_setzero_ps();

        for ((xr, xrpow), xr_sign) in xr[..n]
            .chunks_exact_mut(8)
            .zip(xrpow[..n].chunks_exact_mut(8))
            .zip(xr_sign[..n].chunks_exact_mut(8))
        {
            let signed = load8(xr);
            let x = _mm256_and_ps(signed, abs);
            // the sign bit, as the C version takes it
            let sign = _mm256_srai_epi32(_mm256_castps_si256(signed), 31);
            store8(xr, x);
            // SAFETY: `xr_sign` is a chunk of eight 32-bit values, and the
            // store needs no alignment.
            unsafe { _mm256_storeu_si256(xr_sign.as_mut_ptr().cast(), sign) };
            sum = _mm256_add_ps(sum, x);

            let root = _mm256_sqrt_ps(x);
            let pow = _mm256_mul_ps(root, _mm256_sqrt_ps(root));
            max = _mm256_max_ps(max, pow);
            store8(xrpow, pow);
        }

        let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        let max = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps(max, 1));
        let sum = _mm_add_ps(_mm_movehl_ps(sum, sum), sum);
        let max = _mm_max_ps(_mm_movehl_ps(max, max), max);
        let sum = _mm_add_ss(_mm_shuffle_ps(sum, sum, 0b01), sum);
        let max = _mm_max_ss(_mm_shuffle_ps(max, max, 0b01), max);
        (_mm_cvtss_f32(sum), _mm_cvtss_f32(max))
    }

    /// `pow075` for a unit with AVX2, eight values at a time. `xr` and
    /// `xr_sign` are those of [`super::pow075_c`]; `xrpow` is within two
    /// units in the last place of the C version's, and the same on every
    /// CPU. The sum is added up in eight lanes.
    pub fn pow075_avx2(
        ro: &Ro,
        xr: &mut [f32; 576],
        xrpow: &mut [f32; 576],
        xr_sign: &mut [u32; 576],
    ) -> (f32, f32) {
        // SAFETY: `setup_pow075()` installs it only for a unit with AVX2,
        // which is set only when detection found AVX2.
        unsafe { pow075_avx2_impl(ro, xr, xrpow, xr_sign) }
    }

    #[target_feature(enable = "avx512f")]
    fn pow075_avx512_impl(
        ro: &Ro,
        xr: &mut [f32; 576],
        xrpow: &mut [f32; 576],
        xr_sign: &mut [u32; 576],
    ) -> (f32, f32) {
        let n = ro.ixend as usize;
        let whole = n - n % 16;
        let mut sum = _mm512_setzero_ps();
        let mut max = _mm512_setzero_ps();

        // x and its sign for the two stores, and the power; the sum and the
        // largest power take them in.
        let mut pow16 = |signed: __m512| {
            let x = _mm512_abs_ps(signed);
            // the sign bit, as the C version takes it
            let sign = _mm512_srai_epi32(_mm512_castps_si512(signed), 31);
            sum = _mm512_add_ps(sum, x);
            let root = _mm512_sqrt_ps(x);
            let pow = _mm512_mul_ps(root, _mm512_sqrt_ps(root));
            max = _mm512_max_ps(max, pow);
            (x, sign, pow)
        };
        for ((xr, xrpow), xr_sign) in xr[..whole]
            .chunks_exact_mut(16)
            .zip(xrpow[..whole].chunks_exact_mut(16))
            .zip(xr_sign[..whole].chunks_exact_mut(16))
        {
            let (x, sign, pow) = pow16(load16(xr));
            store16(xr, x);
            // SAFETY: `xr_sign` is a chunk of 16 32-bit values, and the
            // store needs no alignment.
            unsafe { _mm512_storeu_si512(xr_sign.as_mut_ptr().cast(), sign) };
            store16(xrpow, pow);
        }
        if whole < n {
            // The lanes past `ixend` hold zeros, which change neither the
            // sum nor the largest power.
            let (x, sign, pow) = pow16(load16_or_less(&xr[whole..n]));
            store16_or_less(&mut xr[whole..n], x);
            let xr_sign = &mut xr_sign[whole..n];
            // SAFETY: the mask keeps the store inside `xr_sign`.
            unsafe {
                _mm512_mask_storeu_epi32(
                    xr_sign.as_mut_ptr().cast(),
                    first_lanes(xr_sign.len()),
                    sign,
                )
            };
            store16_or_less(&mut xrpow[whole..n], pow);
        }
        (_mm512_reduce_add_ps(sum), _mm512_reduce_max_ps(max))
    }

    /// `pow075` for a unit with AVX-512F: as [`pow075_avx2`], 16 values at
    /// a time, with the same `xrpow`.
    pub fn pow075_avx512(
        ro: &Ro,
        xr: &mut [f32; 576],
        xrpow: &mut [f32; 576],
        xr_sign: &mut [u32; 576],
    ) -> (f32, f32) {
        // SAFETY: `setup_pow075()` installs it only for a unit with
        // AVX-512F, which is set only when detection found it.
        unsafe { pow075_avx512_impl(ro, xr, xrpow, xr_sign) }
    }

    #[target_feature(enable = "avx2")]
    fn ms_convert_avx2_impl(srcl: &mut [f32; 576], srcr: &mut [f32; 576], n: usize) {
        let scale = _mm256_set1_ps(super::MS_SCALE);
        let mut left = srcl[..n].chunks_exact_mut(8);
        let mut right = srcr[..n].chunks_exact_mut(8);
        for (srcl, srcr) in (&mut left).zip(&mut right) {
            let l = load8(srcl);
            let r = load8(srcr);
            store8(srcl, _mm256_mul_ps(_mm256_add_ps(l, r), scale));
            store8(srcr, _mm256_mul_ps(_mm256_sub_ps(l, r), scale));
        }
        for (srcl, srcr) in left.into_remainder().iter_mut().zip(right.into_remainder()) {
            let (l, r) = (*srcl, *srcr);
            *srcl = (l + r) * super::MS_SCALE;
            *srcr = (l - r) * super::MS_SCALE;
        }
    }

    /// `ms_convert` for a unit with AVX2: the operations of
    /// [`super::ms_convert_c`] on eight values at a time, with the same
    /// results.
    pub fn ms_convert_avx2(srcl: &mut [f32; 576], srcr: &mut [f32; 576], n: usize) {
        // SAFETY: `setup_ms_convert()` installs it only for a unit with
        // AVX2, which is set only when detection found AVX2.
        unsafe { ms_convert_avx2_impl(srcl, srcr, n) }
    }

    #[target_feature(enable = "avx512f")]
    fn ms_convert_avx512_impl(srcl: &mut [f32; 576], srcr: &mut [f32; 576], n: usize) {
        let scale = _mm512_set1_ps(super::MS_SCALE);
        let mut left = srcl[..n].chunks_exact_mut(16);
        let mut right = srcr[..n].chunks_exact_mut(16);
        for (srcl, srcr) in (&mut left).zip(&mut right) {
            let l = load16(srcl);
            let r = load16(srcr);
            store16(srcl, _mm512_mul_ps(_mm512_add_ps(l, r), scale));
            store16(srcr, _mm512_mul_ps(_mm512_sub_ps(l, r), scale));
        }
        let (srcl, srcr) = (left.into_remainder(), right.into_remainder());
        if !srcl.is_empty() {
            let l = load16_or_less(srcl);
            let r = load16_or_less(srcr);
            store16_or_less(srcl, _mm512_mul_ps(_mm512_add_ps(l, r), scale));
            store16_or_less(srcr, _mm512_mul_ps(_mm512_sub_ps(l, r), scale));
        }
    }

    /// `ms_convert` for a unit with AVX-512F: the operations of
    /// [`super::ms_convert_c`] on 16 values at a time, with the same
    /// results.
    pub fn ms_convert_avx512(srcl: &mut [f32; 576], srcr: &mut [f32; 576], n: usize) {
        // SAFETY: `setup_ms_convert()` installs it only for a unit with
        // AVX-512F, which is set only when detection found it.
        unsafe { ms_convert_avx512_impl(srcl, srcr, n) }
    }

    // `SB_LEN` is a multiple of 16: the chunks leave nothing over.
    const _: () = assert!(SB_LEN.is_multiple_of(16));

    #[target_feature(enable = "avx512f")]
    fn shiftoutpfb_avx512_impl(
        dest: &mut [f32; SB_LEN],
        subband_buf: &mut [f32; SB_LEN],
        src: &[f32; SB_LEN],
    ) {
        for ((dest, subband_buf), src) in dest
            .chunks_exact_mut(16)
            .zip(subband_buf.chunks_exact_mut(16))
            .zip(src.chunks_exact(16))
        {
            let old = load16(subband_buf);
            let new = load16(src);
            store16(dest, old);
            store16(subband_buf, new);
        }
    }

    /// `shiftoutpfb` for a unit with AVX-512F: the two copies of
    /// [`super::shiftoutpfb_c`] in one pass, 16 values at a time.
    pub fn shiftoutpfb_avx512(
        dest: &mut [f32; SB_LEN],
        subband_buf: &mut [f32; SB_LEN],
        src: &[f32; SB_LEN],
    ) {
        // SAFETY: `setup_shiftoutpfb()` installs it only for a unit with
        // AVX-512F, which is set only when detection found it.
        unsafe { shiftoutpfb_avx512_impl(dest, subband_buf, src) }
    }
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod tests {
    use std::hint::black_box;

    use super::*;
    use crate::api::{MU_T_MMX, MU_T_SSE2};
    use crate::takehiro::bench::ns_per_call;
    use crate::testdump::assert_f32_bits_eq;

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

        /// A value in -1.0 .. 1.0.
        fn signed(&mut self) -> f32 {
            (self.next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        }
    }

    /// Spectra for every version of `pow075` and `ms_convert`: lines of
    /// one size, lines spread over many orders of magnitude, and lines that
    /// are mostly zero, with zeros of both signs.
    fn spectra() -> Vec<[f32; 576]> {
        let mut rng = Rng(0x9E37_79B9);
        let mut out = Vec::new();
        for shape in 0..6 {
            let mut xr = [0.0f32; 576];
            for x in xr.iter_mut() {
                let v = rng.signed();
                *x = match shape {
                    0 => v * 30000.0,
                    1 => v * 10.0,
                    2 | 3 => v * 10.0f32.powi((rng.next() % 27) as i32 - 20),
                    _ => match rng.next() % 4 {
                        0 => v * 500.0,
                        1 => -0.0,
                        _ => 0.0,
                    },
                };
            }
            out.push(xr);
        }
        out
    }

    pub(super) fn ro_with_ixend(ixend: usize) -> Ro {
        let mut ro = Ro::zeroed();
        ro.ixend = ixend as i32;
        ro
    }

    /// The values `RO.ixend` takes, and one more multiple of 8.
    const IXENDS: [usize; 5] = [576, 408, 304, 120, 8];

    #[test]
    fn pow075_sse_stays_close_to_c() {
        for ixend in IXENDS {
            let ro = ro_with_ixend(ixend);
            for xr0 in spectra() {
                let (mut xr_c, mut pow_c, mut sign_c) = (xr0, [-1.0f32; 576], [7u32; 576]);
                let (mut xr, mut pow, mut sign) = (xr0, [-1.0f32; 576], [7u32; 576]);
                let (sum_c, max_c) = pow075_c(&ro, &mut xr_c, &mut pow_c, &mut sign_c);
                let (sum, max) = simd::pow075_sse(&ro, &mut xr, &mut pow, &mut sign);

                assert_f32_bits_eq("xr", &xr, &xr_c);
                for i in 0..576 {
                    if i >= ixend {
                        assert_eq!((pow[i], sign[i]), (-1.0, 7), "past ixend at {i}");
                        continue;
                    }
                    // The sign of -0.0 is the one difference: no line is
                    // quantized to anything but 0 with it.
                    if xr0[i] != 0.0 {
                        assert_eq!(sign[i], sign_c[i], "sign of {:e}", xr0[i]);
                    } else {
                        assert_eq!(sign[i], 0);
                    }
                    assert!(
                        (pow[i] - pow_c[i]).abs() <= pow_c[i] * 1e-5,
                        "xrpow of {:e}: {:e}, C {:e}",
                        xr0[i],
                        pow[i],
                        pow_c[i]
                    );
                    assert_eq!(pow[i] == 0.0, xr0[i] == 0.0);
                }
                assert!(
                    (sum - sum_c).abs() <= sum_c * 1e-5,
                    "sum {sum:e}, C {sum_c:e}"
                );
                assert!(
                    (max - max_c).abs() <= max_c * 1e-5,
                    "max {max:e}, C {max_c:e}"
                );
                // The maximum is one of the values stored.
                let stored = pow[..ixend].iter().fold(0.0f32, |m, &p| m.max(p));
                assert_eq!(max.to_bits(), stored.to_bits());
            }
        }
    }

    type MsConvertFn = fn(&mut [f32; 576], &mut [f32; 576], usize);
    type ShiftoutpfbFn = fn(&mut [f32; SB_LEN], &mut [f32; SB_LEN], &[f32; SB_LEN]);

    /// The versions for AVX2 and AVX-512 that this CPU can run. There is no
    /// `shiftoutpfb` for AVX2; the SSE version, which such a unit runs,
    /// stands in.
    pub(super) fn avx_versions() -> Vec<(&'static str, Fns)> {
        let mut versions = Vec::new();
        if is_x86_feature_detected!("avx2") {
            let fns = Fns {
                pow075: avx::pow075_avx2,
                ms_convert: avx::ms_convert_avx2,
                shiftoutpfb: simd::shiftoutpfb_sse,
            };
            versions.push(("AVX2", fns));
        }
        if is_x86_feature_detected!("avx512f") {
            let fns = Fns {
                pow075: avx::pow075_avx512,
                ms_convert: avx::ms_convert_avx512,
                shiftoutpfb: avx::shiftoutpfb_avx512,
            };
            versions.push(("AVX-512", fns));
        }
        versions
    }

    /// The distance of two positive floats in units in the last place.
    fn ulps(a: f32, b: f32) -> u32 {
        a.to_bits().abs_diff(b.to_bits())
    }

    /// Checks the results of a version of `pow075` for AVX2 or AVX-512
    /// against those of the C version, and returns the largest error of
    /// `xrpow`, relative and in units in the last place.
    pub(super) fn check_pow075_avx(
        name: &str,
        pow075: Pow075Fn,
        ro: &Ro,
        xr0: &[f32; 576],
    ) -> (f32, u32) {
        let ixend = ro.ixend as usize;
        let (mut xr_c, mut pow_c, mut sign_c) = (*xr0, [-1.0f32; 576], [7u32; 576]);
        let (mut xr, mut pow, mut sign) = (*xr0, [-1.0f32; 576], [7u32; 576]);
        let (sum_c, max_c) = pow075_c(ro, &mut xr_c, &mut pow_c, &mut sign_c);
        let (sum, max) = pow075(ro, &mut xr, &mut pow, &mut sign);

        // `xr` and `xr_sign` are exact, also for -0.0 and past `ixend`.
        assert_f32_bits_eq(&format!("{name}: xr"), &xr, &xr_c);
        assert_eq!(sign, sign_c, "{name}: xr_sign");
        let (mut largest, mut most_ulps) = (0.0f32, 0);
        for i in 0..576 {
            if i >= ixend {
                assert_eq!(pow[i], -1.0, "{name}: past ixend at {i}");
                continue;
            }
            // the three operations, each rounded once: the same on every
            // CPU
            let x = xr0[i].abs();
            let want = x.sqrt() * x.sqrt().sqrt();
            assert_eq!(pow[i].to_bits(), want.to_bits(), "{name}: xrpow of {x:e}");
            assert!(
                ulps(pow[i], pow_c[i]) <= 2,
                "{name}: xrpow of {x:e}: {:e}, C {:e}",
                pow[i],
                pow_c[i]
            );
            most_ulps = most_ulps.max(ulps(pow[i], pow_c[i]));
            if pow_c[i] != 0.0 {
                largest = largest.max((pow[i] - pow_c[i]).abs() / pow_c[i]);
            }
        }
        // The sum is added up in another order.
        assert!(
            (sum - sum_c).abs() <= sum_c * 1e-5,
            "{name}: sum {sum:e}, C {sum_c:e}"
        );
        assert!(ulps(max, max_c) <= 2, "{name}: max {max:e}, C {max_c:e}");
        // The maximum is one of the values stored.
        let stored = pow[..ixend].iter().fold(0.0f32, |m, &p| m.max(p));
        assert_eq!(max.to_bits(), stored.to_bits(), "{name}");
        (largest, most_ulps)
    }

    #[test]
    fn pow075_avx_stays_close_to_c() {
        let mut inputs = spectra();
        // the ends of the range of a float, where a product inside the
        // root would underflow or overflow
        let mut ends = [0.0f32; 576];
        for (i, x) in ends.iter_mut().enumerate() {
            let tiny = f32::from_bits(1 + (i as u32).wrapping_mul(0x0123_4567) % 0x0100_0000);
            *x = [tiny, -tiny, 1e36 / (1 + i) as f32, f32::MIN_POSITIVE][i % 4];
        }
        inputs.push(ends);
        for (name, fns) in avx_versions() {
            let (mut largest, mut most_ulps) = (0.0f32, 0);
            for ixend in IXENDS {
                let ro = ro_with_ixend(ixend);
                for xr0 in &inputs {
                    let (error, ulps) = check_pow075_avx(name, fns.pow075, &ro, xr0);
                    largest = largest.max(error);
                    most_ulps = most_ulps.max(ulps);
                }
            }
            eprintln!(
                "pow075 {name}: largest error of xrpow {largest:e}, {most_ulps} units in the \
                 last place"
            );
        }
    }

    #[test]
    fn ms_convert_avx_gives_the_bits_of_c() {
        let spectra = spectra();
        for (name, fns) in avx_versions() {
            // the values of `RO.ixend`, and lengths that leave a tail
            for n in IXENDS.into_iter().chain([0, 1, 7, 9, 15, 17, 31, 100, 575]) {
                for pair in spectra.windows(2) {
                    let (mut l_c, mut r_c) = (pair[0], pair[1]);
                    let (mut l, mut r) = (pair[0], pair[1]);
                    ms_convert_c(&mut l_c, &mut r_c, n);
                    (fns.ms_convert)(&mut l, &mut r, n);
                    // all 576: nothing past n is touched
                    assert_f32_bits_eq(&format!("{name}: mid, n {n}"), &l, &l_c);
                    assert_f32_bits_eq(&format!("{name}: side, n {n}"), &r, &r_c);
                }
            }
        }
    }

    #[test]
    fn shiftoutpfb_avx_gives_the_copies_of_c() {
        let mut rng = Rng(0x0051_F7ED);
        let mut random = || {
            let mut v = Box::new([0.0f32; SB_LEN]);
            v.iter_mut().for_each(|x| *x = rng.signed() * 1000.0);
            v
        };
        let (buf0, src) = (random(), random());
        for (name, fns) in avx_versions() {
            let (mut dest, mut buf) = (random(), buf0.clone());
            (fns.shiftoutpfb)(&mut dest, &mut buf, &src);
            assert_f32_bits_eq(&format!("{name}: dest"), &dest[..], &buf0[..]);
            assert_f32_bits_eq(&format!("{name}: subband_buf"), &buf[..], &src[..]);
        }
    }

    #[test]
    fn setup_puts_the_avx_versions_first() {
        use crate::api::{MU_T_AVX512, MU_T_AVX512BW, MU_T_AVX512VL};
        let sse = MU_T_MMX | MU_T_SSE | MU_T_SSE2;
        let avx2: (Pow075Fn, MsConvertFn, ShiftoutpfbFn) = (
            avx::pow075_avx2,
            avx::ms_convert_avx2,
            simd::shiftoutpfb_sse,
        );
        let avx512: (Pow075Fn, MsConvertFn, ShiftoutpfbFn) = (
            avx::pow075_avx512,
            avx::ms_convert_avx512,
            avx::shiftoutpfb_avx512,
        );
        let mut ro = Ro::zeroed();
        for (unit, want) in [
            (sse | MU_T_AVX2 | MU_T_AVX512, avx512),
            (sse | MU_T_AVX2 | MU_T_AVX512F, avx512),
            // AVX-512 subsets without AVX-512F do not make an AVX-512 unit
            (sse | MU_T_AVX2 | MU_T_AVX512VL | MU_T_AVX512BW, avx2),
            (sse | MU_T_AVX2, avx2),
        ] {
            setup_pow075(&mut ro, unit);
            setup_ms_convert(&mut ro, unit);
            setup_shiftoutpfb(&mut ro, unit);
            let got = ro.fns.gogo;
            assert!(std::ptr::fn_addr_eq(got.pow075, want.0), "unit {unit:#x}");
            assert!(
                std::ptr::fn_addr_eq(got.ms_convert, want.1),
                "unit {unit:#x}"
            );
            assert!(
                std::ptr::fn_addr_eq(got.shiftoutpfb, want.2),
                "unit {unit:#x}"
            );
        }
    }

    /// A spectrum that falls with the frequency as music does, for the
    /// `bench_*` tests.
    fn bench_spectrum(seed: u32) -> [f32; 576] {
        let mut rng = Rng(seed);
        let mut xr = [0.0f32; 576];
        for (i, x) in xr.iter_mut().enumerate() {
            *x = rng.signed() * 20000.0 / (1.0 + i as f32 / 8.0);
        }
        xr
    }

    #[test]
    #[ignore]
    fn bench_pow075() {
        let mut versions: Vec<(&str, Pow075Fn)> = vec![("scalar", pow075_c)];
        if is_x86_feature_detected!("sse") {
            versions.push(("SSE", simd::pow075_sse));
        }
        versions.extend(
            avx_versions()
                .into_iter()
                .map(|(name, fns)| (name, fns.pow075)),
        );
        let ro = ro_with_ixend(576);
        let xr0 = bench_spectrum(0x0C0F_FEE5);
        let (mut xr, mut xrpow, mut sign) = (xr0, [0.0f32; 576], [0u32; 576]);
        println!("pow075, 576 values: ns per call");
        for (name, pow075) in versions {
            // The routine takes the signs off `xr`; the copy puts them back,
            // and its time is in every figure.
            let ns = ns_per_call(|| {
                xr = black_box(xr0);
                black_box(pow075(black_box(&ro), &mut xr, &mut xrpow, &mut sign));
                black_box((&mut xrpow, &mut sign));
            });
            println!("  {name:8} {ns:8.1}");
        }
    }

    #[test]
    #[ignore]
    fn bench_ms_convert() {
        let mut versions: Vec<(&str, MsConvertFn)> = vec![("scalar", ms_convert_c)];
        if is_x86_feature_detected!("sse") {
            versions.push(("SSE", simd::ms_convert_sse));
        }
        versions.extend(
            avx_versions()
                .into_iter()
                .map(|(name, fns)| (name, fns.ms_convert)),
        );
        let (mut l, mut r) = (bench_spectrum(0x0C0F_FEE5), bench_spectrum(0x0DEC_AF01));
        println!("ms_convert, 576 values: ns per call");
        for (name, ms_convert) in versions {
            let ns = ns_per_call(|| {
                ms_convert(black_box(&mut l), black_box(&mut r), black_box(576));
            });
            println!("  {name:8} {ns:8.1}");
        }
    }

    #[test]
    #[ignore]
    fn bench_shiftoutpfb() {
        let mut versions: Vec<(&str, ShiftoutpfbFn)> = vec![("scalar", shiftoutpfb_c)];
        if is_x86_feature_detected!("sse") {
            versions.push(("SSE", simd::shiftoutpfb_sse));
        }
        // no version for AVX2
        versions.extend(
            avx_versions()
                .into_iter()
                .filter(|(name, _)| *name != "AVX2")
                .map(|(name, fns)| (name, fns.shiftoutpfb)),
        );
        let mut rng = Rng(0x0051_F7ED);
        let mut random = || {
            let mut v = Box::new([0.0f32; SB_LEN]);
            v.iter_mut().for_each(|x| *x = rng.signed() * 1000.0);
            v
        };
        let (mut dest, mut buf, src) = (random(), random(), random());
        println!("shiftoutpfb, {SB_LEN} values: ns per call");
        for (name, shiftoutpfb) in versions {
            let ns = ns_per_call(|| {
                shiftoutpfb(black_box(&mut dest), black_box(&mut buf), black_box(&src));
            });
            println!("  {name:8} {ns:8.1}");
        }
    }

    #[test]
    fn ms_convert_sse_gives_the_bits_of_c() {
        let spectra = spectra();
        for n in IXENDS {
            for pair in spectra.windows(2) {
                let (mut l_c, mut r_c) = (pair[0], pair[1]);
                let (mut l, mut r) = (pair[0], pair[1]);
                ms_convert_c(&mut l_c, &mut r_c, n);
                simd::ms_convert_sse(&mut l, &mut r, n);
                assert_f32_bits_eq("mid", &l, &l_c);
                assert_f32_bits_eq("side", &r, &r_c);
                // nothing past n is touched
                assert_f32_bits_eq("left past n", &l[n..], &pair[0][n..]);
                assert_f32_bits_eq("right past n", &r[n..], &pair[1][n..]);
            }
        }
    }

    #[test]
    fn shiftoutpfb_sse_gives_the_copies_of_c() {
        let mut rng = Rng(0x0051_F7ED);
        let mut random = || {
            let mut v = Box::new([0.0f32; SB_LEN]);
            v.iter_mut().for_each(|x| *x = rng.signed() * 1000.0);
            v
        };
        let (buf0, src) = (random(), random());

        let (mut dest_c, mut buf_c) = (random(), buf0.clone());
        shiftoutpfb_c(&mut dest_c, &mut buf_c, &src);
        let (mut dest, mut buf) = (random(), buf0.clone());
        simd::shiftoutpfb_sse(&mut dest, &mut buf, &src);

        assert_f32_bits_eq("dest", &dest[..], &dest_c[..]);
        assert_f32_bits_eq("subband_buf", &buf[..], &buf_c[..]);
        assert_f32_bits_eq("dest", &dest[..], &buf0[..]);
        assert_f32_bits_eq("subband_buf", &buf[..], &src[..]);
    }

    #[test]
    fn setup_follows_the_unit_bits() {
        let mut ro = Ro::zeroed();
        for unit in [0, MU_T_MMX, MU_T_SSE2, MU_T_MMX | MU_T_SSE2] {
            setup_pow075(&mut ro, unit);
            setup_ms_convert(&mut ro, unit);
            setup_shiftoutpfb(&mut ro, unit);
            assert!(std::ptr::fn_addr_eq(
                ro.fns.gogo.pow075,
                pow075_c as Pow075Fn
            ));
            assert!(std::ptr::fn_addr_eq(
                ro.fns.gogo.ms_convert,
                ms_convert_c as fn(&mut [f32; 576], &mut [f32; 576], usize)
            ));
            assert!(std::ptr::fn_addr_eq(
                ro.fns.gogo.shiftoutpfb,
                shiftoutpfb_c as fn(&mut [f32; SB_LEN], &mut [f32; SB_LEN], &[f32; SB_LEN])
            ));
        }
        for unit in [MU_T_SSE, MU_T_SSE | MU_T_SSE2 | MU_T_MMX] {
            setup_pow075(&mut ro, unit);
            setup_ms_convert(&mut ro, unit);
            setup_shiftoutpfb(&mut ro, unit);
            assert!(std::ptr::fn_addr_eq(
                ro.fns.gogo.pow075,
                simd::pow075_sse as Pow075Fn
            ));
            assert!(std::ptr::fn_addr_eq(
                ro.fns.gogo.ms_convert,
                simd::ms_convert_sse as fn(&mut [f32; 576], &mut [f32; 576], usize)
            ));
            assert!(std::ptr::fn_addr_eq(
                ro.fns.gogo.shiftoutpfb,
                simd::shiftoutpfb_sse as fn(&mut [f32; SB_LEN], &mut [f32; SB_LEN], &[f32; SB_LEN])
            ));
        }
    }
}
