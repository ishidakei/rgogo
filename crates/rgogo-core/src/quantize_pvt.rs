/*
 *	quantize_pvt source file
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

/*
 * The constant LARGE_BITS, the type CalcNoiseResult and the signature
 * CalcNoiseFn are ported from engine/quantize_pvt.h:
 *
 *	quantize_pvt include file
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
 */

//! Ported from `engine/quantize_pvt.c` and `engine/quantize_pvt.h`. The
//! constant tables of that file are in `tables.rs`.

use std::hint::black_box;

use crate::api::{MU_T_AVX2, MU_T_AVX512F};
use crate::reservoir::resv_max_bits;
use crate::state::{
    GrInfo, IiiPsyRatio, IiiPsyXmin, IiiScalefac, PRECALC_SIZE, Q_MAX, Ro, RwAth, RwQuant, SBMAX_L,
    SBMAX_S, SHORT_TYPE,
};
use crate::tables::PRETAB;
use crate::takehiro::huffman_init;
use crate::util::{MAX_BITS, ath_formula};

pub const LARGE_BITS: i32 = 100000;

/// `calc_noise_result`. Upstream defines `CALC_NOISE_WITHOUT_LOG`, which makes
/// the two noise sums unsigned integers that only serve to be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalcNoiseResult {
    /// Number of quantization noise > masking.
    pub over_count: i32,
    /// Sum of all quantization noise.
    pub tot_noise: u32,
    /// Sum of quantization noise > masking.
    pub over_noise: u32,
}

/// `CALC_NOISE_TYPE`: `(ro, max_index, xr, ix, cod_info, l3_xmin, scalefac,
/// xfsf)`. Upstream's last parameter, the result, is the return value here.
pub type CalcNoiseFn = fn(
    &Ro,
    i32,
    &[f32; 576],
    &[i32; 576],
    &GrInfo,
    &IiiPsyXmin,
    &IiiScalefac,
    &mut IiiPsyXmin,
) -> CalcNoiseResult;

/// The functions of quantize_pvt.c that upstream calls through the pointers
/// of `vfta.h`.
#[derive(Clone, Copy)]
pub struct Fns {
    /// `calc_noise_long`.
    pub calc_noise_long: CalcNoiseFn,
}

impl Fns {
    /// What `setup_calc_noise_long()` chooses when the CPU has no extension.
    pub fn scalar() -> Self {
        Self {
            calc_noise_long: calc_noise_long_c,
        }
    }
}

/// The unit bits of the extensions that `calc_noise_long_avx512` is compiled
/// for: AVX-512F alone.
const AVX512_BITS: u32 = MU_T_AVX512F;

/// Ported from `setup_calc_noise_long()` in quantize_pvt.c. Upstream picks
/// its SSE or 3DNow! routine by `unit` and then overrides the choice with the
/// C version whatever the CPU ("asm has shortblock prob."), so the C version
/// is what every CPU of upstream runs. The versions for AVX-512 and AVX2,
/// which upstream does not have, come before that.
pub fn setup_calc_noise_long(ro: &mut Ro, unit: u32) {
    ro.fns.noise.calc_noise_long = if unit & AVX512_BITS == AVX512_BITS {
        avx::calc_noise_long_avx512
    } else if unit & MU_T_AVX2 != 0 {
        avx::calc_noise_long_avx2
    } else {
        calc_noise_long_c
    };
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// function never chooses these; the names stand for the scalar version to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod avx {
    pub use super::calc_noise_long_c as calc_noise_long_avx2;
    pub use super::calc_noise_long_c as calc_noise_long_avx512;
}

/// The versions of `calc_noise_long` for AVX2 and AVX-512, which upstream
/// does not have.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{
        CalcNoiseResult, GrInfo, IiiPsyXmin, IiiScalefac, PRECALC_SIZE, PRETAB, QFloat, Ro, pow20,
    };

    /// `pow43[ix]` of every line, looked up one by one into `pow`: a gather
    /// is slower than that on the CPUs that build it from single loads.
    ///
    /// Never inlined, so that the loop is compiled without the extensions
    /// of its callers, with which the compiler turns it into gathers.
    #[inline(never)]
    fn powers(pow43: &[f32; PRECALC_SIZE], ix: &[i32], pow: &mut [f32]) {
        for (pow, &i) in pow.iter_mut().zip(ix) {
            // A value outside the table, which the quantizer does not
            // produce, takes the last entry.
            *pow = pow43[(i as u32 as usize).min(PRECALC_SIZE - 1)];
        }
    }

    /// The statements of [`super::calc_noise_long_c`], with the sum of a
    /// band's squared errors left to `band_noise(xr, pow, step)`, where
    /// `pow` holds `pow43[ix]` of the band's lines.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn calc_noise_long_by(
        ro: &Ro,
        max_index: i32,
        xr: &[f32; 576],
        ix: &[i32; 576],
        cod_info: &GrInfo,
        l3_xmin: &IiiPsyXmin,
        scalefac: &IiiScalefac,
        xfsf: &mut IiiPsyXmin,
        band_noise: impl Fn(&[f32], &[f32], f32) -> f32,
    ) -> CalcNoiseResult {
        let mut qtot_noise = QFloat::ONE;
        let mut qover_noise = QFloat::ONE;
        let mut over = 0;
        let max_index = max_index as usize;
        debug_assert!(max_index == 21 || max_index == 22);

        // the lines of the bands looked at
        let lines = ro.scalefac_band.l[max_index].min(ro.ixend).clamp(0, 576) as usize;
        let mut pow = [0.0f32; 576];
        powers(&ro.pow43, &ix[..lines], &mut pow[..lines]);

        let mut sfb = 0;
        while sfb < max_index {
            let start = ro.scalefac_band.l[sfb];
            if start >= ro.ixend {
                break;
            }
            let mut end = ro.scalefac_band.l[sfb + 1];
            if end > ro.ixend {
                end = ro.ixend;
            }

            let mut s = scalefac.l[sfb];
            if cod_info.preflag != 0 {
                s += PRETAB[sfb];
            }
            debug_assert!(0 <= cod_info.scalefac_scale && cod_info.scalefac_scale <= 1);
            s = cod_info.global_gain - (s << (cod_info.scalefac_scale + 1));
            let step = pow20(ro, s);

            let band = start as usize..end as usize;
            let sum = band_noise(&xr[band.clone()], &pow[band], step);

            let noise = sum / l3_xmin.l[sfb];
            xfsf.l[sfb] = noise;
            qtot_noise.mul(noise);
            if noise > 1.0 {
                over += 1;
                qover_noise.mul(noise);
            }
            sfb += 1;
        }

        for x in &mut xfsf.l[sfb..max_index] {
            *x = 0.0;
        }
        CalcNoiseResult {
            over_count: over,
            tot_noise: qtot_noise.pack(),
            over_noise: qover_noise.pack(),
        }
    }

    /// The sum of `(xr - pow * step)^2` over a band, in eight partial sums:
    /// lane j takes every eighth line from the j-th on.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn band_noise_avx2(xr: &[f32], pow: &[f32], step: f32) -> f32 {
        let step = _mm256_set1_ps(step);
        let mut sum = _mm256_setzero_ps();
        let mut add = |x: __m256, p: __m256| {
            // the product and the difference rounded one by one, as the C
            // version rounds them
            let temp = _mm256_sub_ps(x, _mm256_mul_ps(p, step));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(temp, temp));
        };

        let mut xr = xr.chunks_exact(8);
        let mut pow = pow.chunks_exact(8);
        for (xr, pow) in (&mut xr).zip(&mut pow) {
            // SAFETY: both chunks hold eight floats, and the loads need no
            // alignment.
            unsafe { add(_mm256_loadu_ps(xr.as_ptr()), _mm256_loadu_ps(pow.as_ptr())) };
        }
        let (xr, pow) = (xr.remainder(), pow.remainder());
        if !xr.is_empty() {
            // all ones in the lanes that the lines fill; the others load
            // zeros, whose error is zero
            let lanes = _mm256_cmpgt_epi32(
                _mm256_set1_epi32(xr.len().min(pow.len()) as i32),
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            );
            // SAFETY: the mask keeps the loads inside the two slices.
            unsafe {
                add(
                    _mm256_maskload_ps(xr.as_ptr(), lanes),
                    _mm256_maskload_ps(pow.as_ptr(), lanes),
                )
            };
        }

        let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
        let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        let sum = _mm_add_ss(sum, _mm_shuffle_ps::<0b01>(sum, sum));
        _mm_cvtss_f32(sum)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    fn calc_noise_long_avx2_impl(
        ro: &Ro,
        max_index: i32,
        xr: &[f32; 576],
        ix: &[i32; 576],
        cod_info: &GrInfo,
        l3_xmin: &IiiPsyXmin,
        scalefac: &IiiScalefac,
        xfsf: &mut IiiPsyXmin,
    ) -> CalcNoiseResult {
        calc_noise_long_by(
            ro,
            max_index,
            xr,
            ix,
            cod_info,
            l3_xmin,
            scalefac,
            xfsf,
            |xr, pow, step| band_noise_avx2(xr, pow, step),
        )
    }

    /// `calc_noise_long` for a unit with AVX2. Each squared error is the one
    /// of [`super::calc_noise_long_c`]; a band's sum is added up in eight
    /// partial sums, so it can differ from the C version's in its last
    /// bits.
    #[allow(clippy::too_many_arguments)]
    pub fn calc_noise_long_avx2(
        ro: &Ro,
        max_index: i32,
        xr: &[f32; 576],
        ix: &[i32; 576],
        cod_info: &GrInfo,
        l3_xmin: &IiiPsyXmin,
        scalefac: &IiiScalefac,
        xfsf: &mut IiiPsyXmin,
    ) -> CalcNoiseResult {
        // SAFETY: `setup_calc_noise_long()` installs it only for a unit with
        // AVX2, which is set only when detection found AVX2.
        unsafe {
            calc_noise_long_avx2_impl(ro, max_index, xr, ix, cod_info, l3_xmin, scalefac, xfsf)
        }
    }

    /// As [`band_noise_avx2`], in 16 partial sums.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn band_noise_avx512(xr: &[f32], pow: &[f32], step: f32) -> f32 {
        let step = _mm512_set1_ps(step);
        let mut sum = _mm512_setzero_ps();
        let mut add = |x: __m512, p: __m512| {
            // the product and the difference rounded one by one, as the C
            // version rounds them
            let temp = _mm512_sub_ps(x, _mm512_mul_ps(p, step));
            sum = _mm512_add_ps(sum, _mm512_mul_ps(temp, temp));
        };

        let mut xr = xr.chunks_exact(16);
        let mut pow = pow.chunks_exact(16);
        for (xr, pow) in (&mut xr).zip(&mut pow) {
            // SAFETY: both chunks hold 16 floats, and the loads need no
            // alignment.
            unsafe { add(_mm512_loadu_ps(xr.as_ptr()), _mm512_loadu_ps(pow.as_ptr())) };
        }
        let (xr, pow) = (xr.remainder(), pow.remainder());
        if !xr.is_empty() {
            // The lanes past the lines load zeros, whose error is zero.
            let lanes = (0xffff_u32 >> (16 - xr.len().min(pow.len()))) as __mmask16;
            // SAFETY: the mask keeps the loads inside the two slices.
            unsafe {
                add(
                    _mm512_maskz_loadu_ps(lanes, xr.as_ptr()),
                    _mm512_maskz_loadu_ps(lanes, pow.as_ptr()),
                )
            };
        }
        _mm512_reduce_add_ps(sum)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f")]
    fn calc_noise_long_avx512_impl(
        ro: &Ro,
        max_index: i32,
        xr: &[f32; 576],
        ix: &[i32; 576],
        cod_info: &GrInfo,
        l3_xmin: &IiiPsyXmin,
        scalefac: &IiiScalefac,
        xfsf: &mut IiiPsyXmin,
    ) -> CalcNoiseResult {
        calc_noise_long_by(
            ro,
            max_index,
            xr,
            ix,
            cod_info,
            l3_xmin,
            scalefac,
            xfsf,
            |xr, pow, step| band_noise_avx512(xr, pow, step),
        )
    }

    /// `calc_noise_long` for a unit with AVX-512F: as
    /// [`calc_noise_long_avx2`], with 16 partial sums per band.
    #[allow(clippy::too_many_arguments)]
    pub fn calc_noise_long_avx512(
        ro: &Ro,
        max_index: i32,
        xr: &[f32; 576],
        ix: &[i32; 576],
        cod_info: &GrInfo,
        l3_xmin: &IiiPsyXmin,
        scalefac: &IiiScalefac,
        xfsf: &mut IiiPsyXmin,
    ) -> CalcNoiseResult {
        // SAFETY: `setup_calc_noise_long()` installs it only for a unit with
        // AVX-512F, which is set only when detection found it.
        unsafe {
            calc_noise_long_avx512_impl(ro, max_index, xr, ix, cod_info, l3_xmin, scalefac, xfsf)
        }
    }
}

/// `POW20(x)`: 2^((x - 210) / 4).
///
/// The index is a global gain minus scalefactor terms. Upstream reads outside
/// `RO.pow20` when that leaves 0..Q_MAX, which no input is known to cause;
/// the value the table would hold there is returned instead, so that such a
/// frame cannot bring the encoder down.
#[inline]
pub fn pow20(ro: &Ro, x: i32) -> f32 {
    match ro.pow20.get(x as usize) {
        Some(&v) => v,
        None => black_box(2.0f64).powf((x - 210) as f64 * 0.25) as f32,
    }
}

/// `IPOW20(x)`: 2^(-(x - 210) * 3 / 16). Outside the table as in [`pow20`].
#[inline]
pub fn ipow20(ro: &Ro, x: i32) -> f32 {
    match ro.ipow20.get(x as usize) {
        Some(&v) => v,
        None => black_box(2.0f64).powf((x - 210) as f64 * -0.1875) as f32,
    }
}

/// Ported from `ATHmdct()` in quantize_pvt.c.
fn ath_mdct(ro: &Ro, f: f32) -> f32 {
    let mut ath = ath_formula(ro, f);
    ath -= 114.0;

    // convert to energy
    //
    // The base goes through black_box so that the compiler cannot turn the
    // call into exp10(), whose result may differ from pow()'s in the last
    // bit; upstream calls pow().
    black_box(10.0f64).powf(ath as f64 / 10.0) as f32
}

/// Ported from `compute_ath()` in quantize_pvt.c; fills `ro.ath.l` and
/// `ro.ath.s` (upstream's `RW.ATH.l` and `RW.ATH.s`).
fn compute_ath(ro: &mut Ro) {
    let samp_freq = ro.out_samplerate as f32;

    for sfb in 0..SBMAX_L {
        let start = ro.scalefac_band.l[sfb];
        let end = ro.scalefac_band.l[sfb + 1];
        let mut ath_l = f32::MAX;
        for i in start..end {
            let freq = i as f32 * samp_freq / (2 * 576) as f32;
            let ath_f = ath_mdct(ro, freq); // freq in kHz
            ath_l = if ath_l < ath_f { ath_l } else { ath_f };
        }
        ro.ath.l[sfb] = ath_l;
    }

    for sfb in 0..SBMAX_S {
        let start = ro.scalefac_band.s[sfb];
        let end = ro.scalefac_band.s[sfb + 1];
        let mut ath_s = f32::MAX;
        for i in start..end {
            let freq = i as f32 * samp_freq / (2 * 192) as f32;
            let ath_f = ath_mdct(ro, freq); // freq in kHz
            ath_s = if ath_s < ath_f { ath_s } else { ath_f };
        }
        ro.ath.s[sfb] = ath_s;
    }
}

/// Initialization for the iteration loops: the ATH per scalefactor band, the
/// tables `ro.pow43`, `ro.pow20` and `ro.ipow20`, and `huffman_init()`. Needs
/// `ro.out_samplerate`, `ro.scalefac_band` and `ro.vbr`.
///
/// Ported from `iteration_init()` in quantize_pvt.c. Upstream also sets
/// `RW.main_data_begin = 0` here; `lame_init_params()` does that, where the
/// bitstream state is at hand.
pub fn iteration_init(ro: &mut Ro) {
    compute_ath(ro);

    ro.pow43[0] = 0.0;
    for i in 1..PRECALC_SIZE {
        ro.pow43[i] = crate::util::pow(i as f32 as f64, 4.0 / 3.0) as f32;
    }

    // The base goes through black_box so that the compiler cannot turn the
    // calls into exp2() or ldexp(); upstream calls pow().
    for i in 0..Q_MAX {
        ro.ipow20[i] = black_box(2.0f64).powf((i as i32 - 210) as f64 * -0.1875) as f32;
        ro.pow20[i] = black_box(2.0f64).powf((i as i32 - 210) as f64 * 0.25) as f32;
    }
    huffman_init(ro);
}

/// Allocate bits among 2 channels based on PE (mt 6/99). Sets
/// `targ_bits[ch]` for the channels in use and returns the maximum allowed
/// bits for this granule.
///
/// Ported from `on_pe()` in quantize_pvt.c.
pub fn on_pe(
    ro: &Ro,
    rw: &RwQuant,
    pe: &[[f32; 2]; 2],
    l3_side_tt: &[[GrInfo; 2]; 2],
    targ_bits: &mut [i32; 2],
    mean_bits: i32,
    gr: usize,
) -> i32 {
    let mut add_bits = [0i32; 2];
    let channels = ro.channels_out as usize;

    // allocate targ_bits for granule
    let (tbits, extra_bits) = resv_max_bits(rw, mean_bits);
    let mut max_bits = tbits + extra_bits;
    if max_bits > MAX_BITS {
        // hard limit per granule
        max_bits = MAX_BITS;
    }

    let mut bits = 0;

    for ch in 0..channels {
        // allocate bits for each channel
        let cod_info = &l3_side_tt[gr][ch];

        targ_bits[ch] = if MAX_BITS < tbits / ro.channels_out {
            MAX_BITS
        } else {
            tbits / ro.channels_out
        };

        add_bits[ch] = ((pe[gr][ch] - 750.0) as f64 / 1.4) as i32;
        // short blocks us a little extra, no matter what the pe
        if cod_info.block_type == SHORT_TYPE && add_bits[ch] < mean_bits / 4 {
            add_bits[ch] = mean_bits / 4;
        }

        // at most increase bits by 1.5*average
        if add_bits[ch] as f64 > 0.75 * mean_bits as f64 {
            add_bits[ch] = (mean_bits as f64 * 0.75) as i32;
        }
        if add_bits[ch] < 0 {
            add_bits[ch] = 0;
        }

        if targ_bits[ch] + add_bits[ch] > MAX_BITS {
            add_bits[ch] = if 0 > MAX_BITS - targ_bits[ch] {
                0
            } else {
                MAX_BITS - targ_bits[ch]
            };
        }

        bits += add_bits[ch];
    }
    if bits > extra_bits {
        for add in &mut add_bits[..channels] {
            *add = (extra_bits * *add) / bits;
        }
    }

    for ch in 0..channels {
        targ_bits[ch] += add_bits[ch];
    }
    max_bits
}

/// Moves bits from the side channel to the mid channel, depending on how
/// little energy the side channel has.
///
/// Ported from `reduce_side()` in quantize_pvt.c.
pub fn reduce_side(targ_bits: &mut [i32; 2], ms_ener_ratio: f32, mean_bits: i32, max_bits: i32) {
    // ms_ener_ratio = 0:  allocate 66/33  mid/side  fac=.33
    // ms_ener_ratio =.5:  allocate 50/50 mid/side   fac= 0
    // 75/25 split is fac=.5
    let mut fac: f32 = (0.33 * (0.5 - ms_ener_ratio as f64) / 0.5) as f32;
    if fac < 0.0 {
        fac = 0.0;
    }
    if fac as f64 > 0.5 {
        fac = 0.5;
    }

    // number of bits to move from side channel to mid channel
    let mut move_bits = (fac as f64 * 0.5 * (targ_bits[0] + targ_bits[1]) as f64) as i32;

    if move_bits > MAX_BITS - targ_bits[0] {
        move_bits = MAX_BITS - targ_bits[0];
    }
    if move_bits < 0 {
        move_bits = 0;
    }

    if targ_bits[1] >= 125 {
        // dont reduce side channel below 125 bits
        if targ_bits[1] - move_bits > 125 {
            // if mid channel already has 2x more than average, dont bother
            // mean_bits = bits per granule (for both channels)
            if targ_bits[0] < mean_bits {
                targ_bits[0] += move_bits;
            }
            targ_bits[1] -= move_bits;
        } else {
            targ_bits[0] += targ_bits[1] - 125;
            targ_bits[1] = 125;
        }
    }

    move_bits = targ_bits[0] + targ_bits[1];
    if move_bits > max_bits {
        targ_bits[0] = (max_bits * targ_bits[0]) / move_bits;
        targ_bits[1] = (max_bits * targ_bits[1]) / move_bits;
    }
}

/// Calculate the allowed distortion for each scalefactor band of a short
/// block, as determined by the psychoacoustic model:
/// xmin(sb) = ratio(sb) * en(sb) / bw(sb). Writes `l3_xmin.s` and returns the
/// number of sfb's with energy > ATH.
///
/// Ported from `calc_xmin_short()` in quantize_pvt.c. `ath` holds upstream's
/// `RW.ATH.adjust`.
pub fn calc_xmin_short(
    ro: &Ro,
    ath: &RwAth,
    xr: &[f32; 576],
    ratio: &IiiPsyRatio,
    l3_xmin: &mut IiiPsyXmin,
    masking_lower: f32,
) -> i32 {
    let mut ath_over = 0;

    // j walks through xr and stops at ixend; the windows from there on have
    // no energy, but are still divided by the full band width.
    let mut j: i32 = 0;
    for sfb in 0..SBMAX_S {
        let start = ro.scalefac_band.s[sfb];
        let end = ro.scalefac_band.s[sfb + 1];
        let bw = end - start;
        for b in 0..3 {
            let mut en0: f32 = 0.0;
            let mut l = start;
            while l < end && j < ro.ixend {
                let mut ener = xr[j as usize];
                j += 1;
                ener = ener * ener;
                en0 += ener;
                l += 1;
            }
            en0 /= bw as f32;

            let mut xmin = ratio.en.s[sfb][b];
            if xmin > 0.0 {
                xmin = en0 * ratio.thm.s[sfb][b] * masking_lower / xmin;
            }
            let ath_s = ath.adjust * ro.ath.s[sfb];
            xmin = if ath_s > xmin { ath_s } else { xmin };
            l3_xmin.s[sfb][b] = xmin * bw as f32;

            if en0 > ath_s {
                ath_over += 1;
            }
        }
    }

    for sfb in 0..SBMAX_S {
        for b in 1..3 {
            let xmin = (l3_xmin.s[sfb][b] as f64 * (1.0 - ro.decay as f64)
                + (l3_xmin.s[sfb][b - 1] * ro.decay) as f64) as f32;
            if l3_xmin.s[sfb][b] < xmin {
                l3_xmin.s[sfb][b] = xmin;
            }
        }
    }
    ath_over
}

/// Calculate the allowed distortion for each scalefactor band of a long
/// block. Writes `l3_xmin.l` and returns the number of sfb's with energy >
/// ATH.
///
/// Ported from `calc_xmin_long()` in quantize_pvt.c. `ath` holds upstream's
/// `RW.ATH.adjust`.
pub fn calc_xmin_long(
    ro: &Ro,
    ath: &RwAth,
    xr: &[f32; 576],
    ratio: &IiiPsyRatio,
    l3_xmin: &mut IiiPsyXmin,
    masking_lower: f32,
) -> i32 {
    let mut ath_over = 0;
    for sfb in 0..SBMAX_L {
        let start = ro.scalefac_band.l[sfb];
        let mut end = ro.scalefac_band.l[sfb + 1];
        let bw = end - start;

        if end > ro.ixend {
            end = ro.ixend;
        }
        let mut en0: f32 = 0.0;
        for i in start..end {
            let ener = xr[i as usize] * xr[i as usize];
            en0 += ener;
        }
        en0 /= bw as f32;

        let ath_l = ath.adjust * ro.ath.l[sfb];
        let mut xmin = ratio.en.l[sfb];
        if xmin > 0.0 {
            xmin = en0 * ratio.thm.l[sfb] * masking_lower / xmin;
            xmin = if ath_l > xmin { ath_l } else { xmin };
        } else {
            xmin = ath_l;
        }
        l3_xmin.l[sfb] = xmin * bw as f32;
        if en0 > ath_l {
            ath_over += 1;
        }
    }
    ath_over
}

/// `qfloat` in quantize_pvt.c: a product of floats kept as the sum of their
/// biased exponents and the product of their mantissas, so that it cannot
/// overflow.
struct QFloat {
    exponent: i32,
    mantissa: f32,
}

impl QFloat {
    const ONE: Self = Self {
        exponent: 0,
        mantissa: 1.0,
    };

    /// Multiplies by `noise`. The bias of 127 per factor stays in the
    /// exponent: every sum that is compared holds the same number of them.
    #[inline]
    fn mul(&mut self, noise: f32) {
        let itmp = noise.to_bits();
        self.exponent = self.exponent.wrapping_add((itmp >> 23) as i32);
        self.mantissa *= f32::from_bits((itmp & ((1 << 23) - 1)) | (127 << 23));
    }

    /// The value as an unsigned integer for comparisons.
    ///
    /// Upstream wants to compare numbers of the form 2^a * b (a: exponent,
    /// b: mantissa), which would overflow as they are; the original code took
    /// their logarithm. With a and b computed apart no logarithm is needed:
    /// a is at most 255 * max_index, for which 13 bits are enough, so with b
    /// cut to 19 bits the two can be compared in the form a|b.
    #[inline]
    fn pack(&self) -> u32 {
        let imantissa = self.mantissa.to_bits();
        ((self.exponent as u32).wrapping_add(imantissa >> 23) << 19)
            | ((imantissa & ((1 << 23) - 1)) >> 4)
    }
}

/// Computes the quantization noise of each scalefactor band of a long block
/// relative to the allowed noise (`xfsf.l`), and sums it up. `max_index` is
/// the number of bands to look at, 21 or 22.
///
/// Ported from `calc_noise_long_C()` in quantize_pvt.c.
#[allow(clippy::too_many_arguments)]
pub fn calc_noise_long_c(
    ro: &Ro,
    max_index: i32,
    xr: &[f32; 576],
    ix: &[i32; 576],
    cod_info: &GrInfo,
    l3_xmin: &IiiPsyXmin,
    scalefac: &IiiScalefac,
    xfsf: &mut IiiPsyXmin,
) -> CalcNoiseResult {
    let mut qtot_noise = QFloat::ONE;
    let mut qover_noise = QFloat::ONE;
    let mut over = 0;
    let max_index = max_index as usize;
    debug_assert!(max_index == 21 || max_index == 22);

    let mut sfb = 0;
    while sfb < max_index {
        let start = ro.scalefac_band.l[sfb];
        if start >= ro.ixend {
            break;
        }
        let mut end = ro.scalefac_band.l[sfb + 1];
        if end > ro.ixend {
            end = ro.ixend;
        }

        let mut s = scalefac.l[sfb];
        if cod_info.preflag != 0 {
            s += PRETAB[sfb];
        }
        debug_assert!(0 <= cod_info.scalefac_scale && cod_info.scalefac_scale <= 1);
        s = cod_info.global_gain - (s << (cod_info.scalefac_scale + 1));
        let step = pow20(ro, s);
        let mut sum: f32 = 0.0;

        // Upstream walks through xr and ix with pointers; the bands follow
        // each other from 0 on, so the pointers are at `start` here.
        let band = start as usize..end as usize;
        for (&x, &i) in xr[band.clone()].iter().zip(&ix[band]) {
            let temp = x - ro.pow43[i as usize] * step;
            sum += temp * temp;
        }

        let noise = sum / l3_xmin.l[sfb];
        xfsf.l[sfb] = noise;
        qtot_noise.mul(noise);
        if noise > 1.0 {
            over += 1;
            qover_noise.mul(noise);
        }
        sfb += 1;
    }

    for x in &mut xfsf.l[sfb..max_index] {
        *x = 0.0;
    }
    CalcNoiseResult {
        over_count: over,
        tot_noise: qtot_noise.pack(),
        over_noise: qover_noise.pack(),
    }
}

/// Computes the quantization noise of each window of each scalefactor band
/// of a short block relative to the allowed noise (`xfsf.s`), and sums it up.
/// `max_index` is the number of bands to look at, 12 or 13.
///
/// Ported from `calc_noise_short()` in quantize_pvt.c.
#[allow(clippy::too_many_arguments)]
pub fn calc_noise_short(
    ro: &Ro,
    max_index: i32,
    xr: &[f32; 576],
    ix: &[i32; 576],
    cod_info: &GrInfo,
    l3_xmin: &IiiPsyXmin,
    scalefac: &IiiScalefac,
    xfsf: &mut IiiPsyXmin,
) -> CalcNoiseResult {
    let mut qtot_noise = QFloat::ONE;
    let mut qover_noise = QFloat::ONE;
    let mut over = 0;
    let max_index = max_index as usize;

    // 36 or 39 factors go into the sums, so one bit less for the mantissa
    // might be better, but upstream expects this to be all right.
    let mut j: i32 = 0;
    let mut sfb = 0;
    while sfb < max_index {
        let start = ro.scalefac_band.s[sfb];
        if start * 3 >= ro.ixend {
            break;
        }
        let end = ro.scalefac_band.s[sfb + 1];
        for i in 0..3 {
            let mut s = (scalefac.s[sfb][i] << (cod_info.scalefac_scale + 1))
                + cod_info.subblock_gain[i] * 8;
            s = cod_info.global_gain - s;

            let step = pow20(ro, s);
            let mut sum: f32 = 0.0;
            let mut l = start;
            while l < end && j < ro.ixend {
                let temp = ro.pow43[ix[j as usize] as usize] * step - xr[j as usize];
                j += 1;
                sum += temp * temp;
                l += 1;
            }
            let noise = sum / l3_xmin.s[sfb][i];
            xfsf.s[sfb][i] = noise;
            qtot_noise.mul(noise);
            if noise > 1.0 {
                over += 1;
                qover_noise.mul(noise);
            }
        }
        sfb += 1;
    }

    for x in &mut xfsf.s[sfb..max_index] {
        *x = [0.0; 3];
    }
    CalcNoiseResult {
        over_count: over,
        tot_noise: qtot_noise.pack(),
        over_noise: qover_noise.pack(),
    }
}

#[cfg(all(test, feature = "upstream-compare"))]
pub(crate) mod upstream_compare;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::IXMAX_VAL;
    use crate::tables::SF_BAND_INDEX;

    fn test_ro() -> Ro {
        let mut ro = Ro::zeroed();
        ro.version = 1;
        ro.mode_gr = 2;
        ro.channels_out = 2;
        ro.ixend = 576;
        ro.out_samplerate = 44100;
        ro.scalefac_band = SF_BAND_INDEX[3];
        iteration_init(&mut ro);
        ro
    }

    #[test]
    fn tables_hold_the_powers() {
        let ro = test_ro();
        assert_eq!(ro.pow43[0], 0.0);
        assert_eq!(ro.pow43[1], 1.0);
        assert_eq!(ro.pow43[8], 16.0);
        assert_eq!(ro.pow20[210], 1.0);
        assert_eq!(ro.pow20[214], 2.0);
        assert_eq!(ro.ipow20[210], 1.0);
        assert_eq!(ro.ipow20[226], 0.125);
        // Outside the tables the helpers continue them.
        assert_eq!(pow20(&ro, 329), ro.pow20[329]);
        assert_eq!(pow20(&ro, -2), 2.0f32.powi(-53));
        assert_eq!(pow20(&ro, 330), 2.0f32.powi(30));
        assert_eq!(ipow20(&ro, 0), ro.ipow20[0]);
        assert_eq!(ipow20(&ro, 338), 2.0f32.powi(-24));
        // The ATH of every band is a positive energy.
        assert!(
            ro.ath
                .l
                .iter()
                .chain(&ro.ath.s)
                .all(|&a| a > 0.0 && a < 1.0)
        );
    }

    #[test]
    fn reduce_side_moves_bits_to_the_mid_channel() {
        // No side energy: a third of the average goes to the mid channel.
        let mut t = [1000, 1000];
        reduce_side(&mut t, 0.0, 4000, 4095);
        assert_eq!(t, [1330, 670]);
        // Uncorrelated channels: nothing moves.
        let mut t = [1000, 1000];
        reduce_side(&mut t, 0.5, 4000, 4095);
        assert_eq!(t, [1000, 1000]);
        // The side channel keeps 125 bits.
        let mut t = [300, 200];
        reduce_side(&mut t, 0.0, 4000, 4095);
        assert_eq!(t, [375, 125]);
        // A mid channel above the average takes no more, but the side
        // channel still gives its bits away.
        let mut t = [1000, 1000];
        reduce_side(&mut t, 0.0, 900, 4095);
        assert_eq!(t, [1000, 670]);
        // Scaled down to max_bits.
        let mut t = [3000, 3000];
        reduce_side(&mut t, 0.5, 4000, 3000);
        assert_eq!(t, [1500, 1500]);
    }

    #[test]
    fn on_pe_adds_bits_for_high_entropy() {
        let ro = test_ro();
        let mut rw = RwQuant::new();
        rw.resv_size = 2000;
        rw.resv_max = 4088;
        let mut tt = [[GrInfo::ZERO; 2]; 2];
        let mut targ = [0; 2];
        // tbits = 1000 - 100, extra_bits = 2000.
        let max = on_pe(&ro, &rw, &[[750.0, 2150.0]; 2], &tt, &mut targ, 1000, 0);
        assert_eq!(max, 2900);
        // add_bits: 0 and (2150 - 750) / 1.4 = 1000, cut to .75 * mean_bits.
        assert_eq!(targ, [450, 450 + 750]);
        // A short block gets at least mean_bits / 4 more.
        tt[1][0].block_type = SHORT_TYPE;
        let max = on_pe(&ro, &rw, &[[0.0, 0.0]; 2], &tt, &mut targ, 1000, 1);
        assert_eq!(max, 2900);
        assert_eq!(targ, [450 + 250, 450]);
        // More wanted than the reservoir gives: shared out in proportion.
        rw.resv_size = 600;
        let max = on_pe(&ro, &rw, &[[2150.0, 2150.0]; 2], &tt, &mut targ, 1000, 0);
        assert_eq!(max, 1500);
        assert_eq!(targ, [450 + 300, 450 + 300]);
    }

    #[test]
    fn noise_sums_order_like_the_products() {
        // The packed value must order products of noise values, also where a
        // plain float product would overflow or underflow.
        let pack = |values: &[f32]| {
            let mut q = QFloat::ONE;
            for &v in values {
                q.mul(v);
            }
            q.pack()
        };
        assert!(pack(&[1.5, 2.0]) < pack(&[1.5, 2.5]));
        assert!(pack(&[1e30, 1e30]) < pack(&[1e30, 2e30]));
        assert!(pack(&[1e-30, 1e-30]) < pack(&[1e-30, 2e-30]));
        assert!(pack(&[0.0, 5.0]) < pack(&[1e-30, 5.0]));
        assert_eq!(pack(&[4.0, 0.25]), pack(&[1.0, 1.0]));
    }

    #[test]
    fn calc_noise_long_counts_distorted_bands() {
        let ro = test_ro();
        let mut xr = [0.0f32; 576];
        let mut ix = [0i32; 576];
        // Band 0 (lines 0..4) is quantized exactly, band 1 (lines 4..8) is
        // off by 1 in every line.
        for l in 0..4 {
            ix[l] = 2;
            xr[l] = ro.pow43[2];
        }
        for l in 4..8 {
            ix[l] = 1;
            xr[l] = 2.0;
        }
        let mut cod_info = GrInfo::ZERO;
        cod_info.global_gain = 210;
        let mut l3_xmin = IiiPsyXmin::ZERO;
        l3_xmin.l.fill(1.0);
        l3_xmin.l[1] = 2.0;
        let scalefac = IiiScalefac::ZERO;
        let mut xfsf = IiiPsyXmin::ZERO;
        xfsf.l.fill(-1.0);
        let res = calc_noise_long_c(&ro, 21, &xr, &ix, &cod_info, &l3_xmin, &scalefac, &mut xfsf);
        assert_eq!(res.over_count, 1);
        assert_eq!(xfsf.l[0], 0.0);
        assert_eq!(xfsf.l[1], 2.0);
        assert!(xfsf.l[2..21].iter().all(|&x| x == 0.0));
        assert_eq!(xfsf.l[21], -1.0);

        // With a scalefactor of 2 the step of band 1 is 2^(-4/4): the noise
        // becomes 4 * (2 - 0.5)^2 / 2.
        let mut scalefac = IiiScalefac::ZERO;
        scalefac.l[1] = 2;
        let res2 = calc_noise_long_c(&ro, 22, &xr, &ix, &cod_info, &l3_xmin, &scalefac, &mut xfsf);
        assert_eq!(res2.over_count, 1);
        assert_eq!(xfsf.l[1], 4.5);
        assert_eq!(xfsf.l[21], 0.0);
        assert!(res2.over_noise > res.over_noise);
        assert!(res2.tot_noise > res.tot_noise);
    }

    /// The versions of `calc_noise_long` for AVX2 and AVX-512 that this CPU
    /// can run.
    fn calc_noise_long_avx_versions() -> Vec<(&'static str, CalcNoiseFn)> {
        let mut versions: Vec<(&'static str, CalcNoiseFn)> = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                versions.push(("AVX2", avx::calc_noise_long_avx2));
            }
            if is_x86_feature_detected!("avx512f") {
                versions.push(("AVX-512", avx::calc_noise_long_avx512));
            }
        }
        versions
    }

    /// One call of `calc_noise_long`.
    struct NoiseInput {
        ro: Ro,
        max_index: i32,
        xr: [f32; 576],
        ix: [i32; 576],
        cod_info: GrInfo,
        l3_xmin: IiiPsyXmin,
        scalefac: IiiScalefac,
    }

    /// The step of the quantizer in band `sfb`, as `calc_noise_long`
    /// computes it.
    fn band_step(ro: &Ro, cod_info: &GrInfo, scalefac: &IiiScalefac, sfb: usize) -> f32 {
        let mut s = scalefac.l[sfb];
        if cod_info.preflag != 0 {
            s += PRETAB[sfb];
        }
        pow20(
            ro,
            cod_info.global_gain - (s << (cod_info.scalefac_scale + 1)),
        )
    }

    /// Calls of `calc_noise_long` as the quantizer makes them: spectra
    /// quantized with a step that leaves errors around the allowed noise,
    /// for several sample rates (band tables), values of `RO.ixend`, gains
    /// and scalefactors; the last ones with values that fill the table of
    /// powers.
    fn noise_inputs() -> Vec<NoiseInput> {
        let mut seed = 0x7F4A_7C15u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut inputs = Vec::new();
        for round in 0..96 {
            let mut ro = test_ro();
            ro.scalefac_band = SF_BAND_INDEX[[3, 4, 5, 0, 1, 2][round % 6]];
            ro.ixend = [576, 408, 304, 120, 8, 571][round / 6 % 6];
            let mut cod_info = GrInfo::ZERO;
            cod_info.global_gain = 120 + (next() % 100) as i32;
            cod_info.preflag = (round % 5 == 1) as i32;
            cod_info.scalefac_scale = (round % 7 == 2) as i32;
            let mut scalefac = IiiScalefac::ZERO;
            for s in scalefac.l.iter_mut() {
                *s = (next() % 5) as i32;
            }
            let largest = if round >= 90 {
                IXMAX_VAL as u32 + 1
            } else {
                40
            };
            let mut l3_xmin = IiiPsyXmin::ZERO;
            let mut xr = [0.0f32; 576];
            let mut ix = [0i32; 576];
            for sfb in 0..22 {
                let step = band_step(&ro, &cod_info, &scalefac, sfb);
                let band = ro.scalefac_band.l[sfb] as usize..ro.scalefac_band.l[sfb + 1] as usize;
                for l in band.clone() {
                    ix[l] = match next() % 8 {
                        0 => 0,
                        1 => (next() % 2) as i32,
                        _ => (next() % largest) as i32,
                    };
                    // the value the decoder gives, and an error of up to
                    // one step of the quantizer
                    let error = (next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
                    let width = ro.pow43[ix[l] as usize + 1] - ro.pow43[ix[l] as usize];
                    xr[l] = (ro.pow43[ix[l] as usize] + error * width).max(0.0) * step;
                }
                // around the noise of the band
                let width = step * 1.5;
                let scale = [0.03f32, 0.3, 3.0][next() as usize % 3];
                l3_xmin.l[sfb] = width * width * band.len() as f32 * scale;
            }
            inputs.push(NoiseInput {
                ro,
                max_index: 21 + (round % 2) as i32,
                xr,
                ix,
                cod_info,
                l3_xmin,
                scalefac,
            });
        }
        inputs
    }

    /// The sums the C version makes of the noise of the bands.
    fn noise_summary(xfsf: &[f32]) -> CalcNoiseResult {
        let mut qtot_noise = QFloat::ONE;
        let mut qover_noise = QFloat::ONE;
        let mut over = 0;
        for &noise in xfsf {
            qtot_noise.mul(noise);
            if noise > 1.0 {
                over += 1;
                qover_noise.mul(noise);
            }
        }
        CalcNoiseResult {
            over_count: over,
            tot_noise: qtot_noise.pack(),
            over_noise: qover_noise.pack(),
        }
    }

    /// The versions for AVX2 and AVX-512 add the squared errors of a band
    /// up in another order; nothing else differs from the C version.
    #[test]
    fn calc_noise_long_avx_stays_close_to_c() {
        const BOUND: f32 = 2e-6;
        for (name, calc_noise_long) in calc_noise_long_avx_versions() {
            let mut largest = 0.0f32;
            let mut over = 0;
            for (n, input) in noise_inputs().iter().enumerate() {
                let NoiseInput {
                    ro,
                    max_index,
                    xr,
                    ix,
                    cod_info,
                    l3_xmin,
                    scalefac,
                } = input;
                let mut want = IiiPsyXmin::ZERO;
                want.l.fill(-1.0);
                want.s.fill([-1.0; 3]);
                let mut got = IiiPsyXmin::ZERO;
                got.l.fill(-1.0);
                got.s.fill([-1.0; 3]);
                let want_res = calc_noise_long_c(
                    ro, *max_index, xr, ix, cod_info, l3_xmin, scalefac, &mut want,
                );
                let got_res = calc_noise_long(
                    ro, *max_index, xr, ix, cod_info, l3_xmin, scalefac, &mut got,
                );

                // The bands up to `RO.ixend` hold the noise, the rest of the
                // `max_index` bands zeros, and nothing else is written.
                let bands = (0..*max_index as usize)
                    .take_while(|&sfb| ro.scalefac_band.l[sfb] < ro.ixend)
                    .count();
                for sfb in 0..22 {
                    let (g, w) = (got.l[sfb], want.l[sfb]);
                    if sfb < bands {
                        let error = (g - w).abs() / w.abs().max(f32::MIN_POSITIVE);
                        assert!(
                            g == w || error <= BOUND,
                            "{name}: input {n}, band {sfb}: {g:e}, C {w:e}"
                        );
                        largest = largest.max(if g == w { 0.0 } else { error });
                    } else {
                        assert_eq!(g.to_bits(), w.to_bits(), "{name}: input {n}, band {sfb}");
                    }
                }
                assert_eq!(got.s, want.s, "{name}: input {n}");

                // The sums are those of the C version for this noise.
                let summary = noise_summary(&got.l[..bands]);
                assert_eq!(got_res.over_count, summary.over_count, "{name}: input {n}");
                assert_eq!(got_res.tot_noise, summary.tot_noise, "{name}: input {n}");
                assert_eq!(got_res.over_noise, summary.over_noise, "{name}: input {n}");
                // No band of these inputs is so close to its allowed noise
                // that the order of the sum decides on which side it is.
                assert_eq!(got_res.over_count, want_res.over_count, "{name}: input {n}");
                over += got_res.over_count;
            }
            eprintln!("calc_noise_long {name}: largest relative error of the noise {largest:e}");
            // The inputs hold bands on both sides of the allowed noise.
            assert!(over > 100, "{name}: {over} bands over");
        }
    }

    /// One line per band, and one band only: sums with a single term have
    /// no order, so the results are those of the C version.
    #[test]
    fn calc_noise_long_avx_gives_the_bits_of_c_for_single_lines() {
        for (name, calc_noise_long) in calc_noise_long_avx_versions() {
            for input in noise_inputs() {
                let NoiseInput {
                    mut ro,
                    max_index,
                    mut xr,
                    ix,
                    cod_info,
                    l3_xmin,
                    scalefac,
                } = input;
                // every band but its first line holds exact values
                for sfb in 0..22 {
                    let step = band_step(&ro, &cod_info, &scalefac, sfb);
                    let band =
                        ro.scalefac_band.l[sfb] as usize..ro.scalefac_band.l[sfb + 1] as usize;
                    for l in band.skip(1) {
                        xr[l] = ro.pow43[ix[l] as usize] * step;
                    }
                }
                for ixend in [ro.ixend, 1] {
                    ro.ixend = ixend;
                    let mut want = IiiPsyXmin::ZERO;
                    let mut got = IiiPsyXmin::ZERO;
                    let want_res = calc_noise_long_c(
                        &ro, max_index, &xr, &ix, &cod_info, &l3_xmin, &scalefac, &mut want,
                    );
                    let got_res = calc_noise_long(
                        &ro, max_index, &xr, &ix, &cod_info, &l3_xmin, &scalefac, &mut got,
                    );
                    for sfb in 0..22 {
                        assert_eq!(got.l[sfb].to_bits(), want.l[sfb].to_bits(), "{name}");
                    }
                    assert_eq!(got_res.over_count, want_res.over_count, "{name}");
                    assert_eq!(got_res.tot_noise, want_res.tot_noise, "{name}");
                    assert_eq!(got_res.over_noise, want_res.over_noise, "{name}");
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_calc_noise_long() {
        let mut versions: Vec<(&str, CalcNoiseFn)> = vec![("scalar", calc_noise_long_c)];
        versions.extend(calc_noise_long_avx_versions());
        // whole spectra with the bands of 44.1, 48 and 32 kHz
        let inputs: Vec<NoiseInput> = noise_inputs()
            .into_iter()
            .filter(|input| input.ro.ixend == 576)
            .take(3)
            .collect();
        assert_eq!(inputs.len(), 3);
        let mut xfsf = IiiPsyXmin::ZERO;
        println!("calc_noise_long, 576 values in 21 or 22 bands: ns per call");
        for (name, calc_noise_long) in versions {
            let ns = crate::takehiro::bench::ns_per_call(|| {
                for input in &inputs {
                    black_box(calc_noise_long(
                        black_box(&input.ro),
                        input.max_index,
                        black_box(&input.xr),
                        black_box(&input.ix),
                        &input.cod_info,
                        &input.l3_xmin,
                        &input.scalefac,
                        &mut xfsf,
                    ));
                }
            });
            println!("  {name:8} {:8.1}", ns / inputs.len() as f64);
        }
    }

    #[test]
    fn setup_calc_noise_long_follows_the_avx_bits() {
        use crate::api::{
            MU_T_AVX512, MU_T_AVX512BW, MU_T_AVX512VL, MU_T_MMX, MU_T_SSE, MU_T_SSE2,
        };
        let scalar: CalcNoiseFn = calc_noise_long_c;
        let avx2: CalcNoiseFn = avx::calc_noise_long_avx2;
        let avx512: CalcNoiseFn = avx::calc_noise_long_avx512;
        let sse = MU_T_MMX | MU_T_SSE | MU_T_SSE2;
        let mut ro = Ro::zeroed();
        for (unit, want) in [
            (sse | MU_T_AVX2 | MU_T_AVX512, avx512),
            (sse | MU_T_AVX2 | MU_T_AVX512F, avx512),
            // AVX-512 subsets without AVX-512F do not make an AVX-512 unit
            (sse | MU_T_AVX2 | MU_T_AVX512VL | MU_T_AVX512BW, avx2),
            (sse | MU_T_AVX2, avx2),
            // without the AVX bits the C version, as upstream runs it
            (sse, scalar),
            (MU_T_MMX | MU_T_SSE, scalar),
            (MU_T_MMX, scalar),
            (0, scalar),
        ] {
            setup_calc_noise_long(&mut ro, unit);
            assert!(
                std::ptr::fn_addr_eq(ro.fns.noise.calc_noise_long, want),
                "unit {unit:#x}"
            );
        }
    }

    #[test]
    fn calc_noise_stops_at_ixend() {
        let mut ro = test_ro();
        ro.ixend = 100;
        let xr = [1.0f32; 576];
        let ix = [0i32; 576];
        let mut cod_info = GrInfo::ZERO;
        cod_info.global_gain = 210;
        let mut l3_xmin = IiiPsyXmin::ZERO;
        l3_xmin.l.fill(1.0);
        l3_xmin.s.fill([1.0; 3]);
        let scalefac = IiiScalefac::ZERO;
        let mut xfsf = IiiPsyXmin::ZERO;
        xfsf.l.fill(-1.0);
        xfsf.s.fill([-1.0; 3]);

        // Long bands start at 90 and 110: the band from 90 holds 10 lines.
        calc_noise_long_c(&ro, 21, &xr, &ix, &cod_info, &l3_xmin, &scalefac, &mut xfsf);
        assert_eq!(xfsf.l[12], 16.0);
        assert_eq!(xfsf.l[13], 10.0);
        assert!(xfsf.l[14..21].iter().all(|&x| x == 0.0));

        // Short bands: the six bands below line 30 hold 3 * 30 = 90 lines.
        // The band from 30 has 10 lines per window: its first window takes
        // the lines up to 100, and its other windows find none left.
        let res = calc_noise_short(&ro, 12, &xr, &ix, &cod_info, &l3_xmin, &scalefac, &mut xfsf);
        assert_eq!(xfsf.s[0], [4.0; 3]);
        assert_eq!(xfsf.s[5], [8.0; 3]);
        assert_eq!(xfsf.s[6], [10.0, 0.0, 0.0]);
        assert_eq!(xfsf.s[7], [0.0; 3]);
        assert_eq!(xfsf.s[11], [0.0; 3]);
        assert_eq!(xfsf.s[12], [-1.0; 3]);
        assert_eq!(res.over_count, 3 * 6 + 1);
    }
}
