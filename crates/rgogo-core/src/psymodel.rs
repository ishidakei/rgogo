/*
 *	psymodel.c
 *
 *	Copyright (c) 1999 Mark Taylor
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

//! The psychoacoustic model, ported from `engine/psymodel.c`.
//!
//! This routine computes the psycho acoustics, delayed by one granule.
//!
//! Input: the FFT of a buffer of PCM data (1024 samples). This window should
//! be centered over the 576 sample granule window. The routine will compute
//! the psycho acoustics for this granule, but return the psycho acoustics
//! computed for the *previous* granule. This is because the block type of
//! the previous granule can only be determined after we have computed the
//! psycho acoustics for the following granule.
//!
//! Output: maskings and energies for each scalefactor band, block type, PE,
//! and some correlation measures. The PE is used by CBR modes to determine if
//! extra bits from the bit reservoir should be used. The correlation measures
//! are used to determine mid/side or regular stereo.
//!
//! Notation:
//!
//! * barks: a non-linear frequency scale. Mapping from frequency to barks is
//!   given by `freq2bark()`.
//! * scalefactor bands: the spectrum (frequencies) are broken into SBMAX
//!   "scalefactor bands". These bands are determined by the MPEG ISO spec. In
//!   the noise shaping/quantization code, we allocate bits among the
//!   partition bands to achieve the best possible quality.
//! * partition bands: the spectrum is also broken into about 64 "partition
//!   bands". Each partition band is about .34 barks wide. There are about 2-5
//!   partition bands for each scalefactor band.
//!
//! LAME computes all psycho acoustic information for each partition band.
//! Then at the end of the computations, this information is mapped to
//! scalefactor bands. The energy in each scalefactor band is taken as the sum
//! of the energy in all partition bands which overlap the scalefactor band.
//! The maskings can be computed in the same way (and thus represent the
//! average masking in that band) or by taking the minimum value multiplied by
//! the number of partition bands used (which represents a minimum masking in
//! that band).
//!
//! The general outline is as follows:
//!
//! 1. compute the energy in each partition band
//! 2. compute the tonality in each partition band
//! 3. compute the strength of each partition band "masker"
//! 4. compute the masking (via the spreading function applied to each masker)
//! 5. modifications for mid/side masking
//!
//! Each partition band is considered a "masker". The strength of the i'th
//! masker in band j is given by `s3(bark(i)-bark(j))*strength(i)`. The
//! strength of the masker is a function of the energy and tonality. The more
//! tonal, the less masking. LAME uses a simple linear formula (controlled by
//! NMT and TMN) which says the strength is given by the energy divided by a
//! linear function of the tonality.
//!
//! `s3()` is the "spreading function". It is given by a formula determined
//! via listening tests. The total masking in the j'th partition band is the
//! sum over all maskings i. It is thus given by the convolution of the
//! strength with `s3()`. It is normalized so that `s3 o 1 = 1`.
//!
//! The most critical part is step 2, computing the tonality of each partition
//! band. It is based on the ISO spec, and measures how predictable the signal
//! is over time. The more predictable, the more tonal.
//!
//! Finally, in step 5, the maskings for the mid and side channel are possibly
//! increased. Under certain circumstances, noise in the mid & side channels
//! is assumed to also be masked by strong maskers in the L or R channels.

// The loops index several arrays by band, line or channel number, as
// upstream's do; iterators would hide the correspondence.
#![allow(clippy::needless_range_loop)]

use crate::state::{
    Abr, BLKSIZE, BLKSIZE_S, CBANDS, HBLKSIZE, HBLKSIZE_S, IiiPsyRatio, JOINT_STEREO, NORM_TYPE,
    Ro, RwPsy, SBMAX_L, SBMAX_S, SHORT_TYPE, START_TYPE, STOP_TYPE, TONALITY_TBL_NUM, ThreadData,
};
use crate::util::{ath_formula, freq2bark, pow};

/// Size of each partition band, in barks.
const DELBARK: f64 = 0.34;

/// `LN_TO_LOG10`: `M_LN10 / 10`.
const LN_TO_LOG10: f64 = core::f64::consts::LN_10 / 10.0;
/// `LOG10` of psymodel.c.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const LOG10: f64 = 2.30258509299404568402;

/*
 * The constants PI, SQRT2 and LOG_E_2 below, and the functions min_f and
 * max_f further down, are ported from engine/common.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `PI` of common.h.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const PI: f64 = 3.14159265358979323846;
/// `SQRT2` of common.h.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const SQRT2: f64 = 1.4142135623730950488;
/// `LOG_E_2` of common.h: log(2).
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const LOG_E_2: f64 = 0.693147180559945309;

// Tonality to masking strength, with the ISO values CONV1 = -.299 and
// CONV2 = -.43, and the AAC values TMN = 18 and NMT = 6 (which result in
// more masking than the MP3 values):
// tonality = -0.299 - .43*log(ctb/ecb);
// tonality = 0: use NMT (lots of masking)
// tonality = 1: use TMN (little masking)
/// exp((1-CONV1)/CONV2)
#[allow(clippy::excessive_precision)]
const LIMIT_L: f64 = 0.048755842987912974;
/// exp((0-CONV1)/CONV2)
#[allow(clippy::excessive_precision)]
const LIMIT_U: f64 = 0.498900382609471840;
/// exp(-LN_TO_LOG10 * TMN)
#[allow(clippy::excessive_precision)]
const LIMIT_L_VAL: f64 = 0.015848931924441274;
/// exp(-LN_TO_LOG10 * NMT)
#[allow(clippy::excessive_precision)]
const LIMIT_U_VAL: f64 = 0.251188643150060620;
#[allow(clippy::excessive_precision)]
const COEFF1: f64 = 0.573852132673794870;
#[allow(clippy::excessive_precision)]
const COEFF2: f64 = 1.188133907988000000;
/// `tonalityTblNum / (LIMIT_U - LIMIT_L)`: table steps per unit of ctb/ecb.
const TONALITY_SCALE: f64 = TONALITY_TBL_NUM as f64 / (LIMIT_U - LIMIT_L);

/// `cw_lower_index`: the spectral lines below it get their unpredictability
/// from the long FFTs of three granules, the lines from it on from the three
/// short FFTs of one granule.
const CW_LOWER_INDEX: usize = 6;

/// Long block pre-echo control: limits relative to the two previous granules.
const RPELEV: f32 = 2.0;
const RPELEV2: f32 = 16.0;

/// Length of one row of `energy_s`: `float energy_s[3][HBLKSIZE_s*4]`.
const ENERGY_S_ROW: usize = HBLKSIZE_S * 4;

/// `Min(A, B)` of common.h with its NaN behaviour: `A < B ? A : B`.
#[inline(always)]
fn min_f(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// `Max(A, B)` of common.h with its NaN behaviour: `A > B ? A : B`.
#[inline(always)]
fn max_f(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `convolute_energy`.
pub type ConvoluteEnergyFn = fn(
    ro: &Ro,
    type_flag: bool,
    eb: &[f32; CBANDS],
    cb: &[f32; CBANDS],
    thr: &mut [f32; CBANDS],
    nb_12: &mut [f32; CBANDS * 2],
);
/// `inner_psy_sub3`: `eb`, `cb` and `thr` hold `CBANDS * 4` values each.
pub type InnerPsySub3Fn = fn(ro: &Ro, psy: &mut RwPsy, eb: &[f32], cb: &[f32], thr: &mut [f32]);

/// The dispatched functions of psymodel.c (upstream's function pointers of
/// `vfta.h`, set by `setup_convolute_energy()` and `setup_inner_psy_ch4()`).
#[derive(Clone, Copy)]
pub struct Fns {
    pub convolute_energy: ConvoluteEnergyFn,
    pub inner_psy_sub1: fn(tl: &mut ThreadData, psy: &mut RwPsy),
    pub inner_psy_sub2: fn(tl: &mut ThreadData),
    pub inner_psy_sub3: InnerPsySub3Fn,
    pub inner_psy_sub4: fn(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy),
    pub inner_psy_sub5: fn(ro: &Ro, tl: &mut ThreadData, psy: &mut RwPsy),
    pub inner_psy_sub6: fn(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy),
}

impl Fns {
    /// What `setup_convolute_energy()` and `setup_inner_psy_ch4()` choose
    /// when the CPU has no extension.
    pub fn scalar() -> Self {
        Self {
            convolute_energy: convolute_energy_c,
            inner_psy_sub1: inner_psy_sub1_c,
            inner_psy_sub2: inner_psy_sub2_c,
            inner_psy_sub3: inner_psy_sub3_c,
            inner_psy_sub4: inner_psy_sub4_c,
            inner_psy_sub5: inner_psy_sub5_c,
            inner_psy_sub6: inner_psy_sub6_c,
        }
    }
}

/// Ported from `setup_convolute_energy()` in psymodel.c.
///
/// rgogo's AVX-512 and AVX2 versions, which upstream does not have, come
/// before upstream's choice.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(unused_variables)
)]
pub fn setup_convolute_energy(ro: &mut Ro, unit: u32) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if unit & avx::AVX512_UNIT == avx::AVX512_UNIT {
        ro.fns.psy.convolute_energy = avx::convolute_energy_avx512;
        return;
    } else if unit & avx::AVX2_UNIT == avx::AVX2_UNIT {
        ro.fns.psy.convolute_energy = avx::convolute_energy_avx2;
        return;
    } else if unit & crate::api::MU_T_SSE != 0 {
        ro.fns.psy.convolute_energy = sse::convolute_energy_sse;
        return;
    }
    ro.fns.psy.convolute_energy = convolute_energy_c;
}

/// Ported from `setup_inner_psy_ch4()` in psymodel.c.
///
/// Upstream tests for 3DNow! before and after the two branches kept here
/// (SSE with MMX, 3DNow! and extended 3DNow!; MMX with 3DNow!) and installs
/// 3DNow! routines there. Those branches are left out: `unit` never has the
/// 3DNow! bits, so they could not be taken.
///
/// rgogo's AVX-512 and AVX2 versions, which upstream does not have, come
/// before upstream's choice.
#[cfg_attr(
    not(any(target_arch = "x86", target_arch = "x86_64")),
    allow(unused_variables)
)]
pub fn setup_inner_psy_ch4(ro: &mut Ro, unit: u32) {
    let fns = &mut ro.fns.psy;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if unit & avx::AVX512_UNIT == avx::AVX512_UNIT {
        fns.inner_psy_sub1 = avx::inner_psy_sub1_avx512;
        fns.inner_psy_sub2 = avx::inner_psy_sub2_avx512;
        fns.inner_psy_sub3 = avx::inner_psy_sub3_avx512;
        fns.inner_psy_sub4 = avx::inner_psy_sub4_avx512;
        fns.inner_psy_sub5 = avx::inner_psy_sub5_avx512;
        fns.inner_psy_sub6 = avx::inner_psy_sub6_avx512;
        return;
    } else if unit & avx::AVX2_UNIT == avx::AVX2_UNIT {
        fns.inner_psy_sub1 = avx::inner_psy_sub1_avx2;
        fns.inner_psy_sub2 = avx::inner_psy_sub2_avx2;
        fns.inner_psy_sub3 = avx::inner_psy_sub3_avx2;
        fns.inner_psy_sub4 = avx::inner_psy_sub4_avx2;
        // no AVX2 version: one was measured, and was not faster than this
        fns.inner_psy_sub5 = sse::inner_psy_sub5_sse;
        fns.inner_psy_sub6 = avx::inner_psy_sub6_avx2;
        return;
    } else if unit & crate::api::MU_T_SSE2 != 0 {
        fns.inner_psy_sub1 = sse::inner_psy_sub1_sse;
        fns.inner_psy_sub2 = sse::inner_psy_sub2_sse;
        fns.inner_psy_sub3 = sse::inner_psy_sub3_sse2_p4;
        fns.inner_psy_sub4 = sse::inner_psy_sub4_sse_p4;
        // inner_psy_sub5_SSE_P7, which gives the bits of inner_psy_sub5_SSE
        fns.inner_psy_sub5 = sse::inner_psy_sub5_sse;
        fns.inner_psy_sub6 = sse::inner_psy_sub6_sse;
        return;
    } else if unit & crate::api::MU_T_SSE != 0 {
        fns.inner_psy_sub1 = sse::inner_psy_sub1_sse;
        fns.inner_psy_sub2 = sse::inner_psy_sub2_sse;
        fns.inner_psy_sub3 = sse::inner_psy_sub3_sse;
        fns.inner_psy_sub4 = sse::inner_psy_sub4_sse;
        fns.inner_psy_sub5 = sse::inner_psy_sub5_sse;
        fns.inner_psy_sub6 = sse::inner_psy_sub6_sse;
        return;
    }
    fns.inner_psy_sub1 = inner_psy_sub1_c;
    fns.inner_psy_sub2 = inner_psy_sub2_c;
    fns.inner_psy_sub3 = inner_psy_sub3_c;
    fns.inner_psy_sub4 = inner_psy_sub4_c;
    fns.inner_psy_sub5 = inner_psy_sub5_c;
    fns.inner_psy_sub6 = inner_psy_sub6_c;
}

/// The amount the spreading function will be reduced by, from the scaled
/// ratio `tbb`: a linear interpolation in `tonalityTbl`, which approximates
/// `COEFF1 * pow(ctb/ecb, COEFF2)`.
///
/// Upstream converts `tbb` with `(int)`. Every caller passes a value above
/// -1 and below `TONALITY_TBL_NUM + 1`, so the index is in the table. A NaN,
/// which only `convolute_energy_C()` could pass on, makes upstream's index
/// undefined; here it reads entry 0, and the result is NaN.
#[inline(always)]
fn tonality(ro: &Ro, tbb: f32) -> f32 {
    let idx = tbb as i32;
    ro.tonality_tbl[(idx * 2) as usize]
        + ro.tonality_tbl[(idx * 2 + 1) as usize] * (tbb - idx as f32)
}

/// Convolves the partitioned energy and unpredictability of one channel with
/// the spreading function, `s3_l[b][k]`, and applies the tonality and the
/// long block pre-echo control.
///
/// `type_flag`: the previous granule of this channel was a short block.
///
/// Ported from `convolute_energy_C()` in psymodel.c.
pub fn convolute_energy_c(
    ro: &Ro,
    type_flag: bool,
    eb: &[f32; CBANDS],
    cb: &[f32; CBANDS],
    thr: &mut [f32; CBANDS],
    nb_12: &mut [f32; CBANDS * 2],
) {
    for b in 0..ro.npart_l as usize {
        let mut ecb: f32 = 0.0;
        let mut ctb: f32 = 0.0;
        for k in ro.s3ind[b][0]..=ro.s3ind[b][1] {
            let k = k as usize;
            ecb += ro.s3_l[b][k] * eb[k]; // sprdngf for Layer III
            ctb += ro.s3_l[b][k] * cb[k];
        }

        // calculate the tonality of each threshold calculation partition
        // calculate the SNR in each threshold calculation partition
        let mut tbb = ecb;
        if tbb != 0.0 {
            tbb = ctb / tbb;
            if tbb as f64 <= LIMIT_L {
                tbb = LIMIT_L_VAL as f32;
            } else if tbb as f64 >= LIMIT_U {
                tbb = LIMIT_U_VAL as f32;
            } else {
                tbb = ((tbb as f64 - LIMIT_L) * TONALITY_SCALE) as f32;
                tbb = tonality(ro, tbb);
            }
        }

        // at this point, tbb represents the amount the spreading function
        // will be reduced. The smaller the value, the less masking.
        // minval[] = 1 (0db) says just use tbb.
        // minval[] = .01 (-20db) says reduce spreading function by at least
        // 20db.
        tbb = min_f(ro.minval[b], tbb);
        ecb *= tbb;

        // long block pre-echo control.
        // note: all surges in PE are because of this pre-echo formula for
        // thr[b]. If it this is not used, PE is always around 600.
        // dont use long block pre-echo control if previous granule was a
        // short block. This is to avoid the situation:
        // frame0: quiet (very low masking)
        // frame1: surge (triggers short blocks)
        // frame2: regular frame. looks like pre-echo when compared to
        //         frame0, but all pre-echo was in frame1.
        if type_flag {
            thr[b] = ecb;
        } else {
            thr[b] = min_f(
                ecb,
                min_f(RPELEV * nb_12[b * 2], RPELEV2 * nb_12[b * 2 + 1]),
            );
        }
        nb_12[b * 2 + 1] = nb_12[b * 2];
        nb_12[b * 2] = ecb;
    }
}

/// Energies of the four channels (L, R, M, S) of the long FFT, interleaved
/// in `tl.psywork`, into `tl.energy`, and their totals into `RW.tot_ener`.
///
/// Ported from `inner_psy_sub1_C()` in psymodel.c.
pub fn inner_psy_sub1_c(tl: &mut ThreadData, psy: &mut RwPsy) {
    let wsamp_l = &tl.psywork.0;
    let energy = &mut tl.energy.0;
    // sum total energy at nearly no extra cost
    let mut tot = [0.0f32; 4];
    for chn in 0..4 {
        energy[chn] = wsamp_l[chn] * wsamp_l[chn];
        tot[chn] = energy[chn];
    }
    for j in 1..=BLKSIZE / 2 {
        for chn in 0..4 {
            let re = wsamp_l[j * 4 + chn];
            let im = wsamp_l[(BLKSIZE - j) * 4 + chn];
            energy[j * 4 + chn] = (re * re + im * im) * 0.5;
        }
        if j > 10 {
            for chn in 0..4 {
                tot[chn] += energy[j * 4 + chn];
            }
        }
    }
    psy.tot_ener = tot;
}

/// Energies of the four channels of the three short FFTs, interleaved in
/// `tl.psywork` as `float [3][BLKSIZE_s*4]`, into `tl.energy_s`.
///
/// Ported from `inner_psy_sub2_C()` in psymodel.c.
pub fn inner_psy_sub2_c(tl: &mut ThreadData) {
    let psywork = &tl.psywork.0;
    let energy_s = &mut tl.energy_s.0;
    for b in 0..3 {
        let wsamp_s = &psywork[b * BLKSIZE_S * 4..][..BLKSIZE_S * 4];
        let energy = &mut energy_s[b * ENERGY_S_ROW..][..ENERGY_S_ROW];
        for chn in 0..4 {
            energy[chn] = wsamp_s[chn] * wsamp_s[chn];
        }
        for j in 1..=BLKSIZE_S / 2 {
            for chn in 0..4 {
                let re = wsamp_s[j * 4 + chn];
                let im = wsamp_s[(BLKSIZE_S - j) * 4 + chn];
                energy[j * 4 + chn] = (re * re + im * im) * 0.5;
            }
        }
    }
}

/// A fast approximation of `log()` for positive `x`.
///
/// Ported from `logC()` in psymodel.c.
#[inline(always)]
fn log_c(x: f32) -> f32 {
    const A: f32 = (1.0 + 3.104605e-7) as f32; // A*2 = 2.0000006209
    const B: f32 = (1.0 / 3.0 - 9.440747e-5) as f32; // B*2 = 0.6664778517
    const C: f32 = (1.0 / 5.0 + 6.987293e-3) as f32; // C*2 = 0.4139745860
    let bits = x.to_bits();
    // suppose x > 0
    let b = (bits >> 23).wrapping_sub(127) as i32;
    let a = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let z = ((a as f64 - SQRT2) / (a as f64 + SQRT2)) as f32;
    let zz = z * z;
    ((b as f64 + 0.5) * LOG_E_2 + (z * ((A * 2.0) + zz * ((B * 2.0) + zz * (C * 2.0)))) as f64)
        as f32
}

/// `convolute_energy_C()` for four channels at once, followed by the
/// perceptual entropy of each. `eb`, `cb` and `thr` hold four interleaved
/// channels per partition band.
///
/// It reads `RW.nb_12` as `float [CBANDS*2][4]`, channels interleaved, where
/// `inner_psy_general()` reads it as `float [4][CBANDS*2]`. One encoder run
/// uses only one of the two, so the layouts never mix.
///
/// Ported from `inner_psy_sub3_C()` in psymodel.c.
pub fn inner_psy_sub3_c(ro: &Ro, psy: &mut RwPsy, eb: &[f32], cb: &[f32], thr: &mut [f32]) {
    let nb_12 = psy.nb_12.0.as_flattened_mut();
    let npart_l = ro.npart_l as usize;
    debug_assert!(0 < npart_l);
    for b in 0..npart_l {
        let mut ecb = [0.0f32; 4];
        let mut tbb = [0.0f32; 4];
        debug_assert!(ro.s3ind[b][0] <= ro.s3ind[b][1]);
        for k in ro.s3ind[b][0]..=ro.s3ind[b][1] {
            let k = k as usize;
            let s3 = ro.s3_l[b][k];
            // sprdngf for Layer III
            for chn in 0..4 {
                ecb[chn] += s3 * eb[k * 4 + chn];
                tbb[chn] += s3 * cb[k * 4 + chn];
            }
        }

        for chn in 0..4 {
            let mut t = if ecb[chn] != 0.0 {
                tbb[chn] / ecb[chn]
            } else {
                0.0
            };
            // Min(Max(tbb, LIMIT_L), LIMIT_U), which C evaluates in double
            // and which turns a NaN into LIMIT_L.
            let t64 = t as f64;
            let t64 = if t64 > LIMIT_L { t64 } else { LIMIT_L };
            let t64 = if t64 < LIMIT_U { t64 } else { LIMIT_U };
            t = t64 as f32;
            t = ((t as f64 - LIMIT_L) * TONALITY_SCALE) as f32;
            t = tonality(ro, t);
            t = min_f(ro.minval[b], t);
            ecb[chn] *= t;
        }

        // L and M follow the block type of the left channel, R and S the one
        // of the right channel.
        for chn in 0..4 {
            if psy.blocktype_old[chn & 1] == SHORT_TYPE {
                thr[b * 4 + chn] = ecb[chn];
            } else {
                thr[b * 4 + chn] = min_f(
                    ecb[chn],
                    min_f(
                        RPELEV * nb_12[(b * 2) * 4 + chn],
                        RPELEV2 * nb_12[(b * 2 + 1) * 4 + chn],
                    ),
                );
            }
        }

        for chn in 0..4 {
            nb_12[(b * 2 + 1) * 4 + chn] = nb_12[(b * 2) * 4 + chn];
            nb_12[(b * 2) * 4 + chn] = ecb[chn];
        }
    }
    psy.pe = [0.0; 4];

    for b in 0..npart_l {
        let ath = ro.ath.cb[b];
        let num = ro.numlines_l[b] as f32;
        for chn in 0..4 {
            let mut th = max_f(thr[b * 4 + chn], ath);
            if eb[b * 4 + chn] != 0.0 {
                th /= eb[b * 4 + chn];
            } else {
                th = 1.0;
            }
            th = if (th as f64) < 1.0 { th } else { 1.0 };
            psy.pe[chn] -= num * log_c(th);
        }
    }
}

/// Unpredictability of the spectral lines from `cw_lower_index` to
/// `RO.cw_upper_index` of four channels, from the three short FFTs
/// interleaved in `tl.psywork`, into `RW.cw` (four interleaved channels).
///
/// Ported from `inner_psy_sub4_C()` in psymodel.c.
pub fn inner_psy_sub4_c(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
    let psywork = &tl.psywork.0;
    let energy_s = &tl.energy_s.0;
    let wsamp_s = |b: usize, i: usize| psywork[b * BLKSIZE_S * 4 + i];
    let energy = |b: usize, i: usize| energy_s[b * ENERGY_S_ROW + i];
    let cw = &mut psy.cw.0;

    debug_assert!((CW_LOWER_INDEX as i32) < ro.cw_upper_index);
    let mut j = CW_LOWER_INDEX;
    while (j as i32) < ro.cw_upper_index {
        let k = (j + 2) / 4; // 2 <= k
        for chn in 0..4 {
            let mut e1 = energy(0, k * 4 + chn);
            let mut a = wsamp_s(0, k * 4 + chn);
            let mut b = wsamp_s(0, (BLKSIZE_S - k) * 4 + chn);
            let mut r = (e1 as f64).sqrt() as f32;
            if e1 == 0.0 {
                e1 = 1.0;
                a = 1.0;
                b = 1.0;
            }
            let mut re = a * b;
            let mut im = (a * a - b * b) * 0.5;
            let mut den = e1;
            let mut e2 = energy(2, k * 4 + chn);
            a = wsamp_s(2, k * 4 + chn);
            b = wsamp_s(2, (BLKSIZE_S - k) * 4 + chn);
            let mut tmp = (e2 as f64).sqrt() as f32;
            if e2 == 0.0 {
                a = 1.0;
                b = 1.0;
            }
            r = r * 2.0 - tmp;
            if e2 != 0.0 {
                den *= tmp;
            }
            if e2 == 0.0 {
                e2 = 1.0;
            }
            tmp = a * im + b * re;
            re = a * re - b * im;
            im = tmp;
            let mut e3 = energy(1, k * 4 + chn);
            tmp = ((e3 as f64).sqrt() + (r as f64).abs()) as f32;
            a = wsamp_s(1, k * 4 + chn);
            b = wsamp_s(1, (BLKSIZE_S - k) * 4 + chn);
            r /= den;
            e3 += (r * e1) * (r * e1) * e2 - r * (a * im + b * re);
            // not needed by the formula, but needed because of rounding
            // errors
            if e3 < 0.0 {
                tmp = 0.0;
            }
            if tmp != 0.0 {
                tmp = ((e3 as f64).sqrt() / tmp as f64) as f32;
            }
            cw[j * 4 + chn] = tmp;
            cw[(j + 1) * 4 + chn] = tmp;
            cw[(j + 2) * 4 + chn] = tmp;
            cw[(j + 3) * 4 + chn] = tmp;
        }
        j += 4;
    }
}

/// Threshold calculation for the short blocks of four channels: from
/// `tl.energy_s` to `RW.en[].s` and `RW.thm[].s`. Uses `tl.psywork` for the
/// partition energies (`eb`, at 0) and thresholds (`thr`, at `CBANDS*8`).
///
/// Ported from `inner_psy_sub5_C()` in psymodel.c.
pub fn inner_psy_sub5_c(ro: &Ro, tl: &mut ThreadData, psy: &mut RwPsy) {
    let energy_s = &tl.energy_s.0;
    let (eb, thr) = tl.psywork.0.split_at_mut(CBANDS * 8);
    for k in 0..3 {
        let energy = &energy_s[k * ENERGY_S_ROW..][..ENERGY_S_ROW];
        let mut j = 0;
        for b in 0..ro.npart_s_orig as usize {
            let mut ecb = [0.0f32; 4];
            debug_assert!(0 < ro.numlines_s[b] && ro.numlines_s[b] < 256);
            for _ in 0..ro.numlines_s[b] {
                for chn in 0..4 {
                    ecb[chn] += energy[j * 4 + chn];
                }
                j += 1;
            }
            eb[b * 4..b * 4 + 4].copy_from_slice(&ecb);
        }

        for b in 0..ro.npart_s as usize {
            let mut ecb = [0.0f32; 4];
            debug_assert!(0 <= ro.s3ind_s[b][0] && ro.s3ind_s[b][0] < 256);
            debug_assert!(0 <= ro.s3ind_s[b][1] && ro.s3ind_s[b][1] < 256);
            debug_assert!(ro.s3ind_s[b][0] <= ro.s3ind_s[b][1]);
            for i in ro.s3ind_s[b][0]..=ro.s3ind_s[b][1] {
                let i = i as usize;
                let tmp = ro.s3_s[b][i];
                for chn in 0..4 {
                    ecb[chn] += tmp * eb[i * 4 + chn];
                }
            }
            let tmp = ro.snr_s[b];
            for chn in 0..4 {
                ecb[chn] *= tmp;
                thr[b * 4 + chn] = if 1e-6 > ecb[chn] as f64 {
                    1e-6f64 as f32
                } else {
                    ecb[chn]
                };
            }
        }

        for b in 0..SBMAX_S {
            let bu = ro.bu_s[b] as usize * 4;
            let bo = ro.bo_s[b] as usize * 4;
            for chn in 0..4 {
                let mut enn = (0.5 * (eb[bu + chn] + eb[bo + chn]) as f64) as f32;
                let mut thm = (0.5 * (thr[bu + chn] + thr[bo + chn]) as f64) as f32;
                for i in ro.bu_s[b] + 1..ro.bo_s[b] {
                    let i = i as usize;
                    enn += eb[i * 4 + chn];
                    thm += thr[i * 4 + chn];
                }
                psy.en[chn].s[b][k] = enn;
                psy.thm[chn].s[b][k] = thm;
            }
        }
    }
}

/// Calculates the energy and the unpredictability in the threshold
/// calculation partitions of four channels: from `tl.energy` and `RW.cw` to
/// `eb` (`tl.psywork` at 0) and `cb` (`tl.psywork` at `CBANDS*4`).
///
/// Ported from `inner_psy_sub6_C()` in psymodel.c.
pub fn inner_psy_sub6_c(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy) {
    let energy = &tl.energy.0;
    let cw = &psy.cw.0;
    let (eb, cb) = tl.psywork.0[..CBANDS * 8].split_at_mut(CBANDS * 4);
    let mut b = 0;
    let mut j = 0;
    while b < ro.npart_l_pre_max as usize {
        let mut ebb = [0.0f32; 4];
        let mut cbb = [0.0f32; 4];
        debug_assert!(ro.numlines_l[b] != 0);
        for _ in 0..ro.numlines_l[b] {
            for chn in 0..4 {
                ebb[chn] += energy[j * 4 + chn];
                cbb[chn] += energy[j * 4 + chn] * cw[j * 4 + chn];
            }
            j += 1;
        }
        eb[b * 4..b * 4 + 4].copy_from_slice(&ebb);
        cb[b * 4..b * 4 + 4].copy_from_slice(&cbb);
        b += 1;
    }

    while b < ro.npart_l_orig as usize {
        let mut ebb = [0.0f32; 4];
        debug_assert!(ro.numlines_l[b] != 0);
        for _ in 0..ro.numlines_l[b] {
            for chn in 0..4 {
                ebb[chn] += energy[j * 4 + chn];
            }
            j += 1;
        }
        for chn in 0..4 {
            eb[b * 4 + chn] = ebb[chn];
            cb[b * 4 + chn] = (ebb[chn] as f64 * 0.4) as f32;
        }
        b += 1;
    }
}

/*
 * The routines of the module below are ported from
 * engine/i386/psymodela.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2001,2002,2003 gogo-developer
 *
 *   with this signature on the routine ported here:
 *
 *   convolute_energy_SSE:
 *       Init. version by shigeo
 *
 * and from engine/i386/psysse.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2001,2002,2003 gogo-developer
 *
 *   with these signatures on the routines ported here:
 *
 *   inner_psy_sub1_SSE:
 *       2001/08/23 shigeo
 *   inner_psy_sub2_SSE:
 *       2001/08/23 shigeo
 *   inner_psy_sub3_SSE:
 *       2001/08/24 shigeo
 *   inner_psy_sub4_SSE:
 *       2001/09/02 shigeo, 16Kclk@PIII first version
 *       2002/04/08 sakai, 10Kclk@PIII 書き換えたけどいらんような...
 *       2002/04/09 sakai, 9Kclk@PIII 自分で書いてたのを忘れてる(2002年のいつぞや)。わからん。
 *   inner_psy_sub5_SSE:
 *       2001/08/31 shigeo, 17Kclk@PIII とりあえず作っただけ。最適化してません。
 *       2002/04/08 sakai, 11kclk@PIII なぜか edx が余ってます(^^;;
 *   inner_psy_sub5_SSE_P7:
 *       2002/04/08 sakai, Pentium4向け 11Kclk
 *   inner_psy_sub6_SSE:
 *       2001/09/03 shigeo, 4.5Kclk@PIII, first version
 *       2002/04/05 sakai, Pentium4よりAthlon-MPのほうが速い(^^;;;
 *       2002/04/09 sakai, inner_psy_sub6_3DNと合わせただけ
 */

/// The routines of `engine/i386/psymodela.nas` and `engine/i386/psysse.nas`,
/// which `setup_convolute_energy()` and `setup_inner_psy_ch4()` install for a
/// CPU with SSE.
///
/// Each one follows its assembly instruction by instruction, so that it
/// gives the same bits: the same order of additions, single-precision
/// constants, the same approximate reciprocals and square roots with the
/// same refinement steps, and the same operand order in `maxps` and `minps`,
/// which return their second operand when one of the two is a NaN.
///
/// `rcpps`, `rsqrtps` and `rcpss` (`_mm_rcp_ps`, `_mm_rsqrt_ps`,
/// `_mm_rcp_ss`) are approximations whose results differ between CPU
/// vendors. The routines that use them give upstream's bits only on a CPU
/// with the same approximations as the one upstream ran on.
///
/// The assembly loads its operands aligned; the loads and stores here are
/// unaligned, which moves the same values.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{
        BLKSIZE, BLKSIZE_S, CBANDS, CW_LOWER_INDEX, ENERGY_S_ROW, Ro, RwPsy, SBMAX_S, SHORT_TYPE,
        ThreadData, max_f, min_f,
    };

    // inner_psy_sub3_SSE, which upstream installs for a CPU with SSE and
    // without SSE2, keeps integers in MMX registers. Rust has no MMX
    // intrinsics, so its port uses the SSE2 integer instructions that give
    // the same results. That is sound only because SSE2 belongs to the
    // baseline of every target rgogo is built for.
    #[cfg(not(target_feature = "sse2"))]
    compile_error!("the port of inner_psy_sub3_SSE needs SSE2 in the target's baseline");

    /// `LIMIT_L` of both files, exp((1-CONV1)/CONV2): 0.0487558430 as float.
    pub(super) const LIMIT_L_F: f32 = f32::from_bits(0x3d47_b435);
    /// `LIMIT_U` of both files, exp((0-CONV1)/CONV2): 0.4989003826 as float.
    pub(super) const LIMIT_U_F: f32 = f32::from_bits(0x3eff_6fdf);
    /// `Q_coef3` of both files, tonalityTblNum / (LIMIT_U - LIMIT_L):
    /// 568.70622093 as float.
    pub(super) const COEF3: f32 = f32::from_bits(0x440e_2d33);
    /// `Q_fMAX`: stands for "no limit" in the pre-echo control.
    pub(super) const FMAX: f32 = 1.0e35;
    /// `Q_fSQRT2`: 1.4142135623 as float.
    pub(super) const SQRT2_F: f32 = f32::from_bits(0x3fb5_04f3);
    /// `Q_fLOG_E_2`: 0.6931471805 as float.
    pub(super) const LOG_E_2_F: f32 = f32::from_bits(0x3f31_7218);
    /// `Q_fA2`, `Q_fB2`, `Q_fC2`, twice the coefficients of `logC()`:
    /// 2.0000006209, 0.6664778517 and 0.4139745860 as float.
    pub(super) const A2: f32 = f32::from_bits(0x4000_0003);
    pub(super) const B2: f32 = f32::from_bits(0x3f2a_9e4b);
    pub(super) const C2: f32 = f32::from_bits(0x3ed3_f47a);

    /// The first four floats of `s`.
    #[inline]
    #[target_feature(enable = "sse")]
    fn load4(s: &[f32]) -> __m128 {
        let a: &[f32; 4] = s.first_chunk().unwrap();
        // SAFETY: `a` is four readable floats, and the load is unaligned.
        unsafe { _mm_loadu_ps(a.as_ptr()) }
    }

    /// Writes `v` to the first four floats of `s`.
    #[inline]
    #[target_feature(enable = "sse")]
    fn store4(s: &mut [f32], v: __m128) {
        let a: &mut [f32; 4] = s.first_chunk_mut().unwrap();
        // SAFETY: `a` is four writable floats, and the store is unaligned.
        unsafe { _mm_storeu_ps(a.as_mut_ptr(), v) }
    }

    /// `convolute_energy_C()` with single-precision constants and an
    /// approximate reciprocal in place of the division. Where the ratio
    /// ctb/ecb is at or beyond `LIMIT_L` or `LIMIT_U` it takes the ends of
    /// `tonalityTbl`, where C has the constants `LIMIT_L_VAL` and
    /// `LIMIT_U_VAL`; and it maps a zero `ecb` like a ratio of `LIMIT_L`,
    /// where C skips the mapping.
    ///
    /// Uses `rcpss`, whose result depends on the CPU (see the module).
    ///
    /// Ported from `convolute_energy_SSE` in psymodela.nas.
    pub(super) fn convolute_energy_sse(
        ro: &Ro,
        type_flag: bool,
        eb: &[f32; CBANDS],
        cb: &[f32; CBANDS],
        thr: &mut [f32; CBANDS],
        nb_12: &mut [f32; CBANDS * 2],
    ) {
        #[target_feature(enable = "sse")]
        fn imp(
            ro: &Ro,
            type_flag: bool,
            eb: &[f32; CBANDS],
            cb: &[f32; CBANDS],
            thr: &mut [f32; CBANDS],
            nb_12: &mut [f32; CBANDS * 2],
        ) {
            let tbl = &ro.tonality_tbl;
            for b in 0..ro.npart_l as usize {
                let s3 = &ro.s3_l[b];
                let mut ecb: f32 = 0.0;
                let mut ctb: f32 = 0.0;
                for k in ro.s3ind[b][0] as usize..=ro.s3ind[b][1] as usize {
                    ecb += eb[k] * s3[k];
                    ctb += cb[k] * s3[k];
                }

                // 1/ecb: rcpss, forced to 0 where ecb is 0, then one
                // Newton-Raphson step
                let mut r = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(ecb)));
                if ecb == 0.0 {
                    r = 0.0;
                }
                let r = (r + r) - (ecb * r) * r;
                let mut tbb = r * ctb;

                // clipping in (LIMIT_L, LIMIT_U); a NaN becomes LIMIT_L
                tbb = max_f(tbb, LIMIT_L_F);
                tbb = min_f(tbb, LIMIT_U_F);
                tbb = (tbb - LIMIT_L_F) * COEF3;
                let idx = tbb as i32;
                tbb = (tbb - idx as f32) * tbl[(idx * 2 + 1) as usize] + tbl[(idx * 2) as usize];
                tbb = min_f(tbb, ro.minval[b]);
                let ecb = tbb * ecb;

                let nb_1 = nb_12[b * 2];
                nb_12[b * 2] = ecb;
                thr[b] = if type_flag {
                    ecb
                } else {
                    // min(2*nb_12[b*2], 16*nb_12[b*2+1]), doubled after the
                    // comparison
                    let limit = min_f(nb_12[b * 2 + 1] * 8.0, nb_1);
                    min_f(ecb, limit + limit)
                };
                nb_12[b * 2 + 1] = nb_1;
            }
        }
        // SAFETY: setup_convolute_energy() installs this function only when
        // `unit` has MU_T_SSE, which detection reports only for a CPU with
        // SSE.
        unsafe { imp(ro, type_flag, eb, cb, thr, nb_12) }
    }

    /// The energy of line `j` of the four interleaved spectra `w` of `n`
    /// points each: `(re*re + im*im) * 0.5`.
    #[inline]
    #[target_feature(enable = "sse")]
    fn line_energy(w: &[f32], n: usize, j: usize) -> __m128 {
        let re = load4(&w[j * 4..]);
        let im = load4(&w[(n - j) * 4..]);
        _mm_mul_ps(
            _mm_add_ps(_mm_mul_ps(re, re), _mm_mul_ps(im, im)),
            _mm_set1_ps(0.5),
        )
    }

    /// `inner_psy_sub1_C()` for four channels per instruction. `tl.energy`
    /// gets the same bits as from C. `RW.tot_ener` does not: the lines from
    /// 11 on are added up in two accumulators, one for the odd lines (which
    /// starts with line 0) and one for the even lines, that are added at the
    /// end.
    ///
    /// Ported from `inner_psy_sub1_SSE` in psysse.nas.
    pub(super) fn inner_psy_sub1_sse(tl: &mut ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "sse")]
        fn imp(tl: &mut ThreadData, psy: &mut RwPsy) {
            let wsamp_l = &tl.psywork.0[..BLKSIZE * 4];
            let energy = &mut tl.energy.0;

            let w0 = load4(wsamp_l);
            let mut tot = _mm_mul_ps(w0, w0);
            store4(energy, tot);
            for j in 1..=10 {
                store4(&mut energy[j * 4..], line_energy(wsamp_l, BLKSIZE, j));
            }

            let mut tot_even = _mm_setzero_ps();
            for j in (11..=BLKSIZE / 2).step_by(2) {
                let odd = line_energy(wsamp_l, BLKSIZE, j);
                let even = line_energy(wsamp_l, BLKSIZE, j + 1);
                store4(&mut energy[j * 4..], odd);
                store4(&mut energy[(j + 1) * 4..], even);
                tot = _mm_add_ps(tot, odd);
                tot_even = _mm_add_ps(tot_even, even);
            }
            store4(&mut psy.tot_ener, _mm_add_ps(tot, tot_even));
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE or MU_T_SSE2, which detection reports only for
        // a CPU with SSE.
        unsafe { imp(tl, psy) }
    }

    /// `inner_psy_sub2_C()` for four channels per instruction; same bits.
    ///
    /// Ported from `inner_psy_sub2_SSE` in psysse.nas.
    pub(super) fn inner_psy_sub2_sse(tl: &mut ThreadData) {
        #[target_feature(enable = "sse")]
        fn imp(tl: &mut ThreadData) {
            for b in 0..3 {
                let wsamp_s = &tl.psywork.0[b * BLKSIZE_S * 4..][..BLKSIZE_S * 4];
                let energy = &mut tl.energy_s.0[b * ENERGY_S_ROW..][..ENERGY_S_ROW];
                let w0 = load4(wsamp_s);
                store4(energy, _mm_mul_ps(w0, w0));
                for j in 1..=BLKSIZE_S / 2 {
                    store4(&mut energy[j * 4..], line_energy(wsamp_s, BLKSIZE_S, j));
                }
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE or MU_T_SSE2, which detection reports only for
        // a CPU with SSE.
        unsafe { imp(tl) }
    }

    /// For the lanes L, R, M, S: `Q_fMAX` where the previous granule of the
    /// channel was a short block (L and M follow the left channel, R and S
    /// the right one), else 0.
    #[inline]
    #[target_feature(enable = "sse")]
    fn short_block_limit(blocktype_old: &[i32; 2]) -> __m128 {
        let old0 = blocktype_old[0] as f32;
        let old1 = blocktype_old[1] as f32;
        let old = _mm_setr_ps(old0, old1, old0, old1);
        let short = _mm_cmpeq_ps(old, _mm_set1_ps(SHORT_TYPE as f32));
        _mm_and_ps(short, _mm_set1_ps(FMAX))
    }

    /// The partitioned energy `eb` and unpredictability `cb` of four
    /// channels convolved with the spreading function of partition `b`.
    #[inline]
    #[target_feature(enable = "sse")]
    fn spread(ro: &Ro, b: usize, eb: &[f32], cb: &[f32]) -> (__m128, __m128) {
        let mut ecb = _mm_setzero_ps();
        let mut tbb = _mm_setzero_ps();
        for k in ro.s3ind[b][0] as usize..=ro.s3ind[b][1] as usize {
            let s3 = _mm_set1_ps(ro.s3_l[b][k]);
            ecb = _mm_add_ps(ecb, _mm_mul_ps(load4(&eb[k * 4..]), s3));
            tbb = _mm_add_ps(tbb, _mm_mul_ps(load4(&cb[k * 4..]), s3));
        }
        (ecb, tbb)
    }

    /// From the ratio tbb/ecb to the amount the spreading function is
    /// reduced by: clipping in (LIMIT_L, LIMIT_U), which also turns a NaN
    /// into LIMIT_L, and interpolation in `tonalityTbl`.
    ///
    /// inner_psy_sub3_SSE converts to integers and back in MMX registers
    /// (`cvttps2pi`, `cvtpi2ps`); `cvttps2dq` and `cvtdq2ps` give the same
    /// values.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn tonality4(ro: &Ro, tbb: __m128) -> __m128 {
        let limit_l = _mm_set1_ps(LIMIT_L_F);
        let tbb = _mm_max_ps(tbb, limit_l);
        let tbb = _mm_min_ps(tbb, _mm_set1_ps(LIMIT_U_F));
        let tbb = _mm_mul_ps(_mm_sub_ps(tbb, limit_l), _mm_set1_ps(COEF3));
        let idx = _mm_cvttps_epi32(tbb);
        let tbb = _mm_sub_ps(tbb, _mm_cvtepi32_ps(idx));

        // The indices are at most 256, so their low words are all of them.
        let tbl = &ro.tonality_tbl;
        let i0 = _mm_extract_epi16::<0>(idx) as usize * 2;
        let i1 = _mm_extract_epi16::<2>(idx) as usize * 2;
        let i2 = _mm_extract_epi16::<4>(idx) as usize * 2;
        let i3 = _mm_extract_epi16::<6>(idx) as usize * 2;
        let value = _mm_setr_ps(tbl[i0], tbl[i1], tbl[i2], tbl[i3]);
        let slope = _mm_setr_ps(tbl[i0 + 1], tbl[i1 + 1], tbl[i2 + 1], tbl[i3 + 1]);
        _mm_add_ps(_mm_mul_ps(tbb, slope), value)
    }

    /// The start of the vector form of `logC()`: splits `x` into its
    /// mantissa `a` in [1, 2) and its exponent `e`, and returns `a` and
    /// `(e + 0.5) * LOG_E_2`.
    ///
    /// inner_psy_sub3_SSE does the integer part in MMX registers; the SSE2
    /// instructions of the same names give the same values.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn log_split(x: __m128) -> (__m128, __m128) {
        let bits = _mm_castps_si128(x);
        let mantissa = _mm_and_si128(bits, _mm_set1_epi32(0x007F_FFFF));
        let a = _mm_or_si128(mantissa, _mm_castps_si128(_mm_set1_ps(1.0)));
        let e = _mm_sub_epi32(_mm_srli_epi32::<23>(bits), _mm_set1_epi32(127));
        let e = _mm_add_ps(_mm_cvtepi32_ps(e), _mm_set1_ps(0.5));
        (_mm_castsi128_ps(a), _mm_mul_ps(e, _mm_set1_ps(LOG_E_2_F)))
    }

    /// The end of the vector form of `logC()`, from
    /// `z = (a - SQRT2) / (a + SQRT2)` and the exponent term of
    /// [`log_split`].
    #[inline]
    #[target_feature(enable = "sse")]
    fn log_poly(z: __m128, e: __m128) -> __m128 {
        let zz = _mm_mul_ps(z, z);
        let p = _mm_add_ps(_mm_mul_ps(zz, _mm_set1_ps(C2)), _mm_set1_ps(B2));
        let p = _mm_add_ps(_mm_mul_ps(p, zz), _mm_set1_ps(A2));
        _mm_add_ps(_mm_mul_ps(z, p), e)
    }

    /// `inner_psy_sub3_C()` for four channels per instruction, in single
    /// precision, with approximate reciprocals (refined by one
    /// Newton-Raphson step of the form `(r + r) - (x*r)*r`) in place of the
    /// divisions. For a channel whose previous granule was a short block it
    /// limits `thr` to 1e35 where C sets no limit.
    ///
    /// Not the same bits as [`inner_psy_sub3_sse2_p4`].
    ///
    /// Uses `rcpps`, whose result depends on the CPU (see the module).
    ///
    /// Ported from `inner_psy_sub3_SSE` in psysse.nas.
    pub(super) fn inner_psy_sub3_sse(
        ro: &Ro,
        psy: &mut RwPsy,
        eb: &[f32],
        cb: &[f32],
        thr: &mut [f32],
    ) {
        #[target_feature(enable = "sse2")]
        fn imp(ro: &Ro, psy: &mut RwPsy, eb: &[f32], cb: &[f32], thr: &mut [f32]) {
            let npart_l = ro.npart_l as usize;
            let short = short_block_limit(&psy.blocktype_old);
            let nb_12 = psy.nb_12.0.as_flattened_mut();
            let zero = _mm_setzero_ps();
            for b in 0..npart_l {
                let (ecb, tbb) = spread(ro, b, eb, cb);

                // 1/ecb, forced to 0 where ecb is 0
                let r = _mm_and_ps(_mm_rcp_ps(ecb), _mm_cmpneq_ps(zero, ecb));
                let r = _mm_sub_ps(_mm_add_ps(r, r), _mm_mul_ps(_mm_mul_ps(ecb, r), r));
                let tbb = _mm_mul_ps(r, tbb);

                let tbb = tonality4(ro, tbb);
                let tbb = _mm_min_ps(tbb, _mm_set1_ps(ro.minval[b]));
                let ecb = _mm_mul_ps(ecb, tbb);

                // min(2*nb_1, 16*nb_2), doubled after the comparison
                let nb_1 = load4(&nb_12[(b * 2) * 4..]);
                let nb_2 = load4(&nb_12[(b * 2 + 1) * 4..]);
                let limit = _mm_min_ps(_mm_mul_ps(nb_2, _mm_set1_ps(8.0)), nb_1);
                let limit = _mm_add_ps(limit, limit);
                let limit = _mm_max_ps(limit, short);
                store4(&mut thr[b * 4..], _mm_min_ps(limit, ecb));
                store4(&mut nb_12[(b * 2 + 1) * 4..], nb_1);
                store4(&mut nb_12[(b * 2) * 4..], ecb);
            }

            let one = _mm_set1_ps(1.0);
            let sqrt2 = _mm_set1_ps(SQRT2_F);
            let mut pe = _mm_setzero_ps();
            for b in 0..npart_l {
                let ebb = load4(&eb[b * 4..]);
                let th = _mm_max_ps(_mm_set1_ps(ro.ath.cb[b]), load4(&thr[b * 4..]));
                // th / eb; where eb is 0 the result is a NaN, which minps
                // turns into 1
                let r = _mm_rcp_ps(ebb);
                let r = _mm_sub_ps(_mm_add_ps(r, r), _mm_mul_ps(_mm_mul_ps(ebb, r), r));
                let th = _mm_min_ps(_mm_mul_ps(th, r), one);

                let (a, e) = log_split(th);
                let den = _mm_add_ps(a, sqrt2);
                let r = _mm_rcp_ps(den);
                let r = _mm_sub_ps(_mm_add_ps(r, r), _mm_mul_ps(_mm_mul_ps(den, r), r));
                let z = _mm_mul_ps(_mm_sub_ps(a, sqrt2), r);
                let log = log_poly(z, e);

                let num = _mm_set1_ps(ro.numlines_l[b] as f32);
                pe = _mm_sub_ps(pe, _mm_mul_ps(log, num));
            }
            store4(&mut psy.pe, pe);
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE, which detection reports only for a CPU with
        // SSE. The SSE2 instructions that stand for upstream's MMX ones are
        // in the baseline of this build (see the check at the top of the
        // module).
        unsafe { imp(ro, psy, eb, cb, thr) }
    }

    /// `inner_psy_sub3_C()` like [`inner_psy_sub3_sse`], but with the
    /// reciprocals refined inside the products, `(r*y) * (2 - x*r)`, without
    /// forcing 1/ecb to 0 for a zero `ecb` (the NaN that follows is clipped
    /// to LIMIT_L), and with the pre-echo limit computed as
    /// `min(16*nb_2, nb_1 + nb_1)`.
    ///
    /// Uses `rcpps`, whose result depends on the CPU (see the module).
    ///
    /// Ported from `inner_psy_sub3_SSE2_P4` in psysse.nas.
    pub(super) fn inner_psy_sub3_sse2_p4(
        ro: &Ro,
        psy: &mut RwPsy,
        eb: &[f32],
        cb: &[f32],
        thr: &mut [f32],
    ) {
        #[target_feature(enable = "sse2")]
        fn imp(ro: &Ro, psy: &mut RwPsy, eb: &[f32], cb: &[f32], thr: &mut [f32]) {
            let npart_l = ro.npart_l as usize;
            let short = short_block_limit(&psy.blocktype_old);
            let nb_12 = psy.nb_12.0.as_flattened_mut();
            let two = _mm_set1_ps(2.0);
            for b in 0..npart_l {
                let (ecb, tbb) = spread(ro, b, eb, cb);

                // tbb / ecb
                let r = _mm_rcp_ps(ecb);
                let x = _mm_mul_ps(ecb, r);
                let tbb = _mm_mul_ps(r, tbb);
                let tbb = _mm_mul_ps(tbb, _mm_sub_ps(two, x));

                let tbb = tonality4(ro, tbb);
                let tbb = _mm_min_ps(tbb, _mm_set1_ps(ro.minval[b]));
                let ecb = _mm_mul_ps(ecb, tbb);

                let nb_2 = load4(&nb_12[(b * 2 + 1) * 4..]);
                let nb_1 = load4(&nb_12[(b * 2) * 4..]);
                let limit = _mm_mul_ps(nb_2, _mm_set1_ps(16.0));
                store4(&mut nb_12[(b * 2) * 4..], ecb);
                store4(&mut nb_12[(b * 2 + 1) * 4..], nb_1);
                let limit = _mm_min_ps(limit, _mm_add_ps(nb_1, nb_1));
                let limit = _mm_max_ps(limit, short);
                store4(&mut thr[b * 4..], _mm_min_ps(limit, ecb));
            }

            let one = _mm_set1_ps(1.0);
            let sqrt2 = _mm_set1_ps(SQRT2_F);
            let mut pe = _mm_setzero_ps();
            for b in 0..npart_l {
                let th = _mm_max_ps(_mm_set1_ps(ro.ath.cb[b]), load4(&thr[b * 4..]));
                let ebb = load4(&eb[b * 4..]);
                // th / eb; where eb is 0 the result is a NaN, which minps
                // turns into 1
                let r = _mm_rcp_ps(ebb);
                let x = _mm_mul_ps(ebb, r);
                let th = _mm_mul_ps(r, th);
                let th = _mm_mul_ps(th, _mm_sub_ps(two, x));
                let th = _mm_min_ps(th, one);

                let (a, e) = log_split(th);
                let den = _mm_add_ps(a, sqrt2);
                let r = _mm_rcp_ps(den);
                let x = _mm_mul_ps(den, r);
                let z = _mm_mul_ps(_mm_sub_ps(a, sqrt2), r);
                let z = _mm_mul_ps(z, _mm_sub_ps(two, x));
                let log = log_poly(z, e);

                let num = _mm_set1_ps(ro.numlines_l[b] as f32);
                pe = _mm_sub_ps(pe, _mm_mul_ps(log, num));
            }
            store4(&mut psy.pe, pe);
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE2, which detection reports only for a CPU with
        // SSE2.
        unsafe { imp(ro, psy, eb, cb, thr) }
    }

    /// `x` in the lanes where `mask` is set; `fill`, which the caller has
    /// already cleared in those lanes, in the others.
    #[inline]
    #[target_feature(enable = "sse")]
    fn keep(x: __m128, mask: __m128, fill: __m128) -> __m128 {
        _mm_or_ps(_mm_and_ps(x, mask), fill)
    }

    /// `sqrt(x)` as inner_psy_sub4_SSE computes it from `rsqrtps` and one
    /// Newton-Raphson step: `((y*t - 3) * t) * -0.5` with `y = rsqrt(x)`,
    /// `t = y*x`. A NaN for `x == 0`.
    #[inline]
    #[target_feature(enable = "sse")]
    fn sqrt_nr(x: __m128) -> __m128 {
        let y = _mm_rsqrt_ps(x);
        let t = _mm_mul_ps(y, x);
        let v = _mm_sub_ps(_mm_mul_ps(y, t), _mm_set1_ps(3.0));
        _mm_mul_ps(_mm_mul_ps(v, t), _mm_set1_ps(-0.5))
    }

    /// `1/x` as inner_psy_sub4_SSE computes it from `rcpps` and one
    /// Newton-Raphson step: `(r + r) - (x*r)*r`.
    #[inline]
    #[target_feature(enable = "sse")]
    fn rcp_nr(x: __m128) -> __m128 {
        let r = _mm_rcp_ps(x);
        _mm_sub_ps(_mm_add_ps(r, r), _mm_mul_ps(_mm_mul_ps(x, r), r))
    }

    /// `inner_psy_sub4_C()` for four channels per instruction, with
    /// approximate reciprocals and square roots. It differs from C in more
    /// than rounding:
    ///
    /// * The loop runs `(RO.cw_upper_index - cw_lower_index) >> 2` times,
    ///   where C rounds the quotient up. When the difference is not a
    ///   multiple of four (48000, 32000, 22050 Hz, and 16000 Hz and below)
    ///   the last four lines keep the `RW.cw` they had; nothing else writes
    ///   them after `psymodel_init()`.
    /// * Where C stores 0 (`tmp == 0` or a negative `e3`), and where one of
    ///   the three energies is 0, the result is a NaN. `inner_psy_sub6`
    ///   carries it into `cb`, and `inner_psy_sub3` clips it away.
    ///
    /// The assembly also parks an intermediate value in `RW.cw` before it
    /// stores the result in the same place; that is not visible afterwards.
    ///
    /// Not the same bits as [`inner_psy_sub4_sse_p4`].
    ///
    /// Uses `rcpps` and `rsqrtps`, whose results depend on the CPU (see the
    /// module).
    ///
    /// Ported from `inner_psy_sub4_SSE` in psysse.nas.
    pub(super) fn inner_psy_sub4_sse(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "sse")]
        fn imp(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
            let wsamp_s = &tl.psywork.0[..3 * BLKSIZE_S * 4];
            let energy_s = &tl.energy_s.0;
            let cw = &mut psy.cw.0;
            let zero = _mm_setzero_ps();
            let one = _mm_set1_ps(1.0);
            let half = _mm_set1_ps(0.5);
            let sign = _mm_set1_ps(-0.0);

            let count = ((ro.cw_upper_index - CW_LOWER_INDEX as i32) >> 2) as usize;
            for i in 0..count {
                let j = CW_LOWER_INDEX + i * 4;
                let ka = (2 + i) * 4;
                let kb = (BLKSIZE_S - (2 + i)) * 4;

                let e1 = load4(&energy_s[ka..]);
                let e2 = load4(&energy_s[2 * ENERGY_S_ROW + ka..]);
                let r = sqrt_nr(e1);
                let tmp = sqrt_nr(e2);

                // (E1) ? E1, a, b : 1
                let m1 = _mm_cmpneq_ps(zero, e1);
                let fill = _mm_andnot_ps(m1, one);
                let e1 = keep(e1, m1, fill);
                let b = keep(load4(&wsamp_s[kb..]), m1, fill);
                let a = keep(load4(&wsamp_s[ka..]), m1, fill);
                let re = _mm_mul_ps(a, b);
                let im = _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(a, a), _mm_mul_ps(b, b)), half);

                let r = _mm_sub_ps(_mm_add_ps(r, r), tmp);

                // (E2) ? E2, tmp, a, b : 1
                let m2 = _mm_cmpneq_ps(zero, e2);
                let fill = _mm_andnot_ps(m2, one);
                let e2 = keep(e2, m2, fill);
                let tmp = keep(tmp, m2, fill);
                let a = keep(load4(&wsamp_s[2 * BLKSIZE_S * 4 + ka..]), m2, fill);
                let b = keep(load4(&wsamp_s[2 * BLKSIZE_S * 4 + kb..]), m2, fill);
                let im2 = _mm_add_ps(_mm_mul_ps(im, a), _mm_mul_ps(re, b));
                let re2 = _mm_sub_ps(_mm_mul_ps(a, re), _mm_mul_ps(b, im));

                let den = _mm_mul_ps(tmp, e1);
                let e3 = load4(&energy_s[ENERGY_S_ROW + ka..]);
                let r3 = sqrt_nr(e3);
                // r = r / den
                let rq = _mm_mul_ps(rcp_nr(den), r);
                let tmp = _mm_add_ps(_mm_andnot_ps(sign, r), r3);

                let a = load4(&wsamp_s[BLKSIZE_S * 4 + ka..]);
                let b = load4(&wsamp_s[BLKSIZE_S * 4 + kb..]);
                let s = _mm_add_ps(_mm_mul_ps(re2, b), _mm_mul_ps(im2, a));
                let s = _mm_mul_ps(s, rq);
                // (r*E1) * (r*E1) * E2 - r * (a*I + b*R) + E3
                let u = _mm_mul_ps(rq, e1);
                let u = _mm_mul_ps(_mm_mul_ps(u, u), e2);
                let e3 = _mm_add_ps(_mm_sub_ps(u, s), e3);

                // computable: tmp != 0 and 0 < e3
                let ok = _mm_and_ps(_mm_cmpneq_ps(tmp, zero), _mm_cmplt_ps(zero, e3));
                let e3 = _mm_and_ps(e3, ok);
                let tmp = keep(tmp, ok, _mm_andnot_ps(ok, one));
                // sqrt(e3) / tmp
                let y = _mm_rsqrt_ps(e3);
                let t = _mm_mul_ps(e3, y);
                let v = _mm_sub_ps(_mm_mul_ps(y, t), _mm_set1_ps(3.0));
                let root = _mm_mul_ps(_mm_mul_ps(t, v), _mm_set1_ps(-0.5));
                let c = _mm_mul_ps(rcp_nr(tmp), root);

                store4(&mut cw[j * 4..], c);
                store4(&mut cw[(j + 1) * 4..], c);
                store4(&mut cw[(j + 2) * 4..], c);
                store4(&mut cw[(j + 3) * 4..], c);
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE, which detection reports only for a CPU with
        // SSE.
        unsafe { imp(ro, tl, psy) }
    }

    /// `1/sqrt(x)` and `sqrt(x)` as inner_psy_sub4_SSE_P4 computes them
    /// from `rsqrtps` and one Newton-Raphson step:
    /// `i = (((x * -0.5) * (y*y)) + 1.5) * y` with `y = rsqrt(x)`, and
    /// `x * i`. For `x == 0` both are NaNs, which become 1 and 0.
    #[inline]
    #[target_feature(enable = "sse")]
    fn rsqrt_sqrt_p4(x: __m128) -> (__m128, __m128) {
        let one = _mm_set1_ps(1.0);
        let y = _mm_rsqrt_ps(x);
        let i = _mm_mul_ps(_mm_mul_ps(x, _mm_set1_ps(-0.5)), _mm_mul_ps(y, y));
        let i = _mm_mul_ps(_mm_add_ps(i, _mm_set1_ps(1.5)), y);
        let s = _mm_mul_ps(x, i);
        let ordered = _mm_cmpord_ps(y, i);
        let i = _mm_xor_ps(_mm_and_ps(_mm_xor_ps(i, one), ordered), one);
        (i, _mm_max_ps(s, _mm_setzero_ps()))
    }

    /// `inner_psy_sub4_C()` for four channels per instruction, with
    /// approximate reciprocals and square roots, and with
    /// `(2*sqrt(E1) - sqrt(E2))^2` where C computes the same quantity as
    /// `(r*E1) * (r*E1) * E2`. It runs as often as C, and every NaN on the
    /// way is replaced, so it stores 0 where C does (and where one of the
    /// energies is so small that its square root is not computable).
    ///
    /// Upstream installs it for a CPU with SSE2, but it executes SSE
    /// instructions only.
    ///
    /// Uses `rcpps` and `rsqrtps`, whose results depend on the CPU (see the
    /// module).
    ///
    /// Ported from `inner_psy_sub4_SSE_P4` in psysse.nas.
    pub(super) fn inner_psy_sub4_sse_p4(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "sse")]
        fn imp(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
            let wsamp_s = &tl.psywork.0[..3 * BLKSIZE_S * 4];
            let energy_s = &tl.energy_s.0;
            let cw = &mut psy.cw.0;
            let zero = _mm_setzero_ps();
            let one = _mm_set1_ps(1.0);
            let two = _mm_set1_ps(2.0);
            let sign = _mm_set1_ps(-0.0);

            let mut j = CW_LOWER_INDEX;
            while (j as i32) < ro.cw_upper_index {
                let k = (j + 2) / 4;
                let ka = k * 4;
                let kb = (BLKSIZE_S - k) * 4;

                let e1 = load4(&energy_s[ka..]);
                let e2 = load4(&energy_s[2 * ENERGY_S_ROW + ka..]);
                let (i1, s1) = rsqrt_sqrt_p4(e1);
                let (i2, s2) = rsqrt_sqrt_p4(e2);

                let rsq = _mm_mul_ps(_mm_mul_ps(i1, i1), i2);
                let tmp = _mm_sub_ps(_mm_add_ps(s1, s1), s2);
                let r = _mm_mul_ps(rsq, tmp);

                let e3 = load4(&energy_s[ENERGY_S_ROW + ka..]);
                let abs_tmp = _mm_andnot_ps(sign, tmp);
                let rr = _mm_add_ps(_mm_mul_ps(tmp, tmp), e3);

                // sqrt(E3)
                let y = _mm_rsqrt_ps(e3);
                let x = _mm_mul_ps(e3, _mm_set1_ps(-0.5));
                let root = _mm_mul_ps(e3, y);
                let x = _mm_add_ps(_mm_mul_ps(x, _mm_mul_ps(y, y)), _mm_set1_ps(1.5));
                let root = _mm_max_ps(_mm_mul_ps(x, root), zero);

                // 1 / rrr
                let rrr = _mm_add_ps(root, abs_tmp);
                let inv = _mm_rcp_ps(rrr);
                let x = _mm_sub_ps(two, _mm_mul_ps(rrr, inv));
                let inv = _mm_max_ps(_mm_mul_ps(inv, x), zero);

                // (E1) ? a, b : 1
                let m1 = _mm_cmpneq_ps(e1, zero);
                let fill = _mm_andnot_ps(m1, one);
                let a = keep(load4(&wsamp_s[ka..]), m1, fill);
                let b = keep(load4(&wsamp_s[kb..]), m1, fill);
                let re = _mm_mul_ps(b, a);
                let im = _mm_mul_ps(
                    _mm_sub_ps(_mm_mul_ps(a, a), _mm_mul_ps(b, b)),
                    _mm_set1_ps(0.5),
                );

                // (E2) ? a, b : 1
                let m2 = _mm_cmpneq_ps(zero, e2);
                let fill = _mm_andnot_ps(m2, one);
                let a = keep(load4(&wsamp_s[2 * BLKSIZE_S * 4 + ka..]), m2, fill);
                let b = keep(load4(&wsamp_s[2 * BLKSIZE_S * 4 + kb..]), m2, fill);
                let im2 = _mm_add_ps(_mm_mul_ps(im, a), _mm_mul_ps(re, b));
                let re2 = _mm_sub_ps(_mm_mul_ps(a, re), _mm_mul_ps(b, im));

                let a = load4(&wsamp_s[BLKSIZE_S * 4 + ka..]);
                let b = load4(&wsamp_s[BLKSIZE_S * 4 + kb..]);
                let s = _mm_add_ps(_mm_mul_ps(re2, b), _mm_mul_ps(im2, a));
                let rr = _mm_sub_ps(rr, _mm_mul_ps(s, r));

                // sqrt(rr) * 1/rrr
                let y = _mm_rsqrt_ps(rr);
                let root = _mm_mul_ps(_mm_mul_ps(inv, rr), y);
                let x = _mm_mul_ps(rr, _mm_set1_ps(-0.5));
                let x = _mm_add_ps(_mm_mul_ps(x, _mm_mul_ps(y, y)), _mm_set1_ps(1.5));
                let c = _mm_max_ps(_mm_mul_ps(x, root), zero);

                store4(&mut cw[j * 4..], c);
                store4(&mut cw[(j + 1) * 4..], c);
                store4(&mut cw[(j + 2) * 4..], c);
                store4(&mut cw[(j + 3) * 4..], c);
                j += 4;
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE2, which detection reports only for a CPU with
        // SSE2.
        unsafe { imp(ro, tl, psy) }
    }

    /// `inner_psy_sub5_C()` for four channels per instruction and the three
    /// short blocks side by side; same bits in `RW.en[].s` and `RW.thm[].s`
    /// for finite energies. The work area differs: the partition energies
    /// of block `k` are at `k*CBANDS*4` of `tl.psywork` and its thresholds
    /// at `(3+k)*CBANDS*4`.
    ///
    /// Upstream has two routines for this, which differ in instruction
    /// selection only and give the same bits; this one function stands for
    /// both. (`inner_psy_sub5_SSE` picks one of two store sequences by the
    /// alignment of its destination, and would run on from the first into
    /// the second after the last band; where upstream places `RW.en`, the
    /// last band takes the second.)
    ///
    /// Ported from `inner_psy_sub5_SSE` and `inner_psy_sub5_SSE_P7` in
    /// psysse.nas.
    pub(super) fn inner_psy_sub5_sse(ro: &Ro, tl: &mut ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "sse")]
        fn imp(ro: &Ro, tl: &mut ThreadData, psy: &mut RwPsy) {
            const BLOCK: usize = CBANDS * 4;
            let energy_s = &tl.energy_s.0;
            let work = &mut tl.psywork.0[..BLOCK * 6];

            let mut j = 0;
            for b in 0..ro.npart_s_orig as usize {
                let mut ecb = [_mm_setzero_ps(); 3];
                for k in 0..3 {
                    ecb[k] = load4(&energy_s[k * ENERGY_S_ROW + j * 4..]);
                }
                j += 1;
                for _ in 1..ro.numlines_s[b] {
                    for k in 0..3 {
                        ecb[k] = _mm_add_ps(ecb[k], load4(&energy_s[k * ENERGY_S_ROW + j * 4..]));
                    }
                    j += 1;
                }
                for k in 0..3 {
                    store4(&mut work[k * BLOCK + b * 4..], ecb[k]);
                }
            }

            let floor = _mm_set1_ps(1.0e-6);
            for b in 0..ro.npart_s as usize {
                let first = ro.s3ind_s[b][0] as usize;
                let last = ro.s3ind_s[b][1] as usize;
                let mut ecb = [_mm_setzero_ps(); 3];
                let s3 = _mm_set1_ps(ro.s3_s[b][first]);
                for k in 0..3 {
                    ecb[k] = _mm_mul_ps(load4(&work[k * BLOCK + first * 4..]), s3);
                }
                for i in first + 1..=last {
                    let s3 = _mm_set1_ps(ro.s3_s[b][i]);
                    for k in 0..3 {
                        let eb = load4(&work[k * BLOCK + i * 4..]);
                        ecb[k] = _mm_add_ps(ecb[k], _mm_mul_ps(eb, s3));
                    }
                }
                let snr = _mm_set1_ps(ro.snr_s[b]);
                for k in 0..3 {
                    let thr = _mm_max_ps(_mm_mul_ps(ecb[k], snr), floor);
                    store4(&mut work[(3 + k) * BLOCK + b * 4..], thr);
                }
            }

            let half = _mm_set1_ps(0.5);
            for b in 0..SBMAX_S {
                let bu = ro.bu_s[b] as usize;
                let bo = ro.bo_s[b] as usize;
                // sums[k]: enn of block k; sums[3 + k]: thm of block k
                let mut sums = [_mm_setzero_ps(); 6];
                for n in 0..6 {
                    let ends = _mm_add_ps(
                        load4(&work[n * BLOCK + bu * 4..]),
                        load4(&work[n * BLOCK + bo * 4..]),
                    );
                    sums[n] = _mm_mul_ps(ends, half);
                }
                for i in bu + 1..bo {
                    for n in 0..6 {
                        sums[n] = _mm_add_ps(sums[n], load4(&work[n * BLOCK + i * 4..]));
                    }
                }
                for k in 0..3 {
                    let mut enn = [0.0f32; 4];
                    let mut thm = [0.0f32; 4];
                    store4(&mut enn, sums[k]);
                    store4(&mut thm, sums[3 + k]);
                    for chn in 0..4 {
                        psy.en[chn].s[b][k] = enn[chn];
                        psy.thm[chn].s[b][k] = thm[chn];
                    }
                }
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE or MU_T_SSE2, which detection reports only for
        // a CPU with SSE.
        unsafe { imp(ro, tl, psy) }
    }

    /// `inner_psy_sub6_C()` for four channels per instruction. `eb` gets
    /// the same bits as from C, and so does `cb` below
    /// `RO.npart_l_pre_max`; from there on `cb` is `ebb * 0.4` in single
    /// precision, where C multiplies in double.
    ///
    /// Ported from `inner_psy_sub6_SSE` in psysse.nas.
    pub(super) fn inner_psy_sub6_sse(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy) {
        #[target_feature(enable = "sse")]
        fn imp(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy) {
            let energy = &tl.energy.0;
            let cw = &psy.cw.0;
            let (eb, cb) = tl.psywork.0[..CBANDS * 8].split_at_mut(CBANDS * 4);
            let mut b = 0;
            let mut j = 0;
            while b < ro.npart_l_pre_max as usize {
                let mut ebb = load4(&energy[j * 4..]);
                let mut cbb = _mm_mul_ps(ebb, load4(&cw[j * 4..]));
                j += 1;
                for _ in 1..ro.numlines_l[b] {
                    let e = load4(&energy[j * 4..]);
                    ebb = _mm_add_ps(ebb, e);
                    cbb = _mm_add_ps(cbb, _mm_mul_ps(e, load4(&cw[j * 4..])));
                    j += 1;
                }
                store4(&mut eb[b * 4..], ebb);
                store4(&mut cb[b * 4..], cbb);
                b += 1;
            }

            let factor = _mm_set1_ps(0.4);
            while b < ro.npart_l_orig as usize {
                let mut ebb = load4(&energy[j * 4..]);
                j += 1;
                for _ in 1..ro.numlines_l[b] {
                    ebb = _mm_add_ps(ebb, load4(&energy[j * 4..]));
                    j += 1;
                }
                store4(&mut eb[b * 4..], ebb);
                store4(&mut cb[b * 4..], _mm_mul_ps(ebb, factor));
                b += 1;
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has MU_T_SSE or MU_T_SSE2, which detection reports only for
        // a CPU with SSE.
        unsafe { imp(ro, tl, psy) }
    }
}

/// AVX2 (with FMA) and AVX-512 versions of the dispatched routines. Upstream
/// has no counterpart: the reference is the scalar version, and the results
/// may differ from it in rounding (fused multiply-add, another order of
/// additions, single precision where C goes through double).
///
/// They follow the C formulas, not the SSE routines: exact divisions and
/// square roots, the loop counts of C, and no NaN where C has none, so the
/// results do not depend on the CPU. A vector holds two (AVX2) or four
/// (AVX-512) spectral lines or partition bands of the four interleaved
/// channels, or eight or sixteen values of one channel.
///
/// What the routines pass on to each other (`tl.energy`, `tl.energy_s`,
/// `RW.cw`, and `eb`, `cb` and `thr` in `tl.psywork`) has the layout of the
/// C and SSE versions, so a version of one routine works with any version
/// of the others. What `inner_psy_sub5` keeps in `tl.psywork` is read by
/// nothing else.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::sse::{A2, B2, C2, COEF3, LIMIT_L_F, LIMIT_U_F, LOG_E_2_F, SQRT2_F};
    use super::{
        BLKSIZE, BLKSIZE_S, CBANDS, CW_LOWER_INDEX, ENERGY_S_ROW, LIMIT_L, LIMIT_L_VAL, LIMIT_U,
        LIMIT_U_VAL, RPELEV, RPELEV2, Ro, RwPsy, SBMAX_S, SHORT_TYPE, TONALITY_TBL_NUM, ThreadData,
        inner_psy_sub4_c,
    };
    use crate::api::{MU_T_AVX2, MU_T_AVX512F};

    /// The unit bits the `_avx2` functions need. Each of them is compiled
    /// with `#[target_feature(enable = "avx2,fma")]`, and `MU_T_AVX2` stands
    /// for AVX2 together with FMA.
    pub(super) const AVX2_UNIT: u32 = MU_T_AVX2;
    /// The unit bits the `_avx512` functions need. Each of them is compiled
    /// with `#[target_feature(enable = "avx512f")]` and uses no other
    /// AVX-512 subset.
    pub(super) const AVX512_UNIT: u32 = MU_T_AVX512F;

    /// The largest float that C, which compares in double, finds
    /// `<= LIMIT_L`.
    const LIMIT_L_LE: f32 = {
        let f = LIMIT_L as f32;
        if f as f64 <= LIMIT_L {
            f
        } else {
            f32::from_bits(f.to_bits() - 1)
        }
    };
    /// The smallest float that C finds `>= LIMIT_U`.
    const LIMIT_U_GE: f32 = {
        let f = LIMIT_U as f32;
        if f as f64 >= LIMIT_U {
            f
        } else {
            f32::from_bits(f.to_bits() + 1)
        }
    };

    // `tonality8()` and `tonality16()` clip a ratio to [LIMIT_L_F, LIMIT_U_F]
    // and scale it to an index; `tonalityTbl` must have an entry for the
    // largest one.
    const _: () = assert!((LIMIT_U_F - LIMIT_L_F) * COEF3 < (TONALITY_TBL_NUM + 1) as f32);

    /// The first four floats of `s`.
    #[inline]
    #[target_feature(enable = "avx")]
    fn load4(s: &[f32]) -> __m128 {
        let a: &[f32; 4] = s.first_chunk().unwrap();
        // SAFETY: `a` is four readable floats, and the load is unaligned.
        unsafe { _mm_loadu_ps(a.as_ptr()) }
    }

    /// Writes `v` to the first four floats of `s`.
    #[inline]
    #[target_feature(enable = "avx")]
    fn store4(s: &mut [f32], v: __m128) {
        let a: &mut [f32; 4] = s.first_chunk_mut().unwrap();
        // SAFETY: `a` is four writable floats, and the store is unaligned.
        unsafe { _mm_storeu_ps(a.as_mut_ptr(), v) }
    }

    /// The first eight floats of `s`.
    #[inline]
    #[target_feature(enable = "avx")]
    fn load8(s: &[f32]) -> __m256 {
        let a: &[f32; 8] = s.first_chunk().unwrap();
        // SAFETY: `a` is eight readable floats, and the load is unaligned.
        unsafe { _mm256_loadu_ps(a.as_ptr()) }
    }

    /// Writes `v` to the first eight floats of `s`.
    #[inline]
    #[target_feature(enable = "avx")]
    fn store8(s: &mut [f32], v: __m256) {
        let a: &mut [f32; 8] = s.first_chunk_mut().unwrap();
        // SAFETY: `a` is eight writable floats, and the store is unaligned.
        unsafe { _mm256_storeu_ps(a.as_mut_ptr(), v) }
    }

    /// The first sixteen floats of `s`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load16(s: &[f32]) -> __m512 {
        let a: &[f32; 16] = s.first_chunk().unwrap();
        // SAFETY: `a` is sixteen readable floats, and the load is unaligned.
        unsafe { _mm512_loadu_ps(a.as_ptr()) }
    }

    /// Writes `v` to the first sixteen floats of `s`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store16(s: &mut [f32], v: __m512) {
        let a: &mut [f32; 16] = s.first_chunk_mut().unwrap();
        // SAFETY: `a` is sixteen writable floats, and the store is unaligned.
        unsafe { _mm512_storeu_ps(a.as_mut_ptr(), v) }
    }

    /// The sum of the two halves of `v`.
    #[inline]
    #[target_feature(enable = "avx")]
    fn fold8(v: __m256) -> __m128 {
        _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v))
    }

    /// The sum of the two halves of `v`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn fold16(v: __m512) -> __m256 {
        let high = _mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v));
        _mm256_add_ps(_mm512_castps512_ps256(v), _mm256_castpd_ps(high))
    }

    /// The sum of the eight floats of `v`.
    #[inline]
    #[target_feature(enable = "avx")]
    fn hsum8(v: __m256) -> f32 {
        let s = fold8(v);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }

    /// The sums of the eight floats of each of four vectors.
    #[inline]
    #[target_feature(enable = "avx")]
    fn hsum8x4(v: [__m256; 4]) -> __m128 {
        let s01 = _mm256_hadd_ps(v[0], v[1]);
        let s23 = _mm256_hadd_ps(v[2], v[3]);
        fold8(_mm256_hadd_ps(s01, s23))
    }

    /// A mask for `_mm256_maskload_ps`: the first `n` lanes, `n` below 8.
    #[inline]
    #[target_feature(enable = "avx")]
    fn tail_mask8(n: usize) -> __m256i {
        const LANES: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
        let a: &[i32; 8] = LANES[8 - n..].first_chunk().unwrap();
        // SAFETY: `a` is eight readable integers, and the load is unaligned.
        unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
    }

    /// `table[b]` in the low four lanes and `table[b + 1]` in the high four.
    #[inline]
    #[target_feature(enable = "avx")]
    fn per_band8(table: &[f32; CBANDS], b: usize) -> __m256 {
        _mm256_set_m128(_mm_set1_ps(table[b + 1]), _mm_set1_ps(table[b]))
    }

    /// Each of the four floats of `v` in four lanes.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn per_band16(v: __m128) -> __m512 {
        let lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        _mm512_permutexvar_ps(lanes, _mm512_castps128_ps512(v))
    }

    /// The entries of `tonalityTbl` at four indices: the values and the
    /// slopes.
    ///
    /// A gather instruction would load them at once, but gathers are slow on
    /// too many CPUs (measured here on Zen 4: twice the time of this).
    #[inline]
    #[target_feature(enable = "avx")]
    fn table_entries(tbl: &[f32; (TONALITY_TBL_NUM + 1) * 2], idx: &[i32]) -> (__m128, __m128) {
        let entry = |i: i32| {
            let pair: &[f32; 2] = tbl[i as usize * 2..].first_chunk().unwrap();
            // SAFETY: `pair` is eight readable bytes, and the load is
            // unaligned.
            unsafe { _mm_castpd_ps(_mm_load_sd(pair.as_ptr().cast())) }
        };
        let e01 = _mm_movelh_ps(entry(idx[0]), entry(idx[1]));
        let e23 = _mm_movelh_ps(entry(idx[2]), entry(idx[3]));
        (
            _mm_shuffle_ps::<0x88>(e01, e23),
            _mm_shuffle_ps::<0xDD>(e01, e23),
        )
    }

    /// From the ratio ctb/ecb to the amount the spreading function is
    /// reduced by, as `inner_psy_sub3_C()` computes it: clipping in
    /// [LIMIT_L, LIMIT_U], which also turns a NaN into LIMIT_L, and
    /// interpolation in `tonalityTbl`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn tonality8(tbl: &[f32; (TONALITY_TBL_NUM + 1) * 2], ratio: __m256) -> __m256 {
        let limit_l = _mm256_set1_ps(LIMIT_L_F);
        let ratio = _mm256_max_ps(ratio, limit_l);
        let ratio = _mm256_min_ps(ratio, _mm256_set1_ps(LIMIT_U_F));
        let t = _mm256_mul_ps(_mm256_sub_ps(ratio, limit_l), _mm256_set1_ps(COEF3));
        let idx = _mm256_cvttps_epi32(t);
        let frac = _mm256_sub_ps(t, _mm256_cvtepi32_ps(idx));
        let mut i = [0i32; 8];
        // SAFETY: `i` is eight writable integers, and the store is unaligned.
        unsafe { _mm256_storeu_si256(i.as_mut_ptr().cast(), idx) };
        let (value_low, slope_low) = table_entries(tbl, &i[..4]);
        let (value_high, slope_high) = table_entries(tbl, &i[4..]);
        let value = _mm256_set_m128(value_high, value_low);
        let slope = _mm256_set_m128(slope_high, slope_low);
        _mm256_fmadd_ps(frac, slope, value)
    }

    /// [`tonality8`] for sixteen ratios.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn tonality16(tbl: &[f32; (TONALITY_TBL_NUM + 1) * 2], ratio: __m512) -> __m512 {
        let limit_l = _mm512_set1_ps(LIMIT_L_F);
        let ratio = _mm512_max_ps(ratio, limit_l);
        let ratio = _mm512_min_ps(ratio, _mm512_set1_ps(LIMIT_U_F));
        let t = _mm512_mul_ps(_mm512_sub_ps(ratio, limit_l), _mm512_set1_ps(COEF3));
        let idx = _mm512_cvttps_epi32(t);
        let frac = _mm512_sub_ps(t, _mm512_cvtepi32_ps(idx));
        let mut i = [0i32; 16];
        // SAFETY: `i` is sixteen writable integers, and the store is
        // unaligned.
        unsafe { _mm512_storeu_si512(i.as_mut_ptr().cast(), idx) };
        let (value, slope) = table_entries(tbl, &i[..4]);
        let mut value = _mm512_castps128_ps512(value);
        let mut slope = _mm512_castps128_ps512(slope);
        let (v, s) = table_entries(tbl, &i[4..8]);
        value = _mm512_insertf32x4::<1>(value, v);
        slope = _mm512_insertf32x4::<1>(slope, s);
        let (v, s) = table_entries(tbl, &i[8..12]);
        value = _mm512_insertf32x4::<2>(value, v);
        slope = _mm512_insertf32x4::<2>(slope, s);
        let (v, s) = table_entries(tbl, &i[12..]);
        value = _mm512_insertf32x4::<3>(value, v);
        slope = _mm512_insertf32x4::<3>(slope, s);
        _mm512_fmadd_ps(frac, slope, value)
    }

    /// `logC()` for eight positive values, in single precision.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn log8(x: __m256) -> __m256 {
        let bits = _mm256_castps_si256(x);
        let e = _mm256_sub_epi32(_mm256_srli_epi32::<23>(bits), _mm256_set1_epi32(127));
        let mantissa = _mm256_and_si256(bits, _mm256_set1_epi32(0x007F_FFFF));
        let a = _mm256_or_ps(_mm256_castsi256_ps(mantissa), _mm256_set1_ps(1.0));
        let sqrt2 = _mm256_set1_ps(SQRT2_F);
        let z = _mm256_div_ps(_mm256_sub_ps(a, sqrt2), _mm256_add_ps(a, sqrt2));
        let zz = _mm256_mul_ps(z, z);
        let p = _mm256_fmadd_ps(zz, _mm256_set1_ps(C2), _mm256_set1_ps(B2));
        let p = _mm256_fmadd_ps(p, zz, _mm256_set1_ps(A2));
        let e = _mm256_add_ps(_mm256_cvtepi32_ps(e), _mm256_set1_ps(0.5));
        _mm256_fmadd_ps(z, p, _mm256_mul_ps(e, _mm256_set1_ps(LOG_E_2_F)))
    }

    /// `logC()` for sixteen positive values, in single precision.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn log16(x: __m512) -> __m512 {
        let bits = _mm512_castps_si512(x);
        let e = _mm512_sub_epi32(_mm512_srli_epi32::<23>(bits), _mm512_set1_epi32(127));
        let mantissa = _mm512_and_si512(bits, _mm512_set1_epi32(0x007F_FFFF));
        let one = _mm512_castps_si512(_mm512_set1_ps(1.0));
        let a = _mm512_castsi512_ps(_mm512_or_si512(mantissa, one));
        let sqrt2 = _mm512_set1_ps(SQRT2_F);
        let z = _mm512_div_ps(_mm512_sub_ps(a, sqrt2), _mm512_add_ps(a, sqrt2));
        let zz = _mm512_mul_ps(z, z);
        let p = _mm512_fmadd_ps(zz, _mm512_set1_ps(C2), _mm512_set1_ps(B2));
        let p = _mm512_fmadd_ps(p, zz, _mm512_set1_ps(A2));
        let e = _mm512_add_ps(_mm512_cvtepi32_ps(e), _mm512_set1_ps(0.5));
        _mm512_fmadd_ps(z, p, _mm512_mul_ps(e, _mm512_set1_ps(LOG_E_2_F)))
    }

    /// `convolute_energy_C()`: the sums over the spreading function eight
    /// partition bands at a time, then the tonality and the pre-echo control
    /// for eight bands at a time. Follows the branches of C, with its
    /// constants `LIMIT_L_VAL` and `LIMIT_U_VAL` at and beyond the ends of
    /// the tonality range. Only where C would look up a NaN ratio (an
    /// infinite energy) the result differs in more than rounding: it is
    /// finite here.
    pub(super) fn convolute_energy_avx2(
        ro: &Ro,
        type_flag: bool,
        eb: &[f32; CBANDS],
        cb: &[f32; CBANDS],
        thr: &mut [f32; CBANDS],
        nb_12: &mut [f32; CBANDS * 2],
    ) {
        #[target_feature(enable = "avx2,fma")]
        fn imp(
            ro: &Ro,
            type_flag: bool,
            eb: &[f32; CBANDS],
            cb: &[f32; CBANDS],
            thr: &mut [f32; CBANDS],
            nb_12: &mut [f32; CBANDS * 2],
        ) {
            let npart_l = ro.npart_l as usize;
            let mut ecb_t = [0.0f32; CBANDS];
            let mut ctb_t = [0.0f32; CBANDS];
            for b in 0..npart_l {
                let first = ro.s3ind[b][0] as usize;
                let last = ro.s3ind[b][1] as usize;
                let s3 = &ro.s3_l[b][..=last];
                let eb = &eb[..=last];
                let cb = &cb[..=last];
                let mut e = _mm256_setzero_ps();
                let mut c = _mm256_setzero_ps();
                let mut k = first;
                while k + 8 <= last + 1 {
                    let s = load8(&s3[k..]);
                    e = _mm256_fmadd_ps(s, load8(&eb[k..]), e);
                    c = _mm256_fmadd_ps(s, load8(&cb[k..]), c);
                    k += 8;
                }
                if k <= last {
                    let mask = tail_mask8(last + 1 - k);
                    // SAFETY: the mask keeps each load to the `last + 1 - k`
                    // floats that its slice has from `k` on.
                    let (s, ev, cv) = unsafe {
                        (
                            _mm256_maskload_ps(s3[k..].as_ptr(), mask),
                            _mm256_maskload_ps(eb[k..].as_ptr(), mask),
                            _mm256_maskload_ps(cb[k..].as_ptr(), mask),
                        )
                    };
                    e = _mm256_fmadd_ps(s, ev, e);
                    c = _mm256_fmadd_ps(s, cv, c);
                }
                ecb_t[b] = hsum8(e);
                ctb_t[b] = hsum8(c);
            }

            let zero = _mm256_setzero_ps();
            for b in (0..npart_l).step_by(8) {
                let n = (npart_l - b).min(8);
                let ecb = load8(&ecb_t[b..]);
                let ctb = load8(&ctb_t[b..]);

                let ratio = _mm256_div_ps(ctb, ecb);
                let t = tonality8(&ro.tonality_tbl, ratio);
                let above = _mm256_cmp_ps::<_CMP_GE_OQ>(ratio, _mm256_set1_ps(LIMIT_U_GE));
                let t = _mm256_blendv_ps(t, _mm256_set1_ps(LIMIT_U_VAL as f32), above);
                let below = _mm256_cmp_ps::<_CMP_LE_OQ>(ratio, _mm256_set1_ps(LIMIT_L_LE));
                let t = _mm256_blendv_ps(t, _mm256_set1_ps(LIMIT_L_VAL as f32), below);
                // without energy, C leaves the factor at 0
                let t = _mm256_and_ps(t, _mm256_cmp_ps::<_CMP_NEQ_UQ>(ecb, zero));
                let t = _mm256_min_ps(load8(&ro.minval[b..]), t);
                let ecb = _mm256_mul_ps(ecb, t);

                // nb_12 holds the pairs (one granule ago, two granules ago)
                let x = load8(&nb_12[b * 2..]);
                let y = load8(&nb_12[b * 2 + 8..]);
                let nb_1 = _mm256_shuffle_ps::<0x88>(x, y);
                let nb_1 = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(nb_1)));
                let nb_2 = _mm256_shuffle_ps::<0xDD>(x, y);
                let nb_2 = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(nb_2)));
                let th = if type_flag {
                    ecb
                } else {
                    let limit = _mm256_min_ps(
                        _mm256_mul_ps(_mm256_set1_ps(RPELEV), nb_1),
                        _mm256_mul_ps(_mm256_set1_ps(RPELEV2), nb_2),
                    );
                    _mm256_min_ps(ecb, limit)
                };
                let low = _mm256_unpacklo_ps(ecb, nb_1);
                let high = _mm256_unpackhi_ps(ecb, nb_1);
                let x = _mm256_permute2f128_ps::<0x20>(low, high);
                let y = _mm256_permute2f128_ps::<0x31>(low, high);
                if n == 8 {
                    store8(&mut thr[b..], th);
                    store8(&mut nb_12[b * 2..], x);
                    store8(&mut nb_12[b * 2 + 8..], y);
                } else {
                    // The bands from npart_l on keep what they have.
                    let mut t = [0.0f32; 8];
                    let mut p = [0.0f32; 16];
                    store8(&mut t, th);
                    store8(&mut p, x);
                    store8(&mut p[8..], y);
                    thr[b..b + n].copy_from_slice(&t[..n]);
                    nb_12[b * 2..(b + n) * 2].copy_from_slice(&p[..n * 2]);
                }
            }
        }
        // SAFETY: setup_convolute_energy() installs this function only when
        // `unit` has AVX2_UNIT, which detection reports only for a CPU with
        // AVX2 and FMA.
        unsafe { imp(ro, type_flag, eb, cb, thr, nb_12) }
    }

    /// The energies of lines `j` and `j + 1` of the four interleaved spectra
    /// `w` of `n` points each, with the bits of C: `(re*re + im*im) * 0.5`,
    /// not fused.
    #[inline]
    #[target_feature(enable = "avx")]
    fn line_energy2(w: &[f32], n: usize, j: usize) -> __m256 {
        let re = load8(&w[j * 4..]);
        // lines n-j-1 and n-j, to be swapped
        let im = load8(&w[(n - j - 1) * 4..]);
        let im = _mm256_permute2f128_ps::<1>(im, im);
        _mm256_mul_ps(
            _mm256_add_ps(_mm256_mul_ps(re, re), _mm256_mul_ps(im, im)),
            _mm256_set1_ps(0.5),
        )
    }

    /// `inner_psy_sub1_C()` for two lines of four channels per instruction.
    /// `tl.energy` gets the same bits as from C. `RW.tot_ener` is added up
    /// in four partial sums.
    pub(super) fn inner_psy_sub1_avx2(tl: &mut ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "avx2,fma")]
        fn imp(tl: &mut ThreadData, psy: &mut RwPsy) {
            let w = &tl.psywork.0[..BLKSIZE * 4];
            let energy = &mut tl.energy.0;

            let w0 = load4(w);
            let e0 = _mm_mul_ps(w0, w0);
            store4(energy, e0);
            // lines 1 to 10 do not count for the totals
            for j in (1..=9).step_by(2) {
                store8(&mut energy[j * 4..], line_energy2(w, BLKSIZE, j));
            }
            let mut tot_a = line_energy2(w, BLKSIZE, 11);
            store8(&mut energy[11 * 4..], tot_a);
            let mut tot_b = _mm256_setzero_ps();
            for j in (13..=BLKSIZE / 2 - 3).step_by(4) {
                let a = line_energy2(w, BLKSIZE, j);
                let b = line_energy2(w, BLKSIZE, j + 2);
                store8(&mut energy[j * 4..], a);
                store8(&mut energy[(j + 2) * 4..], b);
                tot_a = _mm256_add_ps(tot_a, a);
                tot_b = _mm256_add_ps(tot_b, b);
            }
            let tot = fold8(_mm256_add_ps(tot_a, tot_b));
            store4(&mut psy.tot_ener, _mm_add_ps(e0, tot));
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX2_UNIT, which detection reports only for a CPU with
        // AVX2 and FMA.
        unsafe { imp(tl, psy) }
    }

    /// `inner_psy_sub2_C()` for two lines of four channels per instruction;
    /// same bits.
    pub(super) fn inner_psy_sub2_avx2(tl: &mut ThreadData) {
        #[target_feature(enable = "avx2,fma")]
        fn imp(tl: &mut ThreadData) {
            for b in 0..3 {
                let w = &tl.psywork.0[b * BLKSIZE_S * 4..][..BLKSIZE_S * 4];
                let energy = &mut tl.energy_s.0[b * ENERGY_S_ROW..][..ENERGY_S_ROW];
                let w0 = load4(w);
                store4(energy, _mm_mul_ps(w0, w0));
                for j in (1..=BLKSIZE_S / 2).step_by(2) {
                    store8(&mut energy[j * 4..], line_energy2(w, BLKSIZE_S, j));
                }
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX2_UNIT, which detection reports only for a CPU with
        // AVX2 and FMA.
        unsafe { imp(tl) }
    }

    /// Room behind the last band for the lanes of a 256-bit load.
    const PAD8: usize = CBANDS + 8;
    /// Room behind the last band for the lanes of a 512-bit load.
    const PAD16: usize = CBANDS + 16;

    /// Copies the first `bands` bands of `src`, `[band][channel]`, to
    /// `dest`, `[channel][band]`, so that the bands of one channel can be
    /// loaded side by side. `dest` is zero where nothing is copied to.
    #[inline]
    #[target_feature(enable = "avx")]
    fn by_channel<const N: usize>(src: &[f32], bands: usize, dest: &mut [[f32; N]; 4]) {
        let bands = bands.min(CBANDS);
        for k in (0..bands).step_by(4) {
            let r0 = load4(&src[k * 4..]);
            let r1 = load4(&src[(k + 1) * 4..]);
            let r2 = load4(&src[(k + 2) * 4..]);
            let r3 = load4(&src[(k + 3) * 4..]);
            let t0 = _mm_unpacklo_ps(r0, r1);
            let t1 = _mm_unpacklo_ps(r2, r3);
            let t2 = _mm_unpackhi_ps(r0, r1);
            let t3 = _mm_unpackhi_ps(r2, r3);
            store4(&mut dest[0][k..], _mm_movelh_ps(t0, t1));
            store4(&mut dest[1][k..], _mm_movehl_ps(t1, t0));
            store4(&mut dest[2][k..], _mm_movelh_ps(t2, t3));
            store4(&mut dest[3][k..], _mm_movehl_ps(t3, t2));
        }
        // The last four may reach beyond `bands`, into values that are not
        // partition energies.
        for k in bands..bands.next_multiple_of(4) {
            for chn in 0..4 {
                dest[chn][k] = 0.0;
            }
        }
    }

    /// The partitioned energy `eb` and unpredictability `cb` of four
    /// channels convolved with the spreading function, for every partition
    /// band, into `ecb` and `tbb` (`[band][channel]`): eight bands of the
    /// spreading function per instruction.
    #[target_feature(enable = "avx2,fma")]
    fn spread8(
        ro: &Ro,
        eb: &[f32],
        cb: &[f32],
        ecb: &mut [f32; CBANDS * 4],
        tbb: &mut [f32; CBANDS * 4],
    ) {
        let mut ebc = [[0.0f32; PAD8]; 4];
        let mut cbc = [[0.0f32; PAD8]; 4];
        by_channel(eb, ro.npart_l_orig as usize, &mut ebc);
        by_channel(cb, ro.npart_l_orig as usize, &mut cbc);
        for b in 0..ro.npart_l as usize {
            let first = ro.s3ind[b][0] as usize;
            let last = ro.s3ind[b][1] as usize;
            let s3 = &ro.s3_l[b][..=last];
            let mut e = [_mm256_setzero_ps(); 4];
            let mut t = [_mm256_setzero_ps(); 4];
            let mut k = first;
            while k + 8 <= last + 1 {
                let s = load8(&s3[k..]);
                for chn in 0..4 {
                    e[chn] = _mm256_fmadd_ps(s, load8(&ebc[chn][k..]), e[chn]);
                    t[chn] = _mm256_fmadd_ps(s, load8(&cbc[chn][k..]), t[chn]);
                }
                k += 8;
            }
            if k <= last {
                // SAFETY: the mask keeps the load to the `last + 1 - k`
                // floats that `s3` has from `k` on.
                let s = unsafe { _mm256_maskload_ps(s3[k..].as_ptr(), tail_mask8(last + 1 - k)) };
                for chn in 0..4 {
                    e[chn] = _mm256_fmadd_ps(s, load8(&ebc[chn][k..]), e[chn]);
                    t[chn] = _mm256_fmadd_ps(s, load8(&cbc[chn][k..]), t[chn]);
                }
            }
            store4(&mut ecb[b * 4..], hsum8x4(e));
            store4(&mut tbb[b * 4..], hsum8x4(t));
        }
    }

    /// `inner_psy_sub3_C()`: the sums over the spreading function eight
    /// partition bands at a time, then the tonality, the pre-echo control
    /// and the perceptual entropy for two bands of four channels at a time,
    /// in single precision.
    pub(super) fn inner_psy_sub3_avx2(
        ro: &Ro,
        psy: &mut RwPsy,
        eb: &[f32],
        cb: &[f32],
        thr: &mut [f32],
    ) {
        #[target_feature(enable = "avx2,fma")]
        fn imp(ro: &Ro, psy: &mut RwPsy, eb: &[f32], cb: &[f32], thr: &mut [f32]) {
            let npart_l = ro.npart_l as usize;
            let mut ecb_t = [0.0f32; CBANDS * 4];
            let mut tbb_t = [0.0f32; CBANDS * 4];
            spread8(ro, eb, cb, &mut ecb_t, &mut tbb_t);

            // L and M follow the block type of the left channel, R and S the
            // one of the right channel.
            let s0 = -((psy.blocktype_old[0] == SHORT_TYPE) as i32);
            let s1 = -((psy.blocktype_old[1] == SHORT_TYPE) as i32);
            let short = _mm256_castsi256_ps(_mm256_setr_epi32(s0, s1, s0, s1, s0, s1, s0, s1));
            let low_half = _mm256_castsi256_ps(_mm256_setr_epi32(-1, -1, -1, -1, 0, 0, 0, 0));
            let nb_12 = psy.nb_12.0.as_flattened_mut();
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let mut pe = _mm256_setzero_ps();
            for b in (0..npart_l).step_by(2) {
                // Without a second band the high lanes compute on zeros and
                // on what the tables hold; nothing of it is kept.
                let pair = b + 1 < npart_l;
                let ecb = load8(&ecb_t[b * 4..]);
                let tbb = load8(&tbb_t[b * 4..]);

                let has_energy = _mm256_cmp_ps::<_CMP_NEQ_UQ>(ecb, zero);
                let ratio = _mm256_and_ps(_mm256_div_ps(tbb, ecb), has_energy);
                let t = tonality8(&ro.tonality_tbl, ratio);
                let t = _mm256_min_ps(per_band8(&ro.minval, b), t);
                let ecb = _mm256_mul_ps(ecb, t);

                let x = load8(&nb_12[b * 8..]);
                let y = load8(&nb_12[(b + 1) * 8..]);
                let nb_1 = _mm256_permute2f128_ps::<0x20>(x, y);
                let nb_2 = _mm256_permute2f128_ps::<0x31>(x, y);
                let limit = _mm256_min_ps(
                    _mm256_mul_ps(_mm256_set1_ps(RPELEV), nb_1),
                    _mm256_mul_ps(_mm256_set1_ps(RPELEV2), nb_2),
                );
                let th = _mm256_blendv_ps(_mm256_min_ps(ecb, limit), ecb, short);
                store8(
                    &mut nb_12[b * 8..],
                    _mm256_permute2f128_ps::<0x20>(ecb, nb_1),
                );
                if pair {
                    store8(
                        &mut nb_12[(b + 1) * 8..],
                        _mm256_permute2f128_ps::<0x31>(ecb, nb_1),
                    );
                    store8(&mut thr[b * 4..], th);
                } else {
                    store4(&mut thr[b * 4..], _mm256_castps256_ps128(th));
                }

                let ebb = load8(&eb[b * 4..]);
                let th = _mm256_max_ps(th, per_band8(&ro.ath.cb, b));
                let has_energy = _mm256_cmp_ps::<_CMP_NEQ_UQ>(ebb, zero);
                let th = _mm256_blendv_ps(one, _mm256_div_ps(th, ebb), has_energy);
                let th = _mm256_min_ps(th, one);
                let num = _mm256_set_m128(
                    _mm_set1_ps(ro.numlines_l[b + 1] as f32),
                    _mm_set1_ps(ro.numlines_l[b] as f32),
                );
                let mut term = _mm256_mul_ps(num, log8(th));
                if !pair {
                    term = _mm256_and_ps(term, low_half);
                }
                pe = _mm256_sub_ps(pe, term);
            }
            store4(&mut psy.pe, fold8(pe));
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX2_UNIT, which detection reports only for a CPU with
        // AVX2 and FMA.
        unsafe { imp(ro, psy, eb, cb, thr) }
    }

    /// `inner_psy_sub4_C()` for two rounds of its loop, `e`, `a` and `b`
    /// holding the energies and the FFT values `wsamp_s[..][k]` and
    /// `wsamp_s[..][BLKSIZE_s - k]` of the three short blocks: exact square
    /// roots and divisions, in single precision, and 0 where C stores 0.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn unpredictability8(e: [__m256; 3], a: [__m256; 3], b: [__m256; 3]) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);

        let silent = _mm256_cmp_ps::<_CMP_EQ_OQ>(e[0], zero);
        let r = _mm256_sqrt_ps(e[0]);
        let e1 = _mm256_blendv_ps(e[0], one, silent);
        let a1 = _mm256_blendv_ps(a[0], one, silent);
        let b1 = _mm256_blendv_ps(b[0], one, silent);
        let re = _mm256_mul_ps(a1, b1);
        let im = _mm256_mul_ps(
            _mm256_fmsub_ps(a1, a1, _mm256_mul_ps(b1, b1)),
            _mm256_set1_ps(0.5),
        );

        let silent = _mm256_cmp_ps::<_CMP_EQ_OQ>(e[2], zero);
        let tmp = _mm256_sqrt_ps(e[2]);
        let a2 = _mm256_blendv_ps(a[2], one, silent);
        let b2 = _mm256_blendv_ps(b[2], one, silent);
        let r = _mm256_sub_ps(_mm256_add_ps(r, r), tmp);
        let den = _mm256_mul_ps(e1, _mm256_blendv_ps(tmp, one, silent));
        let e2 = _mm256_blendv_ps(e[2], one, silent);
        let im2 = _mm256_fmadd_ps(a2, im, _mm256_mul_ps(b2, re));
        let re2 = _mm256_fmsub_ps(a2, re, _mm256_mul_ps(b2, im));

        let tmp = _mm256_add_ps(
            _mm256_sqrt_ps(e[1]),
            _mm256_andnot_ps(_mm256_set1_ps(-0.0), r),
        );
        let r = _mm256_div_ps(r, den);
        let u = _mm256_mul_ps(r, e1);
        let s = _mm256_fmadd_ps(a[1], im2, _mm256_mul_ps(b[1], re2));
        let e3 = _mm256_add_ps(
            e[1],
            _mm256_fmsub_ps(_mm256_mul_ps(u, u), e2, _mm256_mul_ps(r, s)),
        );

        // not needed by the formula, but needed because of rounding errors
        let negative = _mm256_cmp_ps::<_CMP_LT_OQ>(e3, zero);
        let tmp = _mm256_andnot_ps(negative, tmp);
        let computable = _mm256_cmp_ps::<_CMP_NEQ_UQ>(tmp, zero);
        let quotient = _mm256_div_ps(_mm256_sqrt_ps(e3), tmp);
        _mm256_blendv_ps(tmp, quotient, computable)
    }

    /// `inner_psy_sub4_C()` for two rounds of its loop per pass, with as
    /// many rounds as C. When the number of rounds is odd, the last pass
    /// computes the round before the last again.
    pub(super) fn inner_psy_sub4_avx2(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "avx2,fma")]
        fn imp(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
            const ROUNDS: usize = 2;
            let lines = (ro.cw_upper_index - CW_LOWER_INDEX as i32).max(0) as usize;
            let rounds = lines.div_ceil(4);
            if rounds < ROUNDS {
                return inner_psy_sub4_c(ro, tl, psy);
            }
            let wsamp_s = &tl.psywork.0[..3 * BLKSIZE_S * 4];
            let energy_s = &tl.energy_s.0;
            let cw = &mut psy.cw.0;
            for i in (0..rounds).step_by(ROUNDS) {
                let i = i.min(rounds - ROUNDS);
                let j = CW_LOWER_INDEX + i * 4;
                let k = 2 + i;
                let mut e = [_mm256_setzero_ps(); 3];
                let mut a = [_mm256_setzero_ps(); 3];
                let mut b = [_mm256_setzero_ps(); 3];
                for n in 0..3 {
                    let w = &wsamp_s[n * BLKSIZE_S * 4..][..BLKSIZE_S * 4];
                    e[n] = load8(&energy_s[n * ENERGY_S_ROW + k * 4..]);
                    a[n] = load8(&w[k * 4..]);
                    // lines BLKSIZE_s-k-1 and BLKSIZE_s-k, to be swapped
                    let v = load8(&w[(BLKSIZE_S - k - 1) * 4..]);
                    b[n] = _mm256_permute2f128_ps::<1>(v, v);
                }
                let c = unpredictability8(e, a, b);
                // each round gives the value of four lines
                let first = _mm256_permute2f128_ps::<0x00>(c, c);
                let second = _mm256_permute2f128_ps::<0x11>(c, c);
                store8(&mut cw[j * 4..], first);
                store8(&mut cw[(j + 2) * 4..], first);
                store8(&mut cw[(j + 4) * 4..], second);
                store8(&mut cw[(j + 6) * 4..], second);
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX2_UNIT, which detection reports only for a CPU with
        // AVX2 and FMA.
        unsafe { imp(ro, tl, psy) }
    }

    /// The sums of `n` lines of the four interleaved channels of `energy`,
    /// from line `j` on, and of their products with `cw`: four partial sums
    /// of each.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn band_sums8(energy: &[f32], cw: &[f32], j: usize, n: usize) -> (__m128, __m128) {
        let end = j + n;
        let mut j = j;
        let mut e = [_mm256_setzero_ps(); 2];
        let mut c = [_mm256_setzero_ps(); 2];
        while j + 4 <= end {
            for half in 0..2 {
                let v = load8(&energy[(j + half * 2) * 4..]);
                e[half] = _mm256_add_ps(e[half], v);
                let product = _mm256_mul_ps(v, load8(&cw[(j + half * 2) * 4..]));
                c[half] = _mm256_add_ps(c[half], product);
            }
            j += 4;
        }
        if j + 2 <= end {
            let v = load8(&energy[j * 4..]);
            e[0] = _mm256_add_ps(e[0], v);
            c[0] = _mm256_add_ps(c[0], _mm256_mul_ps(v, load8(&cw[j * 4..])));
            j += 2;
        }
        let mut ebb = fold8(_mm256_add_ps(e[0], e[1]));
        let mut cbb = fold8(_mm256_add_ps(c[0], c[1]));
        if j < end {
            let v = load4(&energy[j * 4..]);
            ebb = _mm_add_ps(ebb, v);
            cbb = _mm_add_ps(cbb, _mm_mul_ps(v, load4(&cw[j * 4..])));
        }
        (ebb, cbb)
    }

    /// The sums of `n` lines of the four interleaved channels of `energy`,
    /// from line `j` on: four partial sums.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn band_energy8(energy: &[f32], j: usize, n: usize) -> __m128 {
        let end = j + n;
        let mut j = j;
        let mut e = [_mm256_setzero_ps(); 2];
        while j + 4 <= end {
            e[0] = _mm256_add_ps(e[0], load8(&energy[j * 4..]));
            e[1] = _mm256_add_ps(e[1], load8(&energy[(j + 2) * 4..]));
            j += 4;
        }
        if j + 2 <= end {
            e[0] = _mm256_add_ps(e[0], load8(&energy[j * 4..]));
            j += 2;
        }
        let mut ebb = fold8(_mm256_add_ps(e[0], e[1]));
        if j < end {
            ebb = _mm_add_ps(ebb, load4(&energy[j * 4..]));
        }
        ebb
    }

    /// `inner_psy_sub6_C()` with the lines of a partition band added up in
    /// four partial sums; a band of up to three lines gets the bits of C.
    /// From `RO.npart_l_pre_max` on, `cb` is the product in double, as in C.
    pub(super) fn inner_psy_sub6_avx2(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy) {
        #[target_feature(enable = "avx2,fma")]
        fn imp(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy) {
            let energy = &tl.energy.0;
            let cw = &psy.cw.0;
            let (eb, cb) = tl.psywork.0[..CBANDS * 8].split_at_mut(CBANDS * 4);
            let pre_max = ro.npart_l_pre_max as usize;
            let mut j = 0;
            for b in 0..pre_max {
                let n = ro.numlines_l[b] as usize;
                let (ebb, cbb) = band_sums8(energy, cw, j, n);
                store4(&mut eb[b * 4..], ebb);
                store4(&mut cb[b * 4..], cbb);
                j += n;
            }
            let factor = _mm256_set1_pd(0.4);
            for b in pre_max..ro.npart_l_orig as usize {
                let n = ro.numlines_l[b] as usize;
                let ebb = band_energy8(energy, j, n);
                store4(&mut eb[b * 4..], ebb);
                let product = _mm256_mul_pd(_mm256_cvtps_pd(ebb), factor);
                store4(&mut cb[b * 4..], _mm256_cvtpd_ps(product));
                j += n;
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX2_UNIT, which detection reports only for a CPU with
        // AVX2 and FMA.
        unsafe { imp(ro, tl, psy) }
    }

    /// [`convolute_energy_avx2`] with sixteen partition bands per
    /// instruction.
    pub(super) fn convolute_energy_avx512(
        ro: &Ro,
        type_flag: bool,
        eb: &[f32; CBANDS],
        cb: &[f32; CBANDS],
        thr: &mut [f32; CBANDS],
        nb_12: &mut [f32; CBANDS * 2],
    ) {
        #[target_feature(enable = "avx512f")]
        fn imp(
            ro: &Ro,
            type_flag: bool,
            eb: &[f32; CBANDS],
            cb: &[f32; CBANDS],
            thr: &mut [f32; CBANDS],
            nb_12: &mut [f32; CBANDS * 2],
        ) {
            let npart_l = ro.npart_l as usize;
            let mut ecb_t = [0.0f32; CBANDS];
            let mut ctb_t = [0.0f32; CBANDS];
            for b in 0..npart_l {
                let first = ro.s3ind[b][0] as usize;
                let last = ro.s3ind[b][1] as usize;
                let s3 = &ro.s3_l[b][..=last];
                let eb = &eb[..=last];
                let cb = &cb[..=last];
                let mut e = _mm512_setzero_ps();
                let mut c = _mm512_setzero_ps();
                let mut k = first;
                while k <= last {
                    let n = (last + 1 - k).min(16);
                    let mask = (0xFFFFu32 >> (16 - n)) as __mmask16;
                    // SAFETY: the mask keeps each load to the `n` floats
                    // that its slice has from `k` on.
                    let (s, ev, cv) = unsafe {
                        (
                            _mm512_maskz_loadu_ps(mask, s3[k..].as_ptr()),
                            _mm512_maskz_loadu_ps(mask, eb[k..].as_ptr()),
                            _mm512_maskz_loadu_ps(mask, cb[k..].as_ptr()),
                        )
                    };
                    e = _mm512_fmadd_ps(s, ev, e);
                    c = _mm512_fmadd_ps(s, cv, c);
                    k += 16;
                }
                ecb_t[b] = hsum8(fold16(e));
                ctb_t[b] = hsum8(fold16(c));
            }

            let zero = _mm512_setzero_ps();
            // nb_12 holds the pairs (one granule ago, two granules ago)
            let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            let pairs_low =
                _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let pairs_high =
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
            for b in (0..npart_l).step_by(16) {
                let n = (npart_l - b).min(16);
                let ecb = load16(&ecb_t[b..]);
                let ctb = load16(&ctb_t[b..]);

                let ratio = _mm512_div_ps(ctb, ecb);
                let t = tonality16(&ro.tonality_tbl, ratio);
                let above = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(ratio, _mm512_set1_ps(LIMIT_U_GE));
                let t = _mm512_mask_blend_ps(above, t, _mm512_set1_ps(LIMIT_U_VAL as f32));
                let below = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(ratio, _mm512_set1_ps(LIMIT_L_LE));
                let t = _mm512_mask_blend_ps(below, t, _mm512_set1_ps(LIMIT_L_VAL as f32));
                // without energy, C leaves the factor at 0
                let t = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(ecb, zero), t);
                let t = _mm512_min_ps(load16(&ro.minval[b..]), t);
                let ecb = _mm512_mul_ps(ecb, t);

                let x = load16(&nb_12[b * 2..]);
                let y = load16(&nb_12[b * 2 + 16..]);
                let nb_1 = _mm512_permutex2var_ps(x, even, y);
                let nb_2 = _mm512_permutex2var_ps(x, odd, y);
                let th = if type_flag {
                    ecb
                } else {
                    let limit = _mm512_min_ps(
                        _mm512_mul_ps(_mm512_set1_ps(RPELEV), nb_1),
                        _mm512_mul_ps(_mm512_set1_ps(RPELEV2), nb_2),
                    );
                    _mm512_min_ps(ecb, limit)
                };
                let x = _mm512_permutex2var_ps(ecb, pairs_low, nb_1);
                let y = _mm512_permutex2var_ps(ecb, pairs_high, nb_1);
                if n == 16 {
                    store16(&mut thr[b..], th);
                    store16(&mut nb_12[b * 2..], x);
                    store16(&mut nb_12[b * 2 + 16..], y);
                } else {
                    // The bands from npart_l on keep what they have.
                    let mut t = [0.0f32; 16];
                    let mut p = [0.0f32; 32];
                    store16(&mut t, th);
                    store16(&mut p, x);
                    store16(&mut p[16..], y);
                    thr[b..b + n].copy_from_slice(&t[..n]);
                    nb_12[b * 2..(b + n) * 2].copy_from_slice(&p[..n * 2]);
                }
            }
        }
        // SAFETY: setup_convolute_energy() installs this function only when
        // `unit` has AVX512_UNIT, which detection reports only for a CPU
        // with AVX-512F.
        unsafe { imp(ro, type_flag, eb, cb, thr, nb_12) }
    }

    /// The energies of lines `j` to `j + 3` of the four interleaved spectra
    /// `w` of `n` points each, with the bits of C: `(re*re + im*im) * 0.5`,
    /// not fused.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn line_energy4(w: &[f32], n: usize, j: usize) -> __m512 {
        let re = load16(&w[j * 4..]);
        // lines n-j-3 to n-j, to be put in the opposite order
        let im = load16(&w[(n - j - 3) * 4..]);
        let im = _mm512_shuffle_f32x4::<0x1B>(im, im);
        _mm512_mul_ps(
            _mm512_add_ps(_mm512_mul_ps(re, re), _mm512_mul_ps(im, im)),
            _mm512_set1_ps(0.5),
        )
    }

    /// `inner_psy_sub1_C()` for four lines of four channels per
    /// instruction. `tl.energy` gets the same bits as from C. `RW.tot_ener`
    /// is added up in eight partial sums.
    pub(super) fn inner_psy_sub1_avx512(tl: &mut ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "avx512f")]
        fn imp(tl: &mut ThreadData, psy: &mut RwPsy) {
            let w = &tl.psywork.0[..BLKSIZE * 4];
            let energy = &mut tl.energy.0;

            let w0 = load4(w);
            let e0 = _mm_mul_ps(w0, w0);
            store4(energy, e0);
            // lines 1 to 10 do not count for the totals
            store16(&mut energy[4..], line_energy4(w, BLKSIZE, 1));
            store16(&mut energy[5 * 4..], line_energy4(w, BLKSIZE, 5));
            let lines_9_to_12 = line_energy4(w, BLKSIZE, 9);
            store16(&mut energy[9 * 4..], lines_9_to_12);
            let mut tot_a = _mm512_maskz_mov_ps(0xFF00, lines_9_to_12);
            let mut tot_b = line_energy4(w, BLKSIZE, 13);
            store16(&mut energy[13 * 4..], tot_b);
            for j in (17..=BLKSIZE / 2 - 7).step_by(8) {
                let a = line_energy4(w, BLKSIZE, j);
                let b = line_energy4(w, BLKSIZE, j + 4);
                store16(&mut energy[j * 4..], a);
                store16(&mut energy[(j + 4) * 4..], b);
                tot_a = _mm512_add_ps(tot_a, a);
                tot_b = _mm512_add_ps(tot_b, b);
            }
            let tot = fold8(fold16(_mm512_add_ps(tot_a, tot_b)));
            store4(&mut psy.tot_ener, _mm_add_ps(e0, tot));
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX512_UNIT, which detection reports only for a CPU
        // with AVX-512F.
        unsafe { imp(tl, psy) }
    }

    /// `inner_psy_sub2_C()` for four lines of four channels per
    /// instruction; same bits.
    pub(super) fn inner_psy_sub2_avx512(tl: &mut ThreadData) {
        #[target_feature(enable = "avx512f")]
        fn imp(tl: &mut ThreadData) {
            for b in 0..3 {
                let w = &tl.psywork.0[b * BLKSIZE_S * 4..][..BLKSIZE_S * 4];
                let energy = &mut tl.energy_s.0[b * ENERGY_S_ROW..][..ENERGY_S_ROW];
                let w0 = load4(w);
                store4(energy, _mm_mul_ps(w0, w0));
                for j in (1..=BLKSIZE_S / 2).step_by(4) {
                    store16(&mut energy[j * 4..], line_energy4(w, BLKSIZE_S, j));
                }
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX512_UNIT, which detection reports only for a CPU
        // with AVX-512F.
        unsafe { imp(tl) }
    }

    /// [`spread8`] with sixteen bands of the spreading function per
    /// instruction.
    #[target_feature(enable = "avx512f")]
    fn spread16(
        ro: &Ro,
        eb: &[f32],
        cb: &[f32],
        ecb: &mut [f32; CBANDS * 4],
        tbb: &mut [f32; CBANDS * 4],
    ) {
        let mut ebc = [[0.0f32; PAD16]; 4];
        let mut cbc = [[0.0f32; PAD16]; 4];
        by_channel(eb, ro.npart_l_orig as usize, &mut ebc);
        by_channel(cb, ro.npart_l_orig as usize, &mut cbc);
        for b in 0..ro.npart_l as usize {
            let first = ro.s3ind[b][0] as usize;
            let last = ro.s3ind[b][1] as usize;
            let s3 = &ro.s3_l[b][..=last];
            let mut e = [_mm512_setzero_ps(); 4];
            let mut t = [_mm512_setzero_ps(); 4];
            let mut k = first;
            while k <= last {
                let n = (last + 1 - k).min(16);
                let mask = (0xFFFFu32 >> (16 - n)) as __mmask16;
                // SAFETY: the mask keeps the load to the `n` floats that
                // `s3` has from `k` on.
                let s = unsafe { _mm512_maskz_loadu_ps(mask, s3[k..].as_ptr()) };
                for chn in 0..4 {
                    e[chn] = _mm512_fmadd_ps(s, load16(&ebc[chn][k..]), e[chn]);
                    t[chn] = _mm512_fmadd_ps(s, load16(&cbc[chn][k..]), t[chn]);
                }
                k += 16;
            }
            store4(&mut ecb[b * 4..], hsum8x4(e.map(|v| fold16(v))));
            store4(&mut tbb[b * 4..], hsum8x4(t.map(|v| fold16(v))));
        }
    }

    /// [`inner_psy_sub3_avx2`] with sixteen bands of the spreading function
    /// per instruction, and then four partition bands of four channels at a
    /// time.
    pub(super) fn inner_psy_sub3_avx512(
        ro: &Ro,
        psy: &mut RwPsy,
        eb: &[f32],
        cb: &[f32],
        thr: &mut [f32],
    ) {
        #[target_feature(enable = "avx512f")]
        fn imp(ro: &Ro, psy: &mut RwPsy, eb: &[f32], cb: &[f32], thr: &mut [f32]) {
            let npart_l = ro.npart_l as usize;
            let mut ecb_t = [0.0f32; CBANDS * 4];
            let mut tbb_t = [0.0f32; CBANDS * 4];
            spread16(ro, eb, cb, &mut ecb_t, &mut tbb_t);

            // L and M follow the block type of the left channel, R and S the
            // one of the right channel.
            let s0 = (psy.blocktype_old[0] == SHORT_TYPE) as u16;
            let s1 = (psy.blocktype_old[1] == SHORT_TYPE) as u16;
            let short: __mmask16 = (s0 * 0b0101 + s1 * 0b1010) * 0x1111;
            let nb_12 = psy.nb_12.0.as_flattened_mut();
            let zero = _mm512_setzero_ps();
            let one = _mm512_set1_ps(1.0);
            let mut pe = _mm512_setzero_ps();
            for b in (0..npart_l).step_by(4) {
                // Lanes of bands from npart_l on compute on zeros and on
                // what the tables hold; nothing of it is kept.
                let n = (npart_l - b).min(4);
                let lanes = (0xFFFFu32 >> (16 - n * 4)) as __mmask16;
                let ecb = load16(&ecb_t[b * 4..]);
                let tbb = load16(&tbb_t[b * 4..]);

                let has_energy = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(ecb, zero);
                let ratio = _mm512_maskz_div_ps(has_energy, tbb, ecb);
                let t = tonality16(&ro.tonality_tbl, ratio);
                let t = _mm512_min_ps(per_band16(load4(&ro.minval[b..])), t);
                let ecb = _mm512_mul_ps(ecb, t);

                // per band: nb_1 (four channels), nb_2 (four channels)
                let x = load16(&nb_12[b * 8..]);
                let y = load16(&nb_12[b * 8 + 16..]);
                let nb_1 = _mm512_shuffle_f32x4::<0x88>(x, y);
                let nb_2 = _mm512_shuffle_f32x4::<0xDD>(x, y);
                let limit = _mm512_min_ps(
                    _mm512_mul_ps(_mm512_set1_ps(RPELEV), nb_1),
                    _mm512_mul_ps(_mm512_set1_ps(RPELEV2), nb_2),
                );
                let th = _mm512_mask_blend_ps(short, _mm512_min_ps(ecb, limit), ecb);
                let x = _mm512_shuffle_f32x4::<0x44>(ecb, nb_1);
                let x = _mm512_shuffle_f32x4::<0xD8>(x, x);
                let y = _mm512_shuffle_f32x4::<0xEE>(ecb, nb_1);
                let y = _mm512_shuffle_f32x4::<0xD8>(y, y);
                if n == 4 {
                    store16(&mut thr[b * 4..], th);
                    store16(&mut nb_12[b * 8..], x);
                    store16(&mut nb_12[b * 8 + 16..], y);
                } else {
                    let mut t = [0.0f32; 16];
                    let mut p = [0.0f32; 32];
                    store16(&mut t, th);
                    store16(&mut p, x);
                    store16(&mut p[16..], y);
                    thr[b * 4..(b + n) * 4].copy_from_slice(&t[..n * 4]);
                    nb_12[b * 8..(b + n) * 8].copy_from_slice(&p[..n * 8]);
                }

                let ebb = load16(&eb[b * 4..]);
                let th = _mm512_max_ps(th, per_band16(load4(&ro.ath.cb[b..])));
                let has_energy = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(ebb, zero);
                let th = _mm512_mask_blend_ps(has_energy, one, _mm512_div_ps(th, ebb));
                let th = _mm512_min_ps(th, one);
                let num: &[i32; 4] = ro.numlines_l[b..].first_chunk().unwrap();
                // SAFETY: `num` is four readable integers, and the load is
                // unaligned.
                let num = unsafe { _mm_loadu_si128(num.as_ptr().cast()) };
                let num = per_band16(_mm_cvtepi32_ps(num));
                pe = _mm512_mask3_fnmadd_ps(num, log16(th), pe, lanes);
            }
            store4(&mut psy.pe, fold8(fold16(pe)));
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX512_UNIT, which detection reports only for a CPU
        // with AVX-512F.
        unsafe { imp(ro, psy, eb, cb, thr) }
    }

    /// [`unpredictability8`] for four rounds of the loop.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn unpredictability16(e: [__m512; 3], a: [__m512; 3], b: [__m512; 3]) -> __m512 {
        let zero = _mm512_setzero_ps();
        let one = _mm512_set1_ps(1.0);

        let silent = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(e[0], zero);
        let r = _mm512_sqrt_ps(e[0]);
        let e1 = _mm512_mask_blend_ps(silent, e[0], one);
        let a1 = _mm512_mask_blend_ps(silent, a[0], one);
        let b1 = _mm512_mask_blend_ps(silent, b[0], one);
        let re = _mm512_mul_ps(a1, b1);
        let im = _mm512_mul_ps(
            _mm512_fmsub_ps(a1, a1, _mm512_mul_ps(b1, b1)),
            _mm512_set1_ps(0.5),
        );

        let silent = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(e[2], zero);
        let tmp = _mm512_sqrt_ps(e[2]);
        let a2 = _mm512_mask_blend_ps(silent, a[2], one);
        let b2 = _mm512_mask_blend_ps(silent, b[2], one);
        let r = _mm512_sub_ps(_mm512_add_ps(r, r), tmp);
        let den = _mm512_mul_ps(e1, _mm512_mask_blend_ps(silent, tmp, one));
        let e2 = _mm512_mask_blend_ps(silent, e[2], one);
        let im2 = _mm512_fmadd_ps(a2, im, _mm512_mul_ps(b2, re));
        let re2 = _mm512_fmsub_ps(a2, re, _mm512_mul_ps(b2, im));

        let tmp = _mm512_add_ps(_mm512_sqrt_ps(e[1]), _mm512_abs_ps(r));
        let r = _mm512_div_ps(r, den);
        let u = _mm512_mul_ps(r, e1);
        let s = _mm512_fmadd_ps(a[1], im2, _mm512_mul_ps(b[1], re2));
        let e3 = _mm512_add_ps(
            e[1],
            _mm512_fmsub_ps(_mm512_mul_ps(u, u), e2, _mm512_mul_ps(r, s)),
        );

        // not needed by the formula, but needed because of rounding errors
        let negative = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(e3, zero);
        let tmp = _mm512_maskz_mov_ps(!negative, tmp);
        let computable = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(tmp, zero);
        let quotient = _mm512_div_ps(_mm512_sqrt_ps(e3), tmp);
        _mm512_mask_blend_ps(computable, tmp, quotient)
    }

    /// `inner_psy_sub4_C()` for four rounds of its loop per pass, with as
    /// many rounds as C. When the number of rounds is not a multiple of
    /// four, the last pass computes rounds before the last ones again.
    pub(super) fn inner_psy_sub4_avx512(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "avx512f")]
        fn imp(ro: &Ro, tl: &ThreadData, psy: &mut RwPsy) {
            const ROUNDS: usize = 4;
            let lines = (ro.cw_upper_index - CW_LOWER_INDEX as i32).max(0) as usize;
            let rounds = lines.div_ceil(4);
            if rounds < ROUNDS {
                return inner_psy_sub4_c(ro, tl, psy);
            }
            let wsamp_s = &tl.psywork.0[..3 * BLKSIZE_S * 4];
            let energy_s = &tl.energy_s.0;
            let cw = &mut psy.cw.0;
            for i in (0..rounds).step_by(ROUNDS) {
                let i = i.min(rounds - ROUNDS);
                let j = CW_LOWER_INDEX + i * 4;
                let k = 2 + i;
                let mut e = [_mm512_setzero_ps(); 3];
                let mut a = [_mm512_setzero_ps(); 3];
                let mut b = [_mm512_setzero_ps(); 3];
                for n in 0..3 {
                    let w = &wsamp_s[n * BLKSIZE_S * 4..][..BLKSIZE_S * 4];
                    e[n] = load16(&energy_s[n * ENERGY_S_ROW + k * 4..]);
                    a[n] = load16(&w[k * 4..]);
                    // lines BLKSIZE_s-k-3 to BLKSIZE_s-k, to be put in the
                    // opposite order
                    let v = load16(&w[(BLKSIZE_S - k - 3) * 4..]);
                    b[n] = _mm512_shuffle_f32x4::<0x1B>(v, v);
                }
                let c = unpredictability16(e, a, b);
                // each round gives the value of four lines
                store16(&mut cw[j * 4..], _mm512_shuffle_f32x4::<0x00>(c, c));
                store16(&mut cw[(j + 4) * 4..], _mm512_shuffle_f32x4::<0x55>(c, c));
                store16(&mut cw[(j + 8) * 4..], _mm512_shuffle_f32x4::<0xAA>(c, c));
                store16(&mut cw[(j + 12) * 4..], _mm512_shuffle_f32x4::<0xFF>(c, c));
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX512_UNIT, which detection reports only for a CPU
        // with AVX-512F.
        unsafe { imp(ro, tl, psy) }
    }

    /// `inner_psy_sub5_C()` with the three short blocks side by side in one
    /// vector; same bits in `RW.en[].s` and `RW.thm[].s`. In `tl.psywork`,
    /// the partition energies are at 0 and the thresholds at `CBANDS*16`,
    /// each with sixteen floats per band: the four channels of blocks 0, 1
    /// and 2, and four unused floats.
    pub(super) fn inner_psy_sub5_avx512(ro: &Ro, tl: &mut ThreadData, psy: &mut RwPsy) {
        #[target_feature(enable = "avx512f")]
        fn imp(ro: &Ro, tl: &mut ThreadData, psy: &mut RwPsy) {
            const THR: usize = CBANDS * 16;
            let energy_s = &tl.energy_s.0;
            let work = &mut tl.psywork.0[..CBANDS * 32];

            let mut j = 0;
            for b in 0..ro.npart_s_orig as usize {
                let mut ecb = [_mm_setzero_ps(); 3];
                for _ in 0..ro.numlines_s[b] {
                    for k in 0..3 {
                        ecb[k] = _mm_add_ps(ecb[k], load4(&energy_s[k * ENERGY_S_ROW + j * 4..]));
                    }
                    j += 1;
                }
                // One store, which the loads below can be served from. The
                // unused floats take part in the arithmetic, so they are 0.
                let all = _mm512_zextps128_ps512(ecb[0]);
                let all = _mm512_insertf32x4::<1>(all, ecb[1]);
                let all = _mm512_insertf32x4::<2>(all, ecb[2]);
                store16(&mut work[b * 16..], all);
            }

            // The floor is the first operand, so that a NaN stays, as in C.
            let floor = _mm512_set1_ps(1.0e-6);
            for b in 0..ro.npart_s as usize {
                let mut ecb = _mm512_setzero_ps();
                for i in ro.s3ind_s[b][0] as usize..=ro.s3ind_s[b][1] as usize {
                    let s3 = _mm512_set1_ps(ro.s3_s[b][i]);
                    ecb = _mm512_add_ps(ecb, _mm512_mul_ps(s3, load16(&work[i * 16..])));
                }
                let snr = _mm512_set1_ps(ro.snr_s[b]);
                let thr = _mm512_max_ps(floor, _mm512_mul_ps(ecb, snr));
                store16(&mut work[THR + b * 16..], thr);
            }

            let half = _mm512_set1_ps(0.5);
            for b in 0..SBMAX_S {
                let bu = ro.bu_s[b] as usize;
                let bo = ro.bo_s[b] as usize;
                // [0]: enn, [1]: thm
                let mut sums = [[0.0f32; 16]; 2];
                for (n, at) in [0, THR].into_iter().enumerate() {
                    let ends =
                        _mm512_add_ps(load16(&work[at + bu * 16..]), load16(&work[at + bo * 16..]));
                    let mut sum = _mm512_mul_ps(ends, half);
                    for i in bu + 1..bo {
                        sum = _mm512_add_ps(sum, load16(&work[at + i * 16..]));
                    }
                    store16(&mut sums[n], sum);
                }
                for k in 0..3 {
                    for chn in 0..4 {
                        psy.en[chn].s[b][k] = sums[0][k * 4 + chn];
                        psy.thm[chn].s[b][k] = sums[1][k * 4 + chn];
                    }
                }
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX512_UNIT, which detection reports only for a CPU
        // with AVX-512F.
        unsafe { imp(ro, tl, psy) }
    }

    /// The sums of `n` lines of the four interleaved channels of `energy`,
    /// from line `j` on, and of their products with `cw`: eight partial
    /// sums of each.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn band_sums16(energy: &[f32], cw: &[f32], j: usize, n: usize) -> (__m128, __m128) {
        let end = j + n;
        let mut j = j;
        let mut e = [_mm512_setzero_ps(); 2];
        let mut c = [_mm512_setzero_ps(); 2];
        while j + 8 <= end {
            for half in 0..2 {
                let v = load16(&energy[(j + half * 4) * 4..]);
                e[half] = _mm512_add_ps(e[half], v);
                let product = _mm512_mul_ps(v, load16(&cw[(j + half * 4) * 4..]));
                c[half] = _mm512_add_ps(c[half], product);
            }
            j += 8;
        }
        if j + 4 <= end {
            let v = load16(&energy[j * 4..]);
            e[0] = _mm512_add_ps(e[0], v);
            c[0] = _mm512_add_ps(c[0], _mm512_mul_ps(v, load16(&cw[j * 4..])));
            j += 4;
        }
        let mut e = fold16(_mm512_add_ps(e[0], e[1]));
        let mut c = fold16(_mm512_add_ps(c[0], c[1]));
        if j + 2 <= end {
            let v = load8(&energy[j * 4..]);
            e = _mm256_add_ps(e, v);
            c = _mm256_add_ps(c, _mm256_mul_ps(v, load8(&cw[j * 4..])));
            j += 2;
        }
        let mut ebb = fold8(e);
        let mut cbb = fold8(c);
        if j < end {
            let v = load4(&energy[j * 4..]);
            ebb = _mm_add_ps(ebb, v);
            cbb = _mm_add_ps(cbb, _mm_mul_ps(v, load4(&cw[j * 4..])));
        }
        (ebb, cbb)
    }

    /// The sums of `n` lines of the four interleaved channels of `energy`,
    /// from line `j` on: eight partial sums.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn band_energy16(energy: &[f32], j: usize, n: usize) -> __m128 {
        let end = j + n;
        let mut j = j;
        let mut e = [_mm512_setzero_ps(); 2];
        while j + 8 <= end {
            e[0] = _mm512_add_ps(e[0], load16(&energy[j * 4..]));
            e[1] = _mm512_add_ps(e[1], load16(&energy[(j + 4) * 4..]));
            j += 8;
        }
        if j + 4 <= end {
            e[0] = _mm512_add_ps(e[0], load16(&energy[j * 4..]));
            j += 4;
        }
        let mut e = fold16(_mm512_add_ps(e[0], e[1]));
        if j + 2 <= end {
            e = _mm256_add_ps(e, load8(&energy[j * 4..]));
            j += 2;
        }
        let mut ebb = fold8(e);
        if j < end {
            ebb = _mm_add_ps(ebb, load4(&energy[j * 4..]));
        }
        ebb
    }

    /// `inner_psy_sub6_C()` with the lines of a partition band added up in
    /// eight partial sums; a band of up to three lines gets the bits of C.
    /// From `RO.npart_l_pre_max` on, `cb` is the product in double, as in C.
    pub(super) fn inner_psy_sub6_avx512(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy) {
        #[target_feature(enable = "avx512f")]
        fn imp(ro: &Ro, tl: &mut ThreadData, psy: &RwPsy) {
            let energy = &tl.energy.0;
            let cw = &psy.cw.0;
            let (eb, cb) = tl.psywork.0[..CBANDS * 8].split_at_mut(CBANDS * 4);
            let pre_max = ro.npart_l_pre_max as usize;
            let mut j = 0;
            for b in 0..pre_max {
                let n = ro.numlines_l[b] as usize;
                let (ebb, cbb) = band_sums16(energy, cw, j, n);
                store4(&mut eb[b * 4..], ebb);
                store4(&mut cb[b * 4..], cbb);
                j += n;
            }
            let factor = _mm256_set1_pd(0.4);
            for b in pre_max..ro.npart_l_orig as usize {
                let n = ro.numlines_l[b] as usize;
                let ebb = band_energy16(energy, j, n);
                store4(&mut eb[b * 4..], ebb);
                let product = _mm256_mul_pd(_mm256_cvtps_pd(ebb), factor);
                store4(&mut cb[b * 4..], _mm256_cvtpd_ps(product));
                j += n;
            }
        }
        // SAFETY: setup_inner_psy_ch4() installs this function only when
        // `unit` has AVX512_UNIT, which detection reports only for a CPU
        // with AVX-512F.
        unsafe { imp(ro, tl, psy) }
    }
}

/// Calculates the unpredictability measure cw of spectral line `j` (below
/// `cw_lower_index`) of channel `chn` from its FFT values `a` and `b` and its
/// magnitude `r`, and from the values of the two granules before, which
/// `RW.sav` keeps; shifts that history.
///
/// Upstream has this code twice, in `inner_psy_chn4()` and in
/// `inner_psy_general()`.
#[inline(always)]
fn cw_from_history(
    sav: &mut [[[Abr; 4]; 6]; 2],
    j: usize,
    chn: usize,
    a: f32,
    b: f32,
    r: f32,
) -> f32 {
    let s2 = sav[1][j][chn];
    sav[1][j][chn] = sav[0][j][chn];
    let s1 = sav[1][j][chn];
    sav[0][j][chn] = Abr { a, b, r };
    let sn = sav[0][j][chn];

    let mut numre: f32;
    let mut numim: f32;
    let mut den: f32;
    // square (x1,y1)
    if s1.r != 0.0 {
        numre = s1.a * s1.b;
        numim = (s1.a * s1.a - s1.b * s1.b) * 0.5;
        den = s1.r * s1.r;
    } else {
        numre = 1.0;
        numim = 0.0;
        den = 1.0;
    }
    // multiply by (x2,-y2)
    if s2.r != 0.0 {
        let tmp2 = (numim + numre) * (s2.a + s2.b) * 0.5;
        let tmp1 = -s2.a * numre + tmp2;
        numre = -s2.b * numim + tmp2;
        numim = tmp1;
        den *= s2.r;
    }

    // r-prime factor
    let tmp = (2.0 * s1.r - s2.r) / den;
    numre *= tmp;
    numim *= tmp;

    den = (sn.r as f64 + ((2.0 * s1.r - s2.r) as f64).abs()) as f32;
    if den != 0.0 {
        numre = (sn.a + sn.b) * 0.5 - numre;
        numim = (sn.a - sn.b) * 0.5 - numim;
        den = (((numre * numre + numim * numim) as f64).sqrt() / den as f64) as f32;
    }
    den
}

/// Writes L, R, M and S of `count` FFT values of the left channel (at `src0`
/// in `src`) and of the right channel (at `src1`), interleaved, to `dest`.
#[inline(always)]
fn interleave_lrms(dest: &mut [f32], src: &[f32], src0: usize, src1: usize, count: usize) {
    let rsq2: f32 = (SQRT2 * 0.5) as f32;
    for j in 0..count {
        let l = src[src0 + j];
        let r = src[src1 + j];
        dest[j * 4] = l;
        dest[j * 4 + 1] = r;
        dest[j * 4 + 2] = (l + r) * rsq2;
        dest[j * 4 + 3] = (l - r) * rsq2;
    }
}

/// The model for joint stereo: L, R, M and S side by side, each block in a
/// form that SIMD can take over.
///
/// When the FFT stage left its results interleaved (`fht_vector4`: MPEG-1,
/// two channels, SSE), `psy_prepare()` fills `tl.psywork` from them, with the
/// left channel of granule `gr` at `[i * 4 + gr * 2]`. Otherwise the FFT
/// results are per channel.
///
/// Ported from `inner_psy_chn4()` in psymodel.c.
fn inner_psy_chn4(
    ro: &Ro,
    tl: &mut ThreadData,
    psy: &mut RwPsy,
    gr: usize,
    uselongblock: &mut [bool; 2],
) {
    // interleave wsamp_l
    if let Some(v4) = &ro.fns.fft.vector4 {
        (v4.psy_prepare)(&mut tl.psywork.0, &tl.wsamp_l.0[gr * 2..], BLKSIZE);
    } else {
        interleave_lrms(
            &mut tl.psywork.0,
            &tl.wsamp_l.0,
            (gr * 2) * BLKSIZE,
            (gr * 2 + 1) * BLKSIZE,
            BLKSIZE,
        );
    }

    (ro.fns.psy.inner_psy_sub1)(tl, psy);

    // compute unpredictability of first six spectral lines
    for j in 0..CW_LOWER_INDEX {
        let wsamp_l = &tl.psywork.0;
        for chn in 0..4 {
            let a = wsamp_l[j * 4 + chn];
            let b = if j == 0 {
                wsamp_l[chn]
            } else {
                wsamp_l[(BLKSIZE - j) * 4 + chn]
            };
            let r = (tl.energy[j * 4 + chn] as f64).sqrt() as f32;
            psy.cw[j * 4 + chn] = cw_from_history(&mut psy.sav, j, chn, a, b, r);
        }
    }

    // interleave wsamp_s
    if let Some(v4) = &ro.fns.fft.vector4 {
        (v4.psy_prepare)(&mut tl.psywork.0, &tl.wsamp_s.0[gr * 2..], BLKSIZE_S * 3);
    } else {
        interleave_lrms(
            &mut tl.psywork.0,
            &tl.wsamp_s.0,
            (gr * 2) * 3 * BLKSIZE_S,
            (gr * 2 + 1) * 3 * BLKSIZE_S,
            BLKSIZE_S * 3,
        );
    }

    // compute energies
    (ro.fns.psy.inner_psy_sub2)(tl);

    (ro.fns.psy.inner_psy_sub4)(ro, tl, psy);

    // From here on tl.psywork is free, so eb, cb and thr are placed in it.

    // Calculate the energy and the unpredictability in the threshold
    // calculation partitions
    (ro.fns.psy.inner_psy_sub6)(ro, tl, psy);

    // convolve the partitioned energy and unpredictability with the
    // spreading function, s3_l[b][k], and calculate perceptual entropy
    {
        let (eb, rest) = tl.psywork.0.split_at_mut(CBANDS * 4);
        let (cb, rest) = rest.split_at_mut(CBANDS * 4);
        (ro.fns.psy.inner_psy_sub3)(ro, psy, eb, cb, &mut rest[..CBANDS * 4]);
    }

    // determine the block type (window type) based on L & R channels
    {
        // compute PE for all 4 channels
        let energy_s = &tl.energy_s.0;
        let mut min = [0.0f32; 4];
        for j in HBLKSIZE_S / 2..HBLKSIZE_S {
            for chn in 0..4 {
                min[chn] += energy_s[j * 4 + chn];
            }
        }
        let mut max = min;
        for blk in 1..3 {
            let mut m = [0.0f32; 4];
            for j in HBLKSIZE_S / 2..HBLKSIZE_S {
                for chn in 0..4 {
                    m[chn] += energy_s[blk * ENERGY_S_ROW + j * 4 + chn];
                }
            }
            for chn in 0..4 {
                min[chn] = min_f(min[chn], m[chn]);
                max[chn] = max_f(max[chn], m[chn]);
            }
        }

        // bit allocation is based on pe.
        // Careful: max = min = 0 happens, hence the 1e-12.
        for chn in 0..4 {
            let tmp = (400.0 * ((max[chn] as f64 + 1e-12) / (min[chn] as f64 + 1e-12)).ln()) as f32;
            if tmp > psy.pe[chn] {
                psy.pe[chn] = tmp;
            }
        }

        // block type is based just on L or R channel
        for chn in 0..2 {
            uselongblock[chn] = !((psy.pe[chn] > 3000.0)
                || (max[chn] > 30.0 * min[chn])
                || (max[chn] > 10.0 * min[chn] && psy.pe[chn] > 1000.0));
        }
    }

    // compute masking thresholds for both short and long blocks
    // longblock threshold calculation (part 2)
    {
        let eb = &tl.psywork.0[..CBANDS * 4];
        let thr = &tl.psywork.0[CBANDS * 8..CBANDS * 12];
        for b in 0..SBMAX_L {
            let bu = ro.bu_l[b] as usize * 4;
            let bo = ro.bo_l[b] as usize * 4;
            for chn in 0..4 {
                let mut enn = (0.5 * (eb[bu + chn] + eb[bo + chn]) as f64) as f32;
                let mut thm = (0.5 * (thr[bu + chn] + thr[bo + chn]) as f64) as f32;
                for j in ro.bu_l[b] + 1..ro.bo_l[b] {
                    let j = j as usize;
                    enn += eb[j * 4 + chn];
                    thm += thr[j * 4 + chn];
                }
                psy.en[chn].l[b] = enn;
                psy.thm[chn].l[b] = thm;
            }
        }
    }

    // threshold calculation for short blocks
    (ro.fns.psy.inner_psy_sub5)(ro, tl, psy);
}

/// Computes the psycho acoustics of granule `gr_out` of the frame `tl` is
/// working on, from the FFT results `tl.wsamp_l` and `tl.wsamp_s` of that
/// granule, and returns the results of the granule before it.
///
/// Data returned to the calling program must be delayed by one granule.
/// This is done in two places. If we do not need to know the blocktype, the
/// copying can be done here at the top of the program: we copy the data for
/// the last granule (computed during the last call) before it is overwritten
/// with the new data. For data which needs to know the blocktype, the
/// copying must be done at the end of this loop, and the old values must be
/// saved:
///
/// 0. static psymodel_data_old
/// 1. compute psymodel_data
/// 2. compute possible block type of this granule
/// 3. compute final block type of previous granule based on #2.
/// 4. calling_program_data = psymodel_data_old
/// 5. psymodel_data_old = psymodel_data
///
/// Outputs, for the granule before this one: `masking_ratio` and
/// `percep_entropy` (L and R), `masking_ms_ratio` and `percep_ms_entropy`
/// (mid and side; joint stereo only), `energy` (L, R, M, S), `blocktype_d`
/// (one per output channel) and `RW.ms_ratio[gr_out]`; for this granule:
/// `ms_ratio_next`. Only the entries of the channels in use are written.
///
/// Upstream takes a pointer `ms_ratio` for the side/mid masking ratio; its
/// only caller passes `&RW.ms_ratio[gr]`, which is part of `psy` here, so
/// this function stores to `psy.ms_ratio[gr_out]` itself.
///
/// Ported from `L3psycho_anal()` in psymodel.c.
#[allow(clippy::too_many_arguments)]
pub fn l3psycho_anal(
    ro: &Ro,
    tl: &mut ThreadData,
    psy: &mut RwPsy,
    gr_out: usize,
    ms_ratio_next: &mut f32,
    masking_ratio: &mut [IiiPsyRatio; 2],
    masking_ms_ratio: &mut [IiiPsyRatio; 2],
    percep_entropy: &mut [f32; 2],
    percep_ms_entropy: &mut [f32; 2],
    energy: &mut [f32; 4],
    blocktype_d: &mut [i32; 2],
) {
    // ratios
    let mut ms_ratio_l: f32 = 0.0;
    let mut ms_ratio_s: f32 = 0.0;

    // block type; every entry that is read below is written before
    let mut uselongblock = [true; 2];

    let mut numchn = ro.channels_out as usize;
    // chn=2 and 3 = Mid and Side channels
    if ro.mode == JOINT_STEREO {
        numchn = 4;
    }

    for chn in 0..numchn {
        energy[chn] = psy.tot_ener[chn];
        // there is a one granule delay. Copy maskings computed last call
        // into masking_ratio to return to calling program.
        if chn < 2 {
            // LR maskings
            percep_entropy[chn] = psy.pe[chn];
            masking_ratio[chn].en = psy.en[chn];
            masking_ratio[chn].thm = psy.thm[chn];
        } else {
            // MS maskings
            percep_ms_entropy[chn - 2] = psy.pe[chn];
            masking_ms_ratio[chn - 2].en = psy.en[chn];
            masking_ms_ratio[chn - 2].thm = psy.thm[chn];
        }
    }

    if numchn == 4 {
        inner_psy_chn4(ro, tl, psy, gr_out, &mut uselongblock);
    } else {
        inner_psy_general(ro, tl, psy, &mut uselongblock, numchn, gr_out);
    }

    // compute M/S thresholds from Johnston & Ferreira 1992 ICASSP paper
    if ro.mode == JOINT_STEREO {
        const CHMID: usize = 2;
        const CHSIDE: usize = 3;

        for sb in 0..SBMAX_L {
            // use this fix if L & R masking differs by 2db or less
            // if db = 10*log10(x2/x1) < 2
            // if (x2 < 1.58*x1)
            if psy.thm[0].l[sb] as f64 <= 1.58 * psy.thm[1].l[sb] as f64
                && psy.thm[1].l[sb] as f64 <= 1.58 * psy.thm[0].l[sb] as f64
            {
                let mld = ro.mld_l[sb] * psy.en[CHSIDE].l[sb];
                let rmid = max_f(psy.thm[CHMID].l[sb], min_f(psy.thm[CHSIDE].l[sb], mld));

                let mld = ro.mld_l[sb] * psy.en[CHMID].l[sb];
                let rside = max_f(psy.thm[CHSIDE].l[sb], min_f(psy.thm[CHMID].l[sb], mld));

                psy.thm[CHMID].l[sb] = rmid;
                psy.thm[CHSIDE].l[sb] = rside;
            }
        }
        for sb in 0..SBMAX_S {
            for sblock in 0..3 {
                if psy.thm[0].s[sb][sblock] as f64 <= 1.58 * psy.thm[1].s[sb][sblock] as f64
                    && psy.thm[1].s[sb][sblock] as f64 <= 1.58 * psy.thm[0].s[sb][sblock] as f64
                {
                    let mld = ro.mld_s[sb] * psy.en[CHSIDE].s[sb][sblock];
                    let rmid = max_f(
                        psy.thm[CHMID].s[sb][sblock],
                        min_f(psy.thm[CHSIDE].s[sb][sblock], mld),
                    );

                    let mld = ro.mld_s[sb] * psy.en[CHMID].s[sb][sblock];
                    let rside = max_f(
                        psy.thm[CHSIDE].s[sb][sblock],
                        min_f(psy.thm[CHMID].s[sb][sblock], mld),
                    );

                    psy.thm[CHMID].s[sb][sblock] = rmid;
                    psy.thm[CHSIDE].s[sb][sblock] = rside;
                }
            }
        }

        {
            // determine ms_ratio from masking thresholds
            // use ms_stereo (ms_ratio < .35) if average thresh. diff < 5 db
            let mut sidetot: f64 = 1.0;
            // a loop of about 30 rounds, so it cannot overflow
            for sb in SBMAX_L / 4..SBMAX_L {
                let x1 = min_f(psy.thm[0].l[sb], psy.thm[1].l[sb]) as f64;
                let mut x2 = max_f(psy.thm[0].l[sb], psy.thm[1].l[sb]) as f64;
                if x2 >= x1 * 1000.0 {
                    x2 = 1000.0;
                } else {
                    x2 /= x1;
                }
                sidetot *= x2;
            }
            sidetot = sidetot.log10(); // db
            // was .35*(sidetot/tot)/5.0*10
            ms_ratio_l = (sidetot * (0.7 / (SBMAX_L - SBMAX_L / 4) as f64)) as f32;
            ms_ratio_l = if (ms_ratio_l as f64) < 0.5 {
                ms_ratio_l
            } else {
                0.5
            };

            sidetot = 1.0;
            for sb in SBMAX_S / 4..SBMAX_S {
                for sblock in 0..3 {
                    let x1 = min_f(psy.thm[0].s[sb][sblock], psy.thm[1].s[sb][sblock]) as f64;
                    let mut x2 = max_f(psy.thm[0].s[sb][sblock], psy.thm[1].s[sb][sblock]) as f64;
                    if x2 >= x1 * 1000.0 {
                        x2 = 1000.0;
                    } else {
                        x2 /= x1;
                    }
                    sidetot *= x2;
                }
            }
            sidetot = sidetot.log10(); // db
            // was .35*(sidetot/tot)/5.0*10
            ms_ratio_s = (sidetot * (0.7 / (3 * (SBMAX_S - SBMAX_S / 4)) as f64)) as f32;
            ms_ratio_s = if (ms_ratio_s as f64) < 0.5 {
                ms_ratio_s
            } else {
                0.5
            };
        }

        // force both channels to use the same block type
        // this is necessary if the frame is to be encoded in ms_stereo.
        // But even without ms_stereo, FhG does this
        if !uselongblock[0] || !uselongblock[1] {
            uselongblock[0] = false;
            uselongblock[1] = false;
        }
    }

    // update the blocktype of the previous granule, since it depends on what
    // happend in this granule
    for chn in 0..ro.channels_out as usize {
        if uselongblock[chn] {
            // no attack : use long blocks
            debug_assert!(psy.blocktype_old[chn] != START_TYPE);
            let blocktype = if psy.blocktype_old[chn] == SHORT_TYPE {
                STOP_TYPE
            } else {
                NORM_TYPE
            };
            blocktype_d[chn] = psy.blocktype_old[chn]; // value returned to calling program
            psy.blocktype_old[chn] = blocktype; // save for next call to l3psy_anal
        } else {
            // attack : use short blocks
            if psy.blocktype_old[chn] == NORM_TYPE {
                psy.blocktype_old[chn] = START_TYPE;
            } else if psy.blocktype_old[chn] == STOP_TYPE {
                psy.blocktype_old[chn] = SHORT_TYPE;
            }
            blocktype_d[chn] = psy.blocktype_old[chn]; // value returned to calling program
            psy.blocktype_old[chn] = SHORT_TYPE; // save for next call to l3psy_anal
        }
    }
    psy.ms_ratio[gr_out] = if blocktype_d[0] == SHORT_TYPE {
        psy.ms_ratio_s_old
    } else {
        psy.ms_ratio_l_old
    };

    psy.ms_ratio_s_old = ms_ratio_s;
    psy.ms_ratio_l_old = ms_ratio_l;

    // we dont know the block type of this frame yet - assume long
    *ms_ratio_next = ms_ratio_l;
}

/// The model for mono and plain stereo: one channel after the other.
///
/// Upstream's version also handles `numchn == 4`, deriving mid and side
/// from L and R with `ms_convert()` when it reaches channel 2, but
/// `L3psycho_anal()` sends that case to `inner_psy_chn4()`, so only one or
/// two channels arrive here and that branch is left out.
///
/// It reads `RW.cw` as one channel's `float [HBLKSIZE]` (overwritten for
/// each channel) and `RW.nb_12` as `float [4][CBANDS*2]`.
///
/// Ported from `inner_psy_general()` in psymodel.c.
fn inner_psy_general(
    ro: &Ro,
    tl: &mut ThreadData,
    psy: &mut RwPsy,
    uselongblock: &mut [bool; 2],
    numchn: usize,
    gr_out: usize,
) {
    debug_assert!(numchn <= 2);
    for chn in 0..numchn {
        // convolution
        let mut eb = [0.0f32; CBANDS];
        let mut cb = [0.0f32; CBANDS];
        let mut thr = [0.0f32; CBANDS];

        // fft and energy calculation
        let wsamp_l = &tl.wsamp_l.0[(gr_out * 2 + (chn & 1)) * BLKSIZE..][..BLKSIZE];
        let wsamp_s = &tl.wsamp_s.0[(gr_out * 2 + (chn & 1)) * 3 * BLKSIZE_S..][..3 * BLKSIZE_S];
        let wsamp_s = |b: usize, j: usize| wsamp_s[b * BLKSIZE_S + j];
        let energy = &mut tl.energy.0;
        let energy_s = &mut tl.energy_s.0;

        // compute energies
        energy[0] = wsamp_l[0] * wsamp_l[0];

        psy.tot_ener[chn] = energy[0]; // sum total energy at nearly no extra cost

        for j in 1..=BLKSIZE / 2 {
            let re = wsamp_l[j];
            let im = wsamp_l[BLKSIZE - j];
            energy[j] = (re * re + im * im) * 0.5;
            if j > 10 {
                psy.tot_ener[chn] += energy[j];
            }
        }

        for b in 0..3 {
            energy_s[b * ENERGY_S_ROW] = wsamp_s(b, 0) * wsamp_s(b, 0);
            for j in 1..=BLKSIZE_S / 2 {
                let re = wsamp_s(b, j);
                let im = wsamp_s(b, BLKSIZE_S - j);
                energy_s[b * ENERGY_S_ROW + j] = (re * re + im * im) * 0.5;
            }
        }
        let energy = &tl.energy.0;
        let energy_s = |b: usize, j: usize| tl.energy_s.0[b * ENERGY_S_ROW + j];

        // compute unpredictability of first six spectral lines
        for j in 0..CW_LOWER_INDEX {
            let a = wsamp_l[j];
            let b = if j == 0 {
                wsamp_l[0]
            } else {
                wsamp_l[BLKSIZE - j]
            };
            let r = (energy[j] as f64).sqrt() as f32;
            psy.cw[j] = cw_from_history(&mut psy.sav, j, chn, a, b, r);
        }

        // compute unpredictability of next 200 spectral lines
        let mut j = CW_LOWER_INDEX;
        while (j as i32) < ro.cw_upper_index {
            // calculate unpredictability measure cw
            let mut numre: f32;
            let mut numim: f32;
            let mut den: f32;

            let k = (j + 2) / 4;
            // square (x1,y1)
            let mut r1 = energy_s(0, k);
            if r1 != 0.0 {
                let a1 = wsamp_s(0, k);
                let b1 = wsamp_s(0, BLKSIZE_S - k); // k is never 0
                numre = a1 * b1;
                numim = (a1 * a1 - b1 * b1) * 0.5;
                den = r1;
                r1 = (r1 as f64).sqrt() as f32;
            } else {
                numre = 1.0;
                numim = 0.0;
                den = 1.0;
            }

            // multiply by (x2,-y2)
            let mut r2 = energy_s(2, k);
            if r2 != 0.0 {
                let a2 = wsamp_s(2, k);
                let b2 = wsamp_s(2, BLKSIZE_S - k);
                let tmp2 = (numim + numre) * (a2 + b2) * 0.5;
                let tmp1 = -a2 * numre + tmp2;
                numre = -b2 * numim + tmp2;
                numim = tmp1;
                r2 = (r2 as f64).sqrt() as f32;
                den *= r2;
            }

            // r-prime factor
            let tmp = (2.0 * r1 - r2) / den;
            numre *= tmp;
            numim *= tmp;

            let rn = (energy_s(1, k) as f64).sqrt() as f32;
            den = (rn as f64 + ((2.0 * r1 - r2) as f64).abs()) as f32;
            if den != 0.0 {
                let an = wsamp_s(1, k);
                let bn = wsamp_s(1, BLKSIZE_S - k);
                numre = (an + bn) * 0.5 - numre;
                numim = (an - bn) * 0.5 - numim;
                den = (((numre * numre + numim * numim) as f64).sqrt() / den as f64) as f32;
            }
            psy.cw[j] = den;
            psy.cw[j + 1] = den;
            psy.cw[j + 2] = den;
            psy.cw[j + 3] = den;
            j += 4;
        }

        // Calculate the energy and the unpredictability in the threshold
        // calculation partitions
        let mut b = 0;
        let mut j = 0;
        while (j as i32) < ro.cw_upper_index && b < ro.npart_l_orig as usize {
            let mut ebb: f64 = 0.0;
            let mut cbb: f64 = 0.0;
            if ro.numlines_l[b] == 0 {
                break;
            }
            for _ in 0..ro.numlines_l[b] {
                ebb += energy[j] as f64;
                cbb += (energy[j] * psy.cw[j]) as f64;
                j += 1;
            }
            eb[b] = ebb as f32;
            cb[b] = cbb as f32;
            b += 1;
        }

        while b < ro.npart_l_orig as usize {
            debug_assert!(ro.numlines_l[b] != 0);
            let mut ebb: f64 = 0.0;
            for _ in 0..ro.numlines_l[b] {
                ebb += energy[j] as f64;
                j += 1;
            }
            eb[b] = ebb as f32;
            cb[b] = (ebb * 0.4) as f32;
            b += 1;
        }

        // convolve the partitioned energy and unpredictability with the
        // spreading function, s3_l[b][k]
        psy.pe[chn] = 0.0; // calculate perceptual entropy
        (ro.fns.psy.convolute_energy)(
            ro,
            psy.blocktype_old[chn & 1] == SHORT_TYPE,
            &eb,
            &cb,
            &mut thr,
            &mut psy.nb_12.0[chn],
        );

        for b in 0..ro.npart_l as usize {
            let thrpe = max_f(thr[b], ro.ath.cb[b]);
            if thrpe < eb[b] {
                psy.pe[chn] = (psy.pe[chn] as f64
                    - ro.numlines_l[b] as f64 * ((thrpe / eb[b]) as f64).ln())
                    as f32;
            }
        }

        // determine the block type (window type) based on L & R channels
        {
            // compute PE for all 4 channels
            let mut ma: f32 = 0.0;
            let mut mb: f32 = 0.0;
            let mut mc: f32 = 0.0;
            for j in HBLKSIZE_S / 2..HBLKSIZE_S {
                ma += energy_s(0, j);
                mb += energy_s(1, j);
                mc += energy_s(2, j);
            }
            let mut mn = min_f(ma, mb);
            mn = min_f(mn, mc);
            let mut mx = max_f(ma, mb);
            mx = max_f(mx, mc);

            // bit allocation is based on pe.
            if mx > mn {
                let tmp = (400.0 * (mx as f64 / (1e-12 + mn as f64)).ln()) as f32;
                if tmp > psy.pe[chn] {
                    psy.pe[chn] = tmp;
                }
            }

            // block type is based just on L or R channel
            if chn < 2 {
                uselongblock[chn] = true;
                // tuned for t1.wav. doesnt effect most other samples
                if psy.pe[chn] > 3000.0 {
                    uselongblock[chn] = false;
                }
                if mx > 30.0 * mn {
                    // big surge of energy - always use short blocks
                    uselongblock[chn] = false;
                } else if mx > 10.0 * mn && psy.pe[chn] > 1000.0 {
                    // medium surge, medium pe - use short blocks
                    uselongblock[chn] = false;
                }
            }
        }

        // compute masking thresholds for both short and long blocks
        // longblock threshold calculation (part 2)
        for sb in 0..SBMAX_L {
            let bu = ro.bu_l[sb] as usize;
            let bo = ro.bo_l[sb] as usize;
            let mut enn: f64 = 0.5 * (eb[bu] + eb[bo]) as f64;
            let mut thmm: f64 = 0.5 * (thr[bu] + thr[bo]) as f64;

            for b in bu + 1..bo {
                enn += eb[b] as f64;
                thmm += thr[b] as f64;
            }
            psy.en[chn].l[sb] = enn as f32;
            psy.thm[chn].l[sb] = thmm as f32;
        }

        // threshold calculation for short blocks
        for sblock in 0..3 {
            let mut j = 0;
            for b in 0..ro.npart_s_orig as usize {
                let mut ecb: f32 = energy_s(sblock, j);
                j += 1;
                for _ in 1..ro.numlines_s[b] {
                    ecb += energy_s(sblock, j);
                    j += 1;
                }
                eb[b] = ecb;
            }

            for b in 0..ro.npart_s as usize {
                let mut ecb: f32 = 0.0;
                for k in ro.s3ind_s[b][0]..=ro.s3ind_s[b][1] {
                    let k = k as usize;
                    ecb += ro.s3_s[b][k] * eb[k];
                }
                ecb *= ro.snr_s[b];
                thr[b] = if 1e-6 > ecb as f64 {
                    1e-6f64 as f32
                } else {
                    ecb
                };
            }

            for sb in 0..SBMAX_S {
                let bu = ro.bu_s[sb] as usize;
                let bo = ro.bo_s[sb] as usize;
                let mut enn: f64 = 0.5 * (eb[bu] + eb[bo]) as f64;
                let mut thmm: f64 = 0.5 * (thr[bu] + thr[bo]) as f64;
                for b in bu + 1..bo {
                    enn += eb[b] as f64;
                    thmm += thr[b] as f64;
                }
                psy.en[chn].s[sb][sblock] = enn as f32;
                psy.thm[chn].s[sb][sblock] = thmm as f32;
            }
        }
    }
}

/// The spreading function. Values returned in units of energy.
///
/// Ported from `s3_func()` in psymodel.c.
fn s3_func(bark: f32) -> f32 {
    let mut tempx: f32 = bark;
    if tempx >= 0.0 {
        tempx *= 3.0;
    } else {
        tempx = (tempx as f64 * 1.5) as f32;
    }

    let x: f32 = if tempx as f64 >= 0.5 && tempx as f64 <= 2.5 {
        let temp: f32 = (tempx as f64 - 0.5) as f32;
        (8.0 * ((temp * temp) as f64 - 2.0 * temp as f64)) as f32
    } else {
        0.0
    };
    tempx = (tempx as f64 + 0.474) as f32;
    let tempy: f32 =
        (15.811389 + 7.5 * tempx as f64 - 17.5 * (1.0 + (tempx * tempx) as f64).sqrt()) as f32;

    if tempy as f64 <= -60.0 {
        return 0.0;
    }

    tempx = (((x + tempy) as f64) * LN_TO_LOG10).exp() as f32;

    // Normalization. The spreading function should be normalized so that
    // the integral of s3[bark] d(bark) from -inf to +inf is 1.
    tempx = (tempx as f64 / 0.6609193) as f32;
    tempx
}

/// Computes `numlines`, the number of spectral lines in each partition band
/// of an FFT of `blksize` points (each partition band should be about
/// DELBARK wide), and `partition`, the band of each line. Returns the number
/// of partition bands.
///
/// Upstream has this code twice in `L3para_read()`, for long and for short
/// blocks.
fn partition_bands(
    sfreq: f32,
    blksize: i32,
    numlines: &mut [i32; CBANDS],
    partition: &mut [i32; HBLKSIZE],
) -> i32 {
    let mut j: i32 = 0;
    let mut i: usize = 0;
    while i < CBANDS {
        let mut j2 = j;
        j2 = j2.min(blksize / 2);

        loop {
            // find smallest j2 >= j so that (bark - bark_l[i-1]) < DELBARK
            let ji = j as f32;
            let bark1 = freq2bark(sfreq * ji / blksize as f32);

            j2 += 1;
            let ji = j2 as f32;
            let bark2 = freq2bark(sfreq * ji / blksize as f32);
            if !(((bark2 - bark1) as f64) < DELBARK && j2 <= blksize / 2) {
                break;
            }
        }

        for k in j..j2 {
            partition[k as usize] = i as i32;
        }
        numlines[i] = j2 - j;
        j = j2;
        if j > blksize / 2 {
            break;
        }
        i += 1;
    }
    let npart = i as i32 + 1;
    debug_assert!(npart <= CBANDS as i32);
    npart
}

/// Computes which partition bands are in which scalefactor bands: the
/// partition band of the first (`bu`) and of the last (`bo`) line of each
/// scalefactor band. `bands` holds the scalefactor band boundaries in MDCT
/// lines, of which a block has `mdct_lines`.
///
/// Upstream has this code twice in `L3para_read()`, for long and for short
/// blocks.
///
/// The next band's start is this band's end, so its freq1 equals this
/// band's freq2, and therefore `bo[sfb] == bu[sfb+1]`.
fn sfb_partitions(
    sfreq: f32,
    blksize: i32,
    mdct_lines: i32,
    bands: &[i32],
    partition: &[i32; HBLKSIZE],
    bu: &mut [i32],
    bo: &mut [i32],
) {
    for sfb in 0..bands.len() - 1 {
        let start = bands[sfb];
        let end = bands[sfb + 1];
        let freq1: f32 = (sfreq as f64 * (start as f64 - 0.5) / (2 * mdct_lines) as f64) as f32;
        let freq2: f32 = (sfreq as f64 * ((end - 1) as f64 + 0.5) / (2 * mdct_lines) as f64) as f32;

        let mut i1 = (0.5 + (blksize as f32 * freq1 / sfreq) as f64).floor() as i32;
        if i1 < 0 {
            i1 = 0;
        }
        let mut i2 = (0.5 + (blksize as f32 * freq2 / sfreq) as f64).floor() as i32;
        if i2 > blksize / 2 {
            i2 = blksize / 2;
        }

        debug_assert!((i1 as usize) < HBLKSIZE);
        debug_assert!((i2 as usize) < HBLKSIZE);
        bu[sfb] = partition[i1 as usize];
        bo[sfb] = partition[i2 as usize];
    }
}

/// Fills the tables of the model that depend on the sample rate `sfreq`:
/// the partition bands, their mapping to scalefactor bands, the ATH per
/// partition band, the spreading functions, and the stereo demasking
/// thresholds. Reads `RO.scalefac_band`.
///
/// Ported from `L3para_read()` in psymodel.c.
fn l3para_read(ro: &mut Ro, sfreq: f32) {
    let mut bval_l = [0.0f32; CBANDS];
    let mut bval_s = [0.0f32; CBANDS];
    let mut bval_l_width = [0.0f32; CBANDS];
    let mut bval_s_width = [0.0f32; CBANDS];
    let mut partition = [0i32; HBLKSIZE];

    // compute numlines, the number of spectral lines in each partition band
    ro.npart_l_orig = partition_bands(sfreq, BLKSIZE as i32, &mut ro.numlines_l, &mut partition);
    let npart_l_orig = ro.npart_l_orig as usize;

    // compute which partition bands are in which scalefactor bands
    sfb_partitions(
        sfreq,
        BLKSIZE as i32,
        576,
        &ro.scalefac_band.l,
        &partition,
        &mut ro.bu_l,
        &mut ro.bo_l,
    );

    // compute bark value and ATH of each critical band
    let mut j: i32 = 0;
    for i in 0..npart_l_orig {
        // Calculating the medium bark scaled frequency of the spectral lines
        // from j ... j + numlines[i]-1 (=spectral lines in parition band i)
        let k = ro.numlines_l[i] - 1;
        let bark1 = freq2bark(sfreq * j as f32 / BLKSIZE as f32);
        let bark2 = freq2bark(sfreq * (j + k) as f32 / BLKSIZE as f32);
        bval_l[i] = (0.5 * (bark1 + bark2) as f64) as f32;

        let bark1 = freq2bark((sfreq as f64 * (j as f64 - 0.5) / BLKSIZE as f64) as f32);
        let bark2 = freq2bark((sfreq as f64 * ((j + k) as f64 + 0.5) / BLKSIZE as f64) as f32);
        bval_l_width[i] = bark2 - bark1;

        ro.ath.cb[i] = 1.0e37; // preinit for minimum search
        for _ in 0..ro.numlines_l[i] {
            let freq: f32 = ((sfreq * j as f32) as f64 / (1000.0 * BLKSIZE as f64)) as f32;
            debug_assert!(freq <= 24.0);
            // scale to FFT units; returned value is in dB
            let mut level: f32 = ath_formula(ro, freq * 1000.0) - 20.0;
            level = pow(10.0, 0.1 * level as f64) as f32; // convert from dB -> energy
            level *= ro.numlines_l[i] as f32;
            if level < ro.ath.cb[i] {
                ro.ath.cb[i] = level;
            }
            j += 1;
        }
    }

    // MINVAL. For low freq, the strength of the masking is limited by minval
    // this is an ISO MPEG1 thing, dont know if it is really needed
    for i in 0..npart_l_orig {
        let mut x: f64 = -20.0 + bval_l[i] as f64 * 20.0 / 10.0;
        if bval_l[i] > 10.0 {
            x = 0.0;
        }
        ro.minval[i] = pow(10.0, x / 10.0) as f32;
    }

    // SHORT BLOCKS

    // compute numlines
    ro.npart_s_orig = partition_bands(sfreq, BLKSIZE_S as i32, &mut ro.numlines_s, &mut partition);
    let npart_s_orig = ro.npart_s_orig as usize;

    // compute which partition bands are in which scalefactor bands
    sfb_partitions(
        sfreq,
        BLKSIZE_S as i32,
        192,
        &ro.scalefac_band.s,
        &partition,
        &mut ro.bu_s,
        &mut ro.bo_s,
    );

    // compute bark values of each critical band
    let mut j: i32 = 0;
    for i in 0..npart_s_orig {
        let k = ro.numlines_s[i] - 1;

        let bark1 = freq2bark(sfreq * j as f32 / BLKSIZE_S as f32);
        let bark2 = freq2bark(sfreq * (j + k) as f32 / BLKSIZE_S as f32);
        bval_s[i] = (0.5 * (bark1 + bark2) as f64) as f32;

        let bark1 = freq2bark((sfreq as f64 * (j as f64 - 0.5) / BLKSIZE_S as f64) as f32);
        let bark2 = freq2bark((sfreq as f64 * ((j + k) as f64 + 0.5) / BLKSIZE_S as f64) as f32);
        bval_s_width[i] = bark2 - bark1;
        j += k + 1;

        // SNR formula
        let snr: f32 = if bval_s[i] < 13.0 {
            -8.25
        } else {
            (-4.5 * (bval_s[i] - 13.0) as f64 / (24.0 - 13.0)
                + -8.25 * (bval_s[i] - 24.0) as f64 / (13.0 - 24.0)) as f32
        };

        ro.snr_s[i] = pow(10.0, snr as f64 / 10.0) as f32;
    }

    // Now compute the spreading function, s[j][i], the value of the
    // spreading function, centered at band j, for band i, store for later
    // use.
    // i.e.: sum over j to spread into signal barkval=i
    // NOTE: i and j are used opposite as in the ISO docs
    for i in 0..npart_l_orig {
        for j in 0..npart_l_orig {
            ro.s3_l[i][j] = s3_func(bval_l[i] - bval_l[j]) * bval_l_width[j];
        }
    }
    for i in 0..npart_s_orig {
        for j in 0..npart_s_orig {
            ro.s3_s[i][j] = s3_func(bval_s[i] - bval_s[j]) * bval_s_width[j];
        }
    }

    // compute:
    // npart_l_orig = number of partition bands before convolution
    // npart_l = number of partition bands after convolution
    ro.npart_l = ro.bo_l[SBMAX_L - 1] + 1;
    ro.npart_s = ro.bo_s[SBMAX_S - 1] + 1;

    debug_assert!(ro.npart_l <= ro.npart_l_orig);
    debug_assert!(ro.npart_s <= ro.npart_s_orig);

    // setup stereo demasking thresholds
    // formula reverse enginerred from plot in paper
    for i in 0..SBMAX_S {
        let mut arg: f32 = freq2bark(sfreq * ro.scalefac_band.s[i] as f32 / (2 * 192) as f32);
        arg = ((if (arg as f64) < 15.5 {
            arg as f64
        } else {
            15.5
        }) / 15.5) as f32;

        let mld: f32 = (1.25 * (1.0 - (PI * arg as f64).cos()) - 2.5) as f32;
        ro.mld_s[i] = pow(10.0, mld as f64) as f32;
    }
    for i in 0..SBMAX_L {
        let mut arg: f32 = freq2bark(sfreq * ro.scalefac_band.l[i] as f32 / (2 * 576) as f32);
        arg = ((if (arg as f64) < 15.5 {
            arg as f64
        } else {
            15.5
        }) / 15.5) as f32;

        let mld: f32 = (1.25 * (1.0 - (PI * arg as f64).cos()) - 2.5) as f32;
        ro.mld_l[i] = pow(10.0, mld as f64) as f32;
    }

    // setup temporal masking
    const TEMPORALMASK_SUSTAIN_SEC: f64 = 0.01;
    #[allow(clippy::neg_multiply)]
    let exponent: f64 = -1.0 * LOG10 / (TEMPORALMASK_SUSTAIN_SEC * sfreq as f64 / 192.0);
    ro.decay = exponent.exp() as f32;
}

/// For each of the `npart` partition bands after convolution, the first and
/// the last of the `npart_orig` bands whose spreading function `s3` reaches
/// it.
///
/// Upstream has this code twice in `psymodel_init()`, for long and for
/// short blocks.
fn spreading_ranges(
    s3: &[[f32; CBANDS]; CBANDS],
    npart: i32,
    npart_orig: i32,
    s3ind: &mut [[i32; 2]; CBANDS],
) {
    for i in 0..npart as usize {
        let mut j = 0;
        while j < npart_orig {
            if s3[i][j as usize] != 0.0 {
                break;
            }
            j += 1;
        }
        s3ind[i][0] = j;

        let mut j = npart_orig - 1;
        while j > 0 {
            if s3[i][j as usize] != 0.0 {
                break;
            }
            j -= 1;
        }
        s3ind[i][1] = j;
    }
}

/// Sets up the model for `RO.out_samplerate`: its tables in `RO` (among them
/// `RW.ATH.cb`, `RO.decay` and `tonalityTbl`) and its initial state in `RW`.
/// Needs `RO.out_samplerate`, `RO.scalefac_band` and `RO.VBR` (which picks
/// the ATH formula), and `psy` as `memset()` left it. Returns 0; upstream
/// would return -1 if `L3para_read()` failed, which it never does.
///
/// Ported from `psymodel_init()` in psymodel.c.
pub fn psymodel_init(ro: &mut Ro, psy: &mut RwPsy) -> i32 {
    let samplerate = ro.out_samplerate;
    psy.blocktype_old[0] = SHORT_TYPE;
    psy.blocktype_old[1] = SHORT_TYPE;

    for i in 0..4 {
        psy.nb_12[i] = [1e20; CBANDS * 2];
        psy.en[i].l = [1e20; SBMAX_L];
        psy.thm[i].l = [1e20; SBMAX_L];
        psy.en[i].s = [[1e20; 3]; SBMAX_S];
        psy.thm[i].s = [[1e20; 3]; SBMAX_S];
    }

    let cwlimit: f32 = 8871.7;
    ro.cw_upper_index = (cwlimit as f64 * 1024.0 / ro.out_samplerate as f64) as i32;
    ro.cw_upper_index = ro.cw_upper_index.min(HBLKSIZE as i32 - 4); // j+3 < HBLKSIZE-1
    ro.cw_upper_index = ro.cw_upper_index.max(6);

    psy.cw.fill(0.4);

    l3para_read(ro, samplerate as f32);

    // npart_l_orig = number of partition bands before convolution
    // npart_l = number of partition bands after convolution
    spreading_ranges(&ro.s3_l, ro.npart_l, ro.npart_l_orig, &mut ro.s3ind);
    spreading_ranges(&ro.s3_s, ro.npart_s, ro.npart_s_orig, &mut ro.s3ind_s);

    // the right end is computed too, to be safe
    for i in 0..=TONALITY_TBL_NUM {
        let factor: f64 = (LIMIT_U - LIMIT_L) / TONALITY_TBL_NUM as f64;
        let x: f64 = i as f64 * factor + LIMIT_L;
        ro.tonality_tbl[i * 2] = (COEFF1 * pow(x, COEFF2)) as f32; // value
        ro.tonality_tbl[i * 2 + 1] = (COEFF1 * COEFF2 * factor * pow(x, COEFF2 - 1.0)) as f32; // slope
    }

    let mut b = 0;
    let mut j = 0;
    while j < ro.cw_upper_index && b < ro.npart_l_orig {
        if ro.numlines_l[b as usize] == 0 {
            break;
        }
        j += ro.numlines_l[b as usize];
        b += 1;
    }
    ro.npart_l_pre_max = b;
    0
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::SF_BAND_INDEX;
    use crate::testdump::assert_f32_bits_eq;

    fn init_44100() -> (Ro, RwPsy) {
        let mut ro = Ro::zeroed();
        ro.out_samplerate = 44100;
        ro.scalefac_band = SF_BAND_INDEX[3];
        let mut psy = RwPsy::new();
        assert_eq!(psymodel_init(&mut ro, &mut psy), 0);
        (ro, psy)
    }

    #[test]
    fn init_partitions_cover_the_spectrum() {
        let (ro, psy) = init_44100();
        assert!(ro.npart_l <= ro.npart_l_orig && ro.npart_l_orig <= CBANDS as i32);
        assert!(ro.npart_s <= ro.npart_s_orig && ro.npart_s_orig <= CBANDS as i32);
        let lines_l: i32 = ro.numlines_l[..ro.npart_l_orig as usize].iter().sum();
        let lines_s: i32 = ro.numlines_s[..ro.npart_s_orig as usize].iter().sum();
        assert_eq!(lines_l, HBLKSIZE as i32);
        assert_eq!(lines_s, HBLKSIZE_S as i32);
        for sfb in 0..SBMAX_L - 1 {
            assert_eq!(ro.bo_l[sfb], ro.bu_l[sfb + 1]);
        }
        assert_eq!(psy.blocktype_old, [SHORT_TYPE; 2]);
        assert!(psy.cw.iter().all(|&c| c == 0.4));
    }

    #[test]
    fn tonality_table_follows_the_power_law() {
        let (ro, _) = init_44100();
        for &ratio in &[0.05f64, 0.1, 0.2, 0.3, 0.4, 0.49] {
            let got = tonality(&ro, ((ratio - LIMIT_L) * TONALITY_SCALE) as f32) as f64;
            let want = COEFF1 * ratio.powf(COEFF2);
            assert!((got - want).abs() < 1e-5, "{ratio}: {got} vs {want}");
        }
        // The ends meet the constants used outside the table's range.
        assert!((ro.tonality_tbl[0] as f64 - LIMIT_L_VAL).abs() < 1e-6);
        assert!((ro.tonality_tbl[TONALITY_TBL_NUM * 2] as f64 - LIMIT_U_VAL).abs() < 1e-6);
    }

    #[test]
    fn log_c_approximates_ln() {
        for &x in &[1e-12f32, 1e-6, 0.001, 0.3, 0.5, 0.75, 1.0] {
            let got = log_c(x) as f64;
            let want = (x as f64).ln();
            assert!(
                (got - want).abs() < 1e-5 * want.abs().max(1.0),
                "{x}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn spreading_function_peaks_near_zero_and_falls_off() {
        let peak = s3_func(0.0);
        assert!(peak > 0.0);
        assert!(s3_func(1.0) < peak && s3_func(-1.0) < peak);
        // The slope is twice as steep for positive arguments.
        assert!(s3_func(1.0) < s3_func(-1.0));
        assert_eq!(s3_func(10.0), 0.0);
        assert_eq!(s3_func(-10.0), 0.0);
    }

    #[test]
    fn min_max_keep_the_c_nan_behaviour() {
        assert!(min_f(f32::NAN, 1.0) == 1.0);
        assert!(min_f(1.0, f32::NAN).is_nan());
        assert!(max_f(f32::NAN, 1.0) == 1.0);
        assert!(max_f(1.0, f32::NAN).is_nan());
    }

    /// The routines ported from psysse.nas and psymodela.nas against the
    /// scalar routines on generated inputs.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(super) mod sse_routines {
        use super::super::sse::*;
        use super::*;
        use crate::api::{MU_T_MMX, MU_T_SSE, MU_T_SSE2};

        #[cfg(target_arch = "x86")]
        pub(in crate::psymodel) fn cpu_has_sse2() -> bool {
            std::arch::is_x86_feature_detected!("sse2")
        }

        #[cfg(target_arch = "x86_64")]
        pub(in crate::psymodel) fn cpu_has_sse2() -> bool {
            true
        }

        #[test]
        fn constants_are_the_floats_the_assembler_stores() {
            let parsed = |s: &str| s.parse::<f32>().unwrap().to_bits();
            // psysse.nas
            assert_eq!(LIMIT_L_F.to_bits(), parsed("0.0487558430"));
            assert_eq!(LIMIT_U_F.to_bits(), parsed("0.4989003826"));
            assert_eq!(COEF3.to_bits(), parsed("568.70622093"));
            assert_eq!(SQRT2_F.to_bits(), parsed("1.4142135623"));
            assert_eq!(LOG_E_2_F.to_bits(), parsed("0.6931471805"));
            assert_eq!(A2.to_bits(), parsed("2.0000006209"));
            assert_eq!(B2.to_bits(), parsed("0.6664778517"));
            assert_eq!(C2.to_bits(), parsed("0.4139745860"));
            // psymodela.nas writes more digits of the same numbers
            assert_eq!(LIMIT_L_F.to_bits(), parsed("0.048755842987912974"));
            assert_eq!(LIMIT_U_F.to_bits(), parsed("0.498900382609471840"));
            assert_eq!(COEF3.to_bits(), parsed("568.70622092899725"));
            // bytes of the assembled data segment
            assert_eq!(FMAX.to_bits(), 0x799a_130c);
            assert_eq!(1.0e-6f32.to_bits(), 0x3586_37bd);
            assert_eq!(0.4f32.to_bits(), 0x3ecc_cccd);
        }

        /// Deterministic test values.
        pub(super) struct Rng(pub(super) u64);

        impl Rng {
            /// Uniform in [0, 1).
            pub(super) fn unit(&mut self) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (self.0 >> 40) as f32 / (1u64 << 24) as f32
            }

            /// Uniform in [-amp, amp).
            pub(super) fn signed(&mut self, amp: f32) -> f32 {
                (self.unit() * 2.0 - 1.0) * amp
            }

            /// An energy: positive, over many orders of magnitude.
            pub(super) fn energy(&mut self) -> f32 {
                (self.unit() * 20.0).exp()
            }
        }

        /// The model's tables for a sample rate (with the scalefactor bands
        /// of table `sfb` of `SF_BAND_INDEX`).
        pub(super) fn init(samplerate: i32, sfb: usize) -> (Ro, RwPsy) {
            let mut ro = Ro::zeroed();
            ro.out_samplerate = samplerate;
            ro.scalefac_band = SF_BAND_INDEX[sfb];
            let mut psy = RwPsy::new();
            assert_eq!(psymodel_init(&mut ro, &mut psy), 0);
            (ro, psy)
        }

        pub(super) const RATES: [(i32, usize); 3] = [(44100, 3), (48000, 4), (16000, 2)];

        /// Thread data with random spectra in `psywork` and the energies
        /// the scalar routines compute from them: the long ones first (as
        /// `inner_psy_chn4()` has them before `inner_psy_sub1`), then the
        /// short ones in their place.
        pub(super) fn thread_data(rng: &mut Rng) -> Box<ThreadData> {
            let mut tl = ThreadData::new(0, 0);
            let mut psy = RwPsy::new();
            for v in tl.psywork[..BLKSIZE * 4].iter_mut() {
                *v = rng.signed(3000.0);
            }
            inner_psy_sub1_c(&mut tl, &mut psy);
            for v in tl.psywork[..BLKSIZE_S * 3 * 4].iter_mut() {
                *v = rng.signed(3000.0);
            }
            inner_psy_sub2_c(&mut tl);
            tl
        }

        /// The largest difference between `got` and `want`, relative to
        /// `want` but not to less than `floor`.
        pub(super) fn max_rel_diff(got: &[f32], want: &[f32], floor: f32) -> f32 {
            assert_eq!(got.len(), want.len());
            got.iter()
                .zip(want)
                .map(|(g, w)| {
                    assert!(g.is_finite() && w.is_finite(), "{g} {w}");
                    (g - w).abs() / w.abs().max(floor)
                })
                .fold(0.0, f32::max)
        }

        #[test]
        fn sub1_gives_the_energies_of_c() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(1);
            let mut tl_c = ThreadData::new(0, 0);
            for v in tl_c.psywork[..BLKSIZE * 4].iter_mut() {
                *v = rng.signed(3000.0);
            }
            let mut tl = ThreadData::new(0, 0);
            tl.psywork.copy_from_slice(&tl_c.psywork[..]);
            let mut psy_c = RwPsy::new();
            let mut psy = RwPsy::new();
            inner_psy_sub1_c(&mut tl_c, &mut psy_c);
            inner_psy_sub1_sse(&mut tl, &mut psy);
            assert_f32_bits_eq("energy", &tl.energy[..], &tl_c.energy[..]);
            // The totals are summed in another order.
            assert!(max_rel_diff(&psy.tot_ener, &psy_c.tot_ener, 1.0) < 1e-5);
        }

        #[test]
        fn sub2_gives_the_bits_of_c() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(2);
            let mut tl_c = ThreadData::new(0, 0);
            for v in tl_c.psywork[..BLKSIZE_S * 3 * 4].iter_mut() {
                *v = rng.signed(3000.0);
            }
            let mut tl = ThreadData::new(0, 0);
            tl.psywork.copy_from_slice(&tl_c.psywork[..]);
            inner_psy_sub2_c(&mut tl_c);
            inner_psy_sub2_sse(&mut tl);
            assert_f32_bits_eq("energy_s", &tl.energy_s[..], &tl_c.energy_s[..]);
        }

        #[test]
        fn sub5_gives_the_bits_of_c() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(5);
            for (samplerate, sfb) in RATES {
                let (ro, mut psy_c) = init(samplerate, sfb);
                let (_, mut psy) = init(samplerate, sfb);
                let mut tl_c = thread_data(&mut rng);
                // some silent lines, some below the 1e-6 floor of thr
                for (i, v) in tl_c.energy_s.iter_mut().enumerate() {
                    match i % 7 {
                        0 => *v = 0.0,
                        1 => *v *= 1e-15,
                        _ => {}
                    }
                }
                let mut tl = ThreadData::new(0, 0);
                tl.energy_s.copy_from_slice(&tl_c.energy_s[..]);
                inner_psy_sub5_c(&ro, &mut tl_c, &mut psy_c);
                inner_psy_sub5_sse(&ro, &mut tl, &mut psy);
                for chn in 0..4 {
                    assert_f32_bits_eq(
                        &format!("{samplerate} Hz: en[{chn}].s"),
                        psy.en[chn].s.as_flattened(),
                        psy_c.en[chn].s.as_flattened(),
                    );
                    assert_f32_bits_eq(
                        &format!("{samplerate} Hz: thm[{chn}].s"),
                        psy.thm[chn].s.as_flattened(),
                        psy_c.thm[chn].s.as_flattened(),
                    );
                    // the long block values are not this routine's
                    assert_f32_bits_eq("en.l", &psy.en[chn].l, &psy_c.en[chn].l);
                    assert_f32_bits_eq("thm.l", &psy.thm[chn].l, &psy_c.thm[chn].l);
                }
            }
        }

        #[test]
        fn sub6_gives_the_bits_of_c_except_the_float_product() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(6);
            for (samplerate, sfb) in RATES {
                let (ro, mut psy) = init(samplerate, sfb);
                for v in psy.cw.iter_mut() {
                    *v = rng.unit();
                }
                let mut tl_c = thread_data(&mut rng);
                let mut tl = ThreadData::new(0, 0);
                tl.energy.copy_from_slice(&tl_c.energy[..]);
                inner_psy_sub6_c(&ro, &mut tl_c, &psy);
                inner_psy_sub6_sse(&ro, &mut tl, &psy);
                let orig = ro.npart_l_orig as usize * 4;
                let pre_max = ro.npart_l_pre_max as usize * 4;
                let (eb, cb) = tl.psywork[..CBANDS * 8].split_at(CBANDS * 4);
                let (eb_c, cb_c) = tl_c.psywork[..CBANDS * 8].split_at(CBANDS * 4);
                assert_f32_bits_eq("eb", &eb[..orig], &eb_c[..orig]);
                assert_f32_bits_eq("cb", &cb[..pre_max], &cb_c[..pre_max]);
                // above npart_l_pre_max: 0.4 as float, where C has a double
                let product: Vec<f32> = eb[pre_max..orig].iter().map(|e| e * 0.4f32).collect();
                assert_f32_bits_eq("cb = eb * 0.4f", &cb[pre_max..orig], &product);
                if pre_max < orig {
                    assert!(max_rel_diff(&cb[pre_max..orig], &cb_c[pre_max..orig], 1e-30) < 1e-6);
                }
            }
        }

        /// Inputs of `inner_psy_sub3`: partition energies, and
        /// unpredictabilities from fully tonal to fully noisy; the side
        /// channel silent.
        pub(super) fn sub3_inputs(rng: &mut Rng, psy: &mut RwPsy) -> (Vec<f32>, Vec<f32>) {
            let mut eb = vec![0.0f32; CBANDS * 4];
            let mut cb = vec![0.0f32; CBANDS * 4];
            for i in 0..CBANDS * 4 {
                if i % 4 == 3 {
                    continue;
                }
                eb[i] = rng.energy();
                cb[i] = eb[i] * rng.unit() * 0.7;
            }
            for v in psy.nb_12.as_flattened_mut() {
                *v = rng.energy() * 0.01;
            }
            (eb, cb)
        }

        #[test]
        fn sub3_versions_stay_close_to_c() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(3);
            for (samplerate, sfb) in RATES {
                for blocktype_old in [[NORM_TYPE, SHORT_TYPE], [SHORT_TYPE, NORM_TYPE]] {
                    let (ro, mut psy_c) = init(samplerate, sfb);
                    let (eb, cb) = sub3_inputs(&mut rng, &mut psy_c);
                    psy_c.blocktype_old = blocktype_old;
                    let nb_12_in = psy_c.nb_12.0;
                    let mut thr_c = vec![0.0f32; CBANDS * 4];
                    inner_psy_sub3_c(&ro, &mut psy_c, &eb, &cb, &mut thr_c);
                    for sub3 in [inner_psy_sub3_sse as InnerPsySub3Fn, inner_psy_sub3_sse2_p4] {
                        let (_, mut psy) = init(samplerate, sfb);
                        psy.blocktype_old = blocktype_old;
                        psy.nb_12.0 = nb_12_in;
                        let mut thr = vec![0.0f32; CBANDS * 4];
                        sub3(&ro, &mut psy, &eb, &cb, &mut thr);
                        assert!(max_rel_diff(&thr, &thr_c, 1e-30) < 1e-5);
                        assert!(
                            max_rel_diff(
                                psy.nb_12.as_flattened(),
                                psy_c.nb_12.as_flattened(),
                                1e-30
                            ) < 1e-5
                        );
                        assert!(max_rel_diff(&psy.pe, &psy_c.pe, 100.0) < 1e-5);
                    }
                }
            }
        }

        #[test]
        fn convolute_energy_stays_close_to_c() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(9);
            for (samplerate, sfb) in RATES {
                for type_flag in [false, true] {
                    let (ro, _) = init(samplerate, sfb);
                    let mut eb = [0.0f32; CBANDS];
                    let mut cb = [0.0f32; CBANDS];
                    let mut nb_12_c = [0.0f32; CBANDS * 2];
                    for b in 0..CBANDS {
                        eb[b] = rng.energy();
                        cb[b] = eb[b] * rng.unit() * 0.7;
                        nb_12_c[b * 2] = rng.energy() * 0.01;
                        nb_12_c[b * 2 + 1] = rng.energy() * 0.01;
                    }
                    let mut nb_12 = nb_12_c;
                    let mut thr_c = [0.0f32; CBANDS];
                    let mut thr = [0.0f32; CBANDS];
                    convolute_energy_c(&ro, type_flag, &eb, &cb, &mut thr_c, &mut nb_12_c);
                    convolute_energy_sse(&ro, type_flag, &eb, &cb, &mut thr, &mut nb_12);
                    // C takes constants at the ends of the tonality range
                    // that are not exactly the ends of the table.
                    assert!(max_rel_diff(&thr, &thr_c, 1e-30) < 1e-4);
                    assert!(max_rel_diff(&nb_12, &nb_12_c, 1e-30) < 1e-4);
                }
            }
        }

        #[test]
        fn convolute_energy_of_silence_is_silence() {
            if !cpu_has_sse2() {
                return;
            }
            let (ro, _) = init(44100, 3);
            let eb = [0.0f32; CBANDS];
            let cb = [0.0f32; CBANDS];
            let mut thr = [f32::NAN; CBANDS];
            let mut nb_12 = [1e20f32; CBANDS * 2];
            convolute_energy_sse(&ro, false, &eb, &cb, &mut thr, &mut nb_12);
            let npart_l = ro.npart_l as usize;
            assert!(thr[..npart_l].iter().all(|t| t.to_bits() == 0));
            for b in 0..npart_l {
                assert_eq!(nb_12[b * 2].to_bits(), 0);
                assert_eq!(nb_12[b * 2 + 1], 1e20);
            }
        }

        #[test]
        fn sub4_versions_stay_close_to_c() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(4);
            // 44100 Hz: the three run the same number of times
            let (ro, mut psy_c) = init(44100, 3);
            assert_eq!((ro.cw_upper_index - CW_LOWER_INDEX as i32) % 4, 0);
            let tl = thread_data(&mut rng);
            inner_psy_sub4_c(&ro, &tl, &mut psy_c);
            for sub4 in [
                inner_psy_sub4_sse as fn(&Ro, &ThreadData, &mut RwPsy),
                inner_psy_sub4_sse_p4,
            ] {
                let (_, mut psy) = init(44100, 3);
                sub4(&ro, &tl, &mut psy);
                assert!(max_rel_diff(&psy.cw[..], &psy_c.cw[..], 1.0) < 1e-3);
            }
        }

        #[test]
        fn sub4_sse_runs_one_round_less_and_leaves_nans() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(14);
            for (samplerate, sfb, rounds, rounds_c) in
                [(44100, 3, 50, 50), (48000, 4, 45, 46), (16000, 2, 125, 126)]
            {
                let (ro, mut psy) = init(samplerate, sfb);
                let upper = (CW_LOWER_INDEX + rounds * 4) * 4;
                let upper_c = (CW_LOWER_INDEX + rounds_c * 4) * 4;
                assert_eq!(
                    (ro.cw_upper_index as usize - CW_LOWER_INDEX).div_ceil(4),
                    rounds_c
                );

                // What the loop does not reach keeps its value.
                let tl = thread_data(&mut rng);
                psy.cw.fill(-7.0);
                inner_psy_sub4_sse(&ro, &tl, &mut psy);
                assert!(psy.cw[..CW_LOWER_INDEX * 4].iter().all(|&c| c == -7.0));
                assert!(psy.cw[CW_LOWER_INDEX * 4..upper].iter().all(|&c| c != -7.0));
                assert!(psy.cw[upper..].iter().all(|&c| c == -7.0));
                psy.cw.fill(-7.0);
                inner_psy_sub4_sse_p4(&ro, &tl, &mut psy);
                assert!(
                    psy.cw[CW_LOWER_INDEX * 4..upper_c]
                        .iter()
                        .all(|&c| c != -7.0)
                );
                assert!(psy.cw[upper_c..].iter().all(|&c| c == -7.0));

                // Silence: NaN from the one, 0 from the other, as from C.
                let silence = ThreadData::new(0, 0);
                inner_psy_sub4_sse(&ro, &silence, &mut psy);
                assert!(psy.cw[CW_LOWER_INDEX * 4..upper].iter().all(|c| c.is_nan()));
                inner_psy_sub4_sse_p4(&ro, &silence, &mut psy);
                assert!(
                    psy.cw[CW_LOWER_INDEX * 4..upper_c]
                        .iter()
                        .all(|c| c.to_bits() == 0)
                );
            }
        }

        #[test]
        fn nan_unpredictability_does_not_reach_the_thresholds() {
            if !cpu_has_sse2() {
                return;
            }
            let mut rng = Rng(12);
            let (ro, mut psy) = init(48000, 4);
            let mut tl = thread_data(&mut rng);
            // lines without energy in the first and the last short block
            for i in (0..ENERGY_S_ROW - 4).step_by(5) {
                tl.energy_s[i] = 0.0;
                tl.energy_s[2 * ENERGY_S_ROW + i + 1] = 0.0;
            }
            inner_psy_sub4_sse(&ro, &tl, &mut psy);
            assert!(psy.cw.iter().any(|c| c.is_nan()));
            inner_psy_sub6_sse(&ro, &mut tl, &psy);
            assert!(
                tl.psywork[CBANDS * 4..CBANDS * 8]
                    .iter()
                    .any(|c| c.is_nan())
            );
            let (eb, rest) = tl.psywork.split_at_mut(CBANDS * 4);
            let (cb, rest) = rest.split_at_mut(CBANDS * 4);
            let thr = &mut rest[..CBANDS * 4];
            inner_psy_sub3_sse(&ro, &mut psy, eb, cb, thr);
            let npart_l = ro.npart_l as usize;
            assert!(thr[..npart_l * 4].iter().all(|t| t.is_finite()));
            assert!(psy.pe.iter().all(|p| p.is_finite()));
            assert!(
                psy.nb_12.as_flattened()[..npart_l * 8]
                    .iter()
                    .all(|n| n.is_finite())
            );
        }

        #[test]
        fn setup_follows_the_unit_bits() {
            use std::ptr::fn_addr_eq;
            let installed = |unit: u32| {
                let mut ro = Ro::zeroed();
                setup_convolute_energy(&mut ro, unit);
                setup_inner_psy_ch4(&mut ro, unit);
                ro.fns.psy
            };

            for unit in [0, MU_T_MMX] {
                let f = installed(unit);
                assert!(fn_addr_eq(
                    f.convolute_energy,
                    convolute_energy_c as ConvoluteEnergyFn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub1,
                    inner_psy_sub1_c as fn(&mut ThreadData, &mut RwPsy)
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub2,
                    inner_psy_sub2_c as fn(&mut ThreadData)
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub3,
                    inner_psy_sub3_c as InnerPsySub3Fn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub4,
                    inner_psy_sub4_c as fn(&Ro, &ThreadData, &mut RwPsy)
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub5,
                    inner_psy_sub5_c as fn(&Ro, &mut ThreadData, &mut RwPsy)
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub6,
                    inner_psy_sub6_c as fn(&Ro, &mut ThreadData, &RwPsy)
                ));
            }

            // SSE without SSE2: the _SSE version of each
            let f = installed(MU_T_MMX | MU_T_SSE);
            assert!(fn_addr_eq(
                f.convolute_energy,
                convolute_energy_sse as ConvoluteEnergyFn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub1,
                inner_psy_sub1_sse as fn(&mut ThreadData, &mut RwPsy)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub2,
                inner_psy_sub2_sse as fn(&mut ThreadData)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub3,
                inner_psy_sub3_sse as InnerPsySub3Fn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub4,
                inner_psy_sub4_sse as fn(&Ro, &ThreadData, &mut RwPsy)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub5,
                inner_psy_sub5_sse as fn(&Ro, &mut ThreadData, &mut RwPsy)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub6,
                inner_psy_sub6_sse as fn(&Ro, &mut ThreadData, &RwPsy)
            ));

            // SSE2: other versions of sub3 and sub4
            let f = installed(MU_T_MMX | MU_T_SSE | MU_T_SSE2);
            assert!(fn_addr_eq(
                f.convolute_energy,
                convolute_energy_sse as ConvoluteEnergyFn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub1,
                inner_psy_sub1_sse as fn(&mut ThreadData, &mut RwPsy)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub2,
                inner_psy_sub2_sse as fn(&mut ThreadData)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub3,
                inner_psy_sub3_sse2_p4 as InnerPsySub3Fn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub4,
                inner_psy_sub4_sse_p4 as fn(&Ro, &ThreadData, &mut RwPsy)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub5,
                inner_psy_sub5_sse as fn(&Ro, &mut ThreadData, &mut RwPsy)
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub6,
                inner_psy_sub6_sse as fn(&Ro, &mut ThreadData, &RwPsy)
            ));

            // setup_inner_psy_ch4() tests SSE2 before SSE and alone;
            // setup_convolute_energy() tests SSE only.
            let f = installed(MU_T_SSE2);
            assert!(fn_addr_eq(
                f.convolute_energy,
                convolute_energy_c as ConvoluteEnergyFn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub3,
                inner_psy_sub3_sse2_p4 as InnerPsySub3Fn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub4,
                inner_psy_sub4_sse_p4 as fn(&Ro, &ThreadData, &mut RwPsy)
            ));
        }
    }

    /// The AVX2 and AVX-512 versions against the scalar routines on
    /// generated inputs, and the timings of all versions (`bench_*`,
    /// ignored unless asked for).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    mod avx_routines {
        use std::arch::is_x86_feature_detected;
        use std::hint::black_box;
        use std::time::Instant;

        use super::super::avx::*;
        use super::super::sse::{
            convolute_energy_sse, inner_psy_sub1_sse, inner_psy_sub2_sse, inner_psy_sub3_sse2_p4,
            inner_psy_sub4_sse_p4, inner_psy_sub5_sse, inner_psy_sub6_sse,
        };
        use super::sse_routines::{RATES, Rng, init, max_rel_diff, sub3_inputs, thread_data};
        use super::*;
        use crate::api::{
            MU_T_AVX2, MU_T_AVX512BW, MU_T_AVX512DQ, MU_T_AVX512F, MU_T_AVX512VL, MU_T_MMX,
            MU_T_SSE, MU_T_SSE2,
        };

        type Sub1Fn = fn(&mut ThreadData, &mut RwPsy);
        type Sub2Fn = fn(&mut ThreadData);
        type Sub4Fn = fn(&Ro, &ThreadData, &mut RwPsy);
        type Sub5Fn = fn(&Ro, &mut ThreadData, &mut RwPsy);
        type Sub6Fn = fn(&Ro, &mut ThreadData, &RwPsy);

        fn cpu_has_avx2() -> bool {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }

        fn cpu_has_avx512() -> bool {
            is_x86_feature_detected!("avx512f")
        }

        /// Of the two, the versions this CPU can run, with their names.
        fn wide<F>(avx2: F, avx512: F) -> Vec<(&'static str, F)> {
            let mut versions = Vec::new();
            if cpu_has_avx2() {
                versions.push(("AVX2", avx2));
            }
            if cpu_has_avx512() {
                versions.push(("AVX-512", avx512));
            }
            versions
        }

        #[test]
        fn sub1_gives_the_energies_of_c() {
            let mut rng = Rng(21);
            for (name, sub1) in wide(inner_psy_sub1_avx2 as Sub1Fn, inner_psy_sub1_avx512) {
                for silent in [false, true] {
                    let mut tl_c = ThreadData::new(0, 0);
                    if !silent {
                        for v in tl_c.psywork[..BLKSIZE * 4].iter_mut() {
                            *v = rng.signed(3000.0);
                        }
                    }
                    let mut tl = ThreadData::new(0, 0);
                    tl.psywork.copy_from_slice(&tl_c.psywork[..]);
                    tl.energy.fill(-1.0);
                    let mut psy_c = RwPsy::new();
                    let mut psy = RwPsy::new();
                    inner_psy_sub1_c(&mut tl_c, &mut psy_c);
                    sub1(&mut tl, &mut psy);
                    assert_f32_bits_eq(
                        &format!("{name}: energy"),
                        &tl.energy[..],
                        &tl_c.energy[..],
                    );
                    // The totals are summed in another order.
                    let diff = max_rel_diff(&psy.tot_ener, &psy_c.tot_ener, 1e-30);
                    println!("sub1 {name}: tot_ener differs by {diff:e}");
                    assert!(diff < 1e-5, "{name}: {diff}");
                }
            }
        }

        #[test]
        fn sub2_gives_the_bits_of_c() {
            let mut rng = Rng(22);
            for (name, sub2) in wide(inner_psy_sub2_avx2 as Sub2Fn, inner_psy_sub2_avx512) {
                let mut tl_c = ThreadData::new(0, 0);
                for v in tl_c.psywork[..BLKSIZE_S * 3 * 4].iter_mut() {
                    *v = rng.signed(3000.0);
                }
                let mut tl = ThreadData::new(0, 0);
                tl.psywork.copy_from_slice(&tl_c.psywork[..]);
                tl.energy_s.fill(-1.0);
                inner_psy_sub2_c(&mut tl_c);
                sub2(&mut tl);
                assert_f32_bits_eq(
                    &format!("{name}: energy_s"),
                    &tl.energy_s[..],
                    &tl_c.energy_s[..],
                );
            }
        }

        #[test]
        fn sub5_gives_the_bits_of_c() {
            let mut rng = Rng(25);
            // there is no AVX2 version
            let mut versions = wide(inner_psy_sub5_sse as Sub5Fn, inner_psy_sub5_avx512);
            versions.retain(|(name, _)| *name == "AVX-512");
            for (name, sub5) in versions {
                for (samplerate, sfb) in RATES {
                    let (ro, mut psy_c) = init(samplerate, sfb);
                    let (_, mut psy) = init(samplerate, sfb);
                    let mut tl_c = thread_data(&mut rng);
                    // some silent lines, some below the 1e-6 floor of thr
                    for (i, v) in tl_c.energy_s.iter_mut().enumerate() {
                        match i % 7 {
                            0 => *v = 0.0,
                            1 => *v *= 1e-15,
                            _ => {}
                        }
                    }
                    let mut tl = ThreadData::new(0, 0);
                    tl.energy_s.copy_from_slice(&tl_c.energy_s[..]);
                    // what was in the work area must not matter
                    tl.psywork.fill(f32::NAN);
                    inner_psy_sub5_c(&ro, &mut tl_c, &mut psy_c);
                    sub5(&ro, &mut tl, &mut psy);
                    for chn in 0..4 {
                        assert_f32_bits_eq(
                            &format!("{name}, {samplerate} Hz: en[{chn}].s"),
                            psy.en[chn].s.as_flattened(),
                            psy_c.en[chn].s.as_flattened(),
                        );
                        assert_f32_bits_eq(
                            &format!("{name}, {samplerate} Hz: thm[{chn}].s"),
                            psy.thm[chn].s.as_flattened(),
                            psy_c.thm[chn].s.as_flattened(),
                        );
                        // the long block values are not this routine's
                        assert_f32_bits_eq("en.l", &psy.en[chn].l, &psy_c.en[chn].l);
                        assert_f32_bits_eq("thm.l", &psy.thm[chn].l, &psy_c.thm[chn].l);
                    }
                }
            }
        }

        #[test]
        fn sub6_stays_close_to_c() {
            let mut rng = Rng(26);
            for (name, sub6) in wide(inner_psy_sub6_avx2 as Sub6Fn, inner_psy_sub6_avx512) {
                let mut worst = 0.0f32;
                for (samplerate, sfb) in RATES {
                    let (ro, mut psy) = init(samplerate, sfb);
                    for v in psy.cw.iter_mut() {
                        *v = rng.unit();
                    }
                    let mut tl_c = thread_data(&mut rng);
                    tl_c.psywork.fill(-3.0);
                    let mut tl = ThreadData::new(0, 0);
                    tl.energy.copy_from_slice(&tl_c.energy[..]);
                    tl.psywork.fill(-3.0);
                    inner_psy_sub6_c(&ro, &mut tl_c, &psy);
                    sub6(&ro, &mut tl, &psy);

                    let orig = ro.npart_l_orig as usize;
                    let pre_max = ro.npart_l_pre_max as usize;
                    let (eb, cb) = tl.psywork[..CBANDS * 8].split_at(CBANDS * 4);
                    let (eb_c, cb_c) = tl_c.psywork[..CBANDS * 8].split_at(CBANDS * 4);
                    worst = worst.max(max_rel_diff(&eb[..orig * 4], &eb_c[..orig * 4], 1e-30));
                    worst = worst.max(max_rel_diff(&cb[..orig * 4], &cb_c[..orig * 4], 1e-30));
                    // what C does not write keeps its value
                    assert_f32_bits_eq("eb above", &eb[orig * 4..], &eb_c[orig * 4..]);
                    assert_f32_bits_eq("cb above", &cb[orig * 4..], &cb_c[orig * 4..]);
                    assert_f32_bits_eq(
                        "work area",
                        &tl.psywork[CBANDS * 8..],
                        &tl_c.psywork[CBANDS * 8..],
                    );
                    // short bands are added up in the order of C
                    for b in (0..orig).filter(|&b| ro.numlines_l[b] <= 3) {
                        let at = b * 4..b * 4 + 4;
                        assert_f32_bits_eq(
                            "eb of a short band",
                            &eb[at.clone()],
                            &eb_c[at.clone()],
                        );
                        if b < pre_max {
                            assert_f32_bits_eq("cb of a short band", &cb[at.clone()], &cb_c[at]);
                        }
                    }
                    // above npart_l_pre_max: the product in double, as in C
                    let product: Vec<f32> = eb[pre_max * 4..orig * 4]
                        .iter()
                        .map(|&e| (e as f64 * 0.4) as f32)
                        .collect();
                    assert_f32_bits_eq("cb = eb * 0.4", &cb[pre_max * 4..orig * 4], &product);
                }
                println!("sub6 {name}: eb and cb differ by at most {worst:e}");
                assert!(worst < 1e-5, "{name}: {worst}");
            }
        }

        #[test]
        fn sub3_stays_close_to_c() {
            let mut rng = Rng(23);
            for (name, sub3) in wide(inner_psy_sub3_avx2 as InnerPsySub3Fn, inner_psy_sub3_avx512) {
                let mut worst = [0.0f32; 3];
                for (samplerate, sfb) in RATES {
                    for blocktype_old in [
                        [NORM_TYPE, NORM_TYPE],
                        [NORM_TYPE, SHORT_TYPE],
                        [SHORT_TYPE, NORM_TYPE],
                    ] {
                        // with fewer bands the last vector is not full
                        for fewer in 0..4 {
                            let (mut ro, mut psy_c) = init(samplerate, sfb);
                            ro.npart_l -= fewer;
                            let npart_l = ro.npart_l as usize;
                            let (eb, cb) = sub3_inputs(&mut rng, &mut psy_c);
                            psy_c.blocktype_old = blocktype_old;
                            let (_, mut psy) = init(samplerate, sfb);
                            psy.blocktype_old = blocktype_old;
                            psy.nb_12.0 = psy_c.nb_12.0;
                            psy.pe = [f32::NAN; 4];
                            let mut thr_c = vec![-5.0f32; CBANDS * 4];
                            let mut thr = thr_c.clone();
                            inner_psy_sub3_c(&ro, &mut psy_c, &eb, &cb, &mut thr_c);
                            sub3(&ro, &mut psy, &eb, &cb, &mut thr);

                            let nb_12 = psy.nb_12.as_flattened();
                            let nb_12_c = psy_c.nb_12.as_flattened();
                            worst[0] = worst[0].max(max_rel_diff(
                                &thr[..npart_l * 4],
                                &thr_c[..npart_l * 4],
                                1e-30,
                            ));
                            worst[1] = worst[1].max(max_rel_diff(
                                &nb_12[..npart_l * 8],
                                &nb_12_c[..npart_l * 8],
                                1e-30,
                            ));
                            worst[2] = worst[2].max(max_rel_diff(&psy.pe, &psy_c.pe, 100.0));
                            // the bands from npart_l on keep what they have
                            assert_f32_bits_eq("thr", &thr[npart_l * 4..], &thr_c[npart_l * 4..]);
                            assert_f32_bits_eq(
                                "nb_12",
                                &nb_12[npart_l * 8..],
                                &nb_12_c[npart_l * 8..],
                            );
                        }
                    }
                }
                println!(
                    "sub3 {name}: thr differs by at most {:e}, nb_12 by {:e}, pe (relative to at least 100) by {:e}",
                    worst[0], worst[1], worst[2]
                );
                assert!(worst.iter().all(|&w| w < 1e-5), "{name}: {worst:?}");
            }
        }

        #[test]
        fn sub3_of_silence_is_silence() {
            for (name, sub3) in wide(inner_psy_sub3_avx2 as InnerPsySub3Fn, inner_psy_sub3_avx512) {
                let (ro, mut psy_c) = init(44100, 3);
                let (_, mut psy) = init(44100, 3);
                psy_c.blocktype_old = [NORM_TYPE; 2];
                psy.blocktype_old = [NORM_TYPE; 2];
                let eb = vec![0.0f32; CBANDS * 4];
                let cb = vec![0.0f32; CBANDS * 4];
                let mut thr_c = vec![f32::NAN; CBANDS * 4];
                let mut thr = thr_c.clone();
                inner_psy_sub3_c(&ro, &mut psy_c, &eb, &cb, &mut thr_c);
                sub3(&ro, &mut psy, &eb, &cb, &mut thr);
                let npart_l = ro.npart_l as usize;
                assert_f32_bits_eq(name, &thr[..npart_l * 4], &thr_c[..npart_l * 4]);
                assert_f32_bits_eq(name, psy.nb_12.as_flattened(), psy_c.nb_12.as_flattened());
                assert!(max_rel_diff(&psy.pe, &psy_c.pe, 1.0) < 1e-4, "{name}");
            }
        }

        /// Partition energies and unpredictabilities of one channel, the
        /// latter `ratio` times the former where given, else anything from
        /// tonal to noisy; and thresholds of earlier granules.
        fn convolute_inputs(
            rng: &mut Rng,
            ratio: Option<f32>,
        ) -> ([f32; CBANDS], [f32; CBANDS], [f32; CBANDS * 2]) {
            let mut eb = [0.0f32; CBANDS];
            let mut cb = [0.0f32; CBANDS];
            let mut nb_12 = [0.0f32; CBANDS * 2];
            for b in 0..CBANDS {
                eb[b] = rng.energy();
                cb[b] = eb[b] * ratio.unwrap_or_else(|| rng.unit() * 0.7);
                nb_12[b * 2] = rng.energy() * 0.01;
                nb_12[b * 2 + 1] = rng.energy() * 0.01;
            }
            (eb, cb, nb_12)
        }

        #[test]
        fn convolute_energy_stays_close_to_c() {
            let mut rng = Rng(29);
            let versions = wide(
                convolute_energy_avx2 as ConvoluteEnergyFn,
                convolute_energy_avx512,
            );
            for (name, convolute_energy) in versions {
                let mut worst = 0.0f32;
                for (samplerate, sfb) in RATES {
                    // ratios in the range of the table, below it (the
                    // constant for tonal bands) and above it (noisy bands)
                    for ratio in [None, Some(0.0), Some(0.01), Some(1.0)] {
                        for type_flag in [false, true] {
                            // with fewer bands the last vector is not full
                            for fewer in [0, 1, 2, 3, 5, 7, 8, 9, 15] {
                                let (mut ro, _) = init(samplerate, sfb);
                                ro.npart_l -= fewer;
                                let npart_l = ro.npart_l as usize;
                                let (eb, cb, mut nb_12_c) = convolute_inputs(&mut rng, ratio);
                                let mut nb_12 = nb_12_c;
                                let mut thr_c = [-5.0f32; CBANDS];
                                let mut thr = thr_c;
                                convolute_energy_c(
                                    &ro,
                                    type_flag,
                                    &eb,
                                    &cb,
                                    &mut thr_c,
                                    &mut nb_12_c,
                                );
                                convolute_energy(&ro, type_flag, &eb, &cb, &mut thr, &mut nb_12);
                                worst = worst.max(max_rel_diff(
                                    &thr[..npart_l],
                                    &thr_c[..npart_l],
                                    1e-30,
                                ));
                                worst = worst.max(max_rel_diff(
                                    &nb_12[..npart_l * 2],
                                    &nb_12_c[..npart_l * 2],
                                    1e-30,
                                ));
                                // the bands from npart_l on keep what they have
                                assert_f32_bits_eq("thr", &thr[npart_l..], &thr_c[npart_l..]);
                                assert_f32_bits_eq(
                                    "nb_12",
                                    &nb_12[npart_l * 2..],
                                    &nb_12_c[npart_l * 2..],
                                );
                            }
                        }
                    }
                }
                println!("convolute_energy {name}: thr and nb_12 differ by at most {worst:e}");
                assert!(worst < 1e-5, "{name}: {worst}");
            }
        }

        #[test]
        fn convolute_energy_of_silence_is_silence() {
            let versions = wide(
                convolute_energy_avx2 as ConvoluteEnergyFn,
                convolute_energy_avx512,
            );
            for (name, convolute_energy) in versions {
                let (ro, _) = init(44100, 3);
                let eb = [0.0f32; CBANDS];
                let cb = [0.0f32; CBANDS];
                let mut thr = [f32::NAN; CBANDS];
                let mut nb_12 = [1e20f32; CBANDS * 2];
                convolute_energy(&ro, false, &eb, &cb, &mut thr, &mut nb_12);
                let npart_l = ro.npart_l as usize;
                assert!(thr[..npart_l].iter().all(|t| t.to_bits() == 0), "{name}");
                for b in 0..npart_l {
                    assert_eq!(nb_12[b * 2].to_bits(), 0, "{name}");
                    assert_eq!(nb_12[b * 2 + 1], 1e20, "{name}");
                }
            }
        }

        /// `RW.cw` after `sub4` and after `inner_psy_sub4_C()`, both
        /// starting from -7 everywhere.
        fn cw_of(ro: &Ro, tl: &ThreadData, sub4: Sub4Fn) -> (Vec<f32>, Vec<f32>) {
            let mut psy_c = RwPsy::new();
            let mut psy = RwPsy::new();
            psy_c.cw.fill(-7.0);
            psy.cw.fill(-7.0);
            inner_psy_sub4_c(ro, tl, &mut psy_c);
            sub4(ro, tl, &mut psy);
            (psy.cw.to_vec(), psy_c.cw.to_vec())
        }

        /// The largest difference between the two, in units of the largest
        /// unpredictability or of 1; the lines C does not write must be
        /// untouched.
        fn cw_diff(cw: &[f32], cw_c: &[f32]) -> f32 {
            for (c, c_c) in cw.iter().zip(cw_c) {
                assert_eq!(*c == -7.0, *c_c == -7.0);
            }
            max_rel_diff(cw, cw_c, 1.0)
        }

        #[test]
        fn sub4_stays_close_to_c() {
            let mut rng = Rng(24);
            for (name, sub4) in wide(inner_psy_sub4_avx2 as Sub4Fn, inner_psy_sub4_avx512) {
                let mut worst = 0.0f32;
                for (samplerate, sfb) in RATES {
                    let (ro, _) = init(samplerate, sfb);
                    let tl = thread_data(&mut rng);
                    let (cw, cw_c) = cw_of(&ro, &tl, sub4);
                    worst = worst.max(cw_diff(&cw, &cw_c));
                }
                // every number of rounds from one on, and the largest
                let (mut ro, _) = init(44100, 3);
                let tl = thread_data(&mut rng);
                for upper in (7..=40).chain([HBLKSIZE as i32 - 4]) {
                    ro.cw_upper_index = upper;
                    let (cw, cw_c) = cw_of(&ro, &tl, sub4);
                    worst = worst.max(cw_diff(&cw, &cw_c));
                }
                println!("sub4 {name}: cw differs by at most {worst:e}");
                assert!(worst < 1e-5, "{name}: {worst}");
            }
        }

        #[test]
        fn sub4_handles_lines_without_energy_like_c() {
            let mut rng = Rng(34);
            for (name, sub4) in wide(inner_psy_sub4_avx2 as Sub4Fn, inner_psy_sub4_avx512) {
                let (ro, _) = init(48000, 4);

                // silence: 0, not a NaN
                let silence = ThreadData::new(0, 0);
                let (cw, cw_c) = cw_of(&ro, &silence, sub4);
                assert_f32_bits_eq(name, &cw, &cw_c);
                let upper = ro.cw_upper_index as usize;
                assert!(
                    cw[CW_LOWER_INDEX * 4..upper * 4]
                        .iter()
                        .all(|c| c.to_bits() == 0)
                );

                // a silent channel in one of the three short blocks:
                // R in the first, M in the last, S in the middle one
                let mut tl = thread_data(&mut rng);
                for (block, chn) in [(0, 1), (2, 2), (1, 3)] {
                    for line in 0..BLKSIZE_S {
                        tl.psywork[(block * BLKSIZE_S + line) * 4 + chn] = 0.0;
                    }
                }
                inner_psy_sub2_c(&mut tl);
                let (cw, cw_c) = cw_of(&ro, &tl, sub4);
                let diff = cw_diff(&cw, &cw_c);
                println!("sub4 {name}: cw with silent blocks differs by at most {diff:e}");
                assert!(diff < 1e-5, "{name}: {diff}");
            }
        }

        #[test]
        fn sub4_of_a_predictable_signal_is_near_zero() {
            let mut rng = Rng(44);
            for (name, sub4) in wide(inner_psy_sub4_avx2 as Sub4Fn, inner_psy_sub4_avx512) {
                let (ro, _) = init(44100, 3);
                // The same spectrum in the three short blocks: the middle
                // one is what the outer two predict, and the result is what
                // rounding leaves of a difference of equal numbers.
                let mut tl = ThreadData::new(0, 0);
                for i in 0..BLKSIZE_S * 4 {
                    let v = rng.signed(3000.0);
                    for block in 0..3 {
                        tl.psywork[block * BLKSIZE_S * 4 + i] = v;
                    }
                }
                inner_psy_sub2_c(&mut tl);
                let (cw, cw_c) = cw_of(&ro, &tl, sub4);
                let diff = cw_diff(&cw, &cw_c);
                let largest = cw_c.iter().fold(0.0f32, |m, &c| m.max(c));
                println!(
                    "sub4 {name}: cw of a predictable signal differs by at most {diff:e} (C: up to {largest:e})"
                );
                // both are noise of this size around 0
                assert!(diff < 2e-3, "{name}: {diff}");
            }
        }

        /// The values `inner_psy_chn4()` leaves in `RW`, which the rest of
        /// the model reads.
        fn model_state(psy: &RwPsy) -> Vec<f32> {
            let mut v = Vec::new();
            for chn in 0..4 {
                v.extend_from_slice(&psy.en[chn].l);
                v.extend_from_slice(psy.en[chn].s.as_flattened());
                v.extend_from_slice(&psy.thm[chn].l);
                v.extend_from_slice(psy.thm[chn].s.as_flattened());
            }
            v.extend_from_slice(&psy.tot_ener);
            v
        }

        #[test]
        fn the_model_for_joint_stereo_stays_close_to_scalar() {
            let base = MU_T_MMX | MU_T_SSE | MU_T_SSE2;
            for (name, unit) in wide(base | MU_T_AVX2, base | MU_T_AVX2 | MU_T_AVX512F) {
                let mut rng = Rng(40);
                let (mut ro_c, mut psy_c) = init(44100, 3);
                let (mut ro, mut psy) = init(44100, 3);
                setup_inner_psy_ch4(&mut ro_c, 0);
                setup_inner_psy_ch4(&mut ro, unit);
                let mut tl_c = ThreadData::new(0, 0);
                let mut tl = ThreadData::new(0, 0);
                let mut worst = [0.0f32; 3];
                for granule in 0..8 {
                    // loud and quiet granules, so that the pre-echo control
                    // and the block switching have something to do
                    let amp = if granule % 3 == 2 { 30.0 } else { 3000.0 };
                    for v in tl_c.wsamp_l.iter_mut() {
                        *v = rng.signed(amp);
                    }
                    for v in tl_c.wsamp_s.iter_mut() {
                        *v = rng.signed(amp);
                    }
                    tl.wsamp_l.copy_from_slice(&tl_c.wsamp_l[..]);
                    tl.wsamp_s.copy_from_slice(&tl_c.wsamp_s[..]);
                    let mut uselongblock_c = [false; 2];
                    let mut uselongblock = [false; 2];
                    inner_psy_chn4(
                        &ro_c,
                        &mut tl_c,
                        &mut psy_c,
                        granule % 2,
                        &mut uselongblock_c,
                    );
                    inner_psy_chn4(&ro, &mut tl, &mut psy, granule % 2, &mut uselongblock);
                    assert_eq!(uselongblock, uselongblock_c, "{name}, granule {granule}");
                    worst[0] = worst[0].max(max_rel_diff(
                        &model_state(&psy),
                        &model_state(&psy_c),
                        1e-30,
                    ));
                    worst[1] = worst[1].max(max_rel_diff(&psy.pe, &psy_c.pe, 100.0));
                    worst[2] = worst[2].max(max_rel_diff(&psy.cw[..], &psy_c.cw[..], 1.0));
                }
                println!(
                    "inner_psy_chn4 {name}: en, thm and tot_ener differ by at most {:e}, pe (relative to at least 100) by {:e}, cw by {:e}",
                    worst[0], worst[1], worst[2]
                );
                assert!(worst.iter().all(|&w| w < 1e-5), "{name}: {worst:?}");
            }
        }

        #[test]
        fn setup_picks_the_widest_version() {
            use std::ptr::fn_addr_eq;
            let installed = |unit: u32| {
                let mut ro = Ro::zeroed();
                setup_convolute_energy(&mut ro, unit);
                setup_inner_psy_ch4(&mut ro, unit);
                ro.fns.psy
            };
            let base = MU_T_MMX | MU_T_SSE | MU_T_SSE2;

            // AVX2, also with AVX-512 subsets that are not the one needed
            for unit in [
                base | MU_T_AVX2,
                base | MU_T_AVX2 | MU_T_AVX512VL | MU_T_AVX512BW | MU_T_AVX512DQ,
            ] {
                let f = installed(unit);
                assert!(fn_addr_eq(
                    f.convolute_energy,
                    convolute_energy_avx2 as ConvoluteEnergyFn
                ));
                assert!(fn_addr_eq(f.inner_psy_sub1, inner_psy_sub1_avx2 as Sub1Fn));
                assert!(fn_addr_eq(f.inner_psy_sub2, inner_psy_sub2_avx2 as Sub2Fn));
                assert!(fn_addr_eq(
                    f.inner_psy_sub3,
                    inner_psy_sub3_avx2 as InnerPsySub3Fn
                ));
                assert!(fn_addr_eq(f.inner_psy_sub4, inner_psy_sub4_avx2 as Sub4Fn));
                // no AVX2 version: upstream's choice
                assert!(fn_addr_eq(f.inner_psy_sub5, inner_psy_sub5_sse as Sub5Fn));
                assert!(fn_addr_eq(f.inner_psy_sub6, inner_psy_sub6_avx2 as Sub6Fn));
            }

            for unit in [
                base | MU_T_AVX2 | MU_T_AVX512F,
                base | MU_T_AVX2 | MU_T_AVX512F | MU_T_AVX512VL | MU_T_AVX512BW | MU_T_AVX512DQ,
            ] {
                let f = installed(unit);
                assert!(fn_addr_eq(
                    f.convolute_energy,
                    convolute_energy_avx512 as ConvoluteEnergyFn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub1,
                    inner_psy_sub1_avx512 as Sub1Fn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub2,
                    inner_psy_sub2_avx512 as Sub2Fn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub3,
                    inner_psy_sub3_avx512 as InnerPsySub3Fn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub4,
                    inner_psy_sub4_avx512 as Sub4Fn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub5,
                    inner_psy_sub5_avx512 as Sub5Fn
                ));
                assert!(fn_addr_eq(
                    f.inner_psy_sub6,
                    inner_psy_sub6_avx512 as Sub6Fn
                ));
            }

            // without the bits: upstream's choice
            let f = installed(base);
            assert!(fn_addr_eq(
                f.convolute_energy,
                convolute_energy_sse as ConvoluteEnergyFn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub3,
                inner_psy_sub3_sse2_p4 as InnerPsySub3Fn
            ));
            assert!(fn_addr_eq(
                f.inner_psy_sub4,
                inner_psy_sub4_sse_p4 as Sub4Fn
            ));
        }

        /// Nanoseconds per call of `f`: the smallest of several timings.
        fn ns_per_call(calls: u32, mut f: impl FnMut()) -> f64 {
            let mut best = f64::INFINITY;
            for _ in 0..9 {
                let start = Instant::now();
                for _ in 0..calls {
                    f();
                }
                best = best.min(start.elapsed().as_secs_f64() * 1e9 / calls as f64);
            }
            best
        }

        /// The four versions of a routine that dispatch can pick with SSE2
        /// or more, and the scalar one; those the CPU cannot run are left
        /// out.
        fn all_versions<F>(scalar: F, sse: F, avx2: F, avx512: F) -> Vec<(&'static str, F)> {
            let mut versions = vec![("scalar", scalar), ("SSE/SSE2", sse)];
            versions.extend(wide(avx2, avx512));
            versions
        }

        /// Prints one line with the time of each version.
        fn report(routine: &str, timings: &[(&str, f64)]) {
            let line: Vec<String> = timings
                .iter()
                .map(|(name, ns)| format!("{name} {ns:.1} ns"))
                .collect();
            println!("{routine}: {}", line.join(", "));
        }

        #[test]
        #[ignore = "timing"]
        fn bench_convolute_energy() {
            let mut rng = Rng(59);
            let (ro, _) = init(44100, 3);
            let (eb, cb, nb_12_in) = convolute_inputs(&mut rng, None);
            let mut timings = Vec::new();
            for (name, f) in all_versions(
                convolute_energy_c as ConvoluteEnergyFn,
                convolute_energy_sse,
                convolute_energy_avx2,
                convolute_energy_avx512,
            ) {
                let f = black_box(f);
                let mut thr = [0.0f32; CBANDS];
                let mut nb_12 = nb_12_in;
                timings.push((
                    name,
                    ns_per_call(20_000, || f(&ro, false, &eb, &cb, &mut thr, &mut nb_12)),
                ));
            }
            report("convolute_energy", &timings);
        }

        #[test]
        #[ignore = "timing"]
        fn bench_inner_psy_sub1() {
            let mut rng = Rng(51);
            let mut tl = ThreadData::new(0, 0);
            for v in tl.psywork[..BLKSIZE * 4].iter_mut() {
                *v = rng.signed(3000.0);
            }
            let mut psy = RwPsy::new();
            let mut timings = Vec::new();
            for (name, f) in all_versions(
                inner_psy_sub1_c as Sub1Fn,
                inner_psy_sub1_sse,
                inner_psy_sub1_avx2,
                inner_psy_sub1_avx512,
            ) {
                let f = black_box(f);
                timings.push((name, ns_per_call(20_000, || f(&mut tl, &mut psy))));
            }
            report("inner_psy_sub1", &timings);
        }

        #[test]
        #[ignore = "timing"]
        fn bench_inner_psy_sub2() {
            let mut rng = Rng(52);
            let mut tl = ThreadData::new(0, 0);
            for v in tl.psywork[..BLKSIZE_S * 3 * 4].iter_mut() {
                *v = rng.signed(3000.0);
            }
            let mut timings = Vec::new();
            for (name, f) in all_versions(
                inner_psy_sub2_c as Sub2Fn,
                inner_psy_sub2_sse,
                inner_psy_sub2_avx2,
                inner_psy_sub2_avx512,
            ) {
                let f = black_box(f);
                timings.push((name, ns_per_call(20_000, || f(&mut tl))));
            }
            report("inner_psy_sub2", &timings);
        }

        #[test]
        #[ignore = "timing"]
        fn bench_inner_psy_sub3() {
            let mut rng = Rng(53);
            let (ro, mut psy_in) = init(44100, 3);
            let (eb, cb) = sub3_inputs(&mut rng, &mut psy_in);
            let mut timings = Vec::new();
            for (name, f) in all_versions(
                inner_psy_sub3_c as InnerPsySub3Fn,
                inner_psy_sub3_sse2_p4,
                inner_psy_sub3_avx2,
                inner_psy_sub3_avx512,
            ) {
                let f = black_box(f);
                let (_, mut psy) = init(44100, 3);
                psy.blocktype_old = [NORM_TYPE; 2];
                psy.nb_12.0 = psy_in.nb_12.0;
                let mut thr = vec![0.0f32; CBANDS * 4];
                timings.push((
                    name,
                    ns_per_call(20_000, || f(&ro, &mut psy, &eb, &cb, &mut thr)),
                ));
            }
            report("inner_psy_sub3", &timings);
        }

        #[test]
        #[ignore = "timing"]
        fn bench_inner_psy_sub4() {
            let mut rng = Rng(54);
            let (ro, mut psy) = init(44100, 3);
            let tl = thread_data(&mut rng);
            let mut timings = Vec::new();
            for (name, f) in all_versions(
                inner_psy_sub4_c as Sub4Fn,
                inner_psy_sub4_sse_p4,
                inner_psy_sub4_avx2,
                inner_psy_sub4_avx512,
            ) {
                let f = black_box(f);
                timings.push((name, ns_per_call(20_000, || f(&ro, &tl, &mut psy))));
            }
            report("inner_psy_sub4", &timings);
        }

        #[test]
        #[ignore = "timing"]
        fn bench_inner_psy_sub5() {
            let mut rng = Rng(55);
            let (ro, mut psy) = init(44100, 3);
            let mut tl = thread_data(&mut rng);
            let mut timings = Vec::new();
            // There is no AVX2 version: dispatch stays with the SSE one.
            let mut versions = all_versions(
                inner_psy_sub5_c as Sub5Fn,
                inner_psy_sub5_sse,
                inner_psy_sub5_sse,
                inner_psy_sub5_avx512,
            );
            versions.retain(|(name, _)| *name != "AVX2");
            for (name, f) in versions {
                let f = black_box(f);
                timings.push((name, ns_per_call(20_000, || f(&ro, &mut tl, &mut psy))));
            }
            report("inner_psy_sub5", &timings);
        }

        #[test]
        #[ignore = "timing"]
        fn bench_inner_psy_sub6() {
            let mut rng = Rng(56);
            let (ro, mut psy) = init(44100, 3);
            for v in psy.cw.iter_mut() {
                *v = rng.unit();
            }
            let mut tl = thread_data(&mut rng);
            let mut timings = Vec::new();
            for (name, f) in all_versions(
                inner_psy_sub6_c as Sub6Fn,
                inner_psy_sub6_sse,
                inner_psy_sub6_avx2,
                inner_psy_sub6_avx512,
            ) {
                let f = black_box(f);
                timings.push((name, ns_per_call(20_000, || f(&ro, &mut tl, &psy))));
            }
            report("inner_psy_sub6", &timings);
        }
    }
}
