/*
 * MP3 quantization
 *
 * Copyright (c) 1999 Mark Taylor
 * Copyright (c) 2001,2002,2003 gogo-developer
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.     See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! Ported from `engine/quantize.c`.
//!
//! The three iteration loops and [`iteration_finish`] run in upstream's
//! quantization region: of `RW` they touch `OldValue`, `CurrentStep`,
//! `ResvSize` and `ResvMax`, all in [`RwQuant`].
//!
//! Upstream's `calc_max_bits()` is never called and is not ported.

use crate::quantize_pvt::{
    CalcNoiseResult, LARGE_BITS, calc_noise_short, ipow20, on_pe, reduce_side,
};
use crate::reservoir::{resv_adjust, resv_frame_begin};
use crate::state::{
    GrInfo, IXMAX_VAL, IiiPsyXmin, IiiScalefac, MPG_MD_MS_LR, NORM_TYPE, Ro, RwQuant, SBMAX_L,
    SBMAX_S, SBPSY_L, SBPSY_S, SHORT_TYPE, ThreadData, VBR_RH,
};
use crate::tables::NR_OF_SFB_BLOCK;
use crate::takehiro::{
    best_huffman_divide, best_scalefac_store, count_bits_long, scale_bitcount, scale_bitcount_lsf,
};
use crate::util::{MAX_BITS, getframebits};

/// `dbQ` in quantize.c: the change of the masking in dB for each VBR quality
/// (`RO.VBR_dbQ = dbQ[BE.VBR_q]`).
pub const DB_Q: [f32; 10] = [
    -2.0f64 as f32,
    -1.0f64 as f32,
    -0.66f64 as f32,
    -0.33f64 as f32,
    0.0f64 as f32,
    0.33f64 as f32,
    0.66f64 as f32,
    1.0f64 as f32,
    1.33f64 as f32,
    1.66f64 as f32,
];

/// A granule whose `xrpow_sum` is at most this holds no energy and is
/// quantized to zero without a search.
const NO_ENERGY: f32 = 1e-20f64 as f32;

/// Offset of `s[0][0]` in upstream's `III_psy_xmin`: `l[SBMAX_l]` and two
/// words of padding.
const DISTORT_S: usize = SBMAX_L + 2;

/// Initializes `cod_info` and `scalefac`; only the block type is kept.
///
/// Ported from `init_outer_loop()` in quantize.c.
fn init_outer_loop(cod_info: &mut GrInfo, scalefac: &mut IiiScalefac) {
    let blocktype = cod_info.block_type;

    *scalefac = IiiScalefac::ZERO;
    *cod_info = GrInfo::ZERO;
    if blocktype != SHORT_TYPE {
        cod_info.sfb_lmax = SBPSY_L as i32;
        cod_info.sfb_smin = SBPSY_S as i32;
    }
    if blocktype != NORM_TYPE {
        cod_info.window_switching_flag = 1;
    }
    cod_info.block_type = blocktype;
    cod_info.global_gain = 210;
    cod_info.sfb_partition_table = Some(&NR_OF_SFB_BLOCK[0][0]);
}

/// Quantizes `xrpow` with the step of `cod_info.global_gain` and counts the
/// bits, unless a value would pass `IXMAX_VAL`; then the count is
/// `LARGE_BITS` and `l3enc` stays as it is.
///
/// Upstream has this block three times, in `bin_search_StepSize()` and
/// `inner_loop()`.
fn quantize_and_count(
    ro: &Ro,
    cod_info: &mut GrInfo,
    xrpow: &[f32; 576],
    xrpow_max: f32,
    l3enc: &mut [i32; 576],
) -> i32 {
    let istep = ipow20(ro, cod_info.global_gain);
    let w = IXMAX_VAL as f32 / istep;
    if xrpow_max > w {
        LARGE_BITS
    } else {
        (ro.fns.huff.quantize_xrpow_iso)(ro, xrpow, l3enc, istep);
        count_bits_long(ro, l3enc, cod_info)
    }
}

/// `binsearchDirection_t`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BinsearchDirection {
    None,
    Up,
    Down,
}

/// Binary step size search, used by `outer_loop` to get a quantizer step
/// size to start with.
///
/// Ported from `bin_search_StepSize()` in quantize.c.
#[allow(clippy::too_many_arguments)]
fn bin_search_step_size(
    ro: &Ro,
    rw: &mut RwQuant,
    cod_info: &mut GrInfo,
    desired_rate: i32,
    start: i32,
    xrpow: &[f32; 576],
    xrpow_max: f32,
    l3enc: &mut [i32; 576],
) -> i32 {
    let mut n_bits;
    let mut flag_gone_over = false;
    let mut step_size = start;

    let mut direction = BinsearchDirection::None;
    debug_assert!(rw.current_step != 0);
    let mut current_step = rw.current_step;

    loop {
        cod_info.global_gain = step_size;
        n_bits = quantize_and_count(ro, cod_info, xrpow, xrpow_max, l3enc);

        if current_step == 1 {
            break; // nothing to adjust anymore
        }
        if flag_gone_over {
            current_step /= 2;
        }
        if n_bits > desired_rate {
            // increase Quantize_StepSize
            if direction == BinsearchDirection::Down && !flag_gone_over {
                flag_gone_over = true;
                current_step /= 2; // late adjust
            }
            direction = BinsearchDirection::Up;
            step_size += current_step;
            if step_size > 255 {
                break;
            }
        } else if n_bits < desired_rate {
            // decrease Quantize_StepSize
            if direction == BinsearchDirection::Up && !flag_gone_over {
                flag_gone_over = true;
                current_step /= 2; // late adjust
            }
            direction = BinsearchDirection::Down;
            step_size -= current_step;
            if step_size < 0 {
                break;
            }
        } else {
            break; // n_bits == desired_rate; most unlikely to happen.
        }
    }

    current_step = start - step_size;

    rw.current_step = if current_step / 4 != 0 { 4 } else { 2 };

    n_bits
}

/// Selects the best global gain for a particular set of scalefacs: increases
/// the quantizer step size until the needed bits are below `max_bits`.
///
/// Ported from `inner_loop()` in quantize.c.
fn inner_loop(
    ro: &Ro,
    cod_info: &mut GrInfo,
    max_bits: i32,
    xrpow: &[f32; 576],
    xrpow_max: f32,
    l3enc: &mut [i32; 576],
) -> i32 {
    debug_assert!(max_bits >= 0);

    // scalefactors may have changed, so count bits
    let mut bits = quantize_and_count(ro, cod_info, xrpow, xrpow_max, l3enc);

    // increase quantizer stepsize until needed bits are below maximum
    while bits > max_bits {
        cod_info.global_gain += 1;
        bits = quantize_and_count(ro, cod_info, xrpow, xrpow_max, l3enc);
    }
    bits
}

/// Returns zero if there is a scalefac which has not been amplified.
/// Otherwise it returns one.
///
/// Ported from `loop_break()` in quantize.c.
fn loop_break(cod_info: &GrInfo, scalefac: &IiiScalefac) -> i32 {
    for sfb in 0..cod_info.sfb_lmax {
        if scalefac.l[sfb as usize] == 0 {
            return 0;
        }
    }
    for i in 0..3 {
        if cod_info.subblock_gain[i] != 0 {
            continue;
        }
        for sfb in cod_info.sfb_smin..SBPSY_S as i32 {
            if scalefac.s[sfb as usize][i] == 0 {
                return 0;
            }
        }
    }
    1
}

// The signature on amp_scalefac_bands() in quantize.c:
//      2001/11/01      2470clk@PIII
//      by shigeo       2200clk@PIII

/// Amplify the scalefactor bands that violate the masking threshold.
/// See ISO 11172-3 Section C.1.5.4.3.5
///
/// distort[] = noise/masking
/// distort[] > 1   ==> noise is not masked
/// distort[] < 1   ==> noise is masked
/// max_dist = maximum value of distort[]
///
/// Three algorithms (`ro.noise_shaping_amp`):
/// 0: Amplify all bands with distort[]>1.
/// 1: Amplify all bands with distort[] >= max_dist^(.5) (50% in the db
///    scale).
/// 2: Amplify first band with distort[] >= max_dist.
///
/// For algorithms 0 and 1, if max_dist < 1, then amplify all bands with
/// distort[] >= .95*max_dist. This is to make sure we always amplify at
/// least one band.
///
/// Ported from `amp_scalefac_bands()` in quantize.c.
fn amp_scalefac_bands(
    ro: &Ro,
    cod_info: &GrInfo,
    scalefac: &mut IiiScalefac,
    distort: &IiiPsyXmin,
    xrpow: &mut [f32; 576],
    pxrpow_max: &mut f32,
) {
    let mut xrpow_max = *pxrpow_max;

    // The digits are upstream's.
    #[allow(clippy::excessive_precision)]
    let ifqstep34: f32 = if cod_info.scalefac_scale == 0 {
        1.29683955465100964055f64 as f32 // 2**(.75*.5)
    } else {
        1.68179283050742922612f64 as f32 // 2**(.75*1)
    };

    // compute maximum value of distort[]
    //
    // Upstream compares the floats as integers (they are not negative) and
    // without a branch; the same integer steps are kept, so that a NaN or a
    // negative value ends up where it does there.
    let mut imax: i32 = 0;
    let mut take_max = |d: f32| {
        debug_assert!(d >= 0.0);
        let val = d.to_bits() as i32;
        imax = imax.wrapping_sub(val);
        let mask = !(imax >> 31); // mask = (imax < val) ? 0 : -1
        imax = (imax & mask).wrapping_add(val); // imax = (imax < val) ? val : imax
    };
    if cod_info.block_type != SHORT_TYPE {
        for &d in &distort.l[..SBPSY_L] {
            take_max(d);
        }
    } else {
        for window in &distort.s[..SBPSY_S] {
            for &d in window {
                take_max(d);
            }
        }
    }
    let mut trigger: f32 = f32::from_bits(imax as u32);

    if ro.noise_shaping_amp == 0 {
        // ISO algorithm. amplify all bands with distort>1
        trigger = if trigger as f64 > 1.0 {
            1.0
        } else {
            (trigger as f64 * 0.95) as f32
        };
    } else if ro.noise_shaping_amp == 1 {
        // amplify bands within 50% of max (on db scale)
        trigger = if trigger as f64 > 1.0 {
            (trigger as f64).sqrt() as f32
        } else {
            (trigger as f64 * 0.95) as f32
        };
    }

    if cod_info.block_type != SHORT_TYPE {
        for sfb in 0..SBPSY_L {
            if distort.l[sfb] >= trigger {
                scalefac.l[sfb] += 1;
                let start = ro.scalefac_band.l[sfb];
                let mut end = ro.scalefac_band.l[sfb + 1];
                if end > ro.ixend {
                    end = ro.ixend;
                }
                for l in start..end {
                    let x = &mut xrpow[l as usize];
                    *x *= ifqstep34;
                    if *x > xrpow_max {
                        xrpow_max = *x;
                    }
                }
                if ro.noise_shaping_amp == 2 {
                    break;
                }
            }
        }
    } else {
        let mut j: i32 = 0;
        'bands: for sfb in 0..SBPSY_S {
            let start = ro.scalefac_band.s[sfb];
            let end = ro.scalefac_band.s[sfb + 1];
            for i in 0..3 {
                let mut j2 = j;
                if distort.s[sfb][i] >= trigger {
                    scalefac.s[sfb][i] += 1;
                    let mut l = start;
                    while l < end && j2 < ro.ixend {
                        let x = &mut xrpow[j2 as usize];
                        *x *= ifqstep34;
                        if *x > xrpow_max {
                            xrpow_max = *x;
                        }
                        j2 += 1;
                        l += 1;
                    }
                    if ro.noise_shaping_amp == 2 {
                        break 'bands;
                    }
                }
                j += end - start;
            }
        }
    }
    *pxrpow_max = xrpow_max;
}

/// Amplifies scalefactor bands; returns 0 if all bands are amplified or a
/// scalefactor became too large to be stored, and 1 if the new scalefactors
/// can be tried.
///
/// Takehiro Tominaga /date??
/// Robert Hegemann 2000-09-06: made a function of it
///
/// Ported from `balance_noise()` in quantize.c.
fn balance_noise(
    ro: &Ro,
    cod_info: &mut GrInfo,
    scalefac: &mut IiiScalefac,
    distort: &IiiPsyXmin,
    xrpow: &mut [f32; 576],
    pxrpow_max: &mut f32,
) -> bool {
    amp_scalefac_bands(ro, cod_info, scalefac, distort, xrpow, pxrpow_max);

    // check to make sure we have not amplified too much
    // loop_break returns 0 if there is an unamplified scalefac
    // scale_bitcount returns 0 if no scalefactors are too large
    let status = loop_break(cod_info, scalefac);

    if status != 0 {
        return false; // all bands amplified
    }

    // not all scalefactors have been amplified. so these
    // scalefacs are possibly valid. encode them:
    let status = if ro.is_mpeg1() {
        scale_bitcount(ro, scalefac, cod_info)
    } else {
        scale_bitcount_lsf(ro, scalefac, cod_info)
    };

    status == 0
}

/// The outer iteration loop controls the masking conditions of all
/// scalefactorbands. It computes the best scalefac and global gain. This
/// module calls the inner iteration loop.
///
/// mt 5/99 completely rewritten to allow for bit reservoir control,
/// mid/side channels with L/R or mid/side masking thresholds,
/// and chooses best quantization instead of last quantization when
/// no distortion free quantization can be found.
///
/// added VBR support mt 5/99
///
/// some code shuffle rh 9/00
///
/// Returns the number of distorted bands of the quantization it leaves in
/// `cod_info`, `scalefac` and `l3enc`.
///
/// Ported from `outer_loop()` in quantize.c. Upstream takes `tl` for its
/// `psywork`, which is free at this time and which it uses as `distort`, an
/// `III_psy_xmin`; here `distort` is a local, and each result is copied to
/// where upstream has it in `psywork`. `sfb21_extra` is upstream's
/// `RW.sfb21_extra`, which `VBR_encode_granule()` switches off for a while.
#[allow(clippy::too_many_arguments)]
fn outer_loop(
    ro: &Ro,
    rw: &mut RwQuant,
    psywork: &mut [f32],
    cod_info: &mut GrInfo,
    // magnitudes of spectral values
    xr: &[f32; 576],
    // allowed distortion of the scalefactor
    l3_xmin: &IiiPsyXmin,
    // scalefactors
    scalefac: &mut IiiScalefac,
    // coloured magnitudes of spectral values
    xrpow: &mut [f32; 576],
    pxrpow_max: &mut f32,
    // vector of quantized values ix(0..575)
    l3enc: &mut [i32; 576],
    ch: usize,
    // maximum allowed bits
    targ_bits: i32,
    sfb21_extra: i32,
) -> i32 {
    // Upstream leaves these uninitialized until it saves a quantization,
    // and restores them only after that.
    let mut save_scalefac = IiiScalefac::ZERO;
    let mut save_cod_info = GrInfo::ZERO;
    let mut save_xrpow = [0.0f32; 576];
    let mut save_l3enc = [0i32; 576];
    let mut save_xrpow_max: f32 = 0.0;
    let mut distort = IiiPsyXmin::ZERO;
    let mut iteration = 0;
    let mut copy = false;
    let mut age = 0;
    let ixend = ro.ixend as usize;

    let mut noise_info = CalcNoiseResult {
        over_count: 100,
        tot_noise: 0,
        over_noise: 0,
    };
    // Upstream sets only over_count here; the other two members are first
    // read after the first iteration has copied noise_info over them.
    let mut best_noise_info = noise_info;

    let start = rw.old_value[ch];
    let bits_found = bin_search_step_size(
        ro,
        rw,
        cod_info,
        targ_bits,
        start,
        xrpow,
        *pxrpow_max,
        l3enc,
    );
    rw.old_value[ch] = cod_info.global_gain;

    let short = cod_info.block_type == SHORT_TYPE;
    let max_index = match (short, sfb21_extra != 0) {
        (true, true) => SBMAX_S,
        (true, false) => SBPSY_S,
        (false, true) => SBMAX_L,  // 22
        (false, false) => SBPSY_L, // 21
    };

    // BEGIN MAIN LOOP
    cod_info.global_gain += 1;
    loop {
        iteration += 1;

        // inner_loop starts with the initial quantization step computed above
        // and slowly increases until the bits < huff_bits.
        // Thus it is important not to start with too large of an inital
        // quantization step. Too small is ok, but inner_loop will take longer
        let huff_bits = targ_bits - cod_info.part2_length;
        if huff_bits < 0 {
            // scale factors too large, not enough bits.
            // use previous quantizaton
            break;
        }
        // if this is the first iteration,
        // see if we can reuse the quantization computed in
        // bin_search_StepSize above
        if iteration == 1 && bits_found <= huff_bits {
            cod_info.global_gain -= 1;
            cod_info.part2_3_length = bits_found;
        } else {
            // global_gain may increase by 1 here
            // l3enc <-- xrpow
            cod_info.part2_3_length =
                inner_loop(ro, cod_info, huff_bits, xrpow, *pxrpow_max, l3enc);
        }

        // compute the distortion in this quantization
        let over;
        if ro.noise_shaping != 0 {
            // coefficients and thresholds both l/r (or both mid/side)
            // distort <-- quantization noise (|xr-l3enc|/l3_xmin)
            if short {
                noise_info = calc_noise_short(
                    ro,
                    max_index as i32,
                    xr,
                    l3enc,
                    cod_info,
                    l3_xmin,
                    scalefac,
                    &mut distort,
                );
                for (sfb, window) in distort.s[..max_index].iter().enumerate() {
                    psywork[DISTORT_S + sfb * 3..][..3].copy_from_slice(window);
                }
            } else {
                noise_info = (ro.fns.noise.calc_noise_long)(
                    ro,
                    max_index as i32,
                    xr,
                    l3enc,
                    cod_info,
                    l3_xmin,
                    scalefac,
                    &mut distort,
                );
                psywork[..max_index].copy_from_slice(&distort.l[..max_index]);
            }
            over = noise_info.over_count;
        } else {
            // fast mode, no noise shaping, we are ready
            best_noise_info = noise_info;
            copy = false;
            break;
        }

        // if distort is smaller, choose it
        // check if this quantization is better
        // than our saved quantization
        let better = iteration == 1 // the first iteration is always better
            || noise_info.over_count < best_noise_info.over_count
            || (noise_info.over_count == best_noise_info.over_count
                && noise_info.over_noise < best_noise_info.over_noise)
            || (noise_info.over_count == best_noise_info.over_count
                && noise_info.over_noise == best_noise_info.over_noise
                && noise_info.tot_noise < best_noise_info.tot_noise);

        // save data so we can restore this quantization later
        if better {
            copy = false;
            best_noise_info = noise_info;
            age = 0;
        } else {
            age += 1;
        }

        // stopping criterion

        // if no bands with distortion and -X0, we are done
        if ro.noise_shaping_stop == 0 && (over == 0 || best_noise_info.over_count == 0) {
            break;
        }
        // Otherwise, allow up to 3 unsuccesful tries in serial, then stop
        // if our best quantization so far had no distorted bands. This
        // gives us more possibilities for different quant_compare modes.
        // Much more than 3 makes not a big difference, it is only slower.
        if age > 3 && best_noise_info.over_count == 0 {
            break;
        }

        // Check if the last scalefactor band is distorted.
        // in VBR mode we can't get rid of the distortion, so quit now
        // and VBR mode will try again with more bits.
        // (makes a 10% speed increase, the files I tested were
        // binary identical, 2000/05/20 Robert.Hegemann@gmx.de)
        // distort[] > 1 means noise > allowed noise
        if sfb21_extra != 0 {
            if short {
                if distort.s[SBMAX_S - 1][0] > 1.0
                    || distort.s[SBMAX_S - 1][1] > 1.0
                    || distort.s[SBMAX_S - 1][2] > 1.0
                {
                    break;
                }
            } else if distort.l[SBMAX_L - 1] > 1.0 {
                break;
            }
        }

        // save data so we can restore this quantization later
        if better {
            copy = true;
            save_scalefac = *scalefac;
            save_cod_info = *cod_info;
            save_l3enc[..ixend].copy_from_slice(&l3enc[..ixend]);
            if ro.vbr == VBR_RH {
                // store for later reuse
                save_xrpow[..ixend].copy_from_slice(&xrpow[..ixend]);
                save_xrpow_max = *pxrpow_max;
            }
        }

        // find the maximum of distort and increase the scalefacs near it by
        // 1, to prepare for the next quantization
        let notdone = balance_noise(ro, cod_info, scalefac, &distort, xrpow, pxrpow_max);
        if !notdone {
            break;
        }
    } // main iteration loop, breaks adjusted

    // finish up
    if copy {
        *cod_info = save_cod_info;
        *scalefac = save_scalefac;
        l3enc[..ixend].copy_from_slice(&save_l3enc[..ixend]);
        if ro.vbr == VBR_RH {
            // restore for reuse on next try
            xrpow[..ixend].copy_from_slice(&save_xrpow[..ixend]);
            *pxrpow_max = save_xrpow_max;
        }
    }
    cod_info.part2_3_length += cod_info.part2_length;

    debug_assert!(cod_info.global_gain < 256);

    best_noise_info.over_count
}

/// Update the reservoir status after the FINAL quantization/bitrate; for
/// the loops that choose the bitrate after quantizing (ABR and VBR).
///
/// Robert Hegemann 2000-09-06
///
/// rh 2000-09-06: it will not work with CBR due to the bitstream formatter
/// you will get "Error: MAX_HEADER_BUF too small in bitstream.c"
///
/// Ported from `iteration_finish()` in quantize.c. Upstream takes
/// `tl->l3_enc`, `&tl->l3_side` and `tl->scalefac`.
pub fn iteration_finish(ro: &Ro, tl: &mut ThreadData, rw: &mut RwQuant, mean_bits: i32) {
    for gr in 0..ro.mode_gr as usize {
        for ch in 0..ro.channels_out as usize {
            // try some better scalefac storage
            best_scalefac_store(
                ro,
                gr,
                ch,
                &mut tl.l3_enc,
                &mut tl.l3_side,
                &mut tl.scalefac,
            );

            // best huffman_divide may save some bits too
            if ro.use_best_huffman != 0 {
                best_huffman_divide(ro, &mut tl.l3_side.tt[gr][ch], &mut tl.l3_enc[gr][ch]);
            }

            // update reservoir status after FINAL quantization/bitrate
            resv_adjust(ro, rw, &tl.l3_side.tt[gr][ch], mean_bits);
        }
    }
}

/// Searches, between `min_bits` and `max_bits`, for the fewest bits with
/// which `outer_loop` finds a quantization without distorted bands.
///
/// 2000-09-04 Robert Hegemann
///
/// Ported from `VBR_encode_granule()` in quantize.c. `xrpow` is a work copy
/// that the search may amplify, and `xrpow_max` its largest value.
#[allow(clippy::too_many_arguments)]
fn vbr_encode_granule(
    ro: &Ro,
    rw: &mut RwQuant,
    psywork: &mut [f32],
    cod_info: &mut GrInfo,
    // magnitudes of spectral values
    xr: &[f32; 576],
    // allowed distortion of the scalefactor
    l3_xmin: &IiiPsyXmin,
    // scalefactors
    scalefac: &mut IiiScalefac,
    // coloured magnitudes of spectral values
    xrpow: &mut [f32; 576],
    mut xrpow_max: f32,
    // vector of quantized values ix(0..575)
    l3_enc: &mut [i32; 576],
    ch: usize,
    mut min_bits: i32,
    mut max_bits: i32,
) {
    // Upstream leaves these uninitialized until it stores a quantization.
    let mut bst_cod_info = GrInfo::ZERO;
    let mut bst_scalefac = IiiScalefac::ZERO;
    let mut bst_xrpow = [0.0f32; 576];
    let mut bst_xrpow_max: f32 = 0.0;
    let mut bst_l3_enc = [0i32; 576];
    let max_bits_orig = max_bits;
    let mut this_bits = (max_bits + min_bits) / 2;
    let mut dbits;
    let mut found = 0;
    let ixend = ro.ixend as usize;

    debug_assert!(max_bits_orig <= MAX_BITS);

    // search within round about 40 bits of optimal
    loop {
        debug_assert!(this_bits >= min_bits);
        debug_assert!(this_bits <= max_bits);
        debug_assert!(min_bits <= max_bits);

        // Upstream writes RW.sfb21_extra here and restores it after the
        // search; nothing else reads it meanwhile, so the value is handed to
        // outer_loop instead and `ro` stays constant.
        let sfb21_extra = if this_bits > max_bits_orig - 42 {
            0
        } else {
            ro.sfb21_extra
        };

        let over = outer_loop(
            ro,
            rw,
            psywork,
            cod_info,
            xr,
            l3_xmin,
            scalefac,
            xrpow,
            &mut xrpow_max,
            l3_enc,
            ch,
            this_bits,
            sfb21_extra,
        );

        // is quantization as good as we are looking for ?
        // in this case: is no scalefactor band distorted?
        if over <= 0 {
            found = 1;
            // now we know it can be done with "real_bits"
            // and maybe we can skip some iterations
            let real_bits = cod_info.part2_3_length;

            // store best quantization so far
            //
            // Upstream copies `ixend * sizeof(xrpow)` bytes of xrpow, the
            // size of a pointer where the size of a float is meant. Both
            // are 4 bytes in the builds upstream was made for and in the
            // reference build.
            bst_cod_info = *cod_info;
            bst_scalefac = *scalefac;
            bst_xrpow_max = xrpow_max;
            bst_xrpow[..ixend].copy_from_slice(&xrpow[..ixend]);
            bst_l3_enc[..ixend].copy_from_slice(&l3_enc[..ixend]);

            // try with fewer bits
            max_bits = real_bits - 32;
            dbits = max_bits - min_bits;
            this_bits = (max_bits + min_bits) / 2;
        } else {
            // try with more bits
            min_bits = this_bits + 32;
            dbits = max_bits - min_bits;
            this_bits = (max_bits + min_bits) / 2;

            if found != 0 {
                found = 2;
                // start again with best quantization so far
                *cod_info = bst_cod_info;
                *scalefac = bst_scalefac;
                xrpow_max = bst_xrpow_max;
                xrpow[..ixend].copy_from_slice(&bst_xrpow[..ixend]);
            }
        }
        if dbits <= 12 {
            break;
        }
    }

    // found=0 => nothing found, use last one
    // found=1 => we just found the best and left the loop
    // found=2 => we restored a good one and have now l3_enc to restore too
    if found == 2 {
        l3_enc[..ixend].copy_from_slice(&bst_l3_enc[..ixend]);
    }
    debug_assert!(cod_info.part2_3_length <= max_bits_orig);
}

/// Calculates
/// * how many bits are available for analog silent granules
/// * how many bits to use for the lowest allowed bitrate
/// * how many bits each bitrate would provide
///
/// and returns `(analog_mean_bits, min_mean_bits)`. Leaves
/// `tl.bitrate_index` at `ro.vbr_max_bitrate`.
///
/// Robert Hegemann 2000-09-05
///
/// Ported from `VBR_get_framebits()` in quantize.c.
fn vbr_get_framebits(
    ro: &Ro,
    tl: &mut ThreadData,
    rw: &mut RwQuant,
    frame_bits: &mut [i32; 15],
) -> (i32, i32) {
    // always use at least this many bits per granule per channel
    // unless we detect analog silence, see below
    tl.bitrate_index = ro.vbr_min_bitrate;
    let (_, mean_bits) = getframebits(ro, tl);
    let min_mean_bits = mean_bits / ro.channels_out;

    // bits for analog silence
    tl.bitrate_index = 1;
    let (_, mean_bits) = getframebits(ro, tl);
    let analog_mean_bits = mean_bits / ro.channels_out;

    for i in 1..=ro.vbr_max_bitrate {
        tl.bitrate_index = i;
        let (bits_per_frame, mean_bits) = getframebits(ro, tl);
        frame_bits[i as usize] = resv_frame_begin(ro, rw, mean_bits, bits_per_frame);
    }
    (analog_mean_bits, min_mean_bits)
}

/// Determine minimal bit skeleton.
///
/// Robert Hegemann 2000-09-04
///
/// Ported from `calc_min_bits()` in quantize.c.
#[allow(clippy::too_many_arguments)]
fn calc_min_bits(
    ro: &Ro,
    cod_info: &GrInfo,
    pe: i32,
    ms_ener_ratio: f32,
    bands: i32,
    mch_bits: i32,
    analog_mean_bits: i32,
    min_mean_bits: i32,
    analog_silence: bool,
    ch: usize,
    mode_ext: i32,
) -> i32 {
    // base amount of minimum bits
    let mut min_bits = if 125 > min_mean_bits {
        125
    } else {
        min_mean_bits
    };

    if mode_ext == MPG_MD_MS_LR && ch == 1 {
        min_bits = if min_bits > mch_bits / 5 {
            min_bits
        } else {
            mch_bits / 5
        };
    }

    // bit skeleton based on PE
    let mut min_pe_bits = if cod_info.block_type == SHORT_TYPE {
        // if LAME switches to short blocks then pe is
        // >= 1000 on medium surge
        // >= 3000 on big surge
        (pe - 350) * bands / 39
    } else {
        (pe - 350) * bands / 22
    };

    if mode_ext == MPG_MD_MS_LR && ch == 1 {
        // side channel will use a lower bit skeleton based on PE
        let fac: f32 = (0.33 * (0.5 - ms_ener_ratio as f64) / 0.5) as f32;
        min_pe_bits = (min_pe_bits as f32 * ((1.0 - fac) / (1.0 + fac))) as i32;
    }
    let limit = 1820 * ro.out_samplerate / 44100;
    min_pe_bits = if min_pe_bits < limit {
        min_pe_bits
    } else {
        limit
    };

    // determine final minimum bits
    if analog_silence {
        analog_mean_bits
    } else if min_bits > min_pe_bits {
        min_bits
    } else {
        min_pe_bits
    }
}

/// * calculates the bit limits of each granule and channel
/// * detects analog silent frames
///
/// and returns whether the frame is analog silent.
///
/// 2000-09-04 Robert Hegemann
///
/// Ported from `VBR_prepare()` in quantize.c. Upstream also hands back
/// `analog_mean_bits` and `min_mean_bits`, which its caller does not use.
#[allow(clippy::too_many_arguments)]
fn vbr_prepare(
    ro: &Ro,
    tl: &mut ThreadData,
    rw: &mut RwQuant,
    pe: &[[f32; 2]; 2],
    ms_ener_ratio: &[f32; 2],
    frame_bits: &mut [i32; 15],
    min_bits: &mut [[i32; 2]; 2],
    max_bits: &mut [[i32; 2]; 2],
) -> bool {
    let mut analog_silence = true;
    let mut bits = 0;
    let frame_bits_max = ro.vbr_max_bitrate as usize;

    tl.bitrate_index = ro.vbr_max_bitrate;
    let (bpf, avg) = getframebits(ro, tl);
    let bpf = resv_frame_begin(ro, rw, avg, bpf);
    let avg = bpf / ro.mode_gr;
    debug_assert!(0 < avg);

    let (analog_mean_bits, min_mean_bits) = vbr_get_framebits(ro, tl, rw, frame_bits);

    for gr in 0..ro.mode_gr as usize {
        let mxb = on_pe(ro, rw, pe, &tl.l3_side.tt, &mut max_bits[gr], avg, gr);
        if tl.mode_ext == MPG_MD_MS_LR {
            reduce_side(&mut max_bits[gr], ms_ener_ratio[gr], avg, mxb);
        }
        for ch in 0..ro.channels_out as usize {
            let cod_info = &tl.l3_side.tt[gr][ch];

            if tl.ath_over[gr][ch] != 0 {
                analog_silence = false;
            }

            min_bits[gr][ch] = calc_min_bits(
                ro,
                cod_info,
                pe[gr][ch] as i32,
                ms_ener_ratio[gr],
                tl.ath_over[gr][ch],
                0,
                analog_mean_bits,
                min_mean_bits,
                analog_silence,
                ch,
                tl.mode_ext,
            );

            bits += max_bits[gr][ch];
        }
    }
    for gr in 0..ro.mode_gr as usize {
        for ch in 0..ro.channels_out as usize {
            if bits > frame_bits[frame_bits_max] {
                max_bits[gr][ch] *= frame_bits[frame_bits_max];
                max_bits[gr][ch] /= bits;
            }
            if min_bits[gr][ch] > max_bits[gr][ch] {
                min_bits[gr][ch] = max_bits[gr][ch];
            }
        }
    }

    analog_silence
}

/// Tries to find out how many bits are needed for each granule and channel
/// to get an acceptable quantization. An appropriate bitrate will then be
/// choosed for quantization. rh 8/99
///
/// Robert Hegemann 2000-09-06 rewrite
///
/// Returns what upstream stores to `*mean_bits`: the mean bits per granule
/// of the bitrate chosen, which is left in `tl.bitrate_index`.
///
/// Ported from `VBR_iteration_loop()` in quantize.c.
pub fn vbr_iteration_loop(
    ro: &Ro,
    tl: &mut ThreadData,
    rw: &mut RwQuant,
    pe: &[[f32; 2]; 2],
    ms_ener_ratio: &[f32; 2],
) -> i32 {
    // Upstream calls VBRABR_getframebits() by name.
    debug_assert!(ro.getframebits_vbr);
    // Entry 0 and those above vbr_max_bitrate are never read.
    let mut frame_bits = [0i32; 15];
    let mut min_bits = [[0i32; 2]; 2];
    let mut max_bits = [[0i32; 2]; 2];
    let ixend = ro.ixend as usize;

    let analog_silence = vbr_prepare(
        ro,
        tl,
        rw,
        pe,
        ms_ener_ratio,
        &mut frame_bits,
        &mut min_bits,
        &mut max_bits,
    );

    loop {
        // quantize granules with lowest possible number of bits

        let mut used_bits = 0;

        for gr in 0..ro.mode_gr as usize {
            for ch in 0..ro.channels_out as usize {
                // init_outer_loop sets up cod_info and scalefac
                init_outer_loop(&mut tl.l3_side.tt[gr][ch], &mut tl.scalefac[gr][ch]);

                if tl.xrpow_sum[gr][ch] <= NO_ENERGY {
                    // xr contains no energy
                    // l3_enc, our encoding data, will be quantized to zero
                    tl.l3_enc[gr][ch][..ixend].fill(0);
                    continue; // with next channel
                }
                tl.work_xrpow[..ixend].copy_from_slice(&tl.xrpow[gr][ch][..ixend]);

                vbr_encode_granule(
                    ro,
                    rw,
                    &mut tl.psywork.0,
                    &mut tl.l3_side.tt[gr][ch],
                    &tl.xr[gr][ch],
                    &tl.l3_xmin[gr][ch],
                    &mut tl.scalefac[gr][ch],
                    &mut tl.work_xrpow,
                    tl.xrpow_max[gr][ch],
                    &mut tl.l3_enc[gr][ch],
                    ch,
                    min_bits[gr][ch],
                    max_bits[gr][ch],
                );

                used_bits += tl.l3_side.tt[gr][ch].part2_3_length;
            }
        }

        // find lowest bitrate able to hold used bits
        tl.bitrate_index = if analog_silence {
            1
        } else {
            ro.vbr_min_bitrate
        };

        while tl.bitrate_index < ro.vbr_max_bitrate {
            if used_bits <= frame_bits[tl.bitrate_index as usize] {
                break;
            }
            tl.bitrate_index += 1;
        }

        let (bits_per_frame, mean_bits) = getframebits(ro, tl);
        let bits = resv_frame_begin(ro, rw, mean_bits, bits_per_frame);

        if used_bits <= bits {
            return mean_bits;
        }

        // The granules do not fit into the largest frame: allow more noise,
        // mostly in the high bands, and fewer bits, and quantize again.
        for gr in 0..ro.mode_gr as usize {
            for ch in 0..ro.channels_out as usize {
                let l3_xmin = &mut tl.l3_xmin[gr][ch];
                if tl.l3_side.tt[gr][ch].block_type == SHORT_TYPE {
                    for sfb in 0..SBMAX_S {
                        let factor =
                            1.0 + 0.029 * sfb as f64 * sfb as f64 / SBMAX_S as f64 / SBMAX_S as f64;
                        for x in &mut l3_xmin.s[sfb] {
                            *x = (*x as f64 * factor) as f32;
                        }
                    }
                } else {
                    for sfb in 0..SBMAX_L {
                        let factor =
                            1.0 + 0.029 * sfb as f64 * sfb as f64 / SBMAX_L as f64 / SBMAX_L as f64;
                        l3_xmin.l[sfb] = (l3_xmin.l[sfb] as f64 * factor) as f32;
                    }
                }
                let fewer = 0.9 * max_bits[gr][ch] as f64;
                max_bits[gr][ch] = if min_bits[gr][ch] as f64 > fewer {
                    min_bits[gr][ch]
                } else {
                    fewer as i32
                };
            }
        }
    }
}

/// Calculates target bits for ABR encoding; returns
/// `(analog_silence_bits, max_frame_bits)`.
///
/// mt 2000/05/31
///
/// Ported from `ABR_calc_target_bits()` in quantize.c. The loops index by
/// granule and channel as upstream's do, also where one array is in use.
#[allow(clippy::needless_range_loop)]
fn abr_calc_target_bits(
    ro: &Ro,
    tl: &mut ThreadData,
    rw: &mut RwQuant,
    pe: &[[f32; 2]; 2],
    ms_ener_ratio: &[f32; 2],
    targ_bits: &mut [[i32; 2]; 2],
) -> (i32, i32) {
    tl.bitrate_index = ro.vbr_max_bitrate;
    let (bits_per_frame, mean_bits) = getframebits(ro, tl);
    let max_frame_bits = resv_frame_begin(ro, rw, mean_bits, bits_per_frame);

    tl.bitrate_index = 1;
    let (_, mean_bits) = getframebits(ro, tl);
    let analog_silence_bits = mean_bits / ro.channels_out;

    let mut mean_bits = ro.brate * ro.framesize * 1000;
    mean_bits /= ro.out_samplerate;
    mean_bits -= ro.sideinfo_len * 8;
    mean_bits /= ro.mode_gr;

    let compression_ratio: f32 =
        ((ro.out_samplerate * 16 * ro.channels_out) as f64 / (1.0e3 * ro.brate as f64)) as f32;
    let mut res_factor: f32 =
        (0.90 + 0.10 * (11.0 - compression_ratio as f64) / (11.0 - 5.5)) as f32;
    if (res_factor as f64) < 0.90 {
        res_factor = 0.90f64 as f32;
    }
    if res_factor as f64 > 1.00 {
        res_factor = 1.00;
    }

    for gr in 0..ro.mode_gr as usize {
        for ch in 0..ro.channels_out as usize {
            targ_bits[gr][ch] = (res_factor * (mean_bits / ro.channels_out) as f32) as i32;

            if pe[gr][ch] > 700.0 {
                let mut add_bits = ((pe[gr][ch] - 700.0) as f64 / 1.4) as i32;

                // short blocks use a little extra, no matter what the pe
                if tl.l3_side.tt[gr][ch].block_type == SHORT_TYPE && add_bits < mean_bits / 4 {
                    add_bits = mean_bits / 4;
                }
                // at most increase bits by 1.5*average
                if add_bits > mean_bits * 3 / 4 {
                    add_bits = mean_bits * 3 / 4;
                } else if add_bits < 0 {
                    add_bits = 0;
                }

                targ_bits[gr][ch] += add_bits;
            }
        }
    }

    if tl.mode_ext == MPG_MD_MS_LR {
        for gr in 0..ro.mode_gr as usize {
            reduce_side(&mut targ_bits[gr], ms_ener_ratio[gr], mean_bits, MAX_BITS);
        }
    }

    // sum target bits
    let mut totbits = 0;
    for gr in 0..ro.mode_gr as usize {
        for ch in 0..ro.channels_out as usize {
            if targ_bits[gr][ch] > MAX_BITS {
                targ_bits[gr][ch] = MAX_BITS;
            }
            totbits += targ_bits[gr][ch];
        }
    }

    // repartion target bits if needed
    if totbits > max_frame_bits {
        for gr in 0..ro.mode_gr as usize {
            for ch in 0..ro.channels_out as usize {
                targ_bits[gr][ch] *= max_frame_bits;
                targ_bits[gr][ch] /= totbits;
            }
        }
    }
    (analog_silence_bits, max_frame_bits)
}

/// Encode a frame with a desired average bitrate.
///
/// mt 2000/05/31
///
/// Returns what upstream stores to `*mean_bits`: the mean bits per granule
/// of the bitrate chosen, which is left in `tl.bitrate_index`.
///
/// Ported from `ABR_iteration_loop()` in quantize.c. The loops index by
/// granule and channel as upstream's do.
#[allow(clippy::needless_range_loop)]
pub fn abr_iteration_loop(
    ro: &Ro,
    tl: &mut ThreadData,
    rw: &mut RwQuant,
    pe: &[[f32; 2]; 2],
    ms_ener_ratio: &[f32; 2],
) -> i32 {
    // Upstream calls VBRABR_getframebits() by name.
    debug_assert!(ro.getframebits_vbr);
    let mut targ_bits = [[0i32; 2]; 2];
    let ixend = ro.ixend as usize;

    let (analog_silence_bits, _) =
        abr_calc_target_bits(ro, tl, rw, pe, ms_ener_ratio, &mut targ_bits);

    // encode granules
    let mut totbits = 0;
    for gr in 0..ro.mode_gr as usize {
        for ch in 0..ro.channels_out as usize {
            // cod_info and scalefac get initialized in init_outer_loop
            init_outer_loop(&mut tl.l3_side.tt[gr][ch], &mut tl.scalefac[gr][ch]);
            if tl.xrpow_sum[gr][ch] <= NO_ENERGY {
                // xr contains no energy
                // l3_enc, our encoding data, will be quantized to zero
                tl.l3_enc[gr][ch][..ixend].fill(0);
            } else {
                if tl.ath_over[gr][ch] == 0 {
                    // analog silence
                    targ_bits[gr][ch] = analog_silence_bits;
                }

                outer_loop(
                    ro,
                    rw,
                    &mut tl.psywork.0,
                    &mut tl.l3_side.tt[gr][ch],
                    &tl.xr[gr][ch],
                    &tl.l3_xmin[gr][ch],
                    &mut tl.scalefac[gr][ch],
                    &mut tl.xrpow[gr][ch],
                    &mut tl.xrpow_max[gr][ch],
                    &mut tl.l3_enc[gr][ch],
                    ch,
                    targ_bits[gr][ch],
                    ro.sfb21_extra,
                );
            }

            totbits += tl.l3_side.tt[gr][ch].part2_3_length;
        }
    }

    // find a bitrate which can handle totbits
    //
    // If none can, upstream leaves the index one above vbr_max_bitrate. If
    // the range of bitrates is empty, it leaves *mean_bits unset; 0 here.
    let mut mean_bits = 0;
    tl.bitrate_index = ro.vbr_min_bitrate;
    while tl.bitrate_index <= ro.vbr_max_bitrate {
        let (bits_per_frame, bits) = getframebits(ro, tl);
        mean_bits = bits;
        let max_frame_bits = resv_frame_begin(ro, rw, mean_bits, bits_per_frame);
        if totbits <= max_frame_bits {
            break;
        }
        tl.bitrate_index += 1;
    }
    debug_assert!(tl.bitrate_index <= ro.vbr_max_bitrate);
    mean_bits
}

/// Encodes one frame of MP3 data with constant bitrate.
///
/// Returns what upstream stores to `*mean_bits`: the mean bits per granule
/// of the frame.
///
/// Ported from `CBR_iteration_loop()` in quantize.c. The loops index by
/// granule and channel as upstream's do.
#[allow(clippy::needless_range_loop)]
pub fn cbr_iteration_loop(
    ro: &Ro,
    tl: &mut ThreadData,
    rw: &mut RwQuant,
    pe: &[[f32; 2]; 2],
    ms_ener_ratio: &[f32; 2],
) -> i32 {
    // Upstream calls CBR_getframebits() by name.
    debug_assert!(!ro.getframebits_vbr);
    // Upstream leaves the entry of a channel that is not in use unset.
    let mut targ_bits = [0i32; 2];
    let ixend = ro.ixend as usize;

    let (bits_per_frame, mean_bits) = getframebits(ro, tl);
    resv_frame_begin(ro, rw, mean_bits, bits_per_frame);

    // quantize!
    for gr in 0..ro.mode_gr as usize {
        // calculate needed bits
        let max_bits = on_pe(ro, rw, pe, &tl.l3_side.tt, &mut targ_bits, mean_bits, gr);

        if tl.mode_ext == MPG_MD_MS_LR {
            reduce_side(&mut targ_bits, ms_ener_ratio[gr], mean_bits, max_bits);
        }

        for ch in 0..ro.channels_out as usize {
            // init_outer_loop sets up cod_info and scalefac
            init_outer_loop(&mut tl.l3_side.tt[gr][ch], &mut tl.scalefac[gr][ch]);
            if tl.xrpow_sum[gr][ch] <= NO_ENERGY {
                // xr contains no energy, l3_enc will be quantized to zero
                tl.l3_enc[gr][ch][..ixend].fill(0);
            } else {
                // xr contains energy we will have to encode
                // calculate the masking abilities
                // find some good quantization in outer_loop
                outer_loop(
                    ro,
                    rw,
                    &mut tl.psywork.0,
                    &mut tl.l3_side.tt[gr][ch],
                    &tl.xr[gr][ch],
                    &tl.l3_xmin[gr][ch],
                    &mut tl.scalefac[gr][ch],
                    &mut tl.xrpow[gr][ch],
                    &mut tl.xrpow_max[gr][ch],
                    &mut tl.l3_enc[gr][ch],
                    ch,
                    targ_bits[ch],
                    ro.sfb21_extra,
                );
            }
            debug_assert!(tl.l3_side.tt[gr][ch].part2_3_length <= MAX_BITS);

            // try some better scalefac storage
            best_scalefac_store(
                ro,
                gr,
                ch,
                &mut tl.l3_enc,
                &mut tl.l3_side,
                &mut tl.scalefac,
            );

            // best huffman_divide may save some bits too
            if ro.use_best_huffman != 0 {
                best_huffman_divide(ro, &mut tl.l3_side.tt[gr][ch], &mut tl.l3_enc[gr][ch]);
            }

            // update reservoir status after FINAL quantization/bitrate
            resv_adjust(ro, rw, &tl.l3_side.tt[gr][ch], mean_bits);
        }
    }
    mean_bits
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::STOP_TYPE;

    #[test]
    fn init_outer_loop_keeps_the_block_type() {
        let mut gi = GrInfo::ZERO;
        gi.block_type = STOP_TYPE;
        gi.part2_3_length = 77;
        let mut sf = IiiScalefac::ZERO;
        sf.l[3] = 5;
        init_outer_loop(&mut gi, &mut sf);
        assert_eq!(sf, IiiScalefac::ZERO);
        assert_eq!(
            (gi.block_type, gi.part2_3_length, gi.global_gain),
            (STOP_TYPE, 0, 210)
        );
        assert_eq!(
            (gi.sfb_lmax, gi.sfb_smin, gi.window_switching_flag),
            (21, 12, 1)
        );

        gi.block_type = SHORT_TYPE;
        init_outer_loop(&mut gi, &mut sf);
        assert_eq!(
            (gi.sfb_lmax, gi.sfb_smin, gi.window_switching_flag),
            (0, 0, 1)
        );

        gi.block_type = NORM_TYPE;
        init_outer_loop(&mut gi, &mut sf);
        assert_eq!(
            (gi.sfb_lmax, gi.sfb_smin, gi.window_switching_flag),
            (21, 12, 0)
        );
    }

    #[test]
    fn loop_break_wants_every_band_amplified() {
        let mut gi = GrInfo::ZERO;
        let mut sf = IiiScalefac::ZERO;
        init_outer_loop(&mut gi, &mut sf);
        assert_eq!(loop_break(&gi, &sf), 0);
        sf.l[..21].fill(1);
        assert_eq!(loop_break(&gi, &sf), 1);
        sf.l[20] = 0;
        assert_eq!(loop_break(&gi, &sf), 0);

        gi.block_type = SHORT_TYPE;
        init_outer_loop(&mut gi, &mut sf);
        sf.s[..12].fill([1; 3]);
        assert_eq!(loop_break(&gi, &sf), 1);
        sf.s[11][2] = 0;
        assert_eq!(loop_break(&gi, &sf), 0);
        // A window with a subblock gain is not looked at.
        gi.subblock_gain[2] = 1;
        assert_eq!(loop_break(&gi, &sf), 1);
    }

    #[test]
    fn amp_scalefac_bands_amplifies_by_the_trigger() {
        let mut ro = Ro::zeroed();
        ro.ixend = 576;
        ro.scalefac_band = crate::tables::SF_BAND_INDEX[3];
        let mut gi = GrInfo::ZERO;
        let mut sf = IiiScalefac::ZERO;
        init_outer_loop(&mut gi, &mut sf);
        let mut distort = IiiPsyXmin::ZERO;
        distort.l[2] = 4.0;
        distort.l[5] = 2.5;
        distort.l[7] = 1.5;
        distort.l[9] = 0.5;
        #[allow(clippy::excessive_precision)]
        let step = 1.29683955465100964055f64 as f32;

        // 0: every band above 1.
        let mut xrpow = [1.0f32; 576];
        let mut max = 1.0f32;
        amp_scalefac_bands(&ro, &gi, &mut sf, &distort, &mut xrpow, &mut max);
        let amplified =
            |sf: &IiiScalefac| -> Vec<usize> { (0..22).filter(|&b| sf.l[b] != 0).collect() };
        assert_eq!(amplified(&sf), [2, 5, 7]);
        assert_eq!(max, step);
        assert_eq!(xrpow[8..12], [step; 4]);
        assert_eq!(xrpow[12], 1.0);

        // 1: the bands from the square root of the maximum on.
        ro.noise_shaping_amp = 1;
        let mut sf = IiiScalefac::ZERO;
        amp_scalefac_bands(&ro, &gi, &mut sf, &distort, &mut xrpow, &mut max);
        assert_eq!(amplified(&sf), [2, 5]);

        // 2: the first band with the maximum.
        ro.noise_shaping_amp = 2;
        let mut sf = IiiScalefac::ZERO;
        distort.l[12] = 4.0;
        amp_scalefac_bands(&ro, &gi, &mut sf, &distort, &mut xrpow, &mut max);
        assert_eq!(amplified(&sf), [2]);

        // Nothing above 1: the bands within 5% of the maximum.
        ro.noise_shaping_amp = 0;
        let mut sf = IiiScalefac::ZERO;
        let mut distort = IiiPsyXmin::ZERO;
        distort.l[3] = 0.5;
        distort.l[4] = 0.48;
        distort.l[6] = 0.4;
        amp_scalefac_bands(&ro, &gi, &mut sf, &distort, &mut xrpow, &mut max);
        assert_eq!(amplified(&sf), [3, 4]);

        // Short blocks: one window of one band; the lines of a band lie
        // window after window.
        gi.block_type = SHORT_TYPE;
        let mut sf = IiiScalefac::ZERO;
        let mut distort = IiiPsyXmin::ZERO;
        distort.s[1][2] = 3.0;
        let mut xrpow = [1.0f32; 576];
        amp_scalefac_bands(&ro, &gi, &mut sf, &distort, &mut xrpow, &mut max);
        assert_eq!(sf.s[1], [0, 0, 1]);
        let changed: Vec<usize> = (0..576).filter(|&l| xrpow[l] != 1.0).collect();
        assert_eq!(changed, [20, 21, 22, 23]);
    }

    #[test]
    fn db_q_is_the_table_of_upstream() {
        assert_eq!(DB_Q[0], -2.0);
        assert_eq!(DB_Q[4], 0.0);
        assert_eq!(DB_Q[2], -0.66f32);
        assert_eq!(DB_Q[9], 1.66f32);
    }
}
