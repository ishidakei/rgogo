/*
 *	GOGO / LAME MP3 encoding engine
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

//! Ported from `engine/lame.c`.

use std::f64::consts::PI;

use crate::api::{ME_BITRATEERROR, ME_FREQERROR, ME_NOERR, Meret};
use crate::state::{
    Be, ENCDELAY, JOINT_STEREO, MDCTDELAY, MONO, NOT_SET, Ro, RwInput, RwPsy, RwQuant, RwStream,
    SBMAX_L, SBMAX_S, STEREO, VBR_ABR, VBR_OFF, VBR_RH,
};
use crate::tables::{BITRATE_TABLE, SF_BAND_INDEX};
use crate::util::{bitrate_index, smp_frq_index};

/// Ported from `lame_init_params_ppflt_lowpass()` in lame.c.
fn lame_init_params_ppflt_lowpass(
    amp_lowpass: &mut [f32; 32],
    lowpass1: f32,
    lowpass2: f32,
    lowpass_band: &mut i32,
    minband: &mut i32,
    maxband: &mut i32,
) {
    for band in 0..=31 {
        let freq = (band as f64 / 31.0) as f32;
        amp_lowpass[band as usize] = 1.0;
        // this band and above will be zeroed:
        if freq >= lowpass2 {
            *lowpass_band = (*lowpass_band).min(band);
            amp_lowpass[band as usize] = 0.0;
        }
        if lowpass1 < freq && freq < lowpass2 {
            *minband = (*minband).min(band);
            *maxband = (*maxband).max(band);
            amp_lowpass[band as usize] =
                ((PI / 2.0) * (lowpass1 - freq) as f64 / (lowpass2 - lowpass1) as f64).cos() as f32;
        }
    }
}

/// Computes the info needed for the polyphase filter.
///
/// Ported from `lame_init_params_ppflt()` in lame.c.
fn lame_init_params_ppflt(ro: &mut Ro, be: &mut Be) {
    let mut minband;
    let mut maxband;

    if be.lowpass1 > 0.0 {
        minband = 999;
        maxband = -1;
        lame_init_params_ppflt_lowpass(
            &mut ro.amp_lowpass,
            be.lowpass1,
            be.lowpass2,
            &mut ro.lowpass_band,
            &mut minband,
            &mut maxband,
        );
        // compute the *actual* transition band implemented by the polyphase
        // filter
        if minband == 999 {
            be.lowpass1 = ((ro.lowpass_band as f64 - 0.75) / 31.0) as f32;
        } else {
            be.lowpass1 = ((minband as f64 - 0.75) / 31.0) as f32;
        }
        be.lowpass2 = (ro.lowpass_band as f64 / 31.0) as f32;

        ro.lowpass_start_band = minband;
        ro.lowpass_end_band = maxband;

        // as the lowpass may have changed above calculate the amplification
        // here again
        for band in minband..=maxband {
            let freq = (band as f64 / 31.0) as f32;
            ro.amp_lowpass[band as usize] = ((PI / 2.0) * (be.lowpass1 - freq) as f64
                / (be.lowpass2 - be.lowpass1) as f64)
                .cos() as f32;
        }
    } else {
        ro.lowpass_start_band = 0;
        ro.lowpass_end_band = -1; // do not to run into for-loops
    }

    // make sure highpass filter is within 90% of what the effective highpass
    // frequency will be
    if be.highpass2 > 0.0 && (be.highpass2 as f64) < 0.9 * (0.75 / 31.0) {
        be.highpass1 = 0.0;
        be.highpass2 = 0.0;
        (ro.printf)("Warning: highpass filter disabled.  highpass frequency too small\n");
    }

    if be.highpass2 > 0.0 {
        minband = 999;
        maxband = -1;
        for band in 0..=31 {
            let freq = (band as f64 / 31.0) as f32;
            ro.amp_highpass[band as usize] = 1.0;
            // this band and below will be zeroed
            if freq <= be.highpass1 {
                ro.highpass_band = ro.highpass_band.max(band);
                ro.amp_highpass[band as usize] = 0.0;
            }
            if be.highpass1 < freq && freq < be.highpass2 {
                minband = minband.min(band);
                maxband = maxband.max(band);
                ro.amp_highpass[band as usize] = ((PI / 2.0) * (be.highpass2 - freq) as f64
                    / (be.highpass2 - be.highpass1) as f64)
                    .cos() as f32;
            }
        }
        // compute the *actual* transition band implemented by the polyphase
        // filter
        be.highpass1 = (ro.highpass_band as f64 / 31.0) as f32;
        if maxband == -1 {
            be.highpass2 = ((ro.highpass_band as f64 + 0.75) / 31.0) as f32;
        } else {
            be.highpass2 = ((maxband as f64 + 0.75) / 31.0) as f32;
        }

        ro.highpass_start_band = minband;
        ro.highpass_end_band = maxband;

        // as the highpass may have changed above calculate the amplification
        // here again
        for band in minband..=maxband {
            let freq = (band as f64 / 31.0) as f32;
            ro.amp_highpass[band as usize] = ((PI / 2.0) * (be.highpass2 - freq) as f64
                / (be.highpass2 - be.highpass1) as f64)
                .cos() as f32;
        }
    } else {
        ro.highpass_start_band = 0;
        ro.highpass_end_band = -1; // do not to run into for-loops
    }

    ro.use_filtering = (0 <= ro.lowpass_end_band || 0 <= ro.highpass_end_band) as i32;

    if ro.lowpass_band != -1 {
        // ixend is assumed to be a multiple of 8.
        // 18 samples per band, extra 8 samples for anti-aliasing in mdct;
        // with the transition band (not in upstream) its lines instead.
        let extra = if ro.foldfix {
            crate::newmdct::EDGE_LINES as i32
        } else {
            8
        };
        ro.ixend = ro.lowpass_band * 18 + extra;
        if ro.ixend > 576 {
            ro.ixend = 576;
        }

        for band in 0..SBMAX_S {
            let start = ro.scalefac_band.s[band];
            let end = ro.scalefac_band.s[band + 1];
            if start * 3 <= ro.ixend && ro.ixend <= end * 3 {
                ro.ixend = end * 3;
                break;
            }
        }

        // must be 8 samples aligned
        ro.ixend = (ro.ixend + 7) & !7;
    } else {
        ro.ixend = 576;
    }
    debug_assert!(ro.ixend <= 576);
}

/// Returns `(lowerlimit, upperlimit)`: the best lowpass and highpass
/// frequency limits for the input filter in Hz.
///
/// Input: `bitrate` is the total bitrate in bps, `samplefreq` the output
/// sampling frequency in Hz, `channels` 1 for mono, 2+epsilon for MS stereo,
/// 3 for LR stereo (epsilon is the percentage of LR frames for typical
/// audio).
///
/// Ported from `optimum_bandwidth()` in lame.c.
fn optimum_bandwidth(bitrate: u32, samplefreq: i32, channels: f64) -> (f64, f64) {
    debug_assert!((8000..=320000).contains(&bitrate));
    debug_assert!((16000..=48000).contains(&samplefreq));
    debug_assert!(channels == 1.0 || (2.0..=3.0).contains(&channels));

    // The subtraction is `unsigned - int` in C: it wraps as unsigned.
    let mut br = if samplefreq >= 32000 {
        let overhead = if channels == 1.0 {
            (17 + 4) * 8
        } else {
            (32 + 4) * 8
        };
        bitrate.wrapping_sub((overhead * samplefreq / 1152) as u32) as f64
    } else {
        let overhead = if channels == 1.0 {
            (9 + 4) * 8
        } else {
            (17 + 4) * 8
        };
        bitrate.wrapping_sub((overhead * samplefreq / 576) as u32) as f64
    };

    if channels >= 2.0 {
        // MS needs 1.75x mono, LR needs 2.00x mono (experimental data of a
        // lot of albums)
        br /= 1.75 + 0.25 * (channels - 2.0);
    }

    br *= 0.5; // the sine and cosine term must share the bitrate

    // So, now we have the bitrate for every spectral line. A slightly with
    // the bitrate increasing bits/line function: it is better to decrease NMR
    // for low bitrates to get a little bit more bandwidth.
    let f_low = br / (br * 4.425e-3).log10();

    // Now we try to choose a good high pass filtering frequency. This value
    // is currently not used.
    let f_high = if f_low <= 16000.0 {
        16000.0 * 20.0 / f_low
    } else if f_low <= 18000.0 {
        180.0 - 0.01 * f_low
    } else {
        0.0
    };

    (f_low, f_high)
}

/// Sets the internal feature flags from the quality setting. Users should
/// not access these since some combinations will produce strange results.
///
/// Ported from `lame_init_qval()` in lame.c.
pub fn lame_init_qval(ro: &mut Ro, be: &Be) {
    let (noise_shaping, noise_shaping_amp, noise_shaping_stop, use_best_huffman, use_psy) =
        match be.quality {
            9 => (0, 0, 0, 0, 0),
            // use psymodel (for short block and m/s switching), but no noise
            // shaping
            8 | 7 => (0, 0, 0, 0, 1),
            4 | 3 => (1, 0, 0, 1, 1),
            2 | 1 => (1, 1, 1, 1, 1),
            // noise_shaping 2 usually lowers quality; use_best_huffman 2 is
            // not yet coded
            0 => (1, 2, 1, 1, 1),
            // 6 and 5 (the default); upstream asserts on any other value and
            // falls through to here without the assertion.
            _ => {
                debug_assert!(be.quality == 6 || be.quality == 5);
                (1, 0, 0, 0, 1)
            }
        };
    ro.noise_shaping = noise_shaping;
    ro.noise_shaping_amp = noise_shaping_amp;
    ro.noise_shaping_stop = noise_shaping_stop;
    ro.use_best_huffman = use_best_huffman;
    ro.use_psy = use_psy;
}

/// Initializes the internal parameters from the settings: mode, filters,
/// sample rate and bitrate indices, scalefactor bands, the polyphase filter,
/// the VBR tag, the frame estimate and the algorithm flags.
///
/// Ported from `lame_init_params()` in lame.c.
pub fn lame_init_params(
    ro: &mut Ro,
    be: &mut Be,
    input: &mut RwInput,
    psy: &mut RwPsy,
    quant: &mut RwQuant,
    stream: &mut RwStream,
) -> Meret {
    if ro.n_channel == 1 {
        ro.mode = MONO;
    }
    ro.channels_out = if ro.mode == MONO { 1 } else { 2 };
    if ro.b_write_vbr_tag == -1 {
        ro.b_write_vbr_tag = (ro.b_write_lame_tag != 0 || ro.vbr != VBR_OFF) as i32;
    }

    ro.mode_gr = if ro.out_samplerate <= 24000 { 1 } else { 2 }; // number of granules per frame
    ro.framesize = 576 * ro.mode_gr;

    // For VBR, take a guess at the compression ratio (size of the WAV file /
    // size of the MP3 file).
    let compression_ratio: f32 = match ro.vbr {
        VBR_RH => {
            const CMP: [f32; 10] = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0];
            CMP[be.vbr_q as usize]
        }
        _ => {
            debug_assert!(ro.vbr == VBR_ABR || ro.vbr == VBR_OFF);
            ((ro.out_samplerate * 16 * ro.channels_out) as f64 / (1.0e3 * ro.brate as f64)) as f32
        }
    };

    // mode = -1 (not set by user) or mode = MONO (because of only 1 input
    // channel). If mode has not been set, then select between STEREO or
    // J-STEREO. At higher quality (lower compression) use STEREO instead of
    // J-STEREO.
    if ro.mode == NOT_SET {
        ro.mode = if compression_ratio < 8.0 {
            STEREO
        } else {
            JOINT_STEREO
        };
    }

    // if a filter has not been enabled, see if we should add one:
    if be.lowpassfreq == 0 {
        let channels = match ro.mode {
            MONO => 1.0,
            JOINT_STEREO => 2.0 + 0.00,
            STEREO => 3.0,
            _ => {
                debug_assert!(false);
                1.0
            }
        };

        // An int divided by a float in C, converted to unsigned.
        let bitrate =
            ((ro.out_samplerate * 16 * ro.channels_out) as f32 / compression_ratio) as u32;
        let (lowpass, _highpass) = optimum_bandwidth(bitrate, ro.out_samplerate, channels);

        if lowpass < 0.5 * ro.out_samplerate as f64 {
            be.lowpass1 = (lowpass / (0.5 * ro.out_samplerate as f64)) as f32;
            be.lowpass2 = be.lowpass1;
        }

        // When up-sampling, if half the sampling frequency of the source is
        // below the lowpass chosen so far, use it as the lowpass.
        if be.inp_freq_hz < ro.out_samplerate
            && 1.0 * be.inp_freq_hz as f64 / (ro.out_samplerate as f64) < be.lowpass1 as f64
        {
            be.lowpass1 = (1.0 * be.inp_freq_hz as f64 / ro.out_samplerate as f64) as f32;
            be.lowpass2 = be.lowpass1;
        }
    }

    // apply user driven high pass filter
    if be.highpassfreq > 0 {
        be.highpass1 = (2.0 * be.highpassfreq as f64 / ro.out_samplerate as f64) as f32; // will always be >= 0
        if be.highpasswidth >= 0 {
            be.highpass2 = (2.0 * (be.highpassfreq + be.highpasswidth) as f64
                / ro.out_samplerate as f64) as f32;
        } else {
            // 0% above on default
            be.highpass2 =
                ((1.0 + 0.00) * 2.0 * be.highpassfreq as f64 / ro.out_samplerate as f64) as f32;
        }
    }

    // apply user driven low pass filter
    if be.lowpassfreq > 0 {
        be.lowpass2 = (2.0 * be.lowpassfreq as f64 / ro.out_samplerate as f64) as f32; // will always be >= 0
        if be.lowpasswidth >= 0 {
            be.lowpass1 =
                (2.0 * (be.lowpassfreq - be.lowpasswidth) as f64 / ro.out_samplerate as f64) as f32;
            if be.lowpass1 < 0.0 {
                // has to be >= 0
                be.lowpass1 = 0.0;
            }
        } else {
            // 0% below on default
            be.lowpass1 =
                ((1.0 - 0.00) * 2.0 * be.lowpassfreq as f64 / ro.out_samplerate as f64) as f32;
        }
    }

    // samplerate and bitrate index
    let (samplerate_index, version) = smp_frq_index(ro.out_samplerate);
    ro.samplerate_index = samplerate_index;
    ro.version = version;
    if ro.samplerate_index < 0 {
        return ME_FREQERROR;
    }

    if ro.vbr == VBR_OFF {
        be.cbr_bitrate = bitrate_index(ro.brate, ro.version);
        if be.cbr_bitrate < 0 {
            return ME_BITRATEERROR;
        }
    } else {
        // choose a min/max bitrate for VBR
        // if the user didn't specify VBR_max_bitrate:
        ro.vbr_min_bitrate = 1; // default: allow 8 kbps (MPEG-2) or 32 kbps (MPEG-1)
        ro.vbr_max_bitrate = 14; // default: allow 160 kbps (MPEG-2) or 320 kbps (MPEG-1)

        if be.vbr_min_bitrate_kbps != 0 {
            ro.vbr_min_bitrate = bitrate_index(be.vbr_min_bitrate_kbps, ro.version);
            if ro.vbr_min_bitrate < 0 {
                return ME_BITRATEERROR;
            }
        }
        if be.vbr_max_bitrate_kbps != 0 {
            ro.vbr_max_bitrate = bitrate_index(be.vbr_max_bitrate_kbps, ro.version);
            if ro.vbr_max_bitrate < 0 {
                return ME_BITRATEERROR;
            }
        }

        be.vbr_min_bitrate_kbps = BITRATE_TABLE[ro.version as usize][ro.vbr_min_bitrate as usize];
        be.vbr_max_bitrate_kbps = BITRATE_TABLE[ro.version as usize][ro.vbr_max_bitrate as usize];
    }

    let j = ro.samplerate_index + (3 * ro.version) + 6 * (ro.out_samplerate < 16000) as i32;
    ro.scalefac_band.l[..SBMAX_L + 1].copy_from_slice(&SF_BAND_INDEX[j as usize].l[..SBMAX_L + 1]);
    ro.scalefac_band.s[..SBMAX_S + 1].copy_from_slice(&SF_BAND_INDEX[j as usize].s[..SBMAX_S + 1]);

    // determine the mean bitrate for main data
    ro.sideinfo_len = if ro.version == 1 {
        // MPEG 1
        if ro.channels_out == 1 { 4 + 17 } else { 4 + 32 }
    } else {
        // MPEG 2
        if ro.channels_out == 1 { 4 + 9 } else { 4 + 17 }
    };

    // compute info needed for polyphase filter (filter type==0, default)
    lame_init_params_ppflt(ro, be);

    // Write initial VBR Header to bitstream
    if ro.b_write_vbr_tag != 0 {
        crate::vbrtag::init_vbr_tag(ro, be, quant, stream);
    }

    // estimate total frames and samples of last frame.
    if 0 < ro.n_sample {
        input.totalframes = ((ENCDELAY - MDCTDELAY) as i32
            + ro.n_sample
            + ENCDELAY as i32
            + 288
            + (ro.framesize - 1))
            / ro.framesize;
    } else {
        // can't estimate
        input.totalframes = 1;
    }

    if ro.vbr == VBR_RH {
        // automatic ATH adjustment on, VBR modes need it
        ro.ath.use_adjust = 1;

        // sfb21 extra only with MPEG-1 at higher sampling rates
        ro.sfb21_extra = (ro.out_samplerate > 44000) as i32;

        // VBR needs at least the output of GPSYCHO, so we have to guarantee
        // that by setting a minimum quality level, actually level 5 does it.
        if be.quality > 5 {
            be.quality = 5;
        }

        ro.vbr_dbq = crate::quantize::DB_Q[be.vbr_q as usize];
    } else {
        // automatic ATH adjustment off, not so important for CBR code
        ro.ath.use_adjust = 0;

        // no sfb21 extra with CBR code
        ro.sfb21_extra = 0;
    }
    ro.quality = be.quality;
    ro.vbr_q = be.vbr_q;

    // initialize internal qval settings
    lame_init_qval(ro, be);

    crate::psymodel::psymodel_init(ro, psy);
    crate::quantize_pvt::iteration_init(ro);
    // The last statement of upstream's iteration_init(). It matters when a
    // caller encodes again without MPGE_initializeWork(): everything else
    // of RW keeps what the encoding before left.
    stream.main_data_begin = 0;
    ME_NOERR
}

/// Sets the defaults: the state after `memset(&RW, 0, sizeof(RW))` is that
/// of the `Rw*::new()` constructors, including `RW.OldValue` and
/// `RW.CurrentStep`.
///
/// Ported from `lame_init()` in lame.c.
pub fn lame_init(ro: &mut Ro, be: &mut Be) {
    be.lowpassfreq = 0;
    be.highpassfreq = 0;
    be.lowpasswidth = -1;
    be.highpasswidth = -1;

    ro.vbr = VBR_OFF;
    ro.b_write_vbr_tag = -1; // overwritten later
    ro.b_write_lame_tag = 0;
    be.vbr_q = 4;
    be.vbr_min_bitrate_kbps = 0;
    be.vbr_max_bitrate_kbps = 0;

    ro.lowpass_band = 32;
    ro.highpass_band = -1;
    ro.vbr_min_bitrate = 1; // not 0 ?????
    ro.vbr_max_bitrate = 13; // not 14 ?????
}
