/*
 *	lame utility library source file
 *
 *	Copyright (c) 1999 Albert L Faber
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

//! Ported from `engine/util.c`.

use crate::state::{Ro, RwAth, ThreadData, VBR_RH};
use crate::tables::BITRATE_TABLE;

pub const MAX_BITS: i32 = 4095;

/// C's `pow()`, as the library computes it.
///
/// With a constant base or exponent the compiler would turn `powf()` into
/// `exp2()`, `exp10()`, `sqrt()` or a product, whose results can differ
/// from `pow()` in the last bit; upstream's reference build calls `pow()`.
pub fn pow(x: f64, y: f64) -> f64 {
    std::hint::black_box(x).powf(std::hint::black_box(y))
}

/// Auto-adjust of ATH, useful for low volume
/// (Gabriel Bouvigne 3 feb 2001).
///
/// Ported from `adjust_ATH()` in util.c.
pub fn adjust_ath(ro: &Ro, ath: &mut RwAth, tot_ener: &[[f32; 4]; 2]) {
    let mut max_val: f32 = 0.0;

    for gr_ener in tot_ener.iter().take(ro.mode_gr as usize) {
        for &ener in gr_ener.iter().take(ro.channels_out as usize) {
            if max_val <= ener {
                max_val = ener;
            }
        }
    }
    // scale to 0..1, and then rescale to 0..32767
    max_val = (max_val as f64 * (32767.0 / 1e13)) as f32;

    // adjust ATH depending on range of maximum value;
    // continuous curves based on approximation to GB's original values
    let max_val_n: f32 = max_val / 32768.0;
    // For an increase in approximate loudness, set ATH adjust to
    // adjust_limit immediately after a delay of one frame. For a loudness
    // decrease, reduce ATH adjust towards adjust_limit gradually.
    if max_val_n as f64 > 0.25 {
        // sqrt((1 - 0.01) / 15.84) from curve below
        if ath.adjust as f64 >= 1.0 {
            ath.adjust = 1.0;
        } else if ath.adjust < ath.adjust_limit {
            // preceding frame has lower ATH adjust; ascend only to the
            // preceding adjust_limit in case there is leading low volume
            ath.adjust = ath.adjust_limit;
        }
        ath.adjust_limit = 1.0;
    } else {
        // adjustment curve (parabolic)
        let adj_lim_new: f32 = (15.84 * (max_val_n * max_val_n) as f64 + 0.01) as f32;
        if ath.adjust >= adj_lim_new {
            // descend gradually
            ath.adjust = (ath.adjust as f64 * (adj_lim_new as f64 * 0.075 + 0.925)) as f32;
            if ath.adjust < adj_lim_new {
                // stop descent
                ath.adjust = adj_lim_new;
            }
        } else if ath.adjust_limit >= adj_lim_new {
            // ascend
            ath.adjust = adj_lim_new;
        } else if ath.adjust < ath.adjust_limit {
            // preceding frame has lower ATH adjust; ascend only to the
            // preceding adjust_limit
            ath.adjust = ath.adjust_limit;
        }
        ath.adjust_limit = adj_lim_new;
    }
}

/// Ported from `ATHformula_GBtweak()` in util.c.
fn ath_formula_gb_tweak(f: f32) -> f32 {
    let mut f = f / 1000.0; // convert to khz
    f = if 0.01 > f as f64 { 0.01f64 as f32 } else { f };
    f = if 18.0 < f as f64 { 18.0 } else { f };
    let f = f as f64;

    // from Painter & Spanias, 1997
    // modified by Gabriel Bouvigne to better fit to the reality
    let ath: f64 = 3.640 * pow(f, -0.8) - 6.800 * (-0.6 * pow(f - 3.4, 2.0)).exp()
        + 6.000 * (-0.15 * pow(f - 8.7, 2.0)).exp()
        + 0.57 * 0.001 * pow(f, 4.0) // 0.57 to maximize HF importance
        + 6.0; // std --athlower -6 for
    ath as f32
}

/// Klemm 1994 and 1997. Experimental data. Sorry, data looks a little bit
/// dodderly. Data below 30 Hz is extrapolated from other material, above 18
/// kHz the ATH is limited due to the original purpose (too much noise at
/// ATH is not good even if it's theoretically inaudible).
///
/// Ported from `ATHformula_Frank()` in util.c.
fn ath_formula_frank(freq: f32) -> f32 {
    // one value per 100 cent = 1
    // semitone = 1/4
    // third = 1/12
    // octave = 1/40 decade
    // rest is linear interpolated, values are currently in decibel rel. 20 µPa
    #[rustfmt::skip]
    static TAB: [f32; 140] = [
        /*    10.0 */  96.69, 96.69, 96.26, 95.12,
        /*    12.6 */  93.53, 91.13, 88.82, 86.76,
        /*    15.8 */  84.69, 82.43, 79.97, 77.48,
        /*    20.0 */  74.92, 72.39, 70.00, 67.62,
        /*    25.1 */  65.29, 63.02, 60.84, 59.00,
        /*    31.6 */  57.17, 55.34, 53.51, 51.67,
        /*    39.8 */  50.04, 48.12, 46.38, 44.66,
        /*    50.1 */  43.10, 41.73, 40.50, 39.22,
        /*    63.1 */  37.23, 35.77, 34.51, 32.81,
        /*    79.4 */  31.32, 30.36, 29.02, 27.60,
        /*   100.0 */  26.58, 25.91, 24.41, 23.01,
        /*   125.9 */  22.12, 21.25, 20.18, 19.00,
        /*   158.5 */  17.70, 16.82, 15.94, 15.12,
        /*   199.5 */  14.30, 13.41, 12.60, 11.98,
        /*   251.2 */  11.36, 10.57,  9.98,  9.43,
        /*   316.2 */   8.87,  8.46,  7.44,  7.12,
        /*   398.1 */   6.93,  6.68,  6.37,  6.06,
        /*   501.2 */   5.80,  5.55,  5.29,  5.02,
        /*   631.0 */   4.75,  4.48,  4.22,  3.98,
        /*   794.3 */   3.75,  3.51,  3.27,  3.22,
        /*  1000.0 */   3.12,  3.01,  2.91,  2.68,
        /*  1258.9 */   2.46,  2.15,  1.82,  1.46,
        /*  1584.9 */   1.07,  0.61,  0.13, -0.35,
        /*  1995.3 */  -0.96, -1.56, -1.79, -2.35,
        /*  2511.9 */  -2.95, -3.50, -4.01, -4.21,
        /*  3162.3 */  -4.46, -4.99, -5.32, -5.35,
        /*  3981.1 */  -5.13, -4.76, -4.31, -3.13,
        /*  5011.9 */  -1.79,  0.08,  2.03,  4.03,
        /*  6309.6 */   5.80,  7.36,  8.81, 10.22,
        /*  7943.3 */  11.54, 12.51, 13.48, 14.21,
        /* 10000.0 */  14.79, 13.99, 12.85, 11.93,
        /* 12589.3 */  12.87, 15.19, 19.14, 23.69,
        /* 15848.9 */  33.52, 48.65, 59.42, 61.77,
        /* 19952.6 */  63.85, 66.04, 68.33, 70.09,
        /* 25118.9 */  70.66, 71.27, 71.91, 72.60,
    ];

    let freq = freq.clamp(10.0, 29853.0);

    // 4 steps per third, starting at 10 Hz
    let freq_log: f32 = (40.0 * (0.1 * freq as f64).log10()) as f32;
    let index = freq_log as u32;
    debug_assert!((index as usize) < TAB.len());
    TAB[index as usize] * ((1 + index) as f32 - freq_log)
        + TAB[index as usize + 1] * (freq_log - index as f32)
}

/// Ported from `ATHformula()` in util.c.
pub fn ath_formula(ro: &Ro, f: f32) -> f32 {
    if ro.vbr != VBR_RH {
        ath_formula_frank(f)
    } else {
        ath_formula_gb_tweak(f)
    }
}

/// See for example "Zwicker: Psychoakustik, 1982; ISBN 3-540-11401-7".
/// Input: freq in Hz; output: barks.
///
/// Ported from `freq2bark()` in util.c.
pub fn freq2bark(freq: f32) -> f32 {
    let mut freq = freq;
    if freq < 0.0 {
        freq = 0.0;
    }
    freq = (freq as f64 * 0.001) as f32;
    (13.0 * (0.76 * freq as f64).atan() + 3.5 * ((freq * freq) as f64 / (7.5 * 7.5)).atan()) as f32
}

/// Compute bitsperframe and mean_bits for a layer III frame; returns
/// `(bits_per_frame, mean_bits)`.
///
/// Ported from `CBR_getframebits()` and `VBRABR_getframebits()` in util.c;
/// `ro.getframebits_vbr` stands for upstream's `RO.getframebits` pointer.
pub fn getframebits(ro: &Ro, tl: &ThreadData) -> (i32, i32) {
    let bits_per_frame = if !ro.getframebits_vbr {
        debug_assert!(ro.brate <= 550);
        // main encoding routine toggles padding on and off;
        // one Layer3 Slot consists of 8 bits
        ro.bits_per_frame + 8 * tl.padding
    } else if tl.bitrate_index == 1 {
        ro.bits_per_frame
    } else {
        let bit_rate = BITRATE_TABLE[ro.version as usize][tl.bitrate_index as usize];
        debug_assert!(bit_rate <= 550);
        // integral number of Slots per Frame without padding
        let whole_spf = (ro.version + 1) * 72000 * bit_rate / ro.out_samplerate;
        8 * whole_spf
    };
    let mean_bits = (bits_per_frame - 8 * ro.sideinfo_len) / ro.mode_gr;
    (bits_per_frame, mean_bits)
}

/// Ported from `FindNearestBitrate()` in util.c.
///
/// `b_rate`: legal rates from 32 to 448; `version`: MPEG-1 or MPEG-2 LSF.
pub fn find_nearest_bitrate(b_rate: i32, version: i32) -> i32 {
    let table = &BITRATE_TABLE[version as usize];
    let mut bitrate = table[1];
    for &candidate in &table[1..=14] {
        if (candidate.wrapping_sub(b_rate)).wrapping_abs()
            < (bitrate.wrapping_sub(b_rate)).wrapping_abs()
        {
            bitrate = candidate;
        }
    }
    bitrate
}

/// Map frequency to a valid MP3 sample frequency
/// (Robert.Hegemann@gmx.de 2000-07-01).
///
/// Ported from `map2MP3Frequency()` in util.c.
pub fn map2_mp3_frequency(freq: i32) -> i32 {
    if freq <= 16000 {
        return 16000;
    }
    if freq <= 22050 {
        return 22050;
    }
    if freq <= 24000 {
        return 24000;
    }
    if freq <= 32000 {
        return 32000;
    }
    if freq <= 44100 {
        return 44100;
    }
    48000
}

/// Ported from `BitrateIndex()` in util.c. Upstream returns the index of the
/// nearest legal bitrate (the last one on a tie), never -1.
pub fn bitrate_index(b_rate: i32, version: i32) -> i32 {
    let table = &BITRATE_TABLE[version as usize];
    let mut dist: u32 = 0xFFFF_FFFF;
    let mut dist_i = 1;
    for (i, &candidate) in table.iter().enumerate().take(15).skip(1) {
        let d = (candidate.wrapping_sub(b_rate)).wrapping_abs() as u32;
        if d <= dist {
            dist = d;
            dist_i = i as i32;
        }
    }
    dist_i
}

/// Convert samp freq in Hz to index; returns `(index, version)`, with index
/// -1 for a frequency MP3 does not have.
///
/// Ported from `SmpFrqIndex()` in util.c.
pub fn smp_frq_index(sample_freq: i32) -> (i32, i32) {
    match sample_freq {
        44100 => (0, 1),
        48000 => (1, 1),
        32000 => (2, 1),
        22050 => (0, 0),
        24000 => (1, 0),
        16000 => (2, 0),
        _ => (-1, 0),
    }
}

/// Caution: `a` will be resorted!
///
/// Ported from `select_kth_int()` in util.c.
pub fn select_kth_int(a: &mut [i32], n: i32, k: i32) -> i32 {
    let mut l: i32 = 0;
    let mut r: i32 = n - 1;
    while r > l {
        let v = a[r as usize];
        let mut i = l - 1;
        let mut j = r;
        loop {
            loop {
                i += 1;
                if a[i as usize] >= v {
                    break;
                }
            }
            loop {
                j -= 1;
                // Upstream reads a[-1] here when every element is larger
                // than v; that element decides nothing, because i >= j then.
                if j < 0 || a[j as usize] <= v {
                    break;
                }
            }
            if i >= j {
                break;
            }
            a.swap(i as usize, j as usize);
        }
        a.swap(i as usize, r as usize);
        if i >= k {
            r = i - 1;
        }
        if i <= k {
            l = i + 1;
        }
    }
    a[k as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_kth_matches_sorting() {
        let data = [9, 3, 7, 1, 8, 2, 5, 4, 6, 0, 3, 3];
        let mut sorted = data;
        sorted.sort_unstable();
        for (k, &want) in sorted.iter().enumerate() {
            let mut a = data;
            assert_eq!(select_kth_int(&mut a, data.len() as i32, k as i32), want);
        }
    }

    #[test]
    fn bitrate_index_picks_last_nearest() {
        assert_eq!(bitrate_index(128, 1), 9);
        assert_eq!(bitrate_index(100, 1), 7); // 96 and 112 are 4 and 12 away
        assert_eq!(bitrate_index(104, 1), 8); // tie between 96 and 112: upstream keeps the later one
        assert_eq!(find_nearest_bitrate(104, 1), 96); // while this one keeps the earlier one
    }

    #[test]
    fn sample_rates() {
        assert_eq!(smp_frq_index(44100), (0, 1));
        assert_eq!(smp_frq_index(16000), (2, 0));
        assert_eq!(smp_frq_index(11025), (-1, 0));
        assert_eq!(map2_mp3_frequency(11025), 16000);
        assert_eq!(map2_mp3_frequency(96000), 48000);
    }
}
