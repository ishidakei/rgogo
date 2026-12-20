/*
 *	bit reservoir source file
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

//! Ported from `engine/reservoir.c`.

use crate::state::{GrInfo, IiiSideInfo, Ro, RwQuant};

/// Called (repeatedly) at the beginning of a frame. Updates the maximum size
/// of the reservoir, and returns the number of bits available for the frame.
///
/// Ported from `ResvFrameBegin()` in reservoir.c.
pub fn resv_frame_begin(ro: &Ro, rw: &mut RwQuant, mean_bits: i32, frame_length: i32) -> i32 {
    // main_data_begin has 9 bits in MPEG-1, 8 bits MPEG-2
    let resv_limit = if ro.version == 1 { 8 * 511 } else { 8 * 255 };

    // maximum allowed frame size
    let maxmp3buf = 8 * 2047;

    if frame_length > maxmp3buf {
        rw.resv_max = 0;
    } else {
        rw.resv_max = maxmp3buf - frame_length;
        if rw.resv_max > resv_limit {
            rw.resv_max = resv_limit;
        }
    }

    let full_frame_bits = mean_bits * ro.mode_gr + rw.resv_size.min(rw.resv_max);

    debug_assert!(rw.resv_max % 8 == 0);
    debug_assert!(rw.resv_max >= 0);

    full_frame_bits
}

/// Returns `(targ_bits, extra_bits)`: the target number of bits to use for
/// one granule, and the amount extra available from the reservoir
/// (Mark Taylor 4/99).
///
/// Ported from `ResvMaxBits()` in reservoir.c.
pub fn resv_max_bits(rw: &RwQuant, mean_bits: i32) -> (i32, i32) {
    let add_bits;
    let mut targ_bits = mean_bits;

    // extra bits if the reservoir is almost full
    let full_fac = 9;
    if rw.resv_size > (rw.resv_max * full_fac) / 10 {
        add_bits = rw.resv_size - (rw.resv_max * full_fac) / 10;
        targ_bits += add_bits;
    } else {
        add_bits = 0;
        // build up reservoir. this builds the reservoir a little slower than
        // FhG. It could simple be mean_bits/15, but this was rigged to always
        // produce 100 (the old value) at 128kbs
        targ_bits = (targ_bits as f64 - 0.1 * mean_bits as f64) as i32;
    }

    // amount from the reservoir we are allowed to use. ISO says 6/10
    let mut extra_bits = if rw.resv_size < (rw.resv_max * 6) / 10 {
        rw.resv_size
    } else {
        (rw.resv_max * 6) / 10
    };
    extra_bits -= add_bits;

    if extra_bits < 0 {
        extra_bits = 0;
    }
    (targ_bits, extra_bits)
}

/// Called after a granule's bit allocation. Readjusts the size of the
/// reservoir to reflect the granule's usage.
///
/// Ported from `ResvAdjust()` in reservoir.c.
pub fn resv_adjust(ro: &Ro, rw: &mut RwQuant, gi: &GrInfo, mean_bits: i32) {
    rw.resv_size += (mean_bits / ro.channels_out) - gi.part2_3_length;
}

/// Called after all granules in a frame have been allocated. Makes sure that
/// the reservoir size is within limits, possibly by adding stuffing bits.
///
/// Ported from `ResvFrameEnd()` in reservoir.c.
pub fn resv_frame_end(ro: &Ro, rw: &mut RwQuant, l3_side: &mut IiiSideInfo, mean_bits: i32) {
    // just in case mean_bits is odd, this is necessary...
    if ro.channels_out == 2 && (mean_bits & 1) != 0 {
        rw.resv_size += 1;
    }

    let mut stuffing_bits = 0;
    l3_side.resv_drain_post = 0;
    l3_side.resv_drain_pre = 0;

    // we must be byte aligned
    let over_bits = rw.resv_size % 8;
    if over_bits != 0 {
        stuffing_bits += over_bits;
    }

    let over_bits = (rw.resv_size - stuffing_bits) - rw.resv_max;
    if over_bits > 0 {
        debug_assert!(over_bits % 8 == 0);
        stuffing_bits += over_bits;
    }

    // drain the rest into this frames ancillary data
    l3_side.resv_drain_post += stuffing_bits;
    rw.resv_size -= stuffing_bits;
}
