// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/float32.c).
//
// Copyright (C) 1999-2001 Erik de Castro Lopo <erikd@zip.com.au>
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as published by
// the Free Software Foundation; either version 2.1 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA.
//
// Ported to Rust by Kei Ishida in 2026.

//! 32-bit IEEE float to `short`.

use super::common::{Reader, SF_ENDIAN_BIG, SF_ENDIAN_LITTLE, SfPrivate, read_through_buffer};

// The function below is ported from file_io/libsnd/floatcast.h
// (FLOAT_TO_INT):
//
//   Copyright (C) 2001 Erik de Castro Lopo <erikd@zip.com.au>
//
//   This program is free software; you can redistribute it and/or modify
//   it under the terms of the GNU Lesser General Public License as published by
//   the Free Software Foundation; either version 2.1 of the License, or
//   (at your option) any later version.
//
//   This program is distributed in the hope that it will be useful,
//   but WITHOUT ANY WARRANTY; without even the implied warranty of
//   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//   GNU Lesser General Public License for more details.
//
//   You should have received a copy of the GNU Lesser General Public License
//   along with this program; if not, write to the Free Software
//   Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA.

/// A C `(int)` cast of a float as x86 SSE code performs it (`cvttss2si`):
/// NaN and values outside the `int` range give `INT_MIN`, where Rust's `as`
/// would saturate.
pub(crate) fn float_to_int(value: f32) -> i32 {
    if (-2_147_483_648.0..2_147_483_648.0).contains(&value) {
        value as i32
    } else {
        i32::MIN
    }
}

/// `float32_read_init` in `float32.c`.
///
/// `float32_get_capability` reports `FLOAT_CAN_RW_LE` on every x86 CPU, so
/// only the `host_read_f2s` cases of upstream's switch remain; the
/// `broken_read_f2s` path for CPUs without IEEE floats is not ported.
pub(crate) fn float32_read_init(psf: &mut SfPrivate) -> i32 {
    match psf.endian {
        SF_ENDIAN_LITTLE => {
            psf.fl32_endswap = false;
            psf.reader = Reader::Float32;
        }
        SF_ENDIAN_BIG => {
            psf.fl32_endswap = true;
            psf.reader = Reader::Float32;
        }
        _ => {}
    }
    0
}

/// `float32_read` in `float32.c`, for a little-endian CPU: rebuilds a float
/// from its bytes with integer and float arithmetic instead of
/// reinterpreting the bits.
pub(crate) fn float32_read(cptr: [u8; 4]) -> f32 {
    let negative = cptr[3] & 0x80;
    let mut exponent = (i32::from(cptr[3] & 0x7F) << 1) | i32::from(cptr[2] & 0x80 != 0);
    let mut mantissa =
        (i32::from(cptr[2] & 0x7F) << 16) | (i32::from(cptr[1]) << 8) | i32::from(cptr[0]);

    if exponent == 0 && mantissa == 0 {
        return 0.0;
    }

    mantissa |= 0x80_0000;
    exponent = if exponent != 0 { exponent - 127 } else { 0 };

    let mut fvalue = mantissa as f32 / 0x80_0000 as f32;

    if negative != 0 {
        fvalue *= -1.0;
    }

    // Upstream shifts an `int` by the exponent, which is undefined from 32
    // upwards; x86 masks the shift count to five bits, and so does
    // `wrapping_shl`.
    if exponent > 0 {
        fvalue *= 1i32.wrapping_shl(exponent as u32) as f32;
    } else if exponent < 0 {
        fvalue /= 1i32.wrapping_shl(exponent.unsigned_abs()) as f32;
    }

    fvalue
}

// The endswap_int_array part of the function below is ported from
// file_io/libsnd/common.c:
//
//   Copyright (C) 1999-2001 Erik de Castro Lopo <erikd@zip.com.au>
//
//   This program is free software; you can redistribute it and/or modify
//   it under the terms of the GNU Lesser General Public License as published by
//   the Free Software Foundation; either version 2.1 of the License, or
//   (at your option) any later version.
//
//   This program is distributed in the hope that it will be useful,
//   but WITHOUT ANY WARRANTY; without even the implied warranty of
//   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//   GNU Lesser General Public License for more details.
//
//   You should have received a copy of the GNU Lesser General Public License
//   along with this program; if not, write to the Free Software
//   Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA.

/// `host_read_f2s` with `f2s_array` in `float32.c`, and the
/// `endswap_int_array` of `common.c` it applies to big-endian data.
///
/// The scale factor is 32000, not 32768, and the float-to-short conversion
/// does not saturate: it keeps the low 16 bits of the `int` conversion.
pub(crate) fn host_read_f2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    let endswap = psf.fl32_endswap;
    read_through_buffer(psf, ptr, len, |b| {
        let bits = if endswap {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        };
        float_to_int(f32::from_bits(bits) * 32000.0) as i16
    })
}
