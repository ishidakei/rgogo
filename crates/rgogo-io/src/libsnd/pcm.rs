// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/pcm.c).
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

//! Linear PCM in 8, 16, 24 and 32 bits to `short`.

use super::common::{
    Reader, SF_CHARS_SIGNED, SF_CHARS_UNSIGNED, SF_ENDIAN_BIG, SF_ENDIAN_LITTLE, SFE_UNIMPLEMENTED,
    SfPrivate, read_through_buffer,
};

/// `pcm_read_init` in `pcm.c`.
pub(crate) fn pcm_read_init(psf: &mut SfPrivate) -> i32 {
    if psf.bytewidth == 1 && psf.chars == SF_CHARS_SIGNED {
        psf.reader = Reader::PcmSc;
        return 0;
    } else if psf.bytewidth == 1 && psf.chars == SF_CHARS_UNSIGNED {
        psf.reader = Reader::PcmUc;
        return 0;
    }

    psf.reader = match (psf.bytewidth, psf.endian) {
        (2, SF_ENDIAN_BIG) => Reader::PcmBes,
        (3, SF_ENDIAN_BIG) => Reader::PcmBet,
        (4, SF_ENDIAN_BIG) => Reader::PcmBei,
        (2, SF_ENDIAN_LITTLE) => Reader::PcmLes,
        (3, SF_ENDIAN_LITTLE) => Reader::PcmLet,
        (4, SF_ENDIAN_LITTLE) => Reader::PcmLei,
        _ => return SFE_UNIMPLEMENTED,
    };

    0
}

/// `pcm_read_sc2s` with `sc2s_array` in `pcm.c`.
pub(crate) fn pcm_read_sc2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    read_through_buffer(psf, ptr, len, |b| i16::from(b[0] as i8))
}

/// `pcm_read_uc2s` with `uc2s_array` in `pcm.c`.
pub(crate) fn pcm_read_uc2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    read_through_buffer(psf, ptr, len, |b| (i16::from(b[0]) - 128) % 256)
}

/// `fread (ptr, 1, len * sizeof (short), psf->file)` as `pcm_read_bes2s` and
/// `pcm_read_les2s` call it: the file bytes land directly in the caller's
/// array of little-endian shorts. Returns the number of bytes read.
fn fread_shorts(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    let items = usize::try_from(len).unwrap_or(0).min(ptr.len());
    let mut bytes = [0u8; 4096];
    let mut done = 0usize;
    while done < items {
        let chunk = (items - done).min(bytes.len() / 2);
        let got = psf.file.fread(&mut bytes[..chunk * 2]);
        for (dst, src) in ptr[done..done + got / 2]
            .iter_mut()
            .zip(bytes.chunks_exact(2))
        {
            *dst = i16::from_le_bytes([src[0], src[1]]);
        }
        if got % 2 == 1 {
            // An odd trailing byte replaces only the first (low) byte of the
            // next short.
            let dst = &mut ptr[done + got / 2];
            *dst = ((*dst as u16 & 0xFF00) | u16::from(bytes[got - 1])) as i16;
        }
        if got < chunk * 2 {
            return (done * 2 + got) as i32;
        }
        done += chunk;
    }
    (done * 2) as i32
}

// The endswap_short_array part of the function below is ported from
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

/// `pcm_read_bes2s` in `pcm.c`, with `endswap_short_array` of `common.c`.
pub(crate) fn pcm_read_bes2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    let total = fread_shorts(psf, ptr, len) as u32;
    // The whole request is swapped, including the part a short read left
    // untouched.
    let items = usize::try_from(len).unwrap_or(0).min(ptr.len());
    for sample in &mut ptr[..items] {
        *sample = sample.swap_bytes();
    }
    (total / psf.bytewidth.max(1)) as i32
}

/// `pcm_read_les2s` in `pcm.c`.
pub(crate) fn pcm_read_les2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    let total = fread_shorts(psf, ptr, len) as u32;
    (total / psf.bytewidth.max(1)) as i32
}

/// `pcm_read_bet2s` with `bet2s_array` in `pcm.c`.
///
/// `bet2s_array` assembles the sample in host order and then applies
/// `BE2H_INT` to it as well, so on a little-endian CPU the result is just
/// the least significant of the three bytes. Kept as upstream has it.
pub(crate) fn pcm_read_bet2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    read_through_buffer(psf, ptr, len, |b| {
        let value = (i32::from(b[0]) << 24)
            .wrapping_add(i32::from(b[1]) << 16)
            .wrapping_add(i32::from(b[2]) << 8);
        (value.swap_bytes() >> 16) as i16
    })
}

/// `pcm_read_let2s` with `let2s_array` in `pcm.c`.
pub(crate) fn pcm_read_let2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    read_through_buffer(psf, ptr, len, |b| {
        let value = (i32::from(b[0]) << 8)
            .wrapping_add(i32::from(b[1]) << 16)
            .wrapping_add(i32::from(b[2]) << 24);
        (value >> 16) as i16
    })
}

/// `pcm_read_bei2s` with `bei2s_array` in `pcm.c`.
pub(crate) fn pcm_read_bei2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    read_through_buffer(psf, ptr, len, |b| {
        (i32::from_be_bytes([b[0], b[1], b[2], b[3]]) >> 16) as i16
    })
}

/// `pcm_read_lei2s` with `lei2s_array` in `pcm.c`.
pub(crate) fn pcm_read_lei2s(psf: &mut SfPrivate, ptr: &mut [i16], len: i32) -> i32 {
    read_through_buffer(psf, ptr, len, |b| {
        (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) >> 16) as i16
    })
}
