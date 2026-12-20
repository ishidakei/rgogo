// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/au_g72x.c).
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

//! G.721 and G.723 (24 kbps) ADPCM in AU files, decoder only.

use super::common::{Reader, SfPrivate};
pub(crate) use super::g72x::G72xData;
use super::g72x::{
    G721_32_BITS_PER_SAMPLE, G721_32_BYTES_PER_BLOCK, G723_24_BITS_PER_SAMPLE,
    G723_24_BYTES_PER_BLOCK, g72x_decode_block, g72x_reader_init,
};

// The two constants below are ported from file_io/libsnd/au.h:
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

/// `AU_H_G721_32` in `au.h`.
pub(crate) const AU_H_G721_32: i32 = 200;
/// `AU_H_G723_24` in `au.h`.
pub(crate) const AU_H_G723_24: i32 = 201;

/// `au_g72x_reader_init` in `au_g72x.c`.
pub(crate) fn au_g72x_reader_init(psf: &mut SfPrivate, codec: i32) -> i32 {
    psf.sf.seekable = 0;

    let (bitspersample, bytesperblock) = match codec {
        AU_H_G721_32 => (G721_32_BITS_PER_SAMPLE, G721_32_BYTES_PER_BLOCK),
        AU_H_G723_24 => (G723_24_BITS_PER_SAMPLE, G723_24_BYTES_PER_BLOCK),
        _ => return 0,
    };
    let Some(pg72x) = g72x_reader_init(bitspersample) else {
        return 0;
    };
    let mut pg72x = Box::new(pg72x);
    pg72x.bytesperblock = bytesperblock;

    if psf.datalength % pg72x.blocksize != 0 {
        pg72x.blocks = (psf.datalength / pg72x.blocksize).wrapping_add(1);
    } else {
        pg72x.blocks = psf.datalength / pg72x.blocksize;
    }

    psf.sf.samples = (8i32.wrapping_mul(psf.datalength) / bitspersample) as u32;

    psf.blockwidth = 1;
    psf.bytewidth = 1;

    au_g72x_read_block(psf, &mut pg72x);

    psf.reader = Reader::G72x(pg72x);

    0
}

/// `au_g72x_read_block` in `au_g72x.c`.
fn au_g72x_read_block(psf: &mut SfPrivate, pg72x: &mut G72xData) {
    pg72x.blockcount = pg72x.blockcount.wrapping_add(1);
    pg72x.samplecount = 0;

    // Upstream tests `samplecount > blocksize` here, which the assignment
    // above makes false; no block is ever replaced by silence.

    let wanted = (pg72x.bytesperblock.max(0) as usize).min(pg72x.block.len());
    let k = psf.file.fread(&mut pg72x.block[..wanted]);

    // The block size becomes the size of this read, so after a short read
    // only that many bytes (and one more) are decoded.
    pg72x.blocksize = k as i32;
    g72x_decode_block(pg72x);
}

/// `au_g72x_read_s` and `au_g72x_read` in `au_g72x.c`.
pub(crate) fn au_g72x_read_s(
    psf: &mut SfPrivate,
    pg72x: &mut G72xData,
    ptr: &mut [i16],
    len: i32,
) -> i32 {
    let len = len.clamp(0, ptr.len().min(i32::MAX as usize) as i32);
    let mut total = 0;
    let mut index = 0i32;

    while index < len {
        if pg72x.blockcount >= pg72x.blocks && pg72x.samplecount >= pg72x.samplesperblock {
            ptr[index as usize..len as usize].fill(0);
            return total;
        }

        if pg72x.samplecount >= pg72x.samplesperblock {
            au_g72x_read_block(psf, pg72x);
        }

        let available = pg72x.samplesperblock - pg72x.samplecount;
        let count = if len - index > available {
            available
        } else {
            len - index
        };

        let first = pg72x.samplecount as usize;
        ptr[index as usize..(index + count) as usize]
            .copy_from_slice(&pg72x.samples[first..first + count as usize]);
        index += count;
        pg72x.samplecount += count;
        total = index;
    }

    total
}
