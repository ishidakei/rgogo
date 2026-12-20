// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/wav_gsm610.c).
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

//! GSM 6.10 in WAV files, decoder only.

use super::common::{Reader, SfPrivate};
use super::gsm610::{GsmState, gsm_decode};

const GSM610_BLOCKSIZE: usize = 65;
const GSM610_SAMPLES: usize = 320;

/// `GSM610_PRIVATE` in `wav_gsm610.c`.
pub(crate) struct Gsm610Private {
    blocks: u32,
    blockcount: i32,
    samplecount: i32,
    block: [u8; GSM610_BLOCKSIZE],
    samples: [i16; GSM610_SAMPLES],
    gsm_data: GsmState,
}

/// `wav_gsm610_reader_init` in `wav_gsm610.c`.
pub(crate) fn wav_gsm610_reader_init(psf: &mut SfPrivate) -> i32 {
    psf.sf.seekable = 0;

    let mut pgsm610 = Box::new(Gsm610Private {
        blocks: 0,
        blockcount: 0,
        samplecount: 0,
        block: [0; GSM610_BLOCKSIZE],
        samples: [0; GSM610_SAMPLES],
        gsm_data: GsmState::new(),
    });

    // A truncated data chunk still counts its partial last block.
    if psf.datalength % GSM610_BLOCKSIZE as i32 != 0 {
        pgsm610.blocks = (psf.datalength / GSM610_BLOCKSIZE as i32).wrapping_add(1) as u32;
    } else {
        pgsm610.blocks = (psf.datalength / GSM610_BLOCKSIZE as i32) as u32;
    }

    psf.sf.samples = (GSM610_SAMPLES as u32).wrapping_mul(pgsm610.blocks);

    // Read first block.
    wav_gsm610_read_block(psf, &mut pgsm610);

    psf.reader = Reader::Gsm610(pgsm610);

    0
}

/// `wav_gsm610_read_block` in `wav_gsm610.c`.
fn wav_gsm610_read_block(psf: &mut SfPrivate, pgsm610: &mut Gsm610Private) {
    pgsm610.blockcount = pgsm610.blockcount.wrapping_add(1);
    pgsm610.samplecount = 0;

    if pgsm610.blockcount as u32 > pgsm610.blocks {
        pgsm610.samples.fill(0);
        return;
    }

    // A short read leaves the rest of the previous block in place, and it
    // is decoded again.
    psf.file.fread(&mut pgsm610.block);

    let (first, second) = pgsm610.samples.split_at_mut(GSM610_SAMPLES / 2);
    if let (Ok(first), Ok(second)) = (first.try_into(), second.try_into()) {
        let half = GSM610_BLOCKSIZE.div_ceil(2);
        gsm_decode(&mut pgsm610.gsm_data, &pgsm610.block[..half], first);
        gsm_decode(&mut pgsm610.gsm_data, &pgsm610.block[half..], second);
    }
}

/// `wav_gsm610_read_s` and `wav_gsm610_read` in `wav_gsm610.c`.
pub(crate) fn wav_gsm610_read_s(
    psf: &mut SfPrivate,
    pgsm610: &mut Gsm610Private,
    ptr: &mut [i16],
    len: i32,
) -> i32 {
    let len = len.clamp(0, ptr.len().min(i32::MAX as usize) as i32);
    let mut total = 0;
    let mut index = 0i32;

    while index < len {
        if pgsm610.blockcount as u32 >= pgsm610.blocks
            && pgsm610.samplecount >= GSM610_SAMPLES as i32
        {
            ptr[index as usize..len as usize].fill(0);
            return total;
        }

        if pgsm610.samplecount >= GSM610_SAMPLES as i32 {
            wav_gsm610_read_block(psf, pgsm610);
        }

        let available = GSM610_SAMPLES as i32 - pgsm610.samplecount;
        let count = if len - index > available {
            available
        } else {
            len - index
        };

        let first = pgsm610.samplecount as usize;
        ptr[index as usize..(index + count) as usize]
            .copy_from_slice(&pgsm610.samples[first..first + count as usize]);
        index += count;
        pgsm610.samplecount += count;
        total = index;
    }

    total
}
