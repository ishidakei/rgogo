// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/wav_ms_adpcm.c).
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

//! Microsoft ADPCM in WAV files, decoder only.

use super::common::{Reader, SFE_MALLOC_FAILED, SFE_WAV_BAD_BLOCKALIGN, SfPrivate};
use super::wav::WavFmt;
use super::wav_ima_adpcm::BlockBuffer;

/// `AdaptationTable` in `wav_ms_adpcm.c`.
static ADAPTATION_TABLE: [i32; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

/// `AdaptCoeff1` in `wav_ms_adpcm.c`.
static ADAPT_COEFF1: [i32; 7] = [256, 512, 0, 192, 240, 460, 392];

/// `AdaptCoeff2` in `wav_ms_adpcm.c`.
static ADAPT_COEFF2: [i32; 7] = [0, -256, 0, 64, 0, -208, -232];

/// `MSADPCM_PRIVATE` in `wav_ms_adpcm.c`.
pub(crate) struct MsAdpcmPrivate {
    channels: u32,
    blocksize: u32,
    samplesperblock: u32,
    blocks: u32,
    blockcount: i32,
    samplecount: i32,
    buffer: BlockBuffer,
}

/// `wav_msadpcm_reader_init` in `wav_ms_adpcm.c`.
pub(crate) fn wav_msadpcm_reader_init(psf: &mut SfPrivate, fmt: &WavFmt) -> i32 {
    let blocksize = u32::from(fmt.blockalign);
    let channels = u32::from(fmt.channels);
    let samplesperblock = u32::from(fmt.samplesperblock);

    // sizeof (MSADPCM_PRIVATE) ends in a four-byte `dummydata` member, which
    // is where the block starts.
    let size = 4 + blocksize + 3 * channels * samplesperblock;
    let Some(buffer) = BlockBuffer::new(blocksize as usize, size as usize) else {
        return SFE_MALLOC_FAILED;
    };

    // Upstream divides by the block size without checking it and dies with a
    // division by zero.
    if blocksize == 0 {
        return SFE_WAV_BAD_BLOCKALIGN;
    }

    let datalength = psf.datalength as u32;
    let blocks = if datalength.is_multiple_of(blocksize) {
        datalength / blocksize
    } else {
        datalength / blocksize + 1
    };

    let mut pms = Box::new(MsAdpcmPrivate {
        channels,
        blocksize,
        samplesperblock,
        blocks,
        blockcount: 0,
        samplecount: 0,
        buffer,
    });

    // Unlike `blocks`, the sample count leaves a trailing partial block out.
    psf.sf.samples = (datalength / blocksize).wrapping_mul(samplesperblock);

    msadpcm_decode_block(psf, &mut pms);

    psf.reader = Reader::MsAdpcm(pms);

    0
}

/// `msadpcm_decode_block` in `wav_ms_adpcm.c`.
fn msadpcm_decode_block(psf: &mut SfPrivate, pms: &mut MsAdpcmPrivate) {
    let channels = pms.channels as usize;
    let mut bpred = [0usize; 2];
    let mut chan_idelta = [0i16; 2];

    pms.blockcount = pms.blockcount.wrapping_add(1);
    pms.samplecount = 0;

    if pms.blockcount as u32 > pms.blocks {
        // Upstream passes a sample count where memset wants bytes, so only
        // half of the samples are cleared.
        pms.buffer
            .clear_sample_bytes(pms.samplesperblock as usize * channels);
        return;
    }

    pms.buffer.fread_block(psf);

    // Read the block header.
    let buf = &mut pms.buffer;
    let word = |buf: &BlockBuffer, at: usize| (buf.block(at) | (buf.block(at + 1) << 8)) as i16;
    let mut blockindex;
    if channels == 1 {
        bpred[0] = buf.block(0) as usize;

        chan_idelta[0] = word(buf, 1);
        chan_idelta[1] = 0;

        let sample1 = word(buf, 3);
        buf.set_sample(1, sample1);
        let sample0 = word(buf, 5);
        buf.set_sample(0, sample0);
        blockindex = 7;
    } else {
        bpred[0] = buf.block(0) as usize;
        bpred[1] = buf.block(1) as usize;

        chan_idelta[0] = word(buf, 2);
        chan_idelta[1] = word(buf, 4);

        let sample = word(buf, 6);
        buf.set_sample(2, sample);
        let sample = word(buf, 8);
        buf.set_sample(3, sample);

        let sample = word(buf, 10);
        buf.set_sample(0, sample);
        let sample = word(buf, 12);
        buf.set_sample(1, sample);

        blockindex = 14;
    }

    // Pull apart the packed 4 bit samples and store them in their correct
    // sample positions.
    let mut sampleindex = 2 * channels;
    while blockindex < pms.blocksize as usize {
        let bytecode = buf.block(blockindex);
        blockindex += 1;
        buf.set_sample(sampleindex, ((bytecode >> 4) & 0x0F) as i16);
        sampleindex += 1;
        buf.set_sample(sampleindex, (bytecode & 0x0F) as i16);
        sampleindex += 1;
    }

    // Decode the encoded 4 bit samples.
    for k in (2 * channels)..(pms.samplesperblock as usize * channels) {
        let chan = if channels > 1 { k % 2 } else { 0 };

        let mut bytecode = i32::from(buf.sample(k) & 0xF);

        // Compute next Adaptive Scale Factor (ASF).
        let idelta = i32::from(chan_idelta[chan]);
        chan_idelta[chan] = ((ADAPTATION_TABLE[bytecode as usize] * idelta) >> 8) as i16;
        if chan_idelta[chan] < 16 {
            chan_idelta[chan] = 16;
        }
        if bytecode & 0x8 != 0 {
            bytecode -= 0x10;
        }

        // A block predictor above 6 indexes past the coefficient tables in
        // upstream and picks up whatever follows them; zero is used here.
        let coeff1 = ADAPT_COEFF1.get(bpred[chan]).copied().unwrap_or(0);
        let coeff2 = ADAPT_COEFF2.get(bpred[chan]).copied().unwrap_or(0);

        let predict = ((i32::from(buf.sample(k - channels)) * coeff1)
            + (i32::from(buf.sample(k - 2 * channels)) * coeff2))
            >> 8;
        let current = (bytecode * idelta + predict).clamp(-32768, 32767);

        buf.set_sample(k, current as i16);
    }
}

/// `msadpcm_read_s` and `msadpcm_read` in `wav_ms_adpcm.c`.
pub(crate) fn msadpcm_read_s(
    psf: &mut SfPrivate,
    pms: &mut MsAdpcmPrivate,
    ptr: &mut [i16],
    len: i32,
) -> i32 {
    let len = len.clamp(0, ptr.len().min(i32::MAX as usize) as i32);
    let mut total = 0;
    let mut index = 0i32;

    while index < len {
        if pms.blockcount as u32 >= pms.blocks && pms.samplecount as u32 >= pms.samplesperblock {
            ptr[index as usize..len as usize].fill(0);
            return total;
        }

        if pms.samplecount as u32 >= pms.samplesperblock {
            msadpcm_decode_block(psf, pms);
        }

        let available = pms
            .samplesperblock
            .wrapping_sub(pms.samplecount as u32)
            .wrapping_mul(pms.channels) as i32;
        let count = if len - index > available {
            available
        } else {
            len - index
        };
        if count <= 0 {
            // Only possible with zero samples per block, which
            // `sf_open_read` rejects before any read.
            return total;
        }

        let first = (pms.samplecount as u32).wrapping_mul(pms.channels) as usize;
        for k in 0..count as usize {
            ptr[index as usize + k] = pms.buffer.sample(first + k);
        }
        index += count;
        pms.samplecount += (count as u32 / pms.channels) as i32;
        total = index;
    }

    total
}
