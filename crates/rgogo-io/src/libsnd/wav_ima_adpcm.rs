// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/wav_ima_adpcm.c).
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

//! IMA ADPCM in WAV files, decoder only.

use super::common::{Reader, SFE_MALLOC_FAILED, SFE_WAV_BAD_BLOCKALIGN, SfPrivate};
use super::wav::WavFmt;

/// `ima_index_adjust` in `wav_ima_adpcm.c`.
static IMA_INDEX_ADJUST: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// `ima_step_size` in `wav_ima_adpcm.c`.
static IMA_STEP_SIZE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

/// The block and sample storage that the ADPCM readers of upstream allocate
/// in one piece behind their private struct: `block` bytes first, then the
/// decoded `short`s. A file whose header understates the block layout makes
/// upstream index past either part; inside the allocation that reads or
/// overwrites the neighbouring part, which this type reproduces, and beyond
/// it (undefined in C) reads give zero and writes are dropped.
pub(crate) struct BlockBuffer {
    data: Vec<u8>,
    blocksize: usize,
}

impl BlockBuffer {
    /// Allocates `size` zeroed bytes with the sample area starting at
    /// `blocksize`. Returns `None` where upstream's `malloc` would fail.
    pub(crate) fn new(blocksize: usize, size: usize) -> Option<BlockBuffer> {
        let mut data = Vec::new();
        data.try_reserve_exact(size).ok()?;
        data.resize(size, 0);
        Some(BlockBuffer { data, blocksize })
    }

    /// Reads up to `blocksize` bytes of the file into the block area and
    /// returns the count; a short read keeps the tail of the previous block.
    pub(crate) fn fread_block(&mut self, psf: &mut SfPrivate) -> usize {
        let end = self.blocksize.min(self.data.len());
        psf.file.fread(&mut self.data[..end])
    }

    /// `block [index]`.
    pub(crate) fn block(&self, index: usize) -> i32 {
        self.data.get(index).copied().map_or(0, i32::from)
    }

    /// `samples [index]`.
    pub(crate) fn sample(&self, index: usize) -> i16 {
        let at = self.blocksize + 2 * index;
        match self.data.get(at..at + 2) {
            Some(bytes) => i16::from_le_bytes([bytes[0], bytes[1]]),
            None => 0,
        }
    }

    /// `samples [index] = value`.
    pub(crate) fn set_sample(&mut self, index: usize, value: i16) {
        let at = self.blocksize + 2 * index;
        if let Some(bytes) = self.data.get_mut(at..at + 2) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
    }

    /// `memset (samples, 0, bytes)`.
    pub(crate) fn clear_sample_bytes(&mut self, bytes: usize) {
        let start = self.blocksize.min(self.data.len());
        let end = start.saturating_add(bytes).min(self.data.len());
        self.data[start..end].fill(0);
    }
}

/// `IMA_ADPCM_PRIVATE` in `wav_ima_adpcm.c`.
pub(crate) struct ImaAdpcmPrivate {
    channels: u32,
    blocksize: u32,
    samplesperblock: u32,
    blocks: u32,
    blockcount: i32,
    samplecount: i32,
    buffer: BlockBuffer,
}

/// `wav_ima_reader_init` and `ima_reader_init` in `wav_ima_adpcm.c`.
pub(crate) fn wav_ima_reader_init(psf: &mut SfPrivate, fmt: &WavFmt) -> i32 {
    let blocksize = u32::from(fmt.blockalign);
    let channels = u32::from(fmt.channels);
    let samplesperblock = u32::from(fmt.samplesperblock);

    // sizeof (IMA_ADPCM_PRIVATE) ends in a four-byte `data` member, which is
    // where the block starts.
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

    let mut pima = Box::new(ImaAdpcmPrivate {
        channels,
        blocksize,
        samplesperblock,
        blocks,
        blockcount: 0,
        samplecount: 0,
        buffer,
    });

    psf.sf.samples = samplesperblock.wrapping_mul(blocks);

    ima_read_block(psf, &mut pima);

    psf.reader = Reader::ImaAdpcm(pima);

    0
}

/// `ima_read_block` in `wav_ima_adpcm.c`.
fn ima_read_block(psf: &mut SfPrivate, pima: &mut ImaAdpcmPrivate) {
    let channels = pima.channels as usize;
    let mut stepindex = [0i16; 2];

    pima.blockcount = pima.blockcount.wrapping_add(1);
    pima.samplecount = 0;

    if pima.blockcount as u32 > pima.blocks {
        pima.buffer
            .clear_sample_bytes(pima.samplesperblock as usize * channels * 2);
        return;
    }

    pima.buffer.fread_block(psf);

    // Read the block header.
    for (chan, index) in stepindex.iter_mut().enumerate().take(channels) {
        let mut current = pima.buffer.block(chan * 4) | (pima.buffer.block(chan * 4 + 1) << 8);
        if current & 0x8000 != 0 {
            current -= 0x10000;
        }

        *index = (pima.buffer.block(chan * 4 + 2) as i16).min(88);

        pima.buffer.set_sample(chan, current as i16);
    }

    // Pull apart the packed 4 bit samples and store them in their correct
    // sample positions.
    let mut blockindex = 4 * channels;
    let mut indexstart = channels;
    while blockindex < pima.blocksize as usize {
        for chan in 0..channels {
            let mut index = indexstart + chan;
            for _ in 0..4 {
                let bytecode = pima.buffer.block(blockindex);
                blockindex += 1;
                pima.buffer.set_sample(index, (bytecode & 0x0F) as i16);
                index += channels;
                pima.buffer
                    .set_sample(index, ((bytecode >> 4) & 0x0F) as i16);
                index += channels;
            }
        }
        indexstart += 8 * channels;
    }

    // Decode the encoded 4 bit samples.
    for k in channels..(pima.samplesperblock as usize * channels) {
        let chan = if channels > 1 { k % 2 } else { 0 };

        let bytecode = i32::from(pima.buffer.sample(k) & 0xF);

        let step = IMA_STEP_SIZE[stepindex[chan] as usize];
        let mut current = i32::from(pima.buffer.sample(k - channels));

        let mut diff = step >> 3;
        if bytecode & 1 != 0 {
            diff += step >> 2;
        }
        if bytecode & 2 != 0 {
            diff += step >> 1;
        }
        if bytecode & 4 != 0 {
            diff += step;
        }
        if bytecode & 8 != 0 {
            diff = -diff;
        }

        current = (current + diff).clamp(-32768, 32767);

        stepindex[chan] =
            (i32::from(stepindex[chan]) + IMA_INDEX_ADJUST[bytecode as usize]).clamp(0, 88) as i16;

        pima.buffer.set_sample(k, current as i16);
    }
}

/// `ima_read_s` and `ima_read` in `wav_ima_adpcm.c`.
pub(crate) fn ima_read_s(
    psf: &mut SfPrivate,
    pima: &mut ImaAdpcmPrivate,
    ptr: &mut [i16],
    len: i32,
) -> i32 {
    let len = len.clamp(0, ptr.len().min(i32::MAX as usize) as i32);
    let mut total = 0;
    let mut index = 0i32;

    while index < len {
        if pima.blockcount as u32 >= pima.blocks && pima.samplecount as u32 >= pima.samplesperblock
        {
            ptr[index as usize..len as usize].fill(0);
            return total;
        }

        if pima.samplecount as u32 >= pima.samplesperblock {
            ima_read_block(psf, pima);
        }

        let available = pima
            .samplesperblock
            .wrapping_sub(pima.samplecount as u32)
            .wrapping_mul(pima.channels) as i32;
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

        let first = (pima.samplecount as u32).wrapping_mul(pima.channels) as usize;
        for k in 0..count as usize {
            ptr[index as usize + k] = pima.buffer.sample(first + k);
        }
        index += count;
        pima.samplecount += (count as u32 / pima.channels) as i32;
        total = index;
    }

    total
}
