// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/paf.c).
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

//! Ensoniq PARIS (PAF) header parser and its 24-bit block format.

use super::common::{
    Reader, SF_BUFFER_LEN, SF_ENDIAN_BIG, SF_ENDIAN_LITTLE, SFE_BAD_SF_INFO, SFE_MALLOC_FAILED,
    SFE_PAF_NO_MARKER, SFE_PAF_SHORT_HEADER, SFE_PAF_UNKNOWN_FORMAT, SFE_PAF_VERSION, SfPrivate,
    bitwidth2bytes, make_marker,
};
use super::pcm::pcm_read_init;
use super::{SF_FORMAT_PAF, SF_FORMAT_PCM_BE, SF_FORMAT_PCM_LE};

const FAP_MARKER: u32 = make_marker(b'f', b'a', b'p', b' ');
const PAF_MARKER: u32 = make_marker(b' ', b'p', b'a', b'f');

const PAF_HEADER_LENGTH: i32 = 2048;

/// `sizeof (PAF24_PRIVATE)` on upstream's 32-bit targets.
const SIZEOF_PAF24_PRIVATE: u64 = 40;

/// `PAF24_PRIVATE` in `paf.c`.
pub(crate) struct Paf24Private {
    blocks: u32,
    channels: u32,
    samplesperblock: u32,
    blockcount: u32,
    samplecount: u32,
    /// `blocksize` bytes: 32 for each channel.
    block: Vec<u8>,
    samples: Vec<i32>,
}

/// `paf_open_read` in `paf.c`.
pub(crate) fn paf_open_read(psf: &mut SfPrivate) -> i32 {
    psf.seek_set(0);
    let marker = psf.read_marker();

    // PAF_FMT: version, endianness, samplerate, format, channels, source.
    let mut paf_fmt = [0u32; 6];
    if marker == PAF_MARKER {
        for field in &mut paf_fmt {
            *field = psf.read_be32();
        }
    } else if marker == FAP_MARKER {
        for field in &mut paf_fmt {
            *field = psf.read_le32();
        }
    } else {
        return SFE_PAF_NO_MARKER;
    }
    let [version, endianness, samplerate, format, channels, _source] = paf_fmt;

    if version != 0 {
        return SFE_PAF_VERSION;
    }

    if psf.filelength < PAF_HEADER_LENGTH {
        return SFE_PAF_SHORT_HEADER;
    }

    psf.dataoffset = PAF_HEADER_LENGTH;
    psf.datalength = psf.filelength.wrapping_sub(psf.dataoffset);

    psf.current = 0;
    psf.endian = if endianness != 0 {
        SF_ENDIAN_LITTLE
    } else {
        SF_ENDIAN_BIG
    };

    psf.seek_set(psf.dataoffset);

    psf.sf.samplerate = samplerate;
    psf.sf.channels = channels;

    // Only fill in type major.
    psf.sf.format = SF_FORMAT_PAF;

    psf.sf.sections = 1;

    let subformat = if endianness != 0 {
        SF_FORMAT_PCM_LE
    } else {
        SF_FORMAT_PCM_BE
    };

    match format {
        // 16 bit linear PCM
        0 => {
            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);

            psf.sf.format |= subformat;

            let error = pcm_read_init(psf);
            if error != 0 {
                return error;
            }

            psf.blockwidth = psf.bytewidth.wrapping_mul(psf.sf.channels);

            if let Some(samples) = (psf.datalength as u32).checked_div(psf.blockwidth) {
                psf.sf.samples = samples;
            }
        }

        // 24 bit linear PCM
        1 => {
            psf.sf.pcmbitwidth = 24;
            psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);

            psf.sf.format |= subformat;

            let error = paf24_reader_init(psf);
            if error != 0 {
                return error;
            }

            psf.blockwidth = psf.bytewidth.wrapping_mul(psf.sf.channels);
            // paf24_reader_init has made sure the divisor is not zero.
            psf.sf.samples = (10i32.wrapping_mul(psf.datalength) as u32)
                .checked_div(32u32.wrapping_mul(psf.sf.channels))
                .unwrap_or(0);
        }

        _ => return SFE_PAF_UNKNOWN_FORMAT,
    }

    0
}

/// `paf24_reader_init` in `paf.c`.
///
/// For a mono file, 10 samples of 3 bytes each are packed into a 32 byte
/// block, whose 8 ints are endian swapped (as ints) if necessary. With more
/// channels each channel has such a block and the blocks follow one another
/// on disk.
fn paf24_reader_init(psf: &mut SfPrivate) -> i32 {
    let channels = psf.sf.channels;
    let blocksize = 32u32.wrapping_mul(channels);

    // Upstream divides by the block size, which is zero for a header with
    // no channels (or with a multiple of 2^27), and dies with a division by
    // zero.
    if blocksize == 0 {
        return SFE_BAD_SF_INFO;
    }

    // The allocation size is computed in 32 bits upstream. Where that
    // wraps, upstream overruns the short allocation; such a size, or one a
    // 32-bit process could not get, is treated as a failed malloc.
    let paf24size = SIZEOF_PAF24_PRIVATE + u64::from(channels) * (32 + 10 * 4);
    if paf24size > i32::MAX as u64 {
        return SFE_MALLOC_FAILED;
    }
    // `paf24_read_s` never touches the samples of a frame that is wider
    // than upstream's conversion buffer, so the storage for them (up to two
    // gigabytes, on the word of a header field) is not allocated; only the
    // first block read's effect on the file position is kept.
    let unreadable = u64::from(channels) * 3 > SF_BUFFER_LEN as u64;
    let (block_len, samples_len) = if unreadable {
        (0, 0)
    } else {
        (32 * channels as usize, 10 * channels as usize)
    };
    let mut block = Vec::new();
    let mut samples = Vec::new();
    if block.try_reserve_exact(block_len).is_err()
        || samples.try_reserve_exact(samples_len).is_err()
    {
        return SFE_MALLOC_FAILED;
    }
    block.resize(block_len, 0u8);
    samples.resize(samples_len, 0i32);

    let datalength = psf.datalength as u32;
    let blocks = if datalength.is_multiple_of(blocksize) {
        datalength / blocksize
    } else {
        datalength / blocksize + 1
    };

    let mut ppaf24 = Box::new(Paf24Private {
        blocks,
        channels,
        samplesperblock: 10,
        blockcount: 0,
        samplecount: 0,
        block,
        samples,
    });

    psf.sf.samples = ppaf24.samplesperblock.wrapping_mul(ppaf24.blocks);

    // Read first block.
    if unreadable {
        if blocks > 0 {
            psf.file.skip_read(u64::from(blocksize));
        }
    } else {
        paf24_read_block(psf, &mut ppaf24);
    }

    psf.reader = Reader::Paf24(ppaf24);

    0
}

/// `paf24_read_block` in `paf.c`.
fn paf24_read_block(psf: &mut SfPrivate, ppaf24: &mut Paf24Private) {
    ppaf24.blockcount = ppaf24.blockcount.wrapping_add(1);
    ppaf24.samplecount = 0;

    if ppaf24.blockcount > ppaf24.blocks {
        // Upstream passes a sample count where memset wants bytes, so only
        // the first quarter of the ints is cleared.
        let bytes = (ppaf24.samplesperblock as usize) * (ppaf24.channels as usize);
        for (index, sample) in ppaf24.samples.iter_mut().enumerate() {
            let cleared = bytes.saturating_sub(index * 4).min(4);
            if cleared == 0 {
                break;
            }
            *sample &= !(u32::MAX >> (32 - 8 * cleared)) as i32;
        }
        return;
    }

    // Read the block. A short read keeps the tail of the previous block.
    psf.file.fread(&mut ppaf24.block);

    // Do endian swapping if necessary. The swap is done in place, so stale
    // bytes kept by a short read are swapped once more.
    if psf.endian == SF_ENDIAN_BIG {
        for word in ppaf24.block.chunks_exact_mut(4) {
            word.reverse();
        }
    }

    // Unpack block.
    let channels = ppaf24.channels as usize;
    for (k, sample) in ppaf24.samples.iter_mut().enumerate() {
        let channel = k % channels;
        let at = 32 * channel + 3 * (k / channels);
        let cptr = &ppaf24.block[at..at + 3];
        let newsample =
            (i32::from(cptr[0]) << 8) | (i32::from(cptr[1]) << 16) | (i32::from(cptr[2]) << 24);
        *sample = newsample / 256;
    }
}

/// `paf24_read_s` and `paf24_read` in `paf.c`.
///
/// Upstream goes through `psf->buffer` in pieces of `bufferlen` ints, a
/// length it computes too large for more than one channel: a stereo read
/// of more than 1024 items overruns the buffer into the rest of
/// `SF_PRIVATE` (from 1857 items on it reaches the members the next call
/// depends on). Here the samples are converted directly, which gives what
/// upstream returns as long as its buffer holds.
pub(crate) fn paf24_read_s(
    psf: &mut SfPrivate,
    ppaf24: &mut Paf24Private,
    ptr: &mut [i16],
    len: i32,
) -> i32 {
    // bufferlen: zero when one block of samples is wider than the buffer,
    // in which case upstream never leaves its loop.
    if psf.blockwidth == 0 || SF_BUFFER_LEN as u32 / psf.blockwidth == 0 {
        return 0;
    }

    let len = len.clamp(0, ptr.len().min(i32::MAX as usize) as i32);
    let mut total = 0;
    let mut index = 0i32;

    while index < len {
        if ppaf24.blockcount >= ppaf24.blocks && ppaf24.samplecount >= ppaf24.samplesperblock {
            ptr[index as usize..len as usize].fill(0);
            return total;
        }

        if ppaf24.samplecount >= ppaf24.samplesperblock {
            paf24_read_block(psf, ppaf24);
        }

        let available = ppaf24
            .samplesperblock
            .wrapping_sub(ppaf24.samplecount)
            .wrapping_mul(ppaf24.channels) as i32;
        let count = if len - index > available {
            available
        } else {
            len - index
        };
        if count <= 0 {
            return total;
        }

        let first = (ppaf24.samplecount as usize) * (ppaf24.channels as usize);
        for (dst, &src) in ptr[index as usize..(index + count) as usize]
            .iter_mut()
            .zip(&ppaf24.samples[first..])
        {
            *dst = (src / 256) as i16;
        }
        index += count;
        ppaf24.samplecount += count as u32 / ppaf24.channels;
        total = index;
    }

    total
}
