// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/aiff.c).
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

//! AIFF / AIFC header parser.

use super::common::{
    ChunkLoopPasses, SF_BUFFER_LEN, SF_CHARS_SIGNED, SF_ENDIAN_BIG, SF_ENDIAN_LITTLE,
    SFE_AIFF_AIFF_NO_FORM, SFE_AIFF_COMM_NO_FORM, SFE_AIFF_NO_DATA, SFE_AIFF_NO_FORM,
    SFE_AIFF_PEAK_B4_COMM, SFE_AIFF_SSND_NO_COMM, SFE_AIFF_UNKNOWN_CHUNK, SFE_INTERNAL,
    SFE_UNIMPLEMENTED, SFE_WAV_BAD_PEAK, SfPrivate, bitwidth2bytes, make_marker,
    marker_is_printable,
};
use super::float32::float32_read_init;
use super::pcm::pcm_read_init;
use super::wav::{SIZEOF_PEAK_CHUNK, SIZEOF_PEAK_HEADER, SIZEOF_PEAK_POS};
use super::{
    SF_FORMAT_AIFF, SF_FORMAT_FLOAT, SF_FORMAT_PCM, SF_FORMAT_PCM_BE, SF_FORMAT_PCM_LE,
    SF_FORMAT_SUBMASK,
};

const FORM_MARKER: u32 = make_marker(b'F', b'O', b'R', b'M');
const AIFF_MARKER: u32 = make_marker(b'A', b'I', b'F', b'F');
const AIFC_MARKER: u32 = make_marker(b'A', b'I', b'F', b'C');
const COMM_MARKER: u32 = make_marker(b'C', b'O', b'M', b'M');
const SSND_MARKER: u32 = make_marker(b'S', b'S', b'N', b'D');
const MARK_MARKER: u32 = make_marker(b'M', b'A', b'R', b'K');
const INST_MARKER: u32 = make_marker(b'I', b'N', b'S', b'T');
const APPL_MARKER: u32 = make_marker(b'A', b'P', b'P', b'L');

const C_MARKER: u32 = make_marker(b'(', b'c', b')', b' ');
const NAME_MARKER: u32 = make_marker(b'N', b'A', b'M', b'E');
const AUTH_MARKER: u32 = make_marker(b'A', b'U', b'T', b'H');
const ANNO_MARKER: u32 = make_marker(b'A', b'N', b'N', b'O');
const COMT_MARKER: u32 = make_marker(b'C', b'O', b'M', b'T');
const FVER_MARKER: u32 = make_marker(b'F', b'V', b'E', b'R');
const SFX_MARKER: u32 = make_marker(b'S', b'F', b'X', b'!');

const PEAK_MARKER: u32 = make_marker(b'P', b'E', b'A', b'K');

// Supported AIFC encodings.
const NONE_MARKER: u32 = make_marker(b'N', b'O', b'N', b'E');
const SOWT_MARKER: u32 = make_marker(b's', b'o', b'w', b't');
const TWOS_MARKER: u32 = make_marker(b't', b'w', b'o', b's');
const FL32_LOWER_MARKER: u32 = make_marker(b'f', b'l', b'3', b'2');
const FL32_UPPER_MARKER: u32 = make_marker(b'F', b'L', b'3', b'2');

// Predefined chunk sizes.
const AIFF_COMM_SIZE: u32 = 18;
const AIFC_COMM_SIZE: u32 = 24;

// The constant below is ported from file_io/libsnd/common.h:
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

/// `PEAK_CHANNEL_COUNT` in `common.h`.
const PEAK_CHANNEL_COUNT: u32 = 16;

const HAVE_FORM: i32 = 0x01;
const HAVE_AIFF: i32 = 0x02;
const HAVE_COMM: i32 = 0x04;
const HAVE_SSND: i32 = 0x08;

/// `COMM_CHUNK` in `aiff.c`. It is cleared once per file, not per chunk, so
/// a member a later COMM chunk does not supply keeps its earlier value.
#[derive(Default)]
struct CommChunk {
    size: u32,
    num_channels: i16,
    num_sample_frames: u32,
    sample_size: i16,
    sample_rate: [u8; 10],
    encoding: u32,
}

/// `aiff_open_read` in `aiff.c`.
pub(crate) fn aiff_open_read(psf: &mut SfPrivate) -> i32 {
    let mut comm_fmt = CommChunk::default();
    let mut found_chunk = 0;
    let mut done = false;
    let mut passes = ChunkLoopPasses::default();

    // This makes the tests for an unseekable file further down, which the
    // WAV and SVX parsers share, dead code here: standard input is parsed
    // like a file, seeking past the sound data.
    psf.sf.seekable = 1;

    // Set position to start of file to begin reading header.
    psf.seek_set(0);

    // Until recently AIF* file were all BIG endian.
    psf.endian = SF_ENDIAN_BIG;

    // AIFF files can apparently have their chunks in any order. However,
    // they must have a FORM chunk. The approach here is to read all the
    // chunks one by one and then check for the mandatory chunks at the end.
    while !done {
        let marker = psf.read_marker();
        match marker {
            FORM_MARKER => {
                if found_chunk != 0 {
                    return SFE_AIFF_NO_FORM;
                }
                psf.read_be32();
                found_chunk |= HAVE_FORM;
            }

            AIFC_MARKER | AIFF_MARKER => {
                if found_chunk & HAVE_FORM == 0 {
                    return SFE_AIFF_AIFF_NO_FORM;
                }
                found_chunk |= HAVE_AIFF;
            }

            COMM_MARKER => {
                let error = aiff_read_comm_chunk(psf, &mut comm_fmt);

                psf.sf.samplerate = tenbytefloat2int(&comm_fmt.sample_rate) as u32;
                psf.sf.samples = comm_fmt.num_sample_frames;
                psf.sf.channels = comm_fmt.num_channels as u32;
                psf.sf.pcmbitwidth = comm_fmt.sample_size as u32;
                psf.sf.sections = 1;

                if error != 0 {
                    return error;
                }

                found_chunk |= HAVE_COMM;
            }

            PEAK_MARKER => {
                // Must have COMM chunk before PEAK chunk.
                if (found_chunk & (HAVE_FORM | HAVE_AIFF | HAVE_COMM))
                    != (HAVE_FORM | HAVE_AIFF | HAVE_COMM)
                {
                    return SFE_AIFF_PEAK_B4_COMM;
                }

                let dword = psf.read_be32();

                // Both failures report the WAV error code, not
                // SFE_AIFF_BAD_PEAK.
                if dword > SIZEOF_PEAK_CHUNK {
                    psf.seek_cur(dword as i32);
                    return SFE_WAV_BAD_PEAK;
                }
                if dword
                    != SIZEOF_PEAK_HEADER
                        .wrapping_add(psf.sf.channels.wrapping_mul(SIZEOF_PEAK_POS))
                {
                    psf.seek_cur(dword as i32);
                    return SFE_WAV_BAD_PEAK;
                }

                // A negative channel count, sign-extended, can pass the size
                // test above through the wrapping multiplication. Upstream
                // then stores peaks far past its 16-entry array.
                if psf.sf.channels > PEAK_CHANNEL_COUNT {
                    return SFE_WAV_BAD_PEAK;
                }

                // Read in rest of PEAK chunk.
                psf.read_be32();
                psf.read_be32();

                for _ in 0..psf.sf.channels {
                    psf.read_be_float();
                    psf.read_be32();
                }
            }

            SSND_MARKER => {
                let ssnd_size = psf.read_be32() as i32;
                // The offset field is read but not applied: the data is
                // taken to start right after the chunk header.
                psf.read_be32();
                psf.read_be32();

                psf.dataoffset = psf.file.ftell();
                psf.datalength = psf.filelength.wrapping_sub(psf.dataoffset);

                found_chunk |= HAVE_SSND;

                // Seek to end of SSND chunk.
                psf.file.fseek_cur(ssnd_size.wrapping_sub(8));
            }

            C_MARKER | ANNO_MARKER | AUTH_MARKER | COMT_MARKER | NAME_MARKER => {
                let mut dword = psf.read_be32();
                dword = dword.wrapping_add(dword & 1);
                if dword != 0 {
                    if dword > SF_BUFFER_LEN as u32 {
                        return SFE_INTERNAL;
                    }
                    psf.file.skip_read(u64::from(dword));
                    psf.terminate_text_buffer(dword);
                }
            }

            FVER_MARKER | SFX_MARKER | APPL_MARKER | INST_MARKER | MARK_MARKER => {
                let dword = psf.read_be32();
                psf.seek_cur(dword as i32);
            }

            _ => {
                if marker_is_printable(marker) {
                    let dword = psf.read_be32();
                    psf.seek_cur(dword as i32);
                } else if psf.file.ftell() & 0x03 != 0 {
                    // Unknown chunk marker off a four-byte boundary:
                    // resynchronise one byte further on.
                    psf.seek_cur(-3);
                } else {
                    done = true;
                }
            }
        }

        if psf.file.ferror() {
            psf.file.clearerr();
            break;
        }

        if psf.file.ftell() >= psf.filelength.wrapping_sub(8) {
            break;
        }

        if psf.chunk_loop_spent(&mut passes) {
            return SFE_AIFF_UNKNOWN_CHUNK;
        }
    }

    if found_chunk & HAVE_FORM == 0 {
        return SFE_AIFF_NO_FORM;
    }

    if found_chunk & HAVE_AIFF == 0 {
        return SFE_AIFF_COMM_NO_FORM;
    }

    if found_chunk & HAVE_COMM == 0 {
        return SFE_AIFF_SSND_NO_COMM;
    }

    if psf.dataoffset == 0 {
        return SFE_AIFF_NO_DATA;
    }

    psf.current = 0;
    psf.sf.seekable = 1;
    psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);

    psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

    psf.file.fseek_set(psf.dataoffset);

    match psf.sf.format & SF_FORMAT_SUBMASK {
        SF_FORMAT_PCM | SF_FORMAT_PCM_LE | SF_FORMAT_PCM_BE => {
            if psf.bytewidth == 1 {
                psf.chars = SF_CHARS_SIGNED;
            }

            pcm_read_init(psf)
        }

        SF_FORMAT_FLOAT => float32_read_init(psf),

        _ => SFE_UNIMPLEMENTED,
    }
}

/// `aiff_read_comm_chunk` in `aiff.c`.
fn aiff_read_comm_chunk(psf: &mut SfPrivate, comm_fmt: &mut CommChunk) -> i32 {
    let mut error = 0;

    comm_fmt.size = psf.read_be32();

    comm_fmt.num_channels = psf.read_be16() as i16;
    comm_fmt.num_sample_frames = psf.read_be32();
    comm_fmt.sample_size = psf.read_be16() as i16;
    psf.read_bin(&mut comm_fmt.sample_rate);

    if comm_fmt.size == AIFF_COMM_SIZE {
        comm_fmt.encoding = NONE_MARKER;
    } else if comm_fmt.size >= AIFC_COMM_SIZE {
        comm_fmt.encoding = psf.read_marker();
        let mut zero_bytes = [0u8; 2];
        psf.read_bin(&mut zero_bytes);

        // The rest of the chunk (the compression name) goes into `header`.
        psf.read_bin_into_header(comm_fmt.size - AIFC_COMM_SIZE);
    }

    // Found some broken 'fl32' files with comm.samplesize == 16. Fix it
    // here.
    if (comm_fmt.encoding == FL32_LOWER_MARKER || comm_fmt.encoding == FL32_UPPER_MARKER)
        && comm_fmt.sample_size != 32
    {
        comm_fmt.sample_size = 32;
    }

    match comm_fmt.encoding {
        NONE_MARKER => {
            psf.endian = SF_ENDIAN_BIG;
            psf.sf.format = SF_FORMAT_AIFF | SF_FORMAT_PCM;
        }

        TWOS_MARKER => {
            psf.endian = SF_ENDIAN_BIG;
            psf.sf.format = SF_FORMAT_AIFF | SF_FORMAT_PCM_BE;
        }

        SOWT_MARKER => {
            psf.endian = SF_ENDIAN_LITTLE;
            psf.sf.format = SF_FORMAT_AIFF | SF_FORMAT_PCM_LE;
        }

        FL32_LOWER_MARKER | FL32_UPPER_MARKER => {
            psf.endian = SF_ENDIAN_BIG;
            psf.sf.format = SF_FORMAT_AIFF | SF_FORMAT_FLOAT;
        }

        _ => error = SFE_UNIMPLEMENTED,
    }

    error
}

/// `tenbytefloat2int` in `aiff.c`: a rough conversion of the 80-bit IEEE
/// float in the COMM chunk to an int. It assumes that all sample rates are
/// between 1 and 800 MHz.
fn tenbytefloat2int(bytes: &[u8; 10]) -> i32 {
    // Negative number.
    if bytes[0] & 0x80 != 0 {
        return 0;
    }

    // Less than 1.
    if bytes[0] <= 0x3F {
        return 1;
    }

    // Way too big.
    if bytes[0] > 0x40 {
        return 0x4000000;
    }

    // Too big.
    if bytes[0] == 0x40 && bytes[1] > 0x1C {
        return 800000000;
    }

    // Ok, can handle it.
    let val = (i32::from(bytes[2]) << 23)
        | (i32::from(bytes[3]) << 15)
        | (i32::from(bytes[4]) << 7)
        | (i32::from(bytes[5]) >> 1);

    val >> (29 - i32::from(bytes[1]))
}
