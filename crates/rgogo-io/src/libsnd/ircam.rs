// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/ircam.c).
//
// Copyright (C) 2001 Erik de Castro Lopo <erikd@zip.com.au>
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

//! Berkeley/IRCAM/CARL sound file header parser.

use super::alaw::alaw_read_init;
use super::common::{
    SF_ENDIAN_BIG, SF_ENDIAN_LITTLE, SFE_IRCAM_BAD_CHANNELS, SFE_IRCAM_NO_MARKER,
    SFE_IRCAM_UNKNOWN_FORMAT, SfPrivate, bitwidth2bytes, make_marker,
};
use super::float32::{float_to_int, float32_read_init};
use super::pcm::pcm_read_init;
use super::ulaw::ulaw_read_init;
use super::{
    SF_FORMAT_ALAW, SF_FORMAT_FLOAT_BE, SF_FORMAT_FLOAT_LE, SF_FORMAT_IRCAM, SF_FORMAT_PCM_BE,
    SF_FORMAT_PCM_LE, SF_FORMAT_ULAW,
};

// One byte of the IRCAM magic number varies. Of the values the file type
// detection lets through, only these three are accepted.
const IRCAM_02_MARKER: u32 = make_marker(0x00, 0x02, 0xA3, 0x64);
const IRCAM_03_MARKER: u32 = make_marker(0x64, 0xA3, 0x03, 0x00);
const IRCAM_04_MARKER: u32 = make_marker(0x64, 0xA3, 0x04, 0x00);

const IRCAM_DATA_OFFSET: i32 = 1024;

const IRCAM_PCM_16: u32 = 0x00002;
const IRCAM_FLOAT: u32 = 0x00004;
const IRCAM_ALAW: u32 = 0x10001;
const IRCAM_ULAW: u32 = 0x20001;
const IRCAM_PCM_32: u32 = 0x40004;

/// `ircam_open_read` in `ircam.c`.
pub(crate) fn ircam_open_read(psf: &mut SfPrivate) -> i32 {
    psf.seek_set(0);
    let marker = psf.read_marker();

    let samplerate;
    let encoding;
    if marker == IRCAM_03_MARKER {
        psf.endian = SF_ENDIAN_LITTLE;

        samplerate = psf.read_le_float();
        psf.sf.channels = psf.read_le32();
        encoding = psf.read_le32();
    } else if marker == IRCAM_02_MARKER || marker == IRCAM_04_MARKER {
        psf.endian = SF_ENDIAN_BIG;

        samplerate = psf.read_be_float();
        psf.sf.channels = psf.read_be32();
        encoding = psf.read_be32();
    } else {
        return SFE_IRCAM_NO_MARKER;
    }
    psf.sf.samplerate = float_to_int(samplerate) as u32;

    // Sanity checking for endian-ness detection.
    if psf.sf.channels > 256 {
        return SFE_IRCAM_BAD_CHANNELS;
    }

    psf.sf.sections = 1;
    psf.sf.seekable = 1;

    let big = psf.endian == SF_ENDIAN_BIG;
    let error = match encoding {
        IRCAM_PCM_16 | IRCAM_PCM_32 => {
            psf.sf.pcmbitwidth = if encoding == IRCAM_PCM_16 { 16 } else { 32 };
            psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format = SF_FORMAT_IRCAM
                | if big {
                    SF_FORMAT_PCM_BE
                } else {
                    SF_FORMAT_PCM_LE
                };

            pcm_read_init(psf)
        }

        IRCAM_FLOAT => {
            psf.sf.pcmbitwidth = 32;
            psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format = SF_FORMAT_IRCAM
                | if big {
                    SF_FORMAT_FLOAT_BE
                } else {
                    SF_FORMAT_FLOAT_LE
                };

            float32_read_init(psf)
        }

        IRCAM_ALAW => {
            // 16 bits after decoding, one byte before.
            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 1;
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format = SF_FORMAT_IRCAM | SF_FORMAT_ALAW;

            alaw_read_init(psf)
        }

        IRCAM_ULAW => {
            // 16 bits after decoding, one byte before.
            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 1;
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format = SF_FORMAT_IRCAM | SF_FORMAT_ULAW;

            ulaw_read_init(psf)
        }

        _ => SFE_IRCAM_UNKNOWN_FORMAT,
    };

    if error != 0 {
        return error;
    }

    psf.dataoffset = IRCAM_DATA_OFFSET;
    psf.datalength = psf.filelength.wrapping_sub(psf.dataoffset);

    if psf.sf.samples == 0 && psf.blockwidth != 0 {
        psf.sf.samples = psf.datalength as u32 / psf.blockwidth;
    }

    psf.seek_set(IRCAM_DATA_OFFSET);

    0
}
