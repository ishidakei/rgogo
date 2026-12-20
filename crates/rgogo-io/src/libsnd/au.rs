// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/au.c).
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

//! Sun/NeXT AU header parser, both byte orders.

use super::alaw::alaw_read_init;
use super::au_g72x::{AU_H_G721_32, AU_H_G723_24, au_g72x_reader_init};
use super::common::{
    SF_CHARS_SIGNED, SF_ENDIAN_BIG, SF_ENDIAN_LITTLE, SFE_AU_NO_DOTSND, SFE_AU_UNKNOWN_FORMAT,
    SFE_BAD_SEEK, SfPrivate, bitwidth2bytes, make_marker,
};
use super::float32::float32_read_init;
use super::pcm::pcm_read_init;
use super::ulaw::ulaw_read_init;
use super::{
    SF_FORMAT_ALAW, SF_FORMAT_AU, SF_FORMAT_AULE, SF_FORMAT_FLOAT, SF_FORMAT_G721_32,
    SF_FORMAT_G723_24, SF_FORMAT_PCM, SF_FORMAT_ULAW,
};

const DOTSND_MARKER: u32 = make_marker(b'.', b's', b'n', b'd');
const DNSDOT_MARKER: u32 = make_marker(b'd', b'n', b's', b'.');

const AU_ENCODING_ULAW_8: i32 = 1;
const AU_ENCODING_PCM_8: i32 = 2;
const AU_ENCODING_PCM_16: i32 = 3;
const AU_ENCODING_PCM_24: i32 = 4;
const AU_ENCODING_PCM_32: i32 = 5;
const AU_ENCODING_FLOAT: i32 = 6;
const AU_ENCODING_ADPCM_G721_32: i32 = 23;
const AU_ENCODING_ADPCM_G723_24: i32 = 25;
const AU_ENCODING_ALAW_8: i32 = 27;

/// `au_open_read` in `au.c`.
pub(crate) fn au_open_read(psf: &mut SfPrivate) -> i32 {
    psf.seek_set(0);
    let marker = psf.read_marker();

    // AU_FMT: dataoffset, datasize, encoding, samplerate, channels.
    let mut au_fmt = [0i32; 5];
    if marker == DOTSND_MARKER {
        psf.endian = SF_ENDIAN_BIG;
        for field in &mut au_fmt {
            *field = psf.read_be32() as i32;
        }
    } else if marker == DNSDOT_MARKER {
        psf.endian = SF_ENDIAN_LITTLE;
        for field in &mut au_fmt {
            *field = psf.read_le32() as i32;
        }
    } else {
        return SFE_AU_NO_DOTSND;
    }
    let [dataoffset, mut datasize, encoding, samplerate, channels] = au_fmt;

    // Upstream writes this as
    //
    //     if (size unknown || offset + size == filelength)  log ;
    //     else if (offset + size < filelength)              { A }
    //     else                                              { B }
    //
    // but its log call is a macro that begins with `if(0)`, so the `else`
    // binds to that hidden `if`: A or B runs when the first test is TRUE,
    // and nothing runs when it is false. A header whose size disagrees with
    // the file is therefore taken as it is.
    if datasize == -1 || dataoffset.wrapping_add(datasize) == psf.filelength {
        if dataoffset.wrapping_add(datasize) < psf.filelength {
            // Reached only with an unknown size. Upstream adds the data
            // offset to itself, so the length becomes twice the header
            // length.
            psf.filelength = dataoffset.wrapping_add(dataoffset);
        } else {
            datasize = psf.filelength.wrapping_sub(dataoffset);
        }
    }

    psf.dataoffset = dataoffset;
    psf.datalength = psf.filelength.wrapping_sub(psf.dataoffset);

    psf.current = 0;

    if psf.file.fseek_set(psf.dataoffset) != 0 {
        return SFE_BAD_SEEK;
    }

    psf.sf.samplerate = samplerate as u32;
    psf.sf.channels = channels as u32;

    // Only fill in type major.
    if psf.endian == SF_ENDIAN_BIG {
        psf.sf.format = SF_FORMAT_AU;
    } else if psf.endian == SF_ENDIAN_LITTLE {
        psf.sf.format = SF_FORMAT_AULE;
    }

    psf.sf.sections = 1;

    let mut error = 0;
    match encoding {
        AU_ENCODING_ULAW_8 => {
            // 16 bits after decoding, one byte before.
            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 1;
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format |= SF_FORMAT_ULAW;

            ulaw_read_init(psf);
        }

        AU_ENCODING_PCM_8 | AU_ENCODING_PCM_16 | AU_ENCODING_PCM_24 | AU_ENCODING_PCM_32 => {
            psf.sf.pcmbitwidth = match encoding {
                AU_ENCODING_PCM_8 => 8,
                AU_ENCODING_PCM_16 => 16,
                AU_ENCODING_PCM_24 => 24,
                _ => 32,
            };
            psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format |= SF_FORMAT_PCM;

            if encoding == AU_ENCODING_PCM_8 {
                psf.chars = SF_CHARS_SIGNED;
            }

            error = pcm_read_init(psf);
            if error != 0 {
                return error;
            }
        }

        AU_ENCODING_ALAW_8 => {
            // 16 bits after decoding, one byte before.
            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 1;
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format |= SF_FORMAT_ALAW;

            alaw_read_init(psf);
        }

        AU_ENCODING_ADPCM_G721_32 | AU_ENCODING_ADPCM_G723_24 => {
            // With more than one channel nothing is set up and no error is
            // raised here; the open then fails on the empty SF_INFO.
            if psf.sf.channels == 1 {
                // After decoding.
                psf.sf.pcmbitwidth = 16;

                if encoding == AU_ENCODING_ADPCM_G721_32 {
                    psf.sf.format |= SF_FORMAT_G721_32;
                    error = au_g72x_reader_init(psf, AU_H_G721_32);
                } else {
                    psf.sf.format |= SF_FORMAT_G723_24;
                    error = au_g72x_reader_init(psf, AU_H_G723_24);
                }
                psf.sf.seekable = 0;
            }
        }

        AU_ENCODING_FLOAT => {
            psf.sf.pcmbitwidth = 32;
            psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);
            psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

            psf.sf.format |= SF_FORMAT_FLOAT;

            float32_read_init(psf);
        }

        _ => error = SFE_AU_UNKNOWN_FORMAT,
    }

    if error != 0 {
        return error;
    }

    if psf.sf.samples == 0 && psf.blockwidth != 0 {
        psf.sf.samples = datasize as u32 / psf.blockwidth;
    }

    0
}
