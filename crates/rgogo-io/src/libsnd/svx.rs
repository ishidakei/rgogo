// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/svx.c).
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

//! Amiga IFF 8SVX / 16SV header parser.

use super::common::{
    ChunkLoopPasses, SF_CHARS_SIGNED, SF_ENDIAN_BIG, SFE_SVX_BAD_COMP, SFE_SVX_NO_BODY,
    SFE_SVX_NO_DATA, SFE_SVX_NO_FORM, SfPrivate, bitwidth2bytes, make_marker, marker_is_printable,
};
use super::pcm::pcm_read_init;
use super::{SF_FORMAT_PCM, SF_FORMAT_SVX};

const FORM_MARKER: u32 = make_marker(b'F', b'O', b'R', b'M');
const SVX8_MARKER: u32 = make_marker(b'8', b'S', b'V', b'X');
const SV16_MARKER: u32 = make_marker(b'1', b'6', b'S', b'V');
const VHDR_MARKER: u32 = make_marker(b'V', b'H', b'D', b'R');
const BODY_MARKER: u32 = make_marker(b'B', b'O', b'D', b'Y');

const C_MARKER: u32 = make_marker(b'(', b'c', b')', b' ');
const NAME_MARKER: u32 = make_marker(b'N', b'A', b'M', b'E');
const AUTH_MARKER: u32 = make_marker(b'A', b'U', b'T', b'H');
const ANNO_MARKER: u32 = make_marker(b'A', b'N', b'N', b'O');
const CHAN_MARKER: u32 = make_marker(b'C', b'H', b'A', b'N');

const HAVE_FORM: i32 = 0x01;
const HAVE_SVX: i32 = 0x02;
const HAVE_VHDR: i32 = 0x04;
const HAVE_BODY: i32 = 0x08;

/// `svx_open_read` in `svx.c`.
pub(crate) fn svx_open_read(psf: &mut SfPrivate) -> i32 {
    // `vhdr.compression`. Upstream tests it after the loop even when no
    // VHDR chunk has set it; it starts as zero here.
    let mut compression = 0u8;
    let mut filetype = 0u32;
    let mut parsestage = 0;
    let mut done = false;
    let mut bytecount = 0u32;
    let mut passes = ChunkLoopPasses::default();

    psf.seek_set(0);

    // The channel count is fixed: a CHAN chunk is read but not used.
    psf.sf.channels = 1;

    while !done {
        let marker = psf.read_marker();
        match marker {
            FORM_MARKER => {
                if parsestage != 0 {
                    return SFE_SVX_NO_FORM;
                }
                psf.read_be32();
                parsestage |= HAVE_FORM;
            }

            SVX8_MARKER | SV16_MARKER => {
                if parsestage & HAVE_FORM == 0 {
                    return SFE_SVX_NO_FORM;
                }
                filetype = marker;
                parsestage |= HAVE_SVX;
            }

            VHDR_MARKER => {
                if parsestage & (HAVE_FORM | HAVE_SVX) == 0 {
                    return SFE_SVX_NO_FORM;
                }

                // The chunk size is read and then ignored: the header is
                // taken to be 20 bytes long.
                psf.read_be32();

                psf.read_be32();
                psf.read_be32();
                psf.read_be32();
                let samples_per_sec = psf.read_be16();
                psf.read_byte();
                compression = psf.read_byte();
                psf.read_be32();

                psf.sf.samplerate = u32::from(samples_per_sec);

                if filetype == SVX8_MARKER {
                    psf.sf.pcmbitwidth = 8;
                } else if filetype == SV16_MARKER {
                    psf.sf.pcmbitwidth = 16;
                }

                parsestage |= HAVE_VHDR;
            }

            BODY_MARKER => {
                if parsestage & HAVE_VHDR == 0 {
                    return SFE_SVX_NO_BODY;
                }

                psf.datalength = psf.read_be32() as i32;
                psf.dataoffset = psf.file.ftell();

                if psf.datalength > psf.filelength.wrapping_sub(psf.dataoffset) {
                    psf.datalength = psf.filelength.wrapping_sub(psf.dataoffset);
                }

                parsestage |= HAVE_BODY;

                if psf.sf.seekable != 0 {
                    psf.file.fseek_cur(psf.datalength);
                }
            }

            NAME_MARKER | ANNO_MARKER | AUTH_MARKER | C_MARKER => {
                if parsestage & HAVE_SVX == 0 {
                    return SFE_SVX_NO_FORM;
                }

                let dword = psf.read_be32();
                psf.seek_cur(dword as i32);
            }

            CHAN_MARKER => {
                if parsestage & HAVE_SVX == 0 {
                    return SFE_SVX_NO_FORM;
                }

                let dword = psf.read_be32();

                psf.read_be32();
                // The count of bytes read is kept across CHAN chunks, so a
                // second one is skipped four bytes short.
                bytecount = bytecount.wrapping_add(4);

                psf.seek_cur(dword.wrapping_sub(bytecount) as i32);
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

        if psf.sf.seekable == 0 && parsestage & HAVE_BODY != 0 {
            break;
        }

        if psf.file.ftell() >= psf.filelength.wrapping_sub(8) {
            break;
        }

        if psf.chunk_loop_spent(&mut passes) {
            return SFE_SVX_NO_BODY;
        }
    }

    if compression != 0 {
        return SFE_SVX_BAD_COMP;
    }

    if psf.dataoffset == 0 {
        return SFE_SVX_NO_DATA;
    }

    psf.sf.format = SF_FORMAT_SVX | SF_FORMAT_PCM;
    psf.sf.sections = 1;

    psf.current = 0;
    // All SVX files are big endian.
    psf.endian = SF_ENDIAN_BIG;
    psf.sf.seekable = 1;
    psf.bytewidth = bitwidth2bytes(psf.sf.pcmbitwidth);

    psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);

    if let Some(samples) = (psf.datalength as u32).checked_div(psf.blockwidth) {
        psf.sf.samples = samples;
    }

    psf.file.fseek_set(psf.dataoffset);

    psf.chars = SF_CHARS_SIGNED;
    pcm_read_init(psf)
}
