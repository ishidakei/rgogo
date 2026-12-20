// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/voc.c).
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

//! Creative Voice (VOC) block walker.
//!
//! Upstream's VOC support is unfinished: it walks the blocks of the file
//! but never fills in the sample format, so a well-formed file ends up
//! rejected with `SFE_BAD_SF_INFO` by `sf_open_read`. The walk is ported
//! because it decides which error code a VOC file gets.

use super::common::{
    ChunkLoopPasses, SFE_VOC_BAD_MARKER, SFE_VOC_BAD_VERSION, SFE_VOC_NO_CREATIVE, SfPrivate,
};

const VOC_TYPE_TERMINATOR: i8 = 0;
const VOC_TYPE_SOUND_DATA: i8 = 1;
const VOC_TYPE_SOUND_CONTINUE: i8 = 2;
const VOC_TYPE_SILENCE: i8 = 3;
const VOC_TYPE_MARKER: i8 = 4;
const VOC_TYPE_ASCII: i8 = 5;
const VOC_TYPE_REPEAT: i8 = 6;
const VOC_TYPE_END_REPEAT: i8 = 7;
const VOC_TYPE_EXTENDED: i8 = 8;
const VOC_TYPE_9: i8 = 9;

/// For a pass of the `voc_open_read` loop made at end of file: the distance
/// it seeks forward, if it does nothing else, so that all later passes are
/// the same.
fn idle_step_at_eof(psf: &SfPrivate) -> Option<u64> {
    let size = u64::from(u32::from_le_bytes([
        psf.header[0],
        psf.header[1],
        psf.header[2],
        0,
    ]));
    match psf.header[0] as i8 {
        VOC_TYPE_TERMINATOR | VOC_TYPE_END_REPEAT | VOC_TYPE_SILENCE | VOC_TYPE_MARKER
        | VOC_TYPE_REPEAT => Some(0),
        VOC_TYPE_SOUND_DATA | VOC_TYPE_SOUND_CONTINUE | VOC_TYPE_EXTENDED => Some(size),
        // The size counts the seven bytes of the block's own fields; a
        // smaller one seeks backwards.
        VOC_TYPE_9 => size.checked_sub(7),
        // A text block writes a terminator into `header`, and any other
        // type ends the parse.
        _ => None,
    }
}

/// `voc_open_read` in `voc.c`.
pub(crate) fn voc_open_read(psf: &mut SfPrivate) -> i32 {
    let mut creative = [0u8; 20];

    // Set position to start of file to begin reading header.
    psf.seek_set(0);
    psf.read_bin(&mut creative);

    if creative[19] != 0x1A {
        return SFE_VOC_NO_CREATIVE;
    }

    if &creative[..19] != b"Creative Voice File" {
        return SFE_VOC_NO_CREATIVE;
    }

    // Upstream stores this 16-bit value through a `short *` into the low
    // half of the zeroed `dataoffset`.
    psf.dataoffset = i32::from(psf.read_le16());
    let version = psf.read_le16();

    if version != 0x010A && version != 0x0114 {
        return SFE_VOC_BAD_VERSION;
    }

    psf.read_le16();

    let mut passes = ChunkLoopPasses::default();
    loop {
        // At the end of the stream nothing is read any more, and every pass
        // takes the block type and size from the same stale bytes. Where
        // such a pass only seeks forward, the passes that are left are
        // taken in one step. On standard input, whose length is taken to be
        // 0x7FFF0000, upstream gets through millions of them this way.
        if psf.file.at_eof()
            && let Some(step) = idle_step_at_eof(psf)
        {
            // The loop ends after the first pass that leaves `ftell` at or
            // past the file length. `ftell` is -1 for a position that does
            // not fit its 32 bits, which only a negative file length
            // accepts.
            let position = psf.file.position();
            let count = match u64::try_from(psf.filelength) {
                Ok(target) if step > 0 => target.saturating_sub(position).div_ceil(step).max(1),
                _ => 1,
            };
            let end = position.saturating_add(count.saturating_mul(step));
            if psf.filelength >= 0 && (end < psf.filelength as u64 || end > i32::MAX as u64) {
                // No later pass gets any nearer: upstream never leaves the
                // loop.
                return SFE_VOC_BAD_MARKER;
            }
            psf.file.seek_forward(end - position);
            break;
        }

        // `type` is a plain char, signed on x86.
        let block_type = psf.read_byte() as i8;

        match block_type {
            VOC_TYPE_TERMINATOR | VOC_TYPE_END_REPEAT => {}

            VOC_TYPE_SOUND_DATA => {
                let size = psf.read_le24();
                psf.read_byte();
                psf.read_byte();

                psf.seek_cur(size as i32);
            }

            VOC_TYPE_SOUND_CONTINUE => {
                let size = psf.read_le24();

                psf.seek_cur(size as i32);
            }

            VOC_TYPE_SILENCE => {
                psf.read_le16();
                psf.read_byte();
            }

            VOC_TYPE_MARKER | VOC_TYPE_REPEAT => {
                psf.read_le24();
                psf.read_le16();
            }

            VOC_TYPE_ASCII => {
                let size = psf.read_le24();

                // Upstream reads the text into `header` whatever its size;
                // text that does not fit is skipped here.
                psf.read_bin_into_header(size);
                if let Some(byte) = psf.header.get_mut(size as usize) {
                    *byte = 0;
                }
            }

            VOC_TYPE_EXTENDED => {
                let size = psf.read_le24();

                psf.read_le16();
                psf.read_byte();
                psf.read_byte();

                psf.seek_cur(size as i32);
            }

            VOC_TYPE_9 => {
                let size = psf.read_le24();

                psf.read_le32();
                psf.read_byte();
                psf.read_byte();
                psf.read_byte();
                let bytecount = 7;

                psf.seek_cur(size as i32 - bytecount);
            }

            _ => return SFE_VOC_BAD_MARKER,
        }

        if psf.file.ftell() >= psf.filelength {
            break;
        }

        // A type 9 block shorter than its own fields seeks backwards, and
        // upstream then walks the same blocks forever.
        if psf.chunk_loop_spent(&mut passes) {
            return SFE_VOC_BAD_MARKER;
        }
    }

    psf.sf.seekable = 1;

    0
}
