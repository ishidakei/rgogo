/*
 *	Xing VBR tagging for LAME.
 *
 *	Copyright (c) 1999 A.L. Faber
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.	 See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

/*
 * The module documentation below, the flags and NUMTOCENTRIES are ported
 * from engine/vbrtag.h:
 *
 *	Xing VBR tagging for LAME.
 *
 *	Copyright (c) 1999 A.L. Faber
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.	 See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 */

//! Ported from `engine/vbrtag.c` and `engine/vbrtag.h`.
//!
//! A Vbr header may be present in the ancillary data field of the first
//! frame of an mp3 bitstream. The Vbr header (optionally) contains
//!
//! * frames: total number of audio frames in the bitstream
//! * bytes: total number of bytes in the bitstream
//! * toc: table of contents
//!
//! toc (table of contents) gives seek points for random access. The ith
//! entry determines the seek point for i-percent duration:
//! seek point in bytes = (toc\[i\]/256.0) * total_bitstream_bytes,
//! e.g. half duration seek point = (toc\[50\]/256.0) * total_bitstream_bytes.
//!
//! Upstream reserves the frame of the tag with zero bytes before the first
//! audio frame ([`init_vbr_tag`]), collects the bitrate of every frame
//! ([`add_vbr_frame`]), and builds the tag when the output is closed
//! ([`create_vbr_tag`]); the output layer then writes it over the reserved
//! bytes.

use crate::bitstream::add_dummy_byte;
use crate::state::{
    Be, DUAL_CHANNEL, JOINT_STEREO, MONO, Ro, RwQuant, RwStream, STEREO, ThreadData, VBR_OFF,
    VbrSeekInfo,
};
use crate::tables::BITRATE_TABLE;
use crate::util::bitrate_index;

pub const FRAMES_FLAG: i32 = 0x0001;
pub const BYTES_FLAG: i32 = 0x0002;
pub const TOC_FLAG: i32 = 0x0004;
pub const VBR_SCALE_FLAG: i32 = 0x0008;

pub const NUMTOCENTRIES: usize = 100;

//    4 bytes for Header Tag
//    4 bytes for Header Flags
//  100 bytes for entry (NUMTOCENTRIES)
//    4 bytes for FRAME SIZE
//    4 bytes for STREAM_SIZE
//    4 bytes for VBR SCALE. a VBR quality indicator: 0=best 100=worst
//   20 bytes for LAME tag.  for example, "LAME3.12 (beta 6)"
// ___________
//  140 bytes
const VBRHEADERSIZE: i32 = NUMTOCENTRIES as i32 + 4 + 4 + 4 + 4 + 4;

const LAMEHEADERSIZE: i32 = VBRHEADERSIZE + 9 + 1 + 1 + 8 + 1 + 1 + 3 + 1 + 1 + 2 + 4 + 2 + 2;

// the size of the Xing header (MPEG1 and MPEG2) in kbps
const XING_BITRATE1: i32 = 128;
const XING_BITRATE2: i32 = 64;
const XING_BITRATE25: i32 = 32;

const MAXFRAMESIZE: usize = 576;

/// `4 - 3`: the layer field of the frame header for Layer III.
const LAYER3: i32 = 4 - 3;
/*
 * The two constants below are ported from engine/global.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `COPYRIGHT` of global.h: mark as copyright, always 0.
const COPYRIGHT: i32 = 0;
/// `ORIGINAL` of global.h: mark as original, always 1.
const ORIGINAL: i32 = 1;

const VBR_TAG: &[u8; 4] = b"Xing";
const VBR_TAG2: &[u8; 4] = b"Info";

/// `[version][mono]`: the length of the side information.
const SIZE_OF_EMPTY_FRAME: [[i32; 2]; 2] = [[17, 9], [32, 17]];

/// Lookup table for fast CRC computation; see [`crc_update_lookup`].
/// Uses the polynomial x^16+x^15+x^2+1.
#[rustfmt::skip]
static CRC16_LOOKUP: [u16; 256] = [
    0x0000, 0xC0C1, 0xC181, 0x0140, 0xC301, 0x03C0, 0x0280, 0xC241,
    0xC601, 0x06C0, 0x0780, 0xC741, 0x0500, 0xC5C1, 0xC481, 0x0440,
    0xCC01, 0x0CC0, 0x0D80, 0xCD41, 0x0F00, 0xCFC1, 0xCE81, 0x0E40,
    0x0A00, 0xCAC1, 0xCB81, 0x0B40, 0xC901, 0x09C0, 0x0880, 0xC841,
    0xD801, 0x18C0, 0x1980, 0xD941, 0x1B00, 0xDBC1, 0xDA81, 0x1A40,
    0x1E00, 0xDEC1, 0xDF81, 0x1F40, 0xDD01, 0x1DC0, 0x1C80, 0xDC41,
    0x1400, 0xD4C1, 0xD581, 0x1540, 0xD701, 0x17C0, 0x1680, 0xD641,
    0xD201, 0x12C0, 0x1380, 0xD341, 0x1100, 0xD1C1, 0xD081, 0x1040,
    0xF001, 0x30C0, 0x3180, 0xF141, 0x3300, 0xF3C1, 0xF281, 0x3240,
    0x3600, 0xF6C1, 0xF781, 0x3740, 0xF501, 0x35C0, 0x3480, 0xF441,
    0x3C00, 0xFCC1, 0xFD81, 0x3D40, 0xFF01, 0x3FC0, 0x3E80, 0xFE41,
    0xFA01, 0x3AC0, 0x3B80, 0xFB41, 0x3900, 0xF9C1, 0xF881, 0x3840,
    0x2800, 0xE8C1, 0xE981, 0x2940, 0xEB01, 0x2BC0, 0x2A80, 0xEA41,
    0xEE01, 0x2EC0, 0x2F80, 0xEF41, 0x2D00, 0xEDC1, 0xEC81, 0x2C40,
    0xE401, 0x24C0, 0x2580, 0xE541, 0x2700, 0xE7C1, 0xE681, 0x2640,
    0x2200, 0xE2C1, 0xE381, 0x2340, 0xE101, 0x21C0, 0x2080, 0xE041,
    0xA001, 0x60C0, 0x6180, 0xA141, 0x6300, 0xA3C1, 0xA281, 0x6240,
    0x6600, 0xA6C1, 0xA781, 0x6740, 0xA501, 0x65C0, 0x6480, 0xA441,
    0x6C00, 0xACC1, 0xAD81, 0x6D40, 0xAF01, 0x6FC0, 0x6E80, 0xAE41,
    0xAA01, 0x6AC0, 0x6B80, 0xAB41, 0x6900, 0xA9C1, 0xA881, 0x6840,
    0x7800, 0xB8C1, 0xB981, 0x7940, 0xBB01, 0x7BC0, 0x7A80, 0xBA41,
    0xBE01, 0x7EC0, 0x7F80, 0xBF41, 0x7D00, 0xBDC1, 0xBC81, 0x7C40,
    0xB401, 0x74C0, 0x7580, 0xB541, 0x7700, 0xB7C1, 0xB681, 0x7640,
    0x7200, 0xB2C1, 0xB381, 0x7340, 0xB101, 0x71C0, 0x7080, 0xB041,
    0x5000, 0x90C1, 0x9181, 0x5140, 0x9301, 0x53C0, 0x5280, 0x9241,
    0x9601, 0x56C0, 0x5780, 0x9741, 0x5500, 0x95C1, 0x9481, 0x5440,
    0x9C01, 0x5CC0, 0x5D80, 0x9D41, 0x5F00, 0x9FC1, 0x9E81, 0x5E40,
    0x5A00, 0x9AC1, 0x9B81, 0x5B40, 0x9901, 0x59C0, 0x5880, 0x9841,
    0x8801, 0x48C0, 0x4980, 0x8941, 0x4B00, 0x8BC1, 0x8A81, 0x4A40,
    0x4E00, 0x8EC1, 0x8F81, 0x4F40, 0x8D01, 0x4DC0, 0x4C80, 0x8C41,
    0x4400, 0x84C1, 0x8581, 0x4540, 0x8701, 0x47C0, 0x4680, 0x8641,
    0x8201, 0x42C0, 0x4380, 0x8341, 0x4100, 0x81C1, 0x8081, 0x4040,
];

/// Fast CRC-16 computation; uses the table [`CRC16_LOOKUP`].
///
/// Ported from `CRC_update_lookup()` in vbrtag.c. Upstream computes in
/// `int`, but its callers keep the CRC in an `unsigned short` and only the
/// low byte of `value` takes part, so 16 and 8 bits hold everything.
fn crc_update_lookup(value: u8, crc: u16) -> u16 {
    let tmp = crc ^ value as u16;
    (crc >> 8) ^ CRC16_LOOKUP[(tmp & 0xff) as usize]
}

/// `(int)x` for a `double` as the reference build computes it: truncation
/// toward zero, and 0x80000000 for NaN and for values outside `int`, where
/// Rust's `as` would saturate.
fn double_to_int(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

/// Robert Hegemann 2001-01-17.
///
/// Ported from `addVbr()` in vbrtag.c.
fn add_vbr(v: &mut VbrSeekInfo, bitrate: i32) {
    v.sum = v.sum.wrapping_add(bitrate);
    v.seen += 1;

    if v.seen < v.want {
        return;
    }

    if v.pos < v.size {
        v.bag[v.pos as usize] = v.sum;
        v.pos += 1;
        v.seen = 0;
    }
    if v.pos == v.size {
        let mut i = 1;
        while i < v.size {
            v.bag[(i / 2) as usize] = v.bag[i as usize];
            i += 2;
        }
        v.want = v.want.wrapping_mul(2);
        v.pos /= 2;
    }
}

/// Fills entries 1..99 of the table of contents; entry 0 is left as it is.
///
/// Ported from `Xing_seek_table()` in vbrtag.c.
fn xing_seek_table(v: &VbrSeekInfo, t: &mut [u8; NUMTOCENTRIES]) {
    if v.pos <= 0 {
        return;
    }

    for (i, entry) in t.iter_mut().enumerate().skip(1) {
        let j: f32 = i as f32 / NUMTOCENTRIES as f32;
        let mut index = double_to_int(((j * v.pos as f32) as f64).floor());
        if index > v.pos - 1 {
            index = v.pos - 1;
        }
        let act: f32 = v.bag[index as usize] as f32;
        let sum: f32 = v.sum as f32;
        let mut seek_point = double_to_int(256.0 * act as f64 / sum as f64);
        if seek_point > 255 {
            seek_point = 255;
        }
        *entry = seek_point as u8;
    }
}

/// Add VBR entry, used to fill the VBR the TOC entries.
///
/// Called for every frame from the quantization region, when
/// `ro.b_write_vbr_tag` is set.
///
/// Ported from `AddVbrFrame()` in vbrtag.c.
pub fn add_vbr_frame(ro: &Ro, rw: &mut RwQuant, bitrate_index: i32) {
    let kbps = BITRATE_TABLE[ro.version as usize][bitrate_index as usize];

    add_vbr(&mut rw.vbr_seek_table, kbps);
}

/// Big endian create.
///
/// Ported from `CreateI4()` in vbrtag.c.
fn create_i4(buf: &mut [u8], value: i32) {
    buf[0] = (value >> 24) as u8;
    buf[1] = (value >> 16) as u8;
    buf[2] = (value >> 8) as u8;
    buf[3] = value as u8;
}

/// Big endian create.
///
/// Ported from `CreateI2()` in vbrtag.c.
fn create_i2(buf: &mut [u8], value: i32) {
    buf[0] = (value >> 8) as u8;
    buf[1] = value as u8;
}

/// The bitrate of the frame that holds the tag: fixed per MPEG version for
/// VBR and ABR, the bitrate of the stream for CBR.
///
/// Ported from the block that `InitVbrTag()` and `CreateVbrTag()` share.
fn tag_frame_bitrate(ro: &Ro) -> i32 {
    let mut bitrate = if 1 == ro.version {
        XING_BITRATE1
    } else if ro.out_samplerate < 16000 {
        XING_BITRATE25
    } else {
        XING_BITRATE2
    };
    if ro.vbr == VBR_OFF {
        bitrate = ro.brate;
    }
    bitrate
}

/// Initializes the header, and writes an empty frame to the stream.
///
/// Called once from `lame_init_params()`, after `init_bit_stream_w()` and
/// when `ro.b_write_vbr_tag` is set. It leaves `be.total_frame_size` zero
/// bytes in the bitstream buffer, which the first `put_mp3()` writes ahead
/// of the first frame, and resets the seek table.
///
/// When the frame of the tag would be smaller than the tag, or larger than
/// 576 bytes, upstream gives up on the tag: it clears `ro.b_write_vbr_tag`
/// and reserves nothing. For CBR the frame has the bitrate of the stream,
/// so this depends on the bitrate: at 44.1 kHz stereo the tag is dropped
/// below 64 kbps and above 160 kbps.
///
/// Upstream returns 0 always; the port returns nothing.
///
/// Ported from `InitVbrTag()` in vbrtag.c.
pub fn init_vbr_tag(ro: &mut Ro, be: &mut Be, rw_quant: &mut RwQuant, rw_stream: &mut RwStream) {
    let n_mode = ro.mode;

    // Reserve the proper amount of bytes
    if n_mode == MONO {
        be.n_zero_stream_size = SIZE_OF_EMPTY_FRAME[ro.version as usize][1] + 4;
    } else {
        be.n_zero_stream_size = SIZE_OF_EMPTY_FRAME[ro.version as usize][0] + 4;
    }

    // Xing VBR pretends to be a 48kbs layer III frame.  (at 44.1kHz).
    // (at 48kHz they use 56kbs since 48kbs frame not big enough for
    // table of contents)
    // let's always embed Xing header inside a 64kbs layer III frame.
    // this gives us enough room for a LAME version string too.
    // size determined by sampling frequency (MPEG1)
    // 32kHz:    216 bytes@48kbs    288bytes@ 64kbs
    // 44.1kHz:  156 bytes          208bytes@64kbs     (+1 if padding = 1)
    // 48kHz:    144 bytes          192
    //
    // MPEG 2 values are the same since the framesize and samplerate
    // are each reduced by a factor of 2.
    let bitrate = tag_frame_bitrate(ro);

    let tot = ro.sideinfo_len + LAMEHEADERSIZE;

    be.total_frame_size = ((ro.version + 1) * 72000 * bitrate) / ro.out_samplerate;
    // Upstream asserts here that the frame is neither too small nor too
    // large, and then handles exactly those cases, which valid settings
    // reach (the reference build has NDEBUG); the asserts are left out.

    if be.total_frame_size < tot || be.total_frame_size > MAXFRAMESIZE as i32 {
        // disable tag, it wont fit
        ro.b_write_vbr_tag = 0;
        return;
    }

    for _ in 0..be.total_frame_size {
        add_dummy_byte(rw_stream, 0);
    }

    let v = &mut rw_quant.vbr_seek_table;
    v.sum = 0;
    v.seen = 0;
    v.want = 1;
    v.pos = 0;
    v.size = 400;
}

/// Creates the VBR tag: the bytes of the frame reserved by
/// [`init_vbr_tag`], for the output layer to write at the start of the MP3
/// data. `None` where upstream returns non-zero: no frame was encoded, the
/// tag is switched off, or `size_write` is 0.
///
/// Called once after encoding, when all threads have finished.
///
/// * `tl`: the data of the first thread (upstream's `RO.tl`). The header of
///   the tag frame takes its padding bit and mode extension from whatever
///   frame that thread encoded last, although the reserved frame never has
///   a padding byte.
/// * `frame_num`: `RW.frameNum`. `num_samples_padding`:
///   `RW.num_samples_padding`.
/// * `addtag_len`: `BE.addtagInfo.addtagLen`, the length of the data
///   appended through `MC_ADDTAG`; the LAME tag subtracts it from the music
///   length.
/// * `size_write`: the number of bytes of MP3 data written. Upstream has a
///   32-bit `size_t` here; the port truncates to 32 bits likewise.
///
/// Upstream's parameter `nVbrScale` is not used by its code and is left
/// out: the flags announce a VBR scale, but the four bytes in its place are
/// the first bytes of what follows, "GOGO" or the quality of the LAME tag.
///
/// Ported from `CreateVbrTag()` in vbrtag.c.
#[allow(clippy::too_many_arguments)]
pub fn create_vbr_tag(
    ro: &Ro,
    be: &Be,
    tl: &ThreadData,
    rw: &RwQuant,
    frame_num: i32,
    num_samples_padding: i32,
    addtag_len: i32,
    size_write: usize,
) -> Option<Vec<u8>> {
    let mut bt_toc = [0u8; NUMTOCENTRIES];
    let mut pbt_stream_buffer = [0u8; MAXFRAMESIZE];
    let mut p_vbr_tag = VBR_TAG;
    let mut crc: u16 = 0x00;

    if rw.vbr_seek_table.pos <= 0 || ro.b_write_vbr_tag == 0 {
        return None;
    }

    // Get file size
    let l_file_size = size_write as u32 as i32;

    // Abort if file has zero length. Yes, it can happen :)
    if l_file_size == 0 {
        return None;
    }

    // the default VBR header. 48 kbps layer III, no padding, no crc
    // but sampling freq, mode andy copyright/copy protection taken
    // from first valid frame
    pbt_stream_buffer[0] = 0xff;
    pbt_stream_buffer[1] = if ro.out_samplerate < 16000 {
        0xE0
    } else {
        0xF0
    };
    // version, layer (4 - 3: Layer3), no error protection
    pbt_stream_buffer[1] |= ((ro.version << 3) | (LAYER3 << 1) | 1) as u8;

    let bitrate = tag_frame_bitrate(ro);
    if ro.vbr == VBR_OFF {
        p_vbr_tag = VBR_TAG2;
    }
    let bbyte = 16 * bitrate_index(bitrate, ro.version);

    pbt_stream_buffer[2] = (bbyte | (ro.samplerate_index << 2) | (tl.padding << 1)) as u8;

    pbt_stream_buffer[3] =
        ((ro.mode << 6) | (tl.mode_ext << 4) | (COPYRIGHT << 3) | (ORIGINAL << 2) | ro.emphasis)
            as u8;

    xing_seek_table(&rw.vbr_seek_table, &mut bt_toc);

    // Start writing the tag after the zero frame
    let mut n_stream_index = be.n_zero_stream_size as usize;

    // Put Vbr tag
    pbt_stream_buffer[n_stream_index..n_stream_index + 4].copy_from_slice(p_vbr_tag);
    n_stream_index += 4;

    // Put header flags
    create_i4(
        &mut pbt_stream_buffer[n_stream_index..],
        FRAMES_FLAG + BYTES_FLAG + TOC_FLAG + VBR_SCALE_FLAG,
    );
    n_stream_index += 4;

    // Put Total Number of frames
    create_i4(&mut pbt_stream_buffer[n_stream_index..], frame_num);
    n_stream_index += 4;

    // Put Total file size
    create_i4(&mut pbt_stream_buffer[n_stream_index..], l_file_size);
    n_stream_index += 4;

    // Put TOC
    pbt_stream_buffer[n_stream_index..n_stream_index + NUMTOCENTRIES].copy_from_slice(&bt_toc);
    n_stream_index += NUMTOCENTRIES;

    // work out CRC so far: initially crc = 0
    for &byte in &pbt_stream_buffer[..n_stream_index] {
        crc = crc_update_lookup(byte, crc);
    }

    // Put GOGO ID
    if ro.b_write_lame_tag != 0 {
        n_stream_index += create_lame_vbr(
            ro,
            be,
            &mut pbt_stream_buffer[n_stream_index..],
            num_samples_padding,
            addtag_len,
            l_file_size,
            crc,
        );
        debug_assert!(n_stream_index < MAXFRAMESIZE);
    } else {
        let mut str1 = [0u8; 20];
        str1[..4].copy_from_slice(b"GOGO");
        pbt_stream_buffer[n_stream_index..n_stream_index + 20].copy_from_slice(&str1);
    }

    // init_vbr_tag() keeps the size within the buffer, or switches the tag
    // off.
    let total_frame_size = be.total_frame_size as usize;
    debug_assert!(total_frame_size <= MAXFRAMESIZE);
    Some(pbt_stream_buffer[..total_frame_size.min(MAXFRAMESIZE)].to_vec())
}

/// Jonathan Dee 2001/08/31.
///
/// Writes the LAME info: mini version + info on various switches used.
/// Returns the number of bytes written to `pbt_stream_buffer`.
///
/// * `n_filesize`: upstream's `sizeWrite` as an `int`.
/// * `crc`: computation of crc-16 of Lame Tag so far (starting at frame
///   sync).
///
/// Ported from `CreateLameVBR()` in vbrtag.c.
fn create_lame_vbr(
    ro: &Ro,
    be: &Be,
    pbt_stream_buffer: &mut [u8],
    num_samples_padding: i32,
    addtag_len: i32,
    n_filesize: i32,
    mut crc: u16,
) -> usize {
    let mut n_bytes_written = 0usize;

    let enc_delay: i32 = if 1 == ro.version { 576 } else { 288 }; // encoder delay
    let enc_padding: i32 = num_samples_padding; // encoder padding

    // recall: VBR_q is for example set by the switch -v,
    // quality by -q
    let mut n_quality: i32 = 100 - 10 * be.vbr_q - be.quality;

    let sz_version: &[u8; 9] = b"LAME3.92\0";
    // numbering different in vbr_mode vs. Lame tag
    let vbr_type_translator: [u8; 7] = [1, 5, 3, 2, 4, 0, 3];

    // Upstream converts the `double` to `unsigned char`, which the reference
    // build does through `int`.
    let lowpass = be.lowpassfreq as f64 / 100.0 + 0.5;
    let n_lowpass = double_to_int(if lowpass > 255.0 { 255.0 } else { lowpass }) as u8;

    let n_noise_shaping = ro.noise_shaping as u8;

    // if ABR, {store bitrate <=255} else { store "-b"}
    let n_abr_bitrate = ro.brate;

    // revision and vbr method
    let n_vbr: u8 = if ro.vbr >= 0 && (ro.vbr as usize) < vbr_type_translator.len() {
        vbr_type_translator[ro.vbr as usize]
    } else {
        0x00 // unknown.
    };
    let n_revision: u8 = 0x00;
    let n_rev_method: u8 = 0x10 * n_revision + n_vbr;

    // ATH type, experimental psy tuning, safe joint and the nogap flags are
    // all 0 in upstream.
    let n_flags: u8 = 0;

    if n_quality < 0 {
        n_quality = 0;
    }

    // stereo mode field... a bit ugly.
    let n_stereo_mode: i32 = match ro.mode {
        MONO => 0,
        STEREO => 1,
        DUAL_CHANNEL => 2,
        JOINT_STEREO => 3,
        _ => 7,
    };

    // Intensity stereo : nStereoMode = 6. IS is not implemented

    let n_source_freq: i32 = if be.inp_freq_hz <= 32000 {
        0x00
    } else if be.inp_freq_hz == 48000 {
        0x02
    } else if be.inp_freq_hz > 48000 {
        0x03
    } else {
        0x01 // default is 44100Hz.
    };

    let b_non_optimal: i32 = 0;
    let n_misc: u8 = (n_noise_shaping as i32
        + (n_stereo_mode << 2)
        + (b_non_optimal << 5)
        + (n_source_freq << 6)) as u8;

    // omit current frame
    let n_music_length: i32 = n_filesize.wrapping_sub(addtag_len);

    // Write all this information into the stream
    create_i4(&mut pbt_stream_buffer[n_bytes_written..], n_quality);
    n_bytes_written += 4;

    pbt_stream_buffer[n_bytes_written..n_bytes_written + 9].copy_from_slice(sz_version);
    n_bytes_written += 9;

    pbt_stream_buffer[n_bytes_written] = n_rev_method;
    n_bytes_written += 1;

    pbt_stream_buffer[n_bytes_written] = n_lowpass;
    n_bytes_written += 1;

    // peak signal amplitude: 0.0f
    pbt_stream_buffer[n_bytes_written..n_bytes_written + 4].copy_from_slice(&[0; 4]);
    n_bytes_written += 4;

    // radio replay gain
    create_i2(&mut pbt_stream_buffer[n_bytes_written..], 0);
    n_bytes_written += 2;

    // audiophile replay gain
    create_i2(&mut pbt_stream_buffer[n_bytes_written..], 0);
    n_bytes_written += 2;

    pbt_stream_buffer[n_bytes_written] = n_flags;
    n_bytes_written += 1;

    if n_abr_bitrate >= 255 {
        pbt_stream_buffer[n_bytes_written] = 0xFF;
    } else {
        pbt_stream_buffer[n_bytes_written] = n_abr_bitrate as u8;
    }
    n_bytes_written += 1;

    pbt_stream_buffer[n_bytes_written] = (enc_delay >> 4) as u8;
    pbt_stream_buffer[n_bytes_written + 1] = ((enc_delay << 4) + (enc_padding >> 8)) as u8;
    pbt_stream_buffer[n_bytes_written + 2] = enc_padding as u8;

    n_bytes_written += 3;

    pbt_stream_buffer[n_bytes_written] = n_misc;
    n_bytes_written += 1;

    // unused in rev0
    pbt_stream_buffer[n_bytes_written..n_bytes_written + 3].copy_from_slice(&[0; 3]);
    n_bytes_written += 3;

    create_i4(&mut pbt_stream_buffer[n_bytes_written..], n_music_length);
    n_bytes_written += 4;

    // music CRC
    create_i2(&mut pbt_stream_buffer[n_bytes_written..], 0);
    n_bytes_written += 2;

    // Calculate tag CRC.... must be done here, since it includes
    // previous information
    for &byte in &pbt_stream_buffer[..n_bytes_written] {
        crc = crc_update_lookup(byte, crc);
    }

    create_i2(&mut pbt_stream_buffer[n_bytes_written..], crc as i32);
    n_bytes_written += 2;

    n_bytes_written
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::init_bit_stream_w;

    #[test]
    fn crc16() {
        // CRC-16/ARC check value
        let crc = b"123456789"
            .iter()
            .fold(0u16, |crc, &b| crc_update_lookup(b, crc));
        assert_eq!(crc, 0xBB3D);
    }

    #[test]
    fn double_to_int_is_cvttsd2si() {
        assert_eq!(double_to_int(255.99), 255);
        assert_eq!(double_to_int(-0.99), 0);
        assert_eq!(double_to_int(-1.5), -1);
        assert_eq!(double_to_int(2147483647.5), 2147483647);
        assert_eq!(double_to_int(2147483648.0), i32::MIN);
        assert_eq!(double_to_int(-2147483648.9), i32::MIN);
        assert_eq!(double_to_int(f64::INFINITY), i32::MIN);
        assert_eq!(double_to_int(f64::NAN), i32::MIN);
    }

    #[test]
    fn big_endian() {
        let mut buf = [0u8; 6];
        create_i4(&mut buf, 0x0102_0304);
        create_i2(&mut buf[4..], 0x1_A0B0);
        assert_eq!(buf, [1, 2, 3, 4, 0xA0, 0xB0]);
        create_i4(&mut buf, -2);
        assert_eq!(buf[..4], [0xFF, 0xFF, 0xFF, 0xFE]);
    }

    fn seek_table() -> VbrSeekInfo {
        let mut v = RwQuant::new().vbr_seek_table;
        v.want = 1;
        v.size = 400;
        v
    }

    #[test]
    fn bag_is_halved_when_full() {
        let mut v = seek_table();
        for _ in 0..399 {
            add_vbr(&mut v, 128);
        }
        assert_eq!((v.pos, v.want, v.seen), (399, 1, 0));
        assert_eq!(v.bag[398], 399 * 128);
        // the 400th entry fills the bag: every second entry stays
        add_vbr(&mut v, 128);
        assert_eq!((v.pos, v.want, v.seen), (200, 2, 0));
        assert_eq!(v.bag[0], 2 * 128);
        assert_eq!(v.bag[199], 400 * 128);
        add_vbr(&mut v, 128);
        assert_eq!((v.pos, v.seen), (200, 1));
        add_vbr(&mut v, 128);
        assert_eq!((v.pos, v.seen), (201, 0));
        assert_eq!(v.bag[200], 402 * 128);
        assert_eq!(v.sum, 402 * 128);
    }

    #[test]
    fn toc_of_constant_bitrate_is_linear() {
        let mut v = seek_table();
        for _ in 0..100 {
            add_vbr(&mut v, 128);
        }
        let mut toc = [0xEEu8; NUMTOCENTRIES];
        xing_seek_table(&v, &mut toc);
        // entry 0 is not written
        assert_eq!(toc[0], 0xEE);
        for (i, &t) in toc.iter().enumerate().skip(1) {
            // bag[i] is the sum after i + 1 frames; i / 100.0f * 100 may
            // round to the entry before
            let ideal = (256 * (i + 1) / 100) as i32;
            assert!((t as i32 - ideal).abs() <= 3, "entry {i}: {t}");
            assert!(i == 1 || toc[i - 1] <= t, "entry {i}: {t}");
        }

        let empty = seek_table();
        let mut toc = [0xEEu8; NUMTOCENTRIES];
        xing_seek_table(&empty, &mut toc);
        assert_eq!(toc, [0xEE; NUMTOCENTRIES]);
    }

    fn cbr_ro(brate: i32) -> Ro {
        let mut ro = Ro::zeroed();
        ro.version = 1;
        ro.out_samplerate = 44100;
        ro.samplerate_index = 0;
        ro.mode = JOINT_STEREO;
        ro.channels_out = 2;
        ro.mode_gr = 2;
        ro.sideinfo_len = 36;
        ro.vbr = VBR_OFF;
        ro.brate = brate;
        ro.b_write_vbr_tag = 1;
        ro
    }

    #[test]
    fn tag_is_dropped_when_its_frame_does_not_fit() {
        // (bitrate, size of the frame, tag kept)
        for (brate, size, kept) in [
            (32, 104, false),
            (56, 182, false),
            (64, 208, true),
            (128, 417, true),
            (160, 522, true),
            (192, 626, false),
            (320, 1044, false),
        ] {
            let mut ro = cbr_ro(brate);
            let mut be = Be::default();
            let mut rw_quant = RwQuant::new();
            let mut rw_stream = RwStream::new();
            init_bit_stream_w(&mut rw_stream);
            init_vbr_tag(&mut ro, &mut be, &mut rw_quant, &mut rw_stream);
            assert_eq!(be.n_zero_stream_size, 36);
            assert_eq!(be.total_frame_size, size, "{brate} kbps");
            assert_eq!(ro.b_write_vbr_tag != 0, kept, "{brate} kbps");
            let reserved = if kept { size as usize } else { 0 };
            assert_eq!(rw_stream.buf_byte_ptr, reserved, "{brate} kbps");
            // the seek table is only set up when the tag is kept
            let want = if kept { 1 } else { 0 };
            assert_eq!(rw_quant.vbr_seek_table.want, want, "{brate} kbps");
        }
    }

    #[test]
    fn info_tag_layout() {
        let mut ro = cbr_ro(128);
        let mut be = Be::default();
        let mut rw_quant = RwQuant::new();
        let mut rw_stream = RwStream::new();
        init_bit_stream_w(&mut rw_stream);
        init_vbr_tag(&mut ro, &mut be, &mut rw_quant, &mut rw_stream);
        let mut tl = ThreadData::new(0, 9);

        // no frame yet, or nothing written: no tag
        assert!(create_vbr_tag(&ro, &be, &tl, &rw_quant, 0, 0, 0, 1000).is_none());
        add_vbr_frame(&ro, &mut rw_quant, 9);
        add_vbr_frame(&ro, &mut rw_quant, 9);
        assert!(create_vbr_tag(&ro, &be, &tl, &rw_quant, 2, 0, 0, 0).is_none());

        // the padding bit of the last frame of thread 0 ends up in the header
        tl.padding = 1;
        tl.mode_ext = 2;
        let tag = create_vbr_tag(&ro, &be, &tl, &rw_quant, 2, 0, 0, 0x0102_0304).unwrap();
        assert_eq!(tag.len(), 417);
        assert_eq!(tag[..4], [0xFF, 0xFB, 0x92, 0x64]);
        assert!(tag[4..36].iter().all(|&b| b == 0));
        assert_eq!(&tag[36..40], b"Info");
        assert_eq!(tag[40..44], [0, 0, 0, 0x0F]);
        assert_eq!(tag[44..48], [0, 0, 0, 2]);
        assert_eq!(tag[48..52], [1, 2, 3, 4]);
        // toc: entry 0 stays 0; two frames of the same bitrate
        assert_eq!(tag[52], 0);
        assert_eq!(tag[53], 128);
        assert_eq!(tag[52 + 49], 128);
        assert_eq!(tag[52 + 50], 255);
        assert_eq!(&tag[152..156], b"GOGO");
        assert!(tag[156..].iter().all(|&b| b == 0));

        // switched off after the fact
        ro.b_write_vbr_tag = 0;
        assert!(create_vbr_tag(&ro, &be, &tl, &rw_quant, 2, 0, 0, 1000).is_none());
    }

    #[test]
    fn lame_tag_layout() {
        let mut ro = cbr_ro(128);
        ro.b_write_lame_tag = 1;
        ro.noise_shaping = 1;
        let mut be = Be {
            quality: 5,
            vbr_q: 4,
            lowpassfreq: 16000,
            inp_freq_hz: 44100,
            ..Be::default()
        };
        let mut rw_quant = RwQuant::new();
        let mut rw_stream = RwStream::new();
        init_bit_stream_w(&mut rw_stream);
        init_vbr_tag(&mut ro, &mut be, &mut rw_quant, &mut rw_stream);
        add_vbr_frame(&ro, &mut rw_quant, 9);
        let tl = ThreadData::new(0, 9);
        let tag = create_vbr_tag(&ro, &be, &tl, &rw_quant, 1, 0x123, 16, 1016).unwrap();

        let lame = &tag[152..188];
        assert_eq!(lame[..4], [0, 0, 0, 55]); // 100 - 10 * 4 - 5
        assert_eq!(&lame[4..13], b"LAME3.92\0");
        assert_eq!(lame[13], 1); // CBR
        assert_eq!(lame[14], 160); // lowpass / 100
        assert!(lame[15..24].iter().all(|&b| b == 0));
        assert_eq!(lame[24], 128); // bitrate
        assert_eq!(lame[25..28], [0x24, 0x01, 0x23]); // delay 576, padding 0x123
        assert_eq!(lame[28], 1 + (3 << 2) + (1 << 6)); // noise shaping, joint, 44.1 kHz
        assert_eq!(lame[29..32], [0, 0, 0]);
        assert_eq!(lame[32..36], [0, 0, 0x03, 0xE8]); // 1016 - 16
        // music CRC 0, then the CRC of everything before it
        assert_eq!(tag[188..190], [0, 0]);
        let crc = tag[..190]
            .iter()
            .fold(0u16, |crc, &b| crc_update_lookup(b, crc));
        assert_eq!(tag[190..192], crc.to_be_bytes());
        assert!(tag[192..].iter().all(|&b| b == 0));
    }
}
