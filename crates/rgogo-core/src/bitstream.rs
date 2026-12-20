/*
 *	MP3 bitstream Output interface for LAME / GOGO
 *
 *	Copyright (c) 1999 Takehiro TOMINAGA
 *	Copyright (c) 2001,2002,2003 gogo-developer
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

//! Ported from `engine/bitstream.c`.
//!
//! Everything here runs in the last critical region, which owns
//! [`RwStream`]. Upstream's writers keep the bits that do not fill a byte yet
//! in a local `int bit_buf` (with `bit_idx` counting them), which they load
//! from the byte at `RW.bs.buf_byte_ptr` on entry and store back there on
//! exit; the port keeps that scheme, including the 32-bit wrap of `bit_buf`.

use crate::state::{
    GrInfo, LAME_MAXMP3BUFFER, MAX_HEADER_BUF, NORM_TYPE, Ro, RwStream, SBPSY_S, SHORT_TYPE,
    ThreadData,
};
use crate::tables::{HT, SLEN1_TAB, SLEN2_TAB};

/// This is the scfsi_band table from 2.4.2.7 of the IS.
///
/// Ported from `scfsi_band` in bitstream.c.
pub const SCFSI_BAND: [usize; 5] = [0, 6, 11, 16, 21];

/// Upstream's `->next` of the ring of header buffers.
#[inline]
fn next_header(index: usize) -> usize {
    (index + 1) % MAX_HEADER_BUF
}

/// `bit_buf = *RW.bs.buf_byte_ptr, bit_idx = RW.bs.bit_idx`: the entry of
/// every writer in bitstream.c.
#[inline]
fn load_bits(rw: &RwStream) -> (i32, i32) {
    (rw.buf[rw.buf_byte_ptr] as i32, rw.bit_idx)
}

/// `*RW.bs.buf_byte_ptr = bit_buf; RW.bs.bit_idx = bit_idx`: the exit of
/// every writer in bitstream.c.
#[inline]
fn store_bits(rw: &mut RwStream, bit_buf: i32, bit_idx: i32) {
    rw.buf[rw.buf_byte_ptr] = bit_buf as u8;
    rw.bit_idx = bit_idx;
}

/// `*RW.bs.buf_byte_ptr++ = value`.
#[inline]
fn put_byte(rw: &mut RwStream, value: i32) {
    rw.buf[rw.buf_byte_ptr] = value as u8;
    rw.buf_byte_ptr += 1;
}

/// Called before every byte of main data: when the bytes up to the next
/// frame header have all been written, the header and side information of
/// that frame go out first.
///
/// Ported from the macro `putheader_bits()` in bitstream.c.
#[inline]
fn putheader_bits(ro: &Ro, rw: &mut RwStream) {
    if rw.header[rw.w_ptr].write_period == 0 {
        let len = ro.sideinfo_len as usize;
        let at = rw.buf_byte_ptr;
        rw.buf[at..at + len].copy_from_slice(&rw.header[rw.w_ptr].buf[..len]);
        rw.buf_byte_ptr += len;
        rw.w_ptr = next_header(rw.w_ptr);
    }
    rw.header[rw.w_ptr].write_period -= 1;
}

/// Writes out the whole bytes held in `bit_buf`.
///
/// Ported from the loop `while (8 <= bit_idx) { putheader_bits(); ... }`
/// that follows every addition to `bit_buf` in bitstream.c.
#[inline]
fn put_whole_bytes(ro: &Ro, rw: &mut RwStream, bit_buf: i32, bit_idx: &mut i32) {
    while 8 <= *bit_idx {
        putheader_bits(ro, rw);
        *bit_idx -= 8;
        put_byte(rw, bit_buf.wrapping_shr(*bit_idx as u32));
    }
}

/// Some combinations of bitrate, Fs, and stereo make it impossible to stuff
/// out a frame using just main_data, due to the limited number of bits to
/// indicate main_data_length. In these situations, we put stuffing bits into
/// the ancillary data...
///
/// Ported from `drain_into_ancillary()` in bitstream.c.
fn drain_into_ancillary(ro: &Ro, rw: &mut RwStream, mut remaining_bits: i32) {
    let (mut bit_buf, mut bit_idx) = load_bits(rw);
    debug_assert!(remaining_bits >= 0);

    while remaining_bits >= 16 {
        putheader_bits(ro, rw);
        bit_buf = bit_buf.wrapping_shl(8);
        bit_buf |= 0x47;
        put_byte(rw, bit_buf.wrapping_shr(bit_idx as u32));

        putheader_bits(ro, rw);
        bit_buf = bit_buf.wrapping_shl(8);
        bit_buf |= 0x4F;
        put_byte(rw, bit_buf.wrapping_shr(bit_idx as u32));

        remaining_bits -= 16;
    }
    while remaining_bits >= 1 {
        bit_buf = bit_buf.wrapping_shl(1);
        bit_buf |= rw.ancillary_flag;
        bit_idx += 1;
        rw.ancillary_flag ^= 1;
        remaining_bits -= 1;
    }
    put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);
    debug_assert!(bit_idx < 8);
    store_bits(rw, bit_buf, bit_idx);
}

/// Fills the bits that `part2_3_length` was enlarged by with ones.
///
/// Ported from `drain_unused_part2_3()` in bitstream.c.
fn drain_unused_part2_3(ro: &Ro, rw: &mut RwStream, mut remaining_bits: i32) {
    let (mut bit_buf, mut bit_idx) = load_bits(rw);
    debug_assert!(remaining_bits >= 0);

    while remaining_bits >= 16 {
        putheader_bits(ro, rw);
        bit_buf = bit_buf.wrapping_shl(8);
        bit_buf |= 0xFF;
        put_byte(rw, bit_buf.wrapping_shr(bit_idx as u32));

        putheader_bits(ro, rw);
        bit_buf = bit_buf.wrapping_shl(8);
        bit_buf |= 0xFF;
        put_byte(rw, bit_buf.wrapping_shr(bit_idx as u32));

        remaining_bits -= 16;
    }
    while remaining_bits >= 1 {
        bit_buf = bit_buf.wrapping_shl(1);
        bit_buf |= 1;
        bit_idx += 1;
        remaining_bits -= 1;
    }
    put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);
    debug_assert!(bit_idx < 8);
    store_bits(rw, bit_buf, bit_idx);
}

/// Writes the frame header and the side information of the frame into the
/// next free header buffer; `putheader_bits()` copies it into the stream
/// when its turn comes.
///
/// Like upstream, this replaces the internal table number 14 in
/// `table_select` by 16, the number the bitstream uses, so `tl` is written.
///
/// Ported from `encodeSideInfo2()` in bitstream.c.
fn encode_side_info2(ro: &Ro, tl: &mut ThreadData, rw: &mut RwStream, bits_per_frame: i32) {
    let hbuf = &mut rw.header[rw.h_ptr].buf;
    let mut bp = 0usize;
    // `*bp++ = value`; `data` is a 32-bit `int` that upstream lets wrap, and
    // only its low bits above `bits` are ever written.
    macro_rules! put {
        ($value:expr) => {{
            hbuf[bp] = ($value) as u8;
            bp += 1;
        }};
    }
    macro_rules! add {
        ($data:ident, $shift:expr, $value:expr) => {{
            $data = $data.wrapping_shl($shift);
            $data |= $value;
        }};
    }
    let mut data: i32;
    let mut bits: i32;

    put!(0xFF);
    data = if ro.out_samplerate < 16000 {
        0x0E << 1
    } else {
        0x0F << 1
    };
    data |= ro.version;
    add!(data, 2, 4 - 3 /* layer3 */);
    add!(data, 1, 1); // !error_protection
    put!(data);
    data = tl.bitrate_index;
    add!(data, 2, ro.samplerate_index);
    add!(data, 1, tl.padding);
    data = data.wrapping_shl(1); // 0 extension
    put!(data);
    data = ro.mode;
    add!(data, 2, tl.mode_ext);
    add!(data, 1, 0); // COPYRIGHT
    add!(data, 1, 1); // ORIGINAL
    add!(data, 2, ro.emphasis);
    put!(data);

    if ro.version == 1 {
        // MPEG1
        debug_assert!(rw.main_data_begin >= 0);
        data = rw.main_data_begin;
        bits = 9;
        bits -= 8;
        put!(data.wrapping_shr(bits as u32));

        if ro.channels_out == 2 {
            data = data.wrapping_shl(3); // private_bits
            add!(data, 1, tl.l3_side.scfsi[0][0]);
            add!(data, 1, tl.l3_side.scfsi[0][1]);
            add!(data, 1, tl.l3_side.scfsi[0][2]);
            add!(data, 1, tl.l3_side.scfsi[0][3]);
            add!(data, 1, tl.l3_side.scfsi[1][0]);
            put!(data.wrapping_shr(bits as u32));

            add!(data, 1, tl.l3_side.scfsi[1][1]);
            add!(data, 1, tl.l3_side.scfsi[1][2]);
            add!(data, 1, tl.l3_side.scfsi[1][3]);
            bits += 3;
        } else {
            data = data.wrapping_shl(5); // private_bits
            add!(data, 1, tl.l3_side.scfsi[0][0]);
            add!(data, 1, tl.l3_side.scfsi[0][1]);
            add!(data, 1, tl.l3_side.scfsi[0][2]);
            put!(data.wrapping_shr(bits as u32));

            add!(data, 1, tl.l3_side.scfsi[0][3]);
            bits += 1;
        }

        for gr in 0..2 {
            for ch in 0..ro.channels_out as usize {
                let additional = tl.additional_part2_3_length[gr][ch];
                let gi = &mut tl.l3_side.tt[gr][ch];
                add!(data, 12, gi.part2_3_length + additional);
                bits += 12;
                bits -= 8;
                put!(data.wrapping_shr(bits as u32));
                add!(data, 9, gi.big_values / 2);
                bits += 9;
                bits -= 8;
                put!(data.wrapping_shr(bits as u32));
                add!(data, 8, gi.global_gain);
                put!(data.wrapping_shr(bits as u32));
                add!(data, 4, gi.scalefac_compress);
                add!(data, 1, gi.window_switching_flag);
                bits += 5;
                bits -= 8;
                put!(data.wrapping_shr(bits as u32));

                if gi.table_select[0] == 14 {
                    gi.table_select[0] = 16;
                }
                if gi.table_select[1] == 14 {
                    gi.table_select[1] = 16;
                }
                if gi.window_switching_flag != 0 {
                    add!(data, 2, gi.block_type);
                    data = data.wrapping_shl(1); // gi->mixed_block_flag = 0
                    add!(data, 5, gi.table_select[0]);
                    put!(data.wrapping_shr(bits as u32));
                    add!(data, 5, gi.table_select[1]);
                    add!(data, 3, gi.subblock_gain[0]);
                    put!(data.wrapping_shr(bits as u32));
                    add!(data, 3, gi.subblock_gain[1]);
                    add!(data, 3, gi.subblock_gain[2]);
                    bits += 6;
                    bits -= 8;
                    put!(data.wrapping_shr(bits as u32));
                } else {
                    debug_assert!(gi.block_type == NORM_TYPE);
                    debug_assert!((gi.region0_count as u32) < 16 && (gi.region1_count as u32) < 8);

                    if gi.table_select[2] == 14 {
                        gi.table_select[2] = 16;
                    }

                    add!(data, 5, gi.table_select[0]);
                    add!(data, 5, gi.table_select[1]);
                    bits += 10;
                    bits -= 8;
                    put!(data.wrapping_shr(bits as u32));
                    add!(data, 5, gi.table_select[2]);
                    add!(data, 4, gi.region0_count);
                    bits += 9;
                    bits -= 8;
                    put!(data.wrapping_shr(bits as u32));
                    add!(data, 3, gi.region1_count);
                    bits += 3;
                    bits -= 8;
                    put!(data.wrapping_shr(bits as u32));
                }
                add!(data, 1, gi.preflag);
                add!(data, 1, gi.scalefac_scale);
                add!(data, 1, gi.count1table_select);
                bits += 3;
            }
        }
    } else {
        // MPEG2
        debug_assert!(rw.main_data_begin >= 0);
        put!(rw.main_data_begin);
        data = 0; // private_bits
        bits = ro.channels_out;

        let gr = 0;
        for ch in 0..ro.channels_out as usize {
            let additional = tl.additional_part2_3_length[gr][ch];
            let gi = &mut tl.l3_side.tt[gr][ch];

            add!(data, 12, gi.part2_3_length + additional);
            bits += 12;
            bits -= 8;
            put!(data.wrapping_shr(bits as u32));
            add!(data, 9, gi.big_values / 2);
            bits += 9;
            bits -= 8;
            put!(data.wrapping_shr(bits as u32));
            add!(data, 8, gi.global_gain);
            put!(data.wrapping_shr(bits as u32));
            add!(data, 9, gi.scalefac_compress);
            bits += 9;
            bits -= 8;
            put!(data.wrapping_shr(bits as u32));
            add!(data, 1, gi.window_switching_flag);
            bits += 1;
            bits -= 8;
            put!(data.wrapping_shr(bits as u32));

            if gi.window_switching_flag != 0 {
                add!(data, 2, gi.block_type);
                data = data.wrapping_shl(1); // gi->mixed_block_flag
                if gi.table_select[0] == 14 {
                    gi.table_select[0] = 16;
                }
                add!(data, 5, gi.table_select[0]);
                put!(data.wrapping_shr(bits as u32));

                if gi.table_select[1] == 14 {
                    gi.table_select[1] = 16;
                }
                add!(data, 5, gi.table_select[1]);
                add!(data, 3, gi.subblock_gain[0]);
                put!(data.wrapping_shr(bits as u32));

                add!(data, 3, gi.subblock_gain[1]);
                add!(data, 3, gi.subblock_gain[2]);
                bits += 6;
            } else {
                if gi.table_select[0] == 14 {
                    gi.table_select[0] = 16;
                }
                add!(data, 5, gi.table_select[0]);
                if gi.table_select[1] == 14 {
                    gi.table_select[1] = 16;
                }
                add!(data, 5, gi.table_select[1]);
                bits += 10;
                bits -= 8;
                put!(data.wrapping_shr(bits as u32));

                if gi.table_select[2] == 14 {
                    gi.table_select[2] = 16;
                }
                add!(data, 5, gi.table_select[2]);
                debug_assert!((gi.region0_count as u32) < 16);
                debug_assert!((gi.region1_count as u32) < 8);
                add!(data, 4, gi.region0_count);
                bits += 9;
                bits -= 8;
                put!(data.wrapping_shr(bits as u32));

                add!(data, 3, gi.region1_count);
                bits += 3;
            }
            add!(data, 1, gi.scalefac_scale);
            add!(data, 1, gi.count1table_select);
            bits += 2;
            bits -= 8;
            put!(data.wrapping_shr(bits as u32));
        }
    }
    debug_assert!((bits & 7) == 0);
    while bits != 0 {
        bits -= 8;
        put!(data.wrapping_shr(bits as u32));
    }
    debug_assert!(bp == ro.sideinfo_len as usize);

    rw.h_ptr = next_header(rw.h_ptr);
    rw.header[rw.h_ptr].write_period = bits_per_frame / 8 - ro.sideinfo_len;
    debug_assert!(rw.h_ptr != rw.w_ptr); // MAX_HEADER_BUF is too small.
}

/// Writes the count1 area. Upstream returns the number of bits written,
/// which no caller uses; the port returns nothing.
///
/// `xr_sign` holds 0 for a positive and all ones (-1) for a negative
/// coefficient, so subtracting it appends the sign bit.
///
/// Ported from `huffman_coder_count1()` in bitstream.c.
fn huffman_coder_count1(
    ro: &Ro,
    rw: &mut RwStream,
    ix: &[i32; 576],
    gi: &GrInfo,
    xr_sign: &[u32; 576],
) {
    let h = &HT[(gi.count1table_select + 32) as usize];
    let (mut bit_buf, mut bit_idx) = load_bits(rw);

    let mut at = gi.big_values as usize;
    debug_assert!(gi.count1table_select < 2);

    let mut i = (gi.count1 - gi.big_values) / 4;
    while i > 0 {
        let mut huffbits: i32 = 0;
        let mut p = 0usize;
        if ix[at] != 0 {
            p += 8;
            huffbits = huffbits.wrapping_sub(xr_sign[at] as i32);
        }
        if ix[at + 1] != 0 {
            p += 4;
            huffbits = huffbits
                .wrapping_mul(2)
                .wrapping_sub(xr_sign[at + 1] as i32);
        }
        if ix[at + 2] != 0 {
            p += 2;
            huffbits = huffbits
                .wrapping_mul(2)
                .wrapping_sub(xr_sign[at + 2] as i32);
        }
        if ix[at + 3] != 0 {
            p += 1;
            huffbits = huffbits
                .wrapping_mul(2)
                .wrapping_sub(xr_sign[at + 3] as i32);
        }
        at += 4;

        let hlen = h.hlen[p] as i32;
        bit_buf = bit_buf.wrapping_shl(hlen as u32);
        bit_buf |= huffbits.wrapping_add(h.table[p] as i32);
        bit_idx += hlen;
        put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);
        i -= 1;
    }
    debug_assert!(bit_idx < 8);
    store_bits(rw, bit_buf, bit_idx);
}

/// Implements the pseudocode of page 98 of the IS.
///
/// Ported from `Huffmancodebits()` in bitstream.c.
fn huffmancodebits(
    ro: &Ro,
    rw: &mut RwStream,
    tableindex: i32,
    start: i32,
    end: i32,
    ix: &[i32; 576],
    xr_sign: &[u32; 576],
) {
    debug_assert!(tableindex < 32);
    if tableindex == 0 {
        return;
    }
    let h = &HT[tableindex as usize];
    let (mut bit_buf, mut bit_idx) = load_bits(rw);

    if tableindex > 15 {
        let linbits = h.xlen;

        // use ESC-words
        let mut i = start;
        while i < end {
            let at = i as usize;
            let mut x1 = ix[at];
            let mut x2 = ix[at + 1];
            let mut cbits: i32 = 0;
            let mut xbits1: i32 = 0;
            let mut ext1: i32 = 0;
            let mut xbits2: i32 = 0;
            let mut ext2: i32 = 0;

            if x1 != 0 {
                if x1 > 14 {
                    let linbits_x1 = x1 - 15;
                    debug_assert!(linbits_x1 <= h.linmax);
                    ext1 = linbits_x1;
                    xbits1 = linbits;
                    x1 = 15;
                }
                ext1 = ext1.wrapping_shl(1);
                ext1 |= i32::from(xr_sign[at] != 0);
                cbits -= 1;
                xbits1 += 1;
            }

            if x2 != 0 {
                if x2 > 14 {
                    let linbits_x2 = x2 - 15;
                    debug_assert!(linbits_x2 <= h.linmax);
                    ext2 = linbits_x2;
                    xbits2 = linbits;
                    x2 = 15;
                }
                ext2 = ext2.wrapping_shl(1);
                ext2 |= i32::from(xr_sign[at + 1] != 0);
                cbits -= 1;
                xbits2 += 1;
            }

            debug_assert!(((x1 | x2) as u32) < 16);

            x1 = x1 * 16 + x2;

            let code = h.table[x1 as usize] as i32;
            cbits += h.hlen[x1 as usize] as i32;

            // At most 19(-2) + 13(+1) + 13(+1) = 45 bits; with a 64-bit
            // register a single while() would do.
            bit_buf = bit_buf.wrapping_shl(cbits as u32);
            bit_buf |= code;
            bit_idx += cbits;
            put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);

            bit_buf = bit_buf.wrapping_shl(xbits1 as u32);
            bit_buf |= ext1;
            bit_idx += xbits1;
            put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);

            bit_buf = bit_buf.wrapping_shl(xbits2 as u32);
            bit_buf |= ext2;
            bit_idx += xbits2;
            put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);

            i += 2;
        }
    } else {
        let xlen = h.xlen;

        let mut i = start;
        while i < end {
            let at = i as usize;
            let x1 = ix[at];
            let x2 = ix[at + 1];

            debug_assert!(((x1 | x2) as u32) < 16);
            let x = (x1 * xlen + x2) as usize;
            let mut code = h.table[x] as i32; // t1HB..t15HB, 1 <= h->table[x1] <= 125
            let cbits = h.hlen[x] as i32; // 1 <= h->hlen[] <= 21

            if x1 != 0 {
                code = code.wrapping_shl(1);
                code |= i32::from(xr_sign[at] != 0);
            }
            if x2 != 0 {
                code = code.wrapping_shl(1);
                code |= i32::from(xr_sign[at + 1] != 0);
            }

            bit_buf = bit_buf.wrapping_shl(cbits as u32);
            bit_buf |= code;
            bit_idx += cbits;
            debug_assert!(bit_idx < 32);
            put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);

            i += 2;
        }
    }
    debug_assert!(bit_idx < 8);
    store_bits(rw, bit_buf, bit_idx);
}

/// Note the discussion of huffmancodebits() on pages 28 and 29 of the IS, as
/// well as the definitions of the side information on pages 26 and 27.
///
/// Ported from `ShortHuffmancodebits()` in bitstream.c.
fn short_huffmancodebits(
    ro: &Ro,
    rw: &mut RwStream,
    ix: &[i32; 576],
    gi: &GrInfo,
    xr_sign: &[u32; 576],
) {
    let mut region1_start = 3 * ro.scalefac_band.s[3];
    if region1_start > gi.big_values {
        region1_start = gi.big_values;
    }

    // short blocks do not have a region2
    huffmancodebits(ro, rw, gi.table_select[0], 0, region1_start, ix, xr_sign);
    huffmancodebits(
        ro,
        rw,
        gi.table_select[1],
        region1_start,
        gi.big_values,
        ix,
        xr_sign,
    );
}

/// Ported from `LongHuffmancodebits()` in bitstream.c.
fn long_huffmancodebits(
    ro: &Ro,
    rw: &mut RwStream,
    ix: &[i32; 576],
    gi: &GrInfo,
    xr_sign: &[u32; 576],
) {
    let bigvalues = gi.big_values;
    debug_assert!((0..=576).contains(&bigvalues));

    let mut i = gi.region0_count + 1;
    debug_assert!(i < 23);
    let mut region1_start = ro.scalefac_band.l[i as usize];
    i += gi.region1_count + 1;
    debug_assert!(i < 23);
    let mut region2_start = ro.scalefac_band.l[i as usize];

    if region1_start > bigvalues {
        region1_start = bigvalues;
    }

    if region2_start > bigvalues {
        region2_start = bigvalues;
    }

    huffmancodebits(ro, rw, gi.table_select[0], 0, region1_start, ix, xr_sign);
    huffmancodebits(
        ro,
        rw,
        gi.table_select[1],
        region1_start,
        region2_start,
        ix,
        xr_sign,
    );
    huffmancodebits(
        ro,
        rw,
        gi.table_select[2],
        region2_start,
        bigvalues,
        ix,
        xr_sign,
    );
}

/// The bits added to `part2_3_length` for the sake of WMP 6.4: up to 576 of
/// them are ones inside part2_3, the rest is ancillary data.
///
/// Ported from the block that ends each channel in `writeMainData()`.
fn drain_additional_part2_3(ro: &Ro, rw: &mut RwStream, additional: i32) {
    if additional != 0 {
        if 576 < additional {
            drain_unused_part2_3(ro, rw, 576);
            drain_into_ancillary(ro, rw, additional - 576);
        } else {
            drain_unused_part2_3(ro, rw, additional);
        }
    }
}

/// Writes the scalefactors and the Huffman codes of the frame.
///
/// Ported from `writeMainData()` in bitstream.c.
fn write_main_data(ro: &Ro, tl: &ThreadData, rw: &mut RwStream) {
    if ro.version == 1 {
        // MPEG 1
        for gr in 0..2 {
            for ch in 0..ro.channels_out as usize {
                let gi = &tl.l3_side.tt[gr][ch];
                let scalefac = &tl.scalefac[gr][ch];

                let slen1 = SLEN1_TAB[gi.scalefac_compress as usize]; // 0..4
                let slen2 = SLEN2_TAB[gi.scalefac_compress as usize]; // 0..3

                if gi.block_type == SHORT_TYPE {
                    let (mut bit_buf, mut bit_idx) = load_bits(rw);
                    for (sfb, s) in scalefac.s.iter().enumerate().take(SBPSY_S) {
                        let slen = if sfb < 6 { slen1 } else { slen2 }; // 0..4

                        debug_assert!(s[0] >= 0);
                        debug_assert!(s[1] >= 0);
                        debug_assert!(s[2] >= 0);

                        bit_buf = bit_buf.wrapping_shl(slen as u32);
                        bit_buf |= s[0];
                        bit_buf = bit_buf.wrapping_shl(slen as u32);
                        bit_buf |= s[1];
                        bit_buf = bit_buf.wrapping_shl(slen as u32);
                        bit_buf |= s[2];
                        bit_idx += 3 * slen;
                        debug_assert!(bit_idx <= 32);
                        put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);
                    }
                    debug_assert!(bit_idx < 8);
                    store_bits(rw, bit_buf, bit_idx);
                    short_huffmancodebits(ro, rw, &tl.l3_enc[gr][ch], gi, &tl.xr_sign[gr][ch]);
                } else {
                    let (mut bit_buf, mut bit_idx) = load_bits(rw);
                    for i in 0..SCFSI_BAND.len() - 1 {
                        if gr != 0 && tl.l3_side.scfsi[ch][i] != 0 {
                            continue;
                        }

                        for sfb in SCFSI_BAND[i]..SCFSI_BAND[i + 1] {
                            let slen = if sfb < 11 { slen1 } else { slen2 }; // 0..4

                            debug_assert!(scalefac.l[sfb] >= 0);
                            bit_buf = bit_buf.wrapping_shl(slen as u32);
                            bit_buf |= scalefac.l[sfb];
                            bit_idx += slen;
                        }
                        debug_assert!(bit_idx <= 32);
                        put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);
                    }
                    debug_assert!(bit_idx < 8);
                    store_bits(rw, bit_buf, bit_idx);
                    long_huffmancodebits(ro, rw, &tl.l3_enc[gr][ch], gi, &tl.xr_sign[gr][ch]);
                }
                huffman_coder_count1(ro, rw, &tl.l3_enc[gr][ch], gi, &tl.xr_sign[gr][ch]);
                drain_additional_part2_3(ro, rw, tl.additional_part2_3_length[gr][ch]);
            }
        }
    } else {
        // MPEG 2
        let gr = 0;
        for ch in 0..ro.channels_out as usize {
            let gi = &tl.l3_side.tt[gr][ch];
            let scalefac = &tl.scalefac[gr][ch];

            // Upstream dereferences the pointer without a check; the
            // quantizer sets it for every MPEG-2 granule.
            let sfb_partition_table = gi
                .sfb_partition_table
                .expect("sfb_partition_table is set for MPEG-2");

            // Upstream writes `Max(scalefac, 0U)` below. The comparison is
            // unsigned, so the macro yields its first argument whatever the
            // sign: a negative scalefactor is not clamped.
            let mut sfb = 0usize;
            if gi.block_type == SHORT_TYPE {
                let (mut bit_buf, mut bit_idx) = load_bits(rw);
                // slen: 0..4
                for (&sfbs, &slen) in sfb_partition_table.iter().zip(&gi.slen) {
                    let mut i = 0;
                    while i < sfbs {
                        bit_buf = bit_buf.wrapping_shl(slen as u32);
                        bit_buf |= scalefac.s[sfb][0];
                        bit_buf = bit_buf.wrapping_shl(slen as u32);
                        bit_buf |= scalefac.s[sfb][1];
                        bit_buf = bit_buf.wrapping_shl(slen as u32);
                        bit_buf |= scalefac.s[sfb][2];
                        bit_idx += 3 * slen;
                        debug_assert!(bit_idx <= 32);
                        put_whole_bytes(ro, rw, bit_buf, &mut bit_idx);
                        i += 3;
                        sfb += 1;
                    }
                }
                debug_assert!(bit_idx < 8);
                store_bits(rw, bit_buf, bit_idx);
                short_huffmancodebits(ro, rw, &tl.l3_enc[gr][ch], gi, &tl.xr_sign[gr][ch]);
            } else {
                let (mut bit_buf, mut bit_idx) = load_bits(rw);
                // slen: 0..4
                for (&sfbs, &slen) in sfb_partition_table.iter().zip(&gi.slen) {
                    let mut i = 0;
                    while i < sfbs {
                        bit_buf = bit_buf.wrapping_shl(slen as u32);
                        bit_buf |= scalefac.l[sfb];
                        bit_idx += slen;
                        // Upstream has `if` here, not `while`: one
                        // scalefactor adds less than 8 bits.
                        if 8 <= bit_idx {
                            putheader_bits(ro, rw);
                            bit_idx -= 8;
                            put_byte(rw, bit_buf.wrapping_shr(bit_idx as u32));
                        }
                        i += 1;
                        sfb += 1;
                    }
                }
                debug_assert!(bit_idx < 8);
                store_bits(rw, bit_buf, bit_idx);
                long_huffmancodebits(ro, rw, &tl.l3_enc[gr][ch], gi, &tl.xr_sign[gr][ch]);
            }
            huffman_coder_count1(ro, rw, &tl.l3_enc[gr][ch], gi, &tl.xr_sign[gr][ch]);
            drain_additional_part2_3(ro, rw, tl.additional_part2_3_length[gr][ch]);
        }
    }
}

/// Adds as many stuffing bytes to the bitstream as it takes to write out
/// all the frame headers that are still waiting.
///
/// Ported from `flush_bitstream()` in bitstream.c.
pub fn flush_bitstream(ro: &Ro, rw: &mut RwStream) {
    // add this many bits to bitstream so we can flush all headers
    let mut last_ptr = rw.w_ptr;
    let mut flushbytes = rw.header[last_ptr].write_period;
    while last_ptr != rw.h_ptr {
        last_ptr = next_header(last_ptr);
        flushbytes += rw.header[last_ptr].write_period;
    }

    // finally, add some bits so that the last frame is complete
    // these bits are not necessary to decode the last frame, but
    // some decoders will ignore last frame if these bits are missing
    debug_assert!(flushbytes >= 0);
    drain_into_ancillary(ro, rw, flushbytes * 8);
}

/// Write 1 byte into the bit stream, ignoring frame headers.
///
/// Ported from `add_dummy_byte()` in bitstream.c.
pub fn add_dummy_byte(rw: &mut RwStream, val: u8) {
    let (mut bit_buf, bit_idx) = load_bits(rw);

    bit_buf = bit_buf.wrapping_shl(8);
    bit_buf |= val as i32;
    put_byte(rw, bit_buf.wrapping_shr(bit_idx as u32));
    rw.buf[rw.buf_byte_ptr] = bit_buf as u8;
}

/// This is called after a frame of audio has been quantized and coded.
/// It will write the encoded audio to the bitstream. Note that
/// from a layer3 encoder's perspective the bit stream is primarily
/// a series of main_data() blocks, with header and side information
/// inserted at the proper locations to maintain framing. (See Figure A.7
/// in the IS).
///
/// Writes `tl.additional_part2_3_length`, and `table_select` of
/// `tl.l3_side` (see [`encode_side_info2`]). Upstream returns 0 always and
/// its caller ignores it; the port returns nothing.
///
/// Ported from `format_bitstream()` in bitstream.c.
pub fn format_bitstream(ro: &Ro, tl: &mut ThreadData, rw: &mut RwStream, bits_per_frame: i32) {
    let mut added_part2_3_length = 0;

    drain_into_ancillary(ro, rw, tl.l3_side.resv_drain_pre); // 8*n bits

    if 0 < tl.l3_side.resv_drain_post {
        let mut target_additional_part2_3_length = tl.l3_side.resv_drain_post;
        for gr in 0..ro.mode_gr as usize {
            for ch in 0..ro.channels_out as usize {
                let room = 4095 - tl.l3_side.tt[gr][ch].part2_3_length;
                let additional = if room < target_additional_part2_3_length {
                    room
                } else {
                    target_additional_part2_3_length
                };
                tl.additional_part2_3_length[gr][ch] = additional;
                target_additional_part2_3_length -= additional;
                added_part2_3_length += additional;
            }
        }
    } else {
        for gr in 0..ro.mode_gr as usize {
            for ch in 0..ro.channels_out as usize {
                tl.additional_part2_3_length[gr][ch] = 0;
            }
        }
    }
    encode_side_info2(ro, tl, rw, bits_per_frame);

    debug_assert!(rw.bit_idx == 0);
    let bp = rw.buf_byte_ptr;
    let mut hp = rw.w_ptr;

    write_main_data(ro, tl, rw);
    drain_into_ancillary(ro, rw, tl.l3_side.resv_drain_post - added_part2_3_length);

    let mut bytes = ro.sideinfo_len + (rw.buf_byte_ptr - bp) as i32;
    while hp != rw.w_ptr {
        bytes -= ro.sideinfo_len;
        hp = next_header(hp);
    }

    rw.main_data_begin += bits_per_frame / 8 - bytes;
    debug_assert!(rw.main_data_begin * 8 == tl.resv_size);
}

/*
 * Part of the function below is ported from file_io/gogo_io.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// Hands the bytes in the bitstream buffer to the output device and empties
/// the buffer. Returns the number of bytes written, or -1 when the device
/// did not take them all.
///
/// Ported from `put_mp3()` in bitstream.c, with `writeData()` of
/// file_io/gogo_io.c folded in.
pub fn put_mp3(rw: &mut RwStream) -> i32 {
    debug_assert!(rw.bit_idx == 0);
    let minimum = rw.buf_byte_ptr;
    if minimum == 0 {
        return 0;
    }
    debug_assert!(minimum <= LAME_MAXMP3BUFFER);
    rw.buf_byte_ptr = 0;
    rw.bit_idx = 0;

    // writeData(): the size counts whether or not the device takes the bytes.
    rw.output_done_size = rw.output_done_size.wrapping_add(minimum);
    let written = match rw.device.as_mut() {
        Some(device) => device.write(&rw.buf[..minimum]),
        // Upstream always has a device here; without one nothing is written.
        None => 0,
    };
    if written != minimum {
        return -1;
    }
    minimum as i32
}

/// Ported from `init_bit_stream_w()` in bitstream.c. The ring that upstream
/// links here is the index order of `rw.header`.
pub fn init_bit_stream_w(rw: &mut RwStream) {
    rw.h_ptr = 0;
    rw.w_ptr = 0;
    rw.header[0].write_period = 0;

    rw.buf_byte_ptr = 0;
    rw.bit_idx = 0;
}

#[cfg(all(test, feature = "upstream-compare"))]
pub(crate) mod upstream_compare;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::state::OutputDevice;
    use std::sync::{Arc, Mutex};

    /// Collects the byte runs handed to the output device.
    pub(crate) struct Collect(pub Arc<Mutex<Vec<Vec<u8>>>>);

    impl OutputDevice for Collect {
        fn write(&mut self, buf: &[u8]) -> usize {
            self.0.lock().unwrap().push(buf.to_vec());
            buf.len()
        }
    }

    fn test_ro() -> Ro {
        let mut ro = Ro::zeroed();
        ro.version = 0;
        ro.channels_out = 1;
        ro.mode_gr = 1;
        ro.sideinfo_len = 13;
        ro
    }

    #[test]
    fn dummy_bytes_ignore_headers() {
        let mut rw = RwStream::new();
        let runs = Arc::new(Mutex::new(Vec::new()));
        rw.device = Some(Box::new(Collect(runs.clone())));
        init_bit_stream_w(&mut rw);
        assert_eq!(put_mp3(&mut rw), 0);
        for val in [1u8, 2, 0xFF] {
            add_dummy_byte(&mut rw, val);
        }
        assert_eq!(rw.header[0].write_period, 0);
        assert_eq!(put_mp3(&mut rw), 3);
        assert_eq!(rw.output_done_size, 3);
        assert_eq!(rw.buf_byte_ptr, 0);
        assert_eq!(*runs.lock().unwrap(), vec![vec![1u8, 2, 0xFF]]);
    }

    #[test]
    fn flush_writes_waiting_header_and_ancillary_pattern() {
        let ro = test_ro();
        let mut rw = RwStream::new();
        let runs = Arc::new(Mutex::new(Vec::new()));
        rw.device = Some(Box::new(Collect(runs.clone())));
        init_bit_stream_w(&mut rw);
        // One frame header waits (header 0, due now); the frame has 5 bytes
        // of main data left to fill.
        for (i, b) in rw.header[0].buf.iter_mut().enumerate() {
            *b = 0xA0 + i as u8;
        }
        rw.h_ptr = 1;
        rw.header[1].write_period = 5;

        flush_bitstream(&ro, &mut rw);
        assert_eq!(rw.w_ptr, 1);
        assert_eq!(rw.header[1].write_period, 0);
        assert_eq!(rw.bit_idx, 0);
        // 40 bits: two 16-bit words "GO", then 8 single bits 0,1,0,1,...
        assert_eq!(rw.ancillary_flag, 0);
        assert_eq!(put_mp3(&mut rw), 18);
        let mut want: Vec<u8> = (0..13).map(|i| 0xA0 + i).collect();
        want.extend_from_slice(&[0x47, 0x4F, 0x47, 0x4F, 0x55]);
        assert_eq!(*runs.lock().unwrap(), vec![want]);
    }

    #[test]
    fn put_mp3_reports_short_write() {
        struct Short;
        impl OutputDevice for Short {
            fn write(&mut self, buf: &[u8]) -> usize {
                buf.len() - 1
            }
        }
        let mut rw = RwStream::new();
        init_bit_stream_w(&mut rw);
        add_dummy_byte(&mut rw, 7);
        add_dummy_byte(&mut rw, 8);
        rw.device = Some(Box::new(Short));
        assert_eq!(put_mp3(&mut rw), -1);
        // counted and dropped, as upstream does
        assert_eq!(rw.output_done_size, 2);
        assert_eq!(rw.buf_byte_ptr, 0);

        let mut rw = RwStream::new();
        init_bit_stream_w(&mut rw);
        add_dummy_byte(&mut rw, 7);
        assert_eq!(put_mp3(&mut rw), -1);
    }
}
