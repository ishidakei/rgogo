// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/nist.c).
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

//! NIST Sphere header parser.

use super::common::{
    SF_ENDIAN_BIG, SF_ENDIAN_LITTLE, SFE_NIST_BAD_ENCODING, SFE_NIST_BAD_HEADER, SfPrivate,
};
use super::pcm::pcm_read_init;
use super::{SF_FORMAT_NIST, SF_FORMAT_PCM_BE, SF_FORMAT_PCM_LE};

const NIST_HEADER_LENGTH: i32 = 1024;

/// `isspace` of `<ctype.h>` in the "C" locale.
fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

fn skip_space(input: &[u8]) -> &[u8] {
    let start = input
        .iter()
        .position(|&b| !is_space(b))
        .unwrap_or(input.len());
    &input[start..]
}

/// The integer syntax `sscanf` accepts for `%d` and `%u`: leading white
/// space, an optional sign and decimal digits. Returns the sign, the
/// magnitude (saturated) and the rest of the input, or `None` when there
/// are no digits and the conversion fails.
fn scan_integer(input: &[u8]) -> Option<(bool, u64, &[u8])> {
    let mut rest = skip_space(input);
    let mut negative = false;
    if let Some((&sign, tail)) = rest.split_first()
        && (sign == b'+' || sign == b'-')
    {
        negative = sign == b'-';
        rest = tail;
    }
    let digits = rest
        .iter()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    if digits == 0 {
        return None;
    }
    let magnitude = rest[..digits].iter().fold(0u64, |acc, &digit| {
        acc.saturating_mul(10)
            .saturating_add(u64::from(digit - b'0'))
    });
    Some((negative, magnitude, &rest[digits..]))
}

/// `%u` of `sscanf`: `strtoul` with a 32-bit `unsigned long`, which
/// accepts a minus sign and saturates on overflow.
fn scan_unsigned(input: &[u8]) -> Option<u32> {
    let (negative, magnitude, _) = scan_integer(input)?;
    Some(match u32::try_from(magnitude) {
        Ok(value) if negative => value.wrapping_neg(),
        Ok(value) => value,
        Err(_) => u32::MAX,
    })
}

/// `%d` of `sscanf` (and `atoi`): `strtol` with a 32-bit `long`.
fn scan_signed(input: &[u8]) -> Option<(i32, &[u8])> {
    let (negative, magnitude, rest) = scan_integer(input)?;
    let value = if negative {
        i32::try_from(-(magnitude.min(1 << 31) as i64)).unwrap_or(i32::MIN)
    } else {
        i32::try_from(magnitude).unwrap_or(i32::MAX)
    };
    Some((value, rest))
}

/// `sscanf (line, "<keyword>%u", &value)` for a line that starts with
/// `keyword`: the value, if the conversion succeeds.
fn scan_field(line: &[u8], keyword: &[u8]) -> Option<u32> {
    scan_unsigned(line.strip_prefix(keyword)?)
}

/// `nist_open_read` in `nist.c`.
pub(crate) fn nist_open_read(psf: &mut SfPrivate) -> i32 {
    psf.file.fseek_set(0);

    psf.fgets_header();
    if psf.header_cstr() != b"NIST_1A\n" {
        return SFE_NIST_BAD_HEADER;
    }

    psf.fgets_header();
    let line = psf.header_cstr();
    if line.len() != 8 || scan_signed(line).map(|(value, _)| value) != Some(1024) {
        return SFE_NIST_BAD_HEADER;
    }

    while psf.file.ftell() < 1024 && !psf.file.ferror() {
        // At end of file upstream's fgets leaves the previous line in
        // place and the loop goes round on it forever; a header that ends
        // before `end_head` or byte 1024 is rejected here instead.
        if !psf.fgets_header() {
            return SFE_NIST_BAD_HEADER;
        }
        let line = psf.header_cstr().to_vec();
        let line = line.as_slice();

        if let Some(value) = scan_field(line, b"channel_count -i ") {
            psf.sf.channels = value;
        }

        if let Some(value) = scan_field(line, b"sample_count -i ") {
            psf.sf.samples = value;
        }

        if let Some(value) = scan_field(line, b"sample_rate -i ") {
            psf.sf.samplerate = value;
        }

        if let Some(value) = scan_field(line, b"sample_n_bytes -i ") {
            psf.bytewidth = value;
        }

        if let Some(value) = scan_field(line, b"sample_sig_bits -i ") {
            psf.sf.pcmbitwidth = value;
        }

        if let Some(rest) = line.strip_prefix(b"sample_byte_format -s") {
            // sscanf (line, "sample_byte_format -s%d %5s", &bytes, str).
            // When the number is missing upstream tests an uninitialised
            // `bytes`; that case is rejected here.
            let Some((bytes, rest)) = scan_signed(rest) else {
                return SFE_NIST_BAD_ENCODING;
            };
            if !(2..=4).contains(&bytes) {
                return SFE_NIST_BAD_ENCODING;
            }
            let rest = skip_space(rest);
            let end = rest
                .iter()
                .position(|&b| is_space(b))
                .unwrap_or(rest.len())
                .min(5);
            let str = &rest[..end];

            psf.bytewidth = bytes as u32;

            if str.starts_with(b"01") {
                psf.endian = SF_ENDIAN_LITTLE;
                psf.sf.format = SF_FORMAT_NIST | SF_FORMAT_PCM_LE;
            } else if str.windows(2).any(|pair| pair == b"10") {
                psf.endian = SF_ENDIAN_BIG;
                psf.sf.format = SF_FORMAT_NIST | SF_FORMAT_PCM_BE;
            }
        }

        // Any explicit sample coding is refused, PCM included.
        if line.starts_with(b"sample_coding -s") {
            return SFE_NIST_BAD_ENCODING;
        }

        if line.starts_with(b"end_head") {
            break;
        }
    }

    psf.dataoffset = NIST_HEADER_LENGTH;
    psf.current = 0;
    psf.sf.seekable = 1;
    psf.sf.sections = 1;

    psf.blockwidth = psf.sf.channels.wrapping_mul(psf.bytewidth);
    psf.datalength = psf.filelength.wrapping_sub(psf.dataoffset);

    let error = pcm_read_init(psf);
    if error != 0 {
        return error;
    }

    psf.file.fseek_set(psf.dataoffset);

    0
}
