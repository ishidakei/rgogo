// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/common.h).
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

//! Shared state and header-reading helpers: `SF_PRIVATE`, the `SFE_*` error
//! codes and `psf_binheader_readf` of `common.h` / `common.c`, plus an
//! emulation of the C stdio calls the readers depend on.

use std::io::{ErrorKind, Read, Seek, SeekFrom};

use super::SfInfo;
use super::au_g72x::G72xData;
use super::float32::float32_read;
use super::paf::Paf24Private;
use super::wav_gsm610::Gsm610Private;
use super::wav_ima_adpcm::ImaAdpcmPrivate;
use super::wav_ms_adpcm::MsAdpcmPrivate;

/// `SF_BUFFER_LEN` in `common.h`.
pub(crate) const SF_BUFFER_LEN: usize = 4096;
/// `SF_HEADER_LEN` in `common.h`.
pub(crate) const SF_HEADER_LEN: usize = 2048;

// The constant below is ported from file_io/libsnd/sndfile.c:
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

/// `SNDFILE_MAGICK` in `sndfile.c`.
pub(crate) const SNDFILE_MAGICK: u32 = 0x1234_C0DE;

/// `SF_ENDIAN_LITTLE` in `common.h`.
pub(crate) const SF_ENDIAN_LITTLE: i32 = 100;
/// `SF_ENDIAN_BIG` in `common.h`.
pub(crate) const SF_ENDIAN_BIG: i32 = 101;
/// `SF_CHARS_SIGNED` in `common.h`.
pub(crate) const SF_CHARS_SIGNED: i32 = 200;
/// `SF_CHARS_UNSIGNED` in `common.h`.
pub(crate) const SF_CHARS_UNSIGNED: i32 = 201;

// The `SFE_*` enum of `common.h`. The numeric values are part of the
// interface: upstream's caller treats every code from `SFE_WAV_NO_RIFF`
// upwards as "unsupported wave type".
pub const SFE_NO_ERROR: i32 = 0;
pub const SFE_BAD_FILE: i32 = 1;
pub const SFE_OPEN_FAILED: i32 = 2;
pub const SFE_BAD_OPEN_FORMAT: i32 = 3;
pub const SFE_BAD_SNDFILE_PTR: i32 = 4;
pub const SFE_BAD_SF_INFO_PTR: i32 = 5;
pub const SFE_BAD_INT_FD: i32 = 6;
pub const SFE_BAD_INT_PTR: i32 = 7;
pub const SFE_MALLOC_FAILED: i32 = 8;
pub const SFE_BAD_SEEK: i32 = 9;
pub const SFE_NOT_SEEKABLE: i32 = 10;
pub const SFE_UNIMPLEMENTED: i32 = 11;
pub const SFE_BAD_READ_ALIGN: i32 = 12;
pub const SFE_BAD_WRITE_ALIGN: i32 = 13;
pub const SFE_UNKNOWN_FORMAT: i32 = 14;
pub const SFE_NOT_READMODE: i32 = 15;
pub const SFE_NOT_WRITEMODE: i32 = 16;
pub const SFE_BAD_MODE_RW: i32 = 17;
pub const SFE_BAD_SF_INFO: i32 = 18;
pub const SFE_SHORT_READ: i32 = 19;
pub const SFE_SHORT_WRITE: i32 = 20;
pub const SFE_INTERNAL: i32 = 21;
pub const SFE_BAD_CONTROL_CMD: i32 = 22;
pub const SFE_WAV_NO_RIFF: i32 = 23;
pub const SFE_WAV_NO_WAVE: i32 = 24;
pub const SFE_WAV_NO_FMT: i32 = 25;
pub const SFE_WAV_FMT_SHORT: i32 = 26;
pub const SFE_WAV_FMT_TOO_BIG: i32 = 27;
pub const SFE_WAV_BAD_FACT: i32 = 28;
pub const SFE_WAV_BAD_PEAK: i32 = 29;
pub const SFE_WAV_PEAK_B4_FMT: i32 = 30;
pub const SFE_WAV_BAD_FORMAT: i32 = 31;
pub const SFE_WAV_BAD_BLOCKALIGN: i32 = 32;
pub const SFE_WAV_NO_DATA: i32 = 33;
pub const SFE_WAV_ADPCM_NOT4BIT: i32 = 34;
pub const SFE_WAV_ADPCM_CHANNELS: i32 = 35;
pub const SFE_WAV_GSM610_FORMAT: i32 = 36;
pub const SFE_WAV_UNKNOWN_CHUNK: i32 = 37;
pub const SFE_AIFF_NO_FORM: i32 = 38;
pub const SFE_AIFF_AIFF_NO_FORM: i32 = 39;
pub const SFE_AIFF_COMM_NO_FORM: i32 = 40;
pub const SFE_AIFF_SSND_NO_COMM: i32 = 41;
pub const SFE_AIFF_UNKNOWN_CHUNK: i32 = 42;
pub const SFE_AIFF_COMM_CHUNK_SIZE: i32 = 43;
pub const SFE_AIFF_BAD_COMM_CHUNK: i32 = 44;
pub const SFE_AIFF_PEAK_B4_COMM: i32 = 45;
pub const SFE_AIFF_BAD_PEAK: i32 = 46;
pub const SFE_AIFF_NO_SSND: i32 = 47;
pub const SFE_AIFF_NO_DATA: i32 = 48;
pub const SFE_AU_UNKNOWN_FORMAT: i32 = 49;
pub const SFE_AU_NO_DOTSND: i32 = 50;
pub const SFE_RAW_READ_BAD_SPEC: i32 = 51;
pub const SFE_RAW_BAD_BITWIDTH: i32 = 52;
pub const SFE_PAF_NO_MARKER: i32 = 53;
pub const SFE_PAF_VERSION: i32 = 54;
pub const SFE_PAF_UNKNOWN_FORMAT: i32 = 55;
pub const SFE_PAF_SHORT_HEADER: i32 = 56;
pub const SFE_SVX_NO_FORM: i32 = 57;
pub const SFE_SVX_NO_BODY: i32 = 58;
pub const SFE_SVX_NO_DATA: i32 = 59;
pub const SFE_SVX_BAD_COMP: i32 = 60;
pub const SFE_NIST_BAD_HEADER: i32 = 61;
pub const SFE_NIST_BAD_ENCODING: i32 = 62;
pub const SFE_SMTD_NO_SEKD: i32 = 63;
pub const SFE_SMTD_NO_SAMR: i32 = 64;
pub const SFE_VOC_NO_CREATIVE: i32 = 65;
pub const SFE_VOC_BAD_VERSION: i32 = 66;
pub const SFE_VOC_BAD_MARKER: i32 = 67;
pub const SFE_IRCAM_NO_MARKER: i32 = 68;
pub const SFE_IRCAM_BAD_CHANNELS: i32 = 69;
pub const SFE_IRCAM_UNKNOWN_FORMAT: i32 = 70;
pub const SFE_MAX_ERROR: i32 = 71;

// The function below is ported from file_io/libsnd/sfendian.h:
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

/// `MAKE_MARKER` in `sfendian.h`, for a little-endian CPU.
pub(crate) const fn make_marker(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from_le_bytes([a, b, c, d])
}

/// `BITWIDTH2BYTES` in `common.h`, in C `unsigned int` arithmetic.
pub(crate) fn bitwidth2bytes(x: u32) -> u32 {
    x.wrapping_add(7) / 8
}

/// `isprint` of `<ctype.h>` in the "C" locale, applied to one marker byte.
pub(crate) fn isprint(c: u32) -> bool {
    (0x20..=0x7E).contains(&c)
}

/// True when all four bytes of a chunk marker are printable; the test the
/// WAV, AIFF and SVX parsers use to skip unknown chunks.
pub(crate) fn marker_is_printable(marker: u32) -> bool {
    isprint((marker >> 24) & 0xFF)
        && isprint((marker >> 16) & 0xFF)
        && isprint((marker >> 8) & 0xFF)
        && isprint(marker & 0xFF)
}

/// Pass counts of a chunk loop, for `SfPrivate::chunk_loop_spent`.
#[derive(Default)]
pub(crate) struct ChunkLoopPasses {
    /// Passes made while the end of the stream was known from measuring it,
    /// or not known yet.
    count: u64,
    /// Passes made after a stream that was not measured has run out.
    past_end: u64,
}

/// Input stream requirements of [`CFile`].
pub(crate) trait ReadSeek: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeek for T {}

/// The subset of C stdio `FILE` behaviour the libsnd readers rely on:
/// `fread` that returns short counts at end of file, `fseek` that fails
/// without moving for a negative target, `ftell` in a 32-bit `long`, and the
/// sticky error flag tested by `ferror`.
pub(crate) struct CFile {
    inner: Box<dyn ReadSeek>,
    /// Where the stream ends: its length when it was measured at open time,
    /// otherwise the position at which a read first came back short, and
    /// `u64::MAX` until that happens.
    len: u64,
    /// The stream was measured when it was opened.
    measured: bool,
    /// The stdio file position.
    pos: u64,
    /// The end of the furthest read that returned data.
    high: u64,
    /// Where `inner` currently is, if known. Seeks are applied lazily, on
    /// the next read.
    inner_pos: Option<u64>,
    error: bool,
}

impl CFile {
    /// Wraps a stream and measures it, like the `fseek (SEEK_END)` /
    /// `ftell` / `fseek (SEEK_SET)` sequence in `sf_open_read`.
    pub(crate) fn new(mut inner: Box<dyn ReadSeek>) -> std::io::Result<CFile> {
        let len = inner.seek(SeekFrom::End(0))?;
        Ok(CFile {
            inner,
            len,
            measured: true,
            pos: 0,
            high: 0,
            inner_pos: Some(len),
            error: false,
        })
    }

    /// Wraps a stream that is at its start without measuring it, as
    /// `sf_open_read` takes standard input.
    pub(crate) fn unmeasured(inner: Box<dyn ReadSeek>) -> CFile {
        CFile {
            inner,
            len: u64::MAX,
            measured: false,
            pos: 0,
            high: 0,
            inner_pos: Some(0),
            error: false,
        }
    }

    /// `fread (buf, 1, buf.len (), file)`.
    pub(crate) fn fread(&mut self, buf: &mut [u8]) -> usize {
        // Reads at or past the end of the stream are answered without going
        // to the stream, which keeps the parsers' long runs of failing reads
        // at end of file cheap.
        if buf.is_empty() || self.pos >= self.len {
            return 0;
        }
        if self.inner_pos != Some(self.pos) {
            match self.inner.seek(SeekFrom::Start(self.pos)) {
                Ok(_) => self.inner_pos = Some(self.pos),
                Err(_) => {
                    self.inner_pos = None;
                    self.error = true;
                    return 0;
                }
            }
        }
        let mut total = 0;
        let mut ended = false;
        while total < buf.len() {
            match self.inner.read(&mut buf[total..]) {
                Ok(0) => {
                    ended = true;
                    break;
                }
                Ok(n) => total += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => {
                    self.error = true;
                    break;
                }
            }
        }
        self.pos += total as u64;
        self.inner_pos = Some(self.pos);
        if total > 0 {
            self.high = self.high.max(self.pos);
        }
        if ended && !self.measured {
            self.len = self.len.min(self.pos);
        }
        total
    }

    /// Advances like an `fread` of `count` bytes whose data is not needed.
    pub(crate) fn skip_read(&mut self, count: u64) {
        if self.measured {
            let available = self.len.saturating_sub(self.pos);
            self.pos = self.pos.saturating_add(count.min(available));
            return;
        }
        // How far the read gets is only found out by reading.
        let mut scratch = [0u8; 4096];
        let mut left = count;
        while left > 0 {
            let want = left.min(scratch.len() as u64) as usize;
            let got = self.fread(&mut scratch[..want]);
            left -= got as u64;
            if got < want {
                break;
            }
        }
    }

    /// `fseek (file, offset, SEEK_SET)`: 0 on success, -1 on failure.
    pub(crate) fn fseek_set(&mut self, offset: i32) -> i32 {
        if offset < 0 {
            return -1;
        }
        self.pos = offset as u64;
        0
    }

    /// `fseek (file, offset, SEEK_CUR)`: 0 on success, -1 on failure.
    pub(crate) fn fseek_cur(&mut self, offset: i32) -> i32 {
        let Some(target) = self.pos.checked_add_signed(i64::from(offset)) else {
            return -1;
        };
        self.pos = target;
        0
    }

    /// Whether `fseek (file, offset, SEEK_CUR)` would fail.
    pub(crate) fn fseek_cur_fails(&self, offset: i32) -> bool {
        self.pos.checked_add_signed(i64::from(offset)).is_none()
    }

    /// The effect of successive forward `fseek (SEEK_CUR)` calls that add
    /// up to `distance`.
    pub(crate) fn seek_forward(&mut self, distance: u64) {
        self.pos = self.pos.saturating_add(distance);
    }

    /// The size the chunk loops' iteration limit is taken from: the length
    /// of a measured stream, and for any other as much of it as has been
    /// read.
    fn extent(&self) -> u64 {
        if self.measured {
            u64::from(self.length().max(0).unsigned_abs())
        } else {
            self.high
        }
    }

    /// True when the next `fread` cannot return any data.
    pub(crate) fn at_eof(&self) -> bool {
        self.pos >= self.len
    }

    /// The file position in full.
    pub(crate) fn position(&self) -> u64 {
        self.pos
    }

    /// `ftell (file)` with a 32-bit `long`: -1 once the position no longer
    /// fits, as glibc reports with `EOVERFLOW`.
    pub(crate) fn ftell(&self) -> i32 {
        i32::try_from(self.pos).unwrap_or(-1)
    }

    /// The stream length as `sf_open_read` has it: from `ftell` for a
    /// measured stream, and its "stupidly big number" for any other.
    pub(crate) fn length(&self) -> i32 {
        if self.measured {
            i32::try_from(self.len).unwrap_or(-1)
        } else {
            0x7FFF_0000
        }
    }

    /// Whether the stream was measured when it was opened: what
    /// `sf_open_read` starts `sf.seekable` from.
    pub(crate) fn is_measured(&self) -> bool {
        self.measured
    }

    /// For a stream that was not measured: how much of it has been read,
    /// once a read has found nothing more.
    fn found_end(&self) -> Option<u64> {
        (!self.measured && self.len != u64::MAX).then_some(self.high)
    }

    /// `ferror (file)`.
    pub(crate) fn ferror(&self) -> bool {
        self.error
    }

    /// `clearerr (file)`.
    pub(crate) fn clearerr(&mut self) {
        self.error = false;
    }
}

/// The per-format decoder selected at open time: the `read_short` function
/// pointer of `SF_PRIVATE` together with the codec state upstream keeps in
/// `fdata`.
#[derive(Default)]
pub(crate) enum Reader {
    /// `read_short == NULL`.
    #[default]
    None,
    PcmSc,
    PcmUc,
    PcmBes,
    PcmLes,
    PcmBet,
    PcmLet,
    PcmBei,
    PcmLei,
    Ulaw,
    Alaw,
    Float32,
    ImaAdpcm(Box<ImaAdpcmPrivate>),
    MsAdpcm(Box<MsAdpcmPrivate>),
    Gsm610(Box<Gsm610Private>),
    G72x(Box<G72xData>),
    Paf24(Box<Paf24Private>),
}

/// `SF_PRIVATE` in `common.h`, reduced to the members the read path uses.
///
/// C `long` members are `i32`: upstream was built for targets with a 32-bit
/// `long`, and the size arithmetic of the parsers depends on that width.
/// The `error` member is left out: every public entry point resets it before
/// it could be read back.
pub(crate) struct SfPrivate {
    pub(crate) file: CFile,
    /// Scratch for header fields. A short `fread` leaves the earlier bytes
    /// in place, and the parsers then see those stale bytes again.
    pub(crate) header: [u8; SF_HEADER_LEN],
    /// `SNDFILE_MAGICK` unless a header read has run over it; see
    /// `read_bin_into_header`.
    pub(crate) magick: u32,
    pub(crate) endian: i32,
    pub(crate) chars: i32,
    pub(crate) fl32_endswap: bool,
    pub(crate) sf: SfInfo,
    pub(crate) dataoffset: i32,
    pub(crate) datalength: i32,
    pub(crate) blockwidth: u32,
    pub(crate) bytewidth: u32,
    pub(crate) filelength: i32,
    pub(crate) current: i32,
    pub(crate) reader: Reader,
}

// The methods below are ported from file_io/libsnd/common.c:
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

/// The format specifiers of `psf_binheader_readf` in `common.c`, one method
/// per specifier. Callers that need the byte count upstream's function
/// returns add it up themselves: every specifier counts its nominal width,
/// whether or not the bytes were there to read, and `p` / `j` count nothing.
impl SfPrivate {
    pub(crate) fn new(file: CFile) -> SfPrivate {
        let filelength = file.length();
        SfPrivate {
            file,
            header: [0; SF_HEADER_LEN],
            magick: SNDFILE_MAGICK,
            endian: 0,
            chars: 0,
            fl32_endswap: false,
            sf: SfInfo::default(),
            dataoffset: 0,
            datalength: 0,
            blockwidth: 0,
            bytewidth: 0,
            filelength,
            current: 0,
            reader: Reader::None,
        }
    }

    /// Iteration limit for the chunk loops of the WAV, AIFF, SVX and VOC
    /// parsers.
    ///
    /// A chunk size that seeks backwards can send upstream's loops round
    /// the same chunks forever. A parse that terminates revisits a file
    /// position only a few times, so a loop that outlives this limit is
    /// treated as one that would never end, and the caller reports a format
    /// error instead.
    pub(crate) fn chunk_loop_limit(&self) -> u64 {
        self.file.extent().saturating_mul(16).saturating_add(4096)
    }

    /// Counts a pass of a chunk loop, and is true once the loop has made
    /// more passes than one that ends would; see `chunk_loop_limit`.
    ///
    /// A stream that was not measured gets a second limit from where it
    /// runs out. Its parse does not end there, as the file length the
    /// position is compared with is 0x7FFF0000, and upstream's loops keep
    /// going on what the last successful read left in `header`. Such a pass
    /// changes nothing, or steps back three bytes to read the tail of the
    /// stream again, or seeks a long way forward (the chunk size it takes
    /// is the marker's own four characters). A parse that still ends makes
    /// only a few of them, or at most walks the stream once more.
    pub(crate) fn chunk_loop_spent(&self, passes: &mut ChunkLoopPasses) -> bool {
        if let Some(end) = self.file.found_end() {
            passes.past_end += 1;
            return passes.past_end >= end / 4 + 4096;
        }
        passes.count += 1;
        passes.count >= self.chunk_loop_limit()
    }

    fn fill_header(&mut self, count: usize) {
        self.file.fread(&mut self.header[..count]);
    }

    fn get_int(&self) -> u32 {
        u32::from_le_bytes([
            self.header[0],
            self.header[1],
            self.header[2],
            self.header[3],
        ])
    }

    /// The value a marker or little-endian 32-bit read gives when the file
    /// has no more bytes: the previous header bytes again.
    pub(crate) fn last_marker(&self) -> u32 {
        self.get_int()
    }

    /// `m`: four-byte marker, no endian manipulation.
    pub(crate) fn read_marker(&mut self) -> u32 {
        self.fill_header(4);
        self.get_int()
    }

    /// `b`: one byte.
    pub(crate) fn read_byte(&mut self) -> u8 {
        self.fill_header(1);
        self.header[0]
    }

    /// `w`: two-byte value, little endian.
    pub(crate) fn read_le16(&mut self) -> u16 {
        self.fill_header(2);
        u16::from_le_bytes([self.header[0], self.header[1]])
    }

    /// `W`: two-byte value, big endian.
    pub(crate) fn read_be16(&mut self) -> u16 {
        self.read_le16().swap_bytes()
    }

    /// `l`: four-byte value, little endian.
    pub(crate) fn read_le32(&mut self) -> u32 {
        self.fill_header(4);
        self.get_int()
    }

    /// `L`: four-byte value, big endian.
    pub(crate) fn read_be32(&mut self) -> u32 {
        self.read_le32().swap_bytes()
    }

    /// `t`: three-byte value, little endian.
    pub(crate) fn read_le24(&mut self) -> u32 {
        self.fill_header(3);
        u32::from(self.header[0])
            | (u32::from(self.header[1]) << 8)
            | (u32::from(self.header[2]) << 16)
    }

    /// `f`: little-endian 32-bit float.
    pub(crate) fn read_le_float(&mut self) -> f32 {
        float32_read(self.read_le32().to_le_bytes())
    }

    /// `F`: big-endian 32-bit float.
    pub(crate) fn read_be_float(&mut self) -> f32 {
        float32_read(self.read_be32().to_le_bytes())
    }

    /// `B`: binary data. The destination is cleared first, so bytes past the
    /// end of the file read as zero.
    pub(crate) fn read_bin(&mut self, dest: &mut [u8]) {
        if !dest.is_empty() {
            dest.fill(0);
            self.file.fread(dest);
        }
    }

    /// `B` with `psf->header` as the destination, as the AIFF and VOC
    /// parsers use it. Upstream writes `size` bytes whatever the size of
    /// `header`. The overflow first runs through `headertext`, which the
    /// read path never looks at, and then through `Magick`; past 20 more
    /// bytes it clears the `FILE` pointer it is reading from and upstream
    /// crashes. Here everything behind `header` is skipped in the file,
    /// except the bytes that land in `Magick`.
    pub(crate) fn read_bin_into_header(&mut self, size: u32) {
        /// `SF_TEXT_LEN` in `common.h`.
        const SF_TEXT_LEN: u64 = 1024;

        let kept = (size as usize).min(SF_HEADER_LEN);
        if kept > 0 {
            self.header[..kept].fill(0);
            self.file.fread(&mut self.header[..kept]);
        }
        let mut rest = u64::from(size) - kept as u64;
        if rest > SF_TEXT_LEN {
            self.file.skip_read(SF_TEXT_LEN);
            rest -= SF_TEXT_LEN;

            let count = rest.min(4) as usize;
            let mut magick = self.magick.to_le_bytes();
            magick[..count].fill(0);
            self.file.fread(&mut magick[..count]);
            self.magick = u32::from_le_bytes(magick);
            rest -= count as u64;
        }
        self.file.skip_read(rest);
    }

    /// `psf->buffer [dword - 1] = 0`, the statement the WAV and AIFF parsers
    /// use to terminate a text chunk they have read into `psf->buffer`.
    ///
    /// `buffer` is an array of `double`, not of `char`, so this clears eight
    /// bytes at byte offset `8 * (dword - 1)` from the start of `SF_PRIVATE`
    /// and, for a text longer than 512 bytes, lands in the members that
    /// follow `buffer`. The members this port keeps are cleared the same
    /// way, using the offsets of upstream's struct on its 32-bit targets
    /// (and the x32 reference build). Offsets outside the struct, which
    /// corrupt the heap in upstream, have no effect here.
    pub(crate) fn terminate_text_buffer(&mut self, dword: u32) {
        const HEADER_OFFSET: usize = 4352;
        let Some(index) = (dword as usize).checked_sub(1) else {
            return;
        };
        let start = index * 8;
        let hit = |field: usize| (start..start + 8).contains(&field);

        for (k, byte) in self.header.iter_mut().enumerate() {
            if hit(HEADER_OFFSET + k) {
                *byte = 0;
            }
        }
        if hit(7452) {
            self.endian = 0;
        }
        if hit(7456) {
            self.chars = 0;
        }
        if hit(7460) {
            self.fl32_endswap = false;
        }
        if hit(7464) {
            self.sf.samplerate = 0;
        }
        if hit(7468) {
            self.sf.samples = 0;
        }
        if hit(7472) {
            self.sf.channels = 0;
        }
        if hit(7476) {
            self.sf.pcmbitwidth = 0;
        }
        if hit(7480) {
            self.sf.format = 0;
        }
        if hit(7484) {
            self.sf.sections = 0;
        }
        if hit(7488) {
            self.sf.seekable = 0;
        }
        if hit(7636) {
            self.dataoffset = 0;
        }
        if hit(7640) {
            self.datalength = 0;
        }
        if hit(7648) {
            self.blockwidth = 0;
        }
        if hit(7652) {
            self.bytewidth = 0;
        }
        if hit(7656) {
            self.filelength = 0;
        }
        if hit(7660) {
            self.current = 0;
        }
    }

    /// `p`: seek to a position from the start of the file.
    pub(crate) fn seek_set(&mut self, position: i32) {
        self.file.fseek_set(position);
    }

    /// `j`: seek relative to the current position.
    pub(crate) fn seek_cur(&mut self, offset: i32) {
        self.file.fseek_cur(offset);
    }

    /// `fgets (psf->header, SF_HEADER_LEN, file)`. Returns false where
    /// `fgets` returns NULL, in which case the previous line is still in
    /// `header`.
    pub(crate) fn fgets_header(&mut self) -> bool {
        let mut count = 0;
        while count < SF_HEADER_LEN - 1 {
            let mut byte = [0u8; 1];
            if self.file.fread(&mut byte) != 1 {
                break;
            }
            self.header[count] = byte[0];
            count += 1;
            if byte[0] == b'\n' {
                break;
            }
        }
        if count == 0 {
            return false;
        }
        self.header[count] = 0;
        true
    }

    /// The contents of `header` as a C string: the bytes before the first
    /// NUL.
    pub(crate) fn header_cstr(&self) -> &[u8] {
        let end = self
            .header
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(SF_HEADER_LEN);
        &self.header[..end]
    }
}

// The function below is ported from the read loops of file_io/libsnd/pcm.c:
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
//
// and of file_io/libsnd/ulaw.c:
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
//
// and of file_io/libsnd/alaw.c:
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
//
// and of file_io/libsnd/float32.c:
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

/// The read loop that `pcm_read_sc2s` and its siblings in `pcm.c`,
/// `ulaw_read_ulaw2s` in `ulaw.c`, `alaw_read_alaw2s` in `alaw.c` and
/// `host_read_f2s` in `float32.c` each spell out: read through a
/// `SF_BUFFER_LEN` buffer in whole blocks and convert `bytewidth` bytes per
/// item with `convert`. Returns the number of items read.
pub(crate) fn read_through_buffer(
    psf: &mut SfPrivate,
    ptr: &mut [i16],
    len: i32,
    convert: impl Fn(&[u8]) -> i16,
) -> i32 {
    let bytewidth = psf.bytewidth;
    if bytewidth == 0 || psf.blockwidth == 0 {
        return 0;
    }
    let mut buffer = [0u8; SF_BUFFER_LEN];
    let bufferlen = (SF_BUFFER_LEN as u32 - (SF_BUFFER_LEN as u32 % psf.blockwidth)) as i32;
    let mut bytecount = len.wrapping_mul(bytewidth as i32);
    let mut index = 0usize;
    let mut total = 0u32;

    // With a block wider than the buffer upstream computes a zero read size
    // and spins forever; return without reading instead.
    while bytecount > 0 && bufferlen > 0 {
        let readcount = if bytecount >= bufferlen {
            bufferlen
        } else {
            bytecount
        } as usize;
        let thisread = psf.file.fread(&mut buffer[..readcount]);
        let items = thisread / bytewidth as usize;
        let Some(out) = ptr.get_mut(index..index + items) else {
            break;
        };
        for (dst, src) in out
            .iter_mut()
            .zip(buffer[..thisread].chunks_exact(bytewidth as usize))
        {
            *dst = convert(src);
        }
        total += thisread as u32;
        if thisread < readcount {
            break;
        }
        index += items;
        bytecount -= thisread as i32;
    }

    (total / bytewidth) as i32
}
