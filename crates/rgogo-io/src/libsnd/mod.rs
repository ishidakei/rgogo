// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/sndfile.c).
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
// The SF_FORMAT_* values, SF_INFO and the SNDFILE handle below are ported
// from file_io/libsnd/sndfile.h:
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
// Ported to Rust by Kei Ishida in 2026.

//! The read path of libsnd, upstream's bundled copy of libsndfile 0.0.26:
//! what `sf_open_read` and `sf_read_short` can reach.
//!
//! The port keeps upstream's behaviour sample for sample, including the
//! places where it is wrong, because the encoder's input is defined by it.
//! The parts of upstream that are compiled only with `USE_LIBSND_ALL` or
//! `USE_LIBSND_WRITE`, which no upstream build defines, are left out: raw
//! and headerless AU input, float WAV, the other sample types and all
//! writing.
//!
//! Where upstream would crash, loop forever or write outside its buffers,
//! this module returns an error or reads defined values instead; each such
//! place carries a comment.

mod aiff;
mod alaw;
mod au;
mod au_g72x;
mod common;
mod float32;
mod g72x;
mod gsm610;
mod ircam;
mod nist;
mod paf;
mod pcm;
mod samplitude;
mod svx;
mod ulaw;
mod voc;
mod wav;
mod wav_gsm610;
mod wav_ima_adpcm;
mod wav_ms_adpcm;

#[cfg(test)]
mod tests;
#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use common::{CFile, Reader, SNDFILE_MAGICK, SfPrivate, make_marker};
pub use common::{
    SFE_AIFF_AIFF_NO_FORM, SFE_AIFF_BAD_COMM_CHUNK, SFE_AIFF_BAD_PEAK, SFE_AIFF_COMM_CHUNK_SIZE,
    SFE_AIFF_COMM_NO_FORM, SFE_AIFF_NO_DATA, SFE_AIFF_NO_FORM, SFE_AIFF_NO_SSND,
    SFE_AIFF_PEAK_B4_COMM, SFE_AIFF_SSND_NO_COMM, SFE_AIFF_UNKNOWN_CHUNK, SFE_AU_NO_DOTSND,
    SFE_AU_UNKNOWN_FORMAT, SFE_BAD_CONTROL_CMD, SFE_BAD_FILE, SFE_BAD_INT_FD, SFE_BAD_INT_PTR,
    SFE_BAD_MODE_RW, SFE_BAD_OPEN_FORMAT, SFE_BAD_READ_ALIGN, SFE_BAD_SEEK, SFE_BAD_SF_INFO,
    SFE_BAD_SF_INFO_PTR, SFE_BAD_SNDFILE_PTR, SFE_BAD_WRITE_ALIGN, SFE_INTERNAL,
    SFE_IRCAM_BAD_CHANNELS, SFE_IRCAM_NO_MARKER, SFE_IRCAM_UNKNOWN_FORMAT, SFE_MALLOC_FAILED,
    SFE_MAX_ERROR, SFE_NIST_BAD_ENCODING, SFE_NIST_BAD_HEADER, SFE_NO_ERROR, SFE_NOT_READMODE,
    SFE_NOT_SEEKABLE, SFE_NOT_WRITEMODE, SFE_OPEN_FAILED, SFE_PAF_NO_MARKER, SFE_PAF_SHORT_HEADER,
    SFE_PAF_UNKNOWN_FORMAT, SFE_PAF_VERSION, SFE_RAW_BAD_BITWIDTH, SFE_RAW_READ_BAD_SPEC,
    SFE_SHORT_READ, SFE_SHORT_WRITE, SFE_SMTD_NO_SAMR, SFE_SMTD_NO_SEKD, SFE_SVX_BAD_COMP,
    SFE_SVX_NO_BODY, SFE_SVX_NO_DATA, SFE_SVX_NO_FORM, SFE_UNIMPLEMENTED, SFE_UNKNOWN_FORMAT,
    SFE_VOC_BAD_MARKER, SFE_VOC_BAD_VERSION, SFE_VOC_NO_CREATIVE, SFE_WAV_ADPCM_CHANNELS,
    SFE_WAV_ADPCM_NOT4BIT, SFE_WAV_BAD_BLOCKALIGN, SFE_WAV_BAD_FACT, SFE_WAV_BAD_FORMAT,
    SFE_WAV_BAD_PEAK, SFE_WAV_FMT_SHORT, SFE_WAV_FMT_TOO_BIG, SFE_WAV_GSM610_FORMAT,
    SFE_WAV_NO_DATA, SFE_WAV_NO_FMT, SFE_WAV_NO_RIFF, SFE_WAV_NO_WAVE, SFE_WAV_PEAK_B4_FMT,
    SFE_WAV_UNKNOWN_CHUNK,
};

// The `SF_FORMAT_*` values of `sndfile.h`: a major format (file type) ORed
// with a subtype (sample encoding).

/// Microsoft WAV format (big endian).
pub const SF_FORMAT_WAV: u32 = 0x10000;
/// Apple/SGI AIFF format (big endian).
pub const SF_FORMAT_AIFF: u32 = 0x20000;
/// Sun/NeXT AU format (big endian).
pub const SF_FORMAT_AU: u32 = 0x30000;
/// DEC AU format (little endian).
pub const SF_FORMAT_AULE: u32 = 0x40000;
/// RAW PCM data.
pub const SF_FORMAT_RAW: u32 = 0x50000;
/// Ensoniq PARIS file format.
pub const SF_FORMAT_PAF: u32 = 0x60000;
/// Amiga IFF / SVX8 / SV16 format.
pub const SF_FORMAT_SVX: u32 = 0x70000;
/// Sphere NIST format.
pub const SF_FORMAT_NIST: u32 = 0x80000;
/// Windows Media Audio.
pub const SF_FORMAT_WMA: u32 = 0x90000;
/// Sekd Samplitude.
pub const SF_FORMAT_SMPLTD: u32 = 0xA0000;
/// VOC files.
pub const SF_FORMAT_VOC: u32 = 0xB0000;
/// Sound Designer 2.
pub const SF_FORMAT_SD2: u32 = 0xC0000;
/// Rex2.
pub const SF_FORMAT_REX2: u32 = 0xD0000;
/// Berkeley/IRCAM/CARL.
pub const SF_FORMAT_IRCAM: u32 = 0xE0000;

/// PCM data in native file format.
pub const SF_FORMAT_PCM: u32 = 0x0001;
/// 32 bit floats.
pub const SF_FORMAT_FLOAT: u32 = 0x0002;
/// U-Law encoded.
pub const SF_FORMAT_ULAW: u32 = 0x0003;
/// A-Law encoded.
pub const SF_FORMAT_ALAW: u32 = 0x0004;
/// IMA ADPCM.
pub const SF_FORMAT_IMA_ADPCM: u32 = 0x0005;
/// Microsoft ADPCM.
pub const SF_FORMAT_MS_ADPCM: u32 = 0x0006;
/// Big endian PCM data.
pub const SF_FORMAT_PCM_BE: u32 = 0x0007;
/// Little endian PCM data.
pub const SF_FORMAT_PCM_LE: u32 = 0x0008;
/// Signed 8 bit PCM.
pub const SF_FORMAT_PCM_S8: u32 = 0x0009;
/// Unsigned 8 bit PCM.
pub const SF_FORMAT_PCM_U8: u32 = 0x000A;
/// SVX Fibonacci Delta encoding.
pub const SF_FORMAT_SVX_FIB: u32 = 0x000B;
/// SVX Exponential Delta encoding.
pub const SF_FORMAT_SVX_EXP: u32 = 0x000C;
/// GSM 6.10 encoding.
pub const SF_FORMAT_GSM610: u32 = 0x000D;
/// 32kbs G721 ADPCM encoding.
pub const SF_FORMAT_G721_32: u32 = 0x000E;
/// 24kbs G723 ADPCM encoding.
pub const SF_FORMAT_G723_24: u32 = 0x000F;
/// Big endian FLOAT.
pub const SF_FORMAT_FLOAT_BE: u32 = 0x0010;
/// Little endian FLOAT.
pub const SF_FORMAT_FLOAT_LE: u32 = 0x0011;

/// Mask for the subtype of a format value.
pub const SF_FORMAT_SUBMASK: u32 = 0xFFFF;
/// Mask for the major format of a format value.
pub const SF_FORMAT_TYPEMASK: u32 = 0x7FFF_0000;

/// The most items one `read_short` call passes to a reader. Upstream's
/// readers count items and bytes in `int`; this keeps both in range.
const MAX_READ_ITEMS: usize = 1 << 27;

/// `SF_INFO` in `sndfile.h`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SfInfo {
    pub samplerate: u32,
    /// Sample frames in the file, as the header (or the file size) gives
    /// them.
    pub samples: u32,
    pub channels: u32,
    /// Bits per sample of the decoded data. `read_short` always delivers
    /// 16-bit values; upstream's caller shifts them up by 8 when this is 8.
    pub pcmbitwidth: u32,
    /// `SF_FORMAT_*` major format ORed with a subtype.
    pub format: u32,
    pub sections: u32,
    pub seekable: u32,
}

/// An open sound file: the `SNDFILE` handle of `sndfile.h`. Dropping it
/// does what `sf_close` does.
pub struct SndFile {
    psf: Box<SfPrivate>,
}

impl SndFile {
    /// `sf_open_read` in `sndfile.c`. On failure the error is the `SFE_*`
    /// code that upstream leaves in `sf_errno` for `sf_getrerr (NULL)`.
    ///
    /// Upstream takes the path `"-"` to mean standard input. This function
    /// opens a file of that name instead; a caller that wants upstream's
    /// reading of it uses [`SndFile::open_read_stdin_from`].
    pub fn open_read(path: &Path) -> Result<(SndFile, SfInfo), i32> {
        let file = File::open(path).map_err(|_| SFE_OPEN_FAILED)?;
        Self::open_read_from(BufReader::new(file))
    }

    /// `sf_open_read` on an already open stream. The stream must be
    /// seekable; one whose length cannot be found gives `SFE_OPEN_FAILED`.
    pub fn open_read_from<R>(reader: R) -> Result<(SndFile, SfInfo), i32>
    where
        R: Read + Seek + Send + 'static,
    {
        let file = CFile::new(Box::new(reader)).map_err(|_| SFE_OPEN_FAILED)?;
        Self::open(file)
    }

    /// `sf_open_read` for the path `"-"`, with `reader` in the place of
    /// standard input. `reader` must be at its start.
    ///
    /// The stream is not measured: its length is taken to be 0x7FFF0000,
    /// which every size worked out from the file length then inherits, and
    /// the WAV and SVX parsers stop at the sound data instead of looking
    /// for chunks after it.
    ///
    /// Upstream seeks on standard input all the same, wherever its parsers
    /// seek on a file, starting with the way back to the start after the
    /// twelve bytes that tell the file type; whether that works is up to
    /// what standard input is. Here it is up to `reader`: `SeekFrom::Start`
    /// is the only kind of seek asked of it, and only when a read follows
    /// from a position other than the one the last read ended at. After a
    /// seek that fails, the read returns nothing and the stream counts as
    /// in error.
    ///
    /// Upstream's chunk parsers do not notice the end of standard input,
    /// and where they then never return, as happens with many an ordinary
    /// AIFF file, this function returns the error that an endless loop on a
    /// file is given.
    pub fn open_read_stdin_from<R>(reader: R) -> Result<(SndFile, SfInfo), i32>
    where
        R: Read + Seek + Send + 'static,
    {
        Self::open(CFile::unmeasured(Box::new(reader)))
    }

    /// The part of `sf_open_read` in `sndfile.c` that follows the opening
    /// and measuring of the file.
    fn open(file: CFile) -> Result<(SndFile, SfInfo), i32> {
        let mut psf = Box::new(SfPrivate::new(file));
        psf.sf.seekable = u32::from(psf.file.is_measured());

        let filetype = guess_file_type(&mut psf);

        let error = match filetype {
            SF_FORMAT_WAV => wav::wav_open_read(&mut psf),
            SF_FORMAT_AIFF => aiff::aiff_open_read(&mut psf),
            SF_FORMAT_AU => au::au_open_read(&mut psf),
            SF_FORMAT_PAF => paf::paf_open_read(&mut psf),
            SF_FORMAT_SVX => svx::svx_open_read(&mut psf),
            SF_FORMAT_NIST => nist::nist_open_read(&mut psf),
            SF_FORMAT_SMPLTD => samplitude::smpltd_open_read(&mut psf),
            SF_FORMAT_VOC => voc::voc_open_read(&mut psf),
            SF_FORMAT_IRCAM => ircam::ircam_open_read(&mut psf),
            _ => SFE_UNKNOWN_FORMAT,
        };

        if error != 0 {
            return Err(error);
        }

        if !validate_sfinfo(&psf.sf) {
            return Err(SFE_BAD_SF_INFO);
        }

        if !validate_psf(&psf) {
            // Upstream has this printf on standard output; it is kept
            // because the console encoder's output is meant to match. The
            // unit tests, which open damaged files by the thousand, leave
            // it out.
            #[cfg(not(test))]
            {
                use std::io::Write;
                let _ = std::io::stdout().write_all(b"validate_psf\n");
            }
            return Err(SFE_INTERNAL);
        }

        let sfinfo = psf.sf;
        Ok((SndFile { psf }, sfinfo))
    }

    /// `sf_read_short` in `sndfile.c`: reads up to `buf.len()` items
    /// (samples, counting every channel) and returns the number read.
    ///
    /// `buf.len()` must be a multiple of the channel count, or nothing is
    /// read. Items past the end of the file are set to zero. A buffer of
    /// more than 2^27 items is filled only up to that many.
    pub fn read_short(&mut self, buf: &mut [i16]) -> usize {
        let psf = &mut *self.psf;
        let channels = psf.sf.channels;

        // Upstream's handle check returns its error code from a function
        // whose result is an item count, so a handle whose magic number was
        // overwritten while the header was parsed "reads" four items on
        // every call without storing any.
        if psf.magick != SNDFILE_MAGICK {
            return (SFE_BAD_SNDFILE_PTR as usize).min(buf.len());
        }

        if channels == 0 || !(buf.len() as u64).is_multiple_of(u64::from(channels)) {
            return 0;
        }

        let buf = if buf.len() > MAX_READ_ITEMS {
            let len = MAX_READ_ITEMS - MAX_READ_ITEMS % channels as usize;
            &mut buf[..len]
        } else {
            buf
        };
        let len = buf.len() as i32;

        // End of file.
        if psf.current as u32 >= psf.sf.samples {
            buf.fill(0);
            return 0;
        }

        let mut reader = std::mem::take(&mut psf.reader);
        let count = match &mut reader {
            Reader::None => None,
            Reader::PcmSc => Some(pcm::pcm_read_sc2s(psf, buf, len)),
            Reader::PcmUc => Some(pcm::pcm_read_uc2s(psf, buf, len)),
            Reader::PcmBes => Some(pcm::pcm_read_bes2s(psf, buf, len)),
            Reader::PcmLes => Some(pcm::pcm_read_les2s(psf, buf, len)),
            Reader::PcmBet => Some(pcm::pcm_read_bet2s(psf, buf, len)),
            Reader::PcmLet => Some(pcm::pcm_read_let2s(psf, buf, len)),
            Reader::PcmBei => Some(pcm::pcm_read_bei2s(psf, buf, len)),
            Reader::PcmLei => Some(pcm::pcm_read_lei2s(psf, buf, len)),
            Reader::Ulaw => Some(ulaw::ulaw_read_ulaw2s(psf, buf, len)),
            Reader::Alaw => Some(alaw::alaw_read_alaw2s(psf, buf, len)),
            Reader::Float32 => Some(float32::host_read_f2s(psf, buf, len)),
            Reader::ImaAdpcm(pima) => Some(wav_ima_adpcm::ima_read_s(psf, pima, buf, len)),
            Reader::MsAdpcm(pms) => Some(wav_ms_adpcm::msadpcm_read_s(psf, pms, buf, len)),
            Reader::Gsm610(pgsm610) => Some(wav_gsm610::wav_gsm610_read_s(psf, pgsm610, buf, len)),
            Reader::G72x(pg72x) => Some(au_g72x::au_g72x_read_s(psf, pg72x, buf, len)),
            Reader::Paf24(ppaf24) => Some(paf::paf24_read_s(psf, ppaf24, buf, len)),
        };
        psf.reader = reader;
        let Some(count) = count else {
            return 0;
        };
        let mut count = count.max(0) as u32;

        if (psf.current as u32).wrapping_add(count / channels) > psf.sf.samples {
            count = psf
                .sf
                .samples
                .wrapping_sub(psf.current as u32)
                .wrapping_mul(channels);
            if let Some(extra) = buf.get_mut(count as usize..) {
                extra.fill(0);
            }
            psf.current = psf.sf.samples as i32;
        }

        // After the clamp above this moves `current` past the sample count;
        // the next call then reports end of file either way.
        psf.current = psf.current.wrapping_add((count / channels) as i32);

        (count as usize).min(buf.len())
    }
}

/// `guess_file_type` in `sndfile.c`: the file type from the first twelve
/// bytes, or 0.
///
/// Upstream goes on to accept `.au` / `.snd` file names as headerless AU
/// and everything else as raw PCM, but `sf_open_read` has no case for
/// either without `USE_LIBSND_ALL`, so both end as `SFE_UNKNOWN_FORMAT`,
/// like the REX2 and WMA signatures it also recognises.
fn guess_file_type(psf: &mut SfPrivate) -> u32 {
    let mut bytes = [0u8; 12];
    psf.read_bin(&mut bytes);
    let buffer =
        [0, 4, 8].map(|at| make_marker(bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]));

    if buffer[0] == make_marker(b'R', b'I', b'F', b'F')
        && buffer[2] == make_marker(b'W', b'A', b'V', b'E')
    {
        return SF_FORMAT_WAV;
    }

    if buffer[0] == make_marker(b'F', b'O', b'R', b'M') {
        if buffer[2] == make_marker(b'A', b'I', b'F', b'F')
            || buffer[2] == make_marker(b'A', b'I', b'F', b'C')
        {
            return SF_FORMAT_AIFF;
        }
        if buffer[2] == make_marker(b'8', b'S', b'V', b'X')
            || buffer[2] == make_marker(b'1', b'6', b'S', b'V')
        {
            return SF_FORMAT_SVX;
        }
        return 0;
    }

    if buffer[0] == make_marker(b'.', b's', b'n', b'd')
        || buffer[0] == make_marker(b'd', b'n', b's', b'.')
    {
        return SF_FORMAT_AU;
    }

    if buffer[0] == make_marker(b'f', b'a', b'p', b' ')
        || buffer[0] == make_marker(b' ', b'p', b'a', b'f')
    {
        return SF_FORMAT_PAF;
    }

    if buffer[0] == make_marker(b'N', b'I', b'S', b'T') {
        return SF_FORMAT_NIST;
    }

    if buffer[0] == make_marker(b'S', b'E', b'K', b'D')
        && buffer[1] == make_marker(b'S', b'A', b'M', b'R')
    {
        return SF_FORMAT_SMPLTD;
    }

    if buffer[0] == make_marker(b'C', b'r', b'e', b'a')
        && buffer[1] == make_marker(b't', b'i', b'v', b'e')
    {
        return SF_FORMAT_VOC;
    }

    if (buffer[0] & make_marker(0xFF, 0xFF, 0xF8, 0xFF)) == make_marker(0x64, 0xA3, 0x00, 0x00)
        || (buffer[0] & make_marker(0xFF, 0xF8, 0xFF, 0xFF)) == make_marker(0x00, 0x00, 0xA3, 0x64)
    {
        return SF_FORMAT_IRCAM;
    }

    0
}

/// `validate_sfinfo` in `sndfile.c`.
///
/// Upstream means to test the format's type and subtype, but writes
/// `! sfinfo->format & MASK`. With the type mask that is never true; with
/// the subtype mask it is true only when the whole format is zero. So the
/// one test left is for a zero format.
fn validate_sfinfo(sfinfo: &SfInfo) -> bool {
    if sfinfo.samplerate == 0 {
        return false;
    }
    if sfinfo.samples == 0 {
        return false;
    }
    if sfinfo.channels == 0 {
        return false;
    }
    if sfinfo.pcmbitwidth == 0 {
        return false;
    }
    if sfinfo.format == 0 {
        return false;
    }
    if sfinfo.sections == 0 {
        return false;
    }
    true
}

/// `validate_psf` in `sndfile.c`.
fn validate_psf(psf: &SfPrivate) -> bool {
    if psf.blockwidth == 0 {
        return false;
    }
    if psf.bytewidth == 0 {
        return false;
    }
    if psf.datalength == 0 {
        return false;
    }
    if psf.blockwidth != psf.sf.channels.wrapping_mul(psf.bytewidth) {
        return false;
    }
    true
}
