/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 *   Ported to Rust by Kei Ishida in 2026.
 */

//! Input through libsnd. Ported from `file_io/libsnd_io.c`.

use std::io::{Read, Seek, SeekFrom};

use rgogo_core::api::*;
use rgogo_core::state::InputDevice;

use crate::gogo_io::{Io, PcmFormat};
use crate::libsnd::{
    SFE_MALLOC_FAILED, SFE_OPEN_FAILED, SFE_UNKNOWN_FORMAT, SFE_WAV_NO_RIFF, SndFile,
};

/// An opened libsnd file with `read_input_libsnd8()` or
/// `read_input_libsnd16()`.
struct LibSndInput {
    sndfile: SndFile,
    /// The file holds 8-bit samples, which libsnd delivers unscaled.
    eight_bit: bool,
    /// The caller's buffer as samples.
    samples: Vec<i16>,
}

impl InputDevice for LibSndInput {
    /// Ported from `read_input_libsnd8()` and `read_input_libsnd16()` in
    /// libsnd_io.c.
    fn read(&mut self, buf: &mut [u8]) -> usize {
        // libsnd reads into the caller's buffer and may clear the part of
        // it that it does not fill, so the samples go there and back.
        let count = buf.len() / 2;
        self.samples.clear();
        self.samples.extend(
            buf.chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]])),
        );
        let read_sample_count = self.sndfile.read_short(&mut self.samples).min(count);
        if self.eight_bit {
            for sample in &mut self.samples[..read_sample_count] {
                *sample = (i32::from(*sample) << 8) as i16;
            }
        }
        for (pair, sample) in buf.chunks_exact_mut(2).zip(&self.samples) {
            pair.copy_from_slice(&sample.to_le_bytes());
        }
        read_sample_count * 2
    }
}

/// How much of standard input is kept for seeking backwards.
const STDIN_WINDOW: usize = 16 << 20;

/// Standard input as the stream libsnd reads for the file name `-`.
///
/// Upstream's libsnd seeks on standard input wherever its parsers seek on a
/// file. That works when standard input is a file, and fails without notice
/// on a pipe, where the parsers then read from the wrong place and refuse
/// the file. `std` cannot seek on standard input nor tell which of the two
/// it is, so here every standard input behaves as a file does: seeking
/// forwards reads and drops the bytes between, and seeking backwards works
/// within the last 16 MiB read. Further back the seek fails.
struct StdinSeek<R> {
    /// Standard input.
    source: R,
    /// How many bytes stay available for seeking backwards.
    keep: usize,
    /// The last bytes read from standard input.
    window: Vec<u8>,
    /// The stream position of `window[0]`.
    base: u64,
    /// The stream position of the next read.
    pos: u64,
}

impl<R: Read> StdinSeek<R> {
    fn new(source: R, keep: usize) -> Self {
        Self {
            source,
            keep,
            window: Vec::new(),
            base: 0,
            pos: 0,
        }
    }

    /// The stream position after the last byte read from standard input.
    fn end(&self) -> u64 {
        self.base + self.window.len() as u64
    }

    /// Reads more of standard input into the window; false at its end.
    fn fetch(&mut self) -> bool {
        if self.window.len() >= 2 * self.keep {
            let drop = self.window.len() - self.keep;
            self.window.drain(..drop);
            self.base += drop as u64;
        }
        let mut chunk = [0u8; 8192];
        loop {
            match self.source.read(&mut chunk) {
                Ok(0) => return false,
                Ok(n) => {
                    self.window.extend_from_slice(&chunk[..n]);
                    return true;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return false,
            }
        }
    }
}

impl<R: Read> Read for StdinSeek<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.end() {
            if !self.fetch() {
                return Ok(0);
            }
        }
        let start = (self.pos - self.base) as usize;
        let n = buf.len().min(self.window.len() - start);
        buf[..n].copy_from_slice(&self.window[start..start + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl<R: Read> Seek for StdinSeek<R> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        // libsnd asks for no other kind of seek on an unmeasured stream.
        match to {
            SeekFrom::Start(pos) if pos >= self.base => {
                self.pos = pos;
                Ok(pos)
            }
            _ => Err(std::io::ErrorKind::Unsupported.into()),
        }
    }
}

impl Io {
    /// Opens the input file through libsnd, which finds out the format by
    /// itself.
    ///
    /// Ported from `open_input_libsnd()` in libsnd_io.c.
    pub(crate) fn open_input_libsnd(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        let opened = if self.in_file_name == b"-" {
            SndFile::open_read_stdin_from(StdinSeek::new(std::io::stdin(), STDIN_WINDOW))
        } else {
            SndFile::open_read(&self.input_path())
        };
        let (sndfile, sfinfo) = match opened {
            Ok(opened) => opened,
            Err(err) => {
                return match err {
                    SFE_MALLOC_FAILED => ME_NOMEMORY,
                    SFE_OPEN_FAILED => ME_INFILE_NOFOUND,
                    SFE_UNKNOWN_FORMAT => ME_WAVETYPE_ERR,
                    _ if err >= SFE_WAV_NO_RIFF => ME_WAVETYPE_ERR,
                    _ => ME_INTERNALERROR,
                };
            }
        };

        pcm_format.n_bit = 16;
        pcm_format.n_chn = sfinfo.channels as i32;
        pcm_format.n_freq = sfinfo.samplerate as i32;
        pcm_format.n_size = sfinfo.samples.wrapping_mul(sfinfo.channels).wrapping_mul(2);

        let eight_bit = match sfinfo.pcmbitwidth {
            8 => true,
            16 => false,
            _ => return ME_WAVETYPE_ERR,
        };
        self.set_input_handle(Box::new(LibSndInput {
            sndfile,
            eight_bit,
            samples: Vec::new(),
        }));

        // The PCM format is set right here, so BE.open_input_format has
        // nothing to do.
        self.open_input_format = None;

        ME_NOERR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_at(stream: &mut StdinSeek<std::io::Cursor<Vec<u8>>>, pos: u64, len: usize) -> Vec<u8> {
        stream.seek(SeekFrom::Start(pos)).unwrap();
        let mut out = vec![0u8; len];
        let mut filled = 0;
        while filled < len {
            match stream.read(&mut out[filled..]).unwrap() {
                0 => break,
                n => filled += n,
            }
        }
        out.truncate(filled);
        out
    }

    #[test]
    fn standard_input_seeks_like_a_file() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7 + i / 251) as u8).collect();
        let mut stream = StdinSeek::new(std::io::Cursor::new(data.clone()), 20_000);

        assert_eq!(read_at(&mut stream, 0, 12), data[..12]);
        // Back to the start, as the parsers do after guessing the format.
        assert_eq!(read_at(&mut stream, 0, 44), data[..44]);
        // Forwards over bytes never read, and back within what is kept.
        assert_eq!(read_at(&mut stream, 30_000, 100), data[30_000..30_100]);
        assert_eq!(read_at(&mut stream, 29_000, 2_000), data[29_000..31_000]);
        // Up to the end, and past it.
        assert_eq!(read_at(&mut stream, 99_990, 100), data[99_990..]);
        assert_eq!(read_at(&mut stream, 0x5353_4E44, 4), []);
        assert_eq!(read_at(&mut stream, 99_000, 10), data[99_000..99_010]);

        // What is no longer kept cannot be gone back to, and only seeks
        // from the start are known.
        assert!(stream.seek(SeekFrom::Start(0)).is_err());
        assert!(stream.seek(SeekFrom::End(0)).is_err());
        assert!(stream.seek(SeekFrom::Current(-1)).is_err());
    }
}
