/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * The functions of this file follow the declarations of engine/tool.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! Helpers for files and error messages. Ported from `engine/tool.c`.
//!
//! `setBinaryMode()` has no counterpart: it switches the C runtime's stdin
//! and stdout away from text mode on Windows, and Rust's standard streams
//! never translate line ends. `bzeroAligned8()` is used by the encoder core
//! only.

use std::io::Write;

use rgogo_core::state::InputDevice;

/*
 * The constant below is ported from engine/common.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `MAX_FILE_LEN` of common.h: the size of upstream's file name buffers,
/// including the terminating NUL.
pub const MAX_FILE_LEN: usize = if cfg!(windows) { 260 } else { 256 };

/// What [`get_wave_info`] takes from the header of a WAV file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaveInfo {
    /// Size of the data chunk in bytes, as the header gives it.
    pub size: u32,
    pub bit: i32,
    pub freq: i32,
    pub channel: i32,
}

/// Reads the header of a WAV file from `device` up to the start of the
/// sample data. `None` is upstream's `ERR`.
///
/// Upstream reads `struct CK_WAVE` (36 bytes with a 32-bit `long`) in one
/// piece: the RIFF header and a format chunk that must come first and must be
/// PCM. It does not look at the size of the format chunk; instead it reads on
/// byte by byte until the four bytes "data" turn up, wherever that is, and
/// takes the four bytes after them as the size of the data.
///
/// Ported from `getWaveInfo()` in tool.c.
pub fn get_wave_info(device: &mut dyn InputDevice) -> Option<WaveInfo> {
    let mut wav = [0u8; 36];
    if device.read(&mut wav) != wav.len() {
        return None;
    }

    let format_id = i16::from_le_bytes([wav[20], wav[21]]);
    if &wav[0..4] != b"RIFF" || &wav[8..16] != b"WAVEfmt " || format_id != 1 {
        return None;
    }

    let mut prevbuf = [0u8; 8];
    loop {
        prevbuf.copy_within(1.., 0);
        if device.read(&mut prevbuf[7..]) != 1 {
            return None;
        }
        if &prevbuf[..4] == b"data" {
            break;
        }
    }
    // Here prevbuf is "data" followed by the size of the data chunk.

    // The channel count and the sample width are `short` in upstream's
    // struct, so they are sign-extended.
    Some(WaveInfo {
        size: u32::from_le_bytes([prevbuf[4], prevbuf[5], prevbuf[6], prevbuf[7]]),
        freq: i32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
        bit: i32::from(i16::from_le_bytes([wav[34], wav[35]])),
        channel: i32::from(i16::from_le_bytes([wav[22], wav[23]])),
    })
}

/// Changes the suffix of the file name `src` to `ext` (which includes the
/// dot). `None` is upstream's `ERR`: a name that does not fit in a buffer of
/// `max_len` bytes with its NUL.
///
/// Only the last `ext.len()` bytes of the name are searched for the dot of a
/// suffix to replace, so a longer suffix stays and `ext` is appended to it
/// (`a.wave` becomes `a.wave.mp3`). The search works on bytes, as upstream's
/// does on a string in the system's code page.
///
/// The second value tells whether a suffix was cut off.
///
/// Ported from `changeSuffix()` in tool.c.
pub fn change_suffix(src: &[u8], ext: &[u8], max_len: usize) -> Option<(Vec<u8>, bool)> {
    let extlen = ext.len();
    let len = src.len();
    if len >= max_len {
        return None;
    }
    let mut dest = src.to_vec();
    let mut cut = false;
    for p in (len - len.min(extlen)..len).rev() {
        if dest[p] == b'\\' || dest[p] == b'/' {
            break; // no suffix
        }
        if dest[p] == b'.' {
            dest.truncate(p);
            cut = true;
            break;
        }
    }
    if dest.len() + extlen >= max_len {
        return None;
    }
    dest.extend_from_slice(ext);
    Some((dest, cut))
}

/// Writes a message of the encoder to standard error. Installed as
/// `RO.printf`; the message arrives formatted.
///
/// Upstream's DLL build for Windows shows the message in a message box
/// titled "GOGO.DLL" instead. That is left to the DLL crate, which can
/// install its own function in `Ro::printf`.
///
/// Ported from `errPrintf()` in tool.c.
pub fn err_printf(msg: &str) {
    let _ = std::io::stderr().write_all(msg.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Bytes(Vec<u8>, usize);

    impl InputDevice for Bytes {
        fn read(&mut self, buf: &mut [u8]) -> usize {
            let n = buf.len().min(self.0.len() - self.1);
            buf[..n].copy_from_slice(&self.0[self.1..self.1 + n]);
            self.1 += n;
            n
        }
    }

    fn header(format: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&100u32.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&format.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&0u32.to_le_bytes());
        wav.extend_from_slice(&0u16.to_le_bytes());
        wav.extend_from_slice(&bits.to_le_bytes());
        wav
    }

    fn parse(bytes: Vec<u8>) -> (Option<WaveInfo>, usize) {
        let mut device = Bytes(bytes, 0);
        let info = get_wave_info(&mut device);
        (info, device.1)
    }

    #[test]
    fn plain_header() {
        let mut wav = header(1, 2, 44100, 16);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&1234u32.to_le_bytes());
        wav.extend_from_slice(&[1, 2, 3, 4]);
        let (info, pos) = parse(wav);
        let expected = WaveInfo {
            size: 1234,
            bit: 16,
            freq: 44100,
            channel: 2,
        };
        assert_eq!(info, Some(expected));
        assert_eq!(pos, 44);
    }

    #[test]
    fn data_is_searched_byte_by_byte() {
        // A longer format chunk and a chunk before the data are skipped
        // without their sizes being read; the search stops at the first
        // "data", here at an odd offset.
        let mut wav = header(1, 1, 8000, 8);
        wav.extend_from_slice(&[0, 0, 0]);
        wav.extend_from_slice(b"LISTxxdat");
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&7u32.to_le_bytes());
        let len = wav.len();
        let (info, pos) = parse(wav);
        let expected = WaveInfo {
            size: 7,
            bit: 8,
            freq: 8000,
            channel: 1,
        };
        assert_eq!(info, Some(expected));
        assert_eq!(pos, len);
    }

    #[test]
    fn rejected_headers() {
        // Not PCM.
        let mut wav = header(0xFFFE, 2, 44100, 16);
        wav.extend_from_slice(b"data\0\0\0\0");
        assert_eq!(parse(wav).0, None);
        // The format chunk does not come first.
        let mut wav = header(1, 2, 44100, 16);
        wav[12..16].copy_from_slice(b"LIST");
        wav.extend_from_slice(b"data\0\0\0\0");
        assert_eq!(parse(wav).0, None);
        // Not RIFF.
        let mut wav = header(1, 2, 44100, 16);
        wav[0..4].copy_from_slice(b"RIFX");
        wav.extend_from_slice(b"data\0\0\0\0");
        assert_eq!(parse(wav).0, None);
        // Shorter than the header.
        assert_eq!(parse(header(1, 2, 44100, 16)[..35].to_vec()).0, None);
        assert_eq!(parse(Vec::new()).0, None);
        // No data chunk, or its size is cut off.
        assert_eq!(parse(header(1, 2, 44100, 16)).0, None);
        let mut wav = header(1, 2, 44100, 16);
        wav.extend_from_slice(b"data\0\0\0");
        assert_eq!(parse(wav).0, None);
    }

    #[test]
    fn short_fields_are_sign_extended() {
        let mut wav = header(1, 0xFFFF, 0x8000_0000, 0xFFF0);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let (info, _) = parse(wav);
        let expected = WaveInfo {
            size: 0xFFFF_FFFF,
            bit: -16,
            freq: i32::MIN,
            channel: -1,
        };
        assert_eq!(info, Some(expected));
    }

    fn suffix(src: &str, ext: &str) -> Option<(String, bool)> {
        change_suffix(src.as_bytes(), ext.as_bytes(), 256)
            .map(|(name, cut)| (String::from_utf8(name).unwrap(), cut))
    }

    #[test]
    fn suffixes() {
        assert_eq!(suffix("a.wav", ".mp3"), Some(("a.mp3".into(), true)));
        assert_eq!(suffix("a.wave", ".mp3"), Some(("a.wave.mp3".into(), false)));
        assert_eq!(suffix("a.wave", ".wave"), Some(("a.wave".into(), true)));
        assert_eq!(suffix("a.b.c", ".rmp"), Some(("a.b.rmp".into(), true)));
        assert_eq!(
            suffix("dir.x/a", ".mp3"),
            Some(("dir.x/a.mp3".into(), false))
        );
        assert_eq!(suffix("d.x\\a", ".mp3"), Some(("d.x\\a.mp3".into(), false)));
        assert_eq!(suffix("", ".mp3"), Some((".mp3".into(), false)));
        assert_eq!(suffix("stdin", ".mp3"), Some(("stdin.mp3".into(), false)));
        assert_eq!(suffix(".wav", ".mp3"), Some((".mp3".into(), true)));
        assert_eq!(suffix("a.", ".wav"), Some(("a.wav".into(), true)));
    }

    #[test]
    fn suffix_length_limits() {
        let long = "x".repeat(255);
        assert_eq!(suffix(&long, ".mp3"), None);
        assert_eq!(suffix(&"x".repeat(256), ".mp3"), None);
        // 251 + 4 = 255 fits with the NUL, 252 + 4 does not.
        assert!(suffix(&"x".repeat(251), ".mp3").is_some());
        assert_eq!(suffix(&"x".repeat(252), ".mp3"), None);
        let name = format!("{}.wav", "x".repeat(251));
        assert_eq!(suffix(&name, ".mp3").unwrap().0.len(), 255);
    }
}
