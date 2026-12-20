/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 T.Narita
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 *   Ported to Rust by Kei Ishida in 2026.
 */

//! The chunk headers of the RIFF output formats. Ported from
//! `engine/filehead.h`.
//!
//! Upstream declares the chunks as C structs and writes them member by
//! member, so the files hold the members without padding, in the byte order
//! of the machine (little-endian on x86). `long` is 32 bits in every build
//! upstream supports.
//!
//! ```text
//! CK_RIFF  chunk "RIFF", size, form "WAVE" or "RMP3"          12 bytes
//! CK_FMT   chunk "fmt ", size (30),                           38 bytes
//!          formatID (0x55 = WAVE_FORMAT_MPEGLAYER3), num_of_channel,
//!          srate, avg_bytes_per_sec, block_size (1), bits_per_sample (0),
//!          cbSize (12), wID (1 = MPEGLAYER3_ID_MPEG), fdwFlags (2),
//!          nBlockSize (bytes per frame), nFramesPerBlock (1), nCodecDelay
//! CK_FACT  chunk "fact", size (4), num_of_sample              12 bytes
//! CK_DATA  chunk "data", size                                  8 bytes
//! CK_LIST  chunk "LIST", size, form "INFO"                    12 bytes
//! ```

/// Bytes of `struct CK_RIFF` without padding.
pub const SIZE_OF_CK_RIFF: usize = 12;
/// Bytes of `struct CK_FMT` without padding.
pub const SIZE_OF_CK_FMT: usize = 38;
/// Bytes of `struct CK_FACT` without padding.
pub const SIZE_OF_CK_FACT: usize = 12;
/// Bytes of `struct CK_DATA` without padding.
pub const SIZE_OF_CK_DATA: usize = 8;
/// `struct CK_WAVE`: what a RIFF/WAVE file holds before the MP3 data.
pub const SIZE_OF_CK_WAVE: usize =
    SIZE_OF_CK_RIFF + SIZE_OF_CK_FMT + SIZE_OF_CK_FACT + SIZE_OF_CK_DATA;
/// `struct CK_RMP`: what a RIFF/RMP file holds before the MP3 data.
pub const SIZE_OF_CK_RMP: usize = SIZE_OF_CK_RIFF + SIZE_OF_CK_DATA;
/// Bytes of `struct CK_LIST` without padding.
pub const SIZE_OF_CK_LIST: usize = 12;
