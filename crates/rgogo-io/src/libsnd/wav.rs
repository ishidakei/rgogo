// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/wav.c, and wav.h, which carries no notice).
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

//! RIFF/WAVE header parser.

use super::alaw::alaw_read_init;
use super::common::{
    ChunkLoopPasses, SF_BUFFER_LEN, SF_CHARS_UNSIGNED, SF_ENDIAN_LITTLE, SFE_INTERNAL,
    SFE_UNIMPLEMENTED, SFE_WAV_ADPCM_CHANNELS, SFE_WAV_ADPCM_NOT4BIT, SFE_WAV_BAD_FACT,
    SFE_WAV_BAD_PEAK, SFE_WAV_FMT_SHORT, SFE_WAV_FMT_TOO_BIG, SFE_WAV_GSM610_FORMAT,
    SFE_WAV_NO_DATA, SFE_WAV_NO_FMT, SFE_WAV_NO_RIFF, SFE_WAV_NO_WAVE, SFE_WAV_PEAK_B4_FMT,
    SFE_WAV_UNKNOWN_CHUNK, SfPrivate, bitwidth2bytes, make_marker, marker_is_printable,
};
use super::pcm::pcm_read_init;
use super::ulaw::ulaw_read_init;
use super::wav_gsm610::wav_gsm610_reader_init;
use super::wav_ima_adpcm::wav_ima_reader_init;
use super::wav_ms_adpcm::wav_msadpcm_reader_init;
use super::{
    SF_FORMAT_ALAW, SF_FORMAT_GSM610, SF_FORMAT_IMA_ADPCM, SF_FORMAT_MS_ADPCM, SF_FORMAT_PCM,
    SF_FORMAT_ULAW, SF_FORMAT_WAV,
};

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_MS_ADPCM: u16 = 0x0002;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_ALAW: u16 = 0x0006;
const WAVE_FORMAT_MULAW: u16 = 0x0007;
const WAVE_FORMAT_IMA_ADPCM: u16 = 0x0011;
const WAVE_FORMAT_GSM610: u16 = 0x0031;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

const RIFF_MARKER: u32 = make_marker(b'R', b'I', b'F', b'F');
const WAVE_MARKER: u32 = make_marker(b'W', b'A', b'V', b'E');
const FMT_MARKER: u32 = make_marker(b'f', b'm', b't', b' ');
const DATA_MARKER: u32 = make_marker(b'd', b'a', b't', b'a');
const FACT_MARKER: u32 = make_marker(b'f', b'a', b'c', b't');
const PEAK_MARKER: u32 = make_marker(b'P', b'E', b'A', b'K');

const CUE_MARKER: u32 = make_marker(b'c', b'u', b'e', b' ');
const LIST_MARKER: u32 = make_marker(b'L', b'I', b'S', b'T');
const INFO_MARKER: u32 = make_marker(b'I', b'N', b'F', b'O');
const ADTL_MARKER: u32 = make_marker(b'a', b'd', b't', b'l');
const LABL_MARKER: u32 = make_marker(b'l', b'a', b'b', b'l');
const NOTE_MARKER: u32 = make_marker(b'n', b'o', b't', b'e');
const SMPL_MARKER: u32 = make_marker(b's', b'm', b'p', b'l');
const BEXT_MARKER: u32 = make_marker(b'b', b'e', b'x', b't');
const MEXT_MARKER: u32 = make_marker(b'M', b'E', b'X', b'T');
const DISP_MARKER: u32 = make_marker(b'D', b'I', b'S', b'P');
const ACID_MARKER: u32 = make_marker(b'a', b'c', b'i', b'd');
const PAD_MARKER: u32 = make_marker(b'P', b'A', b'D', b' ');

const ISFT_MARKER: u32 = make_marker(b'I', b'S', b'F', b'T');
const ICRD_MARKER: u32 = make_marker(b'I', b'C', b'R', b'D');
const ICOP_MARKER: u32 = make_marker(b'I', b'C', b'O', b'P');
const IART_MARKER: u32 = make_marker(b'I', b'A', b'R', b'T');
const INAM_MARKER: u32 = make_marker(b'I', b'N', b'A', b'M');
const IENG_MARKER: u32 = make_marker(b'I', b'E', b'N', b'G');
const IPRD_MARKER: u32 = make_marker(b'I', b'P', b'R', b'D');
const ISRC_MARKER: u32 = make_marker(b'I', b'S', b'R', b'C');
const ISBJ_MARKER: u32 = make_marker(b'I', b'S', b'B', b'J');
const ICMT_MARKER: u32 = make_marker(b'I', b'C', b'M', b'T');

const HAVE_RIFF: i32 = 0x01;
const HAVE_WAVE: i32 = 0x02;
const HAVE_FMT: i32 = 0x04;
const HAVE_FACT: i32 = 0x08;
const HAVE_PEAK: i32 = 0x10;
const HAVE_DATA: i32 = 0x20;

// The three constants below are ported from file_io/libsnd/common.h:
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

/// `sizeof (PEAK_CHUNK)` in `common.h`: two ints and sixteen `PEAK_POS`.
pub(crate) const SIZEOF_PEAK_CHUNK: u32 = 136;
/// `sizeof (PEAK_CHUNK) - sizeof (peak.peak)`.
pub(crate) const SIZEOF_PEAK_HEADER: u32 = 8;
/// `sizeof (PEAK_POS)` in `common.h`.
pub(crate) const SIZEOF_PEAK_POS: u32 = 8;

/// `sizeof (WAV_FMT)` in `wav.h`.
const SIZEOF_WAV_FMT: u32 = 512;

/// `sizeof (MS_ADPCM_WAV_FMT) / sizeof (int)`, the limit `read_fmt_chunk`
/// puts on the coefficient count of an MS ADPCM `fmt ` chunk. `wav.h` packs
/// its structs under `_WIN32` only, which makes this one 50 bytes there and
/// 52 bytes elsewhere: upstream's Windows builds allow 12 coefficient pairs
/// and its other builds 13. The port does what upstream does on the
/// platform it is built for. The two differ only for a chunk that declares
/// more than 12 pairs and is too short to hold 13.
const MS_ADPCM_MAX_COEFFS: u16 = if cfg!(windows) { 12 } else { 13 };

/// The members of the `WAV_FMT` union in `wav.h` that are read back after
/// `read_fmt_chunk` has filled them in.
#[derive(Default)]
pub(crate) struct WavFmt {
    pub(crate) format: u16,
    pub(crate) channels: u16,
    pub(crate) blockalign: u16,
    pub(crate) samplesperblock: u16,
}

/// `wav_open_read` in `wav.c`.
pub(crate) fn wav_open_read(psf: &mut SfPrivate) -> i32 {
    let mut wav_fmt = WavFmt::default();
    let mut parsestage = 0;
    let mut format = 0u16;
    let mut passes = ChunkLoopPasses::default();

    // Set position to start of file to begin reading header.
    psf.seek_set(0);

    loop {
        let marker = psf.read_marker();
        match marker {
            RIFF_MARKER => {
                if parsestage != 0 {
                    return SFE_WAV_NO_RIFF;
                }
                psf.read_le32();
                parsestage |= HAVE_RIFF;
            }

            WAVE_MARKER => {
                if (parsestage & HAVE_RIFF) != HAVE_RIFF {
                    return SFE_WAV_NO_WAVE;
                }
                parsestage |= HAVE_WAVE;
            }

            FMT_MARKER => {
                if (parsestage & (HAVE_RIFF | HAVE_WAVE)) != (HAVE_RIFF | HAVE_WAVE) {
                    return SFE_WAV_NO_FMT;
                }
                let error = read_fmt_chunk(psf, &mut wav_fmt);
                if error != 0 {
                    return error;
                }

                format = wav_fmt.format;
                parsestage |= HAVE_FMT;
            }

            DATA_MARKER => {
                if (parsestage & (HAVE_RIFF | HAVE_WAVE | HAVE_FMT))
                    != (HAVE_RIFF | HAVE_WAVE | HAVE_FMT)
                {
                    return SFE_WAV_NO_DATA;
                }

                psf.datalength = psf.read_le32() as i32;

                psf.dataoffset = psf.file.ftell();

                if psf.filelength < psf.dataoffset.wrapping_add(psf.datalength) {
                    psf.datalength = psf.filelength.wrapping_sub(psf.dataoffset);
                }

                if format == WAVE_FORMAT_MS_ADPCM && psf.datalength % 2 != 0 {
                    psf.datalength = psf.datalength.wrapping_add(1);
                }

                parsestage |= HAVE_DATA;

                if psf.sf.seekable != 0 {
                    // Seek past data and continue reading header.
                    psf.file.fseek_cur(psf.datalength);
                }
            }

            FACT_MARKER => {
                if (parsestage & (HAVE_RIFF | HAVE_WAVE | HAVE_FMT))
                    != (HAVE_RIFF | HAVE_WAVE | HAVE_FMT)
                {
                    return SFE_WAV_BAD_FACT;
                }

                let dword = psf.read_le32();
                psf.read_le32();

                // sizeof (FACT_CHUNK)
                if dword > 4 {
                    psf.seek_cur((dword - 4) as i32);
                }

                parsestage |= HAVE_FACT;
            }

            PEAK_MARKER => {
                if (parsestage & (HAVE_RIFF | HAVE_WAVE | HAVE_FMT))
                    != (HAVE_RIFF | HAVE_WAVE | HAVE_FMT)
                {
                    return SFE_WAV_PEAK_B4_FMT;
                }

                let dword = psf.read_le32();

                if dword > SIZEOF_PEAK_CHUNK {
                    psf.seek_cur(dword as i32);
                    return SFE_WAV_BAD_PEAK;
                }
                if dword
                    != SIZEOF_PEAK_HEADER
                        .wrapping_add(psf.sf.channels.wrapping_mul(SIZEOF_PEAK_POS))
                {
                    psf.seek_cur(dword as i32);
                    return SFE_WAV_BAD_PEAK;
                }

                psf.read_le32();
                psf.read_le32();

                for _ in 0..psf.sf.channels {
                    psf.read_le_float();
                    psf.read_le32();
                }

                parsestage |= HAVE_PEAK;
            }

            INFO_MARKER | LIST_MARKER => {
                let error = wav_subchunk_parse(psf);
                if error != 0 {
                    return error;
                }
            }

            BEXT_MARKER | CUE_MARKER | DISP_MARKER | MEXT_MARKER | SMPL_MARKER | ACID_MARKER
            | PAD_MARKER => {
                let mut dword = psf.read_le32();
                dword = dword.wrapping_add(dword & 1);
                psf.seek_cur(dword as i32);
            }

            _ => {
                if marker_is_printable(marker) {
                    let dword = psf.read_le32();
                    psf.seek_cur(dword as i32);
                } else if psf.file.ftell() & 0x03 != 0 {
                    // Unknown chunk marker off a four-byte boundary:
                    // resynchronise one byte further on.
                    psf.seek_cur(-3);
                }
                // An unknown marker on a four-byte boundary is only logged
                // upstream; the loop carries on with the next four bytes.
            }
        }

        if psf.sf.seekable == 0 && (parsestage & HAVE_DATA) != 0 {
            break;
        }

        if psf.file.ferror() {
            psf.file.clearerr();
            break;
        }

        if psf.file.ftell() >= psf.filelength.wrapping_sub(8) {
            break;
        }

        if psf.chunk_loop_spent(&mut passes) {
            return SFE_WAV_UNKNOWN_CHUNK;
        }
    }

    if psf.dataoffset == 0 {
        return SFE_WAV_NO_DATA;
    }

    psf.current = 0;
    // All WAV files are little endian.
    psf.endian = SF_ENDIAN_LITTLE;
    psf.sf.sections = 1;

    psf.file.fseek_set(psf.dataoffset);

    let available = if psf.filelength.wrapping_sub(psf.dataoffset) < psf.datalength {
        psf.filelength.wrapping_sub(psf.dataoffset)
    } else {
        psf.datalength
    };
    if let Some(samples) = (available as u32).checked_div(psf.blockwidth) {
        psf.sf.samples = samples;
    }

    match format {
        WAVE_FORMAT_PCM | WAVE_FORMAT_EXTENSIBLE => {
            psf.sf.format = SF_FORMAT_WAV | SF_FORMAT_PCM;
            if psf.bytewidth == 1 {
                psf.chars = SF_CHARS_UNSIGNED;
            }

            pcm_read_init(psf)
        }

        WAVE_FORMAT_MULAW => {
            psf.sf.format = SF_FORMAT_WAV | SF_FORMAT_ULAW;
            ulaw_read_init(psf);
            0
        }

        WAVE_FORMAT_ALAW => {
            psf.sf.format = SF_FORMAT_WAV | SF_FORMAT_ALAW;
            alaw_read_init(psf);
            0
        }

        WAVE_FORMAT_MS_ADPCM => {
            psf.sf.format = SF_FORMAT_WAV | SF_FORMAT_MS_ADPCM;
            wav_msadpcm_reader_init(psf, &wav_fmt)
        }

        WAVE_FORMAT_IMA_ADPCM => {
            psf.sf.format = SF_FORMAT_WAV | SF_FORMAT_IMA_ADPCM;
            wav_ima_reader_init(psf, &wav_fmt)
        }

        WAVE_FORMAT_GSM610 => {
            psf.sf.format = SF_FORMAT_WAV | SF_FORMAT_GSM610;
            wav_gsm610_reader_init(psf)
        }

        // Includes WAVE_FORMAT_IEEE_FLOAT: upstream compiles its float
        // reader in only with USE_LIBSND_ALL, which no build defines.
        _ => SFE_UNIMPLEMENTED,
    }
}

/// `read_fmt_chunk` in `wav.c`.
fn read_fmt_chunk(psf: &mut SfPrivate, wav_fmt: &mut WavFmt) -> i32 {
    *wav_fmt = WavFmt::default();

    let structsize = psf.read_le32();

    if structsize < 16 {
        return SFE_WAV_FMT_SHORT;
    }
    if structsize > SIZEOF_WAV_FMT {
        return SFE_WAV_FMT_TOO_BIG;
    }

    // Read the minimal WAV file header here.
    wav_fmt.format = psf.read_le16();
    wav_fmt.channels = psf.read_le16();
    let samplerate = psf.read_le32();
    psf.read_le32();
    wav_fmt.blockalign = psf.read_le16();
    let bitwidth = psf.read_le16();
    let mut bytesread = 16u32;

    psf.sf.samplerate = samplerate;
    // Corrected when the data chunk has been read.
    psf.sf.samples = 0;
    psf.sf.channels = u32::from(wav_fmt.channels);

    match wav_fmt.format {
        WAVE_FORMAT_PCM | WAVE_FORMAT_IEEE_FLOAT => {
            psf.sf.pcmbitwidth = u32::from(bitwidth);
            psf.bytewidth = bitwidth2bytes(u32::from(bitwidth));
        }

        WAVE_FORMAT_ALAW | WAVE_FORMAT_MULAW => {
            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 1;
            if structsize >= 18 {
                psf.read_le16();
                bytesread += 2;
            }
        }

        WAVE_FORMAT_IMA_ADPCM => {
            if bitwidth != 4 {
                return SFE_WAV_ADPCM_NOT4BIT;
            }
            if wav_fmt.channels < 1 || wav_fmt.channels > 2 {
                return SFE_WAV_ADPCM_CHANNELS;
            }

            psf.read_le16();
            wav_fmt.samplesperblock = psf.read_le16();
            bytesread += 4;

            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 2;
        }

        WAVE_FORMAT_MS_ADPCM => {
            if bitwidth != 4 {
                return SFE_WAV_ADPCM_NOT4BIT;
            }
            if wav_fmt.channels < 1 || wav_fmt.channels > 2 {
                return SFE_WAV_ADPCM_CHANNELS;
            }

            psf.read_le16();
            wav_fmt.samplesperblock = psf.read_le16();
            let numcoeffs = psf.read_le16().min(MS_ADPCM_MAX_COEFFS);
            bytesread += 6;

            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 2;

            // The coefficients in the file are read and then ignored; the
            // decoder uses its built-in tables.
            for _ in 0..numcoeffs {
                psf.read_le16();
                psf.read_le16();
                bytesread += 4;
            }
        }

        WAVE_FORMAT_GSM610 => {
            if wav_fmt.channels != 1 || wav_fmt.blockalign != 65 {
                return SFE_WAV_GSM610_FORMAT;
            }

            psf.read_le16();
            wav_fmt.samplesperblock = psf.read_le16();
            bytesread += 4;

            if wav_fmt.samplesperblock != 320 {
                return SFE_WAV_GSM610_FORMAT;
            }

            psf.sf.pcmbitwidth = 16;
            psf.bytewidth = 2;
        }

        WAVE_FORMAT_EXTENSIBLE => {
            // The sub-format GUID is read and ignored: every extensible
            // file is taken to be PCM.
            psf.read_le16();
            psf.read_le16();
            psf.read_le32();
            bytesread += 8;

            psf.read_le32();
            psf.read_le16();
            psf.read_le16();
            bytesread += 8;

            for _ in 0..8 {
                psf.read_byte();
                bytesread += 1;
            }
            psf.sf.pcmbitwidth = u32::from(bitwidth);
            psf.bytewidth = bitwidth2bytes(u32::from(bitwidth));
        }

        _ => {}
    }

    if bytesread > structsize {
        return SFE_WAV_FMT_SHORT;
    }
    psf.file.skip_read(u64::from(structsize - bytesread));

    psf.blockwidth = u32::from(wav_fmt.channels).wrapping_mul(psf.bytewidth);

    0
}

/// For a pass of the `wav_subchunk_parse` loop made at end of file: the
/// bytes it counts and the distance it seeks forward, if the pass changes
/// nothing else, so that all later passes are the same.
fn idle_pass_at_eof(psf: &SfPrivate) -> Option<(u32, u32)> {
    let marker = psf.last_marker();
    match marker {
        ADTL_MARKER | INFO_MARKER => Some((4, 0)),

        // A text item ends the parse (its size is the marker itself, far
        // too big), and a label counts its size, so a few passes suffice.
        IART_MARKER | ICMT_MARKER | ICOP_MARKER | ICRD_MARKER | IENG_MARKER | INAM_MARKER
        | IPRD_MARKER | ISBJ_MARKER | ISFT_MARKER | ISRC_MARKER | LABL_MARKER | NOTE_MARKER => None,

        _ => {
            let dword = marker.wrapping_add(marker & 1);
            let offset = dword as i32;
            if offset >= 0 {
                Some((8, dword))
            } else if psf.file.fseek_cur_fails(offset) {
                // A seek to before the start of the file fails and leaves
                // the position alone.
                Some((8, 0))
            } else {
                // The seek goes back into the file.
                None
            }
        }
    }
}

/// `wav_subchunk_parse` in `wav.c`.
fn wav_subchunk_parse(psf: &mut SfPrivate) -> i32 {
    let length = psf.read_le32();
    let mut bytesread = 4u32;

    // Sub-chunk sizes that seek backwards, or a byte count that wraps, can
    // keep upstream in this loop forever. Passes that still find file data
    // are limited like the chunk loop; passes at end of file, which only
    // count up towards `length`, get the most a 32-bit length can need.
    let mut passes_in_file = 0u64;
    let mut passes_at_end = 0u64;

    while bytesread < length {
        // At end of file nothing is read any more: every pass sees the last
        // marker again, and its own bytes again as that chunk's size. For
        // the two kinds of pass that then only count eight or four bytes
        // (and seek further past the end), the remaining passes are taken
        // in one step; a list size in the gigabytes would otherwise cost
        // hundreds of millions of them.
        if psf.file.at_eof()
            && let Some((counted, seek)) = idle_pass_at_eof(psf)
        {
            let passes = (length - bytesread).div_ceil(counted);
            let end = u64::from(bytesread) + u64::from(passes) * u64::from(counted);
            if end > u64::from(u32::MAX) {
                // The count steps over `length` when it wraps and comes
                // back to the same values: upstream never leaves the loop.
                return SFE_WAV_UNKNOWN_CHUNK;
            }
            psf.file.seek_forward(u64::from(passes) * u64::from(seek));
            break;
        }

        let (passes, limit) = if psf.file.at_eof() {
            (&mut passes_at_end, 1u64 << 31)
        } else {
            (&mut passes_in_file, psf.chunk_loop_limit())
        };
        *passes += 1;
        if *passes >= limit {
            return SFE_WAV_UNKNOWN_CHUNK;
        }

        let chunk = psf.read_marker();
        bytesread = bytesread.wrapping_add(4);

        match chunk {
            // These markers don't contain anything.
            ADTL_MARKER | INFO_MARKER => {}

            IART_MARKER | ICMT_MARKER | ICOP_MARKER | ICRD_MARKER | IENG_MARKER | INAM_MARKER
            | IPRD_MARKER | ISBJ_MARKER | ISFT_MARKER | ISRC_MARKER => {
                let mut dword = psf.read_le32();
                bytesread = bytesread.wrapping_add(4);
                dword = dword.wrapping_add(dword & 1);
                if dword > SF_BUFFER_LEN as u32 {
                    return SFE_INTERNAL;
                }
                psf.file.skip_read(u64::from(dword));
                bytesread = bytesread.wrapping_add(dword);
                psf.terminate_text_buffer(dword);
            }

            LABL_MARKER | NOTE_MARKER => {
                let mut dword = psf.read_le32();
                bytesread = bytesread.wrapping_add(4);
                dword = dword.wrapping_add(dword & 1);
                psf.seek_cur(dword as i32);
                bytesread = bytesread.wrapping_add(dword);
            }

            _ => {
                // The skipped bytes are not counted here, so the loop reads
                // past the end of the list chunk.
                let mut dword = psf.read_le32();
                bytesread = bytesread.wrapping_add(4);
                dword = dword.wrapping_add(dword & 1);
                psf.seek_cur(dword as i32);
            }
        }
    }

    0
}
