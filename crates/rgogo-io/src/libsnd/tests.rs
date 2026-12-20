//! Tests for the libsnd port.
//!
//! The expected values in `EXPECTED` were produced by upstream's C code
//! (libsnd built for x32, `sf_open_read` + `sf_read_short`) on the very
//! byte sequences that `cases` builds, not by this port.

use std::io::{Cursor, Read, Seek};
use std::path::PathBuf;

use super::*;

/// Frames per `read_short` call and the call limit used for `EXPECTED`.
const CASE_FRAMES: u32 = 64;
const CASE_MAX_CALLS: u32 = 5000;

/// What one file gives, in the same form as the output of the C version: a
/// header line ("err N" or "ok" with the seven `SfInfo` fields), then for
/// every `read_short` call the returned count (u32 LE) and the whole buffer
/// (i16 LE), which is preset to 0x5A5A so that untouched items show.
pub(super) fn dump(bytes: &[u8], frames: u32, max_calls: u32) -> Vec<u8> {
    dump_opened(
        SndFile::open_read_from(Cursor::new(bytes.to_vec())),
        frames,
        max_calls,
    )
}

/// `dump` for the file handed over as standard input, under the path `-`.
fn dump_stdin(bytes: &[u8], frames: u32, max_calls: u32) -> Vec<u8> {
    dump_opened(
        SndFile::open_read_stdin_from(Cursor::new(bytes.to_vec())),
        frames,
        max_calls,
    )
}

fn dump_opened(opened: Result<(SndFile, SfInfo), i32>, frames: u32, max_calls: u32) -> Vec<u8> {
    let (mut sf, info) = match opened {
        Ok(opened) => opened,
        Err(code) => return format!("err {code}\n").into_bytes(),
    };
    let mut out = format!(
        "ok {} {} {} {} {} {} {}\n",
        info.samplerate,
        info.samples,
        info.channels,
        info.pcmbitwidth,
        info.format,
        info.sections,
        info.seekable
    )
    .into_bytes();

    let items = u64::from(frames) * u64::from(info.channels);
    if items == 0 || items > (1 << 16) {
        out.extend_from_slice(b"skip\n");
        return out;
    }
    let mut buf = vec![0i16; items as usize];
    for _ in 0..max_calls {
        buf.fill(0x5A5A);
        let n = sf.read_short(&mut buf) as u32;
        out.extend_from_slice(&n.to_le_bytes());
        for sample in &buf {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        if n == 0 {
            break;
        }
    }
    out
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

/// Splits a dump into its header line and the body.
fn split_dump(dump: &[u8]) -> (&str, &[u8]) {
    let end = dump.iter().position(|&b| b == b'\n').unwrap();
    (std::str::from_utf8(&dump[..end]).unwrap(), &dump[end + 1..])
}

/// The first items of the first call, at most eight.
fn first_items(body: &[u8]) -> Vec<i16> {
    body.get(4..)
        .unwrap_or_default()
        .chunks_exact(2)
        .take(8)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

// ------------------------------------------------------------ test inputs

/// Deterministic filler for sample data.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next()).collect()
    }
}

fn data(seed: u32, len: usize) -> Vec<u8> {
    Lcg(seed).bytes(len)
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// A RIFF (little-endian sizes) or IFF (big-endian sizes) chunk, padded to
/// an even length.
fn chunk(tag: &[u8; 4], body: &[u8], big: bool) -> Vec<u8> {
    let size = body.len() as u32;
    let mut out = tag.to_vec();
    out.extend_from_slice(&if big {
        size.to_be_bytes()
    } else {
        size.to_le_bytes()
    });
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body = cat(&[b"WAVE", &chunks.concat()]);
    cat(&[b"RIFF", &(body.len() as u32).to_le_bytes(), &body])
}

fn wav_fmt(
    tag: u16,
    channels: u16,
    rate: u32,
    bits: u16,
    blockalign: u16,
    extra: &[u8],
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&tag.to_le_bytes());
    body.extend_from_slice(&channels.to_le_bytes());
    body.extend_from_slice(&rate.to_le_bytes());
    body.extend_from_slice(&rate.wrapping_mul(u32::from(blockalign)).to_le_bytes());
    body.extend_from_slice(&blockalign.to_le_bytes());
    body.extend_from_slice(&bits.to_le_bytes());
    body.extend_from_slice(extra);
    chunk(b"fmt ", &body, false)
}

fn wav_pcm(tag: u16, channels: u16, rate: u32, bits: u16, samples: &[u8]) -> Vec<u8> {
    let blockalign = channels * bits.div_ceil(8);
    riff(&[
        wav_fmt(tag, channels, rate, bits, blockalign, &[]),
        chunk(b"data", samples, false),
    ])
}

fn fact(frames: u32) -> Vec<u8> {
    chunk(b"fact", &frames.to_le_bytes(), false)
}

/// The `cbSize` and samples-per-block words that follow the common fields
/// of an IMA ADPCM or GSM 6.10 format chunk.
fn adpcm_extra(samples_per_block: u16) -> Vec<u8> {
    cat(&[&2u16.to_le_bytes(), &samples_per_block.to_le_bytes()])
}

/// The extra part of an MS ADPCM format chunk, with the seven standard
/// coefficient pairs.
fn ms_extra(samples_per_block: u16) -> Vec<u8> {
    const COEFFS: [(i16, i16); 7] = [
        (256, 0),
        (512, -256),
        (0, 0),
        (192, 64),
        (240, 0),
        (460, -208),
        (392, -232),
    ];
    let mut out = cat(&[
        &32u16.to_le_bytes(),
        &samples_per_block.to_le_bytes(),
        &7u16.to_le_bytes(),
    ]);
    for (c1, c2) in COEFFS {
        out.extend_from_slice(&c1.to_le_bytes());
        out.extend_from_slice(&c2.to_le_bytes());
    }
    out
}

/// MS ADPCM blocks whose predictor bytes are valid (0..=6).
fn ms_blocks(seed: u32, channels: usize, blockalign: usize, count: usize) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::new();
    for _ in 0..count {
        for _ in 0..channels {
            out.push(rng.next() % 7);
        }
        out.extend(rng.bytes(blockalign - channels));
    }
    out
}

fn form(kind: &[u8; 4], chunks: &[Vec<u8>]) -> Vec<u8> {
    let body = cat(&[kind, &chunks.concat()]);
    cat(&[b"FORM", &(body.len() as u32).to_be_bytes(), &body])
}

const RATE80_8000: [u8; 10] = [0x40, 0x0B, 0xFA, 0, 0, 0, 0, 0, 0, 0];
const RATE80_22050: [u8; 10] = [0x40, 0x0D, 0xAC, 0x44, 0, 0, 0, 0, 0, 0];
const RATE80_44100: [u8; 10] = [0x40, 0x0E, 0xAC, 0x44, 0, 0, 0, 0, 0, 0];

/// An AIFF COMM chunk; `encoding` (with the compression name behind it)
/// makes it an AIFC one.
fn comm(channels: i16, frames: u32, bits: i16, rate: [u8; 10], encoding: Option<&[u8]>) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&channels.to_be_bytes());
    body.extend_from_slice(&frames.to_be_bytes());
    body.extend_from_slice(&bits.to_be_bytes());
    body.extend_from_slice(&rate);
    if let Some(encoding) = encoding {
        body.extend_from_slice(encoding);
    }
    chunk(b"COMM", &body, true)
}

fn ssnd(samples: &[u8]) -> Vec<u8> {
    chunk(b"SSND", &cat(&[&[0u8; 8], samples]), true)
}

fn au(
    big: bool,
    offset: i32,
    datasize: i32,
    encoding: i32,
    rate: i32,
    channels: i32,
    samples: &[u8],
) -> Vec<u8> {
    let mut out = if big {
        b".snd".to_vec()
    } else {
        b"dns.".to_vec()
    };
    for field in [offset, datasize, encoding, rate, channels] {
        out.extend_from_slice(&if big {
            field.to_be_bytes()
        } else {
            field.to_le_bytes()
        });
    }
    out.extend_from_slice(samples);
    out
}

fn paf(
    big_header: bool,
    endianness: u32,
    rate: u32,
    format: u32,
    channels: u32,
    samples: &[u8],
) -> Vec<u8> {
    let mut out = if big_header {
        b" paf".to_vec()
    } else {
        b"fap ".to_vec()
    };
    for field in [0, endianness, rate, format, channels, 3] {
        out.extend_from_slice(&if big_header {
            field.to_be_bytes()
        } else {
            field.to_le_bytes()
        });
    }
    out.resize(2048, 0);
    out.extend_from_slice(samples);
    out
}

fn svx(kind: &[u8; 4], rate: u16, compression: u8, extra: &[Vec<u8>], body: &[u8]) -> Vec<u8> {
    let mut vhdr = Vec::new();
    vhdr.extend_from_slice(&(body.len() as u32).to_be_bytes());
    vhdr.extend_from_slice(&[0; 8]);
    vhdr.extend_from_slice(&rate.to_be_bytes());
    vhdr.extend_from_slice(&[1, compression]);
    vhdr.extend_from_slice(&0x10000u32.to_be_bytes());
    let mut chunks = vec![chunk(b"VHDR", &vhdr, true)];
    chunks.extend_from_slice(extra);
    chunks.push(chunk(b"BODY", body, true));
    form(kind, &chunks)
}

fn nist(lines: &[&str], samples: &[u8]) -> Vec<u8> {
    let mut out = b"NIST_1A\n   1024\n".to_vec();
    for line in lines {
        out.extend_from_slice(line.as_bytes());
        out.push(b'\n');
    }
    out.resize(1024, b' ');
    out.extend_from_slice(samples);
    out
}

fn ircam(
    magic: [u8; 4],
    big: bool,
    rate: f32,
    channels: u32,
    encoding: u32,
    samples: &[u8],
) -> Vec<u8> {
    let mut out = magic.to_vec();
    if big {
        out.extend_from_slice(&rate.to_be_bytes());
        out.extend_from_slice(&channels.to_be_bytes());
        out.extend_from_slice(&encoding.to_be_bytes());
    } else {
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&encoding.to_le_bytes());
    }
    out.resize(1024, 0);
    out.extend_from_slice(samples);
    out
}

/// Float samples that cover the in-range values and the conversions that
/// overflow a short or an int.
fn floats(big: bool) -> Vec<u8> {
    let mut values = vec![
        0.0f32,
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.02,
        -1.02,
        1.0239,
        1.024,
        -1.024,
        1.03,
        -1.03,
        2.0,
        -2.048,
        65.0,
        -70000.0,
        67108.0,
        67109.0,
        1e9,
        -1e9,
        1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-30,
        0.99999,
    ];
    let mut rng = Lcg(77);
    for _ in 0..120 {
        let v = f32::from(rng.next()) / 100.0 - 1.28;
        values.push(v + f32::from(rng.next()) / 30000.0);
    }
    let mut out = Vec::new();
    for v in values {
        out.extend_from_slice(&if big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        });
    }
    out
}

const IRCAM_LE: [u8; 4] = [0x64, 0xA3, 0x03, 0x00];
const IRCAM_BE: [u8; 4] = [0x64, 0xA3, 0x04, 0x00];
const IRCAM_BE_REVERSED: [u8; 4] = [0x00, 0x02, 0xA3, 0x64];

const AIFC_NAME: &[u8] = b"\x0enot compressed\0";

fn aifc_encoding(code: &[u8; 4]) -> Vec<u8> {
    cat(&[code, AIFC_NAME])
}

/// Every test input, by name.
pub(super) fn cases() -> Vec<(&'static str, Vec<u8>)> {
    let nist_std = [
        "channel_count -i 2",
        "sample_count -i 150",
        "sample_rate -i 16000",
        "sample_n_bytes -i 2",
        "sample_sig_bits -i 16",
    ];
    let text = |len: usize| -> Vec<u8> { (0..len).map(|i| b'A' + (i % 26) as u8).collect() };
    let fmt16 = || wav_fmt(1, 2, 44100, 16, 4, &[]);
    let info_list = |len: usize| {
        chunk(
            b"LIST",
            &cat(&[b"INFO", &chunk(b"ICMT", &text(len), false)]),
            false,
        )
    };
    let peak_le = chunk(
        b"PEAK",
        &cat(&[
            &1u32.to_le_bytes(),
            &12345u32.to_le_bytes(),
            &0.5f32.to_le_bytes(),
            &7u32.to_le_bytes(),
            &0.25f32.to_le_bytes(),
            &9u32.to_le_bytes(),
        ]),
        false,
    );
    let peak_be = chunk(
        b"PEAK",
        &cat(&[
            &1u32.to_be_bytes(),
            &12345u32.to_be_bytes(),
            &0.5f32.to_be_bytes(),
            &7u32.to_be_bytes(),
            &0.25f32.to_be_bytes(),
            &9u32.to_be_bytes(),
        ]),
        true,
    );
    let c16 = || comm(2, 100, 16, RATE80_44100, None);

    vec![
        // WAV, PCM and the logarithmic codecs.
        ("wav_pcm16_stereo", wav_pcm(1, 2, 44100, 16, &data(1, 403))),
        ("wav_pcm8_mono", wav_pcm(1, 1, 8000, 8, &data(2, 301))),
        ("wav_pcm24_stereo", wav_pcm(1, 2, 48000, 24, &data(3, 602))),
        ("wav_pcm32_mono", wav_pcm(1, 1, 22050, 32, &data(4, 402))),
        ("wav_pcm12_mono", wav_pcm(1, 1, 8000, 12, &data(5, 300))),
        ("wav_ulaw_stereo", wav_pcm(7, 2, 8000, 8, &data(6, 301))),
        ("wav_alaw_mono", wav_pcm(6, 1, 8000, 8, &data(7, 301))),
        (
            "wav_extensible_24",
            riff(&[
                wav_fmt(
                    0xFFFE,
                    2,
                    48000,
                    24,
                    6,
                    &cat(&[
                        &22u16.to_le_bytes(),
                        &24u16.to_le_bytes(),
                        &3u32.to_le_bytes(),
                        &1u32.to_le_bytes(),
                        &[0, 0, 0x10, 0],
                        &[0; 8],
                    ]),
                ),
                chunk(b"data", &data(8, 600), false),
            ]),
        ),
        ("wav_float", wav_pcm(3, 2, 44100, 32, &data(9, 400))),
        (
            "wav_unknown_tag",
            wav_pcm(0x55, 2, 44100, 16, &data(10, 400)),
        ),
        // WAV, block codecs.
        (
            "wav_ima_mono",
            riff(&[
                wav_fmt(0x11, 1, 8000, 4, 64, &adpcm_extra(121)),
                fact(363),
                chunk(b"data", &data(11, 64 * 3 + 20), false),
            ]),
        ),
        (
            "wav_ima_stereo",
            riff(&[
                wav_fmt(0x11, 2, 22050, 4, 64, &adpcm_extra(57)),
                fact(171),
                chunk(b"data", &data(12, 64 * 3), false),
            ]),
        ),
        (
            "wav_ima_short_blocks",
            riff(&[
                wav_fmt(0x11, 2, 22050, 4, 7, &adpcm_extra(9)),
                chunk(b"data", &data(13, 203), false),
            ]),
        ),
        (
            "wav_ms_mono",
            riff(&[
                wav_fmt(2, 1, 8000, 4, 64, &ms_extra(116)),
                fact(348),
                chunk(
                    b"data",
                    &cat(&[&ms_blocks(14, 1, 64, 3), &[1, 2, 3, 4, 5, 6]]),
                    false,
                ),
            ]),
        ),
        (
            "wav_ms_stereo",
            riff(&[
                wav_fmt(2, 2, 22050, 4, 64, &ms_extra(52)),
                fact(156),
                chunk(b"data", &ms_blocks(15, 2, 64, 3), false),
            ]),
        ),
        (
            "wav_ms_short_blocks",
            riff(&[
                wav_fmt(2, 2, 8000, 4, 9, &ms_extra(4)),
                chunk(b"data", &cat(&[&ms_blocks(16, 2, 9, 20), &[1]]), false),
            ]),
        ),
        (
            "wav_gsm",
            riff(&[
                wav_fmt(0x31, 1, 8000, 0, 65, &adpcm_extra(320)),
                fact(1280),
                chunk(b"data", &data(17, 65 * 4 + 10), false),
            ]),
        ),
        (
            "wav_gsm_ones",
            riff(&[
                wav_fmt(0x31, 1, 8000, 0, 65, &adpcm_extra(320)),
                chunk(b"data", &[0xFF; 65 * 2], false),
            ]),
        ),
        // WAV, other chunks and odd headers.
        (
            "wav_chunks",
            riff(&[
                fmt16(),
                fact(100),
                peak_le.clone(),
                info_list(11),
                chunk(b"cue ", &[0; 9], false),
                chunk(b"data", &data(18, 400), false),
                chunk(
                    b"LIST",
                    &cat(&[b"adtl", &chunk(b"labl", b"\0\0\0\0lab", false)]),
                    false,
                ),
                info_list(3),
            ]),
        ),
        (
            "wav_info_600_tail",
            cat(&[
                &riff(&[
                    fmt16(),
                    chunk(b"data", &data(19, 400), false),
                    info_list(600),
                ]),
                &[1, 2],
            ]),
        ),
        (
            "wav_info_932",
            riff(&[
                fmt16(),
                chunk(b"data", &data(20, 400), false),
                info_list(932),
            ]),
        ),
        (
            "wav_info_934",
            riff(&[
                fmt16(),
                chunk(b"data", &data(21, 400), false),
                info_list(934),
            ]),
        ),
        (
            "wav_info_956_first",
            riff(&[
                fmt16(),
                info_list(956),
                chunk(b"data", &data(22, 400), false),
            ]),
        ),
        (
            "wav_data_too_long",
            riff(&[
                fmt16(),
                cat(&[b"data", &100_000u32.to_le_bytes(), &data(23, 200)]),
            ]),
        ),
        (
            "wav_data_twice",
            riff(&[
                fmt16(),
                chunk(b"data", &data(24, 200), false),
                chunk(b"data", &data(25, 300), false),
            ]),
        ),
        ("wav_no_data", riff(&[fmt16(), fact(5)])),
        ("wav_no_fmt", riff(&[chunk(b"data", &data(26, 200), false)])),
        (
            "wav_fmt_short",
            riff(&[
                chunk(b"fmt ", &[0; 12], false),
                chunk(b"data", &data(27, 200), false),
            ]),
        ),
        (
            "wav_peak_wrong_size",
            riff(&[
                fmt16(),
                chunk(b"PEAK", &[0; 16], false),
                chunk(b"data", &data(28, 200), false),
            ]),
        ),
        ("wav_zero_channels", wav_pcm(1, 0, 8000, 16, &data(29, 200))),
        // AIFF and AIFC.
        (
            "aiff_pcm16_stereo",
            form(b"AIFF", &[c16(), ssnd(&data(30, 400))]),
        ),
        (
            "aiff_pcm8_mono",
            form(
                b"AIFF",
                &[comm(1, 301, 8, RATE80_8000, None), ssnd(&data(31, 301))],
            ),
        ),
        (
            "aiff_pcm24_mono",
            form(
                b"AIFF",
                &[comm(1, 100, 24, RATE80_22050, None), ssnd(&data(32, 301))],
            ),
        ),
        (
            "aiff_pcm32_stereo",
            form(
                b"AIFF",
                &[comm(2, 50, 32, RATE80_44100, None), ssnd(&data(33, 400))],
            ),
        ),
        (
            "aifc_sowt_16",
            form(
                b"AIFC",
                &[
                    comm(2, 100, 16, RATE80_44100, Some(&aifc_encoding(b"sowt"))),
                    ssnd(&data(34, 400)),
                ],
            ),
        ),
        (
            "aifc_twos_24",
            form(
                b"AIFC",
                &[
                    comm(1, 100, 24, RATE80_44100, Some(&aifc_encoding(b"twos"))),
                    ssnd(&data(35, 300)),
                ],
            ),
        ),
        (
            "aifc_none_8",
            form(
                b"AIFC",
                &[
                    comm(2, 100, 8, RATE80_8000, Some(&aifc_encoding(b"NONE"))),
                    ssnd(&data(36, 200)),
                ],
            ),
        ),
        (
            "aifc_fl32",
            form(
                b"AIFC",
                &[
                    comm(1, 146, 32, RATE80_44100, Some(&aifc_encoding(b"fl32"))),
                    ssnd(&floats(true)),
                ],
            ),
        ),
        (
            "aifc_fl32_wrong_bits",
            form(
                b"AIFC",
                &[
                    comm(2, 73, 16, RATE80_44100, Some(&aifc_encoding(b"FL32"))),
                    ssnd(&floats(true)),
                ],
            ),
        ),
        (
            "aifc_ulaw",
            form(
                b"AIFC",
                &[
                    comm(1, 100, 16, RATE80_8000, Some(&aifc_encoding(b"ulaw"))),
                    ssnd(&data(37, 200)),
                ],
            ),
        ),
        (
            "aiff_chunks",
            form(
                b"AIFF",
                &[
                    chunk(b"NAME", b"a name", true),
                    chunk(b"AUTH", b"author!", true),
                    chunk(b"MARK", &[0; 14], true),
                    c16(),
                    chunk(b"ANNO", b"", true),
                    chunk(b"INST", &[0; 20], true),
                    ssnd(&data(38, 400)),
                    peak_be,
                    chunk(b"APPL", b"stoc12345", true),
                    chunk(b"wxyz", &[0; 4], true),
                ],
            ),
        ),
        (
            "aiff_text_934",
            form(
                b"AIFF",
                &[
                    c16(),
                    ssnd(&data(39, 400)),
                    chunk(b"ANNO", &text(934), true),
                ],
            ),
        ),
        (
            "aiff_text_546_mid",
            form(
                b"AIFF",
                &[
                    c16(),
                    chunk(b"ANNO", &text(546), true),
                    ssnd(&data(40, 400)),
                ],
            ),
        ),
        (
            "aiff_two_comm",
            form(
                b"AIFC",
                &[
                    comm(1, 100, 8, RATE80_8000, Some(&aifc_encoding(b"sowt"))),
                    comm(2, 90, 16, RATE80_22050, Some(b"so")),
                    ssnd(&data(41, 400)),
                ],
            ),
        ),
        (
            "aiff_ssnd_first",
            form(b"AIFF", &[ssnd(&data(42, 400)), c16()]),
        ),
        ("aiff_no_ssnd", form(b"AIFF", &[c16()])),
        ("aiff_no_comm", form(b"AIFF", &[ssnd(&data(43, 400))])),
        (
            "aiff_rate_too_big",
            form(
                b"AIFF",
                &[
                    comm(1, 100, 16, [0x41, 0x0E, 0xAC, 0x44, 0, 0, 0, 0, 0, 0], None),
                    ssnd(&data(44, 200)),
                ],
            ),
        ),
        (
            "aiff_rate_odd",
            form(
                b"AIFF",
                &[
                    comm(
                        1,
                        100,
                        16,
                        [0x40, 0x0D, 0xFA, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE],
                        None,
                    ),
                    ssnd(&data(45, 200)),
                ],
            ),
        ),
        // AU, both byte orders.
        ("au_ulaw_be", au(true, 24, 301, 1, 8000, 1, &data(46, 301))),
        (
            "au_alaw_le",
            au(false, 24, 300, 27, 8000, 2, &data(47, 300)),
        ),
        ("au_pcm8_be", au(true, 24, 300, 2, 8000, 2, &data(48, 300))),
        (
            "au_pcm16_be",
            au(true, 24, 402, 3, 44100, 2, &data(49, 402)),
        ),
        (
            "au_pcm16_le",
            au(false, 24, 402, 3, 44100, 1, &data(50, 402)),
        ),
        (
            "au_pcm24_be",
            au(true, 24, 600, 4, 44100, 2, &data(51, 600)),
        ),
        (
            "au_pcm24_le",
            au(false, 24, 600, 4, 44100, 1, &data(52, 600)),
        ),
        (
            "au_pcm32_be",
            au(true, 24, 400, 5, 44100, 2, &data(53, 400)),
        ),
        (
            "au_pcm32_le",
            au(false, 24, 400, 5, 44100, 1, &data(54, 400)),
        ),
        ("au_float_be", au(true, 24, 584, 6, 44100, 1, &floats(true))),
        (
            "au_float_le",
            au(false, 24, 584, 6, 44100, 2, &floats(false)),
        ),
        ("au_g721_be", au(true, 24, 137, 23, 8000, 1, &data(55, 137))),
        ("au_g721_le", au(false, 24, 60, 23, 8000, 1, &data(56, 60))),
        ("au_g723_be", au(true, 24, 107, 25, 8000, 1, &data(57, 107))),
        ("au_g723_le", au(false, 24, 45, 25, 8000, 1, &data(58, 45))),
        (
            "au_g721_stereo",
            au(true, 24, 120, 23, 8000, 2, &data(59, 120)),
        ),
        (
            "au_size_unknown",
            au(true, 24, -1, 3, 44100, 2, &data(60, 400)),
        ),
        (
            "au_size_small",
            au(true, 24, 100, 3, 44100, 2, &data(61, 400)),
        ),
        (
            "au_size_big",
            au(true, 24, 100_000, 3, 44100, 2, &data(62, 400)),
        ),
        (
            "au_g721_size_unknown",
            au(true, 24, -1, 23, 8000, 1, &data(63, 137)),
        ),
        (
            "au_offset_32",
            au(
                true,
                32,
                400,
                3,
                44100,
                2,
                &cat(&[b"comment\0", &data(64, 400)]),
            ),
        ),
        (
            "au_offset_negative",
            au(true, -4, 400, 3, 44100, 2, &data(65, 400)),
        ),
        ("au_double", au(true, 24, 400, 7, 44100, 1, &data(66, 400))),
        // Ensoniq PARIS.
        ("paf16_be", paf(true, 0, 44100, 0, 2, &data(67, 403))),
        ("paf16_le", paf(false, 1, 48000, 0, 1, &data(68, 301))),
        (
            "paf24_mono_be",
            paf(true, 0, 44100, 1, 1, &data(69, 32 * 6 + 13)),
        ),
        (
            "paf24_mono_le",
            paf(false, 1, 44100, 1, 1, &data(70, 32 * 6)),
        ),
        (
            "paf24_stereo_be",
            paf(false, 0, 48000, 1, 2, &data(71, 64 * 4 + 33)),
        ),
        (
            "paf24_stereo_le",
            paf(true, 1, 48000, 1, 2, &data(72, 64 * 4)),
        ),
        ("paf_bad_format", paf(true, 0, 44100, 2, 1, &data(73, 100))),
        // Amiga IFF.
        ("svx_8", svx(b"8SVX", 8000, 0, &[], &data(74, 301))),
        (
            "svx_16",
            svx(
                b"16SV",
                22050,
                0,
                &[
                    chunk(b"NAME", b"nm", true),
                    chunk(b"ANNO", b"xyz", true),
                    chunk(b"CHAN", &6u32.to_be_bytes(), true),
                ],
                &data(75, 301),
            ),
        ),
        ("svx_compressed", svx(b"8SVX", 8000, 1, &[], &data(76, 100))),
        // Sphere NIST.
        (
            "nist_le",
            nist(
                &[
                    nist_std[0],
                    nist_std[1],
                    nist_std[2],
                    nist_std[3],
                    nist_std[4],
                    "sample_byte_format -s2 01",
                    "end_head",
                ],
                &data(77, 600),
            ),
        ),
        (
            "nist_be",
            nist(
                &[
                    nist_std[0],
                    nist_std[1],
                    nist_std[2],
                    nist_std[3],
                    nist_std[4],
                    "sample_byte_format -s2 10",
                    "end_head",
                ],
                &data(78, 600),
            ),
        ),
        (
            "nist_3byte",
            nist(
                &[
                    "channel_count -i 1",
                    "sample_count -i 200",
                    "sample_rate -i 8000",
                    "sample_sig_bits -i 24",
                    "sample_byte_format -s3 012",
                    "end_head",
                ],
                &data(79, 600),
            ),
        ),
        (
            "nist_4byte_be",
            nist(
                &[
                    "channel_count -i 2",
                    "sample_count -i 75",
                    "sample_rate -i 8000",
                    "sample_sig_bits -i 32",
                    "sample_byte_format -s4 3210",
                    "end_head",
                ],
                &data(80, 600),
            ),
        ),
        (
            "nist_1byte",
            nist(
                &[
                    "channel_count -i 1",
                    "sample_count -i 200",
                    "sample_rate -i 8000",
                    "sample_n_bytes -i 1",
                    "sample_sig_bits -i 8",
                    "end_head",
                ],
                &data(81, 200),
            ),
        ),
        (
            "nist_odd_numbers",
            nist(
                &[
                    "channel_count -i  +2",
                    "sample_count -i -5",
                    "sample_rate -i 99999999999",
                    "sample_sig_bits -i 16x",
                    "sample_byte_format -s+2  01xyz",
                    "end_head",
                ],
                &data(82, 400),
            ),
        ),
        (
            "nist_bad_format",
            nist(
                &[
                    nist_std[0],
                    nist_std[1],
                    nist_std[2],
                    nist_std[4],
                    "sample_byte_format -s5 01",
                    "end_head",
                ],
                &data(83, 100),
            ),
        ),
        // Berkeley / IRCAM / CARL.
        (
            "ircam_pcm16_le",
            ircam(IRCAM_LE, false, 44100.0, 2, 2, &data(84, 402)),
        ),
        (
            "ircam_pcm16_be",
            ircam(IRCAM_BE, true, 22050.0, 1, 2, &data(85, 402)),
        ),
        (
            "ircam_pcm32_be",
            ircam(IRCAM_BE_REVERSED, true, 48000.0, 2, 0x40004, &data(86, 400)),
        ),
        (
            "ircam_float_le",
            ircam(IRCAM_LE, false, 44100.75, 1, 4, &floats(false)),
        ),
        (
            "ircam_float_be",
            ircam(IRCAM_BE, true, 44100.0, 2, 4, &floats(true)),
        ),
        (
            "ircam_alaw",
            ircam(IRCAM_LE, false, 8000.0, 2, 0x10001, &data(87, 301)),
        ),
        (
            "ircam_ulaw",
            ircam(IRCAM_BE, true, 8000.0, 1, 0x20001, &data(88, 301)),
        ),
        (
            "ircam_bad_encoding",
            ircam(IRCAM_LE, false, 8000.0, 1, 3, &data(89, 100)),
        ),
        // Formats that upstream recognises but cannot read.
        (
            "voc",
            cat(&[
                b"Creative Voice File\x1a",
                &[26, 0, 0x0A, 0x01, 0x29, 0x11],
                &[1, 102, 0, 0, 131, 0],
                &data(90, 100),
                &[0],
            ]),
        ),
        (
            "voc_bad_version",
            cat(&[b"Creative Voice File\x1a", &[26, 0, 0, 1, 0x29, 0x11, 0]]),
        ),
        ("samplitude", cat(&[b"SEKDSAMR", &[0; 100]])),
        ("unknown", data(91, 300)),
        ("form_other", cat(&[b"FORM\0\0\0\x08ILBM", &[0; 20]])),
        ("empty", Vec::new()),
        // Files that standard input reads differently.
        ("wav_bad_fmt_after_data", wav_bad_fmt_after_data(40)),
        ("wav_data_claims_more", wav_bad_fmt_after_data(4000)),
        (
            "svx8_chunk_after_body",
            cat(&[
                &svx(b"8SVX", 8000, 0, &[], &data(92, 200)),
                &chunk(b"NAME", b"abcd", true),
                &chunk(b"ANNO", &[b'x'; 24], true),
            ]),
        ),
    ]
}

/// A 16-bit mono WAV file with 40 bytes of sound data (from `data (3, 40)`)
/// in a data chunk that gives its size as `claimed`, and after it a second
/// `fmt ` chunk with a format upstream rejects.
fn wav_bad_fmt_after_data(claimed: u32) -> Vec<u8> {
    let mut bytes = riff(&[
        wav_fmt(1, 1, 8000, 16, 2, &[]),
        chunk(b"data", &data(3, 40), false),
        wav_fmt(0x55, 1, 8000, 16, 2, &[]),
    ]);
    let size_at = 12 + 8 + 16 + 4;
    bytes[size_at..size_at + 4].copy_from_slice(&claimed.to_le_bytes());
    bytes
}

/// One row of `EXPECTED`: the header line, then for an opened file the
/// length and FNV-1a hash of the dump body and the first items read.
type Expected = (&'static str, &'static str, usize, u64, &'static [i16]);

include!("tests_expected.rs");

#[test]
fn sndfile_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<SndFile>();
}

fn assert_dump_matches(name: &str, dump: &[u8], expected: &Expected) {
    let &(_, header, body_len, body_hash, first) = expected;
    let (got_header, got_body) = split_dump(dump);
    assert_eq!(got_header, header, "{name}: header");
    assert_eq!(first_items(got_body), first, "{name}: first items");
    assert_eq!(got_body.len(), body_len, "{name}: length of what was read");
    assert_eq!(fnv1a64(got_body), body_hash, "{name}: samples");
}

#[test]
fn cases_match_upstream() {
    let cases = cases();
    assert_eq!(cases.len(), EXPECTED.len(), "EXPECTED is out of date");
    for (name, bytes) in &cases {
        let expected = EXPECTED
            .iter()
            .find(|row| row.0 == *name)
            .unwrap_or_else(|| panic!("no expected values for {name}"));
        let dump = dump(bytes, CASE_FRAMES, CASE_MAX_CALLS);
        assert_dump_matches(name, &dump, expected);
    }
}

/// The same inputs as standard input. `EXPECTED_STDIN` has the cases that
/// upstream gets through this way; on the others it never returns, or dies.
#[test]
fn cases_match_upstream_on_stdin() {
    let cases = cases();
    for expected in EXPECTED_STDIN {
        let name = expected.0;
        let (_, bytes) = cases
            .iter()
            .find(|case| case.0 == name)
            .unwrap_or_else(|| panic!("EXPECTED_STDIN is out of date: {name}"));
        let dump = dump_stdin(bytes, CASE_FRAMES, CASE_MAX_CALLS);
        assert_dump_matches(name, &dump, expected);
    }
}

/// What standard input changes for a WAV file: the file counts as
/// 0x7FFF0000 bytes long, so a data chunk is believed whatever size it
/// claims, and nothing after the sound data is looked at.
#[test]
fn stdin_wav_stops_at_the_data() {
    let bytes = wav_bad_fmt_after_data(4000);
    let (_, info) = SndFile::open_read_stdin_from(Cursor::new(bytes)).unwrap();
    assert_eq!((info.samples, info.seekable), (2000, 0));

    let bytes = wav_bad_fmt_after_data(40);
    assert!(SndFile::open_read_from(Cursor::new(bytes.clone())).is_err());
    let (mut sf, info) = SndFile::open_read_stdin_from(Cursor::new(bytes)).unwrap();
    assert_eq!((info.samples, info.seekable), (20, 0));
    let mut buf = [0i16; 32];
    assert_eq!(sf.read_short(&mut buf), 20);
    let expected: Vec<i16> = data(3, 40)
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    assert_eq!(buf[..20], expected[..]);
    assert_eq!(buf[20..], [0; 12]);
}

/// The one seek a WAV file on standard input needs is the one back to the
/// start after the twelve bytes that tell the file type; from there on
/// nothing is read out of order.
#[test]
fn stdin_wav_seeks_only_to_rewind() {
    struct Pipe(Cursor<Vec<u8>>);
    impl Read for Pipe {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf)
        }
    }
    impl Seek for Pipe {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            if to == std::io::SeekFrom::Start(0) && self.0.position() == 12 {
                self.0.seek(to)
            } else {
                Err(std::io::ErrorKind::Unsupported.into())
            }
        }
    }

    let samples = data(4, 4000);
    let bytes = riff(&[
        wav_fmt(1, 2, 44100, 16, 4, &[]),
        chunk(b"LIST", b"INFOISFT\x04\0\0\0abc\0", false),
        chunk(b"data", &samples, false),
    ]);
    let (mut sf, info) = SndFile::open_read_stdin_from(Pipe(Cursor::new(bytes))).unwrap();
    assert_eq!((info.samples, info.channels), (1000, 2));
    let mut got = Vec::new();
    let mut buf = [0i16; 256];
    loop {
        let n = sf.read_short(&mut buf);
        if n == 0 {
            break;
        }
        got.extend_from_slice(&buf[..n]);
    }
    let expected: Vec<i16> = samples
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    assert_eq!(got, expected);
}

/// The size of the caller's buffer must not change what is read.
#[test]
fn call_size_does_not_matter() {
    for (name, bytes) in cases() {
        let Ok((mut whole, info)) = SndFile::open_read_from(Cursor::new(bytes.clone())) else {
            continue;
        };
        let channels = info.channels as usize;
        if channels > 16 {
            continue;
        }
        // A call that runs into a trailing partial frame returns its items
        // too, which a call ending on the last whole frame never sees; only
        // whole frames are compared.
        let mut reference = vec![0i16; channels * 4096];
        let total = whole.read_short(&mut reference);
        reference.truncate(total - total % channels);

        for frames in [1usize, 3, 50, 1000] {
            let (mut sf, _) = SndFile::open_read_from(Cursor::new(bytes.clone())).unwrap();
            let mut got = Vec::new();
            let mut buf = vec![0i16; frames * channels];
            loop {
                let n = sf.read_short(&mut buf);
                if n == 0 {
                    break;
                }
                got.extend_from_slice(&buf[..n]);
            }
            got.truncate(got.len() - got.len() % channels);
            assert!(got == reference, "{name}: {frames} frames per call");
        }
    }
}

#[test]
fn buffer_must_hold_whole_frames() {
    let bytes = wav_pcm(1, 2, 44100, 16, &data(1, 400));
    let (mut sf, _) = SndFile::open_read_from(Cursor::new(bytes)).unwrap();
    let mut buf = [0x5A5Ai16; 3];
    assert_eq!(sf.read_short(&mut buf), 0);
    assert_eq!(buf, [0x5A5A; 3]);
    let mut buf = [0i16; 4];
    assert_eq!(sf.read_short(&mut buf), 4);
}

/// A place for a scratch file: next to the test executable, which is inside
/// the build's target directory.
fn scratch_path(name: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    exe.with_file_name(format!("libsnd-test-{}-{name}", std::process::id()))
}

#[test]
fn open_read_reports_missing_file() {
    let missing = scratch_path("no-such-file.wav");
    assert_eq!(SndFile::open_read(&missing).err(), Some(SFE_OPEN_FAILED));
}

#[test]
fn open_read_reads_a_file() {
    let path = scratch_path("pcm16.wav");
    let bytes = wav_pcm(1, 1, 8000, 16, &[1, 0, 2, 0, 0xFF, 0xFF]);
    std::fs::write(&path, &bytes).unwrap();
    let opened = SndFile::open_read(&path);
    let _ = std::fs::remove_file(&path);
    let (mut sf, info) = opened.unwrap();
    assert_eq!(
        info,
        SfInfo {
            samplerate: 8000,
            samples: 3,
            channels: 1,
            pcmbitwidth: 16,
            format: SF_FORMAT_WAV | SF_FORMAT_PCM,
            sections: 1,
            seekable: 1,
        }
    );
    let mut buf = [0i16; 8];
    assert_eq!(sf.read_short(&mut buf), 3);
    assert_eq!(buf, [1, 2, -1, 0, 0, 0, 0, 0]);
}

/// Files on which upstream divides by zero, loops forever or corrupts its
/// heap; the port must answer with an error or defined samples instead.
#[test]
fn upstream_crashes_and_hangs_are_defined() {
    let open = |bytes: Vec<u8>| SndFile::open_read_from(Cursor::new(bytes)).map(|(_, info)| info);

    // Division by a zero block size.
    let ima_zero = riff(&[
        wav_fmt(0x11, 1, 8000, 4, 0, &adpcm_extra(505)),
        chunk(b"data", &data(1, 300), false),
    ]);
    assert_eq!(open(ima_zero).err(), Some(SFE_WAV_BAD_BLOCKALIGN));
    let ms_zero = riff(&[
        wav_fmt(2, 1, 8000, 4, 0, &ms_extra(500)),
        chunk(b"data", &data(2, 300), false),
    ]);
    assert_eq!(open(ms_zero).err(), Some(SFE_WAV_BAD_BLOCKALIGN));
    assert_eq!(
        open(paf(true, 0, 44100, 1, 0, &data(3, 300))).err(),
        Some(SFE_BAD_SF_INFO)
    );

    // A data chunk with a negative size sends the chunk loop backwards.
    let negative = riff(&[
        wav_fmt(1, 2, 44100, 16, 4, &[]),
        cat(&[b"data", &(-8i32).to_le_bytes(), &data(4, 200)]),
    ]);
    assert_eq!(open(negative).err(), Some(SFE_WAV_UNKNOWN_CHUNK));

    // A NIST header that ends before `end_head`.
    assert_eq!(
        open(b"NIST_1A\n   1024\n".to_vec()).err(),
        Some(SFE_NIST_BAD_HEADER)
    );

    // A VOC block that seeks backwards.
    let voc = cat(&[
        b"Creative Voice File\x1a",
        &[26, 0, 0x0A, 0x01, 0x29, 0x11],
        &[9, 3, 0, 0],
    ]);
    assert_eq!(open(voc).err(), Some(SFE_VOC_BAD_MARKER));

    // A frame wider than upstream's conversion buffer: its read loop never
    // ends; here nothing is read.
    let wide = wav_pcm(7, 5000, 8000, 8, &data(5, 15000));
    let (mut sf, info) = SndFile::open_read_from(Cursor::new(wide)).unwrap();
    assert_eq!(info.channels, 5000);
    let mut buf = vec![0i16; 5000];
    assert_eq!(sf.read_short(&mut buf), 0);

    // More samples per block than the block holds: upstream writes behind
    // its allocation.
    let ima_small = riff(&[
        wav_fmt(0x11, 1, 8000, 4, 256, &adpcm_extra(100)),
        chunk(b"data", &data(6, 256 * 3), false),
    ]);
    let (mut sf, info) = SndFile::open_read_from(Cursor::new(ima_small)).unwrap();
    assert_eq!(info.samples, 300);
    let mut buf = vec![0i16; 400];
    assert_eq!(sf.read_short(&mut buf), 300);

    // An MS ADPCM predictor index outside the coefficient table.
    let mut blocks = ms_blocks(7, 1, 64, 2);
    blocks[0] = 200;
    blocks[64] = 7;
    let ms_bad = riff(&[
        wav_fmt(2, 1, 8000, 4, 64, &ms_extra(116)),
        chunk(b"data", &blocks, false),
    ]);
    let (mut sf, _) = SndFile::open_read_from(Cursor::new(ms_bad)).unwrap();
    let mut buf = vec![0i16; 300];
    assert_eq!(sf.read_short(&mut buf), 232);
}

/// Upstream packs the WAV header structs on Windows only, and with that its
/// limit on MS ADPCM coefficient pairs is 12 there and 13 elsewhere.
#[test]
fn ms_adpcm_coefficient_limit_follows_platform() {
    // 40 pairs declared in a chunk with room for 12 and a half.
    let extra = cat(&[
        &32u16.to_le_bytes(),
        &116u16.to_le_bytes(),
        &40u16.to_le_bytes(),
        &[0; 50],
    ]);
    let bytes = riff(&[
        wav_fmt(2, 1, 8000, 4, 64, &extra),
        chunk(b"data", &ms_blocks(1, 1, 64, 2), false),
    ]);
    let result = SndFile::open_read_from(Cursor::new(bytes)).map(|(_, info)| info.samples);
    if cfg!(windows) {
        assert_eq!(result, Ok(232));
    } else {
        assert_eq!(result, Err(SFE_WAV_FMT_SHORT));
    }
}

/// Reads a damaged file to the end; any outcome but a panic or a hang is
/// fine.
fn survive(bytes: &[u8]) {
    survive_opened(SndFile::open_read_from(Cursor::new(bytes.to_vec())));
}

fn survive_opened(opened: Result<(SndFile, SfInfo), i32>) {
    let Ok((mut sf, info)) = opened else {
        return;
    };
    let channels = info.channels as usize;
    if channels > 4096 {
        let mut buf = vec![0i16; channels];
        sf.read_short(&mut buf);
        return;
    }
    let mut buf = vec![0i16; channels * 100];
    for _ in 0..40 {
        if sf.read_short(&mut buf) == 0 {
            break;
        }
    }
}

#[test]
fn truncated_files_do_not_panic() {
    for (_, bytes) in cases() {
        let step = if bytes.len() > 1200 { 7 } else { 1 };
        for len in (0..bytes.len()).step_by(step) {
            survive(&bytes[..len]);
        }
        // Around the fixed-size headers every length matters.
        for len in bytes.len().saturating_sub(40)..bytes.len() {
            survive(&bytes[..len]);
        }
    }
}

/// On standard input upstream's parsers do not notice the end of the file,
/// and many a truncated file keeps them going for ever.
#[test]
fn truncated_stdin_does_not_panic() {
    for (_, bytes) in cases() {
        let step = if bytes.len() > 1200 { 23 } else { 3 };
        for len in (0..=bytes.len()).step_by(step) {
            let stream = Cursor::new(bytes[..len].to_vec());
            survive_opened(SndFile::open_read_stdin_from(stream));
        }
    }
}

#[test]
fn corrupted_files_do_not_panic() {
    const INTERESTING: [u8; 10] = [0x00, 0x01, 0x02, 0x04, 0x7F, 0x80, 0xFE, 0xFF, 0x10, 0x40];
    let mut rng = Lcg(2026);
    for (_, bytes) in cases() {
        if bytes.is_empty() {
            continue;
        }
        // Every header byte in turn, then random damage anywhere.
        for at in 0..bytes.len().min(64) {
            for value in [0x00, 0x01, 0x7F, 0x80, 0xFF] {
                let mut damaged = bytes.clone();
                damaged[at] = value;
                survive(&damaged);
            }
        }
        for _ in 0..120 {
            let mut damaged = bytes.clone();
            for _ in 0..=(rng.next() % 4) {
                let span = if rng.next() < 128 {
                    damaged.len().min(64)
                } else {
                    damaged.len()
                };
                let at = (usize::from(rng.next()) << 8 | usize::from(rng.next())) % span;
                damaged[at] = if rng.next() < 128 {
                    INTERESTING[usize::from(rng.next()) % INTERESTING.len()]
                } else {
                    rng.next()
                };
            }
            survive(&damaged);
        }
    }
}
