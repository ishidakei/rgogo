//! The scenarios of `tests/data/io-scenarios.txt`: their input files, and a
//! runner that makes the calls of a scenario on `rgogo_io::Mpge` and records
//! what they return in the form in which `tests/data/io-reference.txt`
//! records it for upstream's C code.
#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rgogo_io::api::*;
use rgogo_io::{Input, Mpge, Output, UserInput, UserOutputFunc};

use crate::common::{fnv1a64, make_pcm16, make_wav};

// ---- input files ----

fn le16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn be16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_be_bytes()).collect()
}

/// A RIFF or IFF chunk: the size in the byte order of `size`, and a pad
/// byte after a body of odd length.
fn chunk(id: &[u8; 4], size: fn(u32) -> [u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&size(body.len() as u32));
    out.extend_from_slice(body);
    if !body.len().is_multiple_of(2) {
        out.push(0);
    }
    out
}

fn ck(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    chunk(id, u32::to_le_bytes, body)
}

fn ck_be(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    chunk(id, u32::to_be_bytes, body)
}

/// A RIFF/WAVE file of the given chunks.
fn riff_wave(chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut body = b"WAVE".to_vec();
    for chunk in chunks {
        body.extend_from_slice(chunk);
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// The 16 bytes of a `fmt ` chunk.
fn fmt(format: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let block = channels * bits.div_ceil(8);
    let mut out = Vec::new();
    out.extend_from_slice(&format.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * block as u32).to_le_bytes());
    out.extend_from_slice(&block.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out
}

/// A sample rate as the 80-bit extended float of AIFF's COMM chunk.
fn extended(rate: u32) -> [u8; 10] {
    let log2 = 31 - rate.leading_zeros();
    let mut out = [0u8; 10];
    out[..2].copy_from_slice(&(16383 + log2 as u16).to_be_bytes());
    out[2..].copy_from_slice(&((rate as u64) << (63 - log2)).to_be_bytes());
    out
}

fn aiff(channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let frames = data.len() as u32 / (channels as u32 * bits as u32 / 8);
    let mut comm = Vec::new();
    comm.extend_from_slice(&channels.to_be_bytes());
    comm.extend_from_slice(&frames.to_be_bytes());
    comm.extend_from_slice(&bits.to_be_bytes());
    comm.extend_from_slice(&extended(rate));
    let mut ssnd = vec![0u8; 8];
    ssnd.extend_from_slice(data);
    let mut body = b"AIFF".to_vec();
    body.extend_from_slice(&ck_be(b"COMM", &comm));
    body.extend_from_slice(&ck_be(b"SSND", &ssnd));
    let mut out = b"FORM".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

fn au(encoding: u32, rate: u32, channels: u32, data: &[u8]) -> Vec<u8> {
    let mut out = b".snd".to_vec();
    for field in [24, data.len() as u32, encoding, rate, channels] {
        out.extend_from_slice(&field.to_be_bytes());
    }
    out.extend_from_slice(data);
    out
}

fn svx(rate: u16, data: &[u8]) -> Vec<u8> {
    let mut vhdr = Vec::new();
    vhdr.extend_from_slice(&(data.len() as u32).to_be_bytes());
    vhdr.extend_from_slice(&0u32.to_be_bytes());
    vhdr.extend_from_slice(&0u32.to_be_bytes());
    vhdr.extend_from_slice(&rate.to_be_bytes());
    vhdr.extend_from_slice(&[1, 0]);
    vhdr.extend_from_slice(&0x10000u32.to_be_bytes());
    let mut body = b"8SVX".to_vec();
    body.extend_from_slice(&ck_be(b"VHDR", &vhdr));
    body.extend_from_slice(&ck_be(b"BODY", data));
    let mut out = b"FORM".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

/// The input files of the scenarios, by name.
pub fn inputs() -> Vec<(&'static str, Vec<u8>)> {
    let pcm = make_pcm16("mix", 44100, 2, 300);
    let raw = le16(&pcm);
    let wav = make_wav("mix", 44100, 2, 16, 300);
    let wav8m = make_wav("mix", 22050, 1, 8, 300);
    let raw8m = wav8m[44..].to_vec();
    let raw8s = make_wav("mix", 22050, 2, 8, 300)[44..].to_vec();
    let fmt16 = ck(b"fmt ", &fmt(1, 2, 44100, 16));
    let list = ck(b"LIST", b"INFOISFT\x0a\x00\x00\x00rgogo test");
    let data = ck(b"data", &raw);
    // Any bytes are mu-law samples.
    let ulaw: Vec<u8> = make_pcm16("mix", 8000, 1, 300)
        .iter()
        .map(|s| (s >> 7) as u8)
        .collect();
    let pcm24: Vec<u8> = pcm[..8820]
        .iter()
        .flat_map(|s| {
            let [lo, hi] = s.to_le_bytes();
            [lo ^ 0x5A, lo, hi]
        })
        .collect();
    let pcm24_be: Vec<u8> = pcm24
        .chunks_exact(3)
        .flat_map(|s| [s[2], s[1], s[0]])
        .collect();
    let garbage: Vec<u8> = {
        let mut x = 0x2545F491u32;
        (0..3000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 8) as u8
            })
            .collect()
    };
    let with_sizes = |riff: u32, data: u32| {
        let mut out = wav.clone();
        out[4..8].copy_from_slice(&riff.to_le_bytes());
        out[40..44].copy_from_slice(&data.to_le_bytes());
        out
    };
    let mut fmt18 = fmt(1, 2, 44100, 16);
    fmt18.extend_from_slice(&[0, 0]);
    let mut extensible = fmt(0xFFFE, 2, 44100, 16);
    extensible.extend_from_slice(&22u16.to_le_bytes());
    extensible.extend_from_slice(&16u16.to_le_bytes());
    extensible.extend_from_slice(&3u32.to_le_bytes());
    extensible.extend_from_slice(&[
        1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71,
    ]);
    let mut fmt_ulaw = fmt(7, 1, 8000, 8);
    fmt_ulaw.extend_from_slice(&[0, 0]);
    let aiff16 = aiff(2, 44100, 16, &be16(&pcm));

    vec![
        ("mix.wav", wav.clone()),
        ("mix.raw", raw.clone()),
        ("odd.raw", raw[..4003].to_vec()),
        ("mix8m.raw", raw8m.clone()),
        ("empty.raw", Vec::new()),
        ("empty.wav", Vec::new()),
        ("hdr-only.wav", make_wav("mix", 44100, 2, 16, 0)),
        ("cut-20.wav", wav[..20].to_vec()),
        ("cut-36.wav", wav[..36].to_vec()),
        ("cut-40.wav", wav[..40].to_vec()),
        ("cut-data.wav", wav[..44 + 10001].to_vec()),
        (
            "odd-data.wav",
            riff_wave(&[fmt16.clone(), ck(b"data", &raw[..4003])]),
        ),
        ("stream.wav", with_sizes(0xFFFF_FFFF, 0xFFFF_FFFF)),
        ("zero-size.wav", with_sizes(0, 0)),
        (
            "list-mid.wav",
            riff_wave(&[fmt16.clone(), list.clone(), data.clone()]),
        ),
        (
            "list-first.wav",
            riff_wave(&[list.clone(), fmt16.clone(), data.clone()]),
        ),
        ("fmt18.wav", riff_wave(&[ck(b"fmt ", &fmt18), data.clone()])),
        (
            // The reader of gogo_io.c looks for the bytes "data" anywhere
            // after the format; here they are in a comment.
            "fake-data.wav",
            riff_wave(&[
                fmt16.clone(),
                ck(b"LIST", b"INFOICMT\x08\x00\x00\x00data\xd0\x07\x00\x00"),
                data.clone(),
            ]),
        ),
        (
            "extensible.wav",
            riff_wave(&[ck(b"fmt ", &extensible), data.clone()]),
        ),
        (
            "ulaw.wav",
            riff_wave(&[
                ck(b"fmt ", &fmt_ulaw),
                ck(b"fact", &(ulaw.len() as u32).to_le_bytes()),
                ck(b"data", &ulaw),
            ]),
        ),
        (
            "bits24.wav",
            riff_wave(&[ck(b"fmt ", &fmt(1, 2, 44100, 24)), ck(b"data", &pcm24)]),
        ),
        (
            "bits24-22000.wav",
            riff_wave(&[ck(b"fmt ", &fmt(1, 2, 22000, 24)), ck(b"data", &pcm24)]),
        ),
        (
            "ch3.wav",
            riff_wave(&[
                ck(b"fmt ", &fmt(1, 3, 44100, 16)),
                ck(b"data", &raw[..6000]),
            ]),
        ),
        (
            "rate30.wav",
            riff_wave(&[ck(b"fmt ", &fmt(1, 1, 30, 16)), ck(b"data", &raw[..120])]),
        ),
        (
            "rate0.wav",
            riff_wave(&[ck(b"fmt ", &fmt(1, 1, 0, 16)), ck(b"data", &raw[..120])]),
        ),
        ("garbage.wav", garbage),
        (
            "mix8-odd.wav",
            riff_wave(&[
                ck(b"fmt ", &fmt(1, 1, 22050, 8)),
                ck(b"data", &raw8m[..6001]),
            ]),
        ),
        (
            "mix8s-odd.wav",
            riff_wave(&[
                ck(b"fmt ", &fmt(1, 2, 22050, 8)),
                ck(b"data", &raw8s[..6001]),
            ]),
        ),
        ("rate96k.wav", make_wav("mix", 96000, 2, 16, 200)),
        ("rate4k-mono.wav", make_wav("mix", 4000, 1, 16, 400)),
        ("mix.aiff", aiff16.clone()),
        ("aiff24.aiff", aiff(2, 44100, 24, &pcm24_be)),
        ("cut.aiff", aiff16[..aiff16.len() / 2].to_vec()),
        ("mix.au", au(3, 44100, 2, &be16(&pcm))),
        ("ulaw.au", au(1, 8000, 1, &ulaw)),
        (
            "mono.iff",
            svx(22050, &raw8m.iter().map(|b| b ^ 0x80).collect::<Vec<u8>>()),
        ),
    ]
}

/// Writes the input files into `dir`.
pub fn write_inputs(dir: &Path) {
    std::fs::create_dir_all(dir).expect("input directory");
    for (name, data) in inputs() {
        std::fs::write(dir.join(name), data).expect("input file");
    }
}

// ---- scenarios ----

pub struct Scenario {
    pub name: String,
    /// The input file that is the process's standard input.
    pub stdin: Option<String>,
    /// Standard input is a pipe, not the file itself.
    pub pipe: bool,
    /// The process's standard output is compared.
    pub stdout: bool,
    /// The last byte of every output file is left out of the comparison.
    pub skiplast: bool,
    /// The scenario breaks conditions that upstream's code asserts (its
    /// reference build has NDEBUG): it runs only without debug assertions.
    pub noassert: bool,
    /// The scenario whose results rgogo is to give in place of upstream's
    /// results for this one.
    pub like: Option<String>,
    pub commands: Vec<String>,
}

pub fn data_file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join(name)
}

pub fn read_scenarios() -> Vec<Scenario> {
    let text = std::fs::read_to_string(data_file("io-scenarios.txt")).expect("io-scenarios.txt");
    let mut macros: Vec<(String, String)> = Vec::new();
    let mut scenarios = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let expand = |text: &str, macros: &[(String, String)]| {
            let mut sorted: Vec<&(String, String)> = macros.iter().collect();
            sorted.sort_by_key(|(name, _)| std::cmp::Reverse(name.len()));
            let mut text = text.to_string();
            for (name, value) in sorted {
                text = text.replace(name.as_str(), value);
            }
            text
        };
        if line.starts_with('$') {
            let (name, value) = line.split_once(" = ").expect("macro");
            let value = expand(value.trim(), &macros);
            macros.push((name.trim().to_string(), value));
            continue;
        }
        let (head, body) = line.split_once(':').expect("scenario");
        let mut words = head.split_whitespace();
        let mut scenario = Scenario {
            name: words.next().expect("name").to_string(),
            stdin: None,
            pipe: false,
            stdout: false,
            skiplast: false,
            noassert: false,
            like: None,
            commands: Vec::new(),
        };
        for word in words {
            if let Some(file) = word.strip_prefix("stdin=") {
                scenario.stdin = Some(file.to_string());
            } else if let Some(other) = word.strip_prefix("like=") {
                scenario.like = Some(other.to_string());
            } else {
                match word {
                    "pipe" => scenario.pipe = true,
                    "stdout" => scenario.stdout = true,
                    "skiplast" => scenario.skiplast = true,
                    "noassert" => scenario.noassert = true,
                    _ => panic!("bad scenario line: {line}"),
                }
            }
        }
        scenario.commands = expand(body, &macros)
            .split('|')
            .map(|c| c.trim().to_string())
            .collect();
        scenarios.push(scenario);
    }
    scenarios
}

/// `io-reference.txt`: the lines of each section.
pub fn read_reference() -> HashMap<String, Vec<String>> {
    let text = std::fs::read_to_string(data_file("io-reference.txt")).expect("io-reference.txt");
    let mut sections: HashMap<String, Vec<String>> = HashMap::new();
    let mut current = String::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            current = name.to_string();
            sections.insert(current.clone(), Vec::new());
        } else {
            sections
                .get_mut(&current)
                .expect("section")
                .push(line.to_string());
        }
    }
    sections
}

/// The `input` lines of the reference for the input files made here.
pub fn input_lines() -> Vec<String> {
    let mut lines: Vec<String> = inputs()
        .iter()
        .map(|(name, data)| format!("input {name} {} {:016x}", data.len(), fnv1a64(data)))
        .collect();
    lines.sort();
    lines
}

/// The lines of the reference that rgogo is to match for a scenario; `None`
/// when it is not compared.
pub fn expected(
    scenario: &Scenario,
    reference: &HashMap<String, Vec<String>>,
) -> Option<Vec<String>> {
    if scenario.noassert && cfg!(debug_assertions) {
        return None;
    }
    let section = |name: &str| {
        reference
            .get(name)
            .unwrap_or_else(|| panic!("{name} has no reference"))
            .clone()
    };
    let Some(other) = &scenario.like else {
        return Some(section(&scenario.name));
    };
    // The results of the other scenario's calls, for this one's commands.
    let mut lines = section(other);
    for (line, command) in lines.iter_mut().zip(&scenario.commands) {
        let (_, result) = line.split_once(" => ").expect("result");
        *line = format!("{command} => {result}");
    }
    assert!(
        lines
            .get(scenario.commands.len())
            .is_none_or(|l| !l.contains(" => ")),
        "{} and {other} differ in their number of commands",
        scenario.name
    );
    Some(lines)
}

/// Compares the lines rgogo gave for a scenario with the expected ones;
/// with `same_bytes` unset, without the hashes and lengths of the files.
/// Returns a description of the first difference.
pub fn difference(
    scenario: &Scenario,
    lines: &[String],
    expected: &[String],
    same_bytes: bool,
) -> Option<String> {
    let strip = |lines: &[String]| -> Vec<String> {
        if same_bytes {
            lines.to_vec()
        } else {
            lines.iter().map(|l| without_hash(l)).collect()
        }
    };
    let (lines, expected) = (strip(lines), strip(expected));
    if lines == expected {
        return None;
    }
    let at = lines
        .iter()
        .zip(&expected)
        .position(|(a, b)| a != b)
        .unwrap_or(lines.len().min(expected.len()));
    Some(format!(
        "{}:\n  rgogo:    {}\n  upstream: {}",
        scenario.name,
        lines.get(at).map_or("(nothing)", |l| l.as_str()),
        expected.get(at).map_or("(nothing)", |l| l.as_str()),
    ))
}

/// The `file` lines of the reference for the files in `dir`; with
/// `skiplast` the hashes leave out the last byte of each file.
pub fn file_lines(dir: &Path, skiplast: bool) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("output directory")
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_type().unwrap().is_file())
        .map(|entry| entry.file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
        .iter()
        .map(|name| {
            let data = std::fs::read(dir.join(name)).unwrap();
            let hashed = if skiplast {
                &data[..data.len().saturating_sub(1)]
            } else {
                &data[..]
            };
            format!("file {name} {} {:016x}", data.len(), fnv1a64(hashed))
        })
        .collect()
}

/// A line of the reference without its hash, for the platforms whose
/// floating point differs from the reference's: `file NAME LENGTH HASH` and
/// `stdout LENGTH HASH` keep the name only.
pub fn without_hash(line: &str) -> String {
    let words: Vec<&str> = line.split(' ').collect();
    match words[0] {
        "file" if words.len() == 4 => format!("file {}", words[1]),
        "stdout" if words.len() == 3 => "stdout".to_string(),
        _ => line.to_string(),
    }
}

// ---- running a scenario ----

/// A number or the name of an `MC_` or `MG_` constant.
fn number(word: &str) -> u32 {
    macro_rules! names {
        ($($name:ident)*) => {
            match word {
                $(stringify!($name) => return $name,)*
                _ => {}
            }
        };
    }
    names!(
        MC_ENCODEMODE MC_MODE_MONO MC_MODE_STEREO MC_MODE_JOINT MC_MODE_MSSTEREO
        MC_MODE_DUALCHANNEL MC_BITRATE MC_INPFREQ MC_OUTFREQ MC_VBR MC_CPU
        MC_OUTPUT_FORMAT MC_OUTPUT_NORMAL MC_OUTPUT_RIFF_WAVE MC_OUTPUT_RIFF_RMP
        MC_VBRBITRATE MC_ENCODE_QUALITY MC_ABR MC_WRITELAMETAG MC_WRITEVBRTAG
        MC_INPUTFILE MC_OUTPUTFILE MC_ADDTAG MC_RIFF_INFO MC_USEPSY MC_EMPHASIS
        MG_ENCODEMODE MG_BITRATE MG_INPFREQ MG_OUTFREQ MG_COUNT_FRAME
        MG_NUM_OF_SAMPLES MG_MPEG_VERSION MG_FRAME MG_STARTOFFSET MG_USEPSY
    );
    assert!(
        !word.starts_with("MC_") && !word.starts_with("MG_"),
        "{word}"
    );
    match word.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).expect("number"),
        None => word.parse().expect("number"),
    }
}

fn unhex(hex: &str) -> Vec<u8> {
    if hex == "-" {
        return Vec::new();
    }
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

struct Runner<'a> {
    in_dir: &'a Path,
    out_dir: &'a Path,
    mpge: Option<Mpge>,
    detected: bool,
    /// What `user.log` gets: the calls of the user functions.
    log: Arc<Mutex<Vec<u8>>>,
}

impl Runner<'_> {
    fn expand(&self, word: &str) -> String {
        if let Some(rest) = word.strip_prefix("@in/") {
            format!("{}/{rest}", self.in_dir.display())
        } else if let Some(rest) = word.strip_prefix("@out/") {
            format!("{}/{rest}", self.out_dir.display())
        } else if let Some(n) = word.strip_prefix("@pad") {
            "y".repeat(n.parse().expect("length"))
        } else {
            word.to_string()
        }
    }

    fn name(&self, name: &[u8]) -> String {
        let name = String::from_utf8_lossy(name).into_owned();
        let in_dir = format!("{}/", self.in_dir.display());
        let out_dir = format!("{}/", self.out_dir.display());
        if let Some(rest) = name.strip_prefix(&out_dir) {
            format!("@out/{rest}")
        } else if let Some(rest) = name.strip_prefix(&in_dir) {
            format!("@in/{rest}")
        } else {
            name
        }
    }

    fn user_input(&self, file: &str, bits: i32, freq: i32, channels: i32, size: &str) -> UserInput {
        let mut file = File::open(self.expand(file)).expect("input of the user function");
        let log = Arc::clone(&self.log);
        UserInput {
            func: Some(Box::new(move |buf: &mut [u8]| {
                let mut filled = 0;
                while filled < buf.len() {
                    match file.read(&mut buf[filled..]).expect("read") {
                        0 => break,
                        n => filled += n,
                    }
                }
                let mut log = log.lock().unwrap();
                if filled == 0 {
                    writeln!(log, "in {} EMPTY", buf.len()).unwrap();
                    return ME_EMPTYSTREAM;
                }
                buf[filled..].fill(0);
                writeln!(log, "in {} {filled}", buf.len()).unwrap();
                ME_NOERR
            })),
            size: if size == "-1" {
                MC_INPDEV_MEMORY_NOSIZE
            } else {
                size.parse().expect("size")
            },
            bits,
            freq,
            channels,
        }
    }

    fn user_output(
        &self,
        file: &str,
        returns_size: bool,
        fail_after: Option<u64>,
    ) -> UserOutputFunc {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(self.expand(file))
            .expect("output of the user function");
        let log = Arc::clone(&self.log);
        let mut calls = 0u64;
        Box::new(move |buf: Option<&[u8]>| {
            let mut log = log.lock().unwrap();
            let Some(buf) = buf else {
                let size = file.seek(SeekFrom::End(0)).expect("seek");
                file.seek(SeekFrom::Start(0)).expect("seek");
                writeln!(log, "out NULL {size}").unwrap();
                return if returns_size { size as Meret } else { 0 };
            };
            calls += 1;
            if fail_after.is_some_and(|limit| calls > limit) {
                writeln!(log, "out {} FAIL", buf.len()).unwrap();
                return ME_WRITEERROR;
            }
            file.write_all(buf).expect("write");
            writeln!(log, "out {}", buf.len()).unwrap();
            ME_NOERR
        })
    }

    fn file_input(&self, word: &str) -> (PathBuf, Vec<u8>) {
        let name = self.expand(word);
        (PathBuf::from(&name), name.into_bytes())
    }

    fn command(&mut self, command: &str) -> String {
        let w: Vec<&str> = command.split_whitespace().collect();
        if !self.detected && matches!(w[0], "track" | "frames" | "close") {
            return "-".to_string();
        }
        if w[0] == "init" {
            self.mpge = Some(crate::support::upstream_bytes());
            self.detected = false;
            return "0".to_string();
        }
        if w[0] == "copy" {
            let copied = std::fs::copy(self.expand(w[1]), self.expand(w[2]));
            return if copied.is_ok() { "0" } else { "1" }.to_string();
        }
        let ret = match w[0] {
            "cfg" => {
                let (mode, p1, p2) = (number(w[1]), number(w[2]), number(w[3]));
                self.mpge().set_configure(mode, p1, p2)
            }
            "infile" => {
                let (path, name) = self.file_input(w[1]);
                self.mpge().set_input(Input::File { path, name })
            }
            "inlibsnd" => {
                let (path, name) = self.file_input(w[1]);
                self.mpge().set_input(Input::LibSnd { path, name })
            }
            "instdin" => self.mpge().set_configure(MC_INPUTFILE, MC_INPDEV_STDIO, 0),
            "inuser" => {
                let user_in = self.user_input(
                    w[1],
                    w[2].parse().unwrap(),
                    w[3].parse().unwrap(),
                    w[4].parse().unwrap(),
                    w[5],
                );
                self.mpge().set_input(Input::UserFunc(user_in))
            }
            "inbench" => {
                let mut user_in = UserInput {
                    func: None,
                    size: if w[4] == "-1" {
                        MC_INPDEV_MEMORY_NOSIZE
                    } else {
                        w[4].parse().unwrap()
                    },
                    bits: w[1].parse().unwrap(),
                    freq: w[2].parse().unwrap(),
                    channels: w[3].parse().unwrap(),
                };
                rgogo_io::init_bench_input(&mut user_in);
                self.mpge().set_input(Input::UserFunc(user_in))
            }
            "outbench" => self.mpge().set_output(Output::UserFunc {
                func: Some(rgogo_io::init_bench_output()),
                with_vbr_tag: false,
            }),
            "inusernull" => self.mpge().set_input(Input::UserFunc(UserInput {
                func: None,
                size: MC_INPDEV_MEMORY_NOSIZE,
                bits: 16,
                freq: 44100,
                channels: 2,
            })),
            "outfile" => {
                let (path, name) = self.file_input(w[1]);
                self.mpge().set_output(Output::File { path, name })
            }
            "outstdout" => self
                .mpge()
                .set_configure(MC_OUTPUTFILE, MC_OUTDEV_STDOUT, 0),
            "outuser" | "outuservbr" | "outuservbr0" | "outuserfail" | "outuservbrfail" => {
                let with_vbr_tag = w[0].starts_with("outuservbr");
                let returns_size = matches!(w[0], "outuservbr" | "outuservbrfail");
                let fail_after = w[0].ends_with("fail").then(|| w[2].parse().unwrap());
                let func = self.user_output(w[1], returns_size, fail_after);
                self.mpge().set_output(Output::UserFunc {
                    func: Some(func),
                    with_vbr_tag,
                })
            }
            "outusernull" | "outusernullvbr" => self.mpge().set_output(Output::UserFunc {
                func: None,
                with_vbr_tag: w[0] == "outusernullvbr",
            }),
            "addtag" => self.mpge().add_tag(&unhex(w[1])),
            "riffinfo" => self.mpge().add_riff_info(&unhex(w[1])),
            "rawfmt" => {
                let (bits, channels, freq) = (
                    w[1].parse().unwrap(),
                    w[2].parse().unwrap(),
                    w[3].parse().unwrap(),
                );
                self.mpge().init_input_raw_format(bits, channels, freq)
            }
            "detect" => {
                let ret = self.mpge().detect_configure();
                self.detected = ret == ME_NOERR;
                ret
            }
            "track" => self.mpge().process_track(),
            "frames" => {
                let limit: Option<u64> = w.get(1).map(|n| n.parse().unwrap());
                let mut count = 0;
                let mut ret = ME_NOERR;
                while limit.is_none_or(|limit| count < limit) {
                    ret = self.mpge().process_frame();
                    if ret != ME_NOERR {
                        break;
                    }
                    count += 1;
                }
                return format!("{ret} after {count}");
            }
            "close" => self.mpge().close_coder(),
            "end" => self.mpge().end_coder(),
            "get" => {
                return match self.mpge().get_configure(number(w[1])) {
                    Some(value) => format!("{ME_NOERR} {value}"),
                    None => format!("{ME_PARAMERROR}"),
                };
            }
            "getin" => {
                let name = self.mpge().input_file_name().to_vec();
                return format!("{ME_NOERR} \"{}\"", self.name(&name));
            }
            "getout" => {
                let name = self.mpge().output_file_name().to_vec();
                return format!("{ME_NOERR} \"{}\"", self.name(&name));
            }
            other => panic!("unknown command {other}"),
        };
        ret.to_string()
    }

    fn mpge(&mut self) -> &mut Mpge {
        self.mpge.as_mut().expect("init comes first")
    }
}

/// Makes the calls of a scenario and returns its lines of the reference:
/// `COMMAND => RESULT` for each command, then a `file` line for each file in
/// `out_dir`.
pub fn run(scenario: &Scenario, in_dir: &Path, out_dir: &Path) -> Vec<String> {
    let commands = &scenario.commands;
    let mut runner = Runner {
        in_dir,
        out_dir,
        mpge: None,
        detected: false,
        log: Arc::new(Mutex::new(Vec::new())),
    };
    let mut lines = Vec::new();
    for command in commands {
        let result = runner.command(command);
        lines.push(format!("{command} => {result}"));
    }
    // The end of the process for upstream: open files are flushed.
    drop(runner.mpge.take());
    let log = runner.log.lock().unwrap();
    if !log.is_empty() {
        std::fs::write(out_dir.join("user.log"), &*log).expect("user.log");
    }
    lines.extend(file_lines(out_dir, scenario.skiplast));
    lines
}
