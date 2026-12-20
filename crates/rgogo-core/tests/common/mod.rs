//! Test inputs shared by the test suites of the rgogo crates: the same
//! signals, WAV files and hashes as those the reference outputs of the C
//! version were made from. Everything is integer
//! arithmetic, so the bytes are the same on any platform.
#![allow(dead_code)]

use std::path::PathBuf;

/// xorshift32.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    /// Uniform in [-amp, amp).
    fn noise(&mut self, amp: i64) -> i64 {
        ((((self.next() >> 16) as i64) * 2 * amp) >> 16) - amp
    }
}

/// Integer sine (Bhaskara's approximation); `phase` is a 32-bit turn
/// fraction.
fn isin(phase: u32, amp: i64) -> i64 {
    let mut p = (phase >> 16) as i64;
    let half = 32768;
    let neg = p >= half;
    if neg {
        p -= half;
    }
    let q = p * (half - p);
    let v = (16 * q * amp) / (5 * half * half - 4 * q);
    if neg { -v } else { v }
}

fn phase_inc(millihertz: u64, rate: u64) -> u32 {
    ((millihertz << 32) / (rate * 1000)) as u32
}

fn clamp16(v: i64) -> i64 {
    v.clamp(-32768, 32767)
}

fn sig_mix(rate: u64, n: u64) -> Vec<[i64; 2]> {
    const TONES: [[(u64, i64); 4]; 2] = [
        [
            (220000, 5000),
            (1000500, 4000),
            (3520000, 3000),
            (9000000, 1500),
        ],
        [
            (330000, 5000),
            (1000500, 3000),
            (5000000, 3000),
            (12000000, 1000),
        ],
    ];
    let limit = rate * 450;
    let oscs: Vec<Vec<(u32, i64)>> = TONES
        .iter()
        .map(|ch| {
            ch.iter()
                .filter(|(f, _)| *f < limit)
                .map(|&(f, a)| (phase_inc(f, rate), a))
                .collect()
        })
        .collect();
    let mut phases: Vec<Vec<u32>> = oscs.iter().map(|o| vec![0; o.len()]).collect();
    let mut rng = Rng(0x12345678);
    let half = rate / 2;
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        let loud = (i / half).is_multiple_of(2);
        let mut frame = [0i64; 2];
        for c in 0..2 {
            let mut v = 0;
            for (k, &(inc, amp)) in oscs[c].iter().enumerate() {
                v += isin(phases[c][k], amp);
                phases[c][k] = phases[c][k].wrapping_add(inc);
            }
            if !loud {
                v >>= 2;
            }
            v += rng.noise(300);
            frame[c] = clamp16(v);
        }
        out.push(frame);
    }
    out
}

fn sig_sweep(rate: u64, n: u64) -> Vec<[i64; 2]> {
    let inc0 = phase_inc(20000, rate) as u64;
    let inc1 = phase_inc(rate * 500, rate) as u64;
    let mut phase: u32 = 0;
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        out.push([isin(phase, 20000), isin(phase, 10000)]);
        phase = (phase as u64 + inc0 + (inc1 - inc0) * i / n) as u32;
    }
    out
}

fn sig_burst(rate: u64, n: u64) -> Vec<[i64; 2]> {
    let period = rate / 4;
    let mut rng = Rng(0x9E3779B9);
    let mut env = [0i64; 2];
    let bed_inc = phase_inc(1000000, rate);
    let quiet_inc = phase_inc(440000, rate);
    let mut bed: u32 = 0;
    let mut quiet: u32 = 0;
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        if i % period == 0 {
            env[((i / period) % 2) as usize] = 28000;
        }
        let mut frame = [0i64; 2];
        for c in 0..2 {
            let mut v = isin(bed, 1000);
            if env[c] > 0 {
                v += rng.noise(env[c]);
                env[c] -= (env[c] >> 7) + 1;
            } else {
                v += isin(quiet, 200);
            }
            frame[c] = clamp16(v);
        }
        bed = bed.wrapping_add(bed_inc);
        quiet = quiet.wrapping_add(quiet_inc);
        out.push(frame);
    }
    out
}

fn sig_noise(_rate: u64, n: u64) -> Vec<[i64; 2]> {
    let mut rng = Rng(0xCAFEBABE);
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let left = rng.noise(8000);
        let right = ((left * 3) >> 2) + rng.noise(2000);
        out.push([left, clamp16(right)]);
    }
    out
}

fn sig_quiet(rate: u64, n: u64) -> Vec<[i64; 2]> {
    let mut rng = Rng(0x0BADF00D);
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        if (i / (rate / 2)).is_multiple_of(2) {
            out.push([0, 0]);
        } else {
            let left = rng.noise(3);
            let right = rng.noise(3);
            out.push([left, right]);
        }
    }
    out
}

/// The samples of a test signal, interleaved, as 16-bit PCM.
pub fn make_pcm16(signal: &str, rate: u32, channels: u32, millis: u32) -> Vec<i16> {
    let n = rate as u64 * millis as u64 / 1000;
    let frames = match signal {
        "mix" => sig_mix(rate as u64, n),
        "sweep" => sig_sweep(rate as u64, n),
        "burst" => sig_burst(rate as u64, n),
        "noise" => sig_noise(rate as u64, n),
        "quiet" => sig_quiet(rate as u64, n),
        _ => panic!("unknown signal {signal}"),
    };
    let mut out = Vec::with_capacity(frames.len() * channels as usize);
    for frame in frames {
        for &s in &frame[..channels as usize] {
            out.push(s as i16);
        }
    }
    out
}

/// A test signal as a WAV file (PCM, 8 or 16 bits).
pub fn make_wav(signal: &str, rate: u32, channels: u32, bits: u32, millis: u32) -> Vec<u8> {
    let pcm = make_pcm16(signal, rate, channels, millis);
    let mut data = Vec::with_capacity(pcm.len() * 2);
    for s in pcm {
        if bits == 8 {
            data.push(((s >> 8) + 128) as u8);
        } else {
            data.extend_from_slice(&s.to_le_bytes());
        }
    }
    let block = channels * bits / 8;
    let mut wav = Vec::with_capacity(44 + data.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&(channels as u16).to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * block).to_le_bytes());
    wav.extend_from_slice(&(block as u16).to_le_bytes());
    wav.extend_from_slice(&(bits as u16).to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    wav
}

/// FNV-1a, 64 bits.
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100000001B3);
    }
    h
}

/// One line of `tests/data/cases.txt`.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: String,
    pub signal: String,
    pub rate: u32,
    pub channels: u32,
    pub bits: u32,
    pub millis: u32,
    /// Command-line options of upstream's console encoder.
    pub opts: Vec<String>,
}

impl Case {
    pub fn wav_name(&self) -> String {
        format!(
            "{}-{}-{}-{}-{}.wav",
            self.signal, self.rate, self.channels, self.bits, self.millis
        )
    }

    pub fn wav(&self) -> Vec<u8> {
        make_wav(
            &self.signal,
            self.rate,
            self.channels,
            self.bits,
            self.millis,
        )
    }
}

/// The root of the repository: the directory above the crate being tested
/// that holds `crates/rgogo-core`.
pub fn repo_dir() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .ancestors()
        .find(|dir| {
            dir.join("crates")
                .join("rgogo-core")
                .join("tests")
                .join("data")
                .is_dir()
        })
        .expect("repository root")
        .to_path_buf()
}

/// `crates/rgogo-core/tests/data`.
pub fn data_dir() -> PathBuf {
    repo_dir()
        .join("crates")
        .join("rgogo-core")
        .join("tests")
        .join("data")
}

/// The repository's `build/` directory (git-ignored; holds the outputs of
/// the C version when they have been made).
pub fn build_dir() -> PathBuf {
    repo_dir().join("build")
}

pub fn read_cases() -> Vec<Case> {
    let text = std::fs::read_to_string(data_dir().join("cases.txt")).expect("cases.txt");
    let mut cases = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let (head, opts) = match line.split_once("--") {
            Some((head, opts)) => (head, opts),
            None => (line, ""),
        };
        let fields: Vec<&str> = head.split_whitespace().collect();
        assert_eq!(fields.len(), 6, "bad case line: {line}");
        cases.push(Case {
            name: fields[0].to_string(),
            signal: fields[1].to_string(),
            rate: fields[2].parse().unwrap(),
            channels: fields[3].parse().unwrap(),
            bits: fields[4].parse().unwrap(),
            millis: fields[5].parse().unwrap(),
            opts: opts.split_whitespace().map(str::to_string).collect(),
        });
    }
    cases
}

/// Lines of `name hash length` (the reference-*.txt and wav-hashes.txt
/// files) as `(name, hash, length)`.
pub fn read_hashes(file: &str) -> Vec<(String, u64, usize)> {
    let text = std::fs::read_to_string(data_dir().join(file)).expect(file);
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(fields.len(), 3, "bad hash line: {line}");
            (
                fields[0].to_string(),
                u64::from_str_radix(fields[1], 16).unwrap(),
                fields[2].parse().unwrap(),
            )
        })
        .collect()
}
