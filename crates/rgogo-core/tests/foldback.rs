//! The lowpass must not fold tones back: a sine sweep across the top of the
//! encoder's passband is encoded, decoded with ffmpeg, and its spectrum is
//! searched for components below the frequency the sweep has at that moment.
//!
//! Upstream cuts the spectrum at the edge of a subband, and a tone just
//! above the edge comes out mirrored below it (`MC_FOLDFIX` in api.rs,
//! `mdct()` in newmdct.rs). The test also encodes with upstream's cut, to
//! show that it would find the fold.

use std::f64::consts::PI;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use rgogo_core::api::*;
use rgogo_core::bitstream::init_bit_stream_w;
use rgogo_core::encoder::lock;
use rgogo_core::mpge::Encoder;
use rgogo_core::state::{InputDevice, OutputDevice};

/// Amplitude of the sweep, of full scale.
const AMPLITUDE: f64 = 0.5;
/// Samples the MP3 encoder and decoder delay the signal by.
const CODEC_DELAY: usize = 1105;
/// Analysis window.
const WINDOW: usize = 4096;
/// A component counts as folded when it lies this far below the sweep, at
/// 44.1 kHz; the sweep moves by 50 Hz within a window, and the window
/// function widens it. Subbands, MDCT lines and analysis bins all scale with
/// the sampling frequency, so the sweep and this margin do too.
const MARGIN_HZ: f64 = 100.0;

struct PcmInput {
    bytes: Vec<u8>,
    pos: usize,
}

impl InputDevice for PcmInput {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        let n = buf.len().min(self.bytes.len() - self.pos);
        buf[..n].copy_from_slice(&self.bytes[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

struct MemoryOutput(Arc<Mutex<Vec<u8>>>);

impl OutputDevice for MemoryOutput {
    fn write(&mut self, buf: &[u8]) -> usize {
        self.0.lock().unwrap().extend_from_slice(buf);
        buf.len()
    }
}

/// One encoder setting to test.
#[derive(Clone, Copy)]
struct Setting {
    name: &'static str,
    rate: u32,
    channels: u32,
    /// `MPGE_setConfigure()` calls: mode, dwPara1, dwPara2.
    configure: &'static [(u32, u32, u32)],
}

/// Encodes PCM (interleaved) to an MP3 stream; also returns
/// `RO.lowpass_band`.
fn encode(setting: &Setting, pcm: &[i16], foldfix: bool) -> (Vec<u8>, i32) {
    let mut enc = Encoder::new();
    assert_eq!(enc.set_configure(MC_CPU, 1, 0), ME_NOERR);
    assert_eq!(enc.set_configure(MC_FOLDFIX, foldfix as u32, 0), ME_NOERR);
    // The decoder is told the delay by the tag only for some streams; none
    // of them gets one, so that the delay is the same for all.
    assert_eq!(enc.set_configure(MC_WRITEVBRTAG, 0, 0), ME_NOERR);
    for &(mode, para1, para2) in setting.configure {
        assert_eq!(
            enc.set_configure(mode, para1, para2),
            ME_NOERR,
            "{}",
            setting.name
        );
    }

    let output = Arc::new(Mutex::new(Vec::new()));
    {
        let (ro, be) = enc.ro_be_mut().unwrap();
        ro.n_channel = setting.channels as i32;
        be.inp_freq_hz = setting.rate as i32;
        ro.out_samplerate = setting.rate as i32;
        ro.n_sample = (pcm.len() / setting.channels as usize) as i32;
    }
    let bytes = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
    enc.set_input_device(Some(Box::new(PcmInput { bytes, pos: 0 })));
    enc.set_output_device(Some(Box::new(MemoryOutput(Arc::clone(&output)))));
    init_bit_stream_w(&mut lock(&enc.shared().stream));

    assert_eq!(enc.detect_configure(), ME_NOERR, "{}", setting.name);
    let lowpass_band = enc.ro().lowpass_band;
    assert_eq!(enc.process_track(), ME_NOERR, "{}", setting.name);
    assert_eq!(enc.close_coder(), ME_NOERR, "{}", setting.name);
    enc.finalize_thread();
    let mp3 = std::mem::take(&mut *output.lock().unwrap());
    (mp3, lowpass_band)
}

/// Decodes an MP3 stream to mono samples with ffmpeg; `None` when ffmpeg
/// cannot be run.
fn decode(name: &str, mp3: &[u8]) -> Option<Vec<f64>> {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let mp3_path = dir.join(format!("foldback-{name}.mp3"));
    let raw_path = dir.join(format!("foldback-{name}.raw"));
    std::fs::write(&mp3_path, mp3).unwrap();
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(&mp3_path)
        .args(["-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1"])
        .arg(&raw_path)
        .status()
        .ok()?;
    assert!(status.success(), "ffmpeg failed on {name}");
    let raw = std::fs::read(&raw_path).unwrap();
    let _ = std::fs::remove_file(&mp3_path);
    let _ = std::fs::remove_file(&raw_path);
    Some(
        raw.chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0)
            .collect(),
    )
}

/// In-place radix-2 FFT.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (sin, cos) = (angle * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cos - im[b] * sin, re[b] * sin + im[b] * cos);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// A linear sweep from `f0` to `f1` Hz, the same in every channel.
struct Sweep {
    rate: u32,
    f0: f64,
    f1: f64,
    samples: usize,
}

impl Sweep {
    fn frequency(&self, sample: usize) -> f64 {
        self.f0 + (self.f1 - self.f0) * sample as f64 / self.samples as f64
    }

    fn pcm(&self, channels: u32) -> Vec<i16> {
        let mut pcm = Vec::with_capacity(self.samples * channels as usize);
        let mut phase = 0.0f64;
        for i in 0..self.samples {
            phase += 2.0 * PI * self.frequency(i) / self.rate as f64;
            let value = (AMPLITUDE * 32767.0 * phase.sin()).round() as i16;
            for _ in 0..channels {
                pcm.push(value);
            }
        }
        pcm
    }
}

/// A component below the sweep: (dB relative to the sweep's amplitude, the
/// frequency of the sweep at that moment, the frequency of the component).
type Folded = (f64, f64, f64);

/// The strongest component of the decoded sweep that lies more than
/// [`MARGIN_HZ`] below the sweep at that moment.
fn strongest_folded(sweep: &Sweep, decoded: &[f64]) -> Folded {
    let window: Vec<f64> = (0..WINDOW)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / WINDOW as f64).cos())
        .collect();
    let mut worst = (f64::NEG_INFINITY, 0.0, 0.0);
    let mut start = CODEC_DELAY;
    while start + WINDOW <= decoded.len().min(sweep.samples + CODEC_DELAY) {
        let mut re: Vec<f64> = (0..WINDOW)
            .map(|i| decoded[start + i] * window[i])
            .collect();
        let mut im = vec![0.0; WINDOW];
        fft(&mut re, &mut im);
        let f_in = sweep.frequency(start + WINDOW / 2 - CODEC_DELAY);
        let margin = MARGIN_HZ * sweep.rate as f64 / 44100.0;
        for k in 1..WINDOW / 2 {
            let f = k as f64 * sweep.rate as f64 / WINDOW as f64;
            if f >= f_in - margin {
                break;
            }
            // A sine of amplitude A peaks at A * WINDOW / 4 under this window.
            let amplitude = re[k].hypot(im[k]) / (WINDOW as f64 / 4.0);
            let db = 20.0 * (amplitude / AMPLITUDE).max(1e-12).log10();
            if db > worst.0 {
                worst = (db, f_in, f);
            }
        }
        start += WINDOW / 2;
    }
    worst
}

/// Sweeps across the top of the passband of a setting, with and without the
/// transition band, and returns whether the setting has a lowpass and the
/// strongest folded component of each, or `None` without ffmpeg.
fn measure(setting: &Setting) -> Option<(bool, Folded, Folded)> {
    // What is the lowpass of this setting?
    let (_, lowpass_band) = encode(setting, &vec![0; 4096 * setting.channels as usize], false);
    let nyquist = setting.rate as f64 / 2.0;
    let edge = lowpass_band as f64 * nyquist / 32.0;
    let lowpass = lowpass_band < 32;

    // From below the edge to well above it, at 525 Hz a second at 44.1 kHz.
    let scale = setting.rate as f64 / 44100.0;
    let f0 = (edge - 600.0 * scale).min(nyquist - 2200.0 * scale);
    let f1 = (f0 + 2100.0 * scale).min(nyquist - 50.0 * scale);
    // The same number of samples at every sampling frequency, so that the
    // sweep crosses a subband in the same number of frames.
    let sweep = Sweep {
        rate: setting.rate,
        f0,
        f1,
        samples: 44100 * 4,
    };
    let pcm = sweep.pcm(setting.channels);

    let mut results = [(0.0, 0.0, 0.0); 2];
    for (result, foldfix) in results.iter_mut().zip([true, false]) {
        let (mp3, _) = encode(setting, &pcm, foldfix);
        let decoded = decode(&format!("{}-{}", setting.name, foldfix as u32), &mp3)?;
        *result = strongest_folded(&sweep, &decoded);
    }
    Some((lowpass, results[0], results[1]))
}

const SETTINGS: &[Setting] = &[
    Setting {
        name: "b32",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 32, 0)],
    },
    Setting {
        name: "b40",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 40, 0)],
    },
    Setting {
        name: "b48",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 48, 0)],
    },
    Setting {
        name: "b56",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 56, 0)],
    },
    Setting {
        name: "b64",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 64, 0)],
    },
    Setting {
        name: "b80",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 80, 0)],
    },
    Setting {
        name: "b96",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 96, 0)],
    },
    Setting {
        name: "b112",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 112, 0)],
    },
    Setting {
        name: "b128",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 128, 0)],
    },
    Setting {
        name: "b160",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 160, 0)],
    },
    Setting {
        name: "b192",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 192, 0)],
    },
    Setting {
        name: "b224",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 224, 0)],
    },
    Setting {
        name: "b256",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 256, 0)],
    },
    Setting {
        name: "b320",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 320, 0)],
    },
    Setting {
        name: "b192-stereo",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 192, 0), (MC_ENCODEMODE, MC_MODE_STEREO, 0)],
    },
    Setting {
        name: "b96-mono",
        rate: 44100,
        channels: 1,
        configure: &[(MC_BITRATE, 96, 0), (MC_ENCODEMODE, MC_MODE_MONO, 0)],
    },
    Setting {
        name: "b192-q2",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 192, 0), (MC_ENCODE_QUALITY, 2, 0)],
    },
    Setting {
        name: "b128-nopsy",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 128, 0), (MC_USEPSY, 0, 0)],
    },
    Setting {
        name: "r48-b128",
        rate: 48000,
        channels: 2,
        configure: &[(MC_BITRATE, 128, 0)],
    },
    Setting {
        name: "r48-b192",
        rate: 48000,
        channels: 2,
        configure: &[(MC_BITRATE, 192, 0)],
    },
    Setting {
        name: "r32-b96",
        rate: 32000,
        channels: 2,
        configure: &[(MC_BITRATE, 96, 0)],
    },
    Setting {
        name: "r24-b64",
        rate: 24000,
        channels: 2,
        configure: &[(MC_BITRATE, 64, 0)],
    },
    Setting {
        name: "r22-b32",
        rate: 22050,
        channels: 2,
        configure: &[(MC_BITRATE, 32, 0)],
    },
    Setting {
        name: "r22-b64",
        rate: 22050,
        channels: 2,
        configure: &[(MC_BITRATE, 64, 0)],
    },
    Setting {
        name: "r16-b32",
        rate: 16000,
        channels: 2,
        configure: &[(MC_BITRATE, 32, 0)],
    },
    Setting {
        name: "v4",
        rate: 44100,
        channels: 2,
        configure: &[(MC_VBR, 4, 0)],
    },
    Setting {
        name: "v8",
        rate: 44100,
        channels: 2,
        configure: &[(MC_VBR, 8, 0)],
    },
    Setting {
        name: "abr128",
        rate: 44100,
        channels: 2,
        configure: &[(MC_BITRATE, 128, 0), (MC_ABR, 1, 0)],
    },
];

/// A folded component must stay this far below the sweep, in dB.
const FOLDED_LIMIT_DB: f64 = -30.0;
/// Settings with a limit of their own.
///
/// `v4`: VBR encodes a lone tone at the lowest bitrate, and above 16 kHz
/// (scalefactor band 21, which has no scalefactor) nothing bounds the
/// quantization noise: a steady tone there has components 24 dB below it
/// within 50 Hz in upstream's output too, on either side of the lowpass.
/// The sweep measures -28.4 dB.
///
/// `r22-b32`: 16 kbps a channel. The sweep measures -30.4 dB where the same
/// sweep at 64 kbps measures the -35.2 dB of the other settings; the limit
/// leaves room for that.
const NOISY_SETTINGS: &[(&str, f64)] = &[("v4", -25.0), ("r22-b32", -27.0)];
/// Upstream's cut folds a sweep back at least this strongly, in dB.
const UPSTREAM_FOLD_DB: f64 = -20.0;

#[test]
fn sweep_does_not_fold_back() {
    let mut failures = Vec::new();
    let mut with_lowpass = 0;
    for setting in SETTINGS {
        let Some((lowpass, fixed, upstream)) = measure(setting) else {
            eprintln!("ffmpeg not found: the fold-back test did not run");
            return;
        };
        println!(
            "{:12} lowpass {:5}  fixed {:6.1} dB (sweep {:7.0} Hz, at {:7.0} Hz)  \
             upstream's cut {:6.1} dB (sweep {:7.0} Hz, at {:7.0} Hz)",
            setting.name, lowpass, fixed.0, fixed.1, fixed.2, upstream.0, upstream.1, upstream.2
        );
        let limit = NOISY_SETTINGS
            .iter()
            .find(|(name, _)| *name == setting.name)
            .map_or(FOLDED_LIMIT_DB, |(_, limit)| *limit);
        if fixed.0 > limit {
            failures.push(format!(
                "{}: {:.1} dB at {:.0} Hz while the sweep is at {:.0} Hz",
                setting.name, fixed.0, fixed.2, fixed.1
            ));
        }
        if lowpass {
            with_lowpass += 1;
            // The test must be able to see what it is there to prevent.
            if upstream.0 < UPSTREAM_FOLD_DB {
                failures.push(format!(
                    "{}: upstream's cut folds by only {:.1} dB; the test cannot see the fold",
                    setting.name, upstream.0
                ));
            }
        }
    }
    assert!(
        with_lowpass >= 10,
        "only {with_lowpass} settings with a lowpass"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
