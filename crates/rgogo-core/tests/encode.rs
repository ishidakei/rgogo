//! Output equivalence of the encoder core: encodes the cases of
//! `tests/data/cases.txt` that need nothing from the I/O layer, and compares
//! the MP3 bytes with the output of upstream's C-only reference build
//! (`tests/data/reference-c.txt`).

mod common;

use std::sync::{Arc, Mutex};

use common::{Case, fnv1a64, make_pcm16, read_cases, read_hashes};
use rgogo_core::api::*;
use rgogo_core::bitstream::init_bit_stream_w;
use rgogo_core::encoder::lock;
use rgogo_core::mpge::Encoder;
use rgogo_core::state::{InputDevice, OutputDevice};
use rgogo_core::util::map2_mp3_frequency;
use rgogo_core::vbrtag::create_vbr_tag;

/// The scalar code computes its tables and its psychoacoustics with the
/// platform's libm, and upstream's reference outputs were made with glibc on
/// x86-64. Another libm may round an `exp()` or a `pow()` the other way, so
/// only there are the bytes compared; elsewhere the test checks that every
/// case encodes to the same number of bytes.
const SAME_LIBM: bool = cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
));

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

/// How the options of upstream's console encoder (the option table of
/// main.c) map to `MPGE_setConfigure()`. `None`: the case needs the I/O
/// layer (resampling, RIFF output).
fn configure(enc: &mut Encoder, opts: &[String]) -> Option<()> {
    let mut args = opts.iter().map(String::as_str);
    let on_off = |arg: Option<&str>| match arg {
        Some("on") => 1,
        Some("off") => 0,
        other => panic!("bad switch {other:?}"),
    };
    while let Some(opt) = args.next() {
        let mut int = || args.next().unwrap().parse::<u32>().unwrap();
        let ret = match opt {
            "-b" => enc.set_configure(MC_BITRATE, int(), 0),
            "-q" => enc.set_configure(MC_ENCODE_QUALITY, int(), 0),
            "-v" => enc.set_configure(MC_VBR, int(), 0),
            "-vb" => {
                let min = int();
                enc.set_configure(MC_VBRBITRATE, min, int())
            }
            "-a" => enc.set_configure(MC_ABR, 1, 0),
            "-nopsy" => enc.set_configure(MC_USEPSY, 0, 0),
            "-m" => {
                let mode = match args.next().unwrap() {
                    "m" => MC_MODE_MONO,
                    "s" => MC_MODE_STEREO,
                    "j" => MC_MODE_JOINT,
                    "f" => MC_MODE_MSSTEREO,
                    other => panic!("bad mode {other}"),
                };
                enc.set_configure(MC_ENCODEMODE, mode, 0)
            }
            "-emp" => {
                let emphasis = match args.next().unwrap() {
                    "n" => MC_EMP_NONE,
                    "5" => MC_EMP_5015MS,
                    "c" => MC_EMP_CCITT,
                    other => panic!("bad emphasis {other}"),
                };
                enc.set_configure(MC_EMPHASIS, emphasis, 0)
            }
            "-lpf" => enc.set_configure(MC_USELPF16, on_off(args.next()), 0),
            "-lametag" => enc.set_configure(MC_WRITELAMETAG, on_off(args.next()), 0),
            "-vbrtag" => enc.set_configure(MC_WRITEVBRTAG, on_off(args.next()), 0),
            "-riff" | "-d" | "-s" => return None,
            other => panic!("unknown option {other}"),
        };
        assert_eq!(ret, ME_NOERR, "option {opt}");
    }
    Some(())
}

/// The extensions an encode uses, named like the variants of the reference
/// outputs of the C version, which was switched the same way.
#[derive(Clone, Copy, PartialEq, Debug)]
#[allow(dead_code)]
enum Unit {
    /// Every extension off: the scalar code, whose reference is upstream's
    /// C-only build.
    None,
    Mmx,
    Sse,
    /// Everything that upstream knows.
    Sse2,
    Avx2,
    /// Everything the CPU has.
    Avx512,
}

impl Unit {
    fn apply(self, enc: &mut Encoder) {
        let off: &[u32] = match self {
            Unit::None => &[
                MC_USEMMX,
                MC_USEEMMX,
                MC_USECMOV,
                MC_USE3DNOW,
                MC_USEE3DNOW,
                MC_USESSE,
                MC_USESSE2,
            ],
            Unit::Mmx => &[MC_USESSE, MC_USESSE2, MC_USEEMMX],
            Unit::Sse => &[MC_USESSE2],
            Unit::Sse2 => &[MC_USEAVX2],
            Unit::Avx2 => &[MC_USEAVX512],
            Unit::Avx512 => &[],
        };
        for &key in off {
            assert_eq!(enc.set_configure(key, 0, 0), ME_NOERR);
        }
    }
}

/// The MP3 file of a case, and the length of the VBR tag frame at its start
/// (0 without a tag).
struct Encoded {
    mp3: Vec<u8>,
    tag_len: usize,
    /// The encoder had a lowpass (`RO.lowpass_band` below 32).
    lowpass: bool,
}

/// Encodes a case the way upstream's console encoder does with a WAV file
/// and plain MP3 output; `threads` is its `-cpu` option, and `track` chooses
/// `MPGE_processTrack()` over a loop of `MPGE_processFrame()`. `None`: the
/// case needs the I/O layer.
///
/// The transition band of the lowpass is off (`MC_FOLDFIX`), for upstream's
/// bytes, and so is every extension.
fn encode(case: &Case, threads: u32, track: bool) -> Option<Encoded> {
    encode_frames(case, threads, track, usize::MAX, false)
}

/// `encode()` that stops calling `MPGE_processFrame()` after `max_frames`
/// frames, as a caller does that cancels, and with a choice of `MC_FOLDFIX`.
fn encode_frames(
    case: &Case,
    threads: u32,
    track: bool,
    max_frames: usize,
    foldfix: bool,
) -> Option<Encoded> {
    encode_unit(case, threads, track, max_frames, foldfix, Unit::None)
}

/// `encode_frames()` with a choice of extensions.
fn encode_unit(
    case: &Case,
    threads: u32,
    track: bool,
    max_frames: usize,
    foldfix: bool,
    unit: Unit,
) -> Option<Encoded> {
    // 8-bit input, sample rates MPEG does not have, and mixing stereo down
    // to mono are filters of the I/O layer.
    if case.bits != 16 || map2_mp3_frequency(case.rate as i32) != case.rate as i32 {
        return None;
    }
    let downmix = case.channels == 2 && case.opts.windows(2).any(|w| w[0] == "-m" && w[1] == "m");
    if downmix {
        return None;
    }

    let mut enc = Encoder::new();
    assert_eq!(enc.set_configure(MC_CPU, threads, 0), ME_NOERR);
    assert_eq!(enc.set_configure(MC_FOLDFIX, foldfix as u32, 0), ME_NOERR);
    unit.apply(&mut enc);
    configure(&mut enc, &case.opts)?;

    let pcm = make_pcm16(&case.signal, case.rate, case.channels, case.millis);
    let output = Arc::new(Mutex::new(Vec::new()));

    // initRead()
    {
        let (ro, be) = enc.ro_be_mut().unwrap();
        ro.n_channel = case.channels as i32;
        be.inp_freq_hz = case.rate as i32;
        ro.out_samplerate = map2_mp3_frequency(case.rate as i32);
        ro.n_sample = (pcm.len() / case.channels as usize) as i32;
    }
    let bytes = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
    enc.set_input_device(Some(Box::new(PcmInput { bytes, pos: 0 })));
    // initWrite()
    enc.set_output_device(Some(Box::new(MemoryOutput(Arc::clone(&output)))));
    init_bit_stream_w(&mut lock(&enc.shared().stream));

    assert_eq!(enc.detect_configure(), ME_NOERR, "{}", case.name);
    if track {
        assert_eq!(enc.process_track(), ME_NOERR, "{}", case.name);
    } else {
        for _ in 0..max_frames {
            match enc.process_frame() {
                ME_NOERR => {}
                ME_EMPTYSTREAM => break,
                other => panic!("{}: MPGE_processFrame() returned {other}", case.name),
            }
        }
    }
    assert_eq!(enc.close_coder(), ME_NOERR, "{}", case.name);

    // close_output_mp3_format(): the VBR tag goes over the start of the file.
    let mut mp3 = std::mem::take(&mut *output.lock().unwrap());
    let mut tag_len = 0;
    if enc.ro().b_write_vbr_tag != 0 {
        let shared = enc.shared();
        let (frame_num, num_samples_padding) = {
            let input = lock(&shared.input);
            (input.frame_num, input.num_samples_padding)
        };
        let size = lock(&shared.stream).output_done_size;
        let tag = enc
            .with_first_thread(|tl| {
                create_vbr_tag(
                    enc.ro(),
                    enc.be(),
                    tl,
                    &lock(&shared.quant),
                    frame_num,
                    num_samples_padding,
                    0,
                    size,
                )
            })
            .unwrap();
        if let Some(tag) = tag {
            mp3[..tag.len()].copy_from_slice(&tag);
            tag_len = tag.len();
        }
    }
    let lowpass = enc.ro().lowpass_band < 32;
    enc.finalize_thread();
    Some(Encoded {
        mp3,
        tag_len,
        lowpass,
    })
}

/// Where two outputs first differ, for the failure message.
fn first_difference(name: &str, mp3: &[u8]) -> String {
    let path = common::build_dir()
        .join("reference")
        .join("c")
        .join(format!("{name}.mp3"));
    match std::fs::read(&path) {
        Ok(reference) => match mp3.iter().zip(&reference).position(|(a, b)| a != b) {
            Some(at) => format!("first difference at byte {at}"),
            None => "one is a prefix of the other".to_string(),
        },
        Err(_) => "no reference file to compare with".to_string(),
    }
}

/// Single-threaded encoding against the reference of upstream.
fn check_cases(track: bool) {
    let reference = read_hashes("reference-c.txt");
    let mut failures = Vec::new();
    let mut encoded = 0;
    for case in read_cases() {
        let Some(Encoded { mp3, .. }) = encode(&case, 1, track) else {
            continue;
        };
        encoded += 1;
        let (_, hash, len) = reference
            .iter()
            .find(|(name, _, _)| *name == case.name)
            .unwrap_or_else(|| panic!("{} has no reference", case.name));
        if mp3.len() != *len {
            failures.push(format!(
                "{}: {} bytes, reference has {} ({})",
                case.name,
                mp3.len(),
                len,
                first_difference(&case.name, &mp3)
            ));
        } else if SAME_LIBM && fnv1a64(&mp3) != *hash {
            failures.push(format!(
                "{}: {}",
                case.name,
                first_difference(&case.name, &mp3)
            ));
        }
    }
    assert!(encoded >= 80, "only {encoded} cases encoded");
    assert!(
        failures.is_empty(),
        "{} of {encoded} cases differ from the reference:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!("{encoded} cases encoded, same bytes compared: {SAME_LIBM}");
}

#[test]
fn input_generator_matches_the_reference_inputs() {
    let hashes = read_hashes("wav-hashes.txt");
    let mut seen = std::collections::HashSet::new();
    for case in read_cases() {
        if !seen.insert(case.wav_name()) {
            continue;
        }
        let wav = case.wav();
        let (_, hash, len) = hashes
            .iter()
            .find(|(name, _, _)| *name == case.wav_name())
            .unwrap_or_else(|| panic!("{} has no hash", case.wav_name()));
        assert_eq!(wav.len(), *len, "{}", case.wav_name());
        assert_eq!(fnv1a64(&wav), *hash, "{}", case.wav_name());
    }
}

/// Multithreaded encoding against single-threaded encoding: the same bytes.
///
/// The VBR tag is left out of the comparison except for its length: its
/// frame header takes the padding bit and the mode extension from whichever
/// frame the first thread of upstream's list encoded last, which depends on
/// how the threads were scheduled. Upstream's own output varies in that
/// byte from run to run with three or more threads.
fn check_threads(threads: u32, track: bool) {
    let mut failures = Vec::new();
    for case in read_cases() {
        let Some(single) = encode(&case, 1, false) else {
            continue;
        };
        let multi = encode(&case, threads, track).unwrap();
        if multi.tag_len != single.tag_len
            || multi.mp3.len() != single.mp3.len()
            || multi.mp3[multi.tag_len..] != single.mp3[single.tag_len..]
        {
            failures.push(case.name);
        }
    }
    assert!(
        failures.is_empty(),
        "cases that differ with {threads} threads: {failures:?}"
    );
}

#[test]
fn single_thread_matches_the_c_reference() {
    check_cases(false);
}

#[test]
fn single_thread_track_matches_the_c_reference() {
    check_cases(true);
}

#[test]
fn threads_frame_by_frame_match_single_thread() {
    check_threads(4, false);
}

#[test]
fn threads_track_match_single_thread() {
    check_threads(3, true);
}

#[test]
fn two_threads_match_single_thread() {
    check_threads(2, false);
}

/// `MPGE_closeCoder()` before the end of the input: the threads finish the
/// frames they were given, whatever their number.
///
/// With one thread upstream does not flush the bitstream when it is closed
/// early (only its multithreaded branch calls `flush_bitstream()`), so the
/// single-threaded output is the multithreaded one without its end.
#[test]
fn closing_early_with_threads() {
    let cases = read_cases();
    for name in ["default-mix", "v4-mix", "mono-burst", "r22-burst"] {
        let case = cases.iter().find(|case| case.name == name).unwrap();
        for frames in [0, 1, 2, 7, 20] {
            let single = encode_frames(case, 1, false, frames, false).unwrap();
            let two = encode_frames(case, 2, false, frames, false).unwrap();
            let five = encode_frames(case, 5, false, frames, false).unwrap();
            assert_eq!(two.tag_len, single.tag_len, "{name} {frames}");
            assert_eq!(five.tag_len, single.tag_len, "{name} {frames}");
            assert!(
                two.mp3[two.tag_len..] == five.mp3[five.tag_len..],
                "{name}: {frames} frames differ between 2 and 5 threads"
            );
            assert!(
                two.mp3[two.tag_len..].starts_with(&single.mp3[single.tag_len..]),
                "{name}: {frames} frames with threads do not start like one thread"
            );
        }
    }
}

/// The transition band of the lowpass (`MC_FOLDFIX`, on by default) is the
/// one intended difference from upstream's output: where the encoder has no
/// lowpass, the bytes are still upstream's.
#[test]
fn foldfix_keeps_the_bytes_without_a_lowpass() {
    let reference = read_hashes("reference-c.txt");
    let (mut same, mut changed) = (0, 0);
    for case in read_cases() {
        let Some(fixed) = encode_frames(&case, 1, false, usize::MAX, true) else {
            continue;
        };
        let (_, hash, len) = reference
            .iter()
            .find(|(name, _, _)| *name == case.name)
            .unwrap();
        let is_reference = fixed.mp3.len() == *len && (!SAME_LIBM || fnv1a64(&fixed.mp3) == *hash);
        if fixed.lowpass {
            changed += !is_reference as usize;
        } else {
            assert!(
                is_reference,
                "{}: no lowpass, but the output changed",
                case.name
            );
            same += 1;
        }
    }
    println!("{same} cases without a lowpass keep the bytes; {changed} cases with one change");
    // Both kinds of cases must be there for the test to mean anything.
    assert!(same >= 5, "only {same} cases without a lowpass");
    assert!(
        !SAME_LIBM || changed >= 20,
        "only {changed} cases changed by the transition band"
    );
}

/// The transition band does not depend on the number of threads.
#[test]
fn foldfix_with_threads_matches_single_thread() {
    for case in read_cases() {
        let Some(single) = encode_frames(&case, 1, false, usize::MAX, true) else {
            continue;
        };
        let multi = encode_frames(&case, 3, true, usize::MAX, true).unwrap();
        assert_eq!(multi.tag_len, single.tag_len, "{}", case.name);
        assert!(
            multi.mp3[multi.tag_len..] == single.mp3[single.tag_len..],
            "{} differs with threads",
            case.name
        );
    }
}

/// The names of the cases whose output with `unit` is not the one in the
/// reference file `file`, and the number of cases encoded.
fn mismatches(unit: Unit, file: &str) -> (Vec<String>, usize) {
    let reference = read_hashes(file);
    let mut differing = Vec::new();
    let mut encoded = 0;
    for case in read_cases() {
        let Some(out) = encode_unit(&case, 1, false, usize::MAX, false, unit) else {
            continue;
        };
        encoded += 1;
        let (_, hash, len) = reference
            .iter()
            .find(|(name, _, _)| *name == case.name)
            .unwrap();
        if out.mp3.len() != *len || fnv1a64(&out.mp3) != *hash {
            differing.push(case.name.clone());
        }
    }
    (differing, encoded)
}

/// Decodes an MP3 file with ffmpeg to 32-bit float samples, the channels
/// interleaved; `None` when ffmpeg cannot be run.
fn decode(name: &str, mp3: &[u8]) -> Option<Vec<f32>> {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let mp3_path = dir.join(format!("tolerance-{name}.mp3"));
    let raw_path = dir.join(format!("tolerance-{name}.raw"));
    std::fs::write(&mp3_path, mp3).unwrap();
    let status = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(&mp3_path)
        .args(["-f", "f32le", "-acodec", "pcm_f32le"])
        .arg(&raw_path)
        .status()
        .ok()?;
    assert!(status.success(), "ffmpeg failed on {name}");
    let raw = std::fs::read(&raw_path).unwrap();
    let _ = std::fs::remove_file(&mp3_path);
    let _ = std::fs::remove_file(&raw_path);
    Some(
        raw.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    )
}

/// The tolerance for the versions that have no counterpart in upstream (AVX2,
/// AVX-512): the decoded output may differ from that of the scalar version
/// by no more than upstream's own outputs differ between its extensions.
/// Measured on upstream's reference outputs (C only, MMX, SSE, SSE2) for
/// the cases of cases.txt: the largest
/// difference of a sample, and the largest RMS of the difference over a
/// file, in units of full scale.
const TOLERANCE_SAMPLE: f64 = 0.203633;
const TOLERANCE_RMS: f64 = 0.004034;

/// Compares every case encoded with `unit` to the scalar version, within
/// the tolerance. Returns `false` when it could not run (no ffmpeg, or the
/// CPU lacks the extension).
fn check_tolerance(unit: Unit, need: u32) -> bool {
    if rgogo_core::cpu::have_unit() & need != need {
        eprintln!("{unit:?}: the CPU lacks the extension; not tested");
        return false;
    }
    let (mut worst_sample, mut worst_rms, mut differing, mut encoded) = (0.0f64, 0.0f64, 0, 0);
    for case in read_cases() {
        let Some(scalar) = encode_unit(&case, 1, false, usize::MAX, false, Unit::None) else {
            continue;
        };
        let other = encode_unit(&case, 1, false, usize::MAX, false, unit).unwrap();
        encoded += 1;
        if other.mp3 == scalar.mp3 {
            continue;
        }
        differing += 1;
        // The tests run at the same time: the file names carry the unit.
        let Some(a) = decode(&format!("{}-{unit:?}-scalar", case.name), &scalar.mp3) else {
            eprintln!("ffmpeg not found: the tolerance of {unit:?} was not tested");
            return false;
        };
        let b = decode(&format!("{}-{unit:?}", case.name), &other.mp3).unwrap();
        assert_eq!(a.len(), b.len(), "{}: decoded lengths", case.name);
        let mut sample = 0.0f64;
        let mut sum = 0.0f64;
        for (x, y) in a.iter().zip(&b) {
            let d = (*x as f64 - *y as f64).abs();
            sample = sample.max(d);
            sum += d * d;
        }
        let rms = (sum / a.len().max(1) as f64).sqrt();
        assert!(
            sample <= TOLERANCE_SAMPLE && rms <= TOLERANCE_RMS,
            "{} with {unit:?}: sample difference {sample:.6}, RMS {rms:.6}",
            case.name
        );
        worst_sample = worst_sample.max(sample);
        worst_rms = worst_rms.max(rms);
    }
    println!(
        "{unit:?} vs scalar: {differing} of {encoded} cases differ in bytes; \
         largest sample difference {worst_sample:.6}, largest RMS difference {worst_rms:.6}"
    );
    true
}

#[test]
fn avx2_is_within_the_tolerance() {
    check_tolerance(Unit::Avx2, MU_T_AVX2);
}

#[test]
fn avx512_is_within_the_tolerance() {
    check_tolerance(Unit::Avx512, MU_T_AVX2 | MU_T_AVX512F);
}

/// A hash of what `rcpps` and `rsqrtps` give on this CPU for 8192 values
/// from 1 to 4 (every index of the instructions' tables, in both exponent
/// parities).
#[cfg(target_arch = "x86_64")]
fn approximation_hash() -> u64 {
    use std::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ps, _mm_rsqrt_ps, _mm_set1_ps};
    let mut bytes = Vec::with_capacity(8192 * 8);
    for i in 0..8192u32 {
        let x = f32::from_bits(1.0f32.to_bits() + (i << 11));
        // SAFETY: SSE is part of every x86-64 CPU.
        let (rcp, rsqrt) = unsafe {
            let x = _mm_set1_ps(x);
            (_mm_cvtss_f32(_mm_rcp_ps(x)), _mm_cvtss_f32(_mm_rsqrt_ps(x)))
        };
        bytes.extend_from_slice(&rcp.to_bits().to_le_bytes());
        bytes.extend_from_slice(&rsqrt.to_bits().to_le_bytes());
    }
    fnv1a64(&bytes)
}

/// `approximation_hash()` of the machine the references were made on (AMD
/// Zen 4).
#[cfg(target_arch = "x86_64")]
const REFERENCE_APPROXIMATION_HASH: u64 = 0xb9f5_f085_e0c7_f951;

/// Upstream's SSE routines use `rcpps` and `rsqrtps`, whose results differ
/// between CPU models, and so do its output bytes. The references of the
/// SSE and SSE2 paths hold only on a CPU that computes the two like the
/// machine they were made on.
fn sse_references_apply() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let unit = rgogo_core::cpu::have_unit();
        SAME_LIBM && unit & MU_T_SSE2 != 0 && approximation_hash() == REFERENCE_APPROXIMATION_HASH
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn check_path(unit: Unit, file: &str) {
    let (differing, encoded) = mismatches(unit, file);
    assert!(
        differing.is_empty(),
        "{unit:?}: {} of {encoded} cases differ from {file}: {differing:?}",
        differing.len()
    );
    println!("{unit:?}: {encoded} cases match {file}");
}

/// The path of a CPU with MMX and no SSE. Its routines are exact, so the
/// reference holds on every x86-64 CPU.
#[test]
fn mmx_path_matches_upstream() {
    if !SAME_LIBM || rgogo_core::cpu::have_unit() & MU_T_MMX == 0 {
        eprintln!("not compared: another libm or no MMX");
        return;
    }
    check_path(Unit::Mmx, "reference-mmx.txt");
}

#[test]
fn sse_path_matches_upstream() {
    if !sse_references_apply() {
        eprintln!("not compared: this CPU's rcpps and rsqrtps differ from the reference machine's");
        return;
    }
    check_path(Unit::Sse, "reference-sse.txt");
}

#[test]
fn sse2_path_matches_upstream() {
    if !sse_references_apply() {
        eprintln!("not compared: this CPU's rcpps and rsqrtps differ from the reference machine's");
        return;
    }
    check_path(Unit::Sse2, "reference-sse2.txt");
}

#[test]
#[ignore = "prints the value for REFERENCE_APPROXIMATION_HASH"]
#[cfg(target_arch = "x86_64")]
fn print_approximation_hash() {
    println!("{:#018x}", approximation_hash());
}
