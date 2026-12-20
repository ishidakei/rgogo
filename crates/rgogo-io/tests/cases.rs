//! Output equivalence through the I/O layer: encodes every case of
//! `crates/rgogo-core/tests/data/cases.txt` from a WAV file to an output
//! file, as upstream's console encoder does, and compares the file with the
//! output of upstream's C-only reference build (`reference-c.txt`).

#[path = "../../rgogo-core/tests/common/mod.rs"]
mod common;
mod support;

use common::{fnv1a64, read_cases, read_hashes};
use rgogo_io::api::*;

/// See `crates/rgogo-core/tests/encode.rs`: only with the libm the
/// reference was made with are the bytes compared; elsewhere the lengths.
const SAME_LIBM: bool = cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
));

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

fn check_cases(test: &str, threads: u32, track: bool) {
    let dir = support::test_dir(env!("CARGO_TARGET_TMPDIR"), test);
    let reference = read_hashes("reference-c.txt");
    let cases = read_cases();
    let mut failures = Vec::new();
    for case in &cases {
        let wav = dir.join(case.wav_name());
        if !wav.exists() {
            std::fs::write(&wav, case.wav()).unwrap();
        }
        let out = dir.join(format!("{}.mp3", case.name));
        let ret = support::encode_file(&case.opts, &wav, &out, threads, track);
        assert_eq!(ret, ME_NOERR, "{}", case.name);
        let mp3 = std::fs::read(&out).unwrap();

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
    assert_eq!(cases.len(), 99);
    assert!(
        failures.is_empty(),
        "{} of {} cases differ from the reference:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    println!(
        "{} cases encoded, same bytes compared: {SAME_LIBM}",
        cases.len()
    );
}

#[test]
fn files_match_the_c_reference() {
    check_cases("cases-track", 1, true);
}

#[test]
fn files_match_the_c_reference_frame_by_frame() {
    check_cases("cases-frame", 1, false);
}

/// Where the MPEG frames of an output file start: after the header of a
/// RIFF file.
fn frames_start(file: &[u8]) -> usize {
    if file.starts_with(b"RIFF") && file.get(8..12) == Some(b"WAVE") {
        rgogo_io::filehead::SIZE_OF_CK_WAVE
    } else if file.starts_with(b"RIFF") {
        rgogo_io::filehead::SIZE_OF_CK_RMP
    } else {
        0
    }
}

/// The file with the two bits of a VBR tag's frame header cleared that
/// upstream takes from the frame which the first thread of its list encoded
/// last: the padding bit and the mode extension. With several threads they
/// depend on how the threads were scheduled, in upstream as well.
fn without_scheduling(mut file: Vec<u8>) -> Vec<u8> {
    let start = frames_start(&file);
    let has_tag = file.get(start..).is_some_and(|frames| {
        frames.len() >= 200 && frames[..200].windows(4).any(|w| w == b"Xing")
    });
    if has_tag {
        file[start + 2] &= !0x02;
        file[start + 3] &= !0x30;
    }
    file
}

/// Four threads write the files of one thread, which the tests above compare
/// with the reference.
#[test]
fn four_threads_write_the_same_files() {
    let dir = support::test_dir(env!("CARGO_TARGET_TMPDIR"), "cases-threads");
    let cases = read_cases();
    let mut failures = Vec::new();
    let mut with_tag = 0;
    for case in &cases {
        let wav = dir.join(case.wav_name());
        if !wav.exists() {
            std::fs::write(&wav, case.wav()).unwrap();
        }
        let mut files = Vec::new();
        for threads in [1, 4] {
            let out = dir.join(format!("{}-{threads}.mp3", case.name));
            let ret = support::encode_file(&case.opts, &wav, &out, threads, true);
            assert_eq!(ret, ME_NOERR, "{} with {threads} threads", case.name);
            files.push(std::fs::read(&out).unwrap());
        }
        let four = files.pop().unwrap();
        let one = files.pop().unwrap();
        let masked = without_scheduling(one.clone());
        with_tag += usize::from(masked != one || without_scheduling(four.clone()) != four);
        if without_scheduling(four) != masked {
            failures.push(case.name.clone());
        }
    }
    assert_eq!(cases.len(), 99);
    assert!(
        failures.is_empty(),
        "cases that differ with four threads: {failures:?}"
    );
    println!(
        "{} cases encoded, {with_tag} with bits of a VBR tag left out",
        cases.len()
    );
}
