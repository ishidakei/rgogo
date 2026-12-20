//! Runs the `rgogo` binary the way upstream's console encoder is run, and
//! compares its output files with upstream's reference outputs and its
//! messages with those upstream prints. The tests that compare them with
//! upstream's binary itself are separate.

#[path = "../../rgogo-core/tests/common/mod.rs"]
mod common;
mod support;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Case, fnv1a64, read_cases, read_hashes};
use support::{LIKE_UPSTREAM_C, SAME_LIBM, copy_varying_byte, messages, scratch};

fn rgogo() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rgogo"))
}

/// Writes the input of a case into `dir` and returns its path.
fn write_wav(dir: &Path, case: &Case, written: &mut HashSet<String>) -> PathBuf {
    let path = dir.join(case.wav_name());
    if written.insert(case.wav_name()) {
        std::fs::write(&path, case.wav()).unwrap();
    }
    path
}

/// Encodes a case like `gogo -silent -cpu THREADS [options] in.wav out.mp3`
/// and returns the MP3 file, or the exit status of a failed run.
fn encode(dir: &Path, case: &Case, wav: &Path, threads: &str) -> Result<Vec<u8>, String> {
    let mp3 = dir.join(format!("{}-{threads}.mp3", case.name));
    let output = rgogo()
        .args(["-silent", "-cpu", threads])
        .args(LIKE_UPSTREAM_C)
        .args(&case.opts)
        .arg(wav)
        .arg(&mp3)
        .output()
        .unwrap();
    if !output.status.success() {
        return Err(format!("{}: exit {:?}", case.name, output.status.code()));
    }
    Ok(std::fs::read(&mp3).unwrap())
}

#[test]
fn every_case_matches_the_c_reference() {
    let dir = scratch("cases");
    let reference = read_hashes("reference-c.txt");
    let mut written = HashSet::new();
    let mut failures = Vec::new();
    let cases = read_cases();
    for case in &cases {
        let wav = write_wav(&dir, case, &mut written);
        match encode(&dir, case, &wav, "1") {
            Err(failure) => failures.push(failure),
            Ok(data) => {
                let (_, hash, len) = reference
                    .iter()
                    .find(|(name, _, _)| *name == case.name)
                    .unwrap();
                if data.len() != *len || (SAME_LIBM && fnv1a64(&data) != *hash) {
                    failures.push(format!(
                        "{}: {} bytes, reference {len}",
                        case.name,
                        data.len()
                    ));
                }
            }
        }
    }
    assert!(cases.len() >= 99);
    assert!(
        failures.is_empty(),
        "{} of {} cases:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// With threads the output is that of one thread, but for the byte of
/// `copy_varying_byte()`.
#[test]
fn threads_give_the_output_of_one_thread() {
    let dir = scratch("threads");
    let mut written = HashSet::new();
    let mut failures = Vec::new();
    for case in &read_cases() {
        let wav = write_wav(&dir, case, &mut written);
        let single = encode(&dir, case, &wav, "1").unwrap();
        for threads in ["2", "5"] {
            let mut multi = encode(&dir, case, &wav, threads).unwrap();
            copy_varying_byte(&mut multi, &single);
            if multi != single {
                failures.push(format!("{} with {threads} threads", case.name));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "differ from one thread:\n{}",
        failures.join("\n")
    );
}

/// The messages of a plain run, for when upstream's binary is not there.
#[test]
fn messages_of_a_plain_run() {
    let dir = scratch("plain");
    let case = read_cases()
        .into_iter()
        .find(|case| case.name == "default-mix")
        .unwrap();
    std::fs::write(dir.join("in.wav"), case.wav()).unwrap();
    let output = rgogo()
        .args(LIKE_UPSTREAM_C)
        .args(["in.wav", "out.mp3"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let (code, stdout, stderr) = messages(&output);
    assert_eq!(code, Some(0));
    assert_eq!(stdout, "encode in.wav to out.mp3");
    assert_eq!(
        stderr,
        "GOGO-no-coda ver. 3.13r ( Dec. 20 2026 ) is a mp3 encoder based on lame 3.88,\n\
         which is distributed under LGPL on http://www.mp3dev.org/mp3/ .\n\
         See http://member.nifty.ne.jp/~pen/ ,\n\
         \x20   http://homepage1.nifty.com/herumi/gogo_e.html .\n\
         MPEG 1 layer III j-stereo\n\
         inp sampling-freq=44.1kHz out sampling-freq=44.1kHz bitrate=128kbps\n\
         input  file `in.wav'\n\
         output file `out.mp3'\n\
         {     78/     78} 100.0% "
    );
}
