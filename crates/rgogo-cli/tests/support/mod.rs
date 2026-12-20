//! Helpers shared by `tests/cli.rs` and the tests that run upstream's binary.
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Output;

/// The reference outputs were made with glibc on x86-64, and the encoder
/// computes its tables with the platform's libm; with another libm only the
/// lengths are compared.
pub const SAME_LIBM: bool = cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
));

/// The options with which rgogo does what upstream's C-only build does: no
/// transition band at the lowpass, and the scalar code.
pub const LIKE_UPSTREAM_C: &[&str] = &["-foldfix", "off", "-mmx", "off", "-sse", "off"];

/// A directory of its own for a test.
pub fn scratch(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli-{test}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Copies the fourth byte of the first frame from `other` to `file`.
///
/// With threads that byte is not the same in every run: the header of the
/// VBR tag's frame takes its mode extension from whichever frame the first
/// thread happened to encode last, in upstream as well (there it differs in
/// 2 of 300 runs of `len-500ms-v4` with two threads).
pub fn copy_varying_byte(file: &mut [u8], other: &[u8]) {
    use rgogo_io::filehead::{SIZE_OF_CK_RMP, SIZE_OF_CK_WAVE};
    let header = match (file.starts_with(b"RIFF"), file.get(8..12)) {
        (true, Some(b"WAVE")) => SIZE_OF_CK_WAVE,
        (true, _) => SIZE_OF_CK_RMP,
        (false, _) => 0,
    };
    let at = header + 3;
    if file.len() == other.len() && file.len() > at {
        file[at] = other[at];
    }
}

/// What a run printed, without the parts that differ from run to run or
/// from CPU to CPU: the lines about the CPU, the progress lines but the last,
/// and the speed and times at the end of a progress line.
pub fn messages(output: &Output) -> (Option<i32>, String, String) {
    let clean = |bytes: &[u8]| {
        let text = String::from_utf8_lossy(bytes);
        let mut lines: Vec<String> = Vec::new();
        for line in text.split(['\r', '\n']) {
            if line.starts_with("vendor ")
                || line.starts_with("family ")
                || line.starts_with("extended instruction")
                || line.starts_with("enabled extended instruction")
            {
                continue;
            }
            if line.starts_with('{') {
                let line = line.split('(').next().unwrap().to_string();
                if lines.last().is_some_and(|last| last.starts_with('{')) {
                    lines.pop();
                }
                lines.push(line);
            } else if !line.is_empty() {
                lines.push(line.to_string());
            }
        }
        lines.join("\n")
    };
    (
        output.status.code(),
        clean(&output.stdout),
        clean(&output.stderr),
    )
}
