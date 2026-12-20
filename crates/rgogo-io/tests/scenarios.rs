//! The paths of the I/O layer that the encoder test cases do not reach: raw
//! PCM, WAV files of every shape, libsnd, user functions, tags, RIFF output,
//! file names. Each scenario of `tests/data/io-scenarios.txt` is a sequence
//! of API calls; `tests/data/io-reference.txt` holds what upstream's C code
//! returned for each call and the files it wrote.
//!
//! The scenarios that use standard input or output are run by
//! `tests/stdio.rs`.

#[path = "../../rgogo-core/tests/common/mod.rs"]
mod common;
mod scenario;
mod support;

/// See `tests/cases.rs`.
const SAME_LIBM: bool = cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
));

#[test]
fn inputs_are_those_of_the_reference() {
    let reference = scenario::read_reference();
    assert_eq!(scenario::input_lines(), reference["inputs"]);
}

#[test]
fn scenarios_match_the_c_reference() {
    let root = support::test_dir(env!("CARGO_TARGET_TMPDIR"), "scenarios");
    let in_dir = root.join("in");
    scenario::write_inputs(&in_dir);
    let reference = scenario::read_reference();
    let scenarios = scenario::read_scenarios();
    let mut failures = Vec::new();
    let mut count = 0;
    for scenario in &scenarios {
        if scenario.stdin.is_some() || scenario.stdout {
            continue;
        }
        // Upstream's limit on file names is 260 bytes on Windows; the
        // reference was made with 256.
        if cfg!(windows) && scenario.name.starts_with("name-limit") {
            continue;
        }
        let Some(expected) = scenario::expected(scenario, &reference) else {
            println!("{}: left out, see io-scenarios.txt", scenario.name);
            continue;
        };
        count += 1;
        let out_dir = root.join(&scenario.name);
        std::fs::create_dir_all(&out_dir).unwrap();
        let ran = std::panic::catch_unwind(|| scenario::run(scenario, &in_dir, &out_dir));
        let Ok(lines) = ran else {
            failures.push(format!("{}: panicked", scenario.name));
            continue;
        };
        if let Some(difference) = scenario::difference(scenario, &lines, &expected, SAME_LIBM) {
            failures.push(difference);
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {count} scenarios differ from the reference:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!("{count} scenarios, same bytes compared: {SAME_LIBM}");
}
