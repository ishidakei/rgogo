//! The scenarios of `tests/data/io-scenarios.txt` that use standard input or
//! standard output (see `tests/scenarios.rs` for the others).
//!
//! The encoder reads and writes the standard streams of its process, so each
//! scenario runs in a process of its own: this program starts itself again
//! with the scenario's name in the environment, the input file or a pipe as
//! standard input, and a pipe as standard output.

#[path = "../../rgogo-core/tests/common/mod.rs"]
mod common;
mod scenario;
mod support;

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use scenario::Scenario;

/// See `tests/cases.rs`.
const SAME_LIBM: bool = cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
));

const SCENARIO: &str = "RGOGO_IO_STDIO_SCENARIO";
const ROOT: &str = "RGOGO_IO_STDIO_ROOT";

/// Upstream does not come back from some calls; a scenario that takes this
/// long here counts as the same.
const TIMEOUT: Duration = Duration::from_secs(20);

fn main() {
    match std::env::var(SCENARIO) {
        Ok(name) => child(&name, Path::new(&std::env::var(ROOT).expect(ROOT))),
        Err(_) => parent(),
    }
}

/// Runs one scenario with the standard streams the parent set up, and
/// leaves its lines of the reference in a file.
fn child(name: &str, root: &Path) {
    let scenarios = scenario::read_scenarios();
    let scenario = scenarios.iter().find(|s| s.name == name).expect("scenario");
    let lines = scenario::run(scenario, &root.join("in"), &root.join(name));
    std::fs::write(root.join(format!("{name}.lines")), lines.join("\n")).expect("lines");
}

/// The lines of the reference for one scenario, from a child process;
/// `None` if the child does not finish in time.
fn run_child(scenario: &Scenario, root: &Path) -> Option<Vec<String>> {
    let name = &scenario.name;
    std::fs::create_dir_all(root.join(name)).unwrap();
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.env(SCENARIO, name).env(ROOT, root);
    command.stdout(Stdio::piped()).stderr(Stdio::inherit());
    let mut piped = None;
    match &scenario.stdin {
        Some(file) if scenario.pipe => {
            piped = Some(std::fs::read(root.join("in").join(file)).unwrap());
            command.stdin(Stdio::piped());
        }
        Some(file) => {
            command.stdin(File::open(root.join("in").join(file)).unwrap());
        }
        None => {
            command.stdin(Stdio::null());
        }
    }
    let mut process = command.spawn().expect("child process");
    let feeder = piped.map(|data| {
        let mut stdin = process.stdin.take().unwrap();
        // The child may stop reading before the end.
        std::thread::spawn(move || {
            let _ = stdin.write_all(&data);
        })
    });
    let mut stdout = process.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut data = Vec::new();
        stdout.read_to_end(&mut data).unwrap();
        data
    });

    let deadline = Instant::now() + TIMEOUT;
    let status = loop {
        if let Some(status) = process.try_wait().unwrap() {
            break Some(status);
        }
        if Instant::now() > deadline {
            process.kill().unwrap();
            process.wait().unwrap();
            break None;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let output = reader.join().unwrap();
    if let Some(feeder) = feeder {
        feeder.join().unwrap();
    }
    let status = status?;
    assert!(status.success(), "{name}: the child process failed");

    let text = std::fs::read_to_string(root.join(format!("{name}.lines"))).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    if scenario.stdout {
        lines.push(format!(
            "stdout {} {:016x}",
            output.len(),
            common::fnv1a64(&output)
        ));
    } else {
        assert!(output.is_empty(), "{name}: output on standard output");
    }
    Some(lines)
}

fn parent() {
    let root = support::test_dir(env!("CARGO_TARGET_TMPDIR"), "stdio");
    scenario::write_inputs(&root.join("in"));
    let reference = scenario::read_reference();
    let scenarios = scenario::read_scenarios();
    let mut failures = Vec::new();
    let mut count = 0;
    for scenario in &scenarios {
        if scenario.stdin.is_none() && !scenario.stdout {
            continue;
        }
        let Some(expected) = scenario::expected(scenario, &reference) else {
            println!("{}: left out, see io-scenarios.txt", scenario.name);
            continue;
        };
        count += 1;
        let Some(lines) = run_child(scenario, &root) else {
            failures.push(format!("{}: does not return", scenario.name));
            continue;
        };
        if let Some(difference) = scenario::difference(scenario, &lines, &expected, SAME_LIBM) {
            failures.push(difference);
        }
    }
    if !failures.is_empty() {
        eprintln!(
            "{} of {count} scenarios differ from the reference:\n{}",
            failures.len(),
            failures.join("\n")
        );
        std::process::exit(1);
    }
    println!("{count} scenarios with standard input or output, same bytes compared: {SAME_LIBM}");
}
