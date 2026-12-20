/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The progress display.
//!
//! Ported from the report functions of `main.c`. Upstream has one variant
//! per timer: an interval timer with a signal handler on Linux
//! (`USE_ITIMER`), which writes to stderr and, as it does not look at
//! `-silent`, still writes the last line with that option; and a thread on
//! Windows (`USE_TTIMER`), which writes to stdout and nothing with
//! `-silent`. Both display every 200 milliseconds. Here a thread does the
//! timing on every platform, since the standard library has no interval
//! timer, and the rest follows upstream's variant for the platform.

use std::io::Write;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rgogo_core::api::*;
use rgogo_core::encoder::Progress;
use rgogo_io::Mpge;

/// The display period.
const PERIOD: Duration = Duration::from_millis(200);

/// Ported from `write_time_C()` in main.c.
fn format_time(
    elapsed_sec: u64,
    elapsed_usec: u32,
    frame_num: u32,
    tot_frame: u32,
    sps: u32,
    spf: u32,
) -> String {
    let dclock = (elapsed_sec as f64 + elapsed_usec as f64 * 0.000001).max(0.001);
    let total_sec = if frame_num > 0 {
        dclock * tot_frame as f64 / frame_num as f64
    } else {
        dclock
    };
    let frame_per = if tot_frame > 0 {
        100.0 * frame_num as f64 / tot_frame as f64
    } else {
        0.0
    };

    let mut t = (total_sec * 100.0) as i32;
    let ms = t % 100;
    t /= 100;
    let s = t % 60;
    t /= 60;
    let m = t % 60;
    t /= 60;
    let h = t;

    let mut t = ((total_sec - dclock) * 100.0) as i32;
    let ems = t % 100;
    t /= 100;
    let es = t % 60;
    t /= 60;
    let em = t % 60;
    t /= 60;
    let eh = t;

    let speed = if dclock > 0.0 {
        (frame_num as f64 * spf as f64) / (sps as f64 * dclock)
    } else {
        0.0
    };
    // The counts are unsigned, and upstream prints them with %d.
    format!(
        "{{{:7}/{:7}}} {:4.1}% ({:6.2}x)  re:[{:02}:{:02}:{:02}.{:02}] to:[{:02}:{:02}:{:02}.{:02}]\r",
        frame_num as i32, tot_frame as i32, frame_per, speed, eh, em, es, ems, h, m, s, ms
    )
}

/// The statics of the report functions.
struct Display {
    silent: bool,
    progress: Progress,
    start: Instant,
    totalframes: u32,
    freq_hz: u32,
    samples_per_frame: u32,
}

impl Display {
    /// Ported from `reportDsp()` in main.c, as the timer calls it.
    fn dsp(&mut self) {
        if cfg!(windows) && self.silent {
            return;
        }

        let frame_num = self.progress.frame() as u32;
        if self.totalframes < frame_num {
            self.totalframes = self.progress.count_frame() as u32;
        }
        let elapsed = self.start.elapsed();
        // clock() counts milliseconds on Windows.
        let usec = if cfg!(windows) {
            elapsed.subsec_millis() * 1000
        } else {
            elapsed.subsec_micros()
        };
        let line = format_time(
            elapsed.as_secs(),
            usec,
            frame_num,
            self.totalframes,
            self.freq_hz,
            self.samples_per_frame,
        );
        if cfg!(windows) {
            let mut stdout = std::io::stdout().lock();
            let _ = stdout.write_all(line.as_bytes());
            let _ = stdout.flush();
        } else {
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
    }
}

/// The running progress display.
pub struct Report {
    display: Option<Display>,
    timer: Option<(Sender<()>, JoinHandle<Display>)>,
}

impl Report {
    /// Ported from `reportInit()` in main.c.
    pub fn init(mpge: &Mpge, silent: bool) -> Self {
        let display = Display {
            silent,
            progress: mpge.encoder().shared().progress(),
            start: Instant::now(),
            totalframes: 0,
            freq_hz: mpge.get_configure(MG_OUTFREQ).unwrap_or(0) as u32,
            samples_per_frame: mpge.get_configure(MG_NUM_OF_SAMPLES).unwrap_or(0) as u32,
        };
        // Upstream's Linux variant starts no timer with -silent; its Windows
        // variant always starts the thread, which then displays nothing.
        if silent {
            return Self {
                display: Some(display),
                timer: None,
            };
        }

        let (stop, stopped) = mpsc::channel();
        let timer = std::thread::spawn(move || {
            let mut display = display;
            while stopped.recv_timeout(PERIOD) == Err(RecvTimeoutError::Timeout) {
                display.dsp();
            }
            display
        });
        Self {
            display: None,
            timer: Some((stop, timer)),
        }
    }

    /// Ported from `reportTerm()` in main.c.
    pub fn term(mut self) {
        if let Some((stop, timer)) = self.timer.take() {
            let _ = stop.send(());
            self.display = timer.join().ok();
        }
        if let Some(display) = &mut self.display {
            display.dsp();
        }
        eprintln!();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_line() {
        assert_eq!(
            format_time(2, 500000, 100, 400, 44100, 1152),
            "{    100/    400} 25.0% (  1.04x)  re:[00:00:07.50] to:[00:00:10.00]\r"
        );
        // before the first frame the total time is the elapsed time
        assert_eq!(
            format_time(0, 0, 0, 0, 44100, 1152),
            "{      0/      0}  0.0% (  0.00x)  re:[00:00:00.00] to:[00:00:00.00]\r"
        );
        assert_eq!(
            format_time(3725, 0, 50, 50, 44100, 1152),
            "{     50/     50} 100.0% (  0.00x)  re:[00:00:00.00] to:[01:02:05.00]\r"
        );
    }
}
