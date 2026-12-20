/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! `rgogo` command-line encoder: the options, arguments and messages of
//! upstream's console front end.
//!
//! Ported from `main.c`.

mod options;
mod report;

use std::io::Write;
use std::process::ExitCode;

use rgogo_core::api::*;
use rgogo_io::Mpge;

use options::{Console, get_opt};
use report::Report;

/// Writes bytes to stderr as C's `fprintf(stderr, ...)` does: file names are
/// bytes, not necessarily UTF-8, and a failed write is ignored.
fn eprint_bytes(parts: &[&[u8]]) {
    let mut stderr = std::io::stderr().lock();
    for part in parts {
        let _ = stderr.write_all(part);
    }
}

/// Ported from `putCPUinfo()` in main.c.
fn put_cpu_info(console: &Console) {
    if console.silent {
        return;
    }

    let unit = Mpge::get_unit_states();
    if unit & MU_T_FAMILY4 != 0 {
        eprint!("family 4:");
    } else if unit & MU_T_FAMILY5 != 0 {
        eprint!("family 5:");
    } else if unit & MU_T_FAMILY6 != 0 {
        eprint!("family 6:");
    } else if unit & MU_T_FAMILY7 != 0 {
        eprint!("family 7(or over):");
    }

    eprint!("vendor ");
    if unit & MU_T_INTEL != 0 {
        eprintln!("Intel");
    } else if unit & MU_T_AMD != 0 {
        eprintln!("AMD");
    } else if unit & MU_T_CYRIX != 0 {
        eprintln!("Cyrix");
    } else if unit & MU_T_IDT != 0 {
        eprintln!("IDT");
    } else {
        eprintln!("unknown");
    }

    eprint!("extended instruction - ");
    for (bit, name) in [
        (MU_T_MMX, "MMX "),
        (MU_T_EMMX, "EMMX "),
        (MU_T_CMOV, "CMOV "),
        (MU_T_3DN, "3D Now! "),
        (MU_T_E3DN, "Ext. 3D Now! "),
        (MU_T_SSE, "SSE "),
        (MU_T_SSE2, "SSE2 "),
        (MU_T_CLFLUSH, "CLFLUSH "),
    ] {
        if unit & bit != 0 {
            eprint!("{name}");
        }
    }
    eprintln!();
}

/// Ported from `usage()` in main.c.
fn usage(console: &Console) {
    if console.silent {
        return;
    }
    eprint!(concat!(
        "USAGE\n",
        "gogo [options] input.wav [output.mp3]\n",
        "if input.wav is `stdin' then GOGO reads from stdin.\n",
        "-b [kbps]\tbitrate\n",
        "-m {{s/m/j}}\tencode mode(Stereo/Mono/Joint-stereo)\n",
        "-v [0-9]\tVBR quality\n",
        "-vb [min] [max]\tVBR bitrate range\n",
        "-nopsy\t\thigh speed encoding\n",
        "\t\tWITH psycho-acoustics different from `gogo2 -nopsy'!!\n",
        "\t\tThe quality is near to `gogo2 WITHOUT -nopsy option'\n",
        "-q [0-9]\tquality(0:high 9:fast)\n",
        "-a\t\tABR\n",
        "-silent\t\tdisable progress message\n",
        "-s [KHz]\tinput sampling rate\n",
        "-d [KHz]\toutput sampling rate\n",
        "-test [sec]\tgogo bench:see http://homepage1.nifty.com/herumi/bench.html\n",
    ));
}

/// Ported from `opening()` in main.c.
fn opening(console: &Console) {
    if !console.silent {
        let (_, version) = Mpge::get_version();
        eprint!(
            concat!(
                "GOGO-no-coda {} is a mp3 encoder based on lame 3.88,\n",
                "which is distributed under LGPL on http://www.mp3dev.org/mp3/ .\n",
                "See http://member.nifty.ne.jp/~pen/ ,\n",
                "    http://homepage1.nifty.com/herumi/gogo_e.html .\n",
            ),
            version
        );
    }
}

/// Ported from `getErrMsg()` in main.c.
fn get_err_msg(code: Meret) -> &'static str {
    match code {
        ME_NOERR | ME_EMPTYSTREAM => "no error",
        ME_PARAMERROR => "parameter error",
        ME_NOFPU => "FPU is not found",
        ME_INFILE_NOFOUND => "can't open input file",
        ME_OUTFILE_NOFOUND => "can't open output file",
        ME_FREQERROR => "illegal input sampling frequency",
        ME_BITRATEERROR | ME_BITRATE_ERR => "illegal output bitrate",
        ME_WAVETYPE_ERR => "illegal wave type",
        ME_CANNOT_SEEK => "can't seek",
        ME_HALTED => "halt",
        _ => "undefined error",
    }
}

/// Ported from `putConfig()` in main.c.
fn put_config(mpge: &Mpge, console: &Console) {
    put_cpu_info(console);

    if console.silent {
        return;
    }

    eprint!("enabled extended instruction - ");
    for (mode, name) in [
        (MG_USEMMX, "MMX "),
        (MG_USEEMMX, "EMMX "),
        (MG_USECMOV, "CMOV "),
        (MG_USE3DNOW, "3D Now! "),
        (MG_USEE3DNOW, "Ext. 3D Now! "),
        (MG_USESSE, "SSE "),
        (MG_USESSE2, "SSE2 "),
        (MG_CLFLUSH, "CLFLUSH "),
    ] {
        if mpge.get_configure(mode).is_some_and(|param| param != 0) {
            eprint!("{name}");
        }
    }
    eprintln!();

    if let Some(param) = mpge.get_configure(MG_OUTFREQ) {
        if param < 32000 {
            eprint!("MPEG 2 layer III ");
        } else {
            eprint!("MPEG 1 layer III ");
        }
    }

    if let Some(param) = mpge.get_configure(MG_ENCODEMODE) {
        let mode = match param as u32 {
            MC_MODE_MONO => "mono",
            MC_MODE_STEREO => "stereo",
            MC_MODE_JOINT => "j-stereo",
            MC_MODE_MSSTEREO => "m/s stereo",
            MC_MODE_DUALCHANNEL => "dual channel",
            _ => "undefined",
        };
        eprintln!("{mode}");
    }

    if let Some(param) = mpge.get_configure(MG_INPFREQ) {
        eprint!("inp sampling-freq={:.1}kHz ", param as f64 / 1000.0);
    }
    if let Some(param) = mpge.get_configure(MG_OUTFREQ) {
        eprint!("out sampling-freq={:.1}kHz ", param as f64 / 1000.0);
    }
    if let Some(param) = mpge.get_configure(MG_BITRATE) {
        eprintln!("bitrate={param}kbps");
    }

    eprint_bytes(&[
        b"input  file `",
        mpge.input_file_name(),
        b"'\noutput file `",
        mpge.output_file_name(),
        b"'\n",
    ]);
}

/// Ported from `main()` in main.c.
///
/// Upstream ends with `clkput()`, which prints the cycle counts of its
/// profiling macros; no code is built with them, so it prints nothing and is
/// left out. `MPGE_initializeWork()` cannot fail with `ME_NOFPU` here.
fn main() -> ExitCode {
    let args: Vec<Vec<u8>> = std::env::args_os().map(options::arg_bytes).collect();
    let mut mpge = Mpge::new();
    let mut console = Console::default();

    let get_opt_succeeded = 1 < args.len() && get_opt(&mut mpge, &mut console, &args);
    opening(&console);
    if !get_opt_succeeded {
        usage(&console);
        mpge.end_coder();
        return ExitCode::from(1);
    }

    let ret = mpge.detect_configure();
    if ret != ME_NOERR {
        if !console.silent {
            eprintln!("{}", get_err_msg(ret));
        }
        return ExitCode::from(1);
    }

    put_config(&mpge, &console);

    // report progress
    let report = Report::init(&mpge, console.silent);

    // Upstream encodes the whole track in one call wherever it has a timer
    // for the progress display (Linux and the Windows console build).
    let ret = mpge.process_track();
    if ret != ME_NOERR && !console.silent {
        eprintln!("{}", get_err_msg(ret));
    }

    let ret = mpge.close_coder();
    if ret != ME_NOERR && !console.silent {
        eprintln!("{}", get_err_msg(ret));
    }

    report.term();

    mpge.end_coder();
    ExitCode::SUCCESS
}
