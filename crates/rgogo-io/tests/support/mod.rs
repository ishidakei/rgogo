/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 *   Ported to Rust by Kei Ishida in 2026.
 */

//! Test support shared by the test suites that drive `rgogo_io::Mpge` the way
//! upstream's console encoder (`main.c`) drives gogo.dll: the options of its
//! table `optTblDLL` mapped to `MPGE_setConfigure()`, and the calls around an
//! encoding. Other crates' tests can include this file by path.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use rgogo_io::api::*;
use rgogo_io::{Input, Mpge, Output};

/// The argument types of main.c's option table.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arg {
    /// `tNONE`: no argument; the parameter is TRUE.
    None,
    /// `tINT`: an integer.
    Int,
    /// `tX1000`: `(int)(value * 1000 + 0.5)`, for frequencies in kHz.
    X1000,
    /// `tBOOL`: `on` or `off`.
    Bool,
    /// `tM`: an encoding mode.
    Mode,
    /// `tEMP`: an emphasis.
    Emphasis,
    /// `tRIF`: a RIFF output format.
    Riff,
}

/// `optTblDLL` of main.c, without the options that take a string
/// (`-o`) or exist on other platforms only (`-priority`, `-altivec`).
const OPT_TBL_DLL: &[(&str, [Arg; 2], u32)] = &[
    ("m", [Arg::Mode, Arg::None], MC_ENCODEMODE),
    ("b", [Arg::Int, Arg::None], MC_BITRATE),
    ("s", [Arg::X1000, Arg::None], MC_INPFREQ),
    ("d", [Arg::X1000, Arg::None], MC_OUTFREQ),
    ("emp", [Arg::Emphasis, Arg::None], MC_EMPHASIS),
    ("mmx", [Arg::Bool, Arg::None], MC_USEMMX),
    ("3dn", [Arg::Bool, Arg::None], MC_USE3DNOW),
    ("sse", [Arg::Bool, Arg::None], MC_USESSE),
    ("kni", [Arg::Bool, Arg::None], MC_USESSE),
    ("e3dn", [Arg::Bool, Arg::None], MC_USEE3DNOW),
    ("cmov", [Arg::Bool, Arg::None], MC_USECMOV),
    ("emmx", [Arg::Bool, Arg::None], MC_USEEMMX),
    ("sse2", [Arg::Bool, Arg::None], MC_USESSE2),
    ("lpf", [Arg::Bool, Arg::None], MC_USELPF16),
    ("th", [Arg::Int, Arg::Int], MC_MSTHRESHOLD),
    ("i", [Arg::None, Arg::None], MC_VERIFY),
    ("cpu", [Arg::Int, Arg::None], MC_CPU),
    ("spc1", [Arg::None, Arg::None], MC_USESPC1),
    ("spc2", [Arg::None, Arg::None], MC_USESPC2),
    ("v", [Arg::Int, Arg::None], MC_VBR),
    ("vb", [Arg::Int, Arg::Int], MC_VBRBITRATE),
    ("offset", [Arg::Int, Arg::None], MC_STARTOFFSET),
    ("8bit", [Arg::None, Arg::None], MC_8BIT_PCM),
    ("mono", [Arg::None, Arg::None], MC_MONO_PCM),
    ("tos", [Arg::None, Arg::None], MC_TOWNS_SND),
    ("nopsy", [Arg::None, Arg::None], MC_USEPSY),
    ("riff", [Arg::Riff, Arg::None], MC_OUTPUT_FORMAT),
    ("q", [Arg::Int, Arg::None], MC_ENCODE_QUALITY),
    ("a", [Arg::None, Arg::None], MC_ABR),
    ("lametag", [Arg::Bool, Arg::None], MC_WRITELAMETAG),
    ("vbrtag", [Arg::Bool, Arg::None], MC_WRITEVBRTAG),
];

/// One argument through its type function: `Ok(Some(value))` continues with
/// the next argument, `Ok(None)` is `tNONE` (the option takes no further
/// argument), `Err` an argument the type refuses.
fn parse_arg(kind: Arg, arg: &str) -> Result<Option<u32>, ()> {
    let pick = |table: &[(&str, u32)]| {
        table
            .iter()
            .find(|(name, _)| *name == arg)
            .map(|&(_, value)| Some(value))
            .ok_or(())
    };
    match kind {
        Arg::None => Ok(None),
        Arg::Int => arg.parse::<i32>().map(|v| Some(v as u32)).map_err(|_| ()),
        Arg::X1000 => arg
            .parse::<f64>()
            .map(|v| Some((v * 1000.0 + 0.5) as u32))
            .map_err(|_| ()),
        Arg::Bool => pick(&[("on", 1), ("off", 0)]),
        Arg::Mode => pick(&[
            ("m", MC_MODE_MONO),
            ("s", MC_MODE_STEREO),
            ("j", MC_MODE_JOINT),
            ("f", MC_MODE_MSSTEREO),
            ("d", MC_MODE_DUALCHANNEL),
        ]),
        Arg::Emphasis => pick(&[
            ("n", MC_EMP_NONE),
            ("5", MC_EMP_5015MS),
            ("c", MC_EMP_CCITT),
        ]),
        Arg::Riff => pick(&[("wave", MC_OUTPUT_RIFF_WAVE), ("rmp", MC_OUTPUT_RIFF_RMP)]),
    }
}

/// Applies options of upstream's console encoder that map to
/// `MPGE_setConfigure()`, as `getOpt()` and `getOpt1()` of main.c do: both
/// parameters start as TRUE, each type function of the option takes one
/// argument until one of them is `tNONE`, and `-nopsy` is inverted.
pub fn set_options(mpge: &mut Mpge, opts: &[String]) -> Result<(), String> {
    let mut at = 0;
    while at < opts.len() {
        let opt = &opts[at];
        let Some(&(_, types, mode)) = opt
            .strip_prefix('-')
            .and_then(|name| OPT_TBL_DLL.iter().find(|(n, _, _)| *n == name))
        else {
            return Err(format!("opt err[{opt}]"));
        };
        at += 1;
        let mut para = [1u32, 1u32];
        for (i, &kind) in types.iter().enumerate() {
            if at >= opts.len() {
                break;
            }
            match parse_arg(kind, &opts[at]) {
                Ok(Some(value)) => {
                    para[i] = value;
                    at += 1;
                }
                Ok(None) => break,
                Err(()) => return Err(format!("opt err[{opt}]")),
            }
        }
        if mode == MC_USEPSY {
            para[0] = (para[0] == 0) as u32;
        }
        if mpge.set_configure(mode, para[0], para[1]) != ME_NOERR {
            return Err(format!("opt err[{opt}]"));
        }
    }
    Ok(())
}

/// A new session that encodes the same bytes as upstream's C-only build:
/// rgogo's one intended difference, the transition band of the lowpass
/// (`MC_FOLDFIX`, on by default), is switched off, and so is every
/// instruction-set extension, which leaves the scalar code.
pub fn upstream_bytes() -> Mpge {
    let mut mpge = Mpge::new();
    assert_eq!(mpge.set_configure(MC_FOLDFIX, 0, 0), ME_NOERR);
    for key in [
        MC_USEMMX,
        MC_USEEMMX,
        MC_USECMOV,
        MC_USE3DNOW,
        MC_USEE3DNOW,
        MC_USESSE,
        MC_USESSE2,
    ] {
        assert_eq!(mpge.set_configure(key, 0, 0), ME_NOERR);
    }
    mpge
}

/// The bytes of a path as a caller's API would pass the file name.
pub fn name_of(path: &Path) -> Vec<u8> {
    path.to_str().expect("UTF-8 path").as_bytes().to_vec()
}

/// `MC_INPUTFILE` with `MC_INPDEV_FILE`.
pub fn input_file(path: &Path) -> Input {
    Input::File {
        path: path.to_path_buf(),
        name: name_of(path),
    }
}

/// `MC_OUTPUTFILE` with `MC_OUTDEV_FILE`.
pub fn output_file(path: &Path) -> Output {
    Output::File {
        path: path.to_path_buf(),
        name: name_of(path),
    }
}

/// The calls of main.c after the options: `MPGE_detectConfigure()`, the
/// encoding (`MPGE_processTrack()`, or `MPGE_processFrame()` until the end
/// of the stream), `MPGE_closeCoder()` and `MPGE_endCoder()`. Returns the
/// first return code that is an error, like the message main.c prints.
pub fn run(mpge: &mut Mpge, track: bool) -> Meret {
    let ret = mpge.detect_configure();
    if ret != ME_NOERR {
        return ret;
    }
    let mut result = ME_NOERR;
    if track {
        result = mpge.process_track();
    } else {
        loop {
            match mpge.process_frame() {
                ME_NOERR => {}
                ME_EMPTYSTREAM => break,
                other => {
                    result = other;
                    break;
                }
            }
        }
    }
    let ret = mpge.close_coder();
    if result == ME_NOERR {
        result = ret;
    }
    mpge.end_coder();
    result
}

/// Encodes the file `input` to the file `output` with the options of a
/// case, on `threads` threads (`-cpu`), as upstream's console encoder does.
pub fn encode_file(
    opts: &[String],
    input: &Path,
    output: &Path,
    threads: u32,
    track: bool,
) -> Meret {
    let mut mpge = upstream_bytes();
    assert_eq!(mpge.set_configure(MC_CPU, threads, 0), ME_NOERR);
    set_options(&mut mpge, opts).expect("options");
    assert_eq!(mpge.set_input(input_file(input)), ME_NOERR);
    assert_eq!(mpge.set_output(output_file(output)), ME_NOERR);
    run(&mut mpge, track)
}

/// A directory for the files of one test, under the directory Cargo gives
/// integration tests (`CARGO_TARGET_TMPDIR`, passed in by the test because
/// only its crate sees that variable); emptied first.
pub fn test_dir(target_tmpdir: &str, test: &str) -> PathBuf {
    let dir = Path::new(target_tmpdir).join(test);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("test directory");
    dir
}
