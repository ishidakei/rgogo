/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The command line: option tables, argument types, file names.
//!
//! Ported from `main.c`.
//!
//! Arguments are handled as bytes, as upstream handles C strings. On Unix
//! they are the bytes the program was given. On Windows upstream gets them
//! in the ANSI code page and Rust gets Unicode, so there they are UTF-8,
//! and the length limits count UTF-8 bytes.

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;

use rgogo_core::api::*;
use rgogo_io::{Input, Mpge, Output, UserInput, init_bench_input, init_bench_output};

use crate::eprint_bytes;

#[cfg(windows)]
const MAX_FILE_LEN: usize = 260;
#[cfg(not(windows))]
const MAX_FILE_LEN: usize = 256;

/// The settings of the console front end itself (upstream's statics
/// `silent`, `debug`, `libsnd`, `bench`, `bench_sec`).
#[derive(Default)]
pub struct Console {
    pub silent: bool,
    pub debug: bool,
    pub libsnd: bool,
    pub bench: bool,
    pub bench_sec: i32,
}

#[cfg(unix)]
pub fn arg_bytes(arg: OsString) -> Vec<u8> {
    use std::os::unix::ffi::OsStringExt;
    arg.into_vec()
}

#[cfg(not(unix))]
pub fn arg_bytes(arg: OsString) -> Vec<u8> {
    arg.to_string_lossy().into_owned().into_bytes()
}

#[cfg(unix)]
fn path_of(name: &[u8]) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(std::ffi::OsStr::from_bytes(name))
}

#[cfg(not(unix))]
fn path_of(name: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(name).into_owned())
}

/// Replaces the file name at the end of `fname` with the name the directory
/// holds for it. `false`: there is no such file.
///
/// Ported from `convertToLongFileName()` in main.c, which does this with
/// `FindFirstFile()` on Windows and nothing elsewhere. The standard library
/// has no such call: the file must exist, and its name is taken from the
/// directory listing when one differs only in case. Unlike upstream, an 8.3
/// short name is not replaced by the long one and a wildcard is not expanded.
#[cfg(windows)]
fn convert_to_long_file_name(fname: &mut Vec<u8>, max_len: usize) -> bool {
    let path = path_of(fname);
    if std::fs::metadata(&path).is_err() {
        return false;
    }

    // for drive
    let mut i = if fname.get(1) == Some(&b':') { 2 } else { 0 };
    let mut dir_len = i;
    while i < fname.len() {
        if fname[i] == b'\\' || fname[i] == b'/' {
            dir_len = i + 1;
        }
        i += 1;
    }
    let typed = String::from_utf8_lossy(&fname[dir_len..]).to_lowercase();
    let dir = if dir_len == 0 {
        PathBuf::from(".")
    } else {
        path_of(&fname[..dir_len])
    };
    let listed = std::fs::read_dir(dir).ok().and_then(|entries| {
        entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .find(|name| name.to_lowercase() == typed)
    });
    if let Some(name) = listed {
        if dir_len + name.len() >= max_len {
            return false;
        }
        fname.truncate(dir_len);
        fname.extend_from_slice(name.as_bytes());
    }
    true
}

#[cfg(not(windows))]
fn convert_to_long_file_name(_fname: &mut Vec<u8>, _max_len: usize) -> bool {
    true
}

/// Changes the suffix of `src` to mp3.
///
/// Ported from `changeSuffix()` in main.c.
fn change_suffix(src: &[u8], max_len: usize) -> Option<Vec<u8>> {
    let len = src.len();
    if len >= max_len {
        return None;
    }
    let mut dest = src.to_vec();
    // if the len of suffix < 4 then replace it with "mp3"
    for i in 0..len.min(4) {
        let p = len - 1 - i;
        if dest[p] == b'\\' || dest[p] == b'/' {
            break; // no suffix
        }
        if dest[p] == b'.' {
            dest.truncate(p);
            break;
        }
    }
    if dest.len() + 4 >= max_len {
        return None;
    }
    dest.extend_from_slice(b".mp3");
    Some(dest)
}

/// C's `isspace()` in the "C" locale.
fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// `strtol(arg, &endptr, 10)` followed by upstream's `if (*endptr) error`.
/// `long` has 32 bits in upstream's Windows builds and in the reference
/// build, so the value saturates there.
fn strtol_whole(arg: &[u8]) -> Option<i32> {
    let mut i = 0;
    while i < arg.len() && is_space(arg[i]) {
        i += 1;
    }
    let negative = arg.get(i) == Some(&b'-');
    if matches!(arg.get(i), Some(b'+' | b'-')) {
        i += 1;
    }
    let digits = &arg[i..];
    if digits.is_empty() {
        // No conversion leaves endptr at the start: only "" passes.
        return arg.is_empty().then_some(0);
    }
    if !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut value: i64 = 0;
    for &digit in digits {
        value = (value * 10 + (digit - b'0') as i64).min(1 << 40);
    }
    if negative {
        value = -value;
    }
    Some(value.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
}

/// `strtod(arg, &endptr)` followed by upstream's `if (*endptr) error`.
/// Hexadecimal floats, which `strtod()` also reads, are not accepted.
fn strtod_whole(arg: &[u8]) -> Option<f64> {
    if arg.is_empty() {
        // No conversion leaves endptr at the start, which is the end.
        return Some(0.0);
    }
    let text = std::str::from_utf8(arg).ok()?;
    let text = text.trim_start_matches(|c: char| c.is_ascii() && is_space(c as u8));
    text.parse().ok()
}

/// The argument types of the option tables (`tNONE`, `tINT`, ...).
#[derive(Clone, Copy)]
enum Type {
    /// no option argument
    None,
    /// integer
    Int,
    /// (int)(float_para * 1000 + 0.5)
    X1000,
    /// on/off
    Bool,
    /// pointer of string
    Ptr,
    /// selection of the encode mode
    M,
    /// selection of the emphasis
    Emp,
    /// selection of the RIFF output format
    Rif,
    /// selection of the thread priority
    #[cfg(windows)]
    Pri,
}

/// What reading one argument came to: upstream's return values 0, 1 and -1.
enum Used {
    /// stop, no error: the argument was not consumed
    Stop,
    /// continue: the argument was consumed
    Continue,
    /// stop, error
    Error,
}

fn select(para: &mut u32, arg: &[u8], table: &[(&str, u32)]) -> Used {
    match table.iter().find(|(cmd, _)| cmd.as_bytes() == arg) {
        Some(&(_, value)) => {
            *para = value;
            Used::Continue
        }
        None => Used::Error,
    }
}

/// Ported from `tNONE()`, `tINT()`, `tX1000()`, `tBOOL()`, `tPTR()`, `tM()`,
/// `tEMP()`, `tRIF()` and `tPRI()` in main.c.
fn convert(ty: Type, para: &mut u32, arg: &[u8]) -> Used {
    match ty {
        Type::None => {
            *para = 1;
            Used::Stop
        }
        Type::Int => match strtol_whole(arg) {
            Some(value) => {
                *para = value as u32;
                Used::Continue
            }
            None => Used::Error,
        },
        Type::X1000 => match strtod_whole(arg) {
            Some(value) => {
                // C converts the double to `unsigned long` through a 64-bit
                // integer.
                *para = (value * 1000.0 + 0.5) as i64 as u32;
                Used::Continue
            }
            None => Used::Error,
        },
        Type::Bool => select(para, arg, &[("on", 1), ("off", 0)]),
        Type::Ptr => {
            // The pointer goes to keys the encoder rejects (`-o`, `-lang`),
            // so its value is never looked at.
            *para = 0;
            Used::Continue
        }
        Type::M => select(
            para,
            arg,
            &[
                ("m", MC_MODE_MONO),
                ("s", MC_MODE_STEREO),
                ("j", MC_MODE_JOINT),
                ("f", MC_MODE_MSSTEREO),
                ("d", MC_MODE_DUALCHANNEL),
            ],
        ),
        Type::Emp => select(
            para,
            arg,
            &[
                ("n", MC_EMP_NONE),
                ("5", MC_EMP_5015MS),
                ("c", MC_EMP_CCITT),
            ],
        ),
        Type::Rif => select(
            para,
            arg,
            &[("wave", MC_OUTPUT_RIFF_WAVE), ("rmp", MC_OUTPUT_RIFF_RMP)],
        ),
        // THREAD_PRIORITY_TIME_CRITICAL, _HIGHEST, _NORMAL, _BELOW_NORMAL
        // and _IDLE of winbase.h.
        #[cfg(windows)]
        Type::Pri => select(
            para,
            arg,
            &[
                ("highest", 15),
                ("high", 2),
                ("normal", 0),
                ("low", -1i32 as u32),
                ("lowest", -15i32 as u32),
            ],
        ),
    }
}

struct Opt {
    name: &'static str,
    types: [Type; 2],
    /// != 0
    mode: u32,
}

const fn opt(name: &'static str, first: Type, second: Type, mode: u32) -> Opt {
    Opt {
        name,
        types: [first, second],
        mode,
    }
}

const CON_DEBUG: u32 = 1;
const CON_SILENT: u32 = 2;
const CON_TEST: u32 = 3;
const CON_DELETE: u32 = 4;
const CON_LANG: u32 = 5;
const CON_LIBSND: u32 = 6;

/// table of options for only console
const OPT_TBL_CON: &[Opt] = &[
    opt("debug", Type::None, Type::None, CON_DEBUG),
    opt("silent", Type::None, Type::None, CON_SILENT),
    opt("test", Type::Int, Type::None, CON_TEST),
    opt("delete", Type::None, Type::None, CON_DELETE),
    opt("lang", Type::Ptr, Type::None, CON_LANG),
    opt("libsnd", Type::None, Type::None, CON_LIBSND),
];

/// table of options for GOGO-API
const OPT_TBL_DLL: &[Opt] = &[
    opt("m", Type::M, Type::None, MC_ENCODEMODE),
    opt("b", Type::Int, Type::None, MC_BITRATE),
    opt("s", Type::X1000, Type::None, MC_INPFREQ),
    opt("d", Type::X1000, Type::None, MC_OUTFREQ),
    opt("emp", Type::Emp, Type::None, MC_EMPHASIS),
    opt("mmx", Type::Bool, Type::None, MC_USEMMX),
    opt("3dn", Type::Bool, Type::None, MC_USE3DNOW),
    opt("sse", Type::Bool, Type::None, MC_USESSE),
    opt("kni", Type::Bool, Type::None, MC_USESSE),
    opt("e3dn", Type::Bool, Type::None, MC_USEE3DNOW),
    opt("cmov", Type::Bool, Type::None, MC_USECMOV),
    opt("emmx", Type::Bool, Type::None, MC_USEEMMX),
    opt("sse2", Type::Bool, Type::None, MC_USESSE2),
    opt("lpf", Type::Bool, Type::None, MC_USELPF16),
    opt("th", Type::Int, Type::Int, MC_MSTHRESHOLD),
    opt("i", Type::None, Type::None, MC_VERIFY),
    opt("cpu", Type::Int, Type::None, MC_CPU),
    #[cfg(windows)]
    opt("priority", Type::Pri, Type::None, MC_THREAD_PRIORITY),
    opt("spc1", Type::None, Type::None, MC_USESPC1),
    opt("spc2", Type::None, Type::None, MC_USESPC2),
    opt("v", Type::Int, Type::None, MC_VBR),
    opt("vb", Type::Int, Type::Int, MC_VBRBITRATE),
    opt("offset", Type::Int, Type::None, MC_STARTOFFSET),
    opt("8bit", Type::None, Type::None, MC_8BIT_PCM),
    opt("mono", Type::None, Type::None, MC_MONO_PCM),
    opt("tos", Type::None, Type::None, MC_TOWNS_SND),
    opt("o", Type::Ptr, Type::None, MC_OUTPUTDIR),
    opt("nopsy", Type::None, Type::None, MC_USEPSY),
    opt("riff", Type::Rif, Type::None, MC_OUTPUT_FORMAT),
    opt("q", Type::Int, Type::None, MC_ENCODE_QUALITY),
    opt("a", Type::None, Type::None, MC_ABR),
    opt("lametag", Type::Bool, Type::None, MC_WRITELAMETAG),
    opt("vbrtag", Type::Bool, Type::None, MC_WRITEVBRTAG),
    // Not in upstream: the switches of what only rgogo has. `-foldfix off`
    // together with `-avx2 off` gives the output of upstream's console
    // encoder on the same CPU.
    opt("foldfix", Type::Bool, Type::None, MC_FOLDFIX),
    opt("avx2", Type::Bool, Type::None, MC_USEAVX2),
    opt("avx512", Type::Bool, Type::None, MC_USEAVX512),
];

/// Ported from `setConsoleOpt()` in main.c. `false`: error.
fn set_console_opt(console: &mut Console, mode: u32, para: &[u32; 2]) -> bool {
    match mode {
        CON_DEBUG => console.debug = true,
        CON_SILENT => console.silent = true,
        CON_LIBSND => console.libsnd = true,
        CON_TEST => {
            console.bench = true;
            console.bench_sec = para[0] as i32;
        }
        // CON_LANG, CON_DELETE
        _ => {
            if !console.silent {
                eprintln!("not supported");
            }
            return false;
        }
    }
    true
}

/// Looks the option `args[0]` up in a table and reads its arguments, of
/// which there may be fewer than the option takes: the parameters it does
/// not reach stay TRUE.
///
/// Returns the mode and the number of used args, or `None` for an unknown
/// option or a bad argument.
///
/// Ported from `getOpt1()` in main.c.
fn get_opt1(tbl: &[Opt], args: &[Vec<u8>], para: &mut [u32; 2]) -> Option<(u32, usize)> {
    // search option in table
    let found = tbl
        .iter()
        .find(|opt| opt.name.as_bytes() == &args[0][1..])?;
    let args = &args[1..];

    *para = [1, 1];
    let num = args.len().min(2);

    let mut i = 0;
    while i < num {
        match convert(found.types[i], &mut para[i], &args[i]) {
            Used::Stop => break,
            Used::Continue => {}
            Used::Error => return None,
        }
        i += 1;
    }
    Some((found.mode, i + 1))
}

/// Reads the command line into the encoder's settings. `false`: error.
///
/// Ported from `getOpt()` in main.c.
pub fn get_opt(mpge: &mut Mpge, console: &mut Console, args: &[Vec<u8>]) -> bool {
    let mut in_ptr: Option<&[u8]> = None;
    let mut out_ptr: Option<&[u8]> = None;
    let mut args = &args[1..];

    while let Some(arg) = args.first() {
        if arg.first() == Some(&b'-') {
            let mut para = [0u32; 2];

            // for MPGE_setConfigure
            if let Some((mode, used)) = get_opt1(OPT_TBL_DLL, args, &mut para) {
                // converse(special case)
                if mode == MC_USEPSY {
                    para[0] = (para[0] == 0) as u32;
                }

                if mpge.set_configure(mode, para[0], para[1]) != ME_NOERR {
                    return opt_err(console, arg);
                }

                args = &args[used..];
                continue;
            }

            // for console option
            if let Some((mode, used)) = get_opt1(OPT_TBL_CON, args, &mut para) {
                if !set_console_opt(console, mode, &para) {
                    return opt_err(console, arg);
                }
                args = &args[used..];
                continue;
            }
            return opt_err(console, arg);
        } else if in_ptr.is_none() {
            in_ptr = Some(arg);
        } else if out_ptr.is_none() {
            out_ptr = Some(arg);
        } else {
            return opt_err(console, arg);
        }
        args = &args[1..];
    }

    if console.bench {
        // stereo, 44100Hz, 16bit PCM
        let size = (44100 * 2 * 2i32).wrapping_mul(console.bench_sec) as u32;
        // Upstream ignores the results of these calls as well.
        let mut user_in = UserInput {
            func: None,
            size,
            bits: 16,
            freq: 44100,
            channels: 2,
        };
        init_bench_input(&mut user_in);
        mpge.set_input(Input::UserFunc(user_in));
        mpge.set_output(Output::UserFunc {
            func: Some(init_bench_output()),
            with_vbr_tag: false,
        });
        if !console.silent {
            println!("test time {}sec", console.bench_sec);
        }
    } else {
        let Some(in_ptr) = in_ptr else {
            return false;
        };
        if in_ptr.len() >= MAX_FILE_LEN {
            return false;
        }
        let mut in_name = in_ptr.to_vec();
        if in_name != b"stdin" {
            if !convert_to_long_file_name(&mut in_name, MAX_FILE_LEN) {
                return false;
            }
            let path = path_of(&in_name);
            let name = in_name.clone();
            if console.libsnd {
                mpge.set_input(Input::LibSnd { path, name });
            } else {
                mpge.set_input(Input::File { path, name });
            }
        } else if console.libsnd {
            mpge.set_input(Input::LibSnd {
                path: PathBuf::from("-"),
                name: b"-".to_vec(),
            });
        } else {
            mpge.set_input(Input::Stdin);
        }

        let out_name = match out_ptr {
            None => match change_suffix(&in_name, MAX_FILE_LEN) {
                Some(name) => name,
                None => return false,
            },
            Some(out_ptr) => {
                if out_ptr.len() >= MAX_FILE_LEN {
                    return false;
                }
                out_ptr.to_vec()
            }
        };
        if out_name != b"stdout" {
            mpge.set_output(Output::File {
                path: path_of(&out_name),
                name: out_name.clone(),
            });
        } else {
            mpge.set_output(Output::Stdout);
        }
        if !console.silent {
            let mut stdout = std::io::stdout().lock();
            let _ = stdout.write_all(b"encode ");
            let _ = stdout.write_all(&in_name);
            let _ = stdout.write_all(b" to ");
            let _ = stdout.write_all(&out_name);
            let _ = stdout.write_all(b"\n");
        }
    }

    true
}

/// The `OPT_ERR` exit of `getOpt()`.
fn opt_err(console: &Console, arg: &[u8]) -> bool {
    if !console.silent {
        eprint_bytes(&[b"opt err[", arg, b"]\n"]);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix() {
        let change = |src: &str| change_suffix(src.as_bytes(), 256).map(String::from_utf8);
        assert_eq!(change("a.wav"), Some(Ok("a.mp3".to_string())));
        assert_eq!(change("dir/a.wav"), Some(Ok("dir/a.mp3".to_string())));
        assert_eq!(change("a"), Some(Ok("a.mp3".to_string())));
        assert_eq!(change("a.b/c"), Some(Ok("a.b/c.mp3".to_string())));
        // only the last four characters are searched for the dot
        assert_eq!(change("a.aiff"), Some(Ok("a.aiff.mp3".to_string())));
        assert_eq!(change("a.snd"), Some(Ok("a.mp3".to_string())));
        assert_eq!(change(""), Some(Ok(".mp3".to_string())));
        assert_eq!(change_suffix(&[b'a'; 256], 256), None);
        assert_eq!(change_suffix(&[b'a'; 252], 256), None);
        assert!(change_suffix(&[b'a'; 251], 256).is_some());
    }

    #[test]
    fn integers() {
        assert_eq!(strtol_whole(b"128"), Some(128));
        assert_eq!(strtol_whole(b" -5"), Some(-5));
        assert_eq!(strtol_whole(b"+7"), Some(7));
        assert_eq!(strtol_whole(b""), Some(0));
        assert_eq!(strtol_whole(b" "), None);
        assert_eq!(strtol_whole(b"-"), None);
        assert_eq!(strtol_whole(b"12a"), None);
        assert_eq!(strtol_whole(b"1.5"), None);
        assert_eq!(strtol_whole(b"99999999999"), Some(i32::MAX));
        assert_eq!(strtol_whole(b"-99999999999"), Some(i32::MIN));
    }

    #[test]
    fn floats() {
        assert_eq!(strtod_whole(b"44.1"), Some(44.1));
        assert_eq!(strtod_whole(b" 8"), Some(8.0));
        assert_eq!(strtod_whole(b""), Some(0.0));
        assert_eq!(strtod_whole(b"44.1k"), None);
        assert_eq!(strtod_whole(b"."), None);

        let mut para = 0;
        assert!(matches!(
            convert(Type::X1000, &mut para, b"44.1"),
            Used::Continue
        ));
        assert_eq!(para, 44100);
        assert!(matches!(
            convert(Type::X1000, &mut para, b"22.05"),
            Used::Continue
        ));
        assert_eq!(para, 22050);
    }

    fn args(list: &[&str]) -> Vec<Vec<u8>> {
        list.iter().map(|arg| arg.as_bytes().to_vec()).collect()
    }

    #[test]
    fn option_arguments() {
        let mut para = [0; 2];
        // one argument
        let got = get_opt1(OPT_TBL_DLL, &args(&["-b", "128", "in.wav"]), &mut para);
        assert_eq!(got, Some((MC_BITRATE, 2)));
        assert_eq!(para, [128, 1]);
        // two arguments
        let got = get_opt1(
            OPT_TBL_DLL,
            &args(&["-vb", "64", "192", "in.wav"]),
            &mut para,
        );
        assert_eq!(got, Some((MC_VBRBITRATE, 3)));
        assert_eq!(para, [64, 192]);
        // no argument
        let got = get_opt1(OPT_TBL_DLL, &args(&["-a", "in.wav"]), &mut para);
        assert_eq!(got, Some((MC_ABR, 1)));
        assert_eq!(para, [1, 1]);
        // arguments missing at the end of the command line stay TRUE
        let got = get_opt1(OPT_TBL_DLL, &args(&["-b"]), &mut para);
        assert_eq!(got, Some((MC_BITRATE, 1)));
        assert_eq!(para, [1, 1]);
        let got = get_opt1(OPT_TBL_DLL, &args(&["-vb", "64"]), &mut para);
        assert_eq!(got, Some((MC_VBRBITRATE, 2)));
        assert_eq!(para, [64, 1]);
        // bad argument, unknown option
        assert_eq!(get_opt1(OPT_TBL_DLL, &args(&["-b", "x"]), &mut para), None);
        assert_eq!(get_opt1(OPT_TBL_DLL, &args(&["-m", "x"]), &mut para), None);
        assert_eq!(get_opt1(OPT_TBL_DLL, &args(&["-zzz"]), &mut para), None);
        assert_eq!(get_opt1(OPT_TBL_DLL, &args(&["-"]), &mut para), None);
        // console options
        let got = get_opt1(OPT_TBL_CON, &args(&["-test", "10"]), &mut para);
        assert_eq!(got, Some((CON_TEST, 2)));
        assert_eq!(para[0], 10);
        let got = get_opt1(OPT_TBL_CON, &args(&["-test"]), &mut para);
        assert_eq!(got, Some((CON_TEST, 1)));
        assert_eq!(para[0], 1);
    }
}
