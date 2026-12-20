//! Calls the exported functions the way a C program that loaded gogo.dll
//! does: through function pointers, with C strings, C structures and
//! callbacks. The MP3 data is compared with the reference outputs of
//! upstream's C-only build.
//!
//! The DLL has one encoder per process, so the tests take turns.

#[path = "../../rgogo-core/tests/common/mod.rs"]
mod common;

use std::ffi::{CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use common::{Case, fnv1a64, make_pcm16, read_cases, read_hashes};
use rgogo::{MCP_INPDEV_USERFUNC, MERET, UPARAM};
use rgogo_core::api::*;

/// The reference outputs were made with glibc on x86-64, and the encoder
/// computes its tables with the platform's libm; with another libm only the
/// lengths are compared.
const SAME_LIBM: bool = cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
));

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A directory of its own for a test.
fn scratch(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("dll-{test}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A path as the API takes it: on Unix its bytes, elsewhere (where these
/// tests only use ASCII names) its text.
fn c_path(path: &Path) -> CString {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        CString::new(path.as_os_str().as_bytes()).unwrap()
    }
    #[cfg(not(unix))]
    {
        CString::new(path.to_str().unwrap()).unwrap()
    }
}

/// A file name that is not UTF-8, where the file system takes one: "入力"
/// in CP932, as a Japanese Windows program passes it.
fn odd_name(suffix: &str) -> std::ffi::OsString {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStringExt;
        let mut name = b"\x93\xfc\x97\xcd ".to_vec();
        name.extend_from_slice(suffix.as_bytes());
        std::ffi::OsString::from_vec(name)
    }
    #[cfg(not(target_os = "linux"))]
    {
        format!("in put{suffix}").into()
    }
}

// ---- the two sets of entry points ----

/// The functions as a client holds them after `GetProcAddress()`.
///
/// The methods are safe to call like the C functions are for a C program:
/// the tests pass what each key asks for, or a null pointer where the DLL
/// says it copes with one.
trait Client: Copy {
    fn init(self) -> MERET;
    fn set(self, mode: u32, para1: usize, para2: usize) -> MERET;
    fn get(self, mode: u32, para1: *mut c_void) -> MERET;
    fn detect(self) -> MERET;
    fn frame(self) -> MERET;
    fn track(self) -> MERET;
    fn close(self) -> MERET;
    fn end(self) -> MERET;
    fn version(self, vercode: *mut u32, verstring: *mut c_char) -> MERET;
    fn units(self, unit: *mut u32) -> MERET;
    /// The addresses of the test's user functions in this client's calling
    /// convention.
    fn input_func(self) -> usize;
    fn output_func(self) -> usize;
}

/// The functions for C.
#[derive(Clone, Copy)]
struct C;

struct CApi {
    init: extern "C" fn() -> MERET,
    setconf: unsafe extern "C" fn(UPARAM, UPARAM, UPARAM) -> MERET,
    getconf: unsafe extern "C" fn(UPARAM, *mut c_void) -> MERET,
    detect: extern "C" fn() -> MERET,
    procframe: extern "C" fn() -> MERET,
    proctrack: extern "C" fn() -> MERET,
    close: extern "C" fn() -> MERET,
    end: extern "C" fn() -> MERET,
    getver: unsafe extern "C" fn(*mut u32, *mut c_char) -> MERET,
    haveunit: unsafe extern "C" fn(*mut u32) -> MERET,
}

static C_API: CApi = CApi {
    init: rgogo::MPGE_initializeWork,
    setconf: rgogo::MPGE_setConfigure,
    getconf: rgogo::MPGE_getConfigure,
    detect: rgogo::MPGE_detectConfigure,
    procframe: rgogo::MPGE_processFrame,
    proctrack: rgogo::MPGE_processTrack,
    close: rgogo::MPGE_closeCoder,
    end: rgogo::MPGE_endCoder,
    getver: rgogo::MPGE_getVersion,
    haveunit: rgogo::MPGE_getUnitStates,
};

unsafe extern "C" fn input_c(buf: *mut c_void, length: u32) -> MERET {
    user_input(buf, length)
}

unsafe extern "C" fn output_c(buf: *mut c_void, length: u32) -> MERET {
    user_output(buf, length)
}

impl Client for C {
    fn init(self) -> MERET {
        (C_API.init)()
    }
    fn set(self, mode: u32, para1: usize, para2: usize) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (C_API.setconf)(mode as UPARAM, para1, para2) }
    }
    fn get(self, mode: u32, para1: *mut c_void) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (C_API.getconf)(mode as UPARAM, para1) }
    }
    fn detect(self) -> MERET {
        (C_API.detect)()
    }
    fn frame(self) -> MERET {
        (C_API.procframe)()
    }
    fn track(self) -> MERET {
        (C_API.proctrack)()
    }
    fn close(self) -> MERET {
        (C_API.close)()
    }
    fn end(self) -> MERET {
        (C_API.end)()
    }
    fn version(self, vercode: *mut u32, verstring: *mut c_char) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (C_API.getver)(vercode, verstring) }
    }
    fn units(self, unit: *mut u32) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (C_API.haveunit)(unit) }
    }
    fn input_func(self) -> usize {
        input_c as unsafe extern "C" fn(*mut c_void, u32) -> MERET as usize
    }
    fn output_func(self) -> usize {
        output_c as unsafe extern "C" fn(*mut c_void, u32) -> MERET as usize
    }
}

/// The functions for Visual Basic. There is no `MPGE_processTrackVB`.
#[derive(Clone, Copy)]
struct Vb;

struct VbApi {
    init: extern "system" fn() -> MERET,
    setconf: unsafe extern "system" fn(UPARAM, UPARAM, UPARAM) -> MERET,
    getconf: unsafe extern "system" fn(UPARAM, *mut c_void) -> MERET,
    detect: extern "system" fn() -> MERET,
    procframe: extern "system" fn() -> MERET,
    close: extern "system" fn() -> MERET,
    end: extern "system" fn() -> MERET,
    getver: unsafe extern "system" fn(*mut u32, *mut c_char) -> MERET,
    haveunit: unsafe extern "system" fn(*mut u32) -> MERET,
}

static VB_API: VbApi = VbApi {
    init: rgogo::MPGE_initializeWorkVB,
    setconf: rgogo::MPGE_setConfigureVB,
    getconf: rgogo::MPGE_getConfigureVB,
    detect: rgogo::MPGE_detectConfigureVB,
    procframe: rgogo::MPGE_processFrameVB,
    close: rgogo::MPGE_closeCoderVB,
    end: rgogo::MPGE_endCoderVB,
    getver: rgogo::MPGE_getVersionVB,
    haveunit: rgogo::MPGE_getUnitStatesVB,
};

unsafe extern "system" fn input_vb(buf: *mut c_void, length: u32) -> MERET {
    user_input(buf, length)
}

unsafe extern "system" fn output_vb(buf: *mut c_void, length: u32) -> MERET {
    user_output(buf, length)
}

impl Client for Vb {
    fn init(self) -> MERET {
        (VB_API.init)()
    }
    fn set(self, mode: u32, para1: usize, para2: usize) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (VB_API.setconf)(mode as UPARAM, para1, para2) }
    }
    fn get(self, mode: u32, para1: *mut c_void) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (VB_API.getconf)(mode as UPARAM, para1) }
    }
    fn detect(self) -> MERET {
        (VB_API.detect)()
    }
    fn frame(self) -> MERET {
        (VB_API.procframe)()
    }
    fn track(self) -> MERET {
        (C_API.proctrack)()
    }
    fn close(self) -> MERET {
        (VB_API.close)()
    }
    fn end(self) -> MERET {
        (VB_API.end)()
    }
    fn version(self, vercode: *mut u32, verstring: *mut c_char) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (VB_API.getver)(vercode, verstring) }
    }
    fn units(self, unit: *mut u32) -> MERET {
        // SAFETY: see `Client`.
        unsafe { (VB_API.haveunit)(unit) }
    }
    fn input_func(self) -> usize {
        input_vb as unsafe extern "system" fn(*mut c_void, u32) -> MERET as usize
    }
    fn output_func(self) -> usize {
        output_vb as unsafe extern "system" fn(*mut c_void, u32) -> MERET as usize
    }
}

// ---- the client's user functions ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Out {
    /// A call with data of this length.
    Write(u32),
    /// A call with `buf == NULL`.
    Null,
}

/// What the user functions work on and what they saw. C callbacks have no
/// argument for it, so it is a global, as in a C client.
struct Callbacks {
    pcm: Vec<u8>,
    pos: usize,
    /// The length asked for and the thread of every call of the input
    /// function.
    reads: Vec<(u32, ThreadId)>,
    /// The calls after the data ran out.
    empty_reads: usize,
    /// The calls with `buf == NULL`, which must not happen.
    null_reads: usize,
    output: Vec<u8>,
    out_pos: usize,
    writes: Vec<(Out, ThreadId)>,
    /// What the output function returns for a call with `buf == NULL`;
    /// `None` is the size of the output so far.
    null_result: Option<MERET>,
    fail_writes: bool,
    /// The input function waits at this call until the polling thread has
    /// seen a frame counted.
    gate_at: Option<usize>,
    /// The input function calls the API from inside at this call.
    reenter_at: Option<usize>,
    reentered: Vec<MERET>,
}

impl Callbacks {
    const fn new() -> Self {
        Self {
            pcm: Vec::new(),
            pos: 0,
            reads: Vec::new(),
            empty_reads: 0,
            null_reads: 0,
            output: Vec::new(),
            out_pos: 0,
            writes: Vec::new(),
            null_result: None,
            fail_writes: false,
            gate_at: None,
            reenter_at: None,
            reentered: Vec::new(),
        }
    }
}

static CALLBACKS: Mutex<Callbacks> = Mutex::new(Callbacks::new());
/// The largest `MG_FRAME` the polling thread has read.
static POLLED_FRAME: AtomicI32 = AtomicI32::new(0);
static GATE_TIMED_OUT: AtomicBool = AtomicBool::new(false);

fn callbacks() -> MutexGuard<'static, Callbacks> {
    CALLBACKS.lock().unwrap_or_else(|e| e.into_inner())
}

fn user_input(buf: *mut c_void, length: u32) -> MERET {
    let (gate, reenter) = {
        let mut cb = callbacks();
        cb.reads.push((length, std::thread::current().id()));
        if buf.is_null() {
            cb.null_reads += 1;
            return ME_INTERNALERROR;
        }
        let call = cb.reads.len();
        (cb.gate_at == Some(call), cb.reenter_at == Some(call))
    };
    if gate {
        let start = Instant::now();
        while POLLED_FRAME.load(Ordering::SeqCst) == 0 {
            if start.elapsed() > Duration::from_secs(20) {
                GATE_TIMED_OUT.store(true, Ordering::SeqCst);
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    if reenter {
        // What a callback might do: read the progress (works), and call
        // functions that need the encoder (refused, not waited for).
        let mut frame = -1;
        let results = vec![
            C.get(MG_FRAME, (&raw mut frame).cast()),
            C.set(MC_BITRATE, 64, 0),
            C.frame(),
            C.track(),
            C.detect(),
            C.close(),
            C.end(),
            C.init(),
            (frame >= 0) as MERET,
        ];
        callbacks().reentered = results;
    }
    let mut cb = callbacks();
    let rest = cb.pcm.len() - cb.pos;
    if rest == 0 {
        cb.empty_reads += 1;
        return ME_EMPTYSTREAM;
    }
    let n = rest.min(length as usize);
    // SAFETY: the DLL asks for `length` bytes at `buf`.
    let dest = unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), length as usize) };
    let pos = cb.pos;
    dest[..n].copy_from_slice(&cb.pcm[pos..pos + n]);
    dest[n..].fill(0);
    cb.pos += n;
    ME_NOERR
}

fn user_output(buf: *mut c_void, length: u32) -> MERET {
    let mut cb = callbacks();
    let thread = std::thread::current().id();
    if buf.is_null() {
        // Seek to the top and return the size of the file.
        cb.writes.push((Out::Null, thread));
        cb.out_pos = 0;
        return cb.null_result.unwrap_or(cb.output.len() as MERET);
    }
    cb.writes.push((Out::Write(length), thread));
    if cb.fail_writes {
        return ME_WRITEERROR;
    }
    // SAFETY: the DLL hands over `length` bytes at `buf`.
    let data = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), length as usize) };
    let pos = cb.out_pos;
    let end = pos + data.len();
    if cb.output.len() < end {
        cb.output.resize(end, 0);
    }
    cb.output[pos..end].copy_from_slice(data);
    cb.out_pos = end;
    ME_NOERR
}

// ---- helpers ----

fn case(name: &str) -> Case {
    read_cases()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap()
}

/// The samples of a case as the bytes of 16-bit PCM.
fn pcm_bytes(case: &Case) -> Vec<u8> {
    assert_eq!(case.bits, 16);
    make_pcm16(&case.signal, case.rate, case.channels, case.millis)
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect()
}

fn assert_reference(name: &str, data: &[u8]) {
    let reference = read_hashes("reference-c.txt");
    let (_, hash, len) = reference.iter().find(|(n, _, _)| n == name).unwrap();
    assert_eq!(data.len(), *len, "{name}: length");
    if SAME_LIBM {
        assert_eq!(fnv1a64(data), *hash, "{name}: differs from the reference");
    }
}

/// `MPGE_initializeWork()` and the settings with which rgogo does what
/// upstream's C-only build does. `threads` 0 leaves the number of threads
/// at its default, one per CPU.
fn start<A: Client>(api: A, threads: usize) {
    assert_eq!(api.init(), ME_NOERR);
    if threads != 0 {
        assert_eq!(api.set(MC_CPU, threads, 0), ME_NOERR);
    }
    for key in [MC_FOLDFIX, MC_USEMMX, MC_USESSE, MC_USEAVX2, MC_USEAVX512] {
        assert_eq!(api.set(key, 0, 0), ME_NOERR);
    }
}

/// The options of a case, as upstream's console encoder turns them into
/// settings.
fn configure<A: Client>(api: A, opts: &[String]) {
    let mut args = opts.iter().map(String::as_str);
    while let Some(opt) = args.next() {
        let mut number = || args.next().unwrap().parse::<usize>().unwrap();
        let ret = match opt {
            "-b" => api.set(MC_BITRATE, number(), 0),
            "-q" => api.set(MC_ENCODE_QUALITY, number(), 0),
            "-v" => api.set(MC_VBR, number(), 0),
            "-vb" => {
                let min = number();
                api.set(MC_VBRBITRATE, min, number())
            }
            "-nopsy" => api.set(MC_USEPSY, 0, 0),
            "-a" => api.set(MC_ABR, 1, 0),
            _ => {
                let arg = args.next().unwrap();
                let switch = (arg == "on") as usize;
                let hertz = |khz: &str| (khz.parse::<f64>().unwrap() * 1000.0 + 0.5) as usize;
                match opt {
                    "-m" => {
                        let mode = match arg {
                            "m" => MC_MODE_MONO,
                            "s" => MC_MODE_STEREO,
                            "j" => MC_MODE_JOINT,
                            "f" => MC_MODE_MSSTEREO,
                            other => panic!("unknown mode {other}"),
                        };
                        api.set(MC_ENCODEMODE, mode as usize, 0)
                    }
                    "-vbrtag" => api.set(MC_WRITEVBRTAG, switch, 0),
                    "-lametag" => api.set(MC_WRITELAMETAG, switch, 0),
                    "-lpf" => api.set(MC_USELPF16, switch, 0),
                    "-riff" => {
                        let format = match arg {
                            "wave" => MC_OUTPUT_RIFF_WAVE,
                            "rmp" => MC_OUTPUT_RIFF_RMP,
                            other => panic!("unknown format {other}"),
                        };
                        api.set(MC_OUTPUT_FORMAT, format as usize, 0)
                    }
                    "-emp" => {
                        let emphasis = match arg {
                            "5" => MC_EMP_5015MS,
                            "c" => MC_EMP_CCITT,
                            other => panic!("unknown emphasis {other}"),
                        };
                        api.set(MC_EMPHASIS, emphasis as usize, 0)
                    }
                    "-d" => api.set(MC_OUTFREQ, hertz(arg), 0),
                    "-s" => api.set(MC_INPFREQ, hertz(arg), 0),
                    other => panic!("unknown option {other}"),
                }
            }
        };
        assert_eq!(ret, ME_NOERR, "{opt}");
    }
}

fn set_files<A: Client>(api: A, input: &Path, output: &Path) {
    let input = c_path(input);
    let output = c_path(output);
    let ret = api.set(
        MC_INPUTFILE,
        MC_INPDEV_FILE as usize,
        input.as_ptr() as usize,
    );
    assert_eq!(ret, ME_NOERR);
    let ret = api.set(
        MC_OUTPUTFILE,
        MC_OUTDEV_FILE as usize,
        output.as_ptr() as usize,
    );
    assert_eq!(ret, ME_NOERR);
    // The names are copied by the call; the strings end here.
}

/// Registers the test's input function for the PCM of `case`. `sized`:
/// whether the DLL is told the size.
fn set_user_input<A: Client>(api: A, case: &Case, sized: bool) {
    let pcm = pcm_bytes(case);
    // The structure is a local variable, as in the clients; the DLL copies
    // it.
    let user = MCP_INPDEV_USERFUNC {
        // SAFETY: the address of a function, in a field that holds one; for
        // the VB client the function is `extern "system"`, which is what
        // MPGE_setConfigureVB() takes the field for.
        pUserFunc: unsafe {
            std::mem::transmute::<usize, Option<rgogo::MPGE_USERFUNC>>(api.input_func())
        },
        nSize: if sized {
            pcm.len() as u32
        } else {
            MC_INPDEV_MEMORY_NOSIZE
        },
        nBit: 16,
        nFreq: case.rate as i32,
        nChn: case.channels as i32,
    };
    {
        let mut cb = callbacks();
        *cb = Callbacks::new();
        cb.pcm = pcm;
    }
    let ret = api.set(
        MC_INPUTFILE,
        MC_INPDEV_USERFUNC as usize,
        (&raw const user) as usize,
    );
    assert_eq!(ret, ME_NOERR);
}

fn set_user_output<A: Client>(api: A, device: u32) {
    assert_eq!(
        api.set(MC_OUTPUTFILE, device as usize, api.output_func()),
        ME_NOERR
    );
}

/// Calls `MPGE_processFrame()` until it returns something else than
/// `ME_NOERR`; returns the number of frames and that value.
fn run_frames<A: Client>(api: A) -> (usize, MERET) {
    let mut frames = 0;
    loop {
        let ret = api.frame();
        if ret != ME_NOERR {
            return (frames, ret);
        }
        frames += 1;
    }
}

fn get_int<A: Client>(api: A, key: u32) -> Result<i32, MERET> {
    let mut value: i32 = -12345;
    match api.get(key, (&raw mut value).cast()) {
        ME_NOERR => Ok(value),
        ret => {
            assert_eq!(value, -12345, "a failed MPGE_getConfigure wrote");
            Err(ret)
        }
    }
}

fn get_string<A: Client>(api: A, key: u32) -> Vec<u8> {
    let mut buffer = [0xffu8; 260];
    assert_eq!(api.get(key, buffer.as_mut_ptr().cast()), ME_NOERR);
    let len = buffer.iter().position(|&b| b == 0).expect("a NUL");
    buffer[..len].to_vec()
}

/// A whole session from one file to another, frame by frame; the MP3 file,
/// or the error of `MPGE_detectConfigure()`.
fn encode_files<A: Client>(api: A, dir: &Path, case: &Case, threads: usize) -> Vec<u8> {
    let wav = dir.join(case.wav_name());
    if !wav.exists() {
        std::fs::write(&wav, case.wav()).unwrap();
    }
    let mp3 = dir.join(format!("{}-{threads}.mp3", case.name));
    start(api, threads);
    configure(api, &case.opts);
    set_files(api, &wav, &mp3);
    assert_eq!(api.detect(), ME_NOERR, "{}", case.name);
    let (_, last) = run_frames(api);
    assert_eq!(last, ME_EMPTYSTREAM, "{}", case.name);
    assert_eq!(api.close(), ME_NOERR, "{}", case.name);
    assert_eq!(api.end(), ME_NOERR, "{}", case.name);
    std::fs::read(&mp3).unwrap()
}

/// With threads, the fourth byte of the frame of the VBR tag may differ
/// from run to run, in upstream as well: the tag takes its mode extension
/// from the frame the first thread encoded last. The frame is the first of
/// the stream, behind the header of a RIFF format.
fn same_but_byte_3(a: &[u8], b: &[u8]) -> bool {
    let stream = match a.get(..12) {
        Some(top) if &top[..4] == b"RIFF" && &top[8..] == b"WAVE" => 70,
        Some(top) if &top[..4] == b"RIFF" => 20,
        _ => 0,
    };
    let differing: Vec<usize> = (0..a.len().min(b.len()))
        .filter(|&i| a[i] != b[i])
        .collect();
    if a.len() != b.len() || differing.iter().any(|&i| i != stream + 3) {
        eprintln!(
            "lengths {} and {}, different at {:?}",
            a.len(),
            b.len(),
            &differing[..differing.len().min(16)]
        );
        return false;
    }
    true
}

// ---- tests ----

#[test]
fn structure_layout() {
    use std::mem::{align_of, offset_of, size_of};
    let pointer = size_of::<usize>();
    assert_eq!(offset_of!(MCP_INPDEV_USERFUNC, pUserFunc), 0);
    assert_eq!(offset_of!(MCP_INPDEV_USERFUNC, nSize), pointer);
    assert_eq!(offset_of!(MCP_INPDEV_USERFUNC, nBit), pointer + 4);
    assert_eq!(offset_of!(MCP_INPDEV_USERFUNC, nFreq), pointer + 8);
    assert_eq!(offset_of!(MCP_INPDEV_USERFUNC, nChn), pointer + 12);
    // 20 bytes on Win32, 24 on Win64.
    assert_eq!(
        size_of::<MCP_INPDEV_USERFUNC>(),
        (pointer + 16).next_multiple_of(pointer)
    );
    assert_eq!(align_of::<MCP_INPDEV_USERFUNC>(), pointer);
    assert_eq!(size_of::<MERET>(), 4);
    assert_eq!(size_of::<UPARAM>(), pointer);
}

#[test]
fn version_and_units() {
    let _serial = serial();
    for vb in [false, true] {
        let mut vercode = 0u32;
        let mut verstring = [0x55u8; MGV_BUFLENGTH];
        let mut unit = 0u32;
        let (v, u) = if vb {
            (
                Vb.version(&mut vercode, verstring.as_mut_ptr().cast()),
                Vb.units(&mut unit),
            )
        } else {
            (
                C.version(&mut vercode, verstring.as_mut_ptr().cast()),
                C.units(&mut unit),
            )
        };
        assert_eq!((v, u), (ME_NOERR, ME_NOERR));
        assert_eq!(vercode, 0x313);
        let text = b"ver. 3.13r ( Dec. 20 2026 )\0";
        assert_eq!(&verstring[..text.len()], text);
        // Nothing is written behind the string.
        assert!(verstring[text.len()..].iter().all(|&b| b == 0x55));
        assert_ne!(unit & MU_T_FPU, 0);
        // rgogo's own bits and the one for threads are not shown.
        assert_eq!(unit & (MU_T_RGOGO | MU_T_MULTI), 0);
    }
}

#[test]
fn null_arguments() {
    let _serial = serial();
    let api = C;
    assert_eq!(
        api.version(std::ptr::null_mut(), std::ptr::null_mut()),
        ME_NOERR
    );
    assert_eq!(api.units(std::ptr::null_mut()), ME_NOERR);
    assert_eq!(
        Vb.version(std::ptr::null_mut(), std::ptr::null_mut()),
        ME_NOERR
    );
    assert_eq!(Vb.units(std::ptr::null_mut()), ME_NOERR);

    assert_eq!(api.init(), ME_NOERR);
    assert_eq!(api.get(MG_BITRATE, std::ptr::null_mut()), ME_PARAMERROR);
    assert_eq!(api.get(MG_INPUTFILE, std::ptr::null_mut()), ME_PARAMERROR);
    assert_eq!(Vb.get(MG_FRAME, std::ptr::null_mut()), ME_PARAMERROR);

    for client_is_vb in [false, true] {
        let set = |mode, para1: u32, para2| {
            if client_is_vb {
                Vb.set(mode, para1 as usize, para2)
            } else {
                C.set(mode, para1 as usize, para2)
            }
        };
        assert_eq!(set(MC_INPUTFILE, MC_INPDEV_FILE, 0), ME_PARAMERROR);
        assert_eq!(set(MC_INPUTFILE, MC_INPDEV_LIBSND, 0), ME_PARAMERROR);
        assert_eq!(set(MC_INPUTFILE, MC_INPDEV_USERFUNC, 0), ME_PARAMERROR);
        assert_eq!(set(MC_OUTPUTFILE, MC_OUTDEV_FILE, 0), ME_PARAMERROR);
        let tag = [0u8; 8];
        assert_eq!(set(MC_ADDTAG, 8, 0), ME_PARAMERROR);
        assert_eq!(set(MC_ADDTAG, 0, tag.as_ptr() as usize), ME_PARAMERROR);
        assert_eq!(set(MC_RIFF_INFO, 8, 0), ME_PARAMERROR);
        assert_eq!(set(MC_RIFF_INFO, 3, tag.as_ptr() as usize), ME_PARAMERROR);
        assert_eq!(set(MC_RIFF_INFO, 4, tag.as_ptr() as usize), ME_NOERR);
    }
    // None of these chose a device or a name.
    assert_eq!(get_string(api, MG_INPUTFILE), b"");
    assert_eq!(get_string(api, MG_OUTPUTFILE), b"");

    // A null output function is accepted, and found when the output is
    // opened; so is a structure without an input function.
    let dir = scratch("null");
    let wav = dir.join("in.wav");
    std::fs::write(&wav, case("len-100ms").wav()).unwrap();
    let name = c_path(&wav);
    assert_eq!(api.init(), ME_NOERR);
    let ret = api.set(
        MC_INPUTFILE,
        MC_INPDEV_FILE as usize,
        name.as_ptr() as usize,
    );
    assert_eq!(ret, ME_NOERR);
    assert_eq!(
        api.set(MC_OUTPUTFILE, MC_OUTDEV_USERFUNC as usize, 0),
        ME_NOERR
    );
    assert_eq!(api.detect(), ME_INTERNALERROR);
    assert_eq!(api.close(), ME_NOERR);

    assert_eq!(api.init(), ME_NOERR);
    let user = MCP_INPDEV_USERFUNC {
        pUserFunc: None,
        nSize: MC_INPDEV_MEMORY_NOSIZE,
        nBit: 16,
        nFreq: 44100,
        nChn: 2,
    };
    let ret = api.set(
        MC_INPUTFILE,
        MC_INPDEV_USERFUNC as usize,
        (&raw const user) as usize,
    );
    assert_eq!(ret, ME_NOERR);
    assert_eq!(api.detect(), ME_INTERNALERROR);
    assert_eq!(api.close(), ME_NOERR);
    assert_eq!(api.end(), ME_NOERR);
}

#[test]
fn keys() {
    let _serial = serial();
    for vb in [false, true] {
        let set = |mode, para1: usize, para2: usize| {
            if vb {
                Vb.set(mode, para1, para2)
            } else {
                C.set(mode, para1, para2)
            }
        };
        let get = |key| {
            if vb {
                get_int(Vb, key)
            } else {
                get_int(C, key)
            }
        };
        assert_eq!(if vb { Vb.init() } else { C.init() }, ME_NOERR);

        // The defaults of MPGE_initializeWork().
        assert_eq!(get(MG_BITRATE), Ok(128));
        assert_eq!(get(MG_ENCODEMODE), Err(ME_PARAMERROR));
        assert_eq!(get(MG_INPFREQ), Ok(0));
        assert_eq!(get(MG_OUTFREQ), Ok(0));
        assert_eq!(get(MG_STARTOFFSET), Ok(-1));
        assert_eq!(get(MG_USEPSY), Ok(1));
        assert_eq!(get(MG_COUNT_FRAME), Ok(0));
        assert_eq!(get(MG_NUM_OF_SAMPLES), Ok(0));
        assert_eq!(get(MG_MPEG_VERSION), Ok(0));
        assert_eq!(get(MG_FRAME), Ok(0));
        assert_eq!(get(MG_USE3DNOW), Ok(0));
        assert_eq!(get(MG_READTHREAD_PRIORITY), Err(ME_PARAMERROR));
        assert_eq!(get(0), Err(ME_PARAMERROR));
        assert_eq!(get(25), Err(ME_PARAMERROR));
        assert_eq!(get(999), Err(ME_PARAMERROR));

        // The keys the header has and the code rejects.
        for key in [
            MC_STARTOFFSET,
            MC_BYTE_SWAP,
            MC_8BIT_PCM,
            MC_MONO_PCM,
            MC_TOWNS_SND,
            MC_THREAD_PRIORITY,
            MC_READTHREAD_PRIORITY,
            MC_VERIFY,
            MC_OUTPUTDIR,
            MC_ENHANCEDFILTER,
            MC_MSTHRESHOLD,
            MC_LANG,
            MC_MAXFILELENGTH,
            MC_OUTSTREAM_BUFFERD,
            43,
            MC_USEALTIVEC,
            0,
            45,
            1000,
        ] {
            assert_eq!(set(key, 1, 0), ME_PARAMERROR, "key {key}");
        }
        assert_eq!(
            set(MC_ENCODEMODE, MC_MODE_DUALCHANNEL as usize, 0),
            ME_PARAMERROR
        );
        assert_eq!(set(MC_INPUTFILE, 4, 0), ME_PARAMERROR);
        assert_eq!(set(MC_OUTPUTFILE, 4, 0), ME_PARAMERROR);
        assert_eq!(set(MC_OUTPUT_FORMAT, 3, 0), ME_PARAMERROR);
        assert_eq!(set(MC_ENCODE_QUALITY, 10, 0), ME_PARAMERROR);
        // Nothing of that changed a setting.
        assert_eq!(get(MG_BITRATE), Ok(128));
        assert_eq!(get(MG_ENCODEMODE), Err(ME_PARAMERROR));

        assert_eq!(set(MC_BITRATE, 192, 0), ME_NOERR);
        assert_eq!(get(MG_BITRATE), Ok(192));
        assert_eq!(set(MC_ENCODEMODE, MC_MODE_MSSTEREO as usize, 0), ME_NOERR);
        assert_eq!(get(MG_ENCODEMODE), Ok(MC_MODE_JOINT as i32));
        assert_eq!(set(MC_USEPSY, 0, 0), ME_NOERR);
        assert_eq!(get(MG_USEPSY), Ok(0));
        assert_eq!(set(MC_OUTFREQ, 22050, 0), ME_NOERR);
        assert_eq!(get(MG_OUTFREQ), Ok(22050));
        assert_eq!(set(MC_USESPC1, 1, 0), ME_NOERR);
        assert_eq!(get(MG_USESPC1), Ok(1));
        // An extension the CPU lacks is not switched on, without an error.
        assert_eq!(set(MC_USE3DNOW, 1, 0), ME_NOERR);
        assert_eq!(get(MG_USE3DNOW), Ok(0));
        assert_eq!(set(MC_USESSE, 0, 0), ME_NOERR);
        assert_eq!(get(MG_USESSE), Ok(0));
        assert_eq!(get(MG_USESSE2), Ok(0));
        // MG_USEALTIVEC reads the bit of SSE on x86.
        assert_eq!(get(MG_USEALTIVEC), Ok(0));

        // The keys only rgogo has pass through.
        assert_eq!(get(MG_FOLDFIX), Ok(1));
        assert_eq!(set(MC_FOLDFIX, 0, 0), ME_NOERR);
        assert_eq!(get(MG_FOLDFIX), Ok(0));
        assert_eq!(set(MC_USEAVX2, 0, 0), ME_NOERR);
        assert_eq!(get(MG_USEAVX2), Ok(0));
        assert_eq!(set(MC_USEAVX512, 0, 0), ME_NOERR);
        assert_eq!(get(MG_USEAVX512), Ok(0));

        // On a 64-bit host only the low 32 bits of a number count.
        #[cfg(target_pointer_width = "64")]
        {
            let high = 0xdead_beef_usize << 32;
            assert_eq!(set(MC_BITRATE as usize as u32, high | 96, high), ME_NOERR);
            assert_eq!(get(MG_BITRATE), Ok(96));
        }

        // MPGE_initializeWork() puts every default back.
        assert_eq!(if vb { Vb.init() } else { C.init() }, ME_NOERR);
        assert_eq!(get(MG_BITRATE), Ok(128));
        assert_eq!(get(MG_FOLDFIX), Ok(1));
        assert_eq!(get(MG_USEPSY), Ok(1));
        assert_eq!(get(MG_OUTFREQ), Ok(0));
    }
    assert_eq!(C.end(), ME_NOERR);
}

#[test]
fn file_names() {
    let _serial = serial();
    let api = C;
    let dir = scratch("names");
    let case = case("len-100ms");
    // The API takes the bytes of a name as they are.
    let wav = dir.join(odd_name(".Wav"));
    std::fs::write(&wav, case.wav()).unwrap();

    assert_eq!(api.init(), ME_NOERR);
    let name = c_path(&wav);
    let ret = api.set(
        MC_INPUTFILE,
        MC_INPDEV_FILE as usize,
        name.as_ptr() as usize,
    );
    assert_eq!(ret, ME_NOERR);
    assert_eq!(get_string(api, MG_INPUTFILE), name.as_bytes());
    assert_eq!(get_string(api, MG_OUTPUTFILE), b"");
    assert_eq!(api.set(MC_CPU, 1, 0), ME_NOERR);
    assert_eq!(api.detect(), ME_NOERR);
    // The output name is made from the input name.
    let expected = dir.join(odd_name(".mp3"));
    assert_eq!(get_string(api, MG_OUTPUTFILE), c_path(&expected).as_bytes());
    assert_eq!(get_int(api, MG_NUM_OF_SAMPLES), Ok(1152));
    assert_eq!(get_int(api, MG_INPFREQ), Ok(44100));
    assert_eq!(get_int(api, MG_OUTFREQ), Ok(44100));
    assert_eq!(get_int(api, MG_ENCODEMODE), Ok(MC_MODE_JOINT as i32));
    let samples = case.rate as i32 * case.millis as i32 / 1000;
    let total = (576 - 48 + samples + 576 + 288 + 1151) / 1152;
    assert_eq!(get_int(api, MG_COUNT_FRAME), Ok(total));
    assert_eq!(get_int(api, MG_FRAME), Ok(0));
    let (frames, last) = run_frames(api);
    assert_eq!(last, ME_EMPTYSTREAM);
    assert_eq!(frames as i32, total);
    assert_eq!(get_int(api, MG_FRAME), Ok(total));
    assert_eq!(api.close(), ME_NOERR);
    assert_eq!(api.end(), ME_NOERR);
    assert!(expected.is_file());

    // Too long for upstream's buffer: refused, with or without a NUL in
    // reach.
    assert_eq!(api.init(), ME_NOERR);
    let long = vec![b'a'; rgogo_io::MAX_FILE_LEN];
    let long = CString::new(long).unwrap();
    let ret = api.set(
        MC_INPUTFILE,
        MC_INPDEV_FILE as usize,
        long.as_ptr() as usize,
    );
    assert_eq!(ret, ME_PARAMERROR);
    let ret = api.set(
        MC_OUTPUTFILE,
        MC_OUTDEV_FILE as usize,
        long.as_ptr() as usize,
    );
    assert_eq!(ret, ME_PARAMERROR);
    assert_eq!(get_string(api, MG_INPUTFILE), b"");
    let longest = &long.as_bytes_with_nul()[1..];
    let ret = api.set(
        MC_OUTPUTFILE,
        MC_OUTDEV_FILE as usize,
        longest.as_ptr() as usize,
    );
    assert_eq!(ret, ME_NOERR);
    assert_eq!(
        get_string(api, MG_OUTPUTFILE).len(),
        rgogo_io::MAX_FILE_LEN - 1
    );
    assert_eq!(api.end(), ME_NOERR);
}

#[test]
fn files_match_the_reference() {
    let _serial = serial();
    let dir = scratch("files");
    let cases = read_cases();
    assert!(cases.len() >= 99);
    for (i, case) in cases.iter().enumerate() {
        // Both sets of entry points take their turn.
        let data = if i % 2 == 0 {
            encode_files(C, &dir, case, 1)
        } else {
            encode_files(Vb, &dir, case, 1)
        };
        assert_reference(&case.name, &data);
    }
}

#[test]
fn threads_match_the_reference() {
    let _serial = serial();
    let dir = scratch("threads");
    for name in [
        "default-mix",
        "b192-sweep",
        "mono-burst",
        "r22-mix",
        "v4-mix",
        "abr-b96",
        "riff-wave-v4",
        "down-22",
        "len-1ms",
        "len-500ms-v4",
    ] {
        let case = case(name);
        let single = encode_files(C, &dir, &case, 1);
        assert_reference(name, &single);
        // 0: one thread per CPU, the default of the DLL. Several rounds,
        // since what the threads do differs from run to run.
        for round in 0..12 {
            let threads = [0, 2, 5][round % 3];
            let multi = encode_files(C, &dir, &case, threads);
            assert!(
                same_but_byte_3(&multi, &single),
                "{name} with {threads} threads"
            );
        }
    }
}

#[test]
fn process_track_matches_the_reference() {
    let _serial = serial();
    let dir = scratch("track");
    for (name, threads) in [
        ("default-mix", 1),
        ("v4-mix", 1),
        ("default-mix", 3),
        ("v4-mix", 0),
    ] {
        let case = case(name);
        let wav = dir.join(case.wav_name());
        std::fs::write(&wav, case.wav()).unwrap();
        let mp3 = dir.join("out.mp3");
        start(C, threads);
        configure(C, &case.opts);
        set_files(C, &wav, &mp3);
        assert_eq!(C.detect(), ME_NOERR);
        assert_eq!(C.track(), ME_NOERR);
        // With threads this waits for them.
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        let data = std::fs::read(&mp3).unwrap();
        if threads == 1 {
            assert_reference(name, &data);
        } else {
            let single = encode_files(C, &dir, &case, 1);
            assert!(
                same_but_byte_3(&data, &single),
                "{name} with {threads} threads"
            );
        }
    }
}

/// Input and output through user functions, without the VBR tag: the calls
/// one by one, and the same bytes as with files.
fn user_functions<A: Client>(api: A, threads: usize) {
    let case = case("default-mix");
    start(api, threads);
    set_user_input(api, &case, true);
    set_user_output(api, MC_OUTDEV_USERFUNC);
    let tag = *b"TAG a tag of thirty-two bytes...";
    assert_eq!(
        api.set(MC_ADDTAG, tag.len(), tag.as_ptr() as usize),
        ME_NOERR
    );
    // A user function gives no name.
    assert_eq!(get_string(api, MG_INPUTFILE), b"");

    assert_eq!(api.detect(), ME_NOERR);
    // Neither function is called before the first frame.
    assert!(callbacks().reads.is_empty());
    assert!(callbacks().writes.is_empty());
    // The output name is derived all the same.
    assert_eq!(get_string(api, MG_OUTPUTFILE), b".mp3");

    let main = std::thread::current().id();
    let (frames, last) = run_frames(api);
    assert_eq!(last, ME_EMPTYSTREAM);
    assert_eq!(api.close(), ME_NOERR);
    assert_eq!(api.end(), ME_NOERR);

    let cb = callbacks();
    let total = cb.pcm.len();
    assert_eq!(frames, (576 - 48 + total / 4 + 576 + 288).div_ceil(1152));

    // Input: 624 samples first, then a frame per call, the last call cut
    // to what the size says; never a null buffer, and no call after the
    // end.
    assert_eq!(cb.null_reads, 0);
    assert_eq!(cb.empty_reads, 0);
    assert_eq!(cb.reads[0].0, 2 * 2 * 624);
    let lengths: Vec<u32> = cb.reads.iter().map(|read| read.0).collect();
    assert_eq!(lengths.iter().sum::<u32>() as usize, total);
    for &length in &lengths[1..lengths.len() - 1] {
        assert_eq!(length, 2 * 2 * 1152);
    }
    assert!(*lengths.last().unwrap() <= 2 * 2 * 1152);
    // The first read is made by the caller's thread.
    assert_eq!(cb.reads[0].1, main);

    // Output: data, then at the close the tag in one piece and one call
    // without a buffer.
    let calls: Vec<Out> = cb.writes.iter().map(|write| write.0).collect();
    let (_, tail) = calls.split_last_chunk::<2>().unwrap();
    assert_eq!(tail, &[Out::Write(tag.len() as u32), Out::Null]);
    for (write, thread) in &cb.writes {
        match write {
            Out::Write(length) => assert!(*length > 0 && *length <= 16384),
            Out::Null => assert_eq!(*thread, main),
        }
    }
    assert_eq!(
        calls.iter().filter(|out| **out == Out::Null).count(),
        1,
        "one closing call"
    );
    if threads == 1 {
        // Everything happens inside the caller's calls.
        assert!(cb.reads.iter().all(|read| read.1 == main));
        assert!(cb.writes.iter().all(|write| write.1 == main));
    } else {
        // The frames are read and written by the encoder's threads, also
        // after MPGE_processFrame() has returned; what is left then is
        // written by the caller's thread inside MPGE_closeCoder().
        assert!(cb.reads[1..].iter().all(|read| read.1 != main));
        let by_main = cb.writes.iter().position(|write| write.1 == main).unwrap();
        assert!(by_main > 0);
        assert!(cb.writes[by_main..].iter().all(|write| write.1 == main));
    }

    // The same bytes as with files, and the tag behind them.
    let (data, appended) = cb.output.split_at(cb.output.len() - tag.len());
    assert_eq!(appended, tag);
    assert_reference("default-mix", data);
}

#[test]
fn user_functions_one_thread() {
    let _serial = serial();
    user_functions(C, 1);
    user_functions(Vb, 1);
}

#[test]
fn user_functions_threads() {
    let _serial = serial();
    user_functions(C, 3);
    user_functions(Vb, 0);
}

/// Input of unknown size: the function says when the data ends, and is
/// asked again for each frame of padding.
#[test]
fn user_input_of_unknown_size() {
    let _serial = serial();
    for (name, frame_bytes, empty_reads) in [("default-mix", 4608, 2), ("r22-mix", 2304, 4)] {
        for threads in [1, 3] {
            let case = case(name);
            start(C, threads);
            set_user_input(C, &case, false);
            set_user_output(C, MC_OUTDEV_USERFUNC);
            assert_eq!(C.detect(), ME_NOERR);
            // The number of frames is not known.
            assert_eq!(get_int(C, MG_COUNT_FRAME), Ok(1));
            let (frames, last) = run_frames(C);
            assert_eq!(last, ME_EMPTYSTREAM);
            // The answer stays the same.
            assert_eq!(C.frame(), ME_EMPTYSTREAM);
            assert_eq!(C.close(), ME_NOERR);
            assert_eq!(C.end(), ME_NOERR);

            let cb = callbacks();
            assert_eq!(cb.null_reads, 0);
            assert_eq!(cb.empty_reads, empty_reads, "{name}");
            let with_data = cb.reads.len() - empty_reads;
            // Every call but the first gives a frame, also the ones
            // without data.
            assert_eq!(frames, cb.reads.len() - 1);
            assert_eq!(get_int(C, MG_FRAME), Ok(frames as i32));
            assert_eq!(get_int(C, MG_COUNT_FRAME), Ok(frames as i32));
            assert!(cb.reads[1..].iter().all(|read| read.0 == frame_bytes));
            assert_eq!(
                with_data,
                1 + (cb.pcm.len() - cb.reads[0].0 as usize).div_ceil(frame_bytes as usize)
            );
            assert!(!cb.output.is_empty());
        }
    }
}

/// A session through user functions with the given output device. Returns
/// the calls of the output function and what it wrote.
fn user_output_session<A: Client>(
    api: A,
    name: &str,
    threads: usize,
    device: u32,
    null_result: Option<MERET>,
    tag: Option<&[u8]>,
) -> (Vec<Out>, Vec<u8>) {
    let case = case(name);
    start(api, threads);
    configure(api, &case.opts);
    set_user_input(api, &case, true);
    callbacks().null_result = null_result;
    set_user_output(api, device);
    if let Some(tag) = tag {
        assert_eq!(
            api.set(MC_ADDTAG, tag.len(), tag.as_ptr() as usize),
            ME_NOERR
        );
    }
    assert_eq!(api.detect(), ME_NOERR);
    let (_, last) = run_frames(api);
    assert_eq!(last, ME_EMPTYSTREAM);
    assert_eq!(api.close(), ME_NOERR);
    assert_eq!(api.end(), ME_NOERR);

    let cb = callbacks();
    let main = std::thread::current().id();
    // Everything from the first call without a buffer on belongs to the
    // close, on the caller's thread.
    let first_null = cb.writes.iter().position(|write| write.0 == Out::Null);
    let first_null = first_null.expect("a closing call");
    assert!(cb.writes[first_null..].iter().all(|write| write.1 == main));
    let calls = cb.writes.iter().map(|write| write.0).collect();
    (calls, cb.output.clone())
}

/// `MC_OUTDEV_USERFUNC_WITHVBRTAG`: the calls at the close, and the same
/// file as the file device writes.
#[test]
fn user_output_with_vbr_tag() {
    let _serial = serial();
    let tag = *b"TAG.";
    let run = |vb: bool, name: &str, threads: usize, device: u32, null_result, tag| {
        if vb {
            user_output_session(Vb, name, threads, device, null_result, tag)
        } else {
            user_output_session(C, name, threads, device, null_result, tag)
        }
    };
    fn tail(calls: &[Out], n: usize) -> &[Out] {
        &calls[calls.len() - n..]
    }
    fn nulls(calls: &[Out]) -> usize {
        calls.iter().filter(|out| **out == Out::Null).count()
    }
    const WITH_TAG: u32 = MC_OUTDEV_USERFUNC_WITHVBRTAG;

    for threads in [1, 3] {
        for vb in [false, true] {
            // VBR: a seek, the tag frame, the closing call.
            let (calls, output) = run(vb, "v4-mix", threads, WITH_TAG, None, None);
            let tag_frame = match tail(&calls, 3) {
                [Out::Null, Out::Write(length), Out::Null] => *length as usize,
                other => panic!("calls at the close: {other:?}"),
            };
            assert_eq!(nulls(&calls), 2);
            if threads == 1 {
                assert_reference("v4-mix", &output);
            }
            let with_tag = output;

            // The same with data to append: it comes before the seek.
            let (calls, output) = run(vb, "v4-mix", threads, WITH_TAG, None, Some(&tag[..]));
            assert_eq!(
                tail(&calls, 4),
                [
                    Out::Write(4),
                    Out::Null,
                    Out::Write(tag_frame as u32),
                    Out::Null
                ]
            );
            assert_eq!(nulls(&calls), 2);
            assert_eq!(output.len(), with_tag.len() + 4);
            assert_eq!(&output[with_tag.len()..], tag);

            // A function that answers the seek with ME_NOERR gets no tag,
            // and then the closing call.
            let (calls, output) = run(vb, "v4-mix", threads, WITH_TAG, Some(ME_NOERR), None);
            assert_eq!(tail(&calls, 2), [Out::Null, Out::Null]);
            assert_eq!(nulls(&calls), 2);
            assert!(output[..tag_frame].iter().all(|&b| b == 0));
            assert_eq!(output[tag_frame..], with_tag[tag_frame..]);

            // Without the seek the place of the tag stays zero.
            let (calls, output) = run(vb, "v4-mix", threads, MC_OUTDEV_USERFUNC, None, None);
            assert_eq!(nulls(&calls), 1);
            assert_eq!(calls.last(), Some(&Out::Null));
            assert!(output[..tag_frame].iter().all(|&b| b == 0));
            assert_eq!(output[tag_frame..], with_tag[tag_frame..]);

            // CBR has no tag: only the closing call.
            let (calls, output) = run(vb, "default-mix", threads, WITH_TAG, None, None);
            assert_eq!(nulls(&calls), 1);
            assert_eq!(calls.last(), Some(&Out::Null));
            assert_reference("default-mix", &output);
        }
    }
}

/// The RIFF formats through user functions: the header's place is written
/// byte by byte while `MPGE_detectConfigure()` runs, and the header itself
/// after the seek at the close.
#[test]
fn user_output_riff() {
    let _serial = serial();
    for (name, header) in [("riff-wave", 70), ("riff-rmp", 20)] {
        let case = case(name);

        // A device that can seek gets the same file as the file device.
        start(C, 1);
        configure(C, &case.opts);
        set_user_input(C, &case, true);
        set_user_output(C, MC_OUTDEV_USERFUNC_WITHVBRTAG);
        let info = *b"INAMname";
        assert_eq!(
            C.set(MC_RIFF_INFO, 0, info.as_ptr() as usize),
            ME_PARAMERROR
        );
        assert_eq!(C.detect(), ME_NOERR);
        {
            let cb = callbacks();
            assert_eq!(cb.writes.len(), header);
            assert!(cb.writes.iter().all(|write| write.0 == Out::Write(1)));
            assert!(cb.output.iter().all(|&b| b == 0));
        }
        let (_, last) = run_frames(C);
        assert_eq!(last, ME_EMPTYSTREAM);
        let before = callbacks().writes.len();
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        {
            let cb = callbacks();
            let at_close: Vec<Out> = cb.writes[before..].iter().map(|write| write.0).collect();
            let seek = at_close.iter().position(|out| *out == Out::Null).unwrap();
            assert_eq!(at_close.last(), Some(&Out::Null));
            // Between the seek and the closing call: the header, field by
            // field.
            let fields = &at_close[seek + 1..at_close.len() - 1];
            let bytes: u32 = fields
                .iter()
                .map(|out| match out {
                    Out::Write(length) => *length,
                    Out::Null => panic!("a third call without a buffer"),
                })
                .sum();
            assert_eq!(bytes as usize, header);
            assert_eq!(fields.len(), if header == 70 { 22 } else { 5 });
            assert_eq!(&cb.output[..4], b"RIFF");
            assert_reference(name, &cb.output);
        }

        // A device that cannot seek keeps the zeros, and gets the closing
        // call only.
        start(C, 1);
        configure(C, &case.opts);
        set_user_input(C, &case, true);
        set_user_output(C, MC_OUTDEV_USERFUNC);
        assert_eq!(C.detect(), ME_NOERR);
        assert_eq!(callbacks().writes.len(), header);
        let (_, last) = run_frames(C);
        assert_eq!(last, ME_EMPTYSTREAM);
        let before = callbacks().writes.len();
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        let cb = callbacks();
        let at_close: Vec<Out> = cb.writes[before..].iter().map(|write| write.0).collect();
        assert_eq!(at_close, [Out::Null]);
        assert!(cb.output[..header].iter().all(|&b| b == 0));
    }
}

/// A null function given to `MPGE_setConfigureVB()` is found only when it
/// is called: upstream's thunk answers for it.
#[test]
fn vb_null_functions() {
    let _serial = serial();
    for threads in [1, 3] {
        start(Vb, threads);
        let user = MCP_INPDEV_USERFUNC {
            pUserFunc: None,
            nSize: MC_INPDEV_MEMORY_NOSIZE,
            nBit: 16,
            nFreq: 44100,
            nChn: 2,
        };
        *callbacks() = Callbacks::new();
        let ret = Vb.set(
            MC_INPUTFILE,
            MC_INPDEV_USERFUNC as usize,
            (&raw const user) as usize,
        );
        assert_eq!(ret, ME_NOERR);
        set_user_output(Vb, MC_OUTDEV_USERFUNC);
        assert_eq!(Vb.detect(), ME_NOERR);
        // Every read fails, which is the end of the input: only padding is
        // encoded.
        let (frames, last) = run_frames(Vb);
        assert_eq!((frames, last), (2, ME_EMPTYSTREAM));
        assert_eq!(Vb.close(), ME_NOERR);
        assert_eq!(Vb.end(), ME_NOERR);
        assert!(callbacks().reads.is_empty());
        assert!(!callbacks().output.is_empty());

        // The same for the output: every write fails.
        let case = case("len-100ms");
        start(Vb, threads);
        set_user_input(Vb, &case, true);
        assert_eq!(
            Vb.set(MC_OUTPUTFILE, MC_OUTDEV_USERFUNC as usize, 0),
            ME_NOERR
        );
        assert_eq!(Vb.detect(), ME_NOERR);
        let (_, last) = run_frames(Vb);
        assert_failed_writes(threads, last, Vb.close());
        assert_eq!(Vb.end(), ME_NOERR);
        assert!(callbacks().writes.is_empty());
    }
}

/// What a session whose output function fails comes to, as in upstream.
fn assert_failed_writes(threads: usize, last_frame: MERET, closed: MERET) {
    if threads == 1 {
        // One thread reports the failed write at once, as an internal
        // error, and then closes normally.
        assert_eq!(last_frame, ME_INTERNALERROR);
        assert_eq!(closed, ME_NOERR);
    } else {
        // The threads write behind the caller's back: the call after the
        // failed write reports it, unless the input was so short that it
        // ended first. MPGE_closeCoder() reports it in any case.
        assert!(last_frame == ME_INTERNALERROR || last_frame == ME_EMPTYSTREAM);
        assert_eq!(closed, ME_WRITEERROR);
    }
}

/// A failing output function, and that the output is closed all the same.
#[test]
fn write_errors() {
    let _serial = serial();
    let case = case("default-mix");
    let nulls = || {
        let cb = callbacks();
        cb.writes.iter().filter(|w| w.0 == Out::Null).count()
    };
    // Several rounds: with threads, which of them meets the failure, and
    // when, differs from run to run.
    for round in 0..40 {
        let threads = [1, 3, 2, 0][round % 4];

        // Frame by frame. Upstream's caller can wait forever here once the
        // threads have ended; this one is told.
        start(C, threads);
        set_user_input(C, &case, true);
        set_user_output(C, MC_OUTDEV_USERFUNC);
        callbacks().fail_writes = true;
        assert_eq!(C.detect(), ME_NOERR);
        let (frames, last) = run_frames(C);
        assert_eq!(last, ME_INTERNALERROR);
        assert!(frames < 20, "reported {frames} frames late");
        // The answer stays the same.
        assert_eq!(C.frame(), ME_INTERNALERROR);
        if threads != 1 {
            // The threads go on with the frames they have, and write no
            // more: the function was called once.
            std::thread::sleep(Duration::from_millis(20));
            assert_eq!(C.frame(), ME_INTERNALERROR);
            assert_eq!(callbacks().writes.len(), 1);
        }
        assert_failed_writes(threads, last, C.close());
        // Upstream leaves the output open after an error of the threads;
        // here the function gets its closing call in any case.
        assert_eq!(nulls(), 1);
        assert_eq!(C.end(), ME_NOERR);

        // The whole track at once.
        start(C, threads);
        set_user_input(C, &case, true);
        set_user_output(C, MC_OUTDEV_USERFUNC);
        callbacks().fail_writes = true;
        assert_eq!(C.detect(), ME_NOERR);
        let track = C.track();
        let closed = C.close();
        if threads == 1 {
            assert_eq!((track, closed), (ME_INTERNALERROR, ME_NOERR));
        } else {
            // The threads end at their failed writes, and the close does
            // not wait for the rest of the input. It returns what the
            // threads ended with, or, when its own last write fails as
            // well, an internal error; both as in upstream.
            assert_eq!(track, ME_NOERR);
            assert!(closed == ME_WRITEERROR || closed == ME_INTERNALERROR);
            let cb = callbacks();
            assert!(cb.pos < cb.pcm.len());
        }
        assert_eq!(nulls(), 1);
        assert_eq!(C.end(), ME_NOERR);

        // The next session is a normal one.
        if round % 8 < 4 {
            let (_, output) =
                user_output_session(C, "default-mix", threads, MC_OUTDEV_USERFUNC, None, None);
            assert_reference("default-mix", &output);
        }
    }
}

#[test]
fn failed_detect_then_close_and_end() {
    let _serial = serial();
    let dir = scratch("failed");
    let wav = dir.join("in.wav");
    let case = case("len-100ms");
    std::fs::write(&wav, case.wav()).unwrap();
    let text = dir.join("text.wav");
    std::fs::write(&text, b"this is not a sound file\n").unwrap();
    let missing = dir.join("missing.wav");
    let out = dir.join("out.mp3");
    let nowhere = dir.join("no").join("such").join("dir.mp3");

    // 0 threads: the default, one per CPU, as a client that sets nothing
    // gets it.
    for threads in [0, 1, 2] {
        for (input, output, expected) in [
            (&missing, &out, ME_INFILE_NOFOUND),
            (&text, &out, ME_WAVETYPE_ERR),
            (&wav, &nowhere, ME_OUTFILE_NOFOUND),
        ] {
            start(C, threads);
            set_files(C, input, output);
            assert_eq!(C.detect(), expected);
            // What the documentation's sample does after a failure.
            assert_eq!(C.frame(), ME_INTERNALERROR);
            assert_eq!(C.close(), ME_NOERR);
            assert_eq!(C.end(), ME_NOERR);
        }

        // Settings that are refused after input and output were opened:
        // the close still reaches the output function.
        start(C, threads);
        set_user_input(C, &case, true);
        set_user_output(C, MC_OUTDEV_USERFUNC);
        // A refused count of CPUs leaves the encoder without threads to
        // set up.
        assert_eq!(C.set(MC_CPU, -1i32 as u32 as usize, 0), ME_PARAMERROR);
        assert_eq!(C.detect(), ME_PARAMERROR);
        assert_eq!(C.track(), ME_INTERNALERROR);
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        {
            let cb = callbacks();
            let nulls: Vec<Out> = cb.writes.iter().map(|write| write.0).collect();
            assert_eq!(nulls, [Out::Null]);
            assert!(cb.reads.is_empty());
        }

        // The same session can be put right and used.
        start(C, threads);
        set_files(C, &missing, &out);
        assert_eq!(C.detect(), ME_INFILE_NOFOUND);
        configure(C, &case.opts);
        set_files(C, &wav, &out);
        assert_eq!(C.detect(), ME_NOERR);
        let (_, last) = run_frames(C);
        assert_eq!(last, ME_EMPTYSTREAM);
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        let data = std::fs::read(&out).unwrap();
        let reference = encode_files(C, &dir, &case, 1);
        assert!(same_but_byte_3(&data, &reference));
    }
}

#[test]
fn wrong_call_orders() {
    let _serial = serial();
    let dir = scratch("orders");
    let case = case("default-mix");
    let wav = dir.join("in.wav");
    std::fs::write(&wav, case.wav()).unwrap();
    let out = dir.join("out.mp3");
    let reference = encode_files(C, &dir, &case, 1);

    for threads in [1, 3, 0] {
        // Nothing set up: nothing to encode or close.
        assert_eq!(C.init(), ME_NOERR);
        assert_eq!(C.frame(), ME_INTERNALERROR);
        assert_eq!(C.track(), ME_INTERNALERROR);
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        // Without a file name there is no input.
        assert_eq!(C.detect(), ME_INFILE_NOFOUND);
        assert_eq!(C.close(), ME_NOERR);

        // A second MPGE_detectConfigure(), and settings after the first.
        start(C, threads);
        configure(C, &case.opts);
        set_files(C, &wav, &out);
        assert_eq!(C.detect(), ME_NOERR);
        assert_eq!(C.detect(), ME_INTERNALERROR);
        assert_eq!(C.set(MC_BITRATE, 64, 0), ME_PARAMERROR);
        assert_eq!(
            C.set(MC_ENCODEMODE, MC_MODE_MONO as usize, 0),
            ME_PARAMERROR
        );
        assert_eq!(C.set(MC_CPU, 7, 0), ME_PARAMERROR);
        let name = c_path(&dir.join("other.mp3"));
        let ret = C.set(
            MC_OUTPUTFILE,
            MC_OUTDEV_FILE as usize,
            name.as_ptr() as usize,
        );
        assert_eq!(ret, ME_PARAMERROR);
        assert_eq!(get_string(C, MG_OUTPUTFILE), c_path(&out).as_bytes());
        // Data for the end of the file is still taken.
        let tag = *b"TAGGED";
        assert_eq!(C.set(MC_ADDTAG, 3, tag.as_ptr() as usize), ME_NOERR);

        // Frames, then the end, again and again; then the track.
        let (frames, last) = run_frames(C);
        assert_eq!(last, ME_EMPTYSTREAM);
        assert!(frames > 10);
        for _ in 0..3 {
            assert_eq!(C.frame(), ME_EMPTYSTREAM);
        }
        let track = C.track();
        assert_eq!(
            track,
            if threads == 1 {
                ME_NOERR
            } else {
                ME_INTERNALERROR
            }
        );
        assert_eq!(C.set(MC_ADDTAG, 3, tag[3..].as_ptr() as usize), ME_NOERR);
        assert_eq!(C.close(), ME_NOERR);
        // Closed: nothing more to do, and nothing to encode.
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.frame(), ME_INTERNALERROR);
        assert_eq!(C.track(), ME_INTERNALERROR);
        assert_eq!(C.end(), ME_NOERR);
        assert_eq!(C.close(), ME_NOERR);
        let data = std::fs::read(&out).unwrap();
        let (data, appended) = data.split_at(data.len() - tag.len());
        assert_eq!(appended, tag);
        assert!(same_but_byte_3(data, &reference), "{threads} threads");

        // The track, then frames and the track again.
        start(C, threads);
        configure(C, &case.opts);
        set_files(C, &wav, &out);
        assert_eq!(C.detect(), ME_NOERR);
        assert_eq!(C.track(), ME_NOERR);
        if threads == 1 {
            assert_eq!(C.frame(), ME_EMPTYSTREAM);
            assert_eq!(C.track(), ME_NOERR);
        } else {
            assert_eq!(C.frame(), ME_INTERNALERROR);
            assert_eq!(C.track(), ME_INTERNALERROR);
        }
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        let data = std::fs::read(&out).unwrap();
        assert!(same_but_byte_3(&data, &reference), "{threads} threads");

        // Some frames, then the track for the rest.
        start(C, threads);
        configure(C, &case.opts);
        set_files(C, &wav, &out);
        assert_eq!(C.detect(), ME_NOERR);
        for _ in 0..5 {
            assert_eq!(C.frame(), ME_NOERR);
        }
        if threads == 1 {
            assert_eq!(C.track(), ME_NOERR);
            assert_eq!(C.close(), ME_NOERR);
            let data = std::fs::read(&out).unwrap();
            assert!(same_but_byte_3(&data, &reference));
        } else {
            assert_eq!(C.track(), ME_INTERNALERROR);
            assert_eq!(C.close(), ME_NOERR);
        }
        assert_eq!(C.end(), ME_NOERR);
    }
}

/// Stopping in the middle: `MPGE_closeCoder()` before the input has ended,
/// as the Delphi component does on abort.
#[test]
fn early_stop() {
    let _serial = serial();
    let dir = scratch("stop");
    let case = case("default-mix");
    let wav = dir.join("in.wav");
    std::fs::write(&wav, case.wav()).unwrap();
    let out = dir.join("out.mp3");
    let whole = encode_files(C, &dir, &case, 1);

    for threads in [1, 3, 0] {
        for frames in [0, 1, 7, 40] {
            start(C, threads);
            set_files(C, &wav, &out);
            assert_eq!(C.detect(), ME_NOERR);
            for _ in 0..frames {
                assert_eq!(C.frame(), ME_NOERR);
            }
            // With threads the frame is counted just after
            // MPGE_processFrame() has returned.
            let counted = get_int(C, MG_FRAME).unwrap();
            assert!(counted == frames || (threads != 1 && counted == frames - 1));
            assert_eq!(C.close(), ME_NOERR);
            assert_eq!(C.end(), ME_NOERR);
            // The file is closed and holds the start of the whole stream,
            // but for the last frames, whose bits may reach back.
            let data = std::fs::read(&out).unwrap();
            assert!(data.len() < whole.len());
            let settled = 400 * (frames as usize).saturating_sub(2);
            assert!(data.len() >= settled);
            assert_eq!(data[..settled], whole[..settled]);
        }
    }
    // And the next session is a normal one.
    assert_eq!(encode_files(C, &dir, &case, 0).len(), whole.len());
}

/// A session that is never closed: `MPGE_initializeWork()` gives it up
/// without waiting and without calling its user functions any more.
#[test]
fn unclosed_sessions_are_given_up() {
    let _serial = serial();
    let dir = scratch("unclosed");
    let short = case("len-100ms");
    let case = case("default-mix");

    for (threads, track) in [(1, false), (3, false), (0, false), (3, true), (1, true)] {
        start(C, threads);
        set_user_input(C, &case, false);
        set_user_output(C, MC_OUTDEV_USERFUNC);
        assert_eq!(C.detect(), ME_NOERR);
        if track {
            assert_eq!(C.track(), ME_NOERR);
        } else {
            for _ in 0..5 {
                assert_eq!(C.frame(), ME_NOERR);
            }
        }
        // No MPGE_closeCoder(); MPGE_endCoder() alone closes nothing.
        assert_eq!(C.end(), ME_NOERR);
        assert_eq!(C.init(), ME_NOERR);
        // The threads of the old session may be finishing a frame.
        std::thread::sleep(Duration::from_millis(300));
        let (reads, writes) = {
            let cb = callbacks();
            (cb.reads.len(), cb.writes.len())
        };
        // A whole session in between, with files.
        let data = encode_files(C, &dir, &short, threads);
        assert!(same_but_byte_3(&data, &encode_files(C, &dir, &short, 1)));
        std::thread::sleep(Duration::from_millis(100));
        let cb = callbacks();
        assert_eq!((cb.reads.len(), cb.writes.len()), (reads, writes));
        // The old session's output never got its closing call.
        if !(threads == 1 && track) {
            assert!(cb.writes.iter().all(|write| write.0 != Out::Null));
        }
    }
}

/// `MPGE_getConfigure()`, `MPGE_getVersion()` and `MPGE_getUnitStates()`
/// from a second thread while the first is inside `MPGE_processTrack()`
/// with one thread, where that call lasts for the whole input.
#[test]
fn progress_from_a_second_thread() {
    let _serial = serial();
    let case = case("default-mix");
    for threads in [1, 3] {
        start(C, threads);
        set_user_input(C, &case, true);
        set_user_output(C, MC_OUTDEV_USERFUNC);
        // The input function holds the encoder up at its tenth call until
        // the poller has seen a frame: if the poller had to wait for the
        // encoder, neither would go on.
        callbacks().gate_at = Some(10);
        POLLED_FRAME.store(0, Ordering::SeqCst);
        GATE_TIMED_OUT.store(false, Ordering::SeqCst);
        assert_eq!(C.detect(), ME_NOERR);
        let total = get_int(C, MG_COUNT_FRAME).unwrap();

        let done = std::sync::Arc::new(AtomicBool::new(false));
        let poller = {
            let done = std::sync::Arc::clone(&done);
            std::thread::spawn(move || {
                let mut last = 0;
                let mut polls = 0u32;
                while !done.load(Ordering::SeqCst) {
                    let frame = get_int(C, MG_FRAME).unwrap();
                    let count = get_int(C, MG_COUNT_FRAME).unwrap();
                    assert!(frame >= last, "frames count upwards");
                    assert!(frame <= count);
                    last = frame;
                    POLLED_FRAME.fetch_max(frame, Ordering::SeqCst);
                    // Settings can be read as well.
                    assert_eq!(get_int(C, MG_BITRATE), Ok(128));
                    assert_eq!(get_int(Vb, MG_NUM_OF_SAMPLES), Ok(1152));
                    assert_eq!(get_string(C, MG_OUTPUTFILE), b".mp3");
                    let mut vercode = 0;
                    let mut verstring = [0u8; MGV_BUFLENGTH];
                    C.version(&mut vercode, verstring.as_mut_ptr().cast());
                    assert_eq!(vercode, 0x313);
                    let mut unit = 0;
                    Vb.units(&mut unit);
                    assert_ne!(unit, 0);
                    polls += 1;
                    std::thread::yield_now();
                }
                (last, polls)
            })
        };

        assert_eq!(C.track(), ME_NOERR);
        // With threads the track is encoded behind the caller's back, and
        // this waits for it.
        assert_eq!(C.close(), ME_NOERR);
        done.store(true, Ordering::SeqCst);
        let (last, polls) = poller.join().unwrap();
        assert!(
            !GATE_TIMED_OUT.load(Ordering::SeqCst),
            "the poller was held up"
        );
        assert!(last > 0 && polls > 1);
        assert_eq!(get_int(C, MG_FRAME), Ok(total));
        assert_eq!(C.end(), ME_NOERR);
        assert_reference("default-mix", &callbacks().output);
    }
}

/// API calls from inside a user function: reading works, and what needs the
/// encoder is refused instead of waiting for itself.
#[test]
fn calls_from_inside_a_user_function() {
    let _serial = serial();
    let case = case("default-mix");
    for threads in [1, 3] {
        start(C, threads);
        set_user_input(C, &case, true);
        set_user_output(C, MC_OUTDEV_USERFUNC);
        callbacks().reenter_at = Some(8);
        assert_eq!(C.detect(), ME_NOERR);
        let (_, last) = run_frames(C);
        assert_eq!(last, ME_EMPTYSTREAM);
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        let cb = callbacks();
        assert_eq!(
            cb.reentered,
            [
                ME_NOERR,
                ME_INTERNALERROR,
                ME_INTERNALERROR,
                ME_INTERNALERROR,
                ME_INTERNALERROR,
                ME_INTERNALERROR,
                ME_INTERNALERROR,
                ME_INTERNALERROR,
                1
            ]
        );
        // The session went on untouched.
        assert_reference("default-mix", &cb.output);
    }
}

#[test]
fn two_sessions_one_after_the_other() {
    let _serial = serial();
    let dir = scratch("two");
    // The second one must not inherit anything from the first: bitrate,
    // mode, VBR, output frequency, tags.
    for threads in [1, 0] {
        let first = case("v4-vb");
        let wav = dir.join(first.wav_name());
        std::fs::write(&wav, first.wav()).unwrap();
        let mp3 = dir.join("first.mp3");
        start(C, threads);
        configure(C, &first.opts);
        assert_eq!(C.set(MC_ENCODEMODE, MC_MODE_STEREO as usize, 0), ME_NOERR);
        assert_eq!(C.set(MC_OUTFREQ, 32000, 0), ME_NOERR);
        let tag = [b'x'; 128];
        assert_eq!(C.set(MC_ADDTAG, 128, tag.as_ptr() as usize), ME_NOERR);
        set_files(C, &wav, &mp3);
        assert_eq!(C.detect(), ME_NOERR);
        assert_eq!(run_frames(C).1, ME_EMPTYSTREAM);
        assert_eq!(C.close(), ME_NOERR);
        assert_eq!(C.end(), ME_NOERR);
        assert!(std::fs::read(&mp3).unwrap().ends_with(&tag));

        for name in ["default-mix", "mono-burst", "riff-wave"] {
            let second = case(name);
            let data = encode_files(Vb, &dir, &second, threads);
            if threads == 1 {
                assert_reference(name, &data);
            } else {
                assert!(same_but_byte_3(&data, &encode_files(C, &dir, &second, 1)));
            }
        }
    }
}
