/*
 * Ported from engine/gogo.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * from file_io/gogo_io.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * and from win/vbapi.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The one encoder of the process: upstream's globals `RO`, `RW` and `BE`
//! and the statics of gogo_io.c and vbapi.c, and the rules by which the
//! exported functions reach them from any thread.
//!
//! Upstream's functions check nothing: called in the wrong order, or from
//! two threads at once, they work on whatever the globals hold. A program
//! that replaces the DLL under an existing host must not crash or hang
//! where upstream happened to get away with it, so:
//!
//! - [`SESSION`] holds the encoder. Every function that changes it locks
//!   the session for the whole call; two such calls from two threads run
//!   one after the other.
//! - [`CONFIG`] holds a copy of everything `MPGE_getConfigure()` answers,
//!   refreshed whenever a setting changes. Reading it never waits for the
//!   encoder, so progress can be polled from another thread, or from inside
//!   a callback, while `MPGE_processFrame()` or `MPGE_processTrack()` runs.
//! - The user functions run on the thread that is inside the API call, or
//!   on an encoder thread while that thread waits for it. An API call made
//!   from inside a user function could therefore never get the session; it
//!   is refused with `ME_INTERNALERROR` instead of waiting.
//! - A small record of how far the session has come ([`Session::opened`]
//!   and so on) turns the calls that upstream's code does not survive into
//!   error returns.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rgogo_core::api::*;
use rgogo_core::encoder::Progress;
use rgogo_core::state::OutputDevice;
use rgogo_io::{Input, MAX_FILE_LEN, Mpge, Output, UserInput, UserInputFunc, UserOutputFunc};

use crate::api::{MCP_INPDEV_USERFUNC, MPGE_CALLBACK_VB, MPGE_USERFUNC};
use crate::fpu::CallerFpuState;
use crate::path::from_ansi;

static SESSION: Mutex<Option<Session>> = Mutex::new(None);
static CONFIG: Mutex<Option<Config>> = Mutex::new(None);

thread_local! {
    /// Whether this thread is inside a user function.
    static IN_CALLBACK: Cell<bool> = const { Cell::new(false) };
}

/// The builds abort on a panic, so a poisoned mutex is never seen outside
/// of tests; there the data is still what the next test resets.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Marks the thread as inside a user function until dropped.
struct InCallback {
    outer: bool,
}

impl InCallback {
    fn enter() -> Self {
        Self {
            outer: IN_CALLBACK.replace(true),
        }
    }
}

impl Drop for InCallback {
    fn drop(&mut self) {
        IN_CALLBACK.set(self.outer);
    }
}

/// A user function as `MPGE_setConfigure()` or `MPGE_setConfigureVB()` got
/// it.
///
/// The second case stands for vbapi.c's statics `g_src_cbfunc` and
/// `g_dst_cbfunc` with their thunks `mpge_src_cbfunc()` and
/// `mpge_dst_cbfunc()`: the encoder is given a function in any case, and a
/// null pointer only shows when it is called.
#[derive(Clone, Copy)]
enum UserFunc {
    C(MPGE_USERFUNC),
    Vb(Option<MPGE_CALLBACK_VB>),
}

impl UserFunc {
    /// Calls the function as upstream does: with the x87 control word of
    /// the caller of `MPGE_initializeWork()`.
    ///
    /// Ported from `read_input_user_func()` and `write_output_user_func()`
    /// in gogo_io.c, and from `mpge_src_cbfunc()` and `mpge_dst_cbfunc()`
    /// in vbapi.c.
    fn call(self, buf: *mut c_void, length: u32) -> Meret {
        let _in_callback = InCallback::enter();
        let _fpu = CallerFpuState::enter();
        match self {
            // SAFETY: the caller of MPGE_setConfigure() gave this pointer as
            // a function of this type and keeps it callable while the
            // encoder is open; `buf` and `length` are what the protocol of
            // the user functions says.
            UserFunc::C(func) => unsafe { func(buf, length) },
            // SAFETY: as above, for MPGE_setConfigureVB().
            UserFunc::Vb(Some(func)) => unsafe { func(buf, length) },
            UserFunc::Vb(None) => ME_INTERNALERROR,
        }
    }

    fn input(self) -> UserInputFunc {
        Box::new(move |buf| self.call(buf.as_mut_ptr().cast(), buf.len() as u32))
    }

    fn output(self) -> UserOutputFunc {
        Box::new(move |data| match data {
            Some(data) => self.call(data.as_ptr().cast_mut().cast(), data.len() as u32),
            None => self.call(std::ptr::null_mut(), 0),
        })
    }
}

/// The user function in `pointer`, which came through the entry points for
/// C (`vb` false) or for Visual Basic; `None` is `MPGE_NULL_FUNC`.
fn user_func(pointer: Option<MPGE_USERFUNC>, vb: bool) -> Option<UserFunc> {
    if vb {
        // SAFETY: both are pointers to functions; which calling convention
        // the function has is what the entry point says, as upstream's cast
        // to MPGE_CALLBACK_VB does.
        let func = unsafe {
            std::mem::transmute::<Option<MPGE_USERFUNC>, Option<MPGE_CALLBACK_VB>>(pointer)
        };
        Some(UserFunc::Vb(func))
    } else {
        pointer.map(UserFunc::C)
    }
}

/// Reads a file name of the API; `None` for a null pointer, which upstream
/// does not survive.
///
/// No more than `MAX_FILE_LEN` bytes are read: a name without a NUL among
/// them is too long for upstream's buffers, and what was read is enough for
/// it to be refused.
///
/// # Safety
///
/// `name` is null or points to a C string.
unsafe fn file_name(name: *const u8) -> Option<Vec<u8>> {
    if name.is_null() {
        return None;
    }
    let mut bytes = Vec::with_capacity(MAX_FILE_LEN);
    for i in 0..MAX_FILE_LEN {
        // SAFETY: every byte before this one was not the NUL, so this one
        // belongs to the string.
        let byte = unsafe { name.add(i).read() };
        if byte == 0 {
            break;
        }
        bytes.push(byte);
    }
    Some(bytes)
}

/// What became of the writes of a session that encodes with threads.
#[derive(Default)]
struct Writes {
    /// The output did not take what an encoder thread wrote.
    failed: AtomicBool,
    /// `MPGE_processTrack()` started the threads.
    by_track: AtomicBool,
}

/// The output of a session that encodes with threads, between the encoder
/// and the device.
///
/// In upstream a thread whose write fails ends at once. Frame by frame, the
/// threads are also what answers `MPGE_processFrame()`: when the last of
/// them has ended that way (a full disk is enough), the next call waits for
/// an answer that never comes, and the host hangs. So while frames are
/// encoded one by one, a failed write is recorded and hidden from the
/// threads, which go on without writing any more; `MPGE_processFrame()`
/// returns `ME_INTERNALERROR` from then on, as it does at once with one
/// thread, and `MPGE_closeCoder()` returns `ME_WRITEERROR`, as upstream's
/// does when it gets that far.
///
/// After `MPGE_processTrack()` nothing waits for the threads but
/// `MPGE_closeCoder()`, which should not have to wait for the rest of the
/// input: there a failed write ends the thread, as in upstream.
struct GuardedOutput {
    inner: Box<dyn OutputDevice>,
    writes: Arc<Writes>,
}

impl OutputDevice for GuardedOutput {
    fn write(&mut self, buf: &[u8]) -> usize {
        if self.writes.by_track.load(Ordering::SeqCst) {
            return self.inner.write(buf);
        }
        if !self.writes.failed.load(Ordering::SeqCst) {
            if self.inner.write(buf) == buf.len() {
                return buf.len();
            }
            self.writes.failed.store(true, Ordering::SeqCst);
        }
        buf.len()
    }
}

/// Which of `MPGE_processFrame()` and `MPGE_processTrack()` has started
/// the encoding.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Started {
    Frames,
    Track,
}

/// The encoder and how far the calls have come.
pub(crate) struct Session {
    mpge: Mpge,
    /// The frame counters of `mpge`, for [`Config`].
    progress: Progress,
    /// `MPGE_detectConfigure()` was called and `MPGE_closeCoder()` was not
    /// yet: devices may be open and encoder threads may exist.
    opened: bool,
    /// That `MPGE_detectConfigure()` succeeded: frames can be encoded.
    detected: bool,
    started: Option<Started>,
    /// What `MPGE_processFrame()` returned when the stream ended; it
    /// returns the same from then on.
    ended: Option<Meret>,
    /// The record of the [`GuardedOutput`], while one is installed.
    writes: Option<Arc<Writes>>,
}

impl Session {
    fn new() -> Self {
        let mpge = Mpge::new();
        let progress = mpge.encoder().shared().progress();
        Self {
            mpge,
            progress,
            opened: false,
            detected: false,
            started: None,
            ended: None,
            writes: None,
        }
    }

    /// Whether the session encodes with threads of its own.
    fn threaded(&self) -> bool {
        self.mpge.encoder().ro().n_thread > 1
    }

    /// Whether a write of an encoder thread has failed behind a
    /// [`GuardedOutput`].
    fn write_failed(&self) -> bool {
        self.writes
            .as_ref()
            .is_some_and(|writes| writes.failed.load(Ordering::SeqCst))
    }

    /// Copies what `MPGE_getConfigure()` answers to [`CONFIG`].
    fn publish(&self) {
        // Every key of gogo.h, and every key rgogo adds, lies in these
        // ranges.
        let numbers = (3..64)
            .chain(1000..1016)
            .filter_map(|key| self.mpge.get_configure(key).map(|value| (key, value)))
            .collect();
        *lock(&CONFIG) = Some(Config {
            numbers,
            input_file: self.mpge.input_file_name().to_vec(),
            output_file: self.mpge.output_file_name().to_vec(),
            progress: self.progress.clone(),
        });
    }

    /// Ported from `MPGE_setConfigure()` in gogo.c and
    /// `MPGE_setConfigureVB()` in vbapi.c: the keys whose `dwPara2` is a
    /// pointer are taken apart here, the others are the encoder's.
    ///
    /// Once `MPGE_detectConfigure()` has succeeded, only the data written
    /// when the output is closed (`MC_ADDTAG`, `MC_RIFF_INFO`) is still
    /// accepted. Upstream accepts every key at any time; most then change
    /// nothing, and some change settings the running encoder depends on.
    /// Its documentation says the function cannot be used any more then.
    ///
    /// # Safety
    ///
    /// `para2` must be what the key asks for: a C string, a `struct
    /// MCP_INPDEV_USERFUNC`, a user function, or `para1` bytes of data.
    pub(crate) unsafe fn set_configure(
        &mut self,
        mode: usize,
        para1: usize,
        para2: usize,
        vb: bool,
    ) -> Meret {
        // UPARAM has 32 bits in upstream; a 64-bit caller that declares it
        // so leaves the upper half of the register undefined.
        let mode = mode as u32;
        let para1 = para1 as u32;
        if self.detected && !matches!(mode, MC_ADDTAG | MC_RIFF_INFO) {
            return ME_PARAMERROR;
        }
        let ret = match (mode, para1) {
            (MC_INPUTFILE, MC_INPDEV_FILE | MC_INPDEV_LIBSND) => {
                // SAFETY: for these devices `para2` is the file name.
                let Some(name) = (unsafe { file_name(para2 as *const u8) }) else {
                    return ME_PARAMERROR;
                };
                let path = from_ansi(&name);
                self.mpge.set_input(if para1 == MC_INPDEV_FILE {
                    Input::File { path, name }
                } else {
                    Input::LibSnd { path, name }
                })
            }
            (MC_INPUTFILE, MC_INPDEV_USERFUNC) => {
                let user = para2 as *const MCP_INPDEV_USERFUNC;
                if user.is_null() {
                    return ME_PARAMERROR;
                }
                // The structure is copied here; the caller's may be a local
                // variable.
                // SAFETY: for this device `para2` points to the structure.
                let user = unsafe { user.read_unaligned() };
                self.mpge.set_input(Input::UserFunc(UserInput {
                    func: user_func(user.pUserFunc, vb).map(UserFunc::input),
                    size: user.nSize,
                    bits: user.nBit,
                    freq: user.nFreq,
                    channels: user.nChn,
                }))
            }
            (MC_OUTPUTFILE, MC_OUTDEV_FILE) => {
                // SAFETY: for this device `para2` is the file name.
                let Some(name) = (unsafe { file_name(para2 as *const u8) }) else {
                    return ME_PARAMERROR;
                };
                let path = from_ansi(&name);
                self.mpge.set_output(Output::File { path, name })
            }
            (MC_OUTPUTFILE, MC_OUTDEV_USERFUNC | MC_OUTDEV_USERFUNC_WITHVBRTAG) => {
                // SAFETY: for these devices `para2` is a user function or
                // null, and a pointer to a function has the size and the
                // null value of an address.
                let pointer = unsafe { std::mem::transmute::<usize, Option<MPGE_USERFUNC>>(para2) };
                self.mpge.set_output(Output::UserFunc {
                    func: user_func(pointer, vb).map(UserFunc::output),
                    with_vbr_tag: para1 == MC_OUTDEV_USERFUNC_WITHVBRTAG,
                })
            }
            (MC_ADDTAG, length) => {
                if length == 0 || para2 == 0 {
                    return ME_PARAMERROR;
                }
                // SAFETY: `para2` points to `para1` bytes of tag data.
                let data =
                    unsafe { std::slice::from_raw_parts(para2 as *const u8, length as usize) };
                self.mpge.add_tag(data)
            }
            (MC_RIFF_INFO, length) => {
                if length < 4 || para2 == 0 {
                    return ME_PARAMERROR;
                }
                // SAFETY: `para2` points to `para1` bytes: the name of the
                // entry and its text.
                let data =
                    unsafe { std::slice::from_raw_parts(para2 as *const u8, length as usize) };
                self.mpge.add_riff_info(data)
            }
            _ => self.mpge.set_configure(mode, para1, para2 as u32),
        };
        self.publish();
        ret
    }

    /// Ported from `MPGE_detectConfigure()` in gogo.c.
    ///
    /// A second call without `MPGE_closeCoder()` in between is refused, as
    /// upstream's documentation says it is ("already encoding"); upstream's
    /// code opens the devices again over the running encoder.
    pub(crate) fn detect_configure(&mut self) -> Meret {
        if self.detected {
            return ME_INTERNALERROR;
        }
        self.opened = true;
        self.started = None;
        self.ended = None;
        self.writes = None;
        let ret = self.mpge.detect_configure();
        self.detected = ret == ME_NOERR;
        if self.detected && self.threaded() {
            // The threads exist now and sleep until the first frame.
            let encoder = self.mpge.encoder_mut();
            if let Some(inner) = encoder.take_output_device() {
                let writes = Arc::new(Writes::default());
                encoder.set_output_device(Some(Box::new(GuardedOutput {
                    inner,
                    writes: Arc::clone(&writes),
                })));
                self.writes = Some(writes);
            }
        }
        self.publish();
        ret
    }

    /// Ported from `MPGE_processFrame()` in gogo.c.
    ///
    /// Without a successful `MPGE_detectConfigure()` there is nothing to
    /// encode with. Once the stream has ended the answer stays the same:
    /// upstream flushes the stream again on every further call with one
    /// thread, and with several its hand-over to the threads is no longer
    /// balanced.
    pub(crate) fn process_frame(&mut self) -> Meret {
        if !self.detected {
            return ME_INTERNALERROR;
        }
        let threaded = self.threaded();
        if threaded && self.started == Some(Started::Track) {
            // The threads encode by themselves and take no frames.
            return ME_INTERNALERROR;
        }
        if let Some(ret) = self.ended {
            return ret;
        }
        self.started = Some(Started::Frames);
        let mut ret = if self.write_failed() {
            ME_INTERNALERROR
        } else {
            self.mpge.process_frame()
        };
        if self.write_failed() {
            // See GuardedOutput.
            ret = ME_INTERNALERROR;
        }
        if ret == ME_EMPTYSTREAM || (threaded && ret != ME_NOERR) {
            self.ended = Some(ret);
        }
        ret
    }

    /// Ported from `MPGE_processTrack()` in gogo.c.
    ///
    /// With threads this starts them, which can be done once and not after
    /// frames were encoded one by one: upstream would set the first frame
    /// up again under the running threads.
    pub(crate) fn process_track(&mut self) -> Meret {
        if !self.detected {
            return ME_INTERNALERROR;
        }
        if self.threaded() {
            if self.started.is_some() {
                return ME_INTERNALERROR;
            }
            self.started = Some(Started::Track);
            if let Some(writes) = &self.writes {
                writes.by_track.store(true, Ordering::SeqCst);
            }
            return self.mpge.process_track();
        }
        if self.ended.is_some() {
            return ME_NOERR;
        }
        self.started = Some(Started::Track);
        let ret = self.mpge.process_track();
        if ret == ME_NOERR {
            self.ended = Some(ME_EMPTYSTREAM);
        }
        ret
    }

    /// Ported from `MPGE_closeCoder()` in gogo.c.
    ///
    /// Unlike upstream, the devices are closed whatever happened before:
    /// when a thread reported an error (upstream returns with the files
    /// open and without the closing call of the output function), and after
    /// a failed `MPGE_detectConfigure()` with several threads (upstream
    /// works on semaphores it never created). The latter returns `ME_NOERR`
    /// as upstream does with one thread, where it closes what was opened.
    pub(crate) fn close_coder(&mut self) -> Meret {
        let opened = std::mem::take(&mut self.opened);
        let detected = std::mem::take(&mut self.detected);
        self.started = None;
        self.ended = None;
        if !opened {
            return ME_NOERR;
        }
        let mut ret = self.mpge.close_coder();
        if ret != ME_NOERR {
            self.mpge.close_devices();
        } else if self.write_failed() {
            // What upstream's threads end with; see GuardedOutput.
            ret = ME_WRITEERROR;
        }
        self.writes = None;
        if detected { ret } else { ME_NOERR }
    }

    /// Ported from `MPGE_endCoder()` in gogo.c. Like upstream's, it closes
    /// nothing.
    pub(crate) fn end_coder(&mut self) -> Meret {
        self.mpge.end_coder()
    }

    /// Gives up a session that `MPGE_initializeWork()` replaces while it is
    /// still open, because `MPGE_closeCoder()` was never called for it.
    ///
    /// Upstream clears its globals under the old encoder: its threads stay
    /// behind, asleep or encoding with the new settings, and its files stay
    /// open. Here the old threads are told to stop and left to end by
    /// themselves, without the output, so that no user function is called
    /// for the old session after this (but one that is running now); the
    /// files close when the last thread lets go of them. Nothing is waited
    /// for: a thread may be inside an input function that waits for data.
    fn abandon(mut self) {
        if self.opened {
            let encoder = self.mpge.encoder_mut();
            drop(encoder.take_output_device());
            let shared = encoder.shared();
            shared.termencode_flag.store(true, Ordering::SeqCst);
            // Whichever of the two the threads wait for; a semaphore that
            // is free already stays so.
            shared.start_encode.unlock();
            shared.getpcm_in.unlock();
        }
    }
}

/// What `MPGE_getConfigure()` answers.
pub(crate) struct Config {
    /// The keys that give a number, but for the two frame counters.
    numbers: Vec<(u32, i32)>,
    /// `MG_INPUTFILE`, without its NUL.
    pub(crate) input_file: Vec<u8>,
    /// `MG_OUTPUTFILE`, without its NUL.
    pub(crate) output_file: Vec<u8>,
    /// `MG_FRAME` and `MG_COUNT_FRAME`, which change while frames are
    /// encoded.
    progress: Progress,
}

impl Config {
    /// The value of a key that gives a number; `None` is upstream's
    /// `ME_PARAMERROR`.
    pub(crate) fn number(&self, key: u32) -> Option<i32> {
        match key {
            MG_FRAME => Some(self.progress.frame()),
            MG_COUNT_FRAME => Some(self.progress.count_frame()),
            _ => self
                .numbers
                .iter()
                .find(|(numbered, _)| *numbered == key)
                .map(|(_, value)| *value),
        }
    }
}

/// What an API function does when no session exists yet, because
/// `MPGE_initializeWork()` has not been called.
pub(crate) enum Absent {
    /// Make one with the default settings. Upstream works on its zeroed
    /// globals then.
    Create,
    /// There is nothing to do.
    Return(Meret),
}

/// Runs `f` on the session, for an API function that changes it. Called
/// from inside a user function this returns `ME_INTERNALERROR` at once (see
/// the module's description).
pub(crate) fn enter(absent: Absent, f: impl FnOnce(&mut Session) -> Meret) -> Meret {
    if IN_CALLBACK.get() {
        return ME_INTERNALERROR;
    }
    let mut slot = lock(&SESSION);
    if slot.is_none() {
        match absent {
            Absent::Create => {
                let session = Session::new();
                session.publish();
                *slot = Some(session);
            }
            Absent::Return(ret) => return ret,
        }
    }
    match slot.as_mut() {
        Some(session) => f(session),
        None => ME_INTERNALERROR,
    }
}

/// Starts a new session with every setting at its default.
///
/// Ported from `MPGE_initializeWork()` in gogo.c.
pub(crate) fn initialize() -> Meret {
    if IN_CALLBACK.get() {
        return ME_INTERNALERROR;
    }
    let mut slot = lock(&SESSION);
    if let Some(old) = slot.take() {
        old.abandon();
    }
    let session = Session::new();
    session.publish();
    *slot = Some(session);
    ME_NOERR
}

/// Runs `f` on what `MPGE_getConfigure()` answers. This never waits for a
/// call that is encoding.
pub(crate) fn with_config(f: impl FnOnce(&Config) -> Meret) -> Meret {
    let mut config = lock(&CONFIG);
    if config.is_none() {
        // No session yet, so no call is encoding either. The session lock
        // is always taken before this one, never after it.
        drop(config);
        enter(Absent::Create, |_| ME_NOERR);
        config = lock(&CONFIG);
    }
    match config.as_ref() {
        Some(config) => f(config),
        None => ME_PARAMERROR,
    }
}
