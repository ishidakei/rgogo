//! The x87 control word across the exported functions, with the real
//! instructions. The 32-bit DLL is the one that needs them; these tests run
//! the same code in a 64-bit test build.

use std::sync::{Mutex, MutexGuard};

/// The tests of this crate that touch the control word recorded for the
/// callbacks, or the one session, take turns.
pub(crate) fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(target_arch = "x86_64")]
mod control_word {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::thread::ThreadId;

    use rgogo_core::api::*;

    use super::serial;
    use crate::api::*;
    use crate::fpu::{DLL_FPU_STATE, get_fpu_state, set_fpu_state};
    use crate::vbapi::*;

    /// What the user functions saw: the control word and the thread of
    /// every call.
    struct Seen {
        samples_left: usize,
        phase: u32,
        input: Vec<(u16, ThreadId)>,
        output: Vec<(u16, ThreadId)>,
        bytes: usize,
    }

    static SEEN: Mutex<Seen> = Mutex::new(Seen {
        samples_left: 0,
        phase: 0,
        input: Vec::new(),
        output: Vec::new(),
        bytes: 0,
    });

    fn seen() -> std::sync::MutexGuard<'static, Seen> {
        SEEN.lock().unwrap_or_else(|e| e.into_inner())
    }

    unsafe extern "C" fn input(buf: *mut c_void, length: u32) -> MERET {
        let word = get_fpu_state();
        let mut seen = seen();
        seen.input.push((word, std::thread::current().id()));
        if seen.samples_left == 0 {
            return ME_EMPTYSTREAM;
        }
        // SAFETY: the DLL asks for `length` bytes at `buf`.
        let dest = unsafe { std::slice::from_raw_parts_mut(buf.cast::<u8>(), length as usize) };
        // A triangle wave with a slowly changing period: something for
        // the encoder to work on.
        for frame in dest.chunks_exact_mut(4) {
            seen.phase = seen.phase.wrapping_add(700 + (seen.phase >> 22));
            let sample = (i32::from((seen.phase >> 16) as i16).abs() - 16384) as i16;
            frame[..2].copy_from_slice(&sample.to_le_bytes());
            frame[2..].copy_from_slice(&(sample / 2).to_le_bytes());
        }
        seen.samples_left = seen.samples_left.saturating_sub(dest.len() / 4);
        ME_NOERR
    }

    unsafe extern "C" fn output(buf: *mut c_void, length: u32) -> MERET {
        let word = get_fpu_state();
        let mut seen = seen();
        seen.output.push((word, std::thread::current().id()));
        if buf.is_null() {
            return seen.bytes as MERET;
        }
        seen.bytes += length as usize;
        ME_NOERR
    }

    unsafe extern "system" fn output_vb(buf: *mut c_void, length: u32) -> MERET {
        // SAFETY: the same arguments.
        unsafe { output(buf, length) }
    }

    /// Calls `f` and checks that it gave the caller's control word back.
    fn kept<T>(callers: u16, what: &str, f: impl FnOnce() -> T) -> T {
        assert_eq!(get_fpu_state(), callers, "before {what}");
        let result = f();
        assert_eq!(get_fpu_state(), callers, "after {what}");
        result
    }

    fn session(callers: u16, threads: usize, vb: bool, track: bool) {
        *seen() = Seen {
            samples_left: 44100,
            phase: 0,
            input: Vec::new(),
            output: Vec::new(),
            bytes: 0,
        };
        let user = MCP_INPDEV_USERFUNC {
            pUserFunc: Some(input),
            nSize: MC_INPDEV_MEMORY_NOSIZE,
            nBit: 16,
            nFreq: 44100,
            nChn: 2,
        };
        let user = (&raw const user) as usize;
        let device = MC_OUTDEV_USERFUNC_WITHVBRTAG as usize;
        let mut value = 0i32;
        let value = (&raw mut value).cast::<c_void>();

        // SAFETY (all blocks below): the arguments are what the keys ask
        // for, and the user functions live as long as the program.
        if vb {
            // The input function goes through the entry point for C here
            // as well: its type in the structure is the C one.
            assert_eq!(kept(callers, "init", || MPGE_initializeWorkVB()), ME_NOERR);
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigure(MC_INPUTFILE as usize, MC_INPDEV_USERFUNC as usize, user)
            });
            assert_eq!(ret, ME_NOERR);
            let func = output_vb as unsafe extern "system" fn(*mut c_void, u32) -> MERET;
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigureVB(MC_OUTPUTFILE as usize, device, func as usize)
            });
            assert_eq!(ret, ME_NOERR);
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigureVB(MC_CPU as usize, threads, 0)
            });
            assert_eq!(ret, ME_NOERR);
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigureVB(MC_VBR as usize, 4, 0)
            });
            assert_eq!(ret, ME_NOERR);
            assert_eq!(
                kept(callers, "detect", || MPGE_detectConfigureVB()),
                ME_NOERR
            );
            let ret = kept(callers, "get", || unsafe {
                MPGE_getConfigureVB(MG_BITRATE as usize, value)
            });
            assert_eq!(ret, ME_NOERR);
            while kept(callers, "frame", || MPGE_processFrameVB()) == ME_NOERR {}
            assert_eq!(kept(callers, "close", || MPGE_closeCoderVB()), ME_NOERR);
            assert_eq!(kept(callers, "end", || MPGE_endCoderVB()), ME_NOERR);
        } else {
            assert_eq!(kept(callers, "init", || MPGE_initializeWork()), ME_NOERR);
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigure(MC_INPUTFILE as usize, MC_INPDEV_USERFUNC as usize, user)
            });
            assert_eq!(ret, ME_NOERR);
            let func = output as unsafe extern "C" fn(*mut c_void, u32) -> MERET;
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigure(MC_OUTPUTFILE as usize, device, func as usize)
            });
            assert_eq!(ret, ME_NOERR);
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigure(MC_CPU as usize, threads, 0)
            });
            assert_eq!(ret, ME_NOERR);
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigure(MC_VBR as usize, 4, 0)
            });
            assert_eq!(ret, ME_NOERR);
            // A refused call gives the word back as well.
            let ret = kept(callers, "set", || unsafe {
                MPGE_setConfigure(MC_THREAD_PRIORITY as usize, 1, 0)
            });
            assert_eq!(ret, ME_PARAMERROR);
            assert_eq!(kept(callers, "detect", || MPGE_detectConfigure()), ME_NOERR);
            assert_eq!(
                kept(callers, "detect", || MPGE_detectConfigure()),
                ME_INTERNALERROR
            );
            let ret = kept(callers, "get", || unsafe {
                MPGE_getConfigure(MG_BITRATE as usize, value)
            });
            assert_eq!(ret, ME_NOERR);
            if track {
                assert_eq!(kept(callers, "track", || MPGE_processTrack()), ME_NOERR);
            } else {
                while kept(callers, "frame", || MPGE_processFrame()) == ME_NOERR {}
            }
            assert_eq!(kept(callers, "close", || MPGE_closeCoder()), ME_NOERR);
            assert_eq!(kept(callers, "end", || MPGE_endCoder()), ME_NOERR);
        }

        let seen = seen();
        let main = std::thread::current().id();
        assert!(seen.bytes > 1000);
        assert!(seen.input.len() > 30 && seen.output.len() > 3);
        // Every call of a user function ran with the word of the caller of
        // MPGE_initializeWork(), on the caller's thread and on the
        // encoder's, whose own word is another.
        for (word, _) in seen.input.iter().chain(&seen.output) {
            assert_eq!(*word, callers);
        }
        let on_threads = seen.input.iter().filter(|call| call.1 != main).count();
        assert_eq!(on_threads != 0, threads > 1);
    }

    #[test]
    fn callers_control_word_is_kept_and_given_to_the_callbacks() {
        let _serial = serial();
        let before = get_fpu_state();
        // Bit 12 (infinity control) is kept by the CPU and means nothing:
        // a caller's word that differs from the DLL's and from a new
        // thread's without unmasking an exception in the test process.
        let callers = before | 0x1000;
        assert_ne!(callers, DLL_FPU_STATE);
        set_fpu_state(callers);
        for threads in [1, 3] {
            session(callers, threads, false, false);
            session(callers, threads, true, false);
            session(callers, threads, false, true);
        }
        // The functions that never enter the encoder leave it alone too.
        let mut unit = 0;
        // SAFETY: a pointer to a 32-bit variable.
        kept(callers, "units", || unsafe {
            MPGE_getUnitStates(&mut unit)
        });
        set_fpu_state(before);
    }
}
