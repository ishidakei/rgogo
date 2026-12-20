/*
 * Ported from engine/cpu.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * and from engine/i386/cpu.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The x87 control word at the boundary of the DLL.
//!
//! Ported from the macros `saveFpuState()` and `restoreFpuState()` of
//! `engine/cpu.h`, from `initCPU()` in `engine/i386/cpu.c`, and from
//! `setFpuState`, `getFpuState` and `exchangeFpuState` in
//! `engine/i386/cpua.nas`.
//!
//! Programs written in Delphi or C++Builder call the DLL with floating-point
//! exceptions unmasked and 64-bit precision, and expect that state inside
//! their callbacks and after every call. The encoder computes with SSE2,
//! which the x87 control word does not govern, but the C runtime's math
//! functions use the x87 on 32-bit x86. So the 32-bit DLL, like upstream's,
//! runs its own code with its own control word and gives the caller's back.
//!
//! On other architectures nothing is done: the 64-bit ABI gives the x87 no
//! part in the encoder's arithmetic or in the math library.

use std::sync::atomic::{AtomicU16, Ordering};

/// The control word the DLL's code runs with: every exception masked,
/// 53-bit precision, round to nearest. This is the state a thread of a
/// Windows program starts with, and the one compiled Rust code assumes.
///
/// Upstream's `GOGO_FPU_STATE` is 0x272, which leaves the invalid-operation,
/// zero-divide and overflow exceptions unmasked; Rust code must not run like
/// that, because a masked result (an infinity, a NaN) is ordinary there.
pub(crate) const DLL_FPU_STATE: u16 = 0x27f;

/// `RO.originalFpuState`: the control word of the thread that called
/// `MPGE_initializeWork()`, which the callbacks run with.
static ORIGINAL_FPU_STATE: AtomicU16 = AtomicU16::new(DLL_FPU_STATE);

/*
 * The routines of the module below are ported from engine/i386/cpua.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2001,2002,2003 gogo-developer
 */

// The unit tests exercise the real instructions on x86-64 as well, where
// they are the same.
#[cfg(any(target_arch = "x86", all(test, target_arch = "x86_64")))]
mod x87 {
    use std::arch::asm;

    /// Ported from `getFpuState` in cpua.nas.
    pub(crate) fn get_fpu_state() -> u16 {
        let mut state = 0u16;
        // SAFETY: `fnstcw` stores the 16-bit control word at the address
        // given, which is that of a local variable; it changes nothing else.
        // Inline assembly because `std::arch` has no intrinsic for the x87
        // control word.
        unsafe {
            asm!(
                "fnstcw word ptr [{state}]",
                state = in(reg) &raw mut state,
                options(nostack, preserves_flags),
            );
        }
        state
    }

    /// Loads a control word, after discarding the exceptions pending in the
    /// status word: the DLL's code runs with every exception masked, and an
    /// exception it left pending would be raised in the caller's code as
    /// soon as the caller's control word unmasks it. Upstream runs with the
    /// exceptions unmasked itself and has no such leftovers.
    ///
    /// Ported from `setFpuState` in cpua.nas.
    pub(crate) fn set_fpu_state(state: u16) {
        // SAFETY: `fnclex` and `fldcw` only change the x87 status and control
        // words; `fldcw` reads 16 bits at the address of a local variable.
        // Every caller either loads `DLL_FPU_STATE`, the state compiled Rust
        // code expects, or puts back the state the code it returns to (or
        // calls) had before. Inline assembly because `std::arch` has no
        // intrinsic for the x87 control word.
        unsafe {
            asm!(
                "fnclex",
                "fldcw word ptr [{state}]",
                state = in(reg) &raw const state,
                options(nostack, preserves_flags, readonly),
            );
        }
    }
}

#[cfg(not(any(target_arch = "x86", all(test, target_arch = "x86_64"))))]
mod x87 {
    pub(crate) fn get_fpu_state() -> u16 {
        super::DLL_FPU_STATE
    }

    pub(crate) fn set_fpu_state(_state: u16) {}
}

pub(crate) use x87::{get_fpu_state, set_fpu_state};

/// Held by an exported function while the encoder's code runs: loads
/// [`DLL_FPU_STATE`] and gives the caller's control word back when dropped.
///
/// Upstream does this in `MPGE_processFrame()` and `MPGE_processTrack()`
/// only, and forgets to restore on one path of the latter; its other
/// functions run with the caller's control word, or leave 0x272 behind after
/// a callback ran. Here every function that enters the encoder does it, on
/// every path.
///
/// Ported from `saveFpuState()` and `restoreFpuState()` in cpu.h.
pub(crate) struct DllFpuState {
    caller: u16,
}

impl DllFpuState {
    pub(crate) fn enter() -> Self {
        let caller = get_fpu_state();
        set_fpu_state(DLL_FPU_STATE);
        Self { caller }
    }

    /// Records the caller's control word as the one for the callbacks.
    ///
    /// Ported from `initCPU()` in cpu.c (the DLL build).
    pub(crate) fn remember_caller(&self) {
        ORIGINAL_FPU_STATE.store(self.caller, Ordering::Relaxed);
    }
}

impl Drop for DllFpuState {
    fn drop(&mut self) {
        set_fpu_state(self.caller);
    }
}

/*
 * The type below is ported from file_io/gogo_io.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// Held around a call of a user function: loads the control word recorded at
/// `MPGE_initializeWork()`, on whichever thread makes the call, and puts the
/// thread's own back when dropped.
///
/// Ported from the `setFpuState(RO.originalFpuState)` and
/// `setFpuState(GOGO_FPU_STATE)` around the calls in gogo_io.c.
pub(crate) struct CallerFpuState {
    dll: u16,
}

impl CallerFpuState {
    pub(crate) fn enter() -> Self {
        let dll = get_fpu_state();
        set_fpu_state(ORIGINAL_FPU_STATE.load(Ordering::Relaxed));
        Self { dll }
    }
}

impl Drop for CallerFpuState {
    fn drop(&mut self) {
        set_fpu_state(self.dll);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn states_nest_and_are_restored() {
        let _serial = crate::tests::serial();
        // Bit 12 (infinity control) is kept by the CPU and means nothing,
        // so a word with it stands for a caller's state that differs from
        // the default without unmasking anything in the test process.
        let before = get_fpu_state();
        let callers = before | 0x1000;
        set_fpu_state(callers);
        {
            let dll = DllFpuState::enter();
            assert_eq!(get_fpu_state(), DLL_FPU_STATE);
            dll.remember_caller();
            {
                let _callback = CallerFpuState::enter();
                assert_eq!(get_fpu_state(), callers);
            }
            assert_eq!(get_fpu_state(), DLL_FPU_STATE);
        }
        assert_eq!(get_fpu_state(), callers);
        set_fpu_state(before);
        ORIGINAL_FPU_STATE.store(DLL_FPU_STATE, Ordering::Relaxed);
    }
}
