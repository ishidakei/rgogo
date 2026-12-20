/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The functions gogo.dll exports for Visual Basic (`__stdcall`). Ported
//! from `win/vbapi.c`.
//!
//! They work on the same encoder as the functions for C; only the user
//! functions given to [`MPGE_setConfigureVB`] differ, in that they are
//! `__stdcall` too. There is no `MPGE_processTrackVB`, as in upstream.
#![allow(non_snake_case)]

use std::ffi::{c_char, c_void};

use crate::api::*;
use crate::fpu::DllFpuState;
use crate::session::{self, Absent};

/// Ported from `MPGE_initializeWorkVB()` in vbapi.c. Upstream forgets the
/// user functions of the session before here; a new session has none in any
/// case.
#[unsafe(no_mangle)]
pub extern "system" fn MPGE_initializeWorkVB() -> MERET {
    MPGE_initializeWork()
}

/// Like [`MPGE_setConfigure`], but a user function (`MC_INPUTFILE` with
/// `MC_INPDEV_USERFUNC`, `MC_OUTPUTFILE` with `MC_OUTDEV_USERFUNC` or
/// `MC_OUTDEV_USERFUNC_WITHVBRTAG`) is an [`MPGE_CALLBACK_VB`]. A null
/// function is not refused by `MPGE_detectConfigureVB()`; every call of it
/// then counts as failed.
///
/// Ported from `MPGE_setConfigureVB()` in vbapi.c.
///
/// # Safety
///
/// As for [`MPGE_setConfigure`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MPGE_setConfigureVB(
    mode: UPARAM,
    dwPara1: UPARAM,
    dwPara2: UPARAM,
) -> MERET {
    let _fpu = DllFpuState::enter();
    session::enter(Absent::Create, |session| {
        // SAFETY: the caller's promise about `dwPara2`.
        unsafe { session.set_configure(mode, dwPara1, dwPara2, true) }
    })
}

/// Ported from `MPGE_getConfigureVB()` in vbapi.c.
///
/// # Safety
///
/// As for [`MPGE_getConfigure`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MPGE_getConfigureVB(mode: UPARAM, para1: *mut c_void) -> MERET {
    // SAFETY: the caller's promise is the callee's requirement.
    unsafe { MPGE_getConfigure(mode, para1) }
}

/// Ported from `MPGE_detectConfigureVB()` in vbapi.c.
#[unsafe(no_mangle)]
pub extern "system" fn MPGE_detectConfigureVB() -> MERET {
    MPGE_detectConfigure()
}

/// Ported from `MPGE_processFrameVB()` in vbapi.c.
#[unsafe(no_mangle)]
pub extern "system" fn MPGE_processFrameVB() -> MERET {
    MPGE_processFrame()
}

/// Ported from `MPGE_closeCoderVB()` in vbapi.c.
#[unsafe(no_mangle)]
pub extern "system" fn MPGE_closeCoderVB() -> MERET {
    MPGE_closeCoder()
}

/// Ported from `MPGE_endCoderVB()` in vbapi.c.
#[unsafe(no_mangle)]
pub extern "system" fn MPGE_endCoderVB() -> MERET {
    MPGE_endCoder()
}

/// Ported from `MPGE_getUnitStatesVB()` in vbapi.c.
///
/// # Safety
///
/// As for [`MPGE_getUnitStates`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MPGE_getUnitStatesVB(unit: *mut u32) -> MERET {
    // SAFETY: the caller's promise is the callee's requirement.
    unsafe { MPGE_getUnitStates(unit) }
}

/// Ported from `MPGE_getVersionVB()` in vbapi.c.
///
/// # Safety
///
/// As for [`MPGE_getVersion`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MPGE_getVersionVB(
    vercode: *mut u32,
    verstring: *mut c_char,
) -> MERET {
    // SAFETY: the caller's promise is the callee's requirement.
    unsafe { MPGE_getVersion(vercode, verstring) }
}
