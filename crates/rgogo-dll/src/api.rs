/*
 * Ported from engine/gogo.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 1999-2003 gogo-developer
 *
 * and from engine/gogo.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The functions gogo.dll exports for C callers (`__cdecl`), and the types
//! of their arguments. Ported from `engine/gogo.h` and `engine/gogo.c`.
//!
//! The constants of gogo.h (`MC_*`, `MG_*`, `ME_*`, `MU_*`) are in
//! `rgogo_core::api`.
#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_void};

use rgogo_core::api::*;
use rgogo_io::Mpge;

use crate::fpu::DllFpuState;
use crate::session::{self, Absent};

/// `MERET` of gogo.h.
pub type MERET = Meret;

/// `UPARAM` of gogo.h, which is `unsigned long` there: 32 bits on Windows,
/// also on 64-bit Windows, where it cannot hold the pointers the API passes
/// in it. Upstream has no 64-bit DLL; the 64-bit rgogo DLL takes a
/// parameter of the size of a pointer instead. Where a parameter is a
/// number, only its low 32 bits count.
pub type UPARAM = usize;

/// `MPGE_USERFUNC` of gogo.h: a user function for input or output. `nLength`
/// is `unsigned long`, 32 bits on Windows.
pub type MPGE_USERFUNC = unsafe extern "C" fn(buf: *mut c_void, nLength: u32) -> MERET;

/*
 * The type below is ported from win/vbapi.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `MPGE_CALLBACK_VB` of vbapi.c: a user function given to
/// `MPGE_setConfigureVB()`.
pub type MPGE_CALLBACK_VB = unsafe extern "system" fn(buf: *mut c_void, nLength: u32) -> MERET;

/// `struct MCP_INPDEV_USERFUNC` of gogo.h: `dwPara2` of `MC_INPUTFILE` with
/// `MC_INPDEV_USERFUNC` points to one.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MCP_INPDEV_USERFUNC {
    /// The user function, or `MPGE_NULL_FUNC`.
    pub pUserFunc: Option<MPGE_USERFUNC>,
    /// The size of the input in bytes, or `MC_INPDEV_MEMORY_NOSIZE`.
    pub nSize: u32,
    /// 8 or 16.
    pub nBit: i32,
    /// The input frequency.
    pub nFreq: i32,
    /// The number of channels (1 or 2).
    pub nChn: i32,
}

/// `strcpy(dest, src)` for a string held without its NUL.
///
/// # Safety
///
/// `dest` has room for `src.len() + 1` bytes.
unsafe fn copy_c_string(dest: *mut u8, src: &[u8]) {
    // SAFETY: the caller provides the room; `src` is not part of it.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dest, src.len());
        dest.add(src.len()).write(0);
    }
}

/// Starts a session: every setting gets its default.
///
/// A session that was not closed with [`MPGE_closeCoder`] is given up: its
/// threads are stopped and its files closed as they are.
///
/// Ported from `MPGE_initializeWork()` in gogo.c.
#[unsafe(no_mangle)]
pub extern "C" fn MPGE_initializeWork() -> MERET {
    let fpu = DllFpuState::enter();
    fpu.remember_caller();
    session::initialize()
}

/// Sets one setting.
///
/// Ported from `MPGE_setConfigure()` in gogo.c.
///
/// # Safety
///
/// `dwPara2` must be what `mode` and `dwPara1` ask for: a C string for a
/// file name, a pointer to [`MCP_INPDEV_USERFUNC`] or an [`MPGE_USERFUNC`]
/// for a user function, a pointer to `dwPara1` bytes for `MC_ADDTAG` and
/// `MC_RIFF_INFO`. A user function must stay callable until the encoder is
/// closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn MPGE_setConfigure(
    mode: UPARAM,
    dwPara1: UPARAM,
    dwPara2: UPARAM,
) -> MERET {
    let _fpu = DllFpuState::enter();
    session::enter(Absent::Create, |session| {
        // SAFETY: the caller's promise about `dwPara2`.
        unsafe { session.set_configure(mode, dwPara1, dwPara2, false) }
    })
}

/// Reads one setting or counter: an `int`, or for `MG_INPUTFILE` and
/// `MG_OUTPUTFILE` a C string of up to `MAX_FILE_LEN` bytes with its NUL.
///
/// This does not wait for a call that is encoding on another thread.
///
/// A null `para1`, which upstream writes through, is `ME_PARAMERROR`.
///
/// Ported from `MPGE_getConfigure()` in gogo.c.
///
/// # Safety
///
/// `para1` is null or points to room for what `mode` gives.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn MPGE_getConfigure(mode: UPARAM, para1: *mut c_void) -> MERET {
    if para1.is_null() {
        return ME_PARAMERROR;
    }
    session::with_config(|config| {
        match mode as u32 {
            // SAFETY: the caller provides MAX_FILE_LEN bytes for a file
            // name, and the names are shorter than that.
            MG_INPUTFILE => unsafe { copy_c_string(para1.cast(), &config.input_file) },
            // SAFETY: as above.
            MG_OUTPUTFILE => unsafe { copy_c_string(para1.cast(), &config.output_file) },
            key => match config.number(key) {
                // SAFETY: the caller provides an int for this key.
                Some(value) => unsafe { para1.cast::<i32>().write_unaligned(value) },
                None => return ME_PARAMERROR,
            },
        }
        ME_NOERR
    })
}

/// Opens the input and the output and sets the encoder up for them.
///
/// Ported from `MPGE_detectConfigure()` in gogo.c.
#[unsafe(no_mangle)]
pub extern "C" fn MPGE_detectConfigure() -> MERET {
    let _fpu = DllFpuState::enter();
    session::enter(Absent::Create, |session| session.detect_configure())
}

/// Encodes one frame; `ME_EMPTYSTREAM` at the end of the input.
///
/// Ported from `MPGE_processFrame()` in gogo.c.
#[unsafe(no_mangle)]
pub extern "C" fn MPGE_processFrame() -> MERET {
    let _fpu = DllFpuState::enter();
    session::enter(Absent::Return(ME_INTERNALERROR), |session| {
        session.process_frame()
    })
}

/// Encodes the whole input. With several threads this only starts them, and
/// [`MPGE_closeCoder`] waits for them.
///
/// Ported from `MPGE_processTrack()` in gogo.c.
#[unsafe(no_mangle)]
pub extern "C" fn MPGE_processTrack() -> MERET {
    let _fpu = DllFpuState::enter();
    session::enter(Absent::Return(ME_INTERNALERROR), |session| {
        session.process_track()
    })
}

/// Finishes the stream and closes the input and the output. Calling it
/// before the input has ended stops the encoding.
///
/// Ported from `MPGE_closeCoder()` in gogo.c.
#[unsafe(no_mangle)]
pub extern "C" fn MPGE_closeCoder() -> MERET {
    let _fpu = DllFpuState::enter();
    session::enter(Absent::Return(ME_NOERR), |session| session.close_coder())
}

/// Releases the data of `MC_ADDTAG` and `MC_RIFF_INFO`.
///
/// Ported from `MPGE_endCoder()` in gogo.c.
#[unsafe(no_mangle)]
pub extern "C" fn MPGE_endCoder() -> MERET {
    let _fpu = DllFpuState::enter();
    session::enter(Absent::Return(ME_NOERR), |session| session.end_coder())
}

/// Stores the extensions the CPU has as `MU_t*` bits. Works at any time,
/// from any thread.
///
/// A null `unit`, which upstream writes through, is ignored.
///
/// Ported from `MPGE_getUnitStates()` in gogo.c.
///
/// # Safety
///
/// `unit` is null or points to an `unsigned long` (32 bits).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn MPGE_getUnitStates(unit: *mut u32) -> MERET {
    if !unit.is_null() {
        // SAFETY: the caller's promise.
        unsafe { unit.write_unaligned(Mpge::get_unit_states()) };
    }
    ME_NOERR
}

/// Stores the version number (0x313 for 3.13) and the version string. Works
/// at any time, from any thread.
///
/// Null pointers, which upstream writes through, are ignored.
///
/// Ported from `MPGE_getVersion()` in gogo.c.
///
/// # Safety
///
/// `vercode` is null or points to an `unsigned long` (32 bits); `verstring`
/// is null or points to `MGV_BUFLENGTH` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn MPGE_getVersion(vercode: *mut u32, verstring: *mut c_char) -> MERET {
    let (code, version) = Mpge::get_version();
    if !vercode.is_null() {
        // SAFETY: the caller's promise.
        unsafe { vercode.write_unaligned(code) };
    }
    if !verstring.is_null() {
        // SAFETY: the version string is far shorter than MGV_BUFLENGTH.
        unsafe { copy_c_string(verstring.cast(), version.as_bytes()) };
    }
    ME_NOERR
}
