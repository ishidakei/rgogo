/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! What the DLL does when it is loaded: it records its own path in the
//! registry, under `HKEY_CURRENT_USER\Software\MarineCat\GOGO_DLL`, where
//! programs that do not find `gogo.dll` on the search path look for it.
//! Ported from `DllMain()` in `win/dllinst.c`.
//!
//! Only the 32-bit DLL does this. `HKEY_CURRENT_USER\Software` is the same
//! key for 32-bit and 64-bit programs, and the programs that read the value
//! are 32-bit: a 64-bit DLL writing its path there would send them to a DLL
//! they cannot load.
//!
//! Upstream does the work in `DllMain()`. A `DllMain` written in Rust would
//! be exported from the DLL like every other function with a fixed name, so
//! the work is done from an initializer of the C runtime instead, which the
//! runtime's own entry point runs at the same moment, when the DLL is
//! attached to the process. Like `DllMain()`, it runs while the loader
//! holds its lock: it only calls the registry, and takes no lock and starts
//! no thread.

use std::ffi::{CStr, c_void};

type Hkey = *mut c_void;

const MAX_PATH: usize = 260;
const HKEY_CURRENT_USER: Hkey = 0x8000_0001_usize as Hkey;
const REG_OPTION_NON_VOLATILE: u32 = 0;
const KEY_QUERY_VALUE: u32 = 0x0001;
const KEY_SET_VALUE: u32 = 0x0002;
const REG_SZ: u32 = 1;
const ERROR_SUCCESS: i32 = 0;
const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0002;
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0004;

const SUB_KEY: &CStr = c"Software\\MarineCat\\GOGO_DLL";
/// For VC, BC, Delphi and so on.
const INSTPATH_C: &CStr = c"INSTPATH";
/// For Visual Basic.
const INSTPATH_VB: &CStr = c"INSTPATH_VB";

// The standard library offers neither the registry nor the path of a DLL.
// These few functions are declared here rather than taken from a crate of
// Windows bindings, to keep the DLL without dependencies.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleExA(flags: u32, module_name: *const u8, module: *mut *mut c_void) -> i32;
    fn GetModuleFileNameA(module: *mut c_void, filename: *mut u8, size: u32) -> u32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegCreateKeyExA(
        key: Hkey,
        sub_key: *const u8,
        reserved: u32,
        class: *const u8,
        options: u32,
        sam_desired: u32,
        security_attributes: *const c_void,
        result: *mut Hkey,
        disposition: *mut u32,
    ) -> i32;
    fn RegQueryValueExA(
        key: Hkey,
        value_name: *const u8,
        reserved: *mut u32,
        value_type: *mut u32,
        data: *mut u8,
        data_len: *mut u32,
    ) -> i32;
    fn RegSetValueExA(
        key: Hkey,
        value_name: *const u8,
        reserved: u32,
        value_type: u32,
        data: *const u8,
        data_len: u32,
    ) -> i32;
    fn RegCloseKey(key: Hkey) -> i32;
}

/// The C runtime calls the functions in this section when the DLL is
/// attached to a process.
#[used]
#[unsafe(link_section = ".CRT$XCU")]
static REGISTER: extern "C" fn() = register;

/// The path of this DLL in the ANSI code page, as `GetModuleFileName()`
/// gives it, with its NUL; `None` when it cannot be had.
fn module_path(path: &mut [u8; MAX_PATH]) -> Option<&[u8]> {
    let mut module = std::ptr::null_mut();
    // SAFETY: with FROM_ADDRESS the second argument is an address inside
    // the module asked for, here that of a static of this DLL; `module` is
    // a valid place for the handle.
    let found = unsafe {
        GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (&raw const REGISTER).cast(),
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    // SAFETY: the buffer has the size given.
    let len = unsafe { GetModuleFileNameA(module, path.as_mut_ptr(), MAX_PATH as u32) } as usize;
    if len == 0 {
        return None;
    }
    // A path that does not fit is cut off, as in upstream's buffer.
    let len = len.min(MAX_PATH - 1);
    path[len] = 0;
    Some(&path[..=len])
}

/// Whether the value `name` of `key` is the string `path` (with its NUL).
fn is_registered(key: Hkey, name: &CStr, path: &[u8]) -> bool {
    let mut value = [0u8; MAX_PATH + 1];
    let mut value_type = 0;
    let mut size = MAX_PATH as u32;
    // SAFETY: `key` is open, `name` is a C string, and `size` says how much
    // room `value` has; one byte more stays zero, since the registry need
    // not hold the string's NUL.
    let result = unsafe {
        RegQueryValueExA(
            key,
            name.as_ptr().cast(),
            std::ptr::null_mut(),
            &mut value_type,
            value.as_mut_ptr(),
            &mut size,
        )
    };
    if result != ERROR_SUCCESS || value_type != REG_SZ {
        return false;
    }
    let len = value.iter().position(|&byte| byte == 0).unwrap_or(MAX_PATH);
    value[..=len] == *path
}

/// Stores the path of the DLL as `INSTPATH` and `INSTPATH_VB`, unless both
/// hold it already.
///
/// Ported from `DllMain()` in dllinst.c. Upstream passes the length of the
/// path without its NUL to `RegSetValueEx()`, which then adds the NUL that
/// follows; here the NUL is counted, as the function asks. Upstream opens
/// the key with `KEY_ALL_ACCESS`; reading and writing values is all that is
/// needed.
extern "C" fn register() {
    let mut buffer = [0u8; MAX_PATH];
    let Some(path) = module_path(&mut buffer) else {
        return;
    };

    let mut key = std::ptr::null_mut();
    let mut disposition = 0;
    // SAFETY: the strings are C strings, and `key` and `disposition` are
    // valid places for the results.
    let created = unsafe {
        RegCreateKeyExA(
            HKEY_CURRENT_USER,
            SUB_KEY.as_ptr().cast(),
            0,
            c"".as_ptr().cast(),
            REG_OPTION_NON_VOLATILE,
            KEY_QUERY_VALUE | KEY_SET_VALUE,
            std::ptr::null(),
            &mut key,
            &mut disposition,
        )
    };
    if created != ERROR_SUCCESS {
        return;
    }

    if !(is_registered(key, INSTPATH_C, path) && is_registered(key, INSTPATH_VB, path)) {
        for name in [INSTPATH_C, INSTPATH_VB] {
            // SAFETY: `key` is open, `name` is a C string, and `path` is
            // the data with its length. A failure changes nothing for the
            // DLL, as in upstream.
            unsafe {
                RegSetValueExA(
                    key,
                    name.as_ptr().cast(),
                    0,
                    REG_SZ,
                    path.as_ptr(),
                    path.len() as u32,
                );
            }
        }
    }
    // SAFETY: `key` was opened above and is not used afterwards.
    unsafe {
        RegCloseKey(key);
    }
}
