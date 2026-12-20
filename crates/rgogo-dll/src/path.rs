//! File names of the API as paths.
//!
//! Upstream hands the caller's file names to `fopen()`, so they are strings
//! in the system's ANSI code page (CP932 on a Japanese Windows), not UTF-8.

use std::path::PathBuf;

/// The path a file name of the API stands for. `name` is the C string
/// without its NUL.
#[cfg(windows)]
pub(crate) fn from_ansi(name: &[u8]) -> PathBuf {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    const CP_ACP: u32 = 0;

    // The standard library has no conversion from the ANSI code page, and
    // this one function of kernel32, which every Rust program links already,
    // does not justify a dependency.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MultiByteToWideChar(
            code_page: u32,
            flags: u32,
            multi_byte_str: *const u8,
            multi_byte_len: i32,
            wide_char_str: *mut u16,
            wide_char_len: i32,
        ) -> i32;
    }

    // Names are shorter than MAX_FILE_LEN, and each byte gives at most one
    // UTF-16 unit.
    let mut wide = [0u16; 512];
    let len = name.len().min(wide.len());
    if len == 0 {
        return PathBuf::new();
    }
    // SAFETY: the source is `len` readable bytes and the destination has
    // room for `wide.len()` units, which is what the lengths say.
    let written = unsafe {
        MultiByteToWideChar(
            CP_ACP,
            0,
            name.as_ptr(),
            len as i32,
            wide.as_mut_ptr(),
            wide.len() as i32,
        )
    };
    match usize::try_from(written) {
        Ok(written) if written > 0 && written <= wide.len() => {
            PathBuf::from(OsString::from_wide(&wide[..written]))
        }
        // The conversion does not fail for bytes the code page lacks (they
        // become its default character); should it fail all the same, the
        // name is taken as UTF-8.
        _ => PathBuf::from(String::from_utf8_lossy(name).into_owned()),
    }
}

/// The path a file name of the API stands for: on Unix a path is bytes, as
/// the file name is.
#[cfg(unix)]
pub(crate) fn from_ansi(name: &[u8]) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(std::ffi::OsStr::from_bytes(name))
}

#[cfg(not(any(windows, unix)))]
pub(crate) fn from_ansi(name: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(name).into_owned())
}
