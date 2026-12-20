//! The gogo.dll API on top of rgogo-core and rgogo-io: a drop-in replacement
//! for the `gogo.dll` of 午後のこ～だ (32-bit), and the same API for 64-bit
//! programs. It is built as `rgogo.dll` and renamed to `gogo.dll` where a
//! program looks for that name.
//!
//! - [`api`]: the functions for C callers (`MPGE_initializeWork` and so on,
//!   `__cdecl`) and the types of their arguments.
//! - [`vbapi`]: the functions for Visual Basic (`MPGE_*VB`, `__stdcall`).
//!
//! The names and ordinals the DLL exports are those of upstream's
//! `gogo_dll.def`; `gogo.def` in this crate gives them to the linker.
//!
//! There is one encoder per process, as in upstream. The `session` module
//! describes how the functions share it between threads.

pub mod api;
#[cfg(all(windows, target_arch = "x86"))]
mod dllinst;
mod fpu;
mod path;
mod session;
pub mod vbapi;

pub use api::*;
pub use vbapi::*;

// The unit tests run the x87 instructions, which a 64-bit test build has
// as well; the tests of the API itself are in tests/api.rs.
#[cfg(all(test, target_arch = "x86_64"))]
mod tests;
