//! Hands `gogo.def` to the linker of the Windows DLL, for the ordinals of
//! the exported functions.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=gogo.def");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("set by cargo");
        let def = PathBuf::from(manifest_dir).join("gogo.def");
        // The GNU linker takes a .def file as one of its inputs, and merges
        // it with the list of exports the compiler writes.
        println!("cargo:rustc-cdylib-link-arg={}", def.display());
    }
}
