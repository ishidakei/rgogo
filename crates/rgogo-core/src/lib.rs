//! Encoder core of rgogo, a Rust port of 午後のこ～だ (gogo-no-coda).
//!
//! This crate has no OS-specific code and does no I/O beyond byte buffers.
//! [`mpge::Encoder`] is the encoder behind the gogo.dll API; the I/O layer
//! (rgogo-io) opens the input and the output and drives it.

pub mod api;
pub mod bitstream;
pub mod cpu;
pub mod dispatch;
pub mod encoder;
pub mod fft;
pub mod get_audio;
pub mod gogo;
pub mod lame;
pub mod mpge;
pub mod newmdct;
pub mod psymodel;
pub mod quantize;
pub mod quantize_pvt;
pub mod reservoir;
pub mod state;
pub mod tables;
pub mod takehiro;
pub mod thread;
pub mod util;
pub mod vbrtag;

#[cfg(test)]
pub(crate) mod testdump;

#[cfg(all(test, feature = "upstream-compare"))]
pub(crate) mod upstream_compare;
