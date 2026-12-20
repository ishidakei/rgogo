//! Comparison of float results bit for bit, for the unit tests.

// A given build of the tests need not use it.
#![allow(dead_code)]

/// Compares two float slices bit for bit, so that NaN payloads and the sign
/// of zero count, and reports the first difference.
#[track_caller]
pub fn assert_f32_bits_eq(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{what}[{i}]: got {g:e} ({:#010x}), want {w:e} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}
