// Ported from the GSM 06.10 library bundled with libsndfile 0.0.26 in
// gogo-no-coda (file_io/libsnd/GSM610/add.c).
//
// add.c carries this notice:
//
// Copyright 1992 by Jutta Degener and Carsten Bormann, Technische
// Universitaet Berlin.  See the accompanying file "COPYRIGHT" for
// details.  THERE IS ABSOLUTELY NO WARRANTY FOR THIS SOFTWARE.
//
// The file COPYRIGHT of file_io/libsnd/GSM610/ that it refers to:
//
// Copyright 1992, 1993, 1994 by Jutta Degener and Carsten Bormann,
// Technische Universitaet Berlin
//
// Any use of this software is permitted provided that this notice is not
// removed and that neither the authors nor the Technische Universitaet Berlin
// are deemed to have made any representations as to the suitability of this
// software for any purpose nor are held responsible for any defects of
// this software.  THERE IS ABSOLUTELY NO WARRANTY FOR THIS SOFTWARE.
//
// As a matter of courtesy, the authors request to be informed about uses
// this software has found, about bugs in this software, and about any
// improvements that may be of general interest.
//
// Berlin, 28.11.1994
// Jutta Degener
// Carsten Bormann
//
// Ported to Rust by Kei Ishida in 2026.

//! Fixed-point primitives of the GSM 06.10 codec.

// The functions gsm_mult_r, gsm_add and gsm_sub below are ported from
// the macros of file_io/libsnd/GSM610/private.h:
//
//   Copyright 1992 by Jutta Degener and Carsten Bormann, Technische
//   Universitaet Berlin.  See the accompanying file "COPYRIGHT" for
//   details.  THERE IS ABSOLUTELY NO WARRANTY FOR THIS SOFTWARE.

/// `GSM_MULT_R` in `private.h`. The result is a `longword`: for
/// `a == b == MIN_WORD` it is 32768, which callers either saturate through
/// [`gsm_add`] or truncate by storing it in a `word`.
pub(super) fn gsm_mult_r(a: i16, b: i16) -> i32 {
    (i32::from(a) * i32::from(b) + 16384) >> 15
}

/// `GSM_ADD` in `private.h` (and `gsm_add` in `add.c`): saturating addition.
pub(super) fn gsm_add(a: i32, b: i32) -> i16 {
    (a + b).clamp(-32768, 32767) as i16
}

/// `GSM_SUB` in `private.h` (and `gsm_sub` in `add.c`): saturating
/// subtraction.
pub(super) fn gsm_sub(a: i32, b: i32) -> i16 {
    (a - b).clamp(-32768, 32767) as i16
}

/// `gsm_asr` in `add.c`.
pub(super) fn gsm_asr(a: i16, n: i32) -> i16 {
    if n >= 16 {
        return -i16::from(a < 0);
    }
    if n <= -16 {
        return 0;
    }
    if n < 0 {
        return (i32::from(a) << -n) as i16;
    }
    a >> n
}

/// `gsm_asl` in `add.c`.
pub(super) fn gsm_asl(a: i16, n: i32) -> i16 {
    if n >= 16 {
        return 0;
    }
    if n <= -16 {
        return -i16::from(a < 0);
    }
    if n < 0 {
        return gsm_asr(a, -n);
    }
    (i32::from(a) << n) as i16
}
