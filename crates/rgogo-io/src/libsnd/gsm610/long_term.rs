// Ported from the GSM 06.10 library bundled with libsndfile 0.0.26 in
// gogo-no-coda (file_io/libsnd/GSM610/long_term.c).
//
// long_term.c carries this notice:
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

//! Long term predictor (LTP) section, synthesis side.

use super::GsmState;
use super::add::{gsm_add, gsm_mult_r};
use super::table::GSM_QLB;

/// `Gsm_Long_Term_Synthesis_Filtering` in `long_term.c`.
///
/// Upstream's `drp` points at `S->dp0 + 120`; `drp [k]` is `dp0 [120 + k]`
/// here.
pub(super) fn gsm_long_term_synthesis_filtering(
    s: &mut GsmState,
    ncr: i16,
    bcr: i16,
    erp: &[i16; 40],
) {
    // Check the limits of Nr.
    let nr = if !(40..=120).contains(&ncr) {
        s.nrp
    } else {
        ncr
    };
    s.nrp = nr;
    let nr = nr.clamp(40, 120) as usize;

    // Decoding of the LTP gain bcr.
    let brp = GSM_QLB[(bcr & 3) as usize];

    // Computation of the reconstructed short term residual signal
    // drp [0..39].
    for (k, &erp) in erp.iter().enumerate() {
        let drpp = gsm_mult_r(brp, s.dp0[120 + k - nr]) as i16;
        s.dp0[120 + k] = gsm_add(i32::from(erp), i32::from(drpp));
    }

    // Update of the reconstructed short term residual signal
    // drp [-1..-120].
    s.dp0.copy_within(40..160, 0);
}
