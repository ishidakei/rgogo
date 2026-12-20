// Ported from the GSM 06.10 library bundled with libsndfile 0.0.26 in
// gogo-no-coda (file_io/libsnd/GSM610/decode.c).
//
// decode.c carries this notice:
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

//! 4.3 Fixed point implementation of the RPE-LTP decoder.

use super::GsmState;
use super::add::{gsm_add, gsm_mult_r};
use super::long_term::gsm_long_term_synthesis_filtering;
use super::rpe::gsm_rpe_decoding;
use super::short_term::gsm_short_term_synthesis_filter;

/// `Postprocessing` in `decode.c`.
fn postprocessing(s: &mut GsmState, samples: &mut [i16; 160]) {
    let mut msr = s.msr;

    for sample in samples.iter_mut() {
        let tmp = gsm_mult_r(msr, 28180) as i16;
        // Deemphasis
        msr = gsm_add(i32::from(*sample), i32::from(tmp));
        // Truncation & Upscaling
        *sample = (i32::from(gsm_add(i32::from(msr), i32::from(msr))) & 0xFFF8) as i16;
    }
    s.msr = msr;
}

/// `Gsm_Decoder` in `decode.c`.
#[allow(clippy::too_many_arguments)]
pub(super) fn gsm_decoder(
    s: &mut GsmState,
    larcr: &[i16; 8],
    ncr: &[i16; 4],
    bcr: &[i16; 4],
    mcr: &[i16; 4],
    xmaxcr: &[i16; 4],
    xmcr: &[i16; 13 * 4],
    out: &mut [i16; 160],
) {
    let mut erp = [0i16; 40];
    let mut wt = [0i16; 160];

    for j in 0..4 {
        gsm_rpe_decoding(xmaxcr[j], mcr[j], &xmcr[13 * j..13 * (j + 1)], &mut erp);
        gsm_long_term_synthesis_filtering(s, ncr[j], bcr[j], &erp);

        // drp [0..39], which is dp0 [120..159].
        wt[j * 40..(j + 1) * 40].copy_from_slice(&s.dp0[120..160]);
    }

    gsm_short_term_synthesis_filter(s, larcr, &wt, out);
    postprocessing(s, out);
}
