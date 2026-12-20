// Ported from the GSM 06.10 library bundled with libsndfile 0.0.26 in
// gogo-no-coda (file_io/libsnd/GSM610/short_term.c).
//
// short_term.c carries this notice:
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

//! Short term synthesis filtering section.

use super::GsmState;
use super::add::{gsm_add, gsm_mult_r, gsm_sub};

/// `Decoding_of_the_coded_Log_Area_Ratios` in `short_term.c`.
fn decoding_of_the_coded_log_area_ratios(larc: &[i16; 8], larpp: &mut [i16; 8]) {
    // (B, MIC, INVA) of upstream's STEP macro. The addition of MIC restores
    // the sign of LARc.
    const STEPS: [(i32, i32, i16); 8] = [
        (0, -32, 13107),
        (0, -32, 13107),
        (2048, -16, 13107),
        (-2560, -16, 13107),
        (94, -8, 19223),
        (-1792, -8, 17476),
        (-341, -4, 31454),
        (-1144, -4, 29708),
    ];

    for ((larpp, &larc), (b, mic, inva)) in larpp.iter_mut().zip(larc).zip(STEPS) {
        let mut temp1 = (i32::from(gsm_add(i32::from(larc), mic)) << 10) as i16;
        temp1 = gsm_sub(i32::from(temp1), b << 1);
        temp1 = gsm_mult_r(inva, temp1) as i16;
        *larpp = gsm_add(i32::from(temp1), i32::from(temp1));
    }
}

/// `Coefficients_0_12` in `short_term.c`.
fn coefficients_0_12(larpp_j_1: &[i16; 8], larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    for i in 0..8 {
        larp[i] = gsm_add(i32::from(larpp_j_1[i] >> 2), i32::from(larpp_j[i] >> 2));
        larp[i] = gsm_add(i32::from(larp[i]), i32::from(larpp_j_1[i] >> 1));
    }
}

/// `Coefficients_13_26` in `short_term.c`.
fn coefficients_13_26(larpp_j_1: &[i16; 8], larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    for i in 0..8 {
        larp[i] = gsm_add(i32::from(larpp_j_1[i] >> 1), i32::from(larpp_j[i] >> 1));
    }
}

/// `Coefficients_27_39` in `short_term.c`.
fn coefficients_27_39(larpp_j_1: &[i16; 8], larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    for i in 0..8 {
        larp[i] = gsm_add(i32::from(larpp_j_1[i] >> 2), i32::from(larpp_j[i] >> 2));
        larp[i] = gsm_add(i32::from(larp[i]), i32::from(larpp_j[i] >> 1));
    }
}

/// `Coefficients_40_159` in `short_term.c`.
fn coefficients_40_159(larpp_j: &[i16; 8], larp: &mut [i16; 8]) {
    *larp = *larpp_j;
}

/// `LARp_to_rp` in `short_term.c`: turns the interpolated log area ratios
/// into reflection coefficients, in place.
fn larp_to_rp(larp: &mut [i16; 8]) {
    fn expand(temp: i32) -> i32 {
        if temp < 11059 {
            temp << 1
        } else if temp < 20070 {
            temp + 11059
        } else {
            i32::from(gsm_add(temp >> 2, 26112))
        }
    }

    for larp in larp.iter_mut() {
        if *larp < 0 {
            let temp = if *larp == i16::MIN {
                i32::from(i16::MAX)
            } else {
                -i32::from(*larp)
            };
            *larp = (-expand(temp)) as i16;
        } else {
            *larp = expand(i32::from(*larp)) as i16;
        }
    }
}

/// The inlined `gsm_mult_r` of `Short_term_synthesis_filtering`, which
/// unlike the `GSM_MULT_R` macro handles `MIN_WORD * MIN_WORD`.
fn mult_r(a: i16, b: i16) -> i16 {
    if a == i16::MIN && b == i16::MIN {
        i16::MAX
    } else {
        gsm_mult_r(a, b) as i16
    }
}

/// `Short_term_synthesis_filtering` in `short_term.c`.
fn short_term_synthesis_filtering(s: &mut GsmState, rrp: &[i16; 8], wt: &[i16], sr: &mut [i16]) {
    let v = &mut s.v;

    for (sr, &wt) in sr.iter_mut().zip(wt) {
        let mut sri = wt;
        for i in (0..8).rev() {
            sri = gsm_sub(i32::from(sri), i32::from(mult_r(rrp[i], v[i])));
            v[i + 1] = gsm_add(i32::from(v[i]), i32::from(mult_r(rrp[i], sri)));
        }
        v[0] = sri;
        *sr = sri;
    }
}

/// `Gsm_Short_Term_Synthesis_Filter` in `short_term.c`.
pub(super) fn gsm_short_term_synthesis_filter(
    s: &mut GsmState,
    larcr: &[i16; 8],
    wt: &[i16; 160],
    out: &mut [i16; 160],
) {
    let j = s.j & 1;
    s.j = j ^ 1;

    let mut larpp_j = [0i16; 8];
    decoding_of_the_coded_log_area_ratios(larcr, &mut larpp_j);
    s.larpp[j] = larpp_j;
    let larpp_j_1 = s.larpp[j ^ 1];

    let mut larp = [0i16; 8];

    coefficients_0_12(&larpp_j_1, &larpp_j, &mut larp);
    larp_to_rp(&mut larp);
    short_term_synthesis_filtering(s, &larp, &wt[..13], &mut out[..13]);

    coefficients_13_26(&larpp_j_1, &larpp_j, &mut larp);
    larp_to_rp(&mut larp);
    short_term_synthesis_filtering(s, &larp, &wt[13..27], &mut out[13..27]);

    coefficients_27_39(&larpp_j_1, &larpp_j, &mut larp);
    larp_to_rp(&mut larp);
    short_term_synthesis_filtering(s, &larp, &wt[27..40], &mut out[27..40]);

    coefficients_40_159(&larpp_j, &mut larp);
    larp_to_rp(&mut larp);
    short_term_synthesis_filtering(s, &larp, &wt[40..], &mut out[40..]);
}
