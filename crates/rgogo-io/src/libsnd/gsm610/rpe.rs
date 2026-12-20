// Ported from the GSM 06.10 library bundled with libsndfile 0.0.26 in
// gogo-no-coda (file_io/libsnd/GSM610/rpe.c).
//
// rpe.c carries this notice:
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

//! RPE decoding section.

use super::add::{gsm_add, gsm_asl, gsm_asr, gsm_mult_r, gsm_sub};
use super::table::GSM_FAC;

/// `APCM_quantization_xmaxc_to_exp_mant` in `rpe.c`: exponent and mantissa
/// of the decoded version of xmaxc.
fn apcm_quantization_xmaxc_to_exp_mant(xmaxc: i16) -> (i16, i16) {
    let mut exp = 0i16;
    if xmaxc > 15 {
        exp = (xmaxc >> 3) - 1;
    }
    let mut mant = xmaxc - (exp << 3);

    if mant == 0 {
        exp = -4;
        mant = 7;
    } else {
        while mant <= 7 {
            mant = (mant << 1) | 1;
            exp -= 1;
        }
        mant -= 8;
    }

    (exp, mant)
}

/// `APCM_inverse_quantization` in `rpe.c`: decodes the RPE sequence of coded
/// xMc [0..12] samples to obtain the xMp [0..12] array.
fn apcm_inverse_quantization(xmc: &[i16], mant: i16, exp: i16, xmp: &mut [i16; 13]) {
    let temp1 = GSM_FAC[(mant & 7) as usize];
    let temp2 = gsm_sub(6, i32::from(exp));
    let temp3 = gsm_asl(1, i32::from(gsm_sub(i32::from(temp2), 1)));

    for (xmp, &xmc) in xmp.iter_mut().zip(xmc) {
        // Restore sign: 3 bit unsigned to 4 bit signed, then to 16 bit
        // signed.
        let mut temp = ((i32::from(xmc) << 1) - 7) as i16;
        temp = (i32::from(temp) << 12) as i16;
        temp = gsm_mult_r(temp1, temp) as i16;
        temp = gsm_add(i32::from(temp), i32::from(temp3));
        *xmp = gsm_asr(temp, i32::from(temp2));
    }
}

/// `RPE_grid_positioning` in `rpe.c`: the decoded RPE samples upsampled by a
/// factor of 3 by inserting zero values, starting at grid position `mc`.
fn rpe_grid_positioning(mc: i16, xmp: &[i16; 13], ep: &mut [i16; 40]) {
    let mc = (mc & 3) as usize;
    ep.fill(0);
    for (i, &value) in xmp.iter().enumerate() {
        ep[mc + 3 * i] = value;
    }
}

/// `Gsm_RPE_Decoding` in `rpe.c`.
pub(super) fn gsm_rpe_decoding(xmaxcr: i16, mcr: i16, xmcr: &[i16], erp: &mut [i16; 40]) {
    let mut xmp = [0i16; 13];

    let (exp, mant) = apcm_quantization_xmaxc_to_exp_mant(xmaxcr);
    apcm_inverse_quantization(xmcr, mant, exp, &mut xmp);
    rpe_grid_positioning(mcr, &xmp, erp);
}
