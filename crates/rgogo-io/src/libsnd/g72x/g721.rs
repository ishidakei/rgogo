// Ported from the G.72x code bundled with libsndfile 0.0.26 in gogo-no-coda
// (file_io/libsnd/G72x/g721.c).
//
// This source code is a product of Sun Microsystems, Inc. and is provided
// for unrestricted use.  Users may copy or modify this source code without
// charge.
//
// SUN SOURCE CODE IS PROVIDED AS IS WITH NO WARRANTIES OF ANY KIND INCLUDING
// THE WARRANTIES OF DESIGN, MERCHANTIBILITY AND FITNESS FOR A PARTICULAR
// PURPOSE, OR ARISING FROM A COURSE OF DEALING, USAGE OR TRADE PRACTICE.
//
// Sun source code is provided with no support and without any obligation on
// the part of Sun Microsystems, Inc. to assist in its use, correction,
// modification or enhancement.
//
// SUN MICROSYSTEMS, INC. SHALL HAVE NO LIABILITY WITH RESPECT TO THE
// INFRINGEMENT OF COPYRIGHTS, TRADE SECRETS OR ANY PATENTS BY THIS SOFTWARE
// OR ANY PART THEREOF.
//
// In no event will Sun Microsystems, Inc. be liable for any lost revenue
// or profits or other special, indirect and consequential damages, even if
// Sun has been advised of the possibility of such damages.
//
// Sun Microsystems, Inc.
// 2550 Garcia Avenue
// Mountain View, California  94043
//
// Ported to Rust by Kei Ishida in 2026.

//! CCITT G.721 ADPCM, decoder only.

use super::{G72xState, predictor_pole, predictor_zero, reconstruct, step_size, update};

/// `_dqlntab` in `g721.c`: maps G.721 code word to reconstructed scale
/// factor normalized log magnitude values.
static DQLNTAB: [i16; 16] = [
    -2048, 4, 135, 213, 273, 323, 373, 425, 425, 373, 323, 273, 213, 135, 4, -2048,
];

/// `_witab` in `g721.c`: maps G.721 code word to log of scale factor
/// multiplier.
static WITAB: [i16; 16] = [
    -12, 18, 41, 64, 112, 198, 355, 1122, 1122, 355, 198, 112, 64, 41, 18, -12,
];

/// `_fitab` in `g721.c`: maps G.721 code words to a set of values whose
/// long and short term averages are computed and then compared to give an
/// indication how stationary (steady state) the signal is.
static FITAB: [i16; 16] = [
    0, 0, 0, 0x200, 0x200, 0x200, 0x600, 0xE00, 0xE00, 0x600, 0x200, 0x200, 0x200, 0, 0, 0,
];

/// `g721_decoder` in `g721.c`: decodes a 4-bit code of G.721 encoded data
/// and returns the resulting linear PCM value.
pub(super) fn g721_decoder(i: i32, state: &mut G72xState) -> i32 {
    // Mask to get proper bits.
    let i = (i & 0x0f) as usize;
    // ACCUM
    let sezi = predictor_zero(state) as i16;
    let sez = sezi >> 1;
    let sei = (i32::from(sezi) + predictor_pole(state)) as i16;
    // se = estimated signal
    let se = sei >> 1;

    // MIX: dynamic quantizer step size.
    let y = step_size(state) as i16;

    // Quantized diff.
    let dq = reconstruct(i & 0x08 != 0, i32::from(DQLNTAB[i]), i32::from(y)) as i16;

    // ADDB: reconstructed signal.
    let sr = (if dq < 0 {
        i32::from(se) - (i32::from(dq) & 0x3FFF)
    } else {
        i32::from(se) + i32::from(dq)
    }) as i16;

    // Pole prediction diff.
    let dqsez = (i32::from(sr) - i32::from(se) + i32::from(sez)) as i16;

    update(
        4,
        i32::from(y),
        i32::from(WITAB[i]) << 5,
        i32::from(FITAB[i]),
        i32::from(dq),
        i32::from(sr),
        i32::from(dqsez),
        state,
    );

    // sr was 14-bit dynamic range.
    i32::from(sr) << 2
}
