// Ported from the G.72x code bundled with libsndfile 0.0.26 in gogo-no-coda
// (file_io/libsnd/G72x/g72x.c).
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
// The constants and G72xData below are ported from
// file_io/libsnd/G72x/g72x.h:
//
//   Copyright (C) 1999-2001 Erik de Castro Lopo <erikd@zip.com.au>
//
//   This program is free software; you can redistribute it and/or modify
//   it under the terms of the GNU Lesser General Public License as published by
//   the Free Software Foundation; either version 2.1 of the License, or
//   (at your option) any later version.
//
//   This program is distributed in the hope that it will be useful,
//   but WITHOUT ANY WARRANTY; without even the implied warranty of
//   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//   GNU Lesser General Public License for more details.
//
//   You should have received a copy of the GNU Lesser General Public License
//   along with this program; if not, write to the Free Software
//   Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA.
//
// Ported to Rust by Kei Ishida in 2026.

//! Common routines for G.721 and G.723 conversions, decoder side.

mod g721;
mod g723_24;

/// `G72x_BLOCK_SIZE` in `g72x.h`: samples per block.
pub(crate) const G72X_BLOCK_SIZE: usize = 3 * 5 * 8;

/// `G723_24_BITS_PER_SAMPLE` in `g72x.h`.
pub(crate) const G723_24_BITS_PER_SAMPLE: i32 = 3;
/// `G721_32_BITS_PER_SAMPLE` in `g72x.h`.
pub(crate) const G721_32_BITS_PER_SAMPLE: i32 = 4;

/// `G723_24_BYTES_PER_BLOCK` in `g72x.h`.
pub(crate) const G723_24_BYTES_PER_BLOCK: i32 =
    (G723_24_BITS_PER_SAMPLE * G72X_BLOCK_SIZE as i32) / 8;
/// `G721_32_BYTES_PER_BLOCK` in `g72x.h`.
pub(crate) const G721_32_BYTES_PER_BLOCK: i32 =
    (G721_32_BITS_PER_SAMPLE * G72X_BLOCK_SIZE as i32) / 8;

/// `power2` in `g72x.c`.
static POWER2: [i16; 15] = [
    1, 2, 4, 8, 0x10, 0x20, 0x40, 0x80, 0x100, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000,
];

// The struct below is ported from file_io/libsnd/G72x/private.h:
//
//   This source code is a product of Sun Microsystems, Inc. and is provided
//   for unrestricted use.  Users may copy or modify this source code without
//   charge.
//
//   SUN SOURCE CODE IS PROVIDED AS IS WITH NO WARRANTIES OF ANY KIND INCLUDING
//   THE WARRANTIES OF DESIGN, MERCHANTIBILITY AND FITNESS FOR A PARTICULAR
//   PURPOSE, OR ARISING FROM A COURSE OF DEALING, USAGE OR TRADE PRACTICE.
//
//   Sun source code is provided with no support and without any obligation on
//   the part of Sun Microsystems, Inc. to assist in its use, correction,
//   modification or enhancement.
//
//   SUN MICROSYSTEMS, INC. SHALL HAVE NO LIABILITY WITH RESPECT TO THE
//   INFRINGEMENT OF COPYRIGHTS, TRADE SECRETS OR ANY PATENTS BY THIS SOFTWARE
//   OR ANY PART THEREOF.
//
//   In no event will Sun Microsystems, Inc. be liable for any lost revenue
//   or profits or other special, indirect and consequential damages, even if
//   Sun has been advised of the possibility of such damages.
//
//   Sun Microsystems, Inc.
//   2550 Garcia Avenue
//   Mountain View, California  94043

/// `G72x_STATE` in `private.h`. `yl` is a C `long`, 32 bits wide on
/// upstream's targets.
struct G72xState {
    /// Locked or steady state step size multiplier.
    yl: i32,
    /// Unlocked or non-steady state step size multiplier.
    yu: i16,
    /// Short term energy estimate.
    dms: i16,
    /// Long term energy estimate.
    dml: i16,
    /// Linear weighting coefficient of 'yl' and 'yu'.
    ap: i16,
    /// Coefficients of pole portion of prediction filter.
    a: [i16; 2],
    /// Coefficients of zero portion of prediction filter.
    b: [i16; 6],
    /// Signs of previous two samples of a partially reconstructed signal.
    pk: [i16; 2],
    /// Previous 6 samples of the quantized difference signal, in an
    /// internal floating point format.
    dq: [i16; 6],
    /// Previous 2 samples of the reconstructed signal, in the same format.
    sr: [i16; 2],
    /// Delayed tone detect.
    td: i8,
    /// The `decoder` function pointer and `codec_bits` of upstream.
    codec: Codec,
}

#[derive(Clone, Copy)]
enum Codec {
    G721,
    G723_24,
}

impl Codec {
    fn bits(self) -> i32 {
        match self {
            Codec::G721 => G721_32_BITS_PER_SAMPLE,
            Codec::G723_24 => G723_24_BITS_PER_SAMPLE,
        }
    }
}

/// `G72x_DATA` in `g72x.h`.
pub(crate) struct G72xData {
    state: G72xState,
    pub(crate) blocksize: i32,
    pub(crate) samplesperblock: i32,
    pub(crate) bytesperblock: i32,
    pub(crate) blocks: i32,
    pub(crate) blockcount: i32,
    pub(crate) samplecount: i32,
    pub(crate) block: [u8; G72X_BLOCK_SIZE],
    pub(crate) samples: [i16; G72X_BLOCK_SIZE],
}

/// `quan` in `g72x.c`: quantizes `val` against `table`; returns `i` if
/// `table [i - 1] <= val < table [i]`.
fn quan(val: i32, table: &[i16]) -> i32 {
    table
        .iter()
        .position(|&entry| val < i32::from(entry))
        .unwrap_or(table.len()) as i32
}

/// `fmult` in `g72x.c`: the integer product of the 14-bit integer `an` and
/// the "floating point" representation (4-bit exponent, 6-bit mantissa)
/// `srn`.
fn fmult(an: i32, srn: i32) -> i32 {
    let anmag = (if an > 0 {
        an
    } else {
        an.wrapping_neg() & 0x1FFF
    }) as i16;
    let anexp = (quan(i32::from(anmag), &POWER2) - 6) as i16;
    let anmant = (if anmag == 0 {
        32
    } else if anexp >= 0 {
        i32::from(anmag) >> anexp
    } else {
        i32::from(anmag) << -anexp
    }) as i16;
    let wanexp = (i32::from(anexp) + ((srn >> 6) & 0xF) - 13) as i16;

    let wanmant = ((i32::from(anmant) * (srn & 0o77) + 0x30) >> 4) as i16;
    let retval = (if wanexp >= 0 {
        (i32::from(wanmant) << wanexp) & 0x7FFF
    } else {
        i32::from(wanmant) >> -wanexp
    }) as i16;

    if (an ^ srn) < 0 {
        -i32::from(retval)
    } else {
        i32::from(retval)
    }
}

/// `private_init_state` in `g72x.c`. The initial state values are specified
/// in the CCITT G.721 document.
fn private_init_state(codec: Codec) -> G72xState {
    G72xState {
        yl: 34816,
        yu: 544,
        dms: 0,
        dml: 0,
        ap: 0,
        a: [0; 2],
        b: [0; 6],
        pk: [0; 2],
        dq: [32; 6],
        sr: [32; 2],
        td: 0,
        codec,
    }
}

/// `g72x_reader_init` in `g72x.c`, for the two codecs the AU reader offers.
/// Returns `None` for other bit widths, where upstream returns 1.
pub(crate) fn g72x_reader_init(bits_per_sample: i32) -> Option<G72xData> {
    let (codec, blocksize) = match bits_per_sample {
        G723_24_BITS_PER_SAMPLE => (Codec::G723_24, G723_24_BYTES_PER_BLOCK),
        G721_32_BITS_PER_SAMPLE => (Codec::G721, G721_32_BYTES_PER_BLOCK),
        _ => return None,
    };

    Some(G72xData {
        state: private_init_state(codec),
        blocksize,
        samplesperblock: G72X_BLOCK_SIZE as i32,
        bytesperblock: 0,
        blocks: 0,
        blockcount: 0,
        samplecount: 0,
        block: [0; G72X_BLOCK_SIZE],
        samples: [0; G72X_BLOCK_SIZE],
    })
}

/// `unpack_bytes` in `g72x.c`.
///
/// The loop condition lets the index reach `blocksize`, so one byte past
/// the data just read is consumed too: after a short read that is a byte
/// left over from the previous block.
fn unpack_bytes(data: &mut G72xData, bits: i32) -> usize {
    let mut in_buffer = 0u32;
    let mut in_bits = 0;
    let mut bindex = 0i32;
    let mut k = 0;

    while bindex <= data.blocksize && k < G72X_BLOCK_SIZE {
        if in_bits < bits {
            let in_byte = data.block.get(bindex as usize).copied().unwrap_or(0);
            bindex += 1;

            in_buffer |= u32::from(in_byte) << in_bits;
            in_bits += 8;
        }
        data.samples[k] = (in_buffer & ((1 << bits) - 1)) as i16;
        in_buffer >>= bits;
        in_bits -= bits;
        k += 1;
    }

    k
}

/// `g72x_decode_block` in `g72x.c`. Samples past the unpacked count keep
/// their values from the previous block.
pub(crate) fn g72x_decode_block(data: &mut G72xData) {
    let codec = data.state.codec;
    let count = unpack_bytes(data, codec.bits());

    for sample in &mut data.samples[..count] {
        let code = i32::from(*sample);
        *sample = match codec {
            Codec::G721 => g721::g721_decoder(code, &mut data.state),
            Codec::G723_24 => g723_24::g723_24_decoder(code, &mut data.state),
        } as i16;
    }
}

/// `predictor_zero` in `g72x.c`: computes the estimated signal from the
/// 6-zero predictor.
fn predictor_zero(state: &G72xState) -> i32 {
    let mut sezi = fmult(i32::from(state.b[0] >> 2), i32::from(state.dq[0]));
    for i in 1..6 {
        sezi += fmult(i32::from(state.b[i] >> 2), i32::from(state.dq[i]));
    }
    sezi
}

/// `predictor_pole` in `g72x.c`: computes the estimated signal from the
/// 2-pole predictor.
fn predictor_pole(state: &G72xState) -> i32 {
    fmult(i32::from(state.a[1] >> 2), i32::from(state.sr[1]))
        + fmult(i32::from(state.a[0] >> 2), i32::from(state.sr[0]))
}

/// `step_size` in `g72x.c`: computes the quantization step size of the
/// adaptive quantizer.
fn step_size(state: &G72xState) -> i32 {
    if state.ap >= 256 {
        i32::from(state.yu)
    } else {
        let mut y = state.yl >> 6;
        let dif = i32::from(state.yu) - y;
        let al = i32::from(state.ap >> 2);
        if dif > 0 {
            y += dif.wrapping_mul(al) >> 6;
        } else if dif < 0 {
            y += (dif.wrapping_mul(al) + 0x3F) >> 6;
        }
        y
    }
}

/// `reconstruct` in `g72x.c`: returns the reconstructed difference signal
/// obtained from codeword `dqln` and quantization step size scale factor
/// `y`. Multiplication is performed in the log base 2 domain as addition.
fn reconstruct(sign: bool, dqln: i32, y: i32) -> i32 {
    // ADDA
    let dql = (dqln + (y >> 2)) as i16;

    if dql < 0 {
        if sign { -0x8000 } else { 0 }
    } else {
        // ANTILOG
        let dex = (dql >> 7) & 15;
        let dqt = 128 + (dql & 127);
        // x86 masks the shift count where C leaves a negative one
        // undefined; `wrapping_shr` does the same.
        let dq = ((i32::from(dqt) << 7).wrapping_shr((14 - i32::from(dex)) as u32)) as i16;
        if sign {
            i32::from(dq) - 0x8000
        } else {
            i32::from(dq)
        }
    }
}

/// The "FLOAT A" / "FLOAT B" conversion of `update` in `g72x.c`: magnitude
/// to 4-bit exponent, 6-bit mantissa.
fn to_float(mag: i32) -> i32 {
    let exp = quan(mag, &POWER2);
    (exp << 6) + ((mag << 6) >> exp)
}

/// `update` in `g72x.c`: updates the state variables for each output code.
#[allow(clippy::too_many_arguments)]
fn update(
    code_size: i32,
    y: i32,
    wi: i32,
    fi: i32,
    dq: i32,
    sr: i32,
    dqsez: i32,
    state: &mut G72xState,
) {
    let mut a2p = 0i16;

    // Needed in updating predictor poles.
    let pk0: i16 = if dqsez < 0 { 1 } else { 0 };

    // Prediction difference magnitude.
    let mag = (dq & 0x7FFF) as i16;
    // TRANS
    let ylint = (state.yl >> 15) as i16;
    let ylfrac = ((state.yl >> 10) & 0x1F) as i16;
    let thr1 = (32 + i32::from(ylfrac)).wrapping_shl(ylint as u32) as i16;
    let thr2 = if ylint > 9 { 31 << 10 } else { thr1 };
    let dqthr = ((i32::from(thr2) + i32::from(thr2 >> 1)) >> 1) as i16;
    // Voice, or data with a small magnitude, is treated as voice; otherwise
    // the signal is data (modem).
    let tr = state.td != 0 && mag > dqthr;

    // Quantizer scale factor adaptation.

    // FUNCTW & FILTD & DELAY: update non-steady state step size multiplier.
    state.yu = (y + ((wi - y) >> 5)) as i16;

    // LIMB: 544 <= yu <= 5120
    state.yu = state.yu.clamp(544, 5120);

    // FILTE & DELAY: update steady state step size multiplier.
    state.yl = state
        .yl
        .wrapping_add(i32::from(state.yu) + (state.yl.wrapping_neg() >> 6));

    // Adaptive predictor coefficients.
    if tr {
        // Reset a's and b's for modem signal.
        state.a = [0; 2];
        state.b = [0; 6];
    } else {
        // UPA2
        let pks1 = pk0 ^ state.pk[0];

        // Update predictor pole a[1].
        a2p = (i32::from(state.a[1]) - i32::from(state.a[1] >> 7)) as i16;
        if dqsez != 0 {
            let fa1 = (if pks1 != 0 {
                i32::from(state.a[0])
            } else {
                -i32::from(state.a[0])
            }) as i16;
            // a2p = function of fa1
            if fa1 < -8191 {
                a2p = (i32::from(a2p) - 0x100) as i16;
            } else if fa1 > 8191 {
                a2p = (i32::from(a2p) + 0xFF) as i16;
            } else {
                a2p = (i32::from(a2p) + i32::from(fa1 >> 5)) as i16;
            }

            if pk0 ^ state.pk[1] != 0 {
                // LIMC
                if a2p <= -12160 {
                    a2p = -12288;
                } else if a2p >= 12416 {
                    a2p = 12288;
                } else {
                    a2p -= 0x80;
                }
            } else if a2p <= -12416 {
                a2p = -12288;
            } else if a2p >= 12160 {
                a2p = 12288;
            } else {
                a2p += 0x80;
            }
        }

        // TRIGB & DELAY
        state.a[1] = a2p;

        // UPA1: update predictor pole a[0].
        state.a[0] = (i32::from(state.a[0]) - i32::from(state.a[0] >> 8)) as i16;
        if dqsez != 0 {
            if pks1 == 0 {
                state.a[0] = (i32::from(state.a[0]) + 192) as i16;
            } else {
                state.a[0] = (i32::from(state.a[0]) - 192) as i16;
            }
        }

        // LIMD
        let a1ul = (15360 - i32::from(a2p)) as i16;
        if i32::from(state.a[0]) < -i32::from(a1ul) {
            state.a[0] = (-i32::from(a1ul)) as i16;
        } else if state.a[0] > a1ul {
            state.a[0] = a1ul;
        }

        // UPB: update predictor zeros b[6].
        for cnt in 0..6 {
            let mut b = i32::from(state.b[cnt]);
            if code_size == 5 {
                // for 40Kbps G.723
                b -= b >> 9;
            } else {
                // for G.721 and 24Kbps G.723
                b -= b >> 8;
            }
            let mut b = b as i16;
            if dq & 0x7FFF != 0 {
                // XOR
                if (dq ^ i32::from(state.dq[cnt])) >= 0 {
                    b = (i32::from(b) + 128) as i16;
                } else {
                    b = (i32::from(b) - 128) as i16;
                }
            }
            state.b[cnt] = b;
        }
    }

    state.dq.copy_within(0..5, 1);
    // FLOAT A: convert dq[0] to 4-bit exp, 6-bit mantissa f.p.
    state.dq[0] = if mag == 0 {
        if dq >= 0 { 0x20 } else { 0xFC20u16 as i16 }
    } else if dq >= 0 {
        to_float(i32::from(mag)) as i16
    } else {
        (to_float(i32::from(mag)) - 0x400) as i16
    };

    state.sr[1] = state.sr[0];
    // FLOAT B: convert sr to 4-bit exp., 6-bit mantissa f.p.
    state.sr[0] = if sr == 0 {
        0x20
    } else if sr > 0 {
        to_float(sr) as i16
    } else if sr > -32768 {
        (to_float(i32::from((-sr) as i16)) - 0x400) as i16
    } else {
        0xFC20u16 as i16
    };

    // DELAY A
    state.pk[1] = state.pk[0];
    state.pk[0] = pk0;

    // TONE
    state.td = if tr {
        // This sample has been treated as data; the next one will be
        // treated as voice.
        0
    } else if a2p < -11776 {
        // Small sample-to-sample correlation: signal may be data.
        1
    } else {
        // Signal is voice.
        0
    };

    // Adaptation speed control.

    // FILTA
    state.dms = (i32::from(state.dms) + ((fi - i32::from(state.dms)) >> 5)) as i16;
    // FILTB
    state.dml = (i32::from(state.dml) + (((fi << 2) - i32::from(state.dml)) >> 7)) as i16;

    let ap = i32::from(state.ap);
    state.ap = if tr {
        256
    } else if y < 1536
        || state.td == 1
        || ((i32::from(state.dms) << 2) - i32::from(state.dml)).abs() >= i32::from(state.dml >> 3)
    {
        // SUBTC
        (ap + ((0x200 - ap) >> 4)) as i16
    } else {
        (ap + ((-ap) >> 4)) as i16
    };
}
