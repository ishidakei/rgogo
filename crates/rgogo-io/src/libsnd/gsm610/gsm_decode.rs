// Ported from the GSM 06.10 library bundled with libsndfile 0.0.26 in
// gogo-no-coda (file_io/libsnd/GSM610/gsm_decode.c).
//
// gsm_decode.c carries this notice:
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

//! Unpacking of one GSM 06.10 frame in the WAV49 layout.

use super::GsmState;
use super::decode::gsm_decoder;

/// The shift register `sr` that `gsm_decode` refills byte by byte: the
/// WAV49 layout stores every parameter least significant bit first.
struct ShiftRegister<'a> {
    bytes: &'a [u8],
    sr: u32,
    bits: u32,
}

impl ShiftRegister<'_> {
    fn take(&mut self, width: u32) -> i16 {
        while self.bits < width {
            let (&byte, rest) = self.bytes.split_first().unwrap_or((&0, &[]));
            self.bytes = rest;
            self.sr |= u32::from(byte) << self.bits;
            self.bits += 8;
        }
        let value = self.sr & ((1 << width) - 1);
        self.sr >>= width;
        self.bits -= width;
        value as i16
    }
}

/// `gsm_decode` in `gsm_decode.c`, WAV49 branch.
///
/// Frames come in pairs sharing 65 bytes: the odd frame takes 33 bytes and
/// leaves four bits over, which the even frame, 32 bytes long, starts with.
/// Upstream writes both unpacking sequences out statement by statement; the
/// field order and widths are the same in both.
pub(crate) fn gsm_decode(s: &mut GsmState, c: &[u8], target: &mut [i16; 160]) {
    let mut larc = [0i16; 8];
    let mut nc = [0i16; 4];
    let mut mc = [0i16; 4];
    let mut bc = [0i16; 4];
    let mut xmaxc = [0i16; 4];
    let mut xmc = [0i16; 13 * 4];

    s.frame_index = !s.frame_index;
    let mut reg = if s.frame_index {
        ShiftRegister {
            bytes: c,
            sr: 0,
            bits: 0,
        }
    } else {
        ShiftRegister {
            bytes: c,
            sr: u32::from(s.frame_chain),
            bits: 4,
        }
    };

    for (larc, width) in larc.iter_mut().zip([6, 6, 5, 5, 4, 4, 3, 3]) {
        *larc = reg.take(width);
    }
    for j in 0..4 {
        nc[j] = reg.take(7);
        bc[j] = reg.take(2);
        mc[j] = reg.take(2);
        xmaxc[j] = reg.take(6);
        for xmc in &mut xmc[13 * j..13 * (j + 1)] {
            *xmc = reg.take(3);
        }
    }

    if s.frame_index {
        s.frame_chain = (reg.sr & 0xF) as u8;
    }

    gsm_decoder(s, &larc, &nc, &bc, &mc, &xmaxc, &xmc, target);
}
