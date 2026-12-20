// Ported from the GSM 06.10 library bundled with libsndfile 0.0.26 in
// gogo-no-coda (file_io/libsnd/GSM610/private.h).
//
// private.h carries this notice:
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
// The options fixed in GsmState below are those of
// file_io/libsnd/GSM610/gsm_option.c:
//
//   Copyright 1992 by Jutta Degener and Carsten Bormann, Technische
//   Universitaet Berlin.  See the accompanying file "COPYRIGHT" for
//   details.  THERE IS ABSOLUTELY NO WARRANTY FOR THIS SOFTWARE.
//
// Ported to Rust by Kei Ishida in 2026.

//! GSM 06.10 RPE-LTP decoder, as used for the GSM 6.10 WAV format.

mod add;
mod decode;
mod gsm_decode;
mod long_term;
mod rpe;
mod short_term;
mod table;

pub(crate) use gsm_decode::gsm_decode;

/// `struct gsm_state` in `private.h`, without the members only the encoder
/// uses.
///
/// Two run-time options of upstream are fixed here because `wav_gsm610.c`
/// never sets them otherwise: `wav_fmt` is always on (the frames are packed
/// the WAV49 way), and `fast` is always off (the integer synthesis filter is
/// used, not the float one).
pub(crate) struct GsmState {
    dp0: [i16; 280],
    larpp: [[i16; 8]; 2],
    j: usize,
    nrp: i16,
    v: [i16; 9],
    msr: i16,
    /// Odd/even frame of a WAV49 pair.
    frame_index: bool,
    /// Half-byte carried from the odd frame to the even one.
    frame_chain: u8,
}

impl GsmState {
    // The function below is ported from file_io/libsnd/GSM610/gsm_create.c:
    //
    //   Copyright 1992 by Jutta Degener and Carsten Bormann, Technische
    //   Universitaet Berlin.  See the accompanying file "COPYRIGHT" for
    //   details.  THERE IS ABSOLUTELY NO WARRANTY FOR THIS SOFTWARE.

    /// `gsm_create` in `gsm_create.c`.
    pub(crate) fn new() -> GsmState {
        GsmState {
            dp0: [0; 280],
            larpp: [[0; 8]; 2],
            j: 0,
            nrp: 40,
            v: [0; 9],
            msr: 0,
            frame_index: false,
            frame_chain: 0,
        }
    }
}
