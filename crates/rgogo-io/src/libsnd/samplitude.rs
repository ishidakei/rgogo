// Ported from libsndfile 0.0.26 as bundled with gogo-no-coda
// (file_io/libsnd/samplitude.c).
//
// Copyright (C) 2000-2001 Erik de Castro Lopo <erikd@zip.com.au>
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as published by
// the Free Software Foundation; either version 2.1 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA.
//
// Ported to Rust by Kei Ishida in 2026.

//! Samplitude (RAP) marker check.
//!
//! Upstream's Samplitude support is a stub: it checks two markers and
//! reads nothing else, so no Samplitude file can be opened. Only the error
//! code depends on this function.

use super::common::{SFE_SMTD_NO_SAMR, SFE_SMTD_NO_SEKD, SfPrivate, make_marker};

const SEKD_MARKER: u32 = make_marker(b'S', b'E', b'K', b'D');
const SAMR_MARKER: u32 = make_marker(b'S', b'A', b'M', b'R');

/// `smpltd_open_read` in `samplitude.c`.
///
/// The markers are read from wherever the file type detection left the
/// file, twelve bytes in, not from the start of the file where the
/// detection found them. A real file therefore fails with
/// `SFE_SMTD_NO_SEKD`.
pub(crate) fn smpltd_open_read(psf: &mut SfPrivate) -> i32 {
    let sekd = psf.read_marker();
    let samr = psf.read_marker();
    if sekd != SEKD_MARKER {
        return SFE_SMTD_NO_SEKD;
    }
    if samr != SAMR_MARKER {
        return SFE_SMTD_NO_SAMR;
    }

    0
}
