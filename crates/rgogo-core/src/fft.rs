/*
** FFT and FHT routines
**  Copyright 1988, 1993; Ron Mayer
**  Copyright (c) 2001,2002,2003 gogo-developer
**
**  fht(fz,n);
**      Does a hartley transform of "n" points in the array "fz".
**
** NOTE: This routine uses at least 2 patented algorithms, and may be
**       under the restrictions of a bunch of different organizations.
**       Although I wrote it completely myself; it is kind of a derivative
**       of a routine I once authored and released under the GPL, so it
**       may fall under the free software foundation's restrictions;
**       it was worked on as a Stanford Univ project, so they claim
**       some rights to it; it was further optimized at work here, so
**       I think this company claims parts of it.  The patents are
**       held by R. Bracewell (the FHT algorithm) and O. Buneman (the
**       trig generator), both at Stanford Univ.
**       If it were up to me, I'd say go do whatever you want with it;
**       but it would be polite to give credit to the following people
**       if you use this anywhere:
**           Euler     - probable inventor of the fourier transform.
**           Gauss     - probable inventor of the FFT.
**           Hartley   - probable inventor of the hartley transform.
**           Buneman   - for a really cool trig generator
**           Mayer(me) - for authoring this particular version and
**                       including all the optimizations in one package.
**       Thanks,
**       Ron Mayer; mayer@acuson.com
** and added some optimization by
**           Mather    - idea of using lookup table
**           Takehiro  - some dirty hack for speed up
**
** Ported to Rust by Kei Ishida in 2026.
*/

//! Ported from `engine/fft.c`, and its SSE routines from
//! `engine/i386/fftsse.nas` and `engine/i386/gogo2_fht.nas`.
//!
//! On x86 upstream compiles this file with `USE_GOGO2_FHT`, so its portable
//! path is `gogo2_fht_C`, `gogo2_fft_short_C` and `gogo2_fft_long_C`; the
//! plain `fht_C`, `fft_short_C` and `fft_long_C` are never selected there and
//! are not ported.
//!
//! With SSE there are two paths. An MPEG-1 frame with two channels has four
//! FFT inputs of the same length (both granules, left and right), and the
//! "vector4" routines transform the four side by side, one in each lane of a
//! register ([`Vector4`]). Every other frame goes through the portable
//! `gogo2_fft_*_C` with `gogo2_fht_SSE` as the transform.
//!
//! Both paths also have AVX2 and AVX-512 versions, which are rgogo's own.
//! They are not held to the bytes of upstream's SSE routines; they give the
//! bits of the portable code instead.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::api::{MU_T_AVX2, MU_T_SSE};
use crate::state::{BLKSIZE, BLKSIZE_S, FFTOFFSET, Ro};

/*
 * The two constants below are ported from engine/common.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `SQRT2` of common.h (1.4142135623730950488); a `double` constant in C,
/// the same double as this one.
const SQRT2: f64 = std::f64::consts::SQRT_2;
/// `PI` of common.h (3.14159265358979323846).
const PI: f64 = std::f64::consts::PI;

/// 1024 = 4**5
const TRI_SIZE: usize = 5 - 1;

#[allow(clippy::excessive_precision)]
static COSTAB: [f32; TRI_SIZE * 2] = [
    9.238795325112867e-01,
    3.826834323650898e-01,
    9.951847266721969e-01,
    9.801714032956060e-02,
    9.996988186962042e-01,
    2.454122852291229e-02,
    9.999811752826011e-01,
    6.135884649154475e-03,
];

#[rustfmt::skip]
static RV_TBL: [u8; 128] = [
    0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0,
    0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0,
    0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8, 0x68, 0xe8,
    0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8,
    0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4,
    0x14, 0x94, 0x54, 0xd4, 0x34, 0xb4, 0x74, 0xf4,
    0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec,
    0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc,
    0x02, 0x82, 0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2,
    0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2,
    0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea,
    0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa,
    0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6,
    0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6, 0x76, 0xf6,
    0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee,
    0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe,
];

/// Number of samples of each of its four inputs that `fft_prepare()` is
/// asked to interleave in `lame_encode_mp3_frame()`: up to the end of the
/// FFT of the second granule (encoder.c: `1152+BLKSIZE-224-MDCTDELAY`).
pub const FFT_PREPARE_COUNT: usize = 576 + BLKSIZE - FFTOFFSET + 576;

/// The function pointers `fht`, `fft_short` and `fft_long` of vfta.h, and
/// the "vector4" ones.
#[derive(Clone, Copy)]
pub struct Fns {
    /// Hartley transform of the whole slice, in place.
    pub fht: fn(&mut [f32]),
    /// `(ro, wsamp, mfbuf)`: `wsamp` is `float [channels][3][BLKSIZE_s]`,
    /// `mfbuf` starts at a `float [channels][4][576]`.
    pub fft_short: fn(&Ro, &mut [f32], &[f32]),
    /// `(ro, wsamp, mfbuf)`: `wsamp` is `float [channels][BLKSIZE]`, `mfbuf`
    /// starts at a `float [channels][4][576]`.
    pub fft_long: fn(&Ro, &mut [f32], &[f32]),
    /// `None` is upstream's `fht_vector4 == NULL`, which the encoder and the
    /// psychoacoustic model test to know how the FFT stage lays out its
    /// results. `RO.window` and `RO.window_s` are in the order of the vector
    /// routines exactly when this is set.
    pub vector4: Option<Vector4>,
}

/// The function pointers `fht_vector4`, `fft_short_vector4`,
/// `fft_long_vector4`, `fft_prepare` and `psy_prepare` of vfta.h, which
/// upstream sets together.
///
/// Their arrays hold four channels interleaved: value `i` of channel `c` is
/// at `[i * 4 + c]`. In the FFT stage the channels are granule 0 left,
/// granule 0 right, granule 1 left, granule 1 right.
#[derive(Clone, Copy)]
pub struct Vector4 {
    /// `(fz)`: Hartley transform of each of the four channels, in place.
    /// `fz.len()` is four times upstream's `n`.
    pub fht_vector4: fn(&mut [f32]),
    /// `(ro, wsamp, work)`: the three short FFTs of the samples that
    /// `fft_prepare` left in `work`, as `float [3][BLKSIZE_s][4]`.
    pub fft_short_vector4: fn(&Ro, &mut [f32], &[f32]),
    /// `(ro, wsamp, work)`: the long FFT, as `float [BLKSIZE][4]`.
    pub fft_long_vector4: fn(&Ro, &mut [f32], &[f32]),
    /// `(dest, src, count)`: interleaves `count` samples of each channel of
    /// `src`, which is `tl->mfbuf`.
    pub fft_prepare: fn(&mut [f32], &[f32], usize),
    /// `(dest, src, count)`: from `count` interleaved values, of which `src`
    /// starts at the left channel of one granule, makes left, right, mid
    /// and side.
    pub psy_prepare: fn(&mut [f32], &[f32], usize),
}

impl Fns {
    pub fn scalar() -> Self {
        Self {
            fht: gogo2_fht_c,
            fft_short: gogo2_fft_short_c,
            fft_long: gogo2_fft_long_c,
            vector4: None,
        }
    }
}

/// Ported from `gogo2_fht_C()` in fft.c. `fz.len()` is upstream's `n`.
pub fn gogo2_fht_c(fz: &mut [f32]) {
    let n = fz.len();
    let mut tri = 0;

    for fi in (0..n).step_by(4) {
        let f1 = fz[fi] - fz[fi + 1];
        let f0 = fz[fi] + fz[fi + 1];
        let f3 = fz[fi + 2] - fz[fi + 3];
        let f2 = fz[fi + 2] + fz[fi + 3];
        fz[fi + 2] = f0 - f2;
        fz[fi] = f0 + f2;
        fz[fi + 3] = f1 - f3;
        fz[fi + 1] = f1 + f3;
    }
    let mut k4 = 4;
    loop {
        let kx = k4 >> 1;
        let k1 = k4;
        let k2 = k4 << 1;
        let k3 = k2 + k1;
        k4 = k2 << 1;
        let mut fi = 0;
        let mut gi = fi + kx;
        loop {
            let f1 = fz[fi] - fz[fi + k1];
            let f0 = fz[fi] + fz[fi + k1];
            let f3 = fz[fi + k2] - fz[fi + k3];
            let f2 = fz[fi + k2] + fz[fi + k3];
            fz[fi + k2] = f0 - f2;
            fz[fi] = f0 + f2;
            fz[fi + k3] = f1 - f3;
            fz[fi + k1] = f1 + f3;
            let f1 = fz[gi] - fz[gi + k1];
            let f0 = fz[gi] + fz[gi + k1];
            // SQRT2 is a double in C, so these products are rounded twice.
            let f3 = (SQRT2 * fz[gi + k3] as f64) as f32;
            let f2 = (SQRT2 * fz[gi + k2] as f64) as f32;
            fz[gi + k2] = f0 - f2;
            fz[gi] = f0 + f2;
            fz[gi + k3] = f1 - f3;
            fz[gi + k1] = f1 + f3;
            gi += k4;
            fi += k4;
            if fi >= n {
                break;
            }
        }
        let mut c1 = COSTAB[tri];
        let mut s1 = COSTAB[tri + 1];
        for i in 1..kx {
            let c2 = 1.0 - (2.0 * s1) * s1;
            let s2 = (2.0 * s1) * c1;
            let mut fi = i;
            let mut gi = k1 - i;
            loop {
                let b = s2 * fz[fi + k1] - c2 * fz[gi + k1];
                let a = c2 * fz[fi + k1] + s2 * fz[gi + k1];
                let f1 = fz[fi] - a;
                let f0 = fz[fi] + a;
                let g1 = fz[gi] - b;
                let g0 = fz[gi] + b;
                let b = s2 * fz[fi + k3] - c2 * fz[gi + k3];
                let a = c2 * fz[fi + k3] + s2 * fz[gi + k3];
                let f3 = fz[fi + k2] - a;
                let f2 = fz[fi + k2] + a;
                let g3 = fz[gi + k2] - b;
                let g2 = fz[gi + k2] + b;
                let b = s1 * f2 - c1 * g3;
                let a = c1 * f2 + s1 * g3;
                fz[fi + k2] = f0 - a;
                fz[fi] = f0 + a;
                fz[gi + k3] = g1 - b;
                fz[gi + k1] = g1 + b;
                let b = c1 * g2 - s1 * f3;
                let a = s1 * g2 + c1 * f3;
                fz[gi + k2] = g0 - a;
                fz[gi] = g0 + a;
                fz[fi + k3] = f1 - b;
                fz[fi + k1] = f1 + b;
                gi += k4;
                fi += k4;
                if fi >= n {
                    break;
                }
            }
            let c2 = c1;
            c1 = c2 * COSTAB[tri] - s1 * COSTAB[tri + 1];
            s1 = c2 * COSTAB[tri + 1] + s1 * COSTAB[tri];
        }
        tri += 2;
        if k4 >= n {
            break;
        }
    }
}

/// Ported from `gogo2_fft_short_C()` in fft.c.
pub fn gogo2_fft_short_c(ro: &Ro, wsamp: &mut [f32], mfbuf: &[f32]) {
    let window_s = &ro.window_s.0;
    for ch in 0..ro.channels_out as usize {
        let buffer = &mfbuf[ch * 4 * 576 + 576 - FFTOFFSET..];
        for b in 0..3 {
            let base = (ch * 3 + b) * BLKSIZE_S;
            let mut x = base + BLKSIZE_S / 2;

            let k = (576 / 3) * (b + 1);
            for j in (0..BLKSIZE_S / 8).rev() {
                let i = RV_TBL[j << 2] as usize;

                x -= 4;
                wsamp[x] = window_s[i] * buffer[i + k];
                wsamp[x + 1] = window_s[0x7f - i] * buffer[i + k + 0x80];
                wsamp[x + 2] = window_s[i + 0x40] * buffer[i + k + 0x40];
                wsamp[x + 3] = window_s[0x3f - i] * buffer[i + k + 0xc0];

                wsamp[x + BLKSIZE_S / 2] = window_s[i + 0x01] * buffer[i + k + 0x01];
                wsamp[x + BLKSIZE_S / 2 + 1] = window_s[0x7e - i] * buffer[i + k + 0x81];
                wsamp[x + BLKSIZE_S / 2 + 2] = window_s[i + 0x41] * buffer[i + k + 0x41];
                wsamp[x + BLKSIZE_S / 2 + 3] = window_s[0x3e - i] * buffer[i + k + 0xc1];
            }

            (ro.fns.fft.fht)(&mut wsamp[base..base + BLKSIZE_S]);
        }
    }
}

/// Ported from `gogo2_fft_long_C()` in fft.c.
pub fn gogo2_fft_long_c(ro: &Ro, wsamp: &mut [f32], mfbuf: &[f32]) {
    let window = &ro.window.0;
    for ch in 0..ro.channels_out as usize {
        let buffer = &mfbuf[ch * 4 * 576 + 576 - FFTOFFSET..];
        let base = ch * BLKSIZE;
        let mut x = base + BLKSIZE / 2;

        for jj in (0..BLKSIZE / 8).rev() {
            let i = RV_TBL[jj] as usize;

            x -= 4;
            wsamp[x] = window[i] * buffer[i];
            wsamp[x + 1] = window[i + 0x200] * buffer[i + 0x200];
            wsamp[x + 2] = window[i + 0x100] * buffer[i + 0x100];
            wsamp[x + 3] = window[i + 0x300] * buffer[i + 0x300];

            wsamp[x + BLKSIZE / 2] = window[i + 0x001] * buffer[i + 0x001];
            wsamp[x + BLKSIZE / 2 + 1] = window[i + 0x201] * buffer[i + 0x201];
            wsamp[x + BLKSIZE / 2 + 2] = window[i + 0x101] * buffer[i + 0x101];
            wsamp[x + BLKSIZE / 2 + 3] = window[i + 0x301] * buffer[i + 0x301];
        }

        (ro.fns.fft.fht)(&mut wsamp[base..base + BLKSIZE]);
    }
}

/// Value `i` of the window of the long FFT: a blackman window.
fn window_long(i: usize) -> f32 {
    (0.42 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / BLKSIZE as f64).cos()
        + 0.08 * (4.0 * PI * (i as f64 + 0.5) / BLKSIZE as f64).cos()) as f32
}

/// Value `i` of the first half of the window of the short FFTs.
fn window_short(i: usize) -> f32 {
    (0.5 * (1.0 - (2.0 * PI * (i as f64 + 0.5) / BLKSIZE_S as f64).cos())) as f32
}

/// Chooses the FFT functions and computes the analysis windows.
///
/// The vector routines are chosen for MPEG-1 with two channels when the unit
/// has SSE, in every stereo mode. They read the windows front to back, so
/// `RO.window` and `RO.window_s` then hold the same values in the order of
/// that reading instead of the natural one.
///
/// Ported from `setup_fft()` in fft.c.
pub fn setup_fft(ro: &mut Ro, unit: u32) {
    // fht = gogo2_fht_C, fft_short = gogo2_fft_short_C,
    // fft_long = gogo2_fft_long_C, fht_vector4 = NULL
    let mut fns = Fns::scalar();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        // The widest version the unit allows; upstream has the SSE ones
        // only. All versions of the vector routines share one layout.
        let avx512 = unit & avx::AVX512_UNIT == avx::AVX512_UNIT;
        let avx2 = unit & MU_T_AVX2 != 0;
        if ro.mode_gr == 2 && ro.channels_out == 2 && unit & MU_T_SSE != 0 {
            fns.vector4 = Some(if avx512 {
                avx::VECTOR4_AVX512
            } else if avx2 {
                avx::VECTOR4_AVX2
            } else {
                Vector4 {
                    fht_vector4: sse::fht_vector4_sse,
                    fft_short_vector4: sse::fft_short_vector4_sse,
                    fft_long_vector4: sse::fft_long_vector4_sse,
                    fft_prepare: sse::fft_prepare_sse,
                    psy_prepare: sse::psy_prepare_sse,
                }
            });
        }
        // Upstream's choice for a unit with MMX and 3DNow! but without SSE,
        // gogo2_fht_3DN, is left out: 3DNow! is never reported.
        if avx512 {
            fns.fht = avx::gogo2_fht_avx512;
        } else if avx2 {
            fns.fht = avx::gogo2_fht_avx2;
        } else if unit & MU_T_SSE != 0 {
            fns.fht = sse::gogo2_fht_sse;
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = unit;

    ro.fns.fft = fns;

    if ro.fns.fft.vector4.is_some() {
        let mut tmp = [0.0f32; BLKSIZE];
        for (i, w) in tmp.iter_mut().enumerate() {
            *w = window_long(i);
        }
        for i in 0..BLKSIZE / 8 {
            let j = RV_TBL[BLKSIZE / 8 - 1 - i] as usize;
            ro.window[i * 8] = tmp[j];
            ro.window[i * 8 + 1] = tmp[j + 0x001];
            ro.window[i * 8 + 2] = tmp[j + 0x200];
            ro.window[i * 8 + 3] = tmp[j + 0x201];
            ro.window[i * 8 + 4] = tmp[j + 0x100];
            ro.window[i * 8 + 5] = tmp[j + 0x101];
            ro.window[i * 8 + 6] = tmp[j + 0x300];
            ro.window[i * 8 + 7] = tmp[j + 0x301];
        }
        for (i, w) in tmp[..BLKSIZE_S / 2].iter_mut().enumerate() {
            *w = window_short(i);
        }
        for j in 0..BLKSIZE_S / 8 {
            let i = RV_TBL[(BLKSIZE_S / 8 - 1 - j) << 2] as usize;
            ro.window_s[j * 4] = tmp[i];
            ro.window_s[j * 4 + 1] = tmp[0x7f - i];
            ro.window_s[j * 4 + 2] = tmp[i + 0x40];
            ro.window_s[j * 4 + 3] = tmp[0x3f - i];
        }
    } else {
        for i in 0..BLKSIZE {
            ro.window[i] = window_long(i);
        }
        for i in 0..BLKSIZE_S / 2 {
            ro.window_s[i] = window_short(i);
        }
    }
}

/*
 * The routines of the module below are ported from engine/i386/fftsse.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2001,2002,2003 shigeo
 *       Copyright (c) 2001,2002,2003 gogo-developer
 *
 *   with these signatures on the routines ported here:
 *
 *   fft_long_vector4_SSE:
 *       2001/10/25      shigeo
 *   fft_short_vector4_SSE:
 *       2001/10/28      shigeo
 *   fft_prepare_SSE:
 *       2001/12/01      shigeo
 *
 * and from engine/i386/gogo2_fht.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 1999-2003 gogo-developer
 *
 * and the macro PACK from engine/i386/nasm.cfg:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2001,2002,2003 gogo-developer
 */

/// The SSE routines. Each one repeats the operations of its assembly
/// source in the same order, so that every result has the same bits.
///
/// Where the assembly moves half a register to or from memory (`movlps`,
/// `movhps`), whole registers are put together with shuffles instead; these
/// only move values. Loads and stores are unaligned and bounds-checked.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod sse {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{COSTAB, RV_TBL};
    use crate::state::{BLKSIZE, BLKSIZE_S, FFTOFFSET, Ro};

    /// `PACK(x,y,z,w)` of nasm.cfg, the selector of `shufps`: the result
    /// takes lane 0 from lane `w` and lane 1 from lane `z` of the first
    /// operand, lane 2 from lane `y` and lane 3 from lane `x` of the second.
    const fn pack(x: i32, y: i32, z: i32, w: i32) -> i32 {
        x * 64 + y * 16 + z * 4 + w
    }

    /// `Q_SQRT2` of fftsse.nas: 1.41421356237 as a float.
    const Q_SQRT2: f32 = f32::from_bits(0x3fb5_04f3);
    /// 0.707106781 as a float: `Q_rsq2` of fftsse.nas and the `R2` of the
    /// `F4_*` constants of gogo2_fht.nas.
    const R2: f32 = f32::from_bits(0x3f35_04f3);
    /// `C1`, `C3`, `S1` and `S3` of the `F4_*` constants of gogo2_fht.nas.
    /// `S1` is not the same number as `C3`.
    const C1: f32 = f32::from_bits(0x3f6c_835e);
    const C3: f32 = f32::from_bits(0x3ec3_ef15);
    const S1: f32 = f32::from_bits(0x3ec3_ef16);
    const S3: f32 = f32::from_bits(0x3f6c_835e);

    const fn from_bits(bits: [u32; 256]) -> [f32; 256] {
        let mut out = [0.0f32; 256];
        let mut i = 0;
        while i < 256 {
            out[i] = f32::from_bits(bits[i]);
            i += 1;
        }
        out
    }

    // `tbl_cos_fht` and `tbl_sin_fht` of gogo2_fht.nas, as bit patterns:
    // not every entry is the correctly rounded cosine or sine.
    // BEGIN tables of gogo2_fht.nas
    #[rustfmt::skip]
    static TBL_COS_FHT: [f32; 256] = from_bits([
        0x00000000, 0x3f3504f3, 0x3f6c835e, 0xbec3ef15, 0x3f7b14be, 0xbe47c5bc,
        0x3f0e39d9, 0xbf54db31, 0x3f7ec46d, 0xbdc8bd35, 0x3f226799, 0xbf45e403,
        0x3f61c597, 0xbef15ae7, 0x3e94a030, 0xbf74fa0b, 0x3f7fb10f, 0xbd48fb29,
        0x3f2beb49, 0xbf3daef9, 0x3f676bd8, 0xbedae881, 0x3eac7cd3, 0xbf710908,
        0x3f7853f8, 0xbe78cfc8, 0x3f039c3c, 0xbf5b941a, 0x3f4d9f02, 0xbf187fc0,
        0x3e164085, 0xbf7d3aac, 0x3f7fec43, 0xbcc90a7e, 0x3f3085ba, 0xbf396842,
        0x3f6a09a6, 0xbecf7bc9, 0x3eb84427, 0xbf6ed89e, 0x3f79c79d, 0xbe605c12,
        0x3f08f59b, 0xbf584853, 0x3f514d3d, 0xbf13682a, 0x3e2f10a0, 0xbf7c3b28,
        0x3f7e1324, 0xbdfab26c, 0x3f1d7fd1, 0xbf49d112, 0x3f5ebe05, 0xbefc5d27,
        0x3e888e93, 0xbf76ba07, 0x3f731447, 0xbea09ae2, 0x3ee63374, 0xbf64aa59,
        0x3f41d870, 0xbf273655, 0x3d96a8fb, 0xbf7f4e6d, 0x3f7ffb11, 0xbc490e86,
        0x3f32c8c9, 0xbf373a22, 0x3f6b4b0c, 0xbec9b950, 0x3ebe1d48, 0xbf6db293,
        0x3f7a7302, 0xbe5414fe, 0x3f0b9a6b, 0xbf5695e5, 0x3f531848, 0xbf10d3cd,
        0x3e3b6ecf, 0xbf7baccd, 0x3f7e70b0, 0xbde1bc22, 0x3f1ff6ca, 0xbf47de65,
        0x3f604621, 0xbef6e0c9, 0x3e8e9a1f, 0xbf75dec6, 0x3f740bdd, 0xbe9aa086,
        0x3eebcbbb, 0xbf633c5a, 0x3f43e200, 0xbf24d225, 0x3dafb67b, 0xbf7f0e58,
        0x3f7f84ab, 0xbd7b2b77, 0x3f299414, 0xbf3fc767, 0x3f660f88, 0xbee0924d,
        0x3ea68f10, 0xbf721352, 0x3f778bc5, 0xbe827dc0, 0x3f00e7e5, 0xbf5d2d53,
        0x3f4bbbf8, 0xbf1b02c5, 0x3e09cf85, 0xbf7dabcc, 0x3f7cbfc9, 0xbe22abb1,
        0x3f15f6d9, 0xbf4f7a1f, 0x3f59f26a, 0xbf064b82, 0x3e6c9a81, 0xbf791298,
        0x3f6ff573, 0xbeb263ef, 0x3ed53641, 0xbf68bf3b, 0x3f3b8f3b, 0xbf2e3bde,
        0x3d16c31c, 0xbf7fd397, 0x3f7ffec4, 0xbbc90f4f, 0x3f33e7bc, 0xbf36206c,
        0x3f6be858, 0xbec6d52a, 0x3ec1071d, 0xbf6d1c1d, 0x3f7ac516, 0xbe4dee5b,
        0x3f0cead0, 0xbf55b992, 0x3f53fac2, 0xbf0f8784, 0x3e419b39, 0xbf7b61fc,
        0x3f7e9bc9, 0xbdd53dbb, 0x3f212ff8, 0xbf46e229, 0x3f6106f2, 0xbef41f05,
        0x3e919ddb, 0xbf756d97, 0x3f748422, 0xbe97a116, 0x3eee9479, 0xbf628210,
        0x3f44e3f5, 0xbf239da8, 0x3dbc3ac1, 0xbf7eea9d, 0x3f7f9c18, 0xbd621467,
        0x3f2ac082, 0xbf3ebc1b, 0x3f66becc, 0xbeddbe77, 0x3ea986c3, 0xbf718f57,
        0x3f77f110, 0xbe7ee6de, 0x3f0242b0, 0xbf5c61c6, 0x3f4cae79, 0xbf19c200,
        0x3e1008b7, 0xbf7d7474, 0x3f7cfe73, 0xbe1c76d8, 0x3f173c07, 0xbf4e8d90,
        0x3f5ac450, 0xbf04f483, 0x3e72b64c, 0xbf78b47b, 0x3f708066, 0xbeaf713a,
        0x3ed8106b, 0xbf6816a8, 0x3f3ca003, 0xbf2d1469, 0x3d2fdffc, 0xbf7fc38f,
        0x3f7fe129, 0xbcfb4991, 0x3f2f61a4, 0xbf3a7ca4, 0x3f696591, 0xbed25a08,
        0x3eb554e9, 0xbf6f6830, 0x3f796e4e, 0xbe667c66, 0x3f07a136, 0xbf591e6a,
        0x3f5064af, 0xbf14b039, 0x3e28def9, 0xbf7c7eb0, 0x3f7de0b1, 0xbe039500,
        0x3f1c420c, 0xbf4ac77f, 0x3f5df6be, 0xbeff17b3, 0x3e8586ce, 0xbf772417,
        0x3f7294f8, 0xbea395c3, 0x3ee363f9, 0xbf655e0b, 0x3f40d0da, 0xbf286605,
        0x3d8a1ffe, 0xbf7f6ac7, 0x3f7f2f9d, 0xbda33084, 0x3f26050a, 0xbf42de28,
        0x3f63f473, 0xbee900b7, 0x3e9d9e78, 0xbf73913f, 0x3f764d97, 0xbe8b9504,
        0x3ef9a02c, 0xbf5f8327, 0x3f48d8b4, 0xbf1ebc11, 0x3dee386d, 0xbf7e4323,
        0x3f7bf531, 0xbe354097, 0x3f121eaf, 0xbf5233c6, 0x3f577026, 0xbf0a48ae,
        0x3e5a3995, 0xbf7a1e84, 0x3f6e46be, 0xbebb319f, 0x3ecc9b89, 0xbf6aab7b,
        0x3f385215, 0xbf31a81d, 0x3c96c9ba, 0xbf7ff4e6,
    ]);
    #[rustfmt::skip]
    static TBL_SIN_FHT: [f32; 256] = from_bits([
        0x00000000, 0x3f3504f3, 0x3ec3ef16, 0x3f6c835e, 0x3e47c5c2, 0x3f7b14bf,
        0x3f54db32, 0x3f0e39da, 0x3dc8bd36, 0x3f7ec46d, 0x3f45e403, 0x3f22679a,
        0x3ef15aea, 0x3f61c598, 0x3f74fa0b, 0x3e94a031, 0x3d48fb30, 0x3f7fb10f,
        0x3f3daefa, 0x3f2beb4a, 0x3edae880, 0x3f676bd8, 0x3f710908, 0x3eac7cd4,
        0x3e78cfcd, 0x3f7853f8, 0x3f5b941b, 0x3f039c3d, 0x3f187fc0, 0x3f4d9f02,
        0x3f7d3aac, 0x3e164083, 0x3cc90ab0, 0x3f7fec43, 0x3f396842, 0x3f3085bb,
        0x3ecf7bcb, 0x3f6a09a7, 0x3f6ed89e, 0x3eb8442a, 0x3e605c13, 0x3f79c79d,
        0x3f584853, 0x3f08f59b, 0x3f13682b, 0x3f514d3d, 0x3f7c3b28, 0x3e2f10a3,
        0x3dfab273, 0x3f7e1324, 0x3f49d112, 0x3f1d7fd2, 0x3efc5d28, 0x3f5ebe05,
        0x3f76ba07, 0x3e888e94, 0x3ea09ae5, 0x3f731448, 0x3f64aa59, 0x3ee63375,
        0x3f273656, 0x3f41d871, 0x3f7f4e6d, 0x3d96a905, 0x3c490e90, 0x3f7ffb11,
        0x3f373a23, 0x3f32c8ca, 0x3ec9b954, 0x3f6b4b0c, 0x3f6db293, 0x3ebe1d4a,
        0x3e541502, 0x3f7a7302, 0x3f5695e5, 0x3f0b9a6b, 0x3f10d3cd, 0x3f531849,
        0x3f7baccd, 0x3e3b6ecf, 0x3de1bc2e, 0x3f7e70b0, 0x3f47de66, 0x3f1ff6cb,
        0x3ef6e0ca, 0x3f604622, 0x3f75dec7, 0x3e8e9a22, 0x3e9aa086, 0x3f740bdd,
        0x3f633c5a, 0x3eebcbbb, 0x3f24d225, 0x3f43e201, 0x3f7f0e58, 0x3dafb681,
        0x3d7b2b75, 0x3f7f84ab, 0x3f3fc767, 0x3f299415, 0x3ee0924f, 0x3f660f88,
        0x3f721353, 0x3ea68f13, 0x3e827dc1, 0x3f778bc5, 0x3f5d2d53, 0x3f00e7e4,
        0x3f1b02c5, 0x3f4bbbf8, 0x3f7dabcc, 0x3e09cf87, 0x3e22abb6, 0x3f7cbfc9,
        0x3f4f7a1f, 0x3f15f6da, 0x3f064b83, 0x3f59f26a, 0x3f791298, 0x3e6c9a80,
        0x3eb263ef, 0x3f6ff573, 0x3f68bf3c, 0x3ed53642, 0x3f2e3bde, 0x3f3b8f3b,
        0x3f7fd398, 0x3d16c32c, 0x3bc90f88, 0x3f7ffec4, 0x3f36206c, 0x3f33e7bc,
        0x3ec6d529, 0x3f6be858, 0x3f6d1c1d, 0x3ec1071e, 0x3e4dee60, 0x3f7ac516,
        0x3f55b993, 0x3f0cead1, 0x3f0f8785, 0x3f53fac3, 0x3f7b61fc, 0x3e419b37,
        0x3dd53dba, 0x3f7e9bc9, 0x3f46e22a, 0x3f212ff9, 0x3ef41f08, 0x3f6106f3,
        0x3f756d98, 0x3e919dde, 0x3e97a117, 0x3f748422, 0x3f628210, 0x3eee9479,
        0x3f239da9, 0x3f44e3f5, 0x3f7eea9d, 0x3dbc3ac3, 0x3d621469, 0x3f7f9c18,
        0x3f3ebc1b, 0x3f2ac082, 0x3eddbe7a, 0x3f66becd, 0x3f718f57, 0x3ea986c4,
        0x3e7ee6e1, 0x3f77f111, 0x3f5c61c7, 0x3f0242b2, 0x3f19c201, 0x3f4cae7a,
        0x3f7d7474, 0x3e1008b7, 0x3e1c76de, 0x3f7cfe73, 0x3f4e8d90, 0x3f173c07,
        0x3f04f484, 0x3f5ac450, 0x3f78b47b, 0x3e72b651, 0x3eaf713a, 0x3f708066,
        0x3f6816a8, 0x3ed8106c, 0x3f2d146a, 0x3f3ca003, 0x3f7fc38f, 0x3d2fe007,
        0x3cfb49ba, 0x3f7fe129, 0x3f3a7ca5, 0x3f2f61a5, 0x3ed25a0a, 0x3f696591,
        0x3f6f6830, 0x3eb554ec, 0x3e667c66, 0x3f796e4e, 0x3f591e6a, 0x3f07a136,
        0x3f14b03a, 0x3f5064af, 0x3f7c7eb0, 0x3e28defd, 0x3e039503, 0x3f7de0b1,
        0x3f4ac77f, 0x3f1c420c, 0x3eff17b2, 0x3f5df6be, 0x3f772417, 0x3e8586cf,
        0x3ea395c5, 0x3f7294f9, 0x3f655e0c, 0x3ee363fb, 0x3f286605, 0x3f40d0da,
        0x3f7f6ac7, 0x3d8a200a, 0x3da3308c, 0x3f7f2f9e, 0x3f42de29, 0x3f26050b,
        0x3ee900b7, 0x3f63f473, 0x3f73913f, 0x3e9d9e79, 0x3e8b9507, 0x3f764d97,
        0x3f5f8327, 0x3ef9a02d, 0x3f1ebc12, 0x3f48d8b4, 0x3f7e4324, 0x3dee3877,
        0x3e354098, 0x3f7bf531, 0x3f5233c7, 0x3f121eb0, 0x3f0a48ae, 0x3f577025,
        0x3f7a1e84, 0x3e5a3998, 0x3ebb31a1, 0x3f6e46bf, 0x3f6aab7b, 0x3ecc9b8b,
        0x3f31a81d, 0x3f385216, 0x3f7ff4e6, 0x3c96c9b6,
    ]);
    // END tables of gogo2_fht.nas

    #[inline]
    #[target_feature(enable = "sse")]
    fn load(s: &[f32], i: usize) -> __m128 {
        let p: &[f32; 4] = s[i..i + 4].try_into().unwrap();
        // SAFETY: `p` is four floats, and the load needs no alignment.
        unsafe { _mm_loadu_ps(p.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "sse")]
    fn store(s: &mut [f32], i: usize, v: __m128) {
        let p: &mut [f32; 4] = (&mut s[i..i + 4]).try_into().unwrap();
        // SAFETY: `p` is four floats, and the store needs no alignment.
        unsafe { _mm_storeu_ps(p.as_mut_ptr(), v) }
    }

    /// `fht_vector4` for a unit with SSE.
    pub fn fht_vector4_sse(fz: &mut [f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported SSE.
        unsafe { fht_vector4(fz) }
    }

    /// `fft_long_vector4` for a unit with SSE.
    pub fn fft_long_vector4_sse(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported SSE.
        unsafe { fft_long_vector4(ro, wsamp, work) }
    }

    /// `fft_short_vector4` for a unit with SSE.
    pub fn fft_short_vector4_sse(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported SSE.
        unsafe { fft_short_vector4(ro, wsamp, work) }
    }

    /// `fft_prepare` for a unit with SSE.
    pub fn fft_prepare_sse(dest: &mut [f32], src: &[f32], count: usize) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported SSE.
        unsafe { fft_prepare(dest, src, count) }
    }

    /// `psy_prepare` for a unit with SSE.
    pub fn psy_prepare_sse(dest: &mut [f32], src: &[f32], count: usize) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported SSE.
        unsafe { psy_prepare(dest, src, count) }
    }

    /// `fht` for a unit with SSE.
    pub fn gogo2_fht_sse(fz: &mut [f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported SSE.
        unsafe { gogo2_fht(fz) }
    }

    /// Hartley transform of four interleaved channels: `gogo2_fht_C` in each
    /// lane, except that the two `SQRT2` products of each butterfly are
    /// single-precision products here and double-precision ones, rounded
    /// afterwards, in C.
    ///
    /// The length of one channel, upstream's `n`, has to be a power of 4.
    ///
    /// Ported from `fht_vector4_SSE` in fftsse.nas.
    #[target_feature(enable = "sse")]
    fn fht_vector4(fz: &mut [f32]) {
        // Lengths and offsets count floats, as in the C form of this routine
        // (fht_vector4_C); the assembly counts bytes.
        let n = fz.len();
        assert!(n >= 64 && n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2));

        for fi in (0..n).step_by(16) {
            let x0 = load(fz, fi);
            let x1 = load(fz, fi + 4);
            let x2 = load(fz, fi + 8);
            let x3 = load(fz, fi + 12);
            let f1 = _mm_sub_ps(x0, x1);
            let f0 = _mm_add_ps(x0, x1);
            let f3 = _mm_sub_ps(x2, x3);
            let f2 = _mm_add_ps(x2, x3);
            store(fz, fi, _mm_add_ps(f0, f2));
            store(fz, fi + 4, _mm_add_ps(f1, f3));
            store(fz, fi + 8, _mm_sub_ps(f0, f2));
            store(fz, fi + 12, _mm_sub_ps(f1, f3));
        }

        let sqrt2 = _mm_set1_ps(Q_SQRT2);
        let one = _mm_set1_ps(1.0);
        let mut tri = 0;
        let mut k4 = 4 * 4;
        loop {
            let kx = k4 >> 1;
            let k1 = k4;
            let k2 = k4 << 1;
            let k3 = k2 + k1;
            k4 = k2 << 1;
            let mut fi = 0;
            let mut gi = kx;
            loop {
                let x0 = load(fz, fi);
                let x1 = load(fz, fi + k1);
                let x2 = load(fz, fi + k2);
                let x3 = load(fz, fi + k3);
                let f1 = _mm_sub_ps(x0, x1);
                let f0 = _mm_add_ps(x1, x0);
                let f3 = _mm_sub_ps(x2, x3);
                let f2 = _mm_add_ps(x3, x2);
                store(fz, fi + k2, _mm_sub_ps(f0, f2));
                store(fz, fi, _mm_add_ps(f2, f0));
                store(fz, fi + k3, _mm_sub_ps(f1, f3));
                store(fz, fi + k1, _mm_add_ps(f3, f1));

                let y0 = load(fz, gi);
                let y1 = load(fz, gi + k1);
                let f1 = _mm_sub_ps(y0, y1);
                let f0 = _mm_add_ps(y0, y1);
                let f3 = _mm_mul_ps(load(fz, gi + k3), sqrt2);
                let f2 = _mm_mul_ps(load(fz, gi + k2), sqrt2);
                store(fz, gi + k2, _mm_sub_ps(f0, f2));
                store(fz, gi, _mm_add_ps(f2, f0));
                store(fz, gi + k3, _mm_sub_ps(f1, f3));
                store(fz, gi + k1, _mm_add_ps(f3, f1));
                gi += k4;
                fi += k4;
                if fi >= n {
                    break;
                }
            }

            let tri0 = _mm_set1_ps(COSTAB[tri]);
            let tri1 = _mm_set1_ps(COSTAB[tri + 1]);
            let mut c1 = tri0;
            let mut s1 = tri1;
            let mut i = 4;
            loop {
                let s1x2 = _mm_add_ps(s1, s1);
                let s2 = _mm_mul_ps(c1, s1x2);
                let c2 = _mm_sub_ps(one, _mm_mul_ps(s1x2, s1));
                let mut fi = i;
                let mut gi = k1 - i;
                loop {
                    let fk1 = load(fz, fi + k1);
                    let gk1 = load(fz, gi + k1);
                    let b = _mm_sub_ps(_mm_mul_ps(fk1, s2), _mm_mul_ps(c2, gk1));
                    let a = _mm_add_ps(_mm_mul_ps(fk1, c2), _mm_mul_ps(s2, gk1));
                    let f0x = load(fz, fi);
                    let g0x = load(fz, gi);
                    let f1 = _mm_sub_ps(f0x, a);
                    let g1 = _mm_sub_ps(g0x, b);
                    let f0 = _mm_add_ps(a, f0x);
                    let g0 = _mm_add_ps(b, g0x);

                    let fk3 = load(fz, fi + k3);
                    let gk3 = load(fz, gi + k3);
                    let b = _mm_sub_ps(_mm_mul_ps(fk3, s2), _mm_mul_ps(c2, gk3));
                    let a = _mm_add_ps(_mm_mul_ps(fk3, c2), _mm_mul_ps(s2, gk3));
                    let fk2 = load(fz, fi + k2);
                    let gk2 = load(fz, gi + k2);
                    let f3 = _mm_sub_ps(fk2, a);
                    let g3 = _mm_sub_ps(gk2, b);
                    let f2 = _mm_add_ps(a, fk2);
                    let g2 = _mm_add_ps(b, gk2);

                    let b = _mm_sub_ps(_mm_mul_ps(s1, f2), _mm_mul_ps(c1, g3));
                    store(fz, gi + k3, _mm_sub_ps(g1, b));
                    store(fz, gi + k1, _mm_add_ps(b, g1));
                    let a = _mm_add_ps(_mm_mul_ps(f2, c1), _mm_mul_ps(g3, s1));
                    store(fz, fi + k2, _mm_sub_ps(f0, a));
                    store(fz, fi, _mm_add_ps(f0, a));

                    let b = _mm_sub_ps(_mm_mul_ps(g2, c1), _mm_mul_ps(f3, s1));
                    let a = _mm_add_ps(_mm_mul_ps(f3, c1), _mm_mul_ps(g2, s1));
                    store(fz, gi + k2, _mm_sub_ps(g0, a));
                    store(fz, gi, _mm_add_ps(a, g0));
                    store(fz, fi + k3, _mm_sub_ps(f1, b));
                    store(fz, fi + k1, _mm_add_ps(b, f1));
                    gi += k4;
                    fi += k4;
                    if fi >= n {
                        break;
                    }
                }
                let c2 = c1;
                c1 = _mm_sub_ps(_mm_mul_ps(c2, tri0), _mm_mul_ps(s1, tri1));
                s1 = _mm_add_ps(_mm_mul_ps(c2, tri1), _mm_mul_ps(s1, tri0));
                i += 4;
                if i >= kx {
                    break;
                }
            }
            tri += 2;
            if k4 >= n {
                break;
            }
        }
    }

    /// Windows the 1024 samples of each channel, in the bit-reversed order
    /// the transform wants, and transforms them: what `gogo2_fft_long_C`
    /// does for one channel, for four.
    ///
    /// The assembly makes the bit-reversed index with a counter in an MMX
    /// register; the counter runs through `rv_tbl[127]` down to `rv_tbl[0]`,
    /// which is read here instead. It also loads the window values of the
    /// next iteration early, in the last iteration from behind `RO.window`,
    /// without using them; that read has no counterpart here.
    ///
    /// Ported from `fft_long_vector4_SSE` in fftsse.nas.
    #[target_feature(enable = "sse")]
    fn fft_long_vector4(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        const HALF: usize = (BLKSIZE / 2) * 4;
        let buffer = &work[(576 - FFTOFFSET) * 4..];
        let mut x = HALF;
        for (win, j) in ro.window.chunks_exact(8).zip((0..BLKSIZE / 8).rev()) {
            let i = RV_TBL[j] as usize * 4;
            let w0 = _mm_mul_ps(_mm_set1_ps(win[0]), load(buffer, i));
            let w1 = _mm_mul_ps(_mm_set1_ps(win[1]), load(buffer, i + 4));
            let w2 = _mm_mul_ps(_mm_set1_ps(win[2]), load(buffer, i + 0x200 * 4));
            let w3 = _mm_mul_ps(_mm_set1_ps(win[3]), load(buffer, i + 0x201 * 4));
            store(wsamp, x - 16, w0);
            store(wsamp, x - 12, w2);
            store(wsamp, x + HALF - 16, w1);
            store(wsamp, x + HALF - 12, w3);
            let w4 = _mm_mul_ps(_mm_set1_ps(win[4]), load(buffer, i + 0x100 * 4));
            let w5 = _mm_mul_ps(_mm_set1_ps(win[5]), load(buffer, i + 0x101 * 4));
            let w6 = _mm_mul_ps(_mm_set1_ps(win[6]), load(buffer, i + 0x300 * 4));
            let w7 = _mm_mul_ps(_mm_set1_ps(win[7]), load(buffer, i + 0x301 * 4));
            store(wsamp, x - 8, w4);
            store(wsamp, x + HALF - 8, w5);
            store(wsamp, x - 4, w6);
            store(wsamp, x + HALF - 4, w7);
            x -= 16;
        }
        fht_vector4(&mut wsamp[..BLKSIZE * 4]);
    }

    /// The three short FFTs of four channels: what `gogo2_fft_short_C` does
    /// for one channel. The bit-reversed index is read from `rv_tbl`, as in
    /// [`fft_long_vector4`].
    ///
    /// Ported from `fft_short_vector4_SSE` in fftsse.nas.
    #[target_feature(enable = "sse")]
    fn fft_short_vector4(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        const HALF: usize = (BLKSIZE_S / 2) * 4;
        let window_s = &ro.window_s.0;
        for b in 0..3 {
            let buffer = &work[(576 - FFTOFFSET + (576 / 3) * (b + 1)) * 4..];
            let block = b * BLKSIZE_S * 4;
            let mut x = block + HALF;
            for (t, j) in (0..BLKSIZE_S / 8).rev().enumerate() {
                let i = RV_TBL[j << 2] as usize * 4;
                let win1 = &window_s[t * 4..t * 4 + 4];
                let win2 = &window_s[124 - t * 4..128 - t * 4];
                let w0 = _mm_mul_ps(_mm_set1_ps(win1[0]), load(buffer, i));
                let w4 = _mm_mul_ps(_mm_set1_ps(win2[3]), load(buffer, i + 4));
                let w1 = _mm_mul_ps(_mm_set1_ps(win1[1]), load(buffer, i + 0x80 * 4));
                let w5 = _mm_mul_ps(_mm_set1_ps(win2[2]), load(buffer, i + 0x81 * 4));
                let w2 = _mm_mul_ps(_mm_set1_ps(win1[2]), load(buffer, i + 0x40 * 4));
                let w6 = _mm_mul_ps(_mm_set1_ps(win2[1]), load(buffer, i + 0x41 * 4));
                let w3 = _mm_mul_ps(_mm_set1_ps(win1[3]), load(buffer, i + 0xc0 * 4));
                let w7 = _mm_mul_ps(_mm_set1_ps(win2[0]), load(buffer, i + 0xc1 * 4));
                store(wsamp, x - 16, w0);
                store(wsamp, x - 12, w1);
                store(wsamp, x - 8, w2);
                store(wsamp, x - 4, w3);
                store(wsamp, x + HALF - 16, w4);
                store(wsamp, x + HALF - 12, w5);
                store(wsamp, x + HALF - 8, w6);
                store(wsamp, x + HALF - 4, w7);
                x -= 16;
            }
            fht_vector4(&mut wsamp[block..block + BLKSIZE_S * 4]);
        }
    }

    /// Interleaves `count` samples of the four inputs of the FFT stage:
    /// `dest[i*4 + 0..4]` = `src[i]`, `src[i + 4*576]`, `src[i + 576]`,
    /// `src[i + 5*576]`, where `src` is `tl->mfbuf`, a `float [2][4][576]`:
    /// granule 0 left, granule 0 right, granule 1 left, granule 1 right.
    ///
    /// With upstream's `count` (1904) the last input runs 176 floats past
    /// the end of `tl->mfbuf`. The assembly copies whatever follows it in
    /// memory; the FFTs read only samples 304 to 1327 of each input, so
    /// these values are never used. Here zeros are stored in their place.
    ///
    /// Ported from `fft_prepare_SSE` in fftsse.nas.
    #[target_feature(enable = "sse")]
    fn fft_prepare(dest: &mut [f32], src: &[f32], count: usize) {
        const B: usize = 4 * 576;
        const C: usize = 576;
        const D: usize = 5 * 576;
        debug_assert!(count.is_multiple_of(4));
        let inside = count.min(src.len().saturating_sub(D)) & !3;
        for i in (0..inside).step_by(4) {
            let a = load(src, i);
            let b = load(src, i + B);
            let c = load(src, i + C);
            let d = load(src, i + D);
            let ab_lo = _mm_unpacklo_ps(a, b);
            let ab_hi = _mm_unpackhi_ps(a, b);
            let cd_lo = _mm_unpacklo_ps(c, d);
            let cd_hi = _mm_unpackhi_ps(c, d);
            store(dest, i * 4, _mm_movelh_ps(ab_lo, cd_lo));
            store(dest, i * 4 + 4, _mm_movehl_ps(cd_lo, ab_lo));
            store(dest, i * 4 + 8, _mm_movelh_ps(ab_hi, cd_hi));
            store(dest, i * 4 + 12, _mm_movehl_ps(cd_hi, ab_hi));
        }
        for i in inside..count {
            dest[i * 4] = src[i];
            dest[i * 4 + 1] = src[i + B];
            dest[i * 4 + 2] = src[i + C];
            dest[i * 4 + 3] = src.get(i + D).copied().unwrap_or(0.0);
        }
    }

    /// From the interleaved FFT results of the vector routines makes the
    /// input of the joint-stereo model: for each of `count` values, with L
    /// and R the first two of four at `src`, `dest` receives L, R,
    /// `(L + R) * rsq2` and `(R + (-L)) * (-rsq2)`.
    ///
    /// The last one is C's `(L - R) * rsq2` computed another way. It has
    /// the same value, but is -0.0 where C gives +0.0 when L equals R.
    ///
    /// Ported from `psy_prepare_SSE` in fftsse.nas.
    #[target_feature(enable = "sse")]
    fn psy_prepare(dest: &mut [f32], src: &[f32], count: usize) {
        // Q_M_P_M_P and Q_rsq2 of fftsse.nas
        let m_p_m_p = _mm_setr_ps(0.0, -0.0, 0.0, -0.0);
        let rsq2 = _mm_setr_ps(R2, -R2, R2, -R2);
        // The assembly takes four values in each iteration, two to a
        // register.
        for j in (0..(count >> 2) * 4).step_by(2) {
            let s = &src[j * 4..j * 4 + 6];
            // [R':L':R:L]
            let lr = _mm_setr_ps(s[0], s[1], s[4], s[5]);
            // [L':R':L:R]
            let rl = _mm_shuffle_ps::<{ pack(2, 3, 0, 1) }>(lr, lr);
            // [-L':R':-L:R]
            let rl = _mm_xor_ps(rl, m_p_m_p);
            // [R'-L':R'+L':R-L:R+L], then [L'-R':R'+L':L-R:R+L] * rsq2
            let ms = _mm_mul_ps(_mm_add_ps(lr, rl), rsq2);
            store(dest, j * 4, _mm_movelh_ps(lr, ms));
            store(dest, j * 4 + 4, _mm_movehl_ps(ms, lr));
        }
    }

    /// Splits a block of 8 floats into its even and odd members and returns
    /// their differences `a[2j] - a[2j+1]` and their sums.
    #[inline]
    #[target_feature(enable = "sse")]
    fn diff_sum_alternate(fz: &[f32], at: usize) -> (__m128, __m128) {
        let lo = load(fz, at);
        let hi = load(fz, at + 4);
        // ar6 ar4 ar2 ar0
        let even = _mm_shuffle_ps::<{ pack(2, 0, 2, 0) }>(lo, hi);
        // ar7 ar5 ar3 ar1
        let odd = _mm_shuffle_ps::<{ pack(3, 1, 3, 1) }>(lo, hi);
        (_mm_sub_ps(even, odd), _mm_add_ps(odd, even))
    }

    /// Splits a block of 8 floats into its pairs 0 and 2 and its pairs 1
    /// and 3: `[a0, a1, a4, a5]` and `[a2, a3, a6, a7]`.
    #[inline]
    #[target_feature(enable = "sse")]
    fn load_pairs(fz: &[f32], at: usize) -> (__m128, __m128) {
        let lo = load(fz, at);
        let hi = load(fz, at + 4);
        (_mm_movelh_ps(lo, hi), _mm_movehl_ps(hi, lo))
    }

    /// The reverse of [`load_pairs`].
    #[inline]
    #[target_feature(enable = "sse")]
    fn store_pairs(fz: &mut [f32], at: usize, p02: __m128, p13: __m128) {
        store(fz, at, _mm_movelh_ps(p02, p13));
        store(fz, at + 4, _mm_movehl_ps(p13, p02));
    }

    /// Hartley transform of `fz`, whose length is upstream's `n`.
    ///
    /// This is not the algorithm of `gogo2_fht_C`: the input and the result
    /// are in the same order, but the butterflies are grouped differently
    /// and the twiddle factors come from tables, so the results differ from
    /// those of the C version in their last bits.
    ///
    /// Ported from `gogo2_fht_SSE` in gogo2_fht.nas.
    #[target_feature(enable = "sse")]
    fn gogo2_fht(fz: &mut [f32]) {
        let n = fz.len();
        assert!(n >= 32 && n.is_power_of_two());

        // fht_SSE_part_1: neighbours.
        {
            // 0-7
            let (d, s) = diff_sum_alternate(fz, 0);
            store(fz, 0, _mm_unpacklo_ps(s, d));
            // xr5 xr7 xr7 xr5
            let m = _mm_shuffle_ps::<{ pack(2, 3, 3, 2) }>(d, d);
            // F4_PR2_PR2_MR2_PR2
            let m = _mm_mul_ps(m, _mm_setr_ps(R2, -R2, R2, R2));
            // The assembly adds the low half of this to its high half
            // through a register whose own low half is undefined; only the
            // high half of the sum is used.
            let t = _mm_add_ps(m, _mm_movelh_ps(m, m));
            store(fz, 4, _mm_unpackhi_ps(s, t));

            // 8-15
            let (d, s) = diff_sum_alternate(fz, 8);
            // xr1 xr3 xr5 xr7
            let rev = _mm_shuffle_ps::<{ pack(0, 1, 2, 3) }>(d, d);
            // F4_MC1_PC3_MC3_PC1 and F4_PS1_PS3_PS3_PS1
            let m = _mm_mul_ps(d, _mm_setr_ps(C1, -C3, C3, -C1));
            let t = _mm_add_ps(_mm_mul_ps(rev, _mm_setr_ps(S1, S3, S3, S1)), m);
            store(fz, 8, _mm_unpacklo_ps(s, t));
            store(fz, 12, _mm_unpackhi_ps(s, t));

            // 16-: the blocks of [span/2, span), the first with the last,
            // the second with the last but one, and so on. The position in
            // the tables runs on from one span to the next.
            let mut c = 4;
            let mut span = 32;
            loop {
                let kr = span / 2;
                let lr = span - 8;
                for off in (0..span / 4).step_by(8) {
                    let (dr, sr) = diff_sum_alternate(fz, kr + off);
                    let (di, si) = diff_sum_alternate(fz, lr - off);
                    let cos = load(&TBL_COS_FHT, c);
                    let sin = load(&TBL_SIN_FHT, c);
                    let di = _mm_shuffle_ps::<{ pack(0, 1, 2, 3) }>(di, di);
                    // r = c*r + s*i
                    let r = _mm_add_ps(_mm_mul_ps(dr, cos), _mm_mul_ps(sin, di));
                    // i = s*r - c*i
                    let i = _mm_sub_ps(_mm_mul_ps(dr, sin), _mm_mul_ps(cos, di));
                    store(fz, kr + off, _mm_unpacklo_ps(sr, r));
                    store(fz, kr + off + 4, _mm_unpackhi_ps(sr, r));
                    let i = _mm_shuffle_ps::<{ pack(0, 1, 2, 3) }>(i, i);
                    store(fz, lr - off, _mm_unpacklo_ps(si, i));
                    store(fz, lr - off + 4, _mm_unpackhi_ps(si, i));
                    c += 4;
                }
                span *= 2;
                if span > n {
                    break;
                }
            }
        }

        // fht_SSE_part_2: the same over a distance of 2.
        {
            // 0-7
            let (p02, p13) = load_pairs(fz, 0);
            store_pairs(fz, 0, _mm_add_ps(p02, p13), _mm_sub_ps(p02, p13));

            // 8-15
            let (p02, p13) = load_pairs(fz, 8);
            let d = _mm_sub_ps(p02, p13);
            let s = _mm_add_ps(p02, p13);
            // xr3_2 xr7_6
            let swapped = _mm_shuffle_ps::<{ pack(1, 0, 3, 2) }>(d, d);
            // F4_MR2_MR2_PR2_PR2 and F4_PR2_PR2_PR2_PR2
            let m = _mm_mul_ps(d, _mm_setr_ps(R2, R2, -R2, -R2));
            let t = _mm_add_ps(_mm_mul_ps(swapped, _mm_set1_ps(R2)), m);
            store_pairs(fz, 8, s, t);

            // 16-
            let mut c = 2;
            let mut span = 32;
            loop {
                let kr = span / 2;
                let lr = span - 8;
                for off in (0..span / 4).step_by(8) {
                    let (p02, p13) = load_pairs(fz, kr + off);
                    let sr = _mm_add_ps(p02, p13);
                    let dr = _mm_sub_ps(p02, p13);
                    let (c0, c1) = (TBL_COS_FHT[c], TBL_COS_FHT[c + 1]);
                    let (s0, s1) = (TBL_SIN_FHT[c], TBL_SIN_FHT[c + 1]);
                    // c1 c1 c0 c0 and s1 s1 s0 s0
                    let cos = _mm_setr_ps(c0, c0, c1, c1);
                    let sin = _mm_setr_ps(s0, s0, s1, s1);
                    let (p02, p13) = load_pairs(fz, lr - off);
                    let si = _mm_add_ps(p02, p13);
                    let di = _mm_sub_ps(p02, p13);
                    // xi3_2 xi7_6
                    let di = _mm_shuffle_ps::<{ pack(1, 0, 3, 2) }>(di, di);
                    // r = c*r + s*i
                    let r = _mm_add_ps(_mm_mul_ps(dr, cos), _mm_mul_ps(sin, di));
                    // i = s*r - c*i
                    let i = _mm_sub_ps(_mm_mul_ps(dr, sin), _mm_mul_ps(cos, di));
                    store_pairs(fz, kr + off, sr, r);
                    // The halves of i go back the other way round.
                    let i = _mm_shuffle_ps::<{ pack(1, 0, 3, 2) }>(i, i);
                    store_pairs(fz, lr - off, si, i);
                    c += 2;
                }
                span *= 2;
                if span > n {
                    break;
                }
            }
        }

        // fht_SSE_part_3: the stages over distances of 4 and more, four
        // values at a time.
        let r2 = _mm_set1_ps(R2);
        let mut m = 8;
        loop {
            let mh = m / 2;
            for k in (0..mh).step_by(4) {
                let a = load(fz, k);
                let b = load(fz, mh + k);
                store(fz, k, _mm_add_ps(a, b));
                store(fz, mh + k, _mm_sub_ps(a, b));
            }
            if m == n {
                break;
            }

            for k in (m..m + mh).step_by(4) {
                let a = load(fz, k);
                let b = load(fz, mh + k);
                store(fz, k, _mm_add_ps(a, b));
                store(fz, mh + k, _mm_sub_ps(a, b));
            }

            if m * 2 != n {
                for k in (2 * m..2 * m + mh).step_by(4) {
                    let a = load(fz, k);
                    let b = load(fz, mh + k);
                    let ab = _mm_sub_ps(a, b);
                    let c = load(fz, m + k);
                    let d = load(fz, m + mh + k);
                    let cd = _mm_sub_ps(c, d);
                    store(fz, k, _mm_add_ps(a, b));
                    store(fz, m + k, _mm_add_ps(c, d));
                    store(fz, mh + k, _mm_mul_ps(_mm_add_ps(ab, cd), r2));
                    store(fz, m + mh + k, _mm_mul_ps(_mm_sub_ps(ab, cd), r2));
                }

                if m * 4 != n {
                    // The blocks of m values of [m_k/2, m_k), paired from
                    // both ends as in part 1, one table entry to a pair.
                    let mut c = 2;
                    let mut m_k = m * 8;
                    loop {
                        let pairs = m_k / (4 * m);
                        for i in 0..pairs {
                            let kr = m_k / 2 + i * m;
                            let lr = m_k - m - i * m;
                            let cos = _mm_set1_ps(TBL_COS_FHT[c]);
                            let sin = _mm_set1_ps(TBL_SIN_FHT[c]);
                            c += 1;
                            for j in (0..mh).step_by(4) {
                                let a = load(fz, kr + j);
                                let b = load(fz, kr + mh + j);
                                let dr = _mm_sub_ps(a, b);
                                let sr = _mm_add_ps(a, b);
                                let a = load(fz, lr + j);
                                let b = load(fz, lr + mh + j);
                                let di = _mm_sub_ps(a, b);
                                let si = _mm_add_ps(a, b);
                                store(fz, kr + j, sr);
                                store(fz, lr + j, si);
                                let re = _mm_add_ps(_mm_mul_ps(dr, cos), _mm_mul_ps(di, sin));
                                let im = _mm_sub_ps(_mm_mul_ps(dr, sin), _mm_mul_ps(di, cos));
                                store(fz, kr + mh + j, re);
                                store(fz, lr + mh + j, im);
                            }
                        }
                        m_k *= 2;
                        if m_k > n {
                            break;
                        }
                    }
                }
            }
            m *= 2;
        }
    }
}

/// The AVX2 and AVX-512 routines. Upstream has none. They are written after
/// the C code, not after the SSE assembly, and every value they compute has
/// the bits the portable code gives it: the same operations on the same
/// operands, no fused multiply-add, and the `SQRT2` products in double
/// precision. Only `fft_prepare` keeps a property of the SSE routine, the
/// zeros where upstream's count runs past the buffer.
///
/// The vector routines keep the layout of the SSE ones (four channels
/// interleaved, the windows permuted), so a register holds two (AVX2) or
/// four (AVX-512) consecutive values of the four channels. The transforms
/// take the factors c1, s1, c2 and s2 of `gogo2_fht_C` from a table instead
/// of its running recurrence, so that the butterflies of consecutive `i` can
/// be computed side by side.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{COSTAB, RV_TBL, SQRT2, TRI_SIZE, Vector4, gogo2_fht_c};
    use crate::api::{MU_T_AVX2, MU_T_AVX512F};
    use crate::state::{BLKSIZE, BLKSIZE_S, FFTOFFSET, Ro};

    /// The unit bits the AVX-512 routines need: each of them is
    /// `#[target_feature(enable = "avx512f,avx2")]`. The AVX2 routines are
    /// `#[target_feature(enable = "avx2")]` and need `MU_T_AVX2`.
    pub const AVX512_UNIT: u32 = MU_T_AVX512F | MU_T_AVX2;

    pub const VECTOR4_AVX2: Vector4 = Vector4 {
        fht_vector4: fht_vector4_avx2,
        fft_short_vector4: fft_short_vector4_avx2,
        fft_long_vector4: fft_long_vector4_avx2,
        fft_prepare: fft_prepare_avx2,
        psy_prepare: psy_prepare_avx2,
    };

    pub const VECTOR4_AVX512: Vector4 = Vector4 {
        fht_vector4: fht_vector4_avx512,
        fft_short_vector4: fft_short_vector4_avx512,
        fft_long_vector4: fft_long_vector4_avx512,
        fft_prepare: fft_prepare_avx512,
        psy_prepare: psy_prepare_avx512,
    };

    /// Where the entries of each stage of the transform start in
    /// [`TWIDDLES`]. Stage `s` has `kx` = 2 * 4**s and the entries of
    /// i = 0 to `kx`.
    const STAGE_AT: [usize; TRI_SIZE] = [0, 3, 12, 45];
    /// The last stage ends at 45 + 129; the rest lets a load of 8 values
    /// start at any entry.
    const TWIDDLES_LEN: usize = 174 + 8;

    struct Twiddles {
        c1: [f32; TWIDDLES_LEN],
        s1: [f32; TWIDDLES_LEN],
        c2: [f32; TWIDDLES_LEN],
        s2: [f32; TWIDDLES_LEN],
    }

    /// c1, s1, c2 and s2 of `gogo2_fht_C` for every `i` of every stage,
    /// computed with its recurrence, in single precision as there. The
    /// entry of i = `kx` is one step past the last one the transform uses;
    /// it is there for the lane that the single-channel routines compute
    /// and discard.
    static TWIDDLES: Twiddles = {
        let mut t = Twiddles {
            c1: [1.0; TWIDDLES_LEN],
            s1: [0.0; TWIDDLES_LEN],
            c2: [1.0; TWIDDLES_LEN],
            s2: [0.0; TWIDDLES_LEN],
        };
        let mut stage = 0;
        while stage < TRI_SIZE {
            let kx = 2 << (2 * stage);
            let (t0, t1) = (COSTAB[stage * 2], COSTAB[stage * 2 + 1]);
            let mut c1 = t0;
            let mut s1 = t1;
            let mut i = 1;
            while i <= kx {
                let at = STAGE_AT[stage] + i;
                t.c1[at] = c1;
                t.s1[at] = s1;
                t.c2[at] = 1.0 - (2.0 * s1) * s1;
                t.s2[at] = (2.0 * s1) * c1;
                let c2 = c1;
                c1 = c2 * t0 - s1 * t1;
                s1 = c2 * t1 + s1 * t0;
                i += 1;
            }
            stage += 1;
        }
        t
    };

    #[inline]
    #[target_feature(enable = "avx")]
    fn load128(s: &[f32], i: usize) -> __m128 {
        let p: &[f32; 4] = s[i..i + 4].try_into().unwrap();
        // SAFETY: `p` is four floats, and the load needs no alignment.
        unsafe { _mm_loadu_ps(p.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    fn store128(s: &mut [f32], i: usize, v: __m128) {
        let p: &mut [f32; 4] = (&mut s[i..i + 4]).try_into().unwrap();
        // SAFETY: `p` is four floats, and the store needs no alignment.
        unsafe { _mm_storeu_ps(p.as_mut_ptr(), v) }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    fn load256(s: &[f32], i: usize) -> __m256 {
        let p: &[f32; 8] = s[i..i + 8].try_into().unwrap();
        // SAFETY: `p` is eight floats, and the load needs no alignment.
        unsafe { _mm256_loadu_ps(p.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx")]
    fn store256(s: &mut [f32], i: usize, v: __m256) {
        let p: &mut [f32; 8] = (&mut s[i..i + 8]).try_into().unwrap();
        // SAFETY: `p` is eight floats, and the store needs no alignment.
        unsafe { _mm256_storeu_ps(p.as_mut_ptr(), v) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load512(s: &[f32], i: usize) -> __m512 {
        let p: &[f32; 16] = s[i..i + 16].try_into().unwrap();
        // SAFETY: `p` is sixteen floats, and the load needs no alignment.
        unsafe { _mm512_loadu_ps(p.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store512(s: &mut [f32], i: usize, v: __m512) {
        let p: &mut [f32; 16] = (&mut s[i..i + 16]).try_into().unwrap();
        // SAFETY: `p` is sixteen floats, and the store needs no alignment.
        unsafe { _mm512_storeu_ps(p.as_mut_ptr(), v) }
    }

    /// Four floats from each of two places, side by side.
    #[inline]
    #[target_feature(enable = "avx")]
    fn load2(s: &[f32], lo: usize, hi: usize) -> __m256 {
        _mm256_set_m128(load128(s, hi), load128(s, lo))
    }

    /// The reverse of [`load2`].
    #[inline]
    #[target_feature(enable = "avx")]
    fn store2(s: &mut [f32], lo: usize, hi: usize, v: __m256) {
        store128(s, lo, _mm256_castps256_ps128(v));
        store128(s, hi, _mm256_extractf128_ps::<1>(v));
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn join256(lo: __m256, hi: __m256) -> __m512 {
        _mm512_castpd_ps(_mm512_insertf64x4::<1>(
            _mm512_castps_pd(_mm512_castps256_ps512(lo)),
            _mm256_castps_pd(hi),
        ))
    }

    // What a butterfly reads and writes: the values at `at`, `at + k1`,
    // `at + 2 * k1` and `at + 3 * k1`. These are macros and not functions
    // because a function that returns four registers, when it is not made
    // part of its caller, hands them over through memory in halves, and
    // reading them back whole stalls.

    macro_rules! rows {
        ($load:ident, $s:expr, $at:expr, $k1:expr) => {{
            let (at, k1) = ($at, $k1);
            [
                $load($s, at),
                $load($s, at + k1),
                $load($s, at + 2 * k1),
                $load($s, at + 3 * k1),
            ]
        }};
    }

    macro_rules! put {
        ($store:ident, $s:expr, $at:expr, $k1:expr, $v:expr) => {{
            let (at, k1, v) = ($at, $k1, $v);
            $store($s, at, v[0]);
            $store($s, at + k1, v[1]);
            $store($s, at + 2 * k1, v[2]);
            $store($s, at + 3 * k1, v[3]);
        }};
    }

    /// The same butterfly of two blocks, at `lo` and at `hi`.
    macro_rules! rows2 {
        ($s:expr, $lo:expr, $hi:expr, $k1:expr) => {{
            let (lo, hi, k1) = ($lo, $hi, $k1);
            [
                load2($s, lo, hi),
                load2($s, lo + k1, hi + k1),
                load2($s, lo + 2 * k1, hi + 2 * k1),
                load2($s, lo + 3 * k1, hi + 3 * k1),
            ]
        }};
    }

    macro_rules! put2 {
        ($s:expr, $lo:expr, $hi:expr, $k1:expr, $v:expr) => {{
            let (lo, hi, k1, v) = ($lo, $hi, $k1, $v);
            store2($s, lo, hi, v[0]);
            store2($s, lo + k1, hi + k1, v[1]);
            store2($s, lo + 2 * k1, hi + 2 * k1, v[2]);
            store2($s, lo + 3 * k1, hi + 3 * k1, v[3]);
        }};
    }

    /// `(float)(SQRT2 * x)` of the C code: the product in double precision.
    #[inline]
    #[target_feature(enable = "avx")]
    fn mul_sqrt2_128(v: __m128) -> __m128 {
        _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_set1_pd(SQRT2), _mm256_cvtps_pd(v)))
    }

    #[inline]
    #[target_feature(enable = "avx")]
    fn mul_sqrt2_256(v: __m256) -> __m256 {
        _mm256_set_m128(
            mul_sqrt2_128(_mm256_extractf128_ps::<1>(v)),
            mul_sqrt2_128(_mm256_castps256_ps128(v)),
        )
    }

    // The three butterflies of gogo2_fht_C, for any width of register. They
    // are macros because each one has to become part of the loop that uses
    // it. `$x`, `$f` and `$g` are the four values of a butterfly in the
    // order of their offsets (0, k1, k2, k3), and so are the results.

    /// The butterfly of i = 0 at `fi`, and the first pass.
    macro_rules! plain {
        ($add:ident, $sub:ident, $x:expr) => {{
            let x = $x;
            let f1 = $sub(x[0], x[1]);
            let f0 = $add(x[0], x[1]);
            let f3 = $sub(x[2], x[3]);
            let f2 = $add(x[2], x[3]);
            [$add(f0, f2), $add(f1, f3), $sub(f0, f2), $sub(f1, f3)]
        }};
    }

    /// The butterfly of i = 0 at `gi` = `fi + kx`.
    macro_rules! diagonal {
        ($add:ident, $sub:ident, $mul_sqrt2:ident, $x:expr) => {{
            let x = $x;
            let f1 = $sub(x[0], x[1]);
            let f0 = $add(x[0], x[1]);
            let f3 = $mul_sqrt2(x[3]);
            let f2 = $mul_sqrt2(x[2]);
            [$add(f0, f2), $add(f1, f3), $sub(f0, f2), $sub(f1, f3)]
        }};
    }

    /// The butterfly of i > 0: `$f` at `fi` = i, `$g` at `gi` = k1 - i.
    macro_rules! rotation {
        ($add:ident, $sub:ident, $mul:ident,
         $f:expr, $g:expr, $c1:expr, $s1:expr, $c2:expr, $s2:expr) => {{
            let (f, g, c1, s1, c2, s2) = ($f, $g, $c1, $s1, $c2, $s2);
            let b = $sub($mul(s2, f[1]), $mul(c2, g[1]));
            let a = $add($mul(c2, f[1]), $mul(s2, g[1]));
            let f1 = $sub(f[0], a);
            let f0 = $add(f[0], a);
            let g1 = $sub(g[0], b);
            let g0 = $add(g[0], b);
            let b = $sub($mul(s2, f[3]), $mul(c2, g[3]));
            let a = $add($mul(c2, f[3]), $mul(s2, g[3]));
            let f3 = $sub(f[2], a);
            let f2 = $add(f[2], a);
            let g3 = $sub(g[2], b);
            let g2 = $add(g[2], b);
            let b1 = $sub($mul(s1, f2), $mul(c1, g3));
            let a1 = $add($mul(c1, f2), $mul(s1, g3));
            let b2 = $sub($mul(c1, g2), $mul(s1, f3));
            let a2 = $add($mul(s1, g2), $mul(c1, f3));
            (
                [$add(f0, a1), $add(f1, b2), $sub(f0, a1), $sub(f1, b2)],
                [$add(g0, a2), $add(g1, b1), $sub(g0, a2), $sub(g1, b1)],
            )
        }};
    }

    // ---- four channels interleaved ----

    /// `fht_vector4` for a unit with AVX2.
    pub fn fht_vector4_avx2(fz: &mut [f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported AVX2.
        unsafe { fht_vector4_256(fz) }
    }

    /// `fft_long_vector4` for a unit with AVX2.
    pub fn fft_long_vector4_avx2(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported AVX2.
        unsafe { fft_long_vector4_256(ro, wsamp, work) }
    }

    /// `fft_short_vector4` for a unit with AVX2.
    pub fn fft_short_vector4_avx2(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported AVX2.
        unsafe { fft_short_vector4_256(ro, wsamp, work) }
    }

    /// `fft_prepare` for a unit with AVX2.
    pub fn fft_prepare_avx2(dest: &mut [f32], src: &[f32], count: usize) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported AVX2.
        unsafe { fft_prepare_256(dest, src, count) }
    }

    /// `psy_prepare` for a unit with AVX2.
    pub fn psy_prepare_avx2(dest: &mut [f32], src: &[f32], count: usize) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported AVX2.
        unsafe { psy_prepare_256(dest, src, count) }
    }

    /// `fht` for a unit with AVX2.
    pub fn gogo2_fht_avx2(fz: &mut [f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported AVX2.
        unsafe { fht_256(fz) }
    }

    /// `fht_vector4` for a unit with AVX-512.
    pub fn fht_vector4_avx512(fz: &mut [f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported every feature of `AVX512_UNIT`.
        unsafe { fht_vector4_512(fz) }
    }

    /// `fft_long_vector4` for a unit with AVX-512.
    pub fn fft_long_vector4_avx512(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported every feature of `AVX512_UNIT`.
        unsafe { fft_long_vector4_512(ro, wsamp, work) }
    }

    /// `fft_short_vector4` for a unit with AVX-512.
    pub fn fft_short_vector4_avx512(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported every feature of `AVX512_UNIT`.
        unsafe { fft_short_vector4_512(ro, wsamp, work) }
    }

    /// `fft_prepare` for a unit with AVX-512.
    pub fn fft_prepare_avx512(dest: &mut [f32], src: &[f32], count: usize) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported every feature of `AVX512_UNIT`.
        unsafe { fft_prepare_512(dest, src, count) }
    }

    /// `psy_prepare` for a unit with AVX-512.
    pub fn psy_prepare_avx512(dest: &mut [f32], src: &[f32], count: usize) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported every feature of `AVX512_UNIT`.
        unsafe { psy_prepare_512(dest, src, count) }
    }

    /// `fht` for a unit with AVX-512.
    pub fn gogo2_fht_avx512(fz: &mut [f32]) {
        // SAFETY: `setup_fft()` installs this function only when detection
        // reported every feature of `AVX512_UNIT`.
        unsafe { fht_512(fz) }
    }

    /// Whether `n` floats are four channels of a length `gogo2_fht_C` and
    /// the table take.
    fn vector4_len_ok(n: usize) -> bool {
        (64..=BLKSIZE * 4).contains(&n)
            && n.is_power_of_two()
            && n.trailing_zeros().is_multiple_of(2)
    }

    /// The first pass of the transform of four channels, two groups of
    /// four values at a time.
    #[target_feature(enable = "avx2")]
    fn v4_pass0_256(fz: &mut [f32]) {
        for two in fz.chunks_exact_mut(32) {
            let x = rows2!(two, 0, 16, 4);
            put2!(two, 0, 16, 4, plain!(_mm256_add_ps, _mm256_sub_ps, x));
        }
    }

    /// The first pass, a group of four values in one register.
    #[target_feature(enable = "avx512f,avx2")]
    fn v4_pass0_512(fz: &mut [f32]) {
        for fi in (0..fz.len()).step_by(16) {
            let x = load512(fz, fi);
            // x1 x0 x3 x2
            let s = _mm512_shuffle_f32x4::<0xb1>(x, x);
            // f0 f1 f2 f3
            let t = _mm512_mask_sub_ps(_mm512_add_ps(x, s), 0xf0f0, s, x);
            // f2 f3 f0 f1
            let u = _mm512_shuffle_f32x4::<0x4e>(t, t);
            store512(
                fz,
                fi,
                _mm512_mask_sub_ps(_mm512_add_ps(t, u), 0xff00, u, t),
            );
        }
    }

    /// The butterflies of i = 0 and i = 1 of one stage, of which each block
    /// has one. Two blocks are computed side by side where there are two.
    /// `k1` counts floats, as everything below.
    #[target_feature(enable = "avx2")]
    fn v4_head(fz: &mut [f32], stage: usize) {
        let n = fz.len();
        let k1 = 16 << (2 * stage);
        let kx = k1 / 2;
        let k4 = k1 * 4;
        let tw = STAGE_AT[stage] + 1;
        let (c1, s1) = (TWIDDLES.c1[tw], TWIDDLES.s1[tw]);
        let (c2, s2) = (TWIDDLES.c2[tw], TWIDDLES.s2[tw]);
        if n >= 2 * k4 {
            let (c1, s1) = (_mm256_set1_ps(c1), _mm256_set1_ps(s1));
            let (c2, s2) = (_mm256_set1_ps(c2), _mm256_set1_ps(s2));
            for two in fz.chunks_exact_mut(2 * k4) {
                let x = rows2!(two, 0, k4, k1);
                put2!(two, 0, k4, k1, plain!(_mm256_add_ps, _mm256_sub_ps, x));
                let x = rows2!(two, kx, k4 + kx, k1);
                let x = diagonal!(_mm256_add_ps, _mm256_sub_ps, mul_sqrt2_256, x);
                put2!(two, kx, k4 + kx, k1, x);
                let f = rows2!(two, 4, k4 + 4, k1);
                let g = rows2!(two, k1 - 4, k4 + k1 - 4, k1);
                let (f, g) = rotation!(
                    _mm256_add_ps,
                    _mm256_sub_ps,
                    _mm256_mul_ps,
                    f,
                    g,
                    c1,
                    s1,
                    c2,
                    s2
                );
                put2!(two, 4, k4 + 4, k1, f);
                put2!(two, k1 - 4, k4 + k1 - 4, k1, g);
            }
        } else {
            let (c1, s1) = (_mm_set1_ps(c1), _mm_set1_ps(s1));
            let (c2, s2) = (_mm_set1_ps(c2), _mm_set1_ps(s2));
            let x = rows!(load128, fz, 0, k1);
            put!(store128, fz, 0, k1, plain!(_mm_add_ps, _mm_sub_ps, x));
            let x = rows!(load128, fz, kx, k1);
            let x = diagonal!(_mm_add_ps, _mm_sub_ps, mul_sqrt2_128, x);
            put!(store128, fz, kx, k1, x);
            let f = rows!(load128, fz, 4, k1);
            let g = rows!(load128, fz, k1 - 4, k1);
            let (f, g) = rotation!(_mm_add_ps, _mm_sub_ps, _mm_mul_ps, f, g, c1, s1, c2, s2);
            put!(store128, fz, 4, k1, f);
            put!(store128, fz, k1 - 4, k1, g);
        }
    }

    /// The butterflies of i = `from` to `to - 1` of one stage, those of `i`
    /// and `i + 1` side by side. `i` counts values of a channel.
    #[target_feature(enable = "avx2")]
    fn v4_pairs(fz: &mut [f32], stage: usize, from: usize, to: usize) {
        let k1 = 16 << (2 * stage);
        let k4 = k1 * 4;
        let spread = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        for i in (from..to).step_by(2) {
            let tw = STAGE_AT[stage] + i;
            let c1 = _mm256_permutevar8x32_ps(load256(&TWIDDLES.c1, tw), spread);
            let s1 = _mm256_permutevar8x32_ps(load256(&TWIDDLES.s1, tw), spread);
            let c2 = _mm256_permutevar8x32_ps(load256(&TWIDDLES.c2, tw), spread);
            let s2 = _mm256_permutevar8x32_ps(load256(&TWIDDLES.s2, tw), spread);
            // `gi` of i + 1 is below that of i.
            let (fa, ga) = (i * 4, k1 - (i + 1) * 4);
            for block in fz.chunks_exact_mut(k4) {
                let f = rows!(load256, block, fa, k1);
                let g = rows!(load256, block, ga, k1);
                let g = [
                    _mm256_permute2f128_ps::<1>(g[0], g[0]),
                    _mm256_permute2f128_ps::<1>(g[1], g[1]),
                    _mm256_permute2f128_ps::<1>(g[2], g[2]),
                    _mm256_permute2f128_ps::<1>(g[3], g[3]),
                ];
                let (f, g) = rotation!(
                    _mm256_add_ps,
                    _mm256_sub_ps,
                    _mm256_mul_ps,
                    f,
                    g,
                    c1,
                    s1,
                    c2,
                    s2
                );
                let g = [
                    _mm256_permute2f128_ps::<1>(g[0], g[0]),
                    _mm256_permute2f128_ps::<1>(g[1], g[1]),
                    _mm256_permute2f128_ps::<1>(g[2], g[2]),
                    _mm256_permute2f128_ps::<1>(g[3], g[3]),
                ];
                put!(store256, block, fa, k1, f);
                put!(store256, block, ga, k1, g);
            }
        }
    }

    /// As [`v4_pairs`], the butterflies of four consecutive `i` side by
    /// side.
    #[target_feature(enable = "avx512f,avx2")]
    fn v4_quads(fz: &mut [f32], stage: usize, from: usize, to: usize) {
        let k1 = 16 << (2 * stage);
        let k4 = k1 * 4;
        let spread = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        for i in (from..to).step_by(4) {
            let tw = STAGE_AT[stage] + i;
            let factor = |table: &[f32]| {
                _mm512_permutexvar_ps(spread, _mm512_castps256_ps512(load256(table, tw)))
            };
            let (c1, s1) = (factor(&TWIDDLES.c1), factor(&TWIDDLES.s1));
            let (c2, s2) = (factor(&TWIDDLES.c2), factor(&TWIDDLES.s2));
            let (fa, ga) = (i * 4, k1 - (i + 3) * 4);
            for block in fz.chunks_exact_mut(k4) {
                let f = rows!(load512, block, fa, k1);
                let g = rows!(load512, block, ga, k1);
                let g = [
                    _mm512_shuffle_f32x4::<0x1b>(g[0], g[0]),
                    _mm512_shuffle_f32x4::<0x1b>(g[1], g[1]),
                    _mm512_shuffle_f32x4::<0x1b>(g[2], g[2]),
                    _mm512_shuffle_f32x4::<0x1b>(g[3], g[3]),
                ];
                let (f, g) = rotation!(
                    _mm512_add_ps,
                    _mm512_sub_ps,
                    _mm512_mul_ps,
                    f,
                    g,
                    c1,
                    s1,
                    c2,
                    s2
                );
                let g = [
                    _mm512_shuffle_f32x4::<0x1b>(g[0], g[0]),
                    _mm512_shuffle_f32x4::<0x1b>(g[1], g[1]),
                    _mm512_shuffle_f32x4::<0x1b>(g[2], g[2]),
                    _mm512_shuffle_f32x4::<0x1b>(g[3], g[3]),
                ];
                put!(store512, block, fa, k1, f);
                put!(store512, block, ga, k1, g);
            }
        }
    }

    /// Hartley transform of four interleaved channels: `gogo2_fht_C` in
    /// each lane, two consecutive values of the channels to a register.
    #[target_feature(enable = "avx2")]
    fn fht_vector4_256(fz: &mut [f32]) {
        let n = fz.len();
        assert!(vector4_len_ok(n));
        v4_pass0_256(fz);
        for stage in 0..TRI_SIZE {
            let k1 = 16 << (2 * stage);
            v4_head(fz, stage);
            v4_pairs(fz, stage, 2, k1 / 8);
            if k1 * 4 >= n {
                break;
            }
        }
    }

    /// Hartley transform of four interleaved channels: `gogo2_fht_C` in
    /// each lane, four consecutive values of the channels to a register
    /// where a stage has that many.
    #[target_feature(enable = "avx512f,avx2")]
    fn fht_vector4_512(fz: &mut [f32]) {
        let n = fz.len();
        assert!(vector4_len_ok(n));
        v4_pass0_512(fz);
        for stage in 0..TRI_SIZE {
            let k1 = 16 << (2 * stage);
            v4_head(fz, stage);
            v4_pairs(fz, stage, 2, (k1 / 8).min(4));
            v4_quads(fz, stage, 4, k1 / 8);
            if k1 * 4 >= n {
                break;
            }
        }
    }

    /// What `fft_long_vector4_SSE` does, with the products of two of its
    /// registers in one.
    #[target_feature(enable = "avx2")]
    fn fft_long_vector4_256(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        const HALF: usize = (BLKSIZE / 2) * 4;
        let buffer = &work[(576 - FFTOFFSET) * 4..];
        let spread = [
            _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
            _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3),
            _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5),
            _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7),
        ];
        let mut x = HALF;
        for (win, j) in ro.window.chunks_exact(8).zip((0..BLKSIZE / 8).rev()) {
            let i = RV_TBL[j] as usize * 4;
            let win = load256(win, 0);
            // The samples i and i + 1 follow each other; so do the others.
            let w01 = _mm256_mul_ps(_mm256_permutevar8x32_ps(win, spread[0]), load256(buffer, i));
            let w23 = _mm256_mul_ps(
                _mm256_permutevar8x32_ps(win, spread[1]),
                load256(buffer, i + 0x200 * 4),
            );
            let w45 = _mm256_mul_ps(
                _mm256_permutevar8x32_ps(win, spread[2]),
                load256(buffer, i + 0x100 * 4),
            );
            let w67 = _mm256_mul_ps(
                _mm256_permutevar8x32_ps(win, spread[3]),
                load256(buffer, i + 0x300 * 4),
            );
            store256(wsamp, x - 16, _mm256_permute2f128_ps::<0x20>(w01, w23));
            store256(wsamp, x - 8, _mm256_permute2f128_ps::<0x20>(w45, w67));
            store256(
                wsamp,
                x + HALF - 16,
                _mm256_permute2f128_ps::<0x31>(w01, w23),
            );
            store256(
                wsamp,
                x + HALF - 8,
                _mm256_permute2f128_ps::<0x31>(w45, w67),
            );
            x -= 16;
        }
        fht_vector4_256(&mut wsamp[..BLKSIZE * 4]);
    }

    /// What `fft_long_vector4_SSE` does, with the products of four of its
    /// registers in one.
    #[target_feature(enable = "avx512f,avx2")]
    fn fft_long_vector4_512(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        const HALF: usize = (BLKSIZE / 2) * 4;
        let buffer = &work[(576 - FFTOFFSET) * 4..];
        let spread = [
            _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
            _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7),
        ];
        let mut x = HALF;
        for (win, j) in ro.window.chunks_exact(8).zip((0..BLKSIZE / 8).rev()) {
            let i = RV_TBL[j] as usize * 4;
            let win = _mm512_castps256_ps512(load256(win, 0));
            let w0123 = _mm512_mul_ps(
                _mm512_permutexvar_ps(spread[0], win),
                join256(load256(buffer, i), load256(buffer, i + 0x200 * 4)),
            );
            let w4567 = _mm512_mul_ps(
                _mm512_permutexvar_ps(spread[1], win),
                join256(
                    load256(buffer, i + 0x100 * 4),
                    load256(buffer, i + 0x300 * 4),
                ),
            );
            // w0 w2 w4 w6 and w1 w3 w5 w7
            store512(wsamp, x - 16, _mm512_shuffle_f32x4::<0x88>(w0123, w4567));
            store512(
                wsamp,
                x + HALF - 16,
                _mm512_shuffle_f32x4::<0xdd>(w0123, w4567),
            );
            x -= 16;
        }
        fht_vector4_512(&mut wsamp[..BLKSIZE * 4]);
    }

    /// What `fft_short_vector4_SSE` does, with the products of two of its
    /// registers in one.
    #[target_feature(enable = "avx2")]
    fn fft_short_vector4_256(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        const HALF: usize = (BLKSIZE_S / 2) * 4;
        let window_s = &ro.window_s.0;
        // window value k of the front group with value 3 - k of the back one
        let spread = [
            _mm256_setr_epi32(0, 0, 0, 0, 7, 7, 7, 7),
            _mm256_setr_epi32(1, 1, 1, 1, 6, 6, 6, 6),
            _mm256_setr_epi32(2, 2, 2, 2, 5, 5, 5, 5),
            _mm256_setr_epi32(3, 3, 3, 3, 4, 4, 4, 4),
        ];
        for b in 0..3 {
            let buffer = &work[(576 - FFTOFFSET + (576 / 3) * (b + 1)) * 4..];
            let block = b * BLKSIZE_S * 4;
            let mut x = block + HALF;
            for (t, j) in (0..BLKSIZE_S / 8).rev().enumerate() {
                let i = RV_TBL[j << 2] as usize * 4;
                let win = load2(window_s, t * 4, 124 - t * 4);
                let w04 =
                    _mm256_mul_ps(_mm256_permutevar8x32_ps(win, spread[0]), load256(buffer, i));
                let w15 = _mm256_mul_ps(
                    _mm256_permutevar8x32_ps(win, spread[1]),
                    load256(buffer, i + 0x80 * 4),
                );
                let w26 = _mm256_mul_ps(
                    _mm256_permutevar8x32_ps(win, spread[2]),
                    load256(buffer, i + 0x40 * 4),
                );
                let w37 = _mm256_mul_ps(
                    _mm256_permutevar8x32_ps(win, spread[3]),
                    load256(buffer, i + 0xc0 * 4),
                );
                store256(wsamp, x - 16, _mm256_permute2f128_ps::<0x20>(w04, w15));
                store256(wsamp, x - 8, _mm256_permute2f128_ps::<0x20>(w26, w37));
                store256(
                    wsamp,
                    x + HALF - 16,
                    _mm256_permute2f128_ps::<0x31>(w04, w15),
                );
                store256(
                    wsamp,
                    x + HALF - 8,
                    _mm256_permute2f128_ps::<0x31>(w26, w37),
                );
                x -= 16;
            }
            fht_vector4_256(&mut wsamp[block..block + BLKSIZE_S * 4]);
        }
    }

    /// What `fft_short_vector4_SSE` does, with the products of four of its
    /// registers in one.
    #[target_feature(enable = "avx512f,avx2")]
    fn fft_short_vector4_512(ro: &Ro, wsamp: &mut [f32], work: &[f32]) {
        const HALF: usize = (BLKSIZE_S / 2) * 4;
        let window_s = &ro.window_s.0;
        let spread = [
            _mm512_setr_epi32(0, 0, 0, 0, 7, 7, 7, 7, 1, 1, 1, 1, 6, 6, 6, 6),
            _mm512_setr_epi32(2, 2, 2, 2, 5, 5, 5, 5, 3, 3, 3, 3, 4, 4, 4, 4),
        ];
        for b in 0..3 {
            let buffer = &work[(576 - FFTOFFSET + (576 / 3) * (b + 1)) * 4..];
            let block = b * BLKSIZE_S * 4;
            let mut x = block + HALF;
            for (t, j) in (0..BLKSIZE_S / 8).rev().enumerate() {
                let i = RV_TBL[j << 2] as usize * 4;
                let win = _mm512_castps256_ps512(load2(window_s, t * 4, 124 - t * 4));
                let w0415 = _mm512_mul_ps(
                    _mm512_permutexvar_ps(spread[0], win),
                    join256(load256(buffer, i), load256(buffer, i + 0x80 * 4)),
                );
                let w2637 = _mm512_mul_ps(
                    _mm512_permutexvar_ps(spread[1], win),
                    join256(load256(buffer, i + 0x40 * 4), load256(buffer, i + 0xc0 * 4)),
                );
                // w0 w1 w2 w3 and w4 w5 w6 w7
                store512(wsamp, x - 16, _mm512_shuffle_f32x4::<0x88>(w0415, w2637));
                store512(
                    wsamp,
                    x + HALF - 16,
                    _mm512_shuffle_f32x4::<0xdd>(w0415, w2637),
                );
                x -= 16;
            }
            fht_vector4_512(&mut wsamp[block..block + BLKSIZE_S * 4]);
        }
    }

    const PREPARE_B: usize = 4 * 576;
    const PREPARE_C: usize = 576;
    const PREPARE_D: usize = 5 * 576;

    /// The samples of `fft_prepare` from `from` on, one at a time, with
    /// zeros where the fourth input is past the end of `src` (see
    /// `fft_prepare` of the SSE routines).
    fn fft_prepare_rest(dest: &mut [f32], src: &[f32], from: usize, count: usize) {
        for i in from..count {
            dest[i * 4] = src[i];
            dest[i * 4 + 1] = src[i + PREPARE_B];
            dest[i * 4 + 2] = src[i + PREPARE_C];
            dest[i * 4 + 3] = src.get(i + PREPARE_D).copied().unwrap_or(0.0);
        }
    }

    /// `fft_prepare`, eight samples of each input at a time.
    #[target_feature(enable = "avx2")]
    fn fft_prepare_256(dest: &mut [f32], src: &[f32], count: usize) {
        let inside = count.min(src.len().saturating_sub(PREPARE_D)) & !7;
        for i in (0..inside).step_by(8) {
            let a = load256(src, i);
            let b = load256(src, i + PREPARE_B);
            let c = load256(src, i + PREPARE_C);
            let d = load256(src, i + PREPARE_D);
            let ab_lo = _mm256_unpacklo_ps(a, b);
            let ab_hi = _mm256_unpackhi_ps(a, b);
            let cd_lo = _mm256_unpacklo_ps(c, d);
            let cd_hi = _mm256_unpackhi_ps(c, d);
            // samples 0 and 4, 1 and 5, 2 and 6, 3 and 7
            let s04 = _mm256_shuffle_ps::<0x44>(ab_lo, cd_lo);
            let s15 = _mm256_shuffle_ps::<0xee>(ab_lo, cd_lo);
            let s26 = _mm256_shuffle_ps::<0x44>(ab_hi, cd_hi);
            let s37 = _mm256_shuffle_ps::<0xee>(ab_hi, cd_hi);
            store256(dest, i * 4, _mm256_permute2f128_ps::<0x20>(s04, s15));
            store256(dest, i * 4 + 8, _mm256_permute2f128_ps::<0x20>(s26, s37));
            store256(dest, i * 4 + 16, _mm256_permute2f128_ps::<0x31>(s04, s15));
            store256(dest, i * 4 + 24, _mm256_permute2f128_ps::<0x31>(s26, s37));
        }
        fft_prepare_rest(dest, src, inside, count);
    }

    /// `fft_prepare`, sixteen samples of each input at a time.
    #[target_feature(enable = "avx512f,avx2")]
    fn fft_prepare_512(dest: &mut [f32], src: &[f32], count: usize) {
        let inside = count.min(src.len().saturating_sub(PREPARE_D)) & !15;
        for i in (0..inside).step_by(16) {
            let a = load512(src, i);
            let b = load512(src, i + PREPARE_B);
            let c = load512(src, i + PREPARE_C);
            let d = load512(src, i + PREPARE_D);
            let ab_lo = _mm512_unpacklo_ps(a, b);
            let ab_hi = _mm512_unpackhi_ps(a, b);
            let cd_lo = _mm512_unpacklo_ps(c, d);
            let cd_hi = _mm512_unpackhi_ps(c, d);
            // samples 0 4 8 12, 1 5 9 13, 2 6 10 14, 3 7 11 15
            let s0 = _mm512_shuffle_ps::<0x44>(ab_lo, cd_lo);
            let s1 = _mm512_shuffle_ps::<0xee>(ab_lo, cd_lo);
            let s2 = _mm512_shuffle_ps::<0x44>(ab_hi, cd_hi);
            let s3 = _mm512_shuffle_ps::<0xee>(ab_hi, cd_hi);
            // samples 0 4 1 5, 8 12 9 13, 2 6 3 7, 10 14 11 15
            let t0 = _mm512_shuffle_f32x4::<0x44>(s0, s1);
            let t1 = _mm512_shuffle_f32x4::<0xee>(s0, s1);
            let t2 = _mm512_shuffle_f32x4::<0x44>(s2, s3);
            let t3 = _mm512_shuffle_f32x4::<0xee>(s2, s3);
            store512(dest, i * 4, _mm512_shuffle_f32x4::<0x88>(t0, t2));
            store512(dest, i * 4 + 16, _mm512_shuffle_f32x4::<0xdd>(t0, t2));
            store512(dest, i * 4 + 32, _mm512_shuffle_f32x4::<0x88>(t1, t3));
            store512(dest, i * 4 + 48, _mm512_shuffle_f32x4::<0xdd>(t1, t3));
        }
        fft_prepare_rest(dest, src, inside, count);
    }

    /// The values of `psy_prepare` from `from` on, one at a time: the
    /// scalar loop of `inner_psy_chn4()`.
    fn psy_prepare_rest(dest: &mut [f32], src: &[f32], from: usize, count: usize) {
        let rsq2 = (SQRT2 * 0.5) as f32;
        for j in from..count {
            let (l, r) = (src[j * 4], src[j * 4 + 1]);
            dest[j * 4] = l;
            dest[j * 4 + 1] = r;
            dest[j * 4 + 2] = (l + r) * rsq2;
            dest[j * 4 + 3] = (l - r) * rsq2;
        }
    }

    /// `psy_prepare` as the C code has it, `(L + R) * rsq2` and
    /// `(L - R) * rsq2`, four values at a time. Like the SSE routine it
    /// takes `count` rounded down to a multiple of four.
    ///
    /// `src` ends two floats after its last L and R when it starts at the
    /// channels of the second granule, so the registers that would reach
    /// past it are left to the scalar loop.
    #[target_feature(enable = "avx2")]
    fn psy_prepare_256(dest: &mut [f32], src: &[f32], count: usize) {
        let count = (count >> 2) * 4;
        let rsq2 = _mm256_set1_ps((SQRT2 * 0.5) as f32);
        let mut j = 0;
        while j + 4 <= count && j * 4 + 16 <= src.len() {
            let v01 = load256(src, j * 4);
            let v23 = load256(src, j * 4 + 8);
            // L0 R0 L2 R2, L1 R1 L3 R3
            let lr = _mm256_shuffle_ps::<0x44>(v01, v23);
            let rl = _mm256_permute_ps::<0xb1>(lr);
            // L + R in the even lanes, L - R in the odd ones
            let ms = _mm256_blend_ps::<0xaa>(_mm256_add_ps(lr, rl), _mm256_sub_ps(rl, lr));
            let ms = _mm256_mul_ps(ms, rsq2);
            store256(dest, j * 4, _mm256_shuffle_ps::<0x44>(lr, ms));
            store256(dest, j * 4 + 8, _mm256_shuffle_ps::<0xee>(lr, ms));
            j += 4;
        }
        psy_prepare_rest(dest, src, j, count);
    }

    /// As [`psy_prepare_256`], eight values at a time.
    #[target_feature(enable = "avx512f,avx2")]
    fn psy_prepare_512(dest: &mut [f32], src: &[f32], count: usize) {
        let count = (count >> 2) * 4;
        let rsq2 = _mm512_set1_ps((SQRT2 * 0.5) as f32);
        let mut j = 0;
        while j + 8 <= count && j * 4 + 32 <= src.len() {
            let v0123 = load512(src, j * 4);
            let v4567 = load512(src, j * 4 + 16);
            // L0 R0 L4 R4, L1 R1 L5 R5, L2 R2 L6 R6, L3 R3 L7 R7
            let lr = _mm512_shuffle_ps::<0x44>(v0123, v4567);
            let rl = _mm512_permute_ps::<0xb1>(lr);
            let ms = _mm512_mask_sub_ps(_mm512_add_ps(lr, rl), 0xaaaa, rl, lr);
            let ms = _mm512_mul_ps(ms, rsq2);
            store512(dest, j * 4, _mm512_shuffle_ps::<0x44>(lr, ms));
            store512(dest, j * 4 + 16, _mm512_shuffle_ps::<0xee>(lr, ms));
            j += 8;
        }
        psy_prepare_rest(dest, src, j, count);
    }

    // ---- one channel ----

    /// Whether `n` is a length the single-channel routines take; shorter
    /// ones go to `gogo2_fht_C`.
    fn fht_len_ok(n: usize) -> bool {
        (64..=BLKSIZE).contains(&n) && n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2)
    }

    /// The first pass of `gogo2_fht_C`, two groups of four values at a
    /// time. `x - y` is computed as `-y + x`.
    #[target_feature(enable = "avx2")]
    fn pass0_256(fz: &mut [f32]) {
        let odd = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
        let high = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
        for fi in (0..fz.len()).step_by(8) {
            let x = load256(fz, fi);
            // f0 f1 f2 f3
            let t = _mm256_add_ps(_mm256_xor_ps(x, odd), _mm256_permute_ps::<0xb1>(x));
            let o = _mm256_add_ps(_mm256_xor_ps(t, high), _mm256_permute_ps::<0x4e>(t));
            store256(fz, fi, o);
        }
    }

    /// The first pass of `gogo2_fht_C`, four groups at a time.
    #[target_feature(enable = "avx512f,avx2")]
    fn pass0_512(fz: &mut [f32]) {
        for fi in (0..fz.len()).step_by(16) {
            let x = load512(fz, fi);
            let s = _mm512_permute_ps::<0xb1>(x);
            // f0 f1 f2 f3
            let t = _mm512_mask_sub_ps(_mm512_add_ps(x, s), 0xaaaa, s, x);
            let u = _mm512_permute_ps::<0x4e>(t);
            store512(
                fz,
                fi,
                _mm512_mask_sub_ps(_mm512_add_ps(t, u), 0xcccc, u, t),
            );
        }
    }

    /// The stage of `k1` = 4, whose blocks are 16 values: the registers
    /// are the four rows of a block (of two blocks side by side), and the
    /// lanes of a row are the four butterflies of the block: value 0 is
    /// the one of i = 0 at `fi`, value 2 the one of i = 0 at `gi`, and
    /// values 1 and 3 are `fi` and `gi` of i = 1.
    #[target_feature(enable = "avx2")]
    fn stage0_256(fz: &mut [f32]) {
        let tw = STAGE_AT[0] + 1;
        let (c1, s1) = (TWIDDLES.c1[tw], TWIDDLES.s1[tw]);
        let (c2, s2) = (TWIDDLES.c2[tw], TWIDDLES.s2[tw]);
        // The factors of the values 1 and 3; the others are not used.
        let ka = _mm256_setr_ps(0.0, c2, 0.0, -c2, 0.0, c2, 0.0, -c2);
        let kb = _mm256_setr_ps(0.0, s2, 0.0, s2, 0.0, s2, 0.0, s2);
        let k1 = _mm256_setr_ps(0.0, c1, 0.0, s1, 0.0, c1, 0.0, s1);
        let k2 = _mm256_setr_ps(0.0, s1, 0.0, c1, 0.0, s1, 0.0, c1);
        let sqrt2 = _mm256_set1_pd(SQRT2);
        let first = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
        let second = _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3);
        for two in fz.chunks_exact_mut(32) {
            let r = rows2!(two, 0, 16, 4);

            // values 0 and 2
            let s01 = _mm256_add_ps(r[0], r[1]);
            let d01 = _mm256_sub_ps(r[0], r[1]);
            let s23 = _mm256_add_ps(r[2], r[3]);
            let d23 = _mm256_sub_ps(r[2], r[3]);
            // SQRT2 times value 2 of the rows 2 and 3 of both blocks, in
            // double precision: r2 r3 (lo) r2 r3 (hi)
            let t = _mm256_unpackhi_ps(r[2], r[3]);
            let t = _mm256_permute4x64_pd::<0b1000>(_mm256_castps_pd(t));
            let t = _mm256_cvtps_pd(_mm256_castps256_ps128(_mm256_castpd_ps(t)));
            let q = _mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_mul_pd(sqrt2, t)));
            let f2 = _mm256_blend_ps::<0x44>(s23, _mm256_permutevar8x32_ps(q, first));
            let f3 = _mm256_blend_ps::<0x44>(d23, _mm256_permutevar8x32_ps(q, second));
            let even = [
                _mm256_add_ps(s01, f2),
                _mm256_add_ps(d01, f3),
                _mm256_sub_ps(s01, f2),
                _mm256_sub_ps(d01, f3),
            ];

            // values 1 and 3: a in lane 1 and b in lane 3, of rows 1 and 3
            let swap = |v| _mm256_permute_ps::<0x6c>(v);
            let ab1 = _mm256_add_ps(_mm256_mul_ps(r[1], ka), _mm256_mul_ps(swap(r[1]), kb));
            let ab3 = _mm256_add_ps(_mm256_mul_ps(r[3], ka), _mm256_mul_ps(swap(r[3]), kb));
            // f0 g0, f1 g1, f2 g2, f3 g3
            let v0 = _mm256_add_ps(r[0], ab1);
            let v1 = _mm256_sub_ps(r[0], ab1);
            let v2 = _mm256_add_ps(r[2], ab3);
            let v3 = _mm256_sub_ps(r[2], ab3);
            // The second a and b of each of f and g.
            let a = _mm256_add_ps(_mm256_mul_ps(v2, k1), _mm256_mul_ps(swap(v3), k2));
            let b = _mm256_sub_ps(_mm256_mul_ps(swap(v2), k1), _mm256_mul_ps(v3, k2));
            let odd = [
                _mm256_add_ps(v0, a),
                _mm256_add_ps(v1, b),
                _mm256_sub_ps(v0, a),
                _mm256_sub_ps(v1, b),
            ];

            let out = [
                _mm256_blend_ps::<0xaa>(even[0], odd[0]),
                _mm256_blend_ps::<0xaa>(even[1], odd[1]),
                _mm256_blend_ps::<0xaa>(even[2], odd[2]),
                _mm256_blend_ps::<0xaa>(even[3], odd[3]),
            ];
            put2!(two, 0, 16, 4, out);
        }
    }

    /// The butterflies of i = 0 of a stage, as in `gogo2_fht_C`.
    fn i0_scalar(fz: &mut [f32], k1: usize) {
        let (kx, k2, k3, k4) = (k1 >> 1, k1 * 2, k1 * 3, k1 * 4);
        for fi in (0..fz.len()).step_by(k4) {
            let gi = fi + kx;
            let f1 = fz[fi] - fz[fi + k1];
            let f0 = fz[fi] + fz[fi + k1];
            let f3 = fz[fi + k2] - fz[fi + k3];
            let f2 = fz[fi + k2] + fz[fi + k3];
            fz[fi + k2] = f0 - f2;
            fz[fi] = f0 + f2;
            fz[fi + k3] = f1 - f3;
            fz[fi + k1] = f1 + f3;
            let f1 = fz[gi] - fz[gi + k1];
            let f0 = fz[gi] + fz[gi + k1];
            let f3 = (SQRT2 * fz[gi + k3] as f64) as f32;
            let f2 = (SQRT2 * fz[gi + k2] as f64) as f32;
            fz[gi + k2] = f0 - f2;
            fz[gi] = f0 + f2;
            fz[gi + k3] = f1 - f3;
            fz[gi + k1] = f1 + f3;
        }
    }

    /// The butterflies of i > 0 of a stage with `kx` >= 8, eight
    /// consecutive `i` side by side, starting at i = 1. The `gi` of
    /// rising `i` are falling addresses, so that side is reversed.
    ///
    /// The last register of a block so reaches i = `kx`, which is not a
    /// butterfly: there `fi` and `gi` are both the value of i = 0 at
    /// `gi`. That lane is written back as it was read.
    #[target_feature(enable = "avx2")]
    fn chunks_256(fz: &mut [f32], stage: usize) {
        let k1 = 4 << (2 * stage);
        let kx = k1 / 2;
        let k4 = k1 * 4;
        let reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        for i in (1..kx).step_by(8) {
            let tw = STAGE_AT[stage] + i;
            let (c1, s1) = (load256(&TWIDDLES.c1, tw), load256(&TWIDDLES.s1, tw));
            let (c2, s2) = (load256(&TWIDDLES.c2, tw), load256(&TWIDDLES.s2, tw));
            let last = i + 7 == kx;
            let (fa, ga) = (i, k1 - i - 7);
            for block in fz.chunks_exact_mut(k4) {
                let f = rows!(load256, block, fa, k1);
                let g = rows!(load256, block, ga, k1);
                let g = [
                    _mm256_permutevar8x32_ps(g[0], reverse),
                    _mm256_permutevar8x32_ps(g[1], reverse),
                    _mm256_permutevar8x32_ps(g[2], reverse),
                    _mm256_permutevar8x32_ps(g[3], reverse),
                ];
                let (mut fo, mut go) = rotation!(
                    _mm256_add_ps,
                    _mm256_sub_ps,
                    _mm256_mul_ps,
                    f,
                    g,
                    c1,
                    s1,
                    c2,
                    s2
                );
                if last {
                    for (new, old) in fo.iter_mut().zip(f).chain(go.iter_mut().zip(g)) {
                        *new = _mm256_blend_ps::<0x80>(*new, old);
                    }
                }
                let go = [
                    _mm256_permutevar8x32_ps(go[0], reverse),
                    _mm256_permutevar8x32_ps(go[1], reverse),
                    _mm256_permutevar8x32_ps(go[2], reverse),
                    _mm256_permutevar8x32_ps(go[3], reverse),
                ];
                put!(store256, block, fa, k1, fo);
                put!(store256, block, ga, k1, go);
            }
        }
    }

    /// As [`chunks_256`] for a stage with `kx` >= 16, sixteen consecutive
    /// `i` side by side.
    #[target_feature(enable = "avx512f,avx2")]
    fn chunks_512(fz: &mut [f32], stage: usize) {
        let k1 = 4 << (2 * stage);
        let kx = k1 / 2;
        let k4 = k1 * 4;
        let reverse = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        for i in (1..kx).step_by(16) {
            let tw = STAGE_AT[stage] + i;
            let (c1, s1) = (load512(&TWIDDLES.c1, tw), load512(&TWIDDLES.s1, tw));
            let (c2, s2) = (load512(&TWIDDLES.c2, tw), load512(&TWIDDLES.s2, tw));
            // every lane but, in the last register, the one of i = kx
            let keep: __mmask16 = if i + 15 == kx { 0x7fff } else { 0xffff };
            let (fa, ga) = (i, k1 - i - 15);
            for block in fz.chunks_exact_mut(k4) {
                let f = rows!(load512, block, fa, k1);
                let g = rows!(load512, block, ga, k1);
                let g = [
                    _mm512_permutexvar_ps(reverse, g[0]),
                    _mm512_permutexvar_ps(reverse, g[1]),
                    _mm512_permutexvar_ps(reverse, g[2]),
                    _mm512_permutexvar_ps(reverse, g[3]),
                ];
                let (fo, go) = rotation!(
                    _mm512_add_ps,
                    _mm512_sub_ps,
                    _mm512_mul_ps,
                    f,
                    g,
                    c1,
                    s1,
                    c2,
                    s2
                );
                let fo = [
                    _mm512_mask_mov_ps(f[0], keep, fo[0]),
                    _mm512_mask_mov_ps(f[1], keep, fo[1]),
                    _mm512_mask_mov_ps(f[2], keep, fo[2]),
                    _mm512_mask_mov_ps(f[3], keep, fo[3]),
                ];
                let go = [
                    _mm512_permutexvar_ps(reverse, _mm512_mask_mov_ps(g[0], keep, go[0])),
                    _mm512_permutexvar_ps(reverse, _mm512_mask_mov_ps(g[1], keep, go[1])),
                    _mm512_permutexvar_ps(reverse, _mm512_mask_mov_ps(g[2], keep, go[2])),
                    _mm512_permutexvar_ps(reverse, _mm512_mask_mov_ps(g[3], keep, go[3])),
                ];
                put!(store512, block, fa, k1, fo);
                put!(store512, block, ga, k1, go);
            }
        }
    }

    /// `gogo2_fht_C` with the butterflies of eight consecutive `i` side by
    /// side.
    #[target_feature(enable = "avx2")]
    fn fht_256(fz: &mut [f32]) {
        let n = fz.len();
        if !fht_len_ok(n) {
            return gogo2_fht_c(fz);
        }
        pass0_256(fz);
        stage0_256(fz);
        let mut stage = 1;
        while (4 << (2 * stage)) < n {
            i0_scalar(fz, 4 << (2 * stage));
            chunks_256(fz, stage);
            stage += 1;
        }
    }

    /// `gogo2_fht_C` with the butterflies of sixteen consecutive `i` side
    /// by side in the stages that have that many.
    #[target_feature(enable = "avx512f,avx2")]
    fn fht_512(fz: &mut [f32]) {
        let n = fz.len();
        if !fht_len_ok(n) {
            return gogo2_fht_c(fz);
        }
        pass0_512(fz);
        stage0_256(fz);
        i0_scalar(fz, 16);
        chunks_256(fz, 1);
        let mut stage = 2;
        while (4 << (2 * stage)) < n {
            i0_scalar(fz, 4 << (2 * stage));
            chunks_512(fz, stage);
            stage += 1;
        }
    }
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(test)]
mod tests {
    use super::*;

    /// The energy of a tone lands in the tone's bin: for the long FFT, and for
    /// each of the three short ones.
    #[test]
    fn tone_peaks_in_its_bin() {
        let mut ro = Ro::zeroed();
        ro.channels_out = 1;
        setup_fft(&mut ro, 0);

        let peak = |x: &[f32]| {
            let n = x.len();
            let energy = |j: usize| x[j] * x[j] + x[n - j] * x[n - j];
            (1..n / 2)
                .max_by(|&a, &b| energy(a).total_cmp(&energy(b)))
                .unwrap()
        };

        let mut mfbuf = vec![0.0f32; 2 * 4 * 576];
        for (i, s) in mfbuf.iter_mut().enumerate() {
            *s = (1000.0 * (2.0 * PI * 64.0 * i as f64 / BLKSIZE as f64).sin()) as f32;
        }
        let mut wsamp = vec![0.0f32; 2 * BLKSIZE];
        gogo2_fft_long_c(&ro, &mut wsamp, &mfbuf);
        assert_eq!(peak(&wsamp[..BLKSIZE]), 64);

        let mut wsamp = vec![0.0f32; 2 * 3 * BLKSIZE_S];
        gogo2_fft_short_c(&ro, &mut wsamp, &mfbuf);
        for b in 0..3 {
            assert_eq!(
                peak(&wsamp[b * BLKSIZE_S..(b + 1) * BLKSIZE_S]),
                16,
                "block {b}"
            );
        }
    }

    /// Without SSE in the unit nothing changes: the portable functions, no
    /// vector routines, and the windows in natural order.
    #[test]
    fn setup_without_sse_is_the_portable_path() {
        for (mode_gr, channels_out) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
            let mut ro = Ro::zeroed();
            ro.mode_gr = mode_gr;
            ro.channels_out = channels_out;
            setup_fft(&mut ro, crate::api::MU_T_FPU | crate::api::MU_T_MMX);
            assert!(ro.fns.fft.vector4.is_none());
            assert!(std::ptr::fn_addr_eq(
                ro.fns.fft.fht,
                gogo2_fht_c as fn(&mut [f32])
            ));
            for i in 0..BLKSIZE {
                assert_eq!(ro.window[i].to_bits(), window_long(i).to_bits());
            }
            for i in 0..BLKSIZE_S / 2 {
                assert_eq!(ro.window_s[i].to_bits(), window_short(i).to_bits());
            }
        }
    }
}

/// Tests of the SSE routines against the portable code where the two
/// compute the same.
#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod sse_tests {
    use super::*;
    use crate::api::{MU_T_FPU, MU_T_MMX, MU_T_SSE2};
    use crate::encoder::Frame;
    use crate::state::{JOINT_STEREO, STEREO, ThreadData};
    use crate::testdump::assert_f32_bits_eq;

    const SSE_UNIT: u32 = MU_T_FPU | MU_T_MMX | MU_T_SSE;

    pub(super) fn have_sse() -> bool {
        is_x86_feature_detected!("sse")
    }

    /// xorshift32, as float samples of 16-bit size with some exact zeros.
    pub(super) struct Rng(pub(super) u32);

    impl Rng {
        pub(super) fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }

        pub(super) fn sample(&mut self) -> f32 {
            let v = self.next();
            if v & 0xf00 == 0 {
                0.0
            } else {
                ((v >> 16) as i32 - 32768) as f32
            }
        }
    }

    pub(super) fn ro_for(mode_gr: i32, channels_out: i32, mode: i32, unit: u32) -> Ro {
        let mut ro = Ro::zeroed();
        ro.mode_gr = mode_gr;
        ro.channels_out = channels_out;
        ro.mode = mode;
        setup_fft(&mut ro, unit);
        ro
    }

    /// `gogo2_fht_c` with the two `SQRT2` products of each butterfly in
    /// single precision: what `fht_vector4_SSE` computes in each lane.
    fn fht_float_sqrt2(fz: &mut [f32]) {
        const SQRT2_F: f32 = f32::from_bits(0x3fb5_04f3);
        let n = fz.len();
        let mut tri = 0;

        for fi in (0..n).step_by(4) {
            let f1 = fz[fi] - fz[fi + 1];
            let f0 = fz[fi] + fz[fi + 1];
            let f3 = fz[fi + 2] - fz[fi + 3];
            let f2 = fz[fi + 2] + fz[fi + 3];
            fz[fi + 2] = f0 - f2;
            fz[fi] = f0 + f2;
            fz[fi + 3] = f1 - f3;
            fz[fi + 1] = f1 + f3;
        }
        let mut k4 = 4;
        loop {
            let kx = k4 >> 1;
            let k1 = k4;
            let k2 = k4 << 1;
            let k3 = k2 + k1;
            k4 = k2 << 1;
            let mut fi = 0;
            let mut gi = fi + kx;
            loop {
                let f1 = fz[fi] - fz[fi + k1];
                let f0 = fz[fi] + fz[fi + k1];
                let f3 = fz[fi + k2] - fz[fi + k3];
                let f2 = fz[fi + k2] + fz[fi + k3];
                fz[fi + k2] = f0 - f2;
                fz[fi] = f0 + f2;
                fz[fi + k3] = f1 - f3;
                fz[fi + k1] = f1 + f3;
                let f1 = fz[gi] - fz[gi + k1];
                let f0 = fz[gi] + fz[gi + k1];
                let f3 = SQRT2_F * fz[gi + k3];
                let f2 = SQRT2_F * fz[gi + k2];
                fz[gi + k2] = f0 - f2;
                fz[gi] = f0 + f2;
                fz[gi + k3] = f1 - f3;
                fz[gi + k1] = f1 + f3;
                gi += k4;
                fi += k4;
                if fi >= n {
                    break;
                }
            }
            let mut c1 = COSTAB[tri];
            let mut s1 = COSTAB[tri + 1];
            for i in 1..kx {
                let c2 = 1.0 - (2.0 * s1) * s1;
                let s2 = (2.0 * s1) * c1;
                let mut fi = i;
                let mut gi = k1 - i;
                loop {
                    let b = s2 * fz[fi + k1] - c2 * fz[gi + k1];
                    let a = c2 * fz[fi + k1] + s2 * fz[gi + k1];
                    let f1 = fz[fi] - a;
                    let f0 = fz[fi] + a;
                    let g1 = fz[gi] - b;
                    let g0 = fz[gi] + b;
                    let b = s2 * fz[fi + k3] - c2 * fz[gi + k3];
                    let a = c2 * fz[fi + k3] + s2 * fz[gi + k3];
                    let f3 = fz[fi + k2] - a;
                    let f2 = fz[fi + k2] + a;
                    let g3 = fz[gi + k2] - b;
                    let g2 = fz[gi + k2] + b;
                    let b = s1 * f2 - c1 * g3;
                    let a = c1 * f2 + s1 * g3;
                    fz[fi + k2] = f0 - a;
                    fz[fi] = f0 + a;
                    fz[gi + k3] = g1 - b;
                    fz[gi + k1] = g1 + b;
                    let b = c1 * g2 - s1 * f3;
                    let a = s1 * g2 + c1 * f3;
                    fz[gi + k2] = g0 - a;
                    fz[gi] = g0 + a;
                    fz[fi + k3] = f1 - b;
                    fz[fi + k1] = f1 + b;
                    gi += k4;
                    fi += k4;
                    if fi >= n {
                        break;
                    }
                }
                let c2 = c1;
                c1 = c2 * COSTAB[tri] - s1 * COSTAB[tri + 1];
                s1 = c2 * COSTAB[tri + 1] + s1 * COSTAB[tri];
            }
            tri += 2;
            if k4 >= n {
                break;
            }
        }
    }

    /// The decisions of `setup_fft()` for a unit with SSE: the vector
    /// routines for MPEG-1 with two channels only, `gogo2_fht_SSE` always,
    /// and the windows permuted exactly when the vector routines are set.
    #[test]
    fn setup_with_sse() {
        for (mode_gr, channels_out) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
            for unit in [SSE_UNIT, SSE_UNIT | MU_T_SSE2] {
                let ro = ro_for(mode_gr, channels_out, STEREO, unit);
                let fns = &ro.fns.fft;
                assert_eq!(fns.vector4.is_some(), mode_gr == 2 && channels_out == 2);
                assert!(std::ptr::fn_addr_eq(
                    fns.fht,
                    sse::gogo2_fht_sse as fn(&mut [f32])
                ));
                let natural = (0..BLKSIZE).all(|i| ro.window[i] == window_long(i));
                assert_eq!(natural, fns.vector4.is_none());
                if fns.vector4.is_some() {
                    // The first group is the one of rv_tbl[127] = 0xfe.
                    assert_eq!(ro.window[0], window_long(0xfe));
                    assert_eq!(ro.window[3], window_long(0xfe + 0x201));
                    assert_eq!(ro.window_s[0], window_short(0x3e));
                    assert_eq!(ro.window_s[1], window_short(0x7f - 0x3e));
                    let mut sorted = ro.window.0;
                    sorted.sort_by(f32::total_cmp);
                    let mut expected: Vec<f32> = (0..BLKSIZE).map(window_long).collect();
                    expected.sort_by(f32::total_cmp);
                    assert_eq!(sorted.as_slice(), expected.as_slice());
                }
            }
        }
    }

    /// The whole FFT stage with the vector routines gives, for each of the
    /// four channels, what the portable stage gives with a transform whose
    /// `SQRT2` products are single precision: de-interleaved in plain
    /// stereo, and left interleaved in joint stereo.
    #[test]
    fn vector4_stage_matches_portable_stage() {
        if !have_sse() {
            return;
        }
        let mut rng = Rng(0x2545_f491);
        for round in 0..4 {
            let mut reference = ThreadData::new(0, 0);
            for s in reference.mfbuf.iter_mut() {
                *s = rng.sample();
            }
            let mut ro = ro_for(2, 2, STEREO, MU_T_FPU);
            ro.fns.fft.fht = fht_float_sqrt2;
            Frame::fft(&ro, &mut reference);

            let mut tl = ThreadData::new(0, 0);
            tl.mfbuf.0 = reference.mfbuf.0;
            let ro = ro_for(2, 2, STEREO, SSE_UNIT);
            Frame::fft(&ro, &mut tl);
            assert_f32_bits_eq(
                &format!("round {round}: wsamp_L"),
                &tl.wsamp_l.0,
                &reference.wsamp_l.0,
            );
            assert_f32_bits_eq(
                &format!("round {round}: wsamp_S"),
                &tl.wsamp_s.0,
                &reference.wsamp_s.0,
            );

            let mut tl = ThreadData::new(0, 0);
            tl.mfbuf.0 = reference.mfbuf.0;
            let ro = ro_for(2, 2, JOINT_STEREO, SSE_UNIT);
            Frame::fft(&ro, &mut tl);
            for c in 0..4 {
                for i in 0..BLKSIZE {
                    assert_eq!(
                        tl.wsamp_l[i * 4 + c].to_bits(),
                        reference.wsamp_l[c * BLKSIZE + i].to_bits(),
                        "round {round}: long, channel {c}, value {i}"
                    );
                }
                for i in 0..3 * BLKSIZE_S {
                    assert_eq!(
                        tl.wsamp_s[i * 4 + c].to_bits(),
                        reference.wsamp_s[c * 3 * BLKSIZE_S + i].to_bits(),
                        "round {round}: short, channel {c}, value {i}"
                    );
                }
            }
        }
    }

    /// `fft_prepare` interleaves the four inputs, and stores zeros where
    /// upstream's count makes the fourth one run past the buffer.
    #[test]
    fn fft_prepare_interleaves() {
        if !have_sse() {
            return;
        }
        let src: Vec<f32> = (0..2 * 4 * 576).map(|i| i as f32).collect();
        let mut dest = vec![-1.0f32; FFT_PREPARE_COUNT * 4 + 8];
        sse::fft_prepare_sse(&mut dest, &src, FFT_PREPARE_COUNT);
        for i in 0..FFT_PREPARE_COUNT {
            let fourth = if i + 5 * 576 < src.len() {
                (i + 5 * 576) as f32
            } else {
                0.0
            };
            let want = [i as f32, (i + 4 * 576) as f32, (i + 576) as f32, fourth];
            assert_eq!(dest[i * 4..i * 4 + 4], want, "sample {i}");
        }
        assert_eq!(dest[FFT_PREPARE_COUNT * 4..], [-1.0; 8]);
    }

    /// `psy_prepare` against its formula in scalar code, and the sign of a
    /// zero side value.
    #[test]
    fn psy_prepare_matches_its_formula() {
        if !have_sse() {
            return;
        }
        let rsq2 = (SQRT2 * 0.5) as f32;
        let mut rng = Rng(0x9e37_79b9);
        let mut src = vec![0.0f32; BLKSIZE * 4];
        for i in 0..src.len() {
            let mut s = rng.sample() * 1.5;
            // L == R now and then, also as zeros of either sign
            if i % 2 == 1 && rng.next().is_multiple_of(5) {
                s = src[i - 1];
            }
            if rng.next().is_multiple_of(61) {
                s = -0.0;
            }
            src[i] = s;
        }
        for offset in [0, 2] {
            let mut dest = vec![f32::NAN; BLKSIZE * 4];
            sse::psy_prepare_sse(&mut dest, &src[offset..], BLKSIZE - 1);
            let count = (BLKSIZE - 1) / 4 * 4;
            let mut negative_zeros = 0;
            for j in 0..count {
                let l = src[offset + j * 4];
                let r = src[offset + j * 4 + 1];
                let want = [l, r, (l + r) * rsq2, (r + (-l)) * (-rsq2)];
                for (k, w) in want.iter().enumerate() {
                    assert_eq!(dest[j * 4 + k].to_bits(), w.to_bits(), "{j} {k}");
                }
                // The value of C's formula, apart from the sign of zero.
                assert_eq!(dest[j * 4 + 3], (l - r) * rsq2);
                if l == r && !(l.to_bits() == 0 && r.to_bits() != 0) {
                    assert_eq!(dest[j * 4 + 3].to_bits(), (-0.0f32).to_bits());
                    negative_zeros += 1;
                }
            }
            assert!(negative_zeros > 50);
            // a count that is not a multiple of 4 is rounded down
            assert!(dest[count * 4..].iter().all(|v| v.is_nan()));
        }
    }

    /// `gogo2_fht_SSE` computes the transform of `gogo2_fht_C` up to
    /// rounding.
    #[test]
    fn gogo2_fht_sse_is_close_to_c() {
        if !have_sse() {
            return;
        }
        let mut rng = Rng(0xcafe_babe);
        // the C version takes powers of 4 only
        for n in [64, BLKSIZE_S, BLKSIZE] {
            for _ in 0..4 {
                let input: Vec<f32> = (0..n).map(|_| rng.sample()).collect();
                let mut c = input.clone();
                gogo2_fht_c(&mut c);
                let mut s = input.clone();
                sse::gogo2_fht_sse(&mut s);
                let scale = c.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for i in 0..n {
                    assert!(
                        (c[i] - s[i]).abs() <= scale * 2e-5,
                        "n {n}, value {i}: C {} SSE {}",
                        c[i],
                        s[i]
                    );
                }
            }
        }
    }
}

/// Tests of the AVX2 and AVX-512 routines against the portable code, whose
/// bits they have to give, and the timings of all versions. A version the
/// CPU cannot run is skipped.
#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod avx_tests {
    use std::hint::black_box;
    use std::time::Instant;

    use super::sse_tests::{Rng, ro_for};
    use super::*;
    use crate::api::{
        MU_T_AVX512BW, MU_T_AVX512DQ, MU_T_AVX512F, MU_T_AVX512VL, MU_T_FPU, MU_T_MMX, MU_T_SSE2,
    };
    use crate::encoder::Frame;
    use crate::state::{JOINT_STEREO, STEREO, ThreadData};
    use crate::testdump::assert_f32_bits_eq;

    type Fht = fn(&mut [f32]);

    const SSE2_UNIT: u32 = MU_T_FPU | MU_T_MMX | MU_T_SSE | MU_T_SSE2;
    const AVX2_UNIT: u32 = SSE2_UNIT | MU_T_AVX2;
    const AVX512_UNIT: u32 = AVX2_UNIT | MU_T_AVX512F;

    fn have_avx2() -> bool {
        is_x86_feature_detected!("avx2")
    }

    fn have_avx512() -> bool {
        have_avx2() && is_x86_feature_detected!("avx512f")
    }

    /// The units of the versions this CPU can run, the scalar one first.
    fn units() -> Vec<(&'static str, u32)> {
        let mut units = vec![("scalar", MU_T_FPU)];
        if is_x86_feature_detected!("sse2") {
            units.push(("SSE", SSE2_UNIT));
        }
        if have_avx2() {
            units.push(("AVX2", AVX2_UNIT));
        }
        if have_avx512() {
            units.push(("AVX-512", AVX512_UNIT));
        }
        units
    }

    /// The vector routines that `setup_fft()` chooses for each unit but the
    /// scalar one.
    fn vector4_versions() -> Vec<(&'static str, Ro)> {
        units()
            .into_iter()
            .skip(1)
            .map(|(name, unit)| (name, ro_for(2, 2, STEREO, unit)))
            .collect()
    }

    /// Inputs of `n` floats: samples, and values that show a difference in
    /// the sign of a zero, in a product rounded twice, or in the handling
    /// of very small and very large numbers.
    fn inputs(rng: &mut Rng, n: usize) -> Vec<(&'static str, Vec<f32>)> {
        vec![
            ("samples", (0..n).map(|_| rng.sample()).collect()),
            (
                "fractions",
                (0..n).map(|_| rng.sample() * 1.234_567e-3).collect(),
            ),
            (
                "sparse",
                (0..n)
                    .map(|_| {
                        if rng.next().is_multiple_of(7) {
                            rng.sample()
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            ),
            ("zeros", vec![0.0; n]),
            (
                "signed zeros",
                (0..n)
                    .map(|_| if rng.next() & 1 == 0 { 0.0 } else { -0.0 })
                    .collect(),
            ),
            ("large", (0..n).map(|_| rng.sample() * 1e20).collect()),
            ("tiny", (0..n).map(|_| rng.sample() * 1e-42).collect()),
        ]
    }

    /// The decisions of `setup_fft()` for the units with rgogo's own bits:
    /// the widest version, AVX-512 only with every bit its routines name.
    #[test]
    fn setup_picks_the_widest() {
        let fht = |unit| ro_for(1, 2, STEREO, unit).fns.fft.fht;
        let is = |f: fn(&mut [f32]), g: fn(&mut [f32])| std::ptr::fn_addr_eq(f, g);
        assert!(is(fht(SSE2_UNIT), sse::gogo2_fht_sse));
        assert!(is(fht(AVX2_UNIT), avx::gogo2_fht_avx2));
        assert!(is(fht(AVX512_UNIT), avx::gogo2_fht_avx512));
        let others = MU_T_AVX512VL | MU_T_AVX512BW | MU_T_AVX512DQ;
        assert!(is(fht(AVX512_UNIT | others), avx::gogo2_fht_avx512));
        // without avx512f, the other subsets are of no use
        assert!(is(fht(AVX2_UNIT | others), avx::gogo2_fht_avx2));

        let widest: [(u32, Fht); 4] = [
            (SSE2_UNIT, sse::fht_vector4_sse),
            (AVX2_UNIT, avx::fht_vector4_avx2),
            (AVX2_UNIT | others, avx::fht_vector4_avx2),
            (AVX512_UNIT, avx::fht_vector4_avx512),
        ];
        for (mode_gr, channels_out) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
            for (unit, wide) in widest {
                let ro = ro_for(mode_gr, channels_out, STEREO, unit);
                let v4 = ro.fns.fft.vector4;
                assert_eq!(v4.is_some(), mode_gr == 2 && channels_out == 2);
                if let Some(v4) = v4 {
                    assert!(is(v4.fht_vector4, wide));
                    // the layout of the SSE routines
                    assert_eq!(ro.window[0], window_long(0xfe));
                }
            }
        }
    }

    /// `fht` of AVX2 and AVX-512 gives the bits of `gogo2_fht_C`, for every
    /// length that takes (16 goes to the C code itself).
    #[test]
    fn fht_matches_scalar() {
        let mut versions: Vec<(&str, Fht)> = Vec::new();
        if have_avx2() {
            versions.push(("AVX2", avx::gogo2_fht_avx2));
        }
        if have_avx512() {
            versions.push(("AVX-512", avx::gogo2_fht_avx512));
        }
        let mut rng = Rng(0x0bad_5eed);
        for n in [16, 64, BLKSIZE_S, BLKSIZE] {
            for _ in 0..3 {
                for (kind, input) in inputs(&mut rng, n) {
                    let mut want = input.clone();
                    gogo2_fht_c(&mut want);
                    for (name, fht) in &versions {
                        let mut got = input.clone();
                        fht(&mut got);
                        assert_f32_bits_eq(&format!("{name}, n {n}, {kind}"), &got, &want);
                    }
                }
            }
        }
    }

    /// `fht_vector4` of AVX2 and AVX-512 gives, in each channel, the bits
    /// of `gogo2_fht_C`.
    #[test]
    fn fht_vector4_matches_scalar() {
        let mut rng = Rng(0x5eed_cafe);
        for n in [16, 64, BLKSIZE_S, BLKSIZE] {
            for (kind, input) in inputs(&mut rng, n * 4) {
                let mut want = input.clone();
                for c in 0..4 {
                    let mut channel: Vec<f32> = (0..n).map(|i| input[i * 4 + c]).collect();
                    gogo2_fht_c(&mut channel);
                    for (i, v) in channel.into_iter().enumerate() {
                        want[i * 4 + c] = v;
                    }
                }
                for (name, ro) in vector4_versions().into_iter().skip(1) {
                    let mut got = input.clone();
                    (ro.fns.fft.vector4.unwrap().fht_vector4)(&mut got);
                    assert_f32_bits_eq(&format!("{name}, n {n}, {kind}"), &got, &want);
                }
            }
        }
    }

    /// The whole FFT stage with the vector routines of AVX2 and AVX-512
    /// gives the bits of the scalar stage: de-interleaved in plain stereo,
    /// and left interleaved in joint stereo.
    #[test]
    fn vector4_stage_matches_scalar_stage() {
        let mut rng = Rng(0x2545_f491);
        for round in 0..4 {
            let mut reference = ThreadData::new(0, 0);
            for s in reference.mfbuf.iter_mut() {
                *s = rng.sample();
            }
            let ro = ro_for(2, 2, STEREO, MU_T_FPU);
            Frame::fft(&ro, &mut reference);

            for (name, unit) in units().into_iter().skip(2) {
                let mut tl = ThreadData::new(0, 0);
                tl.mfbuf.0 = reference.mfbuf.0;
                let ro = ro_for(2, 2, STEREO, unit);
                Frame::fft(&ro, &mut tl);
                assert_f32_bits_eq(
                    &format!("{name}, round {round}: wsamp_L"),
                    &tl.wsamp_l.0,
                    &reference.wsamp_l.0,
                );
                assert_f32_bits_eq(
                    &format!("{name}, round {round}: wsamp_S"),
                    &tl.wsamp_s.0,
                    &reference.wsamp_s.0,
                );

                let mut tl = ThreadData::new(0, 0);
                tl.mfbuf.0 = reference.mfbuf.0;
                let ro = ro_for(2, 2, JOINT_STEREO, unit);
                Frame::fft(&ro, &mut tl);
                for c in 0..4 {
                    for i in 0..BLKSIZE {
                        assert_eq!(
                            tl.wsamp_l[i * 4 + c].to_bits(),
                            reference.wsamp_l[c * BLKSIZE + i].to_bits(),
                            "{name}, round {round}: long, channel {c}, value {i}"
                        );
                    }
                    for i in 0..3 * BLKSIZE_S {
                        assert_eq!(
                            tl.wsamp_s[i * 4 + c].to_bits(),
                            reference.wsamp_s[c * 3 * BLKSIZE_S + i].to_bits(),
                            "{name}, round {round}: short, channel {c}, value {i}"
                        );
                    }
                }
            }
        }
    }

    /// `fft_prepare` of AVX2 and AVX-512 copies the same values to the same
    /// places as the scalar loop, with zeros where the fourth input is past
    /// the buffer, and touches nothing behind `count` samples.
    #[test]
    fn fft_prepare_matches_scalar() {
        // tl->mfbuf, and a buffer that holds the fourth input to its end
        for len in [2 * 4 * 576, 2 * 4 * 576 + 200] {
            let src: Vec<f32> = (0..len).map(|i| i as f32).collect();
            for count in [0, 4, 8, 12, 16, 20, 36, 1724, 1732, 1900, FFT_PREPARE_COUNT] {
                let mut want = vec![-1.0f32; FFT_PREPARE_COUNT * 4 + 8];
                for i in 0..count {
                    want[i * 4] = src[i];
                    want[i * 4 + 1] = src[i + 4 * 576];
                    want[i * 4 + 2] = src[i + 576];
                    want[i * 4 + 3] = src.get(i + 5 * 576).copied().unwrap_or(0.0);
                }
                for (name, ro) in vector4_versions() {
                    let mut got = vec![-1.0f32; FFT_PREPARE_COUNT * 4 + 8];
                    (ro.fns.fft.vector4.unwrap().fft_prepare)(&mut got, &src, count);
                    assert_f32_bits_eq(&format!("{name}, {len}, count {count}"), &got, &want);
                }
            }
        }
    }

    /// `psy_prepare` of AVX2 and AVX-512 gives the bits of the scalar loop
    /// of `inner_psy_chn4()`, also where L equals R, for a source that ends
    /// with its last L and R.
    #[test]
    fn psy_prepare_matches_scalar() {
        let rsq2 = (SQRT2 * 0.5) as f32;
        let mut rng = Rng(0x9e37_79b9);
        let mut wsamp = vec![0.0f32; BLKSIZE * 4];
        for i in 0..wsamp.len() {
            let mut s = rng.sample() * 1.5;
            if i % 2 == 1 && rng.next().is_multiple_of(5) {
                s = wsamp[i - 1];
            }
            if rng.next().is_multiple_of(61) {
                s = -0.0;
            }
            wsamp[i] = s;
        }
        for offset in [0, 2] {
            for count in [4, 8, 12, 16, 20, 36, 3 * BLKSIZE_S, BLKSIZE - 1, BLKSIZE] {
                let src = &wsamp[offset..];
                let values = count / 4 * 4;
                let mut want = vec![f32::NAN; BLKSIZE * 4];
                for j in 0..values {
                    let (l, r) = (src[j * 4], src[j * 4 + 1]);
                    want[j * 4] = l;
                    want[j * 4 + 1] = r;
                    want[j * 4 + 2] = (l + r) * rsq2;
                    want[j * 4 + 3] = (l - r) * rsq2;
                }
                for (name, ro) in vector4_versions().into_iter().skip(1) {
                    let mut got = vec![f32::NAN; BLKSIZE * 4];
                    (ro.fns.fft.vector4.unwrap().psy_prepare)(&mut got, src, count);
                    assert_f32_bits_eq(
                        &format!("{name}, offset {offset}, count {count}"),
                        &got,
                        &want,
                    );
                }
            }
        }
    }

    /// The least time of a call of `f` in ns, over several runs of as many
    /// calls as take about 5 ms.
    fn ns_per_call(mut f: impl FnMut()) -> f64 {
        let start = Instant::now();
        let mut calls = 0u32;
        while start.elapsed().as_micros() < 5000 {
            f();
            calls += 1;
        }
        let mut best = f64::INFINITY;
        for _ in 0..15 {
            let start = Instant::now();
            for _ in 0..calls {
                f();
            }
            best = best.min(start.elapsed().as_nanos() as f64 / calls as f64);
        }
        best
    }

    /// `fht`, in place on a fresh copy of the input each time; the time of
    /// the copy is taken off.
    #[test]
    #[ignore]
    fn bench_fht() {
        let mut versions: Vec<(&str, Fht)> = vec![("scalar", gogo2_fht_c)];
        if is_x86_feature_detected!("sse") {
            versions.push(("SSE", sse::gogo2_fht_sse));
        }
        if have_avx2() {
            versions.push(("AVX2", avx::gogo2_fht_avx2));
        }
        if have_avx512() {
            versions.push(("AVX-512", avx::gogo2_fht_avx512));
        }
        let mut rng = Rng(0x1234_5678);
        for n in [BLKSIZE, BLKSIZE_S] {
            let input: Vec<f32> = (0..n).map(|_| rng.sample()).collect();
            let mut buf = input.clone();
            let copy = ns_per_call(|| {
                buf.copy_from_slice(black_box(&input));
                black_box(&mut buf);
            });
            println!("fht, n = {n}: ns per call");
            for (name, fht) in &versions {
                let ns = ns_per_call(|| {
                    buf.copy_from_slice(black_box(&input));
                    fht(black_box(&mut buf));
                });
                println!("  {name:8} {:8.0}", ns - copy);
            }
        }
    }

    /// `fht_vector4`; the scalar entry is four calls of `gogo2_fht_C`, one
    /// for each channel.
    #[test]
    #[ignore]
    fn bench_fht_vector4() {
        fn four_scalar(fz: &mut [f32]) {
            let n = fz.len() / 4;
            for channel in fz.chunks_exact_mut(n) {
                gogo2_fht_c(channel);
            }
        }
        let mut versions: Vec<(&str, Fht)> = vec![("scalar", four_scalar)];
        for (name, ro) in vector4_versions() {
            versions.push((name, ro.fns.fft.vector4.unwrap().fht_vector4));
        }
        let mut rng = Rng(0x1234_5678);
        for n in [BLKSIZE, BLKSIZE_S] {
            let input: Vec<f32> = (0..n * 4).map(|_| rng.sample()).collect();
            let mut buf = input.clone();
            let copy = ns_per_call(|| {
                buf.copy_from_slice(black_box(&input));
                black_box(&mut buf);
            });
            println!("fht_vector4, n = {n}: ns per call");
            for (name, fht) in &versions {
                let ns = ns_per_call(|| {
                    buf.copy_from_slice(black_box(&input));
                    fht(black_box(&mut buf));
                });
                println!("  {name:8} {:8.0}", ns - copy);
            }
        }
    }

    /// A frame's worth of samples, and the work area `fft_prepare` makes of
    /// them.
    fn frame_input() -> (Box<ThreadData>, Vec<f32>) {
        let mut rng = Rng(0x1234_5678);
        let mut tl = ThreadData::new(0, 0);
        for s in tl.mfbuf.iter_mut() {
            *s = rng.sample();
        }
        let mut work = vec![0.0f32; 576 * 4 * 4];
        sse::fft_prepare_sse(&mut work, &tl.mfbuf.0, FFT_PREPARE_COUNT);
        (tl, work)
    }

    /// `fft_long_vector4` and `fft_short_vector4`; the scalar entries are
    /// `fft_long` and `fft_short` for both granules of two channels.
    #[test]
    #[ignore]
    fn bench_fft_long_and_short_vector4() {
        let (mut tl, work) = frame_input();
        let scalar = ro_for(2, 2, STEREO, MU_T_FPU);
        let mut dest = vec![0.0f32; BLKSIZE * 4];

        println!("fft_long_vector4: ns per call");
        let ns = ns_per_call(|| {
            let mfbuf = black_box(&tl.mfbuf.0);
            let wsamp = &mut tl.wsamp_l.0;
            gogo2_fft_long_c(&scalar, &mut wsamp[..2 * BLKSIZE], mfbuf);
            gogo2_fft_long_c(&scalar, &mut wsamp[2 * BLKSIZE..], &mfbuf[576..]);
        });
        println!("  {:8} {ns:8.0}", "scalar");
        for (name, ro) in vector4_versions() {
            let f = ro.fns.fft.vector4.unwrap().fft_long_vector4;
            let ns = ns_per_call(|| f(&ro, black_box(&mut dest), black_box(&work)));
            println!("  {name:8} {ns:8.0}");
        }

        println!("fft_short_vector4: ns per call");
        let ns = ns_per_call(|| {
            let mfbuf = black_box(&tl.mfbuf.0);
            let wsamp = &mut tl.wsamp_s.0;
            gogo2_fft_short_c(&scalar, &mut wsamp[..6 * BLKSIZE_S], mfbuf);
            gogo2_fft_short_c(&scalar, &mut wsamp[6 * BLKSIZE_S..], &mfbuf[576..]);
        });
        println!("  {:8} {ns:8.0}", "scalar");
        for (name, ro) in vector4_versions() {
            let f = ro.fns.fft.vector4.unwrap().fft_short_vector4;
            let ns = ns_per_call(|| f(&ro, black_box(&mut dest), black_box(&work)));
            println!("  {name:8} {ns:8.0}");
        }
    }

    /// `fft_prepare` with the count of the encoder; the scalar entry is
    /// the same copy as a loop.
    #[test]
    #[ignore]
    fn bench_fft_prepare() {
        let (tl, mut work) = frame_input();
        println!("fft_prepare: ns per call");
        let ns = ns_per_call(|| {
            let src = black_box(&tl.mfbuf.0);
            for (i, d) in work[..FFT_PREPARE_COUNT * 4]
                .chunks_exact_mut(4)
                .enumerate()
            {
                d[0] = src[i];
                d[1] = src[i + 4 * 576];
                d[2] = src[i + 576];
                d[3] = src.get(i + 5 * 576).copied().unwrap_or(0.0);
            }
            black_box(&mut work);
        });
        println!("  {:8} {ns:8.0}", "scalar");
        for (name, ro) in vector4_versions() {
            let f = ro.fns.fft.vector4.unwrap().fft_prepare;
            let ns = ns_per_call(|| {
                f(
                    black_box(&mut work),
                    black_box(&tl.mfbuf.0),
                    FFT_PREPARE_COUNT,
                )
            });
            println!("  {name:8} {ns:8.0}");
        }
    }

    /// `psy_prepare` of the long and of the short FFTs of the second
    /// granule; the scalar entry is the loop of `inner_psy_chn4()` on
    /// results that are not interleaved.
    #[test]
    #[ignore]
    fn bench_psy_prepare() {
        let rsq2 = (SQRT2 * 0.5) as f32;
        let mut rng = Rng(0x1234_5678);
        let wsamp: Vec<f32> = (0..BLKSIZE * 4).map(|_| rng.sample() * 100.0).collect();
        let mut dest = vec![0.0f32; BLKSIZE * 4];
        for count in [BLKSIZE, 3 * BLKSIZE_S] {
            println!("psy_prepare, count = {count}: ns per call");
            let ns = ns_per_call(|| {
                let src = black_box(&wsamp);
                let (left, right) = (&src[2 * BLKSIZE..], &src[3 * BLKSIZE..]);
                for (j, d) in dest[..count * 4].chunks_exact_mut(4).enumerate() {
                    let (l, r) = (left[j], right[j]);
                    d[0] = l;
                    d[1] = r;
                    d[2] = (l + r) * rsq2;
                    d[3] = (l - r) * rsq2;
                }
                black_box(&mut dest);
            });
            println!("  {:8} {ns:8.0}", "scalar");
            for (name, ro) in vector4_versions() {
                let f = ro.fns.fft.vector4.unwrap().psy_prepare;
                let ns = ns_per_call(|| f(black_box(&mut dest), black_box(&wsamp[2..]), count));
                println!("  {name:8} {ns:8.0}");
            }
        }
    }

    /// The whole FFT stage of a frame, `Frame::fft()`, for each unit: with
    /// the vector routines in plain and in joint stereo, and with `fht`
    /// alone for one channel.
    #[test]
    #[ignore]
    fn bench_fft_stage() {
        let (mut tl, _) = frame_input();
        for (what, channels_out, mode) in [
            ("two channels, plain stereo", 2, STEREO),
            ("two channels, joint stereo", 2, JOINT_STEREO),
            ("one channel", 1, STEREO),
        ] {
            println!("FFT stage, MPEG-1, {what}: ns per frame");
            for (name, unit) in units() {
                let ro = ro_for(2, channels_out, mode, unit);
                let ns = ns_per_call(|| Frame::fft(black_box(&ro), black_box(&mut tl)));
                println!("  {name:8} {ns:8.0}");
            }
        }
    }
}
