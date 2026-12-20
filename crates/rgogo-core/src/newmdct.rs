/*
 *	MP3 window subband -> subband filtering -> mdct routine
 *
 *	Copyright (c) 1999 Takehiro TOMINAGA
 *	Copyright (c) 2001,2002,2003 gogo-developer
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.	 See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Ported to Rust by Kei Ishida in 2026.
 */
/*
 *         Special Thanks to Patrick De Smet for your advices.
 */

//! Ported from `engine/newmdct.c`; the table `enwindow` comes from
//! `engine/i386/sbandtbl.nas`.

// The tables keep upstream's digits. Upstream writes them as `double`
// literals stored in `float` arrays, so they are rounded twice; `as f32` on an
// `f64` literal does the same.
#![allow(clippy::excessive_precision)]

use crate::api::{MU_T_AVX2, MU_T_AVX512F, MU_T_SSE, MU_T_SSE2};
use crate::state::{Aligned, NORM_TYPE, Ro, SHORT_TYPE};

/*
 * The constant below is ported from engine/common.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `SQRT2` of common.h (1.4142135623730950488); a `double` constant in C,
/// the same double as this one.
const SQRT2: f64 = std::f64::consts::SQRT_2;

const fn bits_to_f32<const N: usize>(bits: [u32; N]) -> [f32; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    while i < N {
        out[i] = f32::from_bits(bits[i]);
        i += 1;
    }
    out
}

/*
 * The table below is ported from engine/i386/sbandtbl.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2002 k.sakai
 *       Copyright (c) 2002,2003 gogo-developer
 *
 *   with this signature on the table enwindow:
 *
 *       2002/5/18   1st version by k.sakai from the gcc output
 */

/// `enwindow`. On x86 upstream does not compile the table of newmdct.c: the C
/// code reads the one in sbandtbl.nas, which holds the bit patterns "from the
/// gcc output". They are kept as bit patterns here.
pub static ENWINDOW: Aligned<[f32; 288]> = Aligned(bits_to_f32([
    0xbe17cf79, 0xbe1e6103, 0xbe2490df, 0xbe2a5b3d, 0xbe2fbc8b, 0xbe34b178, 0xbeb936f4, 0xbebd4a37,
    0xbec0e8bb, 0xbec41047, 0xbf150f2e, 0xbf16b639, 0xbf4a8fe6, 0xbf4bcadf, 0xbf7fb10f, 0x4625d336,
    0x42013b8a, 0x42094c2c, 0x42109690, 0x421701b1, 0x421c764b, 0x4220e00b, 0x42242d5d, 0x422592a7,
    0x42267a5b, 0x42249b49, 0x42216cf2, 0x421cefea, 0x42159324, 0x420cedc9, 0x42024098, 0x45a5b144,
    0x439433a4, 0x4396e744, 0x43980f20, 0x4397816a, 0x43952bb1, 0x4390ffc5, 0x438ac5ee, 0x4382a594,
    0x43710de3, 0x43587a12, 0x433c3362, 0x431bc2ce, 0x42ef6623, 0x42a009df, 0x4213d55e, 0x446871af,
    0x445cc89b, 0x444c6660, 0x44372f8c, 0x441cfe62, 0x43fbc351, 0x43b3a94b, 0x4343a37b, 0x414ef7b6,
    0xc33bf258, 0xc3cb1417, 0xc4201153, 0xc45e4ff4, 0xc48fe310, 0xc4b200ae, 0xc4d5426a, 0x44363345,
    0x462da7ca, 0x4634d72f, 0x463b5671, 0x46411b0e, 0x46461e5c, 0x464a5909, 0x464dc5c1, 0x46506087,
    0x46522841, 0x46531c8c, 0x46533cdc, 0x46528de2, 0x465111c9, 0x464ecf2d, 0x464bcd26, 0x43900c80,
    0x448428af, 0x4493a811, 0x44a28065, 0x44b088e5, 0x44bd92a1, 0x44c9833f, 0x44d43496, 0x44dd9047,
    0x44e584ed, 0x44ebf9d8, 0x44f0f346, 0x44f461b6, 0x44f64ca6, 0x44f6b9bb, 0x44f5ac42, 0x4281d5b4,
    0x4398dec0, 0x43a0cc75, 0x43a7a478, 0x43ad5ff6, 0x43b1fe17, 0x43b56ce3, 0x43b7b476, 0x43b8e1f7,
    0x43b8bed5, 0x43b7a6b9, 0x43b568ee, 0x43b238f9, 0x43ae0282, 0x43a8fed5, 0x43a33746, 0x41f10002,
    0x41f69b81, 0x41f9db2e, 0x41fbe7c1, 0x41fcc94b, 0x41fb2974, 0x41f85e0c, 0x41f474d0, 0x41ee02b6,
    0x41e803c9, 0x41e116f7, 0x41d7c026, 0x41cf28dd, 0x41c5da16, 0x41ba5033, 0x41b16670, 0x40833f22,
    0x40769cc7, 0x406d7c44, 0x4057ed95, 0x404a3b34, 0x403aa6a5, 0x40349f49, 0x402203a9, 0x4019bf99,
    0x40049310, 0x3ff4fa0b, 0x3fdf8970, 0x3fc8e57c, 0x3fb1481c, 0x3fb25bc5, 0x3f996cfb, 0x46481331,
    0x426db74d, 0x42569a92, 0x423cedd1, 0x422250ad, 0x4207304d, 0x41d7e931, 0x41a08fad, 0x4154e071,
    0x40d8f269, 0x3ec41047, 0xc0b40c58, 0xc132e939, 0xc1835f0c, 0xc1a8cc20, 0xc1caf851, 0x44f331a7,
    0x443165c2, 0x442b0ab7, 0x44232f2e, 0x441a0ab2, 0x440fb93e, 0x44047994, 0x43f0c044, 0x43d747e2,
    0x43bce36e, 0x43a1ed45, 0x4386a69d, 0x4356cf10, 0x43210ce0, 0x42d8f78b, 0x426623e7, 0x439cb656,
    0x45a50f4a, 0x45a34488, 0x45a06350, 0x459c7eaa, 0x4597a9e1, 0x4591fafa, 0x458b87c3, 0x45846874,
    0x4579662f, 0x4569025b, 0x4557d62f, 0x454612a0, 0x4533e551, 0x45217b36, 0x450f06b4, 0x41a669aa,
    0xc5b62d52, 0xc5c6f323, 0xc5d7e8b2, 0xc5e8f053, 0xc5f9ec90, 0xc6055f99, 0xc60da57a, 0xc615b7ba,
    0xc61d86d6, 0xc62504ef, 0xc62c2095, 0xc632cd49, 0xc638fbf7, 0xc63e9ee8, 0xc643aab3, 0x44f964fb,
    0xc44c6847, 0xc4633e81, 0xc47a7ff0, 0xc488f979, 0xc494b866, 0xc4a052e0, 0xc4abb41c, 0xc4b6b620,
    0xc4c13e51, 0xc4cb267c, 0xc4d45506, 0xc4dca515, 0xc4e3ff8c, 0xc4ea48e6, 0xc4ef5ae2, 0x41100370,
    0xc299d549, 0xc2b3a950, 0xc2cf3e64, 0xc2ec7cfd, 0xc305a4fd, 0xc31595e6, 0xc3262a82, 0xc3372099,
    0xc3486055, 0xc359a010, 0xc36ac410, 0xc37bb068, 0xc386248b, 0xc38e1f94, 0xc395a197, 0xc1e99e11,
    0xc0930442, 0xc0ad2a2b, 0xc0c35b79, 0xc0da30e7, 0xc0f70c82, 0xc10a4bc1, 0xc1195388, 0xc12b7cf8,
    0xc13dd4eb, 0xc1503f36, 0xc1629dc1, 0xc177f601, 0xc18689b8, 0xc190e8da, 0xc19b0642, 0x0,
    0x3f68065e, 0x3f521801, 0x3f3ddccf, 0x3f2b0dc1, 0x3f1970c4, 0x3f08d5b9, 0x3ef22870, 0x3ed413cd,
    0x3eb73250, 0x3e9b5042, 0x3e803fd4, 0x3e4bafaf, 0x3e17e564, 0x3dc9b5dc, 0x3d49393c, 0x0,
    0x3e48bd36, 0x3ec7c5c2, 0x3f14a031, 0x3f43ef15, 0x3f715aea, 0x3f8e39da, 0x3fa26799, 0x3fb504f3,
    0x3fc5e403, 0x3fd4db31, 0x3fe1c598, 0x3fec835e, 0x3ff4fa0b, 0x3ffb14be, 0x3ffec46d, 0x0,
]));

/// `wins[0..3]`.
static WINS: [f32; 3] = [
    1.316524975873958e-01_f64 as f32,
    4.142135623730950e-01_f64 as f32,
    7.673269879789602e-01_f64 as f32,
];

/// `tantab_l` (`wins + 3`).
static TANTAB_L: [f32; 9] = [
    1.091308501069271e+00_f64 as f32,
    1.303225372841206e+00_f64 as f32,
    1.569685577117490e+00_f64 as f32,
    1.920982126971166e+00_f64 as f32,
    2.414213562373094e+00_f64 as f32,
    3.171594802363212e+00_f64 as f32,
    4.510708503662055e+00_f64 as f32,
    7.595754112725146e+00_f64 as f32,
    2.290376554843115e+01_f64 as f32,
];

/// `cx` (`wins + 12`).
static CX: [f32; 8] = [
    0.98480775301220802032_f64 as f32,
    0.64278760968653936292_f64 as f32,
    0.34202014332566882393_f64 as f32,
    0.93969262078590842791_f64 as f32,
    -0.17364817766693030343_f64 as f32,
    -0.76604444311897790243_f64 as f32,
    0.86602540378443870761_f64 as f32,
    0.500000000000000e+00_f64 as f32,
];

/// `ca` (`wins + 20`).
static CA: [f32; 8] = [
    -5.144957554275265e-01_f64 as f32,
    -4.717319685649723e-01_f64 as f32,
    -3.133774542039019e-01_f64 as f32,
    -1.819131996109812e-01_f64 as f32,
    -9.457419252642064e-02_f64 as f32,
    -4.096558288530405e-02_f64 as f32,
    -1.419856857247115e-02_f64 as f32,
    -3.699974673760037e-03_f64 as f32,
];

/// `cs` (`wins + 28`).
static CS: [f32; 8] = [
    8.574929257125442e-01_f64 as f32,
    8.817419973177052e-01_f64 as f32,
    9.496286491027329e-01_f64 as f32,
    9.833145924917901e-01_f64 as f32,
    9.955178160675857e-01_f64 as f32,
    9.991605581781475e-01_f64 as f32,
    9.998991952444470e-01_f64 as f32,
    9.999931550702802e-01_f64 as f32,
];

/// `order`: new IDCT routine written by Takehiro TOMINAGA.
#[rustfmt::skip]
static ORDER: [usize; 32] = [
    0, 1, 16, 17, 8, 9, 24, 25, 4, 5, 20, 21, 12, 13, 28, 29,
    2, 3, 18, 19, 10, 11, 26, 27, 6, 7, 22, 23, 14, 15, 30, 31,
];

/// The index in the sample window handed to the `window_subband_sub*`
/// functions that upstream's pointer `x1` points at.
pub const WINDOW_X1: usize = 286;
/// Length of that window: upstream reads `x1[-286]` ..= `x1[256]`.
pub const WINDOW_LEN: usize = WINDOW_X1 + 257;

/// The function pointers `mdct_long` and `window_subband_sub1` of vfta.h.
#[derive(Clone, Copy)]
pub struct Fns {
    /// `(out, in)`: 18 values each.
    pub mdct_long: fn(&mut [f32; 18], &[f32; 18]),
    /// `(xs, a)`: `xs` is the sample window of [`WINDOW_LEN`] values with
    /// upstream's `x1` at index [`WINDOW_X1`]; `a` receives 64 values.
    pub window_subband_sub1: fn(&[f32], &mut [f32]),
}

impl Fns {
    pub fn scalar() -> Self {
        Self {
            mdct_long: mdct_long_c,
            window_subband_sub1: window_subband_sub1_c,
        }
    }
}

/// Overlapping window on PCM samples: the part of the windowing that the
/// SIMD versions replace. Reads `enwindow[0]` ..= `enwindow[269]`.
///
/// Ported from `window_subband_sub1_C()` in newmdct.c.
pub fn window_subband_sub1_c(xs: &[f32], a: &mut [f32]) {
    let ew = &ENWINDOW.0;
    let (mut s, mut t, mut u, mut v): (f32, f32, f32, f32);

    for i in 0..15 {
        // upstream steps the pointers x1, x2 and wp instead
        let x1 = WINDOW_X1 - i;
        let x2 = WINDOW_X1 - 62 + i;
        let wp = i;
        s = xs[x2 - 224] * ew[wp];
        v = xs[x1 + 256] * ew[wp];
        u = xs[x1 + 224] * ew[wp + 240];
        t = xs[x1 + 224] * ew[wp];
        u += xs[x2 - 192] * ew[wp];
        t -= xs[x2 - 192] * ew[wp + 240];
        s += xs[x2 - 160] * ew[wp + 16];
        v -= xs[x2 - 160] * ew[wp + 240];
        s += xs[x1 + 192] * ew[wp + 240];
        v += xs[x1 + 192] * ew[wp + 16];
        u += xs[x1 + 160] * ew[wp + 224];
        t += xs[x1 + 160] * ew[wp + 16];
        u += xs[x2 - 128] * ew[wp + 16];
        t -= xs[x2 - 128] * ew[wp + 224];
        s += xs[x2 - 96] * ew[wp + 32];
        v -= xs[x2 - 96] * ew[wp + 224];
        s += xs[x1 + 128] * ew[wp + 224];
        v += xs[x1 + 128] * ew[wp + 32];
        u += xs[x1 + 96] * ew[wp + 208];
        t += xs[x1 + 96] * ew[wp + 32];
        u += xs[x2 - 64] * ew[wp + 32];
        t -= xs[x2 - 64] * ew[wp + 208];
        s += xs[x2 - 32] * ew[wp + 48];
        v -= xs[x2 - 32] * ew[wp + 208];
        s += xs[x1 + 64] * ew[wp + 208];
        v += xs[x1 + 64] * ew[wp + 48];
        u += xs[x1 + 32] * ew[wp + 192];
        t += xs[x1 + 32] * ew[wp + 48];
        u += xs[x2] * ew[wp + 48];
        t -= xs[x2] * ew[wp + 192];
        s += xs[x2 + 32] * ew[wp + 64];
        v -= xs[x2 + 32] * ew[wp + 192];
        s += xs[x1] * ew[wp + 192];
        v += xs[x1] * ew[wp + 64];
        u += xs[x1 - 32] * ew[wp + 176];
        t += xs[x1 - 32] * ew[wp + 64];
        u += xs[x2 + 64] * ew[wp + 64];
        t -= xs[x2 + 64] * ew[wp + 176];
        s += xs[x2 + 96] * ew[wp + 80];
        v -= xs[x2 + 96] * ew[wp + 176];
        s += xs[x1 - 64] * ew[wp + 176];
        v += xs[x1 - 64] * ew[wp + 80];
        u += xs[x1 - 96] * ew[wp + 160];
        t += xs[x1 - 96] * ew[wp + 80];
        u += xs[x2 + 128] * ew[wp + 80];
        t -= xs[x2 + 128] * ew[wp + 160];
        s += xs[x2 + 160] * ew[wp + 96];
        v -= xs[x2 + 160] * ew[wp + 160];
        s += xs[x1 - 128] * ew[wp + 160];
        v += xs[x1 - 128] * ew[wp + 96];
        u += xs[x1 - 160] * ew[wp + 144];
        t += xs[x1 - 160] * ew[wp + 96];
        u += xs[x2 + 192] * ew[wp + 96];
        t -= xs[x2 + 192] * ew[wp + 144];
        s += xs[x2 + 224] * ew[wp + 112];
        v -= xs[x2 + 224] * ew[wp + 144];
        s += xs[x1 - 192] * ew[wp + 144];
        v += xs[x1 - 192] * ew[wp + 112];
        u += xs[x1 - 224] * ew[wp + 128];
        t += xs[x1 - 224] * ew[wp + 112];
        u += xs[x2 + 256] * ew[wp + 112];
        t -= xs[x2 + 256] * ew[wp + 128];
        s += xs[x1 - 256] * ew[wp + 128];
        v -= xs[x2 + 288] * ew[wp + 128];
        /*
         * this multiplyer could be removed, but it needs more 256 FLOAT data.
         * thinking about the data cache performance, I think we should not
         * use such a huge table. tt 2000/Oct/25
         */
        s *= ew[wp + 256];
        u *= ew[wp + 256];
        let w1 = t - s;
        let w2 = v - u;
        a[i * 2] = t + s;
        a[i * 2 + 32] = v + u;
        a[i * 2 + 1] = w1 * ew[wp + 272];
        a[i * 2 + 33] = w2 * ew[wp + 272];
    }
}

/// The rest of the windowing, and the 32-point transform of two rows of
/// subband samples: returns sum_j=0^31 a[j]*cos(PI*j*(k+1/2)/32), 0<=k<32.
///
/// Ported from `window_subband_sub2()` in newmdct.c.
fn window_subband_sub2(xs: &[f32], a: &mut [f32]) {
    let ew = &ENWINDOW.0;
    let x1 = WINDOW_X1;
    let (mut s, mut t, mut w, mut x, mut xr): (f32, f32, f32, f32, f32);

    t = xs[x1 - 31] * ew[15];
    w = xs[x1 + 1] * ew[15];
    w += (xs[x1 - 31] - xs[x1 + 33]) * ew[31];
    t += (xs[x1 - 63] - xs[x1 + 1]) * ew[31];
    t += (xs[x1 - 95] + xs[x1 + 33]) * ew[47];
    w += (xs[x1 - 63] + xs[x1 + 65]) * ew[47];
    w += (xs[x1 - 95] - xs[x1 + 97]) * ew[63];
    t += (xs[x1 - 127] - xs[x1 + 65]) * ew[63];
    t += (xs[x1 - 159] + xs[x1 + 97]) * ew[79];
    w += (xs[x1 - 127] + xs[x1 + 129]) * ew[79];
    w += (xs[x1 - 159] - xs[x1 + 161]) * ew[95];
    t += (xs[x1 - 191] - xs[x1 + 129]) * ew[95];
    t += (xs[x1 - 223] + xs[x1 + 161]) * ew[111];
    w += (xs[x1 - 191] + xs[x1 + 193]) * ew[111];
    w += (xs[x1 - 223] - xs[x1 + 225]) * ew[127];
    t += (xs[x1 - 255] - xs[x1 + 193]) * ew[127];
    s = xs[x1 - 239] * ew[191];
    x = xs[x1 - 207] * ew[191];
    s += xs[x1 - 175] * ew[175];
    x += xs[x1 - 143] * ew[175];
    s += xs[x1 - 111] * ew[159];
    x += xs[x1 - 79] * ew[159];
    s += xs[x1 - 47] * ew[143];
    x += xs[x1 - 15] * ew[143];
    s -= xs[x1 + 17] * ew[207];
    x -= xs[x1 + 49] * ew[207];
    s -= xs[x1 + 81] * ew[223];
    x -= xs[x1 + 113] * ew[223];
    s -= xs[x1 + 145] * ew[239];
    x -= xs[x1 + 177] * ew[239];
    s -= xs[x1 + 209];
    x -= xs[x1 + 241];
    let u = s - t;
    let y = x - w;
    let v = s + t;
    let z = x + w;
    t = a[14];
    w = a[46];
    s = a[15] - t;
    x = a[47] - w;
    a[14] = v - t;
    a[15] = u - s;
    a[30] = u + s;
    a[31] = v + t;
    a[46] = z - w;
    a[47] = y - x;
    a[62] = y + x;
    a[63] = z + w;

    for o in [0, 32] {
        xr = a[o + 28] - a[o];
        a[o] += a[o + 28];
        a[o + 28] = xr * ew[285];
        xr = a[o + 29] - a[o + 1];
        a[o + 1] += a[o + 29];
        a[o + 29] = xr * ew[285];
        xr = a[o + 26] - a[o + 2];
        a[o + 2] += a[o + 26];
        a[o + 26] = xr * ew[283];
        xr = a[o + 27] - a[o + 3];
        a[o + 3] += a[o + 27];
        a[o + 27] = xr * ew[283];
        xr = a[o + 24] - a[o + 4];
        a[o + 4] += a[o + 24];
        a[o + 24] = xr * ew[281];
        xr = a[o + 25] - a[o + 5];
        a[o + 5] += a[o + 25];
        a[o + 25] = xr * ew[281];
        xr = a[o + 22] - a[o + 6];
        a[o + 6] += a[o + 22];
        a[o + 22] = (xr as f64 * SQRT2) as f32;
        xr = a[o + 23] - a[o + 7];
        a[o + 7] += a[o + 23];
        a[o + 23] = (xr as f64 * SQRT2 - a[o + 7] as f64) as f32;
        a[o + 7] -= a[o + 6];
        a[o + 22] -= a[o + 7];
        a[o + 23] -= a[o + 22];
        xr = a[o + 6];
        a[o + 6] = a[o + 31] - xr;
        a[o + 31] += xr;
        xr = a[o + 7];
        a[o + 7] = a[o + 30] - xr;
        a[o + 30] += xr;
        xr = a[o + 22];
        a[o + 22] = a[o + 15] - xr;
        a[o + 15] += xr;
        xr = a[o + 23];
        a[o + 23] = a[o + 14] - xr;
        a[o + 14] += xr;
        xr = a[o + 20] - a[o + 8];
        a[o + 8] += a[o + 20];
        a[o + 20] = xr * ew[277];
        xr = a[o + 21] - a[o + 9];
        a[o + 9] += a[o + 21];
        a[o + 21] = xr * ew[277];
        xr = a[o + 18] - a[o + 10];
        a[o + 10] += a[o + 18];
        a[o + 18] = xr * ew[275];
        xr = a[o + 19] - a[o + 11];
        a[o + 11] += a[o + 19];
        a[o + 19] = xr * ew[275];
        xr = a[o + 16] - a[o + 12];
        a[o + 12] += a[o + 16];
        a[o + 16] = xr * ew[273];
        xr = a[o + 17] - a[o + 13];
        a[o + 13] += a[o + 17];
        a[o + 17] = xr * ew[273];
        xr = -a[o + 20] + a[o + 24];
        a[o + 20] += a[o + 24];
        a[o + 24] = xr * ew[275];
        xr = -a[o + 21] + a[o + 25];
        a[o + 21] += a[o + 25];
        a[o + 25] = xr * ew[275];
        xr = a[o + 4] - a[o + 8];
        a[o + 4] += a[o + 8];
        a[o + 8] = xr * ew[275];
        xr = a[o + 5] - a[o + 9];
        a[o + 5] += a[o + 9];
        a[o + 9] = xr * ew[275];
        xr = a[o] - a[o + 12];
        a[o] += a[o + 12];
        a[o + 12] = xr * ew[283];
        xr = a[o + 1] - a[o + 13];
        a[o + 1] += a[o + 13];
        a[o + 13] = xr * ew[283];
        xr = a[o + 16] - a[o + 28];
        a[o + 16] += a[o + 28];
        a[o + 28] = xr * ew[283];
        xr = -a[o + 17] + a[o + 29];
        a[o + 17] += a[o + 29];
        a[o + 29] = xr * ew[283];
        xr = (SQRT2 * (a[o + 2] - a[o + 10]) as f64) as f32;
        a[o + 2] += a[o + 10];
        a[o + 10] = xr;
        xr = (SQRT2 * (a[o + 3] - a[o + 11]) as f64) as f32;
        a[o + 3] += a[o + 11];
        a[o + 11] = xr;
        xr = (SQRT2 * (-a[o + 18] + a[o + 26]) as f64) as f32;
        a[o + 18] += a[o + 26];
        a[o + 26] = xr - a[o + 18];
        xr = (SQRT2 * (-a[o + 19] + a[o + 27]) as f64) as f32;
        a[o + 19] += a[o + 27];
        a[o + 27] = xr - a[o + 19];
        xr = a[o + 2];
        a[o + 19] -= a[o + 3];
        a[o + 3] -= xr;
        a[o + 2] = a[o + 31] - xr;
        a[o + 31] += xr;
        xr = a[o + 3];
        a[o + 11] -= a[o + 19];
        a[o + 18] -= xr;
        a[o + 3] = a[o + 30] - xr;
        a[o + 30] += xr;
        xr = a[o + 18];
        a[o + 27] -= a[o + 11];
        a[o + 19] -= xr;
        a[o + 18] = a[o + 15] - xr;
        a[o + 15] += xr;
        xr = a[o + 19];
        a[o + 10] -= xr;
        a[o + 19] = a[o + 14] - xr;
        a[o + 14] += xr;
        xr = a[o + 10];
        a[o + 11] -= xr;
        a[o + 10] = a[o + 23] - xr;
        a[o + 23] += xr;
        xr = a[o + 11];
        a[o + 26] -= xr;
        a[o + 11] = a[o + 22] - xr;
        a[o + 22] += xr;
        xr = a[o + 26];
        a[o + 27] -= xr;
        a[o + 26] = a[o + 7] - xr;
        a[o + 7] += xr;
        xr = a[o + 27];
        a[o + 27] = a[o + 6] - xr;
        a[o + 6] += xr;
        xr = (SQRT2 * (a[o] - a[o + 4]) as f64) as f32;
        a[o] += a[o + 4];
        a[o + 4] = xr;
        xr = (SQRT2 * (a[o + 1] - a[o + 5]) as f64) as f32;
        a[o + 1] += a[o + 5];
        a[o + 5] = xr;
        xr = (SQRT2 * (a[o + 16] - a[o + 20]) as f64) as f32;
        a[o + 16] += a[o + 20];
        a[o + 20] = xr;
        xr = (SQRT2 * (a[o + 17] - a[o + 21]) as f64) as f32;
        a[o + 17] += a[o + 21];
        a[o + 21] = xr;
        xr = (-SQRT2 * (a[o + 8] - a[o + 12]) as f64) as f32;
        a[o + 8] += a[o + 12];
        a[o + 12] = xr - a[o + 8];
        xr = (-SQRT2 * (a[o + 9] - a[o + 13]) as f64) as f32;
        a[o + 9] += a[o + 13];
        a[o + 13] = xr - a[o + 9];
        xr = (-SQRT2 * (a[o + 25] - a[o + 29]) as f64) as f32;
        a[o + 25] += a[o + 29];
        a[o + 29] = xr - a[o + 25];
        xr = (-SQRT2 * (a[o + 24] + a[o + 28]) as f64) as f32;
        a[o + 24] -= a[o + 28];
        a[o + 28] = xr - a[o + 24];
        xr = a[o + 24] - a[o + 16];
        a[o + 24] = xr;
        xr = a[o + 20] - xr;
        a[o + 20] = xr;
        xr = a[o + 28] - xr;
        a[o + 28] = xr;
        xr = a[o + 25] - a[o + 17];
        a[o + 25] = xr;
        xr = a[o + 21] - xr;
        a[o + 21] = xr;
        xr = a[o + 29] - xr;
        a[o + 29] = xr;
        xr = a[o + 17] - a[o + 1];
        a[o + 17] = xr;
        xr = a[o + 9] - xr;
        a[o + 9] = xr;
        xr = a[o + 25] - xr;
        a[o + 25] = xr;
        xr = a[o + 5] - xr;
        a[o + 5] = xr;
        xr = a[o + 21] - xr;
        a[o + 21] = xr;
        xr = a[o + 13] - xr;
        a[o + 13] = xr;
        xr = a[o + 29] - xr;
        a[o + 29] = xr;
        xr = a[o + 1] - a[o];
        a[o + 1] = xr;
        xr = a[o + 16] - xr;
        a[o + 16] = xr;
        xr = a[o + 17] - xr;
        a[o + 17] = xr;
        xr = a[o + 8] - xr;
        a[o + 8] = xr;
        xr = a[o + 9] - xr;
        a[o + 9] = xr;
        xr = a[o + 24] - xr;
        a[o + 24] = xr;
        xr = a[o + 25] - xr;
        a[o + 25] = xr;
        xr = a[o + 4] - xr;
        a[o + 4] = xr;
        xr = a[o + 5] - xr;
        a[o + 5] = xr;
        xr = a[o + 20] - xr;
        a[o + 20] = xr;
        xr = a[o + 21] - xr;
        a[o + 21] = xr;
        xr = a[o + 12] - xr;
        a[o + 12] = xr;
        xr = a[o + 13] - xr;
        a[o + 13] = xr;
        xr = a[o + 28] - xr;
        a[o + 28] = xr;
        xr = a[o + 29] - xr;
        a[o + 29] = xr;
        s = a[o];
        t = a[o + 31];
        a[o] = s + t;
        a[o + 31] = t - s;
        s = a[o + 1];
        t = a[o + 30];
        a[o + 1] = s + t;
        a[o + 30] = t - s;
        s = a[o + 29];
        t = a[o + 2];
        a[o + 29] = s + t;
        a[o + 2] = t - s;
        s = a[o + 28];
        t = a[o + 3];
        a[o + 28] = s + t;
        a[o + 3] = t - s;
        s = a[o + 4];
        t = a[o + 27];
        a[o + 4] = s + t;
        a[o + 27] = t - s;
        s = a[o + 5];
        t = a[o + 26];
        a[o + 5] = s + t;
        a[o + 26] = t - s;
        s = a[o + 25];
        t = a[o + 6];
        a[o + 25] = s + t;
        a[o + 6] = t - s;
        s = a[o + 24];
        t = a[o + 7];
        a[o + 24] = s + t;
        a[o + 7] = t - s;
        s = a[o + 8];
        t = a[o + 23];
        a[o + 8] = s + t;
        a[o + 23] = t - s;
        s = a[o + 9];
        t = a[o + 22];
        a[o + 9] = s + t;
        a[o + 22] = t - s;
        s = a[o + 21];
        t = a[o + 10];
        a[o + 21] = s + t;
        a[o + 10] = t - s;
        s = a[o + 20];
        t = a[o + 11];
        a[o + 20] = s + t;
        a[o + 11] = t - s;
        s = a[o + 12];
        t = a[o + 19];
        a[o + 12] = s + t;
        a[o + 19] = t - s;
        s = a[o + 13];
        t = a[o + 18];
        a[o + 13] = s + t;
        a[o + 18] = t - s;
        s = a[o + 17];
        t = a[o + 14];
        a[o + 17] = s + t;
        a[o + 14] = t - s;
        s = a[o + 16];
        t = a[o + 15];
        a[o + 16] = s + t;
        a[o + 15] = t - s;
    }
    // Compensate for inversion in the analysis filter. Upstream's pointer has
    // moved on by 64 here, so this negates the odd entries of the second row
    // only.
    for i in (1..32).step_by(2) {
        a[32 + i] = -a[32 + i];
    }
}

/// Calculation of the MDCT for short blocks (type 2): 3 transformations with
/// short length, 12 coefficients in the time and 6 in the frequency domain
/// each. The results are stored side by side in `inout[0..18]`.
///
/// Ported from `mdct_short()` in newmdct.c.
fn mdct_short(inout: &mut [f32]) {
    for l in 0..3 {
        let mut ts0 = inout[l + 2 * 3] * WINS[0] - inout[l + 5 * 3];
        let mut tc0 = inout[l] * WINS[2] - inout[l + 3 * 3];
        let mut tc1 = ts0 + tc0;
        let mut tc2 = ts0 - tc0;

        ts0 = inout[l + 5 * 3] * WINS[0] + inout[l + 2 * 3];
        tc0 = inout[l + 3 * 3] * WINS[2] + inout[l];
        let mut ts1 = ts0 + tc0;
        let mut ts2 = -ts0 + tc0;

        // The constants below are doubles in C (tritab_s), so each of these
        // expressions is evaluated in double and rounded once.
        tc0 = ((inout[l + 3] * WINS[1] - inout[l + 4 * 3]) as f64 * 2.069978111953089e-11) as f32;
        ts0 = ((inout[l + 4 * 3] * WINS[1] + inout[l + 3]) as f64 * 2.069978111953089e-11) as f32;

        inout[l] = (tc1 as f64 * 1.907525191737280e-11 + tc0 as f64) as f32;
        inout[l + 3 * 5] = ((-ts1) as f64 * 1.907525191737280e-11 + ts0 as f64) as f32;

        tc2 = (tc2 as f64 * 0.86602540378443870761 * 1.907525191737281e-11) as f32;
        ts1 = (ts1 as f64 * 0.5 * 1.907525191737281e-11 + ts0 as f64) as f32;
        inout[l + 3] = tc2 - ts1;
        inout[l + 3 * 2] = tc2 + ts1;

        tc1 = (tc1 as f64 * 0.5 * 1.907525191737281e-11 - tc0 as f64) as f32;
        ts2 = (ts2 as f64 * 0.86602540378443870761 * 1.907525191737281e-11) as f32;
        inout[l + 3 * 3] = tc1 + ts2;
        inout[l + 3 * 4] = tc1 - ts2;
    }
}

/// Windowing before the long MDCT for normal blocks. `band0` and `band1` are
/// the subband samples of one channel in the previous and the current
/// granule, starting at the band's first sample (stride 32).
///
/// Ported from `prev_mdct_long_norm()` in newmdct.c.
fn prev_mdct_long_norm(work: &mut [f32; 18], band0: &[f32], band1: &[f32]) {
    static WINT0: [f32; 18] = [
        -5.456116028e-12_f64 as f32,
        -2.382191666e-13_f64 as f32,
        -4.878985237e-12_f64 as f32,
        -6.423305898e-13_f64 as f32,
        -4.240449138e-12_f64 as f32,
        -9.400849240e-13_f64 as f32,
        -3.559909095e-12_f64 as f32,
        -1.122435044e-12_f64 as f32,
        -2.858043446e-12_f64 as f32,
        -1.183840352e-12_f64 as f32,
        -2.156177580e-12_f64 as f32,
        -1.122435044e-12_f64 as f32,
        -1.475637754e-12_f64 as f32,
        -9.400849240e-13_f64 as f32,
        -8.371014927e-13_f64 as f32,
        -6.423305898e-13_f64 as f32,
        -2.599706203e-13_f64 as f32,
        -2.382191666e-13_f64 as f32,
    ];
    for k in 0..9 {
        let a = WINT0[2 * k] * band1[k * 32] + WINT0[2 * k + 1] * band1[(17 - k) * 32];
        let b = -WINT0[2 * k + 1] * band0[k * 32] + WINT0[2 * k] * band0[(17 - k) * 32];
        work[k] = a - b * TANTAB_L[k];
        work[k + 9] = a * TANTAB_L[k] + b;
    }
}

/// `mdct_longTbl`: the windows for START_TYPE and STOP_TYPE.
#[rustfmt::skip]
static MDCT_LONG_TBL: [[f32; 36]; 2] = [
    // START_TYPE
    [
        -5.461314127e-12_f64 as f32, 0.000000000e+00_f64 as f32,
        2.382191666e-13_f64 as f32, 5.456116028e-12_f64 as f32,
        -4.921085674e-12_f64 as f32, 0.000000000e+00_f64 as f32,
        6.423305898e-13_f64 as f32, 4.878985237e-12_f64 as f32,
        -4.343404976e-12_f64 as f32, 0.000000000e+00_f64 as f32,
        9.400849240e-13_f64 as f32, 4.240449138e-12_f64 as f32,
        -3.732668254e-12_f64 as f32, 0.000000000e+00_f64 as f32,
        1.122435044e-12_f64 as f32, 3.559909095e-12_f64 as f32,
        -3.093523918e-12_f64 as f32, 0.000000000e+00_f64 as f32,
        1.183840352e-12_f64 as f32, 2.858043446e-12_f64 as f32,
        -2.430835698e-12_f64 as f32, 0.000000000e+00_f64 as f32,
        1.122435044e-12_f64 as f32, 2.156177580e-12_f64 as f32,
        -1.734679024e-12_f64 as f32, -2.283748277e-13_f64 as f32,
        9.400849240e-13_f64 as f32, 1.475637754e-12_f64 as f32,
        -9.748253637e-13_f64 as f32, -4.037858914e-13_f64 as f32,
        6.423305898e-13_f64 as f32, 8.371014927e-13_f64 as f32,
        -2.797435135e-13_f64 as f32, -2.146547507e-13_f64 as f32,
        2.382191666e-13_f64 as f32, 2.599706203e-13_f64 as f32,
    ],
    // STOP_TYPE
    [
        -5.456116028e-12_f64 as f32, -2.382191666e-13_f64 as f32,
        0.000000000e+00_f64 as f32, 5.461314127e-12_f64 as f32,
        -4.878985237e-12_f64 as f32, -6.423305898e-13_f64 as f32,
        0.000000000e+00_f64 as f32, 4.921085674e-12_f64 as f32,
        -4.240449138e-12_f64 as f32, -9.400849240e-13_f64 as f32,
        0.000000000e+00_f64 as f32, 4.343404976e-12_f64 as f32,
        -3.559909095e-12_f64 as f32, -1.122435044e-12_f64 as f32,
        0.000000000e+00_f64 as f32, 3.732668254e-12_f64 as f32,
        -2.858043446e-12_f64 as f32, -1.183840352e-12_f64 as f32,
        0.000000000e+00_f64 as f32, 3.093523918e-12_f64 as f32,
        -2.156177580e-12_f64 as f32, -1.122435044e-12_f64 as f32,
        0.000000000e+00_f64 as f32, 2.430835698e-12_f64 as f32,
        -1.475637754e-12_f64 as f32, -9.400849240e-13_f64 as f32,
        2.283748277e-13_f64 as f32, 1.734679024e-12_f64 as f32,
        -8.371014927e-13_f64 as f32, -6.423305898e-13_f64 as f32,
        4.037858914e-13_f64 as f32, 9.748253637e-13_f64 as f32,
        -2.599706203e-13_f64 as f32, -2.382191666e-13_f64 as f32,
        2.146547507e-13_f64 as f32, 2.797435135e-13_f64 as f32,
    ],
];

/// Windowing before the long MDCT for start and stop blocks.
///
/// Ported from `prev_mdct_long_edge()` in newmdct.c.
fn prev_mdct_long_edge(work: &mut [f32; 18], block_type: i32, band0: &[f32], band1: &[f32]) {
    let wint = &MDCT_LONG_TBL[((block_type - 1) >> 1) as usize];
    for k in 0..9 {
        let a = wint[4 * k] * band1[k * 32] + wint[4 * k + 1] * band1[(17 - k) * 32];
        let b = wint[4 * k + 2] * band0[k * 32] - wint[4 * k + 3] * band0[(17 - k) * 32];
        work[k] = a - b * TANTAB_L[k];
        work[k + 9] = a * TANTAB_L[k] + b;
    }
}

/// Aliasing reduction butterfly between the band that starts at `xr[at]` and
/// the band below it.
///
/// Ported from `next_mdct_long()` in newmdct.c.
fn next_mdct_long(xr: &mut [f32; 576], at: usize) {
    for k in (0..8).rev() {
        let a = xr[at + k] * CA[k] + xr[at - 1 - k] * CS[k];
        let b = xr[at + k] * CS[k] - xr[at - 1 - k] * CA[k];
        xr[at - 1 - k] = a;
        xr[at + k] = b;
    }
}

/// Calculation of the MDCT for long blocks (type 0, 1, 3): 36 coefficients in
/// the time domain, already windowed and folded to 18 by `prev_mdct_long_*`,
/// and 18 in the frequency domain.
///
/// Ported from `mdct_long_C()` in newmdct.c.
pub fn mdct_long_c(out: &mut [f32; 18], inp: &[f32; 18]) {
    let (mut ct, mut st): (f32, f32);
    {
        let tc1 = inp[17] - inp[9];
        let tc3 = inp[15] - inp[11];
        let tc4 = inp[14] - inp[12];
        let ts5 = inp[0] + inp[8];
        let mut ts6 = inp[1] + inp[7];
        let ts7 = inp[2] + inp[6];
        let ts8 = inp[3] + inp[5];

        out[17] = (ts5 + ts7 - ts8) - (ts6 - inp[4]);
        st = (ts5 + ts7 - ts8) * CX[7] + (ts6 - inp[4]);
        ct = (tc1 - tc3 - tc4) * CX[6];
        out[5] = ct + st;
        out[6] = ct - st;

        let tc2 = (inp[16] - inp[10]) * CX[6];
        ts6 = ts6 * CX[7] + inp[4];
        ct = tc1 * CX[0] + tc2 + tc3 * CX[1] + tc4 * CX[2];
        st = -ts5 * CX[4] + ts6 - ts7 * CX[5] + ts8 * CX[3];
        out[1] = ct + st;
        out[2] = ct - st;

        ct = tc1 * CX[1] - tc2 - tc3 * CX[2] + tc4 * CX[0];
        st = -ts5 * CX[5] + ts6 - ts7 * CX[3] + ts8 * CX[4];
        out[9] = ct + st;
        out[10] = ct - st;

        ct = tc1 * CX[2] - tc2 + tc3 * CX[0] - tc4 * CX[1];
        st = ts5 * CX[3] - ts6 + ts7 * CX[4] - ts8 * CX[5];
        out[13] = ct + st;
        out[14] = ct - st;
    }

    {
        let ts1 = inp[8] - inp[0];
        let ts3 = inp[6] - inp[2];
        let ts4 = inp[5] - inp[3];
        let tc5 = inp[17] + inp[9];
        let mut tc6 = inp[16] + inp[10];
        let tc7 = inp[15] + inp[11];
        let tc8 = inp[14] + inp[12];

        out[0] = (tc5 + tc7 + tc8) + (tc6 + inp[13]);
        ct = (tc5 + tc7 + tc8) * CX[7] - (tc6 + inp[13]);
        st = (ts1 - ts3 + ts4) * CX[6];
        out[11] = ct + st;
        out[12] = ct - st;

        let ts2 = (inp[7] - inp[1]) * CX[6];
        tc6 = inp[13] - tc6 * CX[7];
        ct = tc5 * CX[3] - tc6 + tc7 * CX[4] + tc8 * CX[5];
        st = ts1 * CX[2] + ts2 + ts3 * CX[0] + ts4 * CX[1];
        out[3] = ct + st;
        out[4] = ct - st;

        ct = -tc5 * CX[5] + tc6 - tc7 * CX[3] - tc8 * CX[4];
        st = ts1 * CX[1] + ts2 - ts3 * CX[2] - ts4 * CX[0];
        out[7] = ct + st;
        out[8] = ct - st;

        ct = -tc5 * CX[4] + tc6 - tc7 * CX[5] - tc8 * CX[3];
        st = ts1 * CX[0] - ts2 + ts3 * CX[1] - ts4 * CX[2];
        out[15] = ct + st;
        out[16] = ct - st;
    }
}

/// The unit bits of the extensions that the AVX-512 versions in this file
/// are compiled for: AVX-512F alone.
const AVX512_BITS: u32 = MU_T_AVX512F;

/// Ported from `setup_mdct()` in newmdct.c. The versions for AVX-512 and
/// AVX2 come first; upstream has none.
///
/// Upstream's two branches for a CPU with extended 3DNow! (`mdct_long_E3DN`,
/// `window_subband_sub1_E3DN`) are left out: `have_unit()` never reports
/// 3DNow!.
pub fn setup_mdct(ro: &mut Ro, unit: u32) {
    if unit & AVX512_BITS == AVX512_BITS {
        ro.fns.mdct.mdct_long = avx::mdct_long_avx512;
        ro.fns.mdct.window_subband_sub1 = avx::window_subband_sub1_avx512;
    } else if unit & MU_T_AVX2 != 0 {
        ro.fns.mdct.mdct_long = avx::mdct_long_avx2;
        ro.fns.mdct.window_subband_sub1 = avx::window_subband_sub1_avx2;
    } else if unit & MU_T_SSE2 != 0 {
        ro.fns.mdct.mdct_long = simd::mdct_long_sse2;
        // Upstream has a `window_subband_sub1_SSE2` too and leaves it out
        // as slower.
        ro.fns.mdct.window_subband_sub1 = simd::window_subband_sub1_sse;
    } else if unit & MU_T_SSE != 0 {
        ro.fns.mdct.mdct_long = mdct_long_c;
        ro.fns.mdct.window_subband_sub1 = simd::window_subband_sub1_sse;
    } else {
        ro.fns.mdct.mdct_long = mdct_long_c;
        ro.fns.mdct.window_subband_sub1 = window_subband_sub1_c;
    }
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// function never chooses these; the names stand for the scalar versions to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod simd {
    pub use super::mdct_long_c as mdct_long_sse2;
    pub use super::window_subband_sub1_c as window_subband_sub1_sse;
}

/*
 * The routines of the module below are ported from
 * engine/i386/sbandsse.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2002 k.sakai
 *       Copyright (c) 2002,2003 gogo-developer
 *
 *   with this signature on the routine ported here:
 *
 *   window_subband_sub1_SSE:
 *       2002/5/17       1st version by k.sakai, 1350clk@河童, 1210clk@じーおん, 1290clk@明日論
 *
 * and from engine/i386/mdctsse.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2001           shigeo
 *       Copyright (c) 2001,2002,2003 gogo-developer
 *
 *   with this signature on the routine ported here:
 *
 *   mdct_long_SSE2:
 *       2001/1/6 shigeo
 */

/// The versions of `window_subband_sub1` and `mdct_long` that upstream has
/// in assembly for SSE and SSE2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{CX, ENWINDOW, WINDOW_LEN, WINDOW_X1};

    #[target_feature(enable = "sse")]
    fn load(src: &[f32]) -> __m128 {
        let src: &[f32; 4] = src.first_chunk().expect("four values");
        // SAFETY: `src` points at four floats, and the load needs no
        // alignment.
        unsafe { _mm_loadu_ps(src.as_ptr()) }
    }

    /// Four floats in reverse order: lane 0 is `src[3]`.
    #[target_feature(enable = "sse")]
    fn load_reversed(src: &[f32]) -> __m128 {
        let v = load(src);
        _mm_shuffle_ps(v, v, 0b00_01_10_11)
    }

    #[target_feature(enable = "sse")]
    fn store(dest: &mut [f32], v: __m128) {
        let dest: &mut [f32; 4] = dest.first_chunk_mut().expect("room for four values");
        // SAFETY: `dest` points at four floats, and the store needs no
        // alignment.
        unsafe { _mm_storeu_ps(dest.as_mut_ptr(), v) }
    }

    #[target_feature(enable = "sse")]
    fn to_array(v: __m128) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        store(&mut out, v);
        out
    }

    #[target_feature(enable = "sse")]
    fn window_subband_sub1(xs: &[f32], a: &mut [f32]) {
        let xs: &[f32; WINDOW_LEN] = xs.try_into().expect("the sample window");
        let ew = &ENWINDOW.0;

        // Lane j of each vector belongs to the C loop's i = first + j.
        for first in [12usize, 8, 4, 0] {
            // x1[k], x2[k] and wp[k * 16] of the C code for these four i
            let x1 = |k: isize| load_reversed(&xs[(WINDOW_X1 as isize + k) as usize - first - 3..]);
            let x2 = |k: isize| load(&xs[((WINDOW_X1 - 62 + first) as isize + k) as usize..]);
            let wp = |row: usize| load(&ew[row * 16 + first..]);

            let mut t = x1(224);
            let mut v = x1(256);
            let mut s = x2(-224);
            let mut u = t;
            t = _mm_mul_ps(t, wp(0));
            v = _mm_mul_ps(v, wp(0));
            s = _mm_mul_ps(s, wp(0));
            u = _mm_mul_ps(u, wp(15));

            // Eight rounds of the C statements, in their order; `lo` and
            // `hi` are the window rows that move towards each other.
            for m in 0..8usize {
                let step = 64 * m as isize;
                let lo = wp(m);
                let hi = wp(15 - m);

                let x = x2(-192 + step);
                u = _mm_add_ps(u, _mm_mul_ps(lo, x));
                t = _mm_sub_ps(t, _mm_mul_ps(x, hi));

                if m == 7 {
                    s = _mm_add_ps(s, _mm_mul_ps(x1(-256), hi));
                    v = _mm_sub_ps(v, _mm_mul_ps(x2(288), hi));
                    break;
                }
                let lo = wp(m + 1);

                let x = x2(-160 + step);
                s = _mm_add_ps(s, _mm_mul_ps(x, lo));
                v = _mm_sub_ps(v, _mm_mul_ps(x, hi));

                let x = x1(192 - step);
                s = _mm_add_ps(s, _mm_mul_ps(hi, x));
                v = _mm_add_ps(v, _mm_mul_ps(x, lo));

                let hi = wp(14 - m);
                let x = x1(160 - step);
                u = _mm_add_ps(u, _mm_mul_ps(x, hi));
                t = _mm_add_ps(t, _mm_mul_ps(x, lo));
            }

            s = _mm_mul_ps(s, wp(16));
            u = _mm_mul_ps(u, wp(16));
            let w1 = _mm_mul_ps(_mm_sub_ps(t, s), wp(17));
            let w2 = _mm_mul_ps(_mm_sub_ps(v, u), wp(17));
            let ts = _mm_add_ps(t, s);
            let vu = _mm_add_ps(v, u);

            store(&mut a[first * 2..], _mm_unpacklo_ps(ts, w1));
            store(&mut a[first * 2 + 32..], _mm_unpacklo_ps(vu, w2));
            let ts = _mm_unpackhi_ps(ts, w1);
            let vu = _mm_unpackhi_ps(vu, w2);
            if first == 12 {
                // Lane 3 is i = 15, which the C loop does not have. The
                // assembly stores it in a[30], a[31], a[62] and a[63], which
                // window_subband_sub2() then overwrites; it is not stored
                // here.
                a[28..30].copy_from_slice(&to_array(ts)[..2]);
                a[60..62].copy_from_slice(&to_array(vu)[..2]);
            } else {
                store(&mut a[first * 2 + 4..], ts);
                store(&mut a[first * 2 + 36..], vu);
            }
        }
    }

    /// `window_subband_sub1` for a unit with SSE: four of the C loop's
    /// rounds at a time, each with the C order of additions, so the results
    /// are those of [`super::window_subband_sub1_c`].
    ///
    /// Ported from `window_subband_sub1_SSE` in sbandsse.nas.
    pub fn window_subband_sub1_sse(xs: &[f32], a: &mut [f32]) {
        // SAFETY: `setup_mdct()` installs it only for a unit with SSE, which
        // is set only when detection found SSE.
        unsafe { window_subband_sub1(xs, a) }
    }

    /// The four products in `x` and the four in `y`, set up for adding the
    /// even and the odd ones: `x0 x1 y0 y1` and `x2 x3 y2 y3`.
    #[target_feature(enable = "sse2")]
    fn halves(x: __m128, y: __m128) -> (__m128, __m128) {
        (_mm_movelh_ps(x, y), _mm_movehl_ps(y, x))
    }

    /// `(p0 + p2) + (p1 + p3)` of the products in `s` and in `c`: the first
    /// in lane 0, the second in lane 1.
    #[target_feature(enable = "sse2")]
    fn sums(s: __m128, c: __m128) -> __m128 {
        let (low, high) = halves(s, c);
        let x = _mm_add_ps(low, high);
        _mm_add_ps(
            _mm_shuffle_ps(x, x, 0b00_00_10_00),
            _mm_shuffle_ps(x, x, 0b00_00_11_01),
        )
    }

    /// A vector whose lane 0 is lane `$i` of `$v`.
    macro_rules! lane {
        ($v:expr, $i:literal) => {
            _mm_shuffle_ps($v, $v, $i)
        };
    }

    #[target_feature(enable = "sse2")]
    fn mdct_long(out: &mut [f32; 18], inp: &[f32; 18]) {
        // The sign bit of lane 1.
        let negate1 = _mm_castsi128_ps(_mm_set_epi32(0, 0, i32::MIN, 0));
        let cx7 = _mm_set_ss(CX[7]);
        let cx6 = _mm_set_ss(CX[6]);
        let first = |v: __m128| _mm_cvtss_f32(v);
        let second = |v: __m128| _mm_cvtss_f32(lane!(v, 1));
        // Lanes 0 and 1 change places, and lanes 2 and 3.
        let swapped = |v: __m128| _mm_shuffle_ps(v, v, 0b10_11_00_01);

        let in0 = load(&inp[0..]); // in0 in1 in2 in3
        let in8 = load_reversed(&inp[5..]); // in8 in7 in6 in5
        let in9 = load(&inp[9..]); // in9 in10 in11 in12
        let in17 = load_reversed(&inp[14..]); // in17 in16 in15 in14

        {
            let ts = _mm_add_ps(in0, in8); // ts5 ts6 ts7 ts8
            let tc = _mm_sub_ps(in17, in9); // tc1 tc2 tc3 tc4, tc2 without cx6
            let in4 = _mm_set_ss(inp[4]);

            let a = _mm_sub_ss(_mm_add_ss(ts, lane!(ts, 2)), lane!(ts, 3));
            let b = _mm_sub_ss(lane!(ts, 1), in4);
            out[17] = first(_mm_sub_ss(a, b));
            let st = _mm_add_ss(_mm_mul_ss(a, cx7), b);
            let ct = _mm_mul_ss(_mm_sub_ss(_mm_sub_ss(tc, lane!(tc, 2)), lane!(tc, 3)), cx6);
            out[5] = first(_mm_add_ss(ct, st));
            out[6] = first(_mm_sub_ss(ct, st));

            // ts6 * cx7 + in4, ts5, ts7, ts8
            let ts = _mm_shuffle_ps(ts, ts, 0b11_10_00_01);
            let ts = _mm_add_ss(_mm_mul_ss(ts, cx7), in4);

            let s1 = _mm_mul_ps(ts, _mm_setr_ps(1.0, -CX[4], -CX[5], CX[3]));
            let c1 = _mm_mul_ps(tc, _mm_setr_ps(CX[0], CX[6], CX[1], CX[2]));
            let s2 = _mm_mul_ps(ts, _mm_setr_ps(1.0, -CX[5], -CX[3], CX[4]));
            let c2 = _mm_mul_ps(tc, _mm_setr_ps(CX[1], -CX[6], -CX[2], CX[0]));
            let s3 = _mm_mul_ps(ts, _mm_setr_ps(-1.0, CX[3], CX[4], -CX[5]));
            let c3 = _mm_mul_ps(tc, _mm_setr_ps(CX[2], -CX[6], CX[0], -CX[1]));

            let st = sums(s1, c1); // st ct
            let ct = lane!(st, 1);
            out[1] = first(_mm_add_ss(ct, st));
            out[2] = first(_mm_sub_ss(ct, st));

            // The other two pairs of outputs side by side: st st ct ct
            let (low, high) = halves(s2, c2);
            let a = _mm_add_ps(low, high);
            let (low, high) = halves(s3, c3);
            let b = _mm_add_ps(high, low);
            let a = _mm_add_ps(a, swapped(a));
            let b = _mm_add_ps(swapped(b), b);
            // st + ct, -st + ct
            let a = _mm_add_ps(_mm_xor_ps(a, negate1), _mm_movehl_ps(a, a));
            let b = _mm_add_ps(_mm_xor_ps(b, negate1), _mm_movehl_ps(b, b));
            out[9] = first(a);
            out[10] = second(a);
            out[13] = first(b);
            out[14] = second(b);
        }

        {
            let ts = _mm_sub_ps(in8, in0); // ts1 ts2 ts3 ts4, ts2 without cx6
            let tc = _mm_add_ps(in9, in17); // tc5 tc6 tc7 tc8
            let in13 = _mm_set_ss(inp[13]);

            let a = _mm_add_ss(_mm_add_ss(tc, lane!(tc, 2)), lane!(tc, 3));
            let b = _mm_add_ss(lane!(tc, 1), in13);
            out[0] = first(_mm_add_ss(a, b));
            let ct = _mm_sub_ss(_mm_mul_ss(a, cx7), b);
            let st = _mm_mul_ss(_mm_add_ss(_mm_sub_ss(ts, lane!(ts, 2)), lane!(ts, 3)), cx6);
            out[11] = first(_mm_add_ss(st, ct));
            out[12] = first(_mm_sub_ss(ct, st));

            // tc6 * cx7 - in13 (the C code's tc6 negated), tc5, tc7, tc8
            let tc = _mm_shuffle_ps(tc, tc, 0b11_10_00_01);
            let tc = _mm_sub_ss(_mm_mul_ss(tc, cx7), in13);

            let s1 = _mm_mul_ps(ts, _mm_setr_ps(CX[2], CX[6], CX[0], CX[1]));
            let s2 = _mm_mul_ps(ts, _mm_setr_ps(CX[1], CX[6], -CX[2], -CX[0]));
            let s3 = _mm_mul_ps(ts, _mm_setr_ps(CX[0], -CX[6], CX[1], -CX[2]));
            let c1 = _mm_mul_ps(tc, _mm_setr_ps(1.0, CX[3], CX[4], CX[5]));
            let c2 = _mm_mul_ps(tc, _mm_setr_ps(-1.0, -CX[5], -CX[3], -CX[4]));
            let c3 = _mm_mul_ps(tc, _mm_setr_ps(-1.0, -CX[4], -CX[5], -CX[3]));

            let st = sums(s1, c1); // st ct
            let ct = lane!(st, 1);
            out[3] = first(_mm_add_ss(ct, st));
            out[4] = first(_mm_sub_ss(ct, st));

            // The other two pairs of outputs side by side: ct ct st st
            let (low, high) = halves(c2, s2);
            let a = _mm_add_ps(low, high);
            let (low, high) = halves(c3, s3);
            let b = _mm_add_ps(low, high);
            let a = _mm_add_ps(a, swapped(a));
            let b = _mm_add_ps(swapped(b), b);
            // ct + st, ct + -st
            let a = _mm_add_ps(a, _mm_xor_ps(_mm_movehl_ps(a, a), negate1));
            let b = _mm_add_ps(b, _mm_xor_ps(_mm_movehl_ps(b, b), negate1));
            out[7] = first(a);
            out[8] = second(a);
            out[15] = first(b);
            out[16] = second(b);
        }
    }

    /// `mdct_long` for a unit with SSE2. Six outputs are computed like
    /// [`super::mdct_long_c`] does; the other twelve add their four products
    /// as `(p0 + p2) + (p1 + p3)` where the C version adds from left to
    /// right, so they can differ in the last bit.
    ///
    /// Ported from `mdct_long_SSE2` in mdctsse.nas. Its integer shuffles of
    /// float data (`pshufd`, `punpcklqdq`, `punpckhqdq`, `psrlq`) are the
    /// float shuffles that move the same lanes here.
    pub fn mdct_long_sse2(out: &mut [f32; 18], inp: &[f32; 18]) {
        // SAFETY: `setup_mdct()` installs it only for a unit with SSE2,
        // which is set only when detection found SSE2.
        unsafe { mdct_long(out, inp) }
    }
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// function never chooses these; the names stand for the scalar versions to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod avx {
    pub use super::mdct_long_c as mdct_long_avx2;
    pub use super::mdct_long_c as mdct_long_avx512;
    pub use super::window_subband_sub1_c as window_subband_sub1_avx2;
    pub use super::window_subband_sub1_c as window_subband_sub1_avx512;
}

/// The versions of `window_subband_sub1` and `mdct_long` for AVX2 and
/// AVX-512. Upstream has none. Every lane of their vectors runs the
/// operations of the C version in the C order, without FMA, so they give
/// the bits of the C versions.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{CX, ENWINDOW, WINDOW_LEN, WINDOW_X1};

    #[target_feature(enable = "avx2")]
    fn load4(src: &[f32]) -> __m128 {
        let src: &[f32; 4] = src.first_chunk().expect("four values");
        // SAFETY: `src` points at four floats, and the load needs no
        // alignment.
        unsafe { _mm_loadu_ps(src.as_ptr()) }
    }

    #[target_feature(enable = "avx2")]
    fn load8(src: &[f32]) -> __m256 {
        let src: &[f32; 8] = src.first_chunk().expect("eight values");
        // SAFETY: `src` points at eight floats, and the load needs no
        // alignment.
        unsafe { _mm256_loadu_ps(src.as_ptr()) }
    }

    #[target_feature(enable = "avx2")]
    fn store8(dest: &mut [f32], v: __m256) {
        let dest: &mut [f32; 8] = dest.first_chunk_mut().expect("room for eight values");
        // SAFETY: `dest` points at eight floats, and the store needs no
        // alignment.
        unsafe { _mm256_storeu_ps(dest.as_mut_ptr(), v) }
    }

    /// Stores lanes 0 and 1 of `v`.
    #[target_feature(enable = "avx2")]
    fn store_low2(dest: &mut [f32], v: __m128) {
        let dest: &mut [f32; 2] = dest.first_chunk_mut().expect("room for two values");
        // SAFETY: `dest` points at two floats, the eight bytes the store
        // writes, and the store needs no alignment.
        unsafe { _mm_storel_pd(dest.as_mut_ptr().cast(), _mm_castps_pd(v)) }
    }

    /// Stores lanes 2 and 3 of `v`.
    #[target_feature(enable = "avx2")]
    fn store_high2(dest: &mut [f32], v: __m128) {
        let dest: &mut [f32; 2] = dest.first_chunk_mut().expect("room for two values");
        // SAFETY: `dest` points at two floats, the eight bytes the store
        // writes, and the store needs no alignment.
        unsafe { _mm_storeh_pd(dest.as_mut_ptr().cast(), _mm_castps_pd(v)) }
    }

    #[target_feature(enable = "avx512f")]
    fn load16(src: &[f32]) -> __m512 {
        let src: &[f32; 16] = src.first_chunk().expect("16 values");
        // SAFETY: `src` points at 16 floats, and the load needs no
        // alignment.
        unsafe { _mm512_loadu_ps(src.as_ptr()) }
    }

    /// Stores the lanes of `v` that `lanes` names; `dest` must reach to the
    /// last of them.
    #[target_feature(enable = "avx512f")]
    fn store_lanes(dest: &mut [f32], lanes: __mmask16, v: __m512) {
        assert!(dest.len() >= 16 - lanes.leading_zeros() as usize);
        // SAFETY: the mask keeps the store inside `dest`, as checked above.
        unsafe { _mm512_mask_storeu_ps(dest.as_mut_ptr(), lanes, v) }
    }

    /// The statements of `window_subband_sub1_C()` in their order, on
    /// vectors whose lanes are columns of the C loop. `$x1`, `$x2` and `$wp`
    /// give `x1[k]`, `x2[k]` and `wp[row * 16]` of the C code for these
    /// columns. The result is `(t + s, w1, v + u, w2)`, the four values the
    /// C loop stores for a column.
    macro_rules! sub1_columns {
        ($add:ident, $sub:ident, $mul:ident, $x1:ident, $x2:ident, $wp:ident) => {{
            let mut t = $x1(224);
            let mut v = $x1(256);
            let mut s = $x2(-224);
            let mut u = t;
            t = $mul(t, $wp(0));
            v = $mul(v, $wp(0));
            s = $mul(s, $wp(0));
            u = $mul(u, $wp(15));

            // `lo` and `hi` are the window rows that move towards each
            // other.
            for m in 0..8usize {
                let step = 64 * m as isize;
                let lo = $wp(m);
                let hi = $wp(15 - m);

                let x = $x2(-192 + step);
                u = $add(u, $mul(x, lo));
                t = $sub(t, $mul(x, hi));

                if m == 7 {
                    s = $add(s, $mul($x1(-256), hi));
                    v = $sub(v, $mul($x2(288), hi));
                    break;
                }
                let lo = $wp(m + 1);

                let x = $x2(-160 + step);
                s = $add(s, $mul(x, lo));
                v = $sub(v, $mul(x, hi));

                let x = $x1(192 - step);
                s = $add(s, $mul(x, hi));
                v = $add(v, $mul(x, lo));

                let hi = $wp(14 - m);
                let x = $x1(160 - step);
                u = $add(u, $mul(x, hi));
                t = $add(t, $mul(x, lo));
            }

            s = $mul(s, $wp(16));
            u = $mul(u, $wp(16));
            let w1 = $mul($sub(t, s), $wp(17));
            let w2 = $mul($sub(v, u), $wp(17));
            ($add(t, s), w1, $add(v, u), w2)
        }};
    }

    #[target_feature(enable = "avx2")]
    fn window_subband_sub1_avx2_impl(xs: &[f32], a: &mut [f32]) {
        let xs: &[f32; WINDOW_LEN] = xs.try_into().expect("the sample window");
        let ew = &ENWINDOW.0;
        let reversed = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

        // Lane j of each vector belongs to the C loop's i = first + j. The
        // two rounds share i = 7, so that no lane is a column the C loop
        // does not have.
        for first in [7usize, 0] {
            let x1 = |k: isize| {
                let at = (WINDOW_X1 as isize + k) as usize - first - 7;
                _mm256_permutevar8x32_ps(load8(&xs[at..]), reversed)
            };
            let x2 = |k: isize| load8(&xs[((WINDOW_X1 - 62 + first) as isize + k) as usize..]);
            let wp = |row: usize| load8(&ew[row * 16 + first..]);

            let (ts, w1, vu, w2) =
                sub1_columns!(_mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, x1, x2, wp);

            // The pairs (t + s, w1) of the eight columns, in order.
            let low = _mm256_unpacklo_ps(ts, w1);
            let high = _mm256_unpackhi_ps(ts, w1);
            store8(
                &mut a[first * 2..],
                _mm256_permute2f128_ps::<0x20>(low, high),
            );
            store8(
                &mut a[first * 2 + 8..],
                _mm256_permute2f128_ps::<0x31>(low, high),
            );
            let low = _mm256_unpacklo_ps(vu, w2);
            let high = _mm256_unpackhi_ps(vu, w2);
            store8(
                &mut a[first * 2 + 32..],
                _mm256_permute2f128_ps::<0x20>(low, high),
            );
            store8(
                &mut a[first * 2 + 40..],
                _mm256_permute2f128_ps::<0x31>(low, high),
            );
        }
    }

    /// `window_subband_sub1` for a unit with AVX2: eight of the C loop's
    /// rounds at a time, with the results of
    /// [`super::window_subband_sub1_c`].
    pub fn window_subband_sub1_avx2(xs: &[f32], a: &mut [f32]) {
        // SAFETY: `setup_mdct()` installs it only for a unit with AVX2,
        // which is set only when detection found AVX2.
        unsafe { window_subband_sub1_avx2_impl(xs, a) }
    }

    #[target_feature(enable = "avx512f")]
    fn window_subband_sub1_avx512_impl(xs: &[f32], a: &mut [f32]) {
        let xs: &[f32; WINDOW_LEN] = xs.try_into().expect("the sample window");
        let ew = &ENWINDOW.0;
        let reversed = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

        // Lane j of each vector belongs to the C loop's i = j. Lane 15 is a
        // column the C loop does not have; it reads inside the window and
        // the table, and is not stored.
        let x1 = |k: isize| {
            let at = (WINDOW_X1 as isize + k) as usize - 15;
            _mm512_permutexvar_ps(reversed, load16(&xs[at..]))
        };
        let x2 = |k: isize| load16(&xs[((WINDOW_X1 - 62) as isize + k) as usize..]);
        let wp = |row: usize| load16(&ew[row * 16..]);

        let (ts, w1, vu, w2) =
            sub1_columns!(_mm512_add_ps, _mm512_sub_ps, _mm512_mul_ps, x1, x2, wp);

        // The pairs (t + s, w1) of columns 0 ..= 7 and of columns 8 ..= 15.
        let low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let high = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        // all but the pair of column 15
        const COLUMNS_8_TO_14: __mmask16 = 0x3fff;
        store_lanes(&mut a[0..], 0xffff, _mm512_permutex2var_ps(ts, low, w1));
        store_lanes(
            &mut a[16..],
            COLUMNS_8_TO_14,
            _mm512_permutex2var_ps(ts, high, w1),
        );
        store_lanes(&mut a[32..], 0xffff, _mm512_permutex2var_ps(vu, low, w2));
        store_lanes(
            &mut a[48..],
            COLUMNS_8_TO_14,
            _mm512_permutex2var_ps(vu, high, w2),
        );
    }

    /// `window_subband_sub1` for a unit with AVX-512F: all 15 rounds of the
    /// C loop at once, with the results of
    /// [`super::window_subband_sub1_c`].
    pub fn window_subband_sub1_avx512(xs: &[f32], a: &mut [f32]) {
        // SAFETY: `setup_mdct()` installs it only for a unit with AVX-512F,
        // which is set only when detection found it.
        unsafe { window_subband_sub1_avx512_impl(xs, a) }
    }

    /// The six outputs of `mdct_long_C()` that are not one of three alike:
    /// its statements for `out[17]`, `out[5]`, `out[6]`, `out[0]`,
    /// `out[11]` and `out[12]`.
    #[inline(always)]
    fn mdct_long_six(out: &mut [f32; 18], inp: &[f32; 18]) {
        let tc1 = inp[17] - inp[9];
        let tc3 = inp[15] - inp[11];
        let tc4 = inp[14] - inp[12];
        let ts5 = inp[0] + inp[8];
        let ts6 = inp[1] + inp[7];
        let ts7 = inp[2] + inp[6];
        let ts8 = inp[3] + inp[5];

        out[17] = (ts5 + ts7 - ts8) - (ts6 - inp[4]);
        let st = (ts5 + ts7 - ts8) * CX[7] + (ts6 - inp[4]);
        let ct = (tc1 - tc3 - tc4) * CX[6];
        out[5] = ct + st;
        out[6] = ct - st;

        let ts1 = inp[8] - inp[0];
        let ts3 = inp[6] - inp[2];
        let ts4 = inp[5] - inp[3];
        let tc5 = inp[17] + inp[9];
        let tc6 = inp[16] + inp[10];
        let tc7 = inp[15] + inp[11];
        let tc8 = inp[14] + inp[12];

        out[0] = (tc5 + tc7 + tc8) + (tc6 + inp[13]);
        let ct = (tc5 + tc7 + tc8) * CX[7] - (tc6 + inp[13]);
        let st = (ts1 - ts3 + ts4) * CX[6];
        out[11] = ct + st;
        out[12] = ct - st;
    }

    // The other twelve outputs are six pairs `ct + st`, `ct - st`, and every
    // ct and st has the form `a * k0 ± b ± c * k1 ± d * k2`, added from left
    // to right. The vector versions compute several of them side by side,
    // with the signs moved into the factors and into b, which changes no
    // bit: negating a factor negates the product exactly, and adding a
    // negated value is subtracting it.

    /// `ct` in lanes 0 ..= 2 and `st` in lanes 4 ..= 6 for three pairs of
    /// outputs. `v` holds a, b, c, d of the st formulas in its low half and
    /// those of the ct formulas in its high half. Returns `ct + st` and
    /// `ct - st`.
    #[target_feature(enable = "avx2")]
    fn three_pairs(
        v: __m256,
        k0: __m256,
        negate_b: __m256,
        k1: __m256,
        k2: __m256,
    ) -> (__m128, __m128) {
        let v = _mm256_permute2f128_ps::<1>(v, v);
        let acc = _mm256_mul_ps(_mm256_permute_ps::<0x00>(v), k0);
        let acc = _mm256_add_ps(acc, _mm256_xor_ps(_mm256_permute_ps::<0x55>(v), negate_b));
        let acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_permute_ps::<0xaa>(v), k1));
        let acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_permute_ps::<0xff>(v), k2));
        let ct = _mm256_castps256_ps128(acc);
        let st = _mm256_extractf128_ps::<1>(acc);
        (_mm_add_ps(ct, st), _mm_sub_ps(ct, st))
    }

    #[target_feature(enable = "avx2")]
    fn mdct_long_avx2_impl(out: &mut [f32; 18], inp: &[f32; 18]) {
        mdct_long_six(out, inp);
        let [c0, c1, c2, c3, c4, c5, c6, c7] = CX;
        let reversed = |v: __m128| _mm_shuffle_ps::<0b00_01_10_11>(v, v);

        let in0 = load4(&inp[0..]); // in0 in1 in2 in3
        let in8 = reversed(load4(&inp[5..])); // in8 in7 in6 in5
        let in9 = load4(&inp[9..]); // in9 in10 in11 in12
        let in17 = reversed(load4(&inp[14..])); // in17 in16 in15 in14

        // ts5 ts6 ts7 ts8, tc1 tc2 tc3 tc4, where the C code has
        // ts6 * cx7 + in4 and tc2 * cx6 from here on
        let v = _mm256_set_m128(_mm_sub_ps(in17, in9), _mm_add_ps(in0, in8));
        let v = _mm256_mul_ps(v, _mm256_setr_ps(1.0, c7, 1.0, 1.0, 1.0, c6, 1.0, 1.0));
        let v = _mm256_blend_ps::<0b0000_0010>(v, _mm256_add_ps(v, _mm256_set1_ps(inp[4])));
        let (sum, dif) = three_pairs(
            v,
            _mm256_setr_ps(c0, c1, c2, 0.0, -c4, -c5, c3, 0.0),
            _mm256_setr_ps(0.0, -0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 0.0),
            _mm256_setr_ps(c1, -c2, c0, 0.0, -c5, -c3, c4, 0.0),
            _mm256_setr_ps(c2, c0, -c1, 0.0, c3, c4, -c5, 0.0),
        );
        let pairs = _mm_unpacklo_ps(sum, dif);
        store_low2(&mut out[1..], pairs);
        store_high2(&mut out[9..], pairs);
        store_low2(&mut out[13..], _mm_unpackhi_ps(sum, dif));

        // ts1 ts2 ts3 ts4, tc5 tc6 tc7 tc8, where the C code has ts2 * cx6
        // and in13 - tc6 * cx7 from here on
        let v = _mm256_set_m128(_mm_add_ps(in17, in9), _mm_sub_ps(in8, in0));
        let v = _mm256_mul_ps(v, _mm256_setr_ps(1.0, c6, 1.0, 1.0, 1.0, c7, 1.0, 1.0));
        let v = _mm256_blend_ps::<0b0010_0000>(v, _mm256_sub_ps(_mm256_set1_ps(inp[13]), v));
        let (sum, dif) = three_pairs(
            v,
            _mm256_setr_ps(c3, -c5, -c4, 0.0, c2, c1, c0, 0.0),
            _mm256_setr_ps(-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0),
            _mm256_setr_ps(c4, -c3, -c5, 0.0, c0, -c2, c1, 0.0),
            _mm256_setr_ps(c5, -c4, -c3, 0.0, c1, -c0, -c2, 0.0),
        );
        let pairs = _mm_unpacklo_ps(sum, dif);
        store_low2(&mut out[3..], pairs);
        store_high2(&mut out[7..], pairs);
        store_low2(&mut out[15..], _mm_unpackhi_ps(sum, dif));
    }

    /// `mdct_long` for a unit with AVX2, with the results of
    /// [`super::mdct_long_c`]: three pairs of outputs at a time.
    pub fn mdct_long_avx2(out: &mut [f32; 18], inp: &[f32; 18]) {
        // SAFETY: `setup_mdct()` installs it only for a unit with AVX2,
        // which is set only when detection found AVX2.
        unsafe { mdct_long_avx2_impl(out, inp) }
    }

    #[target_feature(enable = "avx512f")]
    fn mdct_long_avx512_impl(out: &mut [f32; 18], inp: &[f32; 18]) {
        mdct_long_six(out, inp);
        let [c0, c1, c2, c3, c4, c5, c6, c7] = CX;

        let a = load16(&inp[..]); // in0 ..= in15
        let b = load16(&inp[2..]); // in2 ..= in17: index 16 + j is in(j + 2)
        let u = _mm512_permutex2var_ps(
            a,
            _mm512_setr_epi32(0, 1, 2, 3, 31, 30, 15, 14, 31, 30, 15, 14, 8, 7, 6, 5),
            b,
        );
        let v = _mm512_permutexvar_ps(
            _mm512_setr_epi32(8, 7, 6, 5, 9, 10, 11, 12, 9, 10, 11, 12, 0, 1, 2, 3),
            a,
        );
        // ts5 ts6 ts7 ts8, tc1 tc2 tc3 tc4, tc5 tc6 tc7 tc8, ts1 ts2 ts3 ts4
        let t = _mm512_mask_sub_ps(_mm512_add_ps(u, v), 0xf0f0, u, v);
        // From here on the C code has ts6 * cx7 + in4, tc2 * cx6,
        // in13 - tc6 * cx7 and ts2 * cx6.
        #[rustfmt::skip]
        let factors = _mm512_setr_ps(
            0.0, c7, 0.0, 0.0, 0.0, c6, 0.0, 0.0, 0.0, c7, 0.0, 0.0, 0.0, c6, 0.0, 0.0,
        );
        let scaled = _mm512_mask_mul_ps(t, 0x2222, t, factors);
        let extra = _mm512_permutexvar_ps(
            _mm512_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0, 0, 13, 0, 0, 0, 0, 0, 0),
            a,
        );
        let t = _mm512_mask_add_ps(scaled, 0x0002, scaled, extra);
        let t = _mm512_mask_sub_ps(t, 0x0200, extra, scaled);

        // Lanes 0 ..= 5 hold ct and lanes 8 ..= 13 st of the pairs
        // (1, 2), (9, 10), (13, 14), (3, 4), (7, 8), (15, 16).
        let pick = |i: [i32; 4]| {
            #[rustfmt::skip]
            let lanes = _mm512_setr_epi32(
                i[0], i[0], i[0], i[1], i[1], i[1], 0, 0,
                i[2], i[2], i[2], i[3], i[3], i[3], 0, 0,
            );
            _mm512_permutexvar_ps(lanes, t)
        };
        #[rustfmt::skip]
        let k0 = _mm512_setr_ps(
            c0, c1, c2, c3, -c5, -c4, 0.0, 0.0, -c4, -c5, c3, c2, c1, c0, 0.0, 0.0,
        );
        #[rustfmt::skip]
        let k1 = _mm512_setr_ps(
            c1, -c2, c0, c4, -c3, -c5, 0.0, 0.0, -c5, -c3, c4, c0, -c2, c1, 0.0, 0.0,
        );
        #[rustfmt::skip]
        let k2 = _mm512_setr_ps(
            c2, c0, -c1, c5, -c4, -c3, 0.0, 0.0, c3, c4, -c5, c1, -c0, -c2, 0.0, 0.0,
        );
        // the lanes whose formula subtracts b
        const MINUS_B: __mmask16 = 0x240e;
        let acc = _mm512_mul_ps(pick([4, 8, 0, 12]), k0);
        let b = pick([5, 9, 1, 13]);
        let acc = _mm512_mask_sub_ps(_mm512_add_ps(acc, b), MINUS_B, acc, b);
        let acc = _mm512_add_ps(acc, _mm512_mul_ps(pick([6, 10, 2, 14]), k1));
        let acc = _mm512_add_ps(acc, _mm512_mul_ps(pick([7, 11, 3, 15]), k2));

        // st under ct
        let st = _mm512_shuffle_f32x4::<0b01_00_11_10>(acc, acc);
        let sum = _mm512_add_ps(acc, st);
        let dif = _mm512_sub_ps(acc, st);
        // out[1] ..= out[16], but for the four that are already there
        let outputs = _mm512_permutex2var_ps(
            sum,
            _mm512_setr_epi32(0, 16, 3, 19, 0, 0, 4, 20, 1, 17, 0, 0, 2, 18, 5, 21),
            dif,
        );
        store_lanes(&mut out[1..], 0xf3cf, outputs);
    }

    /// `mdct_long` for a unit with AVX-512F, with the results of
    /// [`super::mdct_long_c`]: the six pairs of outputs at once.
    pub fn mdct_long_avx512(out: &mut [f32; 18], inp: &[f32; 18]) {
        // SAFETY: `setup_mdct()` installs it only for a unit with AVX-512F,
        // which is set only when detection found it.
        unsafe { mdct_long_avx512_impl(out, inp) }
    }
}

/// Polyphase filterbank: turns one granule of PCM into 18 rows of 32 subband
/// samples per channel.
///
/// `subband` is upstream's `float [channels][18][SBLIMIT]`; `mfbuf` starts at
/// a `float [channels][4][576]`.
///
/// Ported from `pfb()` in newmdct.c.
pub fn pfb(ro: &Ro, subband: &mut [f32], mfbuf: &[f32]) {
    for ch in 0..ro.channels_out as usize {
        let mut samp = ch * 18 * 32;
        let mut wk = ch * 4 * 576 + 286;

        for _ in 0..18 / 2 {
            let xs = &mfbuf[wk - WINDOW_X1..wk - WINDOW_X1 + WINDOW_LEN];
            let a = &mut subband[samp..samp + 64];
            (ro.fns.mdct.window_subband_sub1)(xs, a);
            window_subband_sub2(xs, a);
            samp += 64;
            wk += 64;
        }
    }
}

/// Reorder the three short blocks (by Takehiro TOMINAGA): within each
/// scalefactor band, data is given for successive time windows, beginning
/// with window 0 and ending with window 2. Within each window, the quantized
/// values are then arranged in order of increasing frequency.
///
/// Ported from `freorder()` in newmdct.c.
fn freorder(ro: &Ro, ix_orig: &mut [f32; 576]) {
    let scalefac_band = &ro.scalefac_band.s;
    let mut ix = [0.0f32; 576];
    let mut j = 0;
    for sfb in 0..crate::state::SBMAX_S {
        let start = scalefac_band[sfb] as usize;
        let end = scalefac_band[sfb + 1] as usize;
        for window in 0..3 {
            for i in start..end {
                ix[j] = ix_orig[3 * i + window];
                j += 1;
            }
        }
    }
    // Only the part below the lowpass is copied back; the rest keeps the
    // values in the order mdct() wrote them.
    let ixend = ro.ixend as usize;
    ix_orig[..ixend].copy_from_slice(&ix[..ixend]);
}

/// The lines of the first band above the lowpass that the transition band
/// keeps (`ro.foldfix`).
pub const EDGE_LINES: usize = EDGE_TAPER_L.len();

/// Gains of the transition band in a long block: the 8 lines the aliasing
/// butterfly pairs with the band below stay whole, and 4 more lines fade out
/// (a raised cosine), since a step between neighbouring MDCT lines would
/// itself leave images of a tone, a line or two away from it.
static EDGE_TAPER_L: [f32; 12] = [
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    0.904_508_5,
    0.654_508_5,
    0.345_491_5,
    0.095_491_5,
];

/// The same gains for a short block, whose lines are three long lines wide.
static EDGE_TAPER_S: [f32; 6] = [1.0, 1.0, 0.968_169_5, 0.365_163_8, 0.0, 0.0];

/// MDCT of one granule: from the subband samples of the previous granule
/// (`subband0`) and the current one (`subband1`), both upstream's
/// `float [channels][18][SBLIMIT]`, to the spectrum `xr`.
///
/// Ported from `mdct()` in newmdct.c.
///
/// # The transition band (`ro.foldfix`), not in upstream
///
/// Upstream's lowpass zeroes every subband from `lowpass_band` on. The
/// polyphase filterbank lets a tone near the edge of a subband into both
/// neighbours, mirrored at the edge in one of them, and the decoder cancels
/// the mirror image only if it gets both. With the upper one zeroed, a tone
/// up to some 300 Hz above the lowpass comes out mirrored below it, louder
/// than the tone itself (19.35 kHz at 192 kbps: 19.24 kHz, 9 dB below the
/// input), and a tone just below the lowpass gets an image above it. A sweep
/// therefore turns back down where it should fade out.
///
/// With `ro.foldfix` the first band above the lowpass is transformed like
/// the bands below, and its lines next to the edge are kept: the lines the
/// aliasing butterfly reaches, which hold the images, and a short fade-out.
/// The decoder can then cancel the images, and the lowpass ends in a
/// transition band some 450 Hz wide (at 44.1 kHz) above upstream's edge.
/// Nothing changes when there is no lowpass (`lowpass_band` 32).
pub fn mdct(
    ro: &Ro,
    xr: &mut [[f32; 576]; 2],
    subband0: &[f32],
    subband1: &[f32],
    block_type: &[i32; 2],
) {
    let mut work = Aligned([0.0f32; 18]);
    let lowpass_band = ro.lowpass_band;
    let highpass_band = ro.highpass_band;

    for ch in 0..ro.channels_out as usize {
        let xr_ch = &mut xr[ch];
        let block_type = block_type[ch];
        let mut mdct_enc = 0;
        if block_type == SHORT_TYPE {
            for band in 0..32 {
                let band0 = &subband0[ch * 576 + ORDER[band]..];
                let band1 = &subband1[ch * 576 + ORDER[band]..];

                let edge = ro.foldfix && band as i32 == lowpass_band;
                if (band as i32 >= lowpass_band && !edge) || band as i32 <= highpass_band {
                    xr_ch[mdct_enc..mdct_enc + 18].fill(0.0);
                } else {
                    for k in 0..3 {
                        // upstream's k runs from -3 to -1; this k is that + 3
                        let w = WINS[k];
                        let e = &mut xr_ch[mdct_enc + k * 3..];
                        e[0] = band0[(6 + k) * 32] * w - band0[(11 - k) * 32];
                        e[9] = band0[(17 - k) * 32] * w + band0[(12 + k) * 32];
                        e[1] = band0[(12 + k) * 32] * w - band0[(17 - k) * 32];
                        e[10] = band1[(5 - k) * 32] * w + band1[k * 32];
                        e[2] = band1[k * 32] * w - band1[(5 - k) * 32];
                        e[11] = band1[(11 - k) * 32] * w + band1[(6 + k) * 32];
                    }
                    mdct_short(&mut xr_ch[mdct_enc..mdct_enc + 18]);
                    if edge {
                        // three windows per line
                        for (lines, gain) in xr_ch[mdct_enc..mdct_enc + 18]
                            .chunks_exact_mut(3)
                            .zip(EDGE_TAPER_S)
                        {
                            for line in lines {
                                *line *= gain;
                            }
                        }
                    }
                }
                mdct_enc += 18;
            }
            freorder(ro, xr_ch);
        } else {
            for band in 0..lowpass_band.max(0) as usize {
                let band0 = &subband0[ch * 576 + ORDER[band]..];
                let band1 = &subband1[ch * 576 + ORDER[band]..];

                if band as i32 <= highpass_band {
                    xr_ch[mdct_enc..mdct_enc + 18].fill(0.0);
                } else {
                    if block_type == NORM_TYPE {
                        prev_mdct_long_norm(&mut work, band0, band1);
                    } else {
                        prev_mdct_long_edge(&mut work, block_type, band0, band1);
                    }
                    let out = xr_ch[mdct_enc..].first_chunk_mut::<18>().unwrap();
                    (ro.fns.mdct.mdct_long)(out, &work);
                }
                // Perform aliasing reduction butterfly
                if band > 0 {
                    next_mdct_long(xr_ch, mdct_enc);
                }
                mdct_enc += 18;
            }
            if lowpass_band < 32 && ro.foldfix {
                let band = lowpass_band.max(0) as usize;
                let mut edge = [0.0f32; 18];
                if band as i32 > highpass_band {
                    let band0 = &subband0[ch * 576 + ORDER[band]..];
                    let band1 = &subband1[ch * 576 + ORDER[band]..];
                    if block_type == NORM_TYPE {
                        prev_mdct_long_norm(&mut work, band0, band1);
                    } else {
                        prev_mdct_long_edge(&mut work, block_type, band0, band1);
                    }
                    (ro.fns.mdct.mdct_long)(&mut edge, &work);
                }
                xr_ch[mdct_enc..ro.ixend as usize].fill(0.0);
                for ((line, value), gain) in
                    xr_ch[mdct_enc..].iter_mut().zip(edge).zip(EDGE_TAPER_L)
                {
                    *line = value * gain;
                }
                if band > 0 {
                    next_mdct_long(xr_ch, mdct_enc);
                }
            } else if lowpass_band < 32 {
                // The band above the lowpass is zeroed up to ixend, and the
                // butterfly then mirrors the top 8 lines of the last kept
                // band into it; that is why ixend lies 8 lines above the
                // lowpass band.
                xr_ch[mdct_enc..ro.ixend as usize].fill(0.0);
                next_mdct_long(xr_ch, mdct_enc);
            }
        }
    }
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod tests {
    use std::hint::black_box;

    use super::*;
    use crate::api::MU_T_MMX;
    use crate::takehiro::bench::ns_per_call;
    use crate::testdump::assert_f32_bits_eq;

    pub(super) type MdctLongFn = fn(&mut [f32; 18], &[f32; 18]);
    pub(super) type Sub1Fn = fn(&[f32], &mut [f32]);

    /// xorshift32, as in the test signals.
    struct Rng(u32);

    impl Rng {
        fn next(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }

        /// A value in -1.0 .. 1.0.
        fn signed(&mut self) -> f32 {
            (self.next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        }
    }

    /// Sample windows for every version of `window_subband_sub1`: PCM
    /// values of full scale, quiet ones, and fractions.
    fn windows() -> Vec<[f32; WINDOW_LEN]> {
        let mut rng = Rng(0x6C8E_9CF5);
        (0..24)
            .map(|round| {
                let mut xs = [0.0f32; WINDOW_LEN];
                for x in xs.iter_mut() {
                    *x = match round % 3 {
                        0 => (rng.signed() * 32768.0).round(),
                        1 => (rng.signed() * 40.0).round(),
                        _ => rng.signed() * 1000.0,
                    };
                }
                xs
            })
            .collect()
    }

    /// Inputs for every version of `mdct_long`, of several sizes.
    fn mdct_inputs() -> Vec<[f32; 18]> {
        let mut rng = Rng(0x2F6E_2B1D);
        (0..400)
            .map(|round| {
                let scale = [30000.0f32, 100.0, 1.0, 1e-4][round % 4];
                let mut inp = [0.0f32; 18];
                inp.iter_mut().for_each(|x| *x = rng.signed() * scale);
                inp
            })
            .collect()
    }

    /// The outputs of `window_subband_sub1`: the assembly also writes the
    /// other four of the 64, which `window_subband_sub2()` replaces.
    pub(super) fn sub1_outputs() -> impl Iterator<Item = usize> {
        (0..30).chain(32..62)
    }

    #[test]
    fn window_subband_sub1_sse_gives_the_bits_of_c() {
        for xs in windows() {
            let mut want = [-7.0f32; 64];
            let mut got = [-7.0f32; 64];
            window_subband_sub1_c(&xs, &mut want);
            simd::window_subband_sub1_sse(&xs, &mut got);
            // all 64: neither version writes outside its outputs
            assert_f32_bits_eq("a", &got, &want);
            assert!(sub1_outputs().all(|i| got[i] != -7.0));
        }
    }

    /// The versions of `window_subband_sub1` for AVX2 and AVX-512 that this
    /// CPU can run.
    pub(super) fn sub1_avx_versions() -> Vec<(&'static str, Sub1Fn)> {
        let mut versions: Vec<(&'static str, Sub1Fn)> = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                versions.push(("AVX2", avx::window_subband_sub1_avx2));
            }
            if is_x86_feature_detected!("avx512f") {
                versions.push(("AVX-512", avx::window_subband_sub1_avx512));
            }
        }
        versions
    }

    /// The versions of `mdct_long` for AVX2 and AVX-512 that this CPU can
    /// run.
    pub(super) fn mdct_long_avx_versions() -> Vec<(&'static str, MdctLongFn)> {
        let mut versions: Vec<(&'static str, MdctLongFn)> = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx2") {
                versions.push(("AVX2", avx::mdct_long_avx2));
            }
            if is_x86_feature_detected!("avx512f") {
                versions.push(("AVX-512", avx::mdct_long_avx512));
            }
        }
        versions
    }

    #[test]
    fn window_subband_sub1_avx_gives_the_bits_of_c() {
        let mut inputs = windows();
        // zeros of both signs, and one sample at a time: sums of zeros,
        // whose sign depends on the order of the operations
        inputs.push([0.0; WINDOW_LEN]);
        inputs.push([-0.0; WINDOW_LEN]);
        for at in (0..WINDOW_LEN).step_by(7) {
            let mut xs = [0.0f32; WINDOW_LEN];
            xs[at] = if at % 2 == 0 { 12345.0 } else { -321.0 };
            inputs.push(xs);
        }
        for xs in inputs {
            let mut want = [-7.0f32; 64];
            window_subband_sub1_c(&xs, &mut want);
            for (name, sub1) in sub1_avx_versions() {
                let mut got = [-7.0f32; 64];
                sub1(&xs, &mut got);
                // all 64: no version writes outside its outputs
                assert_f32_bits_eq(name, &got, &want);
            }
        }
    }

    #[test]
    fn mdct_long_avx_gives_the_bits_of_c() {
        let mut inputs = mdct_inputs();
        // zeros of both signs, and one value at a time
        inputs.push([0.0; 18]);
        inputs.push([-0.0; 18]);
        for at in 0..18 {
            for value in [1.0f32, -1.0, 3.5e4, -1e-30] {
                let mut inp = [0.0f32; 18];
                inp[at] = value;
                inputs.push(inp);
                let mut inp = [-0.0f32; 18];
                inp[at] = value;
                inputs.push(inp);
            }
        }
        for inp in inputs {
            let mut want = [0.0f32; 18];
            mdct_long_c(&mut want, &inp);
            for (name, mdct_long) in mdct_long_avx_versions() {
                let mut got = [f32::NAN; 18];
                mdct_long(&mut got, &inp);
                assert_f32_bits_eq(&format!("{name}: {inp:?}"), &got, &want);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_window_subband_sub1() {
        let mut versions: Vec<(&str, Sub1Fn)> = vec![("scalar", window_subband_sub1_c)];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("sse") {
            versions.push(("SSE", simd::window_subband_sub1_sse));
        }
        versions.extend(sub1_avx_versions());
        let xs = windows()[0];
        let mut a = [0.0f32; 64];
        println!("window_subband_sub1: ns per call");
        for (name, sub1) in versions {
            let ns = ns_per_call(|| sub1(black_box(&xs), black_box(&mut a)));
            println!("  {name:8} {ns:8.1}");
        }
    }

    #[test]
    #[ignore]
    fn bench_mdct_long() {
        let mut versions: Vec<(&str, MdctLongFn)> = vec![("scalar", mdct_long_c)];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("sse2") {
            versions.push(("SSE2", simd::mdct_long_sse2));
        }
        versions.extend(mdct_long_avx_versions());
        let inputs = mdct_inputs();
        // a granule of one channel
        let inputs = &inputs[..32];
        let mut out = [0.0f32; 18];
        println!("mdct_long: ns per call");
        for (name, mdct_long) in versions {
            let ns = ns_per_call(|| {
                for inp in inputs {
                    mdct_long(black_box(&mut out), black_box(inp));
                }
            });
            println!("  {name:8} {:8.2}", ns / inputs.len() as f64);
        }
    }

    /// The outputs `mdct_long_SSE2` computes with the operations of the C
    /// version in the same order.
    const MDCT_LONG_SAME: [usize; 6] = [0, 5, 6, 11, 12, 17];

    #[test]
    fn mdct_long_sse2_stays_close_to_c() {
        let mut differing = 0;
        for inp in mdct_inputs() {
            let mut want = [0.0f32; 18];
            let mut got = [f32::NAN; 18];
            mdct_long_c(&mut want, &inp);
            simd::mdct_long_sse2(&mut got, &inp);
            let scale = inp.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            for i in 0..18 {
                if MDCT_LONG_SAME.contains(&i) {
                    assert_eq!(got[i].to_bits(), want[i].to_bits(), "out[{i}] of {inp:?}");
                } else {
                    assert!(
                        (got[i] - want[i]).abs() <= scale * 4e-6,
                        "out[{i}] of {inp:?}: {:e}, C {:e}",
                        got[i],
                        want[i]
                    );
                    differing += (got[i].to_bits() != want[i].to_bits()) as usize;
                }
            }
        }
        // The other twelve add in another order, and it shows.
        assert!(differing > 0);
    }

    #[test]
    fn setup_follows_the_unit_bits() {
        let mdct_long_c: MdctLongFn = mdct_long_c;
        let mdct_long_sse2: MdctLongFn = simd::mdct_long_sse2;
        let sub1_c: Sub1Fn = window_subband_sub1_c;
        let sub1_sse: Sub1Fn = simd::window_subband_sub1_sse;
        let mdct_long_avx2: MdctLongFn = avx::mdct_long_avx2;
        let mdct_long_avx512: MdctLongFn = avx::mdct_long_avx512;
        let sub1_avx2: Sub1Fn = avx::window_subband_sub1_avx2;
        let sub1_avx512: Sub1Fn = avx::window_subband_sub1_avx512;
        let sse = MU_T_MMX | MU_T_SSE | MU_T_SSE2;
        let mut ro = Ro::zeroed();
        for (unit, mdct_long, sub1) in [
            (
                sse | MU_T_AVX2 | crate::api::MU_T_AVX512,
                mdct_long_avx512,
                sub1_avx512,
            ),
            (
                sse | MU_T_AVX2 | MU_T_AVX512F,
                mdct_long_avx512,
                sub1_avx512,
            ),
            // AVX-512 subsets without AVX-512F do not make an AVX-512 unit
            (
                sse | MU_T_AVX2 | crate::api::MU_T_AVX512VL | crate::api::MU_T_AVX512BW,
                mdct_long_avx2,
                sub1_avx2,
            ),
            (sse | MU_T_AVX2, mdct_long_avx2, sub1_avx2),
            (MU_T_SSE | MU_T_SSE2, mdct_long_sse2, sub1_sse),
            (MU_T_SSE2, mdct_long_sse2, sub1_sse),
            (MU_T_SSE | MU_T_MMX, mdct_long_c, sub1_sse),
            (MU_T_MMX, mdct_long_c, sub1_c),
            (0, mdct_long_c, sub1_c),
        ] {
            setup_mdct(&mut ro, unit);
            assert!(
                std::ptr::fn_addr_eq(ro.fns.mdct.mdct_long, mdct_long),
                "mdct_long for unit {unit:#x}"
            );
            assert!(
                std::ptr::fn_addr_eq(ro.fns.mdct.window_subband_sub1, sub1),
                "window_subband_sub1 for unit {unit:#x}"
            );
        }
    }
}
