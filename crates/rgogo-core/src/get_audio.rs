/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! Ported from `engine/get_audio.c`.

use crate::api::{MU_T_AVX2, MU_T_AVX512F, MU_T_SSE};
use crate::state::{BLKSIZE, ENCDELAY, InputDevice, MDCTDELAY, Ro, RwInput};

/// The unit bits of the extensions that `dist_mfbuf_mpeg1stereo_avx512` is
/// compiled for: AVX-512F alone.
const AVX512_BITS: u32 = MU_T_AVX512F;

/// The function pointer `dist_mfbuf` of vfta.h.
#[derive(Clone, Copy)]
pub struct Fns {
    /// `(ro, rw, mfbuf)`: `mfbuf` is `float [2][4][576]`.
    pub dist_mfbuf: fn(&Ro, &RwInput, &mut [f32]),
}

impl Fns {
    pub fn scalar() -> Self {
        Self {
            dist_mfbuf: dist_mfbuf_c,
        }
    }
}

/// Converts the PCM of the current frame, and the look-ahead the FFT needs,
/// from `RW.fr0` .. `RW.fr2` to floats in the thread's `mfbuf`.
///
/// Ported from `dist_mfbuf_C()` in get_audio.c.
pub fn dist_mfbuf_c(ro: &Ro, rw: &RwInput, mfbuf: &mut [f32]) {
    const FFT_REST: usize = BLKSIZE - 224 - MDCTDELAY; // 752
    let buf = &rw.sample_buf[..];
    let (left, right) = mfbuf.split_at_mut(4 * 576);

    // (start in sample_buf, number of samples per channel) of each run
    let mut runs = [(0usize, 0usize); 3];
    let runs: &[(usize, usize)] = if ro.mode_gr == 2 {
        // 1904 (1152+BLKSIZE-224-MDCTDELAY) samples for MPEG-1
        runs[0] = (rw.fr0, 1152);
        runs[1] = (rw.fr1, FFT_REST);
        &runs[..2]
    } else {
        // 1328 (576+BLKSIZE-224-MDCTDELAY) samples for MPEG-2
        runs[0] = (rw.fr0, 576);
        runs[1] = (rw.fr1, 576);
        runs[2] = (rw.fr2, FFT_REST - 576);
        &runs[..3]
    };

    let mut out = 0;
    for &(start, count) in runs {
        if ro.n_channel == 1 {
            for i in 0..count {
                left[out + i] = buf[start + i] as f32;
            }
        } else if ro.channels_out == 2 {
            for i in 0..count {
                left[out + i] = buf[start + 2 * i] as f32;
                right[out + i] = buf[start + 2 * i + 1] as f32;
            }
        } else {
            for i in 0..count {
                let sum = buf[start + 2 * i] as f32 + buf[start + 2 * i + 1] as f32;
                left[out + i] = (0.5 * sum as f64) as f32;
            }
        }
        out += count;
    }
}

/// Ported from `setup_dist_mfbuf()` in get_audio.c. The versions for AVX-512
/// and AVX2 come first; upstream has none.
///
/// Upstream's branch for a CPU with 3DNow! (`dist_mfbuf_mpeg1stereo_E3DN`)
/// is left out: `have_unit()` never reports 3DNow!.
pub fn setup_dist_mfbuf(ro: &mut Ro, unit: u32) {
    ro.fns.pcm.dist_mfbuf = dist_mfbuf_c;
    if ro.mode_gr == 2 && ro.channels_out == 2 {
        if unit & AVX512_BITS == AVX512_BITS {
            ro.fns.pcm.dist_mfbuf = simd::dist_mfbuf_mpeg1stereo_avx512;
        } else if unit & MU_T_AVX2 != 0 {
            ro.fns.pcm.dist_mfbuf = simd::dist_mfbuf_mpeg1stereo_avx2;
        } else if unit & MU_T_SSE != 0 {
            ro.fns.pcm.dist_mfbuf = simd::dist_mfbuf_mpeg1stereo_sse;
        }
    }
}

/// On other architectures `have_unit()` reports no extension, so the setup
/// function never chooses these; the names stand for the scalar version to
/// keep the setup logic free of conditional compilation.
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
mod simd {
    pub use super::dist_mfbuf_c as dist_mfbuf_mpeg1stereo_avx2;
    pub use super::dist_mfbuf_c as dist_mfbuf_mpeg1stereo_avx512;
    pub use super::dist_mfbuf_c as dist_mfbuf_mpeg1stereo_sse;
}

/*
 * The routine of the module below is ported from engine/i386/quantizea.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 1999-2003 gogo-developer
 *
 *   with this signature on the routine ported here:
 *
 *   dist_mfbuf_mpeg1stereo_SSE:
 *       2001/12/06 shigeo
 */

/// The version of `dist_mfbuf` that upstream has in assembly for SSE.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{BLKSIZE, MDCTDELAY, Ro, RwInput};

    // Rust has no MMX intrinsics, so what upstream does in MMX registers is
    // done with SSE2 integer instructions here, also for a unit without SSE2
    // (the unit only says which of upstream's routines to reproduce). That
    // needs SSE2 on every CPU the build runs on.
    const _: () = assert!(
        cfg!(target_feature = "sse2"),
        "rgogo needs a target with SSE2 in its baseline"
    );

    #[target_feature(enable = "sse2")]
    fn dist_mfbuf_mpeg1stereo(rw: &RwInput, mfbuf: &mut [f32]) {
        const FFT_REST: usize = BLKSIZE - 224 - MDCTDELAY; // 752
        let (left, right) = mfbuf.split_at_mut(4 * 576);

        let mut out = 0;
        for (start, count) in [(rw.fr0, 1152), (rw.fr1, FFT_REST)] {
            let pcm = &rw.sample_buf[start..start + 2 * count];
            // four pairs of left and right at a time
            for pairs in pcm.chunks_exact(8) {
                // SAFETY: `pairs` is a chunk of eight 16-bit samples, and
                // the load needs no alignment.
                let v = unsafe { _mm_loadu_si128(pairs.as_ptr().cast()) };
                // Each 32-bit lane holds the left sample below the right
                // one; shifting sign-extends the one wanted.
                let l = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_slli_epi32(v, 16), 16));
                let r = _mm_cvtepi32_ps(_mm_srai_epi32(v, 16));
                store(&mut left[out..], l);
                store(&mut right[out..], r);
                out += 4;
            }
        }
    }

    #[target_feature(enable = "sse2")]
    fn store(dest: &mut [f32], v: __m128) {
        let dest: &mut [f32; 4] = dest.first_chunk_mut().expect("room for four values");
        // SAFETY: `dest` points at four floats, and the store needs no
        // alignment.
        unsafe { _mm_storeu_ps(dest.as_mut_ptr(), v) }
    }

    /// `dist_mfbuf` for MPEG-1 with two channels on a unit with SSE; the
    /// same results as [`super::dist_mfbuf_c`].
    ///
    /// Ported from `dist_mfbuf_mpeg1stereo_SSE` in quantizea.nas. Its MMX
    /// instructions (`pshufw`, `psrad`, `cvtpi2ps` on two samples) are SSE2
    /// ones on four samples here; the conversion is exact either way.
    pub fn dist_mfbuf_mpeg1stereo_sse(_ro: &Ro, rw: &RwInput, mfbuf: &mut [f32]) {
        // SAFETY: every target this is compiled for has SSE2 (asserted
        // above); `setup_dist_mfbuf()` installs it for a unit with SSE.
        unsafe { dist_mfbuf_mpeg1stereo(rw, mfbuf) }
    }

    #[target_feature(enable = "avx2")]
    fn dist_mfbuf_mpeg1stereo_avx2_impl(rw: &RwInput, mfbuf: &mut [f32]) {
        const FFT_REST: usize = BLKSIZE - 224 - MDCTDELAY; // 752
        let (left, right) = mfbuf.split_at_mut(4 * 576);

        let mut out = 0;
        for (start, count) in [(rw.fr0, 1152), (rw.fr1, FFT_REST)] {
            let pcm = &rw.sample_buf[start..start + 2 * count];
            // eight pairs of left and right at a time
            for pairs in pcm.chunks_exact(16) {
                // SAFETY: `pairs` is a chunk of 16 16-bit samples, and the
                // load needs no alignment.
                let v = unsafe { _mm256_loadu_si256(pairs.as_ptr().cast()) };
                let l = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(v, 16), 16));
                let r = _mm256_cvtepi32_ps(_mm256_srai_epi32(v, 16));
                let l_dest: &mut [f32; 8] = left[out..].first_chunk_mut().expect("in mfbuf");
                let r_dest: &mut [f32; 8] = right[out..].first_chunk_mut().expect("in mfbuf");
                // SAFETY: each destination points at eight floats, and the
                // stores need no alignment.
                unsafe {
                    _mm256_storeu_ps(l_dest.as_mut_ptr(), l);
                    _mm256_storeu_ps(r_dest.as_mut_ptr(), r);
                }
                out += 8;
            }
        }
    }

    /// `dist_mfbuf` for MPEG-1 with two channels on a unit with AVX2: the
    /// conversion of [`dist_mfbuf_mpeg1stereo_sse`] on eight pairs of
    /// samples at a time; the same results as [`super::dist_mfbuf_c`].
    /// Upstream has no such version.
    pub fn dist_mfbuf_mpeg1stereo_avx2(_ro: &Ro, rw: &RwInput, mfbuf: &mut [f32]) {
        // SAFETY: `setup_dist_mfbuf()` installs it only for a unit with
        // AVX2, which is set only when detection found AVX2.
        unsafe { dist_mfbuf_mpeg1stereo_avx2_impl(rw, mfbuf) }
    }

    #[target_feature(enable = "avx512f")]
    fn dist_mfbuf_mpeg1stereo_avx512_impl(rw: &RwInput, mfbuf: &mut [f32]) {
        const FFT_REST: usize = BLKSIZE - 224 - MDCTDELAY; // 752
        let (left, right) = mfbuf.split_at_mut(4 * 576);

        let mut out = 0;
        for (start, count) in [(rw.fr0, 1152), (rw.fr1, FFT_REST)] {
            let pcm = &rw.sample_buf[start..start + 2 * count];
            // 16 pairs of left and right at a time
            for pairs in pcm.chunks_exact(32) {
                // SAFETY: `pairs` is a chunk of 32 16-bit samples, and the
                // load needs no alignment.
                let v = unsafe { _mm512_loadu_si512(pairs.as_ptr().cast()) };
                let l = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 16), 16));
                let r = _mm512_cvtepi32_ps(_mm512_srai_epi32(v, 16));
                let l_dest: &mut [f32; 16] = left[out..].first_chunk_mut().expect("in mfbuf");
                let r_dest: &mut [f32; 16] = right[out..].first_chunk_mut().expect("in mfbuf");
                // SAFETY: each destination points at 16 floats, and the
                // stores need no alignment.
                unsafe {
                    _mm512_storeu_ps(l_dest.as_mut_ptr(), l);
                    _mm512_storeu_ps(r_dest.as_mut_ptr(), r);
                }
                out += 16;
            }
        }
    }

    /// `dist_mfbuf` for MPEG-1 with two channels on a unit with AVX-512F:
    /// 16 pairs of samples at a time; the same results as
    /// [`super::dist_mfbuf_c`]. Upstream has no such version.
    pub fn dist_mfbuf_mpeg1stereo_avx512(_ro: &Ro, rw: &RwInput, mfbuf: &mut [f32]) {
        // SAFETY: `setup_dist_mfbuf()` installs it only for a unit with
        // AVX-512F, which is set only when detection found it.
        unsafe { dist_mfbuf_mpeg1stereo_avx512_impl(rw, mfbuf) }
    }
}

/*
 * The function below is ported from file_io/gogo_io.c:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `readData()` of gogo_io.c into a buffer of shorts: reads up to
/// `2 * dst.len()` bytes over `dst` as the C code reads into memory, and
/// returns the number of bytes read. A trailing odd byte replaces the low
/// byte of its sample, as it does in memory on a little-endian machine.
fn read_data(device: &mut dyn InputDevice, dst: &mut [i16]) -> usize {
    let mut bytes = [0u8; 2 * 2 * 1152];
    let want = dst.len() * 2;
    let got = device.read(&mut bytes[..want]).min(want);
    for (sample, pair) in dst.iter_mut().zip(bytes[..got].chunks(2)) {
        *sample = match *pair {
            [lo, hi] => i16::from_le_bytes([lo, hi]),
            [lo] => i16::from_le_bytes([lo, sample.to_le_bytes()[1]]),
            _ => unreachable!(),
        };
    }
    got
}

/// Reads the first samples, ahead of the first frame.
///
/// The reason for `num_samples_to_encode = ENCDELAY + 288`: ENCDELAY is the
/// internal encoder delay. And then we have to add 288 because of the 50%
/// MDCT overlap. A 576 MDCT granule decodes to 1152 samples. To synthesize
/// the 576 samples centered under this granule we need the previous granule
/// for the first 288 samples (no problem), and the next granule for the next
/// 288 samples (not possible if this is last granule). So we need to pad with
/// 288 samples to make sure we can encode the 576 samples we are interested
/// in.
///
/// Ported from `get_audio_init()` in get_audio.c.
pub fn get_audio_init(ro: &Ro, rw: &mut RwInput) {
    let n_channel = ro.n_channel;

    rw.num_samples_read = 0;
    rw.num_samples_padding = -(MDCTDELAY as i32) - ro.framesize;
    // get_audio_init() reads 1152 samples ahead for the FFT, so 1152 zeros
    // come out at the end.
    rw.num_samples_to_encode = (ENCDELAY + 288 + 1152) as i32;

    rw.sample_buf.fill(0);
    let mut to_read = n_channel * (1152 - (ENCDELAY - MDCTDELAY) as i32);
    let mut can_read = to_read;
    if 0 < ro.n_sample && n_channel * ro.n_sample < can_read {
        can_read = n_channel * ro.n_sample;
    }
    rw.fr0 = 0;
    rw.fr1 = (n_channel * ro.framesize) as usize;
    rw.fr2 = (n_channel * ro.framesize * 2) as usize;
    rw.fr3 = usize::MAX;
    let start = rw.fr1 + n_channel as usize * (ENCDELAY - MDCTDELAY);
    let Some(device) = rw.device.as_deref_mut() else {
        return;
    };
    let mut iread = read_data(device, &mut rw.sample_buf[start..start + can_read as usize]) as i32;

    iread >>= 1; // iread /= sizeof(short)
    if n_channel == 2 {
        iread >>= 1;
        to_read >>= 1;
    }
    // subtract size of zero-filled region
    rw.num_samples_to_encode -= to_read - iread;

    rw.num_samples_read = rw.num_samples_read.wrapping_add(iread as u32);
}

/// Reads one frame of PCM into `RW.fr?`. Returns the number of samples per
/// channel that make up the frame, or 0 when nothing is left to encode.
///
/// Ported from `get_pcm()` in get_audio.c.
pub fn get_pcm(ro: &Ro, rw: &mut RwInput) -> i32 {
    let n_channel = ro.n_channel;

    if rw.num_samples_to_encode <= 0 {
        return 0;
    }

    let mut to_read = n_channel * ro.framesize;
    let mut can_read = to_read;
    if 0 < ro.n_sample {
        // C computes this in unsigned arithmetic and stores it in an int.
        let leftsample = (n_channel as u32)
            .wrapping_mul((ro.n_sample as u32).wrapping_sub(rw.num_samples_read))
            as i32;
        if leftsample < can_read {
            // the end of the data
            debug_assert!(leftsample >= 0);
            if leftsample < 0 {
                can_read = 0;
            } else {
                can_read = leftsample;
            }
        }
    }
    let fr0 = rw.fr0;
    let mut iread = if can_read > 0 {
        match rw.device.as_deref_mut() {
            Some(device) => {
                read_data(device, &mut rw.sample_buf[fr0..fr0 + can_read as usize]) as i32
            }
            None => 0,
        }
    } else {
        0
    };

    iread >>= 1; // iread /= sizeof(short)
    rw.num_samples_padding = rw
        .num_samples_padding
        .wrapping_add((to_read - iread) / n_channel);
    if iread != to_read {
        rw.sample_buf[fr0 + iread as usize..fr0 + to_read as usize].fill(0);
    }

    if ro.mode_gr == 2 {
        // shift out: afterwards fr0:fr1, and fr1 holds the data just read
        rw.fr2 = rw.fr0;
        rw.fr0 = rw.fr1;
        rw.fr1 = rw.fr2;
    } else {
        // shift out: afterwards fr0:fr1:fr2, and fr2 holds the data just read
        rw.fr3 = rw.fr0;
        rw.fr0 = rw.fr1;
        rw.fr1 = rw.fr2;
        rw.fr2 = rw.fr3;
    }

    if n_channel == 2 {
        iread >>= 1;
        to_read >>= 1;
    }
    rw.num_samples_read = rw.num_samples_read.wrapping_add(iread as u32);

    // subtract size of zero-filled region
    rw.num_samples_to_encode -= to_read - iread;
    if rw.num_samples_to_encode < 0 {
        // `num_samples_padding` is unsigned in C, so a count that is still
        // "negative" compares as a huge value here.
        if (rw.num_samples_padding as u32) < ro.framesize as u32 {
            rw.num_samples_padding = rw.num_samples_padding.wrapping_add(ro.framesize);
        }
        rw.num_samples_to_encode = 0;
    }

    to_read
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
mod tests {
    use std::hint::black_box;

    use super::*;
    use crate::api::{MU_T_MMX, MU_T_SSE2};
    use crate::state::MFBUF_LEN;
    use crate::takehiro::bench::ns_per_call;
    use crate::testdump::assert_f32_bits_eq;

    pub(super) type DistMfbufFn = fn(&Ro, &RwInput, &mut [f32]);

    fn stereo_ro() -> Ro {
        let mut ro = Ro::zeroed();
        ro.mode_gr = 2;
        ro.channels_out = 2;
        ro.n_channel = 2;
        ro
    }

    /// PCM for every version of `dist_mfbuf`: a full `RW.sample_buf` of
    /// samples over the whole range of a short, the ends of the range among
    /// them.
    fn pcm() -> Box<[i16; 2 * 2 * 1152]> {
        let mut buf = Box::new([0i16; 2 * 2 * 1152]);
        let mut x = 0x1357_9BDFu32;
        for (i, s) in buf.iter_mut().enumerate() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *s = match i % 97 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => -1,
                3 => 0,
                _ => (x >> 16) as i16,
            };
        }
        buf
    }

    #[test]
    fn dist_mfbuf_sse_gives_the_floats_of_c() {
        let ro = stereo_ro();
        let mut rw = RwInput::new();
        rw.sample_buf = pcm();
        // The two orders in which get_pcm() leaves the halves of the buffer.
        for (fr0, fr1) in [(0, 2 * 1152), (2 * 1152, 0)] {
            rw.fr0 = fr0;
            rw.fr1 = fr1;
            let mut want = vec![-7.0f32; MFBUF_LEN];
            let mut got = vec![-7.0f32; MFBUF_LEN];
            dist_mfbuf_c(&ro, &rw, &mut want);
            simd::dist_mfbuf_mpeg1stereo_sse(&ro, &rw, &mut got);
            assert_f32_bits_eq("mfbuf", &got, &want);
            // 1904 samples of each channel, and nothing after them
            assert!(got[1903] != -7.0 && got[1904] == -7.0);
            assert!(got[4 * 576 + 1903] != -7.0 && got[4 * 576 + 1904] == -7.0);
        }
    }

    /// The versions of `dist_mfbuf` for AVX2 and AVX-512 that this CPU can
    /// run.
    pub(super) fn avx_versions() -> Vec<(&'static str, DistMfbufFn)> {
        let mut versions: Vec<(&'static str, DistMfbufFn)> = Vec::new();
        if is_x86_feature_detected!("avx2") {
            versions.push(("AVX2", simd::dist_mfbuf_mpeg1stereo_avx2));
        }
        if is_x86_feature_detected!("avx512f") {
            versions.push(("AVX-512", simd::dist_mfbuf_mpeg1stereo_avx512));
        }
        versions
    }

    #[test]
    fn dist_mfbuf_avx_gives_the_floats_of_c() {
        let ro = stereo_ro();
        let mut rw = RwInput::new();
        rw.sample_buf = pcm();
        // The two orders in which get_pcm() leaves the halves of the buffer.
        for (fr0, fr1) in [(0, 2 * 1152), (2 * 1152, 0)] {
            rw.fr0 = fr0;
            rw.fr1 = fr1;
            let mut want = vec![-7.0f32; MFBUF_LEN];
            dist_mfbuf_c(&ro, &rw, &mut want);
            for (name, dist_mfbuf) in avx_versions() {
                let mut got = vec![-7.0f32; MFBUF_LEN];
                dist_mfbuf(&ro, &rw, &mut got);
                // the whole buffer: nothing but the samples is written
                assert_f32_bits_eq(name, &got, &want);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_dist_mfbuf() {
        let mut versions: Vec<(&str, DistMfbufFn)> = vec![("scalar", dist_mfbuf_c)];
        if is_x86_feature_detected!("sse2") {
            versions.push(("SSE", simd::dist_mfbuf_mpeg1stereo_sse));
        }
        versions.extend(avx_versions());
        let ro = stereo_ro();
        let mut rw = RwInput::new();
        rw.sample_buf = pcm();
        rw.fr0 = 0;
        rw.fr1 = 2 * 1152;
        let mut mfbuf = vec![0.0f32; MFBUF_LEN];
        println!("dist_mfbuf, MPEG-1 with two channels (1904 samples of each): ns per call");
        for (name, dist_mfbuf) in versions {
            let ns = ns_per_call(|| {
                dist_mfbuf(black_box(&ro), black_box(&rw), black_box(&mut mfbuf));
            });
            println!("  {name:8} {ns:8.1}");
        }
    }

    #[test]
    fn setup_puts_the_avx_versions_first() {
        use crate::api::{MU_T_AVX512, MU_T_AVX512BW, MU_T_AVX512VL};
        let scalar: DistMfbufFn = dist_mfbuf_c;
        let avx2: DistMfbufFn = simd::dist_mfbuf_mpeg1stereo_avx2;
        let avx512: DistMfbufFn = simd::dist_mfbuf_mpeg1stereo_avx512;
        let sse = MU_T_MMX | MU_T_SSE | MU_T_SSE2;
        for (mode_gr, channels_out) in [(2, 2), (2, 1), (1, 2), (1, 1)] {
            for (unit, version) in [
                (sse | MU_T_AVX2 | MU_T_AVX512, avx512),
                (sse | MU_T_AVX2 | MU_T_AVX512F, avx512),
                // AVX-512 subsets without AVX-512F do not make an AVX-512
                // unit
                (sse | MU_T_AVX2 | MU_T_AVX512VL | MU_T_AVX512BW, avx2),
                (sse | MU_T_AVX2, avx2),
            ] {
                let mut ro = Ro::zeroed();
                ro.mode_gr = mode_gr;
                ro.channels_out = channels_out;
                // whatever an earlier setup left
                ro.fns.pcm.dist_mfbuf = avx512;
                setup_dist_mfbuf(&mut ro, unit);
                let want = if mode_gr == 2 && channels_out == 2 {
                    version
                } else {
                    scalar
                };
                assert!(
                    std::ptr::fn_addr_eq(ro.fns.pcm.dist_mfbuf, want),
                    "mode_gr {mode_gr}, {channels_out} channels, unit {unit:#x}"
                );
            }
        }
    }

    #[test]
    fn setup_follows_the_unit_bits_and_the_mode() {
        let scalar: DistMfbufFn = dist_mfbuf_c;
        let sse: DistMfbufFn = simd::dist_mfbuf_mpeg1stereo_sse;
        for (mode_gr, channels_out) in [(2, 2), (2, 1), (1, 2), (1, 1)] {
            for unit in [0, MU_T_MMX, MU_T_SSE2, MU_T_SSE, MU_T_SSE | MU_T_SSE2] {
                let mut ro = Ro::zeroed();
                ro.mode_gr = mode_gr;
                ro.channels_out = channels_out;
                // whatever an earlier setup left
                ro.fns.pcm.dist_mfbuf = sse;
                setup_dist_mfbuf(&mut ro, unit);
                let want = if mode_gr == 2 && channels_out == 2 && unit & MU_T_SSE != 0 {
                    sse
                } else {
                    scalar
                };
                assert!(
                    std::ptr::fn_addr_eq(ro.fns.pcm.dist_mfbuf, want),
                    "mode_gr {mode_gr}, {channels_out} channels, unit {unit:#x}"
                );
            }
        }
    }
}
