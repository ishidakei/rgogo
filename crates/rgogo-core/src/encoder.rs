/*
 *	LAME MP3 encoding engine
 *
 *	Copyright (c) 1999 Mark Taylor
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

//! Encoding of one frame. Ported from `engine/encoder.c`.
//!
//! Upstream compiles encoder.c twice, once for the single-threaded encoder
//! and once, with `MT_ENCODER` defined, for the multithreaded one. The two
//! differ in how the subband samples pass from one frame to the next and in
//! the mutexes the multithreaded one takes between the steps of a frame.
//! Here the steps are functions shared by both ([`Frame`]'s methods), and
//! [`lame_encode_mp3_frame`] and [`lame_encode_mp3_frame_multi`] are the two
//! drivers.
//!
//! ```text
//!                        gr 0            gr 1
//! mfbuf:           |--------------|---------------|-------------|-------------|
//! MDCT output:  |--------------|---------------|-------------|
//!
//! FFT's                    <---------1024---------->
//!                                          <---------1024-------->
//! ```
//!
//! mfbuf is a buffer of PCM data, size = MP3 framesize. The encoder acts on
//! `mfbuf[ch][0]`, but output is delayed by MDCTDELAY, so the MDCT
//! coefficients are from `mfbuf[ch][-MDCTDELAY]`.
//!
//! The psy-model FFT has a 1 granule delay, so we feed it data for the next
//! granule. The FFT is centered over the granule: 224+576+224, so the FFT
//! starts at 576-224-MDCTDELAY = 576-FFTOFFSET.
//!
//! - MPEG2: FFT ends at BLKSIZE+576-224-MDCTDELAY
//! - MPEG1: FFT ends at BLKSIZE+2*576-224-MDCTDELAY (1904)

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::bitstream::format_bitstream;
use crate::newmdct::{mdct, pfb};
use crate::psymodel::l3psycho_anal;
use crate::quantize::{
    abr_iteration_loop, cbr_iteration_loop, iteration_finish, vbr_iteration_loop,
};
use crate::quantize_pvt::{calc_xmin_long, calc_xmin_short};
use crate::reservoir::resv_frame_end;
use crate::state::{
    BLKSIZE, BLKSIZE_S, IiiPsyRatio, IterationLoop, JOINT_STEREO, MPG_MD_LR_LR, MPG_MD_MS_LR,
    NORM_TYPE, Ro, RwAth, RwInput, RwPad, RwPfb, RwPsy, RwQuant, RwStream, SHORT_TYPE, ThreadData,
    VBR_RH,
};
use crate::thread::Semaphore;
use crate::util::{adjust_ath, getframebits, pow};
use crate::vbrtag::add_vbr_frame;

/// Everything the encoding threads share: `RO` and `RW`.
///
/// Each member of `RW` that changes while encoding sits behind the mutex of
/// the critical region that uses it (`RW.mutex[]`): a multithreaded frame
/// passes through the regions in this order, taking the next mutex before it
/// gives up the current one, so frames stay in order in every region. The
/// regions that only keep the order, and guard no data, hold `()`.
pub struct Shared {
    /// `RO`: constant while encoding.
    pub ro: Ro,
    /// Region 0: reading PCM.
    pub input: Mutex<RwInput>,
    /// Region 1: padding and the polyphase filterbank.
    pub pad: Mutex<RwPad>,
    /// Region 2: the FFT; skipped without the psychoacoustic model.
    pub fft: Mutex<()>,
    /// Region 3: handing the subband samples to the next frame.
    pub pfb: Mutex<RwPfb>,
    /// Region 4: the psychoacoustic model.
    pub psy: Mutex<RwPsy>,
    /// Region 5: the MDCT.
    pub mdct: Mutex<()>,
    /// Region 6: ATH adjustment and the allowed noise.
    pub ath: Mutex<RwAth>,
    /// Region 7: quantization and the bit reservoir.
    pub quant: Mutex<RwQuant>,
    /// Region 8: the bitstream.
    pub stream: Mutex<RwStream>,

    /// `RW.semaphore[SEMAPHORE_STARTENCODE]`: keeps the threads asleep until
    /// encoding starts.
    pub start_encode: Semaphore,
    /// `RW.semaphore[SEMAPHORE_GETPCM_IN]`: `MPGE_processFrame()` lets one
    /// thread read one frame of PCM.
    pub getpcm_in: Semaphore,
    /// `RW.semaphore[SEMAPHORE_GETPCM_OUT]`: that thread has read it.
    pub getpcm_out: Semaphore,
    /// `RW.trackencode_flag`: the threads run by themselves
    /// (`MPGE_processTrack()`) instead of frame by frame.
    pub trackencode_flag: AtomicBool,
    /// `RW.termencode_flag`: the threads are to stop.
    pub termencode_flag: AtomicBool,
    /// `RW.getpcm_status`: what the last read of PCM by a thread came to.
    pub getpcm_status: AtomicI32,
    /// `RW.frameNum` and `RW.totalframes` for `MPGE_getConfigure()`, which
    /// reads them while the threads encode. The encoder counts in
    /// [`RwInput`] and copies the counts here.
    pub frame_num: Arc<AtomicI32>,
    pub totalframes: Arc<AtomicI32>,
}

/// `MG_FRAME` and `MG_COUNT_FRAME` for a thread that reports progress while
/// another one is inside `MPGE_processTrack()`, as the timer of upstream's
/// console encoder does.
#[derive(Clone)]
pub struct Progress {
    frame_num: Arc<AtomicI32>,
    totalframes: Arc<AtomicI32>,
}

impl Progress {
    /// `MG_FRAME`: the frames encoded so far.
    pub fn frame(&self) -> i32 {
        self.frame_num.load(Ordering::Relaxed)
    }

    /// `MG_COUNT_FRAME`: the frames of the whole input.
    pub fn count_frame(&self) -> i32 {
        self.totalframes.load(Ordering::Relaxed)
    }
}

impl Shared {
    pub fn new(ro: Ro) -> Self {
        Self {
            ro,
            input: Mutex::new(RwInput::new()),
            pad: Mutex::new(RwPad::default()),
            fft: Mutex::new(()),
            pfb: Mutex::new(RwPfb::new()),
            psy: Mutex::new(RwPsy::new()),
            mdct: Mutex::new(()),
            ath: Mutex::new(RwAth::default()),
            quant: Mutex::new(RwQuant::new()),
            stream: Mutex::new(RwStream::new()),
            start_encode: Semaphore::new(),
            getpcm_in: Semaphore::new(),
            getpcm_out: Semaphore::new(),
            trackencode_flag: AtomicBool::new(false),
            termencode_flag: AtomicBool::new(false),
            getpcm_status: AtomicI32::new(0),
            frame_num: Arc::new(AtomicI32::new(0)),
            totalframes: Arc::new(AtomicI32::new(0)),
        }
    }

    pub fn progress(&self) -> Progress {
        Progress {
            frame_num: Arc::clone(&self.frame_num),
            totalframes: Arc::clone(&self.totalframes),
        }
    }

    /// Counts the frame `get_pcm()` just read.
    pub fn count_frame(&self, input: &mut RwInput) {
        input.frame_num += 1;
        if self.ro.n_sample <= 0 && input.totalframes < input.frame_num {
            input.totalframes = input.frame_num;
        }
        self.frame_num.store(input.frame_num, Ordering::Relaxed);
        self.totalframes.store(input.totalframes, Ordering::Relaxed);
    }
}

/// `gogo_lock_mutex()`. A mutex is only poisoned when a thread panicked while
/// encoding; the release builds abort on panic, so this only matters for
/// tests, where carrying on with the data is the useful thing to do.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sets up the state the first frame needs.
///
/// `subband` is where the subband samples of the "previous frame" go:
/// `tl->sb[RO.mode_gr]` in the single-threaded encoder and `RW.subband_buf`
/// in the multithreaded one.
///
/// Ported from `encodeframe_init()` / `encodethread_init()` in encoder.c.
pub fn encodeframe_init(
    ro: &Ro,
    mfbuf: &[f32],
    subband: &mut [f32],
    pad: &mut RwPad,
    ath: &mut RwAth,
) {
    let frame_duration = (576.0 * ro.mode_gr as f64 / ro.out_samplerate as f64) as f32;

    pad.frac_spf = ((ro.version + 1) * 72000 * ro.brate) % ro.out_samplerate;
    pad.slot_lag = pad.frac_spf;

    // make the sb_sample of the previous frame
    pfb(ro, subband, &mfbuf[(ro.mode_gr as usize - 1) * 576..]);

    // prepare for ATH auto adjustment: we want to decrease the ATH by 12 dB
    // per second
    ath.decay = pow(10.0, -12.0 / 10.0 * frame_duration as f64) as f32;
    ath.adjust = 1.0;
    ath.adjust_limit = 0.01;
}

/// The local variables of `lame_encode_mp3_frame()` that live across its
/// steps.
pub struct Frame {
    /// Masking and energy for LR.
    pub(crate) masking_lr: [[IiiPsyRatio; 2]; 2],
    /// Masking and energy for MS.
    pub(crate) masking_ms: [[IiiPsyRatio; 2]; 2],
    pub(crate) tot_ener: [[f32; 4]; 2],
    pub(crate) blocktype: [[i32; 2]; 2],
    pub(crate) ms_ener_ratio: [f32; 2],
    pub(crate) pe_lr: [[f32; 2]; 2],
    pub(crate) pe_ms: [[f32; 2]; 2],
    pub(crate) mean_bits: i32,
}

impl Frame {
    /// The declarations at the top of `lame_encode_mp3_frame()`. Upstream
    /// leaves `tot_ener`, `blocktype` and the `pe` arrays uninitialized;
    /// every entry that is read is written first.
    pub fn new(tl: &mut ThreadData) -> Self {
        tl.mode_ext = MPG_MD_LR_LR;
        Self {
            masking_lr: [[IiiPsyRatio::ZERO; 2]; 2],
            masking_ms: [[IiiPsyRatio::ZERO; 2]; 2],
            tot_ener: [[0.0; 4]; 2],
            blocktype: [[0; 2]; 2],
            ms_ener_ratio: [0.5, 0.5],
            pe_lr: [[0.0; 2]; 2],
            pe_ms: [[0.0; 2]; 2],
            mean_bits: 0,
        }
    }

    /// Decides whether this frame is padded.
    pub fn padding(ro: &Ro, tl: &mut ThreadData, pad: &mut RwPad) {
        if ro.vbr != 0 {
            tl.padding = 0;
        } else {
            // padding method as described in
            // "MPEG-Layer3 / Bitstream Syntax and Decoding"
            // by Martin Sieler, Ralph Sperschneider
            //
            // note: there is no padding for the very first frame
            //
            // Robert.Hegemann@gmx.de 2000-06-22
            pad.slot_lag -= pad.frac_spf;
            if pad.slot_lag < 0 {
                pad.slot_lag += ro.out_samplerate;
                tl.padding = 1;
            } else {
                tl.padding = 0;
            }
        }
    }

    /// Polyphase filter bank: mfbuf => sb.
    pub fn filterbank(ro: &Ro, tl: &mut ThreadData) {
        pfb(ro, &mut tl.sb_sample[tl.sb[1]].0, &tl.mfbuf.0);
        if ro.mode_gr == 2 {
            pfb(ro, &mut tl.sb_sample[tl.sb[2]].0, &tl.mfbuf.0[576..]);
        }
    }

    /// FFT: mfbuf => wsamp_L/S.
    ///
    /// With the vector routines (`fht_vector4`: MPEG-1, two channels, SSE)
    /// the four FFT inputs of the frame are transformed side by side. In
    /// joint stereo the results stay interleaved in `wsamp_L` and `wsamp_S`,
    /// value `i` of granule `gr` and channel `ch` at `[i * 4 + gr * 2 + ch]`,
    /// which is how `inner_psy_chn4()` then reads them; otherwise they are
    /// put back into the usual layout.
    pub fn fft(ro: &Ro, tl: &mut ThreadData) {
        const LONG: usize = 2 * BLKSIZE;
        const SHORT: usize = 2 * 3 * BLKSIZE_S;
        if let Some(v4) = &ro.fns.fft.vector4 {
            // Two work areas of `float [576*4*4]`.
            let (work, dest) = tl.psywork.0.split_at_mut(576 * 4 * 4);
            (v4.fft_prepare)(work, &tl.mfbuf.0, crate::fft::FFT_PREPARE_COUNT);

            if ro.mode == JOINT_STEREO {
                // handed to the psy model still interleaved
                (v4.fft_long_vector4)(ro, &mut tl.wsamp_l.0, work);
                (v4.fft_short_vector4)(ro, &mut tl.wsamp_s.0, work);
            } else {
                (v4.fft_long_vector4)(ro, dest, work);
                for i in 0..BLKSIZE {
                    // gr 0 L, gr 0 R, gr 1 L, gr 1 R
                    for c in 0..4 {
                        tl.wsamp_l.0[i + BLKSIZE * c] = dest[i * 4 + c];
                    }
                }
                (v4.fft_short_vector4)(ro, dest, work);
                for i in 0..BLKSIZE_S * 3 {
                    for c in 0..4 {
                        tl.wsamp_s.0[i + BLKSIZE_S * 3 * c] = dest[i * 4 + c];
                    }
                }
            }
        } else {
            for gr in 0..ro.mode_gr as usize {
                let mfbuf = &tl.mfbuf.0[gr * 576..];
                (ro.fns.fft.fft_long)(ro, &mut tl.wsamp_l.0[gr * LONG..(gr + 1) * LONG], mfbuf);
                (ro.fns.fft.fft_short)(ro, &mut tl.wsamp_s.0[gr * SHORT..(gr + 1) * SHORT], mfbuf);
            }
        }
    }

    /// Psychoacoustic model, and the choice between L/R and M/S for the
    /// frame. The psy model has a 1 granule (576) delay that we must
    /// compensate for (mt 6/99).
    pub fn psycho(&mut self, ro: &Ro, tl: &mut ThreadData, psy: &mut RwPsy) {
        let check_ms_stereo = ro.mode == JOINT_STEREO;
        let mode_gr = ro.mode_gr as usize;
        let mut ms_ratio_next: f32 = 0.0;
        let mut ms_ratio_prev: f32 = 0.0;

        if ro.use_psy != 0 {
            ms_ratio_prev = psy.ms_ratio[mode_gr - 1];
            for gr in 0..mode_gr {
                l3psycho_anal(
                    ro,
                    tl,
                    psy,
                    gr,
                    &mut ms_ratio_next,
                    &mut self.masking_lr[gr],
                    &mut self.masking_ms[gr],
                    &mut self.pe_lr[gr],
                    &mut self.pe_ms[gr],
                    &mut self.tot_ener[gr],
                    &mut self.blocktype[gr],
                );
                if check_ms_stereo {
                    self.ms_ener_ratio[gr] = self.tot_ener[gr][2] + self.tot_ener[gr][3];
                    if self.ms_ener_ratio[gr] > 0.0 {
                        self.ms_ener_ratio[gr] = self.tot_ener[gr][3] / self.ms_ener_ratio[gr];
                    }
                }
            }
        } else {
            for gr in 0..mode_gr {
                for ch in 0..ro.channels_out as usize {
                    self.blocktype[gr][ch] = NORM_TYPE;
                    self.pe_lr[gr][ch] = 700.0;
                    self.pe_ms[gr][ch] = 700.0;
                }
            }
        }

        if check_ms_stereo {
            // ms_ratio is scaled, for historical reasons, to look like a
            // ratio of side_channel / total.
            //  0 = signal is 100% mono
            //  .5 = L & R uncorrelated
            //
            // [0] and [1] are the results for the two granules in MPEG-1, in
            // MPEG-2 it's only a faked averaging of the same value. _prev is
            // the value of the last granule of the previous frame, _next is
            // the value of the first granule of the next frame.
            let threshold1: f32 = 0.35;
            let threshold2: f32 = 0.45;
            let pe_ms = &self.pe_ms;
            let pe_lr = &self.pe_lr;

            // take an average
            let (ms_ratio_ave1, ms_ratio_ave2, sum_pe_ms, sum_pe_lr);
            if mode_gr == 1 {
                // MPEG2 - no second granule
                ms_ratio_ave1 =
                    (0.33 * (psy.ms_ratio[0] + ms_ratio_prev + ms_ratio_next) as f64) as f32;
                ms_ratio_ave2 = psy.ms_ratio[0];
                sum_pe_ms = (pe_ms[0][0] + pe_ms[0][1]) as i32;
                sum_pe_lr = (pe_lr[0][0] + pe_lr[0][1]) as i32;
            } else {
                ms_ratio_ave1 = (0.25
                    * (psy.ms_ratio[0] + psy.ms_ratio[1] + ms_ratio_prev + ms_ratio_next) as f64)
                    as f32;
                ms_ratio_ave2 = (0.50 * (psy.ms_ratio[0] + psy.ms_ratio[1]) as f64) as f32;
                sum_pe_ms = (pe_ms[0][0] + pe_ms[0][1] + pe_ms[1][0] + pe_ms[1][1]) as i32;
                sum_pe_lr = (pe_lr[0][0] + pe_lr[0][1] + pe_lr[1][0] + pe_lr[1][1]) as i32;
            }
            // based on PE: M/S coding would not use much more bits than L/R
            // coding
            if ms_ratio_ave1 < threshold1
                && ms_ratio_ave2 < threshold2
                && sum_pe_ms as f64 <= 1.07 * sum_pe_lr as f64
            {
                tl.mode_ext = MPG_MD_MS_LR;
            }
        }
    }

    /// MDCT (sb => xr), and the conversion to M/S when the frame uses it.
    /// From here on `xr` only reaches up to `RO.ixend`.
    pub fn transform(&self, ro: &Ro, tl: &mut ThreadData) {
        let sb = tl.sb;
        mdct(
            ro,
            &mut tl.xr.0[0],
            &tl.sb_sample[sb[0]].0,
            &tl.sb_sample[sb[1]].0,
            &self.blocktype[0],
        );
        if ro.mode_gr == 2 {
            mdct(
                ro,
                &mut tl.xr.0[1],
                &tl.sb_sample[sb[1]].0,
                &tl.sb_sample[sb[2]].0,
                &self.blocktype[1],
            );
        }

        if tl.mode_ext == MPG_MD_MS_LR {
            for gr in 0..ro.mode_gr as usize {
                let [left, right] = &mut tl.xr.0[gr];
                (ro.fns.gogo.ms_convert)(left, right, ro.ixend as usize);
            }
        }
    }

    /// ATH adjustment, `|xr|^(3/4)` and the allowed noise of each band.
    pub fn allowed_noise(&self, ro: &Ro, tl: &mut ThreadData, ath: &mut RwAth) {
        // bit and noise allocation
        let (masking, pe) = if tl.mode_ext == MPG_MD_MS_LR {
            (&self.masking_ms, &self.pe_ms) // use MS masking
        } else {
            (&self.masking_lr, &self.pe_lr) // use LR masking
        };

        // auto-adjust of ATH, useful for low volume
        if ro.ath.use_adjust != 0 {
            adjust_ath(ro, ath, &self.tot_ener);
        }

        debug_assert!((0..=9).contains(&ro.vbr_q));

        for gr in 0..ro.mode_gr as usize {
            for ch in 0..ro.channels_out as usize {
                let blocktype = self.blocktype[gr][ch];
                // block type flags
                tl.l3_side.tt[gr][ch].block_type = blocktype;
                let (sum, max) = (ro.fns.gogo.pow075)(
                    ro,
                    &mut tl.xr.0[gr][ch],
                    &mut tl.xrpow.0[gr][ch],
                    &mut tl.xr_sign.0[gr][ch],
                );
                tl.xrpow_sum[gr][ch] = sum;
                tl.xrpow_max[gr][ch] = max;

                let xr = &tl.xr.0[gr][ch];
                let ratio = &masking[gr][ch];
                let l3_xmin = &mut tl.l3_xmin[gr][ch];
                if ro.vbr == VBR_RH {
                    let x = (3.5 - pe[gr][ch] as f64 / 300.0).exp();
                    if blocktype == SHORT_TYPE {
                        let adjust = (5.0 / (1.0 + x) - 0.14) as f32;
                        let masking_lower = pow(10.0, (ro.vbr_dbq - adjust) as f64 * 0.1) as f32;
                        tl.ath_over[gr][ch] =
                            calc_xmin_short(ro, ath, xr, ratio, l3_xmin, masking_lower);
                    } else {
                        let adjust = (2.0 / (1.0 + x) - 0.05) as f32;
                        let masking_lower = pow(10.0, (ro.vbr_dbq - adjust) as f64 * 0.1) as f32;
                        tl.ath_over[gr][ch] =
                            calc_xmin_long(ro, ath, xr, ratio, l3_xmin, masking_lower);
                    }
                } else if tl.xrpow_sum[gr][ch] > 1E-20f64 as f32 {
                    if blocktype == SHORT_TYPE {
                        tl.ath_over[gr][ch] = calc_xmin_short(ro, ath, xr, ratio, l3_xmin, 1.0);
                    } else {
                        tl.ath_over[gr][ch] = calc_xmin_long(ro, ath, xr, ratio, l3_xmin, 1.0);
                    }
                }
            }
        }
    }

    /// Quantization.
    pub fn quantize(&mut self, ro: &Ro, tl: &mut ThreadData, quant: &mut RwQuant) {
        let pe = if tl.mode_ext == MPG_MD_MS_LR {
            &self.pe_ms
        } else {
            &self.pe_lr
        };
        self.mean_bits = match ro.iteration_loop {
            IterationLoop::Cbr => cbr_iteration_loop(ro, tl, quant, pe, &self.ms_ener_ratio),
            IterationLoop::Abr => abr_iteration_loop(ro, tl, quant, pe, &self.ms_ener_ratio),
            IterationLoop::Vbr => vbr_iteration_loop(ro, tl, quant, pe, &self.ms_ener_ratio),
        };
        if ro.iteration_finish {
            iteration_finish(ro, tl, quant, self.mean_bits);
        }
        if ro.b_write_vbr_tag != 0 {
            add_vbr_frame(ro, quant, tl.bitrate_index);
        }
    }

    /// Closes the frame's account with the bit reservoir. Upstream moved
    /// this behind the quantization region (while already holding the
    /// bitstream region) because of `RW.main_data_begin`.
    pub fn reservoir_end(&self, ro: &Ro, tl: &mut ThreadData, quant: &mut RwQuant) {
        resv_frame_end(ro, quant, &mut tl.l3_side, self.mean_bits);
        tl.resv_size = quant.resv_size;
    }

    /// Writes the frame to the bitstream.
    pub fn format(ro: &Ro, tl: &mut ThreadData, stream: &mut RwStream) {
        let (bits_per_frame, _mean_bits) = getframebits(ro, tl);
        format_bitstream(ro, tl, stream, bits_per_frame);
    }
}

/// The members of `RW` a single-threaded frame works on.
pub struct Regions<'a> {
    pub pad: &'a mut RwPad,
    pub psy: &'a mut RwPsy,
    pub ath: &'a mut RwAth,
    pub quant: &'a mut RwQuant,
    pub stream: &'a mut RwStream,
}

/// Encodes a single frame, single-threaded.
///
/// Ported from `lame_encode_mp3_frame()` in encoder.c (compiled without
/// `MT_ENCODER`).
pub fn lame_encode_mp3_frame(ro: &Ro, tl: &mut ThreadData, rw: Regions<'_>) -> i32 {
    let mut frame = Frame::new(tl);
    Frame::padding(ro, tl, rw.pad);

    // shift out pfb result (for st_encode)
    let mode_gr = ro.mode_gr as usize;
    tl.sb[3] = tl.sb[mode_gr];
    tl.sb[mode_gr] = tl.sb[0];
    tl.sb[0] = tl.sb[3];

    Frame::filterbank(ro, tl);
    if ro.use_psy != 0 {
        Frame::fft(ro, tl);
    }
    frame.psycho(ro, tl, rw.psy);
    frame.transform(ro, tl);
    frame.allowed_noise(ro, tl, rw.ath);
    frame.quantize(ro, tl, rw.quant);
    frame.reservoir_end(ro, tl, rw.quant);
    Frame::format(ro, tl, rw.stream);
    0
}

/// Encodes a single frame as one of several threads. The caller holds
/// region 1 (`pad`); on return the caller holds region 8 (the returned
/// guard), still to be used for `put_mp3()`.
///
/// Ported from `lame_encode_mp3_frame_multi()` in encoder.c (compiled with
/// `MT_ENCODER`).
pub fn lame_encode_mp3_frame_multi<'a>(
    shared: &'a Shared,
    tl: &mut ThreadData,
    mut pad: MutexGuard<'a, RwPad>,
) -> (i32, MutexGuard<'a, RwStream>) {
    let ro = &shared.ro;
    let mut frame = Frame::new(tl);
    Frame::padding(ro, tl, &mut pad);
    Frame::filterbank(ro, tl);

    let mut pfb_region;
    if ro.use_psy != 0 {
        let fft_region = lock(&shared.fft);
        drop(pad);

        Frame::fft(ro, tl);

        pfb_region = lock(&shared.pfb);
        drop(fft_region);
    } else {
        pfb_region = lock(&shared.pfb);
        drop(pad);
    }

    // shift out pfb result (for mt_encode)
    {
        let sb = tl.sb;
        let (dest, src) = two_sb(&mut tl.sb_sample, sb[0], sb[ro.mode_gr as usize]);
        (ro.fns.gogo.shiftoutpfb)(dest, &mut pfb_region.subband_buf.0, src);
    }

    let mut psy = lock(&shared.psy);
    drop(pfb_region);

    frame.psycho(ro, tl, &mut psy);

    let mdct_region = lock(&shared.mdct);
    drop(psy);

    frame.transform(ro, tl);

    let mut ath = lock(&shared.ath);
    drop(mdct_region);

    frame.allowed_noise(ro, tl, &mut ath);

    let mut quant = lock(&shared.quant);
    drop(ath);

    frame.quantize(ro, tl, &mut quant);

    let mut stream = lock(&shared.stream);
    frame.reservoir_end(ro, tl, &mut quant);
    drop(quant);

    Frame::format(ro, tl, &mut stream);
    (0, stream)
}

/// `(&mut sb_sample[dest], &sb_sample[src])` for two different buffers.
fn two_sb<T>(sb_sample: &mut [T; 3], dest: usize, src: usize) -> (&mut T, &T) {
    debug_assert_ne!(dest, src);
    if dest < src {
        let (low, high) = sb_sample.split_at_mut(src);
        (&mut low[dest], &high[0])
    } else {
        let (low, high) = sb_sample.split_at_mut(dest);
        (&mut high[0], &low[src])
    }
}
