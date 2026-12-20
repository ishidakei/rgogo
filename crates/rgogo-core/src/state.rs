/*
 * Ported from engine/global.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * from engine/thread.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * from engine/l3side.h:
 *
 *	Layer 3 side include file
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
 * from engine/encoder.h:
 *
 *      encoder.h include file
 *
 *      Copyright (c) 2000 Mark Taylor
 *      Copyright (c) 2001,2002,2003 gogo-developer
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * and the constant TONALITY_TBL_NUM and the field tonality_tbl (the table
 * tonalityTbl) from engine/psymodel.c:
 *
 *	psymodel.c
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

//! Encoder state, ported from `engine/global.h`, `engine/thread.h`,
//! `engine/l3side.h` and `engine/encoder.h`.
//!
//! Upstream keeps its state in three globals and one struct per thread:
//!
//! * `RO`: set up before encoding starts and only read afterwards. Here it is
//!   [`Ro`], shared by reference.
//! * `RW`: modified while encoding. With several threads, upstream guards it
//!   with a chain of mutexes ("critical regions") that every frame passes in
//!   order, and each member of `RW` is touched in one region only. Here `RW`
//!   is split into one struct per region ([`RwInput`], [`RwPad`], [`RwPfb`],
//!   [`RwPsy`], [`RwAth`], [`RwQuant`], [`RwStream`]), so that each region's
//!   mutex can own the data it guards.
//! * `BE`: used only when encoding begins and ends. Here it is [`Be`].
//! * `gogo_thread_data`: the working memory of one encoding thread. Here it is
//!   [`ThreadData`].
//!
//! Members of `RW` that upstream writes only during initialisation
//! (`sfb21_extra`, `bv_scf`, the ATH tables) live in [`Ro`] instead, because
//! they are constant while the threads run.

use crate::dispatch::Dispatch;

// ---- engine/encoder.h ----

pub const ENCDELAY: usize = 576;
pub const MDCTDELAY: usize = 48;
pub const FFTOFFSET: usize = 224 + MDCTDELAY;
pub const DECDELAY: usize = 528;
pub const SBLIMIT: usize = 32;
pub const CBANDS: usize = 64;
pub const SBPSY_L: usize = 21;
pub const SBPSY_S: usize = 12;
pub const SBMAX_L: usize = 22;
pub const SBMAX_S: usize = 13;
pub const BLKSIZE: usize = 1024;
pub const HBLKSIZE: usize = BLKSIZE / 2 + 1;
pub const BLKSIZE_S: usize = 256;
pub const HBLKSIZE_S: usize = BLKSIZE_S / 2 + 1;

pub const NORM_TYPE: i32 = 0;
pub const START_TYPE: i32 = 1;
pub const SHORT_TYPE: i32 = 2;
pub const STOP_TYPE: i32 = 3;

pub const MPG_MD_LR_LR: i32 = 0;
pub const MPG_MD_LR_I: i32 = 1;
pub const MPG_MD_MS_LR: i32 = 2;
pub const MPG_MD_MS_I: i32 = 3;

// ---- Modes ----

// 0 to 3 are the values of the mode field of an MPEG frame header, which
// bitstream.rs writes as they are; 4 is an internal mark for a mode not set
// yet.

pub const STEREO: i32 = 0;
pub const JOINT_STEREO: i32 = 1;
pub const DUAL_CHANNEL: i32 = 2;
pub const MONO: i32 = 3;
pub const NOT_SET: i32 = 4;

// ---- engine/global.h ----

/// `enum vbr_mode_e`.
pub const VBR_OFF: i32 = 0;
pub const VBR_RH: i32 = 1;
pub const VBR_ABR: i32 = 2;
pub const VBR_DEFAULT: i32 = VBR_RH;

pub const LAME_MAXMP3BUFFER: usize = 16384;
pub const MAX_HEADER_BUF: usize = 256;
pub const MAX_HEADER_LEN: usize = 40;

/// ix always <= 8191+15; see `count_bits()`.
pub const IXMAX_VAL: usize = 8206;
pub const Q_MAX: usize = 330;
pub const PRECALC_SIZE: usize = IXMAX_VAL + 2;

/// `tonalityTblNum` in psymodel.c: steps of the tonality table.
pub const TONALITY_TBL_NUM: usize = 256;

/// Length of one subband buffer: `float [2][18][SBLIMIT]`.
pub const SB_LEN: usize = 2 * 18 * SBLIMIT;
/// Length of `gogo_thread_data.mfbuf`: `float [2][4][576]`.
pub const MFBUF_LEN: usize = 2 * 4 * 576;

/// Wrapper that aligns its contents for 512-bit SIMD loads.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Aligned<T>(pub T);

impl<T> core::ops::Deref for Aligned<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> core::ops::DerefMut for Aligned<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

// ---- engine/l3side.h ----

/// `scalefac_struct`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalefacStruct {
    pub l: [i32; 1 + SBMAX_L],
    pub s: [i32; 1 + SBMAX_S],
}

/// `III_psy_xmin`. Upstream pads the arrays for its assembly; the padding is
/// not part of the data and is left out.
#[derive(Clone, Copy, Debug)]
pub struct IiiPsyXmin {
    pub l: [f32; SBMAX_L],
    pub s: [[f32; 3]; SBMAX_S],
}

impl IiiPsyXmin {
    pub const ZERO: Self = Self {
        l: [0.0; SBMAX_L],
        s: [[0.0; 3]; SBMAX_S],
    };
}

/// `III_psy_ratio`.
#[derive(Clone, Copy, Debug)]
pub struct IiiPsyRatio {
    pub thm: IiiPsyXmin,
    pub en: IiiPsyXmin,
}

impl IiiPsyRatio {
    pub const ZERO: Self = Self {
        thm: IiiPsyXmin::ZERO,
        en: IiiPsyXmin::ZERO,
    };
}

/// `gr_info`.
#[derive(Clone, Copy, Debug)]
pub struct GrInfo {
    pub part2_3_length: i32,
    pub big_values: i32,
    pub count1: i32,
    pub global_gain: i32,
    pub scalefac_compress: i32,
    pub window_switching_flag: i32,
    pub block_type: i32,
    pub table_select: [i32; 3],
    pub subblock_gain: [i32; 3],
    pub region0_count: i32,
    pub region1_count: i32,
    pub preflag: i32,
    pub scalefac_scale: i32,
    pub count1table_select: i32,
    pub part2_length: i32,
    pub sfb_lmax: i32,
    pub sfb_smin: i32,
    pub count1bits: i32,
    /// Added for LSF. Upstream's pointer into `nr_of_sfb_block`; `None` is
    /// its null pointer.
    pub sfb_partition_table: Option<&'static [i32; 4]>,
    pub slen: [i32; 4],
}

impl GrInfo {
    pub const ZERO: Self = Self {
        part2_3_length: 0,
        big_values: 0,
        count1: 0,
        global_gain: 0,
        scalefac_compress: 0,
        window_switching_flag: 0,
        block_type: 0,
        table_select: [0; 3],
        subblock_gain: [0; 3],
        region0_count: 0,
        region1_count: 0,
        preflag: 0,
        scalefac_scale: 0,
        count1table_select: 0,
        part2_length: 0,
        sfb_lmax: 0,
        sfb_smin: 0,
        count1bits: 0,
        sfb_partition_table: None,
        slen: [0; 4],
    };
}

/// `III_side_info_t`.
#[derive(Clone, Copy, Debug)]
pub struct IiiSideInfo {
    pub resv_drain_pre: i32,
    pub resv_drain_post: i32,
    pub scfsi: [[i32; 4]; 2],
    pub tt: [[GrInfo; 2]; 2],
}

impl IiiSideInfo {
    pub const ZERO: Self = Self {
        resv_drain_pre: 0,
        resv_drain_post: 0,
        scfsi: [[0; 4]; 2],
        tt: [[GrInfo::ZERO; 2]; 2],
    };
}

/// `III_scalefac_t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IiiScalefac {
    pub l: [i32; SBMAX_L],
    pub s: [[i32; 3]; SBMAX_S],
}

impl IiiScalefac {
    pub const ZERO: Self = Self {
        l: [0; SBMAX_L],
        s: [[0; 3]; SBMAX_S],
    };
}

// ---- engine/global.h ----

/// The constant part of `ATH_t`: set by `psymodel_init()`, `iteration_init()`
/// and `lame_init_params()`. The part that changes per frame is [`RwAth`].
#[derive(Clone, Debug)]
pub struct Ath {
    /// Do we want to use the auto adjustment.
    pub use_adjust: i32,
    /// ATH for sfbs in long blocks.
    pub l: [f32; SBMAX_L],
    /// ATH for sfbs in short blocks.
    pub s: [f32; SBMAX_S],
    /// ATH for convolution bands.
    pub cb: [f32; CBANDS],
}

/// `VBR_seek_info_t`.
#[derive(Clone, Debug)]
pub struct VbrSeekInfo {
    pub sum: i32,
    pub seen: i32,
    pub want: i32,
    pub pos: i32,
    pub size: i32,
    pub bag: [i32; 400],
}

/// `Header_buf_t`. Upstream links the entries into a ring with `next`
/// pointers; here the ring is the index order of `RwStream::header`.
#[derive(Clone, Copy, Debug)]
pub struct HeaderBuf {
    pub write_period: i32,
    pub buf: [u8; MAX_HEADER_LEN],
}

/// `Abr_t`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Abr {
    pub a: f32,
    pub b: f32,
    pub r: f32,
}

/// Which `RO.iteration_loop` upstream installs in `MPGE_detectConfigure()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterationLoop {
    Cbr,
    Abr,
    Vbr,
}

/// `RO_t`: constant while encoding.
pub struct Ro {
    // fft.c
    pub window: Aligned<[f32; BLKSIZE]>,
    pub window_s: Aligned<[f32; BLKSIZE_S / 2]>,

    // psymodel.c
    pub minval: [f32; CBANDS],
    pub s3_s: Aligned<[[f32; CBANDS]; CBANDS]>,
    pub s3_l: Aligned<[[f32; CBANDS]; CBANDS]>,
    pub s3ind: [[i32; 2]; CBANDS],
    pub s3ind_s: [[i32; 2]; CBANDS],
    pub snr_s: [f32; CBANDS],
    pub numlines_s: [i32; CBANDS],
    pub numlines_l: [i32; CBANDS],
    pub mld_l: [f32; SBMAX_L + 2],
    pub mld_s: [f32; SBMAX_S + 3],
    pub bu_l: [i32; SBMAX_L + 2],
    pub bo_l: [i32; SBMAX_L + 2],
    pub bu_s: [i32; SBMAX_S + 3],
    pub bo_s: [i32; SBMAX_S + 3],
    /// `tonalityTbl`, a file-level table of psymodel.c that
    /// `psymodel_init()` fills: value and slope per step.
    pub tonality_tbl: [f32; (TONALITY_TBL_NUM + 1) * 2],

    /// `RO.iteration_loop`.
    pub iteration_loop: IterationLoop,
    /// Whether `RO.iteration_finish` is set (ABR and VBR).
    pub iteration_finish: bool,
    /// `RO.getframebits`: false is `CBR_getframebits`, true is
    /// `VBRABR_getframebits`.
    pub getframebits_vbr: bool,

    pub bits_per_frame: i32,
    /// Number of samples per channel; 0 or less when unknown.
    pub n_sample: i32,
    pub framesize: i32,
    pub n_channel: i32,
    pub out_samplerate: i32,
    /// Number of channels in the output data stream.
    pub channels_out: i32,
    pub mode_gr: i32,
    /// 576, or less when the lowpass zeroes the top of the spectrum; `xr` and
    /// `ix` are zero from here on.
    pub ixend: i32,
    /// Not in upstream: the lowpass ends in a transition band instead of at
    /// the edge of a subband (see `mdct()`). Without it the output is
    /// upstream's.
    pub foldfix: bool,

    pub n_cpu: i32,
    pub n_thread: i32,

    // quantize_pvt.h
    pub pow20: [f32; Q_MAX],
    pub ipow20: [f32; Q_MAX],
    pub pow43: Box<[f32; PRECALC_SIZE]>,

    /// Variable used by quantize.c.
    pub decay: f32,

    pub sideinfo_len: i32,
    pub scalefac_band: ScalefacStruct,

    pub cw_upper_index: i32,
    pub npart_l: i32,
    pub npart_s: i32,
    pub npart_l_orig: i32,
    pub npart_s_orig: i32,
    pub npart_l_pre_max: i32,

    pub emphasis: i32,
    pub samplerate_index: i32,

    /// STEREO, JOINT_STEREO, MONO or NOT_SET.
    pub mode: i32,
    /// 0 = MPEG-2, 1 = MPEG-1.
    pub version: i32,
    /// 0 = none, 1 = ISO AAC model, (2 = allow scalefac_select = 1).
    pub noise_shaping: i32,
    pub noise_shaping_amp: i32,
    pub noise_shaping_stop: i32,
    /// 0 = no, 1 = outside loop.
    pub use_best_huffman: i32,
    /// 0 = no, 1 = filtering (lowpass or highpass or both).
    pub use_filtering: i32,
    /// 0 = no, 1 = psychoacoustic model.
    pub use_psy: i32,
    /// VBR_OFF, VBR_RH or VBR_ABR.
    pub vbr: i32,
    /// -1 = decide in `lame_init_params()`, 0 = no, 1 = yes.
    pub b_write_vbr_tag: i32,
    pub b_write_lame_tag: i32,
    pub debug: i32,
    pub silent: i32,

    /// Bitrate in kbps.
    pub brate: i32,
    /// Min bitrate index.
    pub vbr_min_bitrate: i32,
    /// Max bitrate index.
    pub vbr_max_bitrate: i32,
    pub vbr_dbq: f32,

    // polyphase filter
    pub amp_lowpass: [f32; 32],
    pub amp_highpass: [f32; 32],
    /// Zero bands >= lowpass_band in the polyphase filterbank.
    pub lowpass_band: i32,
    /// Zero bands <= highpass_band.
    pub highpass_band: i32,
    pub lowpass_start_band: i32,
    pub lowpass_end_band: i32,
    pub highpass_start_band: i32,
    pub highpass_end_band: i32,

    // Members of RW_t that are constant while encoding.
    /// `RW.sfb21_extra`; set in `lame_init_params()`.
    pub sfb21_extra: i32,
    /// `RW.bv_scf`; set in `huffman_init()`.
    pub bv_scf: [i8; 576],
    /// The constant part of `RW.ATH`.
    pub ath: Ath,

    /// `BE.quality`, read while encoding through `USE_LOW_PRECISIOIN`.
    pub quality: i32,
    /// `BE.VBR_q`, read while encoding by the VBR code.
    pub vbr_q: i32,

    /// `RO.printf`: where the encoder sends its warnings and error messages.
    /// The message is already formatted. This crate does no I/O, so the
    /// default discards it; the API layer installs upstream's `errPrintf`.
    pub printf: fn(&str),

    /// The implementation of each hot function, chosen by `setupUNIT()`
    /// (upstream's function pointers in `vfta.h`).
    pub fns: Dispatch,
}

fn discard_message(_message: &str) {}

impl Ro {
    /// The state after `memset(&RO, 0, sizeof(RO))`.
    pub fn zeroed() -> Self {
        Self {
            window: Aligned([0.0; BLKSIZE]),
            window_s: Aligned([0.0; BLKSIZE_S / 2]),
            minval: [0.0; CBANDS],
            s3_s: Aligned([[0.0; CBANDS]; CBANDS]),
            s3_l: Aligned([[0.0; CBANDS]; CBANDS]),
            s3ind: [[0; 2]; CBANDS],
            s3ind_s: [[0; 2]; CBANDS],
            snr_s: [0.0; CBANDS],
            numlines_s: [0; CBANDS],
            numlines_l: [0; CBANDS],
            mld_l: [0.0; SBMAX_L + 2],
            mld_s: [0.0; SBMAX_S + 3],
            bu_l: [0; SBMAX_L + 2],
            bo_l: [0; SBMAX_L + 2],
            bu_s: [0; SBMAX_S + 3],
            bo_s: [0; SBMAX_S + 3],
            tonality_tbl: [0.0; (TONALITY_TBL_NUM + 1) * 2],
            iteration_loop: IterationLoop::Cbr,
            iteration_finish: false,
            getframebits_vbr: false,
            bits_per_frame: 0,
            n_sample: 0,
            framesize: 0,
            n_channel: 0,
            out_samplerate: 0,
            channels_out: 0,
            mode_gr: 0,
            ixend: 0,
            foldfix: true,
            n_cpu: 0,
            n_thread: 0,
            pow20: [0.0; Q_MAX],
            ipow20: [0.0; Q_MAX],
            pow43: Box::new([0.0; PRECALC_SIZE]),
            decay: 0.0,
            sideinfo_len: 0,
            scalefac_band: ScalefacStruct {
                l: [0; 1 + SBMAX_L],
                s: [0; 1 + SBMAX_S],
            },
            cw_upper_index: 0,
            npart_l: 0,
            npart_s: 0,
            npart_l_orig: 0,
            npart_s_orig: 0,
            npart_l_pre_max: 0,
            emphasis: 0,
            samplerate_index: 0,
            mode: 0,
            version: 0,
            noise_shaping: 0,
            noise_shaping_amp: 0,
            noise_shaping_stop: 0,
            use_best_huffman: 0,
            use_filtering: 0,
            use_psy: 0,
            vbr: 0,
            b_write_vbr_tag: 0,
            b_write_lame_tag: 0,
            debug: 0,
            silent: 0,
            brate: 0,
            vbr_min_bitrate: 0,
            vbr_max_bitrate: 0,
            vbr_dbq: 0.0,
            amp_lowpass: [0.0; 32],
            amp_highpass: [0.0; 32],
            lowpass_band: 0,
            highpass_band: 0,
            lowpass_start_band: 0,
            lowpass_end_band: 0,
            highpass_start_band: 0,
            highpass_end_band: 0,
            sfb21_extra: 0,
            bv_scf: [0; 576],
            ath: Ath {
                use_adjust: 0,
                l: [0.0; SBMAX_L],
                s: [0.0; SBMAX_S],
                cb: [0.0; CBANDS],
            },
            quality: 0,
            vbr_q: 0,
            printf: discard_message,
            fns: Dispatch::scalar(),
        }
    }

    /// `IS_MPEG1`.
    pub fn is_mpeg1(&self) -> bool {
        self.version != 0
    }

    /// `USE_LOW_PRECISIOIN`.
    pub fn use_low_precision(&self) -> bool {
        8 <= self.quality
    }
}

/// `BE_t`: used only when encoding begins and ends. The members about files
/// and devices belong to the I/O layer and are not here.
#[derive(Clone, Debug, Default)]
pub struct Be {
    /// 2: slow, 5: default, 7: fast.
    pub quality: i32,
    pub inp_freq_hz: i32,
    pub rate_kbps: i32,
    pub cbr_bitrate: i32,
    /// `MU_t*` bits of the extensions to use.
    pub unit: u32,
    pub vbr_q: i32,
    pub vbr_min_bitrate_kbps: i32,
    pub vbr_max_bitrate_kbps: i32,
    pub n_zero_stream_size: i32,
    pub total_frame_size: i32,
    /// Lowpass frequency in Hz; 0 = gogo chooses, -1 = no filter.
    pub lowpassfreq: i32,
    pub highpassfreq: i32,
    /// Frequency width of the filter in Hz.
    pub lowpasswidth: i32,
    pub highpasswidth: i32,
    /// Normalized frequency bounds of the passband.
    pub lowpass1: f32,
    pub lowpass2: f32,
    pub highpass1: f32,
    pub highpass2: f32,
}

/// Source of PCM for the encoder: upstream's `RO.read_input_device` after all
/// input filters. It delivers 16-bit samples in native byte order,
/// interleaved, in the channel count and rate the encoder was set up for.
pub trait InputDevice: Send {
    /// Reads up to `buf.len()` bytes and returns how many were read; fewer
    /// than asked means the end of the input (or an error).
    fn read(&mut self, buf: &mut [u8]) -> usize;
}

/// Destination of the MP3 stream: upstream's `RO.write_output_device`.
pub trait OutputDevice: Send {
    /// Writes `buf` and returns how many bytes were written.
    fn write(&mut self, buf: &[u8]) -> usize;
}

/// Region 0 of the critical regions: reading PCM (`get_pcm()`), the frame
/// counter and `dist_mfbuf()`.
pub struct RwInput {
    /// `RW.sample_buf`: `short [2*2*1152]`.
    pub sample_buf: Box<[i16; 2 * 2 * 1152]>,
    /// `RW.fr0` .. `RW.fr3` as offsets into `sample_buf`; upstream's null
    /// `fr3` is `usize::MAX`.
    pub fr0: usize,
    pub fr1: usize,
    pub fr2: usize,
    pub fr3: usize,
    pub num_samples_read: u32,
    pub num_samples_padding: i32,
    pub num_samples_to_encode: i32,
    /// Number of frames encoded.
    pub frame_num: i32,
    pub totalframes: i32,
    pub device: Option<Box<dyn InputDevice>>,
}

/// Region 1: frame padding.
#[derive(Clone, Copy, Debug, Default)]
pub struct RwPad {
    /// `RO.frac_SpF`. Upstream computes it in `encodeframe_init()`, when the
    /// first frame is about to be encoded, and only reads it afterwards.
    pub frac_spf: i32,
    /// `RW.slot_lag`.
    pub slot_lag: i32,
}

/// Region 3 (2 without the psychoacoustic model): the subband samples handed
/// from one frame to the next by `shiftoutpfb()`.
pub struct RwPfb {
    /// `RW.subband_buf`: `float [2][18][SBLIMIT]`.
    pub subband_buf: Box<Aligned<[f32; SB_LEN]>>,
}

/// Region 4: the psychoacoustic model.
pub struct RwPsy {
    /// `RW.cw`: `FLOAT [HBLKSIZE*4]`.
    pub cw: Box<Aligned<[f32; HBLKSIZE * 4]>>,
    pub thm: [IiiPsyXmin; 4],
    pub en: [IiiPsyXmin; 4],
    pub tot_ener: [f32; 4],
    pub pe: [f32; 4],
    /// `RW.nb_12`: 2i => nb_1, 2i+1 => nb_2.
    pub nb_12: Aligned<[[f32; CBANDS * 2]; 4]>,
    pub ms_ratio: [f32; 2],
    /// Unpredictability calculation; 6 = cw_lower_idx.
    pub sav: [[[Abr; 4]; 6]; 2],
    pub ms_ratio_s_old: f32,
    pub ms_ratio_l_old: f32,
    pub blocktype_old: [i32; 2],
}

/// Region 6: the part of `RW.ATH` that changes while encoding.
#[derive(Clone, Copy, Debug, Default)]
pub struct RwAth {
    /// Lowering based on peak volume, 1 = no lowering.
    pub adjust: f32,
    /// Limit for dynamic ATH adjust.
    pub adjust_limit: f32,
    /// Determined to lower x dB each second. Upstream computes it in
    /// `encodeframe_init()` and only reads it afterwards.
    pub decay: f32,
}

/// Region 7: quantization and the bit reservoir.
pub struct RwQuant {
    /// `RW.OldValue`.
    pub old_value: [i32; 2],
    /// `RW.CurrentStep`.
    pub current_step: i32,
    /// `RW.ResvSize`, in bits.
    pub resv_size: i32,
    /// `RW.ResvMax`, in bits.
    pub resv_max: i32,
    /// `RW.VBR_seek_table`.
    pub vbr_seek_table: VbrSeekInfo,
    /// `RW.nVbrNumFrames` (vbrtag.c).
    pub n_vbr_num_frames: i32,
}

/// Region 8: the bitstream and the output device.
pub struct RwStream {
    /// `RW.bs.buf`.
    pub buf: Box<[u8; LAME_MAXMP3BUFFER]>,
    /// `RW.bs.buf_byte_ptr` as an offset into `buf`: the top byte in the
    /// buffer.
    pub buf_byte_ptr: usize,
    /// `RW.bs.bit_idx`: top bit length of the top byte in the buffer.
    pub bit_idx: i32,
    /// `RW.header`.
    pub header: Box<[HeaderBuf; MAX_HEADER_BUF]>,
    /// `RW.h_ptr` as an index into `header`.
    pub h_ptr: usize,
    /// `RW.w_ptr` as an index into `header`.
    pub w_ptr: usize,
    pub ancillary_flag: i32,
    pub main_data_begin: i32,
    /// `RW.OutputDoneSize`.
    pub output_done_size: usize,
    pub device: Option<Box<dyn OutputDevice>>,
}

impl RwInput {
    pub fn new() -> Self {
        Self {
            sample_buf: Box::new([0; 2 * 2 * 1152]),
            fr0: 0,
            fr1: 0,
            fr2: 0,
            fr3: usize::MAX,
            num_samples_read: 0,
            num_samples_padding: 0,
            num_samples_to_encode: 0,
            frame_num: 0,
            totalframes: 0,
            device: None,
        }
    }
}

impl Default for RwInput {
    fn default() -> Self {
        Self::new()
    }
}

impl RwPfb {
    pub fn new() -> Self {
        Self {
            subband_buf: Box::new(Aligned([0.0; SB_LEN])),
        }
    }
}

impl Default for RwPfb {
    fn default() -> Self {
        Self::new()
    }
}

impl RwPsy {
    pub fn new() -> Self {
        Self {
            cw: Box::new(Aligned([0.0; HBLKSIZE * 4])),
            thm: [IiiPsyXmin::ZERO; 4],
            en: [IiiPsyXmin::ZERO; 4],
            tot_ener: [0.0; 4],
            pe: [0.0; 4],
            nb_12: Aligned([[0.0; CBANDS * 2]; 4]),
            ms_ratio: [0.0; 2],
            sav: [[[Abr::default(); 4]; 6]; 2],
            ms_ratio_s_old: 0.0,
            ms_ratio_l_old: 0.0,
            blocktype_old: [0; 2],
        }
    }
}

impl Default for RwPsy {
    fn default() -> Self {
        Self::new()
    }
}

impl RwQuant {
    /// The state after `lame_init()`.
    pub fn new() -> Self {
        Self {
            old_value: [180, 180],
            current_step: 4,
            resv_size: 0,
            resv_max: 0,
            vbr_seek_table: VbrSeekInfo {
                sum: 0,
                seen: 0,
                want: 0,
                pos: 0,
                size: 0,
                bag: [0; 400],
            },
            n_vbr_num_frames: 0,
        }
    }
}

impl Default for RwQuant {
    fn default() -> Self {
        Self::new()
    }
}

impl RwStream {
    pub fn new() -> Self {
        Self {
            buf: Box::new([0; LAME_MAXMP3BUFFER]),
            buf_byte_ptr: 0,
            bit_idx: 0,
            header: Box::new(
                [HeaderBuf {
                    write_period: 0,
                    buf: [0; MAX_HEADER_LEN],
                }; MAX_HEADER_BUF],
            ),
            h_ptr: 0,
            w_ptr: 0,
            ancillary_flag: 0,
            main_data_begin: 0,
            output_done_size: 0,
            device: None,
        }
    }
}

impl Default for RwStream {
    fn default() -> Self {
        Self::new()
    }
}

/// `gogo_thread_data`: the working memory of one encoding thread.
///
/// Upstream passes around pointers into the middle of these arrays and reads
/// them with a different shape (for example `mfbuf[0][1]` as the start of a
/// `float [2][4][576]`), so the multi-dimensional arrays that are used that
/// way are flat here, with the C shape in the comment.
pub struct ThreadData {
    /// `float mfbuf[2][4][576]`; -> FFT, -> PFB.
    pub mfbuf: Aligned<[f32; MFBUF_LEN]>,
    /// `float (*sb[4])[18][SBLIMIT]` as indices into `sb_sample`.
    pub sb: [usize; 4],
    /// `float sb_sample[3][2][18][SBLIMIT]`; PFB -> MDCT.
    pub sb_sample: [Aligned<[f32; SB_LEN]>; 3],
    /// MDCT -> non-linear quantization.
    pub xr: Aligned<[[[f32; 576]; 2]; 2]>,
    pub xr_sign: Aligned<[[[u32; 576]; 2]; 2]>,
    /// Non-linear quantization -> iteration loop.
    pub xrpow: Aligned<[[[f32; 576]; 2]; 2]>,
    pub work_xrpow: Aligned<[f32; 576]>,
    pub xrpow_sum: [[f32; 2]; 2],
    pub xrpow_max: [[f32; 2]; 2],
    pub l3_enc: Aligned<[[[i32; 576]; 2]; 2]>,
    pub scalefac: [[IiiScalefac; 2]; 2],
    /// calc_xmin() -> calc_noise().
    pub ath_over: [[i32; 2]; 2],
    /// calc_xmin() -> calc_noise().
    pub l3_xmin: [[IiiPsyXmin; 2]; 2],
    /// `float wsamp_L[2][2][BLKSIZE]` ([granule][channel]); fft() ->
    /// L3psycho_anal().
    pub wsamp_l: Aligned<[f32; 2 * 2 * BLKSIZE]>,
    /// `float wsamp_S[2][2][3][BLKSIZE_s]` ([granule][channel]).
    pub wsamp_s: Aligned<[f32; 2 * 2 * 3 * BLKSIZE_S]>,
    /// `float psywork[576*2*4*4]`: work area of the FFT; quantize.c shares it
    /// for `distort`.
    pub psywork: Aligned<[f32; 576 * 2 * 4 * 4]>,
    /// `float energy[HBLKSIZE*4]`.
    pub energy: Aligned<[f32; HBLKSIZE * 4]>,
    /// `float energy_s[3][HBLKSIZE_s*4]`.
    pub energy_s: Aligned<[f32; 3 * HBLKSIZE_S * 4]>,
    /// Private copy of `RW.tot_ener`.
    pub tot_ener: [f32; 4],
    pub l3_side: IiiSideInfo,
    pub tid: i32,
    /// Padding for the current frame?
    pub padding: i32,
    pub mode_ext: i32,
    pub bitrate_index: i32,
    pub resv_size: i32,
    /// Bits added to part2_3_length as ancillary data, for WMP 6.4
    /// ([granule][channel]).
    pub additional_part2_3_length: [[i32; 2]; 2],
}

impl ThreadData {
    /// The state `initializeThread()` in gogo.c sets up.
    pub fn new(tid: i32, bitrate_index: i32) -> Box<Self> {
        Box::new(Self {
            mfbuf: Aligned([0.0; MFBUF_LEN]),
            sb: [0, 1, 2, 0],
            sb_sample: [Aligned([0.0; SB_LEN]); 3],
            xr: Aligned([[[0.0; 576]; 2]; 2]),
            xr_sign: Aligned([[[0; 576]; 2]; 2]),
            xrpow: Aligned([[[0.0; 576]; 2]; 2]),
            work_xrpow: Aligned([0.0; 576]),
            xrpow_sum: [[0.0; 2]; 2],
            xrpow_max: [[0.0; 2]; 2],
            l3_enc: Aligned([[[0; 576]; 2]; 2]),
            scalefac: [[IiiScalefac::ZERO; 2]; 2],
            ath_over: [[0; 2]; 2],
            l3_xmin: [[IiiPsyXmin::ZERO; 2]; 2],
            wsamp_l: Aligned([0.0; 2 * 2 * BLKSIZE]),
            wsamp_s: Aligned([0.0; 2 * 2 * 3 * BLKSIZE_S]),
            psywork: Aligned([0.0; 576 * 2 * 4 * 4]),
            energy: Aligned([0.0; HBLKSIZE * 4]),
            energy_s: Aligned([0.0; 3 * HBLKSIZE_S * 4]),
            tot_ener: [0.0; 4],
            l3_side: IiiSideInfo::ZERO,
            tid,
            padding: 0,
            mode_ext: 0,
            bitrate_index,
            resv_size: 0,
            additional_part2_3_length: [[0; 2]; 2],
        })
    }
}
