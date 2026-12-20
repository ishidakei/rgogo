/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The encoder behind the gogo.dll API: the `MPGE_*` functions of
//! `engine/gogo.c`, without the parts that open files and devices. Those
//! belong to the I/O layer, which drives an [`Encoder`] and hands it the
//! opened devices.
//!
//! The flow of the initialization code:
//!
//! 1. `MPGE_initializeWork()` ([`Encoder::new`]): clears `RO`, calls
//!    `lame_init()`, sets the defaults of `RO`.
//! 2. `MPGE_setConfigure()` ([`Encoder::set_configure`]): single settings.
//! 3. `MPGE_detectConfigure()`: `initRead()` (number of channels, input
//!    frequency, number of samples) and `initWrite()` in the I/O layer, then
//!    [`Encoder::detect_configure`], which calls `lame_init_params()`.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::api::*;
use crate::bitstream::{flush_bitstream, put_mp3};
use crate::cpu::have_unit;
use crate::dispatch::setup_unit;
use crate::encoder::{
    Regions, Shared, encodeframe_init, lame_encode_mp3_frame, lame_encode_mp3_frame_multi, lock,
};
use crate::get_audio::{get_audio_init, get_pcm};
use crate::lame::{lame_init, lame_init_params};
use crate::state::{
    Be, InputDevice, IterationLoop, JOINT_STEREO, MONO, NOT_SET, OutputDevice, Ro, STEREO,
    ThreadData, VBR_ABR, VBR_OFF, VBR_RH,
};
use crate::tables::BITRATE_TABLE;
use crate::thread::{Semaphore, gogo_get_cpu_count};
use crate::util::find_nearest_bitrate;

/*
 * The two constants below are ported from engine/version.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003,2004 gogo-developer
 */

/// `VERSION_NUM` of version.h.
pub const VERSION_NUM: u32 = 0x313;
/// `VERSION` of version.h, in the same form. The text is rgogo's own, so that
/// a user can tell which of the two DLLs a program has loaded; upstream's is
/// "ver. 3.13 ( May. 20 2004 )". `VERSION_NUM` stays upstream's, because
/// programs may compare it.
pub const VERSION: &str = "ver. 3.13r ( Dec. 20 2026 )";

/// One encoding thread's data, shared between the thread and the API
/// functions. Upstream's main thread writes into the data of a sleeping
/// thread when encoding starts; the mutex stands for that hand-over.
type ThreadLocal = Arc<Mutex<Box<ThreadData>>>;

/// The state of the encoder between `MPGE_initializeWork()` and
/// `MPGE_endCoder()`: upstream's globals `RO`, `RW` and `BE`.
pub struct Encoder {
    /// `RO` and `RW`. The encoding threads hold further references while
    /// they exist, from [`Encoder::detect_configure`] to
    /// [`Encoder::close_coder`]; outside of that the encoder owns it alone
    /// and may change `RO`.
    shared: Arc<Shared>,
    /// `BE`.
    be: Be,
    /// `RO.tl`: the list of the threads' data, in upstream's order (the
    /// thread created last comes first).
    tl: Vec<ThreadLocal>,
    /// The encoding threads; each returns its `exit_status`.
    threads: Vec<JoinHandle<Meret>>,
    /// `RO.lame_encode_init`.
    lame_encode_init: bool,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    /// Sets up the read-only global variables with their defaults, and
    /// detects the CPU.
    ///
    /// Ported from `MPGE_initializeWork()` in gogo.c. Upstream's error
    /// returns do not occur here: there is always an FPU, and nothing needs
    /// to be set up for threads.
    pub fn new() -> Self {
        let mut ro = Ro::zeroed();
        let mut be = Be::default();
        lame_init(&mut ro, &mut be);

        ro.n_channel = 2;
        ro.out_samplerate = 0; // 0 = auto configure
        ro.n_sample = -1;
        be.rate_kbps = 128;
        be.quality = 5;
        ro.mode = NOT_SET;

        ro.debug = 0;
        ro.silent = 0;

        // setup CPU
        be.unit = have_unit();
        ro.n_cpu = 0; // auto configure
        ro.n_thread = 0;
        gogo_get_cpu_count(&mut ro.n_cpu, &mut ro.n_thread);
        if ro.n_thread > 1 {
            be.unit |= MU_T_MULTI;
        }

        Self {
            shared: Arc::new(Shared::new(ro)),
            be,
            tl: Vec::new(),
            threads: Vec::new(),
            lame_encode_init: false,
        }
    }

    /// `RO`.
    pub fn ro(&self) -> &Ro {
        &self.shared.ro
    }

    /// `RO` for changing; `None` while encoding threads exist.
    pub fn ro_mut(&mut self) -> Option<&mut Ro> {
        Arc::get_mut(&mut self.shared).map(|shared| &mut shared.ro)
    }

    /// `RO` and `RW`.
    pub fn shared(&self) -> &Shared {
        &self.shared
    }

    /// `BE`.
    pub fn be(&self) -> &Be {
        &self.be
    }

    pub fn be_mut(&mut self) -> &mut Be {
        &mut self.be
    }

    /// `RO` and `BE` together, for the initialization code of the I/O layer;
    /// `None` while encoding threads exist.
    pub fn ro_be_mut(&mut self) -> Option<(&mut Ro, &mut Be)> {
        let be = &mut self.be;
        Arc::get_mut(&mut self.shared).map(|shared| (&mut shared.ro, be))
    }

    /// Installs the opened input: `RO.read_input_device` after `initRead()`.
    pub fn set_input_device(&mut self, device: Option<Box<dyn InputDevice>>) {
        lock(&self.shared.input).device = device;
    }

    /// Takes the input back, to close it (`finalizeRead()`).
    pub fn take_input_device(&mut self) -> Option<Box<dyn InputDevice>> {
        lock(&self.shared.input).device.take()
    }

    /// Installs the opened output: `RO.write_output_device` after
    /// `initWrite()`.
    pub fn set_output_device(&mut self, device: Option<Box<dyn OutputDevice>>) {
        lock(&self.shared.stream).device = device;
    }

    /// Takes the output back, to close it (`finalizeWrite()`).
    pub fn take_output_device(&mut self) -> Option<Box<dyn OutputDevice>> {
        lock(&self.shared.stream).device.take()
    }

    /// Returns the available units as `MU_t*` bits.
    ///
    /// Ported from `MPGE_getUnitStates()` in gogo.c.
    pub fn get_unit_states() -> u32 {
        // Callers written for upstream know nothing of rgogo's own bits.
        have_unit() & !MU_T_RGOGO
    }

    /// Sets one setting. The settings that take file names, callbacks or
    /// data (`MC_INPUTFILE`, `MC_OUTPUTFILE`, `MC_OUTPUT_FORMAT`,
    /// `MC_ADDTAG`, `MC_RIFF_INFO`) are the I/O layer's; like every unknown
    /// key they are a parameter error here.
    ///
    /// Upstream's parameters are `UPARAM` (`unsigned long`) and its settings
    /// are `int`, so the values are passed as 32 bits.
    ///
    /// Ported from `MPGE_setConfigure()` in gogo.c.
    pub fn set_configure(&mut self, mode: u32, para1: u32, para2: u32) -> Meret {
        let be = &mut self.be;
        // Upstream writes RO without any check; here RO cannot change while
        // the encoding threads read it.
        let Some(shared) = Arc::get_mut(&mut self.shared) else {
            return ME_PARAMERROR;
        };
        let ro = &mut shared.ro;

        /// Switches `bits` on in `be.unit` when `on` and the CPU has `need`,
        /// and switches `off_bits` off otherwise.
        fn use_unit(be: &mut Be, on: u32, need: u32, bits: u32, off_bits: u32) -> Meret {
            if on != 0 && (have_unit() & need) != 0 {
                be.unit |= bits;
            } else {
                be.unit &= !off_bits;
            }
            ME_NOERR
        }

        match mode {
            MC_ENCODEMODE => {
                match para1 {
                    MC_MODE_MONO => ro.mode = MONO,
                    MC_MODE_STEREO => ro.mode = STEREO,
                    MC_MODE_JOINT | MC_MODE_MSSTEREO => ro.mode = JOINT_STEREO,
                    // MC_MODE_DUALCHANNEL: upstream has not decided what to
                    // do with it.
                    _ => return ME_PARAMERROR,
                }
                ME_NOERR
            }
            MC_BITRATE => {
                be.rate_kbps = para1 as i32;
                ME_NOERR
            }
            MC_INPFREQ => {
                be.inp_freq_hz = para1 as i32;
                ME_NOERR
            }
            MC_OUTFREQ => {
                ro.out_samplerate = para1 as i32;
                ME_NOERR
            }
            MC_EMPHASIS => {
                ro.emphasis = para1 as i32;
                ME_NOERR
            }
            MC_USEPSY => {
                be.quality = if para1 != 0 { 5 } else { 8 };
                ME_NOERR
            }
            MC_ENCODE_QUALITY => {
                if para1 > 9 {
                    return ME_PARAMERROR;
                }
                be.quality = para1 as i32;
                ME_NOERR
            }
            // Without MMX, EMMX is not used either.
            MC_USEMMX => use_unit(be, para1, MU_T_MMX, MU_T_MMX, MU_T_MMX | MU_T_EMMX),
            // With EMMX, MMX is used too.
            MC_USEEMMX => use_unit(be, para1, MU_T_EMMX, MU_T_MMX | MU_T_EMMX, MU_T_EMMX),
            MC_USECMOV => use_unit(be, para1, MU_T_CMOV, MU_T_CMOV, MU_T_CMOV),
            // Without 3DNow!, Enhanced 3DNow! is not used either.
            MC_USE3DNOW => use_unit(be, para1, MU_T_3DN, MU_T_3DN, MU_T_3DN | MU_T_E3DN),
            // With Enhanced 3DNow!, 3DNow! is used too.
            MC_USEE3DNOW => use_unit(be, para1, MU_T_E3DN, MU_T_3DN | MU_T_E3DN, MU_T_E3DN),
            // Without SSE, SSE2 is not used either; nor are the extensions
            // upstream does not know (the same below).
            MC_USESSE => use_unit(
                be,
                para1,
                MU_T_SSE,
                MU_T_SSE,
                MU_T_SSE | MU_T_SSE2 | MU_T_RGOGO,
            ),
            // With SSE2, SSE is used too.
            MC_USESSE2 => use_unit(
                be,
                para1,
                MU_T_SSE2,
                MU_T_SSE | MU_T_SSE2,
                MU_T_SSE2 | MU_T_RGOGO,
            ),
            // Not in upstream.
            MC_USEAVX2 => use_unit(
                be,
                para1,
                MU_T_AVX2,
                MU_T_SSE | MU_T_SSE2 | MU_T_AVX2,
                MU_T_RGOGO,
            ),
            // Not in upstream.
            MC_USEAVX512 => use_unit(
                be,
                para1,
                MU_T_AVX512F,
                MU_T_SSE | MU_T_SSE2 | MU_T_AVX2 | (have_unit() & MU_T_AVX512),
                MU_T_AVX512,
            ),
            MC_USESPC1 => {
                if para1 != 0 {
                    be.unit |= MU_T_SPC1;
                } else {
                    be.unit &= !MU_T_SPC1;
                }
                ME_NOERR
            }
            MC_USESPC2 => {
                if para1 != 0 {
                    be.unit |= MU_T_SPC2;
                } else {
                    be.unit &= !MU_T_SPC2;
                }
                ME_NOERR
            }
            MC_ABR => {
                ro.vbr = VBR_ABR;
                ME_NOERR
            }
            MC_WRITELAMETAG => {
                ro.b_write_lame_tag = (para1 != 0) as i32;
                ME_NOERR
            }
            MC_WRITEVBRTAG => {
                ro.b_write_vbr_tag = (para1 != 0) as i32;
                ME_NOERR
            }
            MC_CPU => {
                ro.n_cpu = para1 as i32;
                ro.n_thread = 0;
                if ro.n_cpu < 0 {
                    return ME_PARAMERROR;
                }
                be.unit &= !MU_T_MULTI;
                gogo_get_cpu_count(&mut ro.n_cpu, &mut ro.n_thread);
                if ro.n_thread > 1 {
                    be.unit |= MU_T_MULTI;
                }
                ME_NOERR
            }
            MC_VBR => {
                ro.vbr = VBR_RH;
                be.vbr_q = (para1 as i32).clamp(0, 9);
                ME_NOERR
            }
            MC_VBRBITRATE => {
                ro.brate = para1 as i32;
                be.vbr_min_bitrate_kbps = ro.brate;
                if para2 as i32 != -1 {
                    be.vbr_max_bitrate_kbps = para2 as i32;
                }
                ME_NOERR
            }
            MC_USELPF16 => {
                be.lowpassfreq = if para1 != 0 { 0 } else { -1 };
                ME_NOERR
            }
            // Not in upstream.
            MC_FOLDFIX => {
                ro.foldfix = para1 != 0;
                ME_NOERR
            }
            _ => ME_PARAMERROR,
        }
    }

    /// Ported from `initializeThread()` in gogo.c.
    fn initialize_thread(&mut self) -> Meret {
        let n_thread = self.shared.ro.n_thread;
        self.tl.clear();
        // Upstream only asserts this, and then crashes on the empty list. It
        // happens after MC_CPU was given a negative count.
        if n_thread < 1 {
            return ME_PARAMERROR;
        }
        for tid in 0..n_thread {
            let data = ThreadData::new(tid, self.be.cbr_bitrate);
            // Each new entry goes to the head of upstream's list.
            self.tl.insert(0, Arc::new(Mutex::new(data)));
        }
        ME_NOERR
    }

    /// The part of `MPGE_detectConfigure()` that follows `initRead()` and
    /// `initWrite()`: derives every remaining parameter, allocates the
    /// threads' data, creates the encoding threads (asleep), and selects the
    /// routines for the CPU.
    ///
    /// Ported from `MPGE_detectConfigure()` in gogo.c.
    pub fn detect_configure(&mut self) -> Meret {
        let Some(shared) = Arc::get_mut(&mut self.shared) else {
            return ME_INTERNALERROR;
        };
        let ro = &mut shared.ro;
        let be = &mut self.be;

        if ro.vbr != VBR_ABR {
            be.rate_kbps = find_nearest_bitrate(be.rate_kbps, (ro.out_samplerate > 28000) as i32);
        }
        ro.brate = be.rate_kbps;

        let ret = lame_init_params(
            ro,
            be,
            shared.input.get_mut().unwrap_or_else(|e| e.into_inner()),
            shared.psy.get_mut().unwrap_or_else(|e| e.into_inner()),
            shared.quant.get_mut().unwrap_or_else(|e| e.into_inner()),
            shared.stream.get_mut().unwrap_or_else(|e| e.into_inner()),
        );
        if ret != ME_NOERR {
            return ret;
        }
        let input = shared.input.get_mut().unwrap_or_else(|e| e.into_inner());
        shared.frame_num.store(input.frame_num, Ordering::Relaxed);
        shared
            .totalframes
            .store(input.totalframes, Ordering::Relaxed);

        if ro.vbr == VBR_OFF {
            ro.iteration_loop = IterationLoop::Cbr;
        } else if ro.vbr == VBR_ABR {
            ro.iteration_loop = IterationLoop::Abr;
            ro.iteration_finish = true;
        } else {
            ro.iteration_loop = IterationLoop::Vbr;
            ro.iteration_finish = true;
        }

        {
            let brate;
            if ro.vbr == VBR_OFF {
                brate = ro.brate;
                ro.getframebits_vbr = false;
            } else {
                brate = BITRATE_TABLE[ro.version as usize][1];
                ro.getframebits_vbr = true;
            }
            let whole_spf = (ro.version + 1) * 72000 * brate / ro.out_samplerate;
            ro.bits_per_frame = 8 * whole_spf;
        }

        // The result of parsing the options may come to be used here.
        setup_unit(ro, be.unit);

        if ro.n_thread > 1 {
            // gogo_create_mutex(), gogo_create_semaphore()
            shared.start_encode = Semaphore::new();
            shared.getpcm_in = Semaphore::new();
            shared.getpcm_out = Semaphore::new();

            // init flag
            shared.termencode_flag.store(false, Ordering::SeqCst);
            shared.getpcm_status.store(ME_NOERR, Ordering::SeqCst);

            // init getpcm() sync
            shared.getpcm_in.lock();
            shared.getpcm_out.lock();

            // keep all threads sleeping
            shared.start_encode.lock();
        }

        let ret = self.initialize_thread();
        if ret != ME_NOERR {
            return ret;
        }

        self.lame_encode_init = false;

        // create threads
        //
        // Upstream creates them before it chooses the iteration loop and
        // calls setupUNIT() above. Here they come last, because RO cannot
        // change any more once the threads share it; they sleep until
        // encoding starts either way.
        if self.shared.ro.n_thread > 1 {
            for tl in &self.tl {
                let shared = Arc::clone(&self.shared);
                let tl = Arc::clone(tl);
                let thread = std::thread::Builder::new().spawn(move || encodethread(&shared, &tl));
                match thread {
                    Ok(handle) => self.threads.push(handle),
                    Err(_) => return ME_INTERNALERROR,
                }
            }
        }

        ME_NOERR
    }

    /// Reads and encodes one frame, single-threaded. Returns the number of
    /// samples per channel in the frame, 0 at the end of the stream (the
    /// rest of the bitstream is flushed then), or -1 on an error.
    ///
    /// Ported from `encodeframe()` in gogo.c.
    fn encodeframe(&mut self) -> i32 {
        let shared = &*self.shared;
        let ro = &shared.ro;
        let Some(tl) = self.tl.first() else {
            return -1;
        };
        // The locks are never contended here: there is only this thread.
        let mut tl = lock(tl);
        let tl: &mut ThreadData = &mut tl;
        let mut input = lock(&shared.input);
        let mut pad = lock(&shared.pad);
        let mut psy = lock(&shared.psy);
        let mut ath = lock(&shared.ath);
        let mut quant = lock(&shared.quant);
        let mut stream = lock(&shared.stream);

        if !self.lame_encode_init {
            self.lame_encode_init = true;

            get_audio_init(ro, &mut input);
            (ro.fns.pcm.dist_mfbuf)(ro, &input, &mut tl.mfbuf.0);
            let previous = tl.sb[ro.mode_gr as usize];
            encodeframe_init(
                ro,
                &tl.mfbuf.0,
                &mut tl.sb_sample[previous].0,
                &mut pad,
                &mut ath,
            );
        }
        let iread = get_pcm(ro, &mut input);
        if iread < 0 {
            return -1;
        }
        if iread == 0 {
            // mp3 related stuff. bit buffer might still contain some mp3 data
            flush_bitstream(ro, &mut stream);
        } else {
            shared.count_frame(&mut input);
            (ro.fns.pcm.dist_mfbuf)(ro, &input, &mut tl.mfbuf.0);
            let regions = Regions {
                pad: &mut pad,
                psy: &mut psy,
                ath: &mut ath,
                quant: &mut quant,
                stream: &mut stream,
            };
            let imp3 = lame_encode_mp3_frame(ro, tl, regions);
            if imp3 < 0 {
                (ro.printf)(&format!("mp3 internal error:  error code={imp3}\n"));
                return -1;
            }
        }

        if put_mp3(&mut stream) < 0 {
            return -1;
        }
        iread
    }

    /// The start of multithreaded encoding: reads the first samples, sets up
    /// the first frame in the data of the first thread of the list, and
    /// wakes the threads up.
    fn start_threads(&mut self, track: bool) -> Meret {
        let shared = &*self.shared;
        let ro = &shared.ro;
        let Some(tl) = self.tl.first() else {
            return ME_INTERNALERROR;
        };
        {
            let mut tl = lock(tl);
            let mut input = lock(&shared.input);
            get_audio_init(ro, &mut input);
            (ro.fns.pcm.dist_mfbuf)(ro, &input, &mut tl.mfbuf.0);
            encodeframe_init(
                ro,
                &tl.mfbuf.0,
                &mut lock(&shared.pfb).subband_buf.0,
                &mut lock(&shared.pad),
                &mut lock(&shared.ath),
            );
        }

        // frame or track encode setting
        shared.trackencode_flag.store(track, Ordering::SeqCst);

        // wake threads up
        if !shared.start_encode.unlock() {
            return ME_INTERNALERROR;
        }
        ME_NOERR
    }

    /// Encodes one frame. Returns `ME_EMPTYSTREAM` at the end of the stream.
    ///
    /// With several threads this lets one thread read one frame of PCM and
    /// returns when it has; the frame is encoded behind the caller's back.
    ///
    /// Ported from `MPGE_processFrame()` in gogo.c.
    pub fn process_frame(&mut self) -> Meret {
        if self.shared.ro.n_thread > 1 {
            // multithread encoding
            if !self.lame_encode_init {
                self.lame_encode_init = true;
                let ret = self.start_threads(false);
                if ret != ME_NOERR {
                    return ret;
                }
            }

            // before get_pcm() sync
            if !self.shared.getpcm_in.unlock() {
                return ME_INTERNALERROR;
            }

            // after get_pcm() sync
            self.shared.getpcm_out.lock();

            return self.shared.getpcm_status.load(Ordering::SeqCst);
        }

        match self.encodeframe() {
            -1 => ME_INTERNALERROR,
            0 => ME_EMPTYSTREAM,
            _ => ME_NOERR,
        }
    }

    /// Encodes the whole input. With several threads this only starts them:
    /// they encode by themselves, and [`Encoder::close_coder`] waits for
    /// them.
    ///
    /// Ported from `MPGE_processTrack()` in gogo.c.
    pub fn process_track(&mut self) -> Meret {
        if self.shared.ro.n_thread > 1 {
            // multithread encoding
            self.lame_encode_init = true;
            return self.start_threads(true);
        }

        loop {
            let ret = self.encodeframe();
            if ret == -1 {
                return ME_INTERNALERROR;
            }
            if ret <= 0 {
                return ME_NOERR;
            }
        }
    }

    /// The part of `MPGE_closeCoder()` that comes before the devices are
    /// closed: with several threads, stops and joins them and flushes the
    /// rest of the bitstream.
    ///
    /// When this returns an error upstream returns it at once, leaving the
    /// devices open and the threads' data allocated.
    ///
    /// Ported from `MPGE_closeCoder()` in gogo.c.
    pub fn close_coder(&mut self) -> Meret {
        let mut ret = ME_NOERR;

        if self.shared.ro.n_thread > 1 {
            // finish encoding
            let shared = &*self.shared;

            if !self.lame_encode_init {
                // if threads haven't waked up, wake threads up with
                // frame_encode setting
                shared.trackencode_flag.store(false, Ordering::SeqCst);
                shared.getpcm_status.store(ME_NOERR, Ordering::SeqCst);
                shared.start_encode.unlock();
            }

            // term encoding only when encoding by a frame
            if !shared.trackencode_flag.load(Ordering::SeqCst)
                && shared.getpcm_status.load(Ordering::SeqCst) == ME_NOERR
            {
                shared.termencode_flag.store(true, Ordering::SeqCst);
                if !shared.getpcm_in.unlock() {
                    return ME_INTERNALERROR;
                }
            }

            for thread in self.threads.drain(..) {
                let Ok(exit_status) = thread.join() else {
                    return ME_INTERNALERROR;
                };
                if exit_status != ME_NOERR && exit_status != ME_EMPTYSTREAM {
                    ret = exit_status;
                }
            }

            // mp3 related stuff. bit buffer might still contain some mp3
            // data. If nothing was encoded, flush_bitstream() does nothing.
            let mut stream = lock(&shared.stream);
            flush_bitstream(&shared.ro, &mut stream);
            if put_mp3(&mut stream) < 0 {
                return ME_INTERNALERROR;
            }
        }

        ret
    }

    /// The end of `MPGE_closeCoder()`, after the devices are closed: frees
    /// the threads' data.
    ///
    /// Ported from `finalizeThread()` in gogo.c.
    pub fn finalize_thread(&mut self) -> Meret {
        self.tl.clear();
        ME_NOERR
    }

    /// Runs `f` on the data of the first thread of upstream's list
    /// (`RO.tl`), which the VBR tag takes header bits from; `None` when
    /// there is no thread data.
    pub fn with_first_thread<R>(&self, f: impl FnOnce(&ThreadData) -> R) -> Option<R> {
        self.tl.first().map(|tl| f(&lock(tl)))
    }

    /// Reads a setting or a counter. The settings that are strings
    /// (`MG_INPUTFILE`, `MG_OUTPUTFILE`) are the I/O layer's. `None` is
    /// upstream's `ME_PARAMERROR`.
    ///
    /// Ported from `MPGE_getConfigure()` in gogo.c.
    pub fn get_configure(&self, mode: u32) -> Option<i32> {
        let ro = &self.shared.ro;
        let be = &self.be;
        let unit = |bit: u32| Some((be.unit & bit != 0) as i32);
        match mode {
            MG_ENCODEMODE => match ro.mode {
                MONO => Some(MC_MODE_MONO as i32),
                STEREO => Some(MC_MODE_STEREO as i32),
                JOINT_STEREO => Some(MC_MODE_JOINT as i32),
                _ => None,
            },
            MG_BITRATE => Some(be.rate_kbps),
            MG_INPFREQ => Some(be.inp_freq_hz),
            MG_OUTFREQ => Some(ro.out_samplerate),
            MG_STARTOFFSET => Some(-1),
            MG_USEPSY => Some((be.quality <= 5) as i32),
            MG_USEMMX => unit(MU_T_MMX),
            MG_USE3DNOW => unit(MU_T_3DN),
            MG_USESSE => unit(MU_T_SSE),
            MG_USEE3DNOW => unit(MU_T_E3DN),
            MG_USECMOV => unit(MU_T_CMOV),
            MG_USEEMMX => unit(MU_T_EMMX),
            MG_USESSE2 => unit(MU_T_SSE2),
            MG_CLFLUSH => unit(MU_T_CLFLUSH),
            // MU_tALTIVEC is a PowerPC bit with the value of MU_tSSE;
            // upstream tests it on x86 all the same.
            MG_USEALTIVEC => unit(MU_T_SSE),
            MG_USESPC1 => unit(MU_T_SPC1),
            MG_USESPC2 => unit(MU_T_SPC2),
            MG_COUNT_FRAME => Some(self.shared.totalframes.load(Ordering::Relaxed)),
            MG_NUM_OF_SAMPLES => Some(ro.framesize),
            MG_MPEG_VERSION => Some(0),
            MG_FRAME => Some(self.shared.frame_num.load(Ordering::Relaxed)),
            // Not in upstream.
            MG_FOLDFIX => Some(ro.foldfix as i32),
            MG_USEAVX2 => unit(MU_T_AVX2),
            MG_USEAVX512 => unit(MU_T_AVX512F),
            _ => None,
        }
    }

    /// Ported from `MPGE_getVersion()` in gogo.c.
    pub fn get_version() -> (u32, &'static str) {
        (VERSION_NUM, VERSION)
    }
}

/// The body of an encoding thread: reads and encodes frames until the input
/// ends or encoding is stopped, and returns the thread's `exit_status`.
///
/// Upstream sets the x87 control word of the thread here
/// (`setFpuState(GOGO_FPU_STATE)`); the Rust code computes with SSE, which
/// that word does not govern.
///
/// Ported from `encodethread()` in gogo.c.
fn encodethread(shared: &Shared, tl: &Mutex<Box<ThreadData>>) -> Meret {
    let ro = &shared.ro;

    // sleep until startencode
    shared.start_encode.lock();
    // wakes another threads up
    if !shared.start_encode.unlock() {
        return ME_INTERNALERROR;
    }

    let mut tl = lock(tl);
    let tl: &mut ThreadData = &mut tl;
    let track = shared.trackencode_flag.load(Ordering::SeqCst);

    let mut exit_status;
    // Leaving the loop gives up the region the thread is in, as upstream's
    // gogo_unlock_mutex(tl->critical_region) after the loop does.
    loop {
        let mut input = lock(&shared.input);

        // before get_pcm() sync
        if !track {
            shared.getpcm_in.lock();
        }

        // check term encode flag
        if shared.termencode_flag.load(Ordering::SeqCst) {
            exit_status = ME_EMPTYSTREAM;
            shared.getpcm_status.store(exit_status, Ordering::SeqCst);
            break;
        }

        let iread = get_pcm(ro, &mut input);
        exit_status = ME_NOERR;
        if iread <= 0 {
            exit_status = if iread == 0 {
                ME_EMPTYSTREAM
            } else {
                ME_INTERNALERROR
            };
        }

        // save get_pcm() result
        shared.getpcm_status.store(exit_status, Ordering::SeqCst);

        // after get_pcm() sync
        if !track {
            shared.getpcm_out.unlock();
        }

        if exit_status != ME_NOERR {
            break;
        }

        shared.count_frame(&mut input);

        (ro.fns.pcm.dist_mfbuf)(ro, &input, &mut tl.mfbuf.0);

        let pad = lock(&shared.pad);
        drop(input);

        let (imp3, mut stream) = lame_encode_mp3_frame_multi(shared, tl, pad);
        if imp3 < 0 {
            (ro.printf)(&format!(
                "thread {}: mp3 internal error:  error code={}\n",
                imp3, tl.tid
            ));
            exit_status = ME_INTERNALERROR;
            break;
        }

        if put_mp3(&mut stream) < 0 {
            exit_status = ME_WRITEERROR;
            break;
        }
    }
    if !track {
        shared.getpcm_in.unlock();
    }
    exit_status
}

#[cfg(all(test, feature = "upstream-compare"))]
mod upstream_compare;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let mut enc = Encoder::new();
        assert_eq!(
            enc.set_configure(MC_ENCODEMODE, MC_MODE_MSSTEREO, 0),
            ME_NOERR
        );
        assert_eq!(enc.get_configure(MG_ENCODEMODE), Some(MC_MODE_JOINT as i32));
        assert_eq!(
            enc.set_configure(MC_ENCODEMODE, MC_MODE_DUALCHANNEL, 0),
            ME_PARAMERROR
        );
        assert_eq!(enc.set_configure(MC_BITRATE, 192, 0), ME_NOERR);
        assert_eq!(enc.get_configure(MG_BITRATE), Some(192));
        assert_eq!(enc.set_configure(MC_ENCODE_QUALITY, 10, 0), ME_PARAMERROR);
        assert_eq!(enc.set_configure(MC_USEPSY, 0, 0), ME_NOERR);
        assert_eq!(enc.get_configure(MG_USEPSY), Some(0));
        assert_eq!(enc.set_configure(MC_VBR, 12, 0), ME_NOERR);
        assert_eq!(enc.be().vbr_q, 9);
        assert_eq!(enc.set_configure(MC_THREAD_PRIORITY, 1, 0), ME_PARAMERROR);
        assert_eq!(enc.get_configure(MG_STARTOFFSET), Some(-1));
        assert_eq!(enc.get_configure(MG_READTHREAD_PRIORITY), None);
        assert_eq!(enc.set_configure(MC_CPU, u32::MAX, 0), ME_PARAMERROR);
    }
}
