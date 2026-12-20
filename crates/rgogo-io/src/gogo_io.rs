/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * The functions of this file follow the declarations of engine/gogo_io.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * The callback types UserInputFunc and UserOutputFunc and the struct
 * UserInput below are ported from engine/gogo.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 1999-2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! Input and output devices, formats and filters. Ported from
//! `file_io/gogo_io.c` (with `engine/gogo_io.h`).
//!
//! Upstream builds its input as a chain: a device (file, standard input, a
//! function of the caller, libsnd), a format on top of it that finds out
//! what the PCM is (the WAV header, or the fixed settings of raw PCM), and
//! filters that turn the PCM into what the encoder takes (16 bits, mono when
//! encoding mono, a sample rate MPEG audio has). Each stage is a "device"
//! with a read and a close function that replaces the one before it. Here
//! each stage owns the one before it, and closing is dropping.
//!
//! The output is a device (file, standard output, a function of the caller)
//! and a format (plain MP3, RIFF/WAVE, RIFF/RMP) that writes around the MP3
//! data when the device is opened and closed.
//!
//! All sizes are 32 bits, as `size_t`, `int` and `long` are in upstream's
//! builds.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rgogo_core::api::*;
use rgogo_core::bitstream::init_bit_stream_w;
use rgogo_core::encoder::lock;
use rgogo_core::state::{Be, InputDevice, MONO, OutputDevice, Ro};
use rgogo_core::util::map2_mp3_frequency;
use rgogo_core::vbrtag::create_vbr_tag;

use crate::filehead::{SIZE_OF_CK_FACT, SIZE_OF_CK_FMT, SIZE_OF_CK_RMP, SIZE_OF_CK_WAVE};
use crate::mpge::Mpge;
use crate::tool::{MAX_FILE_LEN, change_suffix, get_wave_info};

/// The input callback of `struct MCP_INPDEV_USERFUNC` (`MPGE_USERFUNC`): it
/// fills the whole buffer with PCM and returns `ME_NOERR`, padding with
/// zeros when the input ends inside the buffer, or returns `ME_EMPTYSTREAM`
/// (anything but `ME_NOERR`) when nothing is left.
pub type UserInputFunc = Box<dyn FnMut(&mut [u8]) -> Meret + Send>;

/// The output callback (`MPGE_USERFUNC`): `Some(bytes)` is to be written and
/// answered with `ME_NOERR`; `None` stands for upstream's call with
/// `buf == NULL`, see [`crate::Output::UserFunc`].
pub type UserOutputFunc = Box<dyn FnMut(Option<&[u8]>) -> Meret + Send>;

pub(crate) type SharedUserInput = Arc<Mutex<UserInputFunc>>;
pub(crate) type SharedUserOutput = Arc<Mutex<UserOutputFunc>>;

/*
 * The struct below is ported from engine/global.h:
 *
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 */

/// `PCM_FORMAT` of global.h: what a stage of the input chain delivers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PcmFormat {
    /// Size of the data in bytes, or `MC_INPDEV_MEMORY_NOSIZE` if unknown.
    pub(crate) n_size: u32,
    pub(crate) n_bit: i32,
    pub(crate) n_freq: i32,
    pub(crate) n_chn: i32,
}

/// The functions `BE.open_input_device` can point to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputDeviceKind {
    File,
    Stdin,
    UserFunc,
    LibSnd,
}

/// The functions `BE.open_input_format` can point to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputFormat {
    Wav,
    Raw,
}

/// The functions `BE.open_output_device` can point to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputDeviceKind {
    File,
    Stdout,
    UserFunc,
    UserFuncWithVbrTag,
}

/// The functions `BE.open_output_format` can point to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Mp3,
    Wav,
    Rmp,
}

/// The static `input_user_func` of gogo_io.c: a copy of the caller's
/// `struct MCP_INPDEV_USERFUNC`.
#[derive(Default)]
pub(crate) struct InputUserFunc {
    pub(crate) func: Option<SharedUserInput>,
    pub(crate) n_size: u32,
    pub(crate) n_bit: i32,
    pub(crate) n_freq: i32,
    pub(crate) n_chn: i32,
}

/// The settings of raw PCM input: the statics `input_raw_format_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawFormat {
    pub(crate) n_bit: i32,
    pub(crate) n_chn: i32,
    pub(crate) n_freq: i32,
}

impl RawFormat {
    const DEFAULT: Self = Self {
        n_bit: 16,
        n_chn: 2,
        n_freq: 44100,
    };
}

/// The members of upstream's `BE` and `RO` about files and devices, and the
/// file-level statics of gogo_io.c.
pub(crate) struct Io {
    /// `BE.inFileName`, without its NUL.
    pub(crate) in_file_name: Vec<u8>,
    /// `BE.outFileName`, without its NUL.
    pub(crate) out_file_name: Vec<u8>,
    /// The file `in_file_name` names, when the caller gave one.
    pub(crate) in_path: Option<PathBuf>,
    /// The file `out_file_name` names, when the caller gave one or the name
    /// was derived from the input's.
    pub(crate) out_path: Option<PathBuf>,
    /// `BE.riffInfo`: the sub-chunks of the LIST/INFO chunk.
    pub(crate) riff_infos: Vec<u8>,
    /// `BE.addtagInfo`: the data to append to an MP3 file.
    pub(crate) addtag: Vec<u8>,
    pub(crate) open_input_device: Option<InputDeviceKind>,
    pub(crate) open_input_format: Option<InputFormat>,
    pub(crate) open_output_device: Option<OutputDeviceKind>,
    pub(crate) open_output_format: Option<OutputFormat>,
    /// `RO.input_device_handle` with `RO.read_input_device` while
    /// `initRead()` builds the chain, and after it failed. Once it has
    /// succeeded the encoder holds the chain.
    pub(crate) input: Option<Box<dyn InputDevice>>,
    /// Whether `close_input_raw_format()` is part of
    /// `BE.close_input_device`.
    raw_format_open: bool,
    /// `RO.output_device_handle` with `RO.write_output_device`. The encoder
    /// holds a second reference to write the MP3 data through.
    pub(crate) output: Option<Arc<Mutex<OutDevice>>>,
    /// Whether `BE.seek_top_output_device` is set.
    seek_top_output_device: bool,
    /// The format whose close function `BE.close_output_device` starts
    /// with; `None` when it is the device's own.
    close_output_format: Option<OutputFormat>,
    pub(crate) input_raw_format: RawFormat,
    pub(crate) input_user_func: InputUserFunc,
    /// The static `output_user_func`.
    pub(crate) output_user_func: Option<SharedUserOutput>,
}

/// A file name of upstream as a path, for the names the caller gave no path
/// for.
fn bytes_to_path(name: &[u8]) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        PathBuf::from(std::ffi::OsStr::from_bytes(name))
    }
    #[cfg(not(unix))]
    {
        PathBuf::from(String::from_utf8_lossy(name).into_owned())
    }
}

/// What `changeSuffix()` does to a file name, done to the path the name
/// stands for: cuts the suffix off when `cut` is set and appends `ext`.
///
/// The name is bytes in the caller's encoding and the path need not be, so
/// the cut is located in the path itself: the suffix `changeSuffix()` cuts
/// starts at the last dot of the name.
fn path_with_suffix(path: &Path, cut: bool, ext: &str) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let mut bytes = path.as_os_str().as_bytes().to_vec();
        if cut && let Some(dot) = bytes.iter().rposition(|&b| b == b'.') {
            bytes.truncate(dot);
        }
        bytes.extend_from_slice(ext.as_bytes());
        PathBuf::from(std::ffi::OsString::from_vec(bytes))
    }
    #[cfg(not(unix))]
    {
        let mut text = path.to_string_lossy().into_owned();
        if cut && let Some(dot) = text.rfind('.') {
            text.truncate(dot);
        }
        text.push_str(ext);
        PathBuf::from(text)
    }
}

/// The suffix of a file name as upstream takes it: from the last dot on
/// (`strrchr(name, '.')`).
fn suffix(name: &[u8]) -> Option<&[u8]> {
    name.iter()
        .rposition(|&b| b == b'.')
        .map(|dot| &name[dot..])
}

/// `fread(buf, 1, buf.len(), file)`: reads until the buffer is full, the
/// input ends or an error occurs.
fn fread(reader: &mut impl Read, buf: &mut [u8]) -> usize {
    let mut total = 0;
    while total < buf.len() {
        match reader.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    total
}

/// A `double` converted to a 32-bit `long` the way x86 code does it: values
/// that do not fit give 0x80000000.
fn double_to_long(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

// ---- file input: open, read, close ----

/// Ported from `read_input_file()` and `close_input_file()` in gogo_io.c.
struct FileInput(BufReader<File>);

impl InputDevice for FileInput {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        fread(&mut self.0, buf)
    }
}

// ---- standard input: open, close ----

/// Standard input with `read_input_file()`; closing it does nothing.
struct StdinInput;

impl InputDevice for StdinInput {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        fread(&mut std::io::stdin().lock(), buf)
    }
}

// ---- user function input ----

/// Ported from `read_input_user_func()` in gogo_io.c. Upstream restores the
/// caller's x87 control word around the call; the Rust code never changes
/// it.
struct UserFuncInput(SharedUserInput);

impl InputDevice for UserFuncInput {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        let mut func = lock(&self.0);
        let read_result = (*func)(buf);
        if read_result == ME_NOERR {
            buf.len()
        } else {
            0
        }
    }
}

// ---- stereo to mono conversion filter ----

/// Ported from `read_input_stereo_to_mono_filter()` in gogo_io.c.
struct StereoToMonoFilter {
    prev: Box<dyn InputDevice>,
}

impl InputDevice for StereoToMonoFilter {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        // short convBuf[576*2]: one pass of the loop is enough most of the
        // time. Upstream leaves it uninitialized; see below.
        let mut conv_buf = [0u8; 576 * 2 * 2];
        let mut n_length = buf.len();
        let mut result = 0;
        let mut dest = 0;
        loop {
            let length_from_prev = (n_length << 1).min(conv_buf.len());
            n_length -= length_from_prev >> 1;

            let done_length_from_prev = self
                .prev
                .read(&mut conv_buf[..length_from_prev])
                .min(length_from_prev);
            let done_sample_count_from_prev = done_length_from_prev >> 1;
            // When the input ends with the left sample of a pair, upstream
            // still averages a pair: the right sample is whatever its buffer
            // held (from an earlier pass, or what was on the stack). Here it
            // is from an earlier pass or zero.
            for pair in
                conv_buf[..done_sample_count_from_prev.next_multiple_of(2) * 2].chunks_exact(4)
            {
                let left = i32::from(i16::from_le_bytes([pair[0], pair[1]]));
                let right = i32::from(i16::from_le_bytes([pair[2], pair[3]]));
                let mono = ((left + right) / 2) as i16;
                // Upstream asserts an even length and would write past an
                // odd one.
                if let Some(out) = buf.get_mut(dest..dest + 2) {
                    out.copy_from_slice(&mono.to_le_bytes());
                }
                dest += 2;
            }
            result += done_length_from_prev >> 1;

            if n_length == 0 || done_length_from_prev < length_from_prev {
                break;
            }
        }
        result
    }
}

// ---- 8 to 16 bit conversion filter ----

/// Ported from `read_input_8to16_filter()` in gogo_io.c.
struct EightTo16Filter {
    prev: Box<dyn InputDevice>,
}

impl InputDevice for EightTo16Filter {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        // One pass of the loop is enough most of the time.
        let mut conv_buf = [0u8; 576 * 2];
        let mut n_length = buf.len();
        let mut result = 0;
        let mut dest = 0;
        loop {
            let length_from_prev = (n_length >> 1).min(conv_buf.len());
            n_length -= length_from_prev << 1;

            let done_length_from_prev = self
                .prev
                .read(&mut conv_buf[..length_from_prev])
                .min(length_from_prev);

            for (i, &sample) in conv_buf[..done_length_from_prev].iter().enumerate() {
                let wide = ((i32::from(sample) - 128) << 8) as i16;
                buf[dest + 2 * i..dest + 2 * i + 2].copy_from_slice(&wide.to_le_bytes());
            }
            result += done_length_from_prev << 1;
            dest += done_length_from_prev << 1;

            if n_length == 0 || done_length_from_prev < length_from_prev {
                break;
            }
            // Upstream asserts an even length and would loop forever on the
            // last byte of an odd one.
            if length_from_prev == 0 {
                break;
            }
        }
        result
    }
}

// ---- input sample rate conversion filter ----

/// Which of upstream's four read functions the filter uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Resampling {
    UpStereo,
    DownStereo,
    UpMono,
    DownMono,
}

/// `INPUT_RESAMPLING_FILTER_STATUS` with its read function.
///
/// Raising the rate interpolates linearly between two input samples;
/// lowering it averages the input samples that one output sample spans,
/// weighting the first and the last by the part of them inside the span.
struct ResamplingFilter {
    prev: Box<dyn InputDevice>,
    kind: Resampling,
    /// `RO.out_samplerate`.
    out_samplerate: i32,
    input_samplerate: i32,
    /// Position in `pcm_buffer`, in samples.
    pcm_position: i32,
    /// Position between two input samples, in units of
    /// 1 / `out_samplerate` of an input sample.
    pcm_position_sub: i32,
    pcm_eof: bool,
    pcm_filled_len: i32,
    pcm_buffer: [i16; 576 * 2],
    rev_output_samplerate: f32,
    ratio_outin_samplerate: f32,
}

impl ResamplingFilter {
    /// Ported from `read_input_resampling_filter_fill_pcm_buffer()` in
    /// gogo_io.c.
    fn fill_pcm_buffer(&mut self) {
        let mut move_len = 0;
        if self.pcm_position < self.pcm_filled_len {
            move_len = (self.pcm_filled_len - self.pcm_position) as usize;
            let position = self.pcm_position as usize;
            self.pcm_buffer
                .copy_within(position..position + move_len, 0);
        }
        let to_read_byte_count = 2 * (self.pcm_buffer.len() - move_len);
        // What the device does not deliver stays zero, which is upstream's
        // memset of the rest of the buffer. Of a sample cut in half the
        // first byte is kept, though the sample does not count as filled.
        let mut bytes = [0u8; 2 * 576 * 2];
        let read_byte_count = self
            .prev
            .read(&mut bytes[..to_read_byte_count])
            .min(to_read_byte_count);
        for (sample, pair) in self.pcm_buffer[move_len..]
            .iter_mut()
            .zip(bytes.chunks_exact(2))
        {
            *sample = i16::from_le_bytes([pair[0], pair[1]]);
        }
        self.pcm_filled_len = (read_byte_count / 2 + move_len) as i32;
        self.pcm_position = 0;
        self.pcm_eof = read_byte_count == 0;
    }

    /// The sample at `pcm_position + offset`.
    ///
    /// The lowering filters read one sample past the span they average when
    /// the span ends on a sample boundary, with a weight of zero. At the end
    /// of the buffer upstream reads past the array there; the value does not
    /// matter.
    fn at(&self, offset: i32) -> i32 {
        let index = (self.pcm_position + offset) as usize;
        i32::from(self.pcm_buffer.get(index).copied().unwrap_or(0))
    }

    /// Ported from `read_input_upsampling_stereo_filter()` in gogo_io.c.
    fn read_upsampling_stereo(&mut self, buf: &mut [u8]) -> usize {
        let n_length = buf.len();
        const WIDTH: i32 = 4;
        let out_samplerate = self.out_samplerate;

        let mut result = 0;
        while result < n_length && !self.pcm_eof {
            if self.pcm_filled_len < self.pcm_position + WIDTH {
                self.fill_pcm_buffer();
                if self.pcm_filled_len == 0 {
                    break;
                }
            }
            let sub = self.pcm_position_sub;
            let weight = out_samplerate - sub;
            let left = (self.at(0) * weight + self.at(2) * sub) / out_samplerate;
            let right = (self.at(1) * weight + self.at(3) * sub) / out_samplerate;
            put_sample(buf, result, left as i16);
            put_sample(buf, result + 2, right as i16);
            result += 4;
            self.pcm_position_sub += self.input_samplerate;
            if out_samplerate <= self.pcm_position_sub {
                self.pcm_position_sub -= out_samplerate;
                self.pcm_position += 2;
            }
        }
        result
    }

    /// Ported from `read_input_downsampling_stereo_filter()` in gogo_io.c.
    fn read_downsampling_stereo(&mut self, buf: &mut [u8]) -> usize {
        let n_length = buf.len();
        let out_samplerate = self.out_samplerate;
        let rev = f64::from(self.rev_output_samplerate);

        let mut result = 0;
        while result < n_length && !self.pcm_eof {
            let span = self.pcm_position_sub + self.input_samplerate;
            let width = (span / out_samplerate) * 2;
            let width_sub = span % out_samplerate;
            let need = width + if width_sub != 0 { 2 } else { 0 };
            if self.pcm_filled_len < self.pcm_position + need {
                self.fill_pcm_buffer();
                if self.pcm_filled_len == 0 {
                    break;
                }
            }
            // The weights are computed in double and kept in float, the sums
            // of whole samples in double, and the rest in float, as the C
            // types make it.
            let weight = (f64::from(out_samplerate - self.pcm_position_sub) * rev) as f32;
            let mut l_value = self.at(0) as f32 * weight;
            let mut r_value = self.at(1) as f32 * weight;
            let mut i = 1;
            while i < width / 2 {
                l_value = (f64::from(l_value) + f64::from(self.at(i * 2))) as f32;
                r_value = (f64::from(r_value) + f64::from(self.at(i * 2 + 1))) as f32;
                i += 1;
            }
            let weight = (f64::from(width_sub) * rev) as f32;
            l_value += self.at(i * 2) as f32 * weight;
            r_value += self.at(i * 2 + 1) as f32 * weight;
            put_sample(
                buf,
                result,
                float_to_short(l_value * self.ratio_outin_samplerate),
            );
            put_sample(
                buf,
                result + 2,
                float_to_short(r_value * self.ratio_outin_samplerate),
            );
            result += 4;
            self.pcm_position += width;
            self.pcm_position_sub = width_sub;
        }
        result
    }

    /// Ported from `read_input_upsampling_mono_filter()` in gogo_io.c.
    fn read_upsampling_mono(&mut self, buf: &mut [u8]) -> usize {
        let n_length = buf.len();
        const WIDTH: i32 = 2;
        let out_samplerate = self.out_samplerate;

        let mut result = 0;
        while result < n_length && !self.pcm_eof {
            if self.pcm_filled_len < self.pcm_position + WIDTH {
                self.fill_pcm_buffer();
                if self.pcm_filled_len == 0 {
                    break;
                }
            }
            let sub = self.pcm_position_sub;
            let weight = out_samplerate - sub;
            let value = (self.at(0) * weight + self.at(1) * sub) / out_samplerate;
            put_sample(buf, result, value as i16);
            result += 2;
            self.pcm_position_sub += self.input_samplerate;
            if out_samplerate <= self.pcm_position_sub {
                self.pcm_position_sub -= out_samplerate;
                self.pcm_position += 1;
            }
        }
        result
    }

    /// Ported from `read_input_downsampling_mono_filter()` in gogo_io.c.
    fn read_downsampling_mono(&mut self, buf: &mut [u8]) -> usize {
        let n_length = buf.len();
        let out_samplerate = self.out_samplerate;
        let rev = f64::from(self.rev_output_samplerate);

        let mut result = 0;
        while result < n_length && !self.pcm_eof {
            let span = self.pcm_position_sub + self.input_samplerate;
            let width = span / out_samplerate;
            let width_sub = span % out_samplerate;
            let need = width + if width_sub != 0 { 1 } else { 0 };
            if self.pcm_filled_len < self.pcm_position + need {
                self.fill_pcm_buffer();
                if self.pcm_filled_len == 0 {
                    break;
                }
            }
            let weight = (f64::from(out_samplerate - self.pcm_position_sub) * rev) as f32;
            let mut l_value = self.at(0) as f32 * weight;
            let mut i = 1;
            while i < width {
                l_value = (f64::from(l_value) + f64::from(self.at(i))) as f32;
                i += 1;
            }
            let weight = (f64::from(width_sub) * rev) as f32;
            // Upstream weights the first sample of the span here, where the
            // stereo filter takes the last one. Kept: the samples the
            // encoder gets are defined by it.
            l_value += self.at(0) as f32 * weight;
            put_sample(
                buf,
                result,
                float_to_short(l_value * self.ratio_outin_samplerate),
            );
            result += 2;
            self.pcm_position += width;
            self.pcm_position_sub = width_sub;
        }
        result
    }
}

/// Stores a sample at a byte offset of the caller's buffer. Upstream asserts
/// that the length is a whole number of sample frames and would write past
/// one that is not.
fn put_sample(buf: &mut [u8], at: usize, sample: i16) {
    if let Some(out) = buf.get_mut(at..at + 2) {
        out.copy_from_slice(&sample.to_le_bytes());
    }
}

/// A `float` stored to a `short` the way x86 code does it: converted to a
/// 32-bit integer, of which the low half is kept.
fn float_to_short(x: f32) -> i16 {
    (x as i32) as i16
}

impl InputDevice for ResamplingFilter {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        let result = match self.kind {
            Resampling::UpStereo => self.read_upsampling_stereo(buf),
            Resampling::DownStereo => self.read_downsampling_stereo(buf),
            Resampling::UpMono => self.read_upsampling_mono(buf),
            Resampling::DownMono => self.read_downsampling_mono(buf),
        };
        result.min(buf.len())
    }
}

// ---- output devices ----

/// An opened output device: `RO.output_device_handle` with the write, seek
/// and close functions of its kind.
pub(crate) enum OutDevice {
    /// `open_output_file()`.
    File(BufWriter<File>),
    /// `open_output_stdout()`.
    Stdout,
    /// `open_output_user_func()` and `open_output_user_func_withvbrtag()`.
    UserFunc(SharedUserOutput),
    /// After the close function has run.
    Closed,
}

impl OutDevice {
    /// `RO.write_output_device`: returns the number of bytes written.
    ///
    /// Ported from `write_output_file()` and `write_output_user_func()` in
    /// gogo_io.c. A failed write counts as nothing written, where `fwrite()`
    /// may report a part; upstream only compares the count with the length.
    fn write(&mut self, buf: &[u8]) -> usize {
        match self {
            OutDevice::File(file) => match file.write_all(buf) {
                Ok(()) => buf.len(),
                Err(_) => 0,
            },
            OutDevice::Stdout => match std::io::stdout().lock().write_all(buf) {
                Ok(()) => buf.len(),
                Err(_) => 0,
            },
            OutDevice::UserFunc(func) => {
                let mut func = lock(func);
                let write_result = (*func)(Some(buf));
                if write_result == ME_NOERR {
                    buf.len()
                } else {
                    0
                }
            }
            OutDevice::Closed => 0,
        }
    }

    /// `BE.seek_top_output_device`, for the devices that have it.
    ///
    /// Ported from `seek_top_output_file()` and
    /// `seek_top_output_user_func_withvbrtag()` in gogo_io.c.
    fn seek_top(&mut self) -> Meret {
        match self {
            OutDevice::File(file) => match file.seek(SeekFrom::Start(0)) {
                Ok(_) => ME_NOERR,
                Err(_) => ME_CANNOT_SEEK,
            },
            OutDevice::UserFunc(func) => {
                // The function seeks to the top of its output and returns
                // the size of the file.
                let mut func = lock(func);
                let user_func_result = (*func)(None);
                if user_func_result <= 0 {
                    ME_CANNOT_SEEK
                } else {
                    ME_NOERR
                }
            }
            OutDevice::Stdout | OutDevice::Closed => ME_CANNOT_SEEK,
        }
    }

    /// The device's own close function.
    ///
    /// Ported from `close_output_file()`, `close_no_device()` and
    /// `close_output_user_func()` in gogo_io.c.
    fn close(&mut self) {
        match std::mem::replace(self, OutDevice::Closed) {
            // fclose(), whose result upstream ignores.
            OutDevice::File(mut file) => {
                let _ = file.flush();
            }
            // Upstream leaves the flushing to exit(). A DLL's host does not
            // flush Rust's buffer, so it is done here.
            OutDevice::Stdout => {
                let _ = std::io::stdout().lock().flush();
            }
            // The function is told that the output ends; what it returns
            // does not matter.
            OutDevice::UserFunc(func) => {
                let mut func = lock(&func);
                (*func)(None);
            }
            OutDevice::Closed => {}
        }
    }
}

/// The encoder's reference to the output device.
struct SharedOutput(Arc<Mutex<OutDevice>>);

impl OutputDevice for SharedOutput {
    fn write(&mut self, buf: &[u8]) -> usize {
        lock(&self.0).write(buf)
    }
}

impl Io {
    pub(crate) fn new() -> Self {
        Self {
            in_file_name: Vec::new(),
            out_file_name: Vec::new(),
            in_path: None,
            out_path: None,
            riff_infos: Vec::new(),
            addtag: Vec::new(),
            open_input_device: None,
            open_input_format: None,
            open_output_device: None,
            open_output_format: None,
            input: None,
            raw_format_open: false,
            output: None,
            seek_top_output_device: false,
            close_output_format: None,
            input_raw_format: RawFormat::DEFAULT,
            input_user_func: InputUserFunc::default(),
            output_user_func: None,
        }
    }

    /// The file to open for `BE.inFileName`.
    pub(crate) fn input_path(&self) -> PathBuf {
        match &self.in_path {
            Some(path) => path.clone(),
            None => bytes_to_path(&self.in_file_name),
        }
    }

    /// Installs a device as the start of a new input chain.
    pub(crate) fn set_input_handle(&mut self, device: Box<dyn InputDevice>) {
        // Upstream asserts that no device is open and otherwise overwrites
        // the handle, leaving the old device open for good; here the old
        // one is closed.
        self.input = Some(device);
        self.raw_format_open = false;
    }

    /// Opens `BE.open_input_device` and then `BE.open_input_format`, if
    /// there is one.
    fn open_input_device_and_format(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        let open_result = match self.open_input_device {
            Some(InputDeviceKind::File) | None => self.open_input_file(pcm_format),
            Some(InputDeviceKind::Stdin) => self.open_input_stdin(),
            Some(InputDeviceKind::UserFunc) => self.open_input_user_func(pcm_format),
            Some(InputDeviceKind::LibSnd) => self.open_input_libsnd(pcm_format),
        };
        if open_result != ME_NOERR {
            return open_result;
        }

        match self.open_input_format {
            Some(InputFormat::Wav) => self.open_input_wav_format(pcm_format),
            Some(InputFormat::Raw) => self.open_input_raw_format(pcm_format),
            None => ME_NOERR,
        }
    }

    /// Opens the input device and reads the wave header: sets the number of
    /// channels, the input frequency and the number of samples, and the
    /// output frequency when the caller has not set one.
    ///
    /// When a file is not a WAV file this reader takes (PCM with the format
    /// chunk first), it is opened again through libsnd. That switch is for
    /// good: `BE.open_input_device` stays libsnd for the session.
    ///
    /// `BE.open_input_filters`, the caller's own filters, are left out: no
    /// code of upstream installs any.
    ///
    /// Ported from `initRead()` in gogo_io.c.
    pub(crate) fn init_read(&mut self, ro: &mut Ro, be: &mut Be) -> Meret {
        let mut pcm_format = PcmFormat {
            n_size: MC_INPDEV_MEMORY_NOSIZE,
            n_bit: 0,
            n_freq: 0,
            n_chn: 0,
        };

        if self.open_input_device.is_none() {
            self.open_input_device = Some(InputDeviceKind::File);
        }

        let mut open_result = self.open_input_device_and_format(&mut pcm_format);
        if open_result != ME_NOERR {
            if open_result == ME_WAVETYPE_ERR
                && self.open_input_device == Some(InputDeviceKind::File)
            {
                // switch to libsnd
                self.finalize_read();
                self.open_input_device = Some(InputDeviceKind::LibSnd);
                open_result = self.open_input_device_and_format(&mut pcm_format);
            }
            if open_result != ME_NOERR {
                return open_result;
            }
        }

        if pcm_format.n_bit == 8 {
            let open_result = self.open_input_8to16_filter(&mut pcm_format);
            if open_result != ME_NOERR {
                return open_result;
            }
        }

        if ro.mode == MONO && pcm_format.n_chn == 2 {
            let open_result = self.open_input_stereo_to_mono_filter(&mut pcm_format);
            if open_result != ME_NOERR {
                return open_result;
            }
        }

        // An input frequency that was set explicitly takes precedence.
        if be.inp_freq_hz != 0 {
            pcm_format.n_freq = be.inp_freq_hz;
        }

        if ro.out_samplerate != 0 {
            ro.out_samplerate = map2_mp3_frequency(ro.out_samplerate);
        } else {
            ro.out_samplerate = map2_mp3_frequency(pcm_format.n_freq);
        }
        if ro.out_samplerate != pcm_format.n_freq {
            let open_result = self.open_input_resampling_filter(ro, &mut pcm_format);
            if open_result != ME_NOERR {
                return open_result;
            }
        }

        if pcm_format.n_chn != 1 && pcm_format.n_chn != 2 {
            return ME_WAVETYPE_ERR;
        }

        if pcm_format.n_bit != 16 {
            return ME_WAVETYPE_ERR;
        }

        ro.n_channel = pcm_format.n_chn;
        be.inp_freq_hz = pcm_format.n_freq;
        if pcm_format.n_size == MC_INPDEV_MEMORY_NOSIZE {
            ro.n_sample = -1;
        } else {
            ro.n_sample =
                (pcm_format.n_size / (pcm_format.n_chn * pcm_format.n_bit / 8) as u32) as i32;
        }

        ME_NOERR
    }

    /// Closes the input chain held here.
    ///
    /// Ported from `finalizeRead()` in gogo_io.c.
    pub(crate) fn finalize_read(&mut self) {
        if let Some(device) = self.input.take() {
            if self.raw_format_open {
                // close_input_raw_format()
                self.input_raw_format = RawFormat::DEFAULT;
                self.raw_format_open = false;
            }
            drop(device);
        }
    }

    /// Opens the input file and measures it.
    ///
    /// Ported from `open_input_file()` in gogo_io.c.
    fn open_input_file(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        let Ok(mut file) = File::open(self.input_path()) else {
            return ME_INFILE_NOFOUND;
        };

        // fseek(SEEK_END), ftell(), fseek(SEEK_SET): where ftell() fails,
        // for what cannot seek and for sizes a 32-bit long cannot hold, the
        // -1 it returns is MC_INPDEV_MEMORY_NOSIZE.
        pcm_format.n_size = match file.seek(SeekFrom::End(0)) {
            Ok(size) => i32::try_from(size).map_or(MC_INPDEV_MEMORY_NOSIZE, |size| size as u32),
            Err(_) => MC_INPDEV_MEMORY_NOSIZE,
        };
        let _ = file.seek(SeekFrom::Start(0));

        self.set_input_handle(Box::new(FileInput(BufReader::new(file))));

        // Nothing can be done without BE.open_input_format, so choose one
        // by the file name.
        if self.open_input_format.is_none() {
            self.open_input_format = Some(InputFormat::Wav); // default
            if let Some(ext) = suffix(&self.in_file_name) {
                if ext.eq_ignore_ascii_case(b".wav") || ext.eq_ignore_ascii_case(b".wave") {
                    self.open_input_format = Some(InputFormat::Wav);
                } else if ext.eq_ignore_ascii_case(b".raw") {
                    self.open_input_format = Some(InputFormat::Raw);
                }
            }
        }

        ME_NOERR
    }

    /// Ported from `open_input_stdin()` in gogo_io.c.
    fn open_input_stdin(&mut self) -> Meret {
        self.set_input_handle(Box::new(StdinInput));

        // Nothing can be done without BE.open_input_format, so it is
        // always the wav format.
        if self.open_input_format.is_none() {
            self.open_input_format = Some(InputFormat::Wav); // default
        }

        ME_NOERR
    }

    /// Input in the wav format.
    ///
    /// Ported from `open_input_wav_format()` in gogo_io.c.
    fn open_input_wav_format(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        let Some(device) = self.input.as_deref_mut() else {
            return ME_INTERNALERROR;
        };

        // getWaveInfo() clears the format before it reads.
        pcm_format.n_size = 0;
        pcm_format.n_bit = 0;
        pcm_format.n_freq = 0;
        pcm_format.n_chn = 0;
        let Some(info) = get_wave_info(device) else {
            return ME_WAVETYPE_ERR;
        };
        pcm_format.n_size = info.size;
        pcm_format.n_bit = info.bit;
        pcm_format.n_freq = info.freq;
        pcm_format.n_chn = info.channel;

        ME_NOERR
    }

    /// Input of raw PCM: the format is what `init_input_raw_format()` set,
    /// or 16 bits, stereo, 44100 Hz. Closing the input puts these defaults
    /// back.
    ///
    /// Ported from `open_input_raw_format()` in gogo_io.c.
    fn open_input_raw_format(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        pcm_format.n_bit = self.input_raw_format.n_bit;
        pcm_format.n_chn = self.input_raw_format.n_chn;
        pcm_format.n_freq = self.input_raw_format.n_freq;

        self.raw_format_open = true;

        ME_NOERR
    }

    /// Ported from `open_input_stereo_to_mono_filter()` in gogo_io.c.
    fn open_input_stereo_to_mono_filter(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        if pcm_format.n_chn != 2 || pcm_format.n_bit != 16 {
            return ME_INTERNALERROR;
        }
        let Some(prev) = self.input.take() else {
            return ME_INTERNALERROR;
        };

        pcm_format.n_chn = 1;
        if pcm_format.n_size != MC_INPDEV_MEMORY_NOSIZE {
            pcm_format.n_size /= 2;
        }

        self.input = Some(Box::new(StereoToMonoFilter { prev }));

        ME_NOERR
    }

    /// Ported from `open_input_8to16_filter()` in gogo_io.c.
    fn open_input_8to16_filter(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        if pcm_format.n_bit != 8 {
            return ME_INTERNALERROR;
        }
        let Some(prev) = self.input.take() else {
            return ME_INTERNALERROR;
        };

        pcm_format.n_bit = 16;
        if pcm_format.n_size != MC_INPDEV_MEMORY_NOSIZE {
            pcm_format.n_size = pcm_format.n_size.wrapping_mul(2);
        }

        self.input = Some(Box::new(EightTo16Filter { prev }));

        ME_NOERR
    }

    /// Ported from `open_input_resampling_filter()` in gogo_io.c.
    fn open_input_resampling_filter(&mut self, ro: &Ro, pcm_format: &mut PcmFormat) -> Meret {
        let out_samplerate = ro.out_samplerate;
        let n_freq = pcm_format.n_freq;

        if pcm_format.n_bit != 16 {
            return ME_INTERNALERROR;
        }

        if out_samplerate.wrapping_mul(255) < n_freq {
            return ME_FREQERROR;
        }

        if n_freq.wrapping_mul(255) < out_samplerate {
            return ME_FREQERROR;
        }

        if 32767 * 255 < n_freq {
            return ME_FREQERROR;
        }

        let Some(prev) = self.input.take() else {
            return ME_INTERNALERROR;
        };

        if pcm_format.n_size != MC_INPDEV_MEMORY_NOSIZE {
            // Computed in float up to the rounding, as in C. A result that
            // does not fit in 32 bits keeps its low 32 bits, which is what
            // upstream's code for x86-64 does.
            let frames = pcm_format.n_size as f32 * out_samplerate as f32
                / n_freq as f32
                / 2.0
                / pcm_format.n_chn as f32;
            let size = f64::from(frames).ceil() * 2.0 * f64::from(pcm_format.n_chn);
            pcm_format.n_size = if size.abs() < 9.0e18 {
                (size as i64) as u32
            } else {
                0
            };
        }
        let kind = match (pcm_format.n_chn == 1, out_samplerate > n_freq) {
            (true, true) => Resampling::UpMono,
            (true, false) => Resampling::DownMono,
            (false, true) => Resampling::UpStereo,
            (false, false) => Resampling::DownStereo,
        };
        self.input = Some(Box::new(ResamplingFilter {
            prev,
            kind,
            out_samplerate,
            input_samplerate: n_freq,
            pcm_position: 0,
            pcm_position_sub: 0,
            pcm_eof: false,
            pcm_filled_len: 0,
            pcm_buffer: [0; 576 * 2],
            rev_output_samplerate: (1.0 / f64::from(out_samplerate)) as f32,
            ratio_outin_samplerate: (f64::from(out_samplerate) / f64::from(n_freq)) as f32,
        }));

        ME_NOERR
    }

    /// Ported from `open_input_user_func()` in gogo_io.c.
    fn open_input_user_func(&mut self, pcm_format: &mut PcmFormat) -> Meret {
        let Some(func) = self.input_user_func.func.clone() else {
            return ME_INTERNALERROR;
        };

        self.set_input_handle(Box::new(UserFuncInput(func)));

        pcm_format.n_bit = self.input_user_func.n_bit;
        pcm_format.n_chn = self.input_user_func.n_chn;
        pcm_format.n_freq = self.input_user_func.n_freq;
        pcm_format.n_size = self.input_user_func.n_size;

        // The PCM format is set right here, so BE.open_input_format has
        // nothing to do.
        self.open_input_format = None;

        ME_NOERR
    }

    /// Opens `BE.open_output_device`.
    fn open_output_device(&mut self) -> Result<Arc<Mutex<OutDevice>>, Meret> {
        let device = match self.open_output_device {
            Some(OutputDeviceKind::File) | None => self.open_output_file()?,
            Some(OutputDeviceKind::Stdout) => {
                self.seek_top_output_device = false;
                OutDevice::Stdout
            }
            Some(OutputDeviceKind::UserFunc) => self.open_output_user_func()?,
            Some(OutputDeviceKind::UserFuncWithVbrTag) => {
                let device = self.open_output_user_func()?;
                self.seek_top_output_device = true;
                device
            }
        };
        self.close_output_format = None;
        let device = Arc::new(Mutex::new(device));
        self.output = Some(Arc::clone(&device));
        Ok(device)
    }

    /// Ported from `open_output_file()` in gogo_io.c.
    fn open_output_file(&mut self) -> Result<OutDevice, Meret> {
        let path = match &self.out_path {
            Some(path) => path.clone(),
            None => bytes_to_path(&self.out_file_name),
        };
        // fopen(file_name, "wb+")
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|_| ME_OUTFILE_NOFOUND)?;

        self.seek_top_output_device = true;
        Ok(OutDevice::File(BufWriter::new(file)))
    }

    /// Ported from `open_output_user_func()` in gogo_io.c.
    fn open_output_user_func(&mut self) -> Result<OutDevice, Meret> {
        let Some(func) = self.output_user_func.clone() else {
            return Err(ME_INTERNALERROR);
        };

        self.seek_top_output_device = false;
        Ok(OutDevice::UserFunc(func))
    }

    /// `RO.write_output_device(RO.output_device_handle, ...)`.
    fn write_output_device(&self, data: &[u8]) -> usize {
        match &self.output {
            Some(device) => lock(device).write(data),
            None => 0,
        }
    }

    /// `BE.seek_top_output_device(RO.output_device_handle)`.
    fn seek_top(&self) -> Meret {
        match &self.output {
            Some(device) => lock(device).seek_top(),
            None => ME_CANNOT_SEEK,
        }
    }
}

impl Mpge {
    /// Opens the input device and reads the wave header.
    ///
    /// Ported from `initRead()` in gogo_io.c; see [`Io::init_read`].
    pub(crate) fn init_read(&mut self) -> Meret {
        // RO cannot change while encoding threads exist; upstream has no
        // such check and would open the input over the running encoder's.
        let Some((ro, be)) = self.enc.ro_be_mut() else {
            return ME_INTERNALERROR;
        };
        let open_result = self.io.init_read(ro, be);
        if open_result == ME_NOERR {
            let device = self.io.input.take();
            self.enc.set_input_device(device);
        }
        open_result
    }

    /// Closes the input device.
    ///
    /// Ported from `finalizeRead()` in gogo_io.c.
    pub(crate) fn finalize_read(&mut self) {
        if let Some(device) = self.enc.take_input_device() {
            self.io.input = Some(device);
        }
        self.io.finalize_read();
    }

    /// Opens the output device. Without an output file name, one is made
    /// from the input file name and the output format; without an output
    /// format, the suffix of the output file name chooses it when the
    /// device can seek.
    ///
    /// Ported from `initWrite()` in gogo_io.c.
    pub(crate) fn init_write(&mut self) -> Meret {
        let io = &mut self.io;

        if io.open_output_device.is_none() {
            if io.open_input_device == Some(InputDeviceKind::Stdin) {
                io.open_output_device = Some(OutputDeviceKind::Stdout);
            } else {
                io.open_output_device = Some(OutputDeviceKind::File);
            }
        }

        if io.out_file_name.is_empty() {
            let ext = match io.open_output_format {
                Some(OutputFormat::Mp3) => ".mp3",
                Some(OutputFormat::Wav) => ".wav",
                Some(OutputFormat::Rmp) => ".rmp",
                None => {
                    io.open_output_format = Some(OutputFormat::Mp3);
                    ".mp3"
                }
            };
            let Some((name, cut)) = change_suffix(&io.in_file_name, ext.as_bytes(), MAX_FILE_LEN)
            else {
                return ME_INTERNALERROR;
            };
            io.out_path = Some(match &io.in_path {
                Some(path) => path_with_suffix(path, cut, ext),
                None => bytes_to_path(&name),
            });
            io.out_file_name = name;
        }

        // initialize the bitstream
        init_bit_stream_w(&mut lock(&self.enc.shared().stream));

        let device = match io.open_output_device() {
            Ok(device) => device,
            Err(open_result) => return open_result,
        };
        self.enc
            .set_output_device(Some(Box::new(SharedOutput(device))));

        let io = &mut self.io;
        if io.open_output_format.is_none() {
            io.open_output_format = Some(OutputFormat::Mp3);
            if io.seek_top_output_device {
                // The suffix decides only where the header can be written
                // afterwards; `.raw` and any other suffix is MP3. (Upstream
                // notes that its console encoder has no option to ask for
                // MP3 in a file named `.wav`; `MC_OUTPUT_FORMAT` does it.)
                if let Some(ext) = suffix(&io.out_file_name) {
                    if ext.eq_ignore_ascii_case(b".wav") || ext.eq_ignore_ascii_case(b".wave") {
                        io.open_output_format = Some(OutputFormat::Wav);
                    } else if ext.eq_ignore_ascii_case(b".rmp") {
                        io.open_output_format = Some(OutputFormat::Rmp);
                    } else if ext.eq_ignore_ascii_case(b".raw") {
                        io.open_output_format = Some(OutputFormat::Mp3);
                    }
                }
            }
        }

        let open_output_format = io.open_output_format;
        match open_output_format {
            Some(OutputFormat::Mp3) => self.open_output_mp3_format(),
            Some(OutputFormat::Wav) => self.open_output_wav_format(),
            Some(OutputFormat::Rmp) => self.open_output_rmp_format(),
            None => ME_NOERR,
        }
    }

    /// Closes the output device: first what the output format has to write
    /// at the end and over the start, then the device itself.
    ///
    /// Ported from `finalizeWrite()` in gogo_io.c.
    pub(crate) fn finalize_write(&mut self) {
        if self.io.output.is_some() {
            // BE.close_output_device(RO.output_device_handle)
            match self.io.close_output_format.take() {
                Some(OutputFormat::Mp3) => self.close_output_mp3_format(),
                Some(OutputFormat::Wav) => self.close_output_wav_format(),
                Some(OutputFormat::Rmp) => self.close_output_rmp_format(),
                None => {}
            }
            if let Some(device) = self.io.output.take() {
                lock(&device).close();
            }
            self.enc.set_output_device(None);
        }
    }

    /// Writes to the output device, counting the bytes in
    /// `RW.OutputDoneSize` whether or not the device takes them.
    ///
    /// Ported from `writeData()` in gogo_io.c. The encoder's own writes go
    /// through `put_mp3()` of the core, which counts likewise.
    fn write_data(&self, data: &[u8]) -> usize {
        {
            let mut stream = lock(&self.enc.shared().stream);
            stream.output_done_size = stream.output_done_size.wrapping_add(data.len());
        }
        self.io.write_output_device(data)
    }

    /// Writes `size` zero bytes, one at a time as upstream does (a user
    /// function sees each byte as a call).
    ///
    /// Ported from `writeZeroData()` in gogo_io.c.
    fn write_zero_data(&self, size: usize) -> usize {
        let mut result = 0;
        for _ in 0..size {
            result += self.write_data(&[0]);
        }
        result
    }

    /// `RW.OutputDoneSize`.
    fn output_done_size(&self) -> usize {
        lock(&self.enc.shared().stream).output_done_size
    }

    /// `CreateVbrTag()` of vbrtag.c on the state of the finished encoder;
    /// `None` where it returns non-zero.
    fn create_vbr_tag(&self, size_write: usize) -> Option<Vec<u8>> {
        let shared = self.enc.shared();
        let (frame_num, num_samples_padding) = {
            let input = lock(&shared.input);
            (input.frame_num, input.num_samples_padding)
        };
        let quant = lock(&shared.quant);
        self.enc
            .with_first_thread(|tl| {
                create_vbr_tag(
                    self.enc.ro(),
                    self.enc.be(),
                    tl,
                    &quant,
                    frame_num,
                    num_samples_padding,
                    self.io.addtag.len() as i32,
                    size_write,
                )
            })
            .flatten()
    }

    // ---- output in the mp3 format ----

    /// Appends the data of `MC_ADDTAG`, and writes the VBR tag over the
    /// frame reserved for it at the start when the device can seek.
    ///
    /// Ported from `close_output_mp3_format()` in gogo_io.c.
    fn close_output_mp3_format(&mut self) {
        if !self.io.addtag.is_empty() {
            self.io.write_output_device(&self.io.addtag);
        }

        if self.io.seek_top_output_device && self.enc.ro().b_write_vbr_tag != 0 {
            let output_done_size = self.output_done_size();
            if let Some(vbr_tag) = self.create_vbr_tag(output_done_size)
                && self.io.seek_top() == ME_NOERR
            {
                self.io.write_output_device(&vbr_tag);
            }
        }
    }

    /// Ported from `open_output_mp3_format()` in gogo_io.c.
    fn open_output_mp3_format(&mut self) -> Meret {
        self.io.close_output_format = Some(OutputFormat::Mp3);

        ME_NOERR
    }

    /// Pads the data chunk to an even size and writes the LIST/INFO chunk
    /// after it; what the wav and rmp formats share at the end of the file.
    /// Returns `(fileSize, dataSize)`: the size of the file up to the end of
    /// the padded data chunk, and the size of the MP3 data.
    fn close_riff_data(&mut self, header_size: usize) -> (i32, i32) {
        let mut file_size = self.output_done_size() as i32;
        let data_size = file_size.wrapping_sub(header_size as i32);
        if file_size % 2 != 0 {
            self.write_zero_data(1);
            file_size = file_size.wrapping_add(1);
        }

        if !self.io.riff_infos.is_empty() {
            self.write_data(b"LIST");
            self.write_data(&(self.io.riff_infos.len() as i32 + 4).to_le_bytes());
            self.write_data(b"INFO");

            self.io.write_output_device(&self.io.riff_infos);
        }
        (file_size, data_size)
    }

    /// `header.riff.size`.
    fn riff_size(&self, file_size: i32) -> i32 {
        let mut size = file_size.wrapping_sub(8);
        if !self.io.riff_infos.is_empty() {
            size = size.wrapping_add(self.io.riff_infos.len() as i32 + 12);
        }
        size
    }

    // ---- output in the rmp format ----

    /// Writes the end of the RIFF file, then its header and the VBR tag over
    /// the start. A device that cannot seek keeps the zeros written in place
    /// of the header.
    ///
    /// Ported from `close_output_rmp_format()` in gogo_io.c.
    fn close_output_rmp_format(&mut self) {
        if self.io.seek_top_output_device {
            let (file_size, data_size) = self.close_riff_data(SIZE_OF_CK_RMP);

            if self.io.seek_top() == ME_NOERR {
                self.write_data(b"RIFF");
                self.write_data(&self.riff_size(file_size).to_le_bytes());
                self.write_data(b"RMP3");

                self.write_data(b"data");
                self.write_data(&data_size.to_le_bytes());

                if self.enc.ro().b_write_vbr_tag != 0
                    && let Some(vbr_tag) = self.create_vbr_tag(data_size as u32 as usize)
                {
                    self.io.write_output_device(&vbr_tag);
                }
            }
        }
    }

    /// Ported from `open_output_rmp_format()` in gogo_io.c.
    fn open_output_rmp_format(&mut self) -> Meret {
        if self.write_zero_data(SIZE_OF_CK_RMP) != SIZE_OF_CK_RMP {
            return ME_WRITEERROR;
        }

        self.io.close_output_format = Some(OutputFormat::Rmp);

        ME_NOERR
    }

    // ---- output in the wav format ----

    /// Writes the end of the RIFF file, then its header (the format chunk
    /// of MPEG layer 3 in a WAV file, and the fact chunk) and the VBR tag
    /// over the start. A device that cannot seek keeps the zeros written in
    /// place of the header.
    ///
    /// Ported from `close_output_wav_format()` in gogo_io.c.
    fn close_output_wav_format(&mut self) {
        if self.io.seek_top_output_device {
            let (file_size, data_size) = self.close_riff_data(SIZE_OF_CK_WAVE);

            if self.io.seek_top() == ME_NOERR {
                let ro = self.enc.ro();
                let rate_kbps = self.enc.be().rate_kbps;
                let frame_num = lock(&self.enc.shared().input).frame_num;
                let vbr = ro.vbr != 0;

                let srate = ro.out_samplerate;
                let coded_bytes = file_size.wrapping_sub(SIZE_OF_CK_WAVE as i32);
                // Both are computed in double and truncated. Without a
                // frame the VBR average is a division by zero, which x86
                // converts to 0x80000000.
                let avg_bytes_per_sec = double_to_long(if vbr {
                    f64::from(coded_bytes) * f64::from(srate)
                        / (f64::from(frame_num) * f64::from(ro.framesize))
                } else {
                    f64::from(rate_kbps.wrapping_mul(1000) / 8)
                });
                // Stored in a short: the low half of the truncated value.
                let n_block_size = double_to_long(if vbr {
                    144.0 * 320000.0 / f64::from(srate)
                } else {
                    144.0 * f64::from(rate_kbps) * 1000.0 / f64::from(srate)
                }) as i16;

                self.write_data(b"RIFF");
                self.write_data(&self.riff_size(file_size).to_le_bytes());
                self.write_data(b"WAVE");

                self.write_data(b"fmt ");
                self.write_data(&(SIZE_OF_CK_FMT as i32 - 8).to_le_bytes());
                // formatID: WAVE_FORMAT_MPEGLAYER3
                self.write_data(&0x55i16.to_le_bytes());
                // num_of_channel
                self.write_data(&(ro.n_channel as i16).to_le_bytes());
                self.write_data(&srate.to_le_bytes());
                self.write_data(&avg_bytes_per_sec.to_le_bytes());
                // block_size
                self.write_data(&1i16.to_le_bytes());
                // bits_per_sample
                self.write_data(&0i16.to_le_bytes());
                // cbSize
                self.write_data(&12i16.to_le_bytes());
                // wID: MPEGLAYER3_ID_MPEG
                self.write_data(&1i16.to_le_bytes());
                // fdwFlags
                self.write_data(&2i32.to_le_bytes());
                self.write_data(&n_block_size.to_le_bytes());
                // nFramesPerBlock
                self.write_data(&1i16.to_le_bytes());
                // nCodecDelay
                self.write_data(&0x0571i16.to_le_bytes());

                self.write_data(b"fact");
                self.write_data(&(SIZE_OF_CK_FACT as i32 - 8).to_le_bytes());
                // num_of_sample
                self.write_data(&frame_num.wrapping_mul(ro.framesize).to_le_bytes());

                self.write_data(b"data");
                self.write_data(&data_size.to_le_bytes());

                if self.enc.ro().b_write_vbr_tag != 0
                    && let Some(vbr_tag) = self.create_vbr_tag(data_size as u32 as usize)
                {
                    self.io.write_output_device(&vbr_tag);
                }
            }
        }
    }

    /// Ported from `open_output_wav_format()` in gogo_io.c.
    fn open_output_wav_format(&mut self) -> Meret {
        if self.write_zero_data(SIZE_OF_CK_WAVE) != SIZE_OF_CK_WAVE {
            return ME_WRITEERROR;
        }

        self.io.close_output_format = Some(OutputFormat::Wav);

        ME_NOERR
    }
}

// ---- input and output of the benchmark mode ----

const BENCH_SAMPLE_MAX_CHANNEL: usize = 16;

/// The statics of the benchmark input.
struct BenchInput {
    rest_length: i32,
    seed: u32,
    /// `short [BENCH_SAMPLE_MAX_CHANNEL][2304]` as the bytes in memory;
    /// freed when the input ends.
    samples: Option<Vec<u8>>,
}

impl BenchInput {
    /// Ported from `bench_input_genrand()` in gogo_io.c.
    fn genrand(&mut self) -> i32 {
        self.seed = self.seed.wrapping_mul(0x32842851).wrapping_add(12398321);
        (self.seed & i32::MAX as u32) as i32
    }

    /// Ported from `bench_input_func()` in gogo_io.c.
    fn read(&mut self, buf: &mut [u8]) -> Meret {
        if self.rest_length <= 0 {
            self.samples = None;
            return ME_EMPTYSTREAM;
        }
        self.rest_length = (self.rest_length as u32).wrapping_sub(buf.len() as u32) as i32;

        let mut n_length = buf.len();
        while 0 < n_length {
            let copy_length = n_length.min(4608);
            let block = self.genrand() as usize % BENCH_SAMPLE_MAX_CHANNEL;
            // Every block goes to the start of the buffer, as in upstream:
            // of a request for more than 4608 bytes only the first 4608 are
            // ever filled. The encoder asks for no more than that.
            if let Some(samples) = &self.samples {
                buf[..copy_length]
                    .copy_from_slice(&samples[block * 4608..block * 4608 + copy_length]);
            }
            n_length -= copy_length;
        }
        ME_NOERR
    }
}

/// Makes `user_in` the input of the benchmark (`-test`): pseudo-random
/// noise at 16 loudness levels, generated once and handed out in randomly
/// chosen blocks. A size of `MC_INPDEV_MEMORY_NOSIZE` becomes 600 seconds.
///
/// Ported from `init_bench_input()` in gogo_io.c.
pub fn init_bench_input(user_in: &mut UserInput) -> Meret {
    let mut bench = BenchInput {
        rest_length: 0,
        seed: 0,
        samples: None,
    };
    let mut samples = Vec::with_capacity(BENCH_SAMPLE_MAX_CHANNEL * 4608);
    for i in 0..BENCH_SAMPLE_MAX_CHANNEL as i32 {
        let n_max = 0x4000 + 0x6000 * i / BENCH_SAMPLE_MAX_CHANNEL as i32;
        for _ in 0..2304 {
            let sample = ((bench.genrand() % n_max) - n_max / 2) as i16;
            samples.extend_from_slice(&sample.to_le_bytes());
        }
    }
    bench.samples = Some(samples);

    if user_in.size == MC_INPDEV_MEMORY_NOSIZE {
        user_in.size = (user_in.freq)
            .wrapping_mul(user_in.channels)
            .wrapping_mul(user_in.bits / 8)
            .wrapping_mul(600) as u32;
    }

    bench.rest_length = user_in.size as i32;
    user_in.func = Some(Box::new(move |buf| bench.read(buf)));

    ME_NOERR
}

/// The output of the benchmark: takes everything and keeps nothing.
///
/// Ported from `init_bench_output()` and `bench_output_func()` in gogo_io.c.
pub fn init_bench_output() -> UserOutputFunc {
    Box::new(|_| ME_NOERR)
}

/// `struct MCP_INPDEV_USERFUNC` of gogo.h: input through a function of the
/// caller.
pub struct UserInput {
    /// `pUserFunc`; `None` is `MPGE_NULL_FUNC`, with which
    /// `MPGE_detectConfigure()` fails.
    pub func: Option<UserInputFunc>,
    /// `nSize`: the size of the input in bytes, or
    /// `MC_INPDEV_MEMORY_NOSIZE` if unknown.
    pub size: u32,
    /// `nBit`: 8 or 16.
    pub bits: i32,
    /// `nFreq`: the sample rate in Hz.
    pub freq: i32,
    /// `nChn`: 1 or 2.
    pub channels: i32,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device over bytes that hands out at most `chunk` bytes per read
    /// when `chunk` is not 0 (devices may always fill the buffer; the
    /// filters must cope with the end of the input anywhere).
    struct Bytes {
        data: Vec<u8>,
        pos: usize,
    }

    impl InputDevice for Bytes {
        fn read(&mut self, buf: &mut [u8]) -> usize {
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            n
        }
    }

    fn device(samples: &[i16]) -> Box<dyn InputDevice> {
        Box::new(Bytes {
            data: samples.iter().flat_map(|s| s.to_le_bytes()).collect(),
            pos: 0,
        })
    }

    fn read_all(device: &mut dyn InputDevice, request: usize) -> Vec<i16> {
        let mut out = Vec::new();
        loop {
            let mut buf = vec![0u8; request];
            let n = device.read(&mut buf);
            out.extend(
                buf[..n - n % 2]
                    .chunks_exact(2)
                    .map(|p| i16::from_le_bytes([p[0], p[1]])),
            );
            if n < request {
                break;
            }
        }
        out
    }

    #[test]
    fn eight_to_sixteen() {
        let data: Vec<u8> = (0..=255).collect();
        let mut filter = EightTo16Filter {
            prev: Box::new(Bytes {
                data: data.clone(),
                pos: 0,
            }),
        };
        let out = read_all(&mut filter, 100);
        let expected: Vec<i16> = data
            .iter()
            .map(|&b| ((b as i32 - 128) * 256) as i16)
            .collect();
        assert_eq!(out, expected);
        assert_eq!(expected[0], -32768);
        assert_eq!(expected[255], 127 * 256);

        // A request larger than the filter's buffer takes several passes.
        let data: Vec<u8> = (0..5000).map(|i| (i * 7) as u8).collect();
        let mut filter = EightTo16Filter {
            prev: Box::new(Bytes {
                data: data.clone(),
                pos: 0,
            }),
        };
        let mut buf = vec![0u8; 4608];
        assert_eq!(filter.read(&mut buf), 4608);
        assert_eq!(filter.read(&mut buf), 4608);
        assert_eq!(filter.read(&mut buf), 2 * (5000 - 2 * 2304));
        assert_eq!(
            buf[782..784],
            (((4999 * 7) as u8 as i16 - 128) << 8).to_le_bytes()
        );
        assert_eq!(filter.read(&mut buf), 0);
    }

    #[test]
    fn stereo_to_mono() {
        let mut filter = StereoToMonoFilter {
            prev: device(&[100, 200, -3, -4, 32767, 32767, -32768, -32768, 1, 0, -1, 0]),
        };
        // The average rounds towards zero.
        assert_eq!(read_all(&mut filter, 8), [150, -3, 32767, -32768, 0, 0]);

        // More than the filter's buffer in one request.
        let samples: Vec<i16> = (0..4000).map(|i| (i * 3) as i16).collect();
        let mut filter = StereoToMonoFilter {
            prev: device(&samples),
        };
        let mut buf = vec![0u8; 3000];
        assert_eq!(filter.read(&mut buf), 3000);
        let first = i16::from_le_bytes([buf[0], buf[1]]);
        assert_eq!(first, 1);
        let last = i16::from_le_bytes([buf[2998], buf[2999]]);
        assert_eq!(last, ((2998 * 3 + 2999 * 3) / 2) as i16);
        assert_eq!(filter.read(&mut buf), 1000);
    }

    #[test]
    fn stereo_to_mono_at_a_cut_pair() {
        // The input ends after a left sample: the count is one and a half
        // samples, and the half sample is averaged with zero.
        let mut filter = StereoToMonoFilter {
            prev: device(&[10, 20, 30]),
        };
        let mut buf = [0xAAu8; 8];
        assert_eq!(filter.read(&mut buf), 3);
        assert_eq!(&buf[..4], &[15, 0, 15, 0]);
    }

    fn resampler(
        samples: &[i16],
        channels: i32,
        from: i32,
        to: i32,
    ) -> (Box<dyn InputDevice>, PcmFormat) {
        let mut io = Io::new();
        io.input = Some(device(samples));
        let mut ro = Ro::zeroed();
        ro.out_samplerate = to;
        let mut format = PcmFormat {
            n_size: (samples.len() * 2) as u32,
            n_bit: 16,
            n_freq: from,
            n_chn: channels,
        };
        assert_eq!(io.open_input_resampling_filter(&ro, &mut format), ME_NOERR);
        (io.input.take().unwrap(), format)
    }

    #[test]
    fn upsampling_interpolates() {
        // 1:2 mono: every other output sample is an input sample, the ones
        // between are the mean of their neighbours.
        let (mut filter, format) = resampler(&[0, 100, 200, 300, 400], 1, 8000, 16000);
        assert_eq!(format.n_size, 20);
        let out = read_all(filter.as_mut(), 6);
        assert_eq!(&out[..8], &[0, 50, 100, 150, 200, 250, 300, 350]);

        // The same on two channels.
        let (mut filter, _) = resampler(&[0, 1000, 100, 900, 200, 800, 300, 700], 2, 8000, 16000);
        let out = read_all(filter.as_mut(), 8);
        assert_eq!(
            &out[..12],
            &[0, 1000, 50, 950, 100, 900, 150, 850, 200, 800, 250, 750]
        );
    }

    #[test]
    fn downsampling_averages() {
        // 2:1 stereo: each output sample is the mean of two input samples.
        let input = [
            100, -100, 300, -300, 500, -500, 700, -700, 900, -900, 1100, -1100,
        ];
        let (mut filter, format) = resampler(&input, 2, 32000, 16000);
        assert_eq!(format.n_size, 12);
        let out = read_all(filter.as_mut(), 4);
        assert_eq!(&out[..6], &[200, -200, 600, -600, 1000, -1000]);

        // 2:1 mono likewise.
        let (mut filter, _) = resampler(&[100, 300, 500, 700, 900, 1100], 1, 32000, 16000);
        let out = read_all(filter.as_mut(), 2);
        assert_eq!(&out[..3], &[200, 600, 1000]);
    }

    #[test]
    fn resampling_rejects_extreme_ratios() {
        let open = |from: i32, to: i32, bits: i32| {
            let mut io = Io::new();
            io.input = Some(device(&[0; 4]));
            let mut ro = Ro::zeroed();
            ro.out_samplerate = to;
            let mut format = PcmFormat {
                n_size: 8,
                n_bit: bits,
                n_freq: from,
                n_chn: 2,
            };
            io.open_input_resampling_filter(&ro, &mut format)
        };
        assert_eq!(open(44100, 22050, 16), ME_NOERR);
        assert_eq!(open(44100, 22050, 8), ME_INTERNALERROR);
        assert_eq!(open(8000 * 255, 8000, 16), ME_NOERR);
        assert_eq!(open(8000 * 255 + 1, 8000, 16), ME_FREQERROR);
        assert_eq!(open(188, 48000, 16), ME_FREQERROR);
        assert_eq!(open(189, 48000, 16), ME_NOERR);
        assert_eq!(open(0, 8000, 16), ME_FREQERROR);
        assert_eq!(open(-44100, 44100, 16), ME_FREQERROR);
        assert_eq!(open(32767 * 255 + 1, 48000, 16), ME_FREQERROR);
    }

    #[test]
    fn bench_input_is_deterministic() {
        let new_input = || {
            let mut user_in = UserInput {
                func: None,
                size: 10000,
                bits: 16,
                freq: 44100,
                channels: 2,
            };
            assert_eq!(init_bench_input(&mut user_in), ME_NOERR);
            user_in
        };
        let mut a = new_input();
        let mut b = new_input();
        let (mut buf_a, mut buf_b) = ([0u8; 4608], [0u8; 4608]);
        let func_a = a.func.as_mut().unwrap();
        let func_b = b.func.as_mut().unwrap();
        // 10000 bytes: three reads of 4608 bytes start before the size is
        // used up, the fourth finds nothing left.
        for _ in 0..3 {
            assert_eq!(func_a(&mut buf_a), ME_NOERR);
            assert_eq!(func_b(&mut buf_b), ME_NOERR);
            assert_eq!(buf_a, buf_b);
        }
        assert_eq!(func_a(&mut buf_a), ME_EMPTYSTREAM);

        let mut user_in = UserInput {
            func: None,
            size: MC_INPDEV_MEMORY_NOSIZE,
            bits: 16,
            freq: 44100,
            channels: 2,
        };
        init_bench_input(&mut user_in);
        assert_eq!(user_in.size, 44100 * 2 * 2 * 600);
    }

    #[test]
    fn conversions() {
        assert_eq!(double_to_long(1044.9), 1044);
        assert_eq!(double_to_long(-1.9), -1);
        assert_eq!(double_to_long(f64::NAN), i32::MIN);
        assert_eq!(double_to_long(f64::INFINITY), i32::MIN);
        assert_eq!(double_to_long(2147483648.0), i32::MIN);
        assert_eq!(float_to_short(-1.5), -1);
        assert_eq!(float_to_short(32767.9), 32767);
        assert_eq!(float_to_short(65536.0 + 5.0), 5);
    }

    #[test]
    fn suffix_of_a_path() {
        let path = Path::new("dir.d/song.wav");
        assert_eq!(
            path_with_suffix(path, true, ".mp3"),
            Path::new("dir.d/song.mp3")
        );
        assert_eq!(
            path_with_suffix(path, false, ".mp3"),
            Path::new("dir.d/song.wav.mp3")
        );
        assert_eq!(suffix(b"a.b/c.WAV"), Some(&b".WAV"[..]));
        assert_eq!(suffix(b"abc"), None);
    }
}
