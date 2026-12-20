/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 *   Ported to Rust by Kei Ishida in 2026.
 */

//! The gogo.dll API as a Rust type: the `MPGE_*` functions of
//! `engine/gogo.c` complete with their file handling. [`Mpge`] wraps the
//! encoder of `rgogo-core` and adds what upstream's `BE` holds about files,
//! devices and tags.
//!
//! The flow of a session, as in upstream:
//!
//! 1. [`Mpge::new`] (`MPGE_initializeWork()`).
//! 2. Settings: [`Mpge::set_input`], [`Mpge::set_output`],
//!    [`Mpge::set_configure`], [`Mpge::add_tag`], [`Mpge::add_riff_info`]
//!    (`MPGE_setConfigure()`).
//! 3. [`Mpge::detect_configure`] (`MPGE_detectConfigure()`): opens the input
//!    (number of channels, input frequency, number of samples) and the
//!    output (output file name), and sets the encoder up.
//! 4. [`Mpge::process_frame`] until it returns `ME_EMPTYSTREAM`, or
//!    [`Mpge::process_track`].
//! 5. [`Mpge::close_coder`] (`MPGE_closeCoder()`): finishes the stream and
//!    closes input and output.
//! 6. [`Mpge::end_coder`] (`MPGE_endCoder()`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rgogo_core::api::*;
use rgogo_core::mpge::Encoder;

use crate::gogo_io::{
    InputDeviceKind, Io, OutputDeviceKind, OutputFormat, RawFormat, UserInput, UserOutputFunc,
};
use crate::tool::{MAX_FILE_LEN, err_printf};

/// The input of `MC_INPUTFILE`: `dwPara1` chooses the device and `dwPara2`
/// carries its file name or callback.
pub enum Input {
    /// `MC_INPDEV_FILE`: a WAV file, or raw PCM when the name ends in
    /// `.raw`; a file the WAV reader does not take is opened through libsnd
    /// instead.
    ///
    /// `path` is the file to open. `name` is the file name as the caller's
    /// API got it, a C string without its NUL: it is what `MG_INPUTFILE`
    /// returns, and upstream's length limit and its tests of the suffix
    /// apply to it.
    File { path: PathBuf, name: Vec<u8> },
    /// `MC_INPDEV_STDIO`: a WAV file on standard input.
    Stdin,
    /// `MC_INPDEV_USERFUNC`: PCM from a function of the caller.
    UserFunc(UserInput),
    /// `MC_INPDEV_LIBSND`: a sound file of any format libsnd reads. The name
    /// `-` stands for standard input.
    LibSnd { path: PathBuf, name: Vec<u8> },
}

/// The output of `MC_OUTPUTFILE`.
pub enum Output {
    /// `MC_OUTDEV_FILE`; `path` and `name` as for [`Input::File`]. Unless
    /// `MC_OUTPUT_FORMAT` was set, the suffix of `name` chooses the format:
    /// `.wav` and `.wave` RIFF/WAVE, `.rmp` RIFF/RMP, anything else MP3.
    File { path: PathBuf, name: Vec<u8> },
    /// `MC_OUTDEV_STDOUT`.
    Stdout,
    /// `MC_OUTDEV_USERFUNC` and, with `with_vbr_tag`,
    /// `MC_OUTDEV_USERFUNC_WITHVBRTAG`: output through a function of the
    /// caller. `func: None` is `MPGE_NULL_FUNC`, with which
    /// `MPGE_detectConfigure()` fails.
    ///
    /// The function is called with `Some(bytes)` to write them, and returns
    /// `ME_NOERR` when it has.
    ///
    /// When the output is closed it is called once with `None`, and what it
    /// returns does not matter.
    ///
    /// With `with_vbr_tag`, and a tag to write, it is called with `None`
    /// before that: it has to seek to the top of its output and return the
    /// size of the file, which must be greater than 0 for the tag to be
    /// written (so not `ME_NOERR`). Then it is called with the bytes of the
    /// tag, and then with `None` for the close.
    UserFunc {
        func: Option<UserOutputFunc>,
        with_vbr_tag: bool,
    },
}

/// One session of the encoder: upstream's globals between
/// `MPGE_initializeWork()` and `MPGE_endCoder()`.
pub struct Mpge {
    /// `RO`, `RW` and the members of `BE` the encoder itself uses.
    pub(crate) enc: Encoder,
    /// The members of `BE` and `RO` about files, devices and tags.
    pub(crate) io: Io,
}

impl Default for Mpge {
    fn default() -> Self {
        Self::new()
    }
}

/// The bytes of a C string: up to the first NUL.
fn c_string(mut name: Vec<u8>) -> Vec<u8> {
    if let Some(nul) = name.iter().position(|&b| b == 0) {
        name.truncate(nul);
    }
    name
}

impl Mpge {
    /// Sets every setting to its default and detects the CPU. The encoder's
    /// messages go to standard error.
    ///
    /// Ported from `MPGE_initializeWork()` in gogo.c.
    pub fn new() -> Self {
        let mut enc = Encoder::new();
        if let Some(ro) = enc.ro_mut() {
            ro.printf = err_printf;
        }
        Self { enc, io: Io::new() }
    }

    /// The encoder of `rgogo-core` under this session.
    pub fn encoder(&self) -> &Encoder {
        &self.enc
    }

    pub fn encoder_mut(&mut self) -> &mut Encoder {
        &mut self.enc
    }

    /// Returns the available units as `MU_t*` bits.
    ///
    /// Ported from `MPGE_getUnitStates()` in gogo.c.
    pub fn get_unit_states() -> u32 {
        Encoder::get_unit_states()
    }

    /// Returns `VERSION_NUM` and `VERSION`.
    ///
    /// Ported from `MPGE_getVersion()` in gogo.c.
    pub fn get_version() -> (u32, &'static str) {
        Encoder::get_version()
    }

    /// Releases the data of `MC_RIFF_INFO` and `MC_ADDTAG`.
    ///
    /// Ported from `MPGE_endCoder()` in gogo.c.
    pub fn end_coder(&mut self) -> Meret {
        self.io.riff_infos = Vec::new();
        self.io.addtag = Vec::new();

        ME_NOERR
    }

    /// Chooses the input.
    ///
    /// A file name of `MAX_FILE_LEN` bytes or more is `ME_PARAMERROR`; the
    /// device is switched all the same, as in upstream, while the file name
    /// stays what it was.
    ///
    /// Ported from the case `MC_INPUTFILE` of `MPGE_setConfigure()` in
    /// gogo.c.
    pub fn set_input(&mut self, input: Input) -> Meret {
        let io = &mut self.io;
        match input {
            Input::File { path, name } => {
                io.open_input_device = Some(InputDeviceKind::File);
                let name = c_string(name);
                if name.len() >= MAX_FILE_LEN {
                    return ME_PARAMERROR;
                }
                io.in_file_name = name;
                io.in_path = Some(path);
            }
            Input::Stdin => {
                io.open_input_device = Some(InputDeviceKind::Stdin);
                io.in_file_name = b"stdin".to_vec();
                io.in_path = None;
            }
            Input::UserFunc(user_in) => {
                io.open_input_device = Some(InputDeviceKind::UserFunc);
                // init_input_user_func()
                io.input_user_func.func = user_in.func.map(|func| Arc::new(Mutex::new(func)));
                io.input_user_func.n_size = user_in.size;
                io.input_user_func.n_bit = user_in.bits;
                io.input_user_func.n_freq = user_in.freq;
                io.input_user_func.n_chn = user_in.channels;
                io.in_file_name = Vec::new();
                io.in_path = None;
            }
            Input::LibSnd { path, name } => {
                io.open_input_device = Some(InputDeviceKind::LibSnd);
                let name = c_string(name);
                if name.len() >= MAX_FILE_LEN {
                    return ME_PARAMERROR;
                }
                io.in_file_name = name;
                io.in_path = Some(path);
            }
        }
        ME_NOERR
    }

    /// Chooses the output. A user function leaves the output file name as
    /// it is.
    ///
    /// Ported from the case `MC_OUTPUTFILE` of `MPGE_setConfigure()` in
    /// gogo.c.
    pub fn set_output(&mut self, output: Output) -> Meret {
        let io = &mut self.io;
        match output {
            Output::File { path, name } => {
                io.open_output_device = Some(OutputDeviceKind::File);
                let name = c_string(name);
                if name.len() >= MAX_FILE_LEN {
                    return ME_PARAMERROR;
                }
                io.out_file_name = name;
                io.out_path = Some(path);
            }
            Output::Stdout => {
                io.open_output_device = Some(OutputDeviceKind::Stdout);
                io.out_file_name = b"stdout".to_vec();
                io.out_path = None;
            }
            Output::UserFunc { func, with_vbr_tag } => {
                io.open_output_device = Some(if with_vbr_tag {
                    OutputDeviceKind::UserFuncWithVbrTag
                } else {
                    OutputDeviceKind::UserFunc
                });
                // init_output_user_func()
                io.output_user_func = func.map(|func| Arc::new(Mutex::new(func)));
            }
        }
        ME_NOERR
    }

    /*
     * The function below is ported from file_io/gogo_io.c:
     *
     *   part of this code is origined from
     *   GOGO-no-coda
     *
     *   Copyright(C) 2001,2002,2003 gogo-developer
     */

    /// Sets the PCM format of raw input (a file whose name ends in `.raw`).
    /// It holds for one encoding: closing the input puts the defaults back
    /// (16 bits, 2 channels, 44100 Hz).
    ///
    /// No option of upstream's console encoder and no key of gogo.dll
    /// reaches this function.
    ///
    /// Ported from `init_input_raw_format()` in gogo_io.c.
    pub fn init_input_raw_format(&mut self, bits: i32, channels: i32, freq: i32) -> Meret {
        self.io.input_raw_format = RawFormat {
            n_bit: bits,
            n_chn: channels,
            n_freq: freq,
        };

        ME_NOERR
    }

    /// Adds data to append to the MP3 file (`MC_ADDTAG`; `dwPara1` is the
    /// length of the tag and `dwPara2` points to it). Every call appends to
    /// what the calls before it gave. The data is only written by the MP3
    /// output format. Empty data is `ME_PARAMERROR`.
    ///
    /// Ported from the case `MC_ADDTAG` of `MPGE_setConfigure()` in gogo.c.
    pub fn add_tag(&mut self, data: &[u8]) -> Meret {
        if data.is_empty() {
            return ME_PARAMERROR;
        }
        self.io.addtag.extend_from_slice(data);
        ME_NOERR
    }

    /// Adds an entry to the LIST/INFO chunk of the RIFF output formats
    /// (`MC_RIFF_INFO`): `data` is the four bytes of the entry's name
    /// followed by its text. Fewer than four bytes are `ME_PARAMERROR`.
    ///
    /// Ported from the case `MC_RIFF_INFO` of `MPGE_setConfigure()` in
    /// gogo.c.
    pub fn add_riff_info(&mut self, data: &[u8]) -> Meret {
        if data.len() < 4 {
            return ME_PARAMERROR;
        }
        let infos = &mut self.io.riff_infos;
        infos.extend_from_slice(&data[..4]);
        infos.extend_from_slice(&(data.len() as u32 - 4).to_le_bytes());
        infos.extend_from_slice(&data[4..]);
        if !data.len().is_multiple_of(2) {
            // The pad byte of a sub-chunk of odd size. Upstream reserves it
            // and never writes it, so the file gets whatever realloc()
            // returned; here it is zero.
            infos.push(0);
        }
        ME_NOERR
    }

    /// Sets one setting that is a number. The settings that carry a file
    /// name, a callback or data have their own functions
    /// ([`Mpge::set_input`], [`Mpge::set_output`], [`Mpge::add_tag`],
    /// [`Mpge::add_riff_info`]); through this function only their forms
    /// without a pointer work (`MC_INPUTFILE` with `MC_INPDEV_STDIO`,
    /// `MC_OUTPUTFILE` with `MC_OUTDEV_STDOUT`), and the others are a
    /// parameter error, as upstream answers a null pointer or an unknown
    /// device.
    ///
    /// Ported from `MPGE_setConfigure()` in gogo.c.
    pub fn set_configure(&mut self, mode: u32, para1: u32, para2: u32) -> Meret {
        match mode {
            MC_INPUTFILE => match para1 {
                MC_INPDEV_STDIO => self.set_input(Input::Stdin),
                _ => ME_PARAMERROR,
            },
            MC_OUTPUTFILE => match para1 {
                MC_OUTDEV_STDOUT => self.set_output(Output::Stdout),
                _ => ME_PARAMERROR,
            },
            MC_OUTPUT_FORMAT => {
                self.io.open_output_format = Some(match para1 {
                    MC_OUTPUT_NORMAL => OutputFormat::Mp3,
                    MC_OUTPUT_RIFF_WAVE => OutputFormat::Wav,
                    MC_OUTPUT_RIFF_RMP => OutputFormat::Rmp,
                    _ => return ME_PARAMERROR,
                });
                ME_NOERR
            }
            MC_ADDTAG | MC_RIFF_INFO => ME_PARAMERROR,
            _ => self.enc.set_configure(mode, para1, para2),
        }
    }

    /// Reads a setting or a counter that is a number; `None` is upstream's
    /// `ME_PARAMERROR`. The two settings that are strings are
    /// [`Mpge::input_file_name`] and [`Mpge::output_file_name`].
    ///
    /// Ported from `MPGE_getConfigure()` in gogo.c.
    pub fn get_configure(&self, mode: u32) -> Option<i32> {
        self.enc.get_configure(mode)
    }

    /// `MG_INPUTFILE`: `BE.inFileName` without its NUL. It is the name the
    /// caller gave, `stdin` for standard input, and empty for a user
    /// function.
    pub fn input_file_name(&self) -> &[u8] {
        &self.io.in_file_name
    }

    /// `MG_OUTPUTFILE`: `BE.outFileName` without its NUL. It is the name
    /// the caller gave or `stdout`; when it is empty,
    /// [`Mpge::detect_configure`] makes it from the input file name.
    pub fn output_file_name(&self) -> &[u8] {
        &self.io.out_file_name
    }

    /// Opens the input and the output and sets the encoder up for them.
    ///
    /// When the input cannot be opened nothing else happens. When the
    /// output cannot be opened the input is closed again. When the settings
    /// are refused after that, both stay open until [`Mpge::close_coder`],
    /// as in upstream.
    ///
    /// Ported from `MPGE_detectConfigure()` in gogo.c.
    pub fn detect_configure(&mut self) -> Meret {
        let ret = self.init_read();
        if ret != ME_NOERR {
            return ret;
        }
        let ret = self.init_write();
        if ret != ME_NOERR {
            self.finalize_read();
            return ret;
        }

        self.enc.detect_configure()
    }

    /// Encodes one frame; `ME_EMPTYSTREAM` at the end of the input.
    ///
    /// Ported from `MPGE_processFrame()` in gogo.c.
    pub fn process_frame(&mut self) -> Meret {
        self.enc.process_frame()
    }

    /// Encodes the whole input. With several threads this only starts them,
    /// and [`Mpge::close_coder`] waits for them.
    ///
    /// Ported from `MPGE_processTrack()` in gogo.c.
    pub fn process_track(&mut self) -> Meret {
        self.enc.process_track()
    }

    /// Finishes encoding: flushes the stream, closes the input, lets the
    /// output format write what belongs at the end and over the start of
    /// the output, and closes the output.
    ///
    /// When the threads report an error it is returned at once, with input
    /// and output still open, as in upstream.
    ///
    /// Ported from `MPGE_closeCoder()` in gogo.c.
    pub fn close_coder(&mut self) -> Meret {
        let ret = self.enc.close_coder();
        if ret != ME_NOERR {
            return ret;
        }

        // close input device
        self.finalize_read();

        // close output device
        self.finalize_write();

        let ret = self.enc.finalize_thread();
        if ret != ME_NOERR {
            return ret;
        }

        ME_NOERR
    }

    /// The end of [`Mpge::close_coder`] by itself: closes the input and the
    /// output and frees the threads' data.
    ///
    /// For a caller that cannot leave the devices open where upstream does:
    /// after [`Mpge::close_coder`] returned an error, and after a failed
    /// [`Mpge::detect_configure`] with several threads, where upstream's
    /// `MPGE_closeCoder()` fails on semaphores that were never created. The
    /// DLL does this, because its host goes on running.
    pub fn close_devices(&mut self) -> Meret {
        self.finalize_read();
        self.finalize_write();
        self.enc.finalize_thread()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &[u8]) -> (PathBuf, Vec<u8>) {
        (PathBuf::from("unused"), name.to_vec())
    }

    #[test]
    fn a_session_can_move_between_threads() {
        // The DLL keeps the session in a global.
        fn assert_send<T: Send>() {}
        assert_send::<Mpge>();
    }

    #[test]
    fn file_names() {
        let mut mpge = Mpge::new();
        assert_eq!(mpge.input_file_name(), b"");
        assert_eq!(mpge.output_file_name(), b"");

        let (path, name) = file(b"song.wav\0junk");
        assert_eq!(mpge.set_input(Input::File { path, name }), ME_NOERR);
        assert_eq!(mpge.input_file_name(), b"song.wav");

        // A name that is too long is refused after the device is switched.
        assert_eq!(mpge.set_input(Input::Stdin), ME_NOERR);
        assert_eq!(mpge.input_file_name(), b"stdin");
        let (path, name) = file(&vec![b'a'; MAX_FILE_LEN]);
        assert_eq!(mpge.set_input(Input::LibSnd { path, name }), ME_PARAMERROR);
        assert_eq!(mpge.input_file_name(), b"stdin");
        assert_eq!(mpge.io.open_input_device, Some(InputDeviceKind::LibSnd));
        let (path, name) = file(&vec![b'a'; MAX_FILE_LEN - 1]);
        assert_eq!(mpge.set_input(Input::File { path, name }), ME_NOERR);
        assert_eq!(mpge.input_file_name().len(), MAX_FILE_LEN - 1);

        let (path, name) = file(&vec![b'a'; MAX_FILE_LEN]);
        assert_eq!(mpge.set_output(Output::File { path, name }), ME_PARAMERROR);
        assert_eq!(mpge.output_file_name(), b"");
        let (path, name) = file(b"out.mp3");
        assert_eq!(mpge.set_output(Output::File { path, name }), ME_NOERR);
        // A user function leaves the name alone.
        let output = Output::UserFunc {
            func: None,
            with_vbr_tag: true,
        };
        assert_eq!(mpge.set_output(output), ME_NOERR);
        assert_eq!(mpge.output_file_name(), b"out.mp3");
        assert_eq!(
            mpge.io.open_output_device,
            Some(OutputDeviceKind::UserFuncWithVbrTag)
        );
        assert_eq!(
            mpge.set_configure(MC_OUTPUTFILE, MC_OUTDEV_STDOUT, 0),
            ME_NOERR
        );
        assert_eq!(mpge.output_file_name(), b"stdout");
    }

    #[test]
    fn tags() {
        let mut mpge = Mpge::new();
        assert_eq!(mpge.add_tag(b""), ME_PARAMERROR);
        assert_eq!(mpge.add_tag(b"TAG"), ME_NOERR);
        assert_eq!(mpge.add_tag(b"more"), ME_NOERR);
        assert_eq!(mpge.io.addtag, b"TAGmore");

        assert_eq!(mpge.add_riff_info(b"INA"), ME_PARAMERROR);
        assert_eq!(mpge.add_riff_info(b"INAMab"), ME_NOERR);
        assert_eq!(mpge.add_riff_info(b"IARTxyz"), ME_NOERR);
        assert_eq!(mpge.add_riff_info(b"ICMT"), ME_NOERR);
        assert_eq!(
            mpge.io.riff_infos,
            b"INAM\x02\x00\x00\x00abIART\x03\x00\x00\x00xyz\x00ICMT\x00\x00\x00\x00"
        );

        assert_eq!(mpge.end_coder(), ME_NOERR);
        assert!(mpge.io.addtag.is_empty());
        assert!(mpge.io.riff_infos.is_empty());
    }

    #[test]
    fn settings_with_pointers_go_through_their_own_functions() {
        let mut mpge = Mpge::new();
        assert_eq!(
            mpge.set_configure(MC_INPUTFILE, MC_INPDEV_FILE, 0),
            ME_PARAMERROR
        );
        assert_eq!(
            mpge.set_configure(MC_INPUTFILE, MC_INPDEV_USERFUNC, 0),
            ME_PARAMERROR
        );
        assert_eq!(
            mpge.set_configure(MC_OUTPUTFILE, MC_OUTDEV_FILE, 0),
            ME_PARAMERROR
        );
        assert_eq!(mpge.set_configure(MC_OUTPUTFILE, 4, 0), ME_PARAMERROR);
        assert_eq!(mpge.set_configure(MC_ADDTAG, 3, 0), ME_PARAMERROR);
        assert_eq!(mpge.set_configure(MC_RIFF_INFO, 8, 0), ME_PARAMERROR);
        assert_eq!(mpge.set_configure(MC_OUTPUT_FORMAT, 3, 0), ME_PARAMERROR);
        assert_eq!(mpge.io.open_output_format, None);
        assert_eq!(
            mpge.set_configure(MC_OUTPUT_FORMAT, MC_OUTPUT_RIFF_RMP, 0),
            ME_NOERR
        );
        assert_eq!(mpge.io.open_output_format, Some(OutputFormat::Rmp));
        assert_eq!(mpge.set_configure(MC_BITRATE, 192, 0), ME_NOERR);
        assert_eq!(mpge.get_configure(MG_BITRATE), Some(192));
    }
}
