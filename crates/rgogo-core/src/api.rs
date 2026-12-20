/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 1999-2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The constants of the gogo.dll API. Ported from `engine/gogo.h`.

/// `MERET`: the return code of the API functions.
pub type Meret = i32;

/// Returned normally.
pub const ME_NOERR: Meret = 0;
/// The stream reached its end.
pub const ME_EMPTYSTREAM: Meret = 1;
/// Stopped by the user.
pub const ME_HALTED: Meret = 2;
pub const ME_MOREDATA: Meret = 3;
pub const ME_INTERNALERROR: Meret = 10;
pub const ME_PARAMERROR: Meret = 11;
pub const ME_NOFPU: Meret = 12;
/// Cannot open the input file.
pub const ME_INFILE_NOFOUND: Meret = 13;
/// Cannot open the output file.
pub const ME_OUTFILE_NOFOUND: Meret = 14;
/// The input or output frequency is not usable.
pub const ME_FREQERROR: Meret = 15;
/// The output bitrate is not usable.
pub const ME_BITRATEERROR: Meret = 16;
/// The WAV format is not usable.
pub const ME_WAVETYPE_ERR: Meret = 17;
pub const ME_CANNOT_SEEK: Meret = 18;
/// Only for compatibility.
pub const ME_BITRATE_ERR: Meret = 19;
pub const ME_BADMODEORLAYER: Meret = 20;
pub const ME_NOMEMORY: Meret = 21;
pub const ME_CANNOT_SET_SCOPE: Meret = 22;
pub const ME_CANNOT_CREATE_THREAD: Meret = 23;
/// The storage ran out of space.
pub const ME_WRITEERROR: Meret = 24;

// Configuration keys of MPGE_setConfigure().
pub const MC_INPUTFILE: u32 = 1;
pub const MC_INPDEV_FILE: u32 = 0;
pub const MC_INPDEV_STDIO: u32 = 1;
pub const MC_INPDEV_USERFUNC: u32 = 2;
pub const MC_INPDEV_LIBSND: u32 = 3;
pub const MC_INPDEV_MEMORY_NOSIZE: u32 = 0xffff_ffff;
pub const MC_OUTPUTFILE: u32 = 2;
pub const MC_OUTDEV_FILE: u32 = 0;
pub const MC_OUTDEV_STDOUT: u32 = 1;
pub const MC_OUTDEV_USERFUNC: u32 = 2;
pub const MC_OUTDEV_USERFUNC_WITHVBRTAG: u32 = 3;
pub const MC_ENCODEMODE: u32 = 3;
pub const MC_MODE_MONO: u32 = 0;
pub const MC_MODE_STEREO: u32 = 1;
pub const MC_MODE_JOINT: u32 = 2;
pub const MC_MODE_MSSTEREO: u32 = 3;
pub const MC_MODE_DUALCHANNEL: u32 = 4;
pub const MC_BITRATE: u32 = 4;
pub const MC_INPFREQ: u32 = 5;
pub const MC_OUTFREQ: u32 = 6;
pub const MC_STARTOFFSET: u32 = 7;
pub const MC_USEPSY: u32 = 8;
pub const MC_USELPF16: u32 = 9;
pub const MC_USEMMX: u32 = 10;
pub const MC_USE3DNOW: u32 = 11;
pub const MC_USESSE: u32 = 12;
pub const MC_USEKNI: u32 = MC_USESSE;
pub const MC_USEE3DNOW: u32 = 13;
pub const MC_USECMOV: u32 = 38;
pub const MC_USEEMMX: u32 = 39;
pub const MC_USESSE2: u32 = 40;
pub const MC_USEALTIVEC: u32 = 44;
pub const MC_USESPC1: u32 = 14;
pub const MC_USESPC2: u32 = 15;
pub const MC_ADDTAG: u32 = 16;
pub const MC_EMPHASIS: u32 = 17;
pub const MC_EMP_NONE: u32 = 0;
pub const MC_EMP_5015MS: u32 = 1;
pub const MC_EMP_CCITT: u32 = 3;
pub const MC_VBR: u32 = 18;
pub const MC_CPU: u32 = 19;
pub const MC_BYTE_SWAP: u32 = 20;
pub const MC_8BIT_PCM: u32 = 21;
pub const MC_MONO_PCM: u32 = 22;
pub const MC_TOWNS_SND: u32 = 23;
pub const MC_THREAD_PRIORITY: u32 = 24;
pub const MC_READTHREAD_PRIORITY: u32 = 25;
pub const MC_OUTPUT_FORMAT: u32 = 26;
pub const MC_OUTPUT_NORMAL: u32 = 0;
pub const MC_OUTPUT_RIFF_WAVE: u32 = 1;
pub const MC_OUTPUT_RIFF_RMP: u32 = 2;
pub const MC_RIFF_INFO: u32 = 27;
pub const MC_VERIFY: u32 = 28;
pub const MC_OUTPUTDIR: u32 = 29;
pub const MC_VBRBITRATE: u32 = 30;
pub const MC_ENHANCEDFILTER: u32 = 31;
pub const MC_MSTHRESHOLD: u32 = 32;
pub const MC_LANG: u32 = 33;
pub const MC_MAXFILELENGTH: u32 = 34;
pub const MC_OUTSTREAM_BUFFERD: u32 = 35;
pub const MC_OBUFFER_ENABLE: u32 = 1;
pub const MC_OBUFFER_DISABLE: u32 = 0;
pub const MC_ENCODE_QUALITY: u32 = 36;
pub const MC_ABR: u32 = 37;
pub const MC_WRITELAMETAG: u32 = 41;
pub const MC_WRITEVBRTAG: u32 = 42;
/// Not in gogo.h: dwPara1 TRUE (default) ends the lowpass in a transition
/// band, so that tones above it do not fold back below it; FALSE cuts at
/// the edge of a subband as upstream does, for the same bytes as upstream.
/// The value lies outside the range upstream uses.
pub const MC_FOLDFIX: u32 = 1001;
/// Not in gogo.h: like `MC_USESSE2`, for the AVX2 versions. Off switches the
/// AVX-512 versions off too; on switches SSE and SSE2 on too.
pub const MC_USEAVX2: u32 = 1002;
/// Not in gogo.h: like `MC_USESSE2`, for the AVX-512 versions. On switches
/// SSE, SSE2 and AVX2 on too.
pub const MC_USEAVX512: u32 = 1003;

/// Buffer length MPGE_getVersion() asks for.
pub const MGV_BUFLENGTH: usize = 260;

// Keys of MPGE_getConfigure().
pub const MG_INPUTFILE: u32 = 1;
pub const MG_OUTPUTFILE: u32 = 2;
pub const MG_ENCODEMODE: u32 = 3;
pub const MG_BITRATE: u32 = 4;
pub const MG_INPFREQ: u32 = 5;
pub const MG_OUTFREQ: u32 = 6;
pub const MG_STARTOFFSET: u32 = 7;
pub const MG_USEPSY: u32 = 8;
pub const MG_USEMMX: u32 = 9;
pub const MG_USE3DNOW: u32 = 10;
pub const MG_USESSE: u32 = 11;
pub const MG_USEKNI: u32 = MG_USESSE;
pub const MG_USEE3DNOW: u32 = 12;
pub const MG_USECMOV: u32 = 20;
pub const MG_USEEMMX: u32 = 21;
pub const MG_USESSE2: u32 = 22;
pub const MG_CLFLUSH: u32 = 23;
pub const MG_USEALTIVEC: u32 = 24;
pub const MG_USESPC1: u32 = 13;
pub const MG_USESPC2: u32 = 14;
pub const MG_COUNT_FRAME: u32 = 15;
pub const MG_NUM_OF_SAMPLES: u32 = 16;
pub const MG_MPEG_VERSION: u32 = 17;
pub const MG_READTHREAD_PRIORITY: u32 = 18;
pub const MG_FRAME: u32 = 19;
/// Not in gogo.h: the setting of [`MC_FOLDFIX`].
pub const MG_FOLDFIX: u32 = 1001;
/// Not in gogo.h: whether the AVX2 versions are in use.
pub const MG_USEAVX2: u32 = 1002;
/// Not in gogo.h: whether AVX-512 versions are in use.
pub const MG_USEAVX512: u32 = 1003;

// Bits of MPGE_getUnitStates(): x86 extensions.
pub const MU_T_FPU: u32 = 1 << 0;
pub const MU_T_MMX: u32 = 1 << 1;
pub const MU_T_3DN: u32 = 1 << 2;
pub const MU_T_SSE: u32 = 1 << 3;
pub const MU_T_CMOV: u32 = 1 << 4;
/// Extended 3DNow! (Athlon).
pub const MU_T_E3DN: u32 = 1 << 5;
/// EMMX = E3DNow!_INT = SSE_INT.
pub const MU_T_EMMX: u32 = 1 << 6;
pub const MU_T_SSE2: u32 = 1 << 7;
pub const MU_T_CLFLUSH: u32 = 1 << 18;
/// For the multi-threaded encoder; never set on a uniprocessor.
pub const MU_T_MULTI: u32 = 1 << 12;

// x86 vendors.
pub const MU_T_INTEL: u32 = 1 << 8;
pub const MU_T_AMD: u32 = 1 << 9;
pub const MU_T_CYRIX: u32 = 1 << 10;
pub const MU_T_IDT: u32 = 1 << 11;
pub const MU_T_UNKNOWN: u32 = 1 << 15;

// Special flags.
pub const MU_T_SPC1: u32 = 1 << 16;
pub const MU_T_SPC2: u32 = 1 << 17;

// x86 CPU types.
pub const MU_T_FAMILY4: u32 = 1 << 20;
pub const MU_T_FAMILY5: u32 = 1 << 21;
pub const MU_T_FAMILY6: u32 = 1 << 22;
pub const MU_T_FAMILY7: u32 = 1 << 23;

// Not in gogo.h: the extensions that only rgogo has versions for. The bits
// live in the unit word next to upstream's, so that they are detected and
// narrowed at the same points, but MPGE_getUnitStates() does not show them.
/// AVX2 together with FMA.
pub const MU_T_AVX2: u32 = 1 << 24;
pub const MU_T_AVX512F: u32 = 1 << 25;
pub const MU_T_AVX512VL: u32 = 1 << 26;
pub const MU_T_AVX512BW: u32 = 1 << 27;
pub const MU_T_AVX512DQ: u32 = 1 << 28;
/// Every AVX-512 subset rgogo knows of.
pub const MU_T_AVX512: u32 = MU_T_AVX512F | MU_T_AVX512VL | MU_T_AVX512BW | MU_T_AVX512DQ;
/// Every bit that is not upstream's.
pub const MU_T_RGOGO: u32 = MU_T_AVX2 | MU_T_AVX512;
