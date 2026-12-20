/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! The implementation of each hot function, chosen once from the CPU's
//! instruction-set extensions.
//!
//! Upstream declares one function pointer per hot function in `engine/vfta.h`
//! and fills them in `setupUNIT()` (`engine/setup.c`), which calls a
//! `setup_*()` function in each module. Here each module has a `Fns` struct
//! with its pointers, and [`Dispatch`] holds them all.

use crate::state::Ro;

/// Upstream's function pointers of `vfta.h`, grouped by the module that
/// defines the functions.
#[derive(Clone, Copy)]
pub struct Dispatch {
    /// gogo.c: `pow075`, `ms_convert`, `shiftoutpfb`.
    pub gogo: crate::gogo::Fns,
    /// get_audio.c: `dist_mfbuf`.
    pub pcm: crate::get_audio::Fns,
    /// psymodel.c: `convolute_energy`, `inner_psy_sub1` .. `inner_psy_sub6`.
    pub psy: crate::psymodel::Fns,
    /// takehiro.c: `choose_table`, `quantize_xrpow_ISO`.
    pub huff: crate::takehiro::Fns,
    /// fft.c: `fht`, `fft_short`, `fft_long`, and the group that transforms
    /// four inputs at once (`fht_vector4`, `fft_long_vector4`,
    /// `fft_short_vector4`, `fft_prepare`, `psy_prepare`).
    pub fft: crate::fft::Fns,
    /// newmdct.c: `mdct_long`, `window_subband_sub1`.
    pub mdct: crate::newmdct::Fns,
    /// quantize_pvt.c: `calc_noise_long`.
    pub noise: crate::quantize_pvt::Fns,
}

impl Dispatch {
    /// The portable implementations: what upstream's `setup_*()` functions
    /// choose when the CPU has no extension.
    pub fn scalar() -> Self {
        Self {
            gogo: crate::gogo::Fns::scalar(),
            pcm: crate::get_audio::Fns::scalar(),
            psy: crate::psymodel::Fns::scalar(),
            huff: crate::takehiro::Fns::scalar(),
            fft: crate::fft::Fns::scalar(),
            mdct: crate::newmdct::Fns::scalar(),
            noise: crate::quantize_pvt::Fns::scalar(),
        }
    }
}

/// Selects the routines according to `unit`, the `MU_t*` bits of the
/// extensions to use.
///
/// Ported from `setupUNIT()` in setup.c.
pub fn setup_unit(ro: &mut Ro, unit: u32) {
    crate::gogo::setup_shiftoutpfb(ro, unit);
    crate::get_audio::setup_dist_mfbuf(ro, unit);
    crate::psymodel::setup_convolute_energy(ro, unit);
    crate::takehiro::setup_choose_table(ro, unit);
    crate::psymodel::setup_inner_psy_ch4(ro, unit);
    crate::fft::setup_fft(ro, unit);
    crate::newmdct::setup_mdct(ro, unit);
    crate::takehiro::setup_quantize_xrpow_iso(ro, unit);
    crate::gogo::setup_pow075(ro, unit);
    crate::quantize_pvt::setup_calc_noise_long(ro, unit);
    crate::gogo::setup_ms_convert(ro, unit);
}
