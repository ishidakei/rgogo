/*
 *   part of this code is origined from
 *   GOGO-no-coda
 *
 *   Copyright(C) 2001,2002,2003 gogo-developer
 *
 * Ported to Rust by Kei Ishida in 2026.
 */

//! Detection of the CPU's instruction-set extensions. Ported from
//! `engine/i386/cpu.c` (`haveUNIT()`) and `engine/i386/cpua.nas`
//! (`haveUNITa`).

use std::sync::OnceLock;

use crate::api::*;

/// Returns the available units as `MU_t*` bits.
///
/// As upstream does, this detects once per process, the first time it is
/// called (from `MPGE_initializeWork()`, `MPGE_getUnitStates()` or
/// `MPGE_setConfigure()` with one of the `MC_USE*` keys), and returns the
/// remembered answer afterwards.
///
/// Upstream also loads MXCSR here when the CPU has SSE (`setPIII_round` in
/// cpua.nas: flush-to-zero), on the calling thread only, and never restores
/// it. rgogo leaves MXCSR alone: Rust code must run with the default
/// floating-point environment. Upstream's reference outputs are the same with
/// and without it.
///
/// Ported from `haveUNIT()` in cpu.c.
pub fn have_unit() -> u32 {
    static UNIT: OnceLock<u32> = OnceLock::new();
    *UNIT.get_or_init(detect)
}

/*
 * The function below is ported from engine/i386/cpua.nas:
 *
 *   part of this code is origined from
 *
 *       GOGO-no-coda
 *       Copyright (c) 2001,2002,2003 gogo-developer
 */

/// Ported from `haveUNITa` in cpua.nas.
///
/// Its tests for a CPU without CPUID are left out; every target has it.
///
/// 3DNow! and extended 3DNow! are never reported, although the CPU may have
/// them: `std::arch` does not offer them, so rgogo has no code for them, and
/// reporting them would make the `setup_*()` functions choose upstream's
/// 3DNow! branches.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn detect() -> u32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;

    let mut unit = MU_T_FPU;

    // Only ECX of the vendor string is compared.
    unit |= match &__cpuid(0).ecx.to_le_bytes() {
        b"ntel" => MU_T_INTEL,
        b"cAMD" => MU_T_AMD,
        b"tead" => MU_T_CYRIX,
        b"auls" => MU_T_IDT,
        _ => MU_T_UNKNOWN,
    };

    let leaf1 = __cpuid(1);
    // Upstream compares the whole byte, family and processor type; every
    // family above 6 (all of AMD's since the K8) counts as family 6.
    match (leaf1.eax >> 8) & 0xff {
        // A 486 has no feature bits to look at.
        4 => return unit | MU_T_FAMILY4,
        5 => unit |= MU_T_FAMILY5,
        _ => unit |= MU_T_FAMILY6,
    }

    // Upstream reads this leaf without asking whether the CPU has it.
    if __cpuid(0x8000_0000).eax > 0x8000_0000 {
        let edx = __cpuid(0x8000_0001).edx;
        if edx & (1 << 15) != 0 {
            unit |= MU_T_CMOV;
        }
        if edx & (1 << 22) != 0 {
            unit |= MU_T_EMMX;
        }
    }

    if is_x86_feature_detected!("mmx") {
        unit |= MU_T_MMX;
    }
    if leaf1.edx & (1 << 15) != 0 {
        unit |= MU_T_CMOV;
    }
    // Upstream tests whether the OS supports SSE by executing `ldmxcsr` and
    // catching the fault; the detection macro asks the OS instead.
    if is_x86_feature_detected!("sse") {
        unit |= MU_T_EMMX | MU_T_SSE;
        if is_x86_feature_detected!("sse2") {
            unit |= MU_T_SSE2;
            unit |= detect_avx();
        }
    }
    if leaf1.edx & (1 << 19) != 0 {
        unit |= MU_T_CLFLUSH;
    }
    unit
}

/// The extensions upstream knows nothing of. rgogo's AVX2 versions use FMA
/// as well, so the two count as one unit; the AVX-512 subsets are reported
/// one by one, and each version asks for the ones it needs.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn detect_avx() -> u32 {
    let mut unit = 0;
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unit |= MU_T_AVX2;
        if is_x86_feature_detected!("avx512f") {
            unit |= MU_T_AVX512F;
            if is_x86_feature_detected!("avx512vl") {
                unit |= MU_T_AVX512VL;
            }
            if is_x86_feature_detected!("avx512bw") {
                unit |= MU_T_AVX512BW;
            }
            if is_x86_feature_detected!("avx512dq") {
                unit |= MU_T_AVX512DQ;
            }
        }
    }
    unit
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn detect() -> u32 {
    MU_T_FPU
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_is_remembered_and_consistent() {
        let unit = have_unit();
        assert_eq!(unit, have_unit());
        assert_ne!(unit & MU_T_FPU, 0);
        assert_eq!(unit & (MU_T_3DN | MU_T_E3DN | MU_T_MULTI), 0);
        // SSE2 is never reported without SSE.
        if unit & MU_T_SSE2 != 0 {
            assert_ne!(unit & MU_T_SSE, 0);
        }
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            unit & (MU_T_MMX | MU_T_SSE | MU_T_SSE2),
            MU_T_MMX | MU_T_SSE | MU_T_SSE2
        );
    }
}
