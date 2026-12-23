// SPDX-License-Identifier: LGPL-2.1-or-later
//! Deterministic transcription of the GNU C Library 2.39 single-precision
//! `expf`, `logf` and `atanf` functions (`#172`).
//!
//! This file transcribes code from the GNU C Library, Copyright (C) 1993-2024
//! Free Software Foundation, Inc., licensed under the GNU Lesser General
//! Public License, version 2.1 or (at your option) any later version. The
//! transcription keeps that licence. (`s_atanf.c` derives from `fdlibm`,
//! Copyright (C) 1993 Sun Microsystems, Inc., under its permissive notice.)
//! Sources: glibc tag `glibc-2.39`
//! (commit `ef321e23c20eebc6d6fb4044425c00e6df27b05f`), listed with SHA-256
//! hashes in `crates/spyres-math/tests/data/glibc_2_39/SOURCES.tsv`.
//!
//! # Which glibc code this is
//!
//! On `x86_64` Linux with glibc 2.39 and an FMA + AVX2 CPU, the `ifunc`
//! resolver (`sysdeps/x86_64/fpu/multiarch/ifunc-fma.h:24-34`) selects:
//! - `__expf_fma`: `sysdeps/ieee754/flt-32/e_expf.c:52-104` compiled with
//!   `-mfma -mavx2` (`sysdeps/x86_64/fpu/multiarch/Makefile:68,78`).
//! - `__logf_fma`: `sysdeps/ieee754/flt-32/e_logf.c:40-87` compiled with
//!   `-mfma -mavx2` (`sysdeps/x86_64/fpu/multiarch/Makefile:70,80`).
//! - `atanf`: `sysdeps/ieee754/flt-32/s_atanf.c:56-101` (no multiarch FMA
//!   variant; pure SSE `f32` arithmetic with no contraction).
//!
//! Each fused `vfmadd`/`vfmsub` instruction of the reference host's
//! `libm.so.6` (Ubuntu `2.39-0ubuntu8.8`) is one `f64::mul_add` via
//! [`crate::fast_ops::fused_mul_add`], rounding once on every target.
//! NaN results reproduce the `x86_64` SSE bit patterns: the default NaN
//! `0xFFC0_0000` for `(x - x) / (x - x)` on non-NaN `x`, and the quieted
//! input NaN (`x | 0x0040_0000`) otherwise.

use crate::fast_ops::fused_mul_add as fma;

/// Quiet bit of an IEEE-754 binary32 NaN.
const QUIET_BIT_F32: u32 = 0x0040_0000;
/// The `x86_64` SSE binary32 default NaN (`0.0f / 0.0f`).
const X86_DEFAULT_NAN_F32: u32 = 0xffc0_0000;

/// `EXP2F_TABLE_BITS` (`sysdeps/ieee754/flt-32/math_config.h:162`).
const EXP2F_TABLE_BITS: u32 = 5;
/// `top12(88.0f)` (`sysdeps/ieee754/flt-32/e_expf.c:61`).
const TOP12_88: u32 = 0x42a;
/// `top12(INFINITY)` (`sysdeps/ieee754/flt-32/e_expf.c:66`).
const TOP12_INF: u32 = 0x7f8;
/// `0x1.62e42ep6f` (`sysdeps/ieee754/flt-32/e_expf.c:68`).
const EXP_HI_F32: f32 = f32::from_bits(0x42b1_7217);
/// `-0x1.9fe368p6f` (`sysdeps/ieee754/flt-32/e_expf.c:70`).
const EXP_LO_F32: f32 = f32::from_bits(0xc2cf_f1b4);
/// `__exp2f_data.shift = 0x1.8p+52` (`e_exp2f_data.c:39`).
const EXP2F_SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);
/// `__exp2f_data.invln2_scaled = 0x1.71547652b82fep+0 * 32` (`e_exp2f_data.c:40`).
const EXP2F_INVLN2_SCALED: f64 = f64::from_bits(0x4047_1547_652b_82fe);
/// `__exp2f_data.poly_scaled` (`e_exp2f_data.c:41-43`).
const EXP2F_C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
const EXP2F_C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
const EXP2F_C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);

/// `__exp2f_data.tab` (`sysdeps/ieee754/flt-32/e_exp2f_data.c:27-36`).
const EXP2F_TAB: [u64; 32] = [
    0x3ff0_0000_0000_0000,
    0x3fef_d9b0_d315_8574,
    0x3fef_b558_6cf9_890f,
    0x3fef_9301_d012_5b51,
    0x3fef_72b8_3c7d_517b,
    0x3fef_5487_3168_b9aa,
    0x3fef_387a_6e75_6238,
    0x3fef_1e9d_f51f_dee1,
    0x3fef_06fe_0a31_b715,
    0x3fee_f1a7_373a_a9cb,
    0x3fee_dea6_4c12_3422,
    0x3fee_ce08_6061_892d,
    0x3fee_bfda_d536_2a27,
    0x3fee_b42b_569d_4f82,
    0x3fee_ab07_dd48_5429,
    0x3fee_a47e_b03a_5585,
    0x3fee_a09e_667f_3bcd,
    0x3fee_9f75_e8ec_5f74,
    0x3fee_a114_73eb_0187,
    0x3fee_a589_994c_ce13,
    0x3fee_ace5_422a_a0db,
    0x3fee_b737_b0cd_c5e5,
    0x3fee_c491_82a3_f090,
    0x3fee_d503_b23e_255d,
    0x3fee_e89f_995a_d3ad,
    0x3fee_ff76_f2fb_5e47,
    0x3fef_199b_dd85_529c,
    0x3fef_3720_dcef_9069,
    0x3fef_5818_dcfb_a487,
    0x3fef_7c97_337b_9b5f,
    0x3fef_a4af_a2a4_90da,
    0x3fef_d076_5b6e_4540,
];

/// `LOGF_TABLE_BITS` (`sysdeps/ieee754/flt-32/math_config.h:174`).
const LOGF_TABLE_BITS: u32 = 4;
/// `OFF` (`sysdeps/ieee754/flt-32/e_logf.c:37`).
const LOGF_OFF: u32 = 0x3f33_0000;
/// `__logf_data.ln2` (`sysdeps/ieee754/flt-32/e_logf_data.c:40`).
const LOGF_LN2: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
/// `__logf_data.poly` (`sysdeps/ieee754/flt-32/e_logf_data.c:41-43`).
const LOGF_A0: f64 = f64::from_bits(0xbfd0_0ea3_48b8_8334);
const LOGF_A1: f64 = f64::from_bits(0x3fd5_575b_0be0_0b6a);
const LOGF_A2: f64 = f64::from_bits(0xbfdf_fffe_f20a_4123);

/// `__logf_data.tab` `(invc, logc)` pairs
/// (`sysdeps/ieee754/flt-32/e_logf_data.c:22-39`).
const LOGF_TAB: [(u64, u64); 16] = [
    (0x3ff6_61ec_79f8_f3be, 0xbfd5_7bf7_808c_aade),
    (0x3ff5_71ed_4aaf_883d, 0xbfd2_bef0_a7c0_6ddb),
    (0x3ff4_9539_f0f0_10b0, 0xbfd0_1eae_7f51_3a67),
    (0x3ff3_c995_b0b8_0385, 0xbfcb_31d8_a682_24e9),
    (0x3ff3_0d19_0c88_64a5, 0xbfc6_574f_0ac0_7758),
    (0x3ff2_5e22_7b0b_8ea0, 0xbfc1_aa2b_c79c_8100),
    (0x3ff1_bb4a_4a1a_343f, 0xbfba_4e76_ce8c_0e5e),
    (0x3ff1_2358_f08a_e5ba, 0xbfb1_973c_5a61_1ccc),
    (0x3ff0_953f_4199_00a7, 0xbfa2_52f4_38e1_0c1e),
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3fee_608c_fd9a_47ac, 0x3faa_a5aa_5df2_5984),
    (0x3fec_a4b3_1f02_6aa0, 0x3fbc_5e53_aa36_2eb4),
    (0x3feb_2036_576a_fce6, 0x3fc5_26e5_7720_db08),
    (0x3fe9_c2d1_63a1_aa2d, 0x3fcb_c286_0d22_4770),
    (0x3fe8_86e6_0378_41ed, 0x3fd1_058b_c8a0_7ee1),
    (0x3fe7_67dc_f553_4862, 0x3fd4_0430_57b6_ee09),
];

/// `atanhi` (`sysdeps/ieee754/flt-32/s_atanf.c:26-31`).
const ATANHI: [f32; 4] = [
    f32::from_bits(0x3eed_6338),
    f32::from_bits(0x3f49_0fda),
    f32::from_bits(0x3f7b_985e),
    f32::from_bits(0x3fc9_0fda),
];

/// `atanlo` (`sysdeps/ieee754/flt-32/s_atanf.c:33-38`).
const ATANLO: [f32; 4] = [
    f32::from_bits(0x31ac_3769),
    f32::from_bits(0x3322_2168),
    f32::from_bits(0x3314_0fb4),
    f32::from_bits(0x33a2_2168),
];

/// `aT` (`sysdeps/ieee754/flt-32/s_atanf.c:40-52`).
///
/// Note: `aT[0]` is written as decimal `3.3333334327e-01`, which rounds to
/// `0x3eaaaaab` (confirmed at `.rodata` `0x8f6b0` in `libm.so.6`); the
/// upstream comment `/* 0x3eaaaaaa */` is off by 1 LSB.
const AT: [f32; 11] = [
    f32::from_bits(0x3eaa_aaab),
    f32::from_bits(0xbe4c_cccd),
    f32::from_bits(0x3e12_4925),
    f32::from_bits(0xbde3_8e38),
    f32::from_bits(0x3dba_2e6e),
    f32::from_bits(0xbd9d_8795),
    f32::from_bits(0x3d88_6b35),
    f32::from_bits(0xbd6e_f16b),
    f32::from_bits(0x3d4b_da59),
    f32::from_bits(0xbd15_a221),
    f32::from_bits(0x3c85_69d7),
];

#[inline]
fn quieted_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() | QUIET_BIT_F32)
}

#[inline]
fn math_invalidf(x: f32) -> f32 {
    if x.is_nan() {
        quieted_f32(x)
    } else {
        f32::from_bits(X86_DEFAULT_NAN_F32)
    }
}

/// Single-precision exponential matching glibc 2.39's `__expf_fma`
/// (`sysdeps/ieee754/flt-32/e_expf.c:52-104`, `-mfma -mavx2`).
///
/// Instruction sequence follows `__expf_fma` in Ubuntu `2.39-0ubuntu8.8`
/// `libm.so.6` (`0x7dc40..0x7dd40`):
/// - `kd_shifted = fma(EXP2F_INVLN2_SCALED, xd, EXP2F_SHIFT)` (`vfmadd132sd`)
/// - `r = fma(EXP2F_INVLN2_SCALED, xd, -kd)` (`vfmsub132sd`)
/// - `p01 = fma(EXP2F_C0, r, EXP2F_C1)` (`vfmadd213sd`)
/// - `p2 = fma(EXP2F_C2, r, 1.0)` (`vfmadd132sd`)
/// - `y = fma(p01, r * r, p2)` (`vfmadd132sd`)
#[must_use]
pub fn expf(x: f32) -> f32 {
    let bits = x.to_bits();
    let xd = f64::from(x);
    let abstop = (bits >> 20) & 0x7ff;
    if abstop >= TOP12_88 {
        if bits == 0xff80_0000 {
            return 0.0;
        }
        if abstop >= TOP12_INF {
            return if x.is_nan() { quieted_f32(x) } else { x + x };
        }
        if x > EXP_HI_F32 {
            // `__math_oflowf(0)` (`math_errf.c:65-69`).
            return f32::INFINITY;
        }
        if x < EXP_LO_F32 {
            // `__math_uflowf(0)` (`math_errf.c:49-53`).
            return 0.0;
        }
    }

    // `vfmadd132sd` at `0x7dc80` fuses `InvLn2N * xd + SHIFT`.
    let kd_shifted = fma(EXP2F_INVLN2_SCALED, xd, EXP2F_SHIFT);
    let ki = kd_shifted.to_bits();
    let kd = kd_shifted - EXP2F_SHIFT;
    // `vfmsub132sd` at `0x7dc98` fuses `InvLn2N * xd - kd`.
    let rem = fma(EXP2F_INVLN2_SCALED, xd, -kd);

    let idx = (ki & 0x1f) as usize;
    let scale_bits = EXP2F_TAB[idx].wrapping_add(ki << (52 - EXP2F_TABLE_BITS));
    let scale = f64::from_bits(scale_bits);

    // `vfmadd213sd` (`0x7dca9`), `vmulsd` (`0x7dcb7`), `vfmadd132sd` (`0x7dcbb`),
    // `vfmadd132sd` (`0x7dcc4`), `vmulsd` (`0x7dcc9`), `vcvtsd2ss` (`0x7dccd`).
    let p01 = fma(EXP2F_C0, rem, EXP2F_C1);
    let r2 = rem * rem;
    let p2 = fma(EXP2F_C2, rem, 1.0);
    let poly = fma(p01, r2, p2);
    // Intentional binary64 -> binary32 rounding (`vcvtsd2ss`).
    #[allow(clippy::cast_possible_truncation)]
    let out = (poly * scale) as f32;
    out
}

/// Single-precision natural logarithm matching glibc 2.39's `__logf_fma`
/// (`sysdeps/ieee754/flt-32/e_logf.c:40-87`, `-mfma -mavx2`).
///
/// Instruction sequence follows `__logf_fma` in Ubuntu `2.39-0ubuntu8.8`
/// `libm.so.6` (`0x7de50..0x7df40`):
/// - `y0 = fma(k as f64, LOGF_LN2, logc)` (`vfmadd132sd`)
/// - `r = fma(z, invc, -1.0)` (`vfmadd132sd`)
/// - `y = fma(LOGF_A1, r, LOGF_A2)` (`vfmadd213sd`)
/// - `y = fma(LOGF_A0, r * r, y)` (`vfmadd231sd`)
/// - `res = fma(y, r * r, r + y0)` (`vfmadd132sd`)
#[must_use]
pub fn logf(x: f32) -> f32 {
    let mut ix = x.to_bits();
    if ix == 0x3f80_0000 {
        return 0.0;
    }
    if ix.wrapping_sub(0x0080_0000) >= 0x7f80_0000 - 0x0080_0000 {
        if ix.wrapping_mul(2) == 0 {
            // `__math_divzerof(1)` (`math_errf.c:71-76`).
            return f32::NEG_INFINITY;
        }
        if ix == 0x7f80_0000 {
            return x;
        }
        if (ix & 0x8000_0000) != 0 || ix.wrapping_mul(2) >= 0xff00_0000 {
            return math_invalidf(x);
        }
        // Subnormal normalization (`e_logf.c:63-64`).
        let scaled = x * f32::from_bits(0x4b00_0000); // 0x1p23f
        ix = scaled.to_bits().wrapping_sub(23 << 23);
    }

    let tmp = ix.wrapping_sub(LOGF_OFF);
    let idx = ((tmp >> (23 - LOGF_TABLE_BITS)) & 0x0f) as usize;
    #[allow(clippy::cast_possible_wrap)]
    let exp_k = (tmp as i32) >> 23;
    let iz = ix.wrapping_sub(tmp & (0x1ff << 23));
    let (invc_bits, logc_bits) = LOGF_TAB[idx];
    let invc = f64::from_bits(invc_bits);
    let logc = f64::from_bits(logc_bits);
    let mant = f64::from(f32::from_bits(iz));

    // `vfmadd132sd` (`0x7deb9`), `vfmadd132sd` (`0x7decc`).
    let y0 = fma(f64::from(exp_k), LOGF_LN2, logc);
    let rem = fma(mant, invc, -1.0);
    // `vfmadd213sd` (`0x7ded1`), `vmulsd` (`0x7deda`), `vaddsd` (`0x7dede`),
    // `vfmadd231sd` (`0x7dee2`), `vfmadd132sd` (`0x7deeb`), `vcvtsd2ss` (`0x7def0`).
    let poly0 = fma(LOGF_A1, rem, LOGF_A2);
    let r2 = rem * rem;
    let y1 = rem + y0;
    let poly = fma(LOGF_A0, r2, poly0);
    // Intentional binary64 -> binary32 rounding (`vcvtsd2ss`).
    #[allow(clippy::cast_possible_truncation)]
    let out = fma(poly, r2, y1) as f32;
    out
}

/// Single-precision arctangent matching glibc 2.39's `atanf`
/// (`sysdeps/ieee754/flt-32/s_atanf.c:56-101`, baseline SSE `f32` with no FMA).
#[must_use]
pub fn atanf(mut x: f32) -> f32 {
    let bits = x.to_bits();
    let neg = (bits & 0x8000_0000) != 0;
    let ix = bits & 0x7fff_ffff;
    if ix >= 0x4c00_0000 {
        if ix > 0x7f80_0000 {
            return quieted_f32(x);
        }
        return if neg {
            -ATANHI[3] - ATANLO[3]
        } else {
            ATANHI[3] + ATANLO[3]
        };
    }
    let id: Option<usize>;
    if ix < 0x3ee0_0000 {
        if ix < 0x3100_0000 {
            return x;
        }
        id = None;
    } else {
        x = f32::from_bits(ix);
        if ix < 0x3f98_0000 {
            if ix < 0x3f30_0000 {
                id = Some(0);
                x = (2.0_f32 * x - 1.0_f32) / (2.0_f32 + x);
            } else {
                id = Some(1);
                x = (x - 1.0_f32) / (x + 1.0_f32);
            }
        } else if ix < 0x401c_0000 {
            id = Some(2);
            x = (x - 1.5_f32) / (1.0_f32 + 1.5_f32 * x);
        } else {
            id = Some(3);
            x = -1.0_f32 / x;
        }
    }

    let z2 = x * x;
    let z4 = z2 * z2;
    let s1 = z2
        * (AT[0]
            + z4 * (AT[2]
                + z4 * (AT[4] + z4 * (AT[6] + z4 * (AT[8] + z4 * AT[10])))));
    let s2 =
        z4 * (AT[1] + z4 * (AT[3] + z4 * (AT[5] + z4 * (AT[7] + z4 * AT[9]))));
    match id {
        None => x - x * (s1 + s2),
        Some(uid) => {
            let out = ATANHI[uid] - ((x * (s1 + s2) - ATANLO[uid]) - x);
            if neg {
                -out
            } else {
                out
            }
        }
    }
}
