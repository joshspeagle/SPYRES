// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact IEEE-754 `NaN` / `Inf` classification and initialization for
//! `real(dp)` (`utils_nan_dp.f90`), `real(sp)` (`utils_nan_sp.f90`), and
//! `real(qp)` binary128 (`utils_nan_qp.f90`).

// ============================================================================
// Double precision (`f64`, `utils/private/utils_nan_dp.f90`)
// ============================================================================

/// `FRAC_BITS_64` (`utils/private/utils_nan_dp.f90:29`).
pub const FRAC_BITS_64: u32 = 52;

/// `EXPN_BITS_64` (`utils/private/utils_nan_dp.f90:30`).
pub const EXPN_BITS_64: u32 = 11;

/// `QNAN_64` quiet `f64` `NaN` bit pattern (`utils/private/utils_nan_dp.f90:32`).
pub const QNAN_64: u64 = 0x7ff8_0000_0000_0001;

/// `SNAN_64` signaling `f64` `NaN` bit pattern (`utils/private/utils_nan_dp.f90:33`).
pub const SNAN_64: u64 = 0x7ff0_0000_0000_0001;

/// Value of an unset local `real(dp)` in MESA 26.4.1, built with
/// `-finit-real=snan` (`utils/makefile_header:132`): `7FF4000000000000`
/// (`#1491`). Distinct from [`SNAN_64`], which is what `utils_nan_dp.f90`
/// constructs by hand.
pub const UNSET_LOCAL_REAL_64: u64 = 0x7ff4_0000_0000_0000;

const FRAC_MASK_64: u64 = (1_u64 << FRAC_BITS_64) - 1;
const EXPN_MASK_64: u64 = (1_u64 << EXPN_BITS_64) - 1;

#[inline]
const fn nan_bits_64(signal: Option<bool>) -> u64 {
    match signal {
        Some(false) => QNAN_64,
        Some(true) | None => SNAN_64,
    }
}

/// Inspect IEEE-754 `f64` fields to detect any `NaN`, or optionally match
/// signaling vs quiet `NaN` (`is_nan_dp` in `utils/private/utils_nan_dp.f90:64-95`).
#[must_use]
#[inline]
pub const fn is_nan_dp(x: f64, signal: Option<bool>) -> bool {
    let ix = x.to_bits();
    let frac = ix & FRAC_MASK_64;
    let expn = (ix >> FRAC_BITS_64) & EXPN_MASK_64;
    let is_nan = expn == EXPN_MASK_64 && frac != 0;
    match signal {
        Some(sig) => is_nan && (((frac >> (FRAC_BITS_64 - 1)) & 1 == 1) != sig),
        None => is_nan,
    }
}

/// Inspect IEEE-754 `f64` fields to detect `+-Inf`
/// (`is_inf_dp` in `utils/private/utils_nan_dp.f90:98-124`).
#[must_use]
#[inline]
pub const fn is_inf_dp(x: f64) -> bool {
    let ix = x.to_bits();
    let frac = ix & FRAC_MASK_64;
    let expn = (ix >> FRAC_BITS_64) & EXPN_MASK_64;
    expn == EXPN_MASK_64 && frac == 0
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a scalar `f64`
/// (`set_nan_dp_0d` in `utils/private/utils_nan_dp.f90:141-164`).
#[inline]
pub fn set_nan_dp_0d(x: &mut f64, signal: Option<bool>) {
    *x = f64::from_bits(nan_bits_64(signal));
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 1-D `f64` slice
/// (`set_nan_dp_1d` in `utils/private/utils_nan_dp.f90:167-190`).
#[inline]
pub fn set_nan_dp_1d(x: &mut [f64], signal: Option<bool>) {
    let val = f64::from_bits(nan_bits_64(signal));
    x.fill(val);
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 2-D `f64` array
/// (`set_nan_dp_2d` in `utils/private/utils_nan_dp.f90:193-216`).
#[inline]
pub fn set_nan_dp_2d(x: &mut [Vec<f64>], signal: Option<bool>) {
    let val = f64::from_bits(nan_bits_64(signal));
    for row in x {
        row.fill(val);
    }
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 3-D `f64` array
/// (`set_nan_dp_3d` in `utils/private/utils_nan_dp.f90:219-242`).
#[inline]
pub fn set_nan_dp_3d(x: &mut [Vec<Vec<f64>>], signal: Option<bool>) {
    let val = f64::from_bits(nan_bits_64(signal));
    for plane in x {
        for row in plane {
            row.fill(val);
        }
    }
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 4-D `f64` array
/// (`set_nan_dp_4d` in `utils/private/utils_nan_dp.f90:245-268`).
#[inline]
pub fn set_nan_dp_4d(x: &mut [Vec<Vec<Vec<f64>>>], signal: Option<bool>) {
    let val = f64::from_bits(nan_bits_64(signal));
    for cube in x {
        for plane in cube {
            for row in plane {
                row.fill(val);
            }
        }
    }
}

// ============================================================================
// Single precision (`f32`, `utils/private/utils_nan_sp.f90`)
// ============================================================================

/// `FRAC_BITS_32` (`utils/private/utils_nan_sp.f90:29`).
pub const FRAC_BITS_32: u32 = 23;

/// `EXPN_BITS_32` (`utils/private/utils_nan_sp.f90:30`).
pub const EXPN_BITS_32: u32 = 8;

/// `QNAN_32` quiet `f32` `NaN` bit pattern (`utils/private/utils_nan_sp.f90:32`).
pub const QNAN_32: u32 = 0x7fc0_0001;

/// `SNAN_32` signaling `f32` `NaN` bit pattern (`utils/private/utils_nan_sp.f90:33`).
pub const SNAN_32: u32 = 0x7f80_0001;

const FRAC_MASK_32: u32 = (1_u32 << FRAC_BITS_32) - 1;
const EXPN_MASK_32: u32 = (1_u32 << EXPN_BITS_32) - 1;

#[inline]
const fn nan_bits_32(signal: Option<bool>) -> u32 {
    match signal {
        Some(false) => QNAN_32,
        Some(true) | None => SNAN_32,
    }
}

/// Inspect IEEE-754 `f32` fields to detect any `NaN`, or optionally match
/// signaling vs quiet `NaN` (`is_nan_sp` in `utils/private/utils_nan_sp.f90:64-96`).
#[must_use]
#[inline]
pub const fn is_nan_sp(x: f32, signal: Option<bool>) -> bool {
    let ix = x.to_bits();
    let frac = ix & FRAC_MASK_32;
    let expn = (ix >> FRAC_BITS_32) & EXPN_MASK_32;
    let is_nan = expn == EXPN_MASK_32 && frac != 0;
    match signal {
        Some(sig) => is_nan && (((frac >> (FRAC_BITS_32 - 1)) & 1 == 1) != sig),
        None => is_nan,
    }
}

/// Inspect IEEE-754 `f32` fields to detect `+-Inf`
/// (`is_inf_sp` in `utils/private/utils_nan_sp.f90:99-126`).
#[must_use]
#[inline]
pub const fn is_inf_sp(x: f32) -> bool {
    let ix = x.to_bits();
    let frac = ix & FRAC_MASK_32;
    let expn = (ix >> FRAC_BITS_32) & EXPN_MASK_32;
    expn == EXPN_MASK_32 && frac == 0
}

/// Return `true` when `x` is `NaN` or `+-Inf`
/// (`is_bad_sp` in `utils/private/utils_nan_sp.f90:129-141`).
#[must_use]
#[inline]
pub const fn is_bad_sp(x: f32) -> bool {
    is_nan_sp(x, None) || is_inf_sp(x)
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a scalar `f32`
/// (`set_nan_sp_0d` in `utils/private/utils_nan_sp.f90:144-165`).
#[inline]
pub fn set_nan_sp_0d(x: &mut f32, signal: Option<bool>) {
    *x = f32::from_bits(nan_bits_32(signal));
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 1-D `f32` slice
/// (`set_nan_sp_1d` in `utils/private/utils_nan_sp.f90:168-192`).
#[inline]
pub fn set_nan_sp_1d(x: &mut [f32], signal: Option<bool>) {
    let val = f32::from_bits(nan_bits_32(signal));
    x.fill(val);
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 2-D `f32` array
/// (`set_nan_sp_2d` in `utils/private/utils_nan_sp.f90:195-219`).
#[inline]
pub fn set_nan_sp_2d(x: &mut [Vec<f32>], signal: Option<bool>) {
    let val = f32::from_bits(nan_bits_32(signal));
    for row in x {
        row.fill(val);
    }
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 3-D `f32` array
/// (`set_nan_sp_3d` in `utils/private/utils_nan_sp.f90:222-246`).
#[inline]
pub fn set_nan_sp_3d(x: &mut [Vec<Vec<f32>>], signal: Option<bool>) {
    let val = f32::from_bits(nan_bits_32(signal));
    for plane in x {
        for row in plane {
            row.fill(val);
        }
    }
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 4-D `f32` array
/// (`set_nan_sp_4d` in `utils/private/utils_nan_sp.f90:249-273`).
#[inline]
pub fn set_nan_sp_4d(x: &mut [Vec<Vec<Vec<f32>>>], signal: Option<bool>) {
    let val = f32::from_bits(nan_bits_32(signal));
    for cube in x {
        for plane in cube {
            for row in plane {
                row.fill(val);
            }
        }
    }
}

// ============================================================================
// Quad precision (IEEE binary128 `[lo, hi]`, `utils/private/utils_nan_qp.f90`)
// ============================================================================

/// IEEE-754 binary128 word pair `[lo, hi]` matching Fortran `real(qp)` storage
/// on little-endian targets (`ix(1), ix(2)` in `utils/private/utils_nan_qp.f90:73`).
pub type QuadBits = [u64; 2];

/// `FRAC_BITS_128_H` (`utils/private/utils_nan_qp.f90:29`).
pub const FRAC_BITS_128_H: u32 = 48;

/// `EXPN_BITS_128_H` (`utils/private/utils_nan_qp.f90:31`).
pub const EXPN_BITS_128_H: u32 = 15;

/// `QNAN_128_H` (`utils/private/utils_nan_qp.f90:33`; upstream sets bit 44
/// rather than bit 47 tested by [`is_nan_qp`], `#169`, `#1325`).
pub const QNAN_128_H: u64 = 0x7fff_1000_0000_0000;

/// `QNAN_128_L` (`utils/private/utils_nan_qp.f90:34`).
pub const QNAN_128_L: u64 = 0x0000_0000_0000_0001;

/// `SNAN_128_H` (`utils/private/utils_nan_qp.f90:35`).
pub const SNAN_128_H: u64 = 0x7fff_0000_0000_0000;

/// `SNAN_128_L` (`utils/private/utils_nan_qp.f90:36`).
pub const SNAN_128_L: u64 = 0x0000_0000_0000_0001;

const FRAC_MASK_128_H: u64 = (1_u64 << FRAC_BITS_128_H) - 1;
const EXPN_MASK_128_H: u64 = (1_u64 << EXPN_BITS_128_H) - 1;

#[inline]
const fn nan_bits_128(signal: Option<bool>) -> QuadBits {
    match signal {
        Some(false) => [QNAN_128_L, QNAN_128_H],
        Some(true) | None => [SNAN_128_L, SNAN_128_H],
    }
}

/// Inspect IEEE-754 binary128 fields to detect any `NaN`, or optionally match
/// signaling vs quiet `NaN` (`is_nan_qp` in `utils/private/utils_nan_qp.f90:67-101`).
#[must_use]
#[inline]
pub const fn is_nan_qp(x: QuadBits, signal: Option<bool>) -> bool {
    let frac_l = x[0];
    let frac_h = x[1] & FRAC_MASK_128_H;
    let expn = (x[1] >> FRAC_BITS_128_H) & EXPN_MASK_128_H;
    let is_nan = expn == EXPN_MASK_128_H && (frac_h != 0 || frac_l != 0);
    match signal {
        Some(sig) => {
            is_nan && (((frac_h >> (FRAC_BITS_128_H - 1)) & 1 == 1) != sig)
        }
        None => is_nan,
    }
}

/// Inspect IEEE-754 binary128 fields to detect `+-Inf`
/// (`is_inf_qp` in `utils/private/utils_nan_qp.f90:104-131`).
#[must_use]
#[inline]
pub const fn is_inf_qp(x: QuadBits) -> bool {
    let frac_l = x[0];
    let frac_h = x[1] & FRAC_MASK_128_H;
    let expn = (x[1] >> FRAC_BITS_128_H) & EXPN_MASK_128_H;
    expn == EXPN_MASK_128_H && frac_l == 0 && frac_h == 0
}

/// Return `true` when IEEE-754 binary128 `x` is `NaN` or `+-Inf`
/// (`is_bad_qp` in `utils/private/utils_nan_qp.f90:134-145`).
#[must_use]
#[inline]
pub const fn is_bad_qp(x: QuadBits) -> bool {
    is_nan_qp(x, None) || is_inf_qp(x)
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a scalar binary128
/// (`set_nan_qp_0d` in `utils/private/utils_nan_qp.f90:148-174`).
#[inline]
pub fn set_nan_qp_0d(x: &mut QuadBits, signal: Option<bool>) {
    *x = nan_bits_128(signal);
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 1-D binary128 slice
/// (`set_nan_qp_1d` in `utils/private/utils_nan_qp.f90:177-203`).
#[inline]
pub fn set_nan_qp_1d(x: &mut [QuadBits], signal: Option<bool>) {
    x.fill(nan_bits_128(signal));
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 2-D binary128 array
/// (`set_nan_qp_2d` in `utils/private/utils_nan_qp.f90:206-232`).
#[inline]
pub fn set_nan_qp_2d(x: &mut [Vec<QuadBits>], signal: Option<bool>) {
    let val = nan_bits_128(signal);
    for row in x {
        row.fill(val);
    }
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 3-D binary128 array
/// (`set_nan_qp_3d` in `utils/private/utils_nan_qp.f90:235-261`).
#[inline]
pub fn set_nan_qp_3d(x: &mut [Vec<Vec<QuadBits>>], signal: Option<bool>) {
    let val = nan_bits_128(signal);
    for plane in x {
        for row in plane {
            row.fill(val);
        }
    }
}

/// Assign signaling (default) or quiet `NaN` bit pattern to a 4-D binary128 array
/// (`set_nan_qp_4d` in `utils/private/utils_nan_qp.f90:264-290`).
#[inline]
pub fn set_nan_qp_4d(x: &mut [Vec<Vec<Vec<QuadBits>>>], signal: Option<bool>) {
    let val = nan_bits_128(signal);
    for cube in x {
        for plane in cube {
            for row in plane {
                row.fill(val);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_nan_dp_sp_and_qp_bit_patterns() {
        let mut x64 = 0.0_f64;
        set_nan_dp_0d(&mut x64, None);
        assert_eq!(x64.to_bits(), SNAN_64);
        assert!(is_nan_dp(x64, Some(true)));
        assert!(!is_nan_dp(x64, Some(false)));
        set_nan_dp_0d(&mut x64, Some(false));
        assert_eq!(x64.to_bits(), QNAN_64);
        assert!(is_nan_dp(x64, Some(false)));
        assert!(is_inf_dp(f64::NEG_INFINITY));
        assert!(!is_inf_dp(1.0));

        let mut v1d = vec![1.0_f64; 2];
        let mut v2d = vec![vec![1.0_f64; 2]; 2];
        let mut v3d = vec![vec![vec![1.0_f64; 2]; 2]; 2];
        let mut v4d = vec![vec![vec![vec![1.0_f64; 2]; 2]; 2]; 2];
        set_nan_dp_1d(&mut v1d, Some(false));
        set_nan_dp_2d(&mut v2d, None);
        set_nan_dp_3d(&mut v3d, Some(true));
        set_nan_dp_4d(&mut v4d, Some(false));
        assert!(v1d.iter().all(|&x| x.to_bits() == QNAN_64));
        assert_eq!(v2d[1][1].to_bits(), SNAN_64);
        assert_eq!(v3d[1][1][1].to_bits(), SNAN_64);
        assert_eq!(v4d[1][1][1][1].to_bits(), QNAN_64);

        let mut x32 = 0.0_f32;
        set_nan_sp_0d(&mut x32, None);
        assert_eq!(x32.to_bits(), SNAN_32);
        assert!(is_nan_sp(x32, Some(true)));
        assert!(is_bad_sp(x32));
        set_nan_sp_0d(&mut x32, Some(false));
        assert_eq!(x32.to_bits(), QNAN_32);
        assert!(is_nan_sp(x32, Some(false)));
        assert!(is_inf_sp(f32::INFINITY));
        assert!(!is_bad_sp(2.5));
        let mut s1 = [0.0_f32; 2];
        let mut s2 = vec![vec![0.0_f32; 2]; 2];
        let mut s3 = vec![vec![vec![0.0_f32; 2]; 2]; 2];
        let mut s4 = vec![vec![vec![vec![0.0_f32; 2]; 2]; 2]; 2];
        set_nan_sp_1d(&mut s1, None);
        set_nan_sp_2d(&mut s2, Some(false));
        set_nan_sp_3d(&mut s3, None);
        set_nan_sp_4d(&mut s4, Some(false));
        assert_eq!(s1[0].to_bits(), SNAN_32);
        assert_eq!(s2[0][1].to_bits(), QNAN_32);
        assert_eq!(s3[1][0][1].to_bits(), SNAN_32);
        assert_eq!(s4[1][1][0][1].to_bits(), QNAN_32);

        let mut q0 = [0_u64; 2];
        set_nan_qp_0d(&mut q0, None);
        assert!(is_nan_qp(q0, Some(true)));
        assert!(is_bad_qp(q0));
        set_nan_qp_0d(&mut q0, Some(false));
        assert_eq!(q0, [QNAN_128_L, QNAN_128_H]);
        // Verbatim upstream #1325: QNAN_128_H sets bit 44 while is_nan_qp tests bit 47.
        assert!(is_nan_qp(q0, None));
        assert!(!is_nan_qp(q0, Some(false)));
        assert!(is_nan_qp([QNAN_128_L, 0x7fff_8000_0000_0000], Some(false)));
        assert!(is_inf_qp([0, 0x7fff_0000_0000_0000]));
        assert!(!is_bad_qp([0, 0x3fff_0000_0000_0000]));
        let mut q1 = [[0_u64; 2]; 2];
        let mut q2 = vec![vec![[0_u64; 2]; 2]; 2];
        let mut q3 = vec![vec![vec![[0_u64; 2]; 2]; 2]; 2];
        let mut q4 = vec![vec![vec![vec![[0_u64; 2]; 2]; 2]; 2]; 2];
        set_nan_qp_1d(&mut q1, None);
        set_nan_qp_2d(&mut q2, Some(false));
        set_nan_qp_3d(&mut q3, None);
        set_nan_qp_4d(&mut q4, Some(false));
        assert_eq!(q1[1], [SNAN_128_L, SNAN_128_H]);
        assert_eq!(q2[1][0], [QNAN_128_L, QNAN_128_H]);
        assert_eq!(q3[1][1][0], [SNAN_128_L, SNAN_128_H]);
        assert_eq!(q4[1][1][1][0], [QNAN_128_L, QNAN_128_H]);
    }
}
