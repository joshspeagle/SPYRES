// SPDX-License-Identifier: LGPL-2.1-or-later
//! Deterministic transcription of the GNU C Library 2.39 `log` and `log10`
//! that the MESA `26.4.1` reference build calls at its `math_lib` bypass sites
//! (`#198`), with `exp`, `pow` and `hypot` in submodules, `sin`, `cos`,
//! `tan`, `atan` and `atan2` in the `trig` submodule, and `sincos`, `log1p`,
//! `clog`, `cexp` and `cpow` in the `complex` submodule (`#1301`), and
//! `tgamma` (with the `lgamma_r`, `exp2` and `expm1` it calls) in the `gamma`
//! submodule (`#170`).
//!
//! This file transcribes code from the GNU C Library, Copyright (C) 1993-2024
//! Free Software Foundation, Inc., which is free software licensed under the
//! GNU Lesser General Public License, version 2.1 or (at your option) any later
//! version. The transcription keeps that licence. Sources: glibc tag
//! `glibc-2.39` (commit `ef321e23c20eebc6d6fb4044425c00e6df27b05f`), listed
//! with their SHA-256 in
//! `crates/spyres-math/tests/data/glibc_2_39/SOURCES.tsv`.
//!
//! # Which glibc code this is
//!
//! The reference build runs on `x86_64` Linux with glibc 2.39, on a CPU with
//! FMA and AVX2. There glibc's `ifunc` resolver
//! (`sysdeps/x86_64/fpu/multiarch/ifunc-avx-fma4.h:27-43`, used by
//! `sysdeps/x86_64/fpu/multiarch/e_log.c:24-29`) selects `__log_fma`: the
//! table-based `sysdeps/ieee754/dbl-64/e_log.c:46-132` compiled with
//! `-mfma -mavx2` (`sysdeps/x86_64/fpu/multiarch/Makefile:50`). GCC contracts
//! most `a * b + c` patterns of that source into `vfmadd` instructions, so the
//! rounding sequence is the compiled one, not the C source read literally.
//! [`log`] follows the instruction sequence of `__log_fma` in the reference
//! host's `libm.so.6` (Ubuntu `2.39-0ubuntu8.8`), one Rust operation per
//! instruction; each fused step is `f64::mul_add`, which rounds once on
//! every target, so the result is the same on `x86_64` and `aarch64`.
//!
//! `log10` (`sysdeps/ieee754/dbl-64/e_log10.c:57-89`) has no FMA variant: it is
//! compiled for baseline `x86_64` (no contraction) and calls the selected
//! `__ieee754_log`, which is `__log_fma` above.
//!
//! NaN results reproduce the `x86_64` SSE bit patterns of the reference build
//! (the default NaN `0xFFF8_0000_0000_0000` for `(x - x) / (x - x)` on a
//! non-NaN `x`, and the quieted input NaN otherwise), built from bits rather
//! than by arithmetic so that they too are machine-independent.

mod complex;
mod exp_pow;
mod flt32;
mod gamma;
mod hypot;
mod trig;
mod x87;

pub use complex::{cexp, clog, cpow, log1p, sincos};
pub use exp_pow::{exp, pow};
pub use flt32::{atanf, expf, logf};
pub use gamma::tgamma;
pub use hypot::hypot;
pub use trig::{atan, atan2, cos, sin, tan};

use crate::fast_ops::fused_mul_add;
use crate::glibc_log_data::{LN2HI, LN2LO, POLY, POLY1, TAB};

/// `LOG_TABLE_BITS` (`sysdeps/ieee754/dbl-64/math_config.h:211`).
const LOG_TABLE_BITS: u32 = 7;
/// `OFF` (`sysdeps/ieee754/dbl-64/e_log.c:33`).
const OFF: u64 = 0x3fe6_0000_0000_0000;
/// `LO = asuint64(1.0 - 0x1p-4)` (`sysdeps/ieee754/dbl-64/e_log.c:59`).
const LO: u64 = 0x3fee_0000_0000_0000;
/// `HI = asuint64(1.0 + 0x1.09p-4)` (`sysdeps/ieee754/dbl-64/e_log.c:60`).
const HI: u64 = 0x3ff1_0900_0000_0000;
/// `0x1p27` (`sysdeps/ieee754/dbl-64/e_log.c:74`).
const TWO27: f64 = 134_217_728.0;
/// `0x1p52` (`sysdeps/ieee754/dbl-64/e_log.c:95`).
const TWO52: f64 = 4_503_599_627_370_496.0;
/// `two54` (`sysdeps/ieee754/dbl-64/e_log10.c:52`).
const TWO54: f64 = 18_014_398_509_481_984.0;
/// `ivln10` (`sysdeps/ieee754/dbl-64/e_log10.c:53`).
const IVLN10: f64 = f64::from_bits(0x3fdb_cb7b_1526_e50e);
/// `log10_2hi` (`sysdeps/ieee754/dbl-64/e_log10.c:54`).
const LOG10_2HI: f64 = f64::from_bits(0x3fd3_4413_509f_6000);
/// `log10_2lo` (`sysdeps/ieee754/dbl-64/e_log10.c:55`).
const LOG10_2LO: f64 = f64::from_bits(0x3d59_fef3_11f1_2b36);
/// Quiet bit of an IEEE-754 binary64 NaN.
const QUIET_BIT: u64 = 0x0008_0000_0000_0000;
/// The `x86_64` SSE default NaN, produced by `0.0 / 0.0` and `inf - inf`.
const X86_DEFAULT_NAN: u64 = 0xfff8_0000_0000_0000;

/// `x + x`, `x - x` and `(x - x) / (x - x)` on a NaN `x` in SSE arithmetic:
/// the input NaN with its quiet bit set.
#[inline]
fn quieted(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | QUIET_BIT)
}

/// `__math_invalid(x) = (x - x) / (x - x)`
/// (`sysdeps/ieee754/dbl-64/math_err.c:79-84`) as evaluated by SSE2.
#[inline]
fn math_invalid(x: f64) -> f64 {
    if x.is_nan() {
        quieted(x)
    } else {
        f64::from_bits(X86_DEFAULT_NAN)
    }
}

#[inline]
fn poly(i: usize) -> f64 {
    f64::from_bits(POLY[i])
}

#[inline]
fn poly1(i: usize) -> f64 {
    f64::from_bits(POLY1[i])
}

/// Natural logarithm exactly as glibc 2.39's `log` returns it on `x86_64`
/// with FMA and AVX2 (`__log_fma`, `sysdeps/ieee754/dbl-64/e_log.c:46-132`,
/// behind the `log@@GLIBC_2.29` wrapper `math/w_log_template.c:29-42`, which
/// only sets `errno`).
///
/// Not correctly rounded: glibc bounds the error by about 0.52 ULP, and on
/// 3,493 of the 10,000,000 seeded test inputs (about 1 in 1,000 of the inputs
/// near one) the result is the other neighbour of the exact value (for
/// example `log(0x3FEC87B2E8D21E1B)` is
/// `0xBFBD62091D70B7D8`, where the correctly rounded value ends in `D9`).
///
/// Special cases: `log(1) = +0`, `log(±0) = -inf`, `log(+inf) = +inf`,
/// `log(x < 0) = log(-inf) =` NaN `0xFFF8_0000_0000_0000`, and a NaN input is
/// returned quieted.
#[must_use]
// Variable names follow glibc's source (`x`, `r`, `k`, `z`, `w`, `y`).
#[allow(clippy::many_single_char_names)]
pub fn log(x: f64) -> f64 {
    let mut ix = x.to_bits();
    // `top16(x)` (`sysdeps/ieee754/dbl-64/e_log.c:37-41`); the shift leaves
    // 16 bits.
    #[allow(clippy::cast_possible_truncation)]
    let top = (ix >> 48) as u32;

    if ix.wrapping_sub(LO) < HI - LO {
        // Close to 1.0 (`sysdeps/ieee754/dbl-64/e_log.c:61-84`).
        if ix == 1.0_f64.to_bits() {
            return 0.0;
        }
        let r = x - 1.0;
        let r2 = r * r;
        let r3 = r * r2;
        // `y = r3 * (B1 + r B2 + r2 B3 + r3 (B4 + r B5 + r2 B6
        //      + r3 (B7 + r B8 + r2 B9 + r3 B10)))` (`:70-72`), as contracted.
        let p1 =
            fused_mul_add(r2, poly1(3), fused_mul_add(r, poly1(2), poly1(1)));
        let p2 =
            fused_mul_add(r2, poly1(6), fused_mul_add(r, poly1(5), poly1(4)));
        let p3 = fused_mul_add(
            r3,
            poly1(10),
            fused_mul_add(r2, poly1(9), fused_mul_add(r, poly1(8), poly1(7))),
        );
        let q = fused_mul_add(fused_mul_add(p3, r3, p2), r3, p1);
        // `w = r * 0x1p27; rhi = r + w - w` (`:74-75`): both the add and the
        // subtract absorb the product.
        let t = fused_mul_add(r, TWO27, r);
        let rhi = fused_mul_add(-TWO27, r, t);
        let rlo = r - rhi;
        // `w = rhi * rhi * B[0]; hi = r + w; lo = r - hi + w` (`:77-79`).
        let rhi2 = rhi * rhi;
        let hi = fused_mul_add(rhi2, poly1(0), r);
        let lo = fused_mul_add(rhi2, poly1(0), r - hi);
        // `lo += B[0] * rlo * (rhi + r)` (`:80`).
        let lo = fused_mul_add(poly1(0) * rlo, r + rhi, lo);
        // `y += lo; y += hi` (`:81-82`), the first absorbing `r3 * (...)`.
        let y = fused_mul_add(q, r3, lo);
        return hi + y;
    }

    if top.wrapping_sub(0x0010) >= 0x7ff0 - 0x0010 {
        // `x < 0x1p-1022` or inf or nan
        // (`sysdeps/ieee754/dbl-64/e_log.c:85-97`).
        if ix << 1 == 0 {
            // `__math_divzero(1)` (`sysdeps/ieee754/dbl-64/math_err.c:72-77`).
            return f64::NEG_INFINITY;
        }
        if ix == f64::INFINITY.to_bits() {
            return x;
        }
        if (top & 0x8000) != 0 || (top & 0x7ff0) == 0x7ff0 {
            return math_invalid(x);
        }
        // Subnormal: normalize (`:95-96`).
        ix = (x * TWO52).to_bits();
        ix = ix.wrapping_sub(52_u64 << 52);
    }

    // `sysdeps/ieee754/dbl-64/e_log.c:102-108`.
    let tmp = ix.wrapping_sub(OFF);
    #[allow(clippy::cast_possible_truncation)]
    let i = ((tmp >> (52 - LOG_TABLE_BITS)) % (1 << LOG_TABLE_BITS)) as usize;
    // Arithmetic shift of the reinterpreted bits; `|k| <= 1075`.
    #[allow(clippy::cast_possible_wrap)]
    let k = (tmp as i64) >> 52;
    let iz = ix.wrapping_sub(tmp & (0xfff_u64 << 52));
    let invc = f64::from_bits(TAB[i][0]);
    let logc = f64::from_bits(TAB[i][1]);
    let z = f64::from_bits(iz);

    // `r = __builtin_fma(z, invc, -1.0)` (`:114`).
    let r = fused_mul_add(z, invc, -1.0);
    // `kd = (double_t) k` (`:119`), exact.
    #[allow(clippy::cast_precision_loss)]
    let kd = k as f64;

    // `w = kd * Ln2hi + logc; hi = w + r; lo = w - hi + r + kd * Ln2lo`
    // (`:122-124`), as contracted.
    let w = fused_mul_add(kd, f64::from_bits(LN2HI), logc);
    let hi = r + w;
    let lo = fused_mul_add(kd, f64::from_bits(LN2LO), (w - hi) + r);

    // `y = lo + r2 * A[0] + r * r2 * (A[1] + r * A[2] + r2 * (A[3] + r * A[4]))
    //      + hi` (`:127-130`), as contracted.
    let r2 = r * r;
    let r3 = r * r2;
    let pa = fused_mul_add(r, poly(2), poly(1));
    let pb = fused_mul_add(r, poly(4), poly(3));
    let p = fused_mul_add(pb, r2, pa);
    let lo = fused_mul_add(r2, poly(0), lo);
    let y = fused_mul_add(r3, p, lo);
    y + hi
}

/// Base-10 logarithm exactly as glibc 2.39's `log10` returns it on `x86_64`
/// with FMA and AVX2: the SVID-compatible wrapper `log10@@GLIBC_2.2.5`
/// (`math/w_log10_compat.c:25-47`) around `__ieee754_log10`
/// (`sysdeps/ieee754/dbl-64/e_log10.c:57-89`), which calls [`log`].
///
/// Special cases: `log10(±0) = -inf` (`sysdeps/ieee754/k_standard.c:427-445`),
/// `log10(x < 0) = log10(-inf) =` NaN `0x7FF8_0000_0000_0000`
/// (`sysdeps/ieee754/k_standard.c:446-464`, `retval = NAN`),
/// `log10(+inf) = +inf`, and a NaN input is returned quieted.
#[must_use]
// Variable names follow glibc's source (`x`, `y`, `z`, `k`, `i`).
#[allow(clippy::many_single_char_names)]
pub fn log10(x: f64) -> f64 {
    // Wrapper (`math/w_log10_compat.c:30-44`): `islessequal(x, 0.0)` is false
    // for a NaN, which goes on to `__ieee754_log10`.
    if x <= 0.0 {
        return if x == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::from_bits(0x7ff8_0000_0000_0000)
        };
    }
    let mut x = x;
    // `EXTRACT_WORDS64(hx, x)` (`sysdeps/ieee754/dbl-64/e_log10.c:64`).
    #[allow(clippy::cast_possible_wrap)]
    let mut hx = x.to_bits() as i64;
    let mut k: i64 = 0;
    if hx < 0x0010_0000_0000_0000 {
        // `:67-76`; zero and negative finite values were handled by the
        // wrapper, so only a negative NaN or a positive subnormal is left.
        if hx < 0 {
            return math_invalid(x);
        }
        k -= 54;
        x *= TWO54;
        #[allow(clippy::cast_possible_wrap)]
        {
            hx = x.to_bits() as i64;
        }
    }
    if hx >= 0x7ff0_0000_0000_0000 {
        // `return x + x` (`:78-79`): `+inf` or the quieted NaN.
        return if x.is_nan() { quieted(x) } else { x };
    }
    // `:80-86`.
    k += (hx >> 52) - 1023;
    let i = i64::from(k < 0);
    hx = (hx & 0x000f_ffff_ffff_ffff) | ((0x3ff - i) << 52);
    #[allow(clippy::cast_precision_loss)]
    let y = (k + i) as f64;
    #[allow(clippy::cast_sign_loss)]
    let xr = f64::from_bits(hx as u64);
    // `z = y * log10_2lo + ivln10 * __ieee754_log(x); return z + y * log10_2hi`
    // (`:87-88`), with no contraction.
    let z = y * LOG10_2LO + IVLN10 * log(xr);
    z + y * LOG10_2HI
}
