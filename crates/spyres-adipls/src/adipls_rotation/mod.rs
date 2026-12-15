// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the MESA 26.4.1 ADIPLS rotational-splitting routines
//! `uhx`, `rhskdbh`, `bckdbh` (`adipls/adipack.c/adipls/uhx.d.f`), `sph`,
//! `rhskdbsph`, `bckdbsph` (`sph.d.f`), `delta1`, `delta2`, `delta3` and
//! `rotker` (`rotker.c.d.f`) (`#171`, `#1301`).
//!
//! Fidelity notes for the replay pass:
//!
//! - Variables upstream declares `real` (`mass`, `rad`, `gconst`, `oms2`,
//!   `oms`, `f4`, `f4int`) are rounded to `f32`, and the expression for
//!   `oms2` is evaluated in single precision (see [`oms2_single`]).
//! - A real-constant power (`x**2.`, `x**3.`, `x**4.`, `x**6.`) is a call to
//!   glibc `pow` in the reference object (the ADIPLS makefile compiles with no
//!   `-O` flag, so gfortran does not fold `pow(x, 2.)` to `x * x`; `nm -u` and
//!   `objdump -dr` of `uhx`, `sph`, `delta1`, `delta2` and `delta3` show 5, 3,
//!   9, 5 and 6 `pow` calls, one per such site). Each goes through
//!   `spyres_math::libm_pow`. Integer powers (`dom**2`) stay `dom * dom`.
//! - `4./3.` (`delta1.d.f:86`, `delta3.d.f:132`) is a constant expression of
//!   two default `real` literals, so it is folded in single precision and
//!   widened (`1.3333334`), not `4.0_f64 / 3.0_f64`.
//! - Unit I/O (`write(77)`, `write(78)`, `del3test`, `write(idsrkr)`) is not
//!   reproduced; [`rotker`] returns the kernel record instead.
//! - `write`/`print` diagnostics are omitted.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

mod bvp;
mod delta12;
mod rotker;

pub use bvp::{bckdbh, bckdbsph, rhskdbh, rhskdbsph, sph, uhx};
pub use delta12::{delta1, delta2, Delta2State};
pub use rotker::{delta3, rotker, RotkerOutput};

use spyres_math::atan;

/// Single-precision `1.e-6` promoted to double.
pub(super) const SP_1E_6: f64 = 1.0e-6_f32 as f64;
/// `real gconst = 6.67e-11` (single-precision literal).
pub(super) const GCONST: f32 = 6.67e-11_f32;

/// `pi = 4.d0*atan(1.d0)`.
pub(super) fn pi_atan() -> f64 {
    4.0_f64 * atan(1.0_f64)
}

/// `real oms2 = gconst * mass / (rad * rad * rad)` with `mass = cs(2)/1000`
/// and `rad = cs(3)/100` stored as default `real` and the quotient evaluated
/// in single precision (`delta1.d.f:34-39`, `rotker.c.d.f:59-65`).
#[must_use]
pub fn oms2_single(cs: &[f64; 50]) -> f32 {
    let mass = (cs[1] / 1000.0_f64) as f32;
    let rad = (cs[2] / 100.0_f64) as f32;
    // `delta3.d.o` +0x137 `divss %xmm2,%xmm1`: `gconst*mass` is the
    // destination; `cs(2) = cs(3) = 0` makes `0/0` here (#1606).
    divss_x86(GCONST * mass, rad * rad * rad)
}

/// x86 SSE default NaN for single precision (`0xFFC00000`), which
/// `cvtss2sd` widens to `0xFFF8000000000000`.
pub(super) const X86_DEFAULT_NAN_F32: u32 = 0xFFC0_0000;

/// Single-precision `divss src, dst` with x86 SSE NaN rules: a NaN
/// destination wins over a NaN source (each quieted), and an invalid
/// operation gives the x86 default NaN on every host (#1606).
pub(super) fn divss_x86(dst: f32, src: f32) -> f32 {
    let r = dst / src;
    if !r.is_nan() {
        r
    } else if dst.is_nan() {
        f32::from_bits(dst.to_bits() | 0x0040_0000)
    } else if src.is_nan() {
        f32::from_bits(src.to_bits() | 0x0040_0000)
    } else {
        f32::from_bits(X86_DEFAULT_NAN_F32)
    }
}

/// Single-precision `sqrtss` with x86 SSE NaN rules: a NaN argument is
/// quieted and a negative argument gives the x86 default NaN (#1606).
pub(super) fn sqrtss_x86(x: f32) -> f32 {
    let r = x.sqrt();
    if !r.is_nan() {
        r
    } else if x.is_nan() {
        f32::from_bits(x.to_bits() | 0x0040_0000)
    } else {
        f32::from_bits(X86_DEFAULT_NAN_F32)
    }
}

#[cfg(test)]
mod tests {
    use super::delta12::{delta1_terms_x86, delta2_dom0_terms_x86};
    use super::*;

    const NAN_A: u64 = 0x7FF8_0000_0000_0001;
    const NAN_B: u64 = 0x7FF8_0000_0000_0002;

    #[test]
    fn delta1_f1_keeps_the_nan_of_the_bracket_not_the_prefactor() {
        // `delta1.d.o` +0x544: the bracket is the destination of the last
        // product, so a NaN `xi` wins over a NaN `rho` on x86.
        let (_, f1, _) = delta1_terms_x86(
            f64::from_bits(NAN_A),
            f64::from_bits(NAN_B),
            0.5,
            0.3,
            1.0,
            0.1,
            2.0,
            6.0,
        );
        assert_eq!(f1.to_bits(), NAN_B);
    }

    #[test]
    fn delta2_f2_with_nan_density_is_negated_after_the_product() {
        // `delta2.d.o` +0x5ae: `xorpd` flips the sign of the stored product,
        // so the quiet NaN carried in `rho` leaves with its sign bit set.
        let (_, f2, _, _) = delta2_dom0_terms_x86(
            f64::from_bits(NAN_A),
            0.2,
            0.5,
            0.3,
            0.1,
            0.4,
            2.0,
            6.0,
            1.5,
        );
        assert_eq!(f2.to_bits(), NAN_A | 0x8000_0000_0000_0000);
    }

    #[test]
    fn oms2_single_zero_mass_and_radius_gives_x86_default_nan_on_every_host() {
        // `cs(2) = cs(3) = 0` makes `0/0` in single precision; MESA's
        // `delta3.d.o` widens the x86 default NaN to `0xFFF8000000000000`
        // (`DN_D3A` row 0 of the gensr oracle, #1606).
        let cs = [0.0_f64; 50];
        let oms2 = oms2_single(&cs);
        assert_eq!(oms2.to_bits(), 0xFFC0_0000);
        assert_eq!(f64::from(oms2).to_bits(), 0xFFF8_0000_0000_0000);
    }

    #[test]
    fn sqrtss_x86_negative_argument_gives_x86_default_nan_on_every_host() {
        assert_eq!(sqrtss_x86(-1.0_f32).to_bits(), 0xFFC0_0000);
        assert_eq!(
            sqrtss_x86(f32::from_bits(0x7FA0_0001)).to_bits(),
            0x7FE0_0001
        );
    }
}
