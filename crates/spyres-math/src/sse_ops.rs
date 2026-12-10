// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran `max`, `min`, `+`, `-`, `*` and `/` as the MESA `26.4.1` reference build's
//! gfortran `-O2` code evaluates them with the SSE2 scalar instructions
//! `maxsd`, `minsd`, `addsd`, `subsd`, `mulsd` and `divsd` (`#1148`, `#1176`, `#1250`, `#1301`).
//!
//! Each helper takes the instruction's operands in order: `dst` is the first
//! (destination) operand and `src` the second. Intel SDM Vol. 2 (`MAXSD`,
//! `MINSD`): if either operand is a NaN, or both are zeros of either sign, the
//! source operand is returned; a source `SNaN` is forwarded unchanged. `ADDSD`
//! (Intel SDM Vol. 1, section 4.8.3.5): with a NaN operand the result is the
//! first-operand NaN if it is a NaN, else the second, quieted.
//!
//! The operand order is a property of the compiled call site: read it from the
//! reference object's disassembly and pass the variables in that order.
//! `f64::max`, `f64::min` and `f64::clamp` must not be used on the strict path
//! because they return the non-NaN operand and ignore the signed-zero rule.

#![allow(clippy::inline_always)]

const QUIET_BIT: u64 = 0x0008_0000_0000_0000;
/// The x86 SSE default NaN produced by an invalid operation.
pub(crate) const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

/// Resolves the exact x86 SSE2 NaN bit pattern out-of-line for binary ops:
/// first-operand NaN wins, else second-operand NaN (both quieted), else
/// `X86_DEFAULT_NAN` (`0xFFF8_0000_0000_0000`) for non-NaN invalid operands.
#[cold]
#[inline(never)]
fn resolve_binary_nan(dst: f64, src: f64) -> f64 {
    if dst.is_nan() {
        f64::from_bits(dst.to_bits() | QUIET_BIT)
    } else if src.is_nan() {
        f64::from_bits(src.to_bits() | QUIET_BIT)
    } else {
        f64::from_bits(X86_DEFAULT_NAN)
    }
}

/// Resolves the exact x86 SSE2 NaN bit pattern out-of-line for `sqrtsd`: a NaN
/// input is quieted, and a negative non-zero input gives `X86_DEFAULT_NAN`.
#[cold]
#[inline(never)]
fn resolve_unary_nan(x: f64) -> f64 {
    if x.is_nan() {
        f64::from_bits(x.to_bits() | QUIET_BIT)
    } else {
        f64::from_bits(X86_DEFAULT_NAN)
    }
}

/// Fortran `Max(dst, src)` compiled to `maxsd src, dst` (result in `dst`).
#[inline(always)]
#[must_use]
pub fn f_max_mesa(dst: f64, src: f64) -> f64 {
    if dst > src {
        dst
    } else {
        src
    }
}

/// Fortran `Min(dst, src)` compiled to `minsd src, dst` (result in `dst`).
#[inline(always)]
#[must_use]
pub fn f_min_mesa(dst: f64, src: f64) -> f64 {
    if dst < src {
        dst
    } else {
        src
    }
}

/// Fortran `dst + src` compiled to `addsd src, dst`: when an operand is a NaN
/// the first-operand NaN wins, else the second, with the quiet bit set.
#[inline(always)]
#[must_use]
pub fn f_add_mesa(dst: f64, src: f64) -> f64 {
    let r = dst + src;
    if r.is_nan() {
        resolve_binary_nan(dst, src)
    } else {
        r
    }
}

/// Fortran `dst - src` compiled to `subsd src, dst` (result in `dst`).
#[inline(always)]
#[must_use]
pub fn f_sub_mesa(dst: f64, src: f64) -> f64 {
    let r = dst - src;
    if r.is_nan() {
        resolve_binary_nan(dst, src)
    } else {
        r
    }
}

/// Fortran `dst * src` compiled to `mulsd src, dst` (result in `dst`).
#[inline(always)]
#[must_use]
pub fn f_mul_mesa(dst: f64, src: f64) -> f64 {
    let r = dst * src;
    if r.is_nan() {
        resolve_binary_nan(dst, src)
    } else {
        r
    }
}

/// Fortran `dst / src` compiled to `divsd src, dst` (result in `dst`).
#[inline(always)]
#[must_use]
pub fn f_div_mesa(dst: f64, src: f64) -> f64 {
    let r = dst / src;
    if r.is_nan() {
        resolve_binary_nan(dst, src)
    } else {
        r
    }
}

/// Fortran `sqrt(x)` compiled to `sqrtsd`: a NaN `x` is returned quieted, a
/// negative non-zero `x` gives the x86 default NaN, selected explicitly so
/// aarch64 matches (`#165`), and `-0.0` stays `-0.0` (IEEE-754 `squareRoot`).
#[inline(always)]
#[must_use]
pub fn f_sqrt_mesa(x: f64) -> f64 {
    let r = x.sqrt();
    if r.is_nan() {
        resolve_unary_nan(x)
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa};

    const POS: u64 = 0x7FF8_0000_0000_0000;
    const NEG: u64 = 0xFFF8_0000_0000_0000;

    #[test]
    fn f_add_mesa_matches_sse2_nan_and_signed_zero_rules() {
        let (p, n) = (f64::from_bits(POS), f64::from_bits(NEG));
        let snan = f64::from_bits(0x7FF4_0000_0000_0001);
        assert_eq!(f_add_mesa(p, n).to_bits(), POS);
        assert_eq!(f_add_mesa(n, p).to_bits(), NEG);
        assert_eq!(f_add_mesa(1.0, snan).to_bits(), 0x7FFC_0000_0000_0001);
        assert_eq!(f_add_mesa(f64::INFINITY, f64::NEG_INFINITY).to_bits(), NEG);
        assert_eq!(f_add_mesa(2.5, -1.0), 1.5);
        assert_eq!(f_add_mesa(-0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn nan_operand_rules_follow_the_destination_first() {
        let (p, n) = (f64::from_bits(POS), f64::from_bits(NEG));
        assert_eq!(f_sub_mesa(p, n).to_bits(), POS);
        assert_eq!(f_sub_mesa(n, p).to_bits(), NEG);
        assert_eq!(f_mul_mesa(1.0, n).to_bits(), NEG);
        assert_eq!(f_div_mesa(p, 2.0).to_bits(), POS);
    }

    #[test]
    fn invalid_operations_give_the_x86_default_nan() {
        assert_eq!(f_div_mesa(0.0, 0.0).to_bits(), NEG);
        assert_eq!(f_mul_mesa(0.0, f64::INFINITY).to_bits(), NEG);
        assert_eq!(f_sub_mesa(f64::INFINITY, f64::INFINITY).to_bits(), NEG);
        assert_eq!(f_mul_mesa(2.0, 3.0), 6.0);
    }

    #[test]
    fn sqrt_of_a_negative_gives_the_x86_default_nan() {
        assert_eq!(f_sqrt_mesa(-1.0).to_bits(), NEG);
        assert_eq!(f_sqrt_mesa(f64::NEG_INFINITY).to_bits(), NEG);
        assert_eq!(f_sqrt_mesa(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            f_sqrt_mesa(f64::from_bits(0x7FF4_0000_0000_0001)).to_bits(),
            0x7FFC_0000_0000_0001
        );
        assert_eq!(f_sqrt_mesa(4.0), 2.0);
    }
}
