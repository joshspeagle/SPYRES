// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran `max`, `min` and `+` as the MESA `26.4.1` reference build's
//! gfortran `-O2` code evaluates them with the SSE2 scalar instructions
//! `maxsd`, `minsd` and `addsd` (`#1148`, `#1176`, `#1250`, `#1301`).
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

const QUIET_BIT: u64 = 0x0008_0000_0000_0000;

/// Fortran `Max(dst, src)` compiled to `maxsd src, dst` (result in `dst`).
#[inline]
#[must_use]
pub fn f_max_mesa(dst: f64, src: f64) -> f64 {
    if dst > src {
        dst
    } else {
        src
    }
}

/// Fortran `Min(dst, src)` compiled to `minsd src, dst` (result in `dst`).
#[inline]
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
#[inline]
#[must_use]
pub fn f_add_mesa(dst: f64, src: f64) -> f64 {
    if dst.is_nan() {
        f64::from_bits(dst.to_bits() | QUIET_BIT)
    } else if src.is_nan() {
        f64::from_bits(src.to_bits() | QUIET_BIT)
    } else {
        dst + src
    }
}
