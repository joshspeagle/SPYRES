// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic double-double (`Dd`, ~106-bit significand) and Neumaier
//! compensated summation ([`AccurateSum`]) for mass-coordinate bookkeeping
//! (`#2205`, G12 Step 2a).
//!
//! Uses Knuth's `TwoSum` and Dekker's 27-bit split `TwoProd` with NO fused
//! multiply-add and NO `unsafe` code, so every operation is bit-identical
//! across `x86_64` and `aarch64` under [`crate::Exact`].
//!
//! # Precision and domain
//! - Single-operation relative rounding error for normalized `Dd` values is
//!   `<= ~4 * 2^-106` (`~5e-32`) for `+`, `-`, `*`, `/` when intermediates
//!   stay within normal `f64` range.
//! - Multi-term sums and cancellations across `D` decades lose digits
//!   proportional to `ulp(Dd(max_term)) / |result|` rather than staying at
//!   the single-operation bound; double-double preserves full `f64` accuracy
//!   only while `D` stays well within ~15–20 decades.
//! - Dekker splitting multiplies by `2^27 + 1 = 134_217_729.0`; inputs to
//!   `TwoProd` must satisfy `|x| <= ~1e150` (with finite product) to avoid
//!   intermediate overflow. This comfortably covers CGS stellar masses and
//!   energies (`dm * e_tot ~ 1e50 erg`).

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// Dekker splitting constant `2^27 + 1`.
const SPLIT: f64 = 134_217_729.0;

/// Error-free sum assuming `|a| >= |b|`: returns `(s, e)` with `s + e == a + b`.
#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Knuth's error-free sum (no magnitude ordering required): returns `(s, e)`
/// with `s + e == a + b`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Dekker split of an `f64` into two non-overlapping 26-bit halves.
#[inline]
fn split(a: f64) -> (f64, f64) {
    let c = SPLIT * a;
    let hi = c - (c - a);
    let lo = a - hi;
    (hi, lo)
}

/// Error-free product without FMA: returns `(p, e)` with `p + e == a * b`
/// when `|a|, |b|` do not overflow `SPLIT * x` or `a * b`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// Double-double scalar representing `hi + lo` with `|lo| <= 0.5 * ulp(hi)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dd {
    /// Leading `f64` component.
    pub hi: f64,
    /// Trailing error-compensation `f64` component.
    pub lo: f64,
}

impl Dd {
    /// Exact zero `(0.0, 0.0)`.
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    /// Exact one `(1.0, 0.0)`.
    pub const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    /// Converts an `f64` losslessly into a `Dd`.
    #[inline]
    #[must_use]
    pub const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    /// Rounds the `Dd` back to the nearest `f64`.
    #[inline]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Absolute value, preserving the canonical `|lo| <= 0.5 * ulp(hi)` invariant.
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            -self
        } else {
            self
        }
    }

    /// Returns the smaller of `self` and `other`.
    #[inline]
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        if self <= other {
            self
        } else {
            other
        }
    }

    /// Returns the larger of `self` and `other`.
    #[inline]
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        if self >= other {
            self
        } else {
            other
        }
    }

    /// Normalizes `(hi, lo)` so `|lo| <= 0.5 * ulp(hi)`.
    #[inline]
    fn norm(hi: f64, lo: f64) -> Self {
        let (h, l) = quick_two_sum(hi, lo);
        Self { hi: h, lo: l }
    }
}

impl From<f64> for Dd {
    #[inline]
    fn from(x: f64) -> Self {
        Self::from_f64(x)
    }
}

impl PartialOrd for Dd {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.hi.partial_cmp(&other.hi) {
            Some(Ordering::Equal) => self.lo.partial_cmp(&other.lo),
            ord => ord,
        }
    }
}

impl Neg for Dd {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for Dd {
    type Output = Self;

    /// Accurate double-double addition (Hida, Li & Bailey 2001).
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (s1, s2) = two_sum(self.hi, rhs.hi);
        let (t1, t2) = two_sum(self.lo, rhs.lo);
        let c = s2 + t1;
        let (vh, vl) = quick_two_sum(s1, c);
        let w = t2 + vl;
        Self::norm(vh, w)
    }
}

impl Add<f64> for Dd {
    type Output = Self;

    #[inline]
    fn add(self, rhs: f64) -> Self {
        let (s1, s2) = two_sum(self.hi, rhs);
        Self::norm(s1, s2 + self.lo)
    }
}

impl Sub for Dd {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Sub<f64> for Dd {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: f64) -> Self {
        self + (-rhs)
    }
}

impl Mul for Dd {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let (p1, mut p2) = two_prod(self.hi, rhs.hi);
        p2 += self.hi * rhs.lo + self.lo * rhs.hi;
        Self::norm(p1, p2)
    }
}

impl Mul<f64> for Dd {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        let (p1, mut p2) = two_prod(self.hi, rhs);
        p2 += self.lo * rhs;
        Self::norm(p1, p2)
    }
}

impl Div for Dd {
    type Output = Self;

    /// Three-term long-division quotient (~106-bit accuracy).
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if rhs.hi == 0.0 && rhs.lo == 0.0 {
            return Self::from_f64(self.hi / rhs.hi);
        }
        let q1 = self.hi / rhs.hi;
        let r = self - rhs * Self::from_f64(q1);
        let q2 = r.hi / rhs.hi;
        let r = r - rhs * Self::from_f64(q2);
        let q3 = r.hi / rhs.hi;
        Self::norm(q1, q2) + Self::from_f64(q3)
    }
}

impl Div<f64> for Dd {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        self / Self::from_f64(rhs)
    }
}

impl AddAssign for Dd {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Dd {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

/// Neumaier compensated accumulator over [`Dd`], analogous to frozen
/// `spyres_num::AccurateReal` (`num/public/accurate_sum.f90`).
///
/// Accumulates the error term before adding the prior compensator
/// (`(a - provisional) + b + compensator`), avoiding compensator loss when
/// large terms cancel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AccurateSum {
    /// Running sum.
    pub sum: Dd,
    /// Accumulated rounding error.
    pub compensator: Dd,
}

impl AccurateSum {
    /// Zero sum and zero compensator.
    pub const ZERO: Self = Self {
        sum: Dd::ZERO,
        compensator: Dd::ZERO,
    };

    /// Initializes the accumulator from a [`Dd`] with zero compensator.
    #[inline]
    #[must_use]
    pub const fn from_dd(value: Dd) -> Self {
        Self {
            sum: value,
            compensator: Dd::ZERO,
        }
    }

    /// Initializes the accumulator from an `f64` with zero compensator.
    #[inline]
    #[must_use]
    pub const fn from_f64(value: f64) -> Self {
        Self::from_dd(Dd::from_f64(value))
    }

    /// Returns `sum + compensator`.
    #[inline]
    #[must_use]
    pub fn value(self) -> Dd {
        self.sum + self.compensator
    }

    /// Returns `op1 - self` (`sub_accurate_real_num_rev`,
    /// `accurate_sum.f90:275-283`).
    #[inline]
    #[must_use]
    pub fn rsub(self, op1: Dd) -> Self {
        let provisional = op1 - self.sum;
        let compensator = if op1.abs() >= self.sum.abs() {
            ((op1 - provisional) - self.sum) - self.compensator
        } else {
            ((-self.sum - provisional) + op1) - self.compensator
        };
        Self {
            sum: provisional,
            compensator,
        }
    }
}

impl Add<Dd> for AccurateSum {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Dd) -> Self {
        let provisional = self.sum + rhs;
        let compensator = if self.sum.abs() >= rhs.abs() {
            ((self.sum - provisional) + rhs) + self.compensator
        } else {
            ((rhs - provisional) + self.sum) + self.compensator
        };
        Self {
            sum: provisional,
            compensator,
        }
    }
}

impl Add<f64> for AccurateSum {
    type Output = Self;

    #[inline]
    fn add(self, rhs: f64) -> Self {
        self + Dd::from_f64(rhs)
    }
}

impl Sub<Dd> for AccurateSum {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Dd) -> Self {
        let provisional = self.sum - rhs;
        let compensator = if self.sum.abs() >= rhs.abs() {
            ((self.sum - provisional) - rhs) + self.compensator
        } else {
            ((-rhs - provisional) + self.sum) + self.compensator
        };
        Self {
            sum: provisional,
            compensator,
        }
    }
}

impl Sub<f64> for AccurateSum {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: f64) -> Self {
        self - Dd::from_f64(rhs)
    }
}

impl AddAssign<Dd> for AccurateSum {
    #[inline]
    fn add_assign(&mut self, rhs: Dd) {
        *self = *self + rhs;
    }
}

impl SubAssign<Dd> for AccurateSum {
    #[inline]
    fn sub_assign(&mut self, rhs: Dd) {
        *self = *self - rhs;
    }
}
