// SPDX-License-Identifier: GPL-3.0-or-later
//! Double-double arithmetic in plain `f64` operations (no fused
//! multiply-add, which the workspace forbids outside `spyres-math`).
//!
//! A value is the unevaluated sum `hi + lo` with `|lo| <= ulp(hi) / 2`,
//! about 106 bits of precision. Used here only as the reference precision
//! of the experiment: exact solutions, exact differences, and residuals
//! evaluated without adding rounding of their own.

use std::ops::{Add, Mul, Neg, Sub};

/// A double-double number `hi + lo`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Dd {
    /// Leading part.
    pub hi: f64,
    /// Trailing part.
    pub lo: f64,
}

/// `a + b` as an exact pair (Knuth's two-sum).
#[must_use]
pub fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    Dd { hi: s, lo: err }
}

/// `a - b` as an exact pair.
#[must_use]
pub fn two_diff(a: f64, b: f64) -> Dd {
    two_sum(a, -b)
}

fn split(a: f64) -> (f64, f64) {
    // Dekker's split with 2^27 + 1.
    const SPLITTER: f64 = 134_217_729.0;
    let t = SPLITTER * a;
    let hi = t - (t - a);
    (hi, a - hi)
}

/// `a * b` as an exact pair (Dekker's product).
#[must_use]
pub fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    Dd { hi: p, lo: err }
}

impl Dd {
    /// The exact value of an `f64`.
    #[must_use]
    pub const fn from(a: f64) -> Self {
        Self { hi: a, lo: 0.0 }
    }

    /// Rounded to the nearest `f64`.
    #[must_use]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    fn renorm(hi: f64, lo: f64) -> Self {
        let s = hi + lo;
        Self {
            hi: s,
            lo: lo - (s - hi),
        }
    }

    /// Quotient by an `f64`.
    #[must_use]
    pub fn div_f64(self, b: f64) -> Self {
        let q1 = self.hi / b;
        let r = self - two_prod(q1, b);
        let q2 = r.hi / b;
        let r2 = r - two_prod(q2, b);
        let q3 = r2.hi / b;
        Self::renorm(q1, q2) + Self::from(q3)
    }

    /// Product with an `f64`.
    #[must_use]
    pub fn mul_f64(self, b: f64) -> Self {
        let p = two_prod(self.hi, b);
        Self::renorm(p.hi, p.lo + self.lo * b)
    }

    /// Absolute value.
    #[must_use]
    pub fn abs(self) -> Self {
        if self.hi < 0.0 {
            -self
        } else {
            self
        }
    }
}

impl Add for Dd {
    type Output = Dd;
    fn add(self, b: Dd) -> Dd {
        let s = two_sum(self.hi, b.hi);
        let t = two_sum(self.lo, b.lo);
        let r = Dd::renorm(s.hi, s.lo + t.hi);
        Dd::renorm(r.hi, r.lo + t.lo)
    }
}

impl Neg for Dd {
    type Output = Dd;
    fn neg(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for Dd {
    type Output = Dd;
    fn sub(self, b: Dd) -> Dd {
        self + (-b)
    }
}

impl Mul<f64> for Dd {
    type Output = Dd;
    fn mul(self, b: f64) -> Dd {
        self.mul_f64(b)
    }
}

#[cfg(test)]
mod tests {
    use super::{two_diff, two_prod, two_sum, Dd};

    fn p2(e: i32) -> f64 {
        f64::from_bits(u64::try_from(1023 + e).unwrap() << 52)
    }

    #[test]
    fn two_sum_and_two_prod_are_exact_on_known_values() {
        let s = two_sum(1.0, p2(-60));
        assert_eq!(s.hi, 1.0);
        assert_eq!(s.lo, p2(-60));
        let a = 1.0 + p2(-30);
        let p = two_prod(a, a);
        // a^2 = 1 + 2^-29 + 2^-60 exactly.
        assert_eq!(p.hi, 1.0 + p2(-29));
        assert_eq!(p.lo, p2(-60));
        assert_eq!(two_diff(3.0, 1.0).to_f64(), 2.0);
    }

    #[test]
    fn division_recovers_a_third_to_double_double_precision() {
        let t = Dd::from(1.0).div_f64(3.0);
        let back = t * 3.0 - Dd::from(1.0);
        assert!(back.to_f64().abs() < 1e-31);
    }
}
