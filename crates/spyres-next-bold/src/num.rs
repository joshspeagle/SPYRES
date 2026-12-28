// SPDX-License-Identifier: GPL-3.0-or-later
//! One formula, two uses: plain numbers for a residual, numbers that carry
//! their partials for a matrix.

use spyres_next_num::{Exact, MathPolicy};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Partials carried by [`Dual`]: `ln P, ln T, u, w, l`, hydrogen for
/// helium, a metal for helium.
pub const ND: usize = 7;

/// What a point formula needs from its numbers.
pub trait Num:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// A constant.
    fn c(v: f64) -> Self;
    /// The value.
    fn v(self) -> f64;
    /// Exponential.
    #[must_use]
    fn exp(self) -> Self;
    /// Square root.
    #[must_use]
    fn sqrt(self) -> Self;
}

impl Num for f64 {
    fn c(v: f64) -> Self {
        v
    }
    fn v(self) -> f64 {
        self
    }
    fn exp(self) -> Self {
        Exact::exp(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
}

/// A value with its partials in the point variables.
#[derive(Debug, Clone, Copy)]
pub struct Dual {
    /// Value.
    pub v: f64,
    /// Partials.
    pub d: [f64; ND],
}

impl Dual {
    /// The `i`-th point variable at value `v`.
    #[must_use]
    pub fn var(v: f64, i: usize) -> Self {
        let mut d = [0.0; ND];
        d[i] = 1.0;
        Self { v, d }
    }
    fn map(self, v: f64, f: f64) -> Self {
        Self {
            v,
            d: self.d.map(|x| x * f),
        }
    }
    fn join(self, o: Self, v: f64, f: f64, g: f64) -> Self {
        let mut d = [0.0; ND];
        for ((x, a), b) in d.iter_mut().zip(self.d).zip(o.d) {
            *x = a * f + b * g;
        }
        Self { v, d }
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        self.join(o, self.v + o.v, 1.0, 1.0)
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self.join(o, self.v - o.v, 1.0, -1.0)
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.join(o, self.v * o.v, o.v, self.v)
    }
}
impl Div for Dual {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let q = self.v / o.v;
        self.join(o, q, 1.0 / o.v, -q / o.v)
    }
}
impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        self.map(-self.v, -1.0)
    }
}
impl Num for Dual {
    fn c(v: f64) -> Self {
        Self { v, d: [0.0; ND] }
    }
    fn v(self) -> f64 {
        self.v
    }
    fn exp(self) -> Self {
        let e = Exact::exp(self.v);
        self.map(e, e)
    }
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.map(s, 0.5 / s)
    }
}
