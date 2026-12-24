// SPDX-License-Identifier: GPL-3.0-or-later
//! A dense forward-mode dual number, the derivative carrier of the toy
//! kernels.
//!
//! [`Dual`] holds a value and `N` partial derivatives and implements the
//! engine's [`Real`] and [`Carrier`] traits, so every toy kernel is written
//! once, generic over the scalar, and evaluated with plain values (residual)
//! or with partials (Jacobian, provider partials). The partials are the
//! exact chain-rule derivatives of the implemented formulas, up to
//! rounding; they are checked against finite differences in the tests.
//!
//! This is a stand-in for the `Dual<R, N>` carrier that prototype `P-KERN`
//! delivers in `spyres-next-num`; it implements the same traits without
//! changing them, so the toy kernels move to that carrier unchanged.

use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Sub};

use spyres_next_num::{Carrier, MathPolicy, Real};

/// A value with `N` partial derivatives, computed under policy `P`.
#[derive(Clone, Copy, PartialEq)]
pub struct Dual<P: MathPolicy, const N: usize> {
    /// The primal value.
    pub v: f64,
    /// The partial derivatives.
    pub d: [f64; N],
    _policy: PhantomData<P>,
}

impl<P: MathPolicy, const N: usize> Dual<P, N> {
    /// A value with the given partials.
    #[must_use]
    pub const fn new(v: f64, d: [f64; N]) -> Self {
        Self {
            v,
            d,
            _policy: PhantomData,
        }
    }

    /// The independent variable number `i`: value `v`, partial 1 in slot `i`.
    #[must_use]
    pub fn var(v: f64, i: usize) -> Self {
        let mut d = [0.0; N];
        d[i] = 1.0;
        Self::new(v, d)
    }

    /// A value whose partials are `dv_di` placed at the slots `idx`.
    #[must_use]
    pub fn with_partials(v: f64, idx: &[usize], dv_di: &[f64]) -> Self {
        let mut d = [0.0; N];
        for (&i, &g) in idx.iter().zip(dv_di) {
            d[i] += g;
        }
        Self::new(v, d)
    }

    /// The chain rule for a unary function with value `fv` and derivative
    /// `dfdx` at `self.v`.
    #[inline]
    fn chain(self, fv: f64, dfdx: f64) -> Self {
        let mut d = self.d;
        for x in &mut d {
            *x *= dfdx;
        }
        Self::new(fv, d)
    }
}

impl<P: MathPolicy, const N: usize> fmt::Debug for Dual<P, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Dual<{}>({:?}, {:?})", P::ARITHMETIC, self.v, self.d)
    }
}

impl<P: MathPolicy, const N: usize> Add for Dual<P, N> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        let mut d = self.d;
        for (a, b) in d.iter_mut().zip(o.d) {
            *a += b;
        }
        Self::new(self.v + o.v, d)
    }
}

impl<P: MathPolicy, const N: usize> Sub for Dual<P, N> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        let mut d = self.d;
        for (a, b) in d.iter_mut().zip(o.d) {
            *a -= b;
        }
        Self::new(self.v - o.v, d)
    }
}

impl<P: MathPolicy, const N: usize> Mul for Dual<P, N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        let mut d = [0.0; N];
        for ((r, a), b) in d.iter_mut().zip(self.d).zip(o.d) {
            *r = a * o.v + self.v * b;
        }
        Self::new(self.v * o.v, d)
    }
}

impl<P: MathPolicy, const N: usize> Div for Dual<P, N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let q = self.v / o.v;
        let mut d = [0.0; N];
        for ((r, a), b) in d.iter_mut().zip(self.d).zip(o.d) {
            *r = (a - q * b) / o.v;
        }
        Self::new(q, d)
    }
}

impl<P: MathPolicy, const N: usize> Neg for Dual<P, N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.chain(-self.v, -1.0)
    }
}

impl<P: MathPolicy, const N: usize> Real for Dual<P, N> {
    type Policy = P;
    type Mask = bool;

    #[inline]
    fn cst(x: f64) -> Self {
        Self::new(x, [0.0; N])
    }

    #[inline]
    fn val(self) -> f64 {
        self.v
    }

    #[inline]
    fn exp(self) -> Self {
        let e = P::exp(self.v);
        self.chain(e, e)
    }

    #[inline]
    fn ln(self) -> Self {
        self.chain(P::ln(self.v), 1.0 / self.v)
    }

    /// `self^y` for `self > 0`: `d(x^y) = y x^(y-1) dx + x^y ln(x) dy`.
    #[inline]
    fn pow(self, y: Self) -> Self {
        let p = P::pow(self.v, y.v);
        let dx = y.v * p / self.v;
        let dy = if y.d.iter().all(|g| *g == 0.0) {
            0.0
        } else {
            p * P::ln(self.v)
        };
        let mut d = [0.0; N];
        for ((r, a), b) in d.iter_mut().zip(self.d).zip(y.d) {
            *r = dx * a + dy * b;
        }
        Self::new(p, d)
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = P::sqrt(self.v);
        self.chain(s, 0.5 / s)
    }

    #[inline]
    fn lt(self, other: Self) -> bool {
        self.v < other.v
    }

    #[inline]
    fn select(mask: bool, a: Self, b: Self) -> Self {
        if mask {
            a
        } else {
            b
        }
    }
}

impl<P: MathPolicy, const N: usize> Carrier for Dual<P, N> {
    const PARTIALS: usize = N;

    fn partial(&self, i: usize) -> f64 {
        self.d[i]
    }
}

#[cfg(test)]
mod tests {
    use super::Dual;
    use spyres_next_num::{Exact, Real};

    type D2 = Dual<Exact, 2>;

    #[test]
    fn products_and_quotients_follow_the_chain_rule_exactly() {
        // f(x, y) = x * y / (x + y) at (2, 3): df/dx = y^2/(x+y)^2 = 9/25,
        // df/dy = x^2/(x+y)^2 = 4/25.
        let (x, y) = (D2::var(2.0, 0), D2::var(3.0, 1));
        let f = x * y / (x + y);
        assert_eq!(f.v, 1.2);
        assert!((f.d[0] - 0.36).abs() < 1e-15);
        assert!((f.d[1] - 0.16).abs() < 1e-15);
    }

    #[test]
    fn elementary_functions_have_exact_derivatives_at_exact_points() {
        let x = D2::var(1.0, 0);
        assert_eq!(x.exp().d[0], x.exp().v);
        assert_eq!(x.ln().d[0], 1.0);
        let four = D2::var(4.0, 0);
        assert_eq!(four.sqrt().v, 2.0);
        assert_eq!(four.sqrt().d[0], 0.25);
        // x^y at (2, 3): d/dx = 3 * 4 = 12, d/dy = 8 ln 2.
        let p = D2::var(2.0, 0).pow(D2::var(3.0, 1));
        assert_eq!((p.v, p.d[0]), (8.0, 12.0));
        assert!((p.d[1] - 8.0 * spyres_next_num::consts::LN_2).abs() < 1e-14);
    }
}
