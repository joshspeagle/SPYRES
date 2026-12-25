// SPDX-License-Identifier: GPL-3.0-or-later
//! Symbolic products for extracting the structure of the frozen `approx21`
//! right-hand side (#2228, probe).
//!
//! A [`S`] is `coef * prod(y_j) * prod(factors)`, where a factor is a
//! screened rate, `1 - rate`, or the fake Fe56 electron-capture factor.
//! Running the generated tracer (`a21_trace.rs`, the frozen statements
//! with `Quad` sums replaced by term lists) on symbolic inputs gives every
//! term of every species' `dY/dt`.

use std::ops::{AddAssign, Mul, Neg, Sub};

/// Factor kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Fac {
    /// Screened rate `r`.
    Rate(u16),
    /// `1 - rate(r)`.
    OneMinus(u16),
    /// The fake Fe56 electron-capture factor (a step in T).
    Fake,
}

const MY: usize = 6;
const MF: usize = 4;

/// A symbolic product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct S {
    /// Numerical coefficient.
    pub coef: f64,
    ny: u8,
    ys: [u8; MY],
    nf: u8,
    fs: [Fac; MF],
}

impl S {
    const ONE: Self = Self {
        coef: 1.0,
        ny: 0,
        ys: [0; MY],
        nf: 0,
        fs: [Fac::Fake; MF],
    };

    /// The abundance `y_j`.
    #[must_use]
    pub fn y(j: usize) -> Self {
        let mut s = Self::ONE;
        s.ny = 1;
        s.ys[0] = u8::try_from(j).expect("species index");
        s
    }

    /// The screened rate `r`.
    #[must_use]
    pub fn rate(r: usize) -> Self {
        Self::fac(Fac::Rate(u16::try_from(r).expect("rate index")))
    }

    /// The fake factor.
    #[must_use]
    pub fn fake() -> Self {
        Self::fac(Fac::Fake)
    }

    fn fac(f: Fac) -> Self {
        let mut s = Self::ONE;
        s.nf = 1;
        s.fs[0] = f;
        s
    }

    /// Abundance indices, sorted, with multiplicity.
    #[must_use]
    pub fn ys(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.ys[..usize::from(self.ny)]
            .iter()
            .map(|&j| usize::from(j))
            .collect();
        v.sort_unstable();
        v
    }

    /// Factors, sorted.
    #[must_use]
    pub fn facs(&self) -> Vec<Fac> {
        let mut v = self.fs[..usize::from(self.nf)].to_vec();
        v.sort();
        v
    }
}

impl From<f64> for S {
    fn from(c: f64) -> Self {
        Self {
            coef: c,
            ..Self::ONE
        }
    }
}

impl Mul for S {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let mut s = self;
        s.coef *= o.coef;
        for &j in &o.ys[..usize::from(o.ny)] {
            assert!(usize::from(s.ny) < MY, "too many abundance factors");
            s.ys[usize::from(s.ny)] = j;
            s.ny += 1;
        }
        for &f in &o.fs[..usize::from(o.nf)] {
            assert!(usize::from(s.nf) < MF, "too many rate factors");
            s.fs[usize::from(s.nf)] = f;
            s.nf += 1;
        }
        s
    }
}

impl Mul<S> for f64 {
    type Output = S;
    fn mul(self, o: S) -> S {
        S::from(self) * o
    }
}

impl Neg for S {
    type Output = Self;
    fn neg(mut self) -> Self {
        self.coef = -self.coef;
        self
    }
}

impl Sub<S> for f64 {
    type Output = S;
    fn sub(self, o: S) -> S {
        assert!(
            self == 1.0 && o.coef == 1.0 && o.ny == 0 && o.nf == 1,
            "only 1 - rate is supported"
        );
        match o.fs[0] {
            Fac::Rate(r) => S::fac(Fac::OneMinus(r)),
            f => panic!("1 - {f:?} is not supported"),
        }
    }
}

/// `a * b`.
pub fn m2(a: impl Into<S>, b: impl Into<S>) -> S {
    a.into() * b.into()
}
/// `a * b * c`.
pub fn m3(a: impl Into<S>, b: impl Into<S>, c: impl Into<S>) -> S {
    m2(a, b) * c.into()
}
/// `a * b * c * d`.
pub fn m4(
    a: impl Into<S>,
    b: impl Into<S>,
    c: impl Into<S>,
    d: impl Into<S>,
) -> S {
    m3(a, b, c) * d.into()
}
/// Five-factor product.
pub fn m5(
    a: impl Into<S>,
    b: impl Into<S>,
    c: impl Into<S>,
    d: impl Into<S>,
    e: impl Into<S>,
) -> S {
    m4(a, b, c, d) * e.into()
}
/// Six-factor product.
pub fn m6(
    a: impl Into<S>,
    b: impl Into<S>,
    c: impl Into<S>,
    d: impl Into<S>,
    e: impl Into<S>,
    f: impl Into<S>,
) -> S {
    m5(a, b, c, d, e) * f.into()
}

/// A term list standing in for a `Quad` accumulator.
#[derive(Debug, Clone, Default)]
pub struct T(Vec<S>);

impl AddAssign<S> for T {
    fn add_assign(&mut self, s: S) {
        self.0.push(s);
    }
}

impl T {
    /// The collected terms.
    #[must_use]
    pub fn done(self) -> Vec<S> {
        self.0
    }
}

/// Appends `terms` to `q`.
pub fn add_terms(q: &mut T, terms: &[S]) {
    q.0.extend_from_slice(terms);
}
