// SPDX-License-Identifier: GPL-3.0-or-later
//! The scalar type that kernels are written against, and its axes.
//!
//! Three axes are independent (`docs/design/spyres-engine-v030.md` §3.1):
//!
//! 1. math policy ([`MathPolicy`]): carried as `Real::Policy`;
//! 2. value type: `f64` everywhere, with double-double only as an explicit
//!    [`Accumulator`] at the few sums that need it (network `dY/dt`);
//! 3. derivative carrier ([`Carrier`]): plain values, a dense forward dual
//!    `Dual<R, N>`, or a three-cell stencil dual `Stencil<R, B>`.
//!
//! Only the plain carrier ([`Plain`]) exists so far. `Dual`, `Stencil`,
//! `Lanes` (zones in SIMD lanes) and the double-double accumulator are the
//! deliverables of prototype `P-KERN` (and `P-BURN` for the accumulator);
//! they implement these traits without changing them.

use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::policy::MathPolicy;

/// A scalar that physics kernels compute with.
///
/// Contract: arithmetic operators and the elementary functions act on the
/// primal value exactly as `f64` under `Self::Policy` does, and a carrier
/// propagates its partial derivatives by the chain rule. Kernels must not
/// branch on [`Real::val`]: they compare with [`Real::lt`] and choose with
/// [`Real::select`], so the same kernel runs on SIMD lanes and, later, maps
/// to `jax.lax.select`.
pub trait Real:
    Copy
    + Send
    + Sync
    + fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + 'static
{
    /// The math policy every elementary function routes through.
    type Policy: MathPolicy;
    /// Result of a comparison: `bool` for scalars, one flag per lane for
    /// lane types.
    type Mask: Copy;

    /// A constant with zero partial derivatives.
    fn cst(x: f64) -> Self;
    /// The primal value (lane 0 for lane types; diagnostics only).
    fn val(self) -> f64;
    /// `e^self`.
    #[must_use]
    fn exp(self) -> Self;
    /// `ln self`.
    #[must_use]
    fn ln(self) -> Self;
    /// `self^y`.
    #[must_use]
    fn pow(self, y: Self) -> Self;
    /// `sqrt(self)`.
    #[must_use]
    fn sqrt(self) -> Self;
    /// Elementwise `self < other`.
    fn lt(self, other: Self) -> Self::Mask;
    /// `a` where `mask` holds, else `b`.
    fn select(mask: Self::Mask, a: Self, b: Self) -> Self;
}

/// A derivative carrier: a [`Real`] that also holds partial derivatives.
///
/// `PARTIALS` is fixed at compile time. Composition partials are never
/// carried here; they enter kernels by explicit chain rule, so `PARTIALS`
/// does not grow with the network size.
pub trait Carrier: Real {
    /// Number of partial derivatives carried.
    const PARTIALS: usize;
    /// Partial derivative `i` (`i < PARTIALS`).
    fn partial(&self, i: usize) -> f64;
}

/// An accumulator for long sums whose rounding matters.
///
/// Plain `f64` implements it; a double-double accumulator implements it
/// for the network `dY/dt` sums where cancellation is severe.
pub trait Accumulator: Default {
    /// Adds `x`.
    fn add(&mut self, x: f64);
    /// Adds the product `a * b`.
    fn add_product(&mut self, a: f64, b: f64);
    /// The sum rounded to `f64`.
    fn value(&self) -> f64;
}

impl Accumulator for f64 {
    #[inline]
    fn add(&mut self, x: f64) {
        *self += x;
    }

    #[inline]
    fn add_product(&mut self, a: f64, b: f64) {
        *self += a * b;
    }

    #[inline]
    fn value(&self) -> f64 {
        *self
    }
}

/// A plain `f64` value computed under policy `P`, with no partials.
#[derive(Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Plain<P: MathPolicy>(pub f64, PhantomData<P>);

impl<P: MathPolicy> Plain<P> {
    /// Wraps a value.
    #[must_use]
    pub const fn new(x: f64) -> Self {
        Self(x, PhantomData)
    }
}

impl<P: MathPolicy> fmt::Debug for Plain<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Plain<{}>({:?})", P::ARITHMETIC, self.0)
    }
}

macro_rules! plain_binop {
    ($tr:ident, $method:ident, $op:tt) => {
        impl<P: MathPolicy> $tr for Plain<P> {
            type Output = Self;
            #[inline]
            fn $method(self, rhs: Self) -> Self {
                Self::new(self.0 $op rhs.0)
            }
        }
    };
}

plain_binop!(Add, add, +);
plain_binop!(Sub, sub, -);
plain_binop!(Mul, mul, *);
plain_binop!(Div, div, /);

impl<P: MathPolicy> Neg for Plain<P> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.0)
    }
}

impl<P: MathPolicy> Real for Plain<P> {
    type Policy = P;
    type Mask = bool;

    #[inline]
    fn cst(x: f64) -> Self {
        Self::new(x)
    }

    #[inline]
    fn val(self) -> f64 {
        self.0
    }

    #[inline]
    fn exp(self) -> Self {
        Self::new(P::exp(self.0))
    }

    #[inline]
    fn ln(self) -> Self {
        Self::new(P::ln(self.0))
    }

    #[inline]
    fn pow(self, y: Self) -> Self {
        Self::new(P::pow(self.0, y.0))
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self::new(P::sqrt(self.0))
    }

    #[inline]
    fn lt(self, other: Self) -> bool {
        self.0 < other.0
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

impl<P: MathPolicy> Carrier for Plain<P> {
    const PARTIALS: usize = 0;

    fn partial(&self, i: usize) -> f64 {
        panic!("Plain carries no partials; asked for partial {i}")
    }
}

#[cfg(test)]
mod tests {
    use super::{Accumulator, Plain, Real};
    use crate::policy::Exact;

    fn kernel<R: Real>(x: R) -> R {
        // A branch-free kernel: max(x, 1) * e^0.
        let one = R::cst(1.0);
        R::select(x.lt(one), one, x) * R::cst(0.0).exp()
    }

    #[test]
    fn plain_kernel_selects_without_branching_on_the_value() {
        assert_eq!(kernel(Plain::<Exact>::new(0.5)).val(), 1.0);
        assert_eq!(kernel(Plain::<Exact>::new(3.0)).val(), 3.0);
    }

    #[test]
    fn f64_accumulator_sums_products() {
        let mut acc = 0.0_f64;
        acc.add(1.0);
        acc.add_product(2.0, 3.0);
        assert_eq!(acc.value(), 7.0);
    }
}
