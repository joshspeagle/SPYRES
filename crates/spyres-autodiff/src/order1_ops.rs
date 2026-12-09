// SPDX-License-Identifier: GPL-3.0-or-later
//! Arithmetic and comparison operator trait implementations for [`DualOrder1`].
//!
//! Relational comparisons (`PartialEq`, `PartialOrd`) compare the primal value
//! `val`, matching MESA's `auto_diff` operator overloads where control-flow
//! branches depend solely on the primal physical state. Arithmetic operators
//! (`Neg`, `Add`, `Sub`, `Mul`, `Div`) propagate exact first-order partial
//! derivatives for both dual-dual and dual-scalar operands.

use core::array;
use core::cmp::Ordering;
use core::ops::{Add, Div, Mul, Neg, Sub};

use spyres_math::{f_add_mesa, f_sub_mesa, pow2, powm1};

use crate::order1::DualOrder1;
use crate::support::{f_mul_mesa, f_neg_bits};

/// Default initialization produces the zero constant with zero partials.
impl<const N: usize> Default for DualOrder1<N> {
    fn default() -> Self {
        Self::constant(0.0)
    }
}

/// Convert a scalar `f64` constant into a [`DualOrder1`] with zero partials.
impl<const N: usize> From<f64> for DualOrder1<N> {
    fn from(val: f64) -> Self {
        Self::constant(val)
    }
}

/// Primal-value equality comparison between two [`DualOrder1`] instances.
impl<const N: usize> PartialEq for DualOrder1<N> {
    #[allow(clippy::float_cmp)]
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}

/// Primal-value equality comparison against an `f64` scalar.
impl<const N: usize> PartialEq<f64> for DualOrder1<N> {
    #[allow(clippy::float_cmp)]
    fn eq(&self, other: &f64) -> bool {
        self.val == *other
    }
}

/// Primal-value ordering comparison between two [`DualOrder1`] instances.
impl<const N: usize> PartialOrd for DualOrder1<N> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.val.partial_cmp(&other.val)
    }
}

/// Primal-value ordering comparison against an `f64` scalar.
impl<const N: usize> PartialOrd<f64> for DualOrder1<N> {
    fn partial_cmp(&self, other: &f64) -> Option<Ordering> {
        self.val.partial_cmp(other)
    }
}

/// Unary negation $-x$ negating both `val` and all partial derivatives `d1`
/// (`auto_diff_real_1var_order1_module.f90:650-655`).
impl<const N: usize> Neg for DualOrder1<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            val: -self.val,
            d1: array::from_fn(|i| -self.d1[i]),
        }
    }
}

/// Dual-dual addition $x + y$ summing primal values and gradients.
impl<const N: usize> Add for DualOrder1<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        let val = self.val + rhs.val;
        let mut nan_acc = val;
        let mut d1 = [0.0; N];
        for ((slot, &dx), &dy) in d1.iter_mut().zip(&self.d1).zip(&rhs.d1) {
            let v = dx + dy;
            *slot = v;
            nan_acc += v;
        }
        if nan_acc.is_nan() {
            return add_dual_nan(self, rhs);
        }
        Self { val, d1 }
    }
}

#[cold]
#[inline(never)]
fn add_dual_nan<const N: usize>(
    lhs: DualOrder1<N>,
    rhs: DualOrder1<N>,
) -> DualOrder1<N> {
    lhs.make_binary_operator(rhs, f_add_mesa(lhs.val, rhs.val), 1.0, 1.0)
}

/// Dual-scalar addition $x + c$ shifting `val` while preserving `d1`.
impl<const N: usize> Add<f64> for DualOrder1<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self::Output {
        Self {
            val: f_add_mesa(self.val, rhs),
            d1: self.d1,
        }
    }
}

/// Scalar-dual addition $c + x$ shifting `val` while preserving `d1`.
impl<const N: usize> Add<DualOrder1<N>> for f64 {
    type Output = DualOrder1<N>;
    #[inline]
    fn add(self, rhs: DualOrder1<N>) -> Self::Output {
        rhs + self
    }
}

/// Dual-dual subtraction $x - y$ subtracting primal values and gradients.
impl<const N: usize> Sub for DualOrder1<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        let val = self.val - rhs.val;
        let mut nan_acc = val;
        let mut d1 = [0.0; N];
        for ((slot, &dx), &dy) in d1.iter_mut().zip(&self.d1).zip(&rhs.d1) {
            let v = dx - dy;
            *slot = v;
            nan_acc += v;
        }
        if nan_acc.is_nan() {
            return sub_dual_nan(self, rhs);
        }
        Self { val, d1 }
    }
}

#[cold]
#[inline(never)]
fn sub_dual_nan<const N: usize>(
    lhs: DualOrder1<N>,
    rhs: DualOrder1<N>,
) -> DualOrder1<N> {
    lhs.make_binary_operator(rhs, f_sub_mesa(lhs.val, rhs.val), 1.0, -1.0)
}

/// Dual-scalar subtraction $x - c$ shifting `val` while preserving `d1`.
impl<const N: usize> Sub<f64> for DualOrder1<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self::Output {
        Self {
            val: f_sub_mesa(self.val, rhs),
            d1: self.d1,
        }
    }
}

/// Scalar-dual subtraction $c - x$ (`auto_diff_real_star_order1_module.f90:997-1003`,
/// compiled to `subsd x%val, z` at `auto_diff_real_star_order1_module.o:0x19d6`).
impl<const N: usize> Sub<DualOrder1<N>> for f64 {
    type Output = DualOrder1<N>;
    #[inline]
    fn sub(self, rhs: DualOrder1<N>) -> Self::Output {
        DualOrder1 {
            val: f_sub_mesa(self, rhs.val),
            d1: array::from_fn(|i| -rhs.d1[i]),
        }
    }
}

/// Dual-dual multiplication $x y$ via the product rule
/// $y \nabla x + x \nabla y$.
impl<const N: usize> Mul for DualOrder1<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        let val = self.val * rhs.val;
        let mut nan_acc = val;
        let mut d1 = [0.0; N];
        for ((slot, &dx), &dy) in d1.iter_mut().zip(&self.d1).zip(&rhs.d1) {
            let v = dx * rhs.val + dy * self.val;
            *slot = v;
            nan_acc += v;
        }
        if nan_acc.is_nan() {
            return mul_dual_nan(self, rhs);
        }
        Self { val, d1 }
    }
}

#[cold]
#[inline(never)]
fn mul_dual_nan<const N: usize>(
    lhs: DualOrder1<N>,
    rhs: DualOrder1<N>,
) -> DualOrder1<N> {
    lhs.make_binary_operator(
        rhs,
        f_mul_mesa(lhs.val, rhs.val),
        rhs.val,
        lhs.val,
    )
}

/// Dual-scalar multiplication $c x$ scaling both `val` and `d1` by `c`.
impl<const N: usize> Mul<f64> for DualOrder1<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self::Output {
        let val = self.val * rhs;
        let mut nan_acc = val;
        let mut d1 = [0.0; N];
        for (slot, &dx) in d1.iter_mut().zip(&self.d1) {
            let v = dx * rhs;
            *slot = v;
            nan_acc += v;
        }
        if nan_acc.is_nan() {
            return mul_scalar_nan(self, rhs);
        }
        Self { val, d1 }
    }
}

#[cold]
#[inline(never)]
fn mul_scalar_nan<const N: usize>(
    lhs: DualOrder1<N>,
    rhs: f64,
) -> DualOrder1<N> {
    lhs.make_unary_operator(f_mul_mesa(lhs.val, rhs), rhs)
}

/// Scalar-dual multiplication $c x$ scaling both `val` and `d1` by `c`.
impl<const N: usize> Mul<DualOrder1<N>> for f64 {
    type Output = DualOrder1<N>;
    #[inline]
    fn mul(self, rhs: DualOrder1<N>) -> Self::Output {
        rhs * self
    }
}

/// Dual-dual division $x / y$ via the quotient rule
/// (`auto_diff_real_1var_order1_module.f90:1074-1080`, `2var:1214-1223`,
/// `4var:1346-1357`, `15var:890-898`).
impl<const N: usize> Div for DualOrder1<N> {
    type Output = Self;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self::Output {
        let mut d1 = [0.0; N];
        if N == 15 {
            let q0 = powm1(rhs.val);
            let inv_y2 = powm1(pow2(rhs.val));
            let val = q0 * self.val;
            let mut nan_acc = val;
            for ((slot, &dx), &dy) in d1.iter_mut().zip(&self.d1).zip(&rhs.d1) {
                let v = (q0 * dx) - ((self.val * dy) * inv_y2);
                *slot = v;
                nan_acc += v;
            }
            if nan_acc.is_nan() {
                return div_dual_nan(self, rhs);
            }
            return Self { val, d1 };
        }
        let q0 = powm1(pow2(rhs.val));
        let val = self.val * powm1(rhs.val);
        let mut nan_acc = val;
        for ((slot, &dx), &dy) in d1.iter_mut().zip(&self.d1).zip(&rhs.d1) {
            let v = q0 * (dx * rhs.val - self.val * dy);
            *slot = v;
            nan_acc += v;
        }
        if nan_acc.is_nan() {
            return div_dual_nan(self, rhs);
        }
        Self { val, d1 }
    }
}

#[cold]
#[inline(never)]
fn div_dual_nan<const N: usize>(
    lhs: DualOrder1<N>,
    rhs: DualOrder1<N>,
) -> DualOrder1<N> {
    let mut d1 = [0.0; N];
    if N == 15 {
        let q0 = powm1(rhs.val);
        let inv_y2 = powm1(pow2(rhs.val));
        for ((slot, &dx), &dy) in d1.iter_mut().zip(&lhs.d1).zip(&rhs.d1) {
            *slot = f_sub_mesa(
                f_mul_mesa(q0, dx),
                f_mul_mesa(f_mul_mesa(lhs.val, dy), inv_y2),
            );
        }
        return DualOrder1 {
            val: f_mul_mesa(q0, lhs.val),
            d1,
        };
    }
    let q0 = powm1(pow2(rhs.val));
    if N == 2 || N == 4 {
        for ((slot, &dx), &dy) in d1.iter_mut().zip(&lhs.d1).zip(&rhs.d1) {
            *slot = f_mul_mesa(
                q0,
                f_sub_mesa(f_mul_mesa(dx, rhs.val), f_mul_mesa(lhs.val, dy)),
            );
        }
    } else {
        for ((slot, &dx), &dy) in d1.iter_mut().zip(&lhs.d1).zip(&rhs.d1) {
            *slot = f_mul_mesa(
                f_sub_mesa(f_mul_mesa(dx, rhs.val), f_mul_mesa(lhs.val, dy)),
                q0,
            );
        }
    }
    DualOrder1 {
        val: f_mul_mesa(lhs.val, powm1(rhs.val)),
        d1,
    }
}

/// Dual-scalar division $x / c$ scaling `val` and `d1` by `powm1(c)`
/// (`auto_diff_real_1var_order1_module.f90:1086-1090`, `2var:1225-1234`,
/// `4var:1359-1370`, `star:1077-1085`).
impl<const N: usize> Div<f64> for DualOrder1<N> {
    type Output = Self;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: f64) -> Self::Output {
        let q0 = powm1(rhs);
        let val = q0 * self.val;
        let mut nan_acc = val;
        let mut d1 = [0.0; N];
        for (slot, &dx) in d1.iter_mut().zip(&self.d1) {
            let v = q0 * dx;
            *slot = v;
            nan_acc += v;
        }
        if nan_acc.is_nan() {
            return div_scalar_nan(self, rhs);
        }
        Self { val, d1 }
    }
}

#[cold]
#[inline(never)]
fn div_scalar_nan<const N: usize>(
    lhs: DualOrder1<N>,
    rhs: f64,
) -> DualOrder1<N> {
    let q0 = powm1(rhs);
    DualOrder1 {
        val: f_mul_mesa(q0, lhs.val),
        d1: array::from_fn(|i| f_mul_mesa(q0, lhs.d1[i])),
    }
}

/// Scalar-dual division $c / y = c y^{-1}$
/// (`auto_diff_real_1var_order1_module.f90:1092-1098`, `2var:1236-1245`).
impl<const N: usize> Div<DualOrder1<N>> for f64 {
    type Output = DualOrder1<N>;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: DualOrder1<N>) -> Self::Output {
        // Fortran unary `-` regroups over `*`: `-a*b` is `-(a*b)`.
        let inv_x2 = powm1(pow2(rhs.val));
        let val = self * powm1(rhs.val);
        let mut nan_acc = val;
        let mut d1 = [0.0; N];
        if N == 2 || N == 4 {
            let q0 = self * inv_x2;
            for (slot, &dx) in d1.iter_mut().zip(&rhs.d1) {
                let v = f_neg_bits(q0 * dx);
                *slot = v;
                nan_acc += v;
            }
        } else {
            for (slot, &dx) in d1.iter_mut().zip(&rhs.d1) {
                let v = f_neg_bits((dx * self) * inv_x2);
                *slot = v;
                nan_acc += v;
            }
        }
        if nan_acc.is_nan() {
            return scalar_div_dual_nan(self, rhs);
        }
        DualOrder1 { val, d1 }
    }
}

#[cold]
#[inline(never)]
fn scalar_div_dual_nan<const N: usize>(
    lhs: f64,
    rhs: DualOrder1<N>,
) -> DualOrder1<N> {
    let inv_x2 = powm1(pow2(rhs.val));
    let mut d1 = [0.0; N];
    if N == 2 || N == 4 {
        let q0 = f_mul_mesa(lhs, inv_x2);
        for (slot, &dx) in d1.iter_mut().zip(&rhs.d1) {
            *slot = f_neg_bits(f_mul_mesa(q0, dx));
        }
    } else {
        for (slot, &dx) in d1.iter_mut().zip(&rhs.d1) {
            *slot = f_neg_bits(f_mul_mesa(f_mul_mesa(dx, lhs), inv_x2));
        }
    }
    DualOrder1 {
        val: f_mul_mesa(lhs, powm1(rhs.val)),
        d1,
    }
}
