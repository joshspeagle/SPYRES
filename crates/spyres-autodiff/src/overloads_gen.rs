// SPDX-License-Identifier: GPL-3.0-or-later
//! Generated from MESA `26.4.1` `auto_diff/private/*_module.f90` by
//! `scripts/autodiff/translate_mesa_dual.py --emit-overloads`. Do not
//! edit by hand; rerun the command below against a MESA checkout.
//!
//! The script checked, statement by statement, in each module listed
//! here: every `*_int` routine equals its real-operand twin once
//! `y_dp = <int argument>` is dropped and `y_dp` is replaced by the real
//! argument (so each is written as convert-to-`f64`, call the real
//! routine). The four `max`/`min` integer routines differ from their real
//! twins in the operand order of `maxsd`/`minsd` in the compiled
//! objects, so they set `val` with the order read from the objects
//! (`INT_MINMAX_DST_FIRST`, checked by `minmax_operand_order.py`, output in
//! `benchmarks/fortran_mesa/autodiff_support_int/int_minmax_operand_order.txt`).
//! Every comparison is `z = (this%val OP other)` or its mirror;
//! every `assign_from_*` copies, or zeroes, every component of the type.
//! - `auto_diff_real_1var_order1`: 16 integer overloads, 19 comparisons, 3 assignments
//! - `auto_diff_real_2var_order1`: 16 integer overloads, 19 comparisons, 3 assignments
//! - `auto_diff_real_4var_order1`: 16 integer overloads, 19 comparisons, 3 assignments
//! - `auto_diff_real_15var_order1`: 16 integer overloads, 19 comparisons, 3 assignments
//! - `auto_diff_real_star_order1`: 16 integer overloads, 19 comparisons, 3 assignments
//! - `auto_diff_real_2var_order2`: 16 integer overloads, 19 comparisons, 3 assignments
//! - `auto_diff_real_2var_order3`: 16 integer overloads, 19 comparisons, 3 assignments
//!
//! Command: `python scripts/autodiff/translate_mesa_dual.py --mesa-dir <MESA> --emit-overloads --modules auto_diff_real_1var_order1 auto_diff_real_2var_order1 auto_diff_real_4var_order1 auto_diff_real_15var_order1 auto_diff_real_star_order1 auto_diff_real_2var_order2 auto_diff_real_2var_order3 --out <out>`

#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use crate::support::{f_max_mesa, f_min_mesa};
use crate::{AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3, DualOrder1};

impl<const N: usize> DualOrder1<N> {
    /// `assign_from_self`.
    pub fn assign_from_self(&mut self, other: Self) {
        *self = other;
    }
    /// `assign_from_real_dp`.
    pub fn assign_from_real_dp(&mut self, other: f64) {
        *self = Self::constant(other);
    }
    /// `assign_from_int`.
    pub fn assign_from_int(&mut self, other: i32) {
        *self = Self::constant(f64::from(other));
    }
    /// `equal_self`.
    #[must_use]
    pub fn equal_self(&self, b: &Self) -> bool {
        self.val == b.val
    }
    /// `equal_real_dp_self`.
    #[must_use]
    pub fn equal_real_dp_self(a: f64, b: &Self) -> bool {
        a == b.val
    }
    /// `equal_self_real_dp`.
    #[must_use]
    pub fn equal_self_real_dp(&self, b: f64) -> bool {
        self.val == b
    }
    /// `equal_int_self`.
    #[must_use]
    pub fn equal_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) == b.val
    }
    /// `equal_self_int`.
    #[must_use]
    pub fn equal_self_int(&self, b: i32) -> bool {
        self.val == f64::from(b)
    }
    /// `neq_self`.
    #[must_use]
    pub fn neq_self(&self, b: &Self) -> bool {
        self.val != b.val
    }
    /// `neq_real_dp_self`.
    #[must_use]
    pub fn neq_real_dp_self(a: f64, b: &Self) -> bool {
        a != b.val
    }
    /// `neq_self_real_dp`.
    #[must_use]
    pub fn neq_self_real_dp(&self, b: f64) -> bool {
        self.val != b
    }
    /// `neq_int_self`.
    #[must_use]
    pub fn neq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) != b.val
    }
    /// `neq_self_int`.
    #[must_use]
    pub fn neq_self_int(&self, b: i32) -> bool {
        self.val != f64::from(b)
    }
    /// `greater_self`.
    #[must_use]
    pub fn greater_self(&self, b: &Self) -> bool {
        self.val > b.val
    }
    /// `greater_real_dp_self`.
    #[must_use]
    pub fn greater_real_dp_self(a: f64, b: &Self) -> bool {
        a > b.val
    }
    /// `greater_self_real_dp`.
    #[must_use]
    pub fn greater_self_real_dp(&self, b: f64) -> bool {
        self.val > b
    }
    /// `greater_int_self`.
    #[must_use]
    pub fn greater_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) > b.val
    }
    /// `greater_self_int`.
    #[must_use]
    pub fn greater_self_int(&self, b: i32) -> bool {
        self.val > f64::from(b)
    }
    /// `less_self`.
    #[must_use]
    pub fn less_self(&self, b: &Self) -> bool {
        self.val < b.val
    }
    /// `less_real_dp_self`.
    #[must_use]
    pub fn less_real_dp_self(a: f64, b: &Self) -> bool {
        a < b.val
    }
    /// `less_self_real_dp`.
    #[must_use]
    pub fn less_self_real_dp(&self, b: f64) -> bool {
        self.val < b
    }
    /// `less_int_self`.
    #[must_use]
    pub fn less_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) < b.val
    }
    /// `less_self_int`.
    #[must_use]
    pub fn less_self_int(&self, b: i32) -> bool {
        self.val < f64::from(b)
    }
    /// `leq_self`.
    #[must_use]
    pub fn leq_self(&self, b: &Self) -> bool {
        self.val <= b.val
    }
    /// `leq_real_dp_self`.
    #[must_use]
    pub fn leq_real_dp_self(a: f64, b: &Self) -> bool {
        a <= b.val
    }
    /// `leq_self_real_dp`.
    #[must_use]
    pub fn leq_self_real_dp(&self, b: f64) -> bool {
        self.val <= b
    }
    /// `leq_int_self`.
    #[must_use]
    pub fn leq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) <= b.val
    }
    /// `leq_self_int`.
    #[must_use]
    pub fn leq_self_int(&self, b: i32) -> bool {
        self.val <= f64::from(b)
    }
    /// `geq_self`.
    #[must_use]
    pub fn geq_self(&self, b: &Self) -> bool {
        self.val >= b.val
    }
    /// `geq_real_dp_self`.
    #[must_use]
    pub fn geq_real_dp_self(a: f64, b: &Self) -> bool {
        a >= b.val
    }
    /// `geq_self_real_dp`.
    #[must_use]
    pub fn geq_self_real_dp(&self, b: f64) -> bool {
        self.val >= b
    }
    /// `geq_int_self`.
    #[must_use]
    pub fn geq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) >= b.val
    }
    /// `geq_self_int`.
    #[must_use]
    pub fn geq_self_int(&self, b: i32) -> bool {
        self.val >= f64::from(b)
    }
    /// `add_self_int`: the `add_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn add_self_int(self, y: i32) -> Self {
        self + f64::from(y)
    }
    /// `add_int_self`: the `add_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn add_int_self(z: i32, x: Self) -> Self {
        f64::from(z) + x
    }
    /// `sub_self_int`: the `sub_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn sub_self_int(self, y: i32) -> Self {
        self - f64::from(y)
    }
    /// `sub_int_self`: the `sub_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn sub_int_self(z: i32, x: Self) -> Self {
        f64::from(z) - x
    }
    /// `mul_self_int`: the `mul_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn mul_self_int(self, y: i32) -> Self {
        self * f64::from(y)
    }
    /// `mul_int_self`: the `mul_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn mul_int_self(z: i32, x: Self) -> Self {
        f64::from(z) * x
    }
    /// `div_self_int`: the `div_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn div_self_int(self, y: i32) -> Self {
        self / f64::from(y)
    }
    /// `div_int_self`: the `div_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn div_int_self(z: i32, x: Self) -> Self {
        f64::from(z) / x
    }
    /// `pow_self_int`: the `pow_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn pow_self_int(self, y: i32) -> Self {
        self.powf(f64::from(y))
    }
    /// `pow_int_self`: the `pow_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn pow_int_self(z: i32, x: Self) -> Self {
        x.rpow(f64::from(z))
    }
    /// `max_self_int`: the `max_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn max_self_int(self, y: i32) -> Self {
        let c = f64::from(y);
        let mut r = self.max_scalar(c);
        r.val = if N != 2 && N != 4 {
            f_max_mesa(c, self.val)
        } else {
            f_max_mesa(self.val, c)
        };
        r
    }
    /// `max_int_self`: the `max_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn max_int_self(z: i32, x: Self) -> Self {
        let c = f64::from(z);
        let mut r = Self::max_real_self(c, x);
        r.val = if N != 2 && N != 4 {
            f_max_mesa(c, x.val)
        } else {
            f_max_mesa(x.val, c)
        };
        r
    }
    /// `min_self_int`: the `min_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn min_self_int(self, y: i32) -> Self {
        let c = f64::from(y);
        let mut r = self.min_scalar(c);
        r.val = if N != 2 && N != 4 {
            f_min_mesa(c, self.val)
        } else {
            f_min_mesa(self.val, c)
        };
        r
    }
    /// `min_int_self`: the `min_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn min_int_self(z: i32, x: Self) -> Self {
        let c = f64::from(z);
        let mut r = Self::min_real_self(c, x);
        r.val = if N != 2 && N != 4 {
            f_min_mesa(c, x.val)
        } else {
            f_min_mesa(x.val, c)
        };
        r
    }
    /// `dim_self_int`: the `dim_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn dim_self_int(self, y: i32) -> Self {
        self.dim_scalar(f64::from(y))
    }
    /// `dim_int_self`: the `dim_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn dim_int_self(z: i32, x: Self) -> Self {
        Self::dim_real_self(f64::from(z), x)
    }
}

impl AutoDiffReal2VarOrder2 {
    /// `assign_from_self`.
    pub fn assign_from_self(&mut self, other: Self) {
        *self = other;
    }
    /// `assign_from_real_dp`.
    pub fn assign_from_real_dp(&mut self, other: f64) {
        *self = Self::constant(other);
    }
    /// `assign_from_int`.
    pub fn assign_from_int(&mut self, other: i32) {
        *self = Self::constant(f64::from(other));
    }
    /// `equal_self`.
    #[must_use]
    pub fn equal_self(&self, b: &Self) -> bool {
        self.val == b.val
    }
    /// `equal_real_dp_self`.
    #[must_use]
    pub fn equal_real_dp_self(a: f64, b: &Self) -> bool {
        a == b.val
    }
    /// `equal_self_real_dp`.
    #[must_use]
    pub fn equal_self_real_dp(&self, b: f64) -> bool {
        self.val == b
    }
    /// `equal_int_self`.
    #[must_use]
    pub fn equal_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) == b.val
    }
    /// `equal_self_int`.
    #[must_use]
    pub fn equal_self_int(&self, b: i32) -> bool {
        self.val == f64::from(b)
    }
    /// `neq_self`.
    #[must_use]
    pub fn neq_self(&self, b: &Self) -> bool {
        self.val != b.val
    }
    /// `neq_real_dp_self`.
    #[must_use]
    pub fn neq_real_dp_self(a: f64, b: &Self) -> bool {
        a != b.val
    }
    /// `neq_self_real_dp`.
    #[must_use]
    pub fn neq_self_real_dp(&self, b: f64) -> bool {
        self.val != b
    }
    /// `neq_int_self`.
    #[must_use]
    pub fn neq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) != b.val
    }
    /// `neq_self_int`.
    #[must_use]
    pub fn neq_self_int(&self, b: i32) -> bool {
        self.val != f64::from(b)
    }
    /// `greater_self`.
    #[must_use]
    pub fn greater_self(&self, b: &Self) -> bool {
        self.val > b.val
    }
    /// `greater_real_dp_self`.
    #[must_use]
    pub fn greater_real_dp_self(a: f64, b: &Self) -> bool {
        a > b.val
    }
    /// `greater_self_real_dp`.
    #[must_use]
    pub fn greater_self_real_dp(&self, b: f64) -> bool {
        self.val > b
    }
    /// `greater_int_self`.
    #[must_use]
    pub fn greater_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) > b.val
    }
    /// `greater_self_int`.
    #[must_use]
    pub fn greater_self_int(&self, b: i32) -> bool {
        self.val > f64::from(b)
    }
    /// `less_self`.
    #[must_use]
    pub fn less_self(&self, b: &Self) -> bool {
        self.val < b.val
    }
    /// `less_real_dp_self`.
    #[must_use]
    pub fn less_real_dp_self(a: f64, b: &Self) -> bool {
        a < b.val
    }
    /// `less_self_real_dp`.
    #[must_use]
    pub fn less_self_real_dp(&self, b: f64) -> bool {
        self.val < b
    }
    /// `less_int_self`.
    #[must_use]
    pub fn less_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) < b.val
    }
    /// `less_self_int`.
    #[must_use]
    pub fn less_self_int(&self, b: i32) -> bool {
        self.val < f64::from(b)
    }
    /// `leq_self`.
    #[must_use]
    pub fn leq_self(&self, b: &Self) -> bool {
        self.val <= b.val
    }
    /// `leq_real_dp_self`.
    #[must_use]
    pub fn leq_real_dp_self(a: f64, b: &Self) -> bool {
        a <= b.val
    }
    /// `leq_self_real_dp`.
    #[must_use]
    pub fn leq_self_real_dp(&self, b: f64) -> bool {
        self.val <= b
    }
    /// `leq_int_self`.
    #[must_use]
    pub fn leq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) <= b.val
    }
    /// `leq_self_int`.
    #[must_use]
    pub fn leq_self_int(&self, b: i32) -> bool {
        self.val <= f64::from(b)
    }
    /// `geq_self`.
    #[must_use]
    pub fn geq_self(&self, b: &Self) -> bool {
        self.val >= b.val
    }
    /// `geq_real_dp_self`.
    #[must_use]
    pub fn geq_real_dp_self(a: f64, b: &Self) -> bool {
        a >= b.val
    }
    /// `geq_self_real_dp`.
    #[must_use]
    pub fn geq_self_real_dp(&self, b: f64) -> bool {
        self.val >= b
    }
    /// `geq_int_self`.
    #[must_use]
    pub fn geq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) >= b.val
    }
    /// `geq_self_int`.
    #[must_use]
    pub fn geq_self_int(&self, b: i32) -> bool {
        self.val >= f64::from(b)
    }
    /// `add_self_int`: the `add_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn add_self_int(self, y: i32) -> Self {
        self + f64::from(y)
    }
    /// `add_int_self`: the `add_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn add_int_self(z: i32, x: Self) -> Self {
        f64::from(z) + x
    }
    /// `sub_self_int`: the `sub_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn sub_self_int(self, y: i32) -> Self {
        self - f64::from(y)
    }
    /// `sub_int_self`: the `sub_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn sub_int_self(z: i32, x: Self) -> Self {
        f64::from(z) - x
    }
    /// `mul_self_int`: the `mul_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn mul_self_int(self, y: i32) -> Self {
        self * f64::from(y)
    }
    /// `mul_int_self`: the `mul_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn mul_int_self(z: i32, x: Self) -> Self {
        f64::from(z) * x
    }
    /// `div_self_int`: the `div_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn div_self_int(self, y: i32) -> Self {
        self / f64::from(y)
    }
    /// `div_int_self`: the `div_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn div_int_self(z: i32, x: Self) -> Self {
        f64::from(z) / x
    }
    /// `pow_self_int`: the `pow_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn pow_self_int(self, y: i32) -> Self {
        self.powf(f64::from(y))
    }
    /// `pow_int_self`: the `pow_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn pow_int_self(z: i32, x: Self) -> Self {
        x.rpow(f64::from(z))
    }
    /// `max_self_int`: the `max_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn max_self_int(self, y: i32) -> Self {
        let c = f64::from(y);
        let mut r = self.max_scalar(c);
        r.val = if false {
            f_max_mesa(c, self.val)
        } else {
            f_max_mesa(self.val, c)
        };
        r
    }
    /// `max_int_self`: the `max_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn max_int_self(z: i32, x: Self) -> Self {
        let c = f64::from(z);
        let mut r = Self::max_real_self(c, x);
        r.val = if false {
            f_max_mesa(c, x.val)
        } else {
            f_max_mesa(x.val, c)
        };
        r
    }
    /// `min_self_int`: the `min_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn min_self_int(self, y: i32) -> Self {
        let c = f64::from(y);
        let mut r = self.min_scalar(c);
        r.val = if false {
            f_min_mesa(c, self.val)
        } else {
            f_min_mesa(self.val, c)
        };
        r
    }
    /// `min_int_self`: the `min_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn min_int_self(z: i32, x: Self) -> Self {
        let c = f64::from(z);
        let mut r = Self::min_real_self(c, x);
        r.val = if false {
            f_min_mesa(c, x.val)
        } else {
            f_min_mesa(x.val, c)
        };
        r
    }
    /// `dim_self_int`: the `dim_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn dim_self_int(self, y: i32) -> Self {
        self.dim_scalar(f64::from(y))
    }
    /// `dim_int_self`: the `dim_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn dim_int_self(z: i32, x: Self) -> Self {
        Self::dim_real_self(f64::from(z), x)
    }
}

impl AutoDiffReal2VarOrder3 {
    /// `assign_from_self`.
    pub fn assign_from_self(&mut self, other: Self) {
        *self = other;
    }
    /// `assign_from_real_dp`.
    pub fn assign_from_real_dp(&mut self, other: f64) {
        *self = Self::constant(other);
    }
    /// `assign_from_int`.
    pub fn assign_from_int(&mut self, other: i32) {
        *self = Self::constant(f64::from(other));
    }
    /// `equal_self`.
    #[must_use]
    pub fn equal_self(&self, b: &Self) -> bool {
        self.val == b.val
    }
    /// `equal_real_dp_self`.
    #[must_use]
    pub fn equal_real_dp_self(a: f64, b: &Self) -> bool {
        a == b.val
    }
    /// `equal_self_real_dp`.
    #[must_use]
    pub fn equal_self_real_dp(&self, b: f64) -> bool {
        self.val == b
    }
    /// `equal_int_self`.
    #[must_use]
    pub fn equal_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) == b.val
    }
    /// `equal_self_int`.
    #[must_use]
    pub fn equal_self_int(&self, b: i32) -> bool {
        self.val == f64::from(b)
    }
    /// `neq_self`.
    #[must_use]
    pub fn neq_self(&self, b: &Self) -> bool {
        self.val != b.val
    }
    /// `neq_real_dp_self`.
    #[must_use]
    pub fn neq_real_dp_self(a: f64, b: &Self) -> bool {
        a != b.val
    }
    /// `neq_self_real_dp`.
    #[must_use]
    pub fn neq_self_real_dp(&self, b: f64) -> bool {
        self.val != b
    }
    /// `neq_int_self`.
    #[must_use]
    pub fn neq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) != b.val
    }
    /// `neq_self_int`.
    #[must_use]
    pub fn neq_self_int(&self, b: i32) -> bool {
        self.val != f64::from(b)
    }
    /// `greater_self`.
    #[must_use]
    pub fn greater_self(&self, b: &Self) -> bool {
        self.val > b.val
    }
    /// `greater_real_dp_self`.
    #[must_use]
    pub fn greater_real_dp_self(a: f64, b: &Self) -> bool {
        a > b.val
    }
    /// `greater_self_real_dp`.
    #[must_use]
    pub fn greater_self_real_dp(&self, b: f64) -> bool {
        self.val > b
    }
    /// `greater_int_self`.
    #[must_use]
    pub fn greater_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) > b.val
    }
    /// `greater_self_int`.
    #[must_use]
    pub fn greater_self_int(&self, b: i32) -> bool {
        self.val > f64::from(b)
    }
    /// `less_self`.
    #[must_use]
    pub fn less_self(&self, b: &Self) -> bool {
        self.val < b.val
    }
    /// `less_real_dp_self`.
    #[must_use]
    pub fn less_real_dp_self(a: f64, b: &Self) -> bool {
        a < b.val
    }
    /// `less_self_real_dp`.
    #[must_use]
    pub fn less_self_real_dp(&self, b: f64) -> bool {
        self.val < b
    }
    /// `less_int_self`.
    #[must_use]
    pub fn less_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) < b.val
    }
    /// `less_self_int`.
    #[must_use]
    pub fn less_self_int(&self, b: i32) -> bool {
        self.val < f64::from(b)
    }
    /// `leq_self`.
    #[must_use]
    pub fn leq_self(&self, b: &Self) -> bool {
        self.val <= b.val
    }
    /// `leq_real_dp_self`.
    #[must_use]
    pub fn leq_real_dp_self(a: f64, b: &Self) -> bool {
        a <= b.val
    }
    /// `leq_self_real_dp`.
    #[must_use]
    pub fn leq_self_real_dp(&self, b: f64) -> bool {
        self.val <= b
    }
    /// `leq_int_self`.
    #[must_use]
    pub fn leq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) <= b.val
    }
    /// `leq_self_int`.
    #[must_use]
    pub fn leq_self_int(&self, b: i32) -> bool {
        self.val <= f64::from(b)
    }
    /// `geq_self`.
    #[must_use]
    pub fn geq_self(&self, b: &Self) -> bool {
        self.val >= b.val
    }
    /// `geq_real_dp_self`.
    #[must_use]
    pub fn geq_real_dp_self(a: f64, b: &Self) -> bool {
        a >= b.val
    }
    /// `geq_self_real_dp`.
    #[must_use]
    pub fn geq_self_real_dp(&self, b: f64) -> bool {
        self.val >= b
    }
    /// `geq_int_self`.
    #[must_use]
    pub fn geq_int_self(a: i32, b: &Self) -> bool {
        f64::from(a) >= b.val
    }
    /// `geq_self_int`.
    #[must_use]
    pub fn geq_self_int(&self, b: i32) -> bool {
        self.val >= f64::from(b)
    }
    /// `add_self_int`: the `add_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn add_self_int(self, y: i32) -> Self {
        self + f64::from(y)
    }
    /// `add_int_self`: the `add_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn add_int_self(z: i32, x: Self) -> Self {
        f64::from(z) + x
    }
    /// `sub_self_int`: the `sub_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn sub_self_int(self, y: i32) -> Self {
        self - f64::from(y)
    }
    /// `sub_int_self`: the `sub_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn sub_int_self(z: i32, x: Self) -> Self {
        f64::from(z) - x
    }
    /// `mul_self_int`: the `mul_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn mul_self_int(self, y: i32) -> Self {
        self * f64::from(y)
    }
    /// `mul_int_self`: the `mul_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn mul_int_self(z: i32, x: Self) -> Self {
        f64::from(z) * x
    }
    /// `div_self_int`: the `div_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn div_self_int(self, y: i32) -> Self {
        self / f64::from(y)
    }
    /// `div_int_self`: the `div_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn div_int_self(z: i32, x: Self) -> Self {
        f64::from(z) / x
    }
    /// `pow_self_int`: the `pow_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn pow_self_int(self, y: i32) -> Self {
        self.powf(f64::from(y))
    }
    /// `pow_int_self`: the `pow_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn pow_int_self(z: i32, x: Self) -> Self {
        x.rpow(f64::from(z))
    }
    /// `max_self_int`: the `max_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn max_self_int(self, y: i32) -> Self {
        let c = f64::from(y);
        let mut r = self.max_scalar(c);
        r.val = if false {
            f_max_mesa(c, self.val)
        } else {
            f_max_mesa(self.val, c)
        };
        r
    }
    /// `max_int_self`: the `max_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn max_int_self(z: i32, x: Self) -> Self {
        let c = f64::from(z);
        let mut r = Self::max_real_self(c, x);
        r.val = if false {
            f_max_mesa(c, x.val)
        } else {
            f_max_mesa(x.val, c)
        };
        r
    }
    /// `min_self_int`: the `min_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn min_self_int(self, y: i32) -> Self {
        let c = f64::from(y);
        let mut r = self.min_scalar(c);
        r.val = if false {
            f_min_mesa(c, self.val)
        } else {
            f_min_mesa(self.val, c)
        };
        r
    }
    /// `min_int_self`: the `min_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn min_int_self(z: i32, x: Self) -> Self {
        let c = f64::from(z);
        let mut r = Self::min_real_self(c, x);
        r.val = if false {
            f_min_mesa(c, x.val)
        } else {
            f_min_mesa(x.val, c)
        };
        r
    }
    /// `dim_self_int`: the `dim_self_real` routine after `y_dp = int`.
    #[must_use]
    pub fn dim_self_int(self, y: i32) -> Self {
        self.dim_scalar(f64::from(y))
    }
    /// `dim_int_self`: the `dim_real_self` routine after `y_dp = int`.
    #[must_use]
    pub fn dim_int_self(z: i32, x: Self) -> Self {
        Self::dim_real_self(f64::from(z), x)
    }
}
