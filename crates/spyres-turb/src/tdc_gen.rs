// SPDX-License-Identifier: GPL-3.0-or-later
//! Generated from MESA `26.4.1` `auto_diff/private/auto_diff_real_tdc_module.f90` by
//! `scripts/autodiff/translate_mesa_dual.py --tdc`. Do not edit by hand:
//! rerun the command below against a MESA checkout instead (`#1301`).
//!
//! Each function is one upstream routine, statement by statement, with its
//! temporaries and parentheses; a statement on `d1Array(1:33)` or
//! `d1val1_d1Array(1:33)` becomes one expression per element. The script
//! checked that every comparison is `z = (this%val OP other)` (or its
//! mirror) and that every assignment sets every component, so those are
//! written as methods on the type. The `Min` calls of `min_self`,
//! `min_self_real` and `min_real_self` have their operands swapped, as
//! the object computes them (`minsd` with the second argument as
//! destination); every other `Max`/`Min` keeps the source order, which is
//! the object's (`minmax_operand_order.py`).
//!
//! Command: `python scripts/autodiff/translate_mesa_dual.py --mesa-dir <MESA> --tdc --module auto_diff_real_tdc --out <out>`

#![allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::neg_multiply,
    clippy::suboptimal_flops,
    clippy::similar_names,
    clippy::precedence,
    clippy::unreadable_literal,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::unnecessary_cast,
    unused_parens,
    dead_code
)]

use std::array;

use spyres_autodiff::{
    f_abs, f_add_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_neg_bits, f_sqrt,
    f_sub_mesa, heaviside, sgn,
};
use spyres_const::{LN10, PI};
use spyres_math::{
    acos, acosh, asin, asinh, atan, atanh, cos, cosh, exp, expm1, log, log1p,
    pow, pow2, pow3, pow4, pow5, pow6, pow7, pow8, powm1, safe_log, sin, sinh,
    tan, tanh,
};

use crate::tdc_dual::AutoDiffRealTdc;

impl<const N: usize> AutoDiffRealTdc<N> {
    /// `assign_from_self`.
    pub fn assign_from_self(&mut self, other: Self) {
        *self = other;
    }
    /// `assign_from_real_dp`.
    pub fn assign_from_real_dp(&mut self, other: f64) {
        *self = Self {
            val: other,
            d1val1: 0.0,
            d1_array: [0.0; N],
            d1val1_d1_array: [0.0; N],
        };
    }
    /// `assign_from_int`.
    pub fn assign_from_int(&mut self, other: i32) {
        *self = Self {
            val: f64::from(other),
            d1val1: 0.0,
            d1_array: [0.0; N],
            d1val1_d1_array: [0.0; N],
        };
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
}

/// `make_unary_operator` in the upstream module.
#[inline]
#[must_use]
pub fn make_unary_operator<const N: usize>(
    x: AutoDiffRealTdc<N>,
    z_val: f64,
    z_d1x: f64,
    z_d2x: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = z_val;
    unary.d1val1 = f_mul_mesa(x.d1val1, z_d1x);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(x.d1_array[i], z_d1x));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(x.d1_array[i], x.d1val1), z_d2x),
            f_mul_mesa(x.d1val1_d1_array[i], z_d1x),
        )
    });
    unary
}

/// `make_binary_operator` in the upstream module.
#[inline]
#[must_use]
pub fn make_binary_operator<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
    z_val: f64,
    z_d1x: f64,
    z_d1y: f64,
    z_d2x: f64,
    z_d1x_d1y: f64,
    z_d2y: f64,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    binary.val = z_val;
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(x.d1val1, z_d1x), f_mul_mesa(y.d1val1, z_d1y));
    binary.d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(x.d1_array[i], z_d1x),
            f_mul_mesa(y.d1_array[i], z_d1y),
        )
    });
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(
                                f_mul_mesa(x.d1_array[i], x.d1val1),
                                z_d2x,
                            ),
                            f_mul_mesa(
                                f_mul_mesa(x.d1_array[i], y.d1val1),
                                z_d1x_d1y,
                            ),
                        ),
                        f_mul_mesa(
                            f_mul_mesa(x.d1val1, y.d1_array[i]),
                            z_d1x_d1y,
                        ),
                    ),
                    f_mul_mesa(x.d1val1_d1_array[i], z_d1x),
                ),
                f_mul_mesa(f_mul_mesa(y.d1_array[i], y.d1val1), z_d2y),
            ),
            f_mul_mesa(y.d1val1_d1_array[i], z_d1y),
        )
    });
    binary
}

/// `sign_self` in the upstream module.
#[inline]
#[must_use]
pub fn sign_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = sgn(x.val);
    unary.d1val1 = 0.0;
    unary.d1_array = array::from_fn(|_i| 0.0);
    unary.d1val1_d1_array = array::from_fn(|_i| 0.0);
    unary
}

/// `safe_sqrt_self` in the upstream module.
#[inline]
#[must_use]
pub fn safe_sqrt_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sqrt(f_mul_mesa(x.val, heaviside(x.val)));
    let q1 = f_mul_mesa(f_mul_mesa(0.5, q0), powm1(x.val));
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                f_mul_mesa(0.25, q0),
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, x.d1val1_d1_array[i]), x.val),
                    f_mul_mesa(x.d1_array[i], x.d1val1),
                ),
            ),
            powm1(pow2(x.val)),
        )
    });
    unary
}

/// `unary_minus_self` in the upstream module.
#[inline]
#[must_use]
pub fn unary_minus_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = -x.val;
    unary.d1val1 = -x.d1val1;
    unary.d1_array = array::from_fn(|i| -x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| -x.d1val1_d1_array[i]);
    unary
}

/// `exp_self` in the upstream module.
#[inline]
#[must_use]
pub fn exp_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = exp(x.val);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(x.d1val1, q0);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(x.d1_array[i], q0));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_add_mesa(
                f_mul_mesa(x.d1_array[i], x.d1val1),
                x.d1val1_d1_array[i],
            ),
            q0,
        )
    });
    unary
}

/// `expm1_self` in the upstream module.
#[inline]
#[must_use]
pub fn expm1_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = exp(x.val);
    unary.val = expm1(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            q0,
            f_add_mesa(
                f_mul_mesa(x.d1_array[i], x.d1val1),
                x.d1val1_d1_array[i],
            ),
        )
    });
    unary
}

/// `exp10_self` in the upstream module.
#[inline]
#[must_use]
pub fn exp10_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = pow(10.0, x.val);
    let q1 = LN10;
    let q2 = f_mul_mesa(q0, q1);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            q2,
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(q1, x.d1_array[i]), x.d1val1),
                x.d1val1_d1_array[i],
            ),
        )
    });
    unary
}

/// `powm1_self` in the upstream module.
#[inline]
#[must_use]
pub fn powm1_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(pow2(x.val));
    unary.val = powm1(x.val);
    unary.d1val1 = f_neg_bits(f_mul_mesa(q0, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q0, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
                f_mul_mesa(x.d1val1_d1_array[i], x.val),
            ),
            powm1(pow3(x.val)),
        )
    });
    unary
}

/// `log_self` in the upstream module.
#[inline]
#[must_use]
pub fn log_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(x.val);
    unary.val = log(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(x.d1val1_d1_array[i], x.val),
                f_mul_mesa(x.d1_array[i], x.d1val1),
            ),
            powm1(pow2(x.val)),
        )
    });
    unary
}

/// `log1p_self` in the upstream module.
#[inline]
#[must_use]
pub fn log1p_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_add_mesa(x.val, 1.0);
    let q1 = powm1(q0);
    unary.val = log1p(x.val);
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(q0, x.d1val1_d1_array[i]),
                f_mul_mesa(x.d1_array[i], x.d1val1),
            ),
            powm1(pow2(q0)),
        )
    });
    unary
}

/// `safe_log_self` in the upstream module.
#[inline]
#[must_use]
pub fn safe_log_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(x.val);
    unary.val = safe_log(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(x.d1val1_d1_array[i], x.val),
                f_mul_mesa(x.d1_array[i], x.d1val1),
            ),
            powm1(pow2(x.val)),
        )
    });
    unary
}

/// `log10_self` in the upstream module.
#[inline]
#[must_use]
pub fn log10_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(LN10);
    let q1 = f_mul_mesa(q0, powm1(x.val));
    unary.val = f_mul_mesa(q0, log(x.val));
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                q0,
                f_sub_mesa(
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                    f_mul_mesa(x.d1_array[i], x.d1val1),
                ),
            ),
            powm1(pow2(x.val)),
        )
    });
    unary
}

/// `safe_log10_self` in the upstream module.
#[inline]
#[must_use]
pub fn safe_log10_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(LN10);
    let q1 = f_mul_mesa(q0, powm1(x.val));
    unary.val = f_mul_mesa(q0, safe_log(x.val));
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                q0,
                f_sub_mesa(
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                    f_mul_mesa(x.d1_array[i], x.d1val1),
                ),
            ),
            powm1(pow2(x.val)),
        )
    });
    unary
}

/// `log2_self` in the upstream module.
#[inline]
#[must_use]
pub fn log2_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(log(2.0));
    let q1 = f_mul_mesa(q0, powm1(x.val));
    unary.val = f_mul_mesa(q0, log(x.val));
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                q0,
                f_sub_mesa(
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                    f_mul_mesa(x.d1_array[i], x.d1val1),
                ),
            ),
            powm1(pow2(x.val)),
        )
    });
    unary
}

/// `sin_self` in the upstream module.
#[inline]
#[must_use]
pub fn sin_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = sin(x.val);
    let q1 = cos(x.val);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_sub_mesa(
            f_mul_mesa(q1, x.d1val1_d1_array[i]),
            f_mul_mesa(f_mul_mesa(q0, x.d1_array[i]), x.d1val1),
        )
    });
    unary
}

/// `cos_self` in the upstream module.
#[inline]
#[must_use]
pub fn cos_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = cos(x.val);
    let q1 = sin(x.val);
    unary.val = q0;
    unary.d1val1 = f_neg_bits(f_mul_mesa(q1, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q1, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_sub_mesa(
            f_neg_bits(f_mul_mesa(f_mul_mesa(q0, x.d1_array[i]), x.d1val1)),
            f_mul_mesa(q1, x.d1val1_d1_array[i]),
        )
    });
    unary
}

/// `tan_self` in the upstream module.
#[inline]
#[must_use]
pub fn tan_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = tan(x.val);
    let q1 = f_add_mesa(pow2(q0), 1.0);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_add_mesa(
                f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, q0), x.d1_array[i]),
                    x.d1val1,
                ),
                x.d1val1_d1_array[i],
            ),
            powm1(pow2(cos(x.val))),
        )
    });
    unary
}

/// `sinpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn sinpi_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(PI, x.val);
    let q1 = sin(q0);
    let q2 = cos(q0);
    let q3 = f_mul_mesa(PI, q2);
    unary.val = q1;
    unary.d1val1 = f_mul_mesa(q3, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q3, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            PI,
            f_sub_mesa(
                f_mul_mesa(q2, x.d1val1_d1_array[i]),
                f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(PI, q1), x.d1_array[i]),
                    x.d1val1,
                ),
            ),
        )
    });
    unary
}

/// `cospi_self` in the upstream module.
#[inline]
#[must_use]
pub fn cospi_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(PI, x.val);
    let q1 = cos(q0);
    let q2 = sin(q0);
    let q3 = f_mul_mesa(PI, q2);
    unary.val = q1;
    unary.d1val1 = f_neg_bits(f_mul_mesa(q3, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q3, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_neg_bits(f_mul_mesa(
            PI,
            f_add_mesa(
                f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(PI, q1), x.d1_array[i]),
                    x.d1val1,
                ),
                f_mul_mesa(q2, x.d1val1_d1_array[i]),
            ),
        ))
    });
    unary
}

/// `tanpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn tanpi_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(PI, x.val);
    let q1 = tan(q0);
    let q2 = f_mul_mesa(PI, f_add_mesa(pow2(q1), 1.0));
    unary.val = q1;
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                PI,
                f_add_mesa(
                    f_mul_mesa(
                        f_mul_mesa(
                            f_mul_mesa(f_mul_mesa(2.0, PI), q1),
                            x.d1_array[i],
                        ),
                        x.d1val1,
                    ),
                    x.d1val1_d1_array[i],
                ),
            ),
            powm1(pow2(cos(q0))),
        )
    });
    unary
}

/// `sinh_self` in the upstream module.
#[inline]
#[must_use]
pub fn sinh_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = sinh(x.val);
    let q1 = cosh(x.val);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(q0, x.d1_array[i]), x.d1val1),
            f_mul_mesa(q1, x.d1val1_d1_array[i]),
        )
    });
    unary
}

/// `cosh_self` in the upstream module.
#[inline]
#[must_use]
pub fn cosh_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = cosh(x.val);
    let q1 = sinh(x.val);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(q0, x.d1_array[i]), x.d1val1),
            f_mul_mesa(q1, x.d1val1_d1_array[i]),
        )
    });
    unary
}

/// `tanh_self` in the upstream module.
#[inline]
#[must_use]
pub fn tanh_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = tanh(x.val);
    let q1 = f_sub_mesa(pow2(q0), 1.0);
    unary.val = q0;
    unary.d1val1 = f_neg_bits(f_mul_mesa(x.d1val1, q1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(x.d1_array[i], q1)));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_neg_bits(f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(
                    f_mul_mesa(x.d1_array[i], f_mul_mesa(2.0, q0)),
                    x.d1val1,
                ),
                x.d1val1_d1_array[i],
            ),
            powm1(pow2(cosh(x.val))),
        ))
    });
    unary
}

/// `asin_self` in the upstream module.
#[inline]
#[must_use]
pub fn asin_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sub_mesa(1.0, pow2(x.val));
    let q1 = powm1(f_sqrt(q0));
    unary.val = asin(x.val);
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_add_mesa(
                f_mul_mesa(q0, x.d1val1_d1_array[i]),
                f_mul_mesa(f_mul_mesa(x.d1_array[i], x.d1val1), x.val),
            ),
            powm1(pow3(f_sqrt(q0))),
        )
    });
    unary
}

/// `acos_self` in the upstream module.
#[inline]
#[must_use]
pub fn acos_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = pow2(x.val);
    let q1 = f_sub_mesa(1.0, q0);
    let q2 = powm1(f_sqrt(q1));
    unary.val = acos(x.val);
    unary.d1val1 = f_neg_bits(f_mul_mesa(q2, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q2, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_neg_bits(f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(f_mul_mesa(x.d1_array[i], x.d1val1), x.val),
                f_mul_mesa(x.d1val1_d1_array[i], f_sub_mesa(q0, 1.0)),
            ),
            powm1(pow3(f_sqrt(q1))),
        ))
    });
    unary
}

/// `atan_self` in the upstream module.
#[inline]
#[must_use]
pub fn atan_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_add_mesa(pow2(x.val), 1.0);
    let q1 = powm1(q0);
    unary.val = atan(x.val);
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(q0, x.d1val1_d1_array[i]),
                f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
                    x.val,
                ),
            ),
            powm1(pow2(q0)),
        )
    });
    unary
}

/// `asinpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn asinpi_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(PI);
    let q1 = f_sub_mesa(1.0, pow2(x.val));
    let q2 = f_mul_mesa(q0, powm1(f_sqrt(q1)));
    unary.val = f_mul_mesa(q0, asin(x.val));
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                q0,
                f_add_mesa(
                    f_mul_mesa(q1, x.d1val1_d1_array[i]),
                    f_mul_mesa(f_mul_mesa(x.d1_array[i], x.d1val1), x.val),
                ),
            ),
            powm1(pow3(f_sqrt(q1))),
        )
    });
    unary
}

/// `acospi_self` in the upstream module.
#[inline]
#[must_use]
pub fn acospi_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(PI);
    let q1 = pow2(x.val);
    let q2 = f_sub_mesa(1.0, q1);
    let q3 = f_mul_mesa(q0, powm1(f_sqrt(q2)));
    unary.val = f_mul_mesa(q0, acos(x.val));
    unary.d1val1 = f_neg_bits(f_mul_mesa(q3, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q3, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_neg_bits(f_mul_mesa(
            f_mul_mesa(
                q0,
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(x.d1_array[i], x.d1val1), x.val),
                    f_mul_mesa(x.d1val1_d1_array[i], f_sub_mesa(q1, 1.0)),
                ),
            ),
            powm1(pow3(f_sqrt(q2))),
        ))
    });
    unary
}

/// `atanpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn atanpi_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = pow2(x.val);
    let q1 = f_mul_mesa(PI, q0);
    let q2 = powm1(f_add_mesa(PI, q1));
    unary.val = f_mul_mesa(powm1(PI), atan(x.val));
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(q0, x.d1val1_d1_array[i]),
                    f_mul_mesa(
                        f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
                        x.val,
                    ),
                ),
                x.d1val1_d1_array[i],
            ),
            powm1(f_add_mesa(
                f_add_mesa(f_mul_mesa(2.0, q1), f_mul_mesa(PI, pow4(x.val))),
                PI,
            )),
        )
    });
    unary
}

/// `asinh_self` in the upstream module.
#[inline]
#[must_use]
pub fn asinh_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_add_mesa(pow2(x.val), 1.0);
    let q1 = powm1(f_sqrt(q0));
    unary.val = asinh(x.val);
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(q0, x.d1val1_d1_array[i]),
                f_mul_mesa(f_mul_mesa(x.d1_array[i], x.d1val1), x.val),
            ),
            powm1(pow3(f_sqrt(q0))),
        )
    });
    unary
}

/// `acosh_self` in the upstream module.
#[inline]
#[must_use]
pub fn acosh_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sub_mesa(pow2(x.val), 1.0);
    let q1 = powm1(f_sqrt(q0));
    unary.val = acosh(x.val);
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(q0, x.d1val1_d1_array[i]),
                f_mul_mesa(f_mul_mesa(x.d1_array[i], x.d1val1), x.val),
            ),
            powm1(pow3(f_sqrt(q0))),
        )
    });
    unary
}

/// `atanh_self` in the upstream module.
#[inline]
#[must_use]
pub fn atanh_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sub_mesa(pow2(x.val), 1.0);
    let q1 = powm1(q0);
    unary.val = atanh(x.val);
    unary.d1val1 = f_neg_bits(f_mul_mesa(q1, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q1, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
                    x.val,
                ),
                f_mul_mesa(q0, x.d1val1_d1_array[i]),
            ),
            powm1(pow2(q0)),
        )
    });
    unary
}

/// `sqrt_self` in the upstream module.
#[inline]
#[must_use]
pub fn sqrt_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sqrt(x.val);
    let q1 = f_mul_mesa(0.5, powm1(q0));
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q1, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                0.25,
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, x.d1val1_d1_array[i]), x.val),
                    f_mul_mesa(x.d1_array[i], x.d1val1),
                ),
            ),
            powm1(pow3(f_sqrt(x.val))),
        )
    });
    unary
}

/// `pow2_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow2_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(2.0, x.val);
    unary.val = pow2(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
            f_mul_mesa(q0, x.d1val1_d1_array[i]),
        )
    });
    unary
}

/// `pow3_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow3_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(3.0, pow2(x.val));
    unary.val = pow3(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(3.0, x.val),
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
                f_mul_mesa(x.d1val1_d1_array[i], x.val),
            ),
        )
    });
    unary
}

/// `pow4_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow4_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(4.0, pow3(x.val));
    unary.val = pow4(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                4.0,
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(3.0, x.d1_array[i]), x.d1val1),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            pow2(x.val),
        )
    });
    unary
}

/// `pow5_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow5_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(5.0, pow4(x.val));
    unary.val = pow5(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                5.0,
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(4.0, x.d1_array[i]), x.d1val1),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            pow3(x.val),
        )
    });
    unary
}

/// `pow6_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow6_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(6.0, pow5(x.val));
    unary.val = pow6(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                6.0,
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(5.0, x.d1_array[i]), x.d1val1),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            pow4(x.val),
        )
    });
    unary
}

/// `pow7_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow7_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(7.0, pow6(x.val));
    unary.val = pow7(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                7.0,
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(6.0, x.d1_array[i]), x.d1val1),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            pow5(x.val),
        )
    });
    unary
}

/// `pow8_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow8_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(8.0, pow7(x.val));
    unary.val = pow8(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                8.0,
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(7.0, x.d1_array[i]), x.d1val1),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            pow6(x.val),
        )
    });
    unary
}

/// `abs_self` in the upstream module.
#[inline]
#[must_use]
pub fn abs_self<const N: usize>(x: AutoDiffRealTdc<N>) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = sgn(x.val);
    unary.val = f_abs(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `add_self` in the upstream module.
#[inline]
#[must_use]
pub fn add_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    binary.val = f_add_mesa(x.val, y.val);
    binary.d1val1 = f_add_mesa(x.d1val1, y.d1val1);
    binary.d1_array =
        array::from_fn(|i| f_add_mesa(x.d1_array[i], y.d1_array[i]));
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(x.d1val1_d1_array[i], y.d1val1_d1_array[i])
    });
    binary
}

/// `add_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn add_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = f_add_mesa(x.val, y);
    unary.d1val1 = x.d1val1;
    unary.d1_array = array::from_fn(|i| x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| x.d1val1_d1_array[i]);
    unary
}

/// `add_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn add_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = f_add_mesa(x.val, z);
    unary.d1val1 = x.d1val1;
    unary.d1_array = array::from_fn(|i| x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| x.d1val1_d1_array[i]);
    unary
}

/// `add_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn add_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    unary.val = f_add_mesa(x.val, y_dp);
    unary.d1val1 = x.d1val1;
    unary.d1_array = array::from_fn(|i| x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| x.d1val1_d1_array[i]);
    unary
}

/// `add_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn add_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    unary.val = f_add_mesa(x.val, y_dp);
    unary.d1val1 = x.d1val1;
    unary.d1_array = array::from_fn(|i| x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| x.d1val1_d1_array[i]);
    unary
}

/// `sub_self` in the upstream module.
#[inline]
#[must_use]
pub fn sub_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    binary.val = f_sub_mesa(x.val, y.val);
    binary.d1val1 = f_sub_mesa(x.d1val1, y.d1val1);
    binary.d1_array =
        array::from_fn(|i| f_sub_mesa(x.d1_array[i], y.d1_array[i]));
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_sub_mesa(x.d1val1_d1_array[i], y.d1val1_d1_array[i])
    });
    binary
}

/// `sub_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn sub_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = f_sub_mesa(x.val, y);
    unary.d1val1 = x.d1val1;
    unary.d1_array = array::from_fn(|i| x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| x.d1val1_d1_array[i]);
    unary
}

/// `sub_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn sub_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = f_sub_mesa(z, x.val);
    unary.d1val1 = -x.d1val1;
    unary.d1_array = array::from_fn(|i| -x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| -x.d1val1_d1_array[i]);
    unary
}

/// `sub_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn sub_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    unary.val = f_sub_mesa(x.val, y_dp);
    unary.d1val1 = x.d1val1;
    unary.d1_array = array::from_fn(|i| x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| x.d1val1_d1_array[i]);
    unary
}

/// `sub_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn sub_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    unary.val = f_sub_mesa(y_dp, x.val);
    unary.d1val1 = -x.d1val1;
    unary.d1_array = array::from_fn(|i| -x.d1_array[i]);
    unary.d1val1_d1_array = array::from_fn(|i| -x.d1val1_d1_array[i]);
    unary
}

/// `mul_self` in the upstream module.
#[inline]
#[must_use]
pub fn mul_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    binary.val = f_mul_mesa(x.val, y.val);
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(x.d1val1, y.val), f_mul_mesa(x.val, y.d1val1));
    binary.d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(x.d1_array[i], y.val),
            f_mul_mesa(x.val, y.d1_array[i]),
        )
    });
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(x.d1_array[i], y.d1val1),
                    f_mul_mesa(x.d1val1, y.d1_array[i]),
                ),
                f_mul_mesa(x.d1val1_d1_array[i], y.val),
            ),
            f_mul_mesa(x.val, y.d1val1_d1_array[i]),
        )
    });
    binary
}

/// `mul_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn mul_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = f_mul_mesa(x.val, y);
    unary.d1val1 = f_mul_mesa(x.d1val1, y);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(x.d1_array[i], y));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(x.d1val1_d1_array[i], y));
    unary
}

/// `mul_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn mul_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    unary.val = f_mul_mesa(x.val, z);
    unary.d1val1 = f_mul_mesa(x.d1val1, z);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(x.d1_array[i], z));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(x.d1val1_d1_array[i], z));
    unary
}

/// `mul_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn mul_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    unary.val = f_mul_mesa(x.val, y_dp);
    unary.d1val1 = f_mul_mesa(x.d1val1, y_dp);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(x.d1_array[i], y_dp));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(x.d1val1_d1_array[i], y_dp));
    unary
}

/// `mul_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn mul_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    unary.val = f_mul_mesa(x.val, y_dp);
    unary.d1val1 = f_mul_mesa(x.d1val1, y_dp);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(x.d1_array[i], y_dp));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(x.d1val1_d1_array[i], y_dp));
    unary
}

/// `div_self` in the upstream module.
#[inline]
#[must_use]
pub fn div_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = pow2(y.val);
    let q1 = powm1(q0);
    let q2 = f_mul_mesa(x.val, y.d1val1);
    binary.val = f_mul_mesa(x.val, powm1(y.val));
    binary.d1val1 = f_mul_mesa(q1, f_sub_mesa(f_mul_mesa(x.d1val1, y.val), q2));
    binary.d1_array = array::from_fn(|i| {
        f_mul_mesa(
            q1,
            f_sub_mesa(
                f_mul_mesa(x.d1_array[i], y.val),
                f_mul_mesa(x.val, y.d1_array[i]),
            ),
        )
    });
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, q2), y.d1_array[i]),
                    f_mul_mesa(q0, x.d1val1_d1_array[i]),
                ),
                f_mul_mesa(
                    y.val,
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(x.d1_array[i], y.d1val1),
                            f_mul_mesa(x.d1val1, y.d1_array[i]),
                        ),
                        f_mul_mesa(x.val, y.d1val1_d1_array[i]),
                    ),
                ),
            ),
            powm1(pow3(y.val)),
        )
    });
    binary
}

/// `div_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn div_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = powm1(y);
    unary.val = f_mul_mesa(q0, x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `div_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn div_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(z, powm1(pow2(x.val)));
    unary.val = f_mul_mesa(z, powm1(x.val));
    unary.d1val1 = f_neg_bits(f_mul_mesa(q0, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q0, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                z,
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            powm1(pow3(x.val)),
        )
    });
    unary
}

/// `div_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn div_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    let q0 = powm1(y_dp);
    unary.val = f_mul_mesa(q0, x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `div_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn div_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    let q0 = f_mul_mesa(y_dp, powm1(pow2(x.val)));
    unary.val = f_mul_mesa(y_dp, powm1(x.val));
    unary.d1val1 = f_neg_bits(f_mul_mesa(q0, x.d1val1));
    unary.d1_array =
        array::from_fn(|i| f_neg_bits(f_mul_mesa(q0, x.d1_array[i])));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                y_dp,
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, x.d1_array[i]), x.d1val1),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            powm1(pow3(x.val)),
        )
    });
    unary
}

/// `pow_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = pow(x.val, f_sub_mesa(y.val, 1.0));
    let q1 = f_mul_mesa(x.d1val1, y.val);
    let q2 = log(x.val);
    let q3 = f_mul_mesa(q2, x.val);
    let q4 = f_add_mesa(q1, f_mul_mesa(q3, y.d1val1));
    let q5: [f64; N] = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(q3, y.d1_array[i]),
            f_mul_mesa(x.d1_array[i], y.val),
        )
    });
    binary.val = pow(x.val, y.val);
    binary.d1val1 = f_mul_mesa(q0, q4);
    binary.d1_array = array::from_fn(|i| f_mul_mesa(q0, q5[i]));
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_sub_mesa(
                            f_mul_mesa(
                                f_mul_mesa(q2, y.d1val1_d1_array[i]),
                                pow2(x.val),
                            ),
                            f_mul_mesa(q1, x.d1_array[i]),
                        ),
                        f_mul_mesa(q4, q5[i]),
                    ),
                    f_mul_mesa(
                        x.val,
                        f_add_mesa(
                            f_add_mesa(
                                f_mul_mesa(x.d1_array[i], y.d1val1),
                                f_mul_mesa(x.d1val1, y.d1_array[i]),
                            ),
                            f_mul_mesa(x.d1val1_d1_array[i], y.val),
                        ),
                    ),
                ),
                pow(x.val, f_add_mesa(3.0, y.val)),
            ),
            powm1(pow5(x.val)),
        )
    });
    binary
}

/// `pow_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn pow_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_mul_mesa(y, pow(x.val, f_sub_mesa(y, 1.0)));
    let q1: [f64; N] = array::from_fn(|i| f_mul_mesa(x.d1_array[i], x.d1val1));
    unary.val = pow(x.val, y);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                y,
                f_add_mesa(
                    f_sub_mesa(f_mul_mesa(q1[i], y), q1[i]),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            pow(x.val, f_sub_mesa(y, 2.0)),
        )
    });
    unary
}

/// `pow_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = pow(z, x.val);
    let q1 = log(z);
    let q2 = f_mul_mesa(q0, q1);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            q2,
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(q1, x.d1_array[i]), x.d1val1),
                x.d1val1_d1_array[i],
            ),
        )
    });
    unary
}

/// `pow_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn pow_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    let q0 = f_mul_mesa(y_dp, pow(x.val, f_sub_mesa(y_dp, 1.0)));
    let q1: [f64; N] = array::from_fn(|i| f_mul_mesa(x.d1_array[i], x.d1val1));
    unary.val = pow(x.val, y_dp);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            f_mul_mesa(
                y_dp,
                f_add_mesa(
                    f_sub_mesa(f_mul_mesa(q1[i], y_dp), q1[i]),
                    f_mul_mesa(x.d1val1_d1_array[i], x.val),
                ),
            ),
            pow(x.val, f_sub_mesa(y_dp, 2.0)),
        )
    });
    unary
}

/// `pow_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    let q0 = pow(y_dp, x.val);
    let q1 = log(y_dp);
    let q2 = f_mul_mesa(q0, q1);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array = array::from_fn(|i| {
        f_mul_mesa(
            q2,
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(q1, x.d1_array[i]), x.d1val1),
                x.d1val1_d1_array[i],
            ),
        )
    });
    unary
}

/// `max_self` in the upstream module.
#[inline]
#[must_use]
pub fn max_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = heaviside(f_sub_mesa(x.val, y.val));
    let q1 = heaviside(f_sub_mesa(y.val, x.val));
    binary.val = f_max_mesa(x.val, y.val);
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(q0, x.d1val1), f_mul_mesa(q1, y.d1val1));
    binary.d1_array = array::from_fn(|i| {
        f_add_mesa(f_mul_mesa(q0, x.d1_array[i]), f_mul_mesa(q1, y.d1_array[i]))
    });
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(q0, x.d1val1_d1_array[i]),
            f_mul_mesa(q1, y.d1val1_d1_array[i]),
        )
    });
    binary
}

/// `max_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn max_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = heaviside(f_sub_mesa(x.val, y));
    unary.val = f_max_mesa(x.val, y);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `max_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn max_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = heaviside(f_sub_mesa(x.val, z));
    unary.val = f_max_mesa(x.val, z);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `max_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn max_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    let q0 = heaviside(f_sub_mesa(x.val, y_dp));
    unary.val = f_max_mesa(x.val, y_dp);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `max_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn max_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    let q0 = heaviside(f_sub_mesa(x.val, y_dp));
    unary.val = f_max_mesa(x.val, y_dp);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `min_self` in the upstream module.
#[inline]
#[must_use]
pub fn min_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = heaviside(f_sub_mesa(y.val, x.val));
    let q1 = heaviside(f_sub_mesa(x.val, y.val));
    binary.val = f_min_mesa(y.val, x.val);
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(q0, x.d1val1), f_mul_mesa(q1, y.d1val1));
    binary.d1_array = array::from_fn(|i| {
        f_add_mesa(f_mul_mesa(q0, x.d1_array[i]), f_mul_mesa(q1, y.d1_array[i]))
    });
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_mul_mesa(q0, x.d1val1_d1_array[i]),
            f_mul_mesa(q1, y.d1val1_d1_array[i]),
        )
    });
    binary
}

/// `min_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn min_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = heaviside(f_sub_mesa(y, x.val));
    unary.val = f_min_mesa(y, x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `min_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn min_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = heaviside(f_sub_mesa(z, x.val));
    unary.val = f_min_mesa(z, x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `min_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn min_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    let q0 = heaviside(f_sub_mesa(y_dp, x.val));
    unary.val = f_min_mesa(x.val, y_dp);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `min_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn min_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    let q0 = heaviside(f_sub_mesa(y_dp, x.val));
    unary.val = f_min_mesa(x.val, y_dp);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q0, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_mul_mesa(q0, x.d1val1_d1_array[i]));
    unary
}

/// `dim_self` in the upstream module.
#[inline]
#[must_use]
pub fn dim_self<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut binary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sub_mesa(x.val, y.val);
    let q1 = f_mul_mesa(0.5, sgn(q0));
    binary.val = f_add_mesa(
        f_mul_mesa(0.5, f_abs(q0)),
        f_sub_mesa(f_mul_mesa(0.5, x.val), f_mul_mesa(0.5, y.val)),
    );
    binary.d1val1 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.d1val1), f_mul_mesa(0.5, y.d1val1)),
        f_mul_mesa(q1, f_sub_mesa(x.d1val1, y.d1val1)),
    );
    binary.d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(0.5, x.d1_array[i]),
                f_mul_mesa(0.5, y.d1_array[i]),
            ),
            f_mul_mesa(q1, f_sub_mesa(x.d1_array[i], y.d1_array[i])),
        )
    });
    binary.d1val1_d1_array = array::from_fn(|i| {
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(0.5, x.d1val1_d1_array[i]),
                f_mul_mesa(0.5, y.d1val1_d1_array[i]),
            ),
            f_mul_mesa(
                q1,
                f_sub_mesa(x.d1val1_d1_array[i], y.d1val1_d1_array[i]),
            ),
        )
    });
    binary
}

/// `dim_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn dim_self_real<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: f64,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sub_mesa(x.val, y);
    let q1 = sgn(q0);
    let q2 = f_add_mesa(f_mul_mesa(0.5, q1), 0.5);
    let q3: [f64; N] =
        array::from_fn(|i| f_mul_mesa(0.5, x.d1val1_d1_array[i]));
    unary.val = f_add_mesa(
        f_mul_mesa(0.5, f_abs(q0)),
        f_sub_mesa(f_mul_mesa(0.5, x.val), f_mul_mesa(0.5, y)),
    );
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_add_mesa(f_mul_mesa(q1, q3[i]), q3[i]));
    unary
}

/// `dim_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn dim_real_self<const N: usize>(
    z: f64,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let q0 = f_sub_mesa(x.val, z);
    let q1 = sgn(q0);
    let q2 = f_sub_mesa(f_mul_mesa(0.5, q1), 0.5);
    let q3: [f64; N] =
        array::from_fn(|i| f_mul_mesa(0.5, x.d1val1_d1_array[i]));
    unary.val = f_add_mesa(
        f_mul_mesa(0.5, f_abs(q0)),
        f_sub_mesa(f_mul_mesa(0.5, z), f_mul_mesa(0.5, x.val)),
    );
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_sub_mesa(f_mul_mesa(q1, q3[i]), q3[i]));
    unary
}

/// `dim_self_int` in the upstream module.
#[inline]
#[must_use]
pub fn dim_self_int<const N: usize>(
    x: AutoDiffRealTdc<N>,
    y: i32,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(y);
    let q0 = f_sub_mesa(x.val, y_dp);
    let q1 = sgn(q0);
    let q2 = f_add_mesa(f_mul_mesa(0.5, q1), 0.5);
    let q3: [f64; N] =
        array::from_fn(|i| f_mul_mesa(0.5, x.d1val1_d1_array[i]));
    unary.val = f_add_mesa(
        f_mul_mesa(0.5, f_abs(q0)),
        f_sub_mesa(f_mul_mesa(0.5, x.val), f_mul_mesa(0.5, y_dp)),
    );
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_add_mesa(f_mul_mesa(q1, q3[i]), q3[i]));
    unary
}

/// `dim_int_self` in the upstream module.
#[inline]
#[must_use]
pub fn dim_int_self<const N: usize>(
    z: i32,
    x: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut unary = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    let y_dp = f64::from(z);
    let q0 = f_sub_mesa(x.val, y_dp);
    let q1 = sgn(q0);
    let q2 = f_sub_mesa(f_mul_mesa(0.5, q1), 0.5);
    let q3: [f64; N] =
        array::from_fn(|i| f_mul_mesa(0.5, x.d1val1_d1_array[i]));
    unary.val = f_add_mesa(
        f_mul_mesa(0.5, f_abs(q0)),
        f_sub_mesa(f_mul_mesa(0.5, y_dp), f_mul_mesa(0.5, x.val)),
    );
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1_array = array::from_fn(|i| f_mul_mesa(q2, x.d1_array[i]));
    unary.d1val1_d1_array =
        array::from_fn(|i| f_sub_mesa(f_mul_mesa(q1, q3[i]), q3[i]));
    unary
}

/// `differentiate_auto_diff_real_tdc_1` in the upstream module.
#[inline]
#[must_use]
pub fn differentiate_auto_diff_real_tdc_1<const N: usize>(
    this: AutoDiffRealTdc<N>,
) -> AutoDiffRealTdc<N> {
    let mut derivative = AutoDiffRealTdc::<N> {
        val: 0.0,
        d1val1: 0.0,
        d1_array: [0.0; N],
        d1val1_d1_array: [0.0; N],
    };
    derivative.val = this.d1val1;
    derivative.d1val1 = 0.0;
    derivative.d1_array = array::from_fn(|i| this.d1val1_d1_array[i]);
    derivative.d1val1_d1_array = array::from_fn(|_i| 0.0);
    derivative
}
