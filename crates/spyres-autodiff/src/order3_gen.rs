// SPDX-License-Identifier: GPL-3.0-or-later
//! Generated from MESA `26.4.1` `auto_diff/private/auto_diff_real_2var_order3_module.f90`
//! by `scripts/autodiff/translate_mesa_dual.py`. Do not edit by hand:
//! rerun the script against a MESA checkout instead (`#349`).
//!
//! Each function keeps the upstream routine's name, its temporaries,
//! their order and every parenthesis, so the result rounds as MESA's.

#![allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::neg_multiply,
    clippy::field_reassign_with_default,
    clippy::unreadable_literal,
    clippy::suboptimal_flops,
    clippy::similar_names,
    clippy::manual_midpoint,
    clippy::precedence,
    clippy::unnecessary_cast,
    unused_parens,
    dead_code
)]

use spyres_const::{LN10, PI};
use spyres_math::{
    acos, acosh, asin, asinh, atan, atanh, cos, cosh, exp, expm1, log, log1p,
    pow, pow2, pow3, pow4, pow5, pow6, pow7, pow8, powm1, safe_log, sin, sinh,
    tan, tanh,
};

use crate::support::{
    f_abs, f_add_mesa, f_max, f_min, f_mul_mesa, f_neg_bits, f_sqrt,
    f_sub_mesa, heaviside, sgn,
};
use crate::AutoDiffReal2VarOrder3;

/// `make_unary_operator` in the upstream module.
#[inline]
#[must_use]
pub fn make_unary_operator(
    x: AutoDiffReal2VarOrder3,
    z_val: f64,
    z_d1x: f64,
    z_d2x: f64,
    z_d3x: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.d1val1);
    let q1 = f_mul_mesa(x.d1val2, z_d2x);
    let q2 = pow2(x.d1val2);
    let q3 = f_mul_mesa(x.d1val1, z_d2x);
    let q4 = f_mul_mesa(2.0, x.d1val1_d1val2);
    unary.val = z_val;
    unary.d1val1 = f_mul_mesa(x.d1val1, z_d1x);
    unary.d1val2 = f_mul_mesa(x.d1val2, z_d1x);
    unary.d2val1 =
        f_add_mesa(f_mul_mesa(q0, z_d2x), f_mul_mesa(x.d2val1, z_d1x));
    unary.d1val1_d1val2 = f_add_mesa(
        f_mul_mesa(q1, x.d1val1),
        f_mul_mesa(x.d1val1_d1val2, z_d1x),
    );
    unary.d2val2 =
        f_add_mesa(f_mul_mesa(q2, z_d2x), f_mul_mesa(x.d2val2, z_d1x));
    unary.d3val1 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(3.0, q3), x.d2val1),
            f_mul_mesa(x.d3val1, z_d1x),
        ),
        f_mul_mesa(z_d3x, pow3(x.d1val1)),
    );
    unary.d2val1_d1val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(q0, x.d1val2), z_d3x),
                f_mul_mesa(q1, x.d2val1),
            ),
            f_mul_mesa(q3, q4),
        ),
        f_mul_mesa(x.d2val1_d1val2, z_d1x),
    );
    unary.d1val1_d2val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(q1, q4),
                f_mul_mesa(f_mul_mesa(q2, x.d1val1), z_d3x),
            ),
            f_mul_mesa(q3, x.d2val2),
        ),
        f_mul_mesa(x.d1val1_d2val2, z_d1x),
    );
    unary.d3val2 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(3.0, q1), x.d2val2),
            f_mul_mesa(x.d3val2, z_d1x),
        ),
        f_mul_mesa(z_d3x, pow3(x.d1val2)),
    );
    unary
}

/// `make_binary_operator` in the upstream module.
#[inline]
#[must_use]
pub fn make_binary_operator(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
    z_val: f64,
    z_d1x: f64,
    z_d1y: f64,
    z_d2x: f64,
    z_d1x_d1y: f64,
    z_d2y: f64,
    z_d3x: f64,
    z_d2x_d1y: f64,
    z_d1x_d2y: f64,
    z_d3y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.d1val1);
    let q1 = pow2(y.d1val1);
    let q2 = f_mul_mesa(x.d1val1, z_d1x_d1y);
    let q3 = f_mul_mesa(2.0, q2);
    let q4 = f_mul_mesa(x.d1val2, z_d2x);
    let q5 = f_mul_mesa(y.d1val2, z_d1x_d1y);
    let q6 = f_mul_mesa(x.d1val2, z_d1x_d1y);
    let q7 = f_mul_mesa(y.d1val2, z_d2y);
    let q8 = pow2(x.d1val2);
    let q9 = pow2(y.d1val2);
    let q10 = f_mul_mesa(2.0, q5);
    let q11 = f_mul_mesa(x.d1val1, z_d2x);
    let q12 = f_mul_mesa(3.0, x.d2val1);
    let q13 = f_mul_mesa(3.0, y.d2val1);
    let q14 = f_mul_mesa(y.d1val1, z_d1x_d1y);
    let q15 = f_mul_mesa(y.d1val1, z_d2y);
    let q16 = f_mul_mesa(q1, z_d1x_d2y);
    let q17 = f_mul_mesa(q0, z_d2x_d1y);
    let q18 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q19 = f_mul_mesa(2.0, y.d1val1_d1val2);
    let q20 = f_mul_mesa(f_mul_mesa(2.0, x.d1val1), y.d1val1);
    let q21 = f_mul_mesa(x.d1val2, z_d2x_d1y);
    let q22 = f_mul_mesa(y.d1val2, z_d1x_d2y);
    let q23 = f_mul_mesa(q9, z_d1x_d2y);
    let q24 = f_mul_mesa(q8, z_d2x_d1y);
    let q25 = f_mul_mesa(3.0, x.d2val2);
    let q26 = f_mul_mesa(3.0, y.d2val2);
    binary.val = z_val;
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(x.d1val1, z_d1x), f_mul_mesa(y.d1val1, z_d1y));
    binary.d1val2 =
        f_add_mesa(f_mul_mesa(x.d1val2, z_d1x), f_mul_mesa(y.d1val2, z_d1y));
    binary.d2val1 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(f_mul_mesa(q0, z_d2x), f_mul_mesa(q1, z_d2y)),
                f_mul_mesa(q3, y.d1val1),
            ),
            f_mul_mesa(x.d2val1, z_d1x),
        ),
        f_mul_mesa(y.d2val1, z_d1y),
    );
    binary.d1val1_d1val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(q4, x.d1val1),
                        f_mul_mesa(q5, x.d1val1),
                    ),
                    f_mul_mesa(q6, y.d1val1),
                ),
                f_mul_mesa(q7, y.d1val1),
            ),
            f_mul_mesa(x.d1val1_d1val2, z_d1x),
        ),
        f_mul_mesa(y.d1val1_d1val2, z_d1y),
    );
    binary.d2val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(f_mul_mesa(q10, x.d1val2), f_mul_mesa(q8, z_d2x)),
                f_mul_mesa(q9, z_d2y),
            ),
            f_mul_mesa(x.d2val2, z_d1x),
        ),
        f_mul_mesa(y.d2val2, z_d1y),
    );
    binary.d3val1 = f_add_mesa(
        f_mul_mesa(z_d3y, pow3(y.d1val1)),
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(
                                    f_add_mesa(
                                        f_mul_mesa(
                                            f_mul_mesa(3.0, q16),
                                            x.d1val1,
                                        ),
                                        f_mul_mesa(
                                            f_mul_mesa(3.0, q17),
                                            y.d1val1,
                                        ),
                                    ),
                                    f_mul_mesa(q11, q12),
                                ),
                                f_mul_mesa(q12, q14),
                            ),
                            f_mul_mesa(q13, q15),
                        ),
                        f_mul_mesa(q13, q2),
                    ),
                    f_mul_mesa(x.d3val1, z_d1x),
                ),
                f_mul_mesa(y.d3val1, z_d1y),
            ),
            f_mul_mesa(z_d3x, pow3(x.d1val1)),
        ),
    );
    binary.d2val1_d1val2 = f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_mul_mesa(q6, y.d2val1), f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_mul_mesa(f_mul_mesa(q0, x.d1val2), z_d3x), f_mul_mesa(f_mul_mesa(q1, y.d1val2), z_d3y)), f_mul_mesa(q11, q18)), f_mul_mesa(q14, q18)), f_mul_mesa(q15, q19)), f_mul_mesa(q16, x.d1val2)), f_mul_mesa(q17, y.d1val2)), f_mul_mesa(q20, q21)), f_mul_mesa(q20, q22)), f_mul_mesa(q3, y.d1val1_d1val2)), f_mul_mesa(q4, x.d2val1)), f_mul_mesa(q5, x.d2val1))), f_mul_mesa(q7, y.d2val1)), f_mul_mesa(x.d2val1_d1val2, z_d1x)), f_mul_mesa(y.d2val1_d1val2, z_d1y));
    binary.d1val1_d2val2 = f_add_mesa(f_mul_mesa(f_mul_mesa(q9, y.d1val1), z_d3y), f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(f_mul_mesa(f_mul_mesa(f_mul_mesa(2.0, q21), x.d1val1), y.d1val2), f_mul_mesa(f_mul_mesa(f_mul_mesa(2.0, q22), x.d1val2), y.d1val1)), f_mul_mesa(q10, x.d1val1_d1val2)), f_mul_mesa(q11, x.d2val2)), f_mul_mesa(q14, x.d2val2)), f_mul_mesa(q15, y.d2val2)), f_mul_mesa(q18, q4)), f_mul_mesa(q19, q6)), f_mul_mesa(q19, q7)), f_mul_mesa(q2, y.d2val2)), f_mul_mesa(q23, x.d1val1)), f_mul_mesa(q24, y.d1val1)), f_mul_mesa(f_mul_mesa(q8, x.d1val1), z_d3x)), f_mul_mesa(x.d1val1_d2val2, z_d1x)), f_mul_mesa(y.d1val1_d2val2, z_d1y)));
    binary.d3val2 = f_add_mesa(
        f_mul_mesa(z_d3y, pow3(y.d1val2)),
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(
                                    f_add_mesa(
                                        f_mul_mesa(
                                            f_mul_mesa(3.0, q23),
                                            x.d1val2,
                                        ),
                                        f_mul_mesa(
                                            f_mul_mesa(3.0, q24),
                                            y.d1val2,
                                        ),
                                    ),
                                    f_mul_mesa(q25, q4),
                                ),
                                f_mul_mesa(q25, q5),
                            ),
                            f_mul_mesa(q26, q6),
                        ),
                        f_mul_mesa(q26, q7),
                    ),
                    f_mul_mesa(x.d3val2, z_d1x),
                ),
                f_mul_mesa(y.d3val2, z_d1y),
            ),
            f_mul_mesa(z_d3x, pow3(x.d1val2)),
        ),
    );
    binary
}

/// `sign_self` in the upstream module.
#[inline]
#[must_use]
pub fn sign_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = sgn(x.val);
    unary.d1val1 = 0.0;
    unary.d1val2 = 0.0;
    unary.d2val1 = 0.0;
    unary.d1val1_d1val2 = 0.0;
    unary.d2val2 = 0.0;
    unary.d3val1 = 0.0;
    unary.d2val1_d1val2 = 0.0;
    unary.d1val1_d2val2 = 0.0;
    unary.d3val2 = 0.0;
    unary
}

/// `safe_sqrt_self` in the upstream module.
#[inline]
#[must_use]
pub fn safe_sqrt_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = heaviside(x.val);
    let q1 = f_mul_mesa(q0, x.val);
    let q2 = f_sqrt(q1);
    let q3 = f_mul_mesa(f_mul_mesa(0.5, q2), powm1(x.val));
    let q4 = f_mul_mesa(2.0, x.val);
    let q5 = f_mul_mesa(q4, x.d2val1);
    let q6 = pow2(x.d1val1);
    let q7 = pow2(x.val);
    let q8 = f_mul_mesa(f_mul_mesa(0.25, q2), powm1(q7));
    let q9 = f_mul_mesa(q4, x.d2val2);
    let q10 = pow2(x.d1val2);
    let q11 = f_mul_mesa(x.d1val1, x.val);
    let q12 = f_mul_mesa(4.0, q7);
    let q13 = f_mul_mesa(f_mul_mesa(0.125, q2), powm1(pow3(x.val)));
    let q14 = f_mul_mesa(4.0, x.d1val1_d1val2);
    let q15 = f_mul_mesa(x.d1val2, x.val);
    unary.val = q2;
    unary.d1val1 = f_mul_mesa(q3, x.d1val1);
    unary.d1val2 = f_mul_mesa(q3, x.d1val2);
    unary.d2val1 = f_mul_mesa(q8, f_sub_mesa(q5, q6));
    unary.d1val1_d1val2 = f_mul_mesa(
        q8,
        f_sub_mesa(
            f_mul_mesa(q4, x.d1val1_d1val2),
            f_mul_mesa(x.d1val1, x.d1val2),
        ),
    );
    unary.d2val2 = f_mul_mesa(q8, f_sub_mesa(q9, q10));
    unary.d3val1 = f_mul_mesa(
        q13,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(3.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(6.0, q11), x.d2val1),
            ),
            f_mul_mesa(q12, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        f_mul_mesa(
            f_mul_mesa(
                f_mul_mesa(
                    0.125,
                    f_sub_mesa(
                        f_add_mesa(
                            f_sub_mesa(
                                f_mul_mesa(f_mul_mesa(3.0, q6), x.d1val2),
                                f_mul_mesa(q11, q14),
                            ),
                            f_mul_mesa(q12, x.d2val1_d1val2),
                        ),
                        f_mul_mesa(q5, x.d1val2),
                    ),
                ),
                pow3(f_sqrt(q1)),
            ),
            powm1(q0),
        ),
        powm1(pow4(x.val)),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q13,
        f_sub_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(3.0, q10), x.d1val1),
                    f_mul_mesa(q12, x.d1val1_d2val2),
                ),
                f_mul_mesa(q14, q15),
            ),
            f_mul_mesa(q9, x.d1val1),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q13,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(3.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(6.0, q15), x.d2val2),
            ),
            f_mul_mesa(q12, x.d3val2),
        ),
    );
    unary
}

/// `unary_minus_self` in the upstream module.
#[inline]
#[must_use]
pub fn unary_minus_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = -x.val;
    unary.d1val1 = -x.d1val1;
    unary.d1val2 = -x.d1val2;
    unary.d2val1 = -x.d2val1;
    unary.d1val1_d1val2 = -x.d1val1_d1val2;
    unary.d2val2 = -x.d2val2;
    unary.d3val1 = -x.d3val1;
    unary.d2val1_d1val2 = -x.d2val1_d1val2;
    unary.d1val1_d2val2 = -x.d1val1_d2val2;
    unary.d3val2 = -x.d3val2;
    unary
}

/// `exp_self` in the upstream module.
#[inline]
#[must_use]
pub fn exp_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = exp(x.val);
    let q1 = f_add_mesa(x.d2val1, pow2(x.d1val1));
    let q2 = f_add_mesa(x.d2val2, pow2(x.d1val2));
    let q3 = f_mul_mesa(2.0, x.d1val1_d1val2);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, q1);
    unary.d1val1_d1val2 = f_mul_mesa(
        q0,
        f_add_mesa(f_mul_mesa(x.d1val1, x.d1val2), x.d1val1_d1val2),
    );
    unary.d2val2 = f_mul_mesa(q0, q2);
    unary.d3val1 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, x.d1val1), x.d2val1),
                x.d3val1,
            ),
            pow3(x.d1val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q1, x.d1val2), f_mul_mesa(q3, x.d1val1)),
            x.d2val1_d1val2,
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q2, x.d1val1), f_mul_mesa(q3, x.d1val2)),
            x.d1val1_d2val2,
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, x.d1val2), x.d2val2),
                x.d3val2,
            ),
            pow3(x.d1val2),
        ),
    );
    unary
}

/// `expm1_self` in the upstream module.
#[inline]
#[must_use]
pub fn expm1_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = exp(x.val);
    let q1 = f_add_mesa(x.d2val1, pow2(x.d1val1));
    let q2 = f_add_mesa(x.d2val2, pow2(x.d1val2));
    let q3 = f_mul_mesa(2.0, x.d1val1_d1val2);
    unary.val = expm1(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, q1);
    unary.d1val1_d1val2 = f_mul_mesa(
        q0,
        f_add_mesa(f_mul_mesa(x.d1val1, x.d1val2), x.d1val1_d1val2),
    );
    unary.d2val2 = f_mul_mesa(q0, q2);
    unary.d3val1 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, x.d1val1), x.d2val1),
                x.d3val1,
            ),
            pow3(x.d1val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q1, x.d1val2), f_mul_mesa(q3, x.d1val1)),
            x.d2val1_d1val2,
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q2, x.d1val1), f_mul_mesa(q3, x.d1val2)),
            x.d1val1_d2val2,
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q0,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, x.d1val2), x.d2val2),
                x.d3val2,
            ),
            pow3(x.d1val2),
        ),
    );
    unary
}

/// `exp10_self` in the upstream module.
#[inline]
#[must_use]
pub fn exp10_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow(10.0, x.val);
    let q1 = LN10;
    let q2 = f_mul_mesa(q0, q1);
    let q3 = f_add_mesa(f_mul_mesa(q1, pow2(x.d1val1)), x.d2val1);
    let q4 = f_mul_mesa(q1, x.d1val2);
    let q5 = f_add_mesa(f_mul_mesa(q1, pow2(x.d1val2)), x.d2val2);
    let q6 = f_mul_mesa(q1, x.d1val1);
    let q7 = pow2(q1);
    let q8 = f_mul_mesa(2.0, x.d1val1_d1val2);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q3);
    unary.d1val1_d1val2 =
        f_mul_mesa(q2, f_add_mesa(f_mul_mesa(q4, x.d1val1), x.d1val1_d1val2));
    unary.d2val2 = f_mul_mesa(q2, q5);
    unary.d3val1 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, q6), x.d2val1),
                f_mul_mesa(q7, pow3(x.d1val1)),
            ),
            x.d3val1,
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q3, q4), f_mul_mesa(q6, q8)),
            x.d2val1_d1val2,
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q4, q8), f_mul_mesa(q5, q6)),
            x.d1val1_d2val2,
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, q4), x.d2val2),
                f_mul_mesa(q7, pow3(x.d1val2)),
            ),
            x.d3val2,
        ),
    );
    unary
}

/// `powm1_self` in the upstream module.
#[inline]
#[must_use]
pub fn powm1_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = powm1(q0);
    let q2 = powm1(pow3(x.val));
    let q3 = f_mul_mesa(x.d2val1, x.val);
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(2.0, x.d1val1);
    let q6 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q7 = f_mul_mesa(x.d2val2, x.val);
    let q8 = -q7;
    let q9 = pow2(x.d1val2);
    let q10 = powm1(pow4(x.val));
    let q11 = f_mul_mesa(4.0, q6);
    let q12 = f_mul_mesa(6.0, x.d1val2);
    unary.val = powm1(x.val);
    unary.d1val1 = f_neg_bits(f_mul_mesa(q1, x.d1val1));
    unary.d1val2 = f_neg_bits(f_mul_mesa(q1, x.d1val2));
    unary.d2val1 = f_mul_mesa(q2, f_sub_mesa(f_mul_mesa(2.0, q4), q3));
    unary.d1val1_d1val2 =
        f_mul_mesa(q2, f_sub_mesa(f_mul_mesa(q5, x.d1val2), q6));
    unary.d2val2 = f_mul_mesa(q2, f_add_mesa(f_mul_mesa(2.0, q9), q8));
    unary.d3val1 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(f_mul_mesa(6.0, q3), x.d1val1),
                f_mul_mesa(6.0, pow3(x.d1val1)),
            ),
            f_mul_mesa(q0, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, q3), x.d1val2),
                    f_mul_mesa(q0, x.d2val1_d1val2),
                ),
                f_mul_mesa(q11, x.d1val1),
            ),
            f_mul_mesa(q12, q4),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q11, x.d1val2),
                f_mul_mesa(q0, x.d1val1_d2val2),
            ),
            f_mul_mesa(q5, f_add_mesa(f_mul_mesa(3.0, q9), q8)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_neg_bits(f_mul_mesa(6.0, pow3(x.d1val2))),
                f_mul_mesa(q0, x.d3val2),
            ),
            f_mul_mesa(q12, q7),
        ),
    );
    unary
}

/// `log_self` in the upstream module.
#[inline]
#[must_use]
pub fn log_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(x.val);
    let q1 = pow2(x.val);
    let q2 = powm1(q1);
    let q3 = f_mul_mesa(x.d2val1, x.val);
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q6 = f_mul_mesa(x.d2val2, x.val);
    let q7 = pow2(x.d1val2);
    let q8 = powm1(pow3(x.val));
    let q9 = f_mul_mesa(2.0, x.d1val2);
    unary.val = log(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, f_sub_mesa(q3, q4));
    unary.d1val1_d1val2 =
        f_mul_mesa(q2, f_sub_mesa(q5, f_mul_mesa(x.d1val1, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q2, f_sub_mesa(q6, q7));
    unary.d3val1 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(3.0, q3), x.d1val1),
            ),
            f_mul_mesa(q1, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(q1, x.d2val1_d1val2),
                    f_mul_mesa(f_mul_mesa(2.0, q5), x.d1val1),
                ),
                f_mul_mesa(q3, x.d1val2),
            ),
            f_mul_mesa(q4, q9),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q1, x.d1val1_d2val2), f_mul_mesa(q5, q9)),
            f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(2.0, q7), q6)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(3.0, q6), x.d1val2),
            ),
            f_mul_mesa(q1, x.d3val2),
        ),
    );
    unary
}

/// `log1p_self` in the upstream module.
#[inline]
#[must_use]
pub fn log1p_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_add_mesa(x.val, 1.0);
    let q1 = powm1(q0);
    let q2 = pow2(q0);
    let q3 = powm1(q2);
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(q0, x.d2val1);
    let q6 = f_mul_mesa(q0, x.d1val1_d1val2);
    let q7 = pow2(x.d1val2);
    let q8 = f_mul_mesa(q0, x.d2val2);
    let q9 = powm1(pow3(q0));
    let q10 = f_mul_mesa(2.0, q6);
    unary.val = log1p(x.val);
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = f_mul_mesa(q1, x.d1val2);
    unary.d2val1 = f_mul_mesa(q3, f_sub_mesa(q5, q4));
    unary.d1val1_d1val2 =
        f_mul_mesa(q3, f_sub_mesa(q6, f_mul_mesa(x.d1val1, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q3, f_sub_mesa(q8, q7));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(3.0, q5), x.d1val1),
            ),
            f_mul_mesa(q2, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(q2, x.d2val1_d1val2),
                    f_mul_mesa(q10, x.d1val1),
                ),
                f_mul_mesa(q4, x.d1val2),
            ),
            f_mul_mesa(x.d1val2, f_sub_mesa(q4, q5)),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q2, x.d1val1_d2val2),
                f_mul_mesa(q10, x.d1val2),
            ),
            f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(2.0, q7), q8)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(3.0, q8), x.d1val2),
            ),
            f_mul_mesa(q2, x.d3val2),
        ),
    );
    unary
}

/// `safe_log_self` in the upstream module.
#[inline]
#[must_use]
pub fn safe_log_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(x.val);
    let q1 = pow2(x.val);
    let q2 = powm1(q1);
    let q3 = f_mul_mesa(x.d2val1, x.val);
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q6 = f_mul_mesa(x.d2val2, x.val);
    let q7 = pow2(x.d1val2);
    let q8 = powm1(pow3(x.val));
    let q9 = f_mul_mesa(2.0, x.d1val2);
    unary.val = safe_log(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, f_sub_mesa(q3, q4));
    unary.d1val1_d1val2 =
        f_mul_mesa(q2, f_sub_mesa(q5, f_mul_mesa(x.d1val1, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q2, f_sub_mesa(q6, q7));
    unary.d3val1 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(3.0, q3), x.d1val1),
            ),
            f_mul_mesa(q1, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(q1, x.d2val1_d1val2),
                    f_mul_mesa(f_mul_mesa(2.0, q5), x.d1val1),
                ),
                f_mul_mesa(q3, x.d1val2),
            ),
            f_mul_mesa(q4, q9),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q1, x.d1val1_d2val2), f_mul_mesa(q5, q9)),
            f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(2.0, q7), q6)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q8,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(3.0, q6), x.d1val2),
            ),
            f_mul_mesa(q1, x.d3val2),
        ),
    );
    unary
}

/// `log10_self` in the upstream module.
#[inline]
#[must_use]
pub fn log10_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(LN10);
    let q1 = f_mul_mesa(q0, powm1(x.val));
    let q2 = f_mul_mesa(x.d2val1, x.val);
    let q3 = pow2(x.d1val1);
    let q4 = pow2(x.val);
    let q5 = f_mul_mesa(q0, powm1(q4));
    let q6 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q7 = f_mul_mesa(x.d2val2, x.val);
    let q8 = pow2(x.d1val2);
    let q9 = f_mul_mesa(q0, powm1(pow3(x.val)));
    let q10 = f_mul_mesa(2.0, x.d1val2);
    unary.val = f_mul_mesa(q0, log(x.val));
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = f_mul_mesa(q1, x.d1val2);
    unary.d2val1 = f_mul_mesa(q5, f_sub_mesa(q2, q3));
    unary.d1val1_d1val2 =
        f_mul_mesa(q5, f_sub_mesa(q6, f_mul_mesa(x.d1val1, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q5, f_sub_mesa(q7, q8));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(3.0, q2), x.d1val1),
            ),
            f_mul_mesa(q4, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(q10, q3),
                    f_mul_mesa(f_mul_mesa(2.0, q6), x.d1val1),
                ),
                f_mul_mesa(q2, x.d1val2),
            ),
            f_mul_mesa(q4, x.d2val1_d1val2),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q4, x.d1val1_d2val2), f_mul_mesa(q10, q6)),
            f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(2.0, q8), q7)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(3.0, q7), x.d1val2),
            ),
            f_mul_mesa(q4, x.d3val2),
        ),
    );
    unary
}

/// `safe_log10_self` in the upstream module.
#[inline]
#[must_use]
pub fn safe_log10_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(LN10);
    let q1 = f_mul_mesa(q0, powm1(x.val));
    let q2 = f_mul_mesa(x.d2val1, x.val);
    let q3 = pow2(x.d1val1);
    let q4 = pow2(x.val);
    let q5 = f_mul_mesa(q0, powm1(q4));
    let q6 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q7 = f_mul_mesa(x.d2val2, x.val);
    let q8 = pow2(x.d1val2);
    let q9 = f_mul_mesa(q0, powm1(pow3(x.val)));
    let q10 = f_mul_mesa(2.0, x.d1val2);
    unary.val = f_mul_mesa(q0, safe_log(x.val));
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = f_mul_mesa(q1, x.d1val2);
    unary.d2val1 = f_mul_mesa(q5, f_sub_mesa(q2, q3));
    unary.d1val1_d1val2 =
        f_mul_mesa(q5, f_sub_mesa(q6, f_mul_mesa(x.d1val1, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q5, f_sub_mesa(q7, q8));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(3.0, q2), x.d1val1),
            ),
            f_mul_mesa(q4, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(q10, q3),
                    f_mul_mesa(f_mul_mesa(2.0, q6), x.d1val1),
                ),
                f_mul_mesa(q2, x.d1val2),
            ),
            f_mul_mesa(q4, x.d2val1_d1val2),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q4, x.d1val1_d2val2), f_mul_mesa(q10, q6)),
            f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(2.0, q8), q7)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(3.0, q7), x.d1val2),
            ),
            f_mul_mesa(q4, x.d3val2),
        ),
    );
    unary
}

/// `log2_self` in the upstream module.
#[inline]
#[must_use]
pub fn log2_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(log(2.0));
    let q1 = f_mul_mesa(q0, powm1(x.val));
    let q2 = f_mul_mesa(x.d2val1, x.val);
    let q3 = pow2(x.d1val1);
    let q4 = pow2(x.val);
    let q5 = f_mul_mesa(q0, powm1(q4));
    let q6 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q7 = f_mul_mesa(x.d2val2, x.val);
    let q8 = pow2(x.d1val2);
    let q9 = f_mul_mesa(q0, powm1(pow3(x.val)));
    let q10 = f_mul_mesa(2.0, x.d1val2);
    unary.val = f_mul_mesa(q0, log(x.val));
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = f_mul_mesa(q1, x.d1val2);
    unary.d2val1 = f_mul_mesa(q5, f_sub_mesa(q2, q3));
    unary.d1val1_d1val2 =
        f_mul_mesa(q5, f_sub_mesa(q6, f_mul_mesa(x.d1val1, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q5, f_sub_mesa(q7, q8));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(3.0, q2), x.d1val1),
            ),
            f_mul_mesa(q4, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(q10, q3),
                    f_mul_mesa(f_mul_mesa(2.0, q6), x.d1val1),
                ),
                f_mul_mesa(q2, x.d1val2),
            ),
            f_mul_mesa(q4, x.d2val1_d1val2),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q4, x.d1val1_d2val2), f_mul_mesa(q10, q6)),
            f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(2.0, q8), q7)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(2.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(3.0, q7), x.d1val2),
            ),
            f_mul_mesa(q4, x.d3val2),
        ),
    );
    unary
}

/// `sin_self` in the upstream module.
#[inline]
#[must_use]
pub fn sin_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = sin(x.val);
    let q1 = cos(x.val);
    let q2 = f_mul_mesa(q1, x.d1val2);
    let q3 = pow2(x.d1val1);
    let q4 = f_mul_mesa(q0, x.d1val2);
    let q5 = pow2(x.d1val2);
    let q6 = f_mul_mesa(q0, x.d1val1);
    let q7 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q8 = f_mul_mesa(q0, x.d2val2);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = q2;
    unary.d2val1 = f_sub_mesa(f_mul_mesa(q1, x.d2val1), f_mul_mesa(q0, q3));
    unary.d1val1_d1val2 =
        f_sub_mesa(f_mul_mesa(q1, x.d1val1_d1val2), f_mul_mesa(q4, x.d1val1));
    unary.d2val2 = f_sub_mesa(f_mul_mesa(q1, x.d2val2), f_mul_mesa(q0, q5));
    unary.d3val1 = f_sub_mesa(
        f_sub_mesa(
            f_mul_mesa(q1, x.d3val1),
            f_mul_mesa(f_mul_mesa(3.0, q6), x.d2val1),
        ),
        f_mul_mesa(q1, pow3(x.d1val1)),
    );
    unary.d2val1_d1val2 = f_sub_mesa(
        f_sub_mesa(
            f_sub_mesa(f_mul_mesa(q1, x.d2val1_d1val2), f_mul_mesa(q2, q3)),
            f_mul_mesa(q4, x.d2val1),
        ),
        f_mul_mesa(q6, q7),
    );
    unary.d1val1_d2val2 = f_sub_mesa(
        f_sub_mesa(f_mul_mesa(q1, x.d1val1_d2val2), f_mul_mesa(q4, q7)),
        f_mul_mesa(x.d1val1, f_add_mesa(f_mul_mesa(q1, q5), q8)),
    );
    unary.d3val2 = f_sub_mesa(
        f_sub_mesa(
            f_mul_mesa(q1, x.d3val2),
            f_mul_mesa(f_mul_mesa(3.0, q8), x.d1val2),
        ),
        f_mul_mesa(q1, pow3(x.d1val2)),
    );
    unary
}

/// `cos_self` in the upstream module.
#[inline]
#[must_use]
pub fn cos_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = cos(x.val);
    let q1 = sin(x.val);
    let q2 = f_mul_mesa(q1, x.d1val2);
    let q3 = pow2(x.d1val1);
    let q4 = f_mul_mesa(q0, x.d1val2);
    let q5 = pow2(x.d1val2);
    let q6 = f_mul_mesa(q0, x.d1val1);
    let q7 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q8 = f_mul_mesa(q0, x.d2val2);
    unary.val = q0;
    unary.d1val1 = f_neg_bits(f_mul_mesa(q1, x.d1val1));
    unary.d1val2 = -q2;
    unary.d2val1 =
        f_sub_mesa(f_neg_bits(f_mul_mesa(q0, q3)), f_mul_mesa(q1, x.d2val1));
    unary.d1val1_d1val2 = f_sub_mesa(
        f_neg_bits(f_mul_mesa(q1, x.d1val1_d1val2)),
        f_mul_mesa(q4, x.d1val1),
    );
    unary.d2val2 =
        f_sub_mesa(f_neg_bits(f_mul_mesa(q0, q5)), f_mul_mesa(q1, x.d2val2));
    unary.d3val1 = f_add_mesa(
        f_mul_mesa(q1, pow3(x.d1val1)),
        f_sub_mesa(
            f_neg_bits(f_mul_mesa(f_mul_mesa(3.0, q6), x.d2val1)),
            f_mul_mesa(q1, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_sub_mesa(
        f_sub_mesa(
            f_sub_mesa(f_mul_mesa(q2, q3), f_mul_mesa(q1, x.d2val1_d1val2)),
            f_mul_mesa(q4, x.d2val1),
        ),
        f_mul_mesa(q6, q7),
    );
    unary.d1val1_d2val2 = f_add_mesa(
        f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(q1, q5), q8)),
        f_sub_mesa(
            f_neg_bits(f_mul_mesa(q1, x.d1val1_d2val2)),
            f_mul_mesa(q4, q7),
        ),
    );
    unary.d3val2 = f_add_mesa(
        f_mul_mesa(q1, pow3(x.d1val2)),
        f_sub_mesa(
            f_neg_bits(f_mul_mesa(f_mul_mesa(3.0, q8), x.d1val2)),
            f_mul_mesa(q1, x.d3val2),
        ),
    );
    unary
}

/// `tan_self` in the upstream module.
#[inline]
#[must_use]
pub fn tan_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = tan(x.val);
    let q1 = pow2(q0);
    let q2 = f_add_mesa(q1, 1.0);
    let q3 = powm1(pow2(cos(x.val)));
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(2.0, q0);
    let q6 = f_add_mesa(f_mul_mesa(q4, q5), x.d2val1);
    let q7 = f_mul_mesa(q5, x.d1val2);
    let q8 = pow2(x.d1val2);
    let q9 = f_mul_mesa(q0, x.d1val1);
    let q10 = pow3(x.d1val1);
    let q11 = f_mul_mesa(2.0, q3);
    let q12 = f_mul_mesa(4.0, q1);
    let q13 = f_mul_mesa(4.0, x.d1val1_d1val2);
    let q14 = f_mul_mesa(q0, x.d2val2);
    let q15 = pow3(x.d1val2);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q3, q6);
    unary.d1val1_d1val2 =
        f_mul_mesa(q3, f_add_mesa(f_mul_mesa(q7, x.d1val1), x.d1val1_d1val2));
    unary.d2val2 = f_mul_mesa(q3, f_add_mesa(f_mul_mesa(q5, q8), x.d2val2));
    unary.d3val1 = f_mul_mesa(
        q3,
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(6.0, q9), x.d2val1),
                    f_mul_mesa(q10, q11),
                ),
                f_mul_mesa(q10, q12),
            ),
            x.d3val1,
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q3,
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(q11, q4), x.d1val2),
                    f_mul_mesa(q13, q9),
                ),
                f_mul_mesa(q6, q7),
            ),
            x.d2val1_d1val2,
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q3,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(
                    f_mul_mesa(2.0, x.d1val1),
                    f_add_mesa(
                        f_add_mesa(f_mul_mesa(f_mul_mesa(2.0, q1), q8), q14),
                        f_mul_mesa(q3, q8),
                    ),
                ),
                f_mul_mesa(f_mul_mesa(q0, q13), x.d1val2),
            ),
            x.d1val1_d2val2,
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q3,
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(6.0, q14), x.d1val2),
                    f_mul_mesa(q11, q15),
                ),
                f_mul_mesa(q12, q15),
            ),
            x.d3val2,
        ),
    );
    unary
}

/// `sinpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn sinpi_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(PI, x.val);
    let q1 = sin(q0);
    let q2 = cos(q0);
    let q3 = f_mul_mesa(PI, q2);
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(PI, q1);
    let q6 = f_mul_mesa(q5, x.d1val2);
    let q7 = pow2(x.d1val2);
    let q8 = f_mul_mesa(q5, x.d1val1);
    let q9 = f_mul_mesa(q2, pow2(PI));
    let q10 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q11 = f_mul_mesa(q1, x.d2val2);
    unary.val = q1;
    unary.d1val1 = f_mul_mesa(q3, x.d1val1);
    unary.d1val2 = f_mul_mesa(q3, x.d1val2);
    unary.d2val1 = f_mul_mesa(
        PI,
        f_sub_mesa(f_mul_mesa(q2, x.d2val1), f_mul_mesa(q4, q5)),
    );
    unary.d1val1_d1val2 = f_mul_mesa(
        PI,
        f_sub_mesa(f_mul_mesa(q2, x.d1val1_d1val2), f_mul_mesa(q6, x.d1val1)),
    );
    unary.d2val2 = f_mul_mesa(
        PI,
        f_sub_mesa(f_mul_mesa(q2, x.d2val2), f_mul_mesa(q5, q7)),
    );
    unary.d3val1 = f_mul_mesa(
        PI,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q2, x.d3val1),
                f_mul_mesa(f_mul_mesa(3.0, q8), x.d2val1),
            ),
            f_mul_mesa(q9, pow3(x.d1val1)),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        PI,
        f_sub_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(q2, x.d2val1_d1val2),
                    f_mul_mesa(q10, q8),
                ),
                f_mul_mesa(f_mul_mesa(q4, q9), x.d1val2),
            ),
            f_mul_mesa(q6, x.d2val1),
        ),
    );
    unary.d1val1_d2val2 = f_neg_bits(f_mul_mesa(
        PI,
        f_sub_mesa(
            f_add_mesa(
                f_mul_mesa(
                    f_mul_mesa(PI, x.d1val1),
                    f_add_mesa(q11, f_mul_mesa(q3, q7)),
                ),
                f_mul_mesa(q10, q6),
            ),
            f_mul_mesa(q2, x.d1val1_d2val2),
        ),
    ));
    unary.d3val2 = f_mul_mesa(
        PI,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q2, x.d3val2),
                f_mul_mesa(f_mul_mesa(f_mul_mesa(3.0, PI), q11), x.d1val2),
            ),
            f_mul_mesa(q9, pow3(x.d1val2)),
        ),
    );
    unary
}

/// `cospi_self` in the upstream module.
#[inline]
#[must_use]
pub fn cospi_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(PI, x.val);
    let q1 = cos(q0);
    let q2 = sin(q0);
    let q3 = f_mul_mesa(PI, q2);
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(PI, q1);
    let q6 = f_mul_mesa(q5, x.d1val2);
    let q7 = pow2(x.d1val2);
    let q8 = f_mul_mesa(q5, x.d1val1);
    let q9 = f_mul_mesa(q2, pow2(PI));
    let q10 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q11 = f_mul_mesa(q1, x.d2val2);
    unary.val = q1;
    unary.d1val1 = f_neg_bits(f_mul_mesa(q3, x.d1val1));
    unary.d1val2 = f_neg_bits(f_mul_mesa(q3, x.d1val2));
    unary.d2val1 = f_neg_bits(f_mul_mesa(
        PI,
        f_add_mesa(f_mul_mesa(q2, x.d2val1), f_mul_mesa(q4, q5)),
    ));
    unary.d1val1_d1val2 = f_neg_bits(f_mul_mesa(
        PI,
        f_add_mesa(f_mul_mesa(q2, x.d1val1_d1val2), f_mul_mesa(q6, x.d1val1)),
    ));
    unary.d2val2 = f_neg_bits(f_mul_mesa(
        PI,
        f_add_mesa(f_mul_mesa(q2, x.d2val2), f_mul_mesa(q5, q7)),
    ));
    unary.d3val1 = f_mul_mesa(
        PI,
        f_add_mesa(
            f_mul_mesa(q9, pow3(x.d1val1)),
            f_sub_mesa(
                f_neg_bits(f_mul_mesa(f_mul_mesa(3.0, q8), x.d2val1)),
                f_mul_mesa(q2, x.d3val1),
            ),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        PI,
        f_sub_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_neg_bits(f_mul_mesa(q10, q8)),
                    f_mul_mesa(q2, x.d2val1_d1val2),
                ),
                f_mul_mesa(f_mul_mesa(q4, q9), x.d1val2),
            ),
            f_mul_mesa(q6, x.d2val1),
        ),
    );
    unary.d1val1_d2val2 = f_neg_bits(f_mul_mesa(
        PI,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q10, q6),
                f_mul_mesa(
                    f_mul_mesa(PI, x.d1val1),
                    f_sub_mesa(f_mul_mesa(q3, q7), q11),
                ),
            ),
            f_mul_mesa(q2, x.d1val1_d2val2),
        ),
    ));
    unary.d3val2 = f_mul_mesa(
        PI,
        f_add_mesa(
            f_sub_mesa(
                f_neg_bits(f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(3.0, PI), q11),
                    x.d1val2,
                )),
                f_mul_mesa(q2, x.d3val2),
            ),
            f_mul_mesa(q9, pow3(x.d1val2)),
        ),
    );
    unary
}

/// `tanpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn tanpi_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(PI, x.val);
    let q1 = tan(q0);
    let q2 = pow2(q1);
    let q3 = f_add_mesa(q2, 1.0);
    let q4 = f_mul_mesa(PI, q3);
    let q5 = f_mul_mesa(PI, q1);
    let q6 = f_mul_mesa(2.0, pow2(x.d1val1));
    let q7 = f_add_mesa(f_mul_mesa(q5, q6), x.d2val1);
    let q8 = f_mul_mesa(2.0, q5);
    let q9 = f_mul_mesa(q8, x.d1val2);
    let q10 = powm1(pow2(cos(q0)));
    let q11 = f_mul_mesa(PI, q10);
    let q12 = pow2(x.d1val2);
    let q13 = f_mul_mesa(6.0, q5);
    let q14 = pow2(PI);
    let q15 = f_mul_mesa(q14, pow3(x.d1val1));
    let q16 = f_mul_mesa(4.0, q2);
    let q17 = f_mul_mesa(2.0, q3);
    let q18 = f_mul_mesa(PI, x.d1val1);
    let q19 = f_mul_mesa(4.0, q1);
    let q20 = f_mul_mesa(q19, x.d1val1_d1val2);
    let q21 = f_mul_mesa(q14, pow3(x.d1val2));
    unary.val = q1;
    unary.d1val1 = f_mul_mesa(q4, x.d1val1);
    unary.d1val2 = f_mul_mesa(q4, x.d1val2);
    unary.d2val1 = f_mul_mesa(q4, q7);
    unary.d1val1_d1val2 =
        f_mul_mesa(q11, f_add_mesa(f_mul_mesa(q9, x.d1val1), x.d1val1_d1val2));
    unary.d2val2 = f_mul_mesa(q4, f_add_mesa(f_mul_mesa(q12, q8), x.d2val2));
    unary.d3val1 = f_mul_mesa(
        q4,
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(q13, x.d1val1), x.d2val1),
                    f_mul_mesa(q15, q16),
                ),
                f_mul_mesa(q15, q17),
            ),
            x.d3val1,
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q11,
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(f_mul_mesa(q10, q14), q6), x.d1val2),
                    f_mul_mesa(q18, q20),
                ),
                f_mul_mesa(q7, q9),
            ),
            x.d2val1_d1val2,
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q4,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(
                    f_mul_mesa(0.5, q18),
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(f_mul_mesa(4.0, q12), q4),
                            f_mul_mesa(
                                f_mul_mesa(f_mul_mesa(8.0, PI), q12),
                                q2,
                            ),
                        ),
                        f_mul_mesa(q19, x.d2val2),
                    ),
                ),
                f_mul_mesa(f_mul_mesa(PI, q20), x.d1val2),
            ),
            x.d1val1_d2val2,
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q4,
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(q13, x.d1val2), x.d2val2),
                    f_mul_mesa(q16, q21),
                ),
                f_mul_mesa(q17, q21),
            ),
            x.d3val2,
        ),
    );
    unary
}

/// `sinh_self` in the upstream module.
#[inline]
#[must_use]
pub fn sinh_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = sinh(x.val);
    let q1 = cosh(x.val);
    let q2 = f_mul_mesa(q1, x.d1val2);
    let q3 = pow2(x.d1val1);
    let q4 = f_mul_mesa(q0, x.d1val2);
    let q5 = pow2(x.d1val2);
    let q6 = f_mul_mesa(q0, x.d1val1);
    let q7 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q8 = f_mul_mesa(q0, x.d2val2);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = q2;
    unary.d2val1 = f_add_mesa(f_mul_mesa(q0, q3), f_mul_mesa(q1, x.d2val1));
    unary.d1val1_d1val2 =
        f_add_mesa(f_mul_mesa(q1, x.d1val1_d1val2), f_mul_mesa(q4, x.d1val1));
    unary.d2val2 = f_add_mesa(f_mul_mesa(q0, q5), f_mul_mesa(q1, x.d2val2));
    unary.d3val1 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(3.0, q6), x.d2val1),
            f_mul_mesa(q1, x.d3val1),
        ),
        f_mul_mesa(q1, pow3(x.d1val1)),
    );
    unary.d2val1_d1val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q1, x.d2val1_d1val2), f_mul_mesa(q2, q3)),
            f_mul_mesa(q4, x.d2val1),
        ),
        f_mul_mesa(q6, q7),
    );
    unary.d1val1_d2val2 = f_add_mesa(
        f_add_mesa(f_mul_mesa(q1, x.d1val1_d2val2), f_mul_mesa(q4, q7)),
        f_mul_mesa(x.d1val1, f_add_mesa(f_mul_mesa(q1, q5), q8)),
    );
    unary.d3val2 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(3.0, q8), x.d1val2),
            f_mul_mesa(q1, x.d3val2),
        ),
        f_mul_mesa(q1, pow3(x.d1val2)),
    );
    unary
}

/// `cosh_self` in the upstream module.
#[inline]
#[must_use]
pub fn cosh_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = cosh(x.val);
    let q1 = sinh(x.val);
    let q2 = f_mul_mesa(q1, x.d1val2);
    let q3 = pow2(x.d1val1);
    let q4 = f_mul_mesa(q0, x.d1val2);
    let q5 = pow2(x.d1val2);
    let q6 = f_mul_mesa(q0, x.d1val1);
    let q7 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q8 = f_mul_mesa(q0, x.d2val2);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = q2;
    unary.d2val1 = f_add_mesa(f_mul_mesa(q0, q3), f_mul_mesa(q1, x.d2val1));
    unary.d1val1_d1val2 =
        f_add_mesa(f_mul_mesa(q1, x.d1val1_d1val2), f_mul_mesa(q4, x.d1val1));
    unary.d2val2 = f_add_mesa(f_mul_mesa(q0, q5), f_mul_mesa(q1, x.d2val2));
    unary.d3val1 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(3.0, q6), x.d2val1),
            f_mul_mesa(q1, x.d3val1),
        ),
        f_mul_mesa(q1, pow3(x.d1val1)),
    );
    unary.d2val1_d1val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q1, x.d2val1_d1val2), f_mul_mesa(q2, q3)),
            f_mul_mesa(q4, x.d2val1),
        ),
        f_mul_mesa(q6, q7),
    );
    unary.d1val1_d2val2 = f_add_mesa(
        f_add_mesa(f_mul_mesa(q1, x.d1val1_d2val2), f_mul_mesa(q4, q7)),
        f_mul_mesa(x.d1val1, f_add_mesa(f_mul_mesa(q1, q5), q8)),
    );
    unary.d3val2 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(3.0, q8), x.d1val2),
            f_mul_mesa(q1, x.d3val2),
        ),
        f_mul_mesa(q1, pow3(x.d1val2)),
    );
    unary
}

/// `tanh_self` in the upstream module.
#[inline]
#[must_use]
pub fn tanh_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = tanh(x.val);
    let q1 = pow2(q0);
    let q2 = f_sub_mesa(q1, 1.0);
    let q3 = powm1(pow2(cosh(x.val)));
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(2.0, q0);
    let q6 = f_sub_mesa(f_mul_mesa(q4, q5), x.d2val1);
    let q7 = f_mul_mesa(q5, x.d1val2);
    let q8 = pow2(x.d1val2);
    let q9 = pow3(x.d1val1);
    let q10 = f_mul_mesa(q0, x.d1val1);
    let q11 = f_mul_mesa(6.0, q1);
    let q12 = f_mul_mesa(4.0, x.d1val1_d1val2);
    let q13 = f_mul_mesa(q8, x.d1val1);
    let q14 = f_mul_mesa(q0, x.d1val2);
    let q15 = pow3(x.d1val2);
    unary.val = q0;
    unary.d1val1 = f_neg_bits(f_mul_mesa(q2, x.d1val1));
    unary.d1val2 = f_neg_bits(f_mul_mesa(q2, x.d1val2));
    unary.d2val1 = f_neg_bits(f_mul_mesa(q3, q6));
    unary.d1val1_d1val2 = f_neg_bits(f_mul_mesa(
        q3,
        f_sub_mesa(f_mul_mesa(q7, x.d1val1), x.d1val1_d1val2),
    ));
    unary.d2val2 =
        f_neg_bits(f_mul_mesa(q3, f_sub_mesa(f_mul_mesa(q5, q8), x.d2val2)));
    unary.d3val1 = f_mul_mesa(
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_neg_bits(f_mul_mesa(2.0, q9)),
                    f_mul_mesa(f_mul_mesa(6.0, q10), x.d2val1),
                ),
                f_mul_mesa(q11, q9),
            ),
            x.d3val1,
        ),
        q3,
    );
    unary.d2val1_d1val2 = f_neg_bits(f_mul_mesa(
        q3,
        f_sub_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(f_mul_mesa(2.0, q3), q4), x.d1val2),
                    f_mul_mesa(q10, q12),
                ),
                f_mul_mesa(q6, q7),
            ),
            x.d2val1_d1val2,
        ),
    ));
    unary.d1val1_d2val2 = f_neg_bits(f_mul_mesa(
        q3,
        f_sub_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_sub_mesa(f_mul_mesa(2.0, q13), f_mul_mesa(q11, q13)),
                    f_mul_mesa(q12, q14),
                ),
                f_mul_mesa(f_mul_mesa(q5, x.d1val1), x.d2val2),
            ),
            x.d1val1_d2val2,
        ),
    ));
    unary.d3val2 = f_mul_mesa(
        q3,
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_neg_bits(f_mul_mesa(2.0, q15)),
                    f_mul_mesa(f_mul_mesa(6.0, q14), x.d2val2),
                ),
                f_mul_mesa(q11, q15),
            ),
            x.d3val2,
        ),
    );
    unary
}

/// `asin_self` in the upstream module.
#[inline]
#[must_use]
pub fn asin_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_sub_mesa(1.0, q0);
    let q2 = powm1(f_sqrt(q1));
    let q3 = powm1(pow3(f_sqrt(q1)));
    let q4 = pow2(x.d1val1);
    let q5 = f_sub_mesa(q0, 1.0);
    let q6 = f_sub_mesa(f_mul_mesa(q4, x.val), f_mul_mesa(q5, x.d2val1));
    let q7 = f_mul_mesa(x.d1val1, x.d1val2);
    let q8 = pow2(x.d1val2);
    let q9 = powm1(pow5(f_sqrt(q1)));
    let q10 = f_mul_mesa(3.0, q0);
    let q11 = pow2(q5);
    let q12 = f_mul_mesa(q5, x.d1val1);
    let q13 = f_mul_mesa(f_mul_mesa(2.0, x.d1val1_d1val2), x.val);
    let q14 = f_mul_mesa(q5, x.d1val2);
    let q15 = f_mul_mesa(x.d2val2, x.val);
    unary.val = asin(x.val);
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q3, q6);
    unary.d1val1_d1val2 = f_mul_mesa(
        q3,
        f_add_mesa(f_mul_mesa(q1, x.d1val1_d1val2), f_mul_mesa(q7, x.val)),
    );
    unary.d2val2 = f_mul_mesa(
        q3,
        f_sub_mesa(f_mul_mesa(q8, x.val), f_mul_mesa(q5, x.d2val2)),
    );
    unary.d3val1 = f_mul_mesa(
        q9,
        f_sub_mesa(
            f_add_mesa(
                f_mul_mesa(q10, pow3(x.d1val1)),
                f_mul_mesa(q11, x.d3val1),
            ),
            f_mul_mesa(
                q12,
                f_add_mesa(f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val), q4),
            ),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(f_mul_mesa(q1, q6), x.d1val2), x.val),
            f_mul_mesa(
                q5,
                f_add_mesa(
                    f_sub_mesa(
                        f_neg_bits(f_mul_mesa(
                            f_mul_mesa(f_mul_mesa(2.0, q0), q4),
                            x.d1val2,
                        )),
                        f_mul_mesa(q11, x.d2val1_d1val2),
                    ),
                    f_mul_mesa(q12, f_add_mesa(q13, q7)),
                ),
            ),
        ),
        powm1(pow7(f_sqrt(q1))),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_sub_mesa(
            f_sub_mesa(f_mul_mesa(q11, x.d1val1_d2val2), f_mul_mesa(q13, q14)),
            f_mul_mesa(
                x.d1val1,
                f_sub_mesa(
                    f_mul_mesa(q5, f_add_mesa(q15, q8)),
                    f_mul_mesa(q10, q8),
                ),
            ),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_sub_mesa(
            f_add_mesa(
                f_mul_mesa(q10, pow3(x.d1val2)),
                f_mul_mesa(q11, x.d3val2),
            ),
            f_mul_mesa(q14, f_add_mesa(f_mul_mesa(3.0, q15), q8)),
        ),
    );
    unary
}

/// `acos_self` in the upstream module.
#[inline]
#[must_use]
pub fn acos_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_sub_mesa(1.0, q0);
    let q2 = powm1(f_sqrt(q1));
    let q3 = powm1(pow3(f_sqrt(q1)));
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(q4, x.val);
    let q6 = f_sub_mesa(q0, 1.0);
    let q7 = f_mul_mesa(q6, x.d2val1);
    let q8 = f_mul_mesa(x.d1val1, x.d1val2);
    let q9 = f_mul_mesa(q6, x.d1val1_d1val2);
    let q10 = pow2(x.d1val2);
    let q11 = powm1(pow7(f_sqrt(q1)));
    let q12 = pow3(q6);
    let q13 = f_mul_mesa(3.0, q0);
    let q14 = f_mul_mesa(q1, q13);
    let q15 = pow2(q6);
    let q16 = f_mul_mesa(2.0, x.val);
    let q17 = f_mul_mesa(x.d2val2, x.val);
    unary.val = acos(x.val);
    unary.d1val1 = f_neg_bits(f_mul_mesa(q2, x.d1val1));
    unary.d1val2 = f_neg_bits(f_mul_mesa(q2, x.d1val2));
    unary.d2val1 = f_mul_mesa(q3, f_sub_mesa(q7, q5));
    unary.d1val1_d1val2 =
        f_neg_bits(f_mul_mesa(q3, f_sub_mesa(f_mul_mesa(q8, x.val), q9)));
    unary.d2val2 = f_mul_mesa(
        q3,
        f_sub_mesa(f_mul_mesa(q6, x.d2val2), f_mul_mesa(q10, x.val)),
    );
    unary.d3val1 = f_mul_mesa(
        q11,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q12, x.d3val1),
                f_mul_mesa(q14, pow3(x.d1val1)),
            ),
            f_mul_mesa(
                f_mul_mesa(q15, x.d1val1),
                f_add_mesa(f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val), q4),
            ),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q11,
        f_sub_mesa(
            f_mul_mesa(
                q6,
                f_sub_mesa(
                    f_add_mesa(
                        f_mul_mesa(
                            f_mul_mesa(f_mul_mesa(2.0, q0), q4),
                            x.d1val2,
                        ),
                        f_mul_mesa(q15, x.d2val1_d1val2),
                    ),
                    f_mul_mesa(
                        f_mul_mesa(q6, x.d1val1),
                        f_add_mesa(f_mul_mesa(q16, x.d1val1_d1val2), q8),
                    ),
                ),
            ),
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(q1, x.d1val2), x.val),
                f_sub_mesa(q5, q7),
            ),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(f_mul_mesa(q16, q9), x.d1val2),
                f_mul_mesa(q15, x.d1val1_d2val2),
            ),
            f_mul_mesa(
                x.d1val1,
                f_sub_mesa(
                    f_mul_mesa(q6, f_add_mesa(q10, q17)),
                    f_mul_mesa(q10, q13),
                ),
            ),
        ),
        powm1(pow5(f_sqrt(q1))),
    );
    unary.d3val2 = f_mul_mesa(
        q11,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q12, x.d3val2),
                f_mul_mesa(q14, pow3(x.d1val2)),
            ),
            f_mul_mesa(
                f_mul_mesa(q15, x.d1val2),
                f_add_mesa(f_mul_mesa(3.0, q17), q10),
            ),
        ),
    );
    unary
}

/// `atan_self` in the upstream module.
#[inline]
#[must_use]
pub fn atan_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_add_mesa(q0, 1.0);
    let q2 = powm1(q1);
    let q3 = pow2(q1);
    let q4 = powm1(q3);
    let q5 = pow2(x.d1val1);
    let q6 = f_mul_mesa(2.0, x.val);
    let q7 = f_mul_mesa(q5, q6);
    let q8 = f_mul_mesa(q1, x.d2val1);
    let q9 = f_mul_mesa(x.d1val1, x.d1val2);
    let q10 = f_mul_mesa(q1, x.d1val1_d1val2);
    let q11 = pow2(x.d1val2);
    let q12 = powm1(pow3(q1));
    let q13 = f_mul_mesa(8.0, q0);
    let q14 = f_mul_mesa(2.0, x.d1val1);
    let q15 = f_mul_mesa(q1, q14);
    let q16 = f_mul_mesa(4.0, q0);
    let q17 = f_mul_mesa(x.d2val2, x.val);
    unary.val = atan(x.val);
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q4, f_sub_mesa(q8, q7));
    unary.d1val1_d1val2 = f_mul_mesa(q4, f_sub_mesa(q10, f_mul_mesa(q6, q9)));
    unary.d2val2 = f_mul_mesa(
        q4,
        f_sub_mesa(f_mul_mesa(q1, x.d2val2), f_mul_mesa(q11, q6)),
    );
    unary.d3val1 = f_mul_mesa(
        q12,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q13, pow3(x.d1val1)),
                f_mul_mesa(
                    q15,
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val),
                        q5,
                    ),
                ),
            ),
            f_mul_mesa(q3, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q12,
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(q16, q5), x.d1val2),
                    f_mul_mesa(
                        q15,
                        f_add_mesa(f_mul_mesa(q6, x.d1val1_d1val2), q9),
                    ),
                ),
                f_mul_mesa(q3, x.d2val1_d1val2),
            ),
            f_mul_mesa(f_mul_mesa(q6, x.d1val2), f_sub_mesa(q7, q8)),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        f_add_mesa(
            f_sub_mesa(
                f_neg_bits(f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(4.0, q10), x.d1val2),
                    x.val,
                )),
                f_mul_mesa(
                    q14,
                    f_sub_mesa(
                        f_mul_mesa(q1, f_add_mesa(q11, q17)),
                        f_mul_mesa(q11, q16),
                    ),
                ),
            ),
            f_mul_mesa(q3, x.d1val1_d2val2),
        ),
        q12,
    );
    unary.d3val2 = f_mul_mesa(
        q12,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q13, pow3(x.d1val2)),
                f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, q1), x.d1val2),
                    f_add_mesa(f_mul_mesa(3.0, q17), q11),
                ),
            ),
            f_mul_mesa(q3, x.d3val2),
        ),
    );
    unary
}

/// `asinpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn asinpi_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(PI);
    let q1 = pow2(x.val);
    let q2 = f_sub_mesa(1.0, q1);
    let q3 = f_mul_mesa(q0, powm1(f_sqrt(q2)));
    let q4 = pow2(x.d1val1);
    let q5 = f_sub_mesa(q1, 1.0);
    let q6 = f_mul_mesa(q0, powm1(pow3(f_sqrt(q2))));
    let q7 = f_mul_mesa(x.d1val2, x.val);
    let q8 = pow2(x.d1val2);
    let q9 = f_mul_mesa(3.0, q1);
    let q10 = pow2(q5);
    let q11 = f_mul_mesa(q0, powm1(pow5(f_sqrt(q2))));
    let q12 = pow4(x.val);
    let q13 = f_mul_mesa(2.0, q1);
    let q14 = f_mul_mesa(q4, x.d1val2);
    let q15 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q16 = f_mul_mesa(q15, x.d1val1);
    let q17 = pow3(x.val);
    let q18 = f_mul_mesa(x.d2val2, x.val);
    unary.val = f_mul_mesa(q0, asin(x.val));
    unary.d1val1 = f_mul_mesa(q3, x.d1val1);
    unary.d1val2 = f_mul_mesa(q3, x.d1val2);
    unary.d2val1 = f_mul_mesa(
        q6,
        f_sub_mesa(f_mul_mesa(q4, x.val), f_mul_mesa(q5, x.d2val1)),
    );
    unary.d1val1_d1val2 = f_mul_mesa(
        q6,
        f_add_mesa(f_mul_mesa(q2, x.d1val1_d1val2), f_mul_mesa(q7, x.d1val1)),
    );
    unary.d2val2 = f_mul_mesa(
        q6,
        f_sub_mesa(f_mul_mesa(q8, x.val), f_mul_mesa(q5, x.d2val2)),
    );
    unary.d3val1 = f_mul_mesa(
        q11,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q10, x.d3val1),
                f_mul_mesa(
                    f_mul_mesa(q5, x.d1val1),
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val),
                        q4,
                    ),
                ),
            ),
            f_mul_mesa(q9, pow3(x.d1val1)),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        f_mul_mesa(
            q3,
            f_add_mesa(
                f_add_mesa(
                    f_sub_mesa(
                        f_add_mesa(
                            f_sub_mesa(
                                f_add_mesa(
                                    f_sub_mesa(
                                        f_add_mesa(
                                            f_mul_mesa(q12, x.d2val1_d1val2),
                                            f_mul_mesa(q13, q14),
                                        ),
                                        f_mul_mesa(q13, x.d2val1_d1val2),
                                    ),
                                    q14,
                                ),
                                f_mul_mesa(q16, q17),
                            ),
                            f_mul_mesa(q16, x.val),
                        ),
                        f_mul_mesa(f_mul_mesa(q17, x.d1val2), x.d2val1),
                    ),
                    f_mul_mesa(q7, x.d2val1),
                ),
                x.d2val1_d1val2,
            ),
        ),
        powm1(f_add_mesa(f_sub_mesa(q12, q13), 1.0)),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q11,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q10, x.d1val1_d2val2),
                f_mul_mesa(f_mul_mesa(q15, q5), q7),
            ),
            f_mul_mesa(
                x.d1val1,
                f_sub_mesa(
                    f_mul_mesa(q5, f_add_mesa(q18, q8)),
                    f_mul_mesa(q8, q9),
                ),
            ),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q11,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q10, x.d3val2),
                f_mul_mesa(
                    f_mul_mesa(q5, x.d1val2),
                    f_add_mesa(f_mul_mesa(3.0, q18), q8),
                ),
            ),
            f_mul_mesa(q9, pow3(x.d1val2)),
        ),
    );
    unary
}

/// `acospi_self` in the upstream module.
#[inline]
#[must_use]
pub fn acospi_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(PI);
    let q1 = pow2(x.val);
    let q2 = f_sub_mesa(1.0, q1);
    let q3 = f_mul_mesa(q0, powm1(f_sqrt(q2)));
    let q4 = pow2(x.d1val1);
    let q5 = f_sub_mesa(q1, 1.0);
    let q6 = f_mul_mesa(q0, powm1(pow3(f_sqrt(q2))));
    let q7 = f_mul_mesa(x.d1val2, x.val);
    let q8 = f_mul_mesa(q5, x.d1val1_d1val2);
    let q9 = pow2(x.d1val2);
    let q10 = pow3(q5);
    let q11 = f_mul_mesa(3.0, q1);
    let q12 = f_mul_mesa(q1, f_sub_mesa(3.0, q11));
    let q13 = pow2(q5);
    let q14 = f_mul_mesa(q0, powm1(pow7(f_sqrt(q2))));
    let q15 = pow4(x.val);
    let q16 = f_mul_mesa(2.0, q1);
    let q17 = f_mul_mesa(f_mul_mesa(2.0, x.d1val1), x.d1val1_d1val2);
    let q18 = f_mul_mesa(q4, x.d1val2);
    let q19 = pow3(x.val);
    let q20 = f_mul_mesa(x.d2val2, x.val);
    unary.val = f_mul_mesa(q0, acos(x.val));
    unary.d1val1 = f_neg_bits(f_mul_mesa(q3, x.d1val1));
    unary.d1val2 = f_neg_bits(f_mul_mesa(q3, x.d1val2));
    unary.d2val1 = f_mul_mesa(
        q6,
        f_sub_mesa(f_mul_mesa(q5, x.d2val1), f_mul_mesa(q4, x.val)),
    );
    unary.d1val1_d1val2 =
        f_neg_bits(f_mul_mesa(q6, f_sub_mesa(f_mul_mesa(q7, x.d1val1), q8)));
    unary.d2val2 = f_mul_mesa(
        q6,
        f_sub_mesa(f_mul_mesa(q5, x.d2val2), f_mul_mesa(q9, x.val)),
    );
    unary.d3val1 = f_mul_mesa(
        q14,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q10, x.d3val1),
                f_mul_mesa(q12, pow3(x.d1val1)),
            ),
            f_mul_mesa(
                f_mul_mesa(q13, x.d1val1),
                f_add_mesa(f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val), q4),
            ),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        f_mul_mesa(
            q3,
            f_sub_mesa(
                f_sub_mesa(
                    f_add_mesa(
                        f_sub_mesa(
                            f_sub_mesa(
                                f_add_mesa(
                                    f_add_mesa(
                                        f_sub_mesa(
                                            f_neg_bits(f_mul_mesa(
                                                q15,
                                                x.d2val1_d1val2,
                                            )),
                                            f_mul_mesa(q16, q18),
                                        ),
                                        f_mul_mesa(q16, x.d2val1_d1val2),
                                    ),
                                    f_mul_mesa(q17, q19),
                                ),
                                f_mul_mesa(q17, x.val),
                            ),
                            q18,
                        ),
                        f_mul_mesa(f_mul_mesa(q19, x.d1val2), x.d2val1),
                    ),
                    f_mul_mesa(q7, x.d2val1),
                ),
                x.d2val1_d1val2,
            ),
        ),
        powm1(f_add_mesa(f_sub_mesa(q15, q16), 1.0)),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        f_mul_mesa(
            q0,
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, q7), q8),
                    f_mul_mesa(q13, x.d1val1_d2val2),
                ),
                f_mul_mesa(
                    x.d1val1,
                    f_sub_mesa(
                        f_mul_mesa(q5, f_add_mesa(q20, q9)),
                        f_mul_mesa(q11, q9),
                    ),
                ),
            ),
        ),
        powm1(pow5(f_sqrt(q2))),
    );
    unary.d3val2 = f_mul_mesa(
        q14,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q10, x.d3val2),
                f_mul_mesa(q12, pow3(x.d1val2)),
            ),
            f_mul_mesa(
                f_mul_mesa(q13, x.d1val2),
                f_add_mesa(f_mul_mesa(3.0, q20), q9),
            ),
        ),
    );
    unary
}

/// `atanpi_self` in the upstream module.
#[inline]
#[must_use]
pub fn atanpi_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_mul_mesa(PI, q0);
    let q2 = powm1(f_add_mesa(PI, q1));
    let q3 = pow2(x.d1val1);
    let q4 = f_mul_mesa(2.0, x.val);
    let q5 = pow4(x.val);
    let q6 = f_mul_mesa(PI, q5);
    let q7 = powm1(f_add_mesa(f_add_mesa(f_mul_mesa(2.0, q1), PI), q6));
    let q8 = f_mul_mesa(q4, x.d1val2);
    let q9 = pow2(x.d1val2);
    let q10 = powm1(f_add_mesa(
        f_add_mesa(
            f_add_mesa(f_mul_mesa(3.0, q1), f_mul_mesa(3.0, q6)),
            f_mul_mesa(PI, pow6(x.val)),
        ),
        PI,
    ));
    let q11 = pow3(x.d1val1);
    let q12 = f_mul_mesa(x.d1val1, x.val);
    let q13 = f_mul_mesa(6.0, x.d2val1);
    let q14 = f_mul_mesa(2.0, q0);
    let q15 = pow3(x.val);
    let q16 = f_mul_mesa(q15, x.d1val1);
    let q17 = f_mul_mesa(6.0, q0);
    let q18 = f_mul_mesa(4.0, x.d1val1_d1val2);
    let q19 = f_mul_mesa(2.0, x.d1val2);
    let q20 = f_mul_mesa(q18, x.d1val2);
    let q21 = f_mul_mesa(2.0, x.d1val1);
    let q22 = f_mul_mesa(q15, x.d2val2);
    let q23 = pow3(x.d1val2);
    let q24 = f_mul_mesa(6.0, x.d1val2);
    unary.val = f_mul_mesa(powm1(PI), atan(x.val));
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(
        q7,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q0, x.d2val1), f_mul_mesa(q3, q4)),
            x.d2val1,
        ),
    );
    unary.d1val1_d1val2 = f_mul_mesa(
        q7,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q0, x.d1val1_d1val2),
                f_mul_mesa(q8, x.d1val1),
            ),
            x.d1val1_d1val2,
        ),
    );
    unary.d2val2 = f_mul_mesa(
        q7,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q0, x.d2val2), f_mul_mesa(q4, q9)),
            x.d2val2,
        ),
    );
    unary.d3val1 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_sub_mesa(
                        f_sub_mesa(
                            f_sub_mesa(
                                f_mul_mesa(q11, q17),
                                f_mul_mesa(2.0, q11),
                            ),
                            f_mul_mesa(q12, q13),
                        ),
                        f_mul_mesa(q13, q16),
                    ),
                    f_mul_mesa(q14, x.d3val1),
                ),
                f_mul_mesa(q5, x.d3val1),
            ),
            x.d3val1,
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_sub_mesa(
                        f_add_mesa(
                            f_sub_mesa(
                                f_sub_mesa(
                                    f_sub_mesa(
                                        f_mul_mesa(q14, x.d2val1_d1val2),
                                        f_mul_mesa(q12, q18),
                                    ),
                                    f_mul_mesa(f_mul_mesa(q15, q19), x.d2val1),
                                ),
                                f_mul_mesa(q16, q18),
                            ),
                            f_mul_mesa(f_mul_mesa(q17, q3), x.d1val2),
                        ),
                        f_mul_mesa(q19, q3),
                    ),
                    f_mul_mesa(q5, x.d2val1_d1val2),
                ),
                f_mul_mesa(q8, x.d2val1),
            ),
            x.d2val1_d1val2,
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_sub_mesa(
                        f_sub_mesa(
                            f_sub_mesa(
                                f_add_mesa(
                                    f_sub_mesa(
                                        f_mul_mesa(q14, x.d1val1_d2val2),
                                        f_mul_mesa(q15, q20),
                                    ),
                                    f_mul_mesa(f_mul_mesa(q17, q9), x.d1val1),
                                ),
                                f_mul_mesa(q20, x.val),
                            ),
                            f_mul_mesa(q21, q22),
                        ),
                        f_mul_mesa(q21, q9),
                    ),
                    f_mul_mesa(f_mul_mesa(q4, x.d1val1), x.d2val2),
                ),
                f_mul_mesa(q5, x.d1val1_d2val2),
            ),
            x.d1val1_d2val2,
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_sub_mesa(
                        f_add_mesa(
                            f_sub_mesa(
                                f_mul_mesa(q14, x.d3val2),
                                f_mul_mesa(2.0, q23),
                            ),
                            f_mul_mesa(q17, q23),
                        ),
                        f_mul_mesa(q22, q24),
                    ),
                    f_mul_mesa(f_mul_mesa(q24, x.d2val2), x.val),
                ),
                f_mul_mesa(q5, x.d3val2),
            ),
            x.d3val2,
        ),
    );
    unary
}

/// `asinh_self` in the upstream module.
#[inline]
#[must_use]
pub fn asinh_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_add_mesa(q0, 1.0);
    let q2 = powm1(f_sqrt(q1));
    let q3 = powm1(pow3(f_sqrt(q1)));
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(q4, x.val);
    let q6 = f_mul_mesa(q1, x.d2val1);
    let q7 = f_mul_mesa(x.d1val1, x.d1val2);
    let q8 = f_mul_mesa(q1, x.d1val1_d1val2);
    let q9 = pow2(x.d1val2);
    let q10 = powm1(pow5(f_sqrt(q1)));
    let q11 = f_mul_mesa(3.0, q0);
    let q12 = pow2(q1);
    let q13 = f_mul_mesa(q1, x.d1val1);
    let q14 = f_mul_mesa(x.d1val2, x.val);
    let q15 = f_mul_mesa(x.d2val2, x.val);
    unary.val = asinh(x.val);
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q3, f_sub_mesa(q6, q5));
    unary.d1val1_d1val2 = f_mul_mesa(q3, f_sub_mesa(q8, f_mul_mesa(q7, x.val)));
    unary.d2val2 = f_mul_mesa(
        q3,
        f_sub_mesa(f_mul_mesa(q1, x.d2val2), f_mul_mesa(q9, x.val)),
    );
    unary.d3val1 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_add_mesa(
                f_mul_mesa(q11, pow3(x.d1val1)),
                f_mul_mesa(q12, x.d3val1),
            ),
            f_mul_mesa(
                q13,
                f_add_mesa(f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val), q4),
            ),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(f_mul_mesa(2.0, q0), q4), x.d1val2),
                    f_mul_mesa(q12, x.d2val1_d1val2),
                ),
                f_mul_mesa(
                    q13,
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(2.0, x.d1val1_d1val2), x.val),
                        q7,
                    ),
                ),
            ),
            f_mul_mesa(q14, f_sub_mesa(q5, q6)),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q12, x.d1val1_d2val2),
                f_mul_mesa(f_mul_mesa(2.0, q14), q8),
            ),
            f_mul_mesa(
                x.d1val1,
                f_sub_mesa(
                    f_mul_mesa(q1, f_add_mesa(q15, q9)),
                    f_mul_mesa(q11, q9),
                ),
            ),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q11, pow3(x.d1val2)),
                f_mul_mesa(
                    f_mul_mesa(q1, x.d1val2),
                    f_add_mesa(f_mul_mesa(3.0, q15), q9),
                ),
            ),
            f_mul_mesa(q12, x.d3val2),
        ),
    );
    unary
}

/// `acosh_self` in the upstream module.
#[inline]
#[must_use]
pub fn acosh_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_sub_mesa(q0, 1.0);
    let q2 = powm1(f_sqrt(q1));
    let q3 = powm1(pow3(f_sqrt(q1)));
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(q4, x.val);
    let q6 = f_mul_mesa(q1, x.d2val1);
    let q7 = f_mul_mesa(x.d1val1, x.d1val2);
    let q8 = f_mul_mesa(q1, x.d1val1_d1val2);
    let q9 = pow2(x.d1val2);
    let q10 = powm1(pow5(f_sqrt(q1)));
    let q11 = f_mul_mesa(3.0, q0);
    let q12 = pow2(q1);
    let q13 = f_mul_mesa(q1, x.d1val1);
    let q14 = f_mul_mesa(x.d1val2, x.val);
    let q15 = f_mul_mesa(x.d2val2, x.val);
    unary.val = acosh(x.val);
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q3, f_sub_mesa(q6, q5));
    unary.d1val1_d1val2 = f_mul_mesa(q3, f_sub_mesa(q8, f_mul_mesa(q7, x.val)));
    unary.d2val2 = f_mul_mesa(
        q3,
        f_sub_mesa(f_mul_mesa(q1, x.d2val2), f_mul_mesa(q9, x.val)),
    );
    unary.d3val1 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_add_mesa(
                f_mul_mesa(q11, pow3(x.d1val1)),
                f_mul_mesa(q12, x.d3val1),
            ),
            f_mul_mesa(
                q13,
                f_add_mesa(f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val), q4),
            ),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(f_mul_mesa(2.0, q0), q4), x.d1val2),
                    f_mul_mesa(q12, x.d2val1_d1val2),
                ),
                f_mul_mesa(
                    q13,
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(2.0, x.d1val1_d1val2), x.val),
                        q7,
                    ),
                ),
            ),
            f_mul_mesa(q14, f_sub_mesa(q5, q6)),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(q12, x.d1val1_d2val2),
                f_mul_mesa(f_mul_mesa(2.0, q14), q8),
            ),
            f_mul_mesa(
                x.d1val1,
                f_sub_mesa(
                    f_mul_mesa(q1, f_add_mesa(q15, q9)),
                    f_mul_mesa(q11, q9),
                ),
            ),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q11, pow3(x.d1val2)),
                f_mul_mesa(
                    f_mul_mesa(q1, x.d1val2),
                    f_add_mesa(f_mul_mesa(3.0, q15), q9),
                ),
            ),
            f_mul_mesa(q12, x.d3val2),
        ),
    );
    unary
}

/// `atanh_self` in the upstream module.
#[inline]
#[must_use]
pub fn atanh_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_sub_mesa(q0, 1.0);
    let q2 = powm1(q1);
    let q3 = pow2(q1);
    let q4 = powm1(q3);
    let q5 = pow2(x.d1val1);
    let q6 = f_mul_mesa(2.0, x.val);
    let q7 = f_sub_mesa(f_mul_mesa(q5, q6), f_mul_mesa(q1, x.d2val1));
    let q8 = f_mul_mesa(x.d1val1, x.d1val2);
    let q9 = f_mul_mesa(q1, x.d1val1_d1val2);
    let q10 = pow2(x.d1val2);
    let q11 = powm1(pow4(q1));
    let q12 = pow3(q1);
    let q13 = f_mul_mesa(f_mul_mesa(8.0, q0), f_sub_mesa(1.0, q0));
    let q14 = f_mul_mesa(2.0, x.d1val1);
    let q15 = powm1(q12);
    let q16 = f_mul_mesa(4.0, q0);
    let q17 = f_mul_mesa(x.d2val2, x.val);
    unary.val = atanh(x.val);
    unary.d1val1 = f_neg_bits(f_mul_mesa(q2, x.d1val1));
    unary.d1val2 = f_neg_bits(f_mul_mesa(q2, x.d1val2));
    unary.d2val1 = f_mul_mesa(q4, q7);
    unary.d1val1_d1val2 = f_mul_mesa(q4, f_sub_mesa(f_mul_mesa(q6, q8), q9));
    unary.d2val2 = f_mul_mesa(
        q4,
        f_sub_mesa(f_mul_mesa(q10, q6), f_mul_mesa(q1, x.d2val2)),
    );
    unary.d3val1 = f_mul_mesa(
        q11,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q13, pow3(x.d1val1)),
                f_mul_mesa(q12, x.d3val1),
            ),
            f_mul_mesa(
                f_mul_mesa(q14, q3),
                f_add_mesa(f_mul_mesa(f_mul_mesa(3.0, x.d2val1), x.val), q5),
            ),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q15,
        f_sub_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(
                        f_mul_mesa(q1, q14),
                        f_add_mesa(f_mul_mesa(q6, x.d1val1_d1val2), q8),
                    ),
                    f_mul_mesa(f_mul_mesa(q16, q5), x.d1val2),
                ),
                f_mul_mesa(q3, x.d2val1_d1val2),
            ),
            f_mul_mesa(f_mul_mesa(q6, q7), x.d1val2),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q15,
        f_sub_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(f_mul_mesa(4.0, q9), x.d1val2), x.val),
                f_mul_mesa(
                    q14,
                    f_sub_mesa(
                        f_mul_mesa(q1, f_add_mesa(q10, q17)),
                        f_mul_mesa(q10, q16),
                    ),
                ),
            ),
            f_mul_mesa(q3, x.d1val1_d2val2),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q11,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, q3), x.d1val2),
                    f_add_mesa(f_mul_mesa(3.0, q17), q10),
                ),
                f_mul_mesa(q12, x.d3val2),
            ),
            f_mul_mesa(q13, pow3(x.d1val2)),
        ),
    );
    unary
}

/// `sqrt_self` in the upstream module.
#[inline]
#[must_use]
pub fn sqrt_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_sqrt(x.val);
    let q1 = f_mul_mesa(0.5, powm1(q0));
    let q2 = f_mul_mesa(2.0, x.val);
    let q3 = f_mul_mesa(q2, x.d2val1);
    let q4 = pow2(x.d1val1);
    let q5 = f_mul_mesa(0.25, powm1(pow3(f_sqrt(x.val))));
    let q6 = f_mul_mesa(q2, x.d2val2);
    let q7 = pow2(x.d1val2);
    let q8 = f_mul_mesa(x.d1val1, x.val);
    let q9 = f_mul_mesa(4.0, pow2(x.val));
    let q10 = f_mul_mesa(0.125, powm1(pow5(f_sqrt(x.val))));
    let q11 = f_mul_mesa(4.0, x.d1val1_d1val2);
    let q12 = f_mul_mesa(x.d1val2, x.val);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = f_mul_mesa(q1, x.d1val2);
    unary.d2val1 = f_mul_mesa(q5, f_sub_mesa(q3, q4));
    unary.d1val1_d1val2 = f_mul_mesa(
        q5,
        f_sub_mesa(
            f_mul_mesa(q2, x.d1val1_d1val2),
            f_mul_mesa(x.d1val1, x.d1val2),
        ),
    );
    unary.d2val2 = f_mul_mesa(q5, f_sub_mesa(q6, q7));
    unary.d3val1 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(3.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(6.0, q8), x.d2val1),
            ),
            f_mul_mesa(q9, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(3.0, q4), x.d1val2),
                    f_mul_mesa(q11, q8),
                ),
                f_mul_mesa(q3, x.d1val2),
            ),
            f_mul_mesa(q9, x.d2val1_d1val2),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(q9, x.d1val1_d2val2), f_mul_mesa(q11, q12)),
            f_mul_mesa(x.d1val1, f_sub_mesa(f_mul_mesa(3.0, q7), q6)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(3.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(6.0, q12), x.d2val2),
            ),
            f_mul_mesa(q9, x.d3val2),
        ),
    );
    unary
}

/// `pow2_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow2_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(2.0, x.val);
    let q1 = f_mul_mesa(2.0, x.d1val2);
    let q2 = f_mul_mesa(4.0, x.d1val1_d1val2);
    unary.val = pow2(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 =
        f_add_mesa(f_mul_mesa(2.0, pow2(x.d1val1)), f_mul_mesa(q0, x.d2val1));
    unary.d1val1_d1val2 =
        f_add_mesa(f_mul_mesa(q0, x.d1val1_d1val2), f_mul_mesa(q1, x.d1val1));
    unary.d2val2 =
        f_add_mesa(f_mul_mesa(2.0, pow2(x.d1val2)), f_mul_mesa(q0, x.d2val2));
    unary.d3val1 = f_add_mesa(
        f_mul_mesa(f_mul_mesa(6.0, x.d1val1), x.d2val1),
        f_mul_mesa(q0, x.d3val1),
    );
    unary.d2val1_d1val2 = f_add_mesa(
        f_add_mesa(f_mul_mesa(q0, x.d2val1_d1val2), f_mul_mesa(q1, x.d2val1)),
        f_mul_mesa(q2, x.d1val1),
    );
    unary.d1val1_d2val2 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(2.0, x.d1val1), x.d2val2),
            f_mul_mesa(q0, x.d1val1_d2val2),
        ),
        f_mul_mesa(q2, x.d1val2),
    );
    unary.d3val2 = f_add_mesa(
        f_mul_mesa(f_mul_mesa(6.0, x.d1val2), x.d2val2),
        f_mul_mesa(q0, x.d3val2),
    );
    unary
}

/// `pow3_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow3_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(3.0, pow2(x.val));
    let q1 = f_mul_mesa(x.d2val1, x.val);
    let q2 = f_add_mesa(f_mul_mesa(2.0, pow2(x.d1val1)), q1);
    let q3 = f_mul_mesa(3.0, x.val);
    let q4 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q5 = f_mul_mesa(x.d2val2, x.val);
    let q6 = pow2(x.d1val2);
    unary.val = pow3(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q3);
    unary.d1val1_d1val2 = f_mul_mesa(
        q3,
        f_add_mesa(f_mul_mesa(f_mul_mesa(2.0, x.d1val1), x.d1val2), q4),
    );
    unary.d2val2 = f_mul_mesa(q3, f_add_mesa(f_mul_mesa(2.0, q6), q5));
    unary.d3val1 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(18.0, q1), x.d1val1),
            f_mul_mesa(6.0, pow3(x.d1val1)),
        ),
        f_mul_mesa(q0, x.d3val1),
    );
    unary.d2val1_d1val2 = f_add_mesa(
        f_mul_mesa(f_mul_mesa(3.0, q2), x.d1val2),
        f_mul_mesa(
            q3,
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(f_mul_mesa(4.0, x.d1val1), x.d1val1_d1val2),
                    f_mul_mesa(x.d1val2, x.d2val1),
                ),
                f_mul_mesa(x.d2val1_d1val2, x.val),
            ),
        ),
    );
    unary.d1val1_d2val2 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(12.0, q4), x.d1val2),
            f_mul_mesa(f_mul_mesa(6.0, x.d1val1), f_add_mesa(q5, q6)),
        ),
        f_mul_mesa(q0, x.d1val1_d2val2),
    );
    unary.d3val2 = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(18.0, q5), x.d1val2),
            f_mul_mesa(6.0, pow3(x.d1val2)),
        ),
        f_mul_mesa(q0, x.d3val2),
    );
    unary
}

/// `pow4_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow4_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(4.0, pow3(x.val));
    let q1 = f_mul_mesa(x.d2val1, x.val);
    let q2 = f_add_mesa(f_mul_mesa(3.0, pow2(x.d1val1)), q1);
    let q3 = pow2(x.val);
    let q4 = f_mul_mesa(4.0, q3);
    let q5 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q6 = f_mul_mesa(3.0, x.d1val1);
    let q7 = f_mul_mesa(x.d2val2, x.val);
    let q8 = pow2(x.d1val2);
    let q9 = f_mul_mesa(4.0, x.val);
    unary.val = pow4(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q4);
    unary.d1val1_d1val2 =
        f_mul_mesa(q4, f_add_mesa(q5, f_mul_mesa(q6, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q4, f_add_mesa(f_mul_mesa(3.0, q8), q7));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(6.0, pow3(x.d1val1)),
                f_mul_mesa(f_mul_mesa(9.0, q1), x.d1val1),
            ),
            f_mul_mesa(q3, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(2.0, q2), x.d1val2),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(6.0, x.d1val1), x.d1val1_d1val2),
                        f_mul_mesa(x.d1val2, x.d2val1),
                    ),
                    f_mul_mesa(x.d2val1_d1val2, x.val),
                ),
            ),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(6.0, q5), x.d1val2),
                f_mul_mesa(q3, x.d1val1_d2val2),
            ),
            f_mul_mesa(q6, f_add_mesa(f_mul_mesa(2.0, q8), q7)),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(6.0, pow3(x.d1val2)),
                f_mul_mesa(f_mul_mesa(9.0, q7), x.d1val2),
            ),
            f_mul_mesa(q3, x.d3val2),
        ),
    );
    unary
}

/// `pow5_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow5_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(5.0, pow4(x.val));
    let q1 = f_mul_mesa(x.d2val1, x.val);
    let q2 = f_add_mesa(f_mul_mesa(4.0, pow2(x.d1val1)), q1);
    let q3 = f_mul_mesa(5.0, pow3(x.val));
    let q4 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q5 = f_mul_mesa(4.0, x.d1val1);
    let q6 = f_mul_mesa(x.d2val2, x.val);
    let q7 = pow2(x.d1val2);
    let q8 = pow2(x.val);
    let q9 = f_mul_mesa(5.0, q8);
    unary.val = pow5(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q3);
    unary.d1val1_d1val2 =
        f_mul_mesa(q3, f_add_mesa(q4, f_mul_mesa(q5, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q3, f_add_mesa(f_mul_mesa(4.0, q7), q6));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(12.0, q1), x.d1val1),
                f_mul_mesa(12.0, pow3(x.d1val1)),
            ),
            f_mul_mesa(q8, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(3.0, q2), x.d1val2),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(8.0, x.d1val1), x.d1val1_d1val2),
                        f_mul_mesa(x.d1val2, x.d2val1),
                    ),
                    f_mul_mesa(x.d2val1_d1val2, x.val),
                ),
            ),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(8.0, q4), x.d1val2),
                f_mul_mesa(q5, f_add_mesa(f_mul_mesa(3.0, q7), q6)),
            ),
            f_mul_mesa(q8, x.d1val1_d2val2),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(12.0, q6), x.d1val2),
                f_mul_mesa(12.0, pow3(x.d1val2)),
            ),
            f_mul_mesa(q8, x.d3val2),
        ),
    );
    unary
}

/// `pow6_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow6_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(6.0, pow5(x.val));
    let q1 = f_mul_mesa(x.d2val1, x.val);
    let q2 = f_add_mesa(f_mul_mesa(5.0, pow2(x.d1val1)), q1);
    let q3 = f_mul_mesa(6.0, pow4(x.val));
    let q4 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q5 = f_mul_mesa(5.0, x.d1val1);
    let q6 = f_mul_mesa(x.d2val2, x.val);
    let q7 = pow2(x.d1val2);
    let q8 = pow2(x.val);
    let q9 = f_mul_mesa(6.0, pow3(x.val));
    unary.val = pow6(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q3);
    unary.d1val1_d1val2 =
        f_mul_mesa(q3, f_add_mesa(q4, f_mul_mesa(q5, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q3, f_add_mesa(f_mul_mesa(5.0, q7), q6));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(15.0, q1), x.d1val1),
                f_mul_mesa(20.0, pow3(x.d1val1)),
            ),
            f_mul_mesa(q8, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(4.0, q2), x.d1val2),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(10.0, x.d1val1), x.d1val1_d1val2),
                        f_mul_mesa(x.d1val2, x.d2val1),
                    ),
                    f_mul_mesa(x.d2val1_d1val2, x.val),
                ),
            ),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(10.0, q4), x.d1val2),
                f_mul_mesa(q5, f_add_mesa(f_mul_mesa(4.0, q7), q6)),
            ),
            f_mul_mesa(q8, x.d1val1_d2val2),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(15.0, q6), x.d1val2),
                f_mul_mesa(20.0, pow3(x.d1val2)),
            ),
            f_mul_mesa(q8, x.d3val2),
        ),
    );
    unary
}

/// `pow7_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow7_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(7.0, pow6(x.val));
    let q1 = f_mul_mesa(x.d2val1, x.val);
    let q2 = f_add_mesa(f_mul_mesa(6.0, pow2(x.d1val1)), q1);
    let q3 = f_mul_mesa(7.0, pow5(x.val));
    let q4 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q5 = f_mul_mesa(6.0, x.d1val1);
    let q6 = f_mul_mesa(x.d2val2, x.val);
    let q7 = pow2(x.d1val2);
    let q8 = pow2(x.val);
    let q9 = f_mul_mesa(7.0, pow4(x.val));
    unary.val = pow7(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q3);
    unary.d1val1_d1val2 =
        f_mul_mesa(q3, f_add_mesa(q4, f_mul_mesa(q5, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q3, f_add_mesa(f_mul_mesa(6.0, q7), q6));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(18.0, q1), x.d1val1),
                f_mul_mesa(30.0, pow3(x.d1val1)),
            ),
            f_mul_mesa(q8, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(5.0, q2), x.d1val2),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(12.0, x.d1val1), x.d1val1_d1val2),
                        f_mul_mesa(x.d1val2, x.d2val1),
                    ),
                    f_mul_mesa(x.d2val1_d1val2, x.val),
                ),
            ),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(12.0, q4), x.d1val2),
                f_mul_mesa(q5, f_add_mesa(f_mul_mesa(5.0, q7), q6)),
            ),
            f_mul_mesa(q8, x.d1val1_d2val2),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(18.0, q6), x.d1val2),
                f_mul_mesa(30.0, pow3(x.d1val2)),
            ),
            f_mul_mesa(q8, x.d3val2),
        ),
    );
    unary
}

/// `pow8_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow8_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(8.0, pow7(x.val));
    let q1 = f_mul_mesa(x.d2val1, x.val);
    let q2 = f_add_mesa(f_mul_mesa(7.0, pow2(x.d1val1)), q1);
    let q3 = f_mul_mesa(8.0, pow6(x.val));
    let q4 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q5 = f_mul_mesa(7.0, x.d1val1);
    let q6 = f_mul_mesa(x.d2val2, x.val);
    let q7 = pow2(x.d1val2);
    let q8 = pow2(x.val);
    let q9 = f_mul_mesa(8.0, pow5(x.val));
    unary.val = pow8(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q3);
    unary.d1val1_d1val2 =
        f_mul_mesa(q3, f_add_mesa(q4, f_mul_mesa(q5, x.d1val2)));
    unary.d2val2 = f_mul_mesa(q3, f_add_mesa(f_mul_mesa(7.0, q7), q6));
    unary.d3val1 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(21.0, q1), x.d1val1),
                f_mul_mesa(42.0, pow3(x.d1val1)),
            ),
            f_mul_mesa(q8, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_mul_mesa(f_mul_mesa(6.0, q2), x.d1val2),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(14.0, x.d1val1), x.d1val1_d1val2),
                        f_mul_mesa(x.d1val2, x.d2val1),
                    ),
                    f_mul_mesa(x.d2val1_d1val2, x.val),
                ),
            ),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(14.0, q4), x.d1val2),
                f_mul_mesa(q5, f_add_mesa(f_mul_mesa(6.0, q7), q6)),
            ),
            f_mul_mesa(q8, x.d1val1_d2val2),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q9,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(21.0, q6), x.d1val2),
                f_mul_mesa(42.0, pow3(x.d1val2)),
            ),
            f_mul_mesa(q8, x.d3val2),
        ),
    );
    unary
}

/// `abs_self` in the upstream module.
#[inline]
#[must_use]
pub fn abs_self(x: AutoDiffReal2VarOrder3) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = sgn(x.val);
    unary.val = f_abs(x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, x.d2val1);
    unary.d1val1_d1val2 = f_mul_mesa(q0, x.d1val1_d1val2);
    unary.d2val2 = f_mul_mesa(q0, x.d2val2);
    unary.d3val1 = f_mul_mesa(q0, x.d3val1);
    unary.d2val1_d1val2 = f_mul_mesa(q0, x.d2val1_d1val2);
    unary.d1val1_d2val2 = f_mul_mesa(q0, x.d1val1_d2val2);
    unary.d3val2 = f_mul_mesa(q0, x.d3val2);
    unary
}

/// `add_self` in the upstream module.
#[inline]
#[must_use]
pub fn add_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    binary.val = f_add_mesa(x.val, y.val);
    binary.d1val1 = f_add_mesa(x.d1val1, y.d1val1);
    binary.d1val2 = f_add_mesa(x.d1val2, y.d1val2);
    binary.d2val1 = f_add_mesa(x.d2val1, y.d2val1);
    binary.d1val1_d1val2 = f_add_mesa(x.d1val1_d1val2, y.d1val1_d1val2);
    binary.d2val2 = f_add_mesa(x.d2val2, y.d2val2);
    binary.d3val1 = f_add_mesa(x.d3val1, y.d3val1);
    binary.d2val1_d1val2 = f_add_mesa(x.d2val1_d1val2, y.d2val1_d1val2);
    binary.d1val1_d2val2 = f_add_mesa(x.d1val1_d2val2, y.d1val1_d2val2);
    binary.d3val2 = f_add_mesa(x.d3val2, y.d3val2);
    binary
}

/// `add_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn add_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = f_add_mesa(x.val, y);
    unary.d1val1 = x.d1val1;
    unary.d1val2 = x.d1val2;
    unary.d2val1 = x.d2val1;
    unary.d1val1_d1val2 = x.d1val1_d1val2;
    unary.d2val2 = x.d2val2;
    unary.d3val1 = x.d3val1;
    unary.d2val1_d1val2 = x.d2val1_d1val2;
    unary.d1val1_d2val2 = x.d1val1_d2val2;
    unary.d3val2 = x.d3val2;
    unary
}

/// `add_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn add_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = f_add_mesa(x.val, z);
    unary.d1val1 = x.d1val1;
    unary.d1val2 = x.d1val2;
    unary.d2val1 = x.d2val1;
    unary.d1val1_d1val2 = x.d1val1_d1val2;
    unary.d2val2 = x.d2val2;
    unary.d3val1 = x.d3val1;
    unary.d2val1_d1val2 = x.d2val1_d1val2;
    unary.d1val1_d2val2 = x.d1val1_d2val2;
    unary.d3val2 = x.d3val2;
    unary
}

/// `sub_self` in the upstream module.
#[inline]
#[must_use]
pub fn sub_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    binary.val = f_sub_mesa(x.val, y.val);
    binary.d1val1 = f_sub_mesa(x.d1val1, y.d1val1);
    binary.d1val2 = f_sub_mesa(x.d1val2, y.d1val2);
    binary.d2val1 = f_sub_mesa(x.d2val1, y.d2val1);
    binary.d1val1_d1val2 = f_sub_mesa(x.d1val1_d1val2, y.d1val1_d1val2);
    binary.d2val2 = f_sub_mesa(x.d2val2, y.d2val2);
    binary.d3val1 = f_sub_mesa(x.d3val1, y.d3val1);
    binary.d2val1_d1val2 = f_sub_mesa(x.d2val1_d1val2, y.d2val1_d1val2);
    binary.d1val1_d2val2 = f_sub_mesa(x.d1val1_d2val2, y.d1val1_d2val2);
    binary.d3val2 = f_sub_mesa(x.d3val2, y.d3val2);
    binary
}

/// `sub_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn sub_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = f_sub_mesa(x.val, y);
    unary.d1val1 = x.d1val1;
    unary.d1val2 = x.d1val2;
    unary.d2val1 = x.d2val1;
    unary.d1val1_d1val2 = x.d1val1_d1val2;
    unary.d2val2 = x.d2val2;
    unary.d3val1 = x.d3val1;
    unary.d2val1_d1val2 = x.d2val1_d1val2;
    unary.d1val1_d2val2 = x.d1val1_d2val2;
    unary.d3val2 = x.d3val2;
    unary
}

/// `sub_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn sub_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = f_sub_mesa(z, x.val);
    unary.d1val1 = -x.d1val1;
    unary.d1val2 = -x.d1val2;
    unary.d2val1 = -x.d2val1;
    unary.d1val1_d1val2 = -x.d1val1_d1val2;
    unary.d2val2 = -x.d2val2;
    unary.d3val1 = -x.d3val1;
    unary.d2val1_d1val2 = -x.d2val1_d1val2;
    unary.d1val1_d2val2 = -x.d1val1_d2val2;
    unary.d3val2 = -x.d3val2;
    unary
}

/// `mul_self` in the upstream module.
#[inline]
#[must_use]
pub fn mul_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    let q0 = f_mul_mesa(2.0, x.d1val1);
    let q1 = f_mul_mesa(2.0, y.d1val2);
    binary.val = f_mul_mesa(x.val, y.val);
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(x.d1val1, y.val), f_mul_mesa(x.val, y.d1val1));
    binary.d1val2 =
        f_add_mesa(f_mul_mesa(x.d1val2, y.val), f_mul_mesa(x.val, y.d1val2));
    binary.d2val1 = f_add_mesa(
        f_add_mesa(f_mul_mesa(q0, y.d1val1), f_mul_mesa(x.d2val1, y.val)),
        f_mul_mesa(x.val, y.d2val1),
    );
    binary.d1val1_d1val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(x.d1val1, y.d1val2),
                f_mul_mesa(x.d1val1_d1val2, y.val),
            ),
            f_mul_mesa(x.d1val2, y.d1val1),
        ),
        f_mul_mesa(x.val, y.d1val1_d1val2),
    );
    binary.d2val2 = f_add_mesa(
        f_add_mesa(f_mul_mesa(q1, x.d1val2), f_mul_mesa(x.d2val2, y.val)),
        f_mul_mesa(x.val, y.d2val2),
    );
    binary.d3val1 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, x.d1val1), y.d2val1),
                f_mul_mesa(f_mul_mesa(3.0, x.d2val1), y.d1val1),
            ),
            f_mul_mesa(x.d3val1, y.val),
        ),
        f_mul_mesa(x.val, y.d3val1),
    );
    binary.d2val1_d1val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(2.0, x.d1val1_d1val2), y.d1val1),
                        f_mul_mesa(q0, y.d1val1_d1val2),
                    ),
                    f_mul_mesa(x.d1val2, y.d2val1),
                ),
                f_mul_mesa(x.d2val1, y.d1val2),
            ),
            f_mul_mesa(x.d2val1_d1val2, y.val),
        ),
        f_mul_mesa(x.val, y.d2val1_d1val2),
    );
    binary.d1val1_d2val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(f_mul_mesa(2.0, x.d1val2), y.d1val1_d1val2),
                        f_mul_mesa(q1, x.d1val1_d1val2),
                    ),
                    f_mul_mesa(x.d1val1, y.d2val2),
                ),
                f_mul_mesa(x.d1val1_d2val2, y.val),
            ),
            f_mul_mesa(x.d2val2, y.d1val1),
        ),
        f_mul_mesa(x.val, y.d1val1_d2val2),
    );
    binary.d3val2 = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, x.d1val2), y.d2val2),
                f_mul_mesa(f_mul_mesa(3.0, x.d2val2), y.d1val2),
            ),
            f_mul_mesa(x.d3val2, y.val),
        ),
        f_mul_mesa(x.val, y.d3val2),
    );
    binary
}

/// `mul_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn mul_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = f_mul_mesa(x.val, y);
    unary.d1val1 = f_mul_mesa(x.d1val1, y);
    unary.d1val2 = f_mul_mesa(x.d1val2, y);
    unary.d2val1 = f_mul_mesa(x.d2val1, y);
    unary.d1val1_d1val2 = f_mul_mesa(x.d1val1_d1val2, y);
    unary.d2val2 = f_mul_mesa(x.d2val2, y);
    unary.d3val1 = f_mul_mesa(x.d3val1, y);
    unary.d2val1_d1val2 = f_mul_mesa(x.d2val1_d1val2, y);
    unary.d1val1_d2val2 = f_mul_mesa(x.d1val1_d2val2, y);
    unary.d3val2 = f_mul_mesa(x.d3val2, y);
    unary
}

/// `mul_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn mul_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    unary.val = f_mul_mesa(x.val, z);
    unary.d1val1 = f_mul_mesa(x.d1val1, z);
    unary.d1val2 = f_mul_mesa(x.d1val2, z);
    unary.d2val1 = f_mul_mesa(x.d2val1, z);
    unary.d1val1_d1val2 = f_mul_mesa(x.d1val1_d1val2, z);
    unary.d2val2 = f_mul_mesa(x.d2val2, z);
    unary.d3val1 = f_mul_mesa(x.d3val1, z);
    unary.d2val1_d1val2 = f_mul_mesa(x.d2val1_d1val2, z);
    unary.d1val1_d2val2 = f_mul_mesa(x.d1val1_d2val2, z);
    unary.d3val2 = f_mul_mesa(x.d3val2, z);
    unary
}

/// `div_self` in the upstream module.
#[inline]
#[must_use]
pub fn div_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(y.val);
    let q1 = powm1(q0);
    let q2 = f_mul_mesa(x.d1val1, y.val);
    let q3 = f_mul_mesa(x.val, y.d1val1);
    let q4 = f_mul_mesa(x.d1val2, y.val);
    let q5 = f_mul_mesa(x.val, y.d1val2);
    let q6 = pow3(y.val);
    let q7 = powm1(q6);
    let q8 = f_mul_mesa(q0, x.d2val1);
    let q9 = f_mul_mesa(2.0, y.d1val1);
    let q10 = f_mul_mesa(y.d2val1, y.val);
    let q11 = pow2(y.d1val1);
    let q12 = f_mul_mesa(2.0, q11);
    let q13 = f_sub_mesa(q12, q10);
    let q14 = f_mul_mesa(q0, x.d1val1_d1val2);
    let q15 = f_mul_mesa(2.0, y.d1val2);
    let q16 = f_mul_mesa(x.d1val2, y.d1val1);
    let q17 = f_mul_mesa(q0, x.d2val2);
    let q18 = f_mul_mesa(y.d2val2, y.val);
    let q19 = pow2(y.d1val2);
    let q20 = f_sub_mesa(f_mul_mesa(2.0, q19), q18);
    let q21 = powm1(pow4(y.val));
    let q22 = f_mul_mesa(2.0, y.d1val1_d1val2);
    binary.val = f_mul_mesa(x.val, powm1(y.val));
    binary.d1val1 = f_mul_mesa(q1, f_sub_mesa(q2, q3));
    binary.d1val2 = f_mul_mesa(q1, f_sub_mesa(q4, q5));
    binary.d2val1 = f_mul_mesa(
        q7,
        f_add_mesa(f_sub_mesa(f_mul_mesa(q13, x.val), f_mul_mesa(q2, q9)), q8),
    );
    binary.d1val1_d1val2 = f_mul_mesa(
        q7,
        f_sub_mesa(
            f_add_mesa(q14, f_mul_mesa(q15, q3)),
            f_mul_mesa(
                y.val,
                f_add_mesa(
                    f_add_mesa(q16, f_mul_mesa(x.d1val1, y.d1val2)),
                    f_mul_mesa(x.val, y.d1val1_d1val2),
                ),
            ),
        ),
    );
    binary.d2val2 = f_mul_mesa(
        q7,
        f_add_mesa(
            f_sub_mesa(q17, f_mul_mesa(q15, q4)),
            f_mul_mesa(q20, x.val),
        ),
    );
    binary.d3val1 = f_mul_mesa(
        q21,
        f_sub_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(3.0, q13), q2),
                    f_mul_mesa(f_mul_mesa(3.0, q8), y.d1val1),
                ),
                f_mul_mesa(q6, x.d3val1),
            ),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_sub_mesa(
                        f_mul_mesa(6.0, pow3(y.d1val1)),
                        f_mul_mesa(f_mul_mesa(6.0, q10), y.d1val1),
                    ),
                    f_mul_mesa(q0, y.d3val1),
                ),
            ),
        ),
    );
    binary.d2val1_d1val2 = f_mul_mesa(
        q21,
        f_sub_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_add_mesa(
                        f_sub_mesa(
                            f_sub_mesa(
                                f_sub_mesa(
                                    f_add_mesa(
                                        f_add_mesa(
                                            f_sub_mesa(
                                                f_mul_mesa(
                                                    f_mul_mesa(2.0, q10),
                                                    q5,
                                                ),
                                                f_mul_mesa(
                                                    f_mul_mesa(6.0, q11),
                                                    q5,
                                                ),
                                            ),
                                            f_mul_mesa(
                                                f_mul_mesa(
                                                    f_mul_mesa(4.0, q2),
                                                    y.d1val1,
                                                ),
                                                y.d1val2,
                                            ),
                                        ),
                                        f_mul_mesa(
                                            f_mul_mesa(
                                                f_mul_mesa(4.0, q3),
                                                y.d1val1_d1val2,
                                            ),
                                            y.val,
                                        ),
                                    ),
                                    f_mul_mesa(f_mul_mesa(q0, q22), x.d1val1),
                                ),
                                f_mul_mesa(f_mul_mesa(q0, x.d1val2), y.d2val1),
                            ),
                            f_mul_mesa(f_mul_mesa(q0, x.val), y.d2val1_d1val2),
                        ),
                        f_mul_mesa(q12, q4),
                    ),
                    f_mul_mesa(q14, q9),
                ),
                f_mul_mesa(q6, x.d2val1_d1val2),
            ),
            f_mul_mesa(q8, y.d1val2),
        ),
    );
    binary.d1val1_d2val2 = f_mul_mesa(
        q21,
        f_add_mesa(
            f_sub_mesa(
                f_sub_mesa(
                    f_mul_mesa(
                        f_mul_mesa(2.0, y.val),
                        f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(
                                    f_mul_mesa(q15, q16),
                                    f_mul_mesa(q19, x.d1val1),
                                ),
                                f_mul_mesa(q22, q5),
                            ),
                            f_mul_mesa(q3, y.d2val2),
                        ),
                    ),
                    f_mul_mesa(f_mul_mesa(6.0, q19), q3),
                ),
                f_mul_mesa(
                    q0,
                    f_add_mesa(
                        f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(
                                    f_mul_mesa(q15, x.d1val1_d1val2),
                                    f_mul_mesa(q22, x.d1val2),
                                ),
                                f_mul_mesa(x.d1val1, y.d2val2),
                            ),
                            f_mul_mesa(x.d2val2, y.d1val1),
                        ),
                        f_mul_mesa(x.val, y.d1val1_d2val2),
                    ),
                ),
            ),
            f_mul_mesa(q6, x.d1val1_d2val2),
        ),
    );
    binary.d3val2 = f_mul_mesa(
        q21,
        f_sub_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(3.0, q20), q4),
                    f_mul_mesa(f_mul_mesa(3.0, q17), y.d1val2),
                ),
                f_mul_mesa(q6, x.d3val2),
            ),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_sub_mesa(
                        f_mul_mesa(6.0, pow3(y.d1val2)),
                        f_mul_mesa(f_mul_mesa(6.0, q18), y.d1val2),
                    ),
                    f_mul_mesa(q0, y.d3val2),
                ),
            ),
        ),
    );
    binary
}

/// `div_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn div_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = powm1(y);
    unary.val = f_mul_mesa(q0, x.val);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, x.d2val1);
    unary.d1val1_d1val2 = f_mul_mesa(q0, x.d1val1_d1val2);
    unary.d2val2 = f_mul_mesa(q0, x.d2val2);
    unary.d3val1 = f_mul_mesa(q0, x.d3val1);
    unary.d2val1_d1val2 = f_mul_mesa(q0, x.d2val1_d1val2);
    unary.d1val1_d2val2 = f_mul_mesa(q0, x.d1val1_d2val2);
    unary.d3val2 = f_mul_mesa(q0, x.d3val2);
    unary
}

/// `div_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn div_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow2(x.val);
    let q1 = f_mul_mesa(z, powm1(q0));
    let q2 = f_mul_mesa(x.d2val1, x.val);
    let q3 = pow2(x.d1val1);
    let q4 = f_mul_mesa(z, powm1(pow3(x.val)));
    let q5 = f_mul_mesa(2.0, x.d1val1);
    let q6 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q7 = f_mul_mesa(x.d2val2, x.val);
    let q8 = -q7;
    let q9 = pow2(x.d1val2);
    let q10 = f_mul_mesa(z, powm1(pow4(x.val)));
    let q11 = f_mul_mesa(4.0, q6);
    let q12 = f_mul_mesa(6.0, x.d1val2);
    unary.val = f_mul_mesa(z, powm1(x.val));
    unary.d1val1 = f_neg_bits(f_mul_mesa(q1, x.d1val1));
    unary.d1val2 = f_neg_bits(f_mul_mesa(q1, x.d1val2));
    unary.d2val1 = f_mul_mesa(q4, f_sub_mesa(f_mul_mesa(2.0, q3), q2));
    unary.d1val1_d1val2 =
        f_mul_mesa(q4, f_sub_mesa(f_mul_mesa(q5, x.d1val2), q6));
    unary.d2val2 = f_mul_mesa(q4, f_add_mesa(f_mul_mesa(2.0, q9), q8));
    unary.d3val1 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_sub_mesa(
                f_mul_mesa(f_mul_mesa(6.0, q2), x.d1val1),
                f_mul_mesa(6.0, pow3(x.d1val1)),
            ),
            f_mul_mesa(q0, x.d3val1),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q10,
        f_sub_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, q2), x.d1val2),
                    f_mul_mesa(q0, x.d2val1_d1val2),
                ),
                f_mul_mesa(q11, x.d1val1),
            ),
            f_mul_mesa(q12, q3),
        ),
    );
    unary.d1val1_d2val2 = f_neg_bits(f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_mul_mesa(q0, x.d1val1_d2val2),
                f_mul_mesa(q11, x.d1val2),
            ),
            f_mul_mesa(q5, f_add_mesa(f_mul_mesa(3.0, q9), q8)),
        ),
    ));
    unary.d3val2 = f_mul_mesa(
        q10,
        f_add_mesa(
            f_sub_mesa(
                f_neg_bits(f_mul_mesa(6.0, pow3(x.d1val2))),
                f_mul_mesa(q0, x.d3val2),
            ),
            f_mul_mesa(q12, q7),
        ),
    );
    unary
}

/// `pow_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    let q0 = pow(x.val, f_sub_mesa(y.val, 1.0));
    let q1 = f_mul_mesa(x.d1val1, y.val);
    let q2 = log(x.val);
    let q3 = f_mul_mesa(q2, x.val);
    let q4 = f_add_mesa(q1, f_mul_mesa(q3, y.d1val1));
    let q5 = f_mul_mesa(x.d1val2, y.val);
    let q6 = f_add_mesa(f_mul_mesa(q3, y.d1val2), q5);
    let q7 = pow(x.val, f_sub_mesa(y.val, 2.0));
    let q8 = pow2(x.d1val1);
    let q9 = pow2(x.val);
    let q10 = f_mul_mesa(q2, q9);
    let q11 = f_mul_mesa(x.d2val1, y.val);
    let q12 = f_mul_mesa(x.d1val1, y.d1val1);
    let q13 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(q10, y.d2val1), f_mul_mesa(q8, y.val)),
        f_mul_mesa(x.val, f_add_mesa(f_mul_mesa(2.0, q12), q11)),
    );
    let q14 = f_add_mesa(q13, pow2(q4));
    let q15 = f_mul_mesa(x.d1val1, y.d1val2);
    let q16 = f_mul_mesa(x.d1val2, y.d1val1);
    let q17 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(q10, y.d1val1_d1val2), f_mul_mesa(q1, x.d1val2)),
        f_mul_mesa(
            x.val,
            f_add_mesa(
                f_add_mesa(q15, q16),
                f_mul_mesa(x.d1val1_d1val2, y.val),
            ),
        ),
    );
    let q18 = pow2(x.d1val2);
    let q19 = f_mul_mesa(x.d2val2, y.val);
    let q20 = f_mul_mesa(x.d1val2, y.d1val2);
    let q21 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(q10, y.d2val2), f_mul_mesa(q18, y.val)),
        f_mul_mesa(x.val, f_add_mesa(f_mul_mesa(2.0, q20), q19)),
    );
    let q22 = f_add_mesa(q21, pow2(q6));
    let q23 = pow(x.val, f_sub_mesa(y.val, 3.0));
    let q24 = f_mul_mesa(2.0, y.val);
    let q25 = f_mul_mesa(q2, pow3(x.val));
    let q26 = f_mul_mesa(3.0, x.d1val1);
    let q27 = f_mul_mesa(2.0, y.d1val1_d1val2);
    let q28 = f_mul_mesa(2.0, x.d1val1_d1val2);
    let q29 = f_mul_mesa(2.0, q17);
    let q30 = f_mul_mesa(3.0, x.d1val2);
    binary.val = pow(x.val, y.val);
    binary.d1val1 = f_mul_mesa(q0, q4);
    binary.d1val2 = f_mul_mesa(q0, q6);
    binary.d2val1 = f_mul_mesa(q14, q7);
    binary.d1val1_d1val2 = f_mul_mesa(
        f_mul_mesa(
            f_add_mesa(q17, f_mul_mesa(q4, q6)),
            pow(x.val, f_add_mesa(3.0, y.val)),
        ),
        powm1(pow5(x.val)),
    );
    binary.d2val2 = f_mul_mesa(q22, q7);
    binary.d3val1 = f_mul_mesa(
        q23,
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(f_mul_mesa(3.0, q13), q4),
                            f_mul_mesa(q24, pow3(x.d1val1)),
                        ),
                        f_mul_mesa(q25, y.d3val1),
                    ),
                    f_mul_mesa(f_mul_mesa(q26, x.val), f_add_mesa(q11, q12)),
                ),
                f_mul_mesa(
                    q9,
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(f_mul_mesa(3.0, x.d2val1), y.d1val1),
                            f_mul_mesa(q26, y.d2val1),
                        ),
                        f_mul_mesa(x.d3val1, y.val),
                    ),
                ),
            ),
            pow3(q4),
        ),
    );
    binary.d2val1_d1val2 = f_mul_mesa(
        f_mul_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_add_mesa(
                                f_mul_mesa(f_mul_mesa(2.0, q5), q8),
                                f_mul_mesa(q14, q6),
                            ),
                            f_mul_mesa(q25, y.d2val1_d1val2),
                        ),
                        f_mul_mesa(q29, q4),
                    ),
                    f_mul_mesa(
                        q9,
                        f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(
                                    f_add_mesa(
                                        f_mul_mesa(q27, x.d1val1),
                                        f_mul_mesa(q28, y.d1val1),
                                    ),
                                    f_mul_mesa(x.d1val2, y.d2val1),
                                ),
                                f_mul_mesa(x.d2val1, y.d1val2),
                            ),
                            f_mul_mesa(x.d2val1_d1val2, y.val),
                        ),
                    ),
                ),
                f_mul_mesa(
                    x.val,
                    f_add_mesa(
                        f_add_mesa(
                            f_add_mesa(
                                f_mul_mesa(f_mul_mesa(2.0, q16), x.d1val1),
                                f_mul_mesa(q1, q28),
                            ),
                            f_mul_mesa(q5, x.d2val1),
                        ),
                        f_mul_mesa(q8, y.d1val2),
                    ),
                ),
            ),
            pow(x.val, f_add_mesa(10.0, y.val)),
        ),
        powm1(pow(x.val, 13.0)),
    );
    binary.d1val1_d2val2 = f_mul_mesa(
        q23,
        f_sub_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(f_mul_mesa(2.0, q1), q18),
                            f_mul_mesa(q22, q4),
                        ),
                        f_mul_mesa(q25, y.d1val1_d2val2),
                    ),
                    f_mul_mesa(q29, q6),
                ),
                f_mul_mesa(
                    q9,
                    f_add_mesa(
                        f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(
                                    f_mul_mesa(q27, x.d1val2),
                                    f_mul_mesa(q28, y.d1val2),
                                ),
                                f_mul_mesa(x.d1val1, y.d2val2),
                            ),
                            f_mul_mesa(x.d1val1_d2val2, y.val),
                        ),
                        f_mul_mesa(x.d2val2, y.d1val1),
                    ),
                ),
            ),
            f_mul_mesa(
                x.val,
                f_add_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(f_mul_mesa(2.0, q15), x.d1val2),
                            f_mul_mesa(q1, x.d2val2),
                        ),
                        f_mul_mesa(q18, y.d1val1),
                    ),
                    f_mul_mesa(q28, q5),
                ),
            ),
        ),
    );
    binary.d3val2 = f_mul_mesa(
        q23,
        f_add_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(f_mul_mesa(3.0, q21), q6),
                            f_mul_mesa(q24, pow3(x.d1val2)),
                        ),
                        f_mul_mesa(q25, y.d3val2),
                    ),
                    f_mul_mesa(f_mul_mesa(q30, x.val), f_add_mesa(q19, q20)),
                ),
                f_mul_mesa(
                    q9,
                    f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(f_mul_mesa(3.0, x.d2val2), y.d1val2),
                            f_mul_mesa(q30, y.d2val2),
                        ),
                        f_mul_mesa(x.d3val2, y.val),
                    ),
                ),
            ),
            pow3(q6),
        ),
    );
    binary
}

/// `pow_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn pow_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_sub_mesa(y, 1.0);
    let q1 = f_mul_mesa(y, pow(x.val, q0));
    let q2 = f_mul_mesa(x.d2val1, x.val);
    let q3 = pow2(x.d1val1);
    let q4 = f_mul_mesa(q3, y);
    let q5 = pow(x.val, f_sub_mesa(y, 2.0));
    let q6 = f_mul_mesa(q5, y);
    let q7 = f_mul_mesa(x.d1val1_d1val2, x.val);
    let q8 = f_mul_mesa(x.d1val1, x.d1val2);
    let q9 = f_mul_mesa(x.d2val2, x.val);
    let q10 = pow2(x.d1val2);
    let q11 = f_mul_mesa(q10, y);
    let q12 = f_mul_mesa(y, f_add_mesa(f_sub_mesa(q11, q10), q9));
    let q13 = pow2(x.val);
    let q14 = pow2(y);
    let q15 = f_add_mesa(f_sub_mesa(2.0, f_mul_mesa(3.0, y)), q14);
    let q16 = f_mul_mesa(y, pow(x.val, f_sub_mesa(y, 3.0)));
    let q17 = f_mul_mesa(2.0, q7);
    let q18 = f_mul_mesa(q17, x.d1val1);
    let q19 = f_mul_mesa(q2, x.d1val2);
    let q20 = f_mul_mesa(q3, x.d1val2);
    let q21 = f_mul_mesa(3.0, x.d1val2);
    unary.val = pow(x.val, y);
    unary.d1val1 = f_mul_mesa(q1, x.d1val1);
    unary.d1val2 = f_mul_mesa(q1, x.d1val2);
    unary.d2val1 = f_mul_mesa(q6, f_add_mesa(f_sub_mesa(q2, q3), q4));
    unary.d1val1_d1val2 =
        f_mul_mesa(q6, f_sub_mesa(f_add_mesa(q7, f_mul_mesa(q8, y)), q8));
    unary.d2val2 = f_mul_mesa(q12, q5);
    unary.d3val1 = f_mul_mesa(
        q16,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(f_mul_mesa(3.0, q0), q2), x.d1val1),
                f_mul_mesa(q13, x.d3val1),
            ),
            f_mul_mesa(q15, pow3(x.d1val1)),
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q16,
        f_sub_mesa(
            f_sub_mesa(
                f_add_mesa(
                    f_sub_mesa(
                        f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(
                                    f_mul_mesa(2.0, q20),
                                    f_mul_mesa(q13, x.d2val1_d1val2),
                                ),
                                f_mul_mesa(q14, q20),
                            ),
                            f_mul_mesa(q18, y),
                        ),
                        q18,
                    ),
                    f_mul_mesa(q19, y),
                ),
                q19,
            ),
            f_mul_mesa(q21, q4),
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q16,
        f_sub_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(q0, q17), x.d1val2),
                f_mul_mesa(q13, x.d1val1_d2val2),
            ),
            f_mul_mesa(
                x.d1val1,
                f_add_mesa(
                    f_sub_mesa(
                        f_sub_mesa(f_mul_mesa(2.0, q11), f_mul_mesa(2.0, q10)),
                        q12,
                    ),
                    q9,
                ),
            ),
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q16,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(q0, q21), q9),
                f_mul_mesa(q13, x.d3val2),
            ),
            f_mul_mesa(q15, pow3(x.d1val2)),
        ),
    );
    unary
}

/// `pow_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn pow_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = pow(z, x.val);
    let q1 = log(z);
    let q2 = f_mul_mesa(q0, q1);
    let q3 = f_add_mesa(f_mul_mesa(q1, pow2(x.d1val1)), x.d2val1);
    let q4 = f_mul_mesa(q1, x.d1val2);
    let q5 = f_add_mesa(f_mul_mesa(q1, pow2(x.d1val2)), x.d2val2);
    let q6 = f_mul_mesa(q1, x.d1val1);
    let q7 = pow2(q1);
    let q8 = f_mul_mesa(2.0, x.d1val1_d1val2);
    unary.val = q0;
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, q3);
    unary.d1val1_d1val2 =
        f_mul_mesa(q2, f_add_mesa(f_mul_mesa(q4, x.d1val1), x.d1val1_d1val2));
    unary.d2val2 = f_mul_mesa(q2, q5);
    unary.d3val1 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, q6), x.d2val1),
                f_mul_mesa(q7, pow3(x.d1val1)),
            ),
            x.d3val1,
        ),
    );
    unary.d2val1_d1val2 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q3, q4), f_mul_mesa(q6, q8)),
            x.d2val1_d1val2,
        ),
    );
    unary.d1val1_d2val2 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(f_mul_mesa(q4, q8), f_mul_mesa(q5, q6)),
            x.d1val1_d2val2,
        ),
    );
    unary.d3val2 = f_mul_mesa(
        q2,
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(3.0, q4), x.d2val2),
                f_mul_mesa(q7, pow3(x.d1val2)),
            ),
            x.d3val2,
        ),
    );
    unary
}

/// `max_self` in the upstream module.
#[inline]
#[must_use]
pub fn max_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    let q0 = heaviside(f_sub_mesa(x.val, y.val));
    let q1 = heaviside(f_sub_mesa(y.val, x.val));
    binary.val = f_max(x.val, y.val);
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(q0, x.d1val1), f_mul_mesa(q1, y.d1val1));
    binary.d1val2 =
        f_add_mesa(f_mul_mesa(q0, x.d1val2), f_mul_mesa(q1, y.d1val2));
    binary.d2val1 =
        f_add_mesa(f_mul_mesa(q0, x.d2val1), f_mul_mesa(q1, y.d2val1));
    binary.d1val1_d1val2 = f_add_mesa(
        f_mul_mesa(q0, x.d1val1_d1val2),
        f_mul_mesa(q1, y.d1val1_d1val2),
    );
    binary.d2val2 =
        f_add_mesa(f_mul_mesa(q0, x.d2val2), f_mul_mesa(q1, y.d2val2));
    binary.d3val1 =
        f_add_mesa(f_mul_mesa(q0, x.d3val1), f_mul_mesa(q1, y.d3val1));
    binary.d2val1_d1val2 = f_add_mesa(
        f_mul_mesa(q0, x.d2val1_d1val2),
        f_mul_mesa(q1, y.d2val1_d1val2),
    );
    binary.d1val1_d2val2 = f_add_mesa(
        f_mul_mesa(q0, x.d1val1_d2val2),
        f_mul_mesa(q1, y.d1val1_d2val2),
    );
    binary.d3val2 =
        f_add_mesa(f_mul_mesa(q0, x.d3val2), f_mul_mesa(q1, y.d3val2));
    binary
}

/// `max_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn max_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = heaviside(f_sub_mesa(x.val, y));
    unary.val = f_max(x.val, y);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, x.d2val1);
    unary.d1val1_d1val2 = f_mul_mesa(q0, x.d1val1_d1val2);
    unary.d2val2 = f_mul_mesa(q0, x.d2val2);
    unary.d3val1 = f_mul_mesa(q0, x.d3val1);
    unary.d2val1_d1val2 = f_mul_mesa(q0, x.d2val1_d1val2);
    unary.d1val1_d2val2 = f_mul_mesa(q0, x.d1val1_d2val2);
    unary.d3val2 = f_mul_mesa(q0, x.d3val2);
    unary
}

/// `max_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn max_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = heaviside(f_sub_mesa(x.val, z));
    unary.val = f_max(x.val, z);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, x.d2val1);
    unary.d1val1_d1val2 = f_mul_mesa(q0, x.d1val1_d1val2);
    unary.d2val2 = f_mul_mesa(q0, x.d2val2);
    unary.d3val1 = f_mul_mesa(q0, x.d3val1);
    unary.d2val1_d1val2 = f_mul_mesa(q0, x.d2val1_d1val2);
    unary.d1val1_d2val2 = f_mul_mesa(q0, x.d1val1_d2val2);
    unary.d3val2 = f_mul_mesa(q0, x.d3val2);
    unary
}

/// `min_self` in the upstream module.
#[inline]
#[must_use]
pub fn min_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    let q0 = heaviside(f_sub_mesa(y.val, x.val));
    let q1 = heaviside(f_sub_mesa(x.val, y.val));
    binary.val = f_min(x.val, y.val);
    binary.d1val1 =
        f_add_mesa(f_mul_mesa(q0, x.d1val1), f_mul_mesa(q1, y.d1val1));
    binary.d1val2 =
        f_add_mesa(f_mul_mesa(q0, x.d1val2), f_mul_mesa(q1, y.d1val2));
    binary.d2val1 =
        f_add_mesa(f_mul_mesa(q0, x.d2val1), f_mul_mesa(q1, y.d2val1));
    binary.d1val1_d1val2 = f_add_mesa(
        f_mul_mesa(q0, x.d1val1_d1val2),
        f_mul_mesa(q1, y.d1val1_d1val2),
    );
    binary.d2val2 =
        f_add_mesa(f_mul_mesa(q0, x.d2val2), f_mul_mesa(q1, y.d2val2));
    binary.d3val1 =
        f_add_mesa(f_mul_mesa(q0, x.d3val1), f_mul_mesa(q1, y.d3val1));
    binary.d2val1_d1val2 = f_add_mesa(
        f_mul_mesa(q0, x.d2val1_d1val2),
        f_mul_mesa(q1, y.d2val1_d1val2),
    );
    binary.d1val1_d2val2 = f_add_mesa(
        f_mul_mesa(q0, x.d1val1_d2val2),
        f_mul_mesa(q1, y.d1val1_d2val2),
    );
    binary.d3val2 =
        f_add_mesa(f_mul_mesa(q0, x.d3val2), f_mul_mesa(q1, y.d3val2));
    binary
}

/// `min_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn min_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = heaviside(f_sub_mesa(y, x.val));
    unary.val = f_min(x.val, y);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, x.d2val1);
    unary.d1val1_d1val2 = f_mul_mesa(q0, x.d1val1_d1val2);
    unary.d2val2 = f_mul_mesa(q0, x.d2val2);
    unary.d3val1 = f_mul_mesa(q0, x.d3val1);
    unary.d2val1_d1val2 = f_mul_mesa(q0, x.d2val1_d1val2);
    unary.d1val1_d2val2 = f_mul_mesa(q0, x.d1val1_d2val2);
    unary.d3val2 = f_mul_mesa(q0, x.d3val2);
    unary
}

/// `min_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn min_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = heaviside(f_sub_mesa(z, x.val));
    unary.val = f_min(x.val, z);
    unary.d1val1 = f_mul_mesa(q0, x.d1val1);
    unary.d1val2 = f_mul_mesa(q0, x.d1val2);
    unary.d2val1 = f_mul_mesa(q0, x.d2val1);
    unary.d1val1_d1val2 = f_mul_mesa(q0, x.d1val1_d1val2);
    unary.d2val2 = f_mul_mesa(q0, x.d2val2);
    unary.d3val1 = f_mul_mesa(q0, x.d3val1);
    unary.d2val1_d1val2 = f_mul_mesa(q0, x.d2val1_d1val2);
    unary.d1val1_d2val2 = f_mul_mesa(q0, x.d1val1_d2val2);
    unary.d3val2 = f_mul_mesa(q0, x.d3val2);
    unary
}

/// `dim_self` in the upstream module.
#[inline]
#[must_use]
pub fn dim_self(
    x: AutoDiffReal2VarOrder3,
    y: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut binary = AutoDiffReal2VarOrder3::default();
    let q0 = f_sub_mesa(x.val, y.val);
    let q1 = f_mul_mesa(0.5, sgn(q0));
    binary.val = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.val), f_mul_mesa(0.5, y.val)),
        f_mul_mesa(0.5, f_abs(q0)),
    );
    binary.d1val1 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.d1val1), f_mul_mesa(0.5, y.d1val1)),
        f_mul_mesa(q1, f_sub_mesa(x.d1val1, y.d1val1)),
    );
    binary.d1val2 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.d1val2), f_mul_mesa(0.5, y.d1val2)),
        f_mul_mesa(q1, f_sub_mesa(x.d1val2, y.d1val2)),
    );
    binary.d2val1 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.d2val1), f_mul_mesa(0.5, y.d2val1)),
        f_mul_mesa(q1, f_sub_mesa(x.d2val1, y.d2val1)),
    );
    binary.d1val1_d1val2 = f_add_mesa(
        f_sub_mesa(
            f_mul_mesa(0.5, x.d1val1_d1val2),
            f_mul_mesa(0.5, y.d1val1_d1val2),
        ),
        f_mul_mesa(q1, f_sub_mesa(x.d1val1_d1val2, y.d1val1_d1val2)),
    );
    binary.d2val2 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.d2val2), f_mul_mesa(0.5, y.d2val2)),
        f_mul_mesa(q1, f_sub_mesa(x.d2val2, y.d2val2)),
    );
    binary.d3val1 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.d3val1), f_mul_mesa(0.5, y.d3val1)),
        f_mul_mesa(q1, f_sub_mesa(x.d3val1, y.d3val1)),
    );
    binary.d2val1_d1val2 = f_add_mesa(
        f_sub_mesa(
            f_mul_mesa(0.5, x.d2val1_d1val2),
            f_mul_mesa(0.5, y.d2val1_d1val2),
        ),
        f_mul_mesa(q1, f_sub_mesa(x.d2val1_d1val2, y.d2val1_d1val2)),
    );
    binary.d1val1_d2val2 = f_add_mesa(
        f_sub_mesa(
            f_mul_mesa(0.5, x.d1val1_d2val2),
            f_mul_mesa(0.5, y.d1val1_d2val2),
        ),
        f_mul_mesa(q1, f_sub_mesa(x.d1val1_d2val2, y.d1val1_d2val2)),
    );
    binary.d3val2 = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.d3val2), f_mul_mesa(0.5, y.d3val2)),
        f_mul_mesa(q1, f_sub_mesa(x.d3val2, y.d3val2)),
    );
    binary
}

/// `dim_self_real` in the upstream module.
#[inline]
#[must_use]
pub fn dim_self_real(
    x: AutoDiffReal2VarOrder3,
    y: f64,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_sub_mesa(x.val, y);
    let q1 = sgn(q0);
    let q2 = f_add_mesa(f_mul_mesa(0.5, q1), 0.5);
    let q3 = f_mul_mesa(0.5, x.d1val1_d1val2);
    let q4 = f_mul_mesa(0.5, x.d2val1_d1val2);
    let q5 = f_mul_mesa(0.5, x.d1val1_d2val2);
    unary.val = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, x.val), f_mul_mesa(0.5, y)),
        f_mul_mesa(0.5, f_abs(q0)),
    );
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, x.d2val1);
    unary.d1val1_d1val2 = f_add_mesa(f_mul_mesa(q1, q3), q3);
    unary.d2val2 = f_mul_mesa(q2, x.d2val2);
    unary.d3val1 = f_mul_mesa(q2, x.d3val1);
    unary.d2val1_d1val2 = f_add_mesa(f_mul_mesa(q1, q4), q4);
    unary.d1val1_d2val2 = f_add_mesa(f_mul_mesa(q1, q5), q5);
    unary.d3val2 = f_mul_mesa(q2, x.d3val2);
    unary
}

/// `dim_real_self` in the upstream module.
#[inline]
#[must_use]
pub fn dim_real_self(
    z: f64,
    x: AutoDiffReal2VarOrder3,
) -> AutoDiffReal2VarOrder3 {
    let mut unary = AutoDiffReal2VarOrder3::default();
    let q0 = f_sub_mesa(x.val, z);
    let q1 = sgn(q0);
    let q2 = f_sub_mesa(f_mul_mesa(0.5, q1), 0.5);
    let q3 = f_mul_mesa(0.5, x.d1val1_d1val2);
    let q4 = f_mul_mesa(0.5, x.d2val1_d1val2);
    let q5 = f_mul_mesa(0.5, x.d1val1_d2val2);
    unary.val = f_add_mesa(
        f_sub_mesa(f_mul_mesa(0.5, z), f_mul_mesa(0.5, x.val)),
        f_mul_mesa(0.5, f_abs(q0)),
    );
    unary.d1val1 = f_mul_mesa(q2, x.d1val1);
    unary.d1val2 = f_mul_mesa(q2, x.d1val2);
    unary.d2val1 = f_mul_mesa(q2, x.d2val1);
    unary.d1val1_d1val2 = f_sub_mesa(f_mul_mesa(q1, q3), q3);
    unary.d2val2 = f_mul_mesa(q2, x.d2val2);
    unary.d3val1 = f_mul_mesa(q2, x.d3val1);
    unary.d2val1_d1val2 = f_sub_mesa(f_mul_mesa(q1, q4), q4);
    unary.d1val1_d2val2 = f_sub_mesa(f_mul_mesa(q1, q5), q5);
    unary.d3val2 = f_mul_mesa(q2, x.d3val2);
    unary
}
