// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired H-through-Ne analytic (`fxt`, `reaclib`, `nacre`, `kunz`, `wk82`,
//! `cf88`) nuclear reaction rate evaluators and threshold helpers ported from
//! `rates/private/ratelib.f90:70-2265`.

use spyres_const::ONE_THIRD;
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

use crate::ratelib::eval_analytic_rate;
use crate::tfactors::TFactors;
use crate::types::{RatesError, LOW_T9_PP_CUTOFF};

use super::weak_and_utils::do_reaclib;
use super::{
    f_neg_mesa, rev_exp_mesa, rnacre, rnacre_rev, FIVE_SIXTHS, LOW_T9_CUTOFF,
};

/// Evaluates `p(p,e+nu)h2` Timmes (`fxt`) forward and reverse rates
/// (`rates/private/ratelib.f90:70-89`, `rate_pp_fxt`).
#[must_use]
pub fn rate_pp_fxt(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_PP_CUTOFF {
        return (0.0, 0.0);
    }
    let term = if tf.t9 <= 3.0 {
        let aa = 4.01e-15 * tf.t9i23 * spyres_math::exp(-3.380 * tf.t9i13);
        let bb = 1.0 + 0.123 * tf.t913 + 1.09 * tf.t923 + 0.938 * tf.t9;
        aa * bb
    } else {
        1.158_113_6e-15
    };
    (term, 0.0)
}

/// Evaluates triple-alpha `3 he4 -> c12` using Fynbo et al. (2005) 3-term
/// REACLIB fit with Timmes reverse ratio
/// (`rates/private/ratelib.f90:454-480`, `rate_tripalf_reaclib`).
///
/// # Errors
/// Propagates [`RatesError::InvalidTableData`] if any `do_reaclib` exponential
/// overflows to a non-finite value.
#[must_use = "rate evaluation has no side effects unless checked"]
pub fn rate_tripalf_reaclib(
    tf: &TFactors,
    temp: f64,
) -> Result<(f64, f64), RatesError> {
    if temp < 1.0e7 {
        return Ok((0.0, 0.0));
    }
    let fr1 = do_reaclib(
        tf,
        -9.710_520e-01,
        0.000_000e+00,
        -3.706_000e+01,
        2.934_930e+01,
        -1.155_070e+02,
        -1.000_000e+01,
        -1.333_330e+00,
    )?;
    let fr2 = do_reaclib(
        tf,
        -2.435_050e+01,
        -4.126_560e+00,
        -1.349_000e+01,
        2.142_590e+01,
        -1.347_690e+00,
        8.798_160e-02,
        -1.316_530e+01,
    )?;
    let fr3 = do_reaclib(
        tf,
        -1.178_840e+01,
        -1.024_460e+00,
        -2.357_000e+01,
        2.048_860e+01,
        -1.298_820e+01,
        -2.000_000e+01,
        -2.166_670e+00,
    )?;
    let fr = fr1 + fr2 + fr3;
    let rev = 2.00e20 * tf.t93 * spyres_math::exp(-84.424 * tf.t9i);
    Ok((fr, fr * rev))
}

/// Evaluates triple-alpha `3 he4 -> c12` NACRE forward and reverse rates
/// (`rates/private/ratelib.f90:483-533`, `rate_tripalf_nacre`).
#[must_use]
pub fn rate_tripalf_nacre(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let r2abe = rnacre(
        tf,
        2.43e9,
        13.490,
        1.0 / 0.15,
        74.5,
        0.0,
        0.0,
        0.0,
        0.0,
        6.09e5,
        1.054,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    );
    let rbeac = rnacre(
        tf,
        2.76e7,
        23.570,
        1.0 / 0.4,
        5.47,
        326.0,
        0.0,
        0.0,
        0.0,
        130.7,
        3.338,
        2.51e4,
        20.307,
        0.0,
        0.0,
        0.0,
    );
    let bb = if tf.t9 <= 0.03 {
        let mut b = 3.07e-16 * (1.0 - 29.1 * tf.t9 + 1308.0 * tf.t92);
        if b < 0.0 {
            b = 0.0;
        }
        b
    } else {
        3.44e-16 * (1.0 + 0.0158 * spyres_math::pow(tf.t9, -0.65))
    };
    let term = r2abe * rbeac * bb;
    let rev = rnacre_rev(tf, 2.003e20, 84.415);
    (term, f_mul_mesa(rev, term))
}

/// Evaluates triple-alpha `3 he4 -> c12` Timmes (`fxt`) forward and reverse
/// rates (`rates/private/ratelib.f90:536-603`, `rate_tripalf_fxt`).
#[must_use]
pub fn rate_tripalf_fxt(tf: &TFactors) -> (f64, f64) {
    const RC28: f64 = 0.1;
    const Q1: f64 = 1.0 / 0.009_604;
    const Q2: f64 = 1.0 / 0.055_225;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }

    let aa = 7.40e5 * tf.t9i32 * spyres_math::exp(-1.0663 * tf.t9i);
    let bb =
        4.164e9 * tf.t9i23 * spyres_math::exp(-13.49 * tf.t9i13 - tf.t92 * Q1);
    let cc = 1.0
        + 0.031 * tf.t913
        + 8.009 * tf.t923
        + 1.732 * tf.t9
        + 49.883 * tf.t943
        + 27.426 * tf.t953;
    // `ratelib.o:0xba4e` `mulsd bb,cc` (dst `cc`), `0xba58` `addsd` (dst
    // `aa`): `T9 = +Inf` makes `0*Inf`, a created NaN (#1606).
    let r2abe = f_add_mesa(aa, f_mul_mesa(cc, bb));

    let dd = 130.0 * tf.t9i32 * spyres_math::exp(-3.3364 * tf.t9i);
    let ee =
        2.510e7 * tf.t9i23 * spyres_math::exp(-23.57 * tf.t9i13 - tf.t92 * Q2);
    let ff = 1.0
        + 0.018 * tf.t913
        + 5.249 * tf.t923
        + 0.650 * tf.t9
        + 19.176 * tf.t943
        + 6.034 * tf.t953;
    // `ratelib.o:0xbb62` `mulsd ee,ff` (dst `ff`); the sum adds a NaN to a
    // non-NaN `dd`, so its order is immaterial (#1606).
    let rbeac = dd + f_mul_mesa(ff, ee);

    let xx = RC28 * 1.35e-7 * tf.t9i32 * spyres_math::exp(-24.811 * tf.t9i);

    let term = if tf.t9 > 0.08 {
        2.90e-16 * r2abe * rbeac + xx
    } else {
        let uu =
            0.8 * spyres_math::exp(-spyres_math::pow(0.025 * tf.t9i, 3.263));
        let yy = 0.2 + uu;
        let vv =
            4.0 * spyres_math::exp(-spyres_math::pow(tf.t9 / 0.025, 9.227));
        let zz = 1.0 + vv;
        let aa_low = 1.0 / zz;
        let f1 = 0.01 + yy * aa_low;
        2.90e-16 * r2abe * rbeac * f1 + xx
    };

    let rev = 2.00e20 * tf.t93 * spyres_math::exp(-84.424 * tf.t9i);
    (term, rev * term)
}

/// Evaluates `c12(a,g)o16` Timmes (`fxt`, 1.7x CF88) forward and reverse rates
/// (`rates/private/ratelib.f90:871-901`, `rate_c12ag_fxt`).
#[must_use]
pub fn rate_c12ag_fxt(tf: &TFactors) -> (f64, f64) {
    const Q1: f64 = 1.0 / 12.222_016;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = 1.0 + 0.0489 * tf.t9i23;
    let bb = tf.t92 * aa * aa;
    let cc = spyres_math::exp(-32.120 * tf.t9i13 - tf.t92 * Q1);
    let dd = 1.0 + 0.2654 * tf.t9i23;
    let ee = tf.t92 * dd * dd;
    let ff = spyres_math::exp(-32.120 * tf.t9i13);
    let gg = 1.25e3 * tf.t9i32 * spyres_math::exp(-27.499 * tf.t9i);
    let hh = 1.43e-2 * tf.t95 * spyres_math::exp(-15.541 * tf.t9i);
    let f1 = cc * (1.0 / bb);
    let f2 = ff * (1.0 / ee);
    let mut term = 1.04e8 * f1 + 1.76e8 * f2 + gg + hh;
    term *= 1.7;
    (term, rev_exp_mesa(term, 5.13e10 * tf.t932, 83.111, tf.t9i))
}

/// Evaluates `c12(a,g)o16` Kunz et al. (2002) forward and reverse rates
/// (`rates/private/ratelib.f90:932-956`, `rate_c12ag_kunz`).
#[must_use]
pub fn rate_c12ag_kunz(tf: &TFactors) -> (f64, f64) {
    const A0: f64 = 1.21e8;
    const A1: f64 = 6.06e-2;
    const A2: f64 = 32.12;
    const A3: f64 = 1.7;
    const A4: f64 = 7.4e8;
    const A5: f64 = 0.47;
    const A6: f64 = 32.12;
    const A9TILDA: f64 = 3.06e10;
    const A11: f64 = 38.534;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = f_mul_mesa(
        spyres_math::exp(f_sub_mesa(
            f_neg_mesa(f_mul_mesa(A2, tf.t9i13)),
            f_div_mesa(tf.t92, A3 * A3),
        )),
        A0 * tf.t9i2,
    );
    let bb = 1.0 / spyres_math::powi(1.0 + A1 * tf.t9i23, 2);
    let cc = A4 * tf.t9i2 * spyres_math::exp(-A6 * tf.t9i13);
    let dd = 1.0 / spyres_math::powi(1.0 + A5 * tf.t9i23, 2);
    let ee = A9TILDA * tf.t9i13 * spyres_math::exp(-A11 * tf.t9i13);
    let term =
        f_add_mesa(f_add_mesa(f_mul_mesa(aa, bb), f_mul_mesa(cc, dd)), ee);
    (term, rev_exp_mesa(term, 5.132e10 * tf.t932, 83.109, tf.t9i))
}

#[inline]
fn eval_c12c12_fxt_core(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = 1.0 + 0.0396 * tf.t9;
    let zz = f_div_mesa(1.0, aa);
    let t9a = f_mul_mesa(zz, tf.t9);
    let t9a13 = spyres_math::pow(t9a, ONE_THIRD);
    let t9a56 = spyres_math::pow(t9a, FIVE_SIXTHS);
    let exp_arg = f_sub_mesa(
        f_neg_mesa(f_div_mesa(84.165, t9a13)),
        f_mul_mesa(2.12e-3, tf.t93),
    );
    let term = f_mul_mesa(
        spyres_math::exp(exp_arg),
        f_mul_mesa(f_mul_mesa(4.27e26, t9a56), tf.t9i32),
    );
    (term, 0.0)
}

/// Evaluates total `c12 + c12` CF88/Timmes rate (`fr, rr = 0`)
/// (`rates/private/ratelib.f90:980-999`, `rate_c12c12_fxt`).
///
/// Upstream computes unused derivative variables `dt9a` and `zz = dt9a/t9a`
/// which have no effect on `(fr, rr)`.
#[must_use]
pub fn rate_c12c12_fxt(tf: &TFactors) -> (f64, f64) {
    eval_c12c12_fxt_core(tf)
}

/// Evaluates basic `c12 + c12` CF88/Timmes rate (`fr, rr = 0`)
/// (`rates/private/ratelib.f90:1002-1023`, `rate_c12c12_fxt_basic`).
#[must_use]
pub fn rate_c12c12_fxt_basic(tf: &TFactors) -> (f64, f64) {
    eval_c12c12_fxt_core(tf)
}

/// Evaluates all three exit channels (`n`, `p`, `alpha`) of `c12 + c12`
/// (`rates/private/ratelib.f90:1036-1149`, `rate_c12c12npa`), returning
/// `((fr1, rr1), (fr2, rr2), (fr3, rr3))`.
#[must_use]
pub fn rate_c12c12npa(tf: &TFactors) -> ((f64, f64), (f64, f64), (f64, f64)) {
    if tf.t9 < LOW_T9_CUTOFF {
        return ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
    }
    let aa = 1.0 + 0.0396 * tf.t9;
    let t9a = spyres_math::f_div_mesa(tf.t9, aa);
    let t9a13 = spyres_math::pow(t9a, ONE_THIRD);
    let t9a56 = spyres_math::pow(t9a, FIVE_SIXTHS);
    let rate_tot = 4.27e26
        * t9a56
        * tf.t9i32
        * spyres_math::exp(-84.165 / t9a13 - 2.12e-3 * tf.t93);

    let b24n = if tf.t9 >= 1.5 {
        let bb = 0.055 * spyres_math::exp(0.976 - 0.789 * tf.t9);
        0.055 - bb
    } else {
        let bb = 1.0 + 0.0789 * tf.t9 + 7.74 * tf.t92;
        let cc = 0.766 * tf.t9i3;
        f_mul_mesa(spyres_math::exp(f_neg_mesa(f_mul_mesa(bb, cc))), 0.859)
    };

    let (b24p, b24a) = if tf.t9 > 3.0 {
        let bp = ONE_THIRD * (1.0 - b24n);
        (bp, 2.0 * bp)
    } else {
        let bp = 0.5 * (1.0 - b24n);
        (bp, bp)
    };

    let fr1 = f_mul_mesa(b24n, rate_tot);
    let rr1 = if tf.t9 > 0.1 {
        let rev1 = 3.93 * spyres_math::exp(30.161_005_15 * tf.t9i);
        f_mul_mesa(rev1, fr1)
    } else {
        f_mul_mesa(fr1, 0.0)
    };

    let fr2 = f_mul_mesa(rate_tot, b24p);
    let rr2 = if tf.t9 > 0.1 {
        rev_exp_mesa(fr2, 3.93, 25.983_259_15, tf.t9i)
    } else {
        f_mul_mesa(0.0, fr2)
    };

    let fr3 = f_mul_mesa(rate_tot, b24a);
    let rr3 = if tf.t9 > 0.1 {
        rev_exp_mesa(fr3, 2.42, 53.576_110_995, tf.t9i)
    } else {
        f_mul_mesa(0.0, fr3)
    };

    ((fr1, rr1), (fr2, rr2), (fr3, rr3))
}

/// Evaluates the alpha exit channel `c12(c12,a)ne20` of `rate_c12c12npa`
/// (`rates/private/ratelib.f90:1036-1042,1052-1149`, `rate_c12c12a_fxt`).
#[must_use]
pub fn rate_c12c12a_fxt(tf: &TFactors) -> (f64, f64) {
    rate_c12c12npa(tf).2
}

/// Evaluates the 50% `c12 + o16 -> mg24` Timmes branch
/// (`rates/private/ratelib.f90:1154-1161`, `rate_c12o16_to_mg24_fxt`).
#[must_use]
pub fn rate_c12o16_to_mg24_fxt(tf: &TFactors) -> (f64, f64) {
    let (fr, rr) = eval_analytic_rate(8, tf);
    (0.5 * fr, rr)
}

/// Evaluates the 50% `c12 + o16 -> si28` Timmes branch
/// (`rates/private/ratelib.f90:1164-1171`, `rate_c12o16_to_si28_fxt`).
#[must_use]
pub fn rate_c12o16_to_si28_fxt(tf: &TFactors) -> (f64, f64) {
    let (fr, rr) = eval_analytic_rate(8, tf);
    (0.5 * fr, rr)
}

/// Evaluates the 50% `c12(o16,p)al27` Timmes branch
/// (`rates/private/ratelib.f90:1216-1222`, `rate_c12o16p_fxt`).
#[must_use]
pub fn rate_c12o16p_fxt(tf: &TFactors) -> (f64, f64) {
    let (fr, rr) = eval_analytic_rate(8, tf);
    (0.5 * fr, rr)
}

/// Evaluates all three `c12 + o16` channels `((n -> si27), (p -> al27), (a -> mg24))`
/// (`rates/private/ratelib.f90:1264-1333`, `rate_c12o16npa`).
#[must_use]
pub fn rate_c12o16npa(tf: &TFactors) -> ((f64, f64), (f64, f64), (f64, f64)) {
    const B27N: f64 = 0.1;
    const B27P: f64 = 0.5;
    const B24A: f64 = 0.4;
    if tf.t9 < LOW_T9_CUTOFF {
        return ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
    }
    let dd = if tf.t9 >= 0.5 {
        let aa_denom = 1.0 + 0.055 * tf.t9;
        let t9a = f_div_mesa(tf.t9, aa_denom);
        let t9a13 = spyres_math::pow(t9a, ONE_THIRD);
        let t9a23 = t9a13 * t9a13;
        let t9a56 = spyres_math::pow(t9a, FIVE_SIXTHS);
        let aa = spyres_math::exp(f_neg_mesa(f_mul_mesa(
            f_mul_mesa(0.18, t9a),
            t9a,
        )));
        let bb = 1.06e-3 * spyres_math::exp(2.562 * t9a23);
        let cc = f_add_mesa(aa, bb);
        f_div_mesa(
            f_mul_mesa(
                spyres_math::exp(f_neg_mesa(f_div_mesa(106.594, t9a13))),
                f_mul_mesa(f_mul_mesa(1.72e31, t9a56), tf.t9i32),
            ),
            cc,
        )
    } else {
        0.0
    };

    let fr1 = f_mul_mesa(dd, B27N);
    let rev1 = if tf.t9 > 0.1 {
        1.58 * spyres_math::exp(4.897_246_7 * tf.t9i)
    } else {
        0.0
    };
    let rr1 = f_mul_mesa(rev1, fr1);

    let fr2 = f_mul_mesa(dd, B27P);
    let rr2 = if tf.t9 > 0.1 {
        rev_exp_mesa(fr2, 1.58, 59.997_074_5, tf.t9i)
    } else {
        0.0
    };

    let fr3 = f_mul_mesa(dd, B24A);
    let rr3 = if tf.t9 > 0.1 {
        rev_exp_mesa(fr3, 2.83, 78.564_834_5, tf.t9i)
    } else {
        0.0
    };

    ((fr1, rr1), (fr2, rr2), (fr3, rr3))
}

/// Evaluates `c12(o16,n)si27` from `rate_c12o16npa`
/// (`rates/private/ratelib.f90:1226-1232`, `rate_c12o16n`).
#[must_use]
pub fn rate_c12o16n(tf: &TFactors) -> (f64, f64) {
    rate_c12o16npa(tf).0
}

/// Evaluates `c12(o16,p)al27` from `rate_c12o16npa`
/// (`rates/private/ratelib.f90:1235-1241`, `rate_c12o16p`).
#[must_use]
pub fn rate_c12o16p(tf: &TFactors) -> (f64, f64) {
    rate_c12o16npa(tf).1
}

/// Evaluates `c13(a,n)o16` Timmes (`fxt`) forward and reverse rates
/// (`rates/private/ratelib.f90:1389-1411`, `rate_c13an_fxt`).
#[must_use]
pub fn rate_c13an_fxt(tf: &TFactors) -> (f64, f64) {
    const Q1: f64 = 1.0 / 1.648_656;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa =
        6.77e15 * tf.t9i23 * spyres_math::exp(-32.329 * tf.t9i13 - tf.t92 * Q1);
    let bb = 1.0 + 0.013 * tf.t913 + 2.04 * tf.t923 + 0.184 * tf.t9;
    // `ratelib.o:0x98ce` `mulsd aa,bb` (dst `bb`): `T9 = +Inf` makes `0*Inf`,
    // a created NaN whose x86 bits are selected explicitly (#1606).
    let cc = f_mul_mesa(bb, aa);
    let dd = 3.82e5 * tf.t9i32 * spyres_math::exp(-9.373 * tf.t9i);
    let ee = 1.41e6 * tf.t9i32 * spyres_math::exp(-11.873 * tf.t9i);
    let ff = 2.0e9 * tf.t9i32 * spyres_math::exp(-20.409 * tf.t9i);
    let gg = 2.92e9 * tf.t9i32 * spyres_math::exp(-29.283 * tf.t9i);
    let term = cc + dd + ee + ff + gg;
    (term, rev_exp_mesa(term, 5.79, 25.711, tf.t9i))
}

/// Evaluates `n14(p,g)o15` Timmes (`fxt`) forward and reverse rates
/// (`rates/private/ratelib.f90:1480-1503`, `rate_n14pg_fxt`).
#[must_use]
pub fn rate_n14pg_fxt(tf: &TFactors) -> (f64, f64) {
    const Q1: f64 = 1.0 / 10.850_436;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa =
        4.90e7 * tf.t9i23 * spyres_math::exp(-15.228 * tf.t9i13 - tf.t92 * Q1);
    // `ratelib.o:0x9507`/`0x951d` `subsd` (dst = running sum): `T9 = +Inf`
    // makes `Inf - Inf` here (#1606).
    let bb = f_sub_mesa(
        f_sub_mesa(1.0 + 0.027 * tf.t913, 0.778 * tf.t923),
        0.149 * tf.t9,
    ) + 0.261 * tf.t943
        + 0.127 * tf.t953;
    // `ratelib.o:0x955b` `mulsd aa,bb` (dst `bb`, #1606).
    let cc = f_mul_mesa(bb, aa);
    let dd = 2.37e3 * tf.t9i32 * spyres_math::exp(-3.011 * tf.t9i);
    let ee = 2.19e4 * spyres_math::exp(-12.530 * tf.t9i);
    let term = cc + dd + ee;
    (term, rev_exp_mesa(term, 2.70e10 * tf.t932, 84.678, tf.t9i))
}

/// Evaluates `o14(a,p)f17` Timmes (`fxt`) forward and reverse rates
/// (`rates/private/ratelib.f90:1575-1597`, `rate_o14ap_fxt`).
#[must_use]
pub fn rate_o14ap_fxt(tf: &TFactors) -> (f64, f64) {
    const Q1: f64 = 1.0 / 0.514_089;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa =
        1.68e13 * tf.t9i23 * spyres_math::exp(-39.388 * tf.t9i13 - tf.t92 * Q1);
    let bb = 1.0
        + 0.011 * tf.t913
        + 13.117 * tf.t923
        + 0.971 * tf.t9
        + 85.295 * tf.t943
        + 16.061 * tf.t953;
    // `ratelib.o:0x9179` `mulsd aa,bb` (dst `bb`): `T9 = +Inf` makes `0*Inf`,
    // a created NaN whose x86 bits are selected explicitly (#1606).
    let cc = f_mul_mesa(bb, aa);
    let dd = 3.31e4 * tf.t9i32 * spyres_math::exp(-11.733 * tf.t9i);
    let ee = 1.79e7 * tf.t9i32 * spyres_math::exp(-22.609 * tf.t9i);
    let ff = 9.00e3 * tf.t9113 * spyres_math::exp(-12.517 * tf.t9i);
    let term = cc + dd + ee + ff;
    (term, rev_exp_mesa(term, 4.93e-1, 13.820, tf.t9i))
}

/// Evaluates `o15(a,g)ne19` Timmes (`fxt`) forward and reverse rates
/// (`rates/private/ratelib.f90:1628-1654`, `rate_o15ag_fxt`).
#[must_use]
pub fn rate_o15ag_fxt(tf: &TFactors) -> (f64, f64) {
    const Q1: f64 = 1.0 / 9.0;
    const Q2: f64 = 1.0 / 3.751_969;
    const Q3: f64 = 1.0 / 64.0;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa =
        3.57e11 * tf.t9i23 * spyres_math::exp(-39.584 * tf.t9i13 - tf.t92 * Q1);
    // `ratelib.o:0x8e3b`/`0x8e3f` `subsd` (dst = running sum) and `0x8e4d`
    // `mulsd aa,bb` (dst `bb`): `T9 = +Inf` makes `Inf - Inf` (#1606).
    let bb = f_sub_mesa(
        f_sub_mesa(1.0 + 0.011 * tf.t913, 0.273 * tf.t923),
        0.020 * tf.t9,
    );
    let cc = f_mul_mesa(bb, aa);
    let dd =
        5.10e10 * tf.t9i23 * spyres_math::exp(-39.584 * tf.t9i13 - tf.t92 * Q2);
    let ee = 1.0
        + 0.011 * tf.t913
        + 1.59 * tf.t923
        + 0.117 * tf.t9
        + 1.81 * tf.t943
        + 0.338 * tf.t953;
    // `ratelib.o:0x8ec4` `mulsd dd,ee` (dst `ee`, #1606).
    let ff = f_mul_mesa(ee, dd);
    let gg = 3.95e-1 * tf.t9i32 * spyres_math::exp(-5.849 * tf.t9i);
    let hh = 1.90e1
        * spyres_math::pow(tf.t9, 2.85)
        * spyres_math::exp(-7.356 * tf.t9i - tf.t92 * Q3);
    let term = cc + ff + gg + hh;
    (term, rev_exp_mesa(term, 5.54e10 * tf.t932, 40.957, tf.t9i))
}

#[inline]
pub(crate) fn eval_o16o16_fxt_base(tf: &TFactors) -> f64 {
    if tf.t9 < LOW_T9_CUTOFF {
        return 0.0;
    }
    let exp_arg = f_add_mesa(
        f_sub_mesa(
            f_sub_mesa(
                f_neg_mesa(f_mul_mesa(135.93, tf.t9i13)),
                0.629 * tf.t923,
            ),
            0.445 * tf.t943,
        ),
        0.0103 * tf.t9 * tf.t9,
    );
    f_mul_mesa(spyres_math::exp(exp_arg), f_mul_mesa(7.10e36, tf.t9i23))
}

#[inline]
fn eval_o16o16_npad_base(tf: &TFactors) -> f64 {
    if tf.t9 < LOW_T9_CUTOFF {
        return 0.0;
    }
    let exp_arg = f_add_mesa(
        f_sub_mesa(
            f_sub_mesa(
                f_neg_mesa(f_mul_mesa(135.93, tf.t9i13)),
                0.629 * tf.t923,
            ),
            0.445 * tf.t943,
        ),
        0.0103 * tf.t9 * tf.t9,
    );
    f_mul_mesa(f_mul_mesa(7.10e36, tf.t9i23), spyres_math::exp(exp_arg))
}

/// Evaluates total `o16 + o16` Timmes (`fxt`, sum of exit channels)
/// (`rates/private/ratelib.f90:1777-1797`, `rate_o16o16_fxt`).
#[must_use]
pub fn rate_o16o16_fxt(tf: &TFactors) -> (f64, f64) {
    (eval_o16o16_fxt_base(tf), 0.0)
}

/// Evaluates `o16(o16,a)si28` Timmes (`fxt`, 56% branch of `rate_o16o16_fxt`)
/// (`rates/private/ratelib.f90:1807-1814`, `rate_o16o16a_fxt`).
#[must_use]
pub fn rate_o16o16a_fxt(tf: &TFactors) -> (f64, f64) {
    (eval_o16o16_fxt_base(tf) * 0.56, 0.0)
}

/// Evaluates `o16(o16,p)p31` Timmes (`fxt`, 34% branch of `rate_o16o16_fxt`)
/// (`rates/private/ratelib.f90:1816-1823`, `rate_o16o16p_fxt`).
#[must_use]
pub fn rate_o16o16p_fxt(tf: &TFactors) -> (f64, f64) {
    (eval_o16o16_fxt_base(tf) * 0.34, 0.0)
}

/// Fowler threshold cutoff rational approximation (Abramowitz & Stegun 7.1.25)
/// (`rates/private/ratelib.f90:1915-1936`, `fowthrsh`).
#[must_use]
pub fn fowthrsh(x: f64) -> f64 {
    let ag = 1.0_f64.copysign(x);
    let z = x.abs();
    let aa = 1.0 + 0.47047 * z;
    let t = 1.0 / aa;
    let t2 = t * t;
    let t3 = t2 * t;
    let tt = 0.348_024_2 * t - 0.095_879_8 * t2 + 0.747_855_6 * t3;
    let mut thrs = 0.5;
    if z != 0.0 {
        let exp_neg_z2 = spyres_math::exp(f_neg_mesa(f_mul_mesa(z, z)));
        let er = f_sub_mesa(1.0, f_mul_mesa(exp_neg_z2, tt));
        thrs = 0.5 * (1.0 - ag * er);
    }
    thrs
}

/// Evaluates all four `o16 + o16` channels:
/// `(n -> s31, p -> p31, a -> si28, d -> p30)`
/// (`rates/private/ratelib.f90:1836-1912`, `rate_o16o16npad`).
///
/// Upstream computes an unused derivative `daa` at lines 1861-1863 which has
/// no effect on the four output channels.
#[must_use]
pub fn rate_o16o16npad(
    tf: &TFactors,
) -> ((f64, f64), (f64, f64), (f64, f64), (f64, f64)) {
    if tf.t9 < LOW_T9_CUTOFF {
        return ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
    }
    let aa = eval_o16o16_npad_base(tf);

    let ezro = 3.9 * tf.t923;
    let dlt = 1.34 * spyres_math::pow(tf.t9, FIVE_SIXTHS);
    let xxt = spyres_math::f_div_mesa(
        spyres_math::f_mul_mesa(2.0, spyres_math::f_sub_mesa(2.406, ezro)),
        dlt,
    );
    let thrs = fowthrsh(xxt);
    let b32d = 0.05 * thrs;
    let b32n = 0.1;
    let b32a = 0.25;
    let b32p = 1.0 - b32d - b32a - b32n;

    let fr1 = f_mul_mesa(aa, b32n);
    let rev1 = if tf.t9 > 0.1 {
        5.92 * spyres_math::exp(-16.803_822_8 * tf.t9i)
    } else {
        0.0
    };
    let rr1 = f_mul_mesa(fr1, rev1);

    let fr2 = f_mul_mesa(b32p, aa);
    let rev2 = if tf.t9 > 0.1 {
        5.92 * spyres_math::exp(-89.078_828_6 * tf.t9i)
    } else {
        0.0
    };
    let rr2 = f_mul_mesa(fr2, rev2);

    let fr3 = f_mul_mesa(aa, b32a);
    let rev3 = if tf.t9 > 0.1 {
        3.46 * spyres_math::exp(-111.313_721_2 * tf.t9i)
    } else {
        0.0
    };
    let rr3 = f_mul_mesa(fr3, rev3);

    let fr4 = f_mul_mesa(b32d, aa);
    let rev4 = if tf.t9 > 0.1 {
        0.984 * spyres_math::exp(27.990_898_2 * tf.t9i)
    } else {
        0.0
    };
    let rr4 = f_mul_mesa(fr4, rev4);

    ((fr1, rr1), (fr2, rr2), (fr3, rr3), (fr4, rr4))
}

/// Evaluates `o16(o16,a)si28` from `rate_o16o16npad`
/// (`rates/private/ratelib.f90:1799-1805`, `rate_o16o16a`).
#[must_use]
pub fn rate_o16o16a(tf: &TFactors) -> (f64, f64) {
    rate_o16o16npad(tf).2
}

/// Evaluates `f18(p,a)o15` Wiescher & Kettner (1982) forward and reverse rates
/// (`rates/private/ratelib.f90:2053-2073`, `rate_f18pa_wk82`).
#[must_use]
pub fn rate_f18pa_wk82(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = 1.66e-10 * tf.t9i32 * spyres_math::exp(-0.302 * tf.t9i);
    let bb = 1.56e5 * tf.t9i32 * spyres_math::exp(-3.84 * tf.t9i);
    let cc = 1.36e6 * tf.t9i32 * spyres_math::exp(-5.22 * tf.t9i);
    let dd = 8.1e-5 * tf.t9i32 * spyres_math::exp(-1.05 * tf.t9i);
    let ee = 8.9e-4 * tf.t9i32 * spyres_math::exp(-1.51 * tf.t9i);
    let ff = 3.0e5 * tf.t9i32 * spyres_math::exp(-4.29 * tf.t9i);
    let term = aa + bb + cc + dd + ee + ff;
    (term, rev_exp_mesa(term, 4.93e-1, 33.433, tf.t9i))
}

/// Evaluates `f19(a,p)ne22` CF88 rate (`rr = 0`)
/// (`rates/private/ratelib.f90:2148-2160`, `rate_f19ap_cf88`).
#[must_use]
pub fn rate_f19ap_cf88(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let term = 4.50e18
        * tf.t9i23
        * spyres_math::exp(
            -43.467 * tf.t9i13 - spyres_math::powi(tf.t9 / 0.637, 2),
        )
        + 7.98e4 * tf.t932 * spyres_math::exp(-12.760 * tf.t9i);
    let fr = f_mul_mesa(
        spyres_math::exp(f_neg_mesa(f_mul_mesa(19.439, tf.t9i))),
        term * 6.36,
    );
    (fr, 0.0)
}

/// Evaluates `ne18(a,p)na21` Timmes (`fxt`) rate (`rr = 0`)
/// (`rates/private/ratelib.f90:2176-2214`, `rate_ne18ap_fxt`).
///
/// Upstream computes unused `zz = c2/aa` and `rev = 0`.
#[must_use]
pub fn rate_ne18ap_fxt(tf: &TFactors) -> (f64, f64) {
    const C1: f64 = 4.908_004_454_531_539_2e10;
    const C2: f64 = 4.959_278_456_993_650_2e-2;
    const C3: f64 = 1.928_856_440_152_128_5e1;
    const C4: f64 = 4.647_784_704_219_643_7e1;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = 1.0 + C2 * tf.t9;
    let bb = spyres_math::pow(aa, FIVE_SIXTHS);
    let cc = tf.t923 * bb;
    let dd = spyres_math::pow(aa, ONE_THIRD);
    // `ratelib.o:0x7798` `mulsd T9i13,dd` (dst `dd`): `T9 = +Inf` makes
    // `Inf*0`, a created NaN (#1606); `0x77ad` `mulsd c4,ee`, `0x77ce`
    // `mulsd c1,exp`, `0x77dd` `divsd cc`.
    let ee = f_mul_mesa(dd, tf.t9i13);
    let term = spyres_math::f_div_mesa(
        spyres_math::f_mul_mesa(
            spyres_math::exp(spyres_math::f_sub_mesa(
                C3,
                spyres_math::f_mul_mesa(ee, C4),
            )),
            C1,
        ),
        cc,
    );
    (term, 0.0)
}

/// Evaluates `ne19(p,g)na20` Timmes (`fxt`) forward and reverse rates
/// (`rates/private/ratelib.f90:2241-2265`, `rate_ne19pg_fxt`).
#[must_use]
pub fn rate_ne19pg_fxt(tf: &TFactors) -> (f64, f64) {
    const Q1: f64 = 1.0 / 1.304_164;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = 1.71e6 * tf.t9i23 * spyres_math::exp(-19.431 * tf.t9i13);
    let bb = 1.0
        + 0.021 * tf.t913
        + 0.130 * tf.t923
        + 1.95e-2 * tf.t9
        + 3.86e-2 * tf.t943
        + 1.47e-2 * tf.t953;
    // `ratelib.o:0x755a` `mulsd aa,bb` (dst `bb`): `T9 = +Inf` makes `0*Inf`,
    // a created NaN whose x86 bits are selected explicitly (#1606).
    let cc = f_mul_mesa(bb, aa);
    let dd =
        1.89e5 * tf.t9i23 * spyres_math::exp(-19.431 * tf.t9i13 - tf.t92 * Q1);
    let ee = 1.0
        + 0.021 * tf.t913
        + 2.13 * tf.t923
        + 0.320 * tf.t9
        + 2.80 * tf.t943
        + 1.07 * tf.t953;
    // `ratelib.o:0x761c` `mulsd dd,ee` (dst `ee`, #1606).
    let ff = f_mul_mesa(ee, dd);
    let gg = 8.45e3 * tf.t9i54 * spyres_math::exp(-7.64 * tf.t9i);
    let term = cc + ff + gg;
    (term, rev_exp_mesa(term, 7.39e9 * tf.t932, 25.519, tf.t9i))
}
