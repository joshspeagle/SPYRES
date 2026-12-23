// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired Mg-to-Co analytic Timmes (`fxt`) and Champagne (`c96`) nuclear
//! reaction rate evaluators ported from `rates/private/ratelib.f90:2391-3371`.

use spyres_autodiff::f_min_mesa;
use spyres_const::{ONE_THIRD, TWO_THIRDS};
use spyres_math::{f_add_mesa, f_mul_mesa, f_sub_mesa};

use crate::tfactors::TFactors;

use super::{f_neg_mesa, rev_exp_mesa, LOW_T9_CUTOFF};

#[derive(Clone, Copy)]
enum FxtRevMode {
    FwdWithT932,
    FwdNoT932,
    RevNoT932,
}

#[derive(Clone, Copy)]
struct FxtCubicParams {
    c1: f64,
    c2: f64,
    c3: f64,
    pre: f64,
    e_arg: f64,
    rev_pre: f64,
    rev_arg: f64,
    rev_mode: FxtRevMode,
}

#[inline]
fn eval_fxt_cubic(tf: &TFactors, p: FxtCubicParams) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    // Upstream `min(tf% T9, 10.0d0)` (`rates/private/ratelib.f90:2535` and
    // the 20 sibling cubic `*_fxt` routines) lowers in `ratelib.o`
    // (`0x45af`..`0x653f`) to `minsd .LC31(%rip), %xmm0` (`src = 10.0`,
    // `dst = tf.t9`).
    let z = f_min_mesa(tf.t9, 10.0);
    let z2 = z * z;
    let z3 = z2 * z;
    let aa = 1.0 + p.c1 * z + p.c2 * z2 + p.c3 * z3;
    let term = f_mul_mesa(
        p.pre * tf.t9i23,
        spyres_math::exp(f_neg_mesa(f_mul_mesa(
            aa,
            f_mul_mesa(-p.e_arg, tf.t9i13),
        ))),
    );
    match p.rev_mode {
        FxtRevMode::FwdWithT932 => (
            term,
            rev_exp_mesa(
                term,
                f_mul_mesa(p.rev_pre, tf.t932),
                -p.rev_arg,
                tf.t9i,
            ),
        ),
        FxtRevMode::FwdNoT932 => {
            (term, rev_exp_mesa(term, p.rev_pre, -p.rev_arg, tf.t9i))
        }
        FxtRevMode::RevNoT932 => {
            (rev_exp_mesa(term, p.rev_pre, -p.rev_arg, tf.t9i), term)
        }
    }
}

/// Evaluates `mg24(a,g)si28` forward and reverse rates
/// (`rates/private/ratelib.f90:2391-2415`, `rate_mg24ag_fxt`).
#[must_use]
pub fn rate_mg24ag_fxt(tf: &TFactors) -> (f64, f64) {
    const RC121: f64 = 0.1;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = 4.78e1 * tf.t9i32 * spyres_math::exp(-13.506 * tf.t9i);
    let bb = 2.38e3 * tf.t9i32 * spyres_math::exp(-15.218 * tf.t9i);
    let cc = 2.47e2 * tf.t932 * spyres_math::exp(-15.147 * tf.t9i);
    let dd = RC121 * 1.72e-9 * tf.t9i32 * spyres_math::exp(-5.028 * tf.t9i);
    let ee = RC121 * 1.25e-3 * tf.t9i32 * spyres_math::exp(-7.929 * tf.t9i);
    let ff = RC121 * 2.43e1 * tf.t9i * spyres_math::exp(-11.523 * tf.t9i);
    let gg = 5.0 * spyres_math::exp(-15.882 * tf.t9i);
    let hh = 1.0 + gg;
    let hhi = 1.0 / hh;
    let term = (aa + bb + cc + dd + ee + ff) * hhi;
    (term, rev_exp_mesa(term, 6.27e10 * tf.t932, 115.862, tf.t9i))
}

/// Evaluates `mg24(a,p)al27` forward and reverse rates
/// (`rates/private/ratelib.f90:2432-2461`, `rate_mg24ap_fxt`).
#[must_use]
pub fn rate_mg24ap_fxt(tf: &TFactors) -> (f64, f64) {
    const RC148: f64 = 0.1;
    const Q1: f64 = 1.0 / 0.024_649;
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa =
        1.10e8 * tf.t9i23 * spyres_math::exp(-23.261 * tf.t9i13 - tf.t92 * Q1);
    let bb = 1.0
        + 0.018 * tf.t913
        + 12.85 * tf.t923
        + 1.61 * tf.t9
        + 89.87 * tf.t943
        + 28.66 * tf.t953;
    // `ratelib.o:0x6ab9` `mulsd aa,bb` (dst `bb`): `T9 = +Inf` makes `0*Inf`,
    // a created NaN whose x86 bits are selected explicitly (#1606).
    let term1 = f_mul_mesa(bb, aa);
    let aa2 = 129.0 * tf.t9i32 * spyres_math::exp(-2.517 * tf.t9i);
    let bb2 = 5660.0 * tf.t972 * spyres_math::exp(-3.421 * tf.t9i);
    let cc = RC148 * 3.89e-8 * tf.t9i32 * spyres_math::exp(-0.853 * tf.t9i);
    let dd = RC148 * 8.18e-9 * tf.t9i32 * spyres_math::exp(-1.001 * tf.t9i);
    let term2 = aa2 + bb2 + cc + dd;
    let ee = ONE_THIRD * spyres_math::exp(-9.792 * tf.t9i);
    let ff = TWO_THIRDS * spyres_math::exp(-11.773 * tf.t9i);
    let gg = 1.0 + ee + ff;
    let term = (term1 + term2) / gg;
    (rev_exp_mesa(term, 1.81, 18.572, tf.t9i), term)
}

/// Evaluates `al27(p,g)si28` Champagne (1996) fit forward and reverse rates
/// (`rates/private/ratelib.f90:2477-2498`, `rate_al27pg_c96`).
#[must_use]
pub fn rate_al27pg_c96(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let aa = f_mul_mesa(
        spyres_math::exp(f_neg_mesa(f_mul_mesa(23.26, tf.t9i13))),
        1.32e9 * tf.t9i23,
    );
    let bb = 3.22e-10 * tf.t9i32 * spyres_math::exp(-0.836 * tf.t9i) * 0.17;
    let cc = 1.74 * tf.t9i32 * spyres_math::exp(-2.269 * tf.t9i);
    let dd = 9.92 * tf.t9i32 * spyres_math::exp(-2.492 * tf.t9i);
    let ee = 4.29e1 * tf.t9i32 * spyres_math::exp(-3.273 * tf.t9i);
    let ff = 1.34e2 * tf.t9i32 * spyres_math::exp(-3.654 * tf.t9i);
    let gg = 1.77e4
        * spyres_math::pow(tf.t9, 0.53)
        * spyres_math::exp(-4.588 * tf.t9i);
    let term = f_add_mesa(
        f_add_mesa(
            f_add_mesa(f_add_mesa(f_add_mesa(f_add_mesa(aa, bb), cc), dd), ee),
            ff,
        ),
        gg,
    );
    (term, rev_exp_mesa(term, 1.13e11 * tf.t932, 134.434, tf.t9i))
}

/// Evaluates `si28(a,g)s32` forward and reverse rates
/// (`rates/private/ratelib.f90:2523-2548`, `rate_si28ag_fxt`).
#[must_use]
pub fn rate_si28ag_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 6.340e-2,
            c2: 2.541e-3,
            c3: -2.900e-4,
            pre: 4.82e22,
            e_arg: -61.015,
            rev_pre: 6.461e10,
            rev_arg: -80.643,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `si28(a,p)p31` forward and reverse rates
/// (`rates/private/ratelib.f90:2556-2574`, `rate_si28ap_fxt`).
#[must_use]
pub fn rate_si28ap_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 2.798e-3,
            c2: 2.763e-3,
            c3: -2.341e-4,
            pre: 4.16e13,
            e_arg: -25.631,
            rev_pre: 0.5825,
            rev_arg: -22.224,
            rev_mode: FxtRevMode::RevNoT932,
        },
    )
}

/// Evaluates `p31(p,g)s32` forward and reverse rates
/// (`rates/private/ratelib.f90:2593-2612`, `rate_p31pg_fxt`).
#[must_use]
pub fn rate_p31pg_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.928e-1,
            c2: -1.540e-2,
            c3: 6.444e-4,
            pre: 1.08e16,
            e_arg: -27.042,
            rev_pre: 3.764e10,
            rev_arg: -102.865,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `s32(a,g)ar36` forward and reverse rates
/// (`rates/private/ratelib.f90:2642-2660`, `rate_s32ag_fxt`).
#[must_use]
pub fn rate_s32ag_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 4.913e-2,
            c2: 4.637e-3,
            c3: -4.067e-4,
            pre: 1.16e24,
            e_arg: -66.690,
            rev_pre: 6.616e10,
            rev_arg: -77.080,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `s32(a,p)cl35` forward and reverse rates
/// (`rates/private/ratelib.f90:2668-2686`, `rate_s32ap_fxt`).
#[must_use]
pub fn rate_s32ap_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.041e-1,
            c2: -1.368e-2,
            c3: 6.969e-4,
            pre: 1.27e16,
            e_arg: -31.044,
            rev_pre: 1.144,
            rev_arg: -21.643,
            rev_mode: FxtRevMode::RevNoT932,
        },
    )
}

/// Evaluates `cl35(p,g)ar36` forward and reverse rates
/// (`rates/private/ratelib.f90:2705-2720`, `rate_cl35pg_fxt`).
///
/// Upstream evaluates the polynomial directly on `tf.t9` without the `10.0` cap.
#[must_use]
pub fn rate_cl35pg_fxt(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    // `ratelib.f90:2715` (`ratelib.o:0x5ec6` `subsd` with dst `T9*c + 1`,
    // `0x5ed7` `addsd`; `0x5eeb` `mulsd 29.483*T9i13,aa` with dst `aa`, then
    // `0x5eef` `xorpd`). `T9 = +Inf` makes `Inf - Inf`, a created NaN that
    // the negation then flips (#1606).
    let aa = f_add_mesa(
        f_sub_mesa(1.0 + 1.761e-1 * tf.t9, 1.322e-2 * tf.t92),
        5.245e-4 * tf.t93,
    );
    let exp_arg = f_neg_mesa(f_mul_mesa(aa, f_mul_mesa(29.483, tf.t9i13)));
    let term = f_mul_mesa(4.48e16 * tf.t9i23, spyres_math::exp(exp_arg));
    (term, rev_exp_mesa(term, 7.568e10 * tf.t932, 98.722, tf.t9i))
}

/// Evaluates `ar36(a,g)ca40` forward and reverse rates
/// (`rates/private/ratelib.f90:2748-2766`, `rate_ar36ag_fxt`).
#[must_use]
pub fn rate_ar36ag_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.458e-1,
            c2: -1.069e-2,
            c3: 3.790e-4,
            pre: 2.81e30,
            e_arg: -78.271,
            rev_pre: 6.740e10,
            rev_arg: -81.711,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `ar36(a,p)k39` forward and reverse rates
/// (`rates/private/ratelib.f90:2773-2791`, `rate_ar36ap_fxt`).
#[must_use]
pub fn rate_ar36ap_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 4.826e-3,
            c2: -5.534e-3,
            c3: 4.021e-4,
            pre: 2.76e13,
            e_arg: -34.922,
            rev_pre: 1.128,
            rev_arg: -14.959,
            rev_mode: FxtRevMode::RevNoT932,
        },
    )
}

/// Evaluates `k39(p,g)ca40` forward and reverse rates
/// (`rates/private/ratelib.f90:2809-2827`, `rate_k39pg_fxt`).
#[must_use]
pub fn rate_k39pg_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.622e-1,
            c2: -1.119e-2,
            c3: 3.910e-4,
            pre: 4.09e16,
            e_arg: -31.727,
            rev_pre: 7.600e10,
            rev_arg: -96.657,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `ca40(a,g)ti44` forward and reverse rates
/// (`rates/private/ratelib.f90:2856-2874`, `rate_ca40ag_fxt`).
#[must_use]
pub fn rate_ca40ag_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.650e-2,
            c2: 5.973e-3,
            c3: -3.889e-4,
            pre: 4.66e24,
            e_arg: -76.435,
            rev_pre: 6.843e10,
            rev_arg: -59.510,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `ca40(a,p)sc43` forward and reverse rates
/// (`rates/private/ratelib.f90:2882-2900`, `rate_ca40ap_fxt`).
#[must_use]
pub fn rate_ca40ap_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: -1.206e-2,
            c2: 7.753e-3,
            c3: -5.071e-4,
            pre: 4.54e14,
            e_arg: -32.177,
            rev_pre: 2.229,
            rev_arg: -40.966,
            rev_mode: FxtRevMode::RevNoT932,
        },
    )
}

/// Evaluates `sc43(p,g)ti44` forward and reverse rates
/// (`rates/private/ratelib.f90:2922-2940`, `rate_sc43pg_fxt`).
#[must_use]
pub fn rate_sc43pg_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.023e-1,
            c2: -2.242e-3,
            c3: -5.463e-5,
            pre: 3.85e16,
            e_arg: -33.234,
            rev_pre: 1.525e11,
            rev_arg: -100.475,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `ti44(a,g)cr48` forward and reverse rates
/// (`rates/private/ratelib.f90:2970-2988`, `rate_ti44ag_fxt`).
#[must_use]
pub fn rate_ti44ag_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.066e-1,
            c2: -1.102e-2,
            c3: 5.324e-4,
            pre: 1.37e26,
            e_arg: -81.227,
            rev_pre: 6.928e10,
            rev_arg: -89.289,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `ti44(a,p)v47` forward and reverse rates
/// (`rates/private/ratelib.f90:2996-3014`, `rate_ti44ap_fxt`).
#[must_use]
pub fn rate_ti44ap_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 2.655e-2,
            c2: -3.947e-3,
            c3: 2.522e-4,
            pre: 6.54e20,
            e_arg: -66.678,
            rev_pre: 1.104,
            rev_arg: -4.723,
            rev_mode: FxtRevMode::RevNoT932,
        },
    )
}

/// Evaluates `v47(p,g)cr48` forward and reverse rates
/// (`rates/private/ratelib.f90:3034-3052`, `rate_v47pg_fxt`).
#[must_use]
pub fn rate_v47pg_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 9.979e-2,
            c2: -2.269e-3,
            c3: -6.662e-5,
            pre: 2.05e17,
            e_arg: -35.568,
            rev_pre: 7.649e10,
            rev_arg: -93.999,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `cr48(a,g)fe52` forward and reverse rates
/// (`rates/private/ratelib.f90:3082-3100`, `rate_cr48ag_fxt`).
#[must_use]
pub fn rate_cr48ag_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 6.325e-2,
            c2: -5.671e-3,
            c3: 2.848e-4,
            pre: 1.04e23,
            e_arg: -81.420,
            rev_pre: 7.001e10,
            rev_arg: -92.177,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `cr48(a,p)mn51` forward and reverse rates
/// (`rates/private/ratelib.f90:3108-3126`, `rate_cr48ap_fxt`).
#[must_use]
pub fn rate_cr48ap_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.384e-2,
            c2: 1.081e-3,
            c3: -5.933e-5,
            pre: 1.83e26,
            e_arg: -86.741,
            rev_pre: 0.6087,
            rev_arg: -6.510,
            rev_mode: FxtRevMode::FwdNoT932,
        },
    )
}

/// Evaluates `mn51(p,g)fe52` forward and reverse rates
/// (`rates/private/ratelib.f90:3146-3164`, `rate_mn51pg_fxt`).
#[must_use]
pub fn rate_mn51pg_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 8.922e-2,
            c2: -1.256e-3,
            c3: -9.453e-5,
            pre: 3.77e17,
            e_arg: -37.516,
            rev_pre: 1.150e11,
            rev_arg: -85.667,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `fe52(a,g)ni56` forward and reverse rates
/// (`rates/private/ratelib.f90:3182-3200`, `rate_fe52ag_fxt`).
#[must_use]
pub fn rate_fe52ag_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 7.846e-2,
            c2: -7.430e-3,
            c3: 3.723e-4,
            pre: 1.05e27,
            e_arg: -91.674,
            rev_pre: 7.064e10,
            rev_arg: -92.850,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `fe52(a,p)co55` forward and reverse rates
/// (`rates/private/ratelib.f90:3208-3226`, `rate_fe52ap_fxt`).
#[must_use]
pub fn rate_fe52ap_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 1.367e-2,
            c2: 7.428e-4,
            c3: -3.050e-5,
            pre: 1.30e27,
            e_arg: -91.674,
            rev_pre: 0.4597,
            rev_arg: -9.470,
            rev_mode: FxtRevMode::FwdNoT932,
        },
    )
}

/// Evaluates `fe52(n,g)fe53` forward and reverse rates
/// (`rates/private/ratelib.f90:3242-3258`, `rate_fe52ng_fxt`).
#[must_use]
pub fn rate_fe52ng_fxt(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let tq2 = tf.t9 - 0.348;
    let term = f_mul_mesa(
        9.604e5,
        spyres_math::exp(f_neg_mesa(f_mul_mesa(0.0626, tq2))),
    );
    (term, rev_exp_mesa(term, 2.43e9 * tf.t932, 123.951, tf.t9i))
}

/// Evaluates `fe53(n,g)fe54` forward and reverse rates
/// (`rates/private/ratelib.f90:3261-3279`, `rate_fe53ng_fxt`).
#[must_use]
pub fn rate_fe53ng_fxt(tf: &TFactors) -> (f64, f64) {
    if tf.t9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    let tq1 = spyres_math::f_div_mesa(tf.t9, 0.348);
    let tq10 = spyres_math::pow(tq1, 0.10);
    let tq2 = spyres_math::f_sub_mesa(tf.t9, 0.348);
    let term = spyres_math::f_mul_mesa(
        spyres_math::f_mul_mesa(1.817e6, tq10),
        spyres_math::exp(f_neg_mesa(spyres_math::f_mul_mesa(0.06319, tq2))),
    );
    (
        term,
        rev_exp_mesa(term, f_mul_mesa(1.56e11, tf.t932), 155.284, tf.t9i),
    )
}

/// Evaluates `fe54(p,g)co55` forward and reverse rates
/// (`rates/private/ratelib.f90:3291-3310`, `rate_fe54pg_fxt`).
#[must_use]
pub fn rate_fe54pg_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 9.593e-2,
            c2: -3.445e-3,
            c3: 8.594e-5,
            pre: 4.51e17,
            e_arg: -38.483,
            rev_pre: 2.400e9,
            rev_arg: -58.605,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}

/// Evaluates `co55(p,g)ni56` forward and reverse rates
/// (`rates/private/ratelib.f90:3353-3371`, `rate_co55pg_fxt`).
#[must_use]
pub fn rate_co55pg_fxt(tf: &TFactors) -> (f64, f64) {
    eval_fxt_cubic(
        tf,
        FxtCubicParams {
            c1: 9.894e-2,
            c2: -3.131e-3,
            c3: -2.160e-5,
            pre: 1.21e18,
            e_arg: -39.604,
            rev_pre: 1.537e11,
            rev_arg: -83.382,
            rev_mode: FxtRevMode::FwdWithT932,
        },
    )
}
