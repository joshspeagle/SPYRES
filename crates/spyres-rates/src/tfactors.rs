// SPDX-License-Identifier: GPL-3.0-or-later
//! Precomputed temperature power factors (`T_Factors`), REACLIB 7-parameter
//! polynomial evaluator, and detailed-balance reverse rate coefficients
//! (`rates/private/ratelib.f90`, `rates/private/reaclib_eval.f90`, and
//! `rates/private/reaclib_support.f90:217-257`).

use spyres_autodiff::f_max_mesa;
use spyres_const::{
    AVO, BOLTZM, FIVE_THIRDS, FOUR_THIRDS, HBAR, LN10, ONE_THIRD, PI,
    TWO_THIRDS,
};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

use crate::types::{ReaclibTerm, MAX_LN_LAMBDA};

const LAM_MAX: f64 = 1.0e99;

pub use spyres_chem::{get_partition_fcn_indx, T_PART as TPART};

/// Precomputed fractional powers of $T_9 = T / 10^9\,\mathrm{K}$ matching
/// `T_Factors` in `rates/public/rates_def.f90` and `tfactors` in `ratelib.f90`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TFactors {
    /// Clamped $\log_{10}(T/\mathrm{K}) = \max(\log_{10} T, 0)$.
    pub log_t: f64,
    /// Clamped temperature $T = \max(T, 1\,\mathrm{K})$.
    pub temp: f64,
    /// Natural log of temperature $\ln(T/\mathrm{K})$.
    pub ln_t: f64,
    /// Temperature in $10^9\,\mathrm{K}$, $T_9 = 10^{-9} T$.
    pub t9: f64,
    /// Natural log of $T_9$, $\ln T_9 = \ln T - 9 \ln 10$.
    pub ln_t9: f64,
    /// $T_9^2$.
    pub t92: f64,
    /// $T_9^3$.
    pub t93: f64,
    /// $T_9^4$.
    pub t94: f64,
    /// $T_9^5$.
    pub t95: f64,
    /// $T_9^6$.
    pub t96: f64,
    /// $T_9^7$.
    pub t97: f64,
    /// $T_9^{-1}$.
    pub t9i: f64,
    /// $T_9^{-2}$.
    pub t9i2: f64,
    /// $T_9^{-3}$.
    pub t9i3: f64,
    /// $T_9^{1/2}$.
    pub t912: f64,
    /// $T_9^{3/2}$.
    pub t932: f64,
    /// $T_9^{5/2}$.
    pub t952: f64,
    /// $T_9^{7/2}$.
    pub t972: f64,
    /// $T_9^{-1/2}$.
    pub t9i12: f64,
    /// $T_9^{-3/2}$.
    pub t9i32: f64,
    /// $T_9^{-5/2}$.
    pub t9i52: f64,
    /// $T_9^{-7/2}$.
    pub t9i72: f64,
    /// $T_9^{1/3}$.
    pub t913: f64,
    /// $T_9^{2/3}$.
    pub t923: f64,
    /// $T_9^{4/3}$.
    pub t943: f64,
    /// $T_9^{5/3}$.
    pub t953: f64,
    /// $T_9^{7/3}$.
    pub t973: f64,
    /// $T_9^{11/3}$.
    pub t9113: f64,
    /// $T_9^{-1/3}$.
    pub t9i13: f64,
    /// $T_9^{-2/3}$.
    pub t9i23: f64,
    /// $T_9^{-4/3}$.
    pub t9i43: f64,
    /// $T_9^{-5/3}$.
    pub t9i53: f64,
    /// $T_9^{1/4}$.
    pub t914: f64,
    /// $T_9^{3/4}$.
    pub t934: f64,
    /// $T_9^{5/4}$.
    pub t954: f64,
    /// $T_9^{7/4}$.
    pub t974: f64,
    /// $T_9^{-1/4}$.
    pub t9i14: f64,
    /// $T_9^{-3/4}$.
    pub t9i34: f64,
    /// $T_9^{-5/4}$.
    pub t9i54: f64,
    /// $T_9^{-7/4}$.
    pub t9i74: f64,
    /// $T_9^{1/5}$.
    pub t915: f64,
    /// $T_9^{-1/5}$.
    pub t9i15: f64,
    /// $T_9^{3/5}$.
    pub t935: f64,
    /// $T_9^{-3/5}$.
    pub t9i35: f64,
    /// $T_9^{4/5}$.
    pub t945: f64,
    /// $T_9^{-4/5}$.
    pub t9i45: f64,
    /// $T_9^{6/5}$.
    pub t965: f64,
    /// $T_9^{-6/5}$.
    pub t9i65: f64,
    /// $T_9^{1/6}$.
    pub t916: f64,
    /// $T_9^{-1/6}$.
    pub t9i16: f64,
    /// $T_9^{7/6}$.
    pub t976: f64,
    /// $T_9^{-7/6}$.
    pub t9i76: f64,
    /// $T_9^{1/7}$.
    pub t917: f64,
    /// $T_9^{-1/7}$.
    pub t9i17: f64,
    /// $T_9^{2/7}$.
    pub t927: f64,
    /// $T_9^{-2/7}$.
    pub t9i27: f64,
    /// $T_9^{4/7}$.
    pub t947: f64,
    /// $T_9^{-4/7}$.
    pub t9i47: f64,
    /// $T_9^{1/8}$.
    pub t918: f64,
    /// $T_9^{-1/8}$.
    pub t9i18: f64,
    /// $T_9^{3/8}$.
    pub t938: f64,
    /// $T_9^{-3/8}$.
    pub t9i38: f64,
    /// $T_9^{5/8}$.
    pub t958: f64,
    /// $T_9^{-5/8}$.
    pub t9i58: f64,
}

impl TFactors {
    /// Initializes [`TFactors`] from `(log_t_in, temp_in)` using exact Fortran
    /// operation order (`ratelib.f90:tfactors`).
    #[must_use]
    pub fn from_log_t(log_t_in: f64, temp_in: f64) -> Self {
        // `rates/private/ratelib.f90:3530-3531` (`ratelib.o:0x3ef5` `maxsd (%rsi),%xmm0`,
        // `0x3ee9` `maxsd (%rdx),%xmm1`, `#1148`, `#1169`, `#1244`).
        let log_t = f_max_mesa(0.0, log_t_in);
        let temp = f_max_mesa(1.0, temp_in);
        let ln_t = log_t * LN10;
        let ln_t9 = (log_t - 9.0) * LN10;
        let t9 = temp * 1.0e-9;

        let t92 = t9 * t9;
        let t93 = t92 * t9;
        let t94 = t93 * t9;
        let t95 = t94 * t9;
        let t96 = t95 * t9;
        let t97 = t96 * t9;

        let t912 = spyres_math::f_sqrt_mesa(t9);
        let t932 = t9 * t912;
        let t952 = t9 * t932;
        let t972 = t9 * t952;

        let t913 = spyres_math::pow(t9, ONE_THIRD);
        let t923 = t913 * t913;
        let t943 = t9 * t913;
        let t953 = t9 * t923;
        let t973 = t953 * t923;
        let t9113 = t973 * t943;

        let t914 = spyres_math::pow(t9, 0.25);
        let t934 = t914 * t914 * t914;
        let t954 = t9 * t914;
        let t974 = t9 * t934;

        let t915 = spyres_math::pow(t9, 0.2);
        let t935 = t915 * t915 * t915;
        let t945 = t915 * t935;
        let t965 = t9 * t915;

        let t916 = spyres_math::pow(t9, 1.0 / 6.0);
        let t976 = t9 * t916;

        let t917 = spyres_math::pow(t9, 1.0 / 7.0);
        let t927 = t917 * t917;
        let t947 = t927 * t927;

        let t918 = spyres_math::f_sqrt_mesa(t914);
        let t938 = t918 * t918 * t918;
        let t958 = t938 * t918 * t918;

        let t9i = spyres_math::f_div_mesa(1.0, t9);
        let t9i2 = t9i * t9i;
        let t9i3 = t9i2 * t9i;

        let t9i12 = spyres_math::f_div_mesa(1.0, t912);
        let t9i32 = t9i * t9i12;
        let t9i52 = t9i * t9i32;
        let t9i72 = t9i * t9i52;

        let t9i13 = spyres_math::f_div_mesa(1.0, t913);
        let t9i23 = t9i13 * t9i13;
        let t9i43 = t9i * t9i13;
        let t9i53 = t9i * t9i23;

        let t9i14 = spyres_math::f_div_mesa(1.0, t914);
        let t9i34 = t9i14 * t9i14 * t9i14;
        let t9i54 = t9i * t9i14;
        let t9i74 = t9i * t9i34;

        let t9i15 = spyres_math::f_div_mesa(1.0, t915);
        let t9i35 = t9i15 * t9i15 * t9i15;
        let t9i45 = t9i15 * t9i35;
        let t9i65 = t9i * t9i15;

        let t9i16 = spyres_math::f_div_mesa(1.0, t916);
        let t9i76 = spyres_math::f_div_mesa(1.0, t976);

        let t9i17 = spyres_math::f_div_mesa(1.0, t917);
        let t9i27 = t9i17 * t9i17;
        let t9i47 = t9i27 * t9i27;

        let t9i18 = spyres_math::f_div_mesa(1.0, t918);
        let t9i38 = t9i18 * t9i18 * t9i18;
        let t9i58 = t9i38 * t9i18 * t9i18;

        Self {
            log_t,
            temp,
            ln_t,
            t9,
            ln_t9,
            t92,
            t93,
            t94,
            t95,
            t96,
            t97,
            t9i,
            t9i2,
            t9i3,
            t912,
            t932,
            t952,
            t972,
            t9i12,
            t9i32,
            t9i52,
            t9i72,
            t913,
            t923,
            t943,
            t953,
            t973,
            t9113,
            t9i13,
            t9i23,
            t9i43,
            t9i53,
            t914,
            t934,
            t954,
            t974,
            t9i14,
            t9i34,
            t9i54,
            t9i74,
            t915,
            t9i15,
            t935,
            t9i35,
            t945,
            t9i45,
            t965,
            t9i65,
            t916,
            t9i16,
            t976,
            t9i76,
            t917,
            t9i17,
            t927,
            t9i27,
            t947,
            t9i47,
            t918,
            t9i18,
            t938,
            t9i38,
            t958,
            t9i58,
        }
    }

    /// Initializes [`TFactors`] directly from temperature $T$ ($\mathrm{K}$).
    #[must_use]
    pub fn from_temp(temp_in: f64) -> Self {
        // `ratelib.f90:3531` (`ratelib.o:0x3ee9`: `maxsd (%rdx),%xmm1`, `#1148`, `#1169`, `#1244`).
        let temp = f_max_mesa(1.0, temp_in);
        Self::from_log_t(spyres_math::log10(temp), temp)
    }
}

/// Evaluates a slice of [`ReaclibTerm`]s at temperature
/// $T_9 = T / 10^9\,\mathrm{K}$ matching `reaction_rates`
/// (`rates/private/reaclib_eval.f90:34-222`), returning
/// `(lambda, dlambda_dlnT, rlambda, drlambda_dlnT)`.
///
/// When `forward_only` is `true`, reverse detailed-balance evaluation is skipped
/// and `(rlambda, drlambda_dlnT)` are returned as `(0.0, 0.0)`.
#[must_use]
pub fn eval_reaclib_terms_with_mode(
    terms: &[ReaclibTerm],
    t9: f64,
    reaclib_min_t9: f64,
    check_e_flag: bool,
    forward_only: bool,
) -> (f64, f64, f64, f64) {
    // `rates/private/reaclib_eval.f90:86-222`

    if terms.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let rflag0 = terms[0].rflag;
    if t9 < reaclib_min_t9
        && rflag0 != b'w'
        && !(check_e_flag && rflag0 == b'e')
    {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let t9inv = 1.0 / t9;
    let ln_t9 = spyres_math::log(t9);
    let f = [
        1.0,
        t9inv,
        spyres_math::pow(t9inv, ONE_THIRD),
        spyres_math::pow(t9, ONE_THIRD),
        t9,
        spyres_math::pow(t9, FIVE_THIRDS),
        ln_t9,
    ];
    // `reaclib_eval.o` (`compute_some_lambdas`): `0xb4c` `mulsd` then `0xb56`
    // `xorpd` negates the product `-(T9inv*T9inv)`, and `0xb8d` `mulsd
    // one_third` then `0xb9d` `xorpd` negates `-(pow*one_third)`; the sign
    // flip lands on a NaN product too (#1606).
    let dt9fac_dt9 = [
        0.0,
        -(t9inv * t9inv),
        -(spyres_math::pow(t9inv, FOUR_THIRDS) * ONE_THIRD),
        ONE_THIRD * spyres_math::pow(t9inv, TWO_THIRDS),
        1.0,
        FIVE_THIRDS * spyres_math::pow(t9, TWO_THIRDS),
        t9inv,
    ];
    // `dT9fac_dlnT = T9*dT9fac_dT9` (`reaclib_eval.f90:118`): `0xc78` `mulpd
    // T9,dT9fac` (dst `dT9fac`) for elements 1..6 and `0xc8b` `mulsd
    // T9inv,T9` (dst `T9`) for element 7. `T9 = +-0` or `+-Inf` creates the
    // x86 default NaN here, selected explicitly so aarch64 matches (#1606).
    let df_dln_t = [
        f_mul_mesa(dt9fac_dt9[0], t9),
        f_mul_mesa(dt9fac_dt9[1], t9),
        f_mul_mesa(dt9fac_dt9[2], t9),
        f_mul_mesa(dt9fac_dt9[3], t9),
        f_mul_mesa(dt9fac_dt9[4], t9),
        f_mul_mesa(dt9fac_dt9[5], t9),
        f_mul_mesa(t9, dt9fac_dt9[6]),
    ];

    let mut indx = get_partition_fcn_indx(t9);
    if indx >= 24 {
        indx = 23;
    }

    let mut lam_sum = 0.0;
    let mut dlam_sum = 0.0;
    let mut rlam_sum = 0.0;
    let mut drlam_sum = 0.0;

    for term in terms {
        let mut ln1 = 0.0;
        for k in 0..7 {
            ln1 += f[k] * term.coeffs[k];
        }
        if ln1.is_nan() {
            ln1 = reaclib_dot_nan(&f, &term.coeffs, false);
        }
        let (ln_l, lam, dlam) = if ln1 > MAX_LN_LAMBDA {
            (MAX_LN_LAMBDA, LAM_MAX, 0.0)
        } else {
            let lam_v = spyres_math::exp(ln1);
            let mut dln_l = 0.0;
            for k in 0..7 {
                dln_l += df_dln_t[k] * term.coeffs[k];
            }
            if dln_l.is_nan() {
                dln_l = reaclib_dot_nan(&df_dln_t, &term.coeffs, true);
            }
            // `reaclib_eval.o:0xeb7` `mulsd lambda,dot` (dst = dot).
            (ln1, lam_v, f_mul_mesa(dln_l, lam_v))
        };
        // `sum(lambdas)` (`reaclib_eval.o:0x1360`..`0x137f`: `addsd x,acc`).
        lam_sum = f_add_mesa(lam_sum, lam);
        dlam_sum = f_add_mesa(dlam_sum, dlam);

        if forward_only {
            continue;
        }

        let (inv_lam, dinv_lam) = eval_reaclib_inverse_term_pre(
            term, t9, t9inv, ln_t9, indx, ln_l, lam, dlam,
        );
        rlam_sum = f_add_mesa(rlam_sum, inv_lam);
        drlam_sum = f_add_mesa(drlam_sum, dinv_lam);
    }

    (lam_sum, dlam_sum, rlam_sum, drlam_sum)
}

/// Exact x86 NaN bits for the REACLIB `dot_product` of
/// `compute_some_lambdas` (`reaclib_eval.f90:122,131`), taken only when the
/// native sum is NaN (non-NaN results are host-independent, #1606).
///
/// `reaclib_eval.o` sums elements 1..6 as `acc = acc + coeff*fac`
/// (`0xd7d`/`0xe8a` `mulpd fac,coeff` with dst `coeff`, `0xd88`/`0xe95`
/// `addsd prod,acc`), then adds element 7 with the product as destination:
/// `fac(7)*coeff(7)` for `ln1` (`0xdae` `mulsd coeff,fac`, `0xdb2` `addsd
/// acc,prod`) and `coeff(7)*dfac(7)` for `dlnL` (`0xea6` `mulsd dfac,coeff`,
/// `0xeb3` `addsd acc,prod`).
#[cold]
#[inline(never)]
fn reaclib_dot_nan(fac: &[f64; 7], coeffs: &[f64; 7], deriv: bool) -> f64 {
    let mut acc = 0.0;
    for k in 0..6 {
        acc = f_add_mesa(acc, f_mul_mesa(coeffs[k], fac[k]));
    }
    let last = if deriv {
        f_mul_mesa(coeffs[6], fac[6])
    } else {
        f_mul_mesa(fac[6], coeffs[6])
    };
    f_add_mesa(last, acc)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_reaclib_inverse_term_pre(
    term: &ReaclibTerm,
    t9: f64,
    t9inv: f64,
    ln_t9: f64,
    indx: usize,
    ln_l: f64,
    lam: f64,
    dlam: f64,
) -> (f64, f64) {
    let (qratio, dqratio_dln_t) = if indx < 1 {
        (1.0, 0.0)
    } else {
        let m = indx - 1;
        let dt = TPART[m + 1] - TPART[m];
        let tfac = (t9 - TPART[m]) / dt;
        let dtfac_dln_t = t9 / dt;
        let a = spyres_math::f_div_mesa(term.inv_part[m + 1], term.inv_part[m]);
        let blurp = spyres_math::pow(a, tfac);
        let qr = spyres_math::f_mul_mesa(term.inv_part[m], blurp);
        // `reaclib_eval.o:0x5d9` `mulsd Qratio,log(A)` (dst `log(A)`), then
        // `0x5e4` `mulsd dtfac_dlnT` (#1606).
        let dqr = spyres_math::f_mul_mesa(
            spyres_math::f_mul_mesa(spyres_math::log(a), qr),
            dtfac_dln_t,
        );
        (qr, dqr)
    };

    // `reaclib_eval.f90:183-186` (`reaclib_eval.o:0x884` `mulsd 1.5,exp`,
    // `0x895` `mulsd T9i,coeff2`, `0x89f` `addsd`, `0x8a5` `mulsd exp15,lnT9`,
    // `0x8a9`/`0x8ae` `addsd x,acc`). `T9 = +-0` makes `coeff2*T9i` a
    // created NaN when `coeff2 = 0` (#1606).
    let inv_exp15 = f64::from(term.inv_exp) * 1.5;
    let c2_t9i = f_mul_mesa(term.inv_c2, t9inv);
    let ln1_inv = f_add_mesa(
        f_add_mesa(f_add_mesa(ln_l, term.inv_c1), c2_t9i),
        f_mul_mesa(ln_t9, inv_exp15),
    );
    let (fac1, dfac1_dln_t) = if ln1_inv < MAX_LN_LAMBDA {
        let f1 = spyres_math::exp(ln1_inv);
        // `reaclib_eval.f90:199` (`reaclib_eval.o:0x7cf`: `maxsd .LC8(1e-99),%xmm10`, `#1148`, `#1244`).
        // `0x7ee` `divsd`, `0x7f7` `subsd coeff2*T9i` (the object folds
        // `coeff2*dT9i_dlnT` into a subtraction), `0x800` `addsd 1.5*exp`,
        // `0x809` `mulsd fac1,dln1` (dst `dln1`, #1606).
        let dln1 = f_add_mesa(
            f_sub_mesa(f_div_mesa(dlam, f_max_mesa(lam, 1.0e-99)), c2_t9i),
            inv_exp15,
        );
        (f1, f_mul_mesa(dln1, f1))
    } else {
        (LAM_MAX, 0.0)
    };

    // `0x820` `mulsd fac1,Qratio` (dst `Qratio`); `0x833` `mulsd
    // dfac1,Qratio`, `0x837` `mulsd dQratio,fac1`, `0x83c` `addsd` with dst
    // `fac1*dQratio` (#1606).
    let inv_lam = f_mul_mesa(qratio, fac1);
    let dinv_lam = if lam < 1.0e-99 {
        0.0
    } else {
        f_add_mesa(
            f_mul_mesa(fac1, dqratio_dln_t),
            f_mul_mesa(qratio, dfac1_dln_t),
        )
    };
    (inv_lam, dinv_lam)
}

/// Evaluates one detailed-balance reverse reaction rate
/// `(inv_lambda, dinv_lambda_dlnT)` from caller-supplied forward
/// `(ln_l, lam, dlam)` matching `compute_some_inverse_lambdas`
/// (`rates/private/reaclib_eval.f90:144-222`).
#[must_use]
pub fn eval_reaclib_inverse_term(
    term: &ReaclibTerm,
    t9: f64,
    ln_l: f64,
    lam: f64,
    dlam: f64,
) -> (f64, f64) {
    let mut indx = get_partition_fcn_indx(t9);
    if indx >= 24 {
        indx = 23;
    }
    eval_reaclib_inverse_term_pre(
        term,
        t9,
        1.0 / t9,
        spyres_math::log(t9),
        indx,
        ln_l,
        lam,
        dlam,
    )
}

/// Evaluates a slice of [`ReaclibTerm`]s at temperature
/// $T_9 = T / 10^9\,\mathrm{K}$ with both forward and reverse rates, returning
/// `(lambda, dlambda_dlnT, rlambda, drlambda_dlnT)`.
#[must_use]
pub fn eval_reaclib_terms(
    terms: &[ReaclibTerm],
    t9: f64,
    reaclib_min_t9: f64,
    check_e_flag: bool,
) -> (f64, f64, f64, f64) {
    eval_reaclib_terms_with_mode(terms, t9, reaclib_min_t9, check_e_flag, false)
}

/// Evaluates the detailed-balance reverse-to-forward multiplier
/// $\lambda_{\mathrm{rev}} / \lambda_{\mathrm{fwd}}$ for a single REACLIB term
/// at temperature $T_9 = T / 10^9\,\mathrm{K}$ (`compute_some_inverse_lambdas`
/// with `lambda = 1, ln_lambda = 0` in `rates/private/reaclib_eval.f90:144-222`,
/// called by `eval_table_reverse` in `rates/private/raw_rates.f90:880-920`).
#[must_use]
pub fn eval_reaclib_inverse_ratio(term: &ReaclibTerm, t9: f64) -> f64 {
    let mut indx = get_partition_fcn_indx(t9);
    if indx >= 24 {
        indx = 23;
    }
    let qratio = if indx < 1 {
        1.0
    } else {
        let m = indx - 1;
        let p0 = term.inv_part[m];
        let p1 = term.inv_part[m + 1];
        let dt = TPART[m + 1] - TPART[m];
        let tfac = (t9 - TPART[m]) / dt;
        let a = p1 / p0;
        p0 * spyres_math::pow(a, tfac)
    };

    let ln_t9 = spyres_math::log(t9);
    let t9i = 1.0 / t9;
    let ln1 =
        term.inv_c1 + term.inv_c2 * t9i + 1.5 * f64::from(term.inv_exp) * ln_t9;
    let fac1 = if ln1 < MAX_LN_LAMBDA {
        spyres_math::exp(ln1)
    } else {
        LAM_MAX
    };
    fac1 * qratio
}

#[inline]
pub(crate) fn compute_rev_ratio_c1_with_fac(
    m_in: f64,
    g_in: f64,
    m_out: f64,
    g_out: f64,
    inv_exp: i32,
    fac: f64,
    strict: bool,
) -> f64 {
    let tmp = m_in / m_out;
    let (pow_fn, powi_fn, log_fn): (
        fn(f64, f64) -> f64,
        fn(f64, i32) -> f64,
        fn(f64) -> f64,
    ) = if strict {
        (
            spyres_math::pow_strict,
            spyres_math::powi_strict,
            spyres_math::log_strict,
        )
    } else {
        (spyres_math::pow, spyres_math::powi, spyres_math::log)
    };
    let mut c1 = pow_fn(tmp, 1.5) * (g_in / g_out);
    if inv_exp != 0 {
        c1 *= powi_fn(fac, inv_exp);
    }
    log_fn(c1)
}

/// Computes the detailed-balance first reverse coefficient
/// `inverse_coefficients(1)` from nuclear masses `w` (`AMU`) and ground-state
/// spins `spin` matching runtime `compute_rev_ratio`
/// (`rates/private/reaclib_support.f90:217-257`).
#[must_use]
pub fn compute_rev_ratio_coeff1(
    w_in: &[f64],
    spin_in: &[f64],
    w_out: &[f64],
    spin_out: &[f64],
) -> f64 {
    let fac = spyres_math::pow_strict(
        1.0e9 * BOLTZM / (2.0 * PI * HBAR * HBAR * AVO),
        1.5,
    ) / AVO;
    let g_in: f64 = spin_in.iter().map(|&s| 2.0 * s + 1.0).product();
    let g_out: f64 = spin_out.iter().map(|&s| 2.0 * s + 1.0).product();
    let m_in: f64 = w_in.iter().copied().product();
    let m_out: f64 = w_out.iter().copied().product();
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let inv_exp = (w_in.len() as i32) - (w_out.len() as i32);
    compute_rev_ratio_c1_with_fac(m_in, g_in, m_out, g_out, inv_exp, fac, true)
}
