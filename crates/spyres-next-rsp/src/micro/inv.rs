// SPDX-License-Identifier: GPL-3.0-or-later
//! Inverse EOS root-finders (`rho_of_pt`, `t_of_erho`, `t_of_egas_rho`,
//! `t_of_prho`) using tiled EOS evaluation, safeguarded Newton-Raphson,
//! outward bracketing, and Brent fallback (`#2407`, M1).

use spyres_const::{CRAD, LN10};
use spyres_eos::{eos_gamma_pt_get, I_LN_E, I_LN_PGAS};
use spyres_num::{eval_brent_safe_zero, NumError};

use super::{RspMicro, RspMicroError};

const INV_F_TOL: f64 = 1.0e-13;
const INV_X_TOL: f64 = 1.0e-12;
const INV_MAX_ITERS: usize = 100;
const INV_MAX_STEP_DEX: f64 = 0.5;
const INV_LOG_RHO_MIN: f64 = -24.99;
const INV_LOG_RHO_MAX: f64 = 10.0;
const INV_LOG_T_MIN: f64 = 2.0;
const INV_LOG_T_MAX: f64 = 10.0;

impl RspMicro {
    /// Ideal $\gamma$-law density ($\gamma = 5/3$) for `(p, t)` (`dyn cm^-2`,
    /// `K`), matching frozen `eval1_gamma_pt_get_rho`.
    ///
    /// # Errors
    /// Returns [`RspMicroError::Inversion`] if `eos_gamma_pt_get` fails.
    pub fn gamma_rho_of_pt(
        &self,
        p: f64,
        t: f64,
    ) -> Result<f64, RspMicroError> {
        let log_p = spyres_math::log10(p);
        let log_t = spyres_math::log10(t);
        eos_gamma_pt_get(self.comp.abar, p, log_p, t, log_t, 5.0 / 3.0)
            .map(|o| o.rho)
            .map_err(|e| RspMicroError::Inversion(e.to_string()))
    }

    /// Solves $P_{\mathrm{tot}}(\rho, T) = P$ for $\rho$ (`g cm^-3`) using the
    /// tiled EOS via safeguarded Newton-Raphson with outward bracketing and
    /// Brent fallback (`eval1_mesa_Rho_given_PT`,
    /// `star/private/rsp_eval_eos_and_kap.f90:725-777`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/non-finite
    /// inputs or [`RspMicroError::Inversion`] if the root search fails.
    pub fn rho_of_pt(
        &self,
        p: f64,
        t: f64,
        rho_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(p > 0.0
            && t > 0.0
            && rho_guess > 0.0
            && p.is_finite()
            && t.is_finite()
            && rho_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid rho_of_pt inputs (P={p}, T={t}, rho_guess={rho_guess})"
            )));
        }
        let log_t = spyres_math::log10(t);
        let log_p = spyres_math::log10(p);
        let log_rho_guess = spyres_math::log10(rho_guess);
        let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
        let sol = solve_1d_root(
            "rho_of_pt",
            log_rho_guess,
            INV_LOG_RHO_MIN,
            INV_LOG_RHO_MAX,
            |log_rho| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let pgas = spyres_math::exp(z.res[I_LN_PGAS]);
                let ptot = pgas + prad;
                let f = spyres_math::log10(ptot) - log_p;
                let df = (pgas / ptot) * z.d_dlnd[I_LN_PGAS];
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }

    /// Solves total specific energy $e(\rho, T) = e$ for $T$ (`K`) using the
    /// tiled EOS via safeguarded Newton-Raphson with Brent fallback
    /// (`eval1_mesa_eosDE_and_kap`,
    /// `star/private/rsp_eval_eos_and_kap.f90:463-591`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/bad inputs or
    /// [`RspMicroError::Inversion`] if the root search fails.
    pub fn t_of_erho(
        &self,
        e: f64,
        rho: f64,
        t_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(e > 0.0
            && rho > 0.0
            && t_guess > 0.0
            && !spyres_utils::is_bad(e)
            && rho.is_finite()
            && t_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid t_of_erho inputs (e={e}, rho={rho}, t_guess={t_guess})"
            )));
        }
        let log_rho = spyres_math::log10(rho);
        let ln_e_want = spyres_math::log10(e) * LN10;
        let log_t_guess = spyres_math::log10(t_guess);
        let sol = solve_1d_root(
            "t_of_erho",
            log_t_guess,
            INV_LOG_T_MIN,
            INV_LOG_T_MAX,
            |log_t| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let f = z.res[I_LN_E] - ln_e_want;
                let df = LN10 * z.d_dln_t[I_LN_E];
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }

    /// Solves gas specific energy $e_{\mathrm{gas}}(\rho, T) = e_{\mathrm{gas}}$
    /// for $T$ (`K`) using the tiled EOS via safeguarded Newton-Raphson with
    /// Brent fallback (`eval1_mesa_eosDEgas_and_kap`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/bad inputs or
    /// [`RspMicroError::Inversion`] if the root search fails.
    pub fn t_of_egas_rho(
        &self,
        egas: f64,
        rho: f64,
        t_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(egas > 0.0
            && rho > 0.0
            && t_guess > 0.0
            && !spyres_utils::is_bad(egas)
            && rho.is_finite()
            && t_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid t_of_egas_rho inputs (egas={egas}, rho={rho}, t_guess={t_guess})"
            )));
        }
        let log_rho = spyres_math::log10(rho);
        let log_t_guess = spyres_math::log10(t_guess);
        let sol = solve_1d_root(
            "t_of_egas_rho",
            log_t_guess,
            INV_LOG_T_MIN,
            INV_LOG_T_MAX,
            |log_t| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let t = spyres_math::exp10(log_t);
                let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
                let erad = 3.0 * prad / rho;
                let e_tot = spyres_math::exp(z.res[I_LN_E]);
                let egas_val = e_tot - erad;
                let f = (egas_val - egas) / egas;
                let df = LN10 * (e_tot * z.d_dln_t[I_LN_E] - 4.0 * erad) / egas;
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }

    /// Solves $P_{\mathrm{tot}}(\rho, T) = P$ for $T$ (`K`) using the tiled EOS
    /// via safeguarded Newton-Raphson with Brent fallback
    /// (`eval1_mesa_T_given_DP`,
    /// `star/private/rsp_eval_eos_and_kap.f90:696-722`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/non-finite
    /// inputs or [`RspMicroError::Inversion`] if the root search fails.
    pub fn t_of_prho(
        &self,
        p: f64,
        rho: f64,
        t_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(p > 0.0
            && rho > 0.0
            && t_guess > 0.0
            && p.is_finite()
            && rho.is_finite()
            && t_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid t_of_prho inputs (P={p}, rho={rho}, t_guess={t_guess})"
            )));
        }
        let log_rho = spyres_math::log10(rho);
        let log_p = spyres_math::log10(p);
        let log_t_guess = spyres_math::log10(t_guess);
        let sol = solve_1d_root(
            "t_of_prho",
            log_t_guess,
            INV_LOG_T_MIN,
            INV_LOG_T_MAX,
            |log_t| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let t = spyres_math::exp10(log_t);
                let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
                let pgas = spyres_math::exp(z.res[I_LN_PGAS]);
                let ptot = pgas + prad;
                let f = spyres_math::log10(ptot) - log_p;
                let df = (pgas * z.d_dln_t[I_LN_PGAS] + 4.0 * prad) / ptot;
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }
}

/// Safeguarded 1-D Newton-Raphson solver in dex with running `[lo, hi]`
/// bracket, bisection guard, outward bracketing, and Brent fallback.
fn solve_1d_root<F>(
    label: &str,
    x_guess: f64,
    x_min: f64,
    x_max: f64,
    mut eval: F,
) -> Result<f64, RspMicroError>
where
    F: FnMut(f64) -> Result<(f64, f64), RspMicroError>,
{
    let mut x = x_guess.clamp(x_min, x_max);
    let mut lo: Option<(f64, f64)> = None;
    let mut hi: Option<(f64, f64)> = None;
    let mut prev_dx = f64::INFINITY;
    let mut prev_width = f64::INFINITY;

    let update_bracket =
        |xk: f64,
         fk: f64,
         lo: &mut Option<(f64, f64)>,
         hi: &mut Option<(f64, f64)>| {
            if fk < 0.0 {
                let replace = match *lo {
                    None => true,
                    Some((_, fl)) => fk.abs() < fl.abs(),
                };
                if replace {
                    *lo = Some((xk, fk));
                }
            } else if fk > 0.0 {
                let replace = match *hi {
                    None => true,
                    Some((_, fh)) => fk.abs() < fh.abs(),
                };
                if replace {
                    *hi = Some((xk, fk));
                }
            }
        };

    for _ in 0..INV_MAX_ITERS {
        let (f, df) = eval(x)?;
        if !f.is_finite() {
            return Err(RspMicroError::Inversion(format!(
                "{label}: non-finite residual at x={x}"
            )));
        }
        if f == 0.0 || (f.abs() <= INV_F_TOL && prev_dx.abs() <= INV_X_TOL) {
            return Ok(x);
        }
        update_bracket(x, f, &mut lo, &mut hi);

        let bracket = match (lo, hi) {
            (Some((x0, f0)), Some((x1, f1))) if (x0 - x1).abs() > 0.0 => {
                if x0 < x1 {
                    Some((x0, f0, x1, f1))
                } else {
                    Some((x1, f1, x0, f0))
                }
            }
            _ => None,
        };

        let newton_x = if df.is_finite() && df.abs() > 0.0 {
            let step = (-f / df).clamp(-INV_MAX_STEP_DEX, INV_MAX_STEP_DEX);
            Some((x + step).clamp(x_min, x_max))
        } else {
            None
        };

        let x_next = match (bracket, newton_x) {
            (Some((a, _, b, _)), Some(nx)) if nx > a && nx < b => {
                let width = b - a;
                let step_abs = (nx - x).abs();
                if step_abs > 0.5 * prev_width && width > INV_X_TOL {
                    prev_width = width;
                    a.midpoint(b)
                } else {
                    prev_width = width;
                    nx
                }
            }
            (Some((a, _, b, _)), _) => {
                prev_width = b - a;
                a.midpoint(b)
            }
            (None, Some(nx)) => nx,
            (None, None) => break,
        };

        prev_dx = x_next - x;
        if prev_dx == 0.0 {
            if f.abs() <= INV_F_TOL {
                return Ok(x);
            }
            break;
        }
        x = x_next;
    }

    run_brent_fallback(label, x_guess, x_min, x_max, lo, hi, eval)
}

/// Completes [`solve_1d_root`] using a sign-changing bracket (reusing any
/// bracket found during Newton, or searching outward) and Brent's method.
fn run_brent_fallback<F>(
    label: &str,
    x_guess: f64,
    x_min: f64,
    x_max: f64,
    lo: Option<(f64, f64)>,
    hi: Option<(f64, f64)>,
    mut eval: F,
) -> Result<f64, RspMicroError>
where
    F: FnMut(f64) -> Result<(f64, f64), RspMicroError>,
{
    let (a, fa, b, fb) = if let (Some((x0, f0)), Some((x1, f1))) = (lo, hi) {
        if x0 < x1 {
            (x0, f0, x1, f1)
        } else {
            (x1, f1, x0, f0)
        }
    } else {
        find_bracket(
            label,
            x_guess.clamp(x_min, x_max),
            x_min,
            x_max,
            &mut eval,
        )?
    };

    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }

    let mut eval_err: Option<RspMicroError> = None;
    let brent_res = eval_brent_safe_zero(
        a,
        b,
        f64::EPSILON,
        INV_X_TOL,
        INV_F_TOL,
        |xv| match eval(xv) {
            Ok((fv, _)) if fv.is_finite() => Ok(fv),
            Ok(_) => Err(NumError::NonFiniteValue("non-finite residual")),
            Err(e) => {
                eval_err = Some(e);
                Err(NumError::NonFiniteValue("eos eval failed"))
            }
        },
        fa,
        fb,
    );
    match brent_res {
        Ok((root, f_root))
            if f_root.is_finite() && f_root.abs() <= INV_F_TOL.max(1.0e-11) =>
        {
            Ok(root)
        }
        Ok((root, f_root)) => Err(RspMicroError::Inversion(format!(
            "{label}: Brent stopped at x={root}, f={f_root}"
        ))),
        Err(num_err) => Err(eval_err.unwrap_or_else(|| {
            RspMicroError::Inversion(format!(
                "{label}: Brent failed: {num_err}"
            ))
        })),
    }
}

/// Searches outward from `x0` within `[x_min, x_max]` for a sign change.
fn find_bracket<F>(
    label: &str,
    x0: f64,
    x_min: f64,
    x_max: f64,
    eval: &mut F,
) -> Result<(f64, f64, f64, f64), RspMicroError>
where
    F: FnMut(f64) -> Result<(f64, f64), RspMicroError>,
{
    let (f0, _) = eval(x0)?;
    if !f0.is_finite() {
        return Err(RspMicroError::Inversion(format!(
            "{label}: non-finite residual at bracket origin x={x0}"
        )));
    }
    if f0 == 0.0 {
        return Ok((x0, 0.0, x0, 0.0));
    }
    let mut step = 0.05_f64;
    let mut last_lo = (x0, f0);
    let mut last_hi = (x0, f0);
    while step <= 6.4 {
        let cand_lo = (x0 - step).clamp(x_min, x_max);
        if cand_lo < last_lo.0 {
            if let Ok((fl, _)) = eval(cand_lo) {
                if fl.is_finite() {
                    if fl == 0.0 {
                        return Ok((cand_lo, 0.0, cand_lo, 0.0));
                    }
                    if (fl < 0.0) != (last_lo.1 < 0.0) {
                        return Ok((cand_lo, fl, last_lo.0, last_lo.1));
                    }
                    last_lo = (cand_lo, fl);
                }
            }
        }
        let cand_hi = (x0 + step).clamp(x_min, x_max);
        if cand_hi > last_hi.0 {
            if let Ok((fh, _)) = eval(cand_hi) {
                if fh.is_finite() {
                    if fh == 0.0 {
                        return Ok((cand_hi, 0.0, cand_hi, 0.0));
                    }
                    if (fh < 0.0) != (last_hi.1 < 0.0) {
                        return Ok((last_hi.0, last_hi.1, cand_hi, fh));
                    }
                    last_hi = (cand_hi, fh);
                }
            }
        }
        step *= 2.0;
    }
    Err(RspMicroError::Inversion(format!(
        "{label}: failed to bracket root near x={x0} in [{x_min}, {x_max}]"
    )))
}
