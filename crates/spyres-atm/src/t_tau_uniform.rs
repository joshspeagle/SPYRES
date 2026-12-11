// SPDX-License-Identifier: GPL-3.0-or-later
//! Grey $T(\tau)$ atmosphere with uniform opacity (`atm_t_tau_uniform.f90`).
//!
//! Ports `eval_T_tau_uniform` (0.5-underrelaxed fixed-point opacity iteration
//! with implicit partial derivative fixup) and `build_T_tau_uniform` (outward
//! `dopri5` integration of $dr / d\ln\tau = -\tau / (\kappa \rho)$).

use crate::dopri5_atm::{dopri5_atm, map_dopri5_atm_error, SoloutAction};
use crate::t_tau_relations::eval_t_tau;
use crate::types::{
    AtmEosCallbackResult, AtmError, AtmEvalOutput, AtmKapCallbackResult,
    AtmStructure, ATM_LND, NUM_RESULTS_FOR_BUILD_ATM,
};
use crate::utils::{eval_paczynski_gradr, pack_atm_structure_sgl};
use spyres_const::{CLIGHT, LN10, PI};
use spyres_eos::{I_CHI_RHO, I_CHI_T};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};
use spyres_utils::is_bad;

#[allow(clippy::too_many_arguments)]
fn eval_uniform_data(
    tau: f64,
    teff: f64,
    g: f64,
    l: f64,
    m: f64,
    cgrav: f64,
    kap: f64,
    pextra_factor: f64,
    t_tau_id: i32,
    skip_partials: bool,
) -> Result<AtmEvalOutput, AtmError> {
    // No x86 NaN routing is needed here (`#1606`): any NaN created in
    // `P0`, `Pextra`, `Pfactor` or `P` makes `lnP` bad and returns an error,
    // and with `P` finite and positive and `L > 0` (checked by the caller;
    // `build_data` skips partials) no partial below can create a NaN.
    let p0 = tau * g / kap;
    let pextra =
        pextra_factor * (kap / tau) * (l / m) / (6.0 * PI * CLIGHT * cgrav);
    let pfactor = 1.0 + pextra;
    let p = p0 * pfactor;
    let ln_p = spyres_math::log(p);
    if is_bad(ln_p) {
        return Err(AtmError::CallbackError {
            context: "eval_uniform_data",
            detail: format!("bad lnP={ln_p}"),
        });
    }
    let ln_t = eval_t_tau(t_tau_id, tau, teff)?;

    if skip_partials {
        return Ok(AtmEvalOutput {
            ln_t,
            dln_t_dl: 0.0,
            dln_t_dln_r: 0.0,
            dln_t_dln_m: 0.0,
            dln_t_dln_kap: 0.0,
            ln_p,
            dln_p_dl: 0.0,
            dln_p_dln_r: 0.0,
            dln_p_dln_m: 0.0,
            dln_p_dln_kap: 0.0,
            kap,
        });
    }

    let dlogg_dln_r = -2.0;
    let dlogg_dln_m = 1.0;

    let dp0_dl = 0.0;
    let dp0_dln_r = dlogg_dln_r * p0;
    let dp0_dln_m = dlogg_dln_m * p0;
    let dp0_dln_kap = -p0;

    let dpfactor_dl = pextra / l;
    let dpfactor_dln_r = 0.0;
    let dpfactor_dln_m = -pextra;
    let dpfactor_dln_kap = pextra;

    let dln_p_dl = (dp0_dl * pfactor + p0 * dpfactor_dl) / p;
    let dln_p_dln_r = (dp0_dln_r * pfactor + p0 * dpfactor_dln_r) / p;
    let dln_p_dln_m = (dp0_dln_m * pfactor + p0 * dpfactor_dln_m) / p;
    let dln_p_dln_kap = (dp0_dln_kap * pfactor + p0 * dpfactor_dln_kap) / p;

    let dln_teff_dl = 0.25 / l;
    let dln_teff_dln_r = -0.5;
    let dln_t_dln_teff = 1.0;

    let dln_t_dl = dln_teff_dl * dln_t_dln_teff;
    let dln_t_dln_r = dln_teff_dln_r * dln_t_dln_teff;

    Ok(AtmEvalOutput {
        ln_t,
        dln_t_dl,
        dln_t_dln_r,
        dln_t_dln_m: 0.0,
        dln_t_dln_kap: 0.0,
        ln_p,
        dln_p_dl,
        dln_p_dln_r,
        dln_p_dln_m,
        dln_p_dln_kap,
        kap,
    })
}

/// Evaluates surface $(\ln T, \ln P, \kappa)$ from a $T(\tau)$ relation with uniform
/// opacity (`eval_T_tau_uniform` in `atm_t_tau_uniform.f90`).
///
/// When `max_iters == 0`, uses `kap_guess` directly without calling `eos_proc`
/// or `kap_proc`. When `max_iters > 0`, iterates $\kappa$ with 0.5 underrelaxation
/// until $|\kappa_{\mathrm{prev}} - \kappa| / (\mathrm{errtol} + \mathrm{errtol}\,\kappa) < 1$
/// and applies the implicit partial derivative correction.
///
/// # Errors
/// Returns [`AtmError`] if $L, R, M \le 0$, callbacks fail, or opacity
/// iteration fails to converge.
#[allow(clippy::too_many_arguments)]
pub fn eval_t_tau_uniform<E, K>(
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    kap_guess: f64,
    pextra_factor: f64,
    t_tau_id: i32,
    mut eos_proc: E,
    mut kap_proc: K,
    errtol: f64,
    max_iters: usize,
    skip_partials: bool,
    teff: f64,
) -> Result<AtmEvalOutput, AtmError>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
    K: FnMut(
        f64,
        f64,
        &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError>,
{
    if l <= 0.0 || r <= 0.0 || m <= 0.0 {
        return Err(AtmError::InvalidArgument {
            context: "eval_t_tau_uniform",
            detail: format!("require L, R, M > 0, got L={l}, R={r}, M={m}"),
        });
    }
    // `atm/make/atm_t_tau_uniform.o`
    // `__atm_t_tau_uniform_MOD_eval_t_tau_uniform+0x124..+0x148`: `M` is the
    // destination of the product (#1606).
    let g = f_div_mesa(f_mul_mesa(m, cgrav), f_mul_mesa(r, r));
    let mut kap = kap_guess;
    let mut out = eval_uniform_data(
        tau_surf,
        teff,
        g,
        l,
        m,
        cgrav,
        kap,
        pextra_factor,
        t_tau_id,
        skip_partials,
    )?;
    if is_bad(out.ln_t) || is_bad(out.ln_p) {
        return Err(AtmError::CallbackError {
            context: "eval_t_tau_uniform",
            detail: format!("bad lnT={} or lnP={}", out.ln_t, out.ln_p),
        });
    }

    if max_iters == 0 {
        return Ok(out);
    }

    let mut converged = false;
    let mut last_eos = None;
    let mut last_kap = None;

    for _ in 1..=max_iters {
        let eos_res = eos_proc(out.ln_p, out.ln_t)?;
        let kap_prev = kap;
        let kap_res = kap_proc(eos_res.ln_rho, out.ln_t, &eos_res)?;
        kap = kap_res.kap;

        let err = (kap_prev - kap).abs() / (errtol + errtol * kap);
        last_eos = Some(eos_res);
        last_kap = Some(kap_res);

        if err < 1.0 {
            converged = true;
            out.kap = kap;
            break;
        }

        kap = kap_prev + 0.5 * (kap - kap_prev);
        out = eval_uniform_data(
            tau_surf,
            teff,
            g,
            l,
            m,
            cgrav,
            kap,
            pextra_factor,
            t_tau_id,
            skip_partials,
        )?;
    }

    if !converged {
        return Err(AtmError::ConvergenceFailed {
            context: "eval_t_tau_uniform",
            detail: format!("exceeded max_iters={max_iters}"),
        });
    }

    if !skip_partials {
        let eos_res = last_eos.as_ref().unwrap();
        let kap_res = last_kap.as_ref().unwrap();
        let chi_rho = eos_res.res[I_CHI_RHO];
        let chi_t = eos_res.res[I_CHI_T];

        // Operand order from `atm/make/atm_t_tau_uniform.o`
        // `__atm_t_tau_uniform_MOD_eval_t_tau_uniform+0x864..+0xa03` (#1606).
        // gfortran evaluates the common denominator once and shares each pair
        // of cross products between the P and T rows, subtracting them in
        // both orders.
        let a = f_div_mesa(kap_res.dlnkap_dln_rho, chi_rho); // dlnkap_dlnP_T
        let b = f_sub_mesa(
            kap_res.dlnkap_dln_t,
            f_div_mesa(f_mul_mesa(kap_res.dlnkap_dln_rho, chi_t), chi_rho),
        ); // dlnkap_dlnT_P
        let (p_l, p_r, p_m, p_k) = (
            out.dln_p_dl,
            out.dln_p_dln_r,
            out.dln_p_dln_m,
            out.dln_p_dln_kap,
        );
        let (t_l, t_r, t_m, t_k) = (
            out.dln_t_dl,
            out.dln_t_dln_r,
            out.dln_t_dln_m,
            out.dln_t_dln_kap,
        );

        let denom =
            f_sub_mesa(f_sub_mesa(1.0, f_mul_mesa(p_k, a)), f_mul_mesa(t_k, b));
        let pk_tl = f_mul_mesa(p_k, t_l);
        let pl_tk = f_mul_mesa(p_l, t_k);
        let pk_tr = f_mul_mesa(p_k, t_r);
        let tk_pr = f_mul_mesa(t_k, p_r);
        let pk_tm = f_mul_mesa(p_k, t_m);
        let tk_pm = f_mul_mesa(t_k, p_m);
        let row = |cross: f64, other: f64, slope: f64, own: f64| {
            f_div_mesa(
                f_add_mesa(f_mul_mesa(f_sub_mesa(cross, other), slope), own),
                denom,
            )
        };

        let dln_p_dl = row(pk_tl, pl_tk, b, p_l);
        let dln_t_dl = row(pl_tk, pk_tl, a, t_l);
        let dln_p_dln_r = row(pk_tr, tk_pr, b, p_r);
        let dln_t_dln_r = row(tk_pr, pk_tr, a, t_r);
        let dln_p_dln_m = row(pk_tm, tk_pm, b, p_m);
        let dln_t_dln_m = row(tk_pm, pk_tm, a, t_m);

        out.dln_p_dl = dln_p_dl;
        out.dln_t_dl = dln_t_dl;
        out.dln_p_dln_r = dln_p_dln_r;
        out.dln_t_dln_r = dln_t_dln_r;
        out.dln_p_dln_m = dln_p_dln_m;
        out.dln_t_dln_m = dln_t_dln_m;
        out.dln_p_dln_kap = 0.0;
        out.dln_t_dln_kap = 0.0;
    }

    Ok(out)
}

/// Builds the outward-to-inward 19-column atmosphere structure profile using
/// `dopri5` under uniform opacity (`build_T_tau_uniform` in `atm_t_tau_uniform.f90`).
///
/// # Errors
struct UniformBuildCtx<'a, E> {
    l: f64,
    r: f64,
    teff: f64,
    m: f64,
    cgrav: f64,
    kap: f64,
    pextra_factor: f64,
    t_tau_id: i32,
    g: f64,
    eos_proc: &'a mut E,
    points: Vec<[f64; NUM_RESULTS_FOR_BUILD_ATM]>,
}

impl<E> UniformBuildCtx<'_, E>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
{
    /// Evaluates one uniform-opacity structure zone (`build_data`,
    /// `atm/private/atm_t_tau_uniform.f90:479-561`).
    fn build_data(
        &mut self,
        lntau: f64,
        delta_r: f64,
    ) -> Result<[f64; NUM_RESULTS_FOR_BUILD_ATM], AtmError> {
        let tau = spyres_math::exp(lntau);
        let ev = eval_uniform_data(
            tau,
            self.teff,
            self.g,
            self.l,
            self.m,
            self.cgrav,
            self.kap,
            self.pextra_factor,
            self.t_tau_id,
            true,
        )?;
        let eos_res = (self.eos_proc)(ev.ln_p, ev.ln_t)?;
        let gradr = eval_paczynski_gradr(
            spyres_math::exp(ev.ln_t),
            spyres_math::exp(ev.ln_p),
            spyres_math::exp(eos_res.ln_rho),
            tau,
            self.kap,
            self.l,
            self.m,
            self.r,
            self.cgrav,
        );
        Ok(pack_atm_structure_sgl(
            delta_r, ev.ln_p, ev.ln_t, self.kap, 0.0, 0.0, tau, gradr, &eos_res,
        ))
    }

    /// RHS for radial depth integration (`build_fcn`,
    /// `atm/private/atm_t_tau_uniform.f90:381-417`).
    fn build_fcn(
        &mut self,
        x: f64,
        _h: f64,
        y: [f64; 1],
    ) -> Result<[f64; 1], AtmError> {
        let sgl = self.build_data(x, y[0])?;
        let tau = spyres_math::exp(x);
        let rho = spyres_math::exp(sgl[ATM_LND]);
        // `atm/make/atm_t_tau_uniform.o` `build_fcn.2+0xdc..+0xe9`: the
        // quotient is negated after the division (#1606).
        Ok([-f_div_mesa(tau, f_mul_mesa(self.kap, rho))])
    }

    /// Online step observer collecting outward structure points (`build_solout`,
    /// `atm/private/atm_t_tau_uniform.f90:420-476`).
    fn build_solout(
        &mut self,
        _nr: usize,
        _xold: f64,
        x: f64,
        y: [f64; 1],
    ) -> SoloutAction {
        match self.build_data(x, y[0]) {
            Ok(sgl) => {
                self.points.push(sgl);
                SoloutAction::Continue
            }
            Err(_) => SoloutAction::Stop,
        }
    }
}

/// Builds an outward-in uniform-opacity atmosphere structure (`build_T_tau_uniform`
/// in `atm/private/atm_t_tau_uniform.f90:244-563`), omitting the unused
/// `kap_proc` argument for backward compatibility with existing Rust callers.
///
/// See [`build_t_tau_uniform_with_kap`] for the full upstream signature.
///
/// # Errors
/// Returns [`AtmError`] if `dlogtau <= 0` or ODE integration fails.
#[allow(clippy::too_many_arguments)]
pub fn build_t_tau_uniform<E>(
    tau_surf: f64,
    l: f64,
    r: f64,
    teff: f64,
    m: f64,
    cgrav: f64,
    kap: f64,
    pextra_factor: f64,
    tau_outer: f64,
    t_tau_id: i32,
    eos_proc: E,
    errtol: f64,
    dlogtau: f64,
) -> Result<AtmStructure, AtmError>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
{
    let noop_kap = |_: f64,
                    _: f64,
                    _: &AtmEosCallbackResult|
     -> Result<AtmKapCallbackResult, AtmError> {
        unreachable!(
            "uniform opacity build_T_tau_uniform never invokes kap_proc"
        )
    };
    build_t_tau_uniform_with_kap(
        tau_surf,
        l,
        r,
        teff,
        m,
        cgrav,
        kap,
        pextra_factor,
        tau_outer,
        t_tau_id,
        eos_proc,
        noop_kap,
        errtol,
        dlogtau,
    )
}

/// Builds an outward-in uniform-opacity atmosphere structure with upstream's
/// full signature including the unused `kap_proc` dummy callback
/// (`build_T_tau_uniform` in `atm/private/atm_t_tau_uniform.f90:244-563`).
///
/// # Errors
/// Returns [`AtmError`] if `dlogtau <= 0` or ODE integration fails.
#[allow(clippy::too_many_arguments)]
pub fn build_t_tau_uniform_with_kap<E, K>(
    tau_surf: f64,
    l: f64,
    r: f64,
    teff: f64,
    m: f64,
    cgrav: f64,
    kap: f64,
    pextra_factor: f64,
    tau_outer: f64,
    t_tau_id: i32,
    mut eos_proc: E,
    _kap_proc: K,
    errtol: f64,
    dlogtau: f64,
) -> Result<AtmStructure, AtmError>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
    K: FnMut(
        f64,
        f64,
        &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError>,
{
    if dlogtau <= 0.0 {
        return Err(AtmError::InvalidArgument {
            context: "build_t_tau_uniform",
            detail: format!("require dlogtau > 0, got {dlogtau}"),
        });
    }
    // `atm/make/atm_t_tau_uniform.o`
    // `__atm_t_tau_uniform_MOD_build_t_tau_uniform+0x262..+0x274` (#1606).
    let g = f_div_mesa(f_mul_mesa(cgrav, m), f_mul_mesa(r, r));
    if tau_outer > tau_surf {
        return Ok(AtmStructure { points: Vec::new() });
    }
    let lntau_outer = spyres_math::log(tau_outer);
    let lntau_surf = spyres_math::log(tau_surf);
    let dlntau_max = -dlogtau * LN10;
    let dlntau = 0.5 * dlntau_max;

    let mut ctx = UniformBuildCtx {
        l,
        r,
        teff,
        m,
        cgrav,
        kap,
        pextra_factor,
        t_tau_id,
        g,
        eos_proc: &mut eos_proc,
        points: Vec::with_capacity(100),
    };

    dopri5_atm(
        &mut ctx,
        lntau_surf,
        lntau_outer,
        [0.0],
        dlntau,
        dlntau_max,
        errtol,
        errtol,
        0,
        UniformBuildCtx::build_fcn,
        Some(UniformBuildCtx::build_solout),
    )
    .map_err(|e| map_dopri5_atm_error(e, "build_t_tau_uniform"))?;

    ctx.points.reverse();
    Ok(AtmStructure { points: ctx.points })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ATM_T_TAU_EDDINGTON;
    use spyres_eos::NUM_EOS_BASIC_RESULTS;

    /// The x86 SSE2 default NaN that MESA's reference build creates.
    const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

    #[test]
    fn zero_chi_rho_creates_x86_default_nan_in_partials() {
        // chiRho = dlnkap_dlnRho = 0 makes 0/0 in both dlnkap_dlnP_T and
        // dlnkap_dlnT_P (#1606).
        let eos = |_: f64, _: f64| {
            Ok(AtmEosCallbackResult {
                ln_rho: -10.0,
                res: [0.0; NUM_EOS_BASIC_RESULTS],
                dres_dln_rho: [0.0; NUM_EOS_BASIC_RESULTS],
                dres_dln_t: [0.0; NUM_EOS_BASIC_RESULTS],
            })
        };
        let kap = |_: f64, _: f64, _: &AtmEosCallbackResult| {
            Ok(AtmKapCallbackResult {
                kap: 0.01,
                dlnkap_dln_rho: 0.0,
                dlnkap_dln_t: 0.0,
            })
        };
        let out = eval_t_tau_uniform(
            2.0 / 3.0,
            3.8e33,
            7.0e10,
            2.0e33,
            6.67e-8,
            0.01,
            1.0,
            ATM_T_TAU_EDDINGTON,
            eos,
            kap,
            1.0e-6,
            5,
            false,
            5800.0,
        )
        .expect("eval_t_tau_uniform");
        assert_eq!(out.dln_t_dl.to_bits(), X86_DEFAULT_NAN);
        assert_eq!(out.dln_p_dl.to_bits(), X86_DEFAULT_NAN);
        assert_eq!(out.dln_p_dln_m.to_bits(), X86_DEFAULT_NAN);
    }
}
