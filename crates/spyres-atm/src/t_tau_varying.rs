// SPDX-License-Identifier: GPL-3.0-or-later
//! Grey and solar-calibrated $T(\tau)$ atmosphere with depth-varying opacity (`atm_t_tau_varying.f90`).
//!
//! Ports `eval_T_tau_varying` (inward `dopri5` integration of
//! $d\ln P / d\ln\tau = \tau g / (\kappa P)$ from $\tau_{\mathrm{outer}} = 10^{-5} \tau_{\mathrm{surf}}$
//! with up to 3 retry scalings $\times 10$, plus central finite differencing
//! $\Delta \ln T_{\mathrm{eff}} = 10^{-4}$ when `skip_partials == false`) and
//! `build_T_tau_varying`.

use crate::dopri5_atm::{dopri5_atm, map_dopri5_atm_error, SoloutAction};
use crate::t_tau_relations::eval_t_tau;
use crate::types::{
    AtmEosCallbackResult, AtmError, AtmEvalOutput, AtmKapCallbackResult,
    AtmStructure, ATM_KAP, ATM_LND, NUM_RESULTS_FOR_BUILD_ATM,
};
use crate::utils::{
    eval_paczynski_gradr, pack_atm_structure_sgl, radiation_pressure,
};
use spyres_const::{CGAS, LN10};
use spyres_math::{f_div_mesa, f_mul_mesa, f_sub_mesa};

struct VaryingEvalCtx<'a, E, K> {
    teff: f64,
    g: f64,
    t_tau_id: i32,
    eos_proc: &'a mut E,
    kap_proc: &'a mut K,
}

impl<E, K> VaryingEvalCtx<'_, E, K>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
    K: FnMut(
        f64,
        f64,
        &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError>,
{
    /// Hydrostatic equilibrium RHS (`eval_fcn`,
    /// `atm/private/atm_t_tau_varying.f90:383-450`).
    fn eval_fcn(
        &mut self,
        x: f64,
        _h: f64,
        y: [f64; 1],
    ) -> Result<[f64; 1], AtmError> {
        let tau = spyres_math::exp(x);
        let ln_p = y[0];
        let ln_t = eval_t_tau(self.t_tau_id, tau, self.teff)?;
        let eos_res = (self.eos_proc)(ln_p, ln_t)?;
        let kap_res = (self.kap_proc)(eos_res.ln_rho, ln_t, &eos_res)?;
        // `atm/make/atm_t_tau_varying.o` `eval_fcn.4+0x32b..+0x353`:
        // `exp(lnP)` is the destination of the `kap` product (#1606).
        Ok([f_div_mesa(
            f_mul_mesa(tau, self.g),
            f_mul_mesa(spyres_math::exp(ln_p), kap_res.kap),
        )])
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_varying_data_try<E, K>(
    tau_surf: f64,
    teff: f64,
    g: f64,
    tau_outer: f64,
    t_tau_id: i32,
    eos_proc: &mut E,
    kap_proc: &mut K,
    errtol: f64,
    max_steps: usize,
) -> Result<(f64, f64), AtmError>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
    K: FnMut(
        f64,
        f64,
        &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError>,
{
    const RHO_OUTER: f64 = 1.0e-10;
    const DLNTAU_SURF: f64 = 1.0e-3;
    const DLNTAU_MAX: f64 = 0.0;

    let ln_t_outer = eval_t_tau(t_tau_id, tau_outer, teff)?;
    let t_outer = spyres_math::exp(ln_t_outer);
    let pgas_outer = CGAS * RHO_OUTER * t_outer;
    let p_outer = pgas_outer + radiation_pressure(t_outer);
    let ln_p_outer = spyres_math::log(p_outer);

    let lntau_outer = spyres_math::log(tau_outer);
    let lntau_surf = spyres_math::log(tau_surf);

    let mut ctx = VaryingEvalCtx {
        teff,
        g,
        t_tau_id,
        eos_proc,
        kap_proc,
    };

    let res = dopri5_atm(
        &mut ctx,
        lntau_outer,
        lntau_surf,
        [ln_p_outer],
        DLNTAU_SURF,
        DLNTAU_MAX,
        errtol,
        errtol,
        max_steps,
        VaryingEvalCtx::eval_fcn,
        None::<
            fn(
                &mut VaryingEvalCtx<'_, E, K>,
                usize,
                f64,
                f64,
                [f64; 1],
            ) -> SoloutAction,
        >,
    )
    .map_err(|e| map_dopri5_atm_error(e, "eval_varying_data_try"))?;

    let ln_p = res.y[0];
    let ln_t = eval_t_tau(t_tau_id, tau_surf, teff)?;
    Ok((ln_t, ln_p))
}

#[allow(clippy::too_many_arguments)]
fn eval_varying_data<E, K>(
    tau_surf: f64,
    teff: f64,
    g: f64,
    t_tau_id: i32,
    eos_proc: &mut E,
    kap_proc: &mut K,
    errtol: f64,
    max_steps: usize,
) -> Result<(f64, f64), AtmError>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
    K: FnMut(
        f64,
        f64,
        &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError>,
{
    const TAU_OUTER_FACTOR: f64 = 1.0e-5;
    const MAX_TRIES: usize = 3;
    const TRY_SCALE: f64 = 10.0;

    let mut tau_outer_curr = tau_surf * TAU_OUTER_FACTOR;
    let mut errtol_curr = errtol;
    let mut last_err = None;

    for _ in 0..MAX_TRIES {
        match eval_varying_data_try(
            tau_surf,
            teff,
            g,
            tau_outer_curr,
            t_tau_id,
            eos_proc,
            kap_proc,
            errtol_curr,
            max_steps,
        ) {
            Ok(pair) => return Ok(pair),
            Err(e) => {
                last_err = Some(e);
                tau_outer_curr *= TRY_SCALE;
                errtol_curr = errtol * TRY_SCALE;
            }
        }
    }

    Err(last_err.unwrap())
}

/// Evaluates surface $(\ln T, \ln P)$ by integrating hydrostatic equilibrium
/// $d\ln P / d\ln\tau = \tau g / (\kappa P)$ with depth-varying opacity (`eval_T_tau_varying` in `atm_t_tau_varying.f90`).
///
/// # Errors
/// Returns [`AtmError`] if $L, R, M \le 0$ or the 3-attempt `dopri5` integration fails.
#[allow(clippy::too_many_arguments)]
pub fn eval_t_tau_varying<E, K>(
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    t_tau_id: i32,
    mut eos_proc: E,
    mut kap_proc: K,
    errtol: f64,
    max_steps: usize,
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
            context: "eval_t_tau_varying",
            detail: format!("require L, R, M > 0, got L={l}, R={r}, M={m}"),
        });
    }
    // `atm/make/atm_t_tau_varying.o`
    // `__atm_t_tau_varying_MOD_eval_t_tau_varying+0x6e..+0x8a`: `M` is the
    // destination of the product (#1606).
    let g = f_div_mesa(f_mul_mesa(m, cgrav), f_mul_mesa(r, r));

    if skip_partials {
        let (ln_t, ln_p) = eval_varying_data(
            tau_surf,
            teff,
            g,
            t_tau_id,
            &mut eos_proc,
            &mut kap_proc,
            errtol,
            max_steps,
        )?;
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
            kap: 0.0,
        });
    }

    const DLNTEFF: f64 = 1.0e-4;
    let ln_teff = spyres_math::log(teff);
    let ln_teff_p = ln_teff + DLNTEFF;
    let ln_teff_m = ln_teff - DLNTEFF;

    let r_c = eval_varying_data(
        tau_surf,
        spyres_math::exp(ln_teff),
        g,
        t_tau_id,
        &mut eos_proc,
        &mut kap_proc,
        errtol,
        max_steps,
    );
    let r_p = eval_varying_data(
        tau_surf,
        spyres_math::exp(ln_teff_p),
        g,
        t_tau_id,
        &mut eos_proc,
        &mut kap_proc,
        errtol,
        max_steps,
    );
    let r_m = eval_varying_data(
        tau_surf,
        spyres_math::exp(ln_teff_m),
        g,
        t_tau_id,
        &mut eos_proc,
        &mut kap_proc,
        errtol,
        max_steps,
    );
    if let Err(err) = r_m {
        return Err(err);
    }
    if let Err(err) = r_p {
        return Err(err);
    }
    let (ln_t, ln_p) = r_c?;
    let (ln_t_p, ln_p_p) = r_p.unwrap();
    let (ln_t_m, ln_p_m) = r_m.unwrap();

    // Operand order from `atm/make/atm_t_tau_varying.o`
    // `__atm_t_tau_varying_MOD_eval_t_tau_varying+0x342..+0x3d2` (#1606):
    // `dlnTeff_dL` is the destination of the `dL` products.
    let dln_teff_dln_r = -0.5;
    let dln_teff_dl = 0.25 / l;
    let dln_teff = f_sub_mesa(ln_teff_p, ln_teff_m);

    let dln_t_dln_teff = f_div_mesa(f_sub_mesa(ln_t_p, ln_t_m), dln_teff);
    let dln_t_dl = f_mul_mesa(dln_teff_dl, dln_t_dln_teff);
    let dln_t_dln_r = f_mul_mesa(dln_t_dln_teff, dln_teff_dln_r);

    let dln_p_dln_teff = f_div_mesa(f_sub_mesa(ln_p_p, ln_p_m), dln_teff);
    let dln_p_dl = f_mul_mesa(dln_teff_dl, dln_p_dln_teff);
    let dln_p_dln_r = f_mul_mesa(dln_p_dln_teff, dln_teff_dln_r);

    Ok(AtmEvalOutput {
        ln_t,
        dln_t_dl,
        dln_t_dln_r,
        dln_t_dln_m: 0.0,
        dln_t_dln_kap: 0.0,
        ln_p,
        dln_p_dl,
        dln_p_dln_r,
        dln_p_dln_m: 0.0,
        dln_p_dln_kap: 0.0,
        kap: 0.0,
    })
}

/// Builds the outward-to-inward 19-column atmosphere structure profile under
/// depth-varying opacity (`build_T_tau_varying` in `atm_t_tau_varying.f90`).
struct VaryingBuildCtx<'a, E, K> {
    l: f64,
    r: f64,
    teff: f64,
    m: f64,
    cgrav: f64,
    t_tau_id: i32,
    g: f64,
    eos_proc: &'a mut E,
    kap_proc: &'a mut K,
    points: Vec<[f64; NUM_RESULTS_FOR_BUILD_ATM]>,
}

impl<E, K> VaryingBuildCtx<'_, E, K>
where
    E: FnMut(f64, f64) -> Result<AtmEosCallbackResult, AtmError>,
    K: FnMut(
        f64,
        f64,
        &AtmEosCallbackResult,
    ) -> Result<AtmKapCallbackResult, AtmError>,
{
    /// Evaluates one varying-opacity structure zone (`build_data`,
    /// `atm/private/atm_t_tau_varying.f90:736-820`).
    fn build_data(
        &mut self,
        lntau: f64,
        delta_r: f64,
        ln_p: f64,
    ) -> Result<[f64; NUM_RESULTS_FOR_BUILD_ATM], AtmError> {
        let tau = spyres_math::exp(lntau);
        let ln_t = eval_t_tau(self.t_tau_id, tau, self.teff)?;
        let eos_res = (self.eos_proc)(ln_p, ln_t)?;
        let kap_res = (self.kap_proc)(eos_res.ln_rho, ln_t, &eos_res)?;
        let gradr = eval_paczynski_gradr(
            spyres_math::exp(ln_t),
            spyres_math::exp(ln_p),
            spyres_math::exp(eos_res.ln_rho),
            tau,
            kap_res.kap,
            self.l,
            self.m,
            self.r,
            self.cgrav,
        );
        Ok(pack_atm_structure_sgl(
            delta_r,
            ln_p,
            ln_t,
            kap_res.kap,
            kap_res.dlnkap_dln_t,
            kap_res.dlnkap_dln_rho,
            tau,
            gradr,
            &eos_res,
        ))
    }

    /// Coupled depth/pressure ODE RHS (`build_fcn`,
    /// `atm/private/atm_t_tau_varying.f90:632-674`).
    fn build_fcn(
        &mut self,
        x: f64,
        _h: f64,
        y: [f64; 2],
    ) -> Result<[f64; 2], AtmError> {
        let sgl = self.build_data(x, y[0], y[1])?;
        let tau = spyres_math::exp(x);
        let p = spyres_math::exp(y[1]);
        let rho = spyres_math::exp(sgl[ATM_LND]);
        let kap = sgl[ATM_KAP];
        // `atm/make/atm_t_tau_varying.o` `build_fcn.2+0x126..+0x153`: `rho`
        // and `P` are the destinations of the `kap` products, and the first
        // quotient is negated after the division (#1606).
        Ok([
            -f_div_mesa(tau, f_mul_mesa(rho, kap)),
            f_div_mesa(f_mul_mesa(tau, self.g), f_mul_mesa(p, kap)),
        ])
    }

    /// Online step observer collecting outward structure points (`build_solout`,
    /// `atm/private/atm_t_tau_varying.f90:677-733`).
    fn build_solout(
        &mut self,
        _nr: usize,
        _xold: f64,
        x: f64,
        y: [f64; 2],
    ) -> SoloutAction {
        match self.build_data(x, y[0], y[1]) {
            Ok(sgl) => {
                self.points.push(sgl);
                SoloutAction::Continue
            }
            Err(_) => SoloutAction::Stop,
        }
    }
}

/// Builds an outward-in varying-opacity atmosphere structure (`build_T_tau_varying`
/// in `atm/private/atm_t_tau_varying.f90:496-822`).
///
/// # Errors
/// Returns [`AtmError`] if $L, R, M \le 0$, `dlogtau <= 0`, or `dopri5` fails.
#[allow(clippy::too_many_arguments)]
pub fn build_t_tau_varying<E, K>(
    tau_surf: f64,
    l: f64,
    r: f64,
    teff: f64,
    m: f64,
    cgrav: f64,
    ln_p_surf: f64,
    tau_outer: f64,
    t_tau_id: i32,
    mut eos_proc: E,
    mut kap_proc: K,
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
    if l <= 0.0 || r <= 0.0 || m <= 0.0 {
        return Err(AtmError::InvalidArgument {
            context: "build_t_tau_varying",
            detail: format!("require L, R, M > 0, got L={l}, R={r}, M={m}"),
        });
    }
    if dlogtau <= 0.0 {
        return Err(AtmError::InvalidArgument {
            context: "build_t_tau_varying",
            detail: format!("require dlogtau > 0, got {dlogtau}"),
        });
    }
    // `atm/make/atm_t_tau_varying.o`
    // `__atm_t_tau_varying_MOD_build_t_tau_varying+0x26a..+0x297` (#1606).
    let g = f_div_mesa(f_mul_mesa(m, cgrav), f_mul_mesa(r, r));
    if tau_outer > tau_surf {
        return Ok(AtmStructure { points: Vec::new() });
    }
    let lntau_outer = spyres_math::log(tau_outer);
    let lntau_surf = spyres_math::log(tau_surf);
    let dlntau_max = -dlogtau * LN10;
    let dlntau = 0.5 * dlntau_max;

    let mut ctx = VaryingBuildCtx {
        l,
        r,
        teff,
        m,
        cgrav,
        t_tau_id,
        g,
        eos_proc: &mut eos_proc,
        kap_proc: &mut kap_proc,
        points: Vec::with_capacity(100),
    };

    dopri5_atm(
        &mut ctx,
        lntau_surf,
        lntau_outer,
        [0.0, ln_p_surf],
        dlntau,
        dlntau_max,
        errtol,
        errtol,
        0,
        VaryingBuildCtx::build_fcn,
        Some(VaryingBuildCtx::build_solout),
    )
    .map_err(|e| map_dopri5_atm_error(e, "build_t_tau_varying"))?;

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

    fn eos_result() -> AtmEosCallbackResult {
        AtmEosCallbackResult {
            ln_rho: -10.0,
            res: [0.5; NUM_EOS_BASIC_RESULTS],
            dres_dln_rho: [0.0; NUM_EOS_BASIC_RESULTS],
            dres_dln_t: [0.0; NUM_EOS_BASIC_RESULTS],
        }
    }

    fn infinite_kap() -> AtmKapCallbackResult {
        AtmKapCallbackResult {
            kap: f64::INFINITY,
            dlnkap_dln_rho: 0.0,
            dlnkap_dln_t: 0.0,
        }
    }

    #[test]
    fn eval_fcn_infinite_kap_zero_p_creates_x86_default_nan() {
        // exp(lnP)*kap = 0*Inf creates the NaN (#1606); the strict `exp`
        // rounds down, so `lnP = -1000` gives `P = 0` exactly.
        let mut e = |_: f64, _: f64| Ok::<_, AtmError>(eos_result());
        let mut k = |_: f64, _: f64, _: &AtmEosCallbackResult| {
            Ok::<_, AtmError>(infinite_kap())
        };
        let mut ctx = VaryingEvalCtx {
            teff: 5800.0,
            g: 2.7e4,
            t_tau_id: ATM_T_TAU_EDDINGTON,
            eos_proc: &mut e,
            kap_proc: &mut k,
        };
        let f = ctx.eval_fcn(0.0, 0.0, [-1000.0]).expect("eval_fcn");
        assert_eq!(f[0].to_bits(), X86_DEFAULT_NAN);
    }

    #[test]
    fn build_fcn_infinite_kap_zero_p_creates_x86_default_nan() {
        // P*kap = 0*Inf creates the NaN in dlnP/dlntau (#1606).
        let mut e = |_: f64, _: f64| Ok::<_, AtmError>(eos_result());
        let mut k = |_: f64, _: f64, _: &AtmEosCallbackResult| {
            Ok::<_, AtmError>(infinite_kap())
        };
        let mut ctx = VaryingBuildCtx {
            l: 3.8e33,
            r: 7.0e10,
            teff: 5800.0,
            m: 2.0e33,
            cgrav: 6.67e-8,
            t_tau_id: ATM_T_TAU_EDDINGTON,
            g: 2.7e4,
            eos_proc: &mut e,
            kap_proc: &mut k,
            points: Vec::new(),
        };
        let f = ctx.build_fcn(0.0, 0.0, [0.0, -1000.0]).expect("build_fcn");
        assert_eq!(f[1].to_bits(), X86_DEFAULT_NAN);
    }
}
