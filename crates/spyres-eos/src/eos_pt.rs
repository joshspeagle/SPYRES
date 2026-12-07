// SPDX-License-Identifier: GPL-3.0-or-later
//! `(P_gas, T)` equation of state evaluation (`eos_pt_get`) and inverse solvers
//! (`eos_pt_get_t`, `eos_pt_get_pgas`).
//!
//! Ports `Get_eosPT_Results`, `Get_PT_Results_using_DT`, `get_T`, `get_Pgas`,
//! and `do_safe_get_Pgas_T` from upstream MESA `eos/private/eospt_eval.f90`.

use crate::blend_dt::EosConfig;
use crate::helm::HelmTable;
use crate::inverse::{
    brent_safe_zero, eos_dt_get_rho_with_xz_and_hooks, look_for_brackets,
};
use crate::other::OtherEosHooks;
use crate::types::{
    EosError, EosEvalOutput, I_CHI_RHO, I_CHI_T, I_LN_PGAS,
    NUM_EOS_BASIC_RESULTS,
};
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{CRAD, KERG, LN10, MP};
use spyres_math::exp10;
use spyres_utils::is_bad;

/// Result of a `(P_gas, T)` equation of state evaluation (`eos_pt_get`).
#[derive(Debug, Clone, PartialEq)]
pub struct EosPtOutput {
    /// Converged mass density $\rho$ ($\mathrm{g\,cm^{-3}}$).
    pub rho: f64,
    /// Converged $\log_{10}(\rho / \mathrm{g\,cm^{-3}})$.
    pub log10_rho: f64,
    /// $(\partial \ln \rho / \partial \ln P_{\mathrm{gas}})_T$ via the Implicit Function Theorem.
    pub dln_rho_dln_pgas_const_t: f64,
    /// $(\partial \ln \rho / \partial \ln T)_{P_{\mathrm{gas}}}$ via the Implicit Function Theorem.
    pub dln_rho_dln_t_const_pgas: f64,
    /// Number of `eosDT_get` evaluations used in the root solve.
    pub eos_calls: usize,
    /// Full `EosEvalOutput` at the converged $(\rho, T)$ state.
    pub eos: EosEvalOutput,
}

/// Result of a 1D inverse `eosPT` root search (`eos_pt_get_t` or `eos_pt_get_pgas`).
#[derive(Debug, Clone, PartialEq)]
pub struct EosPtInverseOutput {
    /// Converged root (`log10(T)` for `eos_pt_get_t` or `log10(P_gas)` for `eos_pt_get_pgas`).
    pub log10_result: f64,
    /// Linear value of the converged root (`10^log10_result`).
    pub linear_result: f64,
    /// Number of `eosPT_get` evaluations used in the outer root solve.
    pub eos_calls: usize,
    /// Full `EosPtOutput` at the converged `(P_gas, T)` state.
    pub pt: EosPtOutput,
}

/// Resolves optional `(a_pg, alog_pg, a_temp, alog_temp)` inputs to
/// `(Pgas, log10Pgas, T, log10T)` (`get_PT_args` in
/// `eos/private/eospt_eval.f90:114-142`).
pub fn get_pt_args(
    a_pg: Option<f64>,
    alog_pg: Option<f64>,
    a_temp: Option<f64>,
    alog_temp: Option<f64>,
) -> Result<(f64, f64, f64, f64), EosError> {
    let t = match a_temp {
        Some(v) => v,
        None => match alog_temp {
            Some(lv) => exp10(lv),
            None => {
                return Err(EosError::InvalidState {
                    context: "get_pt_args",
                    detail: "both T and log10(T) omitted (ierr=-2)".to_string(),
                });
            }
        },
    };
    let log_t = alog_temp.unwrap_or_else(|| spyres_math::log10(t));
    if t <= 0.0 {
        return Err(EosError::InvalidState {
            context: "get_pt_args",
            detail: format!("non-positive T={t:e} (ierr=-1)"),
        });
    }

    let pgas = match a_pg {
        Some(v) => v,
        None => match alog_pg {
            Some(lv) => exp10(lv),
            None => {
                return Err(EosError::InvalidState {
                    context: "get_pt_args",
                    detail: "both Pgas and log10(Pgas) omitted (ierr=-3)"
                        .to_string(),
                });
            }
        },
    };
    let log_pgas = alog_pg.unwrap_or_else(|| spyres_math::log10(pgas));
    if pgas <= 0.0 {
        return Err(EosError::InvalidState {
            context: "get_pt_args",
            detail: format!("non-positive Pgas={pgas:e} (ierr=-1)"),
        });
    }
    Ok((pgas, log_pgas, t, log_t))
}

/// Computes the $(P_{\mathrm{gas}}, T)$ thermodynamic partials
/// `(\partial \ln \rho / \partial \ln P_{\mathrm{gas}})_T` and
/// `(\partial \ln \rho / \partial \ln T)_{P_{\mathrm{gas}}}`
/// matching `Get_PT_Results_using_DT::do_partials`
/// (`eos/private/eospt_eval.f90:243-261`).
#[must_use]
pub fn compute_pt_partials(
    pgas: f64,
    rho: f64,
    t: f64,
    chi_rho: f64,
    chi_t: f64,
) -> (f64, f64) {
    let prad = CRAD * t * t * t * t / 3.0;
    let p = pgas + prad;

    let dp_drho = chi_rho * p / rho;
    let dpgas_drho = dp_drho;
    let drho_dpgas = 1.0 / dpgas_drho;
    let dln_rho_dln_pgas_const_t = drho_dpgas * pgas / rho;

    let dprad_dt = 4.0 * CRAD * t * t * t / 3.0;
    let dp_dt = chi_t * p / t;
    let dpgas_dt = dp_dt - dprad_dt;
    let drho_dt = -dpgas_dt / dpgas_drho;
    let dln_rho_dln_t_const_pgas = drho_dt * t / rho;

    (dln_rho_dln_pgas_const_t, dln_rho_dln_t_const_pgas)
}

/// Evaluates `(P_gas, T)` EOS from pre-validated `(Z, X, abar, zbar, Pgas, logPgas, T, logT)`
/// with optional [`OtherEosHooks`], matching `Get_PT_Results_using_DT`
/// (`eos/private/eospt_eval.f90:145-263`).
#[allow(clippy::too_many_arguments)]
pub fn get_pt_results_using_dt_with_hooks<'a, 'b>(
    ht: &HelmTable,
    z: f64,
    x: f64,
    abar: f64,
    zbar: f64,
    chem_id: &[usize],
    xa: &[f64],
    pgas: f64,
    log_pgas: f64,
    t: f64,
    log_t: f64,
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<EosPtOutput, EosError> {
    let rho_guess = pgas * abar * MP / (KERG * t * (1.0 + zbar));
    let log_rho_guess = spyres_math::log10(rho_guess);
    let target_ln_pgas = log_pgas * LN10;

    let inv = eos_dt_get_rho_with_xz_and_hooks(
        ht,
        chem_id,
        xa,
        x,
        z,
        log_t,
        I_LN_PGAS as isize,
        target_ln_pgas,
        log_rho_guess,
        1.0e-8,
        1.0e-8,
        20,
        cfg,
        use_other_eos_component,
        use_other_eos_results,
        other,
    )?;

    let log_rho = inv.log10_result;
    let rho = inv.linear_result;
    let (dln_rho_dln_pgas_const_t, dln_rho_dln_t_const_pgas) =
        compute_pt_partials(
            pgas,
            rho,
            t,
            inv.eos.res[I_CHI_RHO],
            inv.eos.res[I_CHI_T],
        );

    Ok(EosPtOutput {
        rho,
        log10_rho: log_rho,
        dln_rho_dln_pgas_const_t,
        dln_rho_dln_t_const_pgas,
        eos_calls: inv.eos_calls,
        eos: inv.eos,
    })
}

/// Evaluates `(P_gas, T)` EOS from pre-validated `(Z, X, abar, zbar, Pgas, logPgas, T, logT)`
/// (`eos/private/eospt_eval.f90:145-263`).
#[allow(clippy::too_many_arguments)]
pub fn get_pt_results_using_dt(
    ht: &HelmTable,
    z: f64,
    x: f64,
    abar: f64,
    zbar: f64,
    chem_id: &[usize],
    xa: &[f64],
    pgas: f64,
    log_pgas: f64,
    t: f64,
    log_t: f64,
    cfg: &EosConfig,
) -> Result<EosPtOutput, EosError> {
    get_pt_results_using_dt_with_hooks(
        ht, z, x, abar, zbar, chem_id, xa, pgas, log_pgas, t, log_t, cfg,
        false, false, None,
    )
}

/// Evaluates `Get_eosPT_Results` with optional linear/log `(P_gas, T)` arguments
/// and optional [`OtherEosHooks`] (`eos/private/eospt_eval.f90:33-111`).
#[allow(clippy::too_many_arguments)]
pub fn get_eos_pt_results_with_hooks<'a, 'b>(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    a_pgas: Option<f64>,
    alog_pgas: Option<f64>,
    a_temp: Option<f64>,
    alog_temp: Option<f64>,
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<EosPtOutput, EosError> {
    let catalog = NuclideCatalog::builtin_ref();
    let comp =
        get_composition_info(catalog, chem_id, xa, true).map_err(|e| {
            EosError::InvalidState {
                context: "Get_eosPT_Results",
                detail: e.to_string(),
            }
        })?;
    if is_bad(comp.xh) || is_bad(comp.xz) {
        return Err(EosError::InvalidState {
            context: "Get_eosPT_Results",
            detail: format!(
                "non-finite composition (X={}, Z={})",
                comp.xh, comp.xz
            ),
        });
    }
    let tiny = cfg.free_eos.tiny_fuzz;
    let mut x = if comp.xh < tiny { 0.0 } else { comp.xh };
    let z = if comp.xz < tiny { 0.0 } else { comp.xz };
    if x > 1.0 {
        if x > 1.0001 {
            return Err(EosError::InvalidState {
                context: "Get_eosPT_Results",
                detail: format!("X={x} > 1.0001"),
            });
        }
        x = 1.0;
    }

    let (pgas, log_pgas, t, log_t) =
        get_pt_args(a_pgas, alog_pgas, a_temp, alog_temp)?;
    if !(pgas.is_finite() && t.is_finite()) {
        return Err(EosError::InvalidState {
            context: "Get_eosPT_Results",
            detail: format!(
                "non-positive or non-finite state (Pgas={pgas:e}, T={t:e})"
            ),
        });
    }

    get_pt_results_using_dt_with_hooks(
        ht,
        z,
        x,
        comp.abar,
        comp.zbar,
        chem_id,
        xa,
        pgas,
        log_pgas,
        t,
        log_t,
        cfg,
        use_other_eos_component,
        use_other_eos_results,
        other,
    )
}

/// Evaluates `Get_eosPT_Results` with optional linear/log `(P_gas, T)` arguments
/// (`eos/private/eospt_eval.f90:33-111`).
#[allow(clippy::too_many_arguments)]
pub fn get_eos_pt_results(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    a_pgas: Option<f64>,
    alog_pgas: Option<f64>,
    a_temp: Option<f64>,
    alog_temp: Option<f64>,
    cfg: &EosConfig,
) -> Result<EosPtOutput, EosError> {
    get_eos_pt_results_with_hooks(
        ht, chem_id, xa, a_pgas, alog_pgas, a_temp, alog_temp, cfg, false,
        false, None,
    )
}

/// Evaluates the equation of state at given `(log10(P_gas), log10(T))` (`eosPT_get`).
///
/// Mirrors `Get_PT_Results_using_DT` in `eos/private/eospt_eval.f90:145-263`.
pub fn eos_pt_get(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_pgas: f64,
    log_t: f64,
    cfg: &EosConfig,
) -> Result<EosPtOutput, EosError> {
    eos_pt_get_with_linear(ht, chem_id, xa, log_pgas, log_t, None, None, cfg)
}

/// Evaluates the equation of state at `(log10(P_gas), log10(T))` while
/// optionally honoring caller-supplied linear `(P_gas, T)` (`eosPT_get` in
/// `eos/private/eospt_eval.f90:33-263`) without `exp10(log10(...))`
/// round-trip drift in the ideal-gas initial density guess or partials.
#[allow(clippy::too_many_arguments)]
pub fn eos_pt_get_with_linear(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_pgas: f64,
    log_t: f64,
    linear_pgas: Option<f64>,
    linear_t: Option<f64>,
    cfg: &EosConfig,
) -> Result<EosPtOutput, EosError> {
    get_eos_pt_results(
        ht,
        chem_id,
        xa,
        linear_pgas,
        Some(log_pgas),
        linear_t,
        Some(log_t),
        cfg,
    )
}

/// Evaluates residual `f = res[which_other] - other_value` and derivative
/// `df/dx` (`x = log10(T)` when `doing_get_t`, else `x = log10(P_gas)`) matching
/// `do_safe_get_Pgas_T::get_f_df` (`eos/private/eospt_eval.f90:533-602`), with
/// optional [`OtherEosHooks`].
#[allow(clippy::too_many_arguments)]
pub fn pt_get_f_df_with_hooks<'a, 'b>(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    the_other_log: f64,
    which_other: usize,
    other_value: f64,
    doing_get_t: bool,
    x: f64,
    eos_calls: &mut usize,
    last_pt: &mut Option<EosPtOutput>,
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<(f64, f64), EosError> {
    let (a_pgas, log_pgas, a_temp, log_t) = if doing_get_t {
        (None, the_other_log, Some(exp10(x)), x)
    } else {
        (Some(exp10(x)), x, None, the_other_log)
    };
    let pt = get_eos_pt_results_with_hooks(
        ht,
        chem_id,
        xa,
        a_pgas,
        Some(log_pgas),
        a_temp,
        Some(log_t),
        cfg,
        use_other_eos_component,
        use_other_eos_results,
        other,
    )?;
    *eos_calls += 1;
    let f = pt.eos.res[which_other] - other_value;
    let dfdx = if doing_get_t {
        (pt.eos.d_dln_t[which_other]
            + pt.dln_rho_dln_t_const_pgas * pt.eos.d_dlnd[which_other])
            * LN10
    } else {
        pt.dln_rho_dln_pgas_const_t * pt.eos.d_dlnd[which_other] * LN10
    };
    *last_pt = Some(pt);
    Ok((f, dfdx))
}

/// Evaluates `do_safe_get_Pgas_T::get_f_df` (`eos/private/eospt_eval.f90:533-602`).
#[allow(clippy::too_many_arguments)]
pub fn pt_get_f_df(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    the_other_log: f64,
    which_other: usize,
    other_value: f64,
    doing_get_t: bool,
    x: f64,
    eos_calls: &mut usize,
    last_pt: &mut Option<EosPtOutput>,
    cfg: &EosConfig,
) -> Result<(f64, f64), EosError> {
    pt_get_f_df_with_hooks(
        ht,
        chem_id,
        xa,
        the_other_log,
        which_other,
        other_value,
        doing_get_t,
        x,
        eos_calls,
        last_pt,
        cfg,
        false,
        false,
        None,
    )
}

/// Core 1D bracketed Brent solver for `eosPT_get_T` and `eosPT_get_Pgas` with
/// optional [`OtherEosHooks`].
///
/// Mirrors `do_safe_get_Pgas_T` in `eos/private/eospt_eval.f90:392-604`.
#[allow(clippy::too_many_arguments)]
pub fn do_safe_get_pgas_t_with_hooks<'a, 'b>(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    the_other_log: f64,
    which_other: usize,
    other_value: f64,
    doing_get_t: bool,
    initial_guess: f64,
    xbnd1: Option<f64>,
    xbnd2: Option<f64>,
    other_at_bnd1: Option<f64>,
    other_at_bnd2: Option<f64>,
    xacc: f64,
    yacc: f64,
    ntry: usize,
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    mut other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<EosPtInverseOutput, EosError> {
    if which_other >= NUM_EOS_BASIC_RESULTS {
        return Err(EosError::InvalidState {
            context: "do_safe_get_pgas_t",
            detail: format!(
                "which_other={which_other} >= {NUM_EOS_BASIC_RESULTS}"
            ),
        });
    }
    let mut eos_calls = 0usize;
    let mut last_pt: Option<EosPtOutput> = None;

    let mut eval_fn = |x: f64| -> Result<(f64, f64), EosError> {
        pt_get_f_df_with_hooks(
            ht,
            chem_id,
            xa,
            the_other_log,
            which_other,
            other_value,
            doing_get_t,
            x,
            &mut eos_calls,
            &mut last_pt,
            cfg,
            use_other_eos_component,
            use_other_eos_results,
            other.as_deref_mut(),
        )
    };

    let (xb1, xb3, y1, y3) = match (xbnd1, xbnd2) {
        (Some(b1), Some(b3)) if b1 != b3 => {
            let y1 = match other_at_bnd1 {
                Some(v) => v - other_value,
                None => eval_fn(b1)?.0,
            };
            let y3 = match other_at_bnd2 {
                Some(v) => v - other_value,
                None => eval_fn(b3)?.0,
            };
            (b1, b3, y1, y3)
        }
        _ => look_for_brackets(initial_guess, 0.1, ntry, &mut eval_fn)?,
    };
    let root = brent_safe_zero(
        xb1,
        xb3,
        1.0e-14,
        0.5 * xacc,
        0.5 * yacc,
        y1,
        y3,
        &mut eval_fn,
    )?;

    Ok(EosPtInverseOutput {
        log10_result: root,
        linear_result: exp10(root),
        eos_calls,
        pt: last_pt.ok_or_else(|| EosError::ConvergenceFailure {
            context: "do_safe_get_pgas_t",
            detail: String::from("no eosPT evaluation performed"),
        })?,
    })
}

/// Core 1D bracketed Brent solver for `eosPT_get_T` and `eosPT_get_Pgas`.
///
/// Mirrors `do_safe_get_Pgas_T` in `eos/private/eospt_eval.f90:392-604`.
#[allow(clippy::too_many_arguments)]
pub fn do_safe_get_pgas_t(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    the_other_log: f64,
    which_other: usize,
    other_value: f64,
    doing_get_t: bool,
    initial_guess: f64,
    xbnd1: Option<f64>,
    xbnd2: Option<f64>,
    other_at_bnd1: Option<f64>,
    other_at_bnd2: Option<f64>,
    xacc: f64,
    yacc: f64,
    ntry: usize,
    cfg: &EosConfig,
) -> Result<EosPtInverseOutput, EosError> {
    do_safe_get_pgas_t_with_hooks(
        ht,
        chem_id,
        xa,
        the_other_log,
        which_other,
        other_value,
        doing_get_t,
        initial_guess,
        xbnd1,
        xbnd2,
        other_at_bnd1,
        other_at_bnd2,
        xacc,
        yacc,
        ntry,
        cfg,
        false,
        false,
        None,
    )
}

/// Solves for $\log_{10} T$ at fixed $\log_{10} P_{\mathrm{gas}}$ and target
/// `other_value` with explicit bracket bounds and [`OtherEosHooks`]
/// (`eos/private/eospt_eval.f90:266-325`).
#[allow(clippy::too_many_arguments)]
pub fn eos_pt_get_t_with_hooks<'a, 'b>(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_pgas: f64,
    which_other: usize,
    other_value: f64,
    log_t_guess: f64,
    log_t_bnd1: Option<f64>,
    log_t_bnd2: Option<f64>,
    other_at_bnd1: Option<f64>,
    other_at_bnd2: Option<f64>,
    log_t_tol: f64,
    other_tol: f64,
    max_iter: usize,
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<EosPtInverseOutput, EosError> {
    do_safe_get_pgas_t_with_hooks(
        ht,
        chem_id,
        xa,
        log_pgas,
        which_other,
        other_value,
        true,
        log_t_guess,
        log_t_bnd1,
        log_t_bnd2,
        other_at_bnd1,
        other_at_bnd2,
        log_t_tol,
        other_tol,
        max_iter,
        cfg,
        use_other_eos_component,
        use_other_eos_results,
        other,
    )
}

/// Solves for $\log_{10} T$ at fixed $\log_{10} P_{\mathrm{gas}}$ and target
/// `other_value` with explicit bracket bounds and endpoint values
/// (`eosPT_get_T` in `eos/public/eos_lib.f90:783-869`).
#[allow(clippy::too_many_arguments)]
pub fn eos_pt_get_t_with_bounds(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_pgas: f64,
    which_other: usize,
    other_value: f64,
    log_t_guess: f64,
    log_t_bnd1: Option<f64>,
    log_t_bnd2: Option<f64>,
    other_at_bnd1: Option<f64>,
    other_at_bnd2: Option<f64>,
    log_t_tol: f64,
    other_tol: f64,
    max_iter: usize,
    cfg: &EosConfig,
) -> Result<EosPtInverseOutput, EosError> {
    do_safe_get_pgas_t(
        ht,
        chem_id,
        xa,
        log_pgas,
        which_other,
        other_value,
        true,
        log_t_guess,
        log_t_bnd1,
        log_t_bnd2,
        other_at_bnd1,
        other_at_bnd2,
        log_t_tol,
        other_tol,
        max_iter,
        cfg,
    )
}

/// Solves for $\log_{10} T$ at fixed $\log_{10} P_{\mathrm{gas}}$ and target `other_value` (`eosPT_get_T`).
#[allow(clippy::too_many_arguments)]
pub fn eos_pt_get_t(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_pgas: f64,
    which_other: usize,
    other_value: f64,
    log_t_guess: f64,
    log_t_tol: f64,
    other_tol: f64,
    max_iter: usize,
    cfg: &EosConfig,
) -> Result<EosPtInverseOutput, EosError> {
    eos_pt_get_t_with_bounds(
        ht,
        chem_id,
        xa,
        log_pgas,
        which_other,
        other_value,
        log_t_guess,
        None,
        None,
        None,
        None,
        log_t_tol,
        other_tol,
        max_iter,
        cfg,
    )
}

/// Solves for $\log_{10} P_{\mathrm{gas}}$ at fixed $\log_{10} T$ and target
/// `other_value` with explicit bracket bounds and endpoint values
/// (`eosPT_get_Pgas` in `eos/private/eospt_eval.f90:327-390`).
#[allow(clippy::too_many_arguments)]
pub fn eos_pt_get_pgas_with_bounds(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_t: f64,
    which_other: usize,
    other_value: f64,
    log_pgas_guess: f64,
    log_pgas_bnd1: Option<f64>,
    log_pgas_bnd2: Option<f64>,
    other_at_bnd1: Option<f64>,
    other_at_bnd2: Option<f64>,
    log_pgas_tol: f64,
    other_tol: f64,
    max_iter: usize,
    cfg: &EosConfig,
) -> Result<EosPtInverseOutput, EosError> {
    do_safe_get_pgas_t(
        ht,
        chem_id,
        xa,
        log_t,
        which_other,
        other_value,
        false,
        log_pgas_guess,
        log_pgas_bnd1,
        log_pgas_bnd2,
        other_at_bnd1,
        other_at_bnd2,
        log_pgas_tol,
        other_tol,
        max_iter,
        cfg,
    )
}

/// Solves for $\log_{10} P_{\mathrm{gas}}$ at fixed $\log_{10} T$ and target
/// `other_value` with explicit bracket bounds and [`OtherEosHooks`]
/// (`eos/private/eospt_eval.f90:328-389`).
#[allow(clippy::too_many_arguments)]
pub fn eos_pt_get_pgas_with_hooks<'a, 'b>(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_t: f64,
    which_other: usize,
    other_value: f64,
    log_pgas_guess: f64,
    log_pgas_bnd1: Option<f64>,
    log_pgas_bnd2: Option<f64>,
    other_at_bnd1: Option<f64>,
    other_at_bnd2: Option<f64>,
    log_pgas_tol: f64,
    other_tol: f64,
    max_iter: usize,
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<EosPtInverseOutput, EosError> {
    do_safe_get_pgas_t_with_hooks(
        ht,
        chem_id,
        xa,
        log_t,
        which_other,
        other_value,
        false,
        log_pgas_guess,
        log_pgas_bnd1,
        log_pgas_bnd2,
        other_at_bnd1,
        other_at_bnd2,
        log_pgas_tol,
        other_tol,
        max_iter,
        cfg,
        use_other_eos_component,
        use_other_eos_results,
        other,
    )
}

/// Solves for $\log_{10} P_{\mathrm{gas}}$ at fixed $\log_{10} T$ and target `other_value` (`eosPT_get_Pgas`).
#[allow(clippy::too_many_arguments)]
pub fn eos_pt_get_pgas(
    ht: &HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    log_t: f64,
    which_other: usize,
    other_value: f64,
    log_pgas_guess: f64,
    log_pgas_tol: f64,
    other_tol: f64,
    max_iter: usize,
    cfg: &EosConfig,
) -> Result<EosPtInverseOutput, EosError> {
    eos_pt_get_pgas_with_bounds(
        ht,
        chem_id,
        xa,
        log_t,
        which_other,
        other_value,
        log_pgas_guess,
        None,
        None,
        None,
        None,
        log_pgas_tol,
        other_tol,
        max_iter,
        cfg,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_pt_partials_ideal_limit() {
        let rho = 1.0e-6;
        let t = 1.0e4;
        let pgas = 1.0e5;
        let (d_pgas, d_t) = compute_pt_partials(pgas, rho, t, 1.0, 1.0);
        // At negligible radiation pressure and chi_rho=chi_T=1, dln_rho/dln_Pgas = 1 and dln_rho/dln_T ~ -1.
        assert!((d_pgas - 1.0).abs() < 1e-3);
        assert!((d_t + 1.0).abs() < 1e-2);
    }
}
