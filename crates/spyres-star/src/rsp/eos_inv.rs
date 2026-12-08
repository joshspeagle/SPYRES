// SPDX-License-Identifier: GPL-3.0-or-later
//! Inverse `eosDT` root-finders, thermodynamic cell updaters, and Eddington
//! grey $T(\tau)$ surface boundary solver for `RSP`
//! (`star/private/rsp_eval_eos_and_kap.f90:409-1047` and
//! `star/private/atm_support.f90:1149-1220`).

use spyres_atm::{
    atm_teff, eval_t_tau_uniform, AtmEosCallbackResult, AtmError,
    AtmKapCallbackResult, ATM_T_TAU_EDDINGTON,
};
use spyres_autodiff::f_max_mesa;
use spyres_const::{AVO, CRAD, KERG, LN10, STANDARD_CGRAV};
use spyres_eos::{
    eos_dt_get_rho, eos_dt_get_t, EosInverseOutput, I_ETA, I_LN_E, I_LN_FREE_E,
    I_LN_PGAS, WHICH_OTHER_EGAS, WHICH_OTHER_LOG_PTOT,
};
use spyres_kap::get_kap_results;

use crate::controls::StarError;
use crate::rsp::eos_kap::{
    assemble_rsp_eos_kap_out, effective_opacity_factor, RspChemCache,
    RspEosKapOut,
};
use crate::state::model::StarModel;

/// Ideal $\gamma$-law initial density estimate
/// $\rho = (P / T)\bar{A} / (N_{\mathrm{A}} k_{\mathrm{B}})$
/// (`eval1_gamma_PT_getRho` in `star/private/rsp_eval_eos_and_kap.f90:780-798`).
#[must_use]
pub fn eval1_gamma_pt_get_rho(chem: &RspChemCache, p: f64, t: f64) -> f64 {
    (p / t) * chem.abar / (AVO * KERG)
}

/// Solves $P_{\mathrm{tot}}(\rho, T) = P$ for $\rho$ with up to 9 tolerance
/// relaxations (`eval1_mesa_Rho_given_PT` in `star/private/rsp_eval_eos_and_kap.f90:725-777`).
pub fn eval1_mesa_rho_given_pt(
    model: &StarModel,
    chem: &RspChemCache,
    p: f64,
    t: f64,
    rho_guess: f64,
) -> Result<f64, StarError> {
    let (log_t, log_p, log_rho_guess) = (
        spyres_math::log10(t),
        spyres_math::log10(p),
        spyres_math::log10(rho_guess),
    );
    let ht = crate::micro::micro::builtin_helm_table()?;
    let (mut rho_tol, mut p_tol) = (5.0e-10, 5.0e-13);
    // A failed solve is retried with tolerances relaxed by 3, up to 9 times,
    // as upstream does (`star/private/rsp_eval_eos_and_kap.f90:753-762`).
    for _ in 0..9 {
        if let Ok(inv) = eos_dt_get_rho(
            ht,
            &chem.chem_id,
            &chem.xa,
            log_t,
            WHICH_OTHER_LOG_PTOT,
            log_p,
            log_rho_guess,
            rho_tol,
            p_tol,
            100,
            &model.eos_config,
        ) {
            return Ok(inv.linear_result);
        }
        rho_tol *= 3.0;
        p_tol *= 3.0;
    }
    Err(StarError::MicrophysicsError(format!(
        "eval1_mesa_rho_given_pt failed at P={p}, T={t}"
    )))
}

/// Solves $P_{\mathrm{tot}}(1/V, T) = P$ for $T$ (`eval1_mesa_T_given_DP`,
/// `star/private/rsp_eval_eos_and_kap.f90:696-722`).
pub fn eval1_mesa_t_given_dp(
    model: &StarModel,
    chem: &RspChemCache,
    vol: f64,
    p: f64,
    t_guess: f64,
) -> Result<f64, StarError> {
    eos_dt_get_t(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        spyres_math::log10(1.0 / vol),
        WHICH_OTHER_LOG_PTOT,
        spyres_math::log10(p),
        spyres_math::log10(t_guess),
        1.0e-11,
        1.0e-11,
        100,
        &model.eos_config,
    )
    .map(|inv| inv.linear_result)
    .map_err(|e| {
        StarError::MicrophysicsError(format!("eval1_mesa_t_given_dp: {e}"))
    })
}

/// Derives the initial $\log_{10} T$ guess from `model.ln_t[cell_k] / LN10`
/// (`star/private/rsp_eval_eos_and_kap.f90:368, 506`), falling back to
/// `log10(t_guess)` when `ln_t` is unavailable or unset.
fn log_t_guess_from_cell(model: &StarModel, cell_k: usize) -> f64 {
    if let Some(&ln_t) = model.ln_t.get(cell_k) {
        if ln_t.is_finite()
            && (ln_t != 0.0 || model.t.get(cell_k).copied() == Some(1.0))
        {
            return ln_t / LN10;
        }
    }
    let t_guess =
        f_max_mesa(model.t.get(cell_k).copied().unwrap_or(1.0e4), 100.0);
    spyres_math::log10(t_guess)
}

/// Stores `logT` into `ln_t`/`t`/`xh` and evaluates opacity + `RspEosKapOut`
/// directly from `inv.eos` (`star/private/rsp_eval_eos_and_kap.f90:376-459, 516-590`).
fn finish_de_cell_eos_and_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: usize,
    skip_kap: bool,
    rho: f64,
    log_rho: f64,
    vol: f64,
    inv: &EosInverseOutput,
) -> Result<(f64, RspEosKapOut), StarError> {
    let log_t = inv.log10_result;
    model.ln_t[cell_k] = log_t * LN10;
    let t = spyres_math::exp(model.ln_t[cell_k]);
    model.t[cell_k] = t;
    model.store_cell_lnt_in_xh(cell_k)?;
    model.abar[cell_k] = chem.abar;
    model.zbar[cell_k] = chem.zbar;
    model.z53bar[cell_k] = chem.z53bar;
    crate::micro::micro::store_eos_for_cell(model, cell_k, &inv.eos)?;
    let csnd = model.csound[cell_k];
    let out = assemble_rsp_eos_kap_out(
        model,
        chem,
        Some(cell_k),
        skip_kap,
        rho,
        log_rho,
        t,
        log_t,
        vol,
        &inv.eos,
        Some(csnd),
    )?;
    Ok((t, out))
}

/// Solves $e_{\mathrm{gas}}(1/V, T) = e_{\mathrm{gas}}$ for $T$ and evaluates
/// `RSP` EOS + opacity (`eval1_mesa_eosDEgas_and_kap`,
/// `star/private/rsp_eval_eos_and_kap.f90:325-460`).
pub fn eval1_mesa_eos_degas_and_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: usize,
    skip_kap: bool,
    egas: f64,
    vol: f64,
) -> Result<(f64, RspEosKapOut), StarError> {
    let rho = 1.0 / vol;
    let log_rho = spyres_math::log10(rho);
    model.rho[cell_k] = rho;
    model.lnd[cell_k] = log_rho * LN10;
    model.store_cell_lnd_in_xh(cell_k)?;
    let inv = eos_dt_get_t(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        log_rho,
        WHICH_OTHER_EGAS,
        egas,
        log_t_guess_from_cell(model, cell_k),
        1.0e-11,
        egas * 1.0e-11,
        100,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("eval1_mesa_eos_degas: {e}"))
    })?;
    finish_de_cell_eos_and_kap(
        model, chem, cell_k, skip_kap, rho, log_rho, vol, &inv,
    )
}

/// Solves $e(1/V, T) = e$ for $T$ and evaluates `RSP` EOS + opacity
/// (`eval1_mesa_eosDE_and_kap`, `star/private/rsp_eval_eos_and_kap.f90:463-591`).
pub fn eval1_mesa_eos_de_and_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: usize,
    skip_kap: bool,
    energy: f64,
    vol: f64,
) -> Result<(f64, RspEosKapOut), StarError> {
    let rho = 1.0 / vol;
    let log_rho = spyres_math::log10(rho);
    model.rho[cell_k] = rho;
    model.lnd[cell_k] = log_rho * LN10;
    model.store_cell_lnd_in_xh(cell_k)?;
    let inv = eos_dt_get_t(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        log_rho,
        I_LN_E as isize,
        spyres_math::log10(energy) * LN10,
        log_t_guess_from_cell(model, cell_k),
        1.0e-11,
        1.0e-11 * LN10,
        100,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("eval1_mesa_eos_de: {e}"))
    })?;
    finish_de_cell_eos_and_kap(
        model, chem, cell_k, skip_kap, rho, log_rho, vol, &inv,
    )
}

/// Updates cell `k`'s `rho`, `lnd`, and `vol_rsp` to match `model.pgas[k]` at fixed `T`
/// (`set_Rho_for_new_Pgas` in `star/private/rsp_eval_eos_and_kap.f90:849-891`).
pub fn set_rho_for_new_pgas(
    model: &mut StarModel,
    chem: &RspChemCache,
    k: usize,
) -> Result<(), StarError> {
    model.ln_t[k] = spyres_math::log(model.t[k]);
    model.t[k] = spyres_math::exp(model.ln_t[k]);
    model.store_cell_lnt_in_xh(k)?;
    let inv = eos_dt_get_rho(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        model.ln_t[k] / LN10,
        I_LN_PGAS as isize,
        spyres_math::log(model.pgas[k]),
        spyres_math::log10(model.rho[k]),
        1.0e-11,
        1.0e-11,
        100,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("set_rho_for_new_pgas({k}): {e}"))
    })?;
    model.lnd[k] = inv.log10_result * LN10;
    model.store_cell_lnd_in_xh(k)?;
    model.rho[k] = spyres_math::exp(model.lnd[k]);
    model.aux.rsp.vol_rsp[k] = 1.0 / model.rho[k];
    Ok(())
}

/// Updates cell `k`'s `t` and `ln_t` to match `model.aux.rsp.egas_rsp[k]` at
/// fixed `lnd` (`set_T_for_new_egas` in `star/private/rsp_eval_eos_and_kap.f90:894-964`).
pub fn set_t_for_new_egas(
    model: &mut StarModel,
    chem: &RspChemCache,
    k: usize,
) -> Result<(), StarError> {
    let egas_want = model.aux.rsp.egas_rsp[k];
    let inv = eos_dt_get_t(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        model.lnd[k] / LN10,
        WHICH_OTHER_EGAS,
        egas_want,
        spyres_math::log10(model.t[k]),
        1.0e-11,
        egas_want.abs() * 1.0e-12,
        100,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("set_t_for_new_egas({k}): {e}"))
    })?;
    model.ln_t[k] = inv.log10_result * LN10;
    model.t[k] = spyres_math::exp(model.ln_t[k]);
    model.store_cell_lnt_in_xh(k)?;
    Ok(())
}

/// Updates cell `k`'s `t` and `ln_t` to match `model.pgas[k]` at fixed `lnd`
/// (`set_T_for_new_Pgas` in `star/private/rsp_eval_eos_and_kap.f90:967-1006`).
pub fn set_t_for_new_pgas(
    model: &mut StarModel,
    chem: &RspChemCache,
    k: usize,
) -> Result<(), StarError> {
    let inv = eos_dt_get_t(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        model.lnd[k] / LN10,
        I_LN_PGAS as isize,
        spyres_math::log(model.pgas[k]),
        spyres_math::log10(model.t[k]),
        1.0e-11,
        1.0e-11,
        100,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("set_t_for_new_pgas({k}): {e}"))
    })?;
    model.ln_t[k] = inv.log10_result * LN10;
    model.t[k] = spyres_math::exp(model.ln_t[k]);
    model.store_cell_lnt_in_xh(k)?;
    Ok(())
}

/// Updates cell `k`'s `t` and `ln_t` to match `model.energy[k]` at fixed `lnd`
/// (`set_T_for_new_energy` in `star/private/rsp_eval_eos_and_kap.f90:1009-1045`).
pub fn set_t_for_new_energy(
    model: &mut StarModel,
    chem: &RspChemCache,
    k: usize,
    log_t_tol: f64,
    other_tol: f64,
) -> Result<(), StarError> {
    let inv = eos_dt_get_t(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        model.lnd[k] / LN10,
        I_LN_E as isize,
        spyres_math::log(model.energy[k]),
        spyres_math::log10(model.t[k]),
        log_t_tol,
        other_tol,
        100,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("set_t_for_new_energy({k}): {e}"))
    })?;
    model.ln_t[k] = inv.log10_result * LN10;
    model.t[k] = spyres_math::exp(model.ln_t[k]);
    model.store_cell_lnt_in_xh(k)?;
    Ok(())
}

/// Solves Eddington grey $T(\tau)$ with iterated uniform opacity for surface
/// $(T, P, \kappa, T_{\mathrm{eff}})$ (`get_surf_P_T_kap` in
/// `star/private/rsp_eval_eos_and_kap.f90:801-828` and `star/private/atm_support.f90:111-147,1239-1287`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `use_other_kap` is set, since
/// `other_kap_get` is not ported on this path (`star/private/rsp_eval_eos_and_kap.f90:818`,
/// `star/private/atm_support.f90:138,1263`, `star/private/kap_support.f90:481-487`), or
/// [`StarError::MicrophysicsError`] if the boundary atmosphere solver fails.
pub fn get_surf_p_t_kap(
    model: &StarModel,
    chem: &RspChemCache,
    m: f64,
    r: f64,
    lum: f64,
    tau: f64,
    kap_guess: f64,
) -> Result<(f64, f64, f64, f64), StarError> {
    let teff = atm_teff(lum, r);
    let cgrav = model.cgrav.first().copied().unwrap_or(STANDARD_CGRAV);
    let kap_init = model
        .opacity
        .first()
        .copied()
        .filter(|&k| k > 0.0)
        .unwrap_or(if kap_guess > 0.0 { kap_guess } else { 1.0e-2 });
    let ht = crate::micro::micro::builtin_helm_table()?;
    let eos_cb = |ln_p: f64,
                  ln_t: f64|
     -> Result<AtmEosCallbackResult, AtmError> {
        let t = spyres_math::exp(ln_t);
        let p = spyres_math::exp(ln_p);
        let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
        let pgas = f_max_mesa(p - prad, 1.0e-99);
        let rho_guess = f_max_mesa(eval1_gamma_pt_get_rho(chem, p, t), 1.0e-40);
        let inv = eos_dt_get_rho(
            ht,
            &chem.chem_id,
            &chem.xa,
            spyres_math::log10(t),
            I_LN_PGAS as isize,
            spyres_math::log(pgas),
            spyres_math::log10(rho_guess),
            1.0e-11,
            1.0e-11 * LN10,
            100,
            &model.eos_config,
        )
        .map_err(|e| AtmError::CallbackError {
            context: "get_surf_p_t_kap::eos",
            detail: e.to_string(),
        })?;
        Ok(AtmEosCallbackResult {
            ln_rho: spyres_math::log(inv.linear_result),
            res: inv.eos.res,
            dres_dln_rho: inv.eos.d_dlnd,
            dres_dln_t: inv.eos.d_dln_t,
        })
    };
    let other_kap_rejected = std::cell::Cell::new(false);
    let kap_cb = |ln_rho: f64,
                  ln_t: f64,
                  eos_res: &AtmEosCallbackResult|
     -> Result<AtmKapCallbackResult, AtmError> {
        if model.controls.use_other_kap {
            other_kap_rejected.set(true);
            return Err(AtmError::CallbackError {
                context: "get_surf_p_t_kap::kap",
                detail: String::from(concat!(
                    "use_other_kap = .true.: other_kap_get is not ported ",
                    "for this opacity call ",
                    "(star/private/rsp_eval_eos_and_kap.f90:818, ",
                    "star/private/atm_support.f90:138,1263, ",
                    "star/private/kap_support.f90:481-487)",
                )),
            });
        }
        let log_rho = ln_rho / LN10;
        let log_t = ln_t / LN10;
        let ko = get_kap_results(
            &model.kap_config,
            chem.zbar,
            chem.x,
            chem.z,
            chem.xc,
            chem.xn,
            chem.xo,
            chem.xne,
            log_rho,
            log_t,
            eos_res.res[I_LN_FREE_E],
            eos_res.dres_dln_rho[I_LN_FREE_E],
            eos_res.dres_dln_t[I_LN_FREE_E],
            eos_res.res[I_ETA],
            eos_res.dres_dln_rho[I_ETA],
            eos_res.dres_dln_t[I_ETA],
        )
        .map_err(|e| AtmError::CallbackError {
            context: "get_surf_p_t_kap::kap",
            detail: e.to_string(),
        })?;
        let f = effective_opacity_factor(&model.controls, log_t);
        Ok(AtmKapCallbackResult {
            kap: ko.kap * f,
            dlnkap_dln_rho: ko.dlnkap_dln_rho,
            dlnkap_dln_t: ko.dlnkap_dln_t,
        })
    };
    let atm = eval_t_tau_uniform(
        tau,
        lum,
        r,
        m,
        cgrav,
        kap_init,
        model.controls.pextra_factor,
        ATM_T_TAU_EDDINGTON,
        eos_cb,
        kap_cb,
        model.controls.atm_t_tau_errtol,
        model.controls.atm_t_tau_max_iters,
        true,
        teff,
    )
    .map_err(|e| {
        if other_kap_rejected.get() {
            StarError::InvalidInput(String::from(concat!(
                "use_other_kap = .true.: other_kap_get is not ported ",
                "for this opacity call ",
                "(star/private/rsp_eval_eos_and_kap.f90:818, ",
                "star/private/atm_support.f90:138,1263, ",
                "star/private/kap_support.f90:481-487)",
            )))
        } else {
            StarError::MicrophysicsError(format!("get_surf_p_t_kap: {e}"))
        }
    })?;
    Ok((
        spyres_math::exp(atm.ln_t),
        spyres_math::exp(atm.ln_p),
        atm.kap,
        teff,
    ))
}
