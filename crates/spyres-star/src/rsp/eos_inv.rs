// SPDX-License-Identifier: GPL-3.0-or-later
//! Inverse `eosDT` root-finders, thermodynamic cell updaters, and the
//! surface boundary entry point for `RSP`
//! (`star/private/rsp_eval_eos_and_kap.f90:325-1047`).

use spyres_const::{CRAD, LN10};
use spyres_eos::{
    eos_dt_get_rho, eos_dt_get_t, I_LN_E, I_LN_PGAS, WHICH_OTHER_EGAS,
    WHICH_OTHER_LOG_PTOT,
};

use crate::controls::StarError;
use crate::rsp::eos_kap::{
    assemble_rsp_eos_kap_out, rsp_mesa_error, RspChemCache, RspEosKapOut,
};
use crate::state::model::StarModel;

/// Ideal $\gamma$-law density $\rho = (P / T)\bar{A} / (N_{\mathrm{A}} k_{\mathrm{B}})$
/// with $\gamma = 5/3$ (`eval1_gamma_PT_getRho` in
/// `star/private/rsp_eval_eos_and_kap.f90:780-798`, which calls
/// `eos_gamma_PT_get`, `eos/public/eos_lib.f90:427-463`).
///
/// # Errors
/// [`StarError::MicrophysicsError`] for upstream's `ierr /= 0`: `P <= 0` or
/// `T <= 0` (`eos/public/eos_lib.f90:449-452`) or a failing
/// `eos_gamma_DE_get`.
pub fn eval1_gamma_pt_get_rho(
    chem: &RspChemCache,
    p: f64,
    t: f64,
) -> Result<f64, StarError> {
    let log_p = spyres_math::log10(p);
    let log_t = spyres_math::log10(t);
    let gamma = 5.0 / 3.0;
    spyres_eos::eos_gamma_pt_get(chem.abar, p, log_p, t, log_t, gamma)
        .map(|out| out.rho)
        .map_err(|e| {
            StarError::MicrophysicsError(format!("eval1_gamma_PT_getRho: {e}"))
        })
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

/// Which `eval1_mesa_eosDE*_and_kap` routine [`eval1_de_cell`] transcribes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DeKind {
    /// `eval1_mesa_eosDEgas_and_kap`: `egas` given.
    Egas,
    /// `eval1_mesa_eosDE_and_kap`: `energy = egas + erad` given.
    Energy,
}

/// Shared body of `eval1_mesa_eosDEgas_and_kap`
/// (`star/private/rsp_eval_eos_and_kap.f90:325-460`) and
/// `eval1_mesa_eosDE_and_kap` (`:463-591`): solve for `T` at
/// `rho = 1/V`, store the cell, then the opacity.
///
/// The returned [`RspEosKapOut`] carries upstream's outputs `Pgas`, `CSND`,
/// `CP`, `Q` and `OP`; its other fields are derived from the same EOS call
/// and are not upstream outputs.
#[allow(clippy::too_many_arguments)]
fn eval1_de_cell(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: usize,
    skip_kap: bool,
    value: f64,
    vol: f64,
    kind: DeKind,
) -> Result<(f64, RspEosKapOut), StarError> {
    let site = match kind {
        DeKind::Egas => "eval1_mesa_eosDEgas_and_kap",
        DeKind::Energy => "eval1_mesa_eosDE_and_kap",
    };
    // `:347-349` / `:485-488`.
    let rho = 1.0 / vol;
    let log_rho = spyres_math::log10(rho);
    let log_e_want = match kind {
        DeKind::Egas => 0.0,
        DeKind::Energy => spyres_math::log10(value),
    };
    // `:351-359` / `:490-498`: a bad `egas`/`energy` stops in `mesa_error`.
    if value <= 0.0 || spyres_utils::is_bad(value) {
        return Err(rsp_mesa_error(
            site,
            format!("called {site} with bad value {value}"),
        ));
    }
    // `:423-426` / `:555-558`: `ierr = -1` for `k <= 0 .or. k > nz`.
    if cell_k >= model.nz {
        return Err(StarError::MicrophysicsError(format!(
            "cannot call {site} with k <= 0 or k > nz (k = {})",
            cell_k + 1
        )));
    }
    let k = cell_k;
    // `:362-368` / `:501-506`.
    model.rho[k] = rho;
    model.lnd[k] = log_rho * LN10;
    model.store_cell_lnd_in_xh(k)?;
    model.abar[k] = chem.abar;
    model.zbar[k] = chem.zbar;
    let log_t_guess = model.ln_t[k] / LN10;
    // `solve_eos_given_DEgas` / `solve_eos_given_DE`
    // (`star/private/eos_support.f90:106-184`, `MAX_ITER_FOR_SOLVE = 100`).
    let (which_other, other_value, other_tol) = match kind {
        DeKind::Egas => (WHICH_OTHER_EGAS, value, value * 1.0e-11),
        DeKind::Energy => (I_LN_E as isize, log_e_want * LN10, 1.0e-11 * LN10),
    };
    let inv = eos_dt_get_t(
        crate::micro::micro::builtin_helm_table()?,
        &chem.chem_id,
        &chem.xa,
        log_rho,
        which_other,
        other_value,
        log_t_guess,
        1.0e-11,
        other_tol,
        100,
        &model.eos_config,
    )
    .map_err(|e| StarError::MicrophysicsError(format!("{site}: {e}")))?;
    // `:371-373` / `:513-515`: `store_lnT_in_xh` then
    // `get_T_and_lnT_from_xh`.
    let log_t = inv.log10_result;
    model.ln_t[k] = log_t * LN10;
    model.store_cell_lnt_in_xh(k)?;
    let t = spyres_math::exp(model.ln_t[k]);
    model.t[k] = t;
    match kind {
        DeKind::Egas => {
            // `:374-408`.
            let egas_tol = value * 1.0e-11;
            let new_erad = CRAD * spyres_math::powi_f90(t, 4) / rho;
            let new_egas = spyres_math::exp(inv.eos.res[I_LN_E]) - new_erad;
            if spyres_utils::is_bad(new_egas)
                || new_egas <= 0.0
                || (new_egas - value).abs() > 1.0e3 * egas_tol
            {
                return Err(rsp_mesa_error(
                    site,
                    format!(
                        "failed at k = {}: wanted egas {value}, got {new_egas}",
                        k + 1
                    ),
                ));
            }
        }
        DeKind::Energy => {
            // `:518-541`.
            let log_e = inv.eos.res[I_LN_E] / LN10;
            if spyres_utils::is_bad(log_e) || log_e <= -20.0 {
                return Err(rsp_mesa_error(
                    site,
                    format!(
                        "failed at k = {}: wanted logE {log_e_want}, got {log_e}",
                        k + 1
                    ),
                ));
            }
        }
    }
    // `:409-417` / `:542-550`; a failing `store_eos_for_cell` returns
    // its `ierr` (`:429-447` / `:561-576`).
    crate::micro::micro::store_eos_for_cell(model, k, &inv.eos)?;
    let csnd = model.csound[k];
    // `:449-458` / `:580-589`.
    let out = assemble_rsp_eos_kap_out(
        model,
        chem,
        Some(k),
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
///
/// # Errors
/// `mesa_error` (non-retriable [`StarError::InvalidInput`]) for a bad
/// `egas` or a solution off by more than `1e3*egas_tol`; retriable
/// [`StarError::MicrophysicsError`] for `k` outside the model or a failed
/// solve.
pub fn eval1_mesa_eos_degas_and_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: usize,
    skip_kap: bool,
    egas: f64,
    vol: f64,
) -> Result<(f64, RspEosKapOut), StarError> {
    eval1_de_cell(model, chem, cell_k, skip_kap, egas, vol, DeKind::Egas)
}

/// Solves $e(1/V, T) = e$ for $T$ and evaluates `RSP` EOS + opacity
/// (`eval1_mesa_eosDE_and_kap`, `star/private/rsp_eval_eos_and_kap.f90:463-591`).
///
/// # Errors
/// `mesa_error` (non-retriable [`StarError::InvalidInput`]) for a bad
/// `energy` or `logE <= -20`; retriable [`StarError::MicrophysicsError`]
/// for `k` outside the model or a failed solve.
pub fn eval1_mesa_eos_de_and_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: usize,
    skip_kap: bool,
    energy: f64,
    vol: f64,
) -> Result<(f64, RspEosKapOut), StarError> {
    eval1_de_cell(model, chem, cell_k, skip_kap, energy, vol, DeKind::Energy)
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
        // `egas_tol = egas_want*1d-12`, signed (`:911`).
        egas_want * 1.0e-12,
        100,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("set_t_for_new_egas({k}): {e}"))
    })?;
    model.ln_t[k] = inv.log10_result * LN10;
    model.t[k] = spyres_math::exp(model.ln_t[k]);
    model.store_cell_lnt_in_xh(k)?;
    // `:932-962`: the solution is checked and a mismatch stops in
    // `mesa_error`.
    let egas_tol = egas_want * 1.0e-12;
    let new_egas = spyres_math::exp(inv.eos.res[I_LN_E])
        - CRAD * spyres_math::powi_f90(model.t[k], 4) / model.rho[k];
    if spyres_utils::is_bad(new_egas)
        || new_egas <= 0.0
        || (new_egas - egas_want).abs() > 1.0e3 * egas_tol
    {
        return Err(rsp_mesa_error(
            "set_T_for_new_egas",
            format!(
                "failed at k = {}: wanted egas {egas_want}, got {new_egas}",
                k + 1
            ),
        ));
    }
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

/// `get_surf_P_T_kap` (`star/private/rsp_eval_eos_and_kap.f90:801-828`).
///
/// Upstream passes its `intent(out)` argument `Teff`, never assigned, as the
/// `intent(in)` `Teff` of `get_atm_PT_legacy_grey_and_kap`
/// (`:817-822`, `star/private/atm_support.f90:111-147`), which evaluates
/// `T(tau)` from it (`atm/private/atm_t_tau_uniform.f90:118, 646`). The
/// value is the caller's uninitialised local `Teff_atm`
/// (`star/private/rsp.f90:230`, `star/private/rsp_build.f90:458`,
/// `star/private/rsp_step.f90:511`), so the result is undefined upstream.
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] for the undefined `Teff`
/// read (`#169`).
pub fn get_surf_p_t_kap(
    _model: &StarModel,
    _chem: &RspChemCache,
    _m: f64,
    _r: f64,
    _lum: f64,
    _tau: f64,
    _kap_guess: f64,
) -> Result<(f64, f64, f64, f64), StarError> {
    Err(StarError::InvalidInput(String::from(concat!(
        "get_surf_P_T_kap reads an undefined Teff: upstream passes its ",
        "unassigned intent(out) Teff to get_atm_PT_legacy_grey_and_kap ",
        "(star/private/rsp_eval_eos_and_kap.f90:817-822; #169)",
    ))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    fn setup() -> (StarModel, RspChemCache) {
        let m = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        (m, RspChemCache::from_xa(&[1], vec![1.0]).expect("h1 chem"))
    }

    /// `eos_gamma_PT_get` sets `ierr = -1` for `P <= 0` or `T <= 0`
    /// (`eos/public/eos_lib.f90:449-452`).
    #[test]
    fn gamma_pt_get_rho_fails_for_nonpositive_p_or_t() {
        let (_, chem) = setup();
        assert!(eval1_gamma_pt_get_rho(&chem, 0.0, 1.0e4).is_err());
        assert!(eval1_gamma_pt_get_rho(&chem, 1.0e5, -1.0).is_err());
        assert!(eval1_gamma_pt_get_rho(&chem, 1.0e5, 1.0e4).is_ok());
    }

    /// A bad `egas`/`energy` stops in `mesa_error`
    /// (`star/private/rsp_eval_eos_and_kap.f90:351-359, 490-498`) before the
    /// `k` range check; `k > nz` then returns `ierr = -1` (`:423-426`).
    #[test]
    fn de_routines_stop_on_bad_energy_and_reject_k_outside_model() {
        let (mut m, chem) = setup();
        for bad in [0.0, -1.0, f64::NAN] {
            let e =
                eval1_mesa_eos_degas_and_kap(&mut m, &chem, 5, false, bad, 1.0)
                    .expect_err("bad egas");
            assert!(matches!(e, StarError::InvalidInput(_)), "{e}");
            let e =
                eval1_mesa_eos_de_and_kap(&mut m, &chem, 0, false, bad, 1.0)
                    .expect_err("bad energy");
            assert!(matches!(e, StarError::InvalidInput(_)), "{e}");
        }
        let e =
            eval1_mesa_eos_degas_and_kap(&mut m, &chem, 2, false, 1.0e12, 1.0)
                .expect_err("k > nz");
        assert!(matches!(e, StarError::MicrophysicsError(_)), "{e}");
    }
}
