// SPDX-License-Identifier: GPL-3.0-or-later
//! Cell EOS evaluation (`get_eos`) and thermodynamic root-finding helpers
//! (`solve_eos_given_*`) (`star/private/eos_support.f90:38-411`).

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{ARG_NOT_PROVIDED, LN10};
use spyres_eos::{
    eos_dt_get_rho, eos_dt_get_t, eos_gamma_pt_get, EosEvalOutput,
    EosInverseOutput, I_LN_E, I_LN_PGAS, I_LN_S, WHICH_OTHER_EGAS,
    WHICH_OTHER_LOG_PTOT,
};
use spyres_math::exp10;
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::micro::micro::{builtin_helm_table, EosZoneContext};
use crate::state::model::StarModel;

/// Maximum Newton iterations per `eosDT_get_{T,Rho}` inverse solve
/// (`MAX_ITER_FOR_SOLVE` in `star/private/eos_support.f90:38`).
pub const MAX_ITER_FOR_SOLVE: usize = 100;

/// Single-zone EOS evaluation with upstream `logRho < -25` guard and
/// `stop_for_bad_nums` fatal handling (`get_eos` in
/// `star/private/eos_support.f90:44-101`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] when `logRho < -25`, table
/// evaluation fails, or [`StarError::InvalidInput`] when `stop_for_bad_nums`
/// is enabled and `is_bad(logRho + logT)`.
pub fn get_eos(
    model: &mut StarModel,
    k: usize,
    xa: &[f64],
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
) -> Result<EosEvalOutput, StarError> {
    // `star/private/eos_support.f90:67-68`.
    model.aux.timing.count_get_eos();
    let ctx = EosZoneContext::new(&model.chem_id)?;
    let res = ctx.eval_cell(k, xa, rho, log_rho, t, log_t, &model.eos_config);
    match res {
        Ok(out) => Ok(out),
        Err(err) => {
            model.retry_message = err.to_string();
            if model.controls.stop_for_bad_nums && is_bad(log_rho + log_t) {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "do_eos_for_cell",
                    err,
                ));
            }
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_eos_t(
    model: &StarModel,
    routine: &str,
    k: usize,
    xa: &[f64],
    log_rho: f64,
    which_other: isize,
    other_val: f64,
    log_t_guess: f64,
    log_t_tol: f64,
    other_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    let ht = builtin_helm_table()?;
    eos_dt_get_t(
        ht,
        &model.chem_id,
        xa,
        log_rho,
        which_other,
        other_val,
        log_t_guess,
        log_t_tol,
        other_tol,
        MAX_ITER_FOR_SOLVE,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!(
            "eosDT_get_T failed in {routine} at zone {k}: {e}"
        ))
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_eos_given_pgas_t_with_cfg(
    ht: &spyres_eos::HelmTable,
    chem_id: &[usize],
    xa: &[f64],
    k: usize,
    log_t: f64,
    log_pgas: f64,
    log_rho_guess: f64,
    log_rho_tol: f64,
    log_pgas_tol: f64,
    cfg: &spyres_eos::EosConfig,
) -> Result<EosInverseOutput, StarError> {
    eos_dt_get_rho(
        ht,
        chem_id,
        xa,
        log_t,
        I_LN_PGAS as isize,
        log_pgas * LN10,
        log_rho_guess,
        log_rho_tol,
        log_pgas_tol * LN10,
        MAX_ITER_FOR_SOLVE,
        cfg,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!(
            "eosDT_get_Rho failed in solve_eos_given_PgasT at zone {k}: {e}"
        ))
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_eos_rho(
    model: &StarModel,
    routine: &str,
    k: usize,
    xa: &[f64],
    log_t: f64,
    which_other: isize,
    other_val: f64,
    log_rho_guess: f64,
    log_rho_tol: f64,
    other_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    let ht = builtin_helm_table()?;
    eos_dt_get_rho(
        ht,
        &model.chem_id,
        xa,
        log_t,
        which_other,
        other_val,
        log_rho_guess,
        log_rho_tol,
        other_tol,
        MAX_ITER_FOR_SOLVE,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!(
            "eosDT_get_Rho failed in {routine} at zone {k}: {e}"
        ))
    })
}

/// Solves for temperature and EOS results given $(\log_{10}\rho, \log_{10} e)$
/// (`solve_eos_given_DE` in `star/private/eos_support.f90:106-143`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `eos_dt_get_t` fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_eos_given_de(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_rho: f64,
    log_e: f64,
    log_t_guess: f64,
    log_t_tol: f64,
    log_e_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    solve_eos_t(
        model,
        "solve_eos_given_DE",
        k,
        xa,
        log_rho,
        I_LN_E as isize,
        log_e * LN10,
        log_t_guess,
        log_t_tol,
        log_e_tol * LN10,
    )
}

/// Solves for temperature and EOS results given $(\log_{10}\rho, e_{\mathrm{gas}})$
/// (`solve_eos_given_DEgas` in `star/private/eos_support.f90:148-184`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `eos_dt_get_t` fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_eos_given_degas(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_rho: f64,
    egas: f64,
    log_t_guess: f64,
    log_t_tol: f64,
    egas_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    solve_eos_t(
        model,
        "solve_eos_given_DEgas",
        k,
        xa,
        log_rho,
        WHICH_OTHER_EGAS,
        egas,
        log_t_guess,
        log_t_tol,
        egas_tol,
    )
}

/// Solves for temperature and EOS results given $(\log_{10}\rho, \log_{10} P_{\mathrm{tot}})$
/// (`solve_eos_given_DP` in `star/private/eos_support.f90:189-225`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `eos_dt_get_t` fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_eos_given_dp(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_rho: f64,
    log_p: f64,
    log_t_guess: f64,
    log_t_tol: f64,
    log_p_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    solve_eos_t(
        model,
        "solve_eos_given_DP",
        k,
        xa,
        log_rho,
        WHICH_OTHER_LOG_PTOT,
        log_p,
        log_t_guess,
        log_t_tol,
        log_p_tol,
    )
}

/// Solves for temperature and EOS results given $(\log_{10}\rho, \log_{10} s)$
/// (`solve_eos_given_DS` in `star/private/eos_support.f90:231-268`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `eos_dt_get_t` fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_eos_given_ds(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_rho: f64,
    log_s: f64,
    log_t_guess: f64,
    log_t_tol: f64,
    log_s_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    solve_eos_t(
        model,
        "solve_eos_given_DS",
        k,
        xa,
        log_rho,
        I_LN_S as isize,
        log_s * LN10,
        log_t_guess,
        log_t_tol,
        log_s_tol * LN10,
    )
}

/// Solves for density and EOS results given $(\log_{10} P_{\mathrm{tot}}, \log_{10} T)$
/// (`solve_eos_given_PT` in `star/private/eos_support.f90:273-309`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `eos_dt_get_rho` fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_eos_given_pt(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_t: f64,
    log_p: f64,
    log_rho_guess: f64,
    log_rho_tol: f64,
    log_p_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    solve_eos_rho(
        model,
        "solve_eos_given_PT",
        k,
        xa,
        log_t,
        WHICH_OTHER_LOG_PTOT,
        log_p,
        log_rho_guess,
        log_rho_tol,
        log_p_tol,
    )
}

/// Solves for density and EOS results given $(\log_{10} P_{\mathrm{gas}}, \log_{10} T)$
/// (`solve_eos_given_PgasT` in `star/private/eos_support.f90:315-358`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `eos_dt_get_rho` fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_eos_given_pgas_t(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_t: f64,
    log_pgas: f64,
    log_rho_guess: f64,
    log_rho_tol: f64,
    log_pgas_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    solve_eos_rho(
        model,
        "solve_eos_given_PgasT",
        k,
        xa,
        log_t,
        I_LN_PGAS as isize,
        log_pgas * LN10,
        log_rho_guess,
        log_rho_tol,
        log_pgas_tol * LN10,
    )
}

/// Solves for density and EOS results given $(\log_{10} P_{\mathrm{gas}}, \log_{10} T)$
/// using `eos_gamma_PT_get` ($\gamma = 5/3$) for the initial density guess
/// (`solve_eos_given_PgasT_auto` in `star/private/eos_support.f90:365-411`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if composition lookup or
/// `solve_eos_given_pgas_t` fails.
pub fn solve_eos_given_pgas_t_auto(
    model: &StarModel,
    k: usize,
    xa: &[f64],
    log_t: f64,
    log_pgas: f64,
    log_rho_tol: f64,
    log_pgas_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    let comp = get_composition_info(catalog, &model.chem_id, xa, true)
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "basic_composition_info failed in solve_eos_given_PgasT_auto: {e}"
            ))
        })?;
    let pgas = exp10(log_pgas);
    let t = exp10(log_t);
    let gamma = 5.0 / 3.0;
    let log_rho_guess =
        match eos_gamma_pt_get(comp.abar, pgas, log_pgas, t, log_t, gamma) {
            Ok(g) => g.log10_rho,
            Err(_) => ARG_NOT_PROVIDED,
        };
    solve_eos_given_pgas_t(
        model,
        k,
        xa,
        log_t,
        log_pgas,
        log_rho_guess,
        log_rho_tol,
        log_pgas_tol,
    )
}

#[cfg(test)]
mod tests {
    use spyres_chem::{get_composition_info, NuclideCatalog};
    use spyres_const::{CRAD, LN10};
    use spyres_eos::{I_LN_E, I_LN_PGAS, I_LN_S};
    use spyres_math::{exp, exp10, log10};

    use super::*;
    use crate::micro::micro::{do_eos_for_cell, set_eos_with_mask};
    use crate::{load_zams_model, StarControls, StarJobControls};

    #[test]
    fn test_eos_support_get_eos_and_all_seven_solvers_roundtrip() {
        let mut model = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("load 1 Msun ZAMS");
        let k = model.nz / 2;
        let xa = model.cell_xa(k).to_vec();
        let rho = model.rho[k];
        let log_rho = model.lnd[k] / LN10;
        let t = model.t[k];
        let log_t = model.ln_t[k] / LN10;

        let out = get_eos(&mut model, k, &xa, rho, log_rho, t, log_t)
            .expect("get_eos succeeds");
        assert!((out.res[I_LN_E] - model.ln_e[k]).abs() <= 1.0e-12);
        assert!((out.res[I_LN_PGAS] - model.ln_pgas[k]).abs() <= 1.0e-12);

        let log_e = out.res[I_LN_E] / LN10;
        let log_s = out.res[I_LN_S] / LN10;
        let log_pgas = out.res[I_LN_PGAS] / LN10;
        let peos = exp(out.res[I_LN_PGAS]) + CRAD * t * t * t * t / 3.0;
        let log_p = log10(peos);
        let egas = exp(out.res[I_LN_E]) - CRAD * t * t * t * t / rho;

        let tol = 1.0e-9;
        let inv_de = solve_eos_given_de(
            &model,
            k,
            &xa,
            log_rho,
            log_e,
            log_t + 0.1,
            tol,
            tol,
        )
        .expect("solve_eos_given_de");
        assert!((inv_de.log10_result - log_t).abs() < 1.0e-6);

        let inv_degas = solve_eos_given_degas(
            &model,
            k,
            &xa,
            log_rho,
            egas,
            log_t - 0.1,
            tol,
            egas.abs() * tol,
        )
        .expect("solve_eos_given_degas");
        assert!((inv_degas.log10_result - log_t).abs() < 1.0e-6);

        let inv_dp = solve_eos_given_dp(
            &model,
            k,
            &xa,
            log_rho,
            log_p,
            log_t + 0.1,
            tol,
            tol,
        )
        .expect("solve_eos_given_dp");
        assert!((inv_dp.log10_result - log_t).abs() < 1.0e-6);

        let inv_ds = solve_eos_given_ds(
            &model,
            k,
            &xa,
            log_rho,
            log_s,
            log_t - 0.1,
            tol,
            tol,
        )
        .expect("solve_eos_given_ds");
        assert!((inv_ds.log10_result - log_t).abs() < 1.0e-6);

        let inv_pt = solve_eos_given_pt(
            &model,
            k,
            &xa,
            log_t,
            log_p,
            log_rho + 0.15,
            tol,
            tol,
        )
        .expect("solve_eos_given_pt");
        assert!((inv_pt.log10_result - log_rho).abs() < 1.0e-6);

        let inv_pgas_t = solve_eos_given_pgas_t(
            &model,
            k,
            &xa,
            log_t,
            log_pgas,
            log_rho - 0.15,
            tol,
            tol,
        )
        .expect("solve_eos_given_pgas_t");
        assert!((inv_pgas_t.log10_result - log_rho).abs() < 1.0e-6);

        let inv_pgas_auto = solve_eos_given_pgas_t_auto(
            &model, k, &xa, log_t, log_pgas, tol, tol,
        )
        .expect("solve_eos_given_pgas_t_auto");
        assert!((inv_pgas_auto.log10_result - log_rho).abs() < 1.0e-6);

        // `get_eos` `logRho < -25` guard + `stop_for_bad_nums` behavior.
        model.retry_message.clear();
        let low_rho = exp10(-25.5);
        let err_low = get_eos(&mut model, k, &xa, low_rho, -25.5, t, log_t)
            .expect_err("logRho < -25 must fail");
        assert!(matches!(err_low, StarError::MicrophysicsError(_)));
        assert_ne!(model.retry_message, "");

        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.stop_for_bad_nums = true;
        }).unwrap();
        let err_nan = get_eos(&mut model, k, &xa, f64::NAN, f64::NAN, t, log_t)
            .expect_err("NaN rho/logRho with stop_for_bad_nums must abort");
        assert!(matches!(err_nan, StarError::InvalidInput(_)));
    }

    /// Verifies `do_eos_for_cell` and `set_eos_with_mask` update `mass_correction`
    /// (`star/private/micro.f90:321-324`).
    #[test]
    fn test_do_eos_for_cell_and_set_eos_with_mask_update_mass_correction() {
        let mut model = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("load 1 Msun ZAMS");
        let k = 2;
        let expect_peos = model.peos[k].to_bits();
        let expect_pgas = model.pgas[k].to_bits();
        let expected_comp = get_composition_info(
            NuclideCatalog::builtin_ref(),
            &model.chem_id,
            model.cell_xa(k),
            true,
        )
        .expect("comp");

        model.aux.mass_correction[k] = -1.0;
        model.peos[k] = -1.0;
        model.pgas[k] = -1.0;
        do_eos_for_cell(&mut model, k).expect("do_eos_for_cell");
        assert_eq!(
            model.aux.mass_correction[k].to_bits(),
            expected_comp.mass_correction.to_bits()
        );
        assert_eq!(model.peos[k].to_bits(), expect_peos);
        assert_eq!(model.pgas[k].to_bits(), expect_pgas);

        let mut mask = vec![false; model.nz];
        mask[k] = true;
        model.aux.mass_correction[k] = -2.0;
        model.aux.mass_correction[k + 1] = -3.0;
        set_eos_with_mask(&mut model, k, k + 1, &mask)
            .expect("set_eos_with_mask");
        assert_eq!(
            model.aux.mass_correction[k].to_bits(),
            expected_comp.mass_correction.to_bits()
        );
        assert_eq!(
            model.aux.mass_correction[k + 1].to_bits(),
            (-3.0_f64).to_bits()
        );

        let short_mask = vec![true; k];
        let err_short = set_eos_with_mask(&mut model, k, k + 1, &short_mask)
            .expect_err("short mask must error");
        assert!(matches!(err_short, StarError::InvalidInput(_)));
    }
}
