// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` support routines across five files (`star__solver.toml`):
//! - `ionization_potentials.f90:37-594`: `set_ionization_potentials`
//! - `atm_support.f90:111-147, 891-998`: `get_atm_PT_legacy_grey_and_kap`, `get_legacy`
//! - `hydro_eqns.f90:667-719`: `do1_dj_rot_dt_eqn`
//! - `star/private/eos_support.f90:231-268`: `solve_eos_given_DS`
//! - `net.f90:790-811`: `save_rates`

use spyres_atm::{
    eval_t_tau_uniform, AtmEosCallbackResult, AtmError, AtmEvalOutput,
    AtmKapCallbackResult, ATM_T_TAU_EDDINGTON,
};
use spyres_autodiff::AutoDiffRealStarOrder1;
use spyres_const::LN10;
use spyres_eos::{eos_dt_get_t, EosInverseOutput, I_ETA, I_LN_FREE_E, I_LN_S};
use spyres_ionization::IONIZATION_POTENTIALS;
use spyres_kap::get_kap_results;
use spyres_net::{NetGeneralInfo, NetWorkState};

use crate::controls::StarError;
use crate::hydro::brunt_surf::atm_eos_proc;
use crate::hydro::eqns::HenyeySystem;
use crate::micro::micro::builtin_helm_table;
use crate::micro::op_mono::check_get_kap_op_mono;
use crate::rsp::eos_kap::{effective_opacity_factor, RspChemCache};
use crate::solver::auto_diff_unwired::{
    shift_m1_33, wrap_jrot_00, I33_HP_00, I33_HP_M1, I33_HP_P1, I33_JROT_00,
    I33_JROT_M1, I33_JROT_P1, I33_LND_00, I33_LND_M1, I33_LND_P1, I33_LNR_00,
    I33_LNR_M1, I33_LNR_P1, I33_LNT_00, I33_LNT_M1, I33_LNT_P1, I33_L_00,
    I33_L_M1, I33_L_P1, I33_V_00, I33_V_M1, I33_V_P1, I33_W_00,
    I33_W_DIV_WC_00, I33_W_DIV_WC_M1, I33_W_DIV_WC_P1, I33_W_M1, I33_W_P1,
};
use crate::state::model::StarModel;

/// Maximum Newton-Raphson iterations in `eos_support.f90`
/// (`MAX_ITER_FOR_SOLVE = 100`, `star/private/eos_support.f90:38`).
const MAX_ITER_FOR_SOLVE: usize = 100;

/// Populates the $30 \times 30$ ionization potential matrix ($\mathrm{eV}$,
/// row = element $Z \in 1..=30$, column = ionization stage $1..=Z$)
/// (`set_ionization_potentials` in `star/private/ionization_potentials.f90:37-594`).
pub fn set_ionization_potentials(ip: &mut [[f64; 30]; 30]) {
    *ip = IONIZATION_POTENTIALS;
}

/// Evaluates the legacy `'grey_and_kap'` Eddington iterated-$T(\tau)$ atmosphere
/// boundary condition and returns `kap`, `lnT_surf`, `lnP_surf`, and partials
/// (`get_atm_PT_legacy_grey_and_kap` in `star/private/atm_support.f90:111-147`).
///
/// # Errors
/// Returns [`StarError`] if surface composition, EOS, opacity, or atmosphere
/// evaluation fails.
#[allow(clippy::too_many_arguments)]
pub fn get_atm_pt_legacy_grey_and_kap(
    model: &StarModel,
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    skip_partials: bool,
    teff: f64,
) -> Result<AtmEvalOutput, StarError> {
    let mut chem = RspChemCache::from_model_zone0(model)?;
    chem.abar = model.abar[0];
    let ht = builtin_helm_table()?;
    let kap_guess = if model.aux.solver_iter > 0 {
        let ks = model.aux.opacity_start_surf;
        if !(ks > 0.0 && ks.is_finite()) {
            return Err(StarError::InvalidInput(format!(
                "get_atm_pt_legacy_grey_and_kap: opacity_start(1) = {ks} \
                 was not saved (star/private/atm_support.f90:301-306)"
            )));
        }
        ks
    } else {
        model.opacity[0]
    };

    let eos_cb =
        |ln_p: f64, ln_t: f64| -> Result<AtmEosCallbackResult, AtmError> {
            atm_eos_proc(
                ht,
                &chem,
                &model.eos_config,
                ln_p,
                ln_t,
                "get_atm_pt_legacy_grey_and_kap::eos_proc",
            )
        };
    let other_kap_rejected = std::cell::Cell::new(false);
    let kap_cb = |ln_rho: f64,
                  ln_t: f64,
                  eos_res: &AtmEosCallbackResult|
     -> Result<AtmKapCallbackResult, AtmError> {
        let log_rho = ln_rho / LN10;
        let log_t = ln_t / LN10;
        let (kap_raw, mut dlnkap_dln_rho, mut dlnkap_dln_t) =
            if model.controls.use_simple_es_for_kap {
                (0.2 * (1.0 + chem.x), 0.0, 0.0)
            } else if let Err(e) =
                check_get_kap_op_mono(&model.controls.op_mono, 0, log_t)
            {
                return Err(AtmError::CallbackError {
                    context: "get_atm_pt_legacy_grey_and_kap::kap_proc",
                    detail: e.to_string(),
                });
            } else if model.controls.use_other_kap {
                other_kap_rejected.set(true);
                return Err(AtmError::CallbackError {
                    context: "get_atm_pt_legacy_grey_and_kap::kap_proc",
                    detail: String::from(
                        "use_other_kap = .true.: other_kap_get is not ported \
                         (star/private/atm_support.f90:1263)",
                    ),
                });
            } else {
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
                    context: "get_atm_pt_legacy_grey_and_kap::kap_proc",
                    detail: e.to_string(),
                })?;
                (ko.kap, ko.dlnkap_dln_rho, ko.dlnkap_dln_t)
            };
        let mut kap =
            kap_raw * effective_opacity_factor(&model.controls, log_t);
        if model.controls.opacity_max > 0.0 && kap > model.controls.opacity_max
        {
            kap = model.controls.opacity_max;
            dlnkap_dln_rho = 0.0;
            dlnkap_dln_t = 0.0;
        }
        if model.controls.opacity_min > 0.0 && kap < model.controls.opacity_min
        {
            kap = model.controls.opacity_min;
            dlnkap_dln_rho = 0.0;
            dlnkap_dln_t = 0.0;
        }
        if !(kap.is_finite() && kap > 0.0) {
            return Err(AtmError::CallbackError {
                context: "get_atm_pt_legacy_grey_and_kap::kap_proc",
                detail: format!(
                    "bad opacity {kap} at logRho={log_rho}, logT={log_t}"
                ),
            });
        }
        Ok(AtmKapCallbackResult {
            kap,
            dlnkap_dln_rho,
            dlnkap_dln_t,
        })
    };

    eval_t_tau_uniform(
        tau_surf,
        l,
        r,
        m,
        cgrav,
        kap_guess,
        model.controls.pextra_factor,
        ATM_T_TAU_EDDINGTON,
        eos_cb,
        kap_cb,
        model.controls.atm_t_tau_errtol,
        model.controls.atm_t_tau_max_iters,
        skip_partials,
        teff,
    )
    .map_err(|e| {
        if other_kap_rejected.get() {
            StarError::InvalidInput(String::from(
                "use_other_kap = .true.: other_kap_get is not ported \
                 (star/private/atm_support.f90:138, 1263)",
            ))
        } else {
            StarError::MicrophysicsError(format!(
                "get_atm_PT_legacy_grey_and_kap failed: {e}"
            ))
        }
    })
}

/// Returns the legacy / invalid `atm_option` diagnostic and always fails with
/// [`StarError::InvalidInput`] (`get_legacy` in `star/private/atm_support.f90:891-998`).
///
/// Reproduces the upstream `26.4.1` typo under `'photosphere_tables'`
/// (`atm_support.f90:972`, `#169`, `#636`) that prints `'tau_10_tables'`.
///
/// # Errors
/// Always returns [`StarError::InvalidInput`], matching upstream `ierr = -1`
/// and `mesa_error(..., 'Please amend your inlist file to correct this problem')`.
pub fn get_legacy(atm_option: &str) -> Result<(), StarError> {
    let opt = atm_option.trim_end_matches(' ');
    let msg = match opt {
        "simple_photosphere" => concat!(
            "The 'simple_photosphere' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'T_tau'\n",
            "   atm_T_tau_relation = 'Eddington'\n",
            "   atm_T_tau_opacity = 'fixed'"
        )
        .to_string(),
        "grey_and_kap" => concat!(
            "The 'grey_and_kap' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'T_tau'\n",
            "   atm_T_tau_relation = 'Eddington'\n",
            "   atm_T_tau_opacity = 'iterated'"
        )
        .to_string(),
        "Eddington_grey" => concat!(
            "The 'Eddington_grey' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'T_tau'\n",
            "   atm_T_tau_relation = 'Eddington'\n",
            "   atm_T_tau_opacity = 'varying'"
        )
        .to_string(),
        "solar_Hopf_grey" => concat!(
            "The 'solar_Hopf_grey' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'T_tau'\n",
            "   atm_T_tau_relation = 'solar_Hopf'\n",
            "   atm_T_tau_opacity = 'varying'"
        )
        .to_string(),
        "Krishna_Swamy" => concat!(
            "The 'Krishna_Swamy' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'T_tau'\n",
            "   atm_T_tau_relation = 'Krishna_Swamy'\n",
            "   atm_T_tau_opacity = 'varying'"
        )
        .to_string(),
        "tau_100_tables" => concat!(
            "The 'tau_100_tables' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'table'\n",
            "   atm_table = 'tau_100'"
        )
        .to_string(),
        "tau_10_tables" => concat!(
            "The 'tau_10_tables' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'table'\n",
            "   atm_table = 'tau_10'"
        )
        .to_string(),
        "tau_1_tables" => concat!(
            "The 'tau_1_tables' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'table'\n",
            "   atm_table = 'tau_1'"
        )
        .to_string(),
        "tau_1m1_tables" => concat!(
            "The 'tau_1m1_tables' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'table'\n",
            "   atm_table = 'tau_1m1'"
        )
        .to_string(),
        // Upstream MESA 26.4.1 prints `'tau_10_tables'` under
        // `'photosphere_tables'` (`star/private/atm_support.f90:972`; #169, #636).
        "photosphere_tables" => concat!(
            "The 'tau_10_tables' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'table'\n",
            "   atm_table = 'photosphere'"
        )
        .to_string(),
        "grey_irradiated" => concat!(
            "The 'grey_irradiated' choice for atm_option is deprecated\n",
            "To achieve the same results, set:\n",
            "   atm_option = 'irradiated_grey'\n",
            "   atm_irradiated_opacity = 'fixed' (if atm_grey_irradiated_simple_kap_th = .true.)\n",
            "   atm_irradiated_opacity = 'varying' (if atm_grey_irradiated_simple_kap_th = .false.)"
        )
        .to_string(),
        _ => format!("Unknown value for atm_option: {opt}"),
    };
    Err(StarError::InvalidInput(format!(
        "{msg}\nPlease amend your inlist file to correct this problem"
    )))
}

/// Unwired rotation-equation context required by [`do1_dj_rot_dt_eqn`]
/// (`star/private/hydro_eqns.f90:667-719`).
#[derive(Clone, Copy, Debug)]
pub struct DjRotDtContext<'a> {
    /// 0-based equation slot for $d j_{\mathrm{rot}}/dt$ (`s% i_dj_rot_dt`).
    pub i_dj_rot_dt: usize,
    /// 0-based variable slot for $j_{\mathrm{rot}}$ (`s% i_j_rot`).
    pub i_j_rot: usize,
    /// Angular-momentum flux per face with 33-slot AD partials (`s% j_flux`).
    pub j_flux: &'a [AutoDiffRealStarOrder1],
    /// Start-of-step specific angular momentum (`s% j_rot_start`).
    pub j_rot_start: &'a [f64],
    /// Total absolute angular momentum normalization (`s% total_abs_angular_momentum`).
    pub total_abs_angular_momentum: f64,
}

fn save_33_stencil_partials(
    sys: &mut HenyeySystem,
    model: &StarModel,
    i_j_rot: usize,
    k: usize,
    i_equ: usize,
    resid: &AutoDiffRealStarOrder1,
) {
    let layout = &model.layout;
    let slots = [
        (Some(layout.i_lnd), I33_LND_M1, I33_LND_00, I33_LND_P1),
        (Some(layout.i_lnt), I33_LNT_M1, I33_LNT_00, I33_LNT_P1),
        (layout.i_w, I33_W_M1, I33_W_00, I33_W_P1),
        (Some(layout.i_lnr), I33_LNR_M1, I33_LNR_00, I33_LNR_P1),
        (layout.i_v.or(layout.i_u), I33_V_M1, I33_V_00, I33_V_P1),
        (Some(layout.i_lum), I33_L_M1, I33_L_00, I33_L_P1),
        (layout.i_hp, I33_HP_M1, I33_HP_00, I33_HP_P1),
        (
            layout.i_w_div_wc,
            I33_W_DIV_WC_M1,
            I33_W_DIV_WC_00,
            I33_W_DIV_WC_P1,
        ),
        (Some(i_j_rot), I33_JROT_M1, I33_JROT_00, I33_JROT_P1),
    ];
    for (j_opt, m1, d0, p1) in slots {
        let Some(j_var) = j_opt else { continue };
        sys.add_partial(k, i_equ, k, j_var, resid.d1[d0]);
        if k > 0 {
            sys.add_partial(k, i_equ, k - 1, j_var, resid.d1[m1]);
        }
        if k + 1 < sys.nz {
            sys.add_partial(k, i_equ, k + 1, j_var, resid.d1[p1]);
        }
    }
}

/// Specific angular momentum evolution equation at face `k`
/// (`do1_dj_rot_dt_eqn` in `star/private/hydro_eqns.f90:667-719`).
pub fn do1_dj_rot_dt_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
    ctx: &DjRotDtContext<'_>,
) {
    let scale = 1.0e6
        * (100.0 * (model.cgrav[k] * model.m[k] * model.aux.r_start[k]).sqrt()
            / model.dt)
            .max(
                ctx.total_abs_angular_momentum
                    / (model.dm[k] * model.dt * (model.nz as f64)),
            );

    let jrot00 = wrap_jrot_00(model, k);
    let f00 = ctx.j_flux[k];
    let fm1 = if k > 0 {
        shift_m1_33(&ctx.j_flux[k - 1])
    } else {
        AutoDiffRealStarOrder1::zero()
    };

    let djrot_dt = (jrot00 - ctx.j_rot_start[k]) / model.dt;
    let flux_diff = (fm1 - f00) / model.dm_bar[k];
    let resid_ad = (djrot_dt + flux_diff - model.aux.extra_jdot[k]) / scale;

    sys.equ[k * sys.nvar + ctx.i_dj_rot_dt] = resid_ad.val;
    save_33_stencil_partials(
        sys,
        model,
        ctx.i_j_rot,
        k,
        ctx.i_dj_rot_dt,
        &resid_ad,
    );
}

/// Solves for temperature and EOS results given $(\log_{10}\rho, \log_{10} s)$
/// (`solve_eos_given_DS` in `star/private/eos_support.f90:231-268`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `HelmTable::builtin` or
/// `eos_dt_get_t` fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_eos_given_ds(
    model: &StarModel,
    xa: &[f64],
    log_rho: f64,
    log_s: f64,
    log_t_guess: f64,
    log_t_tol: f64,
    log_s_tol: f64,
) -> Result<EosInverseOutput, StarError> {
    let ht = builtin_helm_table()?;
    eos_dt_get_t(
        ht,
        &model.chem_id,
        xa,
        log_rho,
        I_LN_S as isize,
        log_s * LN10,
        log_t_guess,
        log_t_tol,
        log_s_tol * LN10,
        MAX_ITER_FOR_SOLVE,
        &model.eos_config,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!("solve_eos_given_DS failed: {e}"))
    })
}

/// Per-zone saved nuclear reaction rate arrays populated by [`save_rates`]
/// (`s% raw_rate`, `s% screened_rate`, `s% eps_nuc_rate`, `s% eps_neu_rate`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SavedZoneRates {
    /// Number of zones (`nz`).
    pub nz: usize,
    /// Number of reactions (`num_reactions`).
    pub num_reactions: usize,
    /// Raw reaction rates (`len = nz * num_reactions`, row-major `[k * num_reactions + i]`).
    pub raw_rate: Vec<f64>,
    /// Screened reaction rates (`len = nz * num_reactions`).
    pub screened_rate: Vec<f64>,
    /// Nuclear energy rates per reaction (`len = nz * num_reactions`).
    pub eps_nuc_rate: Vec<f64>,
    /// Neutrino loss rates per reaction (`len = nz * num_reactions`).
    pub eps_neu_rate: Vec<f64>,
}

impl SavedZoneRates {
    /// Allocates zero-initialized rate buffers for `nz` zones and
    /// `num_reactions` reactions.
    #[must_use]
    pub fn new(nz: usize, num_reactions: usize) -> Self {
        let len = nz * num_reactions;
        Self {
            nz,
            num_reactions,
            raw_rate: vec![0.0; len],
            screened_rate: vec![0.0; len],
            eps_nuc_rate: vec![0.0; len],
            eps_neu_rate: vec![0.0; len],
        }
    }
}

/// Saves reaction-by-reaction raw/screened rates and energy/neutrino rates from
/// `n` at zone `k` (`save_rates` in `star/private/net.f90:790-811`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= out.nz`, `out.num_reactions !=
/// g.num_reactions`, or `n` buffers are shorter than `g.num_reactions`.
pub fn save_rates(
    g: &NetGeneralInfo,
    n: &NetWorkState,
    k: usize,
    out: &mut SavedZoneRates,
) -> Result<(), StarError> {
    let nr = g.num_reactions;
    if k >= out.nz || out.num_reactions != nr {
        return Err(StarError::InvalidInput(format!(
            "save_rates buffer mismatch: k={k}, out=({}, {}), num_reactions={nr}",
            out.nz, out.num_reactions
        )));
    }
    if n.raw_rate.len() < nr
        || n.screened_rate.len() < nr
        || n.eps_nuc_rate.len() < nr
        || n.eps_neu_rate.len() < nr
    {
        return Err(StarError::InvalidInput(format!(
            "save_rates: NetWorkState buffers shorter than num_reactions={nr}"
        )));
    }
    let base = k * nr;
    for i in 0..nr {
        out.raw_rate[base + i] = n.raw_rate[i];
        out.screened_rate[base + i] = n.screened_rate[i];
        out.eps_nuc_rate[base + i] = n.eps_nuc_rate[i];
        out.eps_neu_rate[base + i] = n.eps_neu_rate[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::micro::micro::get_or_load_net;

    #[test]
    fn test_set_ionization_potentials_matches_elements() {
        let mut ip = [[0.0_f64; 30]; 30];
        set_ionization_potentials(&mut ip);
        assert_eq!(ip[0][0], 13.598);
        assert_eq!(ip[1][0], 24.587);
        assert_eq!(ip[1][1], 54.416);
        assert_eq!(ip[29][29], 1.0e35);
    }

    #[test]
    fn test_get_legacy_and_atm_pt_legacy_grey_and_kap() {
        let err = get_legacy("photosphere_tables").unwrap_err();
        let text = err.to_string();
        assert!(text.contains("tau_10_tables"));
        assert!(text.contains("atm_table = 'photosphere'"));
        assert!(get_legacy("unknown_opt")
            .unwrap_err()
            .to_string()
            .contains("Unknown value for atm_option: unknown_opt"));

        let mut model = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.controls.use_simple_es_for_kap = true;
        model.controls.atm_t_tau_errtol = 1.0e-6;
        model.controls.atm_t_tau_max_iters = 30;
        model.chem_id = vec![1];
        model.xa = vec![1.0, 1.0];
        model.abar = vec![1.0, 1.0];
        model.opacity = vec![0.34, 0.34];
        let l = 3.828e33;
        let r = 6.957e10;
        let m = 1.9884e33;
        let cgrav = 6.67430e-8;
        let teff = 5772.0;
        let out = get_atm_pt_legacy_grey_and_kap(
            &model,
            2.0 / 3.0,
            l,
            r,
            m,
            cgrav,
            false,
            teff,
        )
        .unwrap();
        assert!(out.kap > 0.0 && out.ln_t.is_finite() && out.ln_p.is_finite());
        assert!(out.dln_p_dln_r != 0.0);
    }

    #[test]
    fn test_do1_dj_rot_dt_eqn_residuals_and_partials() {
        let nz = 3;
        let mut model = StarModel::new(
            nz,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.aux.resize(nz, 1);
        model.dt = 100.0;
        for k in 0..nz {
            model.cgrav[k] = 6.67430e-8;
            model.m[k] = 1.9884e33;
            model.dm[k] = 1.0e32;
            model.dm_bar[k] = 1.0e32;
            model.aux.r_start[k] = 1.0e10;
            model.j_rot[k] = 1.2e16;
            model.aux.extra_jdot[k] = 1.0e11;
        }
        let nvar = model.layout.nvar_hydro + 1;
        let mut sys = HenyeySystem::new(nz, nvar, vec![1.0; nz * nvar]);
        let f0 = AutoDiffRealStarOrder1::independent(1.0e44, I33_JROT_00);
        let f1 = AutoDiffRealStarOrder1::independent(0.5e44, I33_JROT_00);
        let f2 = AutoDiffRealStarOrder1::constant(0.0);
        let j_flux = [f0, f1, f2];
        let j_rot_start = [1.0e16; 3];
        let ctx = DjRotDtContext {
            i_dj_rot_dt: model.layout.nvar_hydro,
            i_j_rot: model.layout.nvar_hydro,
            j_flux: &j_flux,
            j_rot_start: &j_rot_start,
            total_abs_angular_momentum: 1.0e49,
        };
        do1_dj_rot_dt_eqn(&model, 1, &mut sys, &ctx);
        let equ_val = sys.equ[nvar + ctx.i_dj_rot_dt];
        assert!(equ_val.is_finite() && equ_val != 0.0);
        // Check diagonal dblk and subdiagonal lblk got populated for `i_j_rot`.
        let blk_sz = nvar * nvar;
        let i_row = ctx.i_dj_rot_dt * nvar + ctx.i_j_rot;
        assert!(sys.dblk[blk_sz + i_row] != 0.0);
        assert!(sys.lblk[blk_sz + i_row] > 0.0);
    }

    #[test]
    fn test_solve_eos_given_ds_roundtrip_and_save_rates() {
        let mut model = StarModel::new(
            1,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.chem_id = vec![1];
        let out0 = spyres_eos::eos_dt_get(
            builtin_helm_table().unwrap(),
            1.0e-4,
            1.0e6,
            &model.chem_id,
            &[1.0],
            &model.eos_config,
        )
        .unwrap();
        let log_s = out0.res[I_LN_S] / LN10;
        let inv = solve_eos_given_ds(
            &model,
            &[1.0],
            -4.0,
            log_s,
            5.8,
            1.0e-11,
            1.0e-11,
        )
        .unwrap();
        assert!((inv.log10_result - 6.0).abs() < 1.0e-9);

        let net_info = get_or_load_net("basic.net", None).unwrap();
        let mut work = NetWorkState::new(&net_info);
        for i in 0..net_info.num_reactions {
            let fi = (i + 1) as f64;
            work.raw_rate[i] = 1.0e-3 * fi;
            work.screened_rate[i] = 1.1e-3 * fi;
            work.eps_nuc_rate[i] = 1.0e4 * fi;
            work.eps_neu_rate[i] = -1.0e2 * fi;
        }
        let mut saved = SavedZoneRates::new(2, net_info.num_reactions);
        save_rates(&net_info, &work, 1, &mut saved).unwrap();
        let base = net_info.num_reactions;
        assert_eq!(saved.raw_rate[base], work.raw_rate[0]);
        assert_eq!(saved.screened_rate[base], work.screened_rate[0]);
        assert_eq!(saved.eps_nuc_rate[base], work.eps_nuc_rate[0]);
        assert_eq!(saved.eps_neu_rate[base], work.eps_neu_rate[0]);
    }
}
