// SPDX-License-Identifier: GPL-3.0-or-later
//! Brunt-Väisälä composition gradient and buoyancy frequency (`do_brunt_b`,
//! `do_brunt_n2` in `star/private/brunt.f90`) and surface atmosphere boundary
//! conditions (`eval_surf_bc` in `star/private/hydro_vars.f90`).

use spyres_atm::{
    eval_irradiated, eval_t_tau_uniform, eval_t_tau_varying, eval_table,
    get_t_tau_base, get_table_alfa_beta, get_table_base, AtmEosCallbackResult,
    AtmError, AtmEvalOutput, AtmKapCallbackResult,
};
use spyres_const::{BOLTZ_SIGMA, CRAD, FOUR_PI, LN10};
use spyres_eos::{
    eos_dt_get_rho, EosConfig, HelmTable, I_ETA, I_LN_FREE_E, I_LN_PGAS,
};
use spyres_kap::get_kap_results;

use crate::controls::{
    AtmIrradiatedOpacity, AtmOption, AtmTTauOpacity, StarControls, StarError,
};
use crate::rsp::eos_kap::RspChemCache;
use crate::solver::progress::{fmt1, fmt2};
use crate::state::model::{StarModel, SurfPt};
use crate::state::star_ad::{
    StarAdOrder1, I_LND_00, I_LNR_00, I_LNT_00, I_L_00,
};

/// Evaluates the face-centered composition gradient term $B_k$ (`do_brunt_B`
/// in `star/private/brunt.f90:37-106,184-333`), stores `unsmoothed_brunt_B`,
/// and applies `threshold_smoothing` to `model.brunt_b`.
///
/// Uses the Brassard et al. (1991) finite-difference EOS formulation
/// (`do_brunt_B_MHM_form` / `get_brunt_B` in `brunt.f90:184-333`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if face EOS evaluation fails or
/// produces non-finite $B_k$ (`star/private/brunt.f90:258-331`), or fatal
/// [`StarError::InvalidInput`] when `stop_for_bad_nums` triggers on a bad
/// `brunt_B(k)` (`brunt.f90:327-330`).
pub fn do_brunt_b(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if model.aux.mixing.unsmoothed_brunt_b.len() != nz {
        model.aux.mixing.resize(nz);
    }
    if !model.controls.calculate_brunt_b {
        // `brunt.f90:53-57`: set `brunt_B` and `unsmoothed_brunt_B` to NaN
        // (`set_nan` -> `SNAN_64 = 0x7FF0000000000001` in `utils_nan_dp.f90:33, 185`).
        spyres_utils::nan::set_nan_dp_1d(&mut model.brunt_b, None);
        spyres_utils::nan::set_nan_dp_1d(
            &mut model.aux.mixing.unsmoothed_brunt_b,
            None,
        );
        return Ok(());
    }
    // `star/private/brunt.f90:59-73`: `other_brunt` (default
    // `default_other_brunt`, `star/other/other_brunt.f90:30-39`, installed at
    // `star/private/init.f90`) replaces `do_brunt_B_MHM_form`.
    if model.controls.use_other_brunt {
        match model.aux.other_brunt.clone() {
            Some(hook) => hook.apply(model)?,
            None => crate::state::star_other_a::default_other_brunt(model)?,
        }
    } else {
        do_brunt_b_mhm_form(model)?;
    }

    // `brunt.f90:75-81`: save unsmoothed values only after the call above
    // succeeds (`if (ierr /= 0) return`); a bad value is a fatal
    // `mesa_error`.
    for k in 0..nz {
        let v = model.brunt_b[k];
        model.aux.mixing.unsmoothed_brunt_b[k] = v;
        if spyres_utils::is_bad(v) {
            return Err(StarError::InvalidInput(format!(
                "mesa_error in brunt: unsmoothed_brunt_B({}) = {v} \
                 (star/private/brunt.f90:77-80)",
                k + 1
            )));
        }
    }

    // `brunt.f90:83-84` (`smooth_brunt_B`, `:96-104`).
    let ns = model.controls.mix_wind.num_cells_for_smooth_brunt_b;
    if ns > 0 {
        let thresh = model.controls.mix_wind.threshold_for_smooth_brunt_b;
        let mut work = vec![0.0_f64; nz];
        crate::mix::mixing_state::threshold_smoothing(
            &mut model.brunt_b[..nz],
            thresh,
            ns,
            false,
            &mut work,
        );
    }
    // `brunt.f90:85-92`: `other_brunt_smoothing` (default
    // `null_other_brunt_smoothing`, a no-op).
    if model.controls.use_other_brunt_smoothing {
        if let Some(hook) = model.aux.other_brunt_smoothing.clone() {
            hook.apply(model)?;
        }
    }
    Ok(())
}

/// `do_brunt_B_MHM_form` (`star/private/brunt.f90:184-228`): `get_brunt_B` at
/// every face, with `brunt_B(1) = 0`.
fn do_brunt_b_mhm_form(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    model.brunt_b[0] = 0.0;

    let species = model.species;
    let use_mc = model.controls.use_mass_corrections;
    let eos_ctx = crate::micro::micro::EosZoneContext::new(&model.chem_id)?;

    for k in 1..nz {
        // `get_face_values` (`brunt.f90:207-217`).
        let rho_f = model.get_face_value(&model.rho, k);
        let t_f = model.get_face_value(&model.t, k);
        let chi_t_f = model.get_face_value(&model.chi_t, k);
        let chi_rho_f = model.get_face_value(&model.chi_rho, k);

        // `get_brunt_B` (`brunt.f90:254-260`).
        let log_t_face = spyres_math::log10(t_f);
        let log_rho_face = spyres_math::log10(rho_f);
        let prad_f = CRAD * t_f * t_f * t_f * t_f / 3.0;
        if spyres_utils::is_bad(log_t_face)
            || spyres_utils::is_bad(log_rho_face)
        {
            return Err(StarError::MicrophysicsError(format!(
                "get_brunt_B bad face logT/logRho at face {k}: \
                 logT={log_t_face}, logRho={log_rho_face}"
            )));
        }

        // `brunt.f90:282-296`: unconditional `eos_support::get_eos` calls on
        // `s% xa(:, k)` and `s% xa(:, k-1)` even when compositions match.
        let xa_00 = &model.xa[k * species..(k + 1) * species];
        let xa_m1 = &model.xa[(k - 1) * species..k * species];
        let out_00 = eos_ctx.eval_cell(
            0,
            xa_00,
            rho_f,
            log_rho_face,
            t_f,
            log_t_face,
            &model.eos_config,
        )?;
        let ln_p1 =
            spyres_math::log(prad_f + spyres_math::exp(out_00.res[I_LN_PGAS]));
        let out_m1 = eos_ctx.eval_cell(
            0,
            xa_m1,
            rho_f,
            log_rho_face,
            t_f,
            log_t_face,
            &model.eos_config,
        )?;
        let ln_p2 =
            spyres_math::log(prad_f + spyres_math::exp(out_m1.res[I_LN_PGAS]));

        let mut delta_lnp = model.ln_peos[k - 1] - model.ln_peos[k];
        if delta_lnp > -1.0e-50 {
            // Hydrostatic equilibrium fallback (`star/private/brunt.f90:299-304`).
            let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
            let p_point =
                alfa * model.peos[k] + (1.0 - alfa) * model.peos[k - 1];
            let dlnp_dm = -model.cgrav[k] * model.m[k]
                / (FOUR_PI * spyres_math::pow4(model.r[k]) * p_point);
            delta_lnp = dlnp_dm * model.dm_bar[k];
        }

        let mut b_k = (ln_p1 - ln_p2) / delta_lnp / chi_t_f;

        if use_mc {
            let delta_ln_mbar =
                spyres_math::log(model.aux.mass_correction[k - 1])
                    - spyres_math::log(model.aux.mass_correction[k]);
            b_k -= chi_rho_f * delta_ln_mbar / delta_lnp / chi_t_f;
        }

        // `star/private/brunt.f90:306, 311, 314-331`: store `brunt_B(k)`
        // before testing `is_bad_num(brunt_B(k))`.
        model.brunt_b[k] = b_k;
        if spyres_utils::is_bad(b_k) {
            if model.controls.stop_for_bad_nums {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "do_brunt_B_MHM_form",
                    format_args!("brunt_B({k}) = {b_k}"),
                ));
            }
            return Err(StarError::MicrophysicsError(format!(
                "bad num for brunt_B at face {k}: {b_k}"
            )));
        }
    }

    Ok(())
}

/// Evaluates the Brunt-Väisälä buoyancy frequency squared $N_k^2$ and its
/// compositional contribution $N_{\mu,k}^2$ at all faces (`do_brunt_N2` in
/// `star/private/brunt.f90:110-181`).
pub fn do_brunt_n2(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if !(model.controls.calculate_brunt_b && model.controls.calculate_brunt_n2)
    {
        // `brunt.f90:128-132`: set `brunt_N2` and composition term to NaN
        // (`set_nan` -> `SNAN_64 = 0x7FF0000000000001` in `utils_nan_dp.f90:33, 185`).
        spyres_utils::nan::set_nan_dp_1d(&mut model.brunt_n2, None);
        spyres_utils::nan::set_nan_dp_1d(
            &mut model.aux.brunt_n2_composition_term,
            None,
        );
        return Ok(());
    }
    model.brunt_n2.fill(0.0);
    model.aux.brunt_n2_composition_term.fill(0.0);

    let use_mc = model.controls.use_mass_corrections;
    let mut cell_fac = vec![0.0_f64; nz];
    for k in 0..nz {
        let mut v = (model.rho[k] / model.peos[k])
            * (model.chi_t[k] / model.chi_rho[k]);
        if use_mc {
            v *= model.aux.mass_correction[k];
        }
        cell_fac[k] = v;
    }
    // `get_face_values` (`star/private/star_utils.f90:2046-2060`).
    let mut face_fac = vec![0.0_f64; nz];
    face_fac[0] = cell_fac[0];
    for k in 1..nz {
        // `get_face_values` (`brunt.f90:144-145`).
        face_fac[k] = model.get_face_value(&cell_fac, k);
    }

    let min_mag = model.controls.mix_wind.min_magnitude_brunt_b;
    if model.aux.mixing.gradt_sub_grada.len() != nz {
        return Err(StarError::InvalidInput(String::from(
            "do_brunt_N2: gradT_sub_grada is unset (star/private/brunt.f90:139)",
        )));
    }
    for k in 0..nz {
        // `s% gradT_sub_grada(k)` (`brunt.f90:153-154`).
        let gradt_sub_grada = model.aux.mixing.gradt_sub_grada[k];
        if model.brunt_b[k].abs() < min_mag
            || model.gradt[k] == 0.0
            || !gradt_sub_grada.is_finite()
        {
            model.brunt_b[k] = 0.0;
            model.brunt_n2[k] = 0.0;
            model.aux.brunt_n2_composition_term[k] = 0.0;
            continue;
        }
        let f = spyres_math::pow2(model.grav[k]) * face_fac[k];
        if !f.is_finite() || !model.brunt_b[k].is_finite() {
            // `star/private/brunt.f90:161-168`: unconditional `mesa_error`.
            return Err(crate::solver::support::fatal_bad_num_error(
                "do_brunt_N2",
                format_args!(
                    "bad f = {f:e} or brunt_B = {:e} at face {} (star/private/brunt.f90:161-168)",
                    model.brunt_b[k],
                    k + 1
                ),
            ));
        }
        model.brunt_n2[k] = f * (model.brunt_b[k] - gradt_sub_grada);
        model.aux.brunt_n2_composition_term[k] = f * model.brunt_b[k];
    }

    let coeff = model.controls.mix_wind.brunt_n2_coefficient;
    if coeff != 1.0 {
        for k in 0..nz {
            model.brunt_n2[k] *= coeff;
            model.aux.brunt_n2_composition_term[k] *= coeff;
        }
    }
    Ok(())
}

/// `get_atm_tau_base` (`star/private/atm_support.f90:150-215`): the base
/// optical depth for the `atm_option` in `controls`. `do_star_job_controls_before`
/// stores it in `s% tau_base` before the model is loaded or built
/// (`star/job/run_star_support.f90:1546`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] for an unknown $T(\tau)$ relation
/// or atmosphere table.
/// Returns `tau_base` for the configured `atm_option`
/// (`get_atm_tau_base` in `star/private/atm_support.f90:150-215`).
///
/// # Errors
/// Returns [`StarError`] if the table/relation lookup fails.
pub fn get_atm_tau_base(controls: &StarControls) -> Result<f64, StarError> {
    match controls.atm_option {
        AtmOption::TTau => get_t_tau_base(controls.atm_t_tau_relation.id())
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "Call to atm_get_T_tau_base failed in get_atm_tau_base: {e}"
                ))
            }),
        AtmOption::Table => {
            let table_id =
                crate::inlist::populate::atm_table_id(&controls.atm_table)
                    .ok_or_else(|| {
                        StarError::MicrophysicsError(format!(
                    "Call to get_table_id failed in get_atm_tau_base: {:?}",
                    controls.atm_table
                ))
                    })?;
            get_table_base(table_id).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "Call to atm_get_table_base failed in get_atm_tau_base: {e}"
                ))
            })
        }
        // 'irradiated_grey' (`atm_support.f90:201-204`), and the default
        // branch every other option takes (`:205-209`).
        AtmOption::IrradiatedGrey
        | AtmOption::FixedTeff
        | AtmOption::FixedTsurf
        | AtmOption::FixedPsurf
        | AtmOption::FixedPsurfAndTsurf => Ok(2.0 / 3.0),
    }
}

/// Sets photosphere/effective temperature (`set_Teff` in
/// `star/private/hydro_vars.f90:370-385`) via [`eval_surf_bc`].
///
/// # Errors
/// Propagates any error from [`eval_surf_bc`].
pub fn set_teff(model: &mut StarModel) -> Result<(), StarError> {
    eval_surf_bc(model)
}

/// Evaluates the surface atmosphere boundary condition
/// $(P_{\mathrm{surf}}, T_{\mathrm{surf}})$ and its 3-cell stencil
/// [`StarAdOrder1`] partials (`get_surf_PT` in
/// `star/private/hydro_vars.f90:779-1030` and `get_atm_PT` in
/// `star/private/atm_support.f90:37-147`), as `set_Teff_info_for_eqns`
/// (`star/private/hydro_vars.f90:388-469`).
///
/// Upstream runs it from `PT_eqns_surf` on every evaluation of the equations
/// (`star/private/hydro_eqns.f90:838`, here
/// [`crate::hydro::eqns::assemble_henyey_system`]), from `set_Teff` for `RSP`
/// (`star/private/rsp.f90:317`), and, as `set_phot_info` with `get_atm_PT`,
/// before the `RSP2` remesh (`star/private/hydro_rsp2_support.f90:62-63`).
/// `set_vars` does not run it, so a `table` atmosphere switches
/// `s% tau_base` (`star/private/atm_support.f90:548-566`) only between
/// evaluations of the equations.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `use_other_surface_pt` is set
/// without an `other_surface_PT` hook installed (`hydro_vars.f90:435-440`),
/// the hook's own error, or
/// [`StarError::MicrophysicsError`] if atmosphere evaluation fails.
pub fn eval_surf_bc(model: &mut StarModel) -> Result<(), StarError> {
    if model.nz == 0 {
        return Ok(());
    }
    // `set_Teff_info_for_eqns` (`star/private/hydro_vars.f90:415-419`):
    // set `P_surf = Peos(1)` and `T_surf = T(1)` BEFORE `set_phot_info` reads
    // `T_surf`, then refresh `set_phot_info` after updating `T_surf`/`P_surf`
    // (`hydro_vars.f90:464-467`, #1848).
    model.p_surf = model.peos[0];
    model.t_surf = model.t[0];
    let teff = crate::io::report::set_phot_info(model);
    if model.controls.rsp_flag {
        // `hydro_vars.f90:421-433`: `RSP_flag` sets `T_surf = T(1)` and
        // `P_surf = Peos(1)` with zero atmosphere partials.
        model.surf_pt = SurfPt {
            ln_t: model.ln_t[0],
            ln_p: model.ln_peos[0],
            ..SurfPt::default()
        };
        model.ln_peos_surf_ad = StarAdOrder1::constant(model.ln_peos[0]);
        model.ln_t_surf_ad = StarAdOrder1::constant(model.ln_t[0]);
        return Ok(());
    }
    if model.controls.use_other_surface_pt {
        // `call s% other_surface_PT(s% id, skip_partials, ...)` in place of
        // `get_surf_PT` and the starspot tweak (`hydro_vars.f90:435-440`).
        // The surface equations call `set_Teff_info_for_eqns` with
        // `skip_partials = .false.` (`star/private/hydro_eqns.f90:834, 838`).
        let hook = model.aux.other_surface_pt.clone().ok_or_else(|| {
            StarError::InvalidInput(String::from(concat!(
                "use_other_surface_PT is set but no other_surface_PT hook ",
                "is installed (star/private/hydro_vars.f90:435-440)",
            )))
        })?;
        model.surf_pt = hook.eval(model, false)?;
    } else if model.controls.do_starspots {
        // `starspot_tweak_PT` before `get_surf_PT` and `starspot_restore_PT`
        // after it (`hydro_vars.f90:443-456`,
        // `star/private/starspots.f90:68-102`): the atmosphere sees the
        // unspotted surface luminosity `L(1)/alp` and its `Teff`. The
        // restore runs before the `ierr` check (`hydro_vars.f90:453-462`).
        let l_init = starspot_tweak_pt(model);
        let teff_spot = model.teff;
        let result = get_surf_pt(model, teff_spot);
        starspot_restore_pt(model, l_init);
        result?;
    } else {
        get_surf_pt(model, teff)?;
    }
    // `hydro_vars.f90:464-467`: update `T_surf`/`P_surf` diagnostics and call
    // `set_phot_info` again because `T_surf` may have changed (affects
    // `tau_factor < 1` photosphere interpolation in `get_phot_info`, #1848).
    model.t_surf = spyres_math::exp(model.surf_pt.ln_t);
    model.p_surf = spyres_math::exp(model.surf_pt.ln_p);
    set_surf_diagnostic_ad(model);
    crate::io::report::set_phot_info(model);
    Ok(())
}

/// `starspot_tweak_PT` (`star/private/starspots.f90:68-89`): sets the surface
/// `L(1)` to the unspotted ambient `L(1)/alp`, with
/// `alp = 1 - fspot + fspot*xspot^4`, and `s% Teff` from it. Returns
/// `L_init`, the surface-average `L(1)` (upstream's module variable).
fn starspot_tweak_pt(model: &mut StarModel) -> f64 {
    let alp = 1.0 - model.controls.fspot
        + model.controls.fspot * spyres_math::pow4(model.controls.xspot);
    let l_init = model.lum[0];
    model.lum[0] /= alp;
    model.teff = spyres_math::pow(
        model.lum[0] / (FOUR_PI * spyres_math::pow2(model.r[0]) * BOLTZ_SIGMA),
        0.25,
    );
    l_init
}

/// `starspot_restore_PT` (`star/private/starspots.f90:91-100`): restores
/// `s% Teff` from `L_init` and then `L(1) = L_init`.
fn starspot_restore_pt(model: &mut StarModel, l_init: f64) {
    model.teff = spyres_math::pow(
        l_init / (FOUR_PI * spyres_math::pow2(model.r[0]) * BOLTZ_SIGMA),
        0.25,
    );
    model.lum[0] = l_init;
}

/// Fills the diagnostic [`StarModel::ln_peos_surf_ad`] and
/// [`StarModel::ln_t_surf_ad`] from [`StarModel::surf_pt`], with the
/// `lnd`/`lnT` partials `dlnX_dlnkap*dlnkap_dlnd` from the cell-1 opacity
/// (`star/private/hydro_eqns.f90:922-928`). The surface equations do not read
/// these; they use `get_pt_bc_ad` in `hydro_eqns.rs`.
fn set_surf_diagnostic_ad(model: &mut StarModel) {
    let sp = model.surf_pt;
    let dlnkap_dlnd = model.d_opacity_dlnd[0] / model.opacity[0];
    let dlnkap_dlnt = model.d_opacity_dlnt[0] / model.opacity[0];
    let mut lnp = StarAdOrder1::constant(sp.ln_p);
    lnp.d1[I_LND_00] = sp.dlnp_dlnkap * dlnkap_dlnd;
    lnp.d1[I_LNT_00] = sp.dlnp_dlnkap * dlnkap_dlnt;
    lnp.d1[I_LNR_00] = sp.dlnp_dlnr;
    lnp.d1[I_L_00] = sp.dlnp_dl;
    let mut lnt = StarAdOrder1::constant(sp.ln_t);
    lnt.d1[I_LND_00] = sp.dlnt_dlnkap * dlnkap_dlnd;
    lnt.d1[I_LNT_00] = sp.dlnt_dlnkap * dlnkap_dlnt;
    lnt.d1[I_LNR_00] = sp.dlnt_dlnr;
    lnt.d1[I_L_00] = sp.dlnt_dl;
    model.ln_peos_surf_ad = lnp;
    model.ln_t_surf_ad = lnt;
}

/// `get_surf_PT` (`star/private/hydro_vars.f90:779-1030`) with `Teff = s% Teff`
/// as set by `set_Teff_info_for_eqns`, partials on, and `need_atm_Psurf` and
/// `need_atm_Tsurf` as the surface equations set them
/// (`star/private/hydro_eqns.f90:757-779`, both forced on with starspots,
/// `star/private/hydro_vars.f90:443-445`). Stores the result in
/// [`StarModel::surf_pt`].
///
/// # Errors
/// As [`get_surf_pt_args`].
pub fn get_surf_pt(model: &mut StarModel, teff: f64) -> Result<(), StarError> {
    // The solver always has an `equL` equation here (`do_equL`).
    let c = &model.controls;
    let need_p_surf = !(c.use_compression_outer_bc
        || c.use_zero_pgas_outer_bc
        || c.use_fixed_psurf_outer_bc
        || c.use_fixed_vsurf_outer_bc);
    let need_t_surf = !(c.rsp2_flag || c.use_rsp_l_eqn_outer_bc);
    let (need_p_surf, need_t_surf) = if c.do_starspots {
        (true, true)
    } else {
        (need_p_surf, need_t_surf)
    };
    let sp = get_surf_pt_args(model, teff, false, need_p_surf, need_t_surf)?;
    model.surf_pt = sp;
    check_surf_pt_outputs(model, &sp)
}

/// `get_surf_PT` (`star/private/hydro_vars.f90:779-1030`) for the given
/// `skip_partials`, `need_atm_Psurf` and `need_atm_Tsurf`, with `Teff` the
/// caller's `s% Teff` (`:821`). Returns the surface values and partials;
/// the bad-output check at `:1018-1027` is [`check_surf_pt_outputs`].
///
/// Partials start at zero (`:823-825`); with `skip_partials` an atmosphere
/// routine may leave them so.
///
/// # Errors
/// `mesa_error` for a bad `tau_surf` (`:828-834`), and the [`get_atm_pt`]
/// error after upstream's `report_ierr` lines (`:967-977`). The `fixed_*`
/// atmospheres are evaluated here (`:862-950`) with the `Pextra` term
/// (`:988-1013`); for `'fixed_Psurf'` an `L_surf < 0` fails. The deprecated
/// `atm_option` values cannot be set (they stop in `get_legacy`,
/// `star/private/atm_support.f90:891-998`).
pub fn get_surf_pt_args(
    model: &mut StarModel,
    teff: f64,
    skip_partials: bool,
    need_atm_psurf: bool,
    need_atm_tsurf: bool,
) -> Result<SurfPt, StarError> {
    // `L_surf = s% L(1)`, `R_surf = s% r(1)` and `s% m(1)`, unclamped
    // (`star/private/hydro_vars.f90:817-821, 962-966`).
    let l_surf = model.lum[0];
    let r_surf = model.r[0];
    let m_surf = model.m[0];
    let cgrav = model.cgrav[0];
    let tau_surf = model.controls.tau_factor * model.tau_base;
    // `mesa_error('bad tau_surf in get_surf_PT')` whatever
    // `stop_for_bad_nums` is (`star/private/hydro_vars.f90:828-834`).
    if spyres_utils::is_bad(tau_surf) {
        println!("{}", fmt1("s% tau_factor", &[model.controls.tau_factor]));
        println!("{}", fmt1("s% tau_base", &[model.tau_base]));
        println!("{}", fmt1("tau_surf", &[tau_surf]));
        return Err(StarError::InvalidInput(format!(
            "mesa_error: bad tau_surf in get_surf_PT: tau_factor={}, \
             tau_base={}, tau_surf={tau_surf} \
             (star/private/hydro_vars.f90:828-834)",
            model.controls.tau_factor, model.tau_base
        )));
    }

    if !(need_atm_psurf || need_atm_tsurf) {
        // Special-case boundary condition (`hydro_vars.f90:839-853`): the
        // start-of-step cell-1 values, with zero partials.
        let mut ln_p = model.ln_peos_start[0];
        if spyres_utils::is_bad(ln_p) {
            ln_p = 0.0;
        }
        let t_surf = model.aux.t_start[0];
        return Ok(SurfPt {
            ln_t: spyres_math::log(t_surf),
            ln_p,
            ..SurfPt::default()
        });
    }

    // The trivial `fixed_*` atmospheres first, then everything else
    // through `get_atm_PT` (`star/private/hydro_vars.f90:862-987`).
    let atm_option = model.controls.atm_option;
    let mut sp = if atm_option.is_fixed() {
        fixed_atm_surf_pt(
            model,
            atm_option,
            tau_surf,
            l_surf,
            r_surf,
            skip_partials,
        )?
    } else {
        get_atm_pt(
            model,
            tau_surf,
            l_surf,
            r_surf,
            m_surf,
            cgrav,
            skip_partials,
            teff,
        )
        .inspect_err(|_| {
            if model.controls.output.report_ierr {
                println!("{}", fmt1("tau_surf", &[tau_surf]));
                println!("{}", fmt1("L_surf", &[l_surf]));
                println!("{}", fmt1("R_surf", &[r_surf]));
                println!("{}", fmt1("Teff", &[teff]));
                println!("{}", fmt1("s% m(1)", &[m_surf]));
                println!("{}", fmt1("s% cgrav(1)", &[cgrav]));
                println!(" failed in get_atm_PT");
            }
        })?
    };
    // `if using fixed surface, calculate Pextra`
    // (`star/private/hydro_vars.f90:988-1013`).
    if atm_option.is_fixed() && model.controls.pextra_factor != 0.0 {
        let kap_surf = model.opacity[0];
        let p_surf_atm = spyres_math::exp(sp.ln_p);
        let pextra = model.controls.pextra_factor
            * (kap_surf / tau_surf)
            * (l_surf / m_surf)
            / (6.0 * spyres_const::PI * spyres_const::CLIGHT * cgrav);
        let p_surf = p_surf_atm + pextra;
        if p_surf < 1e-50 {
            sp.ln_p = -50.0 * LN10;
            if !skip_partials {
                sp.dlnp_dl = 0.0;
                sp.dlnp_dlnr = 0.0;
                sp.dlnp_dlnm = 0.0;
                sp.dlnp_dlnkap = 0.0;
            }
        } else {
            sp.ln_p = spyres_math::log(p_surf);
            if !skip_partials {
                sp.dlnp_dl = sp.dlnp_dl * p_surf_atm / p_surf;
                sp.dlnp_dlnr = sp.dlnp_dlnr * p_surf_atm / p_surf;
                sp.dlnp_dlnm = sp.dlnp_dlnm * p_surf_atm / p_surf;
                sp.dlnp_dlnkap = sp.dlnp_dlnkap * p_surf_atm / p_surf;
            }
        }
    }
    Ok(sp)
}

/// The output check of `get_surf_PT`
/// (`star/private/hydro_vars.f90:1018-1027`): a bad `lnT_surf` or
/// `lnP_surf` sets `retry_message` if it is empty, writes the values and
/// `atm_option`, and fails (a `mesa_error` with `stop_for_bad_nums`).
///
/// # Errors
/// [`StarError::MicrophysicsError`] for bad outputs, the fatal bad-number
/// error with `stop_for_bad_nums`.
pub fn check_surf_pt_outputs(
    model: &mut StarModel,
    sp: &SurfPt,
) -> Result<(), StarError> {
    if !(spyres_utils::is_bad(sp.ln_t) || spyres_utils::is_bad(sp.ln_p)) {
        return Ok(());
    }
    if model.retry_message.trim_end().is_empty() {
        model.retry_message = String::from("bad logT surf or logP surf");
    }
    println!("{}", fmt1("bad outputs in get_surf_PT", &[]));
    println!("{}", fmt1("lnT_surf", &[sp.ln_t]));
    println!("{}", fmt1("lnP_surf", &[sp.ln_p]));
    let atm_option = model.controls.atm_option.as_str();
    println!(" atm_option = {atm_option}");
    let msg = format!(
        "bad surf PT in get_surf_PT: lnT={}, lnP={}",
        sp.ln_t, sp.ln_p
    );
    if model.controls.stop_for_bad_nums {
        return Err(crate::solver::support::fatal_bad_num_error(
            "get_surf_PT",
            msg,
        ));
    }
    Err(StarError::MicrophysicsError(msg))
}

/// `get_atm_PT` (`star/private/atm_support.f90:37-108`): the surface
/// $(\ln T, \ln P)$ and partials of the atmosphere `atm_option` selects, at
/// `tau_surf`, `L`, `R`, `M`, `cgrav` and `Teff`.
///
/// # Errors
/// A bad `tau_surf` writes it and returns `ierr = -1` (`:62-67`); otherwise
/// the error of `get_T_tau`, `get_table` or `get_irradiated`.
#[allow(clippy::too_many_arguments)]
pub fn get_atm_pt(
    model: &mut StarModel,
    tau_surf: f64,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    skip_partials: bool,
    teff: f64,
) -> Result<SurfPt, StarError> {
    if spyres_utils::is_bad(tau_surf) {
        println!(
            " tau_surf{}",
            spyres_mtx::fortran_io::list_directed_real(tau_surf)
        );
        return Err(StarError::MicrophysicsError(format!(
            "get_atm_PT: bad tau_surf {tau_surf} \
             (star/private/atm_support.f90:62-67)"
        )));
    }
    match model.controls.atm_option {
        AtmOption::TTau => eval_grey_t_tau_surf(
            model,
            tau_surf,
            l,
            r,
            m,
            cgrav,
            skip_partials,
            teff,
        ),
        AtmOption::Table => {
            get_table(model, skip_partials, l, r, m, cgrav, teff)
        }
        AtmOption::IrradiatedGrey => {
            eval_irradiated_surf(model, skip_partials, l, r, m, cgrav)
        }
        // `case default: call get_legacy`, which writes 'Unknown value for
        // atm_option' and stops (`star/private/atm_support.f90:96-102,
        // 984-994`).
        AtmOption::FixedTeff
        | AtmOption::FixedTsurf
        | AtmOption::FixedPsurf
        | AtmOption::FixedPsurfAndTsurf => {
            println!(
                " Unknown value for atm_option: {}",
                model.controls.atm_option.as_str()
            );
            Err(StarError::InvalidInput(String::from(
                "mesa_error: Please amend your inlist file to correct this \
                 problem (get_legacy, star/private/atm_support.f90:984-994)",
            )))
        }
    }
}

/// The trivial-atmosphere branches of `get_surf_PT`
/// (`star/private/hydro_vars.f90:862-950`), with every partial zero except
/// `dlnT_dlnR` and `dlnT_dL` of `'fixed_Psurf'` at `R_surf > 0`. As upstream,
/// `'fixed_Teff'` and `'fixed_Tsurf'` store `Radiation_Pressure(T_surf)`,
/// a pressure, as `lnP_surf` (`:875, 892`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] for `'fixed_Psurf'` with
/// `L_surf < 0` (retry message `'L_surf < 0'`, `:902-910`); with
/// `stop_for_bad_nums` that is a stop.
fn fixed_atm_surf_pt(
    model: &mut StarModel,
    atm_option: AtmOption,
    tau_surf: f64,
    l_surf: f64,
    r_surf: f64,
    skip_partials: bool,
) -> Result<SurfPt, StarError> {
    use spyres_math::{log, pow, safe_log};
    let misc = &model.controls.misc;
    let mut sp = SurfPt::default();
    match atm_option {
        AtmOption::FixedTeff => {
            let teff = misc.atm_fixed_teff;
            let teff4 = teff * teff * teff * teff;
            let t_surf = pow(3.0 / 4.0 * teff4 * (tau_surf + 2.0 / 3.0), 0.25);
            sp.ln_t = log(t_surf);
            sp.ln_p = spyres_eos::radiation_pressure(t_surf);
        }
        AtmOption::FixedTsurf => {
            let t_surf = misc.atm_fixed_tsurf;
            sp.ln_t = log(t_surf);
            sp.ln_p = spyres_eos::radiation_pressure(t_surf);
        }
        AtmOption::FixedPsurf => {
            if l_surf < 0.0 {
                model.retry_message = String::from("L_surf < 0");
                let msg = format!(
                    "get_surf_PT: L_surf <= 0 (model {}, L_surf = {l_surf})",
                    model.model_number
                );
                if model.controls.stop_for_bad_nums {
                    return Err(crate::solver::support::fatal_bad_num_error(
                        "get_surf_PT",
                        msg,
                    ));
                }
                return Err(StarError::MicrophysicsError(msg));
            }
            let misc = &model.controls.misc;
            sp.ln_p = safe_log(misc.atm_fixed_psurf);
            if r_surf <= 0.0 {
                sp.ln_t = 0.0;
            } else {
                let teff = pow(
                    l_surf
                        / (4.0
                            * spyres_const::PI
                            * r_surf
                            * r_surf
                            * BOLTZ_SIGMA),
                    0.25,
                );
                let t_surf4 =
                    3e0 / 4e0 * pow(teff, 4.0) * (tau_surf + 2.0 / 3.0);
                let t_surf = pow(t_surf4, 0.25);
                sp.ln_t = log(t_surf);
                if !skip_partials {
                    sp.dlnt_dlnr = -0.5;
                    sp.dlnt_dl = 1.0 / (4.0 * l_surf);
                }
            }
        }
        AtmOption::FixedPsurfAndTsurf => {
            sp.ln_p = safe_log(misc.atm_fixed_psurf);
            sp.ln_t = log(misc.atm_fixed_tsurf);
        }
        AtmOption::TTau | AtmOption::Table | AtmOption::IrradiatedGrey => {
            return Err(StarError::InvalidInput(String::from(
                "fixed_atm_surf_pt: atm_option is not a fixed_* option",
            )));
        }
    }
    Ok(sp)
}

/// `get_table` (`star/private/atm_support.f90:430-689`): blends the
/// tabulated atmosphere (weight `beta`) with the off-table `T_tau`
/// atmosphere at `tau = s% tau_base` (weight `alfa`), resetting `s% tau_base`
/// to the `T_tau` base when completely off the table and back to the table
/// base otherwise.
///
/// When `alfa /= 0.0`, `atm_off_table_option` selects `'T_tau'` (fall back to
/// `get_T_tau`) or `''` (fail loudly because off-table interpolation is
/// disallowed; `star/private/atm_support.f90:604-650`). When `alfa == 0.0`,
/// `atm_off_table_option` is not checked.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `tau_factor /= 1`
/// (`atm_support.f90:491-494`, a `mesa_error` upstream), when `alfa /= 0` with
/// `atm_off_table_option == ""` (`atm_support.f90:623-627`, upstream
/// `mesa_error` + `stop`; non-retriable so evolution aborts immediately), or
/// when `alfa /= 0` with an unrecognized `atm_off_table_option`
/// (`atm_support.f90:629-633`), and [`StarError::MicrophysicsError`] for
/// `L < 0` or a failing table or `T_tau` evaluation.
pub fn get_table(
    model: &mut StarModel,
    skip_partials: bool,
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    teff: f64,
) -> Result<SurfPt, StarError> {
    if model.controls.tau_factor != 1.0 {
        return Err(StarError::InvalidInput(String::from(
            "Cannot use atm_option == 'table' with tau_factor /= 1",
        )));
    }
    let z = model.z_mass[0];
    if l < 0.0 {
        return Err(StarError::MicrophysicsError(String::from(
            "atm get_table: L < 0",
        )));
    }
    let table_id =
        crate::inlist::populate::atm_table_id(&model.controls.atm_table)
            .ok_or_else(|| {
                StarError::MicrophysicsError(format!(
                    "get_table_id failed in get_table: {:?}",
                    model.controls.atm_table
                ))
            })?;
    let (alfa, beta) = get_table_alfa_beta(l, teff, r, m, cgrav, table_id)
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "Call to atm_get_table_alfa_beta failed in get_table: {e}"
            ))
        })?;
    // `atm_support.f90:531-566`.
    let tau_base = if beta == 0.0 {
        get_t_tau_base(model.controls.atm_t_tau_relation.id()).map_err(|e| {
            StarError::MicrophysicsError(format!(
                "Call to atm_get_T_tau_base failed in get_table: {e}"
            ))
        })?
    } else {
        get_table_base(table_id).map_err(|e| {
            StarError::MicrophysicsError(format!(
                "Call to atm_get_table_base failed in get_table: {e}"
            ))
        })?
    };
    if model.tau_base != tau_base {
        model.tau_base = tau_base;
    }
    // `atm_support.f90:571-600`.
    let b = if beta == 0.0 {
        SurfPt::default()
    } else {
        let out = eval_table(l, r, m, cgrav, table_id, z, skip_partials, teff)
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "Call to atm_eval_table failed in get_table: {e}"
                ))
            })?;
        surf_pt_from_atm(&out)
    };
    // `atm_support.f90:604-650`: `select case (s% atm_off_table_option)`.
    let a = if alfa == 0.0 {
        SurfPt::default()
    } else {
        match model.controls.atm_off_table_option.trim_end() {
            "T_tau" => {
                let tau = model.tau_base;
                eval_grey_t_tau_surf(
                    model,
                    tau,
                    l,
                    r,
                    m,
                    cgrav,
                    skip_partials,
                    teff,
                )?
            }
            "" => {
                // `atm_support.f90:623-627` calls `mesa_error` + `stop` rather
                // than returning an `ierr` retry. `StarError::MicrophysicsError`
                // has `is_retriable() == true` (`job_controls.rs:195-200`) and
                // `Terminated` breaks `star_evolve` as a normal stop
                // (`evolve.rs:2160`), whereas `InvalidInput` is non-retriable
                // (`evolve.rs:722`) and immediately aborts evolution loudly.
                return Err(StarError::InvalidInput(String::from(
                    "Attempt to interpolate outside atmosphere table with empty atm_off_table_option (star/private/atm_support.f90:623-627)",
                )));
            }
            other => {
                return Err(StarError::InvalidInput(format!(
                    "Unknown value for atm_off_table_option: '{other}' (star/private/atm_support.f90:629-633)"
                )));
            }
        }
    };
    // `atm_support.f90:654-668`: values and raw partials blended separately;
    // with `skip_partials` the partials are not set.
    let ln_t = alfa * a.ln_t + beta * b.ln_t;
    let ln_p = alfa * a.ln_p + beta * b.ln_p;
    if skip_partials {
        return Ok(SurfPt {
            ln_t,
            ln_p,
            ..SurfPt::default()
        });
    }
    Ok(SurfPt {
        ln_t,
        ln_p,
        dlnt_dl: alfa * a.dlnt_dl + beta * b.dlnt_dl,
        dlnt_dlnr: alfa * a.dlnt_dlnr + beta * b.dlnt_dlnr,
        dlnt_dlnm: alfa * a.dlnt_dlnm + beta * b.dlnt_dlnm,
        dlnt_dlnkap: alfa * a.dlnt_dlnkap + beta * b.dlnt_dlnkap,
        dlnp_dl: alfa * a.dlnp_dl + beta * b.dlnp_dl,
        dlnp_dlnr: alfa * a.dlnp_dlnr + beta * b.dlnp_dlnr,
        dlnp_dlnm: alfa * a.dlnp_dlnm + beta * b.dlnp_dlnm,
        dlnp_dlnkap: alfa * a.dlnp_dlnkap + beta * b.dlnp_dlnkap,
    })
}

/// The `lnT`/`lnP` outputs and raw partials of an `atm_lib` evaluation.
fn surf_pt_from_atm(o: &AtmEvalOutput) -> SurfPt {
    SurfPt {
        ln_t: o.ln_t,
        dlnt_dl: o.dln_t_dl,
        dlnt_dlnr: o.dln_t_dln_r,
        dlnt_dlnm: o.dln_t_dln_m,
        dlnt_dlnkap: o.dln_t_dln_kap,
        ln_p: o.ln_p,
        dlnp_dl: o.dln_p_dl,
        dlnp_dlnr: o.dln_p_dln_r,
        dlnp_dlnm: o.dln_p_dln_m,
        dlnp_dlnkap: o.dln_p_dln_kap,
    }
}

/// `s% opacity_start(1)`, saved by `save_start_values` before the solve.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if it was never saved. Upstream saves
/// `opacity_start(k) = opacity(k)` at `struct_burn_mix.f90:328` before the
/// solver iterates (the `-1d99` sentinel from `star_utils.f90:1579` is only
/// the pre-save value), so a nonpositive or non-finite value here means
/// SPYRES's step-start bookkeeping did not run.
fn opacity_start_1(model: &StarModel) -> Result<f64, StarError> {
    let kap = model.aux.opacity_start_surf;
    if kap > 0.0 && kap.is_finite() {
        Ok(kap)
    } else {
        Err(StarError::InvalidInput(format!(
            "atmosphere kap guess: opacity_start(1) = {kap} was not saved before solver iterations (upstream saves it at struct_burn_mix.f90:328; read at atm_support.f90:301-306, 769-773)"
        )))
    }
}

/// Composition for the atmosphere's EOS and opacity callbacks.
///
/// Upstream's `eos_proc` and `kap_proc` read the current `s% xa(:,1)`, but
/// the density guess uses the cell value `s% abar(1)`
/// (`star/private/atm_support.f90:1211-1213`), the value the last `set_vars`
/// stored, which differs from the mean of the current `xa` when `xa` changed
/// since, as in `relax_composition`'s `adjust_model`
/// (`star/private/relax.f90:4064-4066`). `kap_proc` passes `s% zbar(1)` to
/// `get_kap` (`atm_support.f90:1262-1263`), but `get_kap` uses that argument
/// only on its OP-mono paths (`star/private/kap_support.f90:394, 400, 439`),
/// which are not ported; the standard path calls `kap_get` without it
/// (`star/private/kap_support.f90:488-493`), and `kap_get` recomputes `zbar`
/// from `xa` (`kap/public/kap_lib.f90:207-209`). So the opacity sees the
/// `zbar` of the current `xa`, as [`RspChemCache::from_model_zone0`] sets it.
fn atm_callback_chem(model: &StarModel) -> Result<RspChemCache, StarError> {
    let mut chem = RspChemCache::from_model_zone0(model)?;
    chem.abar = model.abar[0];
    Ok(chem)
}

/// Atmosphere EOS inversion callback matching `eos_proc` in `star/private/atm_support.f90:1176-1237`.
///
/// # Errors
/// Returns [`AtmError`] if density inversion fails.
pub fn atm_eos_proc(
    ht: &HelmTable,
    chem: &RspChemCache,
    eos_config: &EosConfig,
    ln_p: f64,
    ln_t: f64,
    context: &'static str,
) -> Result<AtmEosCallbackResult, AtmError> {
    let t = spyres_math::exp(ln_t);
    let p = spyres_math::exp(ln_p);
    // `Prad = radiation_pressure(T)` (`star/private/atm_support.f90:1208-1209`,
    // `atm_support.o`: `maxsd .LC34(%rip), %xmm1` with `src = 1e-99`).
    let prad = CRAD * t * t * t * t / 3.0;
    // MESA 26.4.1 object __atm_support_MOD_eos_proc+0x16e: operand order per `maxsd`/`minsd` (#1301).
    let pgas = spyres_math::f_max_mesa(p - prad, 1.0e-99);
    // `star/private/atm_support.f90:1211-1219`: unclamped ideal density
    // guess passed directly to `log10(rho)` (`#857`).
    let (rho_guess, _energy) =
        spyres_eos::eos_gamma_pt_get_rho_energy(chem.abar, p, t, 5.0 / 3.0);
    let inv = eos_dt_get_rho(
        ht,
        &chem.chem_id,
        &chem.xa,
        ln_t / LN10,
        I_LN_PGAS as isize,
        // `solve_eos_given_PgasT` passes `logPgas*ln10` with
        // `logPgas = log10(Pgas)` (`star/private/atm_support.f90:1221-1225`,
        // `star/private/eos_support.f90:340-346`).
        spyres_math::log10(pgas) * LN10,
        spyres_math::log10(rho_guess),
        1.0e-11,
        1.0e-11 * LN10,
        100,
        eos_config,
    )
    .map_err(|e| AtmError::CallbackError {
        context,
        detail: e.to_string(),
    })?;
    Ok(AtmEosCallbackResult {
        ln_rho: inv.log10_result * LN10,
        res: inv.eos.res,
        dres_dln_rho: inv.eos.d_dlnd,
        dres_dln_t: inv.eos.d_dln_t,
    })
}

/// The installed `other_kap_get` routine and the star it is called for,
/// which the FGONG `build_atm` opacity path (`crate::pulse::fgong`) uses in
/// place of `kap_get` when `use_other_kap` is set (`get_kap` with `k = 0`,
/// `star/private/atm_support.f90:1262-1266`,
/// `star/private/kap_support.f90:481-487`). [`atm_kap_proc`] reads the hook
/// from the model itself.
#[derive(Clone, Copy)]
pub struct AtmOtherKap<'a> {
    /// `s% other_kap_get`.
    pub hook: &'a crate::micro::other_hooks::OtherKapGetHandle,
    /// The star whose surface cell the atmosphere sits on.
    pub model: &'a StarModel,
}

impl std::fmt::Debug for AtmOtherKap<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AtmOtherKap(..)")
    }
}

impl<'a> AtmOtherKap<'a> {
    /// The hook for the FGONG `build_atm` path: `None` unless
    /// `use_other_kap` is set and a hook is installed. With `use_other_kap`
    /// and no hook, that path fails at the opacity call, as upstream's
    /// `null_other_kap_get` does (`star/other/other_kap.f90:70-71`), so the
    /// paths that never reach it (`use_simple_es_for_kap`, `'fixed'`) run.
    #[must_use]
    pub fn for_model(model: &'a StarModel) -> Option<Self> {
        if !model.controls.use_other_kap {
            return None;
        }
        model
            .aux
            .other_kap_get
            .as_ref()
            .map(|hook| Self { hook, model })
    }

    /// `call s% other_kap_get(s% id, 0, ...)` with the surface composition
    /// `s% xa(:,1)` and the EOS results of the atmosphere point
    /// (`star/private/kap_support.f90:481-487`).
    ///
    /// # Errors
    /// The hook's error, as [`AtmError::CallbackError`].
    pub fn get(
        &self,
        chem_id: &[usize],
        xa: &[f64],
        log_rho: f64,
        log_t: f64,
        eos_res: &AtmEosCallbackResult,
        context: &'static str,
    ) -> Result<(f64, f64, f64), AtmError> {
        let args = crate::micro::other_hooks::OtherKapGetArgs {
            model: self.model,
            k: 0,
            kap_config: &self.model.kap_config,
            chem_id,
            xa,
            log10_rho: log_rho,
            log10_t: log_t,
            lnfree_e: eos_res.res[I_LN_FREE_E],
            d_lnfree_e_dlnrho: eos_res.dres_dln_rho[I_LN_FREE_E],
            d_lnfree_e_dlnt: eos_res.dres_dln_t[I_LN_FREE_E],
            eta: eos_res.res[I_ETA],
            d_eta_dlnrho: eos_res.dres_dln_rho[I_ETA],
            d_eta_dlnt: eos_res.dres_dln_t[I_ETA],
        };
        let out = self.hook.0.other_kap_get(&args).map_err(|e| {
            AtmError::CallbackError {
                context,
                detail: e.to_string(),
            }
        })?;
        Ok((out.kap, out.dlnkap_dlnrho, out.dlnkap_dlnt))
    }
}

/// Atmosphere opacity callback, `kap_proc` (`star/private/atm_support.f90:
/// 1240-1287`): `get_kap` at `k = 0` on the outer cell's `s% xa(:,1)` and
/// `s% zbar(1)` (`star/private/kap_support.f90:204-524`), then the
/// `kap <= 0 .or. is_bad(kap)` check (`:1275-1283`). Unlike
/// `do_kap_for_cell`, upstream applies no `opacity_factor`, `opacity_max`
/// or `opacity_min` here (`star/private/micro.f90:622-652` is the cell path
/// only).
///
/// # Errors
/// Returns [`AtmError`] for an `ierr` of `get_kap` or a bad opacity.
pub fn atm_kap_proc(
    model: &StarModel,
    chem: &RspChemCache,
    ln_rho: f64,
    ln_t: f64,
    eos_res: &AtmEosCallbackResult,
    context: &'static str,
) -> Result<AtmKapCallbackResult, AtmError> {
    let log_rho = ln_rho / LN10;
    let log_t = ln_t / LN10;
    let (_, kap, dlnkap_dln_rho, dlnkap_dln_t) = get_kap_point(
        model,
        0,
        model.zbar[0],
        model.cell_xa(0),
        chem,
        log_rho,
        log_t,
        [
            eos_res.res[I_LN_FREE_E],
            eos_res.dres_dln_rho[I_LN_FREE_E],
            eos_res.dres_dln_t[I_LN_FREE_E],
        ],
        [
            eos_res.res[I_ETA],
            eos_res.dres_dln_rho[I_ETA],
            eos_res.dres_dln_t[I_ETA],
        ],
    )
    .map_err(|e| AtmError::CallbackError {
        context,
        detail: format!("Call to get_kap failed in kap_proc: {e}"),
    })?;
    if kap <= 0.0 || spyres_utils::is_bad(kap) {
        return Err(AtmError::CallbackError {
            context,
            detail: format!(
                "bad kap {kap} at logRho={log_rho}, logT={log_t} \
                 (star/private/atm_support.f90:1275-1283)"
            ),
        });
    }
    Ok(AtmKapCallbackResult {
        kap,
        dlnkap_dln_rho,
        dlnkap_dln_t,
    })
}

/// `get_kap(s, k, zbar, xa, logRho, logT, lnfree_e, ..., eta, ...)`
/// (`star/private/kap_support.f90:204-524`) for one point, with `k` in
/// upstream numbering (`0` for the atmosphere, `atm_support.f90:1262`).
/// Returns `(kap_fracs, kap, dlnkap_dlnRho, dlnkap_dlnT)`; `kap_fracs` is
/// `None` on the two returns that leave the `intent(out)` array unassigned
/// (`use_simple_es_for_kap`, `:302-307`, and a pure OP mono opacity,
/// `:466-468`). The OP mono part takes the `zbar` argument; `kap_get`
/// recomputes `zbar` from `xa` (`kap/public/kap_lib.f90:207-209`), which
/// `chem` holds. `lnfree_e` and `eta` are `[value, d/dlnRho, d/dlnT]`.
///
/// # Errors
/// The `ierr` returns of `get_kap` and its callees.
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_kap_point(
    model: &StarModel,
    k: usize,
    zbar: f64,
    xa: &[f64],
    chem: &RspChemCache,
    log_rho: f64,
    log_t: f64,
    lnfree_e: [f64; 3],
    eta: [f64; 3],
) -> Result<(Option<[f64; spyres_kap::NUM_KAP_FRACS]>, f64, f64, f64), StarError>
{
    use crate::micro::op_mono::{self as om, OpMonoKap};
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    // `star/private/kap_support.f90:274-288`: `xc`, `xn`, `xo`, `xne` with `eps = 1d-6`.
    let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
    // `get_XYZ` (`star/private/star_utils.f90:2029-2043`).
    let (mut xh, mut xhe) = (0.0, 0.0);
    for (&cid, &xj) in model.chem_id.iter().zip(xa.iter()) {
        let Some(n) = catalog.get_by_id(cid) else {
            continue;
        };
        match n.z {
            6 => xc += xj,
            7 => xn += xj,
            8 => xo += xj,
            10 => xne += xj,
            _ => {}
        }
        if n.z == 1 && (n.z_plus_n == 1 || n.z_plus_n == 2) {
            xh += xj;
        } else if n.z == 2 && (n.z_plus_n == 3 || n.z_plus_n == 4) {
            xhe += xj;
        }
    }
    const EPS: f64 = 1.0e-6;
    if [xc, xn, xo, xne]
        .iter()
        .any(|v| !(-EPS..=1.0 + EPS).contains(v))
    {
        return Err(StarError::MicrophysicsError(format!(
            "get_kap: bad mass fraction at k = {k} (xc={xc}, xn={xn}, \
             xo={xo}, xne={xne}; star/private/kap_support.f90:276-288)"
        )));
    }
    use spyres_autodiff::{f_max_mesa, f_min_mesa};
    let xh = f_min_mesa(f_max_mesa(xh, 0.0), 1.0);
    let xhe = f_min_mesa(f_max_mesa(xhe, 0.0), 1.0);
    let z = f_min_mesa(f_max_mesa(1.0 - (xh + xhe), 0.0), 1.0);
    if xh < 0.0 || xhe < 0.0 || z < 0.0 {
        return Err(StarError::MicrophysicsError(format!(
            "get_kap: negative mass fraction at k = {k} (xh={xh}, xhe={xhe}, \
             Z={z}; star/private/kap_support.f90:290-300)"
        )));
    }
    // `star/private/kap_support.f90:302-307`.
    if model.controls.use_simple_es_for_kap {
        return Ok((None, 0.2 * (1.0 + xh), 0.0, 0.0));
    }
    // `star/private/kap_support.f90:309-466`: the OP mono part, `'mombarg'` giving
    // `beta = 0` at `k < 2`.
    let op_mono = &model.controls.op_mono;
    let active = om::op_mono_may_be_active(op_mono);
    // `s% op_mono_factors`, filled by the cell opacities of the same
    // `set_vars` before the surface boundary condition
    // (`crate::micro::other_hooks::op_mono_factors`).
    let factors = if op_mono.is_hu() && active {
        match &model.aux.op_mono_factors {
            Some(f) if f.chem_id == model.chem_id => f.factors.clone(),
            _ => {
                return Err(StarError::InvalidInput(format!(
                    "get_kap at k = {k}: s% op_mono_factors not set for the \
                     current net (star/private/net.f90:676-683)",
                )))
            }
        }
    } else {
        Vec::new()
    };
    let (species, z_and_a) = if active {
        (
            om::species_names_and_weights(&model.chem_id)?,
            om::species_z_and_a(&model.chem_id)?,
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let op_mono_kap = om::get_kap_op_mono(
        op_mono,
        &model.kap_config,
        &om::OpMonoCell {
            k,
            log_rho,
            log_t,
            zbar,
            xa,
            species: &species,
            z_and_a: &z_and_a,
            factors: &factors,
            use_other_kap: model.controls.use_other_kap,
        },
    )?;
    if let OpMonoKap::OpMono {
        kap,
        dlnkap_dlnd,
        dlnkap_dlnt,
    } = op_mono_kap
    {
        return Ok((None, kap, dlnkap_dlnd, dlnkap_dlnt));
    }
    // `star/private/kap_support.f90:473-494`: `other_kap_get` or `kap_get`.
    let (kap_fracs, kap, dlnkap_dlnd, dlnkap_dlnt) =
        if model.controls.use_other_kap {
            let hook = model.aux.other_kap_get.clone().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    crate::micro::other_hooks::NULL_OTHER_KAP_GET_ERROR,
                ))
            })?;
            let args = crate::micro::other_hooks::OtherKapGetArgs {
                model,
                k,
                kap_config: &model.kap_config,
                chem_id: &model.chem_id,
                xa,
                log10_rho: log_rho,
                log10_t: log_t,
                lnfree_e: lnfree_e[0],
                d_lnfree_e_dlnrho: lnfree_e[1],
                d_lnfree_e_dlnt: lnfree_e[2],
                eta: eta[0],
                d_eta_dlnrho: eta[1],
                d_eta_dlnt: eta[2],
            };
            let out = hook.0.other_kap_get(&args).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "other_kap_get failed at k = {k}: {e}"
                ))
            })?;
            (out.kap_fracs, out.kap, out.dlnkap_dlnrho, out.dlnkap_dlnt)
        } else {
            // `kap_get` recomputes `X`, `Z`, `zbar` and `xc`, `xn`, `xo`, `xne`
            // from `xa` (`kap/public/kap_lib.f90:207-226`).
            let out = get_kap_results(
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
                lnfree_e[0],
                lnfree_e[1],
                lnfree_e[2],
                eta[0],
                eta[1],
                eta[2],
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "get_kap_results failed at k = {k}: {e}"
                ))
            })?;
            (out.kap_fracs, out.kap, out.dlnkap_dln_rho, out.dlnkap_dln_t)
        };
    // `star/private/kap_support.f90:499-523`: blend with OP mono.
    let (kap, dlnkap_dlnd, dlnkap_dlnt) =
        if let OpMonoKap::Blend { beta, lnkap_op } = op_mono_kap {
            om::blend_op_mono(beta, lnkap_op, kap, dlnkap_dlnd, dlnkap_dlnt)
        } else {
            (kap, dlnkap_dlnd, dlnkap_dlnt)
        };
    Ok((Some(kap_fracs), kap, dlnkap_dlnd, dlnkap_dlnt))
}

fn unused_eos_proc(
    _ln_p: f64,
    _ln_t: f64,
) -> Result<AtmEosCallbackResult, AtmError> {
    Err(AtmError::InvalidArgument {
        context: "eval_surf_bc",
        detail: String::from("unused callback when max_iters == 0"),
    })
}

fn unused_kap_proc(
    _ln_rho: f64,
    _ln_t: f64,
    _eos: &AtmEosCallbackResult,
) -> Result<AtmKapCallbackResult, AtmError> {
    Err(AtmError::InvalidArgument {
        context: "eval_surf_bc",
        detail: String::from("unused callback when max_iters == 0"),
    })
}

/// The `L < 0` exit of `get_T_tau` and `get_irradiated`
/// (`star/private/atm_support.f90:251-259, 775-785`): sets `retry_message`
/// and, with `report_ierr`, writes `<what>`, `model_number` and `L` in
/// format `2`; `ierr = -1`.
fn l_negative_error(model: &mut StarModel, what: &str, l: f64) -> StarError {
    model.retry_message = String::from(what);
    if model.controls.output.report_ierr {
        let n = i64::try_from(model.model_number).unwrap_or(i64::MAX);
        println!("{}", fmt2(&what.replace(" -- ", ": "), n, &[l]));
    }
    StarError::MicrophysicsError(String::from(what))
}

/// Evaluates surface $(P_{\mathrm{surf}}, T_{\mathrm{surf}})$ and partials for
/// `atm_option = 'irradiated_grey'`, updating `model.tau_base` and
/// `model.controls.tau_factor` (`get_atm_tau_base` and `get_irradiated` in
/// `star/private/atm_support.f90:201-204, 736-888`, `atm/private/atm_irradiated.f90:35-332`,
/// and `star/private/hydro_eqns.f90:922-966`).
pub fn eval_irradiated_surf(
    model: &mut StarModel,
    skip_partials: bool,
    l_surf: f64,
    r_surf: f64,
    m_surf: f64,
    cgrav: f64,
) -> Result<SurfPt, StarError> {
    let c = &model.controls;
    let t_eq = c.atm_irradiated_t_eq;
    let p_surf = c.atm_irradiated_p_surf;
    let kap_v = c.atm_irradiated_kap_v;
    let gamma = c.atm_irradiated_kap_v_div_kap_th;
    let errtol = c.atm_irradiated_errtol;
    let max_iters = c.atm_irradiated_max_iters;

    // Upstream checks none of these controls before `atm_eval_irradiated`
    // (`star/private/atm_support.f90:769-823`).

    // `if (s% solver_iter > 0) kap_for_atm = s% opacity_start(1)`
    // (`star/private/atm_support.f90:769-773`).
    let kap_for_atm = if model.aux.solver_iter > 0 {
        opacity_start_1(model)?
    } else {
        model.opacity[0]
    };
    // `star/private/atm_support.f90:775-785`.
    if l_surf < 0.0 {
        return Err(l_negative_error(model, "get_irradiated: L <= 0", l_surf));
    }

    let irr_out = match c.atm_irradiated_opacity {
        AtmIrradiatedOpacity::Fixed => {
            let out = eval_irradiated(
                l_surf,
                r_surf,
                m_surf,
                cgrav,
                t_eq,
                p_surf,
                kap_for_atm,
                kap_v,
                gamma,
                unused_eos_proc,
                unused_kap_proc,
                errtol,
                0,
                skip_partials,
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "eval_irradiated (fixed) failed: {e}"
                ))
            })?;
            out
        }
        AtmIrradiatedOpacity::Iterated => {
            // `call prepare_kap(s, ierr)` (`star/private/atm_support.f90:
            // 799-804`) -> `setup_for_op_mono(s, .true., ierr)`
            // (`star/private/kap_support.f90:37-47`). Missing OP mono data
            // stop the run, as in `set_micro_vars` (#147).
            crate::micro::op_mono::prepare_op_mono(model)?;
            let chem = atm_callback_chem(model)?;
            let ht = crate::micro::micro::builtin_helm_table()?;
            let eos_cb = |ln_p: f64, ln_t: f64| {
                atm_eos_proc(
                    ht,
                    &chem,
                    &model.eos_config,
                    ln_p,
                    ln_t,
                    "eval_irradiated_surf::eos_proc",
                )
            };
            let kap_cb =
                |ln_rho: f64, ln_t: f64, eos_res: &AtmEosCallbackResult| {
                    atm_kap_proc(
                        model,
                        &chem,
                        ln_rho,
                        ln_t,
                        eos_res,
                        "eval_irradiated_surf::kap_proc",
                    )
                };
            let out = eval_irradiated(
                l_surf,
                r_surf,
                m_surf,
                cgrav,
                t_eq,
                p_surf,
                kap_for_atm,
                kap_v,
                gamma,
                eos_cb,
                kap_cb,
                errtol,
                max_iters,
                skip_partials,
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "eval_irradiated (iterated) failed: {e}"
                ))
            })?;
            out
        }
    };

    // `star/private/atm_support.f90:201-204, 830-840`: fixed `lnP_surf`, zero
    // pressure partials, `tau_base = 2/3`, and `tau_factor = tau_surf / tau_base`.
    let surf = SurfPt {
        ln_t: irr_out.ln_t,
        dlnt_dl: irr_out.dln_t_dl,
        dlnt_dlnr: irr_out.dln_t_dln_r,
        dlnt_dlnm: irr_out.dln_t_dln_m,
        dlnt_dlnkap: irr_out.dln_t_dln_kap,
        ln_p: spyres_math::log(p_surf),
        dlnp_dl: 0.0,
        dlnp_dlnr: 0.0,
        dlnp_dlnm: 0.0,
        dlnp_dlnkap: 0.0,
    };
    model.tau_base = 2.0 / 3.0;
    let tau_factor = irr_out.tau / model.tau_base;
    model.with_internal_controls_diff(
        "atm_support:tau_factor",
        "star/private/atm_support.f90",
        |c| c.tau_factor = tau_factor,
    );
    Ok(surf)
}

/// Evaluates surface $(P_{\mathrm{surf}}, T_{\mathrm{surf}})$ and partials for
/// `atm_option = 'T_tau'` across `'fixed'`, `'iterated'`, and `'varying'`
/// opacity prescriptions (`get_T_tau`, `eos_proc`, and `kap_proc` in
/// `star/private/atm_support.f90:218-392, 1176-1287`).
#[allow(clippy::too_many_arguments)]
pub fn eval_grey_t_tau_surf(
    model: &mut StarModel,
    tau_surf: f64,
    l_surf: f64,
    r_surf: f64,
    m_surf: f64,
    cgrav: f64,
    skip_partials: bool,
    teff: f64,
) -> Result<SurfPt, StarError> {
    // `star/private/atm_support.f90:251-259`.
    if l_surf < 0.0 {
        return Err(l_negative_error(model, "get_T_tau -- L <= 0", l_surf));
    }
    let model: &StarModel = model;
    let relation_id = model.controls.atm_t_tau_relation.id();
    let errtol = model.controls.atm_t_tau_errtol;

    if model.controls.atm_t_tau_opacity == AtmTTauOpacity::Fixed {
        // `s% opacity(1)` (`star/private/atm_support.f90:280-290`).
        let kap_surf = model.opacity[0];
        let atm_out = eval_t_tau_uniform(
            tau_surf,
            l_surf,
            r_surf,
            m_surf,
            cgrav,
            kap_surf,
            model.controls.pextra_factor,
            relation_id,
            unused_eos_proc,
            unused_kap_proc,
            errtol,
            0,
            skip_partials,
            teff,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "eval_t_tau_uniform failed: {e}"
            ))
        })?;
        return Ok(surf_pt_from_atm(&atm_out));
    }

    // Live EOS and opacity callbacks matching `eos_proc` and `kap_proc` in
    // `star/private/atm_support.f90:1176-1287`.
    let chem = atm_callback_chem(model)?;
    let ht = crate::micro::micro::builtin_helm_table()?;
    let eos_cb =
        |ln_p: f64, ln_t: f64| -> Result<AtmEosCallbackResult, AtmError> {
            atm_eos_proc(
                ht,
                &chem,
                &model.eos_config,
                ln_p,
                ln_t,
                "eval_grey_t_tau_surf::eos_proc",
            )
        };
    let kap_cb = |ln_rho: f64,
                  ln_t: f64,
                  eos_res: &AtmEosCallbackResult|
     -> Result<AtmKapCallbackResult, AtmError> {
        atm_kap_proc(
            model,
            &chem,
            ln_rho,
            ln_t,
            eos_res,
            "eval_grey_t_tau_surf::kap_proc",
        )
    };

    let atm_out = match model.controls.atm_t_tau_opacity {
        AtmTTauOpacity::Fixed => unreachable!("handled above"),
        AtmTTauOpacity::Iterated => {
            // `if (s% solver_iter > 0) kap_guess = s% opacity_start(1)`
            // (`star/private/atm_support.f90:301-306`).
            let kap_guess = if model.aux.solver_iter > 0 {
                opacity_start_1(model)?
            } else {
                model.opacity[0]
            };
            eval_t_tau_uniform(
                tau_surf,
                l_surf,
                r_surf,
                m_surf,
                cgrav,
                kap_guess,
                model.controls.pextra_factor,
                relation_id,
                eos_cb,
                kap_cb,
                errtol,
                model.controls.atm_t_tau_max_iters,
                skip_partials,
                teff,
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "eval_t_tau_uniform (iterated) failed: {e}"
                ))
            })?
        }
        AtmTTauOpacity::Varying => eval_t_tau_varying(
            tau_surf,
            l_surf,
            r_surf,
            m_surf,
            cgrav,
            relation_id,
            eos_cb,
            kap_cb,
            errtol,
            model.controls.atm_t_tau_max_steps,
            skip_partials,
            teff,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "eval_t_tau_varying failed: {e}"
            ))
        })?,
    };

    // `'iterated'` and `'varying'` return zero `dlnT_dlnkap` and
    // `dlnP_dlnkap` (`atm/private/atm_t_tau_uniform.f90:231-232`,
    // `atm/private/atm_t_tau_varying.f90:180, 186`).
    Ok(surf_pt_from_atm(&atm_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::StarJobControls;

    /// `starspot_tweak_PT` then `starspot_restore_PT`
    /// (`star/private/starspots.f90:68-100`): `L(1)` is divided by
    /// `alp = 1 - fspot + fspot*xspot^4` and restored bit-exactly, and
    /// `s% Teff` ends as `(L_init/(4 pi r^2 sigma))^(1/4)`.
    #[test]
    fn starspot_tweak_then_restore_resets_l_and_sets_teff_from_l_init() {
        let mut model = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.fspot = 0.34;
            ctl_mut.xspot = 0.85;
        }).unwrap();
        model.lum = vec![3.828e33, 3.0e33];
        model.r = vec![6.957e10, 6.0e10];
        model.teff = 1.0;
        let l_init = starspot_tweak_pt(&mut model);
        assert_eq!(l_init.to_bits(), 3.828e33_f64.to_bits());
        let alp = 1.0 - 0.34 + 0.34 * spyres_math::pow4(0.85);
        assert_eq!(model.lum[0].to_bits(), (3.828e33 / alp).to_bits());
        let teff_spot = model.teff;
        assert!(teff_spot > 5000.0 && teff_spot < 7000.0);
        starspot_restore_pt(&mut model, l_init);
        assert_eq!(model.lum[0].to_bits(), 3.828e33_f64.to_bits());
        assert!(model.teff < teff_spot);
    }
}
