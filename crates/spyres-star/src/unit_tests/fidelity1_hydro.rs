// SPDX-License-Identifier: GPL-3.0-or-later
//! Fidelity-1 hydro momentum, temperature, EOS/BC assembly, and step-check unit tests.

use spyres_const::{CLIGHT, CRAD, FOUR_PI};

use crate::controls::{StarControls, StarJobControls};
use crate::hydro::eqns::{
    compute_x_scale, do1_momentum_eqn, do1_radius_eqn, do1_temperature_eqn,
    eval_henyey_equations, HenyeySystem,
};
use crate::init::zams::load_zams_model;
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

pub(super) fn build_solar_test_model(v_flag: bool) -> StarModel {
    let mut ctrl = StarControls {
        v_flag,
        zbase: 0.02,
        ..StarControls::default()
    };
    ctrl.initial_mass = 1.0;
    let mut model = load_zams_model(ctrl, StarJobControls::default())
        .expect("valid 1 Msun ZAMS test model");
    model.dt = 1.0e10;
    for k in 0..model.nz {
        model.lnd[k] += 1.0e-3 * spyres_math::sin((k as f64) * 0.1);
        model.ln_t[k] += 0.8e-3 * spyres_math::cos((k as f64) * 0.1);
        if v_flag {
            model.v[k] = -1.0e4 * (1.0 - model.q[k] * 0.5);
            model.v_start[k] = -0.8e4 * (1.0 - model.q[k] * 0.5);
        }
    }
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("valid hydro vars");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);
    sync_dxh_with_start(&mut model);
    model
}

/// Sets `dxh_lnd`, `dxh_lnT`, and `dxh_v` to `lnd - lnd_start`,
/// `lnT - lnT_start`, and `v - v_start`, standing in for the accumulated
/// Newton corrections that `set_vars_for_solver` stores
/// (`star/private/solver_support.f90:1142, 1232, 1328`) when a test moves
/// state vectors directly.
pub(super) fn sync_dxh_with_start(model: &mut StarModel) {
    model.aux.dxh_v.resize(model.nz, 0.0);
    for k in 0..model.nz {
        model.aux.dxh_lnd[k] = model.lnd[k] - model.lnd_start[k];
        model.aux.dxh_lnt[k] = model.ln_t[k] - model.ln_t_start[k];
        if k < model.v.len() && k < model.v_start.len() {
            model.aux.dxh_v[k] = model.v[k] - model.v_start[k];
        }
    }
}

#[test]
fn test_hydro_momentum_and_radius_rotational_fp_drag_pvsc_rti_and_bounds() {
    let mut model = build_solar_test_model(true);
    let k = 4;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
        ctl_mut.use_gravity_rotation_correction = true;
    }).unwrap();
    model.aux.fp_rot[k] = 0.88;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_mass_corrections = true;
    }).unwrap();
    model.aux.mass_correction[k] = 1.002;
    model.aux.mass_correction[k - 1] = 1.001;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_momentum = true;
    }).unwrap();
    model.aux.extra_grav[k] = StarAdOrder1::constant(-1.0e2);
    model.aux.uq_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(25.0, 2.0, -1.0);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.drag_coefficient = 0.15;
        ctl_mut.use_pvsc_art_visc = true;
        ctl_mut.mlt_pturb_factor = 0.5;
    }).unwrap();
    model.aux.mlt_vc_old[k] = 1.5e5;
    model.aux.mlt_vc_old[k - 1] = 1.2e5;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rti_flag = true;
        ctl_mut.dudt_rti_diffusion_factor = 1.2;
        ctl_mut.dlnddt_rti_diffusion_factor = 1.0;
    }).unwrap();
    model.aux.sigmid_rti[k - 1] = 1.0e22;
    model.aux.sigmid_rti[k] = 1.5e22;
    model.aux.eta_rti[k] = 1.0e14;

    let nvar = model.layout.nvar(false);
    let x_scale = compute_x_scale(&model, false);
    let mut sys = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_momentum_eqn(&mut model, k, &mut sys);
    do1_radius_eqn(&model, k, &mut sys).expect("do1_radius_eqn");

    // Finite-difference check on `do1_momentum_eqn` w.r.t. `v[k]`
    let i_dv = model.layout.i_dv_dt;
    let iv = model.layout.i_v.expect("v_flag enabled");
    let analytic_dv =
        sys.dblk[k * nvar * nvar + i_dv * nvar + iv] / x_scale[k * nvar + iv];

    let eps = 1.0e-3;
    let v_orig = model.v[k];
    let dxh_v_orig = model.aux.dxh_v[k];
    model.v[k] = v_orig + eps;
    model.aux.dxh_v[k] = dxh_v_orig + eps;
    let mut sys_p = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_momentum_eqn(&mut model, k, &mut sys_p);
    model.v[k] = v_orig - eps;
    model.aux.dxh_v[k] = dxh_v_orig - eps;
    let mut sys_m = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_momentum_eqn(&mut model, k, &mut sys_m);
    model.v[k] = v_orig;
    model.aux.dxh_v[k] = dxh_v_orig;
    let fd_dv =
        (sys_p.equ[k * nvar + i_dv] - sys_m.equ[k * nvar + i_dv]) / (2.0 * eps);
    assert!((analytic_dv - fd_dv).abs() / fd_dv.abs().max(1.0e-12) < 1.0e-6);

    // Check `force_zero_v` bound in `do1_radius_eqn`
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.velocity_q_upper_bound = 0.5; // q[0] = 1.0 > 0.5 -> force_zero_v
    }).unwrap();
    let x_scale_zero = x_scale.clone();
    let mut sys_zero = HenyeySystem::new(model.nz, nvar, x_scale);
    do1_radius_eqn(&model, 0, &mut sys_zero).expect("do1_radius_eqn");
    let i_dlnr = model.layout.i_dlnr_dt.unwrap();
    // `hydro_momentum.f90:565-575` leaves `equ = 0` (`#1258`) while storing
    // `d_v00 = 1 / csound_start(0)` partials.
    assert_eq!(sys_zero.equ[i_dlnr].to_bits(), 0.0_f64.to_bits());
    let expected_dv = 1.0 / model.aux.csound_start[0];
    assert!(
        (sys_zero.dblk[i_dlnr * nvar + iv] / x_scale_zero[iv] - expected_dv)
            .abs()
            < 1.0e-18
    );
}

#[test]
fn test_hydro_temperature_gradt_dprad_lp_limiter_and_rsp_lsurf_bc() {
    let mut model = build_solar_test_model(false);
    let k = 3;
    let nvar = model.layout.nvar(false);
    let x_scale = compute_x_scale(&model, false);

    // 1. RSP Lsurf BC at k = 0 (`star/private/hydro_temperature.f90:358,369`)
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_rsp_l_eqn_outer_bc = true;
    }).unwrap();
    let mut sys_rsp = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_temperature_eqn(&model, 0, &mut sys_rsp);
    let r_0 = spyres_math::exp(model.ln_r[0]);
    let t_0 = spyres_math::exp(model.ln_t[0]);
    let l_rad = model.controls.rsp2.lsurf_factor
        * FOUR_PI
        * r_0
        * r_0
        * CLIGHT
        * CRAD
        * spyres_math::pow4(t_0);
    let max_l_start = model
        .lum_start
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let l_scale = if max_l_start > 0.0 && max_l_start.is_finite() {
        max_l_start
    } else {
        spyres_const::L_SUN
    };
    let expected_rsp = (model.lum[0] - l_rad) / l_scale;
    assert!((sys_rsp.equ[model.layout.i_equ_l] - expected_rsp).abs() < 1.0e-12);

    // 2. Direct gradT form at k = 3
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = true;
        })
        .unwrap();
    let mut sys_gt = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_temperature_eqn(&model, k, &mut sys_gt);
    assert!(sys_gt.equ[k * nvar + model.layout.i_equ_l].is_finite());

    // 3. dPrad/dm with Levermore-Pomraning flux limiter at k = 3 (including optically
    // thin flux-limited regime where f_lp > 1.0 depends on ln_t[k])
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = false;
            ctl_mut.use_dprad_dm_form_of_t_gradient_eqn = true;
            ctl_mut.use_flux_limiting_with_dprad_dm_form = true;
        })
        .unwrap();
    model.dm_bar[k] = 1.0e15;
    model.d_opacity_dlnt[k] = 0.0;
    model.gradt_ad[k] = StarAdOrder1::constant(model.gradt[k]);
    model.gradr_ad[k] = StarAdOrder1::constant(model.gradr[k]);
    let mut sys_lp = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_temperature_eqn(&model, k, &mut sys_lp);
    let i_equ = model.layout.i_equ_l;
    let i_lum = model.layout.i_lum;
    let i_lnt = model.layout.i_lnt;
    let analytic_dl = sys_lp.dblk[k * nvar * nvar + i_equ * nvar + i_lum]
        / x_scale[k * nvar + i_lum];
    let analytic_dlnt = sys_lp.dblk[k * nvar * nvar + i_equ * nvar + i_lnt]
        / x_scale[k * nvar + i_lnt];

    let eps = model.lum[k].abs().max(1.0) * 1.0e-6;
    let l_orig = model.lum[k];
    model.lum[k] = l_orig + eps;
    let mut sys_p = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_temperature_eqn(&model, k, &mut sys_p);
    model.lum[k] = l_orig - eps;
    let mut sys_m = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_temperature_eqn(&model, k, &mut sys_m);
    model.lum[k] = l_orig;
    let fd_dl = (sys_p.equ[k * nvar + i_equ] - sys_m.equ[k * nvar + i_equ])
        / (2.0 * eps);
    assert!((analytic_dl - fd_dl).abs() / fd_dl.abs().max(1.0e-30) < 1.0e-7);

    let eps_t = 1.0e-6;
    let lnt_orig = model.ln_t[k];
    model.ln_t[k] = lnt_orig + eps_t;
    let mut sys_tp = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_temperature_eqn(&model, k, &mut sys_tp);
    model.ln_t[k] = lnt_orig - eps_t;
    let mut sys_tm = HenyeySystem::new(model.nz, nvar, x_scale);
    do1_temperature_eqn(&model, k, &mut sys_tm);
    model.ln_t[k] = lnt_orig;
    let fd_dlnt = (sys_tp.equ[k * nvar + i_equ] - sys_tm.equ[k * nvar + i_equ])
        / (2.0 * eps_t);
    assert!(
        (analytic_dlnt - fd_dlnt).abs() / fd_dlnt.abs().max(1.0e-30) < 1.0e-6
    );
}

#[test]
fn test_fix_d_eos_dxa_partials_populates_skye_ideal_and_skips_below_threshold_or_helm(
) {
    use spyres_const::LN10;
    use spyres_eos::{
        eos_dt_get_zones_with_logs, HelmTable, I_FRAC_IDEAL, I_FRAC_PC,
        I_FRAC_SKYE, I_LN_E, I_LN_PGAS,
    };

    let mut model = build_solar_test_model(false);
    // Force Skye EOS (with HELM fallback outside Skye's domain) and place one
    // interior zone squarely inside Skye's dense plasma domain (`logRho = 5`,
    // `logT = 7.5`) so `eos_frac_Skye == 1.0` and raw `do_eos` yields zero
    // analytic composition partials.
    model.override_eos_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_free_eos = false;
        ctl_mut.use_opal_scvh = false;
        ctl_mut.use_cms = false;
        ctl_mut.use_pc = false;
        ctl_mut.use_skye = true;
    }).unwrap();
    let k = model.nz / 2;
    model.lnd[k] = 5.0 * LN10;
    model.ln_t[k] = 7.5 * LN10;
    crate::micro::micro::set_basic_vars(&mut model)
        .expect("set_basic_vars skye");
    crate::micro::micro::do_eos(&mut model).expect("do_eos skye");
    model.save_start_values().expect("save_start_values skye");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let sp = model.species;
    let i_h1 = model
        .iso_names
        .iter()
        .position(|n| n == "h1")
        .expect("h1 species");
    let i_he4 = model
        .iso_names
        .iter()
        .position(|n| n == "he4")
        .expect("he4 species");

    let base = k * sp;
    let frac = model.eos_res[k][I_FRAC_PC]
        + model.eos_res[k][I_FRAC_SKYE]
        + model.eos_res[k][I_FRAC_IDEAL];
    assert!(
        frac > 0.99,
        "expected Skye/PC/ideal fraction > 0.99 at logRho=5, logT=7.5, got {frac}"
    );

    // Sub-threshold change (`5e-5 < 1e-4`) must be skipped.
    model.xa[base + i_h1] -= 5.0e-5;
    model.xa[base + i_he4] += 5.0e-5;
    crate::micro::micro::set_basic_vars(&mut model).expect("basic sub-thresh");
    crate::micro::micro::do_eos(&mut model).expect("eos sub-thresh");
    let raw_dlne = model.aux.dln_e_dxa_for_partials[base + i_h1];
    let raw_dlnp = model.aux.dln_peos_dxa_for_partials[base + i_h1];
    assert_eq!(raw_dlne, 0.0);
    assert_eq!(raw_dlnp, 0.0);
    crate::micro::micro::fix_d_eos_dxa_partials(&mut model)
        .expect("fix_d_eos_dxa_partials sub-thresh");
    assert_eq!(model.aux.dln_e_dxa_for_partials[base + i_h1], 0.0);
    assert_eq!(model.aux.dln_peos_dxa_for_partials[base + i_h1], 0.0);

    // Above-threshold change (`dxa = -0.02` on h1, `+0.02` on he4) must
    // populate exact finite-difference partials (`hydro_eqns.f90:480-485`).
    let dxa_h1 = -0.02;
    let dxa_he4 = 0.02;
    model.xa[base + i_h1] = model.xa_start[base + i_h1] + dxa_h1;
    model.xa[base + i_he4] = model.xa_start[base + i_he4] + dxa_he4;
    crate::micro::micro::set_basic_vars(&mut model).expect("basic active");
    crate::micro::micro::do_eos(&mut model).expect("eos active");
    crate::micro::micro::fix_d_eos_dxa_partials(&mut model)
        .expect("fix_d_eos_dxa_partials active");

    let ht = HelmTable::builtin().expect("builtin HELM");
    let xa_s = model.xa_start[base..base + sp].to_vec();
    let mut xa_s_h1 = xa_s.clone();
    xa_s_h1[i_h1] += dxa_h1;
    let out_s = &eos_dt_get_zones_with_logs(
        ht,
        &[model.rho[k]],
        &[model.lnd[k] / LN10],
        &[model.t[k]],
        &[model.ln_t[k] / LN10],
        &model.chem_id,
        &xa_s,
        &model.eos_config,
    )
    .expect("eos xa_start")[0];
    let out_h1 = &eos_dt_get_zones_with_logs(
        ht,
        &[model.rho[k]],
        &[model.lnd[k] / LN10],
        &[model.t[k]],
        &[model.ln_t[k] / LN10],
        &model.chem_id,
        &xa_s_h1,
        &model.eos_config,
    )
    .expect("eos xa_start_1")[0];
    let exp_dlne_h1 = out_h1.d_dxa[i_h1][1]
        + frac * (out_h1.res[I_LN_E] - out_s.res[I_LN_E]) / dxa_h1;
    let exp_dlnp_h1 = model.pgas[k] * out_h1.d_dxa[i_h1][0] / model.peos[k]
        + frac
            * (model.pgas[k] / model.peos[k])
            * (out_h1.res[I_LN_PGAS] - out_s.res[I_LN_PGAS])
            / dxa_h1;
    assert!(exp_dlne_h1.abs() > 1.0e-3);
    assert!(exp_dlnp_h1.abs() > 1.0e-3);
    assert!(
        (model.aux.dln_e_dxa_for_partials[base + i_h1] - exp_dlne_h1).abs()
            <= 1.0e-12 * exp_dlne_h1.abs()
    );
    assert!(
        (model.aux.dln_peos_dxa_for_partials[base + i_h1] - exp_dlnp_h1).abs()
            <= 1.0e-12 * exp_dlnp_h1.abs()
    );
    // Unchanged species (`|dxa| == 0`) remain untouched.
    for j in 0..sp {
        if j != i_h1 && j != i_he4 {
            assert_eq!(model.aux.dln_e_dxa_for_partials[base + j], 0.0);
        }
    }

    // Pure HELM zone (`frac_without_dxa == 0`) must leave analytic partials
    // bit-for-bit untouched even when `|dxa| >= 1e-4`.
    let mut helm_model = build_solar_test_model(false);
    helm_model.override_eos_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_free_eos = false;
        ctl_mut.use_opal_scvh = false;
        ctl_mut.use_skye = false;
        ctl_mut.use_pc = false;
        ctl_mut.use_cms = false;
    }).unwrap();
    crate::micro::micro::set_basic_vars(&mut helm_model).expect("basic helm");
    crate::micro::micro::do_eos(&mut helm_model).expect("eos helm");
    helm_model.save_start_values().expect("save_start helm");
    crate::evolve::support::record_start_of_step_energy_integrals(
        &mut helm_model,
    );
    helm_model.xa[base + i_h1] -= 0.02;
    helm_model.xa[base + i_he4] += 0.02;
    crate::micro::micro::set_basic_vars(&mut helm_model)
        .expect("basic helm pert");
    crate::micro::micro::do_eos(&mut helm_model).expect("eos helm pert");
    let before_e = helm_model.aux.dln_e_dxa_for_partials.clone();
    let before_p = helm_model.aux.dln_peos_dxa_for_partials.clone();
    crate::micro::micro::fix_d_eos_dxa_partials(&mut helm_model)
        .expect("fix_d_eos_dxa_partials helm");
    assert_eq!(helm_model.aux.dln_e_dxa_for_partials, before_e);
    assert_eq!(helm_model.aux.dln_peos_dxa_for_partials, before_p);
}

#[test]
fn test_eval_face_dm_bar_innermost_zone_uses_symmetric_half_sum() {
    let mut model = build_solar_test_model(false);
    let nz = model.nz;
    assert!(nz >= 4);
    let k_last = nz - 1;
    // Set distinct cell masses at the innermost two zones so the cell-centered
    // `dm_bar[nz - 1] = 0.5 * dm[nz - 2] + dm[nz - 1]` differs strictly from
    // the momentum-face `0.5 * (dm[nz - 2] + dm[nz - 1])` (`hydro_momentum.f90:191-196`).
    model.dm[k_last - 1] = 3.0e30;
    model.dm[k_last] = 1.0e30;
    model.dm_bar[k_last] = 0.5 * model.dm[k_last - 1] + model.dm[k_last];
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_mass_corrections = false;
    }).unwrap();

    let expected_last = 0.5 * (model.dm[k_last - 1] + model.dm[k_last]);
    let got_last = crate::hydro::momentum::eval_face_dm_bar(&model, k_last);
    assert!(
        (got_last - expected_last).abs() <= 1.0e-15 * expected_last,
        "eval_face_dm_bar(nz - 1) must be 0.5 * (dm[nz-2] + dm[nz-1]) = {expected_last}, got {got_last}"
    );
    assert!(
        (got_last - model.dm_bar[k_last]).abs() > 0.1 * expected_last,
        "face dm_bar at k = nz - 1 must differ from cell-centered dm_bar[nz - 1]"
    );

    // Surface face (`k = 0`) and interior face (`k = nz / 2`).
    let got_surf = crate::hydro::momentum::eval_face_dm_bar(&model, 0);
    assert!((got_surf - 0.5 * model.dm[0]).abs() <= 1.0e-15 * model.dm[0]);
    let k_mid = nz / 2;
    let exp_mid = 0.5 * (model.dm[k_mid - 1] + model.dm[k_mid]);
    let got_mid = crate::hydro::momentum::eval_face_dm_bar(&model, k_mid);
    assert!((got_mid - exp_mid).abs() <= 1.0e-15 * exp_mid);

    // With `use_mass_corrections = true`: `0.5 * (mc[k-1]*dm[k-1] + mc[k]*dm[k])`.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_mass_corrections = true;
    }).unwrap();
    model.aux.mass_correction.resize(nz, 1.0);
    model.aux.mass_correction[k_last - 1] = 1.02;
    model.aux.mass_correction[k_last] = 1.08;
    let exp_mc = 0.5 * (1.02 * model.dm[k_last - 1] + 1.08 * model.dm[k_last]);
    let got_mc = crate::hydro::momentum::eval_face_dm_bar(&model, k_last);
    assert!((got_mc - exp_mc).abs() <= 1.0e-15 * exp_mc);
}

/// Row `0` of the pressure or momentum equation after a full assembly.
fn surface_row_after_assembly(
    model: &mut StarModel,
) -> Result<f64, crate::controls::StarError> {
    let sys = eval_henyey_equations(model, false)?;
    Ok(sys.equ[model.layout.i_dv_dt])
}

#[test]
fn test_fixed_vsurf_outer_bc_row_zero_survives_momentum_outer_bc() {
    // `use_fixed_vsurf_outer_BC` is chosen before `need_P_surf`, so
    // `use_momentum_outer_BC` must not rewrite row 0
    // (`star/private/hydro_eqns.f90:758-770,796`).
    let mut model = build_solar_test_model(true);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_fixed_vsurf_outer_bc = true;
        ctl_mut.use_momentum_outer_bc = true;
        ctl_mut.fixed_vsurf = 0.0;
    }).unwrap();
    let row0 = surface_row_after_assembly(&mut model).expect("assembly");
    let expected = model.v[0] / model.aux.csound_start[0];
    assert!((row0 - expected).abs() <= 1.0e-14 * expected.abs());
}

#[test]
fn test_compression_outer_bc_row_zero_uses_dxh_lnd_and_survives_momentum_bc() {
    // `set_compression_BC` (`hydro_eqns.f90:1084-1099`): the row is
    // `(rho2*dxh_lnd(1) - rho1*dxh_lnd(2))/dt`, and it is not rewritten by
    // the momentum boundary equation.
    let mut model = build_solar_test_model(true);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_compression_outer_bc = true;
        ctl_mut.use_momentum_outer_bc = true;
    }).unwrap();
    model.aux.dxh_lnd[0] = 2.0e-3;
    model.aux.dxh_lnd[1] = -1.0e-3;
    let row0 = surface_row_after_assembly(&mut model).expect("assembly");
    let rho1 = spyres_math::exp(model.lnd[0]);
    let rho2 = spyres_math::exp(model.lnd[1]);
    let expected = (rho2 * 2.0e-3 - rho1 * -1.0e-3) / model.dt;
    assert!((row0 - expected).abs() <= 1.0e-12 * expected.abs());
}

#[test]
fn test_fixed_vsurf_outer_bc_without_velocity_flag_is_an_error() {
    // `star/private/hydro_eqns.f90:1113-1115`.
    let mut model = build_solar_test_model(false);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_fixed_vsurf_outer_bc = true;
    }).unwrap();
    assert!(matches!(
        surface_row_after_assembly(&mut model),
        Err(crate::controls::StarError::InvalidInput(_))
    ));
}

#[test]
fn test_u_flag_with_v_flag_or_mass_corrections_is_an_error() {
    // `star/private/evolve.f90:328-331` and `hydro_eqns.f90:82-83`.
    let mut model = build_solar_test_model(true);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = true;
    }).unwrap();
    assert!(surface_row_after_assembly(&mut model).is_err());
    let mut model = build_solar_test_model(true);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = false;
        ctl_mut.u_flag = true;
        ctl_mut.use_mass_corrections = true;
    }).unwrap();
    assert!(surface_row_after_assembly(&mut model).is_err());
}

/// `s% using_velocity_time_centering` is `.false.` for a new star
/// (`star/private/init.f90:347`) and `do_step_part1` only ever switches it on,
/// at `steps_before_use_velocity_time_centering == 0` or once
/// `model_number >= steps_before_use_velocity_time_centering > 0`
/// (`star/private/evolve.f90:386-389`).
#[test]
fn test_velocity_time_centering_is_step_state_switched_on_only() {
    let mut c = StarControls::default();
    assert!(!c.using_velocity_time_centering);
    c.steps_before_use_velocity_time_centering = -1;
    c.set_velocity_time_centering_for_new_step(1000);
    assert!(!c.using_velocity_time_centering);
    c.steps_before_use_velocity_time_centering = 5;
    c.set_velocity_time_centering_for_new_step(4);
    assert!(!c.using_velocity_time_centering);
    c.set_velocity_time_centering_for_new_step(5);
    assert!(c.using_velocity_time_centering);
    c.steps_before_use_velocity_time_centering = -1;
    c.set_velocity_time_centering_for_new_step(6);
    assert!(c.using_velocity_time_centering);
    let mut c0 = StarControls {
        steps_before_use_velocity_time_centering: 0,
        ..StarControls::default()
    };
    assert!(!c0.using_velocity_time_centering);
    c0.set_velocity_time_centering_for_new_step(0);
    assert!(c0.using_velocity_time_centering);
}

/// `allocate_star_info_arrays` sets `alpha_mlt(1:nz) = mixing_length_alpha`
/// (`star/private/alloc.f90:980-984`).
#[test]
fn test_new_model_alpha_mlt_is_mixing_length_alpha() {
    let model = build_solar_test_model(false);
    let alpha = model.controls.mixing_length_alpha;
    assert!(alpha > 0.0);
    let fresh = StarModel::new(
        4,
        model.chem_id.clone(),
        model.job.get().clone(),
        model.controls.get().clone(),
    );
    assert!(fresh.aux.mixing.alpha_mlt.iter().all(|&a| a == alpha));
}

/// The equations index `ln_r_start` and `mlt_vc_old` directly; a short array
/// is an explicit error at assembly, not a silent `r` or zero.
#[test]
fn test_assembly_errors_on_short_start_of_step_arrays() {
    let mut model = build_solar_test_model(false);
    model.ln_r_start.clone_from(&model.ln_r);
    let nz = model.nz;
    model.aux.mlt_vc_old.resize(nz, 0.0);
    assert!(crate::hydro::eqns::check_start_of_step_arrays(&model).is_ok());
    model.aux.mlt_vc_old.truncate(nz - 1);
    let err = crate::hydro::eqns::check_start_of_step_arrays(&model)
        .expect_err("short mlt_vc_old");
    assert!(err.to_string().contains("mlt_vc_old"), "{err}");
    model.aux.mlt_vc_old.resize(nz, 0.0);
    model.ln_r_start.truncate(nz - 1);
    let mut sys = HenyeySystem::new(0, 0, Vec::new());
    let err =
        crate::hydro::eqns::assemble_henyey_system(&mut model, false, &mut sys)
            .expect_err("short ln_r_start");
    assert!(err.to_string().contains("ln_r_start"), "{err}");
}

/// `lum_start`, `lnd_start`, `ln_t_start` and, with `v_flag`, `v_start` are
/// covered by the same check; a short one names itself.
#[test]
fn test_start_of_step_check_covers_structure_and_velocity_starts() {
    let mut model = build_solar_test_model(true);
    model.ln_r_start.clone_from(&model.ln_r);
    let nz = model.nz;
    model.aux.mlt_vc_old.resize(nz, 0.0);
    model.v_start.resize(nz, 0.0);
    assert!(crate::hydro::eqns::check_start_of_step_arrays(&model).is_ok());
    for name in ["lum_start", "lnd_start", "ln_t_start", "v_start"] {
        let mut m = model.clone();
        match name {
            "lum_start" => m.lum_start.truncate(nz - 1),
            "lnd_start" => m.lnd_start.truncate(nz - 1),
            "ln_t_start" => m.ln_t_start.truncate(nz - 1),
            _ => m.v_start.truncate(nz - 1),
        }
        let err =
            crate::hydro::eqns::check_start_of_step_arrays(&m).expect_err(name);
        assert!(err.to_string().contains(name), "{err}");
    }
}
