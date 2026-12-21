// SPDX-License-Identifier: GPL-3.0-or-later
//! Fidelity-1 `eps_grav`, energy pressure/luminosity, and chem Jacobian unit tests.

use spyres_const::FOUR_PI;
use spyres_turb::MltOption;

use super::fidelity1_hydro::{build_solar_test_model, sync_dxh_with_start};
use crate::controls::EnergyEqnOption;
use crate::hydro::energy::{
    eval_face_area_time_centered_ad, eval_pvsc_cell_ad,
    setup_d_turbulent_energy_dt, setup_dl_dm, setup_sources_and_others,
};
use crate::hydro::eps_grav::{
    eval_eps_grav, eval_eps_grav_lns_cell, eval_eps_grav_std_cell,
};
use crate::hydro::eqns::{
    compute_x_scale, do1_chem_eqns, do1_energy_eqn, eval_henyey_equations,
    HenyeySystem,
};
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1, I_LND_00, I_V_00};

#[test]
fn test_eps_grav_time_centering_pc_blending_and_latent_heat_match_fortran() {
    let mut model = build_solar_test_model(false);
    let k = model.nz / 2;

    // 1. Standard uncentered eps_grav vs default time-centered eps_grav
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_time_centered_eps_grav = false;
    }).unwrap();
    let std_uncentered =
        eval_eps_grav_std_cell(&model, k).expect("eval_eps_grav_std_cell");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_time_centered_eps_grav = true;
    }).unwrap();
    model.aux.cp_start[k] = model.cp[k] * 1.10;
    model.aux.grada_start[k] = model.grada[k] * 0.95;
    model.aux.chi_t_start[k] = model.chi_t[k] * 1.05;
    model.aux.chi_rho_start[k] = model.chi_rho[k] * 0.98;
    let tc =
        eval_eps_grav_std_cell(&model, k).expect("eval_eps_grav_std_cell tc");

    let dlnd_dt = (model.lnd[k] - model.lnd_start[k]) / model.dt;
    let dlnt_dt = (model.ln_t[k] - model.ln_t_start[k]) / model.dt;
    let t_s = spyres_math::exp(model.ln_t_start[k]);
    let eg_start_expected = -t_s
        * model.aux.cp_start[k]
        * ((1.0 - model.aux.grada_start[k] * model.aux.chi_t_start[k])
            * dlnt_dt
            - model.aux.grada_start[k] * model.aux.chi_rho_start[k] * dlnd_dt);
    let expected_tc = 0.5 * std_uncentered.val + 0.5 * eg_start_expected;
    assert!(
        (tc.val - expected_tc).abs() / expected_tc.abs().max(1.0) < 1.0e-12
    );

    // Verify finite-difference lnd/lnT derivatives on time-centered eps_grav
    let eps = 1.0e-6;
    let orig_lnd = model.lnd[k];
    model.lnd[k] = orig_lnd + eps;
    model.rho[k] = spyres_math::exp(model.lnd[k]);
    sync_dxh_with_start(&mut model);
    crate::micro::micro::do_eos(&mut model).expect("do_eos +eps");
    let tc_p = eval_eps_grav_std_cell(&model, k)
        .expect("eval_eps_grav_std_cell +eps")
        .val;
    model.lnd[k] = orig_lnd - eps;
    model.rho[k] = spyres_math::exp(model.lnd[k]);
    sync_dxh_with_start(&mut model);
    crate::micro::micro::do_eos(&mut model).expect("do_eos -eps");
    let tc_m = eval_eps_grav_std_cell(&model, k)
        .expect("eval_eps_grav_std_cell -eps")
        .val;
    model.lnd[k] = orig_lnd;
    model.rho[k] = spyres_math::exp(orig_lnd);
    sync_dxh_with_start(&mut model);
    crate::micro::micro::do_eos(&mut model).expect("do_eos restore");
    let fd_dlnd = (tc_p - tc_m) / (2.0 * eps);
    assert!(
        (tc.d1[I_LND_00] - fd_dlnd).abs() / fd_dlnd.abs().max(1.0) < 1.0e-5
    );

    // 2. Latent heat terms: the current-step term enters the centred
    // `eps_grav` and the start-of-step term enters `eps_grav_start`, so each
    // carries the weight 1/2 (`star/private/eps_grav.f90:165-182`).
    model.aux.latent_ddlnrho[k] = 2.5e12;
    model.aux.latent_ddlnt[k] = -1.8e12;
    model.aux.latent_ddlnrho_start[k] = 1.5e12;
    model.aux.latent_ddlnt_start[k] = -0.6e12;
    let with_lat =
        eval_eps_grav_std_cell(&model, k).expect("eval_eps_grav_std_cell lat");
    let expected_lat = tc.val
        - 0.5
            * (dlnd_dt * model.aux.latent_ddlnrho[k]
                + dlnt_dt * model.aux.latent_ddlnt[k])
        - 0.5
            * (dlnd_dt * model.aux.latent_ddlnrho_start[k]
                + dlnt_dt * model.aux.latent_ddlnt_start[k]);
    assert!(
        (with_lat.val - expected_lat).abs() / expected_lat.abs().max(1.0)
            < 1.0e-12
    );

    // 3. PC blending across [gamma_ln_s_eps_grav_full_off, gamma_ln_s_eps_grav_full_on] = [120, 150]
    // Upstream uses `using_PC = (eos_frac_PC(k) > 0)` and `gam_start(k)`, so
    // `alfa = (135 - 120) / (150 - 120) = 0.5`, with `eps_grav_factor` applied
    // once at the end (`star/private/eps_grav.f90:67,85-100`).
    model.gam_start[k] = 135.0; // midpoint of [120, 150] -> alfa = 0.5
    model.aux.eos_frac_pc[k] = 0.8; // using_PC = true
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.eps_grav_factor = 0.75;
        ctl_mut.include_composition_in_eps_grav = true;
    }).unwrap();
    let base = k * model.species;
    model.aux.dln_e_dxa_for_partials[base] = 0.5;
    model.aux.dln_peos_dxa_for_partials[base] = -0.3;
    eval_eps_grav(&mut model).expect("eval_eps_grav");

    let eg_lns = eval_eps_grav_lns_cell(&model, k);
    let eg_std =
        eval_eps_grav_std_cell(&model, k).expect("eval_eps_grav_std_cell");
    let blended_expected =
        model.controls.eps_grav_factor * (0.5 * eg_lns.val + 0.5 * eg_std.val);
    assert!(
        (model.eps_grav_ad[k].val - blended_expected).abs()
            / blended_expected.abs().max(1.0)
            < 1.0e-12
    );
    assert!(model.aux.d_eps_grav_dx[base].abs() > 0.0);
}

#[test]
fn test_hydro_energy_luminosity_time_centering_and_heating_channels() {
    let mut model = build_solar_test_model(true);
    let k = 5;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.using_velocity_time_centering = true;
        ctl_mut.include_l_in_velocity_time_centering = true;
        ctl_mut.l_theta_for_velocity_time_centering = 0.6;
    }).unwrap();
    model.lum[k] = 1.2 * model.lum_start[k];
    model.lum[k + 1] = 0.9 * model.lum_start[k + 1];

    let dl_dm = setup_dl_dm(&model, k);
    let l00_exp = 0.6 * model.lum[k] + 0.4 * model.lum_start[k];
    let lp1_exp = 0.6 * model.lum[k + 1] + 0.4 * model.lum_start[k + 1];
    let dl_dm_exp = (l00_exp - lp1_exp) / model.dm[k];
    assert!((dl_dm.val - dl_dm_exp).abs() / dl_dm_exp.abs().max(1.0) < 1.0e-12);

    // Populate extra_heat, WD sedimentation, premix, phase separation, RTI, drag, and turbulent work
    model.aux.extra_heat[k] = 1.5e3;
    model.aux.d_extra_heat_dlnd[k] = 2.0e2;
    model.aux.d_extra_heat_dlnt[k] = -3.0e2;
    model.aux.eps_wd_sedimentation[k] = 4.0e2;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_conv_premix = true;
        ctl_mut.do_premix_heating = true;
    }).unwrap();
    model.aux.eps_pre_mix[k] = 2.5e2;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_phase_separation = true;
        ctl_mut.do_phase_separation_heating = true;
    }).unwrap();
    model.aux.eps_phase_separation[k] = 3.5e2;
    model.aux.irradiation_heat[k] = 1.0e2;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2_flag = true;
    }).unwrap();
    model.aux.eq_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(5.0e2, 50.0, 25.0);
    // Upstream reads `pow2(w)` and `pow2(w_start)`
    // (`star/private/auto_diff_support.f90:396-400,434-439`).
    model.aux.rsp.w[k] = 2.0e11_f64.sqrt();
    model.aux.rsp.w_start[k] = 1.0e11_f64.sqrt();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rti_flag = true;
        ctl_mut.dedt_rti_diffusion_factor = 1.5;
    }).unwrap();
    model.aux.sig_rti[k] = 1.0e20;
    model.aux.sig_rti[k + 1] = 1.2e20;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_drag_energy = true;
        ctl_mut.drag_coefficient = 0.2;
    }).unwrap();

    let (sources, _others, doing_op_split) =
        setup_sources_and_others(&model, k).expect("sources");
    assert!(!doing_op_split);
    assert!(sources.val.is_finite() && sources.d1[I_V_00] != 0.0);

    let d_eturb = setup_d_turbulent_energy_dt(&model, k);
    let expected_eturb = (spyres_math::pow2(model.aux.rsp.w[k])
        - spyres_math::pow2(model.aux.rsp.w_start[k]))
        / model.dt;
    assert!((d_eturb.val - expected_eturb).abs() < 1.0e-10);

    // Check TDC turbulent energy time derivative
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2_flag = false;
        ctl_mut.mlt_option = MltOption::Tdc;
        ctl_mut.tdc_include_eturb_in_energy_equation = true;
    }).unwrap();
    model.mlt_vc_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(1.0e5, 1.0e4, 2.0e4);
    model.mlt_vc_ad[k + 1] =
        StarAdOrder1::from_dlnd_dlnt_00(0.8e5, 0.5e4, 1.0e4);
    model.aux.mlt_vc_old[k] = 0.9e5;
    model.aux.mlt_vc_old[k + 1] = 0.7e5;
    model.aux.okay_to_set_mlt_vc = true;
    let d_eturb_tdc = setup_d_turbulent_energy_dt(&model, k);
    let expected_tdc =
        0.75 * ((1.0e10 + 0.64e10) - (0.81e10 + 0.49e10)) / model.dt;
    assert!(
        (d_eturb_tdc.val - expected_tdc).abs() / expected_tdc.abs().max(1.0)
            < 1.0e-12
    );
}

#[test]
fn test_hydro_energy_pressure_time_centering_pvsc_pturb_and_chem_partials() {
    let mut model = build_solar_test_model(true);
    let k = 4;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.energy_eqn_option = EnergyEqnOption::Dedt;
        ctl_mut.using_velocity_time_centering = true;
        ctl_mut.include_p_in_velocity_time_centering = true;
        ctl_mut.p_theta_for_velocity_time_centering = 0.55;
        ctl_mut.use_pvsc_art_visc = true;
        ctl_mut.pvsc_cq = 2.0;
        ctl_mut.mlt_pturb_factor = 0.6;
    }).unwrap();
    model.aux.mlt_vc_old[k] = 2.0e5;

    // Subsonic compression stays below `pvsc_zshock = 0.1`, while supersonic shock triggers Pvsc > 0
    model.v[k] = -1.0e4;
    model.v_start[k] = -1.0e4;
    model.v[k + 1] = 0.0;
    model.v_start[k + 1] = 0.0;
    assert_eq!(eval_pvsc_cell_ad(&model, k).val, 0.0);

    let dr_k = (model.r[k] - model.r[k + 1]).max(1.0);
    let v_shock = -0.25 * model.csound[k] * (model.r[k] / dr_k);
    model.v[k] = v_shock;
    model.v_start[k] = v_shock;
    model.v[k + 1] = 0.0;
    model.v_start[k + 1] = 0.0;
    let pvsc = eval_pvsc_cell_ad(&model, k);
    let dv_exp = (model.v[k + 1] - model.v[k])
        - model.controls.pvsc_zshock * (model.peos[k] / model.rho[k]).sqrt();
    let pvsc_exp = model.controls.pvsc_cq * model.rho[k] * dv_exp * dv_exp;
    assert!((pvsc.val - pvsc_exp).abs() / pvsc_exp < 1.0e-14);
    assert!(pvsc.d1[I_V_00] < 0.0);

    // Time-centered spherical area formula
    let lnr_ad =
        StarAdOrder1::variable(model.ln_r[k], crate::state::star_ad::I_LNR_00);
    let area_tc =
        eval_face_area_time_centered_ad(lnr_ad, model.ln_r_start[k], true);
    let r = spyres_math::exp(model.ln_r[k]);
    let rs = spyres_math::exp(model.ln_r_start[k]);
    let expected_area = (FOUR_PI / 3.0) * (r * r + r * rs + rs * rs);
    assert!((area_tc.val - expected_area).abs() / expected_area < 1.0e-12);

    // Populate EOS composition partial derivatives and check spherical `eval_dwork_dm`
    // tridiagonal Jacobian entries (`lblk`, `dblk`, `ublk`) when `use_p_d_1_div_rho... == false`
    let base = k * model.species;
    let base_m1 = (k - 1) * model.species;
    let base_p1 = (k + 1) * model.species;
    model.aux.dln_e_dxa_for_partials[base] = 0.85;
    model.aux.dln_peos_dxa_for_partials[base_m1] = -0.31;
    model.aux.dln_peos_dxa_for_partials[base] = -0.42;
    model.aux.dln_peos_dxa_for_partials[base_p1] = -0.53;

    let nvar = model.layout.nvar(true);
    let x_scale = compute_x_scale(&model, true);
    let mut sys = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_energy_eqn(&model, k, true, &mut sys).expect("energy eqn");

    let i_equ = model.layout.i_dlne_dt;
    let j_chem0 = model.layout.chem_var_index(0);
    let dblk_chem = sys.dblk[k * nvar * nvar + i_equ * nvar + j_chem0]
        / x_scale[k * nvar + j_chem0];
    let lblk_chem = sys.lblk[k * nvar * nvar + i_equ * nvar + j_chem0]
        / x_scale[(k - 1) * nvar + j_chem0];
    let ublk_chem = sys.ublk[k * nvar * nvar + i_equ * nvar + j_chem0]
        / x_scale[(k + 1) * nvar + j_chem0];

    let scal = crate::hydro::energy::set_energy_eqn_scal(&model, k)
        .expect("energy scal");
    // `unpack_res18` (`star/private/hydro_energy.f90:469-527`); the
    // `dlnPeos_dxa` values set above (-0.42, -0.31, -0.53) enter through
    // `d_dwork_dxa*`.
    let (_, dxa) =
        crate::hydro::work::eval_v_flag_dwork_dm_ad(&model, k, false, true)
            .expect("dwork_dm");
    let dm = model.dm[k];
    let expected_d00 = scal * model.d_epsnuc_dx[base]
        + -(scal * (model.energy[k] / model.dt) * 0.85)
        + -(scal * dxa.dxa00[0] / dm);
    let expected_dm1 = -(scal * dxa.dxam1[0] / dm);
    let expected_dp1 = -(scal * dxa.dxap1[0] / dm);
    assert!(
        (dblk_chem - expected_d00).abs() / expected_d00.abs().max(1.0e-20)
            < 1.0e-12
    );
    assert!(
        (lblk_chem - expected_dm1).abs() / expected_dm1.abs().max(1.0e-20)
            < 1.0e-12
    );
    assert!(
        (ublk_chem - expected_dp1).abs() / expected_dp1.abs().max(1.0e-20)
            < 1.0e-12
    );
}

#[test]
fn test_hydro_chem_eqns_op_split_do_burn_do_mix_and_mix_factor() {
    let mut model = build_solar_test_model(false);
    let k = model.nz - 2;
    let nvar = model.layout.nvar(true);
    let x_scale = compute_x_scale(&model, true);

    // 1. Coupled burn active (`op_split_burn = false`)
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.op_split_burn = false;
        ctl_mut.do_burn = true;
        ctl_mut.do_mix = true;
        ctl_mut.mix_factor = 2.0;
    }).unwrap();
    model.sig[k] = 1.0e22;
    model.dxdt_nuc[k * model.species] = -1.0e-14;
    model.d_dxdt_nuc_dlnt[k * model.species] = -5.0e-14;

    let mut sys_coupled = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_chem_eqns(&model, k, &mut sys_coupled);
    let i_chem0 = model.layout.chem_var_index(0);
    let d_lnt_coupled =
        sys_coupled.dblk[k * nvar * nvar + i_chem0 * nvar + model.layout.i_lnt];
    assert!(d_lnt_coupled != 0.0);

    // 2. Operator-split burn active (`op_split_burn = true`, `t_start >= op_split_burn_min_t`):
    // residual skips `dxdt_nuc` (`hydro_chem_eqns.f90:114`), whereas the
    // Jacobian block keeps `do_burn` terms (`hydro_chem_eqns.f90:157,170`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.op_split_burn = true;
        ctl_mut.op_split_burn_min_t = 1.0e5;
    }).unwrap();
    let mut sys_opsplit = HenyeySystem::new(model.nz, nvar, x_scale);
    do1_chem_eqns(&model, k, &mut sys_opsplit);
    let d_lnt_opsplit =
        sys_opsplit.dblk[k * nvar * nvar + i_chem0 * nvar + model.layout.i_lnt];
    assert_eq!(d_lnt_opsplit.to_bits(), d_lnt_coupled.to_bits());

    // Verify full system assembly still succeeds cleanly
    let full = eval_henyey_equations(&mut model, true)
        .expect("eval_henyey_equations succeeds");
    assert_eq!(full.equ.len(), model.nz * nvar);
}

#[test]
fn test_eval_eps_grav_composition_finite_difference_partials_and_d_eps_grav_dx()
{
    use crate::state::star_ad::I_LNT_00;
    use spyres_const::LN10;
    use spyres_eos::{eos_dt_get_zones_with_logs, HelmTable, I_LN_E};

    let mut model = build_solar_test_model(false);
    // Use pure HELM so smooth analytic EOS partials support tight FD checks.
    model.override_eos_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_free_eos = false;
        ctl_mut.use_opal_scvh = false;
        ctl_mut.use_skye = false;
        ctl_mut.use_pc = false;
        ctl_mut.use_cms = false;
    }).unwrap();
    crate::micro::micro::set_basic_vars(&mut model).expect("set_basic_vars");
    crate::micro::micro::do_eos(&mut model).expect("do_eos");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let k = model.nz / 2;
    let sp = model.species;
    let base = k * sp;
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

    // Shift density, temperature, and convert 5% H1 -> He4 (burning heats).
    model.lnd[k] += 0.02;
    model.ln_t[k] += 0.015;
    sync_dxh_with_start(&mut model);
    model.xa[base + i_h1] -= 0.05;
    model.xa[base + i_he4] += 0.05;
    crate::micro::micro::set_basic_vars(&mut model)
        .expect("set_basic_vars pert");
    crate::micro::micro::do_eos(&mut model).expect("do_eos pert");

    // Compare against direct `eos_dt_get` evaluations for both theta = 1.0
    // (uncentered) and theta = 0.5 (time-centered).
    let ht = HelmTable::builtin().expect("builtin HELM table");
    let xa_start_k = model.xa_start[base..base + sp].to_vec();
    let xa_k = model.xa[base..base + sp].to_vec();
    let e_xa_start = spyres_math::exp(
        eos_dt_get_zones_with_logs(
            ht,
            &[model.rho[k]],
            &[model.lnd[k] / LN10],
            &[model.t[k]],
            &[model.ln_t[k] / LN10],
            &model.chem_id,
            &xa_start_k,
            &model.eos_config,
        )
        .expect("eos at xa_start")[0]
            .res[I_LN_E],
    );
    let rho_s = spyres_math::exp(model.lnd_start[k]);
    let t_s = spyres_math::exp(model.ln_t_start[k]);
    let e_dt_start = spyres_math::exp(
        eos_dt_get_zones_with_logs(
            ht,
            &[rho_s],
            &[model.lnd_start[k] / LN10],
            &[t_s],
            &[model.ln_t_start[k] / LN10],
            &model.chem_id,
            &xa_k,
            &model.eos_config,
        )
        .expect("eos at DT_start")[0]
            .res[I_LN_E],
    );

    let de_uncentered = model.energy[k] - e_xa_start;
    let de_centered =
        0.5 * de_uncentered + 0.5 * (e_dt_start - model.energy_start[k]);
    // Converting H1 -> He4 lowers internal energy per gram (`de < 0`),
    // releasing positive composition heating (`-de / dt > 0`).
    assert!(de_uncentered < 0.0);
    assert!(de_centered < 0.0);

    for (time_centered, expected_comp) in [
        (false, -de_uncentered / model.dt),
        (true, -de_centered / model.dt),
    ] {
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.use_time_centered_eps_grav = time_centered;
            ctl_mut.include_composition_in_eps_grav = false;
        }).unwrap();
        let eg_no_comp = eval_eps_grav_std_cell(&model, k)
            .expect("eval_eps_grav_std_cell without comp");

        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.include_composition_in_eps_grav = true;
        }).unwrap();
        let eg_with_comp = eval_eps_grav_std_cell(&model, k)
            .expect("eval_eps_grav_std_cell with comp");
        let comp_ad = eg_with_comp - eg_no_comp;

        assert!(
            comp_ad.val > 0.0,
            "H->He composition heating must be positive (tc={time_centered})"
        );
        assert!(
            (comp_ad.val - expected_comp).abs() / expected_comp.abs().max(1.0)
                < 1.0e-12,
            "comp val mismatch (tc={time_centered}): got {}, expected {}",
            comp_ad.val,
            expected_comp
        );

        // Central finite-difference verification of d(comp_term)/d(lnd) and
        // d(comp_term)/d(lnT).
        let eps = 1.0e-6;
        let eval_comp_val = |m: &mut StarModel| -> f64 {
            crate::micro::micro::set_basic_vars(m).expect("basic");
            crate::micro::micro::do_eos(m).expect("eos");
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.include_composition_in_eps_grav = false;
            }).unwrap();
            let a = eval_eps_grav_std_cell(m, k).expect("no comp").val;
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.include_composition_in_eps_grav = true;
            }).unwrap();
            let b = eval_eps_grav_std_cell(m, k).expect("with comp").val;
            b - a
        };

        let mut mp = model.clone();
        let mut mm = model.clone();
        mp.lnd[k] += eps;
        mm.lnd[k] -= eps;
        let fd_dlnd =
            (eval_comp_val(&mut mp) - eval_comp_val(&mut mm)) / (2.0 * eps);
        assert!(
            (comp_ad.d1[I_LND_00] - fd_dlnd).abs() / fd_dlnd.abs().max(1.0e-12)
                < 1.0e-5,
            "comp d/dlnd mismatch (tc={time_centered}): an={}, fd={}",
            comp_ad.d1[I_LND_00],
            fd_dlnd
        );

        let mut tp = model.clone();
        let mut tm = model.clone();
        tp.ln_t[k] += eps;
        tm.ln_t[k] -= eps;
        let fd_dlnt =
            (eval_comp_val(&mut tp) - eval_comp_val(&mut tm)) / (2.0 * eps);
        assert!(
            (comp_ad.d1[I_LNT_00] - fd_dlnt).abs() / fd_dlnt.abs().max(1.0e-12)
                < 1.0e-5,
            "comp d/dlnT mismatch (tc={time_centered}): an={}, fd={}",
            comp_ad.d1[I_LNT_00],
            fd_dlnt
        );
    }

    // Reverse composition change (He4 -> H1) must produce negative heating.
    model.xa[base + i_h1] = model.xa_start[base + i_h1] + 0.05;
    model.xa[base + i_he4] = model.xa_start[base + i_he4] - 0.05;
    crate::micro::micro::set_basic_vars(&mut model)
        .expect("set_basic_vars rev");
    crate::micro::micro::do_eos(&mut model).expect("do_eos rev");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.include_composition_in_eps_grav = false;
    }).unwrap();
    let eg_rev_no = eval_eps_grav_std_cell(&model, k).expect("rev no comp");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.include_composition_in_eps_grav = true;
    }).unwrap();
    let eg_rev_yes = eval_eps_grav_std_cell(&model, k).expect("rev with comp");
    assert!(eg_rev_yes.val - eg_rev_no.val < 0.0);

    // Verify exact `d_eps_grav_dx` formula (`eps_grav.f90:302-305`) and that
    // pure `do_lnS_eps_grav` zeroes `d_eps_grav_dx`.
    eval_eps_grav(&mut model).expect("eval_eps_grav std");
    let dxh_lnd = model.lnd[k] - model.lnd_start[k];
    for j in 0..sp {
        let expected = -model.energy[k]
            * model.aux.dln_e_dxa_for_partials[base + j]
            / model.dt
            + (model.peos[k] / model.rho[k])
                * model.aux.dln_peos_dxa_for_partials[base + j]
                * dxh_lnd
                / model.dt;
        assert!(
            (model.aux.d_eps_grav_dx[base + j] - expected).abs()
                <= 1.0e-14 * expected.abs().max(1.0),
            "d_eps_grav_dx[{j}] mismatch: got {}, expected {}",
            model.aux.d_eps_grav_dx[base + j],
            expected
        );
    }

    model.aux.eos_frac_pc[k] = 1.0;
    model.gam_start[k] = model.controls.gamma_ln_s_eps_grav_full_on + 10.0;
    eval_eps_grav(&mut model).expect("eval_eps_grav lns");
    assert!(
        model.aux.d_eps_grav_dx[base..base + sp]
            .iter()
            .all(|&v| v == 0.0),
        "pure do_lnS_eps_grav must zero d_eps_grav_dx"
    );
}

/// Hydrostatic `eps_grav` form: upstream sums `- dwork_dm + eps_grav` with
/// `dwork_dm` evaluated with `skip_P = .true.`
/// (`star/private/hydro_energy.f90:102-104,166-192`), so work by the
/// non-`Peos` pressures (here `mlt_Pturb`) still enters the residual, and it
/// is exactly zero when none of them is active.
#[test]
fn test_hydrostatic_eps_grav_residual_includes_skip_p_work() {
    let mut model = build_solar_test_model(false);
    let k = 4;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.energy_eqn_option = EnergyEqnOption::EpsGrav;
    }).unwrap();
    for j in 0..model.nz {
        model.ln_r_start[j] = model.ln_r[j] - 1.0e-4;
        model.aux.r_start[j] = spyres_math::exp(model.ln_r_start[j]);
    }
    let nvar = model.layout.nvar(false);
    let i_equ = model.layout.i_dlne_dt;
    let residual = |model: &StarModel| {
        let x_scale = compute_x_scale(model, false);
        let mut sys = HenyeySystem::new(model.nz, nvar, x_scale);
        do1_energy_eqn(model, k, false, &mut sys).expect("energy eqn");
        sys.equ[k * nvar + i_equ]
    };
    let (w0, _, _) =
        crate::hydro::work::eval1_work_v_flag_ad(&model, k, true, false)
            .expect("work");
    assert_eq!(w0.val, 0.0);
    let base = residual(&model);

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mlt_pturb_factor = 0.6;
    }).unwrap();
    model.aux.mlt_vc_old[k] = 2.0e5;
    let with_pturb = residual(&model);
    let (dwork_dm, _) =
        crate::hydro::work::eval_v_flag_dwork_dm_ad(&model, k, true, false)
            .expect("dwork_dm");
    let scal = crate::hydro::energy::set_energy_eqn_scal(&model, k).unwrap();
    assert!(dwork_dm.val != 0.0);
    let expected = base - scal * dwork_dm.val;
    assert!(
        (with_pturb - expected).abs()
            <= 1.0e-12 * expected.abs().max(base.abs()),
        "{with_pturb} vs {expected}"
    );
}
