// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#147` strict parsing, `.photo` roundtrip, and MESA `26.4.1`
//! behavioral tests for `&controls` and `&star_job` parity controls.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use spyres_const::{LN10, L_SUN, M_SUN, SECDAY, SECYER};
use spyres_net::{
    NetError, NetGeneralInfo, MAX_SAFE_LOGT_FOR_RATES, RATTAB_THI,
};
use spyres_star::controls::output::OutputControls;
use spyres_star::controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, StarControls, StarError,
    StarJobControls, VarLayout,
};
use spyres_star::hydro::eqns::HenyeySystem;
use spyres_star::hydro::momentum::do1_radius_eqn;
use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::init::rn_parser::{parse_rn_stages, RnStage};
use spyres_star::inlist::inventory::{
    CONTROLS_SUPPORTED, CONTROLS_UNUSED, STAR_JOB_SUPPORTED, STAR_JOB_UNUSED,
};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{
    install_star_aux_hooks, run_inlist_stage_with_logs,
    virial_thm_rel_err_exceeds_warn_limit, write_pulse_data_to_case_dir,
    DefaultStarExtras, StarExtras,
};
use spyres_star::io::logs_writer::StarLogsWriter;
use spyres_star::io::model_io::{read_mod_str, write_mod_string};
use spyres_star::io::photo_io::{load_photo_bytes, write_photo_bytes};
use spyres_star::io::profile::{default_star_profile_specs, ProfilesIndex};
use spyres_star::mesh::functions::{
    num_mesh_functions, set_mesh_function_data, OtherMeshFunctionColumn,
    OtherMeshFunctionsHandle, OtherMeshFunctionsHook,
};
use spyres_star::mesh::support::{
    get_gval_info, set_delta_gval_max_with_controls,
    OtherMeshDeltaCoeffFactorHandle, OtherMeshDeltaCoeffFactorHook,
};
use spyres_star::micro::micro::{
    check_tau_with_report_ierr, do_net, resolve_model_net,
};
use spyres_star::micro::net::rates_warning_active;
use spyres_star::pulse::pulse::export_fgong;
use spyres_star::pulse::pulse::export_gyre;
use spyres_star::pulse::pulse::export_pulse_data_text;
use spyres_star::{
    apply_step_pre_physics, eval_surf_bc, load_zams_model,
    record_start_of_step_energy_integrals, set_hydro_vars, star_evolve_step,
    yrs_for_init_timestep, StarModel,
};

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_star_147_controls_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }
}

impl Drop for TempCaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn default_zams() -> StarModel {
    load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS")
}

struct TestMeshFunctionsHook;

impl OtherMeshFunctionsHook for TestMeshFunctionsHook {
    fn eval_other_mesh_functions(
        &self,
        model: &StarModel,
    ) -> Result<Vec<OtherMeshFunctionColumn>, StarError> {
        Ok(vec![OtherMeshFunctionColumn {
            name: String::from("test_q_fcn"),
            is_xa_function: false,
            vals: model.q.iter().map(|&q| 12.0 * q).collect(),
        }])
    }
}

struct TestDeltaFactorHook(f64);

impl OtherMeshDeltaCoeffFactorHook for TestDeltaFactorHook {
    fn eval_mesh_delta_coeff_factor(
        &self,
        _model: &StarModel,
        mesh_delta_coeff_factor: &mut [f64],
    ) -> Result<(), StarError> {
        for v in mesh_delta_coeff_factor.iter_mut() {
            *v *= self.0;
        }
        Ok(())
    }
}

struct TestMeshExtras(f64);

impl StarExtras for TestMeshExtras {
    fn other_mesh_functions_handle(&self) -> Option<OtherMeshFunctionsHandle> {
        Some(OtherMeshFunctionsHandle(Arc::new(TestMeshFunctionsHook)))
    }

    fn other_mesh_delta_coeff_factor_handle(
        &self,
    ) -> Option<OtherMeshDeltaCoeffFactorHandle> {
        Some(OtherMeshDeltaCoeffFactorHandle(Arc::new(
            TestDeltaFactorHook(self.0),
        )))
    }
}

#[test]
fn test_147_mesh_hooks_parsing_extras_installation_and_failures() {
    let tmp = TempCaseGuard::new("mesh_hooks");
    let path = tmp.root.join("inlist_mesh_hooks");
    fs::write(
        &path,
        "&controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         use_other_mesh_functions = .true.\n  \
         use_other_mesh_delta_coeff_factor = .true.\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    assert!(bundle.controls.mix_wind.use_other_mesh_functions);
    assert!(bundle.controls.mix_wind.use_other_mesh_delta_coeff_factor);

    let base_model = default_zams();
    let n_base =
        num_mesh_functions(&base_model).expect("base mesh function count");
    let mut base_check = base_model;
    base_check.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.mix_wind.use_other_mesh_delta_coeff_factor = false;
    }).unwrap();
    let dg_base = set_delta_gval_max_with_controls(
        &base_check,
        &base_check.controls.mix_wind,
        &base_check.xa,
    )
    .expect("base delta_gval_max");

    let mut no_hook =
        load_zams_model(bundle.controls.clone(), bundle.job.clone())
            .expect("zams");
    assert_eq!(
        num_mesh_functions(&no_hook).expect("default mesh function count"),
        n_base
    );
    let dg_no_hook = set_delta_gval_max_with_controls(
        &no_hook,
        &no_hook.controls.mix_wind,
        &no_hook.xa,
    )
    .expect("default delta_gval_max");
    assert_eq!(dg_no_hook.len(), dg_base.len());
    for (got, want) in dg_no_hook.iter().zip(&dg_base) {
        assert_eq!(got.to_bits(), want.to_bits());
    }

    let extras = TestMeshExtras(0.5);
    install_star_aux_hooks(&extras, &mut no_hook);
    let n_with = num_mesh_functions(&no_hook).expect("count with hook");
    assert_eq!(n_with, n_base + 1);
    let data = set_mesh_function_data(&no_hook, n_with).expect("mesh data");
    assert!(data.names.iter().any(|n| n == "test_q_fcn"));
    let col_idx = data
        .names
        .iter()
        .position(|n| n == "test_q_fcn")
        .expect("custom column");
    assert!((data.vals[col_idx] - 12.0 * no_hook.q[0]).abs() < 1.0e-12);

    let ginfo = get_gval_info(&no_hook, n_with).expect("get_gval_info");
    assert_eq!(ginfo.fcns.vals.len(), n_with * no_hook.nz);
    let dg = set_delta_gval_max_with_controls(
        &no_hook,
        &no_hook.controls.mix_wind,
        &no_hook.xa,
    )
    .expect("delta_gval_max with factor hook");
    assert!((dg[0] - 0.5 * dg_base[0]).abs() < 1.0e-12);

    let photo = write_photo_bytes(&no_hook);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(reloaded.controls.mix_wind.use_other_mesh_functions);
    assert!(reloaded.controls.mix_wind.use_other_mesh_delta_coeff_factor);

    let bad_path = tmp.root.join("inlist_bad_mesh_bool");
    fs::write(
        &bad_path,
        "&controls\n  use_other_mesh_functions = 'yes'\n/\n",
    )
    .expect("write bad bool");
    assert!(matches!(
        InlistBundle::from_file(&bad_path),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_147_virial_thm_rel_err_warning_gates_and_roundtrip() {
    assert!(
        (OutputControls::default().warn_when_large_virial_thm_rel_err - 0.01)
            .abs()
            < 1.0e-15
    );

    let tmp = TempCaseGuard::new("virial");
    let path = tmp.root.join("inlist_virial");
    fs::write(
        &path,
        "&controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         warn_when_large_virial_thm_rel_err = 0.05d0\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    assert!(
        (bundle.controls.output.warn_when_large_virial_thm_rel_err - 0.05)
            .abs()
            < 1.0e-15
    );

    let mut model =
        load_zams_model(bundle.controls.clone(), bundle.job.clone())
            .expect("zams");
    model.aux.step_hist.virial_thm_p_avg = 1.0e48;
    model.aux.step_hist.total_gravitational_energy_end = -1.1e48;
    let err = virial_thm_rel_err_exceeds_warn_limit(&model)
        .expect("0.10 > 0.05 threshold");
    assert!((err - 0.1).abs() < 1.0e-12);

    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.output.warn_when_large_virial_thm_rel_err = 0.2;
    }).unwrap();
    assert_eq!(virial_thm_rel_err_exceeds_warn_limit(&model), None);

    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.output.warn_when_large_virial_thm_rel_err = 0.05;
    }).unwrap();
    // Guard each mutating flag matches `run_star_support.f90:707-715`.
    let mut rot = model.clone();
    rot.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.rotation_flag = true;
    }).unwrap();
    assert_eq!(virial_thm_rel_err_exceeds_warn_limit(&rot), None);

    let mut u_on = model.clone();
    u_on.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    assert_eq!(virial_thm_rel_err_exceeds_warn_limit(&u_on), None);

    let mut v_on = model.clone();
    v_on.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.v_flag = true;
    }).unwrap();
    assert_eq!(virial_thm_rel_err_exceeds_warn_limit(&v_on), None);

    let mut mc_on = model.clone();
    mc_on.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.use_mass_corrections = true;
    }).unwrap();
    assert_eq!(virial_thm_rel_err_exceeds_warn_limit(&mc_on), None);

    let mut core_m = model.clone();
    core_m.m_center = 0.1 * M_SUN;
    assert_eq!(virial_thm_rel_err_exceeds_warn_limit(&core_m), None);

    let mut wind = model.clone();
    wind.mstar_dot = -1.0e20;
    assert_eq!(virial_thm_rel_err_exceeds_warn_limit(&wind), None);

    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(
        (reloaded.controls.output.warn_when_large_virial_thm_rel_err - 0.05)
            .abs()
            < 1.0e-15
    );

    let bad = tmp.root.join("inlist_bad_virial");
    fs::write(
        &bad,
        "&controls\n  warn_when_large_virial_thm_rel_err = 'huge'\n/\n",
    )
    .expect("write bad");
    assert!(matches!(
        InlistBundle::from_file(&bad),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_147_limit_initial_dt_and_set_initial_center_behavior() {
    assert!(!StarJobControls::default().limit_initial_dt);
    let tmp = TempCaseGuard::new("init_dt");

    let cap_inlist = tmp.root.join("inlist_cap_dt");
    fs::write(
        &cap_inlist,
        "&star_job\n  limit_initial_dt = .true.\n  \
         years_for_initial_dt = 0.5d0\n  \
         set_initial_v_center = .true.\n  new_v_center = 1.25d6\n  \
         set_initial_l_center = .true.\n  new_l_center = 2.5d0\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n/\n",
    )
    .expect("write cap inlist");
    let bundle_cap = InlistBundle::from_file(&cap_inlist).expect("parse cap");
    assert!(bundle_cap.job.limit_initial_dt);
    let mut extras = DefaultStarExtras;
    let mut large_dt_model = default_zams();
    large_dt_model.dt_next = 100.0 * SECYER;
    let capped = init_or_update_model_from_bundle(
        &bundle_cap,
        Some(large_dt_model),
        &mut extras,
    )
    .expect("init capped model");
    assert!((capped.dt_next - 0.5 * SECYER).abs() < 1.0e-6);
    assert!((capped.v_center - 1.25e6).abs() < 1.0e-6);
    assert!((capped.l_center - 2.5 * L_SUN).abs() < 1.0e-6 * L_SUN);

    // Unlike `set_initial_dt`, `limit_initial_dt` must never enlarge a smaller `dt_next`.
    let big_cap_inlist = tmp.root.join("inlist_big_cap_dt");
    fs::write(
        &big_cap_inlist,
        "&star_job\n  limit_initial_dt = .true.\n  \
         seconds_for_initial_dt = 1.0d12\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n/\n",
    )
    .expect("write big cap");
    let bundle_big = InlistBundle::from_file(&big_cap_inlist).expect("parse");
    let mut small_dt_model = default_zams();
    small_dt_model.dt_next = 500.0;
    let preserved = init_or_update_model_from_bundle(
        &bundle_big,
        Some(small_dt_model),
        &mut extras,
    )
    .expect("init preserved dt");
    assert!((preserved.dt_next - 500.0).abs() < 1.0e-12);

    let photo = write_photo_bytes(&capped);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(reloaded.job.limit_initial_dt);

    let bad = tmp.root.join("inlist_bad_limit_dt");
    fs::write(&bad, "&star_job\n  limit_initial_dt = 7\n/\n")
        .expect("write bad");
    assert!(matches!(
        InlistBundle::from_file(&bad),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_147_inject_extra_ergs_sec_analytic_envelope_and_limits() {
    let mw_def = StarControls::default().mix_wind;
    assert_eq!(mw_def.inject_extra_ergs_sec, 0.0);
    assert_eq!(mw_def.base_of_inject_extra_ergs_sec, 0.0);
    assert_eq!(mw_def.total_mass_for_inject_extra_ergs_sec, 0.0);
    assert_eq!(mw_def.start_time_for_inject_extra_ergs_sec, -1.0e99);
    assert_eq!(mw_def.duration_for_inject_extra_ergs_sec, -1.0);
    assert_eq!(mw_def.inject_until_reach_model_with_total_energy, 1.0e99);

    let tmp = TempCaseGuard::new("inject_ergs");
    let path = tmp.root.join("inlist_inject");
    fs::write(
        &path,
        "&kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         inject_extra_ergs_sec = 0.0d0\n  \
         base_of_inject_extra_ergs_sec = -1.0d0\n  \
         total_mass_for_inject_extra_ergs_sec = 0.25d0\n  \
         start_time_for_inject_extra_ergs_sec = 10.0d0\n  \
         duration_for_inject_extra_ergs_sec = 100.0d0\n  \
         inject_until_reach_model_with_total_energy = 1.0d50\n/\n",
    )
    .expect("write inject inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    let mut model =
        load_zams_model(bundle.controls.clone(), bundle.job.clone())
            .expect("zams");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.aux.need_to_setvars = false;
    record_start_of_step_energy_integrals(&mut model);
    let e_init = model.aux.step_hist.total_energy_initial;
    let target_ergs = 1.0e50 - e_init;

    // 1. Before `start_time`: zero heating.
    model.time_old_sec = 0.0;
    model.time_sec = 5.0;
    apply_step_pre_physics(&mut model, 5.0).expect("before start");
    assert!(model.aux.extra_heat.iter().all(|&x| x == 0.0));

    // 2. Partial overlap step across `start_time = 10.0`: dt = 15, [5, 20].
    model.time_old_sec = 5.0;
    model.time_sec = 20.0;
    apply_step_pre_physics(&mut model, 15.0).expect("partial overlap");
    let expected_rate = target_ergs / 100.0;
    assert!(
        ((model.controls.mix_wind.inject_extra_ergs_sec - expected_rate)
            / expected_rate)
            .abs()
            < 1.0e-12
    );
    let total_lum: f64 = model
        .dm
        .iter()
        .zip(&model.aux.extra_heat)
        .map(|(&dm, &eps)| dm * eps)
        .sum();
    let expected_step_lum = expected_rate * (10.0 / 15.0);
    assert!(
        ((total_lum - expected_step_lum) / expected_step_lum).abs() < 1.0e-12,
        "got {total_lum:.12e} vs {expected_step_lum:.12e}"
    );
    // Cells wholly outside `qmax = 0.25` stay zero.
    assert!((0..model.nz - 1)
        .all(|k| model.q[k + 1] < 0.25 || model.aux.extra_heat[k] == 0.0));

    // 3. Remaining-energy cap: `left_to_inject = 2.0e48 < rate * dt`.
    model.time_old_sec = 20.0;
    model.time_sec = 30.0;
    model.aux.step_hist.total_energy_old = 1.0e50 - 2.0e48;
    apply_step_pre_physics(&mut model, 10.0).expect("left_to_inject cap");
    let capped_lum: f64 = model
        .dm
        .iter()
        .zip(&model.aux.extra_heat)
        .map(|(&dm, &eps)| dm * eps)
        .sum();
    assert!(((capped_lum - 2.0e47) / 2.0e47).abs() < 1.0e-12);

    // 4. After `end_time = 110`: leftover heating clears cleanly to 0.
    model.time_old_sec = 120.0;
    model.time_sec = 130.0;
    apply_step_pre_physics(&mut model, 10.0).expect("after end_time");
    assert!(model.aux.extra_heat.iter().all(|&x| x == 0.0));
}

#[test]
fn test_147_inject_extra_ergs_sec_fallback_region_error_and_roundtrip() {
    let mut model = default_zams();
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.aux.need_to_setvars = false;
    record_start_of_step_energy_integrals(&mut model);
    let e_init = model.aux.step_hist.total_energy_initial;
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.mix_wind.inject_until_reach_model_with_total_energy = 1.0e50;
    }).unwrap();
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.mix_wind.total_mass_for_inject_extra_ergs_sec = 0.25;
        __cfg.mix_wind.base_of_inject_extra_ergs_sec = -1.0;
        __cfg.mix_wind.duration_for_inject_extra_ergs_sec = -1.0;
        __cfg.max_age_in_seconds = None;
        __cfg.ts_stop.max_age_in_days = 10.0;
        __cfg.mix_wind.start_time_for_inject_extra_ergs_sec = 0.0;
    }).unwrap();
    model.aux.step_hist.total_energy_old = e_init;
    model.time_old_sec = 0.0;
    model.time_sec = SECDAY;
    apply_step_pre_physics(&mut model, SECDAY).expect("max_age_in_days");
    let target_ergs = 1.0e50 - e_init;
    let expected_days_rate = target_ergs / (10.0 * SECDAY);
    assert!(
        ((model.controls.mix_wind.inject_extra_ergs_sec - expected_days_rate)
            / expected_days_rate)
            .abs()
            < 1.0e-12
    );

    // Zero injection span (`qmin == 1 == qmax`, `qspan == 0`) divides by zero
    // and fails `is_bad(extra)`, a `mesa_error` stop
    // (`star/private/evolve.f90:1725-1729`).
    let base_inj = model.mstar / M_SUN;
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.mix_wind.base_of_inject_extra_ergs_sec = base_inj;
    }).unwrap();
    assert!(matches!(
        apply_step_pre_physics(&mut model, SECDAY),
        Err(StarError::InvalidInput(_))
    ));

    // Past the stellar surface (`base_of_inject_extra_ergs_sec > M_star`),
    // `qmax - qmin < 0` yields finite negative `extra` and the zone loop
    // skips every cell cleanly with zero heating (`evolve.f90:1716-1743`).
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.mix_wind.base_of_inject_extra_ergs_sec = 5.0;
    }).unwrap();
    apply_step_pre_physics(&mut model, SECDAY)
        .expect("qmin > 1 skips all cells cleanly");
    assert!(model.aux.extra_heat.iter().all(|&x| x == 0.0));

    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(
        (reloaded.controls.mix_wind.base_of_inject_extra_ergs_sec - 5.0).abs()
            < 1.0e-15
    );
    assert!(
        (reloaded
            .controls
            .mix_wind
            .total_mass_for_inject_extra_ergs_sec
            - 0.25)
            .abs()
            < 1.0e-15
    );
}

#[test]
fn test_147_add_atmosphere_to_pulse_data_fgong_and_roundtrip() {
    assert!(!StarControls::default().add_atmosphere_to_pulse_data);
    let tmp = TempCaseGuard::new("pulse_atm");
    let path = tmp.root.join("inlist_pulse_atm");
    fs::write(
        &path,
        "&controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         atm_option = 'T_tau'\n  atm_T_tau_relation = 'Trampedach_solar'\n  \
         atm_T_tau_opacity = 'varying'\n  pulse_data_format = 'FGONG'\n  \
         add_atmosphere_to_pulse_data = .true.\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    assert!(bundle.controls.add_atmosphere_to_pulse_data);

    let mut model =
        load_zams_model(bundle.controls.clone(), bundle.job.clone())
            .expect("zams");
    // `finish_load_model` ends in `do_report` -> `set_phot_info`
    // (`star/private/init.f90:1046`, `read_model.f90:198`, `report.f90:327`).
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut model);
    let with_atm = export_pulse_by_format(&model, "FGONG");
    let direct_atm =
        export_fgong(&model, true, false, true).expect("fgong direct atm");
    assert_eq!(with_atm, direct_atm);

    let mut no_atm_model = model.clone();
    no_atm_model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.add_atmosphere_to_pulse_data = false;
    }).unwrap();
    let without_atm = export_pulse_by_format(&no_atm_model, "FGONG");
    assert!(with_atm.len() > without_atm.len());

    // Enabling `add_atmosphere_to_pulse_data` on GYRE/OSC now attaches T_tau atmosphere points.
    let gyre_atm = export_pulse_by_format(&model, "GYRE");
    let gyre_no_atm = export_pulse_by_format(&no_atm_model, "GYRE");
    assert!(gyre_atm.lines().count() > gyre_no_atm.lines().count());

    let osc_atm = export_pulse_by_format(&model, "OSC");
    let osc_no_atm = export_pulse_by_format(&no_atm_model, "OSC");
    assert!(osc_atm.lines().count() > osc_no_atm.lines().count());

    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(reloaded.controls.add_atmosphere_to_pulse_data);
}

#[test]
fn test_147_report_ierr_and_warn_rates_for_high_temp_behavior() {
    let def_out = OutputControls::default();
    assert!(!def_out.report_ierr);
    assert!(def_out.warn_rates_for_high_temp);

    let tmp = TempCaseGuard::new("ierr_rates");
    let path = tmp.root.join("inlist_ierr_rates");
    fs::write(
        &path,
        "&controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         report_ierr = .true.\n  warn_rates_for_high_temp = .false.\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    assert!(bundle.controls.output.report_ierr);
    assert!(!bundle.controls.output.warn_rates_for_high_temp);

    let mut model =
        load_zams_model(bundle.controls.clone(), bundle.job.clone())
            .expect("zams");
    check_tau_with_report_ierr(&model).expect("valid tau passes");

    let mut bad_tau = model.clone();
    bad_tau.rmid[0] = 0.0;
    assert!(matches!(
        check_tau_with_report_ierr(&bad_tau),
        Err(StarError::MicrophysicsError(_))
    ));
    bad_tau.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.output.report_ierr = false;
    }).unwrap();
    assert!(matches!(
        check_tau_with_report_ierr(&bad_tau),
        Err(StarError::MicrophysicsError(_))
    ));

    // `warn_rates_for_high_temp`: the control, except during the solver
    // iterations, when `newt` turns it off
    // (star/private/struct_burn_mix.f90:789-796). The per-evaluation line
    // itself is written by the rates evaluation
    // (rates/private/rates_support.f90:90-93).
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.output.warn_rates_for_high_temp = false;
    }).unwrap();
    assert!(!rates_warning_active(&model));
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.output.warn_rates_for_high_temp = true;
    }).unwrap();
    assert!(rates_warning_active(&model));
    model.aux.doing_solver_iterations = true;
    assert!(!rates_warning_active(&model));
    model.aux.doing_solver_iterations = false;
    model.aux.doing_struct_burn_mix = true;
    assert!(rates_warning_active(&model));
    model.aux.doing_struct_burn_mix = false;

    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(reloaded.controls.output.report_ierr);
    assert!(reloaded.controls.output.warn_rates_for_high_temp);
}

#[test]
fn test_147_inventory_parity_and_excluded_keys_still_rejected() {
    for key in [
        "limit_initial_dt",
        "save_pulse_data_filename",
        "save_pulse_data_when_terminate",
        "set_initial_l_center",
        "set_initial_v_center",
    ] {
        assert!(STAR_JOB_SUPPORTED.contains(&key), "{key} missing");
        assert!(!STAR_JOB_UNUSED.contains(&key), "{key} still in unused");
    }
    for key in [
        "add_atmosphere_to_pulse_data",
        "add_center_point_to_pulse_data",
        "atm_off_table_option",
        "base_of_inject_extra_ergs_sec",
        "duration_for_inject_extra_ergs_sec",
        "inject_extra_ergs_sec",
        "inject_until_reach_model_with_total_energy",
        "max_dt_yrs_for_velocity_logt_lower_bound",
        "max_safe_logt_for_rates",
        "report_ierr",
        "start_time_for_inject_extra_ergs_sec",
        "total_mass_for_inject_extra_ergs_sec",
        "use_other_mesh_delta_coeff_factor",
        "use_other_mesh_functions",
        "warn_rates_for_high_temp",
        "warn_when_large_virial_thm_rel_err",
        "write_pulse_data_with_profile",
    ] {
        assert!(CONTROLS_SUPPORTED.contains(&key), "{key} missing");
        assert!(!CONTROLS_UNUSED.contains(&key), "{key} still in unused");
    }

    // Keys outside our crate/file scope (and invalid options on supported
    // keys) must remain strictly rejected.
    let tmp = TempCaseGuard::new("excluded");
    // (`mesa_dir` left this list when it became a supported
    // installation-location key, `#548`.)
    for (idx, body) in [
        "&controls\n  atm_off_table_option = 'simple'\n/\n",
        "&controls\n  fill_arrays_with_nans = .true.\n/\n",
        // A non-logical value for a `.false.`-only key is not accepted.
        "&controls\n  fill_arrays_with_nans = 'yes'\n/\n",
        // Unknown strings stop upstream `get_vs_value` / `get_mui_value`
        // (`rates/public/rates_lib.f90:930-971`).
        "&star_job\n  electron_coulomb_corrections = 'itoh2002'\n/\n",
        "&star_job\n  ion_coulomb_corrections = 'PCR2010'\n/\n",
        // `rates_init` fails when the special weak files cannot be opened
        // (`rates/private/load_ecapture.f90:66-69`).
        "&star_job\n  use_special_weak_rates = .true.\n  special_weak_states_file = 'missing.states'\n/\n",
    ]
    .iter()
    .enumerate()
    {
        let p = tmp.root.join(format!("inlist_excl_{idx}"));
        fs::write(&p, body).expect("write");
        assert!(
            InlistBundle::from_file(&p).is_err(),
            "excluded key must fail strict validation: {body}"
        );
    }
}

#[test]
fn test_147_dt_next_unclipped_mod_save_and_init_fallback() {
    let mut model = default_zams();
    assert_eq!(model.aux.step_hist.dt_next_unclipped, -1.0);

    // Take one step landing exactly on `max_age` so `dt_next` clips to `0`
    // while `dt_next_unclipped` retains the pre-clip timestep (`evolve.f90:2077`).
    let step_yrs = 100.0;
    model.dt_next = step_yrs * SECYER;
    let max_age = model.star_age + step_yrs;
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.max_age = max_age;
    }).unwrap();
    let rep = star_evolve_step(&mut model, false, false, true)
        .expect("step to max_age");
    assert_eq!(rep.dt_next, 0.0);
    assert_eq!(model.dt_next, 0.0);
    let unclipped = model.aux.step_hist.dt_next_unclipped;
    assert!(
        unclipped > 0.0,
        "expected positive dt_next_unclipped before max_age clip, got {unclipped}"
    );

    // 1. `.mod` export writes `dt_next_unclipped` rather than clipped `0`
    // (`write_model.f90:229`).
    let mod_text = write_mod_string(&model).expect("write .mod");
    let from_mod =
        read_mod_str(&mod_text, (*model.controls).clone(), (*model.job).clone())
            .expect("read .mod");
    assert!(
        (from_mod.dt_next - unclipped).abs() <= 1.0e-12 * unclipped,
        "expected saved .mod dt_next={unclipped:.12e}, got {:.12e}",
        from_mod.dt_next
    );

    // 2. `.photo` roundtrip preserves `dt_next_unclipped`.
    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(
        (reloaded.aux.step_hist.dt_next_unclipped - unclipped).abs() <= 1.0e-15
    );

    // 3. Multi-stage in-memory handoff restores `dt_next_unclipped` and resets
    // `dt_next_unclipped` to `-1` (`init.f90:558`).
    let tmp = TempCaseGuard::new("dt_unclipped");
    let s2_inlist = tmp.root.join("inlist_stage2");
    fs::write(
        &s2_inlist,
        "&kap\n  Zbase = 0.02d0\n/\n&controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n/\n",
    )
    .expect("write s2");
    let s2_bundle = InlistBundle::from_file(&s2_inlist).expect("parse s2");
    let mut extras = DefaultStarExtras;
    let carried = init_or_update_model_from_bundle(
        &s2_bundle,
        Some(model.clone()),
        &mut extras,
    )
    .expect("carry over clipped model");
    assert!((carried.dt_next - unclipped).abs() <= 1.0e-12 * unclipped);
    assert_eq!(carried.aux.step_hist.dt_next_unclipped, -1.0);

    // 4. A saved `.mod` with `dt_next = 0` keeps it: the fallback to
    // `yrs_for_init_timestep` after `do_read_saved_model` applies only to
    // `dt_next < 0` (`star/private/init.f90:932`).
    let mut replaced_zero = false;
    let zero_mod: String = mod_text
        .lines()
        .map(|line| {
            if line.trim_start().starts_with("dt_next (seconds)") {
                replaced_zero = true;
                "    dt_next (seconds)       0.0000000000000000E+00"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    assert!(replaced_zero, "dt_next (seconds) line missing in .mod");
    fs::write(tmp.root.join("zero_dt.mod"), zero_mod).expect("write zero mod");
    let load_zero_inlist = tmp.root.join("inlist_load_zero");
    fs::write(
        &load_zero_inlist,
        "&star_job\n  load_saved_model = .true.\n  load_model_filename = 'zero_dt.mod'\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n/\n",
    )
    .expect("write zero load inlist");
    let zero_bundle =
        InlistBundle::from_file(&load_zero_inlist).expect("parse zero load");
    let from_zero_mod =
        init_or_update_model_from_bundle(&zero_bundle, None, &mut extras)
            .expect("init zero dt mod");
    assert_eq!(from_zero_mod.dt_next.to_bits(), 0.0_f64.to_bits());

    // 5. Existing model with both `dt_next <= 0` and `dt_next_unclipped <= 0`
    // also applies `yrs_for_init_timestep` fallback.
    let mut no_dt_model = model;
    no_dt_model.dt_next = 0.0;
    no_dt_model.aux.step_hist.dt_next_unclipped = -1.0;
    let fallback = init_or_update_model_from_bundle(
        &s2_bundle,
        Some(no_dt_model),
        &mut extras,
    )
    .expect("init fallback existing model");
    let expected_fallback =
        yrs_for_init_timestep(fallback.controls.initial_mass) * SECYER;
    assert!(
        (fallback.dt_next - expected_fallback).abs()
            <= 1.0e-15 * expected_fallback
    );
}

fn eval_raw_rates_helper(
    g: &NetGeneralInfo,
    log_t: f64,
) -> Result<(Vec<f64>, Vec<f64>), NetError> {
    let n_rxn = g.num_reactions;
    let mut r = vec![0.0; n_rxn];
    let mut dr_dt = vec![0.0; n_rxn];
    let mut dr_drho = vec![0.0; n_rxn];
    // `raw_rate_factor(1:num_reactions)` (`rates_support.f90:39`), all 1.
    let rate_factors = vec![1.0; n_rxn];
    let temp = spyres_math::exp(log_t * LN10);
    g.eval_raw_rates_from_tables(
        0.5,
        log_t,
        temp,
        1.0e6,
        &rate_factors,
        &mut r,
        &mut dr_dt,
        &mut dr_drho,
    )?;
    Ok((r, dr_dt))
}

#[test]
fn test_147_max_safe_logt_for_rates_clamping_and_net_behavior() {
    assert_eq!(MAX_SAFE_LOGT_FOR_RATES, 10.0);
    assert_eq!(OutputControls::default().max_safe_logt_for_rates, 10.0);

    let tmp = TempCaseGuard::new("max_safe_logt");
    let path = tmp.root.join("inlist_logt");
    fs::write(
        &path,
        "&kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         max_safe_logT_for_rates = 10.5d0\n/\n",
    )
    .expect("write logt inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    assert_eq!(bundle.controls.output.max_safe_logt_for_rates, 10.5);

    let bad = tmp.root.join("inlist_bad_logt");
    fs::write(&bad, "&controls\n  max_safe_logT_for_rates = 'nope'\n/\n")
        .expect("write bad");
    assert!(matches!(
        InlistBundle::from_file(&bad),
        Err(StarError::InvalidInput(_))
    ));

    // Verify `NetGeneralInfo::eval_raw_rates_from_tables` honors `max_safe_logt_for_rates`:
    // at default `10.0`, `logT = 10.1` clamps to `10.0` with zero `d/dT`; at `10.5`,
    // `logT = 10.1` evaluates unclipped (non-zero `d/dT`), while
    // `logT = 10.4 > RATTAB_THI` fails loudly (`rates_support.f90:96-137`).
    let g_def = NetGeneralInfo::from_name("basic.net").expect("basic.net");
    assert_eq!(g_def.max_safe_logt_for_rates, 10.0);
    let mut g_hi = g_def.clone();
    g_hi.max_safe_logt_for_rates = 10.5;

    let (r_at_10, dr_dt_10) =
        eval_raw_rates_helper(&g_def, 10.0).expect("eval 10.0");
    assert!(dr_dt_10.iter().all(|&v| v == 0.0));

    let (r_clamped, dr_dt_clamped) =
        eval_raw_rates_helper(&g_def, 10.1).expect("eval 10.1 clamped");
    assert_eq!(r_clamped, r_at_10);
    assert!(dr_dt_clamped.iter().all(|&v| v == 0.0));

    let (r_unclipped, dr_dt_unclipped) =
        eval_raw_rates_helper(&g_hi, 10.1).expect("eval 10.1 unclipped");
    assert!(r_unclipped
        .iter()
        .zip(&r_at_10)
        .any(|(&a, &b)| (a - b).abs() > 0.0));
    assert!(dr_dt_unclipped.iter().any(|&v| v != 0.0));

    const {
        assert!(10.4 > RATTAB_THI);
    }
    assert!(matches!(
        eval_raw_rates_helper(&g_hi, 10.4),
        Err(NetError::IntegrationError(_))
    ));

    let temp_10_1 = spyres_math::exp(10.1 * LN10);

    // Verify `resolve_model_net` and `do_net`
    // propagate `output.max_safe_logt_for_rates` cleanly end-to-end.
    let mut model =
        load_zams_model(bundle.controls.clone(), bundle.job.clone())
            .expect("zams");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.max_logt_for_net = 11.0;
    }).unwrap();
    model.ln_t[0] = 10.1 * LN10;
    model.t[0] = temp_10_1;
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.output.warn_rates_for_high_temp = true;
        __cfg.output.max_safe_logt_for_rates = 10.5;
    }).unwrap();

    let net_hi = resolve_model_net(&model).expect("resolve 10.5");
    assert_eq!(net_hi.max_safe_logt_for_rates, 10.5);
    do_net(&mut model, &net_hi, false).expect("do_net 10.5");
    let eps_hi = model.eps_nuc[0];
    let deps_dt_hi = model.d_epsnuc_dlnt[0];

    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.output.max_safe_logt_for_rates = 10.0;
    }).unwrap();
    let net_lo = resolve_model_net(&model).expect("resolve 10.0");
    assert_eq!(net_lo.max_safe_logt_for_rates, 10.0);
    do_net(&mut model, &net_lo, false).expect("do_net 10.0");
    assert!((eps_hi - model.eps_nuc[0]).abs() > 0.0);
    assert!((deps_dt_hi - model.d_epsnuc_dlnt[0]).abs() > 0.0);

    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert_eq!(reloaded.controls.output.max_safe_logt_for_rates, 10.0);
}

#[test]
fn test_147_max_dt_yrs_for_velocity_logt_lower_bound_behavior() {
    assert_eq!(
        StarControls::default().max_dt_yrs_for_velocity_logt_lower_bound,
        1.0e99
    );
    let tmp = TempCaseGuard::new("vel_logt_dt");
    let path = tmp.root.join("inlist_vel_dt");
    fs::write(
        &path,
        "&star_job\n  change_v_flag = .true.\n  new_v_flag = .true.\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         velocity_logT_lower_bound = 8.0d0\n  \
         max_dt_yrs_for_velocity_logT_lower_bound = 0.1d0\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    assert_eq!(bundle.controls.velocity_logt_lower_bound, 8.0);
    assert_eq!(
        bundle.controls.max_dt_yrs_for_velocity_logt_lower_bound,
        0.1
    );

    let bad = tmp.root.join("inlist_bad_vel_dt");
    fs::write(
        &bad,
        "&controls\n  max_dt_yrs_for_velocity_logT_lower_bound = 'bad'\n/\n",
    )
    .expect("write bad");
    assert!(matches!(
        InlistBundle::from_file(&bad),
        Err(StarError::InvalidInput(_))
    ));

    let mut extras = DefaultStarExtras;
    let mut model = init_or_update_model_from_bundle(
        &bundle,
        Some(default_zams()),
        &mut extras,
    )
    .expect("init v_flag model");
    model.layout =
        VarLayout::with_flags(model.species, true, false, false, false);
    model.v[0] = 2.0e5;
    model.v_start[0] = 2.0e5;
    model.aux.dxh_lnr[0] = 0.0;
    model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.velocity_q_upper_bound = 1.0e99;
        __cfg.velocity_tau_lower_bound = -1.0e99;
    }).unwrap();
    let i_dlnr = model.layout.i_dlnr_dt.expect("i_dlnr_dt");
    let nvar = model.layout.nvar(true);
    let x_scale = vec![1.0; model.nz * nvar];

    // 1. `dt = 0.05 yr < max_dt_yrs = 0.1 yr` -> `force_zero_v` populates `v00 / csound_start`
    //    partials while leaving `equ` zeroed per upstream `#1258`.
    model.dt = 0.05 * SECYER;
    let iv = model.layout.i_v.expect("i_v");
    let mut sys_small = HenyeySystem::new(model.nz, nvar, x_scale.clone());
    do1_radius_eqn(&model, 0, &mut sys_small).expect("do1_radius_eqn");
    assert_eq!(sys_small.equ[i_dlnr].to_bits(), 0.0_f64.to_bits());
    let expected_dv = 1.0 / model.aux.csound_start[0];
    assert!(
        (sys_small.dblk[i_dlnr * nvar + iv] - expected_dv).abs() < 1.0e-18,
        "got {:.12e} vs {expected_dv:.12e}",
        sys_small.dblk[i_dlnr * nvar + iv]
    );

    // 2. `dt = 0.20 yr >= max_dt_yrs = 0.1 yr` -> normal radius-velocity equation.
    model.dt = 0.20 * SECYER;
    let mut sys_large = HenyeySystem::new(model.nz, nvar, x_scale);
    do1_radius_eqn(&model, 0, &mut sys_large).expect("do1_radius_eqn");
    let r_start = spyres_math::exp(model.ln_r_start[0]);
    let expected_normal = model.v[0] * model.dt / r_start
        - spyres_math::expm1(model.aux.dxh_lnr[0]);
    assert!(
        (sys_large.equ[i_dlnr] - expected_normal).abs() < 1.0e-12,
        "got {:.12e} vs {expected_normal:.12e}",
        sys_large.equ[i_dlnr]
    );
    assert!(sys_large.equ[i_dlnr].abs() > 1.0e-6);

    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert_eq!(
        reloaded.controls.max_dt_yrs_for_velocity_logt_lower_bound,
        0.1
    );
}

#[test]
fn test_147_pulse_center_profile_sidecar_and_terminate_save() {
    let def_c = StarControls::default();
    let def_j = StarJobControls::default();
    assert!(def_c.add_center_point_to_pulse_data);
    assert!(!def_c.write_pulse_data_with_profile);
    assert!(!def_j.save_pulse_data_when_terminate);
    assert_eq!(def_j.save_pulse_data_filename, "undefined");

    let tmp = TempCaseGuard::new("pulse_controls");
    let inlist_path = tmp.root.join("inlist_pulse_full");
    fs::write(
        &inlist_path,
        "&star_job\n  save_pulse_data_when_terminate = .true.\n  \
         save_pulse_data_filename = 'term_pulse.gyre'\n  \
         write_profile_when_terminate = .true.\n  \
         filename_for_profile_when_terminate = 'LOGS/term_profile.data'\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = 1.0d0\n  initial_z = 0.02d0\n  \
         max_model_number = 1\n  write_pulse_data_with_profile = .true.\n  \
         add_center_point_to_pulse_data = .false.\n  \
         pulse_data_format = 'GYRE'\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("strict parse");
    assert!(bundle.job.save_pulse_data_when_terminate);
    assert_eq!(bundle.job.save_pulse_data_filename, "term_pulse.gyre");
    assert!(bundle.controls.write_pulse_data_with_profile);
    assert!(!bundle.controls.add_center_point_to_pulse_data);

    let mut model =
        load_zams_model(bundle.controls.clone(), bundle.job.clone())
            .expect("zams");
    // `finish_load_model` ends in `do_report` -> `set_phot_info`
    // (`star/private/init.f90:1046`, `read_model.f90:198`, `report.f90:327`).
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut model);
    // 1. `add_center_point_to_pulse_data`: exact center-point omission vs direct `export_gyre`.
    let no_center = export_pulse_with_controls(&model);
    assert_eq!(
        no_center,
        export_gyre(&model, false, false, false).expect("direct no-center")
    );
    let with_center = export_pulse_by_format(&model, "GYRE");
    let n_no = no_center.lines().count();
    let n_with = with_center.lines().count();
    assert_eq!(n_with, n_no + 1);

    // 2. `ProfilesIndex::save_profile` writes `<prof>.<format>` sidecar when enabled.
    let mut prof_idx = ProfilesIndex::default();
    let log_dir = tmp.root.join("SIDE_LOGS");
    let specs = default_star_profile_specs();
    let prof_path = prof_idx
        .save_profile(&model, &specs, &log_dir, 1)
        .expect("save profile + sidecar");
    let sidecar_path = format!("{}.GYRE", prof_path.display());
    assert_eq!(
        fs::read_to_string(&sidecar_path).expect("read sidecar"),
        no_center
    );

    // 3. `save_pulse_data_when_terminate` + `write_profile_when_terminate` via `run_inlist_stage`.
    let mut extras = DefaultStarExtras;
    let mut logs =
        StarLogsWriter::for_stage(&model, &tmp.root, &tmp.root, None, None)
            .expect("logs writer");
    let rep = run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        None,
        Some(&mut logs),
    )
    .unwrap_or_else(|e| panic!("unexpected error: {e}"));
    let _ = rep;
    let expected_term = export_pulse_with_controls(&model);
    assert_eq!(
        fs::read_to_string(tmp.root.join("term_pulse.gyre"))
            .expect("term pulse file"),
        expected_term
    );
    assert_eq!(
        fs::read_to_string(tmp.root.join("LOGS/term_profile.data.GYRE"))
            .expect("term profile sidecar"),
        expected_term
    );

    // `write_pulse_data_to_case_dir` must reject `"undefined"` / empty filename loudly.
    assert!(matches!(
        write_pulse_data_to_case_dir(&model, &tmp.root, "undefined"),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        write_pulse_data_to_case_dir(&model, &tmp.root, ""),
        Err(StarError::InvalidInput(_))
    ));

    let photo = write_photo_bytes(&model);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert!(reloaded.controls.write_pulse_data_with_profile);
    assert!(!reloaded.controls.add_center_point_to_pulse_data);
    assert!(reloaded.job.save_pulse_data_when_terminate);
    assert_eq!(reloaded.job.save_pulse_data_filename, "term_pulse.gyre");
}

#[test]
fn test_147_atm_off_table_option_parse_and_c13_pocket() {
    assert!(CONTROLS_SUPPORTED.contains(&"atm_off_table_option"));
    assert!(!CONTROLS_UNUSED.contains(&"atm_off_table_option"));
    assert_eq!(StarControls::default().atm_off_table_option, "T_tau");

    let tmp = TempCaseGuard::new("atm_off_table_parse");

    // 1. Strict parsing accepts `'T_tau'` and `''` case-sensitively and
    // rejects `'simple'`, `'t_tau'`, and `' T_tau'` loudly.
    let p_ttau = tmp.root.join("inlist_ttau");
    fs::write(
        &p_ttau,
        "&controls\n  atm_option = 'table'\n  atm_table = 'photosphere'\n  \
         atm_off_table_option = 'T_tau'\n/\n",
    )
    .expect("write ttau inlist");
    let b_ttau = InlistBundle::from_file(&p_ttau).expect("parse T_tau");
    assert_eq!(b_ttau.controls.atm_off_table_option, "T_tau");

    let p_blank = tmp.root.join("inlist_blank");
    fs::write(
        &p_blank,
        "&controls\n  atm_option = 'table'\n  atm_table = 'photosphere'\n  \
         atm_off_table_option = ''\n/\n",
    )
    .expect("write blank inlist");
    let b_blank = InlistBundle::from_file(&p_blank).expect("parse empty ''");
    assert_eq!(b_blank.controls.atm_off_table_option, "");

    for (idx, bad) in ["simple", "t_tau", " T_tau"].iter().enumerate() {
        let p_bad = tmp.root.join(format!("inlist_bad_{idx}"));
        fs::write(
            &p_bad,
            format!("&controls\n  atm_off_table_option = '{bad}'\n/\n"),
        )
        .expect("write bad inlist");
        let err = InlistBundle::from_file(&p_bad)
            .expect_err("invalid atm_off_table_option must fail loudly");
        assert!(
            matches!(err, StarError::InvalidInput(_)),
            "expected InvalidInput for '{bad}', got {err}"
        );
    }

    // 2. Strict parse (`allow_unsupported_controls = false`) of upstream
    // `star/test_suite/c13_pocket` passes with zero unsupported controls.
    if let Some(c13_dir) =
        spyres_utils::require_mesa_test_input_path("star/test_suite/c13_pocket")
    {
        let stages = parse_rn_stages(&c13_dir, false)
            .expect("parse c13_pocket rn stages");
        let mut saw_c13_header = false;
        for stage in &stages {
            let RnStage::DoOne { inlist, .. } = stage else {
                continue;
            };
            let bundle = InlistBundle::from_file_in_case_dir(&c13_dir, inlist)
                .unwrap_or_else(|e| {
                    panic!("strict parse of {inlist} failed: {e}")
                });
            assert!(
                bundle.validation_report.unsupported_controls.is_empty(),
                "unexpected unsupported controls in {inlist}: {:?}",
                bundle.validation_report.unsupported_controls
            );
            assert!(
                bundle.validation_report.unknown_controls.is_empty(),
                "unexpected unknown controls in {inlist}: {:?}",
                bundle.validation_report.unknown_controls
            );
            if inlist == "inlist_c13_pocket_header" {
                saw_c13_header = true;
                assert_eq!(bundle.controls.atm_off_table_option, "T_tau");
            }
        }
        assert!(saw_c13_header, "expected inlist_c13_pocket_header stage");
    }
}

/// Upstream selects the atmosphere options with `select case`, which is
/// case-sensitive and ignores only trailing blanks
/// (`star/private/atm_support.f90:72-104, 278-338, 411-422, 790-823`):
/// the exact spellings parse, any other spelling is an error, and
/// `atm_table` is kept as written and only checked when `atm_option ==
/// 'table'` (`star/private/atm_support.f90:185-191, 711-726`).
#[test]
fn test_atm_option_strings_match_upstream_select_case_exactly() {
    let tmp = TempCaseGuard::new("atm_select_case");
    let parse = |name: &str, body: &str| {
        let p = tmp.root.join(name);
        fs::write(&p, format!("&controls\n{body}\n/\n")).expect("write");
        InlistBundle::from_file(&p)
    };
    let ok = parse(
        "inlist_ok",
        "  atm_option = 'irradiated_grey  '\n  atm_T_tau_relation = 'solar_Hopf'\n  \
         atm_T_tau_opacity = 'varying'\n  atm_irradiated_opacity = 'iterated'\n  \
         atm_table = 'NotATable'",
    )
    .expect("exact spellings parse");
    assert_eq!(ok.controls.atm_option, AtmOption::IrradiatedGrey);
    assert_eq!(ok.controls.atm_t_tau_relation, AtmTTauRelation::SolarHopf);
    assert_eq!(ok.controls.atm_t_tau_opacity, AtmTTauOpacity::Varying);
    assert_eq!(ok.controls.atm_table, "NotATable");

    for (idx, body) in [
        "  atm_option = 't_tau'",
        "  atm_option = 'Table'",
        "  atm_T_tau_relation = 'eddington'",
        "  atm_T_tau_opacity = 'Fixed'",
        "  atm_irradiated_opacity = 'FIXED'",
    ]
    .iter()
    .enumerate()
    {
        let err = parse(&format!("inlist_bad_{idx}"), body)
            .expect_err("a different spelling is not upstream's");
        assert!(
            matches!(err, StarError::InvalidInput(_)),
            "{body}: got {err}"
        );
    }
}

#[test]
fn test_147_atm_off_table_option_eval_surf_bc_and_roundtrip() {
    // `eval_surf_bc` -> `get_table` (`star/private/atm_support.f90:604-650`):
    // when `alfa == 0.0` (on-table solar ZAMS), `atm_off_table_option` is not
    // checked; when `alfa > 0.0`, `'T_tau'` succeeds, whereas both `''`
    // (`mesa_error` + `stop`) and unrecognized values raise non-retriable
    // `InvalidInput`.
    let mut base_table_model = default_zams();
    base_table_model.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
        __cfg.atm_table = String::from("tau_100");
    }).unwrap();
    base_table_model.tau_base = 100.0;
    set_hydro_vars(&mut base_table_model, false, false)
        .expect("set_hydro_vars");

    let mut on_table = base_table_model.clone();
    on_table.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.atm_off_table_option = String::from("T_tau");
    }).unwrap();
    eval_surf_bc(&mut on_table).expect("on-table T_tau");
    let ref_ln_t = on_table.surf_pt.ln_t;
    let ref_ln_p = on_table.surf_pt.ln_p;

    let mut on_table_blank = base_table_model.clone();
    on_table_blank.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.atm_off_table_option = String::new();
    }).unwrap();
    eval_surf_bc(&mut on_table_blank)
        .expect("alfa == 0 does not check atm_off_table_option");
    assert_eq!(on_table_blank.surf_pt.ln_t.to_bits(), ref_ln_t.to_bits());
    assert_eq!(on_table_blank.surf_pt.ln_p.to_bits(), ref_ln_p.to_bits());
    assert_eq!(on_table_blank.tau_base, 100.0);

    let mut off_ttau = base_table_model.clone();
    off_ttau.lum[0] *= 1.0e5;
    off_ttau.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.atm_off_table_option = String::from("T_tau");
    }).unwrap();
    eval_surf_bc(&mut off_ttau).expect("off-table T_tau fallback");
    assert!((off_ttau.tau_base - 2.0 / 3.0).abs() < 1.0e-12);
    assert!(off_ttau.surf_pt.ln_t.is_finite());
    assert!(off_ttau.surf_pt.ln_p.is_finite());

    let mut off_blank = base_table_model.clone();
    off_blank.lum[0] *= 1.0e5;
    off_blank.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.atm_off_table_option = String::new();
    }).unwrap();
    let err_blank = eval_surf_bc(&mut off_blank)
        .expect_err("off-table '' must fail loudly");
    assert!(
        matches!(err_blank, StarError::InvalidInput(_)),
        "expected InvalidInput for empty atm_off_table_option, got {err_blank}"
    );
    assert!(
        !err_blank.is_retriable(),
        "empty atm_off_table_option must not trigger step retries: {err_blank}"
    );

    let mut off_bogus = base_table_model;
    off_bogus.lum[0] *= 1.0e5;
    off_bogus.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.atm_off_table_option = String::from("bogus");
    }).unwrap();
    let err_bogus = eval_surf_bc(&mut off_bogus)
        .expect_err("off-table bogus option must fail loudly");
    assert!(
        matches!(err_bogus, StarError::InvalidInput(_)),
        "expected InvalidInput for bogus atm_off_table_option, got {err_bogus}"
    );

    // `.photo` roundtrip preserves `atm_off_table_option`.
    on_table_blank.override_controls_with("test:controls_147_star", "test setup", |__cfg| {
        __cfg.atm_off_table_option = String::new();
    }).unwrap();
    let photo = write_photo_bytes(&on_table_blank);
    let reloaded = load_photo_bytes(&photo).expect("load photo");
    assert_eq!(reloaded.controls.atm_off_table_option, "");
}

#[test]
fn test_147_solver_test_partials_defaults_inert_values_and_reachable_trigger() {
    // `star/defaults/controls.defaults:11525-11539`.
    let d = StarControls::default();
    assert_eq!(d.solver_test_partials_dx_0, -1.0);
    for v in [
        d.solver_test_partials_k,
        d.solver_test_partials_k_low,
        d.solver_test_partials_k_high,
        d.solver_test_partials_call_number,
        d.solver_test_partials_iter_number,
    ] {
        assert_eq!(v, -1);
    }
    assert_eq!(d.solver_test_partials_var_name, "");

    let tmp = TempCaseGuard::new("solver_test_partials");
    let parse = |body: &str| {
        let path = tmp.root.join("inlist_stp");
        fs::write(&path, format!("&controls\n{body}\n/\n"))
            .expect("write inlist");
        InlistBundle::from_file(&path)
    };

    // The values set by star/test_suite/ns_he/inlist_to_flash leave
    // `solver_test_partials_call_number` at -1, so the self-test of
    // `star_solver.f90:635-639` never fires: accepted and inert.
    let bundle = parse(
        "solver_test_partials_dx_0 = 1d-2\n solver_test_partials_k = 81\n \
         solver_test_partials_k_low = 80\n solver_test_partials_k_high = 83\n \
         solver_test_partials_iter_number = 9\n \
         solver_test_partials_var_name = 'all'\n \
         solver_test_partials_equ_name = 'all'\n \
         solver_test_partials_sink_name = 'si28'",
    )
    .expect("inert self-test controls parse");
    let c = &bundle.controls;
    assert_eq!(c.solver_test_partials_dx_0, 1.0e-2);
    assert_eq!(c.solver_test_partials_k, 81);
    assert_eq!(c.solver_test_partials_k_low, 80);
    assert_eq!(c.solver_test_partials_k_high, 83);
    assert_eq!(c.solver_test_partials_iter_number, 9);
    assert_eq!(c.solver_test_partials_call_number, -1);
    assert_eq!(c.solver_test_partials_var_name, "all");
    assert_eq!(c.solver_test_partials_equ_name, "all");
    assert_eq!(c.solver_test_partials_sink_name, "si28");

    // A reachable trigger (call_number >= 1) parses; the self-test runs in
    // the solver (`star/private/star_solver.f90:332-337, 622-675`).
    let bundle = parse(
        "solver_test_partials_dx_0 = 1d-2\n solver_test_partials_k = 81\n \
         solver_test_partials_call_number = 24\n \
         solver_test_partials_iter_number = 9",
    )
    .expect("reachable solver partials self-test parses");
    assert_eq!(bundle.controls.solver_test_partials_call_number, 24);
}

#[test]
fn test_147_ns_he_inlists_parse_strict_without_unsupported_controls() {
    if let Some(dir) =
        spyres_utils::require_mesa_test_input_path("star/test_suite/ns_he")
    {
        let stages = parse_rn_stages(&dir, false).expect("parse ns_he rn");
        let mut n = 0;
        for stage in &stages {
            let RnStage::DoOne { inlist, .. } = stage else {
                continue;
            };
            let bundle = InlistBundle::from_file_in_case_dir(&dir, inlist)
                .unwrap_or_else(|e| {
                    panic!("strict parse of {inlist} failed: {e}")
                });
            assert!(
                bundle.validation_report.unsupported_controls.is_empty(),
                "unsupported controls in {inlist}: {:?}",
                bundle.validation_report.unsupported_controls
            );
            n += 1;
        }
        assert!(n > 0, "expected ns_he stages");
    }
}

#[test]
fn test_special_weak_rate_controls_parse_and_resolve_against_case_dir() {
    // `star/test_suite/wd_aic/inlist_wd_aic:29-33`.
    let tmp = TempCaseGuard::new("special_weak");
    fs::write(tmp.root.join("aic.states"), "ne20 1\n0.0 0\n")
        .expect("write states");
    fs::write(tmp.root.join("aic.transitions"), "! none\n")
        .expect("write transitions");
    let p = tmp.root.join("inlist_special_weak");
    fs::write(
        &p,
        "&star_job\n  use_special_weak_rates = .true.\n  \
         special_weak_states_file = 'aic.states'\n  \
         special_weak_transitions_file = 'aic.transitions'\n  \
         ion_coulomb_corrections = 'PCR2009'\n  \
         electron_coulomb_corrections = 'Itoh2002'\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&p).expect("special weak inlist");
    let job = &bundle.job;
    assert!(job.use_special_weak_rates);
    assert_eq!(job.ion_coulomb_corrections, "PCR2009");
    assert_eq!(job.electron_coulomb_corrections, "Itoh2002");
    // Upstream opens the files relative to its working directory, the case
    // directory.
    assert_eq!(
        std::path::Path::new(&job.special_weak_states_file),
        tmp.root.join("aic.states")
    );
    assert_eq!(
        std::path::Path::new(&job.special_weak_transitions_file),
        tmp.root.join("aic.transitions")
    );

    // Defaults (`star/defaults/star_job.defaults:2716-2797`); the default
    // file names are not opened while `use_special_weak_rates` is false.
    let p = tmp.root.join("inlist_default");
    fs::write(&p, "&star_job\n/\n").expect("write inlist");
    let job = InlistBundle::from_file(&p).expect("default inlist").job;
    assert!(!job.use_special_weak_rates);
    assert_eq!(job.special_weak_states_file, "special_weak_rates.states");
    assert_eq!(
        job.special_weak_transitions_file,
        "special_weak_rates.transitions"
    );
    assert_eq!(job.ion_coulomb_corrections, "none");
    assert_eq!(job.electron_coulomb_corrections, "none");

    // Every upstream option string is accepted.
    for (ion, ele) in [
        ("none", "none"),
        ("DGC1973", "ThomasFermi"),
        ("I1993", "Itoh2002"),
    ] {
        let p = tmp.root.join(format!("inlist_{ion}"));
        fs::write(
            &p,
            format!(
                "&star_job\n  ion_coulomb_corrections = '{ion}'\n  \
                 electron_coulomb_corrections = '{ele}'\n/\n"
            ),
        )
        .expect("write inlist");
        let job = InlistBundle::from_file(&p).expect("valid options").job;
        assert_eq!(job.ion_coulomb_corrections, ion);
        assert_eq!(job.electron_coulomb_corrections, ele);
    }
}

#[test]
fn test_rate_tables_dir_and_rate_cache_suffix_parse_strictly() {
    let tmp = TempCaseGuard::new("rate_tables_dir");
    let path = tmp.root.join("inlist_rate_tables");
    fs::write(
        &path,
        "&star_job\n  rate_tables_dir = 'tables_hashimoto'\n  \
         rate_cache_suffix = 'hashimoto'\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("strict parse");
    assert_eq!(bundle.job.rate_tables_dir, "tables_hashimoto");
    assert_eq!(bundle.job.rate_cache_suffix, "hashimoto");

    // `star/defaults/star_job.defaults:2606,2618`.
    let empty = tmp.root.join("inlist_empty");
    fs::write(&empty, "&star_job\n/\n").expect("write inlist");
    let bundle = InlistBundle::from_file(&empty).expect("strict parse");
    assert_eq!(bundle.job.rate_tables_dir, "rate_tables");
    assert_eq!(bundle.job.rate_cache_suffix, "");
}

/// `export_pulse_data` text with the model's pulse controls
/// (`star/job/run_star_support.f90:1283-1286`).
fn export_pulse_with_controls(m: &StarModel) -> String {
    export_pulse_data_text(
        m,
        &m.job.pulse_data_format,
        m.controls.add_center_point_to_pulse_data,
        m.controls.output.keep_surface_point_for_pulse_data,
        m.controls.add_atmosphere_to_pulse_data,
    )
    .expect("export_pulse_data")
}

/// `export_pulse_data` text for `fmt` with a center point, no surface point
/// and the model's `add_atmosphere_to_pulse_data`.
fn export_pulse_by_format(m: &StarModel, fmt: &str) -> String {
    export_pulse_data_text(
        m,
        fmt,
        true,
        false,
        m.controls.add_atmosphere_to_pulse_data,
    )
    .expect("export_pulse_data")
}
