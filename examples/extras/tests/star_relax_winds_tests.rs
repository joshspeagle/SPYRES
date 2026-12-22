// SPDX-License-Identifier: GPL-3.0-or-later
//! Behavior and failure-path tests for the eight `star/*` handlers ported from
//! `tests/case_extras/{star_relax_hydro,star_winds_hooks,star_extras}.py`
//! (`#1834`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_chem::NuclideCatalog;
use spyres_const::{AVO, KERG, L_SUN, M_SUN, R_SUN, SECYER, STANDARD_CGRAV};
use spyres_examples_extras::star_extras_cases::CheckRedoStarExtras;
use spyres_examples_extras::star_relax_hydro::{
    AccretedMaterialJStarExtras, ConserveAngularMomentumStarExtras,
    HseRiemannStarExtras, MakeSdbStarExtras,
    RelaxCompositionJEntropyStarExtras,
};
use spyres_examples_extras::star_winds_hooks::{
    eval_grafener_wind, eval_kuma_wind, eval_stern51_wind, wr_hamann,
    MagneticBrakingStarExtras, OtherPhysicsHooksStarExtras,
};
use spyres_examples_extras::{
    dispatch_star_handler, ExtrasDispatchRequest, LINKED_STAR_HANDLERS,
};
use spyres_rates::{ScreenInfo, TFactors};
use spyres_star::io::report::PhotosphereInfo;
use spyres_star::{
    ExtrasDirective, StarControls, StarExtras, StarJobControls, StarModel,
};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("spyres_x6g_{label}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[allow(clippy::cast_precision_loss)]
fn model_with_h1_he4(nz: usize) -> StarModel {
    let controls = StarControls {
        x_ctrl: vec![0.0; 10],
        x_integer_ctrl: vec![0; 10],
        x_logical_ctrl: vec![false; 10],
        x_character_ctrl: vec![String::new(); 10],
        ..StarControls::default()
    };
    let cat = NuclideCatalog::builtin_ref();
    let ih1 = cat.get_nuclide_index("h1").expect("h1 nuclide id");
    let ihe4 = cat.get_nuclide_index("he4").expect("he4 nuclide id");
    let mut model = StarModel::new(
        nz,
        vec![ih1, ihe4],
        StarJobControls::default(),
        controls,
    );
    model.q = (0..nz)
        .map(|k| 1.0 - (k as f64) / (nz.max(1) as f64))
        .collect();
    model.dq = vec![1.0 / (nz.max(1) as f64); nz];
    model.dm = vec![M_SUN / (nz.max(1) as f64); nz];
    model.dm_bar = model.dm.clone();
    model.r = (0..nz).map(|k| R_SUN * (1.0 - 0.1 * (k as f64))).collect();
    model.rmid = model.r.clone();
    model.m = vec![M_SUN; nz];
    model.mstar = M_SUN;
    model.aux.step_hist.report_star_mass = 1.0;
    model.lum = vec![L_SUN; nz];
    model.teff = 6000.0;
    model.opacity = vec![1.0; nz];
    model.peos = vec![1.0e12; nz];
    model.rho = vec![1.0; nz];
    model.t = vec![1.0e6; nz];
    model.grav = vec![1.0e4; nz];
    model.csound = vec![1.0e7; nz];
    model.abar = vec![1.0; nz];
    model.zbar = vec![1.0; nz];
    model.xa = vec![0.7, 0.3].into_iter().cycle().take(nz * 2).collect();
    model.photosphere = Some(PhotosphereInfo {
        r_cm: R_SUN,
        l_erg: L_SUN,
        r_rsun: 1.0,
        m_msun: 1.0,
        v_cm_s: 0.0,
        l_lsun: 1.0,
        t_phot: 6000.0,
        black_body_t: 6000.0,
        csound: 1.0e6,
        opacity: 1.0,
        logg: 4.44,
        column_density: Some(1.0),
        cell_k_1based: 1,
    });
    model
}

fn dispatch_req(handler: &str) -> ExtrasDispatchRequest<'_> {
    ExtrasDispatchRequest {
        config_path: "spyres.toml",
        table_name: "[extras]",
        language: "rust",
        handler: Some(handler),
        status: Some("active"),
        fortran_source: None,
        detected_hooks: &[],
        stub_path: None,
    }
}

#[test]
fn dispatch_registers_all_eight_new_star_handlers() {
    let expected = [
        "examples_extras::star::accreted_material_j",
        "examples_extras::star::check_redo",
        "examples_extras::star::conserve_angular_momentum",
        "examples_extras::star::hse_riemann",
        "examples_extras::star::magnetic_braking",
        "examples_extras::star::make_sdb",
        "examples_extras::star::other_physics_hooks",
        "examples_extras::star::relax_composition_j_entropy",
    ];
    for key in expected {
        assert!(
            LINKED_STAR_HANDLERS.contains(&key),
            "missing '{key}' in LINKED_STAR_HANDLERS"
        );
        assert!(
            dispatch_star_handler(&dispatch_req(key)).is_ok(),
            "dispatch failed for '{key}'"
        );
    }
}

#[test]
fn relax_composition_writes_part1_files_and_checks_part2_tolerance() {
    let dir = TempDirGuard::new("relax_comp");
    let mut model = model_with_h1_he4(2);
    model.teff = 7500.0;
    model.lum[0] = 2.0 * L_SUN;
    model.entropy = vec![10.0, 20.0];
    model.j_rot = vec![1.0e15, 2.0e15];
    model.apply_extras_controls_diff("test", |c| {
        c.x_integer_ctrl[0] = 1;
    });

    let mut ex = RelaxCompositionJEntropyStarExtras::new();
    let missing_dir = ex.extras_finish_step(&mut model);
    assert!(matches!(missing_dir, ExtrasDirective::Error(_)));

    ex.set_staged_case_dir(&dir.path);
    let term = ex.extras_finish_step(&mut model);
    assert_eq!(
        term,
        ExtrasDirective::Terminate(String::from("produced files for relax"))
    );
    for fname in [
        "entropy.dat",
        "angular_momentum.dat",
        "composition.dat",
        "initial_mass.dat",
        "target_vals.dat",
    ] {
        assert!(dir.path.join(fname).exists(), "missing {fname}");
    }
    let ent =
        fs::read_to_string(dir.path.join("entropy.dat")).expect("read entropy");
    let mut lines = ent.lines();
    assert_eq!(lines.next(), Some(" 2"));
    let expected_s0 = (10.0_f64 * AVO) * KERG;
    let first_toks: Vec<f64> = lines
        .next()
        .expect("row 0")
        .split_whitespace()
        .map(|s| s.replace('D', "E").parse::<f64>().expect("parse"))
        .collect();
    assert!((first_toks[0] - (1.0 - (1.0 - 0.25))).abs() < 1.0e-15);
    assert!((first_toks[1] - expected_s0).abs() / expected_s0 < 1.0e-15);

    // Part 2 loads targets via apply_extras_controls_diff.
    let mut model2 = model_with_h1_he4(2);
    model2.teff = 7500.0;
    model2.lum[0] = 2.0 * L_SUN;
    model2.apply_extras_controls_diff("test", |c| {
        c.x_integer_ctrl[0] = 2;
        c.initial_mass = 5.0;
    });
    let mut ex2 = RelaxCompositionJEntropyStarExtras::new();
    assert!(ex2.extras_controls(&mut model2).is_err());
    ex2.set_staged_case_dir(&dir.path);
    ex2.extras_controls(&mut model2).expect("load targets");
    assert_eq!(model2.controls.initial_mass, 1.0);
    assert_eq!(
        ex2.extras_check_model(&mut model2),
        ExtrasDirective::Terminate(String::from(
            "Values for Teff and L are within tolerance"
        ))
    );
    assert_eq!(ex2.within_tolerance, Some(true));

    model2.teff = 7600.0;
    assert_eq!(
        ex2.extras_check_model(&mut model2),
        ExtrasDirective::Terminate(String::from(
            "Relaxed model does not match input"
        ))
    );
    assert_eq!(ex2.within_tolerance, Some(false));
}

#[test]
fn accreted_material_j_updates_control_and_checks_budget_and_wind_flip() {
    let mut model = model_with_h1_he4(2);
    model.apply_extras_controls_diff("test", |c| {
        c.x_ctrl[0] = 0.5;
        c.x_ctrl[1] = -6.0;
    });
    let mut ex = AccretedMaterialJStarExtras::new();
    ex.extras_controls(&mut model).expect("controls");
    let mdot_in = 1.0e18;
    let mdot_out = ex
        .other_adjust_mdot(&mut model, mdot_in)
        .expect("adjust mdot")
        .expect("Some mdot");
    let expected_j = 0.5 * (((STANDARD_CGRAV * M_SUN) * 1.0) * R_SUN).sqrt();
    let expected_mdot = mdot_in + (1.0e-6 * M_SUN) / SECYER;
    assert!(
        (model.controls.mix_wind.accreted_material_j - expected_j).abs()
            / expected_j
            < 1.0e-15
    );
    assert!((mdot_out - expected_mdot).abs() / expected_mdot < 1.0e-15);
    assert!(model.controls.write_log().events().len() > 1);

    model.model_number = 2;
    model.generations = 2;
    model.dt = 1.0e8;
    model.mstar_dot = 1.0e20;
    model.aux.step_hist.total_angular_momentum_old = Some(1.0e50);
    model.aux.step_hist.total_angular_momentum = Some(1.0e50);
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::new())
    );

    // Wind flip sets lxtra(1) and terminates cleanly when center_h1 < 1e-6.
    model.mstar_dot = -1.0e18;
    model.aux.step_hist.mstar_dot_old = 1.0e18;
    model.xa = vec![0.0, 1.0, 0.0, 1.0];
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::from("xa_central_lower_limit"))
    );
    assert_eq!(ex.wind_switch_ok, Some(true));
    assert!(model.aux.step_hist.lxtra[0]);

    // Without lxtra(1), reports implicit-wind problem.
    model.aux.step_hist.lxtra[0] = false;
    model.aux.step_hist.mstar_dot_old = -1.0e18;
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::from("extras_check_model"))
    );
    assert_eq!(ex.wind_switch_ok, Some(false));
}

#[test]
fn make_sdb_retries_and_disables_winds_via_diff() {
    let mut model = model_with_h1_he4(2);
    model.apply_extras_controls_diff("test", |c| {
        c.x_ctrl[0] = 0.01;
        c.x_ctrl[1] = 0.2;
        c.reimers_scaling_factor = 0.5;
        c.blocker_scaling_factor = 0.3;
    });
    let mut ex = MakeSdbStarExtras::new();

    model.aux.step_hist.report_star_mass = 0.50;
    model.aux.step_hist.he_core_mass = 0.48;
    ex.extras_startup(&mut model, false).expect("startup");
    assert_eq!(model.controls.reimers_scaling_factor, 0.5);
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );

    // Below h_lower_limit = 0.008 with Reimers active triggers retry.
    model.aux.step_hist.report_star_mass = 0.485;
    assert_eq!(ex.extras_check_model(&mut model), ExtrasDirective::Retry);

    // Inside window [0.008, 0.01] shuts off winds through audited diff.
    model.aux.step_hist.report_star_mass = 0.489;
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(model.controls.reimers_scaling_factor, 0.0);
    assert_eq!(model.controls.blocker_scaling_factor, 0.0);
}

#[test]
fn conserve_angular_momentum_skips_pre_ms_and_enforces_tolerance() {
    let mut model = model_with_h1_he4(2);
    model.aux.step_hist.total_angular_momentum = Some(1.0e51);
    let mut ex = ConserveAngularMomentumStarExtras::new();
    ex.extras_controls(&mut model).expect("controls");

    model.apply_extras_job_diff("test", |j| {
        j.create_pre_ms_model = true;
    });
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );

    model.apply_extras_job_diff("test", |j| {
        j.create_pre_ms_model = false;
    });
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
    model.aux.step_hist.total_angular_momentum = Some(1.0e51 * (1.0 - 2.0e-9));
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::Terminate(String::new())
    );
    ex.extras_after_evolve(&mut model).expect("after_evolve");
    assert!((ex.rel_err_total_j.expect("rel err") - 2.0e-9).abs() < 1.0e-15);
}

#[test]
fn hse_riemann_stops_at_shock_and_checks_mach() {
    let mut model = model_with_h1_he4(3);
    model.apply_extras_controls_diff("test", |c| {
        c.x_ctrl[8] = 0.95;
    });
    model.r = vec![R_SUN, 0.96 * R_SUN, 0.5 * R_SUN];
    model.v = vec![0.0, 2.0e7, 0.0];
    model.csound = vec![1.0e7, 1.0e7, 1.0e7];
    let mut ex = HseRiemannStarExtras::new();
    assert_eq!(
        ex.extras_finish_step(&mut model),
        ExtrasDirective::Terminate(String::new())
    );
    assert_eq!(ex.extra_history_columns(&model).expect("hist"), []);

    model.time_sec = 1.0e5;
    model.v = vec![0.5e6, 0.5e6, 0.0];
    let pmax = HseRiemannStarExtras::compute_pmax_history_columns(&model, 12)
        .expect("pmax cols");
    assert_eq!(pmax.len(), 12);
    assert_eq!(pmax[0].0, "Pmax_P");
    ex.extras_after_evolve(&mut model).expect("after_evolve");
    assert_eq!(ex.within_tolerance, Some(true));
    assert!((ex.max_abs_v_div_cs.expect("mach") - 0.05).abs() < 1.0e-15);

    model.time_sec = 0.5e5;
    ex.extras_after_evolve(&mut model).expect("after_evolve");
    assert_eq!(ex.within_tolerance, Some(false));
}

#[test]
fn check_redo_triggers_once_and_skips_restart() {
    let mut model = model_with_h1_he4(2);
    let mut ex = CheckRedoStarExtras::new();
    ex.extras_startup(&mut model, false).expect("startup");
    model.model_number = 9;
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
    model.model_number = 10;
    assert_eq!(ex.extras_check_model(&mut model), ExtrasDirective::Redo);
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(
        ex.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert_eq!(ex.extras_check_model(&mut model), ExtrasDirective::Redo);

    ex.extras_startup(&mut model, true).expect("restart");
    assert_eq!(
        ex.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
}

#[test]
fn magnetic_braking_applies_torque_limit_and_profile_column() {
    let mut model = model_with_h1_he4(3);
    model.apply_extras_controls_diff("test", |c| {
        c.rotation_flag = true;
        c.x_ctrl[0] = 100.0;
        c.x_ctrl[1] = 0.5;
    });
    model.j_rot = vec![1.0e18; 3];
    model.omega = vec![1.0e-4; 3];
    model.dm_bar = vec![M_SUN / 3.0; 3];
    model.mstar_dot = -1.0e18;
    model.dt = 1.0e6;
    model.zbar = vec![1.0, 2.0, 6.0];
    model.abar = vec![1.0, 4.0, 12.0];

    let mut ex = MagneticBrakingStarExtras::new();
    ex.extras_controls(&mut model).expect("controls");
    ex.apply_other_torque(&mut model).expect("apply torque");
    assert!(model.aux.extra_jdot.iter().all(|&x| x < 0.0));
    let dt = model.dt;
    let (action, ratio) = ex.other_timestep_limit(&mut model, false, dt);
    assert_eq!(action, ExtrasDirective::KeepGoing);
    assert!(ratio > 0.0);

    let cols = ex.extra_profile_columns(&model).expect("profile cols");
    assert_eq!(cols.len(), 1);
    assert_eq!(cols[0].0, "zbar_div_abar");
    assert_eq!(cols[0].1, vec![1.0, 0.5, 0.5]);

    ex.extras_after_evolve(&mut model).expect("after evolve");
    assert!(ex.spindown_ok.is_some());
}

fn write_other_hooks_subinlists(root: &std::path::Path) {
    fs::write(
        root.join("inlist_other_winds"),
        "&other_winds\n  wind_scheme = 'Grafener'\n  grafener_scaling_factor = 1.0d0\n/\n",
    )
    .expect("write winds");
    fs::write(
        root.join("inlist_overshoot_dbl_exp"),
        "&overshoot_dbl_exp\n  overshoot_f2(1) = 0.02d0\n  overshoot_d2(1) = 1.0d10\n/\n",
    )
    .expect("write overshoot");
    fs::write(
        root.join("inlist_other_timestep_limit"),
        "&other_timestep_limit\n  delta_lgt_limit = 0.2d0\n  rotation_steps_limit = 100\n/\n",
    )
    .expect("write tlim");
    fs::write(
        root.join("inlist_xtrans_mesh_factor"),
        "&xtrans_mesh_factor\n  xtra_coef_below_xtrans = 0.5d0\n  xtra_dist_below_xtrans = 0.1d0\n/\n",
    )
    .expect("write xtrans");
}

#[test]
fn other_physics_hooks_loads_subinlists_installs_handles_and_limits() {
    let dir = TempDirGuard::new("other_hooks");
    write_other_hooks_subinlists(&dir.path);

    let mut model = model_with_h1_he4(4);
    model.model_number = 30;
    model.num_retries = 1;
    model.xa = vec![0.7, 0.3, 0.7, 0.3, 0.1, 0.9, 0.1, 0.9];
    model.ln_t = vec![10.0; 4];
    model.ln_t_start = vec![10.0; 4];

    let mut ex = OtherPhysicsHooksStarExtras::new();
    // Fails loudly if other_wind is called before loading inlist_other_winds.
    assert!(ex
        .other_wind(&model, 1.0e5 * L_SUN, 10.0 * M_SUN, 5.0 * R_SUN, 4.0e4)
        .is_err());

    ex.set_staged_case_dir(&dir.path);
    ex.extras_controls(&mut model).expect("extras_controls");
    assert!(model.controls.use_other_kap);
    assert!(model.controls.use_other_screening);
    assert!(model.controls.use_other_rate_get);
    assert!(model.controls.use_other_pressure);
    assert!(model.controls.ts_stop.use_other_timestep_limit);
    assert!(model.controls.mix_wind.use_other_mesh_delta_coeff_factor);
    assert!(model.aux.other_kap_get.is_some());
    assert!(model.aux.other_screening.is_some());
    assert!(model.aux.other_rate_get.is_some());
    assert!(model.aux.other_overshooting_scheme.is_some());
    assert!(model.aux.other_mesh_delta_coeff_factor.is_some());

    let scr = model
        .aux
        .other_screening
        .as_ref()
        .expect("screening")
        .0
        .other_screening(
            &ScreenInfo {
                temp: 1.0e7,
                den: 1.0e2,
                log_t: 7.0,
                log_rho: 2.0,
                zbar: 1.0,
                abar: 1.0,
                z2bar: 1.0,
                ..ScreenInfo::default()
            },
            1.0,
            1.0,
            1.0,
            1.0,
        )
        .expect("no screening");
    assert_eq!(scr.scor, 1.0);
    assert_eq!(scr.dscor_dt, 0.0);
    assert_eq!(scr.dscor_dd, 0.0);

    let mut raw_rate = 42.5;
    model
        .aux
        .other_rate_get
        .as_ref()
        .expect("rate_get")
        .0
        .other_rate_get(
            1,
            "rpp",
            1.0e7,
            &TFactors::from_temp(1.0e7),
            &mut raw_rate,
        )
        .expect("identity rate");
    assert_eq!(raw_rate, 42.5);

    let mut mesh_fac = vec![1.0; 4];
    model
        .aux
        .other_mesh_delta_coeff_factor
        .as_ref()
        .expect("mesh factor")
        .0
        .eval_mesh_delta_coeff_factor(&model, &mut mesh_fac)
        .expect("mesh eval");
    assert!(mesh_fac.contains(&0.5));

    // Retry on num_retries == 0 inside model_number 29..=42.
    model.num_retries = 0;
    assert_eq!(
        ex.other_timestep_limit(&mut model, false, 1.0).0,
        ExtrasDirective::Retry
    );
    model.num_retries = 1;
    assert_eq!(
        ex.other_timestep_limit(&mut model, false, 1.0),
        (ExtrasDirective::KeepGoing, 0.0)
    );
}

#[test]
fn other_physics_hooks_wind_evaluators_and_error_guards() {
    let mut model = model_with_h1_he4(4);
    // Wind evaluators produce finite positive rates on hot luminous stars.
    let graf =
        eval_grafener_wind(1.0e6 * L_SUN, 20.0 * M_SUN, 5.0e4, 0.2, 0.02, 1.0);
    assert!(graf.is_finite() && graf > 0.0);
    let (kuma, vinf) = eval_kuma_wind(5.5, 4.6, 30.0, 0.7);
    assert!(kuma.is_finite() && kuma > 0.0 && vinf.is_finite() && vinf > 0.0);
    let wr = wr_hamann(1.0e5 * L_SUN, 0.2, 0.02);
    assert!(wr.is_finite() && wr > 0.0);
    model.apply_extras_controls_diff("test", |c| {
        c.zbase = -1.0;
    });
    assert!(eval_stern51_wind(
        &model,
        1.0e5 * L_SUN,
        15.0 * M_SUN,
        5.0 * R_SUN,
        4.0e4,
        0.2,
        0.02
    )
    .is_err());
    model.apply_extras_controls_diff("test", |c| {
        c.zbase = 0.02;
    });
    let stern = eval_stern51_wind(
        &model,
        1.0e5 * L_SUN,
        15.0 * M_SUN,
        5.0 * R_SUN,
        4.0e4,
        0.2,
        0.02,
    )
    .expect("stern51");
    assert!(stern.is_finite() && stern > 0.0);
}

#[test]
fn other_wind_uses_cell_zero_and_center_cell_abundances() {
    let dir = TempDirGuard::new("other_wind_cell0");
    write_other_hooks_subinlists(&dir.path);
    fs::write(
        dir.path.join("inlist_other_winds"),
        "&other_winds\n  wind_scheme = 'Kudritzki'\n  \
         kudritzki_scaling_factor = 1.0d0\n/\n",
    )
    .expect("write kudritzki inlist");

    let mut model = model_with_h1_he4(4);
    model.dq = vec![1.0e-5, 0.49999, 0.49999, 1.0e-5];
    // Cell 0 has h1=0.70 while interior cell 1 has h1=0.20 so surface_avg_x
    // differs strongly from s% xa(h1, 1). Cell 3 has h1=0.0 while cell 2 has
    // h1=0.50 so center_avg_x differs strongly from s% xa(h1, nz).
    model.xa = vec![0.70, 0.30, 0.20, 0.80, 0.50, 0.50, 0.0, 1.0];
    model.apply_extras_controls_diff("test", |c| {
        c.zbase = 0.02;
    });

    let mut ex = OtherPhysicsHooksStarExtras::new();
    ex.read_inlist_other_winds(&dir.path).expect("read winds");
    let l = 1.0e5 * L_SUN;
    let m = 15.0 * M_SUN;
    let r = 5.0 * R_SUN;
    let t = 4.0e4;
    let got = ex
        .other_wind(&model, l, m, r, t)
        .expect("wind")
        .expect("Some");
    let expected = eval_kuma_wind(
        spyres_math::log10(l / L_SUN),
        spyres_math::log10(t),
        m / M_SUN,
        0.70,
    )
    .0;
    assert_eq!(got.to_bits(), expected.to_bits());

    // `eval_stern51_wind` uses cell 0 for `xhs` and cell `nz - 1` (`0.0 < 1e-6`)
    // for `xhc`, so it takes the cool-H-depleted branch rather than `eval_kuma`.
    let stern_got = eval_stern51_wind(&model, l, m, r, t, 0.70, 0.02)
        .expect("stern51 cell0");
    let z_fe = 0.02_f64 * 0.07;
    let z_cno = 0.02_f64 - z_fe;
    let znow_scaled = (0.02_f64
        * (0.5 * (z_fe / 1.32e-3) + 0.5 * (z_cno / 0.01868)))
        .clamp(0.0, 1.0);
    let logmd = 1.24 * spyres_math::log10(l / L_SUN)
        + 0.16 * spyres_math::log10(m / M_SUN)
        + 0.81 * spyres_math::log10(r / R_SUN)
        - 14.016;
    let stern_expected =
        spyres_math::exp10(logmd) * spyres_math::pow(znow_scaled / 0.02, 0.69);
    assert_eq!(stern_got.to_bits(), stern_expected.to_bits());
}
