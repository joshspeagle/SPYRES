// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration checks for `RSP` setup and step-cadence alignment against
//! MESA `26.4.1` (`init.f90:921,1054`, `read_model.f90:157-203`,
//! `evolve.f90:723,1237-1240,2366`, `star_utils.f90:2919-2920,2963-2964`).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::SECYER;
use spyres_eos::EosConfig;
use spyres_kap::{KapCoOption, KapConfig, KapLowTOption, KapOption};
use spyres_star::{
    do_rsp_build_model, eval_epsnuc_zones_checked, eval_photosphere_info,
    evaluate_star_history_row, read_mod_str, rsp_setup_model, star_evolve_step,
    HistoryColumnSpec, MesaCellValue, RspConfig, StarControls, StarError,
    StarJobControls, PHASE_PREMS, PHASE_STARTING,
};

fn golden_rsp_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("tests")
        .join("fixtures")
        .join("golden")
        .join("rsp")
}

fn a09_kap(zbase: f64) -> KapConfig {
    KapConfig {
        kap_option: KapOption::A09,
        kap_co_option: KapCoOption::A09Co,
        kap_low_t_option: KapLowTOption::LowTFa05A09p,
        zbase,
        ..Default::default()
    }
}

fn delta_scuti_job(create_rsp_model: bool) -> StarJobControls {
    StarJobControls {
        create_rsp_model,
        initial_zfracs: 6,
        set_initial_age: true,
        initial_age: 0.0,
        set_initial_model_number: true,
        initial_model_number: 0,
        set_initial_cumulative_energy_error: true,
        new_cumulative_energy_error: 0.0,
        ..Default::default()
    }
}

fn delta_scuti_controls() -> StarControls {
    StarControls {
        rsp_mass: 2.0,
        rsp_teff: 6900.0,
        rsp_l: 30.0,
        rsp_x: 0.70,
        rsp_z: 0.02,
        zbase: 0.02,
        rsp: RspConfig {
            alfam: 0.25,
            alfa: 1.2,
            kick_vsurf_km_per_sec: 3.0,
            fraction_1st_overtone: 0.5,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cell_for<'a>(
    row: &'a [(String, MesaCellValue)],
    col: &str,
) -> &'a MesaCellValue {
    row.iter()
        .find(|(k, _)| k == col)
        .map_or_else(|| panic!("missing column {col}"), |(_, v)| v)
}

fn float_cell(row: &[(String, MesaCellValue)], col: &str) -> f64 {
    match *cell_for(row, col) {
        MesaCellValue::Float(v) => v,
        MesaCellValue::Int(v) => {
            panic!("expected Float for {col}, got Int({v})")
        }
    }
}

#[test]
fn test_rsp_built_model_setup_and_step_cadence_matches_mesa_26_4_1() {
    // 1. Freshly built RSP model (`build_flag = true`): `init.f90:921,1054`
    //    sets `phase_of_evolution = PHASE_STARTING`, and `read_model.f90:170`
    //    (`set_vars`) + `:198` (`do_report`) populate `grav` and `teff`.
    let ctrl = delta_scuti_controls();
    let (mut built, _) = do_rsp_build_model(
        ctrl.clone(),
        delta_scuti_job(true),
        EosConfig::default(),
        a09_kap(ctrl.rsp_z),
        None,
    )
    .expect("build delta scuti rsp model");

    assert_eq!(built.aux.step_hist.phase_of_evolution, PHASE_STARTING);
    // `read_model.f90:170` (`set_vars`) populates `grav` before `:177`
    // (`RSP_setup_part2` -> `copy_results` at `rsp_def.f90:802-803`)
    // round-trips `ln_r`/`r`; exact `log_g` after Step 1 is checked against
    // MESA `26.4.1` `rsp_Delta_Scuti/LOGS/history.data` row 1 below.
    assert!(built.grav[0] > 0.0 && built.grav[0].is_finite());
    assert_eq!(
        built.teff.to_bits(),
        eval_photosphere_info(&built).black_body_t.to_bits()
    );

    // 2. Step 1 (`model_number == 1`): `evolve.f90:723` evaluates
    //    `set_phase_of_evolution` before `:2366` clears
    //    `doing_first_model_of_run = .false.`, so `star_utils.f90:2919-2920`
    //    keeps `PHASE_STARTING`. Compare history values against MESA 26.4.1
    //    `star/test_suite/rsp_Delta_Scuti/LOGS/history.data` row 1.
    let rep1 = star_evolve_step(&mut built, false, true, true)
        .expect("step 1 should succeed");
    assert_eq!(rep1.model_number, 1);
    assert_eq!(rep1.iterations, 3);
    assert_eq!(built.aux.step_hist.last_solver_iterations, 3);
    assert_eq!(built.aux.step_hist.phase_of_evolution, PHASE_STARTING);
    assert!(!built.doing_first_model_of_run);
    assert_eq!(
        built.aux.step_hist.total_non_nuc_neu_cooling.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        built.aux.step_hist.total_irradiation_heating.to_bits(),
        0.0_f64.to_bits()
    );
    // `star/private/evolve.f90:1173-1174`: `3 * dot_product(dm, Peos/rho)`.
    let virial_expected = 3.0
        * (0..built.nz)
            .map(|k| built.dm[k] * built.peos[k] / built.rho[k])
            .sum::<f64>();
    assert_eq!(
        built.aux.step_hist.virial_thm_p_avg.to_bits(),
        virial_expected.to_bits()
    );

    let specs = vec![
        HistoryColumnSpec::Scalar("num_iters"),
        HistoryColumnSpec::Scalar("log_LH"),
        HistoryColumnSpec::Scalar("log_LZ"),
        HistoryColumnSpec::Scalar("log_Lnuc"),
        HistoryColumnSpec::Scalar("log_g"),
        HistoryColumnSpec::Scalar("center_mu"),
        HistoryColumnSpec::Scalar("center_ye"),
        HistoryColumnSpec::Scalar("epsnuc_M_1"),
        HistoryColumnSpec::Scalar("neutron_rich_core_mass"),
        HistoryColumnSpec::Scalar("rsp_phase"),
        HistoryColumnSpec::Scalar("virial_thm_P_avg"),
        HistoryColumnSpec::Scalar("phase_of_evolution"),
    ];
    let row1 = evaluate_star_history_row(&built, &specs)
        .expect("step 1 history evaluation");
    assert_eq!(*cell_for(&row1, "num_iters"), MesaCellValue::Int(3));
    assert_eq!(
        *cell_for(&row1, "phase_of_evolution"),
        MesaCellValue::Int(i64::from(PHASE_STARTING))
    );
    assert_eq!(float_cell(&row1, "epsnuc_M_1").to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        float_cell(&row1, "neutron_rich_core_mass").to_bits(),
        0.0_f64.to_bits()
    );
    // MESA 26.4.1 `rsp_Delta_Scuti/LOGS/history.data` row 1 `log_LZ`
    // (`-9.8999999999999986E+001`, IEEE-754 `0xC058_BFFF_FFFF_FFFF`).
    assert_eq!(float_cell(&row1, "log_LZ").to_bits(), 0xC058_BFFF_FFFF_FFFF);

    // Reference row 1 from MESA 26.4.1 `star/rsp_Delta_Scuti/LOGS/history.data`.
    let ref_m1 = [
        ("log_LH", -9.903_774_503_329_359_f64, 1.0e-7),
        ("log_Lnuc", -9.903_774_503_329_359_f64, 1.0e-7),
        ("log_g", 3.571_190_840_978_209_4_f64, 1.0e-7),
        ("center_mu", 6.213_405_335_808_814e-1_f64, 1.0e-7),
        ("center_ye", 8.499_957_378_773_635e-1_f64, 1.0e-7),
        ("rsp_phase", 2.0e-5_f64, 1.0e-12),
    ];
    for (col, ref_val, rel_tol) in ref_m1 {
        let got = float_cell(&row1, col);
        let rel = (got - ref_val).abs() / ref_val.abs();
        assert!(rel < rel_tol, "{col}: got={got}, ref={ref_val}, rel={rel}");
    }

    // 3. Step 2 (`model_number == 2`): `doing_first_model_of_run` is now
    //    false, so `star_utils.f90:2963-2964` transitions `phase_of_evolution`
    //    to `PHASE_PREMS` (`2`: `center_h1 > 0.3`, `L_nuc < L_phot * limit`,
    //    `log_center_T > 5`).
    let _rep2 = star_evolve_step(&mut built, false, true, true)
        .expect("step 2 should succeed");
    assert_eq!(built.aux.step_hist.phase_of_evolution, PHASE_PREMS);
    assert!(
        spyres_star::eval_surface_and_center_work(&built)
            .expect("eval_surface_and_center_work")
            .0
            .abs()
            > 0.0,
        "surface velocity must be nonzero so work check is non-vacuous"
    );
    assert_eq!(built.aux.step_hist.work_outward_at_surface.to_bits(), 0);
    assert_eq!(built.aux.step_hist.work_inward_at_center.to_bits(), 0);
}

#[test]
fn test_rsp_loaded_model_phase_and_burn_zone_guard() {
    let mod_text =
        fs::read_to_string(golden_rsp_dir().join("rsp_Delta_Scuti_cycle0.mod"))
            .expect("read delta scuti cycle0.mod");
    let mut c_load = delta_scuti_controls();
    c_load.rsp_flag = true;
    c_load.rsp_target_steps_per_cycle = 120;
    let mut loaded = read_mod_str(&mod_text, c_load, delta_scuti_job(false))
        .expect("read_mod_str delta scuti");
    rsp_setup_model(&mut loaded, false, false).expect("rsp load setup");
    assert_eq!(loaded.aux.step_hist.phase_of_evolution, PHASE_STARTING);
    assert_eq!(loaded.aux.rsp.time_sec.to_bits(), loaded.time_sec.to_bits());

    // Verify `rsp_phase` reads `time_sec` rather than `star_age * SECYER`.
    loaded.star_age = 123.0 + loaded.time_sec / SECYER;
    let row_phase = evaluate_star_history_row(
        &loaded,
        &[HistoryColumnSpec::Scalar("rsp_phase")],
    )
    .expect("rsp_phase evaluation");
    let expected_phase =
        (loaded.time_sec - loaded.aux.rsp.tt1) / loaded.aux.rsp.period;
    assert_eq!(
        float_cell(&row_phase, "rsp_phase").to_bits(),
        expected_phase.to_bits()
    );

    // Explicit error (`#169`, `#822`, `#991`) when
    // `burn_zone_mass(4,3)` would be read after prior non-RSP computation
    // without tap measurement backing, propagated across library callers.
    loaded.aux.burn_zone_mass_non_rsp_computed = true;
    assert!(matches!(
        eval_epsnuc_zones_checked(&loaded),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        evaluate_star_history_row(
            &loaded,
            &[HistoryColumnSpec::Scalar("epsnuc_M_1")],
        ),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        spyres_star::set_phase_of_evolution_checked(&mut loaded.clone(), false),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        spyres_star::do_check_limits(&mut loaded.clone(), None, false),
        Err(StarError::InvalidInput(_))
    ));
}

#[test]
fn test_rsp_other_lina_step1_skips_work_and_matches_gyre_rel_e_err() {
    struct RspGyreStub {
        called: bool,
    }

    impl spyres_star::StarExtras for RspGyreStub {
        fn other_rsp_linear_analysis(
            &mut self,
            model: &mut spyres_star::StarModel,
            _chem: &spyres_star::RspChemCache,
            _log_dir: Option<&Path>,
        ) -> Result<bool, StarError> {
            self.called = true;
            let nz = model.nz;
            model.v[..nz].fill(0.0);
            model.v_center = 0.0;
            // MESA 26.4.1 `star/rsp_gyre` step-1 `star_age` times 600 steps/cycle.
            model.aux.rsp.period =
                600.0 * (1.284_657_749_559_863_7e-5 * SECYER);
            Ok(true)
        }
    }

    let mut ctrl = StarControls {
        rsp_mass: 4.165,
        rsp_teff: 6050.0,
        rsp_l: 1438.8,
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        rsp_flag: true,
        rsp_target_steps_per_cycle: 600,
        ..StarControls::default()
    };
    ctrl.rsp.use_other_rsp_linear_analysis = true;

    let (mut model, _) = do_rsp_build_model(
        ctrl.clone(),
        delta_scuti_job(true),
        EosConfig::default(),
        a09_kap(ctrl.rsp_z),
        None,
    )
    .expect("rsp_gyre-parameter build should succeed");
    rsp_setup_model(&mut model, true, false).expect("rsp setup");

    let mut stub = RspGyreStub { called: false };
    let rep1 = spyres_star::star_evolve_step_with_extras(
        &mut model, false, true, true, &mut stub,
    )
    .expect("step 1 with other_rsp_linear_analysis should succeed");
    assert!(stub.called, "other_rsp_linear_analysis must be invoked");
    assert_eq!(rep1.model_number, 1);

    // Non-RSP `eval_surface_and_center_work` would return nonzero mechanical
    // work here; upstream `struct_burn_mix.f90:53-62` exits via `do_rsp_step`
    // before `eval1_work` (`hydro_energy.f90:177, 644, 769, 872`), so
    // `evolve.f90:62, 1276` keeps surface/center work at `0.0` and
    // `evolve.f90:1145-1153` resets `rel_E_err == 0.0` matching MESA 26.4.1
    // `star/rsp_gyre/LOGS/history.data` row 1 (`log_rel_E_err = -98.99999999999999`).
    assert!(
        spyres_star::eval_surface_and_center_work(&model)
            .expect("eval_surface_and_center_work")
            .0
            .abs()
            > 0.0,
        "surface work helper must be nonzero so RSP skip is non-vacuous"
    );
    assert_eq!(model.aux.step_hist.work_outward_at_surface.to_bits(), 0);
    assert_eq!(model.aux.step_hist.work_inward_at_center.to_bits(), 0);

    let row1 = evaluate_star_history_row(
        &model,
        &[
            HistoryColumnSpec::Scalar("rel_E_err"),
            HistoryColumnSpec::Scalar("log_rel_E_err"),
        ],
    )
    .expect("rel_E_err row evaluation");
    let rel_e_err = float_cell(&row1, "rel_E_err");
    assert_eq!(
        rel_e_err.to_bits(),
        0,
        "rel_E_err={rel_e_err:?} err={:?} e_end={:?} e_old={:?} src={:?}",
        model.aux.step_hist.error_in_energy_conservation,
        model.aux.total_energy,
        model.aux.step_hist.total_energy_old,
        model.aux.step_hist.total_energy_sources_and_sinks,
    );
    assert_eq!(
        float_cell(&row1, "log_rel_E_err").to_bits(),
        0xC058_BFFF_FFFF_FFFF
    );
}

struct RspCheckExtras {
    checks: usize,
    starts: usize,
    finishes: usize,
}

impl spyres_star::inlist::runner::StarExtras for RspCheckExtras {
    fn extras_start_step(
        &mut self,
        _m: &mut spyres_star::StarModel,
    ) -> spyres_star::inlist::runner::ExtrasDirective {
        self.starts += 1;
        spyres_star::inlist::runner::ExtrasDirective::KeepGoing
    }

    fn extras_check_model(
        &mut self,
        _m: &mut spyres_star::StarModel,
    ) -> spyres_star::inlist::runner::ExtrasDirective {
        self.checks += 1;
        spyres_star::inlist::runner::ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(
        &mut self,
        _m: &mut spyres_star::StarModel,
    ) -> spyres_star::inlist::runner::ExtrasDirective {
        self.finishes += 1;
        spyres_star::inlist::runner::ExtrasDirective::KeepGoing
    }
}

#[test]
fn test_1253_1012_rsp_preserves_pre_newgen_dt_old_and_checks_limits_once() {
    use spyres_star::evolve::evolve::star_evolve_step_with_extras;

    let ctrl = StarControls {
        rsp_mass: 4.165,
        rsp_teff: 6050.0,
        rsp_l: 1438.8,
        rsp_x: 0.73,
        rsp_z: 0.007,
        zbase: 0.007,
        rsp_flag: true,
        rsp_target_steps_per_cycle: 600,
        ..StarControls::default()
    };

    let (mut model_err, _) = do_rsp_build_model(
        ctrl.clone(),
        delta_scuti_job(true),
        EosConfig::default(),
        a09_kap(ctrl.rsp_z),
        None,
    )
    .expect("rsp build");
    rsp_setup_model(&mut model_err, true, false).expect("rsp setup");
    // `#1253`: if the RSP step fails before `new_generation` (e.g.
    // `min_timestep_limit`), `dt_old` must not have been overwritten with `dt`.
    model_err.dt = 456.0;
    model_err.dt_old = 123.0;
    let min_dt = model_err.dt_next * 10.0;
    model_err.override_controls_with("test:rsp_step_cadence", "test setup", |__cfg| {
        __cfg.min_timestep_limit = min_dt;
    }).unwrap();
    let err = star_evolve_step(&mut model_err, false, true, true)
        .expect_err("expected min_timestep_limit termination");
    assert!(matches!(err, StarError::Terminated { .. }));
    assert_eq!(model_err.dt_old.to_bits(), 123.0_f64.to_bits());

    // `#1012`: converged RSP step invokes `do_check_limits` / `extras_check_model`
    // exactly once inside `star_evolve_step`, sets `why_tlim = MAX_TIMESTEP`,
    // and clears `doing_first_model_of_run`.
    let (mut model_ok, _) = do_rsp_build_model(
        ctrl.clone(),
        delta_scuti_job(true),
        EosConfig::default(),
        a09_kap(ctrl.rsp_z),
        None,
    )
    .expect("rsp build ok");
    rsp_setup_model(&mut model_ok, true, false).expect("rsp setup ok");
    model_ok.override_controls_with("test:rsp_step_cadence", "test setup", |__cfg| {
        __cfg.max_model_number = Some(5);
    }).unwrap();
    let mut extras = RspCheckExtras {
        checks: 0,
        starts: 0,
        finishes: 0,
    };
    let rep = star_evolve_step_with_extras(
        &mut model_ok,
        false,
        true,
        true,
        &mut extras,
    )
    .expect("rsp step 1");
    assert_eq!(rep.model_number, 1);
    assert_eq!(extras.checks, 1);
    assert_eq!(model_ok.why_tlim, 32);
    assert!(!model_ok.doing_first_model_of_run);
}
