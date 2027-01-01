// SPDX-License-Identifier: GPL-3.0-or-later
//! Focused adapter, intake, clean-trial-isolation (`#1457(c)`), dual
//! comparison (`#1457(b)`), and frozen-oracle observable tests (`#1457(a)`).

use std::path::PathBuf;

use spyres_astero::inlist::controls::{AsteroParamSet, AsteroSearchControls};
use spyres_astero::pulse::gyre_support::OscResult;
use spyres_next_astero::adapter::{
    apply_param_set_to_config, parse_search_controls, read_parameter_table,
    AsteroObservables, CleanTrialRunner, ObservableOptions, SurfaceAbundances,
};
use spyres_next_astero::gyre::build_gyre_model_120;
use spyres_next_astero::sample::{
    compare_best_against_mesa, eval_next_astero_sample, MesaReferenceBest,
};
use spyres_next_star::StarConfig;
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::io::report::{
    eval_astero_report_scalars, eval_photosphere_info,
};
use spyres_star::load_zams_model;

fn fast_from_file_dir() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/fast_from_file")
}

/// `#1457(a)` oracle check: every scalar observable definition (`mass`,
/// `radius`, `log_r`, `lum`, `log_l`, `Teff`, `log_g`, `surface Z/X`, `age`,
/// `delta_nu`, `nu_max`) matches frozen `spyres-star` / `spyres-astero` on a
/// real ZAMS model.
#[test]
fn observable_definitions_match_frozen_spyres_star_oracle() {
    let mut model =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("load default ZAMS model");
    model.star_age = 1.0465e9;
    let phot = eval_photosphere_info(&model);
    let (_, fz_dnu, fz_numax, _) = eval_astero_report_scalars(&model, &phot);

    let fz_h1 = spyres_star::io::report::surface_avg_x_by_name(&model, "h1");
    let fz_he3 = spyres_star::io::report::surface_avg_x_by_name(&model, "he3");
    let fz_he4 = spyres_star::io::report::surface_avg_x_by_name(&model, "he4");
    let fz_x = fz_h1.max(1.0e-10);
    let fz_y = fz_he3 + fz_he4;
    let fz_z = (1.0 - fz_x - fz_y).clamp(1.0e-99, 1.0);
    let fz_z_div_x = fz_z / fz_x;
    let fz_mstar = model.mstar;
    let fz_log_r = spyres_math::log10(phot.r_rsun);
    let fz_log_l = spyres_math::log10(phot.l_lsun);
    let fz_log_g = spyres_math::log10(
        spyres_const::STANDARD_CGRAV * fz_mstar / (phot.r_cm * phot.r_cm),
    );

    let opts = ObservableOptions {
        delta_nu_from_scaled_solar: model
            .controls
            .output
            .get_delta_nu_from_scaled_solar,
        delta_nu_sun: model.controls.output.delta_nu_sun,
        nu_max_sun: model.controls.output.nu_max_sun,
        teff_sun: model.controls.output.astero_teff_sun,
        surface_avg_abundance_dq: 1.0e-8,
        tau: (1.0, 2.0 / 3.0),
    };
    let next_obs = AsteroObservables::from_slices(
        &model.r,
        model.r_center,
        &model.csound,
        model.mstar,
        phot.r_cm,
        phot.l_erg,
        phot.black_body_t,
        model.star_age * spyres_const::SECYER,
        SurfaceAbundances {
            h1: fz_h1,
            he3: fz_he3,
            he4: fz_he4,
        },
        None,
        &opts,
    );

    let tol = 1.0e-12;
    assert!((next_obs.mass_msun - fz_mstar / spyres_const::MSUN).abs() < tol);
    assert!((next_obs.radius_rsun - phot.r_rsun).abs() < tol);
    assert!((next_obs.log_r - fz_log_r).abs() < tol);
    assert!((next_obs.lum_lsun - phot.l_lsun).abs() < tol);
    assert!((next_obs.log_l - fz_log_l).abs() < tol);
    assert!((next_obs.teff_k - phot.black_body_t).abs() < tol);
    assert!((next_obs.log_g - fz_log_g).abs() < tol);
    assert!((next_obs.surface_z_div_x - fz_z_div_x).abs() < tol);
    assert!((next_obs.age_yr - model.star_age).abs() < 1.0e-9 * model.star_age);
    assert!((next_obs.delta_nu_uhz - fz_dnu).abs() < tol * fz_dnu.max(1.0));
    assert!((next_obs.nu_max_uhz - fz_numax).abs() < tol * fz_numax.max(1.0));
}

#[test]
fn fast_from_file_intake_and_parameter_roundtrip() {
    let dir = fast_from_file_dir();
    let ctrl = parse_search_controls(&dir)
        .expect("parse fast_from_file inlist_astero_search_controls");
    assert_eq!(ctrl.search_type.trim(), "from_file");
    assert_eq!(ctrl.oscillation_code.trim(), "gyre");
    assert_eq!(ctrl.nl, [6, 7, 6, 0]);
    let rows = read_parameter_table(&ctrl, &dir)
        .expect("read fast_from_file parameters.txt");
    assert!(rows.len() >= 2, "expected at least 2 parameter rows");
    assert!((rows[0].initial_mass - 0.99).abs() < 1.0e-12);
    assert!((rows[1].initial_mass - 0.99).abs() < 1.0e-12);
}

#[test]
fn sample_eval_and_dual_mesa_comparison_roundtrip() {
    let dir = fast_from_file_dir();
    let ctrl =
        parse_search_controls(&dir).expect("parse fast_from_file controls");
    let p = ctrl.first_params();

    // Synthesize exact-match modes with realistic inertia so `r_02`,
    // `chi2_spectro`, and total `chi2` exercise the real `spyres-astero` path.
    let mut modes: [Vec<OscResult>; 4] = Default::default();
    for l in 0..3 {
        for (i, &f) in ctrl.freq_target[l].iter().enumerate() {
            modes[l].push(OscResult {
                el: i32::try_from(l).unwrap(),
                order: 19 + i32::try_from(i).unwrap(),
                em: 0,
                inertia: 7.5e-9,
                cyclic_freq: f + 0.05,
                growth_rate: 0.0,
            });
        }
    }
    let obs = AsteroObservables {
        mass_msun: 0.99,
        radius_rsun: 0.928,
        log_r: -0.0324,
        lum_lsun: 0.794,
        log_l: -0.1001,
        teff_k: 5655.6,
        log_g: 4.498,
        surface: SurfaceAbundances {
            h1: 0.7128,
            he3: 2.7e-5,
            he4: 0.27085,
        },
        surface_z_div_x: 0.02293,
        age_yr: 1.0465e9,
        delta_nu_uhz: 157.02,
        nu_max_uhz: 3600.2,
        rcz_rsun: None,
    };
    let res = eval_next_astero_sample(&obs, &ctrl, p, 1, 450, &modes)
        .expect("evaluate synthetic astero sample");
    assert!(res.chi2.is_finite() && res.chi2 < 1.0);
    assert!(res.chi2_spectro.is_finite() && res.chi2_spectro < 0.05);
    assert!(res.chi2_seismo.is_finite());

    let mesa_ref = MesaReferenceBest {
        chi2: 0.221_397,
        chi2_seismo: 0.330_073,
        chi2_spectro: 0.003_719,
        params: AsteroParamSet {
            initial_mass: 0.99,
            initial_y: 0.270_881,
            initial_feh: 0.0,
            alpha: 1.8,
            f_ov: 0.015,
            my_param1: 0.0,
            my_param2: 1.0,
            my_param3: 0.0,
        },
        age_yr: 1.046_51e9,
    };
    let cmp = compare_best_against_mesa(&[res], true, "xtra1", Some(mesa_ref))
        .expect("build comparison");
    let line = cmp.summary_line();
    assert!(line.contains("stop_ok=true"));
    assert!(line.contains("mesa_chi2="));
    assert!(line.contains("dchi2="));
}

#[test]
fn clean_trial_runner_isolates_configs_between_trials() {
    let base = StarConfig::new("basic.net", 0.02, 1.8);
    let ctrl = AsteroSearchControls::default();
    let p1 = AsteroParamSet {
        initial_mass: 0.99,
        initial_y: 0.27,
        initial_feh: 0.0,
        alpha: 1.8,
        f_ov: 0.015,
        my_param1: 0.0,
        my_param2: 1.0,
        my_param3: 0.0,
    };
    let p2 = AsteroParamSet {
        initial_mass: 1.01,
        initial_y: 0.28,
        initial_feh: -0.1,
        alpha: 2.0,
        f_ov: 0.0,
        my_param1: 0.2,
        my_param2: 1.5,
        my_param3: 2.0,
    };

    let mut runner = CleanTrialRunner::new(
        base.clone(),
        |id: usize,
         cfg: spyres_next_star::StarConfig,
         comp: spyres_next_astero::adapter::ResolvedComposition,
         _p: &AsteroParamSet|
         -> Result<(usize, f64, usize, f64), String> {
            Ok((id, cfg.conv.alpha, cfg.overshoot.sets.len(), comp.z))
        },
    );
    let r1 = runner.run_trial(&p1, &ctrl).expect("trial 1");
    let r2 = runner.run_trial(&p2, &ctrl).expect("trial 2");
    assert_eq!(runner.dispatched_trials(), 2);
    assert_eq!(r1.0, 1);
    assert_eq!(r2.0, 2);
    assert!((r1.1 - 1.8).abs() < 1.0e-15);
    assert_eq!(r1.2, 1);
    assert!((r2.1 - 2.0).abs() < 1.0e-15);
    assert_eq!(r2.2, 0, "overshoot from trial 1 must not leak to trial 2");
    assert_ne!(r1.3, r2.3);

    // Confirm base template config was untouched.
    let direct = apply_param_set_to_config(&base, &p2, &ctrl);
    assert_eq!(direct.overshoot.sets.len(), 0);
}

#[test]
fn apply_param_set_preserves_diffusion_when_not_a_search_param() {
    use spyres_next_star::element_diffusion::operator::StepControls;
    use spyres_next_star::element_diffusion::star_step::DiffusionSetup;
    use spyres_next_star::element_diffusion::FaceControls;

    let mut base = StarConfig::new("basic.net", 0.02, 1.8);
    let mut face = FaceControls::mesa_default(2);
    face.class_factor = vec![1.0, 1.0];
    base.diffusion = Some(DiffusionSetup {
        class_rep: vec!["h1".to_owned(), "fe56".to_owned()],
        full_net: false,
        class_a_max: vec![1.0, 56.0],
        d_mix_ignore: 1.0e2,
        dt_limit: 1.0e14,
        t_full: (1.0e7, 1.0e8),
        gamma_full: (1.0, 10.0),
        min_t_at_surface: 1.0e3,
        min_dq_ratio_at_surface: 1.0,
        min_dq_at_surface: 1.0e-10,
        nsmooth_charge: 1,
        face,
        step: StepControls::default_controls(),
        heating: false,
        sedimentation: None,
        ad_dm_full_on: -1.0,
        ad_dm_full_off: -1.0,
        ad_boost_factor: 0.0,
        upwind_abs_v_limit: 1.0e99,
        radaccel: None,
    });
    let p = AsteroParamSet {
        initial_mass: 1.0,
        initial_y: 0.27,
        initial_feh: 0.06,
        alpha: 2.0,
        f_ov: 0.0,
        my_param1: 0.0,
        my_param2: 0.0,
        my_param3: 0.0,
    };

    let tmp = std::env::temp_dir()
        .join(format!("spyres_astero_diff_keep_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let f = tmp.join("inlist_astero_search_controls");
    std::fs::write(
        &f,
        "&astero_search_controls\n\
         param_name(1) = 'initial_mass'\n\
         param_name(2) = 'alpha'\n\
         /\n",
    )
    .unwrap();
    let ctrl_no_diff = parse_search_controls(&tmp).expect("parse no diff");
    let kept = apply_param_set_to_config(&base, &p, &ctrl_no_diff);
    assert_eq!(
        kept.diffusion.as_ref().unwrap().face.class_factor,
        [1.0, 1.0]
    );

    std::fs::write(
        &f,
        "&astero_search_controls\n\
         param_name(1) = 'diffusion'\n\
         /\n",
    )
    .unwrap();
    let ctrl_with_diff = parse_search_controls(&tmp).expect("parse with diff");
    let _ = std::fs::remove_file(&f);
    let _ = std::fs::remove_dir(&tmp);
    let scaled = apply_param_set_to_config(&base, &p, &ctrl_with_diff);
    assert_eq!(
        scaled.diffusion.as_ref().unwrap().face.class_factor,
        [0.0, 0.0]
    );
}

#[test]
fn refused_star_inlist_control_is_rejected_and_written_to_intake() {
    use spyres_next_astero::driver::{
        run_astero_case, write_astero_intake_with_star_report, AsteroRunOptions,
    };

    let fff_dir = fast_from_file_dir();
    let mesa_dir = spyres_utils::resolve_mesa_test_inputs_dir();
    let tmp = std::env::temp_dir()
        .join(format!("spyres_astero_refused_star_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let out_dir = tmp.join("out");
    std::fs::create_dir_all(tmp.join("src")).unwrap();
    std::fs::copy(
        fff_dir.join("src").join("run_star_extras.f90"),
        tmp.join("src").join("run_star_extras.f90"),
    )
    .unwrap();
    let bad_header = tmp.join("inlist_bad");
    std::fs::write(
        &bad_header,
        "&star_job\n\
         create_pre_main_sequence_model = .true.\n\
         /\n\
         &controls\n\
         use_other_mesh_delta_coeff_factor = .true.\n\
         /\n",
    )
    .unwrap();
    let err = run_astero_case(&AsteroRunOptions {
        case_dir: fff_dir.clone(),
        header_inlist: bad_header.clone(),
        mesa_dir,
        out_dir: out_dir.clone(),
        max_steps_per_trial: 0,
        min_magnitude_brunt_b: 0.0,
        brunt_n2_coefficient: 1.0,
        tau: (1.0, 2.0 / 3.0),
        mesa_ref: None,
        freq_check: None,
    })
    .expect_err("refused star control must fail intake");
    assert!(
        err.contains("star intake refused controls")
            && err.contains("use_other_mesh_delta_coeff_factor"),
        "unexpected error: {err}"
    );
    let intake = std::fs::read_to_string(out_dir.join("intake.txt"))
        .expect("intake.txt must be written even on refusal");
    assert!(intake.contains("use_other_mesh_delta_coeff_factor"));
    assert!(intake.contains("# astero intake"));

    let ctrl = parse_search_controls(&fff_dir).expect("parse fff");
    let p = write_astero_intake_with_star_report(
        &out_dir,
        &ctrl,
        "deadbeef",
        "controls\tdo_element_diffusion\t.true.\thonoured\n",
    )
    .expect("write combined intake");
    let combined = std::fs::read_to_string(p).unwrap();
    assert!(combined.contains("do_element_diffusion"));
    assert!(combined.contains("extras_sha256: deadbeef"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gyre_model_120_orders_points_center_to_surface() {
    let nz = 5;
    let r = [5.0e10, 4.0e10, 3.0e10, 2.0e10, 1.0e10];
    let m = [2.0e33, 1.6e33, 1.2e33, 0.8e33, 0.4e33];
    let l = [3.8e33; 5];
    let dq = [0.2; 5];
    let p = [1.0e5, 1.0e9, 1.0e12, 1.0e15, 1.0e17];
    let t = [5.8e3, 1.0e5, 1.0e6, 5.0e6, 1.5e7];
    let rho = [1.0e-7, 1.0e-3, 1.0e-1, 10.0, 150.0];
    let ones = [1.0; 5];
    let zeros = [0.0; 5];
    let gm = build_gyre_model_120(
        &r, &m, &l, &dq, &p, &t, &rho, &ones, &zeros, &ones, &ones, &ones,
        &ones, &ones, &zeros, &zeros, &zeros, &zeros, &zeros, &zeros, &zeros,
        5.0e10, false, true,
    )
    .expect("build gyre schema 120");
    assert_eq!(gm.version, 120);
    assert_eq!(gm.global_data, [2.0e33, 5.0e10, 3.8e33]);
    assert_eq!(gm.point_data.len(), nz); // 1 center + 4 interior (surface dropped)
    assert_eq!(gm.point_data[0][0], 0.0);
    assert_eq!(gm.point_data[0].len(), 19);
    assert_eq!(gm.point_data[1][0], 1.0e10);
    assert_eq!(gm.point_data[4][0], 4.0e10);
}

#[test]
fn brunt_n2_vanishes_in_adiabatic_homogeneous_limit_and_matches_formula() {
    use spyres_next_astero::gyre::compute_brunt_n2_from_faces;
    use spyres_next_star::consts::G;

    let dm = [1.0e32, 1.0e32, 1.0e32, 1.0e32];
    let r = [4.0e10, 3.0e10, 2.0e10, 1.0e10];
    let rho = [1.0, 1.0, 1.0, 1.0];
    let p = [1.0e14, 1.0e14, 1.0e14, 1.0e14];
    let chi_t = [1.0; 4];
    let chi_rho = [1.0; 4];
    let grad_ad = [0.4; 4];
    let grad_t_ad = [0.4; 4];
    let brunt_b_zero = [0.0; 4];

    let n2_zero = compute_brunt_n2_from_faces(
        &dm,
        0.0,
        &r,
        &rho,
        &p,
        &chi_t,
        &chi_rho,
        &grad_ad,
        &grad_t_ad,
        &brunt_b_zero,
        0.0,
        1.0,
    );
    assert!(n2_zero.iter().all(|&v| v == 0.0 && v.is_finite()));

    // Subadiabatic radiative face with non-zero composition term B.
    let grad_t = [0.25; 4];
    let brunt_b = [0.0, 0.05, 0.05, 0.05];
    let n2 = compute_brunt_n2_from_faces(
        &dm, 0.0, &r, &rho, &p, &chi_t, &chi_rho, &grad_ad, &grad_t, &brunt_b,
        0.0, 1.0,
    );
    assert_eq!(n2[0], 0.0);
    // Face k=1 encloses dm[1]+dm[2]+dm[3] = 3e32 g at r[1] = 3e10 cm.
    let g1 = G * 3.0e32 / (3.0e10 * 3.0e10);
    let expected1 = g1 * g1 * (1.0 / 1.0e14) * (0.05 - (0.25 - 0.4));
    assert!((n2[1] - expected1).abs() <= 1.0e-12 * expected1.abs());
}

#[test]
fn driver_hooks_enforce_age_and_chi2_search_limits() {
    use spyres_next_astero::driver::{
        evaluate_search_limits, StepCheckOutcome,
    };

    let mut ctrl = AsteroSearchControls::default();
    ctrl.chi2_search_limit1 = 10.0;
    ctrl.chi2_search_limit2 = 100.0;
    ctrl.chi2_relative_increase_limit = 50.0;
    ctrl.limit_num_chi2_too_big = 2;
    ctrl.max_age_for_chi2 = Some(1.0e9);

    let mut best = 1.0e99;
    let mut too_big = 0_usize;

    assert!(matches!(
        evaluate_search_limits(&ctrl, 5.0e8, 5.0, &mut best, &mut too_big),
        StepCheckOutcome::KeepGoing { sample_chi2 } if (sample_chi2 - 5.0).abs() < 1.0e-12
    ));
    assert!((best - 5.0).abs() < 1.0e-12);

    // Rising above chi2_search_limit2 after best <= chi2_search_limit1 -> xtra1.
    assert!(matches!(
        evaluate_search_limits(&ctrl, 6.0e8, 150.0, &mut best, &mut too_big),
        StepCheckOutcome::Terminate { reason } if reason == "xtra1"
    ));

    // Past max_age_for_chi2 is ignored when include_age_in_chi2_spectro = false
    // (`extras_support.f90:506,1110`), and enforced when true.
    assert!(matches!(
        evaluate_search_limits(&ctrl, 1.1e9, 4.0, &mut best, &mut too_big),
        StepCheckOutcome::KeepGoing { .. }
    ));
    ctrl.include_age_in_chi2_spectro = true;
    assert!(matches!(
        evaluate_search_limits(&ctrl, 1.1e9, 4.0, &mut best, &mut too_big),
        StepCheckOutcome::Terminate { reason } if reason == "max_age_for_chi2"
    ));
    ctrl.include_age_in_chi2_spectro = false;

    // Relative-increase counter stops on limit_num_chi2_too_big consecutive spikes.
    ctrl.chi2_search_limit2 = 1.0e9;
    too_big = 0;
    assert!(matches!(
        evaluate_search_limits(&ctrl, 7.0e8, 300.0, &mut best, &mut too_big),
        StepCheckOutcome::KeepGoing { .. }
    ));
    assert!(matches!(
        evaluate_search_limits(&ctrl, 8.0e8, 300.0, &mut best, &mut too_big),
        StepCheckOutcome::Terminate { reason } if reason == "xtra1"
    ));
}

#[test]
fn astero_max_years_dt_caps_follow_cold_hot_and_chi2_tiers() {
    use spyres_next_astero::driver::astero_max_years_for_timestep;

    let mut ctrl = AsteroSearchControls::default();
    ctrl.max_yrs_dt_when_cold = 1.0e7;
    ctrl.max_yrs_dt_when_warm = 5.0e6;
    ctrl.max_yrs_dt_when_hot = 2.5e6;
    ctrl.chi2_limit_for_small_timesteps = 25.0;
    ctrl.max_yrs_dt_chi2_small_limit = 1.25e6;
    ctrl.chi2_limit_for_smaller_timesteps = 10.0;
    ctrl.max_yrs_dt_chi2_smaller_limit = 6.25e5;
    ctrl.chi2_limit_for_smallest_timesteps = 3.0;
    ctrl.max_yrs_dt_chi2_smallest_limit = 3.125e5;

    assert_eq!(
        astero_max_years_for_timestep(&ctrl, false, None),
        Some(1.0e7)
    );
    assert_eq!(
        astero_max_years_for_timestep(&ctrl, true, None),
        Some(2.5e6)
    );
    assert_eq!(
        astero_max_years_for_timestep(&ctrl, true, Some(100.0)),
        Some(2.5e6)
    );
    assert_eq!(
        astero_max_years_for_timestep(&ctrl, true, Some(20.0)),
        Some(1.25e6)
    );
    assert_eq!(
        astero_max_years_for_timestep(&ctrl, true, Some(8.0)),
        Some(6.25e5)
    );
    assert_eq!(
        astero_max_years_for_timestep(&ctrl, true, Some(2.0)),
        Some(3.125e5)
    );
}

#[test]
fn add_atmosphere_true_returns_explicit_error() {
    use spyres_next_astero::gyre::build_gyre_model_for_star;
    use spyres_next_engine::micro::NetOut;
    use spyres_next_engine::state::{Derived, State};
    use spyres_next_star::mlt::{Convection, Criterion, MltOption, ZetaForm};

    let state = State::default();
    let derived = Derived::default();
    let net = NetOut::default();
    let conv = Convection {
        alpha: 1.8,
        criterion: Criterion::Schwarzschild,
        schwarzschild_small_d_limit: None,
        henyey_y: 1.0 / 3.0,
        henyey_nu: 8.0,
        option: MltOption::Henyey,
        zeta_form: ZetaForm::Identity,
    };
    let err = build_gyre_model_for_star(
        &state,
        &derived,
        &net,
        conv,
        &[],
        5.0e10,
        true,
        false,
        true,
        0.0,
        1.0,
    )
    .expect_err("add_atmosphere=true must error explicitly");
    assert!(err.contains("add_atmosphere"));
}

#[test]
fn use_first_values_kjeldsen_intake_and_sample_roundtrip() {
    let dir = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/example_astero");
    let ctrl = parse_search_controls(&dir)
        .expect("parse example_astero inlist_astero_search_controls");
    assert_eq!(ctrl.search_type.trim(), "use_first_values");
    assert_eq!(ctrl.correction_scheme.trim(), "kjeldsen");
    let p = ctrl.first_params();

    let mut modes: [Vec<OscResult>; 4] = Default::default();
    for l in 0..4 {
        for (i, &f) in ctrl.freq_target[l].iter().enumerate() {
            modes[l].push(OscResult {
                el: i32::try_from(l).unwrap(),
                order: 15 + i32::try_from(i).unwrap(),
                em: 0,
                inertia: 8.0e-9,
                cyclic_freq: f + 0.3,
                growth_rate: 0.0,
            });
        }
    }
    let obs = AsteroObservables {
        mass_msun: p.initial_mass,
        radius_rsun: 1.0,
        log_r: 0.0,
        lum_lsun: 1.0,
        log_l: 0.0,
        teff_k: 5772.0,
        log_g: 4.438,
        surface: SurfaceAbundances {
            h1: 0.71,
            he3: 3.0e-5,
            he4: 0.27,
        },
        surface_z_div_x: 0.0281,
        age_yr: 4.5e9,
        delta_nu_uhz: ctrl.delta_nu,
        nu_max_uhz: ctrl.nu_max,
        rcz_rsun: None,
    };
    let res = eval_next_astero_sample(&obs, &ctrl, p, 1, 200, &modes)
        .expect("evaluate kjeldsen use_first_values sample");
    assert!(res.freq_corr_applied);
    assert!(res.chi2.is_finite());
    assert!(res.chi2_seismo.is_finite());
    assert!(res.chi2_spectro.is_finite());
}

#[test]
fn fgong_conversion_and_adipls_pruned_in_intake() {
    use spyres_next_astero::adipls::{
        fgong_from_gyre_model_120, load_adipls_input, FGONG_IVAR_MIN,
    };

    let dir = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/example_astero");
    let inp = load_adipls_input(&dir)
        .expect("parse example_astero adipls.c.pruned.in");
    assert!((inp.osc.el - 0.0).abs() < 1.0e-12);

    let r = [5.0e10, 4.0e10, 3.0e10, 2.0e10, 1.0e10];
    let m = [2.0e33, 1.6e33, 1.2e33, 0.8e33, 0.4e33];
    let l = [3.8e33; 5];
    let dq = [0.2; 5];
    let p = [1.0e5, 1.0e9, 1.0e12, 1.0e15, 1.0e17];
    let t = [5.8e3, 1.0e5, 1.0e6, 5.0e6, 1.5e7];
    let rho = [1.0e-7, 1.0e-3, 1.0e-1, 10.0, 150.0];
    let ones = [1.0; 5];
    let zeros = [0.0; 5];
    let gm = build_gyre_model_120(
        &r, &m, &l, &dq, &p, &t, &rho, &ones, &zeros, &ones, &ones, &ones,
        &ones, &ones, &zeros, &zeros, &zeros, &zeros, &zeros, &zeros, &zeros,
        5.0e10, false, true,
    )
    .expect("build GyreModel120");
    let fg = fgong_from_gyre_model_120(&gm).expect("convert to FgongModel");
    assert_eq!(fg.ivar, FGONG_IVAR_MIN);
    assert_eq!(fg.nn, 5);
    assert_eq!(fg.glob[0], 2.0e33);
    assert_eq!(fg.glob[1], 5.0e10);
    // Centre-to-surface ordering and all entries finite.
    assert_eq!(fg.var[0], 0.0);
    assert!(fg.var[FGONG_IVAR_MIN] < fg.var[4 * FGONG_IVAR_MIN]);
    assert!(fg.var.iter().all(|v| v.is_finite()));
}

fn ctrl_from_namelist(tag: &str, body: &str) -> AsteroSearchControls {
    let dir = std::env::temp_dir()
        .join(format!("spyres_astero_ctrl_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("inlist_astero_search_controls");
    std::fs::write(&path, format!("&astero_search_controls\n{body}/\n"))
        .unwrap();
    let ctrl = parse_search_controls(&dir).expect("parse test controls");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir(&dir);
    ctrl
}

#[test]
fn scan_grid_generates_cartesian_grid_in_mesa_order() {
    use spyres_next_astero::search::build_scan_grid_params;

    let ctrl = ctrl_from_namelist(
        "scan_grid",
        "  param_name(1) = 'initial_mass'\n\
         vary_param(1) = .true.\n\
         first_param(1) = 1.0\n\
         min_param(1) = 0.9\n\
         max_param(1) = 1.1\n\
         delta_param(1) = 0.1\n\
         param_name(2) = 'alpha'\n\
         vary_param(2) = .true.\n\
         first_param(2) = 1.8\n\
         min_param(2) = 1.7\n\
         max_param(2) = 1.9\n\
         delta_param(2) = 0.2\n",
    );

    let grid = build_scan_grid_params(&ctrl);
    assert_eq!(grid.len(), 6);
    // Slot 0 (initial_mass) varies fastest.
    assert!((grid[0].initial_mass - 0.9).abs() < 1.0e-12);
    assert!((grid[0].alpha - 1.7).abs() < 1.0e-12);
    assert!((grid[1].initial_mass - 1.0).abs() < 1.0e-12);
    assert!((grid[1].alpha - 1.7).abs() < 1.0e-12);
    assert!((grid[2].initial_mass - 1.1).abs() < 1.0e-12);
    assert!((grid[3].initial_mass - 0.9).abs() < 1.0e-12);
    assert!((grid[3].alpha - 1.9).abs() < 1.0e-12);
    assert!((grid[5].initial_mass - 1.1).abs() < 1.0e-12);
    assert!((grid[5].alpha - 1.9).abs() < 1.0e-12);
}

#[test]
fn simplex_and_newuoa_converge_on_analytic_quadratic() {
    use spyres_next_astero::search::{run_newuoa_search, run_simplex_search};

    let mut ctrl = ctrl_from_namelist(
        "opt_quad",
        "  param_name(1) = 'initial_mass'\n\
         vary_param(1) = .true.\n\
         first_param(1) = 0.95\n\
         min_param(1) = 0.8\n\
         max_param(1) = 1.2\n\
         param_name(2) = 'alpha'\n\
         vary_param(2) = .true.\n\
         first_param(2) = 1.6\n\
         min_param(2) = 1.4\n\
         max_param(2) = 2.2\n\
         simplex_enforce_bounds = .true.\n\
         simplex_fcn_calls_max = 500\n\
         newuoa_rhoend = 1.0e-5\n",
    );
    ctrl.newuoa_max_fcn_calls = 200;
    ctrl.newuoa_rho_beg = 0.25;

    let obj = |p: &AsteroParamSet| {
        let dm = p.initial_mass - 1.03;
        let da = p.alpha - 1.85;
        dm * dm + da * da
    };

    let (sp, sf, _se) = run_simplex_search(&ctrl, obj).expect("simplex run");
    assert!(sf < 1.0e-6, "simplex chi2={sf}");
    assert!((sp.initial_mass - 1.03).abs() < 1.0e-3);
    assert!((sp.alpha - 1.85).abs() < 1.0e-3);

    let (np, nf, _ne) = run_newuoa_search(&ctrl, obj).expect("newuoa run");
    assert!(nf < 1.0e-6, "newuoa chi2={nf}");
    assert!((np.initial_mass - 1.03).abs() < 1.0e-3);
    assert!((np.alpha - 1.85).abs() < 1.0e-3);
}

#[test]
fn simplex_itermax_stops_after_budget() {
    use spyres_next_astero::search::run_simplex_search;

    let mut ctrl = ctrl_from_namelist(
        "opt_simplex_budget",
        "  param_name(1) = 'initial_mass'\n\
         vary_param(1) = .true.\n\
         first_param(1) = 0.95\n\
         min_param(1) = 0.8\n\
         max_param(1) = 1.2\n\
         param_name(2) = 'alpha'\n\
         vary_param(2) = .true.\n\
         first_param(2) = 1.6\n\
         min_param(2) = 1.4\n\
         max_param(2) = 2.2\n\
         simplex_enforce_bounds = .true.\n\
         simplex_itermax = 2\n\
         simplex_fcn_calls_max = 1000\n",
    );
    let obj = |p: &AsteroParamSet| {
        let dm = p.initial_mass - 1.03;
        let da = p.alpha - 1.85;
        dm * dm + da * da
    };

    let mut calls = 0_usize;
    let (_p, f_budget, evals_budget) = run_simplex_search(&ctrl, |p| {
        calls += 1;
        obj(p)
    })
    .expect("simplex with itermax=2");
    assert_eq!(calls, evals_budget);
    // Initial 2D simplex uses n+1 = 3 calls; 2 iterations without ARS use at
    // most 2 * (reflect + contract + shrink(n)) = 8 additional calls.
    assert!(
        evals_budget <= 11,
        "itermax=2 exceeded upper bound: {evals_budget}"
    );

    ctrl.simplex_itermax = 1000;
    let (_pf, f_full, evals_full) =
        run_simplex_search(&ctrl, obj).expect("simplex with itermax=1000");
    assert!(
        evals_budget < evals_full,
        "budget={evals_budget} should be < full={evals_full}"
    );
    assert!(
        f_full < f_budget,
        "full chi2={f_full} should improve on budget chi2={f_budget}"
    );

    ctrl.simplex_itermax = 0;
    assert!(run_simplex_search(&ctrl, obj)
        .unwrap_err()
        .contains("simplex_itermax"));
}

#[test]
fn freq_check_accepts_within_tol_and_rejects_outside_or_missing_order() {
    use spyres_next_astero::driver::{verify_expected_mode, FreqCheckSpec};

    let spec = FreqCheckSpec {
        el: 0,
        order: 4,
        expected_freq_uhz: 375.0,
        rel_tol: 0.03,
    };
    let ok_modes = [OscResult {
        el: 0,
        order: 4,
        em: 0,
        inertia: 1.0e-7,
        cyclic_freq: 380.0,
        growth_rate: 0.0,
    }];
    let ok = verify_expected_mode(&ok_modes, &spec);
    assert!(ok.ok);
    assert!((ok.actual_freq_uhz.unwrap() - 380.0).abs() < 1.0e-12);

    let bad_modes = [OscResult {
        el: 0,
        order: 4,
        em: 0,
        inertia: 1.0e-7,
        cyclic_freq: 400.0,
        growth_rate: 0.0,
    }];
    let bad = verify_expected_mode(&bad_modes, &spec);
    assert!(!bad.ok);
    assert!(bad.rel_err.unwrap() > 0.03);

    let missing_modes = [OscResult {
        el: 0,
        order: 5,
        em: 0,
        inertia: 1.0e-7,
        cyclic_freq: 375.0,
        growth_rate: 0.0,
    }];
    let miss = verify_expected_mode(&missing_modes, &spec);
    assert!(!miss.ok);
    assert!(miss.actual_freq_uhz.is_none());
}

#[test]
fn redistrb_pruned_in_intake_for_mesh_redistribution() {
    use spyres_next_astero::adipls::load_redistrb_input;

    let dir = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/astero_adipls");
    let st = load_redistrb_input(&dir)
        .expect("parse astero_adipls redistrb.c.pruned.in");
    assert_eq!(st.cfg.nn, 2001);
}

#[test]
fn chi2_radial_limit_skips_best_update_and_caps_dt_at_warm() {
    use spyres_next_astero::driver::{
        evaluate_sample_with_radial_limit, StepCheckOutcome,
    };

    let mut ctrl = AsteroSearchControls::default();
    ctrl.nl[1] = 1;
    ctrl.chi2_radial_limit = 30.0;
    ctrl.limit_num_chi2_too_big = 2;
    ctrl.max_yrs_dt_when_cold = 1.0e7;
    ctrl.max_yrs_dt_when_warm = 5.0e6;
    ctrl.max_yrs_dt_when_hot = 2.5e6;
    ctrl.chi2_limit_for_small_timesteps = 25.0;
    ctrl.max_yrs_dt_chi2_small_limit = 1.0e6;

    let mut best = 1.0e99;
    let mut too_big = 0_usize;
    let mut next_dt = None;

    let skip = evaluate_sample_with_radial_limit(
        &ctrl,
        1.0e9,
        12.0,
        45.0,
        &mut best,
        &mut too_big,
        &mut next_dt,
    );
    assert_eq!(skip, StepCheckOutcome::Skip);
    assert_eq!(best, 1.0e99);
    assert_eq!(too_big, 0);
    assert_eq!(next_dt, Some(5.0e6));

    let keep = evaluate_sample_with_radial_limit(
        &ctrl,
        1.0e9,
        12.0,
        20.0,
        &mut best,
        &mut too_big,
        &mut next_dt,
    );
    assert!(matches!(
        keep,
        StepCheckOutcome::KeepGoing { sample_chi2 } if (sample_chi2 - 12.0).abs() < 1.0e-12
    ));
    assert!((best - 12.0).abs() < 1.0e-12);
    assert_eq!(next_dt, Some(1.0e6));

    // Once a best sample is recorded, consecutive chi2_radial > limit steps
    // count toward limit_num_chi2_too_big and terminate with "xtra1" on > 2.
    for expected in [1_usize, 2] {
        let out = evaluate_sample_with_radial_limit(
            &ctrl,
            1.0e9,
            50.0,
            45.0,
            &mut best,
            &mut too_big,
            &mut next_dt,
        );
        assert_eq!(out, StepCheckOutcome::Skip);
        assert_eq!(too_big, expected);
    }
    let stop = evaluate_sample_with_radial_limit(
        &ctrl,
        1.0e9,
        50.0,
        45.0,
        &mut best,
        &mut too_big,
        &mut next_dt,
    );
    assert!(matches!(
        stop,
        StepCheckOutcome::Terminate { reason } if reason == "xtra1"
    ));
}

#[test]
fn chi2_radial_limit_keeps_sample_when_no_non_radial_modes() {
    use spyres_next_astero::driver::{
        evaluate_sample_with_radial_limit, StepCheckOutcome,
    };

    let mut ctrl = AsteroSearchControls::default();
    ctrl.nl = [2, 0, 0, 0];
    ctrl.chi2_radial_limit = 30.0;
    let mut best = 1.0e99;
    let mut too_big = 0_usize;
    let mut next_dt = None;

    let out = evaluate_sample_with_radial_limit(
        &ctrl,
        1.0e9,
        39_467.51,
        45.0,
        &mut best,
        &mut too_big,
        &mut next_dt,
    );
    assert!(matches!(
        out,
        StepCheckOutcome::KeepGoing { sample_chi2 }
            if (sample_chi2 - 39_467.51).abs() < 1.0e-12
    ));
    assert!((best - 39_467.51).abs() < 1.0e-12);
}

#[test]
fn chi2_radial_limit_skips_sample_when_non_radial_modes_requested() {
    use spyres_next_astero::driver::{
        evaluate_sample_with_radial_limit, StepCheckOutcome,
    };

    let mut ctrl = AsteroSearchControls::default();
    ctrl.nl = [2, 1, 0, 0];
    ctrl.chi2_radial_limit = 30.0;
    let mut best = 1.0e99;
    let mut too_big = 0_usize;
    let mut next_dt = None;

    let out = evaluate_sample_with_radial_limit(
        &ctrl,
        1.0e9,
        39_467.51,
        45.0,
        &mut best,
        &mut too_big,
        &mut next_dt,
    );
    assert_eq!(out, StepCheckOutcome::Skip);
    assert_eq!(best, 1.0e99);
}

#[test]
fn unnamed_constraint_defaults_to_zero_and_non_finite_best_chi2_errors() {
    use spyres_astero::eval::sample::AsteroSampleResult;

    let dir = std::env::temp_dir()
        .join(format!("spyres_astero_unnamed_c1_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let inlist = dir.join("inlist_astero_search_controls");
    std::fs::write(
        &inlist,
        "&astero_search_controls\n\
         constraint_target(1) = 1.0\n\
         constraint_sigma(1) = 1.0e-3\n\
         include_constraint_in_chi2_spectro(1) = .true.\n\
         chi2_seismo_fraction = 0.0\n\
         normalize_chi2_spectro = .true.\n\
         /\n",
    )
    .unwrap();
    let ctrl = parse_search_controls(&dir).expect("parse unnamed constraint");
    let _ = std::fs::remove_file(&inlist);
    let _ = std::fs::remove_dir(&dir);

    let obs = AsteroObservables {
        mass_msun: 1.0,
        radius_rsun: 1.0,
        log_r: 0.0,
        lum_lsun: 1.0,
        log_l: 0.0,
        teff_k: 5772.0,
        log_g: 4.438,
        surface: SurfaceAbundances {
            h1: 0.72,
            he3: 2.5e-5,
            he4: 0.26,
        },
        surface_z_div_x: 0.02293,
        age_yr: 4.5695e9,
        delta_nu_uhz: 135.0,
        nu_max_uhz: 3100.0,
        rcz_rsun: None,
    };
    let vals = obs.fill_constraints(&ctrl).expect("fill constraints");
    assert_eq!(vals[0].to_bits(), 0.0_f64.to_bits());
    let modes: [Vec<OscResult>; 4] = Default::default();
    let sample =
        eval_next_astero_sample(&obs, &ctrl, ctrl.first_params(), 1, 1, &modes)
            .expect("eval sample");
    assert!(sample.chi2_spectro.is_finite());
    assert!((sample.chi2_spectro - 1.0e6).abs() <= 1.0e-6);

    let nan_sample = AsteroSampleResult {
        chi2: f64::NAN,
        ..sample.clone()
    };
    let err =
        compare_best_against_mesa(&[nan_sample], true, "age_target", None)
            .expect_err("non-finite best chi2 must fail closed");
    assert!(err.contains("non-finite"));

    let mut bad_vals = vals;
    bad_vals[0] = f64::NAN;
    let bad_spectro = AsteroSampleResult {
        chi2: f64::NAN,
        chi2_spectro: f64::NAN,
        ..sample
    };
    let term_err = spyres_next_astero::driver::check_sample_chi2_finite(
        &bad_spectro,
        &ctrl,
        &obs,
        &bad_vals,
    )
    .expect_err("non-finite chi2_spectro must fail naming term");
    assert!(term_err.contains("non-finite chi2"));
    assert!(term_err.contains("chi2_spectro"));
    assert!(term_err.contains("constraint(1)"));
}

#[test]
fn unnamed_constraint_closed_sum_and_intake_warning_match_mesa() {
    use spyres_next_astero::driver::write_astero_intake;

    let tmp = std::env::temp_dir()
        .join(format!("spyres_astero_closed_sum_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let inlist = tmp.join("inlist_astero_search_controls");
    std::fs::write(
        &inlist,
        "&astero_search_controls\n\
         constraint_target(1) = 1.0\n\
         constraint_sigma(1) = 1.0e-3\n\
         include_constraint_in_chi2_spectro(1) = .true.\n\
         constraint_name(3) = 'radius'\n\
         constraint_target(3) = 1.0\n\
         constraint_sigma(3) = 1.0e-3\n\
         include_constraint_in_chi2_spectro(3) = .true.\n\
         constraint_name(5) = 'M_H'\n\
         constraint_target(5) = 0.0\n\
         constraint_sigma(5) = 1.0e-3\n\
         include_constraint_in_chi2_spectro(5) = .true.\n\
         Z_div_X_solar = 0.02293\n\
         chi2_seismo_fraction = 0.0\n\
         normalize_chi2_spectro = .true.\n\
         /\n",
    )
    .unwrap();
    let ctrl = parse_search_controls(&tmp).expect("parse closed sum controls");
    let intake_path =
        write_astero_intake(&tmp, &ctrl, "00").expect("write intake");
    let intake = std::fs::read_to_string(&intake_path).unwrap();
    let _ = std::fs::remove_file(&intake_path);
    let _ = std::fs::remove_file(&inlist);
    let _ = std::fs::remove_dir(&tmp);
    assert!(intake.contains(
        "constraint 1 has a target but no name: its value is taken as 0, \
         as MESA does"
    ));

    let m_h = -0.001_739_895_015_409_955_8_f64;
    let z_div_x = 0.022_93_f64 * 10.0_f64.powf(m_h);
    let h1 = 0.72_f64;
    let he4 = 1.0_f64 - h1 * (1.0_f64 + z_div_x);
    let obs = AsteroObservables {
        mass_msun: 1.0,
        radius_rsun: 1.023_138_742_832_329_8,
        log_r: 0.0,
        lum_lsun: 1.0,
        log_l: 0.0,
        teff_k: 5679.935_626_953_943,
        log_g: 4.438,
        surface: SurfaceAbundances { h1, he3: 0.0, he4 },
        surface_z_div_x: z_div_x,
        age_yr: 4.5695e9,
        delta_nu_uhz: 136.8,
        nu_max_uhz: 2964.1,
        rcz_rsun: None,
    };
    let modes: [Vec<OscResult>; 4] = Default::default();
    let sample =
        eval_next_astero_sample(&obs, &ctrl, ctrl.first_params(), 1, 1, &modes)
            .expect("eval closed sum");
    let want: f64 = (1.0e6 + 535.401_419_860_7 + 3.027_234_664_6) / 3.0;
    assert!((want - 333_512.809_551_508_5).abs() <= 1.0e-9);
    assert!(
        (sample.chi2_spectro - want).abs() <= 1.0e-6,
        "got={} want={want}",
        sample.chi2_spectro
    );
    assert!((sample.chi2 - want).abs() <= 1.0e-6);
}

#[test]
fn allowed_trial_stop_accepts_max_age_and_rejects_errors() {
    use spyres_next_astero::driver::is_allowed_trial_stop;

    assert!(is_allowed_trial_stop("xtra1"));
    assert!(is_allowed_trial_stop("max_age_for_chi2"));
    assert!(is_allowed_trial_stop("age_target"));
    assert!(is_allowed_trial_stop("max_age"));
    assert!(is_allowed_trial_stop(
        "max_age: 2000000000 >= 2000000000 (do_one_utils.f90:769)"
    ));
    assert!(!is_allowed_trial_stop("max_age_error"));
    assert!(!is_allowed_trial_stop("max_steps 600"));
    assert!(!is_allowed_trial_stop("solve failure"));
}

#[test]
fn sigmas_coeff_limits_enforce_delta_nu_and_constraint_bounds() {
    use spyres_next_astero::driver::check_sigmas_limits;

    let ctrl = ctrl_from_namelist(
        "sigmas_limits",
        "  delta_nu = 100.0\n\
         delta_nu_sigma = 2.0\n\
         sigmas_coeff_for_delta_nu_limit = -3.0\n\
         constraint_name(1) = 'Teff'\n\
         constraint_target(1) = 6000.0\n\
         constraint_sigma(1) = 50.0\n\
         sigmas_coeff_for_constraint_limit(1) = -4.0\n\
         constraint_name(2) = 'log_L'\n\
         constraint_target(2) = 0.5\n\
         constraint_sigma(2) = 0.1\n\
         sigmas_coeff_for_constraint_limit(2) = 5.0\n",
    );
    let mut obs = AsteroObservables {
        mass_msun: 1.0,
        radius_rsun: 1.0,
        log_r: 0.0,
        lum_lsun: 1.0,
        log_l: 0.5,
        teff_k: 6000.0,
        log_g: 4.4,
        surface: SurfaceAbundances {
            h1: 0.7,
            he3: 0.0,
            he4: 0.28,
        },
        surface_z_div_x: 0.02,
        age_yr: 1.0e9,
        delta_nu_uhz: 100.0,
        nu_max_uhz: 3000.0,
        rcz_rsun: None,
    };
    let mut vals = [f64::NAN; spyres_astero::inlist::controls::MAX_CONSTRAINTS];
    vals[0] = 6000.0;
    vals[1] = 0.5;
    assert_eq!(check_sigmas_limits(&ctrl, &obs, &vals), None);

    // Below delta_nu + sigma*(-3) = 94.0 terminates.
    obs.delta_nu_uhz = 93.9;
    assert_eq!(
        check_sigmas_limits(&ctrl, &obs, &vals).as_deref(),
        Some("delta_nu_limit")
    );
    obs.delta_nu_uhz = 100.0;

    // Below Teff target + sigma*(-4) = 5800.0 terminates.
    vals[0] = 5799.0;
    assert_eq!(
        check_sigmas_limits(&ctrl, &obs, &vals).as_deref(),
        Some("constraint_limit(1)")
    );
    vals[0] = 6000.0;

    // Above log_L target + sigma*(+5) = 1.0 terminates.
    vals[1] = 1.01;
    assert_eq!(
        check_sigmas_limits(&ctrl, &obs, &vals).as_deref(),
        Some("constraint_limit(2)")
    );
}

#[test]
fn just_call_my_extras_max_steps_and_surface_corr_round_trip() {
    use spyres_next_astero::driver::{
        eval_surface_corr_perfect_round_trip, resolve_max_steps,
        MatchedSurfaceModes, SurfaceEffectsTargets,
    };

    // Preserve explicit `max_model_number = 0` for 0-step saved-model runs.
    assert_eq!(resolve_max_steps(0, Some(0)), 0);
    assert_eq!(resolve_max_steps(0, Some(1500)), 1500);
    assert_eq!(resolve_max_steps(0, None), u64::MAX);
    assert_eq!(resolve_max_steps(10, Some(0)), 10);

    // Synthetic l=0,1 solar-like modes exercising all 4 perfect round-trips.
    let mut els = Vec::new();
    let mut freq = Vec::new();
    let mut inertia = Vec::new();
    let mut sig = Vec::new();
    let mut l0_freq = Vec::new();
    let mut l0_inertia = Vec::new();
    for i in 0..8_usize {
        let f = 2000.0 + 135.0 * i as f64;
        let inert = 1.0e-7 / (1.0 + 0.1 * i as f64);
        els.push(0);
        freq.push(f);
        inertia.push(inert);
        sig.push(0.01);
        l0_freq.push(f);
        l0_inertia.push(inert);
    }
    for i in 0..6_usize {
        let f = 2067.0 + 135.0 * i as f64;
        let inert = 1.2e-7 / (1.0 + 0.1 * i as f64);
        els.push(1);
        freq.push(f);
        inertia.push(inert);
        sig.push(0.01);
    }
    let matched = MatchedSurfaceModes {
        els,
        obs: freq.clone(),
        sig,
        freq,
        inertia,
        l0_freq,
        l0_inertia,
        l0_obs: Vec::new(),
    };
    let targets = SurfaceEffectsTargets::REF;
    eval_surface_corr_perfect_round_trip(&matched, 3090.0, &targets, 1.0e-12)
        .expect("perfect surface-effects round-trip");
}

#[test]
fn just_call_my_extras_refuses_other_missing_controls_and_writes_intake() {
    use spyres_next_astero::driver::{run_astero_case, AsteroRunOptions};

    let mesa_dir = spyres_utils::resolve_mesa_test_inputs_dir();
    let case_dir = mesa_dir.join("astero/test_suite/astero_gyre");
    let tmp = std::env::temp_dir()
        .join(format!("spyres_astero_d_intake_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let out_dir = tmp.join("out");
    let src_dir = tmp.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::copy(
        case_dir.join("src/run_star_extras.f90"),
        src_dir.join("run_star_extras.f90"),
    )
    .unwrap();
    let bad_header = tmp.join("inlist_bad");
    std::fs::write(
        &bad_header,
        "&star_job\n\
         astero_just_call_my_extras_check_model = .true.\n\
         /\n\
         &controls\n\
         use_other_mesh_delta_coeff_factor = .true.\n\
         /\n",
    )
    .unwrap();
    let err = run_astero_case(&AsteroRunOptions {
        case_dir,
        header_inlist: bad_header.clone(),
        mesa_dir,
        out_dir: out_dir.clone(),
        max_steps_per_trial: 0,
        min_magnitude_brunt_b: 0.0,
        brunt_n2_coefficient: 1.0,
        tau: (1.0, 2.0 / 3.0),
        mesa_ref: None,
        freq_check: None,
    })
    .expect_err("refused star control must fail intake");
    assert!(
        err.contains("star intake refused controls")
            && err.contains("use_other_mesh_delta_coeff_factor"),
        "unexpected error: {err}"
    );
    let intake = std::fs::read_to_string(out_dir.join("intake.txt"))
        .expect("intake.txt must be written even on refusal");
    assert!(intake.contains("use_other_mesh_delta_coeff_factor"));
    assert!(intake.contains(
        "# astero_run honours: astero_just_call_my_extras_check_model"
    ));
    assert!(intake.contains("# astero intake"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn required_termination_code_matching_and_history_columns() {
    use spyres_next_astero::driver::matches_required_termination;
    use spyres_next_star::run::history_columns;

    assert!(matches_required_termination("max_model_number", None));
    assert!(matches_required_termination("max_model_number", Some("")));
    assert!(matches_required_termination(
        "xa_central_lower_limit",
        Some("xa_central_lower_limit")
    ));
    assert!(matches_required_termination(
        "xa_central_lower_limit(1) h1: 0.0009 < 0.001",
        Some("xa_central_lower_limit")
    ));
    assert!(matches_required_termination(
        "xa_central_lower_limit: reached",
        Some("xa_central_lower_limit")
    ));
    assert!(!matches_required_termination(
        "max_model_number",
        Some("xa_central_lower_limit")
    ));

    let cols = history_columns(None);
    assert!(cols.contains(&"center_h1"));
    assert!(cols.contains(&"mass_conv_core"));
}

#[test]
fn validate_supported_controls_accepts_defaults_and_refuses_unsupported() {
    use spyres_next_astero::driver::validate_supported_controls;

    let mut base = AsteroSearchControls::default();
    base.search_type = "from_file".to_owned();
    base.avg_age_sigma_limit = 9999.0;
    base.avg_model_number_sigma_limit = 9999.0;
    assert!(validate_supported_controls(&base).is_ok());

    let mut ufv = base.clone();
    ufv.search_type = "use_first_values".to_owned();
    ufv.avg_age_sigma_limit = 5.0;
    ufv.avg_model_number_sigma_limit = 5.0;
    assert!(validate_supported_controls(&ufv).is_ok());

    let mut bad = base.clone();
    bad.eval_chi2_at_target_age_only = true;
    bad.num_smaller_steps_before_age_target = 0;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("eval_chi2_at_target_age_only"));
    bad.age_target = 4.5695e9;
    bad.num_smaller_steps_before_age_target = 50;
    bad.dt_for_smaller_steps_before_age_target = 6.5e5;
    assert!(validate_supported_controls(&bad).is_ok());
    assert_eq!(
        spyres_next_astero::driver::age_target_max_dt_yr(&bad, 3.0e9, 1.0e7),
        None
    );
    let rev = spyres_next_astero::driver::age_target_max_dt_yr(
        &bad,
        4.5695e9 - 2.0e8,
        1.0e7,
    )
    .expect("clamped inside step window");
    assert!((rev - 9.8e6).abs() <= 1.0e-6 * 1.0e7);
    let exact = spyres_next_astero::driver::age_target_max_dt_yr(
        &bad,
        4.5695e9 - 5.0e6,
        1.0e7,
    )
    .expect("clamped to remaining years");
    assert!((exact - 5.0e6).abs() <= 1.0e-9 * 5.0e6);
    // Starting from `&controls max_years_for_timestep = 1e8` reaches
    // `age_target = 4.5695e9` in far fewer steps than `max_yrs_dt_when_cold`
    // (`1e7`, which takes ~597 steps even at max `dt`).
    let steps_at_cap = |init_max_yr: f64| -> usize {
        let mut age = 0.0_f64;
        let mut cap = init_max_yr;
        let mut steps = 0_usize;
        while age < bad.age_target && steps < 1000 {
            if let Some(rev) =
                spyres_next_astero::driver::age_target_max_dt_yr(&bad, age, cap)
            {
                cap = rev;
            }
            age += cap;
            steps += 1;
        }
        steps
    };
    assert_eq!(steps_at_cap(1.0e8), 134);
    assert_eq!(steps_at_cap(1.0e7), 597);

    bad = base.clone();
    bad.include_age_in_chi2_spectro = true;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("dt_for_smaller_steps_before_age_target"));
    bad.num_smaller_steps_before_age_target = 0;
    assert!(validate_supported_controls(&bad).is_ok());

    bad = base.clone();
    bad.restart_scan_grid_from_file = true;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("restart_scan_grid_from_file"));

    bad = base.clone();
    bad.restart_simplex_from_file = true;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("restart_simplex_from_file"));

    bad = base.clone();
    bad.gyre_non_ad = true;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("gyre_non_ad"));

    bad = base.clone();
    bad.search_type = "simplex".to_owned();
    bad.simplex_itermax = 2;
    assert!(validate_supported_controls(&bad).is_ok());
    bad.simplex_itermax = 0;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("simplex_itermax"));
    bad.simplex_itermax = 1000;
    bad.simplex_alpha = 1.5;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("simplex_alpha"));
    bad.simplex_alpha = 1.0;
    bad.simplex_beta = 2.5;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("simplex_beta"));
    bad.simplex_beta = 2.0;
    bad.simplex_gamma = 0.7;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("simplex_gamma"));
    bad.simplex_gamma = 0.5;
    bad.simplex_delta = 0.7;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("simplex_delta"));

    bad = base.clone();
    bad.avg_age_sigma_limit = 5.0;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("avg_age_sigma_limit"));

    bad = base.clone();
    bad.avg_model_number_sigma_limit = 5.0;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("avg_model_number_sigma_limit"));

    bad = base.clone();
    bad.save_info_for_last_model = true;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("save_info_for_last_model"));

    bad = base.clone();
    bad.save_controls = true;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("save_controls"));

    bad = base.clone();
    bad.save_mode_model_number = 42;
    assert!(validate_supported_controls(&bad)
        .unwrap_err()
        .contains("save_mode_model_number"));

    // Verify real example_astero and fast_from_file inlists are accepted.
    let ex_dir = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/example_astero");
    let ex_ctrl = parse_search_controls(&ex_dir).expect("parse example");
    assert!(validate_supported_controls(&ex_ctrl).is_ok());

    let fff_dir = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/fast_from_file");
    let fff_ctrl = parse_search_controls(&fff_dir).expect("parse fff");
    assert!(validate_supported_controls(&fff_ctrl).is_ok());
}

#[test]
fn observable_options_defaults_match_mesa_star_controls() {
    use spyres_next_astero::adapter::{
        ObservableOptions, STAR_DELTA_NU_SUN, STAR_NU_MAX_SUN,
        STAR_TEFF_SUN_ASTERO,
    };

    let opts = ObservableOptions::default();
    assert_eq!(opts.nu_max_sun, 3078.0);
    assert_eq!(opts.delta_nu_sun, 134.91);
    assert_eq!(opts.teff_sun, 5772.0);
    assert_eq!(opts.nu_max_sun, STAR_NU_MAX_SUN);
    assert_eq!(opts.delta_nu_sun, STAR_DELTA_NU_SUN);
    assert_eq!(opts.teff_sun, STAR_TEFF_SUN_ASTERO);
}

#[test]
fn radial_limit_early_out_skips_nonradial_degrees() {
    let mut ctrl = ctrl_from_namelist(
        "radial_early_out",
        "  chi2_seismo_fraction = 0.667\n\
         chi2_seismo_r_02_fraction = 0.5\n\
         normalize_chi2_seismo_frequencies = .true.\n\
         chi2_radial_limit = 30.0\n\
         nl(0) = 2\n\
         freq_target(0,1) = 3200.0\n\
         freq_target(0,2) = 3350.0\n\
         freq_sigma(0,1) = 1.0\n\
         freq_sigma(0,2) = 1.0\n\
         nl(1) = 1\n\
         freq_target(1,1) = 3275.0\n\
         freq_sigma(1,1) = 1.0\n\
         nl(2) = 1\n\
         freq_target(2,1) = 3190.0\n\
         freq_sigma(2,1) = 1.0\n",
    );
    ctrl.correction_scheme = String::new();
    let p = ctrl.first_params();
    let obs = AsteroObservables {
        mass_msun: 1.0,
        radius_rsun: 1.0,
        log_r: 0.0,
        lum_lsun: 1.0,
        log_l: 0.0,
        teff_k: 5772.0,
        log_g: 4.438,
        surface: SurfaceAbundances {
            h1: 0.71,
            he3: 0.0,
            he4: 0.27,
        },
        surface_z_div_x: 0.02,
        age_yr: 1.0e9,
        delta_nu_uhz: 150.0,
        nu_max_uhz: 3200.0,
        rcz_rsun: None,
    };
    // l=0 is off by 10 sigma -> chi2_radial = 100 > 30; leave l=1,2 empty so
    // the test proves non-radial degrees are skipped rather than matched.
    let mut modes: [Vec<OscResult>; 4] = Default::default();
    modes[0].push(OscResult {
        el: 0,
        order: 20,
        em: 0,
        inertia: 1.0e-8,
        cyclic_freq: 3210.0,
        growth_rate: 0.0,
    });
    modes[0].push(OscResult {
        el: 0,
        order: 21,
        em: 0,
        inertia: 1.0e-8,
        cyclic_freq: 3360.0,
        growth_rate: 0.0,
    });
    let res = eval_next_astero_sample(&obs, &ctrl, p, 1, 100, &modes)
        .expect("early-out must return Ok sample, not r02 Err");
    assert_eq!(res.chi2, 1.0e99);
    assert_eq!(res.chi2_seismo, 1.0e99);
    assert!((res.chi2_radial - 100.0).abs() < 1.0e-12);
    assert!(res.model_freqs[1].is_empty());
    assert!(res.model_freqs[2].is_empty());
}

#[test]
fn verify_astero_extras_and_set_param_refuse_unknowns() {
    use spyres_next_astero::driver::{
        validate_param_names, verify_astero_extras, write_astero_intake,
    };
    use spyres_next_astero::search::try_set_param_by_name;

    let ex_dir = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/example_astero");
    let ex_decl = verify_astero_extras(&ex_dir).expect("known example extras");
    assert_eq!(ex_decl.set_params.len(), 5);

    let fff_dir = spyres_utils::resolve_mesa_test_inputs_dir()
        .join("astero/test_suite/fast_from_file");
    let fff_decl = verify_astero_extras(&fff_dir).expect("known fff extras");
    assert_eq!(fff_decl.set_params.len(), 8);

    // Unknown run_star_extras.f90 digest must be refused.
    let tmp = std::env::temp_dir()
        .join(format!("spyres_astero_bad_extras_{}", std::process::id()));
    let src = tmp.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("run_star_extras.f90"), "! unknown\n").unwrap();
    let err = verify_astero_extras(&tmp)
        .expect_err("unknown extras digest must fail");
    assert!(err.contains("unsupported run_star_extras.f90 sha256"));

    // intake.txt lists un-written output/trace keys once as "not written".
    let fff_ctrl = parse_search_controls(&fff_dir).expect("parse fff");
    let intake_path =
        write_astero_intake(&tmp, &fff_ctrl, fff_decl.extras_sha256)
            .expect("write intake.txt");
    let intake_txt = std::fs::read_to_string(&intake_path).unwrap();
    assert!(
        intake_txt.contains("core edge: where it applies (unified defaults)")
    );
    assert!(
        intake_txt.contains("save_next_best_at_higher_frequency: not written")
    );
    assert!(intake_txt.contains("best_model_gyre_filename: not written"));
    let _ = std::fs::remove_file(&intake_path);
    let _ = std::fs::remove_file(src.join("run_star_extras.f90"));
    let _ = std::fs::remove_dir(&src);
    let _ = std::fs::remove_dir(&tmp);

    // Unmapped set_param name must be refused by try_set_param_by_name, by
    // the namelist parser, and by validate_param_names across declarations.
    let mut p = fff_ctrl.first_params();
    assert!(try_set_param_by_name(&mut p, "bogus_param", 1.0)
        .unwrap_err()
        .contains("invalid name in set_param"));
    let bad_dir = std::env::temp_dir()
        .join(format!("spyres_astero_bad_param_{}", std::process::id()));
    std::fs::create_dir_all(&bad_dir).unwrap();
    let bad_path = bad_dir.join("inlist_astero_search_controls");
    std::fs::write(
        &bad_path,
        "&astero_search_controls\n  param_name(1) = 'bogus_param'\n/\n",
    )
    .unwrap();
    let parse_err =
        parse_search_controls(&bad_dir).expect_err("parser must refuse bogus");
    assert!(parse_err.contains("bogus_param"));
    let _ = std::fs::remove_file(&bad_path);
    let _ = std::fs::remove_dir(&bad_dir);
    assert!(validate_param_names(&fff_ctrl, ex_decl.set_params)
        .unwrap_err()
        .contains("unsupported parameter 'semiconv'"));
    let ex_ctrl = parse_search_controls(&ex_dir).expect("parse example");
    assert!(validate_param_names(&ex_ctrl, ex_decl.set_params).is_ok());
    assert!(validate_param_names(&fff_ctrl, fff_decl.set_params).is_ok());
}
