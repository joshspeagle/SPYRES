// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `search/track_extras.rs` (part 1: averages, age decay, constraints).

mod lifecycle;

use std::path::Path;

use spyres_const::SECYER;
use spyres_star::controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, StarControls, StarError,
    StarJobControls,
};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::state::model::StarModel;
use spyres_star::{load_zams_model, set_hydro_vars};

use super::{AsteroTrackExtras, SampleAverages, FAILED_TRACK_CHI2};
use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{
    AsteroSearchControls, SpectroConstraint, MAX_CONSTRAINTS,
};
use crate::search::driver::AsteroCaseHooks;

struct ScriptedHooks {
    rcz_result: Result<f64, &'static str>,
    calls: usize,
}

impl AsteroCaseHooks for ScriptedHooks {
    fn set_param(
        &mut self,
        _bundle: &mut InlistBundle,
        _ctrl: &AsteroSearchControls,
        _name: &str,
        _val: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        _ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        self.calls += 1;
        match name {
            "Teff" => Ok(model.teff),
            "Rcz" => self
                .rcz_result
                .map_err(|msg| StarError::InvalidInput(String::from(msg))),
            other => Err(StarError::InvalidInput(format!(
                "unknown history column '{other}'"
            ))),
        }
    }
}

pub(super) fn zams_model() -> StarModel {
    let controls = StarControls {
        zbase: 0.02,
        calculate_brunt_n2: true,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut model);
    model
}

fn make_extras<'a, 'h>(
    ctrl: &'a AsteroSearchControls,
    hooks: &'h mut ScriptedHooks,
    root: &'a Path,
) -> AsteroTrackExtras<'a, 'h> {
    AsteroTrackExtras {
        ctrl,
        hooks: Some(hooks),
        after_evolve_termination: None,
        params: ctrl.first_params(),
        sample_number: 1,
        case_dir: root,
        output_root: root,
        write_profiles_enabled: false,
        best_sample: None,
        astero_termination_reason: None,
        averages: SampleAverages::NONE,
        bad_count: 0,
        astero_using_revised_max_yr_dt: false,
        astero_revised_max_yr_dt: 1.0e8,
        astero_max_dt_next: 1.0e99,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        checked_model_number: None,
        eval_error: None,
        just_call_my_extras: false,
        current_chi2: 0.0,
        current_delta_nu_model: 0.0,
        current_surf_coef1: 0.0,
        current_surf_coef2: 0.0,
        module_ratios: None,
    }
}

pub(super) fn sample(
    chi2: f64,
    age_yr: f64,
    model_number: usize,
) -> AsteroSampleResult {
    AsteroSampleResult {
        sample_number: 1,
        params: AsteroSearchControls::default().first_params(),
        model_number,
        age_yr,
        teff: 5777.0,
        logg: 4.44,
        log_l: 0.0,
        log_r: 0.0,
        constraint_values: [f64::NAN; MAX_CONSTRAINTS],
        delta_nu_uhz: 0.0,
        nu_max_uhz: 0.0,
        a_div_r: 0.0,
        correction_r: 0.0,
        chi2,
        chi2_seismo: FAILED_TRACK_CHI2,
        chi2_spectro: FAILED_TRACK_CHI2,
        chi2_radial: FAILED_TRACK_CHI2,
        chi2_r010: 0.0,
        chi2_r02: 0.0,
        model_freqs: Default::default(),
        model_freqs_corr: Default::default(),
        model_inertias: Default::default(),
        model_orders: Default::default(),
        surf_coef1: 0.0,
        surf_coef2: 0.0,
        ratios_n: 0,
        ratios_l0_first: 0,
        ratios_l1_first: 0,
        obs_r01: Vec::new(),
        obs_r01_sigmas: Vec::new(),
        model_r01: Vec::new(),
        obs_r10: Vec::new(),
        obs_r10_sigmas: Vec::new(),
        model_r10: Vec::new(),
        obs_r02: Vec::new(),
        obs_r02_sigmas: Vec::new(),
        model_r02: Vec::new(),
        model_freqs_alt_up: Default::default(),
        model_freqs_corr_alt_up: Default::default(),
        model_inertias_alt_up: Default::default(),
        model_orders_alt_up: Default::default(),
        model_freqs_alt_down: Default::default(),
        model_freqs_corr_alt_down: Default::default(),
        model_inertias_alt_down: Default::default(),
        model_orders_alt_down: Default::default(),
        op_code: None,
        freq_corr_applied: false,
    }
}

/// Averages over the 3 best of 4 samples by chi^2; sigma is the sample
/// standard deviation (`astero_run_support.f90:1045-1102`).
#[test]
fn sample_averages_use_the_best_samples_by_chi2() {
    let ctrl = AsteroSearchControls {
        min_num_samples_for_avg: 2,
        max_num_samples_for_avg: 3,
        ..AsteroSearchControls::default()
    };
    let rows = [
        (4.0, 100.0, 10),
        (1.0, 200.0, 20),
        (2.0, 400.0, 40),
        (3.0, 600.0, 60),
    ];
    let samples: Vec<_> =
        rows.iter().map(|&(c, a, m)| sample(c, a, m)).collect();
    let avg = SampleAverages::from_samples(&samples, &ctrl);
    // Best three: ages 200, 400, 600 (model numbers 20, 40, 60).
    assert_eq!(avg.age, 400.0);
    assert_eq!(avg.age_sigma, 200.0);
    assert_eq!(avg.model_number, 40.0);
    assert_eq!(avg.model_number_sigma, 20.0);
    let few = SampleAverages::from_samples(&samples[..1], &ctrl);
    assert_eq!(few.age, 1.0e99);
    assert_eq!(few.model_number_sigma, 1.0e99);
}

/// Verifies `checking_age` runs in `extras_check_model`, never clamps sub-
/// 1-yr `remaining_years` to `1.0`, leaves `model.dt` untouched, and lets
/// `extras_finish_step` enforce `astero_max_dt_next` (`extras_support.f90:90-102,935`).
#[test]
fn checking_age_subyear_remaining_not_clamped_and_finish_caps_dt_next() {
    let ctrl = AsteroSearchControls {
        eval_chi2_at_target_age_only: true,
        age_target: 100.25,
        num_smaller_steps_before_age_target: 50,
        dt_for_smaller_steps_before_age_target: 1.0,
        ..AsteroSearchControls::default()
    };

    let mut model = zams_model();
    model.model_number = 5;
    model.star_age = 100.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_years_for_timestep = 10.0;
    }).unwrap();
    model.dt = 10.0 * SECYER;
    model.dt_next = 10.0 * SECYER;

    let root = std::env::temp_dir();
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut extras = make_extras(&ctrl, &mut hooks, &root);

    assert!(matches!(
        extras.extras_start_step(&mut model),
        ExtrasDirective::KeepGoing
    ));
    assert!(matches!(
        extras.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    ));
    assert!((model.controls.max_years_for_timestep - 0.25).abs() <= 1.0e-12);
    assert!((model.dt - 10.0 * SECYER).abs() <= 1.0);
    assert!((extras.astero_max_dt_next - 0.25 * SECYER).abs() <= 1.0);
    assert_eq!(extras.checked_model_number, Some(5));

    assert!(matches!(
        extras.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    ));
    assert!((model.dt_next - 0.25 * SECYER).abs() <= 1.0);
}

/// Verifies `checking_age` smooth step decay (`n <= j`) and `extras_after_evolve`
/// scoring when `do_check_limits` preempts `extras_check_model`
/// (`extras_support.f90:103-134,1109-1115`).
#[test]
fn checking_age_decay_and_after_evolve_when_check_model_bypassed() {
    let mut ctrl = AsteroSearchControls {
        eval_chi2_at_target_age_only: true,
        age_target: 1000.0,
        num_smaller_steps_before_age_target: 50,
        dt_for_smaller_steps_before_age_target: 2.0,
        min_age_limit: 0.0,
        lnuc_div_l_limit: 0.0,
        ..AsteroSearchControls::default()
    };
    ctrl.weights.chi2_seismo_fraction = 0.0;
    ctrl.constraint_names[0] = String::from("Teff");
    ctrl.indexed_constraints[0] = SpectroConstraint {
        include: true,
        target: 5777.0,
        sigma: 65.0,
        sigmas_coeff: 0.0,
    };

    let mut model = zams_model();
    model.model_number = 6;
    model.star_age = 900.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_years_for_timestep = 10.0;
        ctl_mut.ts_stop.reduction_factor_for_max_timestep = 0.98;
    }).unwrap();
    model.dt_next = 10.0 * SECYER;

    let root = std::env::temp_dir();
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut extras = make_extras(&ctrl, &mut hooks, &root);

    assert!(matches!(
        extras.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    ));
    assert!((model.controls.max_years_for_timestep - 9.8).abs() <= 1.0e-12);
    assert!((extras.astero_max_dt_next - 9.8 * SECYER).abs() <= 1.0);
    assert!(extras.best_sample.is_none());

    // Simulate `max_age` termination on model 7 bypassing `extras_check_model`.
    model.model_number = 7;
    model.star_age = 1000.0;
    extras
        .extras_after_evolve(&mut model)
        .expect("extras_after_evolve scores final target-age model");
    let best = extras.best_sample.as_ref().expect("best_sample saved");
    assert_eq!(best.model_number, 7);
    assert!((best.age_yr - 1000.0).abs() <= 1.0e-12);
    assert_eq!(extras.checked_model_number, Some(7));

    // Re-invoking `extras_after_evolve` on an already checked model is a no-op.
    extras
        .extras_after_evolve(&mut model)
        .expect("idempotent extras_after_evolve");
    assert_eq!(hooks.calls, 1);
}

/// Verifies `eval_constraint_values` preserves prior buffer entries only
/// when an inactive `'Rcz'` slot leaves `val` unset, while active slots
/// and unknown columns always abort (`astero_run_support.f90:165`,
/// `extras_support.f90:204-209`).
#[test]
fn eval_constraint_values_preserves_prior_only_on_unused_unset_rcz() {
    let mut ctrl = AsteroSearchControls::default();
    ctrl.constraint_names[5] = String::from("Rcz");
    let model = zams_model();
    let root = std::env::temp_dir();

    {
        let mut hooks = ScriptedHooks {
            rcz_result: Err(
                "set_constraint_value('Rcz'): no convective-zone base \
                 between 0.25 and 0.9 Rsun, so upstream leaves val unset",
            ),
            calls: 0,
        };
        let mut extras = make_extras(&ctrl, &mut hooks, &root);
        let vals = extras
            .eval_constraint_values(&model)
            .expect("inactive unset Rcz retains 0.0");
        assert!((vals[5] - 0.0).abs() <= 1.0e-15);

        extras.constraint_values[5] = 0.712;
        let vals2 = extras
            .eval_constraint_values(&model)
            .expect("inactive unset Rcz retains prior 0.712");
        assert!((vals2[5] - 0.712).abs() <= 1.0e-15);
    }

    // Making the slot read (include or limit) must reject the same unset error.
    ctrl.indexed_constraints[5].include = true;
    {
        let mut hooks = ScriptedHooks {
            rcz_result: Err("set_constraint_value('Rcz'): val left unset"),
            calls: 0,
        };
        let mut extras = make_extras(&ctrl, &mut hooks, &root);
        assert!(extras.eval_constraint_values(&model).is_err());
    }

    // Unknown column name must fail even when slot is inactive.
    ctrl.indexed_constraints[5].include = false;
    ctrl.constraint_names[5] = String::from("bogus_col");
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut extras = make_extras(&ctrl, &mut hooks, &root);
    assert!(extras.eval_constraint_values(&model).is_err());
}

#[test]
fn extras_nu_max_guard_after_get_chi2_just_call_my_extras_and_save_mode() {
    struct AfterChi2Hook {
        fail_after: bool,
        after_calls: usize,
        set_param_calls: usize,
        check_calls: usize,
        finish_calls: usize,
    }
    impl AsteroCaseHooks for AfterChi2Hook {
        fn set_param(
            &mut self,
            _bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            self.set_param_calls += 1;
            Ok(())
        }
        fn set_constraint_value(
            &mut self,
            model: &StarModel,
            _ctrl: &AsteroSearchControls,
            name: &str,
        ) -> Result<f64, StarError> {
            match name {
                "Teff" => Ok(model.teff),
                _ => Ok(0.0),
            }
        }
        fn use_other_after_get_chi2(&self) -> bool {
            true
        }
        fn other_after_get_chi2(
            &mut self,
            _model: &StarModel,
            _chi2: f64,
        ) -> Result<(), StarError> {
            self.after_calls += 1;
            if self.fail_after {
                Err(StarError::InvalidInput(String::from("abort after chi2")))
            } else {
                Ok(())
            }
        }
        fn extras_check_model(
            &mut self,
            _model: &mut StarModel,
        ) -> ExtrasDirective {
            self.check_calls += 1;
            ExtrasDirective::KeepGoing
        }
        fn extras_finish_step(
            &mut self,
            _model: &mut StarModel,
        ) -> ExtrasDirective {
            self.finish_calls += 1;
            ExtrasDirective::KeepGoing
        }
    }

    let mut model = zams_model();
    model.model_number = 5;
    model.star_age = 1.0e8;
    let root = std::env::temp_dir();

    // 1. Missing `nu_max` or `nu_max_sigma` when `chi2_seismo_nu_max_fraction > 0`.
    let mut nu_ctrl = AsteroSearchControls {
        min_age_limit: 0.0,
        lnuc_div_l_limit: 0.0,
        ..AsteroSearchControls::default()
    };
    nu_ctrl.constraint_names[0] = String::from("Teff");
    nu_ctrl.indexed_constraints[0] = SpectroConstraint {
        include: true,
        target: 5777.0,
        sigma: 65.0,
        sigmas_coeff: 0.0,
    };
    nu_ctrl.weights.chi2_seismo_nu_max_fraction = 0.5;
    nu_ctrl.nu_max = 0.0;
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut extras = make_extras(&nu_ctrl, &mut hooks, &root);
    assert!(matches!(
        extras.extras_check_model(&mut model),
        ExtrasDirective::Terminate(ref m) if m.is_empty()
    ));
    assert_eq!(
        extras.astero_termination_reason.as_deref(),
        Some("must supply nu_max")
    );
    nu_ctrl.nu_max = 2500.0;
    nu_ctrl.nu_max_sigma = 0.0;
    let mut extras_sig = make_extras(&nu_ctrl, &mut hooks, &root);
    assert!(matches!(
        extras_sig.extras_check_model(&mut model),
        ExtrasDirective::Terminate(ref m) if m.is_empty()
    ));
    assert_eq!(
        extras_sig.astero_termination_reason.as_deref(),
        Some("must supply nu_max_sigma")
    );

    // 2. `other_after_get_chi2` hook called after `get_chi2` when `chi2_seismo_fraction > 0`.
    let mut hook_ctrl = AsteroSearchControls {
        min_age_limit: 0.0,
        lnuc_div_l_limit: 0.0,
        chi2_spectroscopic_limit: 1.0e99,
        chi2_delta_nu_limit: 1.0e99,
        ..AsteroSearchControls::default()
    };
    hook_ctrl.constraint_names[0] = String::from("Teff");
    hook_ctrl.indexed_constraints[0] = nu_ctrl.indexed_constraints[0];
    hook_ctrl.weights.chi2_seismo_fraction = 0.5;
    let mut after_hook = AfterChi2Hook {
        fail_after: true,
        after_calls: 0,
        set_param_calls: 0,
        check_calls: 0,
        finish_calls: 0,
    };
    let mut after_extras = AsteroTrackExtras {
        ctrl: &hook_ctrl,
        hooks: Some(&mut after_hook),
        after_evolve_termination: None,
        params: hook_ctrl.first_params(),
        sample_number: 1,
        case_dir: &root,
        output_root: &root,
        write_profiles_enabled: false,
        best_sample: None,
        astero_termination_reason: None,
        averages: SampleAverages::NONE,
        bad_count: 0,
        astero_using_revised_max_yr_dt: false,
        astero_revised_max_yr_dt: 1.0e8,
        astero_max_dt_next: 1.0e99,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        checked_model_number: None,
        eval_error: None,
        just_call_my_extras: false,
        current_chi2: 0.0,
        current_delta_nu_model: 0.0,
        current_surf_coef1: 0.0,
        current_surf_coef2: 0.0,
        module_ratios: None,
    };
    let dir = after_extras.extras_check_model(&mut model);
    let finish_dir = after_extras.extras_finish_step(&mut model);
    assert!(matches!(dir, ExtrasDirective::Terminate(ref m) if m.is_empty()));
    assert_eq!(
        after_extras.astero_termination_reason.as_deref(),
        Some("other_after_get_chi2")
    );
    assert!(matches!(finish_dir, ExtrasDirective::KeepGoing));
    assert_eq!(after_hook.after_calls, 1);
    assert_eq!(after_hook.check_calls, 1);
    assert_eq!(after_hook.finish_calls, 1);

    // 3. `astero_just_call_my_extras_check_model` skips `set_param` and `do_astero_extras_check_model`,
    // yet still triggers `get_all_el_info` when `model_number == save_mode_model_number`.
    let j_in = std::env::temp_dir()
        .join(format!("spyres_just_call_{}.inlist", std::process::id()));
    std::fs::write(
        &j_in,
        "&star_job\n  astero_just_call_my_extras_check_model = .true.\n/\n",
    )
    .expect("write temp inlist");
    let mut bundle = InlistBundle::from_file(&j_in).expect("bundle");
    let _ = std::fs::remove_file(&j_in);
    let mut param_ctrl = AsteroSearchControls::default();
    param_ctrl.param_names[0] = String::from("initial_mass");
    crate::search::driver::apply_params_to_bundle(
        &mut bundle,
        &param_ctrl,
        &param_ctrl.first_params(),
        Some(&mut after_hook),
    )
    .expect("just_call_my_extras skips set_param");
    assert_eq!(after_hook.set_param_calls, 0);

    let mut save_ctrl = AsteroSearchControls {
        oscillation_code: String::from("adipls"),
        nl: [1, 0, 0, 0],
        save_mode_model_number: 5,
        ..AsteroSearchControls::default()
    };
    save_ctrl.freq_target[0] = vec![2500.0];
    let mut missing_case = AsteroTrackExtras {
        ctrl: &save_ctrl,
        hooks: None,
        after_evolve_termination: None,
        params: save_ctrl.first_params(),
        sample_number: 1,
        case_dir: Path::new("nonexistent_astero_mode_save_dir"),
        output_root: Path::new("nonexistent_astero_mode_save_dir"),
        write_profiles_enabled: false,
        best_sample: None,
        astero_termination_reason: None,
        averages: SampleAverages::NONE,
        bad_count: 0,
        astero_using_revised_max_yr_dt: false,
        astero_revised_max_yr_dt: 1.0e8,
        astero_max_dt_next: 1.0e99,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        checked_model_number: None,
        eval_error: None,
        just_call_my_extras: true,
        current_chi2: 0.0,
        current_delta_nu_model: 0.0,
        current_surf_coef1: 0.0,
        current_surf_coef2: 0.0,
        module_ratios: None,
    };
    let save_dir = missing_case.extras_check_model(&mut model);
    assert!(
        matches!(save_dir, ExtrasDirective::Terminate(ref m) if m.is_empty())
    );
    assert_eq!(
        missing_case.astero_termination_reason.as_deref(),
        Some("AsteroModeSaveError")
    );
}

#[test]
fn checking_age_zero_max_years_has_no_cold_or_sentinel_fallback() {
    let ctrl = AsteroSearchControls {
        eval_chi2_at_target_age_only: true,
        age_target: 1000.0,
        num_smaller_steps_before_age_target: 50,
        dt_for_smaller_steps_before_age_target: 2.0,
        max_yrs_dt_when_cold: 100.0,
        ..AsteroSearchControls::default()
    };
    let mut model = zams_model();
    model.model_number = 5;
    model.star_age = 900.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_years_for_timestep = 0.0;
    }).unwrap();
    model.dt_next = 10.0 * SECYER;

    let root = std::env::temp_dir();
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut extras = make_extras(&ctrl, &mut hooks, &root);

    extras
        .apply_checking_age_dt_limit(&mut model)
        .expect("max_years_for_timestep == 0 yields +inf n and leaves dt");
    assert_eq!(model.controls.max_years_for_timestep, 0.0);
    assert!(!extras.astero_using_revised_max_yr_dt);
    assert!(!model.aux.step_hist.astero_using_revised_max_yr_dt);
    assert_eq!(extras.astero_max_dt_next, 1.0e99);
}

#[test]
fn checking_age_unconditionally_restores_nonpositive_revised_max_yr_dt() {
    let ctrl = AsteroSearchControls {
        eval_chi2_at_target_age_only: true,
        age_target: 200.0,
        num_smaller_steps_before_age_target: 50,
        dt_for_smaller_steps_before_age_target: 2.0,
        ..AsteroSearchControls::default()
    };
    let root = std::env::temp_dir();

    // Case 1: revised `0.0` overwrites `10.0`, producing `n = +inf` so no reduction runs.
    let mut model_zero = zams_model();
    model_zero.model_number = 6;
    model_zero.star_age = 100.0;
    model_zero.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_years_for_timestep = 10.0;
    }).unwrap();
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut extras_zero = make_extras(&ctrl, &mut hooks, &root);
    extras_zero.astero_using_revised_max_yr_dt = true;
    extras_zero.astero_revised_max_yr_dt = 0.0;
    extras_zero
        .apply_checking_age_dt_limit(&mut model_zero)
        .expect("restores 0.0 unconditionally");
    assert_eq!(model_zero.controls.max_years_for_timestep, 0.0);
    assert_eq!(extras_zero.astero_revised_max_yr_dt, 0.0);

    // Case 2: negative revised `-5.0` sets `prev_max_years = -5.0` (so `min_max = -2.5`
    // does not clamp `2.0` up to `10.0 * 0.5 = 5.0`).
    let mut model_neg = zams_model();
    model_neg.model_number = 7;
    model_neg.star_age = 100.0;
    model_neg.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_years_for_timestep = 10.0;
        ctl_mut.ts_stop.reduction_factor_for_max_timestep = 0.5;
    }).unwrap();
    let mut extras_neg = make_extras(&ctrl, &mut hooks, &root);
    extras_neg.astero_using_revised_max_yr_dt = true;
    extras_neg.astero_revised_max_yr_dt = -5.0;
    extras_neg
        .apply_checking_age_dt_limit(&mut model_neg)
        .expect("restores negative revised max_yr_dt unconditionally");
    assert!((model_neg.controls.max_years_for_timestep - 2.0).abs() <= 1.0e-12);
    assert!((extras_neg.astero_revised_max_yr_dt - 2.0).abs() <= 1.0e-12);
}

#[test]
fn checking_age_sub_dt_sm_uses_i_zero_plus_one() {
    let ctrl = AsteroSearchControls {
        eval_chi2_at_target_age_only: true,
        age_target: 100.5,
        num_smaller_steps_before_age_target: 50,
        dt_for_smaller_steps_before_age_target: 1.0,
        ..AsteroSearchControls::default()
    };
    let mut model = zams_model();
    model.model_number = 8;
    model.star_age = 100.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_years_for_timestep = 0.25;
        ctl_mut.ts_stop.reduction_factor_for_max_timestep = 0.5;
    }).unwrap();

    let root = std::env::temp_dir();
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut extras = make_extras(&ctrl, &mut hooks, &root);
    extras
        .apply_checking_age_dt_limit(&mut model)
        .expect("sub-dt_sm remaining_years divides by i + 1 = 1");
    assert!((model.controls.max_years_for_timestep - 0.5).abs() <= 1.0e-12);
}

fn run_checking_age_stdout_probe(mode: &str) -> Vec<String> {
    let exe = std::env::current_exe().expect("current test executable");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "search::track_extras::tests::checking_age_stdout_probe_worker",
            "--nocapture",
        ])
        .env("SPYRES_CHECK_AGE_STDOUT_PROBE", mode)
        .output()
        .expect("spawn checking_age stdout probe");
    assert!(
        output.status.success(),
        "probe mode '{mode}' failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8(output.stdout).expect("utf-8 stdout");
    let lines: Vec<String> = stdout.lines().map(String::from).collect();
    let start = lines
        .iter()
        .position(|l| l == "SPYRES_CHECK_AGE_PROBE_BEGIN")
        .expect("probe start marker")
        + 1;
    let end = lines
        .iter()
        .position(|l| l == "SPYRES_CHECK_AGE_PROBE_END")
        .expect("probe end marker");
    lines[start..end].to_vec()
}

#[test]
fn checking_age_stdout_probe_worker() {
    let Ok(mode) = std::env::var("SPYRES_CHECK_AGE_STDOUT_PROBE") else {
        return;
    };
    let root = std::env::temp_dir();
    let mut hooks = ScriptedHooks {
        rcz_result: Ok(0.71),
        calls: 0,
    };
    let mut model = zams_model();
    println!("SPYRES_CHECK_AGE_PROBE_BEGIN");
    match mode.as_str() {
        "begin_reducing" => {
            let ctrl = AsteroSearchControls {
                eval_chi2_at_target_age_only: true,
                age_target: 200.0,
                age_sigma: 10.0,
                num_smaller_steps_before_age_target: 50,
                dt_for_smaller_steps_before_age_target: 2.0,
                ..AsteroSearchControls::default()
            };
            model.model_number = 286;
            model.star_age = 100.0;
            model.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.max_years_for_timestep = 10.0;
                ctl_mut.ts_stop.reduction_factor_for_max_timestep = 0.98;
            }).unwrap();
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            extras.apply_checking_age_dt_limit(&mut model).expect("ok");
        }
        "reducing" => {
            let ctrl = AsteroSearchControls {
                eval_chi2_at_target_age_only: true,
                age_target: 200.0,
                age_sigma: 10.0,
                num_smaller_steps_before_age_target: 50,
                dt_for_smaller_steps_before_age_target: 2.0,
                ..AsteroSearchControls::default()
            };
            model.model_number = 290;
            model.star_age = 100.0;
            model.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.max_years_for_timestep = 10.0;
                ctl_mut.ts_stop.reduction_factor_for_max_timestep = 0.98;
            }).unwrap();
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            extras.astero_using_revised_max_yr_dt = true;
            extras.astero_revised_max_yr_dt = 10.0;
            extras.apply_checking_age_dt_limit(&mut model).expect("ok");
        }
        "remaining_steps_and_years" => {
            let ctrl = AsteroSearchControls {
                eval_chi2_at_target_age_only: true,
                age_target: 200.0,
                age_sigma: 10.0,
                num_smaller_steps_before_age_target: 60,
                dt_for_smaller_steps_before_age_target: 2.0,
                ..AsteroSearchControls::default()
            };
            model.model_number = 430;
            model.star_age = 100.0;
            model.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.max_years_for_timestep = 2.0;
                ctl_mut.ts_stop.reduction_factor_for_max_timestep = 0.5;
            }).unwrap();
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            extras.astero_using_revised_max_yr_dt = true;
            extras.astero_revised_max_yr_dt = 2.0;
            extras.apply_checking_age_dt_limit(&mut model).expect("ok");
        }
        "remaining_years" => {
            let ctrl = AsteroSearchControls {
                eval_chi2_at_target_age_only: true,
                age_target: 200.0,
                age_sigma: 10.0,
                num_smaller_steps_before_age_target: 50,
                dt_for_smaller_steps_before_age_target: 2.0,
                ..AsteroSearchControls::default()
            };
            model.model_number = 12;
            model.star_age = 100.0;
            model.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.max_years_for_timestep = 5.0;
                ctl_mut.ts_stop.reduction_factor_for_max_timestep = 1.0;
            }).unwrap();
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            extras.astero_using_revised_max_yr_dt = true;
            extras.astero_revised_max_yr_dt = 5.0;
            extras.apply_checking_age_dt_limit(&mut model).expect("ok");
        }
        "remaining_le_max_years" => {
            let ctrl = AsteroSearchControls {
                eval_chi2_at_target_age_only: true,
                age_target: 100.25,
                age_sigma: 0.5,
                num_smaller_steps_before_age_target: 50,
                dt_for_smaller_steps_before_age_target: 1.0,
                ..AsteroSearchControls::default()
            };
            model.model_number = 5;
            model.star_age = 100.0;
            model.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.max_years_for_timestep = 10.0;
            }).unwrap();
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            extras.apply_checking_age_dt_limit(&mut model).expect("ok");
        }
        "bad_age_controls" => {
            let ctrl = AsteroSearchControls {
                eval_chi2_at_target_age_only: true,
                num_smaller_steps_before_age_target: 0,
                dt_for_smaller_steps_before_age_target: 0.0,
                ..AsteroSearchControls::default()
            };
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            let err = extras
                .apply_checking_age_dt_limit(&mut model)
                .expect_err("must reject nonpositive age controls");
            assert!(
                matches!(err, ExtrasDirective::Terminate(ref m) if m.is_empty())
            );
            assert_eq!(
                extras.astero_termination_reason.as_deref(),
                Some("AsteroAgeControlsError")
            );
        }
        "bad_max_years" => {
            let ctrl = AsteroSearchControls {
                include_age_in_chi2_spectro: true,
                age_target: 200.0,
                age_sigma: 10.0,
                num_smaller_steps_before_age_target: 50,
                dt_for_smaller_steps_before_age_target: 2.0,
                ..AsteroSearchControls::default()
            };
            model.model_number = 7;
            model.star_age = 200.0;
            model.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.max_years_for_timestep = 5.0;
            }).unwrap();
            let mut extras = make_extras(&ctrl, &mut hooks, &root);
            let err = extras
                .apply_checking_age_dt_limit(&mut model)
                .expect_err("must reject bad max_years_for_timestep");
            assert!(
                matches!(err, ExtrasDirective::Terminate(ref m) if m.is_empty())
            );
            assert_eq!(
                extras.astero_termination_reason.as_deref(),
                Some("AsteroBadMaxYearsTimestep")
            );
        }
        other => panic!("unexpected probe mode '{other}'"),
    }
    println!("SPYRES_CHECK_AGE_PROBE_END");
}

#[test]
fn checking_age_stdout_matches_mesa_formats() {
    assert_eq!(
        run_checking_age_stdout_probe("begin_reducing"),
        vec![
            "       (age_target - star_age)/age_sigma   286       10.0000000000",
            "        begin reducing max timestep prior to age target         286    1.0000000000000000D+02",
        ],
    );
    assert_eq!(
        run_checking_age_stdout_probe("reducing"),
        vec![
            "       (age_target - star_age)/age_sigma   290       10.0000000000",
            "              reducing max timestep prior to age target         290    1.0000000000000000D+02",
        ],
    );
    assert_eq!(
        run_checking_age_stdout_probe("remaining_steps_and_years"),
        vec![
            "       (age_target - star_age)/age_sigma   430       10.0000000000",
            "             remaining steps and years until age target         430          50    1.0000000000000000D+02",
        ],
    );
    assert_eq!(
        run_checking_age_stdout_probe("remaining_years"),
        vec![
            "       (age_target - star_age)/age_sigma    12       10.0000000000",
            "                       remaining_years until age target          12    1.0000000000000000D+02",
        ],
    );
    assert_eq!(
        run_checking_age_stdout_probe("remaining_le_max_years"),
        vec![
            "       (age_target - star_age)/age_sigma     5        0.5000000000",
        ],
    );
    assert_eq!(
        run_checking_age_stdout_probe("bad_age_controls"),
        vec![
            " ERROR: must set num_smaller_steps_before_age_target",
            " and dt_for_smaller_steps_before_age_target",
        ],
    );
    assert_eq!(
        run_checking_age_stdout_probe("bad_max_years"),
        vec![
            "       (age_target - star_age)/age_sigma     7        0.0000000000",
            "                 dt_for_smaller_steps_before_age_target    2.0000000000000000D+00",
            "                                 max_years_for_timestep    5.0000000000000000D+00",
        ],
    );
}
