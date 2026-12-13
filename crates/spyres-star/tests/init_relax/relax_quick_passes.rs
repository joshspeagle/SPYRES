// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone unit and integration tests for Train-8 Lane B fixes:
//! 1. `&star_job` cumulative energy error controls (`set_cumulative_energy_error`,
//!    `set_cumulative_energy_error_at_step`, and
//!    `set_cumulative_energy_error_each_step_if_age_less_than`, matching
//!    `star/defaults/star_job.defaults:2370-2375` and
//!    `star/job/run_star_support.f90:636-640, 689-692, 2762-2767`).
//! 2. Clean `ExtrasDirective::Terminate("")` (`s% termination_code == 0`)
//!    handling in `inlist_runner` (`star/job/run_star_support.f90:789-792, 828-843`).
//! 3. `AtmTTauOpacity::Varying` surface BC `log10(pgas) * LN10` EOS callback
//!    (`star/private/atm_support.f90:1221-1225`).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::too_many_lines)]

use std::fs;
use std::path::PathBuf;

use spyres_star::controls::{AtmOption, AtmTTauOpacity};
use spyres_star::inlist::inventory::STAR_JOB_SUPPORTED;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{
    run_inlist_stage, run_inlist_stage_with_logs,
    run_test_suite_case_with_extras, DefaultStarExtras, ExtrasDirective,
    StarExtras, StarLogsOptions,
};
use spyres_star::io::log_reader::read_mesa_log_file;
use spyres_star::io::model_io::write_mod_string;
use spyres_star::{
    eval_surf_bc, init_or_update_model_from_bundle, load_zams_model,
    set_hydro_vars, InlistLoadOptions, StarControls, StarError,
    StarJobControls, StarModel,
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
            "spyres_star_t8_quick_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp case dir");
        Self { root }
    }
}

impl Drop for TempCaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Verifies upstream MESA `26.4.1` defaults, inventory membership, strict
/// parsing, and loud type errors for the cumulative energy error controls
/// (`star/defaults/star_job.defaults:2370-2375`).
#[test]
fn test_cumulative_energy_error_controls_defaults_inventory_and_validation() {
    let def = StarJobControls::default();
    assert!(!def.set_cumulative_energy_error);
    assert_eq!(def.set_cumulative_energy_error_at_step, -1);
    assert_eq!(
        def.set_cumulative_energy_error_each_step_if_age_less_than,
        -1.0e99
    );
    assert!(!def.set_initial_cumulative_energy_error);
    assert_eq!(def.new_cumulative_energy_error, 0.0);
    assert!(def.set_cumulative_energy_error_each_relax);

    for key in [
        "set_cumulative_energy_error",
        "set_cumulative_energy_error_at_step",
        "set_cumulative_energy_error_each_relax",
        "set_cumulative_energy_error_each_step_if_age_less_than",
        "set_initial_cumulative_energy_error",
        "new_cumulative_energy_error",
    ] {
        assert!(
            STAR_JOB_SUPPORTED.contains(&key),
            "missing '{key}' from STAR_JOB_SUPPORTED"
        );
    }

    let tmp = TempCaseGuard::new("cum_err_parse");
    let valid = tmp.root.join("inlist_valid");
    fs::write(
        &valid,
        "&star_job\n\
           set_cumulative_energy_error = .true.\n\
           set_cumulative_energy_error_at_step = 1\n\
           set_cumulative_energy_error_each_step_if_age_less_than = 4d7\n\
           new_cumulative_energy_error = -3.25d36\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
         /\n",
    )
    .expect("write valid inlist");
    let bundle = InlistBundle::from_file(&valid)
        .expect("cumulative energy error controls must pass strict validation");
    assert_eq!(bundle.validation_report.unsupported_controls, Vec::new());
    assert!(bundle.job.set_cumulative_energy_error);
    assert_eq!(bundle.job.set_cumulative_energy_error_at_step, 1);
    assert_eq!(
        bundle
            .job
            .set_cumulative_energy_error_each_step_if_age_less_than,
        4.0e7
    );
    assert_eq!(bundle.job.new_cumulative_energy_error, -3.25e36);

    for (tag, body) in [
        (
            "set_bool_as_int",
            "&star_job\n  set_cumulative_energy_error = 1\n/\n",
        ),
        (
            "at_step_as_str",
            "&star_job\n  set_cumulative_energy_error_at_step = 'one'\n/\n",
        ),
        (
            "age_lt_as_bool",
            "&star_job\n  set_cumulative_energy_error_each_step_if_age_less_than = .true.\n/\n",
        ),
    ] {
        let bad = tmp.root.join(format!("inlist_bad_{tag}"));
        fs::write(&bad, body).expect("write malformed inlist");
        let err = InlistBundle::from_file(&bad)
            .expect_err("malformed cumulative energy error control must fail");
        assert!(
            matches!(err, StarError::InvalidInput(_)),
            "expected InvalidInput for {tag}, got {err:?}"
        );
    }
}

/// Verifies `set_cumulative_energy_error` and startup
/// `set_cumulative_energy_error_at_step == model_number` reset
/// `cumulative_energy_error` during initialization (`run_star_support.f90:2762-2767`).
#[test]
fn test_set_cumulative_energy_error_and_at_step_zero_on_startup() {
    let tmp = TempCaseGuard::new("cum_err_init");
    let mut seed =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("zams seed");
    seed.model_number = 0;
    seed.aux.cumulative_energy_error = 8.5e41;
    let mod_path = tmp.root.join("seed.mod");
    fs::write(&mod_path, write_mod_string(&seed).expect("write seed.mod"))
        .expect("save seed.mod");

    let inlist_flag = tmp.root.join("inlist_set_flag");
    fs::write(
        &inlist_flag,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'seed.mod'\n\
           set_cumulative_energy_error = .true.\n\
           new_cumulative_energy_error = -1.5d38\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist_set_flag");
    let b_flag = InlistBundle::from_file(&inlist_flag).expect("parse flag");
    let mut extras = DefaultStarExtras;
    let m_flag = init_or_update_model_from_bundle(&b_flag, None, &mut extras)
        .expect("init with set_cumulative_energy_error");
    assert_eq!(m_flag.aux.cumulative_energy_error, -1.5e38);
    assert_eq!(m_flag.aux.step_hist.cumulative_energy_error_old, -1.5e38);

    let inlist_step0 = tmp.root.join("inlist_step0");
    fs::write(
        &inlist_step0,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'seed.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_cumulative_energy_error_at_step = 0\n\
           new_cumulative_energy_error = 4.25d36\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist_step0");
    let b_step0 = InlistBundle::from_file(&inlist_step0).expect("parse step0");
    let m_step0 = init_or_update_model_from_bundle(&b_step0, None, &mut extras)
        .expect("init with set_cumulative_energy_error_at_step=0");
    assert_eq!(m_step0.aux.cumulative_energy_error, 4.25e36);
    assert_eq!(m_step0.aux.step_hist.cumulative_energy_error_old, 4.25e36);
}

#[derive(Default)]
struct EnergyObserverExtras {
    start_step_errors: Vec<(usize, f64, f64)>,
    finish_step_errors: Vec<(usize, f64)>,
}

impl StarExtras for EnergyObserverExtras {
    fn extras_start_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.start_step_errors.push((
            m.model_number,
            m.star_age,
            m.aux.cumulative_energy_error,
        ));
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.finish_step_errors
            .push((m.model_number, m.aux.cumulative_energy_error));
        ExtrasDirective::KeepGoing
    }
}

/// Verifies `set_cumulative_energy_error_at_step` resets
/// `cumulative_energy_error` in `after_step_loop` before `extras_finish_step`
/// and `history.data` output, then carries forward on subsequent steps
/// (`star/job/run_star_support.f90:689-692`).
#[test]
fn test_set_cumulative_energy_error_at_step_resets_after_target_step() {
    let tmp = TempCaseGuard::new("at_step_evolve");
    let mut seed =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("zams seed");
    seed.model_number = 0;
    seed.star_age = 0.0;
    let mod_path = tmp.root.join("seed.mod");
    fs::write(&mod_path, write_mod_string(&seed).expect("write seed.mod"))
        .expect("save seed.mod");

    fs::write(
        tmp.root.join("history_columns.list"),
        "model_number\nstar_age\ncumulative_energy_error\n",
    )
    .expect("write history_columns.list");

    let inlist = tmp.root.join("inlist_at_step");
    fs::write(
        &inlist,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'seed.mod'\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_initial_cumulative_energy_error = .true.\n\
           set_cumulative_energy_error_at_step = 2\n\
           new_cumulative_energy_error = -2.5d38\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 1.0d4\n\
           history_columns_file = 'history_columns.list'\n\
           save_photo_when_terminate = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 3\n\
           photo_interval = -1\n\
           history_interval = 1\n\
         /\n",
    )
    .expect("write inlist");

    let bundle = InlistBundle::from_file(&inlist).expect("parse inlist");
    let mut extras = EnergyObserverExtras::default();
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init model");
    let hist_out = tmp.root.join("history.data");
    let log_opts = StarLogsOptions::from_target(&hist_out, false, false, false);
    let mut writer = log_opts
        .build_writer_with_extras(&mut model, &tmp.root, None, &extras)
        .expect("build writer")
        .expect("writer present");

    let rep = run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        None,
        Some(&mut writer),
    )
    .expect("run 3-step stage");
    assert_eq!(rep.steps_taken, 3);
    assert_eq!(rep.termination_code, "max_model_number");
    assert_eq!(extras.finish_step_errors.len(), 3);
    // Step 1: reset at step 2 has not fired yet, while startup reset set it to
    // -2.5e38 plus step 1 energy error.
    assert_eq!(extras.finish_step_errors[0].0, 1);
    assert_ne!(extras.finish_step_errors[0].1, -2.5e38);
    // Step 2: `after_step_loop` resets cumulative_energy_error before
    // `extras_finish_step` and before `history.data` emission.
    assert_eq!(extras.finish_step_errors[1], (2, -2.5e38));
    // Step 3: accumulates from `-2.5e38`, not reset again.
    assert_eq!(extras.finish_step_errors[2].0, 3);
    assert_ne!(extras.finish_step_errors[2].1, -2.5e38);
    assert!(
        (extras.finish_step_errors[2].1 - (-2.5e38)).abs() < 1.0e45,
        "step 3 should accumulate near -2.5e38, got {}",
        extras.finish_step_errors[2].1
    );

    let tbl = read_mesa_log_file(&hist_out).expect("read history.data");
    let cum = tbl
        .column("cumulative_energy_error")
        .expect("cumulative_energy_error column");
    assert_eq!(cum.len(), 3);
    assert_ne!(cum[0], -2.5e38);
    assert_eq!(cum[1], -2.5e38);
    assert_ne!(cum[2], -2.5e38);
}

/// Verifies `set_cumulative_energy_error_each_step_if_age_less_than` resets
/// `cumulative_energy_error` in `before_step_loop` before `extras_start_step`
/// only while `star_age` is strictly below the threshold
/// (`star/job/run_star_support.f90:636-640`).
#[test]
fn test_set_cumulative_energy_error_each_step_if_age_less_than() {
    let tmp = TempCaseGuard::new("age_lt_evolve");
    let mut seed =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("zams seed");
    seed.model_number = 0;
    seed.star_age = 0.0;
    seed.aux.cumulative_energy_error = 9.0e40;
    let mod_path = tmp.root.join("seed.mod");
    fs::write(&mod_path, write_mod_string(&seed).expect("write seed.mod"))
        .expect("save seed.mod");

    let inlist = tmp.root.join("inlist_age_lt");
    fs::write(
        &inlist,
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'seed.mod'\n\
           set_initial_age = .true.\n\
           initial_age = 0.0d0\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
           set_cumulative_energy_error_each_step_if_age_less_than = 50.0d0\n\
           new_cumulative_energy_error = 1.25d37\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 100.0d0\n\
           save_photo_when_terminate = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 2\n\
           photo_interval = -1\n\
         /\n",
    )
    .expect("write inlist");

    let bundle = InlistBundle::from_file(&inlist).expect("parse inlist");
    let mut extras = EnergyObserverExtras::default();
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init model");
    // Startup leaves seed's 9.0e40 intact (neither set_initial nor set_cum is true).
    assert_eq!(model.aux.cumulative_energy_error, 9.0e40);

    let rep = run_inlist_stage(&mut model, &bundle, &mut extras, None)
        .expect("run 2-step stage");
    assert_eq!(rep.steps_taken, 2);
    assert_eq!(extras.start_step_errors.len(), 2);
    // Step 1: star_age = 0.0 < 50.0 -> reset to 1.25e37 before extras_start_step.
    assert_eq!(extras.start_step_errors[0].1, 0.0);
    assert_eq!(extras.start_step_errors[0].2, 1.25e37);
    // Step 2: star_age = 100.0 >= 50.0 -> NOT reset before extras_start_step.
    assert_eq!(extras.start_step_errors[1].1, 100.0);
    assert_eq!(
        extras.start_step_errors[1].2,
        extras.finish_step_errors[0].1
    );
}

struct ConfigurableTerminateExtras {
    hook: HookKind,
    reason: String,
}

#[derive(Clone, Copy)]
enum HookKind {
    StartStep,
    CheckModel,
    FinishStep,
}

impl StarExtras for ConfigurableTerminateExtras {
    fn extras_start_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        match self.hook {
            HookKind::StartStep => {
                ExtrasDirective::Terminate(self.reason.clone())
            }
            HookKind::CheckModel | HookKind::FinishStep => {
                ExtrasDirective::KeepGoing
            }
        }
    }

    fn extras_check_model(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        match self.hook {
            HookKind::CheckModel => {
                ExtrasDirective::Terminate(self.reason.clone())
            }
            HookKind::StartStep | HookKind::FinishStep => {
                ExtrasDirective::KeepGoing
            }
        }
    }

    fn extras_finish_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        match self.hook {
            HookKind::FinishStep => {
                ExtrasDirective::Terminate(self.reason.clone())
            }
            HookKind::StartStep | HookKind::CheckModel => {
                ExtrasDirective::KeepGoing
            }
        }
    }
}

/// Verifies clean `ExtrasDirective::Terminate("")` (`s% termination_code == 0`
/// in MESA, as in `star/test_suite/5M_cepheid_blue_loop/src/run_star_extras.f90:127`) passes
/// `required_termination_code_string`, writes termination `.mod`/`.photo`
/// saves, and marks `CaseRunReport::passed == true`, while explicit
/// `"extras_check_model"` continues enforcing `required_termination_code_string`.
#[test]
fn test_extras_empty_termination_code_passes_and_saves_models() {
    for (tag, hook, hook_name, expected_steps) in [
        ("start", HookKind::StartStep, "extras_start_step", 0),
        ("check", HookKind::CheckModel, "extras_check_model", 1),
        ("finish", HookKind::FinishStep, "extras_finish_step", 1),
    ] {
        let tmp = TempCaseGuard::new(&format!("empty_term_{tag}"));
        fs::write(
            tmp.root.join("rn"),
            "#!/usr/bin/env bash\ndo_one inlist final.mod\n",
        )
        .expect("write rn");
        let inlist_path = tmp.root.join("inlist");
        fs::write(
            &inlist_path,
            "&star_job\n\
               save_model_when_terminate = .true.\n\
               save_model_filename = 'final.mod'\n\
               save_photo_when_terminate = .true.\n\
               save_photo_filename = 'final.photo'\n\
               required_termination_code_string(1) = 'star_species_mass_min_limit'\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               max_model_number = 5\n\
               photo_interval = -1\n\
             /\n",
        )
        .expect("write inlist");

        let mut extras = ConfigurableTerminateExtras {
            hook,
            reason: String::new(),
        };
        let cache_dir = tmp.root.join("rates_cache");
        let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
            &cache_dir,
            || {
                run_test_suite_case_with_extras(
                    &tmp.root,
                    true,
                    None,
                    false,
                    StarLogsOptions::default(),
                    InlistLoadOptions::default(),
                    &mut extras,
                )
            },
        )
        .expect("empty extras terminate must run cleanly");
        assert!(
            rep.passed,
            "empty extras termination (s% termination_code == 0) must pass for {tag}: {rep:?}"
        );
        assert_eq!(rep.total_steps, expected_steps);
        // The code stays unset (`s% termination_code == 0`); the report
        // names the hook that terminated (`stage_stepper.rs`
        // `set_extras_termination`).
        assert_eq!(rep.termination_code, hook_name);
        assert!(rep.stages.iter().all(|st| !st.has_termination_code));

        // Also check direct stage writes termination outputs rather than withholding.
        let bundle = InlistBundle::from_file(&inlist_path).expect("parse");
        let mut stage_extras = ConfigurableTerminateExtras {
            hook,
            reason: String::new(),
        };
        let mut model =
            init_or_update_model_from_bundle(&bundle, None, &mut stage_extras)
                .expect("init");
        let srep =
            run_inlist_stage(&mut model, &bundle, &mut stage_extras, None)
                .expect("stage run");
        assert_eq!(srep.termination_code, hook_name);
        assert!(!srep.has_termination_code);
        assert!(tmp.root.join("final.mod").is_file());
        assert!(tmp.root.join("final.photo").is_file());
    }

    // Explicit `t_extras_check_model` still checks `required_termination_code_string`.
    let tmp_named = TempCaseGuard::new("named_extras_term");
    fs::write(
        tmp_named.root.join("rn"),
        "#!/usr/bin/env bash\ndo_one inlist\n",
    )
    .expect("write rn");
    fs::write(
        tmp_named.root.join("inlist"),
        "&star_job\n\
           required_termination_code_string(1) = 'extras_check_model'\n\
           save_photo_when_terminate = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 5\n\
           photo_interval = -1\n\
         /\n",
    )
    .expect("write matching inlist");
    let cache_dir = tmp_named.root.join("rates_cache");
    let mut match_extras = ConfigurableTerminateExtras {
        hook: HookKind::CheckModel,
        reason: String::from("extras_check_model"),
    };
    let match_rep =
        spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
            &cache_dir,
            || {
                run_test_suite_case_with_extras(
                    &tmp_named.root,
                    true,
                    None,
                    false,
                    StarLogsOptions::default(),
                    InlistLoadOptions::default(),
                    &mut match_extras,
                )
            },
        )
        .expect("matching extras_check_model run");
    assert!(match_rep.passed);
    assert_eq!(match_rep.termination_code, "extras_check_model");

    fs::write(
        tmp_named.root.join("inlist"),
        "&star_job\n\
           required_termination_code_string(1) = 'max_age'\n\
           save_photo_when_terminate = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 5\n\
           photo_interval = -1\n\
         /\n",
    )
    .expect("write mismatching inlist");
    let mut mis_extras = ConfigurableTerminateExtras {
        hook: HookKind::CheckModel,
        reason: String::from("extras_check_model"),
    };
    let mis_rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        &cache_dir,
        || {
            run_test_suite_case_with_extras(
                &tmp_named.root,
                true,
                None,
                false,
                StarLogsOptions::default(),
                InlistLoadOptions::default(),
                &mut mis_extras,
            )
        },
    )
    .expect("mismatching extras_check_model run");
    assert!(!mis_rep.passed);
    assert_eq!(mis_rep.termination_code, "extras_check_model");
}

#[test]
fn test_extras_blank_runtime_termination_code_is_distinct_from_unset() {
    struct BlankCodeExtras;
    impl StarExtras for BlankCodeExtras {
        fn extras_finish_step(
            &mut self,
            _m: &mut StarModel,
        ) -> ExtrasDirective {
            ExtrasDirective::TerminateBlank
        }
    }

    // With only slot 1 set, slots 2..=9 remain blank so Fortran `==` matches
    // blank `termination_code_str` (`star/job/run_star_support.f90:836-840`).
    let dir_partial = std::env::temp_dir().join(format!(
        "spyres_blank_term_code_partial_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir_partial);
    fs::create_dir_all(&dir_partial).expect("create temp dir");
    fs::write(
        dir_partial.join("inlist"),
        "&star_job\n\
           required_termination_code_string(1) = 'max_age'\n\
         /\n\
         &kap\n\
           zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 5\n\
         /\n",
    )
    .expect("write inlist");
    let mut extras_partial = BlankCodeExtras;
    let rep_partial =
        spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
            dir_partial.join(".test_rates_cache"),
            || {
                spyres_star::inlist::runner::run_test_suite_case_with_extras(
                    &dir_partial,
                    false,
                    None,
                    false,
                    spyres_star::inlist::runner::StarLogsOptions::default(),
                    spyres_star::InlistLoadOptions::default(),
                    &mut extras_partial,
                )
            },
        )
        .expect("blank runtime termination code runs stage");
    assert!(
        rep_partial.passed,
        "blank t_xtra code matches blank slots 2..=9: {rep_partial:?}"
    );
    assert_eq!(rep_partial.termination_code, "");
    assert!(rep_partial.stages[0].has_termination_code);
    let _ = fs::remove_dir_all(&dir_partial);

    // When all 9 slots are non-blank, blank `termination_code_str` (unlike
    // unset `s% termination_code == 0`) fails and withholds `save_model_when_terminate`.
    let dir = std::env::temp_dir()
        .join(format!("spyres_blank_term_code_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let mut all9 = String::new();
    for i in 1..=9 {
        use std::fmt::Write as _;
        let _ = writeln!(
            all9,
            "  required_termination_code_string({i}) = 'max_age'"
        );
    }
    fs::write(
        dir.join("inlist"),
        format!(
            "&star_job\n\
             {all9}\
               save_model_when_terminate = .true.\n\
               save_model_filename = 'blank_end.mod'\n\
             /\n\
             &kap\n\
               zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               max_model_number = 5\n\
             /\n"
        ),
    )
    .expect("write inlist");
    let mut extras = BlankCodeExtras;
    let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        dir.join(".test_rates_cache"),
        || {
            spyres_star::inlist::runner::run_test_suite_case_with_extras(
                &dir,
                false,
                None,
                false,
                spyres_star::inlist::runner::StarLogsOptions::default(),
                spyres_star::InlistLoadOptions::default(),
                &mut extras,
            )
        },
    )
    .expect("blank runtime termination code runs stage");
    assert!(
        !rep.passed,
        "blank t_xtra code must not pass when all 9 slots are non-blank: {rep:?}"
    );
    assert_eq!(rep.termination_code, "");
    assert!(rep.stages[0].has_termination_code);
    assert!(
        !dir.join("blank_end.mod").exists(),
        "save_model_when_terminate must be withheld on blank t_xtra mismatch"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Regression check confirming `AtmTTauOpacity::Varying` surface BC
/// (`hydro_brunt_surf.rs:557` `log10(pgas) * LN10`) evaluates cleanly.
#[test]
fn test_varying_t_tau_surface_bc_evaluates_with_log10_pgas_eos_proc() {
    let mut ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        atm_option: AtmOption::TTau,
        atm_t_tau_opacity: AtmTTauOpacity::Varying,
        ..StarControls::default()
    };
    ctrl.atm_t_tau_max_steps = 200;
    let mut model = load_zams_model(ctrl, StarJobControls::default())
        .expect("load 1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    eval_surf_bc(&mut model).expect("varying T-tau surface BC");
    assert!(model.surf_pt.ln_p.is_finite());
    assert!(model.surf_pt.ln_t.is_finite());
    assert!(model.teff.is_finite() && model.teff > 0.0);
}

#[derive(Default)]
struct FirstModelFlagRecorder {
    events: Vec<(String, usize, bool)>,
}

impl StarExtras for FirstModelFlagRecorder {
    fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.events.push((
            String::from("check"),
            m.model_number,
            m.doing_first_model_of_run,
        ));
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.events.push((
            String::from("finish"),
            m.model_number,
            m.doing_first_model_of_run,
        ));
        ExtrasDirective::KeepGoing
    }
}

/// Verifies `inlist_runner` keeps `model.doing_first_model_of_run` matching
/// `star/job/run_star_support.f90:733-744` -> `star/private/evolve.f90:2366`:
/// still `was_first_model` inside `extras_check_model` and `extras_finish_step`,
/// cleared to `false` once `after_step_loop` completes, and `false` throughout
/// step 1 when a post-init relax cleared it beforehand (`#1013`).
#[test]
fn test_inlist_runner_preserves_doing_first_model_until_after_extras_finish_step(
) {
    let tmp = TempCaseGuard::new("first_model_lifecycle");
    let inlist_path = tmp.root.join("inlist");
    fs::write(
        &inlist_path,
        "&star_job\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 1.0d4\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 5\n\
           write_profiles_flag = .false.\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");

    let mut fresh =
        load_zams_model(bundle.controls.clone(), StarJobControls::default())
            .expect("1 Msun ZAMS");
    assert!(fresh.doing_first_model_of_run);
    let mut hook_fresh = FirstModelFlagRecorder::default();
    let rep_fresh =
        run_inlist_stage(&mut fresh, &bundle, &mut hook_fresh, Some(2))
            .expect("fresh stage");
    assert_eq!(rep_fresh.steps_taken, 2);
    assert!(!fresh.doing_first_model_of_run);
    assert_eq!(
        hook_fresh.events,
        vec![
            (String::from("check"), 1, true),
            (String::from("finish"), 1, true),
            (String::from("check"), 2, false),
            (String::from("finish"), 2, false),
        ]
    );

    let mut post_relax =
        load_zams_model(bundle.controls.clone(), StarJobControls::default())
            .expect("1 Msun ZAMS");
    post_relax.doing_first_model_of_run = false;
    let mut hook_relax = FirstModelFlagRecorder::default();
    let rep_relax =
        run_inlist_stage(&mut post_relax, &bundle, &mut hook_relax, Some(1))
            .expect("post-relax stage");
    assert_eq!(rep_relax.steps_taken, 1);
    assert!(!post_relax.doing_first_model_of_run);
    assert_eq!(
        hook_relax.events,
        vec![
            (String::from("check"), 1, false),
            (String::from("finish"), 1, false),
        ]
    );
}

/// `extras_start_step` returning `retry` or `redo`.
struct StartStepDirectiveExtras(ExtrasDirective);

impl StarExtras for StartStepDirectiveExtras {
    fn extras_start_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        self.0.clone()
    }
}

/// A `retry` or `redo` from `extras_start_step` ends the evolve loop before
/// the step loop, as `terminate` does, without a step and without setting a
/// termination code (`star/job/run_star_support.f90:194-198`).
#[test]
fn test_extras_start_step_retry_or_redo_ends_the_stage_without_a_step() {
    for (tag, directive) in [
        ("retry", ExtrasDirective::Retry),
        ("redo", ExtrasDirective::Redo),
    ] {
        let tmp = TempCaseGuard::new(&format!("start_step_{tag}"));
        let inlist_path = tmp.root.join("inlist");
        fs::write(
            &inlist_path,
            "&star_job\n\
               save_photo_when_terminate = .false.\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               max_model_number = 5\n\
               photo_interval = -1\n\
             /\n",
        )
        .expect("write inlist");
        let bundle = InlistBundle::from_file(&inlist_path).expect("parse");
        let mut extras = StartStepDirectiveExtras(directive);
        let mut model =
            init_or_update_model_from_bundle(&bundle, None, &mut extras)
                .expect("init");
        let model_number = model.model_number;
        let srep = run_inlist_stage(&mut model, &bundle, &mut extras, None)
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(srep.steps_taken, 0, "{tag}");
        assert_eq!(srep.termination_code, "", "{tag}");
        assert!(!srep.has_termination_code, "{tag}");
        assert_eq!(model.model_number, model_number, "{tag}");
    }
}
