// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `search/track_extras.rs` (part 2: after_evolve & check_model lifecycle).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_star::controls::{StarControls, StarError, StarJobControls};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::state::model::StarModel;
use spyres_star::{load_zams_model, set_hydro_vars};

use super::super::{
    eval_astero_report_scalars, AsteroTrackExtras, SampleAverages,
};
use super::{sample, zams_model};
use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{AsteroSearchControls, MAX_CONSTRAINTS};
use crate::search::driver::AsteroCaseHooks;

struct AfterEvolveCaptureHooks {
    seen_best_chi2: Vec<f64>,
    response: Result<Option<String>, StarError>,
}

impl AsteroCaseHooks for AfterEvolveCaptureHooks {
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
        _model: &StarModel,
        _ctrl: &AsteroSearchControls,
        _name: &str,
    ) -> Result<f64, StarError> {
        Ok(0.0)
    }

    fn extras_after_evolve(
        &mut self,
        _model: &StarModel,
        best_chi2: f64,
    ) -> Result<Option<String>, StarError> {
        self.seen_best_chi2.push(best_chi2);
        self.response.clone()
    }
}

fn make_after_evolve_test_extras<'a, 'h>(
    ctrl: &'a AsteroSearchControls,
    hooks: &'h mut AfterEvolveCaptureHooks,
    root: &'a Path,
    best_sample: Option<AsteroSampleResult>,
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
        best_sample,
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

#[test]
fn test_extras_after_evolve_receives_best_chi2_and_sets_termination() {
    let ctrl = AsteroSearchControls::default();
    let root = Path::new(".");
    let mut model = StarModel::new(
        4,
        vec![1],
        spyres_star::controls::StarJobControls::default(),
        spyres_star::controls::StarControls::default(),
    );

    let mut no_sample_hooks = AfterEvolveCaptureHooks {
        seen_best_chi2: Vec::new(),
        response: Ok(None),
    };
    {
        let mut extras = make_after_evolve_test_extras(
            &ctrl,
            &mut no_sample_hooks,
            root,
            None,
        );
        StarExtras::extras_after_evolve(&mut extras, &mut model)
            .expect("Ok(None) must succeed");
        assert_eq!(extras.after_evolve_termination, None);
    }
    assert_eq!(no_sample_hooks.seen_best_chi2, vec![-1.0]);

    let mut xtra1_hooks = AfterEvolveCaptureHooks {
        seen_best_chi2: Vec::new(),
        response: Ok(Some(String::from("  xtra1  "))),
    };
    {
        let mut extras = make_after_evolve_test_extras(
            &ctrl,
            &mut xtra1_hooks,
            root,
            Some(sample(2.800_488, 4.57e9, 734)),
        );
        StarExtras::extras_after_evolve(&mut extras, &mut model)
            .expect("xtra1 must succeed");
        // Fortran `trim('  xtra1  ')` strips trailing spaces only (#1205).
        assert_eq!(extras.after_evolve_termination.as_deref(), Some("  xtra1"));
    }
    assert_eq!(xtra1_hooks.seen_best_chi2, vec![2.800_488]);

    let mut empty_hooks = AfterEvolveCaptureHooks {
        seen_best_chi2: Vec::new(),
        response: Ok(Some(String::from("   "))),
    };
    let mut extras = make_after_evolve_test_extras(
        &ctrl,
        &mut empty_hooks,
        root,
        Some(sample(2.8, 4.57e9, 734)),
    );
    StarExtras::extras_after_evolve(&mut extras, &mut model)
        .expect("blank runtime termination_code_str must succeed (#1205)");
    assert_eq!(extras.after_evolve_termination.as_deref(), Some(""));
}

/// Hook that records the search state `extras_after_evolve_for_sample`
/// receives and moves `best_model_save_model_filename` to
/// `sample_<NNNN>.mod` like `fast_scan_grid`'s `extras_after_evolve`
/// (`astero/test_suite/fast_scan_grid/src/run_star_extras.f90:205-244`).
struct MoveBestModelHooks {
    calls: Vec<(PathBuf, usize, bool)>,
}

impl AsteroCaseHooks for MoveBestModelHooks {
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
        _model: &StarModel,
        _ctrl: &AsteroSearchControls,
        _name: &str,
    ) -> Result<f64, StarError> {
        Ok(0.0)
    }

    fn extras_after_evolve_for_sample(
        &mut self,
        _model: &StarModel,
        _best_chi2: f64,
        ctrl: &AsteroSearchControls,
        results_dir: &Path,
        next_sample_number: usize,
    ) -> Result<Option<String>, StarError> {
        let src = results_dir.join(ctrl.best_model_save_model_filename.trim());
        let existed = src.is_file();
        self.calls.push((
            results_dir.to_path_buf(),
            next_sample_number,
            existed,
        ));
        if existed {
            let tgt = results_dir.join(format!(
                "{}{:0width$}.mod",
                ctrl.sample_results_prefix.trim(),
                next_sample_number,
                width = ctrl.num_digits
            ));
            fs::rename(&src, &tgt).map_err(|e| {
                StarError::IoError(format!("test mv failed: {e}"))
            })?;
        }
        Ok(None)
    }
}

/// `save_best_info` writes the `best_model_*` files during the track, so
/// they must be on disk, in `astero_results_directory` under the output
/// root, when `extras_after_evolve` runs; a track without an accepted
/// model writes none (`extras_support.f90:780-858,1116`).
#[test]
fn best_model_files_exist_when_case_extras_after_evolve_runs() {
    let root = std::env::temp_dir()
        .join(format!("spyres_162_after_evolve_{}", std::process::id()));
    fs::create_dir_all(&root).expect("create scratch root");
    let ctrl = AsteroSearchControls {
        save_model_for_best_model: true,
        best_model_save_model_filename: String::from("best.mod"),
        astero_results_directory: String::from("outputs"),
        sample_results_prefix: String::from("sample_"),
        num_digits: 4,
        ..AsteroSearchControls::default()
    };
    let mut model = zams_model();

    let mut hooks = MoveBestModelHooks { calls: Vec::new() };
    {
        let mut extras = AsteroTrackExtras {
            ctrl: &ctrl,
            hooks: Some(&mut hooks),
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 5,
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
        let dir = extras
            .save_best_and_final_checks(&mut model, &sample(0.5, 1.0e9, 7));
        assert!(matches!(dir, ExtrasDirective::KeepGoing));
        StarExtras::extras_after_evolve(&mut extras, &mut model)
            .expect("extras_after_evolve with a best model");
    }
    let out = root.join("outputs");
    assert_eq!(hooks.calls, vec![(out.clone(), 5, true)]);
    assert!(!out.join("best.mod").exists(), "hook moved best.mod");
    assert!(out.join("sample_0005.mod").is_file());

    // A track that never accepted a model has no `best_model_*` file to
    // move (upstream `mv ... skip_errors=.true.`).
    let mut hooks = MoveBestModelHooks { calls: Vec::new() };
    {
        let mut extras = AsteroTrackExtras {
            ctrl: &ctrl,
            hooks: Some(&mut hooks),
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 6,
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
        StarExtras::extras_after_evolve(&mut extras, &mut model)
            .expect("extras_after_evolve without a best model");
    }
    assert_eq!(hooks.calls, vec![(out.clone(), 6, false)]);
    assert!(!out.join("sample_0006.mod").exists());

    fs::remove_dir_all(&root).expect("remove scratch root");
}

#[test]
fn astero_extra_history_columns_names_and_just_call_my_extras_gate() {
    let ctrl = AsteroSearchControls {
        delta_nu: 56.28,
        surf_coef1_name: String::from("  a_div_r  "),
        surf_coef2_name: String::from("correction_r"),
        ..AsteroSearchControls::default()
    };
    let mut hooks = AfterEvolveCaptureHooks {
        seen_best_chi2: Vec::new(),
        response: Ok(None),
    };
    let root = Path::new(".");
    let mut extras =
        make_after_evolve_test_extras(&ctrl, &mut hooks, root, None);
    extras.current_chi2 = 5.38;
    extras.current_delta_nu_model = 56.76;
    extras.current_surf_coef1 = -1.80;
    extras.current_surf_coef2 = 1.00;
    let model = zams_model();

    let cols = StarExtras::extra_history_columns(&extras, &model);
    assert_eq!(
        cols,
        vec![
            (String::from("chi2"), 5.38),
            (String::from("delta_nu"), 56.28),
            (String::from("delta_nu_model"), 56.76),
            (String::from("a_div_r"), -1.80),
            (String::from("correction_r"), 1.00),
        ]
    );

    extras.just_call_my_extras = true;
    assert_eq!(StarExtras::extra_history_columns(&extras, &model), []);
}

#[test]
fn astero_check_model_lifecycle_updates_chi2_and_delta_nu_model() {
    let ctrl = AsteroSearchControls {
        delta_nu: 56.28,
        min_age_for_chi2: Some(1.0e8),
        lnuc_div_l_limit: 1.0e99,
        ..AsteroSearchControls::default()
    };
    let mut hooks = AfterEvolveCaptureHooks {
        seen_best_chi2: Vec::new(),
        response: Ok(None),
    };
    let root = Path::new(".");
    let mut extras =
        make_after_evolve_test_extras(&ctrl, &mut hooks, root, None);
    let mut model = zams_model();
    model.star_age = 1.0e4;

    // Before `min_age_for_chi2` (`extras_support.f90:73-76,148`): both stay -1.
    assert_eq!(
        StarExtras::extras_check_model(&mut extras, &mut model),
        ExtrasDirective::KeepGoing
    );
    let cols_early = StarExtras::extra_history_columns(&extras, &model);
    assert_eq!(cols_early[0].1, -1.0);
    assert_eq!(cols_early[1].1, 56.28);
    assert_eq!(cols_early[2].1, -1.0);

    // Past `min_age_for_chi2` but failing `Lnuc_div_L_limit`
    // (`extras_support.f90:155,172`): `delta_nu_model = s% delta_nu`, `chi2 = -1`.
    model.star_age = 2.0e8;
    let expected_dnu = {
        let phot = spyres_star::io::report::eval_photosphere_info(&model);
        eval_astero_report_scalars(&model, &phot).1
    };
    assert_eq!(
        StarExtras::extras_check_model(&mut extras, &mut model),
        ExtrasDirective::KeepGoing
    );
    let cols_nuc = StarExtras::extra_history_columns(&extras, &model);
    assert_eq!(cols_nuc[0].1, -1.0);
    assert_eq!(cols_nuc[2].1.to_bits(), expected_dnu.to_bits());
}

#[test]
fn extras_check_model_requires_photosphere_cache_and_reads_cached_l_phot() {
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    let root = std::env::temp_dir()
        .join(format!("spyres_astero_phot_cache_{}", std::process::id()));
    let ctrl = AsteroSearchControls {
        min_age_for_chi2: None,
        lnuc_div_l_limit: 1.0e-3,
        min_age_limit: 0.0,
        avg_age_sigma_limit: -1.0,
        ..AsteroSearchControls::default()
    };
    let avg = SampleAverages {
        age: -1.0,
        age_sigma: 1.0,
        ..SampleAverages::NONE
    };
    let mut extras = AsteroTrackExtras {
        ctrl: &ctrl,
        hooks: None,
        after_evolve_termination: None,
        params: ctrl.first_params(),
        sample_number: 1,
        case_dir: &root,
        output_root: &root,
        write_profiles_enabled: false,
        best_sample: None,
        astero_termination_reason: None,
        averages: avg,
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

    let dir_err = StarExtras::extras_check_model(&mut extras, &mut model);
    assert!(matches!(
        dir_err,
        ExtrasDirective::Error(ref m) if m.contains("photosphere cache is empty")
    ));
    assert!(matches!(
        extras.eval_error,
        Some(StarError::InvalidInput(_))
    ));
    extras.eval_error = None;

    // `extras_support.f90:172`: `L_nuc < L_phot * Lnuc_div_L_limit` keeps going.
    model.controls.tau_factor = 0.5;
    model.tau_base = 1.0e99;
    model.l_center = 1.0e6 * spyres_const::L_SUN;
    spyres_star::io::report::set_phot_info(&mut model);
    let cached = spyres_star::io::report::cached_photosphere_info(&model)
        .expect("cached");
    model.l_center = 1.0e-3 * spyres_const::L_SUN;
    let live = spyres_star::io::report::eval_photosphere_info(&model);
    assert_ne!(live.l_lsun.to_bits(), cached.l_lsun.to_bits());

    let dir_ok = StarExtras::extras_check_model(&mut extras, &mut model);
    assert!(matches!(dir_ok, ExtrasDirective::KeepGoing));
}

#[test]
fn test_astero_extras_check_model_propagates_short_power_array_error() {
    let root = std::env::temp_dir().join("spyres_astero_956_err");
    fs::create_dir_all(&root).expect("create scratch root");
    let ctrl = AsteroSearchControls {
        min_age_limit: 0.0,
        ..AsteroSearchControls::default()
    };
    let mut model = zams_model();
    model.star_age = 1.0e8;
    model.aux.eps_nuc_categories.truncate(model.nz - 1);

    let mut extras = AsteroTrackExtras {
        ctrl: &ctrl,
        hooks: None,
        after_evolve_termination: None,
        params: ctrl.first_params(),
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
    let dir = StarExtras::extras_check_model(&mut extras, &mut model);
    assert!(matches!(dir, ExtrasDirective::Terminate(_)));
    assert!(matches!(
        extras.eval_error,
        Some(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        crate::search::driver::failed_sample_result(
            &model,
            ctrl.first_params(),
            1
        ),
        Err(StarError::InvalidInput(_))
    ));

    fs::remove_dir_all(&root).expect("remove scratch root");
}

#[test]
fn save_best_info_writes_priority3_profile_and_mirrors_revised_max_yr_dt() {
    let root = std::env::temp_dir().join(format!(
        "spyres_astero_save_best_prof_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create scratch root");

    let ctrl = AsteroSearchControls {
        write_profile_for_best_model: true,
        best_model_profile_filename: String::from("best.profile"),
        astero_results_directory: String::from("outputs"),
        eval_chi2_at_target_age_only: true,
        age_target: 100.25,
        num_smaller_steps_before_age_target: 50,
        dt_for_smaller_steps_before_age_target: 1.0,
        ..AsteroSearchControls::default()
    };
    let mut model = zams_model();
    model.model_number = 42;
    model.star_age = 100.0;
    model.controls.max_years_for_timestep = 10.0;
    model.controls.output.write_profiles_flag = true;
    model.controls.output.write_controls_info_with_profile = true;
    model.dt = 10.0 * spyres_const::SECYER;
    model.dt_next = 10.0 * spyres_const::SECYER;

    let mut hooks = AfterEvolveCaptureHooks {
        seen_best_chi2: Vec::new(),
        response: Ok(None),
    };
    let mut extras =
        make_after_evolve_test_extras(&ctrl, &mut hooks, &root, None);
    extras.write_profiles_enabled = true;

    // Checking-age timestep reduction mirrors into `model.aux.step_hist` for photos.
    assert!(matches!(
        StarExtras::extras_check_model(&mut extras, &mut model),
        ExtrasDirective::KeepGoing
    ));
    assert!(model.aux.step_hist.astero_using_revised_max_yr_dt);
    assert!(
        (model.aux.step_hist.astero_revised_max_yr_dt - 0.25).abs() <= 1.0e-12
    );

    // `save_best_info` writes `outputs/best.profile` without controls sidecar
    // AND saves priority-3 `LOGS/profile1.data` + `LOGS/profiles.index`,
    // restoring `write_controls_info_with_profile`.
    let improving = sample(1.25, 100.0, 42);
    let _ = extras.save_best_and_final_checks(&mut model, &improving);
    assert!(model.controls.output.write_controls_info_with_profile);
    assert!(root.join("outputs").join("best.profile").is_file());
    assert!(root.join("LOGS").join("profile1.data").is_file());
    let idx = fs::read_to_string(root.join("LOGS").join("profiles.index"))
        .expect("read profiles.index");
    assert!(
        idx.contains("          42           3           1"),
        "{idx}"
    );
    assert_eq!(
        model.aux.step_hist.last_direct_saved_profile_number,
        Some(1)
    );

    fs::remove_dir_all(&root).expect("remove scratch root");
}

struct ExtraProfileColumnsHooks {
    fail: bool,
}

impl AsteroCaseHooks for ExtraProfileColumnsHooks {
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
        _model: &StarModel,
        _ctrl: &AsteroSearchControls,
        _name: &str,
    ) -> Result<f64, StarError> {
        Ok(0.0)
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        if self.fail {
            return Err(StarError::InvalidInput(String::from(
                "simulated extra_profile_columns failure",
            )));
        }
        Ok(vec![(
            String::from("astero_extra_prof"),
            (0..model.nz).map(|k| (k + 1) as f64 * 1.5).collect(),
        )])
    }

    fn extra_profile_header_items(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(vec![(String::from("astero_prof_hdr"), 42.25)])
    }
}

#[test]
fn save_best_info_passes_extra_profile_hooks_and_propagates_errors() {
    let root = std::env::temp_dir()
        .join(format!("spyres_astero_extra_prof_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create scratch root");

    let ctrl = AsteroSearchControls {
        write_profile_for_best_model: true,
        best_model_profile_filename: String::from("best.profile"),
        astero_results_directory: String::from("outputs"),
        ..AsteroSearchControls::default()
    };
    let mut model = zams_model();
    model.model_number = 7;
    model.controls.output.write_profiles_flag = true;
    model.controls.output.write_controls_info_with_profile = true;

    let mut hooks = ExtraProfileColumnsHooks { fail: false };
    {
        let mut extras = AsteroTrackExtras {
            ctrl: &ctrl,
            hooks: Some(&mut hooks),
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir: &root,
            output_root: &root,
            write_profiles_enabled: true,
            best_sample: None,
            astero_termination_reason: None,
            averages: SampleAverages::NONE,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 0.0,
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
        let dir = extras
            .save_best_and_final_checks(&mut model, &sample(0.5, 100.0, 7));
        assert!(matches!(dir, ExtrasDirective::KeepGoing));
    }

    for path in [
        root.join("outputs").join("best.profile"),
        root.join("LOGS").join("profile1.data"),
    ] {
        let txt = fs::read_to_string(&path).expect("read profile");
        assert!(txt.contains("astero_prof_hdr"), "{path:?}:\n{txt}");
        assert!(txt.contains("astero_extra_prof"), "{path:?}:\n{txt}");
        assert!(txt.contains("1.5000000000000000E+00"), "{path:?}:\n{txt}");
    }

    // Hook error fails loudly and still restores `write_controls_info_with_profile`.
    let mut failing_hooks = ExtraProfileColumnsHooks { fail: true };
    let mut failing_extras = AsteroTrackExtras {
        ctrl: &ctrl,
        hooks: Some(&mut failing_hooks),
        after_evolve_termination: None,
        params: ctrl.first_params(),
        sample_number: 2,
        case_dir: &root,
        output_root: &root,
        write_profiles_enabled: true,
        best_sample: None,
        astero_termination_reason: None,
        averages: SampleAverages::NONE,
        bad_count: 0,
        astero_using_revised_max_yr_dt: false,
        astero_revised_max_yr_dt: 0.0,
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
    let dir = failing_extras
        .save_best_and_final_checks(&mut model, &sample(0.25, 100.0, 7));
    assert!(matches!(dir, ExtrasDirective::Terminate(ref m) if m.is_empty()));
    assert!(matches!(
        failing_extras.eval_error,
        Some(StarError::InvalidInput(ref msg))
            if msg.contains("simulated extra_profile_columns failure")
    ));
    assert!(model.controls.output.write_controls_info_with_profile);

    fs::remove_dir_all(&root).expect("remove scratch root");
}

#[test]
fn extras_controls_runs_before_just_call_my_extras_and_set_param() {
    struct ControlsOrderHooks {
        events: Vec<String>,
        flip_just_call: bool,
        fail_controls: bool,
        set_initial_y: Option<f64>,
    }
    impl AsteroCaseHooks for ControlsOrderHooks {
        fn extras_controls(
            &mut self,
            bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
        ) -> Result<(), StarError> {
            self.events.push(String::from("extras_controls"));
            if self.fail_controls {
                return Err(StarError::InvalidInput(String::from(
                    "simulated extras_controls error",
                )));
            }
            if let Some(y) = self.set_initial_y {
                bundle.controls.initial_y = y;
            }
            if self.flip_just_call {
                bundle.job.astero_just_call_my_extras_check_model = true;
            }
            Ok(())
        }

        fn set_param(
            &mut self,
            _bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            self.events.push(format!("set_param:{name}"));
            Ok(())
        }

        fn set_constraint_value(
            &mut self,
            _model: &StarModel,
            _ctrl: &AsteroSearchControls,
            _name: &str,
        ) -> Result<f64, StarError> {
            Ok(0.0)
        }
    }

    let inlist_path = std::env::temp_dir().join(format!(
        "spyres_astero_ctrl_test_{}.inlist",
        std::process::id()
    ));
    fs::write(
        &inlist_path,
        "&star_job\n  astero_just_call_my_extras_check_model = .true.\n/\n",
    )
    .expect("write temp inlist");
    let bundle_just_call =
        InlistBundle::from_file(&inlist_path).expect("bundle");
    let _ = fs::remove_file(&inlist_path);

    let mut ctrl = AsteroSearchControls::default();
    ctrl.param_names[0] = String::from("initial_mass");
    let params = ctrl.first_params();

    // 1. Even when `astero_just_call_my_extras_check_model` is true in the
    //    inlist, `extras_controls` still runs while `set_param` is skipped.
    let mut b1 = bundle_just_call;
    let mut h1 = ControlsOrderHooks {
        events: Vec::new(),
        flip_just_call: false,
        fail_controls: false,
        set_initial_y: Some(0.281),
    };
    crate::search::driver::apply_params_to_bundle(
        &mut b1,
        &ctrl,
        &params,
        Some(&mut h1),
    )
    .expect("extras_controls runs before just_call early return");
    assert_eq!(h1.events, vec!["extras_controls"]);
    assert!((b1.controls.initial_y - 0.281).abs() < 1.0e-12);

    // 2. Normal path: `extras_controls` runs BEFORE `set_param`.
    let mut b2 = b1.clone();
    b2.job.astero_just_call_my_extras_check_model = false;
    let mut h2 = ControlsOrderHooks {
        events: Vec::new(),
        flip_just_call: false,
        fail_controls: false,
        set_initial_y: None,
    };
    crate::search::driver::apply_params_to_bundle(
        &mut b2,
        &ctrl,
        &params,
        Some(&mut h2),
    )
    .expect("extras_controls runs before set_param");
    assert_eq!(h2.events, vec!["extras_controls", "set_param:initial_mass"]);

    // 3. `extras_controls` turning on `astero_just_call_my_extras_check_model`
    //    skips `set_param`.
    let mut b3 = b1.clone();
    b3.job.astero_just_call_my_extras_check_model = false;
    let mut h3 = ControlsOrderHooks {
        events: Vec::new(),
        flip_just_call: true,
        fail_controls: false,
        set_initial_y: None,
    };
    crate::search::driver::apply_params_to_bundle(
        &mut b3,
        &ctrl,
        &params,
        Some(&mut h3),
    )
    .expect("flipped just_call skips set_param");
    assert_eq!(h3.events, vec!["extras_controls"]);

    // 4. Error in `extras_controls` aborts before `set_param`.
    let mut b4 = b1;
    b4.job.astero_just_call_my_extras_check_model = false;
    let mut h4 = ControlsOrderHooks {
        events: Vec::new(),
        flip_just_call: false,
        fail_controls: true,
        set_initial_y: None,
    };
    let err = crate::search::driver::apply_params_to_bundle(
        &mut b4,
        &ctrl,
        &params,
        Some(&mut h4),
    )
    .expect_err("extras_controls error must propagate");
    assert!(err.to_string().contains("simulated extras_controls error"));
    assert_eq!(h4.events, vec!["extras_controls"]);
}

#[test]
fn extras_startup_and_history_columns_delegate_in_upstream_order() {
    struct StartupAndHistHooks {
        seen_restarts: Vec<bool>,
        fail_startup: bool,
    }
    impl AsteroCaseHooks for StartupAndHistHooks {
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
            _model: &StarModel,
            _ctrl: &AsteroSearchControls,
            _name: &str,
        ) -> Result<f64, StarError> {
            Ok(0.0)
        }

        fn extras_startup(
            &mut self,
            model: &mut StarModel,
            restart: bool,
        ) -> Result<(), StarError> {
            self.seen_restarts.push(restart);
            if self.fail_startup {
                return Err(StarError::InvalidInput(String::from(
                    "simulated astero extras_startup failure",
                )));
            }
            model.aux.step_hist.xtra[0] = if restart { 9.0 } else { 3.0 };
            Ok(())
        }

        fn extra_history_columns(
            &self,
            _model: &StarModel,
        ) -> Vec<(String, f64)> {
            vec![
                (String::from("user_h1"), 11.5),
                (String::from("user_h2"), 22.5),
            ]
        }
    }

    let mut model = zams_model();
    let ctrl = AsteroSearchControls {
        delta_nu: 135.0,
        surf_coef1_name: String::from("a_surf"),
        surf_coef2_name: String::from("b_surf"),
        ..AsteroSearchControls::default()
    };
    let root = PathBuf::from(".");

    // 1. Custom `extras_startup` and `extra_history_columns` ordering with
    //    `just_call_my_extras = false`: user columns first, then 5 astero cols.
    let mut hooks = StartupAndHistHooks {
        seen_restarts: Vec::new(),
        fail_startup: false,
    };
    {
        let mut extras = AsteroTrackExtras {
            ctrl: &ctrl,
            hooks: Some(&mut hooks),
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir: &root,
            output_root: &root,
            write_profiles_enabled: false,
            best_sample: None,
            astero_termination_reason: None,
            averages: SampleAverages::NONE,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 0.0,
            astero_max_dt_next: 1.0e99,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            checked_model_number: None,
            eval_error: None,
            just_call_my_extras: false,
            current_chi2: 4.5,
            current_delta_nu_model: 134.2,
            current_surf_coef1: -1.5,
            current_surf_coef2: 2.5,
            module_ratios: None,
        };
        extras.extras_startup(&mut model, true).expect("startup");
        assert_eq!(model.aux.step_hist.xtra[0], 9.0);
        let cols = extras.extra_history_columns(&model);
        assert_eq!(
            cols,
            vec![
                (String::from("user_h1"), 11.5),
                (String::from("user_h2"), 22.5),
                (String::from("chi2"), 4.5),
                (String::from("delta_nu"), 135.0),
                (String::from("delta_nu_model"), 134.2),
                (String::from("a_surf"), -1.5),
                (String::from("b_surf"), 2.5),
            ]
        );
    }
    assert_eq!(hooks.seen_restarts, vec![true]);

    // 2. With `just_call_my_extras = true`, user columns still appear while
    //    the 5 astero columns are skipped (`extras_support.f90:1021,1041-1044`).
    {
        let extras_just = AsteroTrackExtras {
            ctrl: &ctrl,
            hooks: Some(&mut hooks),
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir: &root,
            output_root: &root,
            write_profiles_enabled: false,
            best_sample: None,
            astero_termination_reason: None,
            averages: SampleAverages::NONE,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 0.0,
            astero_max_dt_next: 1.0e99,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            checked_model_number: None,
            eval_error: None,
            just_call_my_extras: true,
            current_chi2: 4.5,
            current_delta_nu_model: 134.2,
            current_surf_coef1: -1.5,
            current_surf_coef2: 2.5,
            module_ratios: None,
        };
        assert_eq!(
            extras_just.extra_history_columns(&model),
            vec![
                (String::from("user_h1"), 11.5),
                (String::from("user_h2"), 22.5),
            ]
        );
    }

    // 3. Startup failure propagates cleanly; `hooks: None` keeps stock 5 cols.
    let mut failing = StartupAndHistHooks {
        seen_restarts: Vec::new(),
        fail_startup: true,
    };
    let mut failing_extras = AsteroTrackExtras {
        ctrl: &ctrl,
        hooks: Some(&mut failing),
        after_evolve_termination: None,
        params: ctrl.first_params(),
        sample_number: 1,
        case_dir: &root,
        output_root: &root,
        write_profiles_enabled: false,
        best_sample: None,
        astero_termination_reason: None,
        averages: SampleAverages::NONE,
        bad_count: 0,
        astero_using_revised_max_yr_dt: false,
        astero_revised_max_yr_dt: 0.0,
        astero_max_dt_next: 1.0e99,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        checked_model_number: None,
        eval_error: None,
        just_call_my_extras: false,
        current_chi2: 4.5,
        current_delta_nu_model: 134.2,
        current_surf_coef1: -1.5,
        current_surf_coef2: 2.5,
        module_ratios: None,
    };
    let err = failing_extras
        .extras_startup(&mut model, false)
        .expect_err("startup error must propagate");
    assert!(err
        .to_string()
        .contains("simulated astero extras_startup failure"));

    let stock_extras = AsteroTrackExtras {
        ctrl: &ctrl,
        hooks: None,
        after_evolve_termination: None,
        params: ctrl.first_params(),
        sample_number: 1,
        case_dir: &root,
        output_root: &root,
        write_profiles_enabled: false,
        best_sample: None,
        astero_termination_reason: None,
        averages: SampleAverages::NONE,
        bad_count: 0,
        astero_using_revised_max_yr_dt: false,
        astero_revised_max_yr_dt: 0.0,
        astero_max_dt_next: 1.0e99,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        checked_model_number: None,
        eval_error: None,
        just_call_my_extras: false,
        current_chi2: 4.5,
        current_delta_nu_model: 134.2,
        current_surf_coef1: -1.5,
        current_surf_coef2: 2.5,
        module_ratios: None,
    };
    assert_eq!(stock_extras.extra_history_columns(&model).len(), 5);
}
