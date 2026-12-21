// SPDX-License-Identifier: GPL-3.0-or-later
//! Relocated runner unit tests from Layer 3 crates (`#1841`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_runner::{
    is_astero_search_passed, run_astero_test_suite_case_with_hooks,
    run_binary_test_suite_case,
};
use spyres_star::controls::{StarControls, StarError, StarJobControls};
use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::inlist::runner::StarLogsOptions;
use spyres_star::io::model_io::write_mod_string;
use spyres_star::load_zams_model;

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir()
            .join(format!("spyres_runner_unit_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn binary_case_runner_rejects_raw_unsupported_controls() {
    let tmp = TempDirGuard::new("bin_unsup");
    fs::write(
        tmp.root.join("inlist"),
        "&binary_job\n  evolve_both_stars = .false.\n/\n\
         &binary_controls\n  m1 = 10.0\n  m2 = 8.0\n  initial_period_in_days = 5.0\n/\n",
    )
    .expect("write synthetic binary inlist");
    fs::write(
        tmp.root.join("inlist1"),
        "&star_job\n  zero_inner_v_by_mass_msun = 1.0\n/\n\
         &controls\n  initial_mass = 10.0\n/\n",
    )
    .expect("write synthetic component inlist1");
    let err = run_binary_test_suite_case(&tmp.root, Some(4))
        .expect_err("unsupported star control must fail strict binary run");
    let msg = err.to_string();
    assert!(
        matches!(err, StarError::InvalidInput(_))
            && msg.contains("unsupported control")
            && msg.contains("zero_inner_v_by_mass_msun"),
        "unexpected binary case error: {msg}"
    );
}

#[test]
fn just_call_my_extras_runs_init_obs_data_at_startup() {
    let tmp = TempDirGuard::new("just_call_init_obs");
    let dir = &tmp.root;
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS model");
    model.model_number = 99;
    let mod_text = write_mod_string(&model).expect("format start.mod");
    fs::write(dir.join("start.mod"), mod_text).expect("write start.mod");
    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           astero_just_call_my_extras_check_model = .true.\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 100\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'use_first_values'\n\
           correction_scheme = 'kjeldsen'\n\
           delta_nu = -1.0d0\n\
           nl(0) = 3\n\
           freq_target(0,1) = 1900.0d0\n\
           freq_target(0,2) = 2035.0d0\n\
           freq_target(0,3) = 2170.0d0\n\
           freq_sigma(0,1:3) = 1.0d0\n\
         /\n",
    )
    .expect("write astero controls");

    let err = run_astero_test_suite_case_with_hooks(
        dir,
        false,
        Some(1),
        false,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        None,
        None,
    )
    .expect_err("just_call_my_extras must still run init_obs_data first");
    assert!(
        matches!(
            err,
            StarError::InvalidInput(ref msg)
                if msg.contains("must supply value for delta_nu")
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn astero_pass_logic_accepts_limit_num_and_rejects_abnormal() {
    assert!(is_astero_search_passed(
        true,
        "limit_num_chi2_too_big",
        true,
        true
    ));
    assert!(is_astero_search_passed(
        true,
        "chi2_search_limit2",
        true,
        true
    ));
    assert!(is_astero_search_passed(true, "max_age", true, true));
    assert!(!is_astero_search_passed(true, "max_steps_cap", true, true));
    assert!(!is_astero_search_passed(
        true,
        "min_timestep_limit",
        true,
        true
    ));
    assert!(!is_astero_search_passed(
        true,
        "limit_num_chi2_too_big",
        false,
        true
    ));
    assert!(!is_astero_search_passed(
        false,
        "limit_num_chi2_too_big",
        true,
        true
    ));
}
