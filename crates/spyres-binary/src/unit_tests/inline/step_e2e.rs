// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `step/e2e.rs`.

use super::*;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_cumulative_energy_error_hooks_do_not_overwrite_old() {
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    s1.star_age = 10.0;
    s1.model_number = 3;
    s1.job
        .set_cumulative_energy_error_each_step_if_age_less_than = 100.0;
    s1.job.set_cumulative_energy_error_at_step = 3;
    s1.job.new_cumulative_energy_error = -4.5e31;

    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    // `prep_and_settle_binary_star` resets energy-accounting state at init.
    bin.donor.aux.cumulative_energy_error = 1.0e30;
    bin.donor.aux.step_hist.cumulative_energy_error_old = 2.0e30;
    let changed = before_step_loop_for_stars(&mut bin, Path::new("."))
        .expect("before_step_loop_for_stars");
    assert!(!changed);
    assert_eq!(bin.donor.aux.cumulative_energy_error, -4.5e31);
    assert_eq!(bin.donor.aux.step_hist.cumulative_energy_error_old, 2.0e30);

    bin.donor.aux.cumulative_energy_error = 3.0e30;
    after_step_loop_for_stars(&mut bin);
    assert_eq!(bin.donor.aux.cumulative_energy_error, -4.5e31);
    assert_eq!(bin.donor.aux.step_hist.cumulative_energy_error_old, 2.0e30);
}

#[test]
fn test_remove_fallback_at_each_step_in_binary_runs_star_remove_fallback() {
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls {
            remove_fallback_at_each_step: true,
            ..StarJobControls::default()
        },
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    let nz = s1.nz;
    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    // `star_remove_fallback` (`star/job/run_star_support.f90:596-599`) with
    // neither `u_flag` nor `v_flag` removes nothing
    // (`star/private/remove_shells.f90:285-291`).
    let changed = before_step_loop_for_stars(&mut bin, Path::new("."))
        .expect("binary remove_fallback");
    assert!(!changed);
    assert_eq!(bin.donor.nz, nz);
}

fn scratch_binary_e2e_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres_binary_e2e_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_binary_restart_clears_stale_final_model_and_errors_when_missing() {
    let root = scratch_binary_e2e_dir("missing_final");
    let case_dir = root.join("case");
    let out_root = root.join("out");
    fs::create_dir_all(&case_dir).unwrap();
    fs::create_dir_all(&out_root).unwrap();
    fs::write(out_root.join("custom.mod"), b"stale_out").unwrap();
    fs::write(case_dir.join("custom.mod"), b"stale_case").unwrap();

    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    s1.job.save_model_when_terminate = false;
    s1.job.save_model_filename = String::from("custom.mod");
    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    bin.last_termination_reason = Some(String::from("max_age"));

    let mut extras = crate::DefaultBinaryExtras;
    let err = run_binary_evolve_session(
        &case_dir,
        "test_binary_restart",
        &mut bin,
        BinaryStepValues::default(),
        None,
        true,
        Some("custom.mod"),
        0,
        None,
        BinaryLogsOptions {
            output_root: Some(&out_root),
            ..BinaryLogsOptions::default()
        },
        &mut extras,
        Instant::now(),
    )
    .expect_err("missing target final_model on binary restart must error");
    assert!(err.to_string().contains("custom.mod"), "{err}");
    assert!(!out_root.join("custom.mod").exists());
    assert!(!case_dir.join("custom.mod").exists());

    // When save_model_when_terminate saves the matching target_final_model, it succeeds.
    if let Some(s) = bin.star_mut(1) {
        s.job.save_model_when_terminate = true;
    }
    let (rep, saved, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_binary_restart_ok",
        &mut bin,
        BinaryStepValues::default(),
        None,
        true,
        Some("custom.mod"),
        0,
        None,
        BinaryLogsOptions {
            output_root: Some(&out_root),
            ..BinaryLogsOptions::default()
        },
        &mut extras,
        Instant::now(),
    )
    .expect("saving custom.mod succeeds");
    assert_eq!(rep.termination_code, "max_age");
    assert_eq!(
        saved.as_deref(),
        Some(out_root.join("custom.mod").as_path())
    );
    assert!(out_root.join("custom.mod").is_file());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_start_step_terminate_exits_evolve_loop_without_history_or_terminate_save(
) {
    struct StartStopExtras {
        finish_calls: usize,
        after_evolve_calls: usize,
    }
    impl crate::BinaryExtras for StartStopExtras {
        fn start_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<crate::BinaryExtrasAction, StarError> {
            Ok(crate::BinaryExtrasAction::Terminate(String::from(
                "start_stop",
            )))
        }

        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> crate::BinaryExtrasAction {
            self.finish_calls += 1;
            crate::BinaryExtrasAction::KeepGoing
        }

        fn after_evolve(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<(), StarError> {
            self.after_evolve_calls += 1;
            Ok(())
        }
    }

    let root = scratch_binary_e2e_dir("start_step_term");
    let case_dir = root.join("case");
    let out_root = root.join("out");
    fs::create_dir_all(&case_dir).unwrap();
    fs::create_dir_all(&out_root).unwrap();

    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    s1.job.save_model_when_terminate = true;
    s1.job.save_model_filename = String::from("should_not_exist.mod");
    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    bin.controls.history_interval = 1;

    let mut extras = StartStopExtras {
        finish_calls: 0,
        after_evolve_calls: 0,
    };
    let (rep, saved, hist_path, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_start_step_term",
        &mut bin,
        BinaryStepValues::default(),
        None,
        false,
        None,
        0,
        None,
        BinaryLogsOptions {
            output_root: Some(&out_root),
            ..BinaryLogsOptions::default()
        },
        &mut extras,
        Instant::now(),
    )
    .expect("start_step terminate session succeeds");
    assert_eq!(rep.termination_code, "start_stop");
    assert_eq!(rep.total_steps, 0);
    assert!(saved.is_none());
    assert!(!out_root.join("should_not_exist.mod").exists());
    assert_eq!(extras.finish_calls, 0);
    assert_eq!(extras.after_evolve_calls, 1);
    if let Some(hp) = hist_path {
        if hp.exists() {
            let text = fs::read_to_string(hp).unwrap();
            assert_eq!(text.lines().count(), 0);
        }
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_start_step_redo_exits_evolve_loop_without_termination_code() {
    struct StartRedoExtras {
        after_evolve_calls: usize,
    }
    impl crate::BinaryExtras for StartRedoExtras {
        fn start_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<crate::BinaryExtrasAction, StarError> {
            Ok(crate::BinaryExtrasAction::Redo)
        }

        fn after_evolve(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<(), StarError> {
            self.after_evolve_calls += 1;
            Ok(())
        }
    }

    let root = scratch_binary_e2e_dir("start_step_redo");
    let case_dir = root.join("case");
    let out_root = root.join("out");
    fs::create_dir_all(&case_dir).unwrap();
    fs::create_dir_all(&out_root).unwrap();

    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);

    let mut extras = StartRedoExtras {
        after_evolve_calls: 0,
    };
    let (rep, saved, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_start_step_redo",
        &mut bin,
        BinaryStepValues::default(),
        None,
        false,
        None,
        0,
        None,
        BinaryLogsOptions {
            output_root: Some(&out_root),
            ..BinaryLogsOptions::default()
        },
        &mut extras,
        Instant::now(),
    )
    .expect("start_step redo exits cleanly");
    assert_eq!(rep.termination_code, "");
    assert_eq!(rep.total_steps, 0);
    assert!(saved.is_none());
    assert_eq!(extras.after_evolve_calls, 1);
    let _ = fs::remove_dir_all(&root);
}
