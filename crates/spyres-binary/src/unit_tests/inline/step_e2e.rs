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
    s1.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.set_cumulative_energy_error_each_step_if_age_less_than = 100.0;
        ctl_mut.set_cumulative_energy_error_at_step = 3;
        ctl_mut.new_cumulative_energy_error = -4.5e31;
    })
    .unwrap();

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
    s1.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_when_terminate = false;
        ctl_mut.save_model_filename = String::from("custom.mod");
    }).unwrap();
    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    bin.donor.aux.step_hist.result_reason =
        spyres_star::state::aux_hooks::ResultReason::Normal;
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
        s.override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.save_model_when_terminate = true;
        }).unwrap();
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

fn load_binary_test_star(mass_msun: f64) -> StarModel {
    let mut s = load_zams_model(
        StarControls {
            initial_mass: mass_msun,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS test star");
    s.dt_next = 1.0e3 * spyres_const::SECYER;
    spyres_star::do_report_summaries(&mut s).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut s);
    s
}

#[derive(Default)]
struct CaptureBinaryAfterEvolveExtras {
    terminate_after_step: Option<usize>,
    after_evolve_save_model: [Option<isize>; 2],
    after_evolve_save_photo: [Option<isize>; 2],
    after_evolve_save_pulse: [Option<i64>; 2],
}

impl BinaryExtras for CaptureBinaryAfterEvolveExtras {
    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        if let Some(target) = self.terminate_after_step {
            if bin.model_number >= target {
                return BinaryExtrasAction::Terminate(String::from(
                    "custom_binary_stop",
                ));
            }
        }
        BinaryExtrasAction::KeepGoing
    }

    fn after_evolve(
        &mut self,
        bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        for idx in 1..=2 {
            if let Some(s) = bin.star_ref(idx) {
                self.after_evolve_save_model[idx - 1] =
                    Some(s.job.save_model_number);
                self.after_evolve_save_photo[idx - 1] =
                    Some(s.job.save_photo_number);
                self.after_evolve_save_pulse[idx - 1] =
                    Some(s.job.save_pulse_data_for_model_number);
            }
        }
        Ok(())
    }
}

#[test]
fn test_1920_binary_termination_mutates_save_numbers_and_writes_outputs() {
    let root = scratch_binary_e2e_dir("1920_term_saves");
    let case_dir = root.join("case");
    let out_root = root.join("out");
    fs::create_dir_all(&case_dir).unwrap();

    let mut s1 = load_binary_test_star(1.5);
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_model_number = Some(1);
        ctl_mut.output.write_profiles_flag = false;
    }).unwrap();
    s1.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pulse_data_format = String::from("GYRE");
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("star1_end.mod");
        ctl_mut.save_photo_when_terminate = true;
        ctl_mut.save_photo_filename = String::from("star1_end.photo");
        ctl_mut.save_pulse_data_when_terminate = true;
        ctl_mut.save_pulse_data_filename = String::from("star1_end.gyre");
        ctl_mut.required_termination_code_string =
            vec![String::from("max_model_number")];
    }).unwrap();

    let mut s2 = load_binary_test_star(1.0);
    s2.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.write_profiles_flag = false;
    }).unwrap();
    s2.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pulse_data_format = String::from("GYRE");
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("star2_end.mod");
        ctl_mut.save_photo_when_terminate = true;
        ctl_mut.save_photo_filename = String::new();
        ctl_mut.save_pulse_data_when_terminate = false;
    }).unwrap();

    let mut bin = BinarySystem::new_two_stars(s1, s2, 5.0, 0.0);
    // `new_two_stars` invokes `apply_binary_controls_to_star`, which mirrors
    // `binary_controls` (`run_binary_support.f90:880`) by resetting
    // `save_photo_when_terminate = false`; re-enable on both stars after init
    // to exercise `terminate_normal_evolve_loop` photo saves.
    bin.star_mut(1)
        .unwrap()
        .override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.save_photo_when_terminate = true;
        })
        .unwrap();
    bin.star_mut(2)
        .unwrap()
        .override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.save_photo_when_terminate = true;
        })
        .unwrap();
    let mut extras = CaptureBinaryAfterEvolveExtras::default();
    let (rep, saved, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_1920_term",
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
    .expect("two-star binary run terminates normally");
    assert_eq!(rep.termination_code, "max_model_number");
    assert_eq!(rep.total_steps, 1);
    assert_eq!(
        saved.as_deref(),
        Some(out_root.join("star1_end.mod").as_path())
    );

    // Mutated `save_*_number` values are visible both inside `after_evolve` and on `bin.star_ref(i)`.
    assert_eq!(extras.after_evolve_save_model, [Some(1), Some(1)]);
    assert_eq!(extras.after_evolve_save_photo, [Some(1), Some(1)]);
    assert_eq!(extras.after_evolve_save_pulse, [Some(1), Some(-111)]);
    let r1 = bin.star_ref(1).expect("star 1");
    let r2 = bin.star_ref(2).expect("star 2");
    assert_eq!(r1.job.save_model_number, 1);
    assert_eq!(r1.job.save_photo_number, 1);
    assert_eq!(r1.job.save_pulse_data_for_model_number, 1);
    assert_eq!(r2.job.save_model_number, 1);
    assert_eq!(r2.job.save_photo_number, 1);
    assert_eq!(r2.job.save_pulse_data_for_model_number, -111);

    assert!(out_root.join("star1_end.mod").is_file());
    assert!(out_root.join("star1_end.photo").is_file());
    assert!(out_root.join("star1_end.gyre").is_file());
    assert!(out_root.join("star2_end.mod").is_file());
    assert!(out_root.join("photos").join("x001").is_file());
    assert!(!case_dir.join("star1_end.mod").exists());
    assert!(!case_dir.join("star1_end.photo").exists());
    assert!(!case_dir.join("star1_end.gyre").exists());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_1920_binary_save_numbers_gating_no_output_root_and_midrun_saves() {
    let root = scratch_binary_e2e_dir("1920_gating_mid");
    let case_dir = root.join("case");
    let out_root = root.join("out");
    fs::create_dir_all(&case_dir).unwrap();

    // 1. Mismatched `required_termination_code_string` withholds model/photo
    //    mutations and writes, while `save_pulse_data_when_terminate` mutates
    //    and writes into `case_dir` even when `output_root` is `None`.
    let mut s1 = load_binary_test_star(1.5);
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_model_number = Some(1);
        ctl_mut.output.write_profiles_flag = false;
    }).unwrap();
    s1.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pulse_data_format = String::from("GYRE");
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("should_not_exist.mod");
        ctl_mut.save_photo_when_terminate = true;
        ctl_mut.save_photo_filename = String::from("should_not_exist.photo");
        ctl_mut.save_pulse_data_when_terminate = true;
        ctl_mut.save_pulse_data_filename = String::from("no_root.gyre");
        ctl_mut.required_termination_code_string = vec![String::from("max_age")];
    }).unwrap();

    let mut bin_no_root =
        BinarySystem::new_point_mass(s1, 1.4, 5.0, 0.0, false, 0.0);
    bin_no_root
        .star_mut(1)
        .unwrap()
        .override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.save_photo_when_terminate = true;
        })
        .unwrap();
    let mut extras_no_root = CaptureBinaryAfterEvolveExtras::default();
    let (_, saved_no_root, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_1920_no_root",
        &mut bin_no_root,
        BinaryStepValues::default(),
        None,
        false,
        None,
        0,
        None,
        BinaryLogsOptions::default(),
        &mut extras_no_root,
        Instant::now(),
    )
    .expect("no-output-root run");
    assert!(saved_no_root.is_none());
    let r1 = bin_no_root.star_ref(1).expect("star 1");
    assert_eq!(r1.job.save_model_number, -111);
    assert_eq!(r1.job.save_photo_number, -1);
    assert_eq!(r1.job.save_pulse_data_for_model_number, 1);
    assert!(!case_dir.join("should_not_exist.mod").exists());
    assert!(!case_dir.join("should_not_exist.photo").exists());
    assert!(case_dir.join("no_root.gyre").is_file());

    // 2. `MaxStepsCap` (`last_termination_reason == None`) does not mutate
    //    `save_*_number` and does not run termination saves.
    let mut s_cap = load_binary_test_star(1.5);
    s_cap.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.write_profiles_flag = false;
    }).unwrap();
    s_cap.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("capped.mod");
        ctl_mut.save_photo_when_terminate = true;
        ctl_mut.save_photo_filename = String::from("capped.photo");
        ctl_mut.save_pulse_data_when_terminate = true;
        ctl_mut.save_pulse_data_filename = String::from("capped.gyre");
    }).unwrap();
    let mut bin_cap =
        BinarySystem::new_point_mass(s_cap, 1.4, 5.0, 0.0, false, 0.0);
    bin_cap
        .star_mut(1)
        .unwrap()
        .override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.save_photo_when_terminate = true;
        })
        .unwrap();
    let mut extras_cap = CaptureBinaryAfterEvolveExtras::default();
    let (rep_cap, saved_cap, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_1920_cap",
        &mut bin_cap,
        BinaryStepValues::default(),
        None,
        false,
        None,
        0,
        Some(1),
        BinaryLogsOptions {
            output_root: Some(&out_root),
            ..BinaryLogsOptions::default()
        },
        &mut extras_cap,
        Instant::now(),
    )
    .expect("capped binary run");
    assert_eq!(rep_cap.termination_code, "MaxStepsCap");
    assert!(saved_cap.is_none());
    let r_cap = bin_cap.star_ref(1).expect("star 1");
    assert_eq!(r_cap.job.save_model_number, -111);
    assert_eq!(r_cap.job.save_photo_number, -1);
    assert_eq!(r_cap.job.save_pulse_data_for_model_number, -111);
    assert!(!out_root.join("capped.mod").exists());
    assert!(!out_root.join("capped.photo").exists());
    assert!(!out_root.join("capped.gyre").exists());

    // 3. Non-Normal `result_reason` skips `terminate_normal_evolve_loop`, while a
    //    `Normal` sibling star still mutates and saves (`run_binary_support.f90:739`).
    let mut s_abn = load_binary_test_star(1.5);
    s_abn.aux.step_hist.result_reason =
        spyres_star::state::aux_hooks::ResultReason::TimestepLimits;
    s_abn.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("abn_s1.mod");
        ctl_mut.save_photo_when_terminate = true;
        ctl_mut.save_photo_filename = String::from("abn_s1.photo");
        ctl_mut.save_pulse_data_when_terminate = true;
        ctl_mut.save_pulse_data_filename = String::from("abn_s1.gyre");
    }).unwrap();
    let mut s_ok = load_binary_test_star(1.0);
    s_ok.aux.step_hist.result_reason =
        spyres_star::state::aux_hooks::ResultReason::Normal;
    s_ok.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("ok_s2.mod");
    }).unwrap();
    let mut bin_mixed = BinarySystem::new_two_stars(s_abn, s_ok, 5.0, 0.0);
    bin_mixed
        .star_mut(1)
        .unwrap()
        .override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.save_photo_when_terminate = true;
        })
        .unwrap();
    bin_mixed.last_termination_reason = Some(String::from("max_age"));
    let mut extras_mixed = CaptureBinaryAfterEvolveExtras::default();
    let (_, saved_mixed, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_1920_mixed_reason",
        &mut bin_mixed,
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
        &mut extras_mixed,
        Instant::now(),
    )
    .expect("mixed result_reason run");
    assert!(saved_mixed.is_none());
    let r_abn = bin_mixed.star_ref(1).expect("star 1");
    assert_eq!(r_abn.job.save_model_number, -111);
    assert_eq!(r_abn.job.save_photo_number, -1);
    assert_eq!(r_abn.job.save_pulse_data_for_model_number, -111);
    assert!(!out_root.join("abn_s1.mod").exists());
    assert!(!out_root.join("abn_s1.photo").exists());
    assert!(!out_root.join("abn_s1.gyre").exists());
    assert_eq!(bin_mixed.star_ref(2).unwrap().job.save_model_number, 0);
    assert!(out_root.join("ok_s2.mod").is_file());

    // 4. Mid-run `do_saves` writes model, photo, and pulse at `model_number == 1`
    //    while terminating at step 2 (`run_binary_support.f90:754-765`).
    let mut s_mid = load_binary_test_star(1.5);
    s_mid.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.write_profiles_flag = false;
    }).unwrap();
    s_mid.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pulse_data_format = String::from("GYRE");
        ctl_mut.save_model_number = 1;
        ctl_mut.save_model_filename = String::from("mid.mod");
        ctl_mut.save_photo_number = 1;
        ctl_mut.save_photo_filename = String::from("mid.photo");
        ctl_mut.save_pulse_data_for_model_number = 1;
        ctl_mut.save_pulse_data_filename = String::from("mid.gyre");
    }).unwrap();
    let mut bin_mid =
        BinarySystem::new_point_mass(s_mid, 1.4, 5.0, 0.0, false, 0.0);
    let mut extras_mid = CaptureBinaryAfterEvolveExtras {
        terminate_after_step: Some(2),
        ..CaptureBinaryAfterEvolveExtras::default()
    };
    let (rep_mid, _, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_1920_mid",
        &mut bin_mid,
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
        &mut extras_mid,
        Instant::now(),
    )
    .expect("2-step mid-run do_saves");
    assert_eq!(rep_mid.total_steps, 2);
    assert_eq!(bin_mid.star_ref(1).unwrap().job.save_model_number, 1);
    assert!(out_root.join("mid.mod").is_file());
    assert!(out_root.join("mid.photo").is_file());
    assert!(out_root.join("mid.gyre").is_file());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_1920_binary_profile_model_number_no_root_and_no_mkdir() {
    let root = scratch_binary_e2e_dir("1920_prof_no_root");
    let case_dir = root.join("case");
    let out_root = root.join("out");
    fs::create_dir_all(&case_dir).unwrap();

    // 1. With `output_root: None`, both mid-run `do_saves` (star 1
    //    `profile_model_number = 1` + `.mod`/`.photo`/`.gyre`) and termination
    //    `do_saves` (star 2 `profile_model_number = 2` and
    //    `save_model_when_terminate`) resolve relative to `case_dir`. Star 1
    //    sets `write_profiles_flag = true` and writes `LOGS1/profile1.data`;
    //    star 2 sets `write_profiles_flag = false` at step 2 so only its
    //    `.mod` writes.
    let mut s1 = load_binary_test_star(1.5);
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.log_directory = String::from("LOGS1");
        ctl_mut.output.profile_interval = 0;
    }).unwrap();
    s1.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pulse_data_format = String::from("GYRE");
        ctl_mut.profile_model_number = 1;
        ctl_mut.save_model_number = 1;
        ctl_mut.save_model_filename = String::from("mid_no_root.mod");
        ctl_mut.save_photo_number = 1;
        ctl_mut.save_photo_filename = String::from("mid_no_root.photo");
        ctl_mut.save_pulse_data_for_model_number = 1;
        ctl_mut.save_pulse_data_filename = String::from("mid_no_root.gyre");
    }).unwrap();

    let mut s2 = load_binary_test_star(1.0);
    s2.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_model_number = Some(2);
        ctl_mut.output.write_profiles_flag = false;
        ctl_mut.output.log_directory = String::from("LOGS2");
    }).unwrap();
    s2.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.profile_model_number = 2;
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("term_s2.mod");
    }).unwrap();

    let mut bin_nr = BinarySystem::new_two_stars(s1, s2, 5.0, 0.0);
    let mut extras_nr = CaptureBinaryAfterEvolveExtras::default();
    let (rep_nr, saved_nr, _, _, _) = run_binary_evolve_session(
        &case_dir,
        "test_1920_nr_prof",
        &mut bin_nr,
        BinaryStepValues::default(),
        None,
        false,
        None,
        0,
        None,
        BinaryLogsOptions::default(),
        &mut extras_nr,
        Instant::now(),
    )
    .expect("no-root profile_model_number run");
    assert_eq!(rep_nr.termination_code, "max_model_number");
    assert_eq!(rep_nr.total_steps, 2);
    assert!(saved_nr.is_none());
    assert!(case_dir.join("mid_no_root.mod").is_file());
    assert!(case_dir.join("mid_no_root.photo").is_file());
    assert!(case_dir.join("mid_no_root.gyre").is_file());
    assert!(case_dir.join("term_s2.mod").is_file());
    assert!(case_dir.join("LOGS1").join("profile1.data").is_file());
    let idx1 = spyres_star::read_profiles_index_file(
        &case_dir.join("LOGS1").join("profiles.index"),
    )
    .expect("read LOGS1/profiles.index");
    assert_eq!(idx1.entries.len(), 1);
    assert_eq!(idx1.entries[0].model_number, 1);
    assert_eq!(idx1.entries[0].priority, 3);
    assert!(!case_dir.join("LOGS2").exists());
    assert_eq!(
        bin_nr
            .star_ref(2)
            .unwrap()
            .aux
            .step_hist
            .save_profiles_model_priority,
        3
    );

    // 2. Termination `profile_model_number` with `write_profiles_flag = true`
    //    under `output_root` writes `LOGS/profile1.data` and `profiles.index`.
    let mut s_term_prof = load_binary_test_star(1.5);
    s_term_prof.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_model_number = Some(1);
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.log_directory = String::from("LOGS_TERM");
        ctl_mut.output.profile_interval = 0;
    }).unwrap();
    s_term_prof.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.profile_model_number = 1;
    }).unwrap();
    let mut bin_tp =
        BinarySystem::new_point_mass(s_term_prof, 1.4, 5.0, 0.0, false, 0.0);
    let mut extras_tp = CaptureBinaryAfterEvolveExtras::default();
    let _ = run_binary_evolve_session(
        &case_dir,
        "test_1920_term_prof",
        &mut bin_tp,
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
        &mut extras_tp,
        Instant::now(),
    )
    .expect("termination profile_model_number run");
    assert!(out_root.join("LOGS_TERM").join("profile1.data").is_file());
    let idx_t = spyres_star::read_profiles_index_file(
        &out_root.join("LOGS_TERM").join("profiles.index"),
    )
    .expect("read LOGS_TERM/profiles.index");
    assert_eq!(idx_t.entries.len(), 1);
    assert_eq!(idx_t.entries[0].model_number, 1);
    assert_eq!(idx_t.entries[0].priority, 3);

    // 3. `do_star_saves` fails rather than creating missing subdirectories
    //    inside `save_model_filename`, `save_photo_filename`, or
    //    `save_pulse_data_filename`.
    let mut s_mod_sub = load_binary_test_star(1.5);
    s_mod_sub.model_number = 1;
    s_mod_sub.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_number = 1;
        ctl_mut.save_model_filename = String::from("missing_mod_dir/end.mod");
    }).unwrap();
    let ctx_empty =
        spyres_star::io::photo_mesa_build::MesaPhotoContext::default();
    assert!(
        do_star_saves(&mut s_mod_sub, &case_dir, &out_root, &ctx_empty)
            .is_err()
    );
    assert!(!out_root.join("missing_mod_dir").exists());

    let mut s_photo_sub = load_binary_test_star(1.5);
    s_photo_sub.model_number = 1;
    s_photo_sub.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_photo_number = 1;
        ctl_mut.save_photo_filename =
            String::from("missing_photo_dir/end.photo");
    }).unwrap();
    assert!(
        do_star_saves(&mut s_photo_sub, &case_dir, &case_dir, &ctx_empty)
            .is_err()
    );
    assert!(!case_dir.join("missing_photo_dir").exists());

    let mut s_pulse_sub = load_binary_test_star(1.5);
    s_pulse_sub.model_number = 1;
    s_pulse_sub.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pulse_data_format = String::from("GYRE");
        ctl_mut.save_pulse_data_for_model_number = 1;
        ctl_mut.save_pulse_data_filename =
            String::from("missing_pulse_dir/end.gyre");
    }).unwrap();
    assert!(
        do_star_saves(&mut s_pulse_sub, &case_dir, &case_dir, &ctx_empty)
            .is_err()
    );
    assert!(!case_dir.join("missing_pulse_dir").exists());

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
    s1.aux.step_hist.result_reason =
        spyres_star::state::aux_hooks::ResultReason::Normal;
    s1.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_when_terminate = true;
        ctl_mut.save_model_filename = String::from("should_not_exist.mod");
    }).unwrap();
    let mut bin = BinarySystem::new_point_mass(s1, 1.4, 2.0, 0.0, false, 0.0);
    bin.override_control(
        "binary_job",
        "history_interval",
        None,
        &spyres_schema::provenance::ProvenanceValue::Int(1),
        "test:step_e2e",
        "emit every history step",
    )
    .unwrap();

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
