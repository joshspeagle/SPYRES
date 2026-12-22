// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `step/retry_timestep.rs`.

use crate::step::timestep::{
    binary_pick_next_timestep, BinaryTimestepControls, B_TLIM_COMP,
};
use crate::step::trial::TrialDecision;
use crate::system::system::BinarySystem;
use spyres_const::SECYER;
use spyres_star::StarError;

use crate::inlist::controls::BinaryInlistControls;
use crate::step::timestep::B_TLIM_ROCHE;
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_eval_star_stopping_limits_propagates_redo_retry_terminate_and_err() {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.5,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.5 Msun donor");
    spyres_star::do_report_summaries(&mut donor).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut donor);
    donor.dt = 1.0e3 * SECYER;
    donor.dt_next = donor.dt;
    let bctrl = BinaryInlistControls {
        m1_msun: 1.5,
        m2_msun: 1.0,
        initial_period_in_days: 5.0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached binary");

    // 1. KeepGoing; with star 2 a point mass, upstream `s` is star 1.
    let mut s_star = 0_usize;
    let mut latched =
        [crate::step::retry_timestep::StarLatchedReportFlags::default(); 2];
    let (dec, dt_opt, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star, &mut latched)
        .expect("default keep_going");
    assert_eq!(dec, TrialDecision::KeepGoing);
    assert!(dt_opt.is_none());
    assert_eq!(s_star, 1);

    // 2. Redo (target-hitting `when_to_stop_atol` on `max_age`)
    sys.donor.star_age = 100.0;
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_age = 50.0;
        ctl_mut.ts_stop.when_to_stop_atol = 1.0;
        ctl_mut.ts_stop.when_to_stop_rtol = 0.0;
    }).unwrap();
    let dt_before = sys.donor.dt;
    let (dec_redo, dt_redo, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star, &mut latched)
        .expect("target redo");
    assert_eq!(dec_redo, TrialDecision::Redo);
    assert_eq!(dt_redo, Some(0.5 * dt_before));
    // `compare_to_target` halves the star's `s% dt` in place
    // (`star/private/do_one_utils.f90:1437`).
    assert_eq!(sys.donor.dt, 0.5 * dt_before);

    // 3. Terminate (within tolerance)
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.when_to_stop_atol = 100.0;
    }).unwrap();
    let (dec_term, dt_term, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star, &mut latched)
        .expect("target terminate");
    assert_eq!(dec_term, TrialDecision::Terminate(String::from("max_age")));
    assert!(dt_term.is_none());
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_age = -1.0;
    }).unwrap();

    // 4. Retry (`retry_for_v_above_clight`)
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = true;
        ctl_mut.ts_stop.retry_for_v_above_clight = true;
    }).unwrap();
    sys.donor.v[0] = 1.1 * spyres_const::CLIGHT;
    let (dec_retry, _, _) = sys
        .eval_star_stopping_limits([false, false], &mut s_star, &mut latched)
        .expect("v > c retry");
    assert_eq!(dec_retry, TrialDecision::Retry);
    sys.donor.v[0] = 0.0;
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = false;
    }).unwrap();

    // 5. Fatal Err (`#264` `peak_burn_vconv_div_cs > 0.75 * limit`)
    let k_pk = sys.donor.nz - 2;
    sys.donor.eps_nuc.fill(0.0);
    sys.donor.eps_nuc[k_pk] = 1.0e10;
    sys.donor.conv_vel[k_pk] = 0.8 * sys.donor.csound[k_pk];
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.peak_burn_vconv_div_cs_limit = 1.0;
    }).unwrap();
    let err = sys
        .eval_star_stopping_limits([false, false], &mut s_star, &mut latched)
        .expect_err("#264 fatal error must propagate");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

pub(crate) fn point_mass_test_system(max_tries: i64) -> BinarySystem {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.0 Msun ZAMS");
    spyres_star::do_report_summaries(&mut donor).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        max_tries_to_achieve: max_tries,
        terminate_if_initial_overflow: false,
        varcontrol_ms: 3.0e-3,
        ..BinaryInlistControls::default()
    };
    BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary")
}

#[test]
fn test_binary_pick_sets_max_timestep_varcontrol_and_clears_ignore_flag() {
    let mut sys = point_mass_test_system(0);
    sys.ignore_hard_limits_this_step = true;
    let vc0 = sys.donor.controls.varcontrol_target;
    assert!((vc0 - 3.0e-3).abs() > 0.0, "inlist value differs");
    let ctrl = BinaryTimestepControls {
        max_timestep_sec: 10.0 * SECYER,
        ignore_hard_limits_this_step: true,
        ..BinaryTimestepControls::default()
    };
    sys.max_timestep_sec = ctrl.max_timestep_sec;
    let want = binary_pick_next_timestep(&ctrl).expect("finite limits");
    let dec = sys.pick_binary_timestep(&ctrl).expect("pick");
    assert_eq!(dec, TrialDecision::KeepGoing);
    assert_eq!(sys.max_timestep_sec.to_bits(), want.0.to_bits());
    assert_eq!(sys.dt_why_reason, want.1);
    // `binary_timestep.f90:306-309`: detached, donor on the main sequence.
    assert_eq!(sys.donor.controls.varcontrol_target, 3.0e-3);
    assert!(!sys.ignore_hard_limits_this_step);
}

#[test]
fn test_binary_pick_hard_limit_returns_retry_before_any_state_change() {
    let mut sys = point_mass_test_system(0);
    sys.override_control(
        "binary_controls",
        "fj_hard",
        None,
        &spyres_schema::provenance::ProvenanceValue::float(0.01),
        "test:step_retry_timestep",
        "trigger fj_hard retry",
    )
    .unwrap();
    sys.ignore_hard_limits_this_step = false;
    sys.max_timestep_sec = 7.0;
    let vc0 = sys.donor.controls.varcontrol_target;
    let ctrl = BinaryTimestepControls {
        angular_momentum_j: 0.9e52,
        angular_momentum_j_old: 1.0e52,
        fj: 0.001,
        ..BinaryTimestepControls::default()
    };
    let dec = sys.pick_binary_timestep(&ctrl).expect("pick");
    assert_eq!(dec, TrialDecision::Retry);
    assert!(sys.have_to_reduce_timestep_due_to_j);
    assert_eq!(sys.max_timestep_sec, 7.0);
    assert_eq!(sys.donor.controls.varcontrol_target, vc0);
    assert_eq!(sys.counters.num_hard_limit_retries, 1);
}

#[test]
fn test_set_star_timesteps_caps_dt_next_and_marks_tlim_binary() {
    let mut sys = point_mass_test_system(0);
    sys.donor.dt_next = 100.0;
    sys.donor.why_tlim_neg_x = true;
    sys.max_timestep_sec = 40.0;
    sys.dt_why_reason = B_TLIM_ROCHE;
    sys.set_star_timesteps();
    assert_eq!(sys.donor.dt_next, 40.0);
    assert!(!sys.donor.why_tlim_neg_x);
    assert_eq!(sys.dt_why_reason, B_TLIM_ROCHE);

    sys.donor.why_tlim_neg_x = true;
    sys.max_timestep_sec = 50.0;
    sys.set_star_timesteps();
    assert_eq!(sys.donor.dt_next, 40.0);
    assert!(sys.donor.why_tlim_neg_x);
    assert_eq!(sys.dt_why_reason, B_TLIM_COMP);
}

#[test]
fn test_850_1048_eval_star_stopping_limits_checks_star1_first_and_latches_logs()
{
    use crate::step::retry_timestep::StarLatchedReportFlags;
    use crate::step::trial::TrialDecision;
    use crate::{BinaryCompanion, BinaryInlistControls, BinarySystem};
    use spyres_const::SECYER;
    use spyres_star::{
        io::report::set_phot_info, load_zams_model, StarControls,
        StarJobControls,
    };

    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS s1");
    let mut s2 = load_zams_model(
        StarControls {
            initial_mass: 1.4,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS s2");
    spyres_star::do_report_summaries(&mut s1).expect("do_report_summaries s1");
    spyres_star::do_report_summaries(&mut s2).expect("do_report_summaries s2");
    set_phot_info(&mut s1);
    set_phot_info(&mut s2);

    // Off-cadence history/profile cadence (`10`) + `retry_for_v_above_clight`
    // so star 1 fails `Retry` cleanly when checked before star 2.
    s1.model_number = 2;
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.history_interval = 10;
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.profile_interval = 10;
    }).unwrap();
    s1.dt = 10.0 * SECYER;

    s2.model_number = 2;
    s2.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.history_interval = 10;
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.profile_interval = 10;
    }).unwrap();
    s2.dt = 10.0 * SECYER;

    let bctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.0,
        m2_msun: 1.4,
        initial_period_in_days: 5.0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys =
        BinarySystem::from_controls_two_stars(s1, s2, bctrl).expect("two-star");
    // Star 2 is the donor; star 1 is the accretor.
    sys.swap_donor_and_accretor().expect("star 2 becomes donor");
    assert_eq!(sys.donor_i, 2);

    // Seed `v > clight` on BOTH star 1 (`companion` when `donor_i == 2`) and
    // star 2 (`donor`) AFTER `from_controls_two_stars`, proving star 1 stops
    // first (`stale_s_star == 1`) and star 2 is never checked/latched.
    if let BinaryCompanion::Star(ref mut acc) = sys.companion {
        acc.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.v_flag = true;
            ctl_mut.ts_stop.retry_for_v_above_clight = true;
        }).unwrap();
        acc.v[0] = 1.1 * spyres_const::CLIGHT;
    }
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.v_flag = true;
        ctl_mut.ts_stop.retry_for_v_above_clight = true;
    }).unwrap();
    sys.donor.v[0] = 1.1 * spyres_const::CLIGHT;

    let mut stale_s_star = 0_usize;
    let mut latched = [StarLatchedReportFlags::default(); 2];
    let (dec, _dt_req, _lim) = sys
        .eval_star_stopping_limits(
            [false, false],
            &mut stale_s_star,
            &mut latched,
        )
        .expect("eval_star_stopping_limits");
    assert_eq!(dec, TrialDecision::Retry);
    // `#850` item 1: star 1 checked before star 2 even though `donor_i == 2`.
    assert_eq!(stale_s_star, 1);
    // `#1048`: star 1 (`idx = 1`) latched history & profiles, while star 2 was skipped.
    assert!(latched[0].need_to_update_history_now);
    assert!(latched[0].need_to_save_profiles_now);
    assert!(!latched[1].need_to_update_history_now);
    assert!(!latched[1].need_to_save_profiles_now);
    if let BinaryCompanion::Star(ref acc) = sys.companion {
        assert!(acc.aux.step_hist.need_to_update_history_now);
        assert!(acc.aux.step_hist.need_to_save_profiles_now);
    } else {
        panic!("expected stellar companion");
    }
}

#[test]
fn test_twins_accretor_overflow_termination_and_apply_binary_photo_controls() {
    use crate::system::init::apply_binary_controls_to_star;
    use crate::{BinaryInlistControls, BinarySystem};
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.photo_interval = 5;
    }).unwrap();
    s1.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_photo_when_terminate = true;
    }).unwrap();
    apply_binary_controls_to_star(&mut s1, 4);
    assert_eq!(s1.controls.output.photo_interval, -1);
    assert!(!s1.job.save_photo_when_terminate);
    assert_eq!(s1.controls.output.photo_digits, 4);

    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 1.0,
        initial_period_in_days: 5.0,
        terminate_if_initial_overflow: false,
        accretor_overflow_terminate: 0.0,
        ..BinaryInlistControls::default()
    };
    let mut sys =
        BinarySystem::from_controls_point_mass(s1, bctrl).expect("PM bin");
    sys.rl_relative_gap[1] = 0.01;
    // Point mass without `model_twins_flag` skips `accretor_overflow_terminate`.
    assert!(sys.eval_binary_overflow_termination().is_none());
    // With `model_twins_flag = true` (`binary_evolve.f90`), `point_mass_i == 2`
    // checks accretor overflow termination.
    sys.set_model_twins_flag(true).expect("twins flag");
    assert_eq!(
        sys.eval_binary_overflow_termination().as_deref(),
        Some("accretor_overflow_terminate")
    );
}

#[test]
fn test_1449_profile_interval_does_not_leak_need_to_save_profiles_to_model_51()
{
    use crate::step::extras::DefaultBinaryExtras;
    use crate::step::retry_timestep::StarLatchedReportFlags;
    use crate::BinaryLogsWriter;
    use spyres_star::{io::report::set_phot_info, read_mesa_log_file};
    use std::path::PathBuf;

    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("spyres_1449_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.0 Msun ZAMS");
    set_phot_info(&mut donor);
    donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_wind = false;
        ctl_mut.output.log_directory = String::from("LOGS1");
        ctl_mut.output.history_interval = 10;
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.profile_interval = 50;
    }).unwrap();
    donor.dt = 10.0 * SECYER;
    donor.dt_next = 10.0 * SECYER;

    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        history_interval: 10,
        append_to_star_history: false,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary");
    sys.model_number = 49;
    sys.doing_first_model_of_run = false;
    sys.donor.model_number = 49;
    sys.donor.doing_first_model_of_run = false;

    let tmp = ScratchDir::new("mod51");
    let mut writer =
        BinaryLogsWriter::for_run(&sys, &tmp.0, &tmp.0, None, None, true)
            .expect("BinaryLogsWriter");

    // Model 50 hits `profile_interval = 50` and `history_interval = 10`.
    let (dt50, _) = sys
        .try_step_with_extras(10.0 * SECYER, &mut DefaultBinaryExtras)
        .expect("step 50");
    assert_eq!(sys.donor.model_number, 50);
    assert!(sys.donor.aux.step_hist.need_to_update_history_now);
    assert!(sys.donor.aux.step_hist.need_to_save_profiles_now);
    writer
        .record_step(&mut sys, [false, false], false)
        .expect("record step 50");
    assert!(
        !sys.donor.aux.step_hist.need_to_save_profiles_now,
        "finish_step writer must clear need_to_save_profiles_now"
    );
    assert!(
        !sys.donor.aux.step_hist.need_to_update_history_now,
        "finish_step writer must clear need_to_update_history_now"
    );

    // Step 51 must start with clean report flags and emit no spurious row.
    let (dt51, _) = sys
        .try_step_with_extras(dt50, &mut DefaultBinaryExtras)
        .expect("step 51");
    assert_eq!(sys.donor.model_number, 51);
    assert!(!sys.donor.aux.step_hist.need_to_save_profiles_now);
    assert!(!sys.donor.aux.step_hist.need_to_update_history_now);
    writer
        .record_step(&mut sys, [false, false], false)
        .expect("record step 51");

    // Even if `need_to_save_profiles_now` / `need_to_update_history_now` are
    // pre-set on `star` before `try_step_with_extras`, `for_new_step` clears
    // stale prior-step flags on step 52.
    sys.donor.aux.step_hist.need_to_save_profiles_now = true;
    sys.donor.aux.step_hist.need_to_update_history_now = true;
    let _ = sys
        .try_step_with_extras(dt51, &mut DefaultBinaryExtras)
        .expect("step 52");
    assert_eq!(sys.donor.model_number, 52);
    assert!(!sys.donor.aux.step_hist.need_to_save_profiles_now);
    assert!(!sys.donor.aux.step_hist.need_to_update_history_now);
    writer
        .record_step(&mut sys, [false, false], false)
        .expect("record step 52");

    let s1_hist = read_mesa_log_file(&tmp.0.join("LOGS1").join("history.data"))
        .expect("LOGS1/history.data");
    assert_eq!(s1_hist.column("model_number"), Some(&[50.0][..]));

    // Meanwhile, `merge_from_star` preserves flags raised in-step (`part1`/`part2`)
    // plus `#1048` latching across `Redo`/`Retry` tries.
    sys.donor.aux.step_hist.need_to_save_profiles_now = true;
    sys.donor.aux.step_hist.save_profiles_model_priority = 2;
    let mut flags = StarLatchedReportFlags::for_new_step(&sys.donor);
    assert!(!flags.need_to_save_profiles_now);
    assert!(!flags.need_to_update_history_now);
    assert_eq!(flags.save_profiles_model_priority, 1);
    flags.merge_from_star(&sys.donor);
    assert!(flags.need_to_save_profiles_now);
    assert_eq!(flags.save_profiles_model_priority, 2);

    // Confirm off-cadence `Redo` limit still latches flags end-to-end (`#1048`).
    {
        let val_rhs = sys.donor.star_age + 1.0e-6;
        sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.max_age = val_rhs;
        }).unwrap();
    }
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.when_to_stop_atol = 1.0;
        ctl_mut.ts_stop.when_to_stop_rtol = 0.0;
    }).unwrap();
    let _ = sys
        .try_step_with_extras(dt51, &mut DefaultBinaryExtras)
        .expect("off-cadence redo step 53");
    assert_eq!(sys.donor.model_number, 53);
    assert!(sys.donor.aux.step_hist.need_to_update_history_now);
    assert!(sys.donor.aux.step_hist.need_to_save_profiles_now);
}

#[test]
fn test_1733_append_to_star_history_does_not_mark_binary_values_evaluated_until_bin_due(
) {
    use crate::BinaryLogsWriter;
    use spyres_star::{io::report::set_phot_info, read_mesa_log_file};
    use std::path::PathBuf;

    struct ScratchDir(PathBuf);
    impl ScratchDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("spyres_1733_{tag}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.0 Msun ZAMS");
    set_phot_info(&mut donor);
    donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.log_directory = String::from("LOGS1");
        ctl_mut.output.history_interval = 5;
    }).unwrap();
    donor.dt = 10.0 * SECYER;
    donor.dt_next = 10.0 * SECYER;

    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        history_interval: 5,
        append_to_star_history: true,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary");
    sys.model_number = 1;
    sys.donor.model_number = 1;

    let tmp = ScratchDir::new("pgbinary_eval");
    let mut writer =
        BinaryLogsWriter::for_run(&sys, &tmp.0, &tmp.0, None, None, true)
            .expect("BinaryLogsWriter");

    // Model 1 (`history_interval = 5`, `star_is_first = [true, false]`):
    // `append_to_star_history` evaluates binary columns for `LOGS1/history.data`
    // (`binary/private/binary_history.f90:56-90`) without marking binary
    // history evaluated (`pgbinary.dat` skips model 1, `#1733`).
    sys.donor.aux.step_hist.need_to_update_history_now = true;
    writer
        .record_step(&mut sys, [true, false], false)
        .expect("record step 1");
    assert!(
        !writer.binary_history_values_evaluated(),
        "append_to_star_history alone must not set binary_values_evaluated"
    );
    let s1_hist = read_mesa_log_file(&tmp.0.join("LOGS1").join("history.data"))
        .expect("LOGS1/history.data");
    assert_eq!(s1_hist.column("model_number"), Some(&[1.0][..]));
    assert!(
        s1_hist.column("binary_separation").is_some(),
        "binary columns still append to component history"
    );

    // Model 5 (`bin_due = true`): `write_binary_history_info` runs and marks
    // binary history values evaluated.
    sys.model_number = 5;
    sys.donor.model_number = 5;
    writer
        .record_step(&mut sys, [false, false], false)
        .expect("record step 5");
    assert!(writer.binary_history_values_evaluated());
}

#[test]
fn test_photo_restart_old_ts_overrides_timestep_old_values_and_clears_on_finish()
{
    use crate::step::extras::DefaultBinaryExtras;
    use crate::system::system::BinaryPhotoOldTimestep;

    let mut sys = point_mass_test_system(0);
    sys.donor_i = 2;
    sys.photo_restart_old_ts = Some(BinaryPhotoOldTimestep {
        angular_momentum_j_old: 1.25e52,
        separation_old: 3.5e11,
        eccentricity_old: 0.12,
        rl_relative_gap_old_by_star: [-0.2, -0.4],
        m_old_by_star: [1.1, 2.2],
    });
    let (m_old, j_old, a_old, e_old, gap_old) =
        sys.timestep_old_values([9.0, 8.0], 9.9e52, 9.9e11, 0.99, [-0.9, -0.8]);
    assert_eq!(m_old, [2.2, 1.1]);
    assert_eq!(j_old, 1.25e52);
    assert_eq!(a_old, 3.5e11);
    assert_eq!(e_old, 0.12);
    assert_eq!(gap_old, [-0.4, -0.2]);

    // Non-terminating finish_accepted_step mimics binary_finish_step and clears it.
    let mut extras = DefaultBinaryExtras;
    let _ = sys
        .finish_accepted_step(0.0, &mut extras)
        .expect("finish_accepted_step");
    assert!(sys.photo_restart_old_ts.is_none());

    let fallback =
        sys.timestep_old_values([9.0, 8.0], 9.9e52, 9.9e11, 0.99, [-0.9, -0.8]);
    assert_eq!(fallback, ([9.0, 8.0], 9.9e52, 9.9e11, 0.99, [-0.9, -0.8]));
}
