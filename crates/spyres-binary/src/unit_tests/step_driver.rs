// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `step/driver.rs`.

use crate::step::extras::{BinaryExtras, BinaryExtrasAction};
use crate::system::system::BinarySystem;
use spyres_star::StarError;

use crate::inlist::controls::BinaryInlistControls;
use crate::system::rlof::eval_scheme_explicit_mdot_with_steps;
use spyres_const::{MSUN, SECYER};
use spyres_star::{load_zams_model, StarControls, StarJobControls};

#[test]
fn test_implicit_redo_preserves_change_factor_and_retry_resets_it() {
    // Updated per `#619` Item 6 (`run_binary_support.f90:585-603`):
    // previously an extras `Redo` at `try_idx == max_tries + 1 = 2`
    // converted early to an outer `Retry` (`seen_cf = [1.25, 1.75, 1.25]`,
    // `num_retries == 1`). Upstream `step_loop` executes `prepare_to_redo`,
    // preserving `change_factor = 1.75` and only triggering `retry` on
    // explicit `Retry` or unconverged `ExceededMaxTries`.
    struct RedoProbeExtras {
        calls: usize,
        seen_cf: Vec<f64>,
        seen_models: Vec<usize>,
    }

    impl BinaryExtras for RedoProbeExtras {
        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.calls += 1;
            self.seen_cf.push(bin.change_factor);
            self.seen_models.push(bin.model_number);
            match self.calls {
                1 => {
                    // Mid-trial change_factor update must survive redos.
                    bin.change_factor = 1.75;
                    BinaryExtrasAction::Redo
                }
                2 => {
                    // Try 2 (try_idx == max_tries + 1) detached Redo must
                    // stay in `step_loop` as a redo with preserved cf=1.75.
                    BinaryExtrasAction::Redo
                }
                3 => {
                    // Explicit Retry from extras must rewind `trial_snap`
                    // back to `initial_change_factor = 1.25`.
                    BinaryExtrasAction::Retry
                }
                _ => BinaryExtrasAction::KeepGoing,
            }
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
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 1,
        initial_change_factor: 1.25,
        max_change_factor: 2.0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary");
    let mut extras = RedoProbeExtras {
        calls: 0,
        seen_cf: Vec::new(),
        seen_models: Vec::new(),
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("step succeeds after redos then outer retry");
    assert_eq!(extras.calls, 4);
    assert_eq!(extras.seen_models, vec![1, 1, 1, 1]);
    // Try 1: 1.25; Try 2: 1.75; Try 3 (>max_tries): 1.75; Retry: 1.25.
    assert!((extras.seen_cf[0] - 1.25).abs() < 1.0e-12);
    assert!((extras.seen_cf[1] - 1.75).abs() < 1.0e-12);
    assert!((extras.seen_cf[2] - 1.75).abs() < 1.0e-12);
    assert!((extras.seen_cf[3] - 1.25).abs() < 1.0e-12);
    assert_eq!(sys.model_number, 1);
    assert_eq!(sys.counters.num_retries, 1);
}

#[test]
fn test_redo_trial_runs_binary_pick_and_keeps_varcontrol_and_ignore_reset() {
    // `run_binary_support.f90:540-544`: the binary timestep also runs on
    // `redo`. `binary_prepare_to_redo` restores `max_timestep` but not
    // the stars' `varcontrol_target` or `ignore_hard_limits_this_step`.
    struct Probe {
        seen: Vec<(f64, bool, f64)>,
    }
    impl BinaryExtras for Probe {
        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.seen.push((
                bin.donor.controls.varcontrol_target,
                bin.ignore_hard_limits_this_step,
                bin.max_timestep_sec,
            ));
            if self.seen.len() == 1 {
                BinaryExtrasAction::Redo
            } else {
                BinaryExtrasAction::KeepGoing
            }
        }
    }
    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let vc0 = sys.donor.controls.varcontrol_target;
    assert!(sys.ignore_hard_limits_this_step);
    let mut probe = Probe { seen: Vec::new() };
    let _ = sys
        .try_step_with_extras(SECYER, &mut probe)
        .expect("step succeeds after one redo");
    assert_eq!(probe.seen.len(), 2);
    assert_eq!(probe.seen[0], (vc0, true, 1.0e99));
    // The redo trial starts with the pick's varcontrol and ignore reset,
    // and with max_timestep restored.
    assert_eq!(probe.seen[1], (3.0e-3, false, 1.0e99));
    // The accepted trial's pick stores a new limit (larger than 1e99 on
    // the first model, where every relative change is zero).
    assert_ne!(sys.max_timestep_sec, 1.0e99);
}

/// Each star's `star_evolve_step_part1` runs `set_qs`, `set_m_and_dm` and
/// `set_dm_bar` from the current `dq` and `xmstar`
/// (`star/private/evolve.f90:335-338`,
/// `binary/private/run_binary_support.f90:455-456`) before
/// `prepare_for_new_step`'s `rho = dm/dV` reset, which the binary step
/// loop runs for both stars before remeshing them (`#363`). A
/// step after `xmstar` changes between steps therefore matches a step
/// from the same model with `q`, `m`, `dm` and `dm_bar` refreshed first.
#[test]
fn test_binary_step_after_donor_xmstar_change_matches_refreshed_donor() {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.0 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut changed =
        BinarySystem::from_controls_point_mass(donor.clone(), bctrl.clone())
            .expect("detached point-mass binary");
    let mut refreshed = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary");
    // As an `extras_start_step` between steps: grow the envelope at
    // fixed `M_center`, leaving `q`, `m`, `dm` and `dm_bar` stale.
    for sys in [&mut changed, &mut refreshed] {
        sys.donor.xmstar *= 1.0 + 1.0e-4;
        sys.donor.mstar = sys.donor.m_center + sys.donor.xmstar;
    }
    spyres_star::evolve::evolve::do_step_part1_set_qs_m_and_dm(
        &mut refreshed.donor,
    )
    .expect("set_qs");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_ne!(
        bits(&changed.donor.dm),
        bits(&refreshed.donor.dm),
        "dm must start stale"
    );
    let out_changed = changed.try_step(SECYER).expect("step");
    let out_refreshed = refreshed.try_step(SECYER).expect("step");
    assert_eq!(out_changed.0.to_bits(), out_refreshed.0.to_bits());
    assert_eq!(out_changed.1, out_refreshed.1);
    for (a, b) in [
        (&changed.donor.lnd, &refreshed.donor.lnd),
        (&changed.donor.ln_t, &refreshed.donor.ln_t),
        (&changed.donor.ln_r, &refreshed.donor.ln_r),
        (&changed.donor.dm, &refreshed.donor.dm),
    ] {
        assert_eq!(bits(a), bits(b));
    }
}

#[test]
fn test_explicit_mdot_requires_and_reads_cached_photosphere() {
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun donor");
    spyres_star::hydro::vars::set_hydro_vars(&mut s1, false, false)
        .expect("hydro s1");
    let err_mdot = eval_scheme_explicit_mdot_with_steps(
        "Ritter",
        &s1,
        1.4 * MSUN,
        2.0 * spyres_const::RSUN,
        5.0 * spyres_const::RSUN,
        0.0,
        64,
    )
    .expect_err("explicit mdot requires cached photosphere");
    assert!(matches!(err_mdot, StarError::InvalidInput(_)));

    spyres_star::io::report::set_phot_info(&mut s1);
    let cached_s1 = spyres_star::io::report::cached_photosphere_info(&s1)
        .expect("cached s1");
    let mdot_before = eval_scheme_explicit_mdot_with_steps(
        "Ritter",
        &s1,
        1.4 * MSUN,
        0.9 * cached_s1.r_rsun * spyres_const::RSUN,
        5.0 * spyres_const::RSUN,
        0.0,
        64,
    )
    .expect("cached explicit mdot");

    s1.controls.tau_factor = 0.5;
    s1.tau_base = 1.0e99;
    s1.l_center = 16.0 * spyres_const::L_SUN;
    let live_s1 = spyres_star::io::report::eval_photosphere_info(&s1);
    assert_ne!(live_s1.r_rsun.to_bits(), cached_s1.r_rsun.to_bits());
    let mdot_after = eval_scheme_explicit_mdot_with_steps(
        "Ritter",
        &s1,
        1.4 * MSUN,
        0.9 * cached_s1.r_rsun * spyres_const::RSUN,
        5.0 * spyres_const::RSUN,
        0.0,
        64,
    )
    .expect("explicit mdot ignores uncached live photosphere change");
    assert_eq!(mdot_after.to_bits(), mdot_before.to_bits());
}

#[test]
fn test_binary_step2_redo_and_retry_preserve_dt_old_and_model_number() {
    struct Step2GenCheckExtras {
        calls: usize,
        expected_dt_old: f64,
        seen_donor_models: Vec<usize>,
        seen_dt_olds: Vec<u64>,
    }

    impl BinaryExtras for Step2GenCheckExtras {
        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.calls += 1;
            self.seen_donor_models.push(bin.donor.model_number);
            self.seen_dt_olds.push(bin.donor.dt_old.to_bits());
            assert_eq!(bin.donor.model_number, 2);
            assert_eq!(
                bin.donor.dt_old.to_bits(),
                self.expected_dt_old.to_bits(),
                "dt_old must keep step 1 dt across first_try, redo, and retry"
            );
            match self.calls {
                1 => BinaryExtrasAction::Redo,
                2 => BinaryExtrasAction::Retry,
                _ => BinaryExtrasAction::KeepGoing,
            }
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
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 4,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary");
    let dt1 = 1.0e5;
    let _ = sys.try_step(dt1).expect("step 1");
    assert_eq!(sys.donor.model_number, 1);
    assert_eq!(sys.donor.dt.to_bits(), dt1.to_bits());

    let dt2 = 2.0e5;
    let mut extras = Step2GenCheckExtras {
        calls: 0,
        expected_dt_old: dt1,
        seen_donor_models: Vec::new(),
        seen_dt_olds: Vec::new(),
    };
    let _ = sys
        .try_step_with_extras(dt2, &mut extras)
        .expect("step 2 succeeds across redo and outer retry");
    assert_eq!(extras.calls, 3);
    assert_eq!(extras.seen_donor_models, vec![2, 2, 2]);
    assert_eq!(extras.seen_dt_olds, vec![dt1.to_bits(); 3]);
    assert_eq!(sys.donor.model_number, 2);
    assert_eq!(sys.donor.model_number_old, 1);
    assert!(sys.donor.dt > 0.0 && sys.donor.dt < dt2);
    // Upstream sets `dt_old = dt` only in `new_generation` (`star/private/evolve_support.f90:83`),
    // so accepted Step 2 keeps `dt_old == dt1` until Step 3 begins.
    assert_eq!(sys.donor.dt_old.to_bits(), dt1.to_bits());
}

#[test]
fn test_1732_binary_xtra_old_restores_extras_on_redo_and_retry() {
    use crate::system::photo_mesa_build::BinaryXtra;

    struct XtraRollbackProbe {
        xtra0: f64,
        calls: usize,
        seen: Vec<u64>,
    }

    impl BinaryExtras for XtraRollbackProbe {
        fn binary_xtra(&self) -> BinaryXtra {
            let mut out = BinaryXtra::default();
            out.xtra[0] = self.xtra0;
            out
        }

        fn set_binary_xtra(&mut self, xtra: &BinaryXtra) {
            self.xtra0 = xtra.xtra[0];
        }

        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.calls += 1;
            self.seen.push(self.xtra0.to_bits());
            match self.calls {
                2 => BinaryExtrasAction::Redo,
                3 => {
                    self.xtra0 = -7.0;
                    BinaryExtrasAction::Retry
                }
                _ => BinaryExtrasAction::KeepGoing,
            }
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
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 4,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("detached point-mass binary");
    let saved_val = -1.453_382_868_899_793_8e-14_f64;
    let mut extras = XtraRollbackProbe {
        xtra0: saved_val,
        calls: 0,
        seen: Vec::new(),
    };
    let _ = sys
        .try_step_with_extras(1.0e5, &mut extras)
        .expect("step 1");
    assert_eq!(sys.xtra_old.xtra[0].to_bits(), saved_val.to_bits());

    // Simulate `data_for_extra_binary_history_columns` mutating `b% xtra(1)`
    // after `binary_finish_step` stored `xtra_old` (`#1732`).
    let post_hist_val = 9.25e-5_f64;
    extras.xtra0 = post_hist_val;
    let _ = sys
        .try_step_with_extras(2.0e5, &mut extras)
        .expect("step 2 succeeds after redo and retry");
    assert_eq!(
        extras.seen,
        vec![
            saved_val.to_bits(),
            post_hist_val.to_bits(),
            saved_val.to_bits(),
            saved_val.to_bits(),
        ]
    );
    assert_eq!(sys.xtra_old.xtra[0].to_bits(), saved_val.to_bits());
}

#[test]
fn test_1731_finish_step_termination_finalizes_normal_star_and_skips_non_normal(
) {
    struct FinishStepTerminateExtras;

    impl BinaryExtras for FinishStepTerminateExtras {
        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            BinaryExtrasAction::Terminate(String::from(
                "extras_binary_finish_step",
            ))
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let before: usize = sys.donor.aux.step_hist.dt_why_count.iter().sum();
    let _ = sys
        .try_step_with_extras(1.0e5, &mut FinishStepTerminateExtras)
        .expect("terminating step");
    assert_eq!(
        sys.last_termination_reason.as_deref(),
        Some("extras_binary_finish_step")
    );
    let after: usize = sys.donor.aux.step_hist.dt_why_count.iter().sum();
    // Once in `step_loop` (`run_binary_support.f90:556`), once in
    // `terminate_normal_evolve_loop` (`run_binary_support.f90:739-743`,
    // `star/job/run_star_support.f90:781`).
    assert_eq!(after - before, 2);

    // A non-Normal `result_reason` must be skipped by
    // `finalize_terminated_star_steps` (`run_binary_support.f90:739`).
    sys.donor.aux.step_hist.result_reason =
        spyres_star::state::aux_hooks::ResultReason::TimestepLimits;
    let dummy_conv = spyres_star::StarStepConverged {
        solver_report: spyres_star::HenyeySolverReport {
            converged: true,
            iterations: 1,
            residual_norm: 0.0,
            max_residual: 0.0,
            correction_norm: 0.0,
            max_correction: 0.0,
        },
        dt: sys.donor.dt,
        rsp2_e_old: 0.0,
        num_splits: 0,
        num_merges: 0,
    };
    sys.finalize_terminated_star_steps(Some(&dummy_conv), None, 0);
    let after_non_normal: usize =
        sys.donor.aux.step_hist.dt_why_count.iter().sum();
    assert_eq!(after_non_normal, after);
}

#[test]
fn test_1731_terminate_early_finalizes_normal_star_and_skips_non_normal() {
    use spyres_star::state::aux_hooks::ResultReason;

    struct DonorAccretingExtras {
        reason_override: Option<ResultReason>,
    }

    impl BinaryExtras for DonorAccretingExtras {
        fn other_adjust_mdots(
            &mut self,
            bin: &mut BinarySystem,
        ) -> Result<(), StarError> {
            bin.donor.mstar_dot = 1.0e-10;
            if let Some(rr) = self.reason_override {
                bin.donor.aux.step_hist.result_reason = rr;
            }
            Ok(())
        }
    }

    let mut sys_norm =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    sys_norm.controls.use_other_adjust_mdots = true;
    let before_norm: usize =
        sys_norm.donor.aux.step_hist.dt_why_count.iter().sum();
    let _ = sys_norm
        .try_step_with_extras(
            1.0e5,
            &mut DonorAccretingExtras {
                reason_override: None,
            },
        )
        .expect("TerminateEarly donor_accreting");
    assert_eq!(
        sys_norm.last_termination_reason.as_deref(),
        Some("donor_accreting")
    );
    let after_norm: usize =
        sys_norm.donor.aux.step_hist.dt_why_count.iter().sum();
    assert_eq!(after_norm - before_norm, 1);

    let mut sys_non_norm =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    sys_non_norm.controls.use_other_adjust_mdots = true;
    let before_non_norm: usize =
        sys_non_norm.donor.aux.step_hist.dt_why_count.iter().sum();
    let _ = sys_non_norm
        .try_step_with_extras(
            1.0e5,
            &mut DonorAccretingExtras {
                reason_override: Some(ResultReason::TimestepLimits),
            },
        )
        .expect("TerminateEarly donor_accreting non-Normal");
    assert_eq!(
        sys_non_norm.last_termination_reason.as_deref(),
        Some("donor_accreting")
    );
    let after_non_norm: usize =
        sys_non_norm.donor.aux.step_hist.dt_why_count.iter().sum();
    assert_eq!(after_non_norm, before_non_norm);
}

#[test]
fn test_1731_two_star_part2_does_not_short_circuit_pass2_on_pass1_retry() {
    use crate::BinaryCompanion;

    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.0 Msun s1");
    let mut s2 = load_zams_model(
        StarControls {
            initial_mass: 1.4,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.4 Msun s2");
    spyres_star::io::report::set_phot_info(&mut s1);
    spyres_star::io::report::set_phot_info(&mut s2);
    // Force pass 1 (donor = star 1) to reject immediately in `part2` while
    // `max_number_retries = 0` halts cleanly after that single trial.
    s1.controls.hydro_mtx_max_allowed_logt = 1.0;
    s1.controls.max_number_retries = 0;

    let bctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.0,
        m2_msun: 1.4,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 0,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys =
        BinarySystem::from_controls_two_stars(s1, s2, bctrl).expect("two-star");
    let err = sys
        .try_step(SECYER)
        .expect_err("donor pass-1 retry exhausts max_number_retries=0");
    assert!(matches!(
        err,
        StarError::Terminated { ref reason, .. }
            if reason == "max_number_retries"
    ));
    let BinaryCompanion::Star(ref acc) = sys.companion else {
        panic!("expected stellar companion");
    };
    // `binary/private/run_binary_support.f90:480-505`: pass 2 still ran on the
    // companion even though pass 1 returned `retry`, advancing its run tallies.
    assert_eq!(acc.total_num_solver_calls, 1);
    assert_eq!(acc.run_counters.total_num_solver_calls_converged, 1);
    assert_eq!(acc.aux.step_hist.total_steps_finished, 1);
}
