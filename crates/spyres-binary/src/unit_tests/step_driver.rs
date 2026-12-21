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

    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 0.5;
    }).unwrap();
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
    sys_norm
        .override_control(
            "binary_controls",
            "use_other_adjust_mdots",
            None,
            &spyres_schema::provenance::ProvenanceValue::Bool(true),
            "test:step_driver",
            "enable adjust mdots hook",
        )
        .unwrap();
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
    sys_non_norm
        .override_control(
            "binary_controls",
            "use_other_adjust_mdots",
            None,
            &spyres_schema::provenance::ProvenanceValue::Bool(true),
            "test:step_driver",
            "enable adjust mdots hook",
        )
        .unwrap();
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
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.hydro_mtx_max_allowed_logt = 1.0;
        ctl_mut.max_number_retries = 0;
    }).unwrap();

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

#[test]
fn test_1788_struct_burn_mix_redo_explicit_and_implicit_step_loop() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use spyres_star::inlist::runner::ExtrasDirective;
    use spyres_star::state::aux_hooks::{
        OtherAfterStructBurnMix, OtherAfterStructBurnMixHandle,
        OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
    };

    struct RedoOnceBefore(Arc<AtomicUsize>);
    impl OtherBeforeStructBurnMix for RedoOnceBefore {
        fn call(
            &self,
            _model: &mut spyres_star::StarModel,
            _dt: f64,
        ) -> Result<ExtrasDirective, StarError> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(ExtrasDirective::Redo)
            } else {
                Ok(ExtrasDirective::KeepGoing)
            }
        }
    }

    struct RedoOnceAfter(Arc<AtomicUsize>);
    impl OtherAfterStructBurnMix for RedoOnceAfter {
        fn call(
            &self,
            _model: &mut spyres_star::StarModel,
            _dt: f64,
        ) -> Result<ExtrasDirective, StarError> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(ExtrasDirective::Redo)
            } else {
                Ok(ExtrasDirective::KeepGoing)
            }
        }
    }

    struct ExplicitLoopProbe {
        other_rlo_calls: usize,
        seen: Vec<(usize, f64, bool, f64, bool)>,
    }
    impl BinaryExtras for ExplicitLoopProbe {
        fn other_rlo_mdot(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<f64, StarError> {
            self.other_rlo_calls += 1;
            Ok(0.0)
        }

        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.seen.push((
                bin.model_number,
                bin.donor.controls.varcontrol_target,
                bin.ignore_hard_limits_this_step,
                bin.max_timestep_sec,
                bin.donor.aux.struct_burn_mix_redo,
            ));
            BinaryExtrasAction::KeepGoing
        }
    }

    struct ImplicitLoopProbe {
        obj_calls: usize,
        check_models: Vec<usize>,
    }
    impl BinaryExtras for ImplicitLoopProbe {
        fn other_implicit_function_to_solve(
            &mut self,
            _bin: &mut BinarySystem,
            function_to_solve: &mut f64,
            use_sum: &mut bool,
            detached: &mut bool,
        ) -> Result<(), StarError> {
            self.obj_calls += 1;
            *use_sum = false;
            *detached = false;
            // Call 1 (`num_tries = 1 <= max_tries`): unconverged -> `Redo`.
            // Call 2 (`num_tries = 2`): converged -> `KeepGoing`.
            *function_to_solve = if self.obj_calls == 1 { 1.0 } else { 0.0 };
            Ok(())
        }

        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.check_models.push(bin.model_number);
            BinaryExtrasAction::KeepGoing
        }
    }

    // Explicit mode: `other_before_struct_burn_mix` returns `Redo` on try 1.
    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let vc0 = sys.donor.controls.varcontrol_target;
    let dt_why_before: usize =
        sys.donor.aux.step_hist.dt_why_count.iter().sum();
    let before_calls = Arc::new(AtomicUsize::new(0));
    sys.override_control(
        "binary_controls",
        "use_other_rlo_mdot",
        None,
        &spyres_schema::provenance::ProvenanceValue::Bool(true),
        "test:step_driver",
        "use explicit rlo hook",
    )
    .unwrap();
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    sys.donor.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(RedoOnceBefore(
            Arc::clone(&before_calls),
        )));
    let mut exp_probe = ExplicitLoopProbe {
        other_rlo_calls: 0,
        seen: Vec::new(),
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut exp_probe)
        .expect("explicit step succeeds after struct_burn_mix_redo");
    assert_eq!(before_calls.load(Ordering::SeqCst), 2);
    assert_eq!(exp_probe.other_rlo_calls, 1);
    assert_eq!(exp_probe.seen.len(), 2);
    // Try 1 (`Redo`): `binary_evolve_step` skipped (`model_number == 0`),
    // `binary_check_model` skipped (`other_rlo_calls == 0`), `check_model`
    // and `binary_pick_next_timestep` still ran.
    assert_eq!(exp_probe.seen[0], (0, vc0, true, 1.0e99, false));
    // Try 2: `binary_pick_next_timestep` reset `ignore_hard_limits_this_step`
    // and updated `varcontrol_target`, while `binary_prepare_to_redo` restored
    // `max_timestep_sec = 1.0e99`.
    assert_eq!(exp_probe.seen[1], (1, 3.0e-3, false, 1.0e99, false));
    assert_eq!(sys.model_number, 1);
    assert_eq!(sys.counters.num_retries, 0);
    let dt_why_after: usize = sys.donor.aux.step_hist.dt_why_count.iter().sum();
    // `star_pick_next_timestep` was skipped on the `Redo` try.
    assert_eq!(dt_why_after - dt_why_before, 1);

    // Implicit mode: `other_after_struct_burn_mix` returns `Redo` on pass 1
    // with `max_tries_to_achieve = 1`, which must NOT advance `rlo_num_tries`.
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
    let after_calls = Arc::new(AtomicUsize::new(0));
    donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_after_struct_burn_mix = true;
    }).unwrap();
    donor.aux.other_after_struct_burn_mix =
        Some(OtherAfterStructBurnMixHandle::new(RedoOnceAfter(
            Arc::clone(&after_calls),
        )));
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 1,
        use_other_implicit_function_to_solve: true,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys_imp = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("implicit point-mass binary");
    sys_imp.mtransfer_rate = -1.0e-12 * MSUN / SECYER;
    let mut imp_probe = ImplicitLoopProbe {
        obj_calls: 0,
        check_models: Vec::new(),
    };
    let _ = sys_imp
        .try_step_with_extras(SECYER, &mut imp_probe)
        .expect("implicit step succeeds without burning rlo_num_tries");
    assert_eq!(after_calls.load(Ordering::SeqCst), 3);
    assert_eq!(imp_probe.obj_calls, 2);
    // Pass 1 (`part2` Redo -> model 0), Pass 2 (`rlo_num_tries = 1` -> model 1),
    // Pass 3 (`rlo_num_tries = 2` -> model 1).
    assert_eq!(imp_probe.check_models, vec![0, 1, 1]);
    assert_eq!(sys_imp.model_number, 1);
    assert_eq!(sys_imp.counters.num_retries, 0);
}

#[test]
fn test_1788_two_star_part2_struct_burn_mix_redo_and_worst_result_priority() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use spyres_star::inlist::runner::ExtrasDirective;
    use spyres_star::state::aux_hooks::{
        OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
    };

    use crate::step::trial::{combine_worst_result, TrialDecision};

    struct FixedDirectiveHook {
        calls: Arc<AtomicUsize>,
        directive: ExtrasDirective,
    }
    impl OtherBeforeStructBurnMix for FixedDirectiveHook {
        fn call(
            &self,
            _model: &mut spyres_star::StarModel,
            _dt: f64,
        ) -> Result<ExtrasDirective, StarError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.directive.clone())
        }
    }

    struct RedoOnceBefore(Arc<AtomicUsize>);
    impl OtherBeforeStructBurnMix for RedoOnceBefore {
        fn call(
            &self,
            _model: &mut spyres_star::StarModel,
            _dt: f64,
        ) -> Result<ExtrasDirective, StarError> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(ExtrasDirective::Redo)
            } else {
                Ok(ExtrasDirective::KeepGoing)
            }
        }
    }

    struct ModelProbe(Vec<usize>);
    impl BinaryExtras for ModelProbe {
        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.0.push(bin.model_number);
            BinaryExtrasAction::KeepGoing
        }
    }

    struct TerminateInCheckModel;
    impl BinaryExtras for TerminateInCheckModel {
        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            BinaryExtrasAction::Terminate(String::from("stop_after_part2_redo"))
        }
    }

    // Precedence check on `combine_worst_result` (`Terminate > Retry > Redo >
    // KeepGoing`, `run_binary_support.f90:836-857`).
    let ranked = [
        TrialDecision::KeepGoing,
        TrialDecision::Redo,
        TrialDecision::Retry,
        TrialDecision::Terminate(String::from("t")),
    ];
    for (i, a) in ranked.iter().enumerate() {
        for (j, b) in ranked.iter().enumerate() {
            let expected = if i >= j { a } else { b };
            assert_eq!(&combine_worst_result(a.clone(), b.clone()), expected);
        }
    }

    let make_star = |mass: f64| {
        let mut s = load_zams_model(
            StarControls {
                initial_mass: mass,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("ZAMS");
        spyres_star::io::report::set_phot_info(&mut s);
        s
    };
    let two_star_bctrl = |max_tries: i64| BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.0,
        m2_msun: 1.4,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: max_tries,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };

    // 1. Two-star `part2`: pass 1 (`Redo`) + pass 2 (`Retry`) -> `Retry`
    // (`worst_result` priority) and pass 2 still runs.
    let mut s1 = make_star(1.0);
    let mut s2 = make_star(1.4);
    let d_calls = Arc::new(AtomicUsize::new(0));
    let a_calls = Arc::new(AtomicUsize::new(0));
    s1.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
        ctl_mut.max_number_retries = 0;
    }).unwrap();
    s1.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FixedDirectiveHook {
            calls: Arc::clone(&d_calls),
            directive: ExtrasDirective::Redo,
        }));
    s2.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
        ctl_mut.max_number_retries = 0;
    }).unwrap();
    s2.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FixedDirectiveHook {
            calls: Arc::clone(&a_calls),
            directive: ExtrasDirective::Retry,
        }));
    let mut sys_rr =
        BinarySystem::from_controls_two_stars(s1, s2, two_star_bctrl(0))
            .expect("two-star");
    let err = sys_rr
        .try_step(SECYER)
        .expect_err("worst_result(Redo, Retry) must be Retry");
    assert!(matches!(
        err,
        StarError::Terminated { ref reason, .. }
            if reason == "max_number_retries"
    ));
    assert_eq!(d_calls.load(Ordering::SeqCst), 1);
    assert_eq!(a_calls.load(Ordering::SeqCst), 1);

    // 2. Two-star `part2`: both `(Redo, Converged)` and `(Converged, Redo)`
    // combine to `Redo` and succeed on the next pass without outer retries.
    for redo_on_donor in [true, false] {
        let mut s1 = make_star(1.0);
        let mut s2 = make_star(1.4);
        let calls = Arc::new(AtomicUsize::new(0));
        let target = if redo_on_donor { &mut s1 } else { &mut s2 };
        target.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.use_other_before_struct_burn_mix = true;
        }).unwrap();
        target.aux.other_before_struct_burn_mix =
            Some(OtherBeforeStructBurnMixHandle::new(RedoOnceBefore(
                Arc::clone(&calls),
            )));
        let mut sys_ok =
            BinarySystem::from_controls_two_stars(s1, s2, two_star_bctrl(2))
                .expect("two-star");
        let mut probe = ModelProbe(Vec::new());
        let _ = sys_ok
            .try_step_with_extras(SECYER, &mut probe)
            .expect("two-star step succeeds after part2 redo");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(probe.0, vec![0, 1]);
        assert_eq!(sys_ok.model_number, 1);
        assert_eq!(sys_ok.counters.num_retries, 0);
    }

    // 3. `part2` `Redo` + `extras.check_model` `Terminate` -> `Terminate`.
    let mut sys_term =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let term_calls = Arc::new(AtomicUsize::new(0));
    sys_term.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    sys_term.donor.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FixedDirectiveHook {
            calls: Arc::clone(&term_calls),
            directive: ExtrasDirective::Redo,
        }));
    let _ = sys_term
        .try_step_with_extras(SECYER, &mut TerminateInCheckModel)
        .expect("Terminate overrides Redo cleanly");
    assert_eq!(term_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        sys_term.last_termination_reason.as_deref(),
        Some("stop_after_part2_redo")
    );
    assert_eq!(sys_term.counters.num_retries, 0);
}

#[test]
fn test_solver_type_case_sensitive_unchanged_before_pick_mdot_and_mutated_on_entry(
) {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 2.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("2.0 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut donor);
    donor.dt = 1.0e3 * SECYER;
    donor.dt_next = 1.0e3 * SECYER;

    // 1. `use_other_check_implicit_rlo = true` skips `check_implicit_rlo`
    //    altogether -> `"BOTH"` (case-sensitive unrecognized) stays unchanged.
    let mut hook_sys = BinarySystem::from_controls_point_mass(
        donor.clone(),
        BinaryInlistControls {
            m1_msun: 2.0,
            m2_msun: 1.5,
            initial_period_in_days: 0.5045,
            mdot_scheme: String::from("roche_lobe"),
            solver_type: String::from("BOTH"),
            max_tries_to_achieve: 20,
            use_other_check_implicit_rlo: true,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        },
    )
    .expect("hook_sys");
    let _ = hook_sys.try_step(SECYER).expect("hook step");
    assert_eq!(hook_sys.controls.solver_type, "BOTH");

    // 2. Try-1 convergence before `pick_mdot_for_implicit_rlo` (`|f| <= tol`
    //    via wide `implicit_scheme_tolerance`) leaves `"BOTH"` unchanged.
    let mut tol_sys = BinarySystem::from_controls_point_mass(
        donor.clone(),
        BinaryInlistControls {
            m1_msun: 2.0,
            m2_msun: 1.5,
            initial_period_in_days: 0.5045,
            mdot_scheme: String::from("roche_lobe"),
            solver_type: String::from("BOTH"),
            implicit_scheme_tolerance: 1.0,
            max_tries_to_achieve: 20,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        },
    )
    .expect("tol_sys");
    let _ = tol_sys.try_step(SECYER).expect("try-1 converged step");
    assert_eq!(tol_sys.controls.solver_type, "BOTH");

    // 3. Tight tolerance enters `pick_mdot_for_implicit_rlo` and mutates
    //    `"BOTH"` -> `"both"`.
    let mut imp_sys = BinarySystem::from_controls_point_mass(
        donor,
        BinaryInlistControls {
            m1_msun: 2.0,
            m2_msun: 1.5,
            initial_period_in_days: 0.5045,
            mdot_scheme: String::from("Ritter"),
            solver_type: String::from("BOTH"),
            max_tries_to_achieve: 20,
            terminate_if_initial_overflow: false,
            use_radiation_corrected_transfer_rate: false,
            ..BinaryInlistControls::default()
        },
    )
    .expect("imp_sys");
    let _ = imp_sys.try_step(1.0e3 * SECYER).expect("implicit step");
    assert_eq!(imp_sys.controls.solver_type, "both");
}

#[test]
fn test_1923_binary_restore_mesh_on_retry_respects_prev_mesh_changed_per_star()
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct PerStarNetRetryExtras {
        calls: AtomicUsize,
        net_dir: std::path::PathBuf,
        pre_s1_nz: usize,
        pre_s2_nz: usize,
        pre_s1_species: usize,
        post_s1_nz: Arc<AtomicUsize>,
        retry_s1_nz: Arc<AtomicUsize>,
        retry_s2_nz: Arc<AtomicUsize>,
        err_msg: Arc<Mutex<Option<String>>>,
    }

    impl BinaryExtras for PerStarNetRetryExtras {
        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            let crate::system::system::BinaryCompanion::Star(ref s2) =
                bin.companion
            else {
                panic!("expected star companion");
            };
            if idx == 0 {
                if bin.donor.nz == self.pre_s1_nz || s2.nz == self.pre_s2_nz {
                    *self.err_msg.lock().expect("lock") = Some(format!(
                        "expected pre-step remesh to change nz: s1={}->{}, s2={}->{}",
                        self.pre_s1_nz, bin.donor.nz, self.pre_s2_nz, s2.nz
                    ));
                    return BinaryExtrasAction::Terminate(String::from(
                        "unexpected un-remeshed star",
                    ));
                }
                self.post_s1_nz.store(bin.donor.nz, Ordering::SeqCst);
                spyres_star::micro::micro::change_model_network_with_adjust(
                    &mut bin.donor,
                    "alt8.net",
                    Some(&self.net_dir),
                    false,
                )
                .expect("equal-species change_net");
                assert_eq!(bin.donor.species, self.pre_s1_species);
                assert!(bin.donor.prev_mesh_species_or_nvar_hydro_changed());
                assert!(!s2.prev_mesh_species_or_nvar_hydro_changed());
                BinaryExtrasAction::Retry
            } else {
                self.retry_s1_nz.store(bin.donor.nz, Ordering::SeqCst);
                self.retry_s2_nz.store(s2.nz, Ordering::SeqCst);
                assert!(
                    bin.donor.prev_mesh_species_or_nvar_hydro_changed(),
                    "donor must keep prev_mesh_species_or_nvar_hydro_changed across retry"
                );
                assert_eq!(bin.donor.job.net_name, "alt8.net");
                assert_eq!(bin.donor.iso_names[7], "ne22");
                assert!(
                    !s2.prev_mesh_species_or_nvar_hydro_changed(),
                    "unchanged companion must stay false"
                );
                BinaryExtrasAction::KeepGoing
            }
        }
    }

    struct VFlagRetryExtras {
        calls: AtomicUsize,
        pre_nz: usize,
        post_nz: Arc<AtomicUsize>,
        retry_nz: Arc<AtomicUsize>,
    }

    impl BinaryExtras for VFlagRetryExtras {
        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                assert_ne!(bin.donor.nz, self.pre_nz);
                self.post_nz.store(bin.donor.nz, Ordering::SeqCst);
                bin.donor.set_v_flag(true).expect("set_v_flag");
                assert!(bin.donor.prev_mesh_species_or_nvar_hydro_changed());
                BinaryExtrasAction::Retry
            } else {
                assert!(bin.donor.controls.v_flag);
                assert!(bin.donor.prev_mesh_species_or_nvar_hydro_changed());
                self.retry_nz.store(bin.donor.nz, Ordering::SeqCst);
                BinaryExtrasAction::KeepGoing
            }
        }
    }

    let dir = std::env::temp_dir()
        .join(format!("spyres_1923_bin_retry_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let alt8 = "\
add_isos(
    h1
    he3
    he4
    c12
    n14
    o16
    ne20
    ne22
)
add_reactions(
    rpp_to_he3
    r_he3_he3_to_h1_h1_he4
)
";
    std::fs::write(dir.join("alt8.net"), alt8).expect("write alt8.net");

    let make_star = |mass_msun: f64| {
        let mut s = load_zams_model(
            StarControls {
                initial_mass: mass_msun,
                zbase: 0.02,
                okay_to_remesh: true,
                mesh_delta_coeff: 1.5,
                max_number_retries: 4,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("ZAMS");
        s.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.restore_mesh_on_retry = true;
        }).unwrap();
        s.doing_first_model_of_run = false;
        spyres_star::io::report::set_phot_info(&mut s);
        s
    };

    // Part A: equal-species `change_net` on donor (`star 1`) blocks pre-mesh
    // rollback for donor on outer retry, while unchanged companion (`star 2`)
    // restores `pre_mesh_snap`.
    let s1 = make_star(1.0);
    let s2 = make_star(1.4);
    let pre_s1_nz = s1.nz;
    let pre_s2_nz = s2.nz;
    let pre_s1_species = s1.species;
    let bctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.0,
        m2_msun: 1.4,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 1,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_two_stars(s1, s2, bctrl.clone())
        .expect("two-star binary");

    let post_s1_nz = Arc::new(AtomicUsize::new(0));
    let retry_s1_nz = Arc::new(AtomicUsize::new(0));
    let retry_s2_nz = Arc::new(AtomicUsize::new(0));
    let err_msg = Arc::new(Mutex::new(None));
    let mut extras = PerStarNetRetryExtras {
        calls: AtomicUsize::new(0),
        net_dir: dir.clone(),
        pre_s1_nz,
        pre_s2_nz,
        pre_s1_species,
        post_s1_nz: Arc::clone(&post_s1_nz),
        retry_s1_nz: Arc::clone(&retry_s1_nz),
        retry_s2_nz: Arc::clone(&retry_s2_nz),
        err_msg: Arc::clone(&err_msg),
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect("step succeeds after outer retry");
    let err = err_msg.lock().expect("lock");
    assert!(err.is_none(), "{err:?}");
    assert_eq!(sys.counters.num_retries, 1);
    assert_eq!(
        retry_s1_nz.load(Ordering::SeqCst),
        post_s1_nz.load(Ordering::SeqCst),
        "donor with equal-species change_net must NOT restore pre_mesh_snap"
    );
    assert_eq!(
        retry_s2_nz.load(Ordering::SeqCst),
        pre_s2_nz,
        "unchanged companion must restore pre_mesh_snap"
    );
    assert!(sys.donor.prev_mesh_species_or_nvar_hydro_changed());

    // Starting Step 2 clears `prev_mesh_species_or_nvar_hydro_changed`.
    let _ = sys.try_step(SECYER).expect("step 2 succeeds");
    assert!(!sys.donor.prev_mesh_species_or_nvar_hydro_changed());

    // Part B: mid-step `nvar_hydro` change (`set_v_flag(true)`) on donor blocks
    // pre-mesh rollback across outer retry and preserves `v_flag = true`.
    let d_v = make_star(1.0);
    let a_v = make_star(1.4);
    let pre_dv_nz = d_v.nz;
    let mut sys_v = BinarySystem::from_controls_two_stars(d_v, a_v, bctrl)
        .expect("two-star binary");
    let post_dv_nz = Arc::new(AtomicUsize::new(0));
    let retry_dv_nz = Arc::new(AtomicUsize::new(0));
    let mut v_extras = VFlagRetryExtras {
        calls: AtomicUsize::new(0),
        pre_nz: pre_dv_nz,
        post_nz: Arc::clone(&post_dv_nz),
        retry_nz: Arc::clone(&retry_dv_nz),
    };
    let _ = sys_v
        .try_step_with_extras(SECYER, &mut v_extras)
        .expect("v_flag retry step succeeds");
    assert_eq!(sys_v.counters.num_retries, 1);
    assert_eq!(
        retry_dv_nz.load(Ordering::SeqCst),
        post_dv_nz.load(Ordering::SeqCst)
    );
}

#[test]
fn test_1923_binary_retry_skips_changed_star_path_when_restore_mesh_false() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct NoRestoreFlagProbe {
        calls: AtomicUsize,
        post_nz: usize,
    }

    impl BinaryExtras for NoRestoreFlagProbe {
        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(bin.donor.nz, self.post_nz);
            if idx == 0 {
                // Set `prev_mesh_species_or_nvar_hydro_changed` and a marker on
                // `StepHistoryScalars` (`ixtra_old[0]`): with
                // `restore_mesh_on_retry = false`, retry must use
                // `post_mesh_snap` directly (rolling both back) instead of
                // triggering `restore_changed_star`.
                bin.donor.set_prev_mesh_species_or_nvar_hydro_changed(true);
                bin.donor.aux.step_hist.ixtra_old[0] = 9876;
                BinaryExtrasAction::Retry
            } else {
                assert!(
                    !bin.donor.prev_mesh_species_or_nvar_hydro_changed(),
                    "post_mesh_snap restore must clear mid-step flag when restore_mesh_on_retry = false"
                );
                assert_eq!(
                    bin.donor.aux.step_hist.ixtra_old[0], 0,
                    "restore_changed_star must not run when restore_mesh_on_retry = false"
                );
                BinaryExtrasAction::KeepGoing
            }
        }
    }

    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            okay_to_remesh: false,
            max_number_retries: 4,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.0 Msun ZAMS");
    donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.restore_mesh_on_retry = false;
    }).unwrap();
    donor.doing_first_model_of_run = false;
    spyres_star::io::report::set_phot_info(&mut donor);

    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 1,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let post_nz = donor.nz;
    let mut sys = BinarySystem::from_controls_point_mass(donor, bctrl)
        .expect("point-mass binary");
    let mut probe = NoRestoreFlagProbe {
        calls: AtomicUsize::new(0),
        post_nz,
    };
    let _ = sys
        .try_step_with_extras(SECYER, &mut probe)
        .expect("retry succeeds without restore_changed_star");
    assert_eq!(probe.calls.load(Ordering::SeqCst), 2);
    assert_eq!(sys.counters.num_retries, 1);
}

#[test]
fn test_extras_binary_start_step_runs_before_check_and_finish_and_updates_controls(
) {
    struct OrderProbe {
        events: Vec<&'static str>,
    }
    impl BinaryExtras for OrderProbe {
        fn start_step(
            &mut self,
            bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            self.events.push("start_step");
            bin.apply_extras_control_write(
                "binary_controls",
                "max_implicit_abs_mdot",
                &spyres_schema::provenance::ProvenanceValue::float(1234.0),
                "extras:OrderProbe",
            )
            .unwrap();
            Ok(BinaryExtrasAction::KeepGoing)
        }

        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("check_model");
            BinaryExtrasAction::KeepGoing
        }

        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("finish_step");
            BinaryExtrasAction::KeepGoing
        }
    }
    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let mut probe = OrderProbe { events: Vec::new() };
    sys.try_step_with_extras(SECYER, &mut probe)
        .expect("normal start_step");
    assert_eq!(
        probe.events,
        vec!["start_step", "check_model", "finish_step"]
    );
    assert_eq!(
        sys.controls.max_implicit_abs_mdot.to_bits(),
        1234.0_f64.to_bits()
    );
}

#[test]
fn test_extras_binary_start_step_runs_on_explicit_redo() {
    use spyres_star::inlist::runner::ExtrasDirective;
    use spyres_star::state::aux_hooks::{
        OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
    };
    use spyres_star::state::model::StarModel;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct RedoOnceBefore(Arc<AtomicUsize>);
    impl OtherBeforeStructBurnMix for RedoOnceBefore {
        fn call(
            &self,
            _model: &mut StarModel,
            _dt: f64,
        ) -> Result<ExtrasDirective, StarError> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(ExtrasDirective::Redo)
            } else {
                Ok(ExtrasDirective::KeepGoing)
            }
        }
    }
    struct Probe {
        events: Vec<&'static str>,
    }
    impl BinaryExtras for Probe {
        fn start_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            self.events.push("start_step");
            Ok(BinaryExtrasAction::KeepGoing)
        }

        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("check_model");
            BinaryExtrasAction::KeepGoing
        }

        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("finish_step");
            BinaryExtrasAction::KeepGoing
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let calls = Arc::new(AtomicUsize::new(0));
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    sys.donor.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(RedoOnceBefore(calls)));
    let mut probe = Probe { events: Vec::new() };
    sys.try_step_with_extras(SECYER, &mut probe)
        .expect("redo start_step");
    assert_eq!(
        probe.events,
        vec![
            "start_step",
            "check_model",
            "start_step",
            "check_model",
            "finish_step",
        ]
    );
}

#[test]
fn test_extras_binary_start_step_runs_on_outer_retry_with_reduced_dt() {
    struct RetryProbe {
        events: Vec<&'static str>,
        seen_dts: Vec<f64>,
        did_retry: bool,
    }
    impl BinaryExtras for RetryProbe {
        fn start_step(
            &mut self,
            bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            self.events.push("start_step");
            self.seen_dts.push(bin.donor.dt);
            Ok(BinaryExtrasAction::KeepGoing)
        }

        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("check_model");
            if self.did_retry {
                BinaryExtrasAction::KeepGoing
            } else {
                self.did_retry = true;
                BinaryExtrasAction::Retry
            }
        }

        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("finish_step");
            BinaryExtrasAction::KeepGoing
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let mut probe = RetryProbe {
        events: Vec::new(),
        seen_dts: Vec::new(),
        did_retry: false,
    };
    sys.try_step_with_extras(SECYER, &mut probe)
        .expect("retry start_step");
    assert_eq!(
        probe.events,
        vec![
            "start_step",
            "check_model",
            "start_step",
            "check_model",
            "finish_step",
        ]
    );
    assert_eq!(probe.seen_dts.len(), 2);
    assert!(probe.seen_dts[1] < SECYER);
}

#[test]
fn test_extras_binary_start_step_runs_on_implicit_rlof_redo() {
    use spyres_star::inlist::runner::ExtrasDirective;
    use spyres_star::state::aux_hooks::{
        OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
    };
    use spyres_star::state::model::StarModel;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct RedoOnceBefore(Arc<AtomicUsize>);
    impl OtherBeforeStructBurnMix for RedoOnceBefore {
        fn call(
            &self,
            _model: &mut StarModel,
            _dt: f64,
        ) -> Result<ExtrasDirective, StarError> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(ExtrasDirective::Redo)
            } else {
                Ok(ExtrasDirective::KeepGoing)
            }
        }
    }
    struct Probe {
        events: Vec<&'static str>,
    }
    impl BinaryExtras for Probe {
        fn start_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            self.events.push("start_step");
            Ok(BinaryExtrasAction::KeepGoing)
        }

        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("check_model");
            BinaryExtrasAction::KeepGoing
        }

        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.events.push("finish_step");
            BinaryExtrasAction::KeepGoing
        }
    }

    let mut donor_imp = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS");
    spyres_star::io::report::set_phot_info(&mut donor_imp);
    donor_imp.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    let imp_redo_calls = Arc::new(AtomicUsize::new(0));
    donor_imp.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(RedoOnceBefore(
            Arc::clone(&imp_redo_calls),
        )));
    let mut sys_imp = BinarySystem::from_controls_point_mass(
        donor_imp,
        BinaryInlistControls {
            m1_msun: 1.0,
            m2_msun: 0.8,
            initial_period_in_days: 5.0,
            mdot_scheme: String::from("roche_lobe"),
            max_tries_to_achieve: 1,
            use_other_implicit_function_to_solve: true,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        },
    )
    .expect("implicit point-mass binary");
    let mut probe_imp = Probe { events: Vec::new() };
    sys_imp
        .try_step_with_extras(SECYER, &mut probe_imp)
        .expect("implicit redo start_step");
    assert_eq!(
        probe_imp.events,
        vec![
            "start_step",
            "check_model",
            "start_step",
            "check_model",
            "finish_step",
        ]
    );
    assert_eq!(imp_redo_calls.load(Ordering::SeqCst), 2);
}

#[test]
fn test_extras_binary_start_step_terminate_returns_start_step_exit_with_reason()
{
    struct TerminateStartStep {
        downstream_calls: usize,
    }
    impl BinaryExtras for TerminateStartStep {
        fn start_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            Ok(BinaryExtrasAction::Terminate(String::from("start_stop")))
        }

        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.downstream_calls += 1;
            BinaryExtrasAction::KeepGoing
        }

        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.downstream_calls += 1;
            BinaryExtrasAction::KeepGoing
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let mut extras = TerminateStartStep {
        downstream_calls: 0,
    };
    let outcome = sys
        .try_step_with_extras_outcome(SECYER, &mut extras)
        .expect("Terminate returns StartStepExit");
    assert!(matches!(
        outcome,
        crate::BinaryStepOutcome::StartStepExit { .. }
    ));
    assert_eq!(sys.model_number, 0);
    assert_eq!(extras.downstream_calls, 0);
    assert_eq!(sys.last_termination_reason.as_deref(), Some("start_stop"));
}

#[test]
fn test_extras_binary_start_step_redo_exits_without_termination_reason() {
    struct RedoStartStep {
        downstream_calls: usize,
    }
    impl BinaryExtras for RedoStartStep {
        fn start_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            Ok(BinaryExtrasAction::Redo)
        }

        fn check_model(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.downstream_calls += 1;
            BinaryExtrasAction::KeepGoing
        }

        fn finish_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            self.downstream_calls += 1;
            BinaryExtrasAction::KeepGoing
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let mut extras = RedoStartStep {
        downstream_calls: 0,
    };
    let outcome = sys
        .try_step_with_extras_outcome(SECYER, &mut extras)
        .expect("Redo returns StartStepExit");
    assert!(matches!(
        outcome,
        crate::BinaryStepOutcome::StartStepExit { .. }
    ));
    assert_eq!(sys.model_number, 0);
    assert_eq!(extras.downstream_calls, 0);
    assert_eq!(sys.last_termination_reason, None);
}

#[test]
fn test_extras_binary_start_step_retry_exits_without_termination_reason() {
    struct RetryStartStep;
    impl BinaryExtras for RetryStartStep {
        fn start_step(
            &mut self,
            _bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            Ok(BinaryExtrasAction::Retry)
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let mut extras = RetryStartStep;
    let outcome = sys
        .try_step_with_extras_outcome(SECYER, &mut extras)
        .expect("Retry returns StartStepExit");
    assert!(matches!(
        outcome,
        crate::BinaryStepOutcome::StartStepExit { .. }
    ));
    assert_eq!(sys.last_termination_reason, None);
}

#[test]
fn test_extras_binary_start_step_action_error_propagates_without_restoring() {
    struct ActionErrorStartStep;
    impl BinaryExtras for ActionErrorStartStep {
        fn start_step(
            &mut self,
            bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            bin.donor.mstar *= 0.5;
            Ok(BinaryExtrasAction::Error(String::from("bad_action")))
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let m0 = sys.donor.mstar;
    let mut extras = ActionErrorStartStep;
    let err = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect_err("Action::Error propagates");
    assert!(err.to_string().contains("bad_action"));
    assert_eq!(sys.donor.mstar.to_bits(), (0.5 * m0).to_bits());
}

#[test]
fn test_extras_binary_start_step_rust_err_propagates_without_restoring() {
    struct ErrStartStep;
    impl BinaryExtras for ErrStartStep {
        fn start_step(
            &mut self,
            bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            bin.donor.mstar *= 0.5;
            Err(StarError::InvalidInput(String::from("boom_err")))
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    let m0 = sys.donor.mstar;
    let mut extras = ErrStartStep;
    let err = sys
        .try_step_with_extras(SECYER, &mut extras)
        .expect_err("Err propagates");
    assert!(err.to_string().contains("boom_err"));
    assert_eq!(sys.donor.mstar.to_bits(), (0.5 * m0).to_bits());
}

/// `#342`: upstream sets `have_mlt_vc` after the first converged
/// `do_step_part2` (`star/private/evolve.f90:697-698`), and neither
/// `set_current_to_old` (`evolve_support.f90:147-240`) nor `prepare_to_retry`
/// (`evolve.f90:2176-2277`, including its `restore_mesh_on_retry` branch at
/// `:2192-2209`) clears it. Runs the first model of the point-mass system
/// with `have_mlt_vc = false`, answers `first` to the first
/// `extras_binary_check_model` and `KeepGoing` after it, and returns the flag
/// at the start of each try.
fn have_mlt_vc_at_each_try(
    first: BinaryExtrasAction,
    restore_mesh_on_retry: bool,
    set_species_changed: bool,
) -> Vec<bool> {
    struct FlagProbe {
        first: Option<BinaryExtrasAction>,
        set_species_changed: bool,
        seen_at_start: Vec<bool>,
    }
    impl BinaryExtras for FlagProbe {
        fn start_step(
            &mut self,
            bin: &mut BinarySystem,
        ) -> Result<BinaryExtrasAction, StarError> {
            self.seen_at_start.push(bin.donor.aux.have_mlt_vc);
            Ok(BinaryExtrasAction::KeepGoing)
        }

        fn check_model(
            &mut self,
            bin: &mut BinarySystem,
        ) -> BinaryExtrasAction {
            match self.first.take() {
                Some(action) => {
                    if self.set_species_changed {
                        // Sends the retry through `restore_changed_star`.
                        bin.donor
                            .set_prev_mesh_species_or_nvar_hydro_changed(true);
                    }
                    action
                }
                None => BinaryExtrasAction::KeepGoing,
            }
        }
    }

    let mut sys =
        crate::unit_tests::step_retry_timestep::point_mass_test_system(0);
    sys.donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.restore_mesh_on_retry = restore_mesh_on_retry;
    }).unwrap();
    sys.donor.aux.have_mlt_vc = false;
    let mut probe = FlagProbe {
        first: Some(first),
        set_species_changed,
        seen_at_start: Vec::new(),
    };
    sys.try_step_with_extras(SECYER, &mut probe)
        .expect("the step converges after one redo or retry");
    probe.seen_at_start
}

#[test]
fn test_342_extras_redo_keeps_have_mlt_vc_set_by_the_first_try() {
    assert_eq!(
        have_mlt_vc_at_each_try(BinaryExtrasAction::Redo, false, false),
        vec![false, true],
        "have_mlt_vc at the start of the first try and of the redo"
    );
}

#[test]
fn test_342_extras_retry_keeps_have_mlt_vc_set_by_the_first_try() {
    assert_eq!(
        have_mlt_vc_at_each_try(BinaryExtrasAction::Retry, false, false),
        vec![false, true],
        "have_mlt_vc at the start of the first try and of the retry"
    );
}

#[test]
fn test_342_retry_with_restore_mesh_on_retry_keeps_have_mlt_vc() {
    assert_eq!(
        have_mlt_vc_at_each_try(BinaryExtrasAction::Retry, true, false),
        vec![false, true],
        "restore_pre_star path: the first try and the retry"
    );
}

#[test]
fn test_342_retry_restoring_a_changed_star_keeps_have_mlt_vc() {
    assert_eq!(
        have_mlt_vc_at_each_try(BinaryExtrasAction::Retry, true, true),
        vec![false, true],
        "restore_changed_star path: the first try and the retry"
    );
}
