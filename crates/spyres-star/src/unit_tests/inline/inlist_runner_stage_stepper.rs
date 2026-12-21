// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `inlist/runner/stage_stepper.rs` (`#[cfg(test)] #[path]`).

use std::fs;
use std::path::PathBuf;

use super::*;
use crate::init::job_init::init_or_update_model_from_bundle;

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "spyres_stage_stepper_unit_{tag}_{}",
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

#[derive(Default)]
struct CountingExtras {
    after_evolve_calls: usize,
}

impl StarExtras for CountingExtras {
    fn extras_after_evolve(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        self.after_evolve_calls += 1;
        Ok(())
    }
}

fn setup_stage(
    tag: &str,
    job_extra: &str,
    controls_extra: &str,
) -> (TempCaseGuard, InlistBundle, StarModel, CountingExtras) {
    let tmp = TempCaseGuard::new(tag);
    let inlist_path = tmp.root.join("inlist");
    fs::write(
        &inlist_path,
        format!(
            "&star_job\n\
               save_model_when_terminate = .true.\n\
               save_model_filename = 'stage_end.mod'\n\
               {job_extra}\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               photo_interval = -1\n\
               {controls_extra}\
             /\n"
        ),
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut extras = CountingExtras::default();
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("init model");
    (tmp, bundle, model, extras)
}

fn run_stepper_to_stop<'a>(
    model: &mut StarModel,
    bundle: &'a InlistBundle,
    extras: &mut dyn StarExtras,
    max_steps_cap: Option<usize>,
) -> StageStepper<'a> {
    let mut stepper =
        StageStepper::begin(model, bundle, extras, max_steps_cap, None)
            .expect("begin stepper");
    while !stepper.step(model, extras, None).expect("step") {}
    stepper
}

#[test]
fn test_finish_skips_after_evolve_only_when_stepdump_truncates_max_steps_cap() {
    let (tmp_sd, bundle_sd, mut model_sd, mut extras_sd) =
        setup_stage("cap_stepdump", "", "max_model_number = 5\n");
    let stepper_sd =
        run_stepper_to_stop(&mut model_sd, &bundle_sd, &mut extras_sd, Some(1));
    assert_eq!(stepper_sd.termination_code(), "max_steps_cap");
    let (rep_sd, _) = stepper_sd
        .finish_inner_with_stepdump(&mut model_sd, &mut extras_sd, true, true)
        .expect("finish with stepdump active");
    assert_eq!(rep_sd.termination_code, "max_steps_cap");
    assert_eq!(extras_sd.after_evolve_calls, 0);
    assert!(tmp_sd.root.join("stage_end.mod").is_file());

    let (tmp_no_sd, bundle_no_sd, mut model_no_sd, mut extras_no_sd) =
        setup_stage("cap_normal", "", "max_model_number = 5\n");
    let stepper_no_sd = run_stepper_to_stop(
        &mut model_no_sd,
        &bundle_no_sd,
        &mut extras_no_sd,
        Some(1),
    );
    let (rep_no_sd, _) = stepper_no_sd
        .finish_inner_with_stepdump(
            &mut model_no_sd,
            &mut extras_no_sd,
            true,
            false,
        )
        .expect("finish without stepdump");
    assert_eq!(rep_no_sd.termination_code, "max_steps_cap");
    assert_eq!(extras_no_sd.after_evolve_calls, 1);
    assert!(tmp_no_sd.root.join("stage_end.mod").is_file());
}

#[test]
fn test_finish_skips_after_evolve_on_stepdump_window_done() {
    let (tmp, bundle, mut model, mut extras) =
        setup_stage("window_done", "", "max_model_number = 5\n");
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin");
    assert!(!stepper.step(&mut model, &mut extras, None).expect("step 1"));
    stepper.termination_code = String::from("stepdump_window_done");
    stepper.stop();
    let (rep, _) = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, true)
        .expect("finish window_done");
    assert_eq!(rep.termination_code, "stepdump_window_done");
    assert_eq!(extras.after_evolve_calls, 0);
    assert!(tmp.root.join("stage_end.mod").is_file());
}

#[test]
fn test_finish_preserves_after_evolve_and_saves_on_max_model_number() {
    let (tmp, bundle, mut model, mut extras) =
        setup_stage("max_model", "", "max_model_number = 1\n");
    let stepper =
        run_stepper_to_stop(&mut model, &bundle, &mut extras, Some(1));
    assert_eq!(stepper.termination_code(), "max_model_number");
    let (rep, _) = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, true)
        .expect("finish max_model_number");
    assert_eq!(rep.termination_code, "max_model_number");
    assert_eq!(extras.after_evolve_calls, 1);
    assert!(tmp.root.join("stage_end.mod").is_file());
}

#[test]
fn test_finish_preserves_after_evolve_and_saves_on_max_age_termination() {
    let (tmp, bundle, mut model, mut extras) = setup_stage(
        "max_age",
        "set_initial_dt = .true.\n  years_for_initial_dt = 2.0d4\n",
        "max_age = 1.0d4\n  max_model_number = 10\n",
    );
    let stepper = run_stepper_to_stop(&mut model, &bundle, &mut extras, None);
    assert_eq!(stepper.termination_code(), "max_age");
    let (rep, _) = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, true)
        .expect("finish max_age");
    assert_eq!(rep.termination_code, "max_age");
    assert_eq!(extras.after_evolve_calls, 1);
    assert!(tmp.root.join("stage_end.mod").is_file());
}

struct LifecycleOrderExtras {
    events: Vec<&'static str>,
    mstar_starts: Vec<f64>,
    force_dt_on_finish: f64,
}

impl StarExtras for LifecycleOrderExtras {
    fn extras_start_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.events.push("start_step");
        self.mstar_starts.push(m.mstar_start);
        ExtrasDirective::KeepGoing
    }

    fn extras_check_model(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        self.events.push("check_model");
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.events.push("finish_step");
        if self.force_dt_on_finish > 0.0 && m.model_number >= 1 {
            // Normal termination must run `pick_next_timestep_after_terminate`
            // AFTER `extras_finish_step` (`run_star_support.f90:254-258, 781`).
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.ts_stop.force_timestep = self.force_dt_on_finish;
            }).unwrap();
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        self.events.push("after_evolve");
        Ok(())
    }
}

#[test]
fn test_1012_618_761_stage_stepper_single_check_limits_and_terminate_order() {
    let (_tmp, bundle, mut model, mut init_extras) =
        setup_stage("lifecycle_order", "", "max_model_number = 3\n");
    let _ = &mut init_extras;
    let sentinel_mstar_start = model.mstar_start;
    let mut extras = LifecycleOrderExtras {
        events: Vec::new(),
        mstar_starts: Vec::new(),
        force_dt_on_finish: 4.321e5,
    };
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin stepper");
    assert!(!stepper.step(&mut model, &mut extras, None).expect("step 1"));
    // `#1012`: `extras_check_model` runs exactly ONCE per non-terminating step.
    assert_eq!(
        extras.events,
        vec!["start_step", "check_model", "finish_step"]
    );
    // `#761`: `StageStepper::step` does not overwrite `mstar_start` after step 1.
    assert_eq!(model.mstar_start, sentinel_mstar_start);

    assert!(!stepper.step(&mut model, &mut extras, None).expect("step 2"));
    assert!(stepper.step(&mut model, &mut extras, None).expect("step 3"));
    assert_eq!(stepper.termination_code(), "max_model_number");
    // Step 3 terminates in `do_check_limits` (`star_check_model`), so MESA
    // skips `extras_check_model` (`run_star_support.f90:211-212`) and runs
    // `extras_finish_step` -> `pick_next_timestep_after_terminate` ->
    // `star_finish_step` (`:735-788`).
    assert_eq!(
        extras.events,
        vec![
            "start_step",
            "check_model",
            "finish_step",
            "start_step",
            "check_model",
            "finish_step",
            "start_step",
            "finish_step",
        ]
    );
    // `#618`: `pick_next_timestep_after_terminate` observed `force_timestep` set
    // inside `extras_finish_step` on the terminating step, and `star_finish_step`
    // cleared `doing_first_model_of_run`.
    assert_eq!(model.dt_next.to_bits(), 4.321e5_f64.to_bits());
    assert!(!model.doing_first_model_of_run);
    let _ = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, false)
        .expect("finish");
}

#[test]
fn test_618_abnormal_rel_run_e_err_skips_finish_step_and_terminate_pick() {
    let (_tmp, bundle, mut model, mut extras) = setup_stage(
        "abnormal_rel_e_err",
        "",
        "max_model_number = 10\n  max_abs_rel_run_E_err = 1.0d-30\n",
    );
    model.doing_first_model_of_run = true;
    model.aux.step_hist.have_initial_energy_integrals = true;
    model.aux.cumulative_energy_error = 1.0e50;
    model.aux.total_energy = -1.0e48;
    let pre_dt_next = model.dt_next;
    let mut trace = LifecycleOrderExtras {
        events: Vec::new(),
        mstar_starts: Vec::new(),
        force_dt_on_finish: 9.99e6,
    };
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin stepper");
    assert!(stepper.step(&mut model, &mut trace, None).expect("step 1"));
    assert_eq!(stepper.termination_code(), "exceeded max abs rel_run_E_err");
    // Abnormal termination skips `extras_check_model` (`star_check_model`
    // returned `terminate`, `run_star_support.f90:211-212`), runs
    // `extras_finish_step` once (`:735-736`), and skips
    // `terminate_normal_evolve_loop` (`pick_next_timestep_after_terminate`
    // and `star_finish_step`, `:254`).
    assert_eq!(trace.events, vec!["start_step", "finish_step"]);
    assert!(model.doing_first_model_of_run);
    assert_ne!(model.dt_next.to_bits(), 9.99e6_f64.to_bits());
    let _ = pre_dt_next;
}

struct BadDtNextThenForceExtras {
    events: Vec<&'static str>,
    inject_bad_dt_next: bool,
    force_dt_on_finish: f64,
    mark_first_model_on_finish: bool,
}

impl StarExtras for BadDtNextThenForceExtras {
    fn extras_start_step(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        self.events.push("start_step");
        ExtrasDirective::KeepGoing
    }

    fn extras_check_model(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        self.events.push("check_model");
        ExtrasDirective::KeepGoing
    }

    fn other_timestep_limit(
        &mut self,
        m: &mut StarModel,
        _skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        if self.inject_bad_dt_next {
            // Triggers `bad_dt_next` (`!dt_next.is_finite()`) in `apply_post_limit_caps`
            // (`timestep.f90:71-76`), returning `terminate` with `ResultReason::Normal`.
            // Bypass `check_dt_div_dt_cell_collapse` (`dt_coll = -1.0 < 1e-30` when
            // `v_flag` sees `r[nz - 1] <= r_center`) and `check_dx_nuc_drop_full` so
            // `NaN` `dt` reaches `filter_dt_next` cleanly.
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.v_flag = true;
                ctl_mut.dxdt_nuc_factor = 0.0;
                ctl_mut.ts_stop.dt_div_min_dr_div_cs_limit = -1.0;
            }).unwrap();
            if m.nz > 0 {
                m.r[m.nz - 1] = m.r_center;
            }
            m.dt = f64::NAN;
        }
        (ExtrasDirective::KeepGoing, 0.0)
    }

    fn extras_finish_step(&mut self, m: &mut StarModel) -> ExtrasDirective {
        self.events.push("finish_step");
        if self.mark_first_model_on_finish {
            m.doing_first_model_of_run = true;
        }
        if self.force_dt_on_finish > 0.0 {
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.v_flag = false;
                ctl_mut.ts_stop.force_timestep = self.force_dt_on_finish;
            }).unwrap();
        }
        ExtrasDirective::KeepGoing
    }
}

#[test]
fn test_stage_stepper_treats_bad_dt_next_as_normal_and_timestep_limits_as_abnormal(
) {
    // Case A: `bad_dt_next` (`!dt_next.is_finite()`) in `timestep_controller`
    // returns `t_timestep_controller` with `ResultReason::Normal`, so
    // `StageStepper` treats it as normal termination (`run_star_support.f90:254`):
    // runs `extras_finish_step` -> `pick_next_timestep_after_terminate` ->
    // `star_finish_step` (`doing_first_model_of_run = false`) -> `termination_saves`.
    let (tmp_bad, bundle_bad, mut model_bad, _) = setup_stage(
        "bad_dt_next_normal",
        "",
        "max_model_number = 10\n  use_other_timestep_limit = .true.\n  timestep_factor_for_retries = 0.5d0\n",
    );
    let mut extras_bad = BadDtNextThenForceExtras {
        events: Vec::new(),
        inject_bad_dt_next: false,
        force_dt_on_finish: 0.0,
        mark_first_model_on_finish: false,
    };
    let mut stepper_bad = StageStepper::begin(
        &mut model_bad,
        &bundle_bad,
        &mut extras_bad,
        None,
        None,
    )
    .expect("begin bad_dt_next");
    assert!(!stepper_bad
        .step(&mut model_bad, &mut extras_bad, None)
        .expect("step 1"));
    extras_bad.inject_bad_dt_next = true;
    extras_bad.force_dt_on_finish = 7.77e5;
    extras_bad.mark_first_model_on_finish = true;
    extras_bad.events.clear();
    assert!(stepper_bad
        .step(&mut model_bad, &mut extras_bad, None)
        .expect("step 2 bad_dt_next terminates loop"));
    assert_eq!(stepper_bad.termination_code(), "timestep_controller");
    assert_eq!(model_bad.model_number, 2);
    assert_eq!(model_bad.aux.step_hist.result_reason, ResultReason::Normal);
    assert_eq!(
        extras_bad.events,
        vec!["start_step", "check_model", "finish_step"]
    );
    assert_eq!(model_bad.dt_next.to_bits(), 7.77e5_f64.to_bits());
    assert!(!model_bad.doing_first_model_of_run);
    let _ = stepper_bad
        .finish_inner_with_stepdump(
            &mut model_bad,
            &mut extras_bad,
            true,
            false,
        )
        .expect("finish bad_dt_next");
    assert!(tmp_bad.root.join("stage_end.mod").is_file());

    // Case B: `varcontrol_target < min_allowed_varcontrol_target` sets
    // `ResultReason::TimestepLimits`, so `StageStepper` keeps the converged step
    // (`model_number == 1`) and runs `extras_finish_step`, yet skips
    // `pick_next_timestep_after_terminate`, `star_finish_step`, and `termination_saves`.
    let (tmp_tl, bundle_tl, mut model_tl, _) = setup_stage(
        "early_ts_limit_abnormal",
        "",
        "max_model_number = 10\n  varcontrol_target = 1.0d-12\n  min_allowed_varcontrol_target = 1.0d-4\n",
    );
    model_tl.doing_first_model_of_run = true;
    let mut extras_tl = BadDtNextThenForceExtras {
        events: Vec::new(),
        inject_bad_dt_next: false,
        force_dt_on_finish: 8.88e5,
        mark_first_model_on_finish: false,
    };
    let mut stepper_tl = StageStepper::begin(
        &mut model_tl,
        &bundle_tl,
        &mut extras_tl,
        None,
        None,
    )
    .expect("begin early_ts");
    assert!(stepper_tl
        .step(&mut model_tl, &mut extras_tl, None)
        .expect("step 1 early_ts"));
    assert_eq!(
        stepper_tl.termination_code(),
        "varcontrol_target < min_allowed_varcontrol_target"
    );
    assert_eq!(model_tl.model_number, 1);
    assert_eq!(
        model_tl.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );
    assert_eq!(
        extras_tl.events,
        vec!["start_step", "check_model", "finish_step"]
    );
    assert!(model_tl.doing_first_model_of_run);
    assert_ne!(model_tl.dt_next.to_bits(), 8.88e5_f64.to_bits());
    let _ = stepper_tl
        .finish_inner_with_stepdump(&mut model_tl, &mut extras_tl, true, false)
        .expect("finish early_ts");
    assert!(!tmp_tl.root.join("stage_end.mod").is_file());
}

#[test]
fn test_stage_stepper_photo_interval_skips_abnormal_stop_and_writes_normal_stop(
) {
    // 1. Abnormal termination (`TimestepLimits`) skips `star_finish_step`,
    //    so periodic `photo_interval = 1` output is withheld.
    let (tmp_abn, bundle_abn, mut model_abn, mut extras_abn) = setup_stage(
        "photo_interval_abnormal_stop",
        "",
        "max_model_number = 10\n  varcontrol_target = 1.0d-12\n  min_allowed_varcontrol_target = 1.0d-4\n",
    );
    model_abn.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.photo_interval = 1;
    }).unwrap();
    let mut stepper_abn = StageStepper::begin(
        &mut model_abn,
        &bundle_abn,
        &mut extras_abn,
        None,
        None,
    )
    .expect("begin abnormal photo_interval");
    assert!(stepper_abn
        .step(&mut model_abn, &mut extras_abn, None)
        .expect("step abnormal"));
    assert_eq!(model_abn.model_number, 1);
    assert_eq!(
        model_abn.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );
    assert!(
        !tmp_abn.root.join("photos").join("x001").exists(),
        "abnormal termination must not write periodic photo"
    );

    // 2. Normal termination (`max_model_number = 1`) enters
    //    `terminate_normal_evolve_loop` -> `star_finish_step`, writing
    //    the periodic `photo_interval = 1` restart file.
    let (tmp_norm, bundle_norm, mut model_norm, mut extras_norm) =
        setup_stage("photo_interval_normal_stop", "", "max_model_number = 1\n");
    model_norm.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.photo_interval = 1;
    }).unwrap();
    let mut stepper_norm = StageStepper::begin(
        &mut model_norm,
        &bundle_norm,
        &mut extras_norm,
        None,
        None,
    )
    .expect("begin normal photo_interval");
    assert!(stepper_norm
        .step(&mut model_norm, &mut extras_norm, None)
        .expect("step normal"));
    assert_eq!(stepper_norm.termination_code(), "max_model_number");
    assert_eq!(model_norm.model_number, 1);
    assert_eq!(model_norm.aux.step_hist.result_reason, ResultReason::Normal);
    assert!(
        tmp_norm.root.join("photos").join("x001").is_file(),
        "normal termination must write periodic photo at star_finish_step"
    );
}

/// `prepare_to_retry` returns `terminate` once `retry_cnt > retry_limit`
/// (`star/private/evolve.f90:2214-2217`): the evolve loop ends with
/// `ierr = 0` and no termination code, so the stage stops instead of failing;
/// the typed `StepFailureInfo::retry_limit_exhausted` marks this path.
#[test]
fn test_stage_stepper_retry_limit_ends_the_stage_without_a_termination_code() {
    struct AlwaysRetryExtras;
    impl StarExtras for AlwaysRetryExtras {
        fn other_timestep_limit(
            &mut self,
            _m: &mut StarModel,
            _skip_hard_limit: bool,
            _dt: f64,
        ) -> (ExtrasDirective, f64) {
            (ExtrasDirective::Retry, 0.0)
        }
    }

    let (tmp, bundle, mut model, _) = setup_stage(
        "retry_limit_terminates",
        "",
        "max_model_number = 10\n  retry_limit = 1\n  use_other_timestep_limit = .true.\n",
    );
    let mut extras = AlwaysRetryExtras;
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin retry_limit");
    let mut stopped = false;
    for _ in 0..4 {
        stopped = stepper.step(&mut model, &mut extras, None).expect(
            "retry_limit exhaustion ends the stage, it is not an error",
        );
        if stopped {
            break;
        }
    }
    assert!(stopped, "the stage must stop once retry_limit is exhausted");
    assert_eq!(stepper.termination_code(), "");
    // The timestep controller set `timestep_limits` (`timestep.f90:47`), so
    // `terminate_normal_evolve_loop` does not run (`run_star_support.f90:254`).
    assert_eq!(
        model.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );
    let _ = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, false)
        .expect("finish retry_limit");
    assert!(!tmp.root.join("stage_end.mod").is_file());
}

/// `extras_check_model` returning `retry` leaves `result_reason` normal
/// (`run_star_support.f90:212`, `evolve.f90:2007, 2016`), so when it exhausts
/// `retry_limit` the loop ends with `terminate_normal_evolve_loop`
/// (`run_star_support.f90:254-258`): the finished step is kept, its history
/// row is recorded, no termination code is set, and the termination model is
/// saved.
#[test]
fn test_stage_stepper_extras_check_retry_exhaustion_runs_the_normal_terminate()
{
    struct AlwaysRetryCheckExtras;
    impl StarExtras for AlwaysRetryCheckExtras {
        fn extras_check_model(
            &mut self,
            _m: &mut StarModel,
        ) -> ExtrasDirective {
            ExtrasDirective::Retry
        }
    }

    let (tmp, bundle, mut model, _) = setup_stage(
        "extras_check_retry_limit",
        "",
        "max_model_number = 10\n  retry_limit = 1\n",
    );
    let mut extras = AlwaysRetryCheckExtras;
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin extras_check_retry");
    assert!(stepper
        .step(&mut model, &mut extras, None)
        .expect("retry exhaustion ends the stage"));
    assert_eq!(stepper.termination_code(), "");
    assert_eq!(model.aux.step_hist.result_reason, ResultReason::Normal);
    assert_eq!(model.model_number, 1, "the finished step is kept");
    assert_eq!(stepper.history_rows.len(), 1, "its history row is recorded");
    let (report, terminated_by_extras) = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, false)
        .expect("finish extras_check_retry");
    assert!(!report.has_termination_code);
    assert!(
        !terminated_by_extras,
        "retry exhaustion is not a termination by extras_check_model"
    );
    assert!(tmp.root.join("stage_end.mod").is_file());
}

#[test]
fn test_stage_stepper_max_number_retries_preserves_result_reason_and_skips_saves(
) {
    struct AlwaysRetryExtras;
    impl StarExtras for AlwaysRetryExtras {
        fn other_timestep_limit(
            &mut self,
            _m: &mut StarModel,
            _skip_hard_limit: bool,
            _dt: f64,
        ) -> (ExtrasDirective, f64) {
            (ExtrasDirective::Retry, 0.0)
        }
    }

    let (tmp, bundle, mut model, _) = setup_stage(
        "max_retries_preserves_reason",
        "save_photo_when_terminate = .true.\n  save_photo_filename = 'term.photo'\n",
        "max_model_number = 10\n  max_number_retries = 1\n  use_other_timestep_limit = .true.\n",
    );
    let mut extras = AlwaysRetryExtras;
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin max_number_retries");
    assert!(
        !stepper
            .step(&mut model, &mut extras, None)
            .expect("step 1 advances past doing_first_model_of_run"),
        "first step should advance normally"
    );
    assert!(stepper
        .step(&mut model, &mut extras, None)
        .expect("step 2 stops at max_number_retries"));
    assert_eq!(stepper.termination_code(), "max_number_retries");
    assert_eq!(
        model.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );
    let _ = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, false)
        .expect("finish max_number_retries");
    assert!(!tmp.root.join("stage_end.mod").is_file());
    assert!(!tmp.root.join("term.photo").exists());
}

/// `extras_check_model` returning `terminate` with no code set.
struct UnsetCodeTerminateExtras;

impl StarExtras for UnsetCodeTerminateExtras {
    fn extras_check_model(&mut self, _m: &mut StarModel) -> ExtrasDirective {
        ExtrasDirective::Terminate(String::new())
    }
}

#[test]
fn test_extras_terminate_without_code_saves_despite_required_code_string() {
    // A hook that returns `terminate` without setting `s% termination_code`
    // leaves it 0, so `termination_code_string_okay` is `.true.`
    // (`star/job/run_star_support.f90:830-831`) and the termination model
    // is saved even though `required_termination_code_string` names
    // another code (`5M_cepheid_blue_loop`).
    let (tmp, bundle, mut model, _) = setup_stage(
        "unset_code",
        "required_termination_code_string(1) = 'max_age'\n",
        "",
    );
    let mut extras = UnsetCodeTerminateExtras;
    let stepper = run_stepper_to_stop(&mut model, &bundle, &mut extras, None);
    assert_eq!(stepper.termination_code(), "extras_check_model");
    assert!(!stepper.termination_code_is_set);
    let (rep, by_extras) = stepper
        .finish_inner_with_stepdump(&mut model, &mut extras, true, true)
        .expect("finish unset-code terminate");
    assert!(by_extras);
    assert_eq!(rep.termination_code, "extras_check_model");
    assert!(rep.termination_code_opt().is_none());
    assert!(tmp.root.join("stage_end.mod").is_file());
}

#[test]
fn test_empty_photo_directory_fails_like_mesa_mkdir_of_empty_name() {
    // `output_to_file` calls `mkdir('')`, which fails and stops the run
    // with `mesa_error` (`star/private/evolve_support.f90:291`,
    // `utils/public/utils_lib.f90:856-861`); nothing is written.
    let (tmp, _bundle, mut model, _) = setup_stage("empty_photo_dir", "", "");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.photo_directory = String::new();
    }).unwrap();
    let res = write_photo_to_case_dir(
        &model,
        &tmp.root,
        "",
        &crate::io::photo_mesa_build::MesaPhotoContext::default(),
    );
    assert!(
        matches!(&res, Err(StarError::IoError(msg)) if msg.contains("mkdir failed for ''")),
        "{res:?}"
    );
}

#[test]
fn test_photo_writes_tracked_run_counters_in_photo_out_order() {
    // `output_star_photo` writes the setvars, relax and attempt counters in
    // `star/private/photo_out.f90:105-118` order, the step totals from where
    // `count_step_part1` and `count_step_part2` count them, and
    // `read_star_photo` restores every one (`photo_in.f90:179-188`).
    let (_tmp, _bundle, mut model, _) = setup_stage("photo_counters", "", "");
    let rc = &mut model.run_counters;
    rc.num_skipped_setvars = 1;
    rc.num_setvars = 3;
    rc.total_num_solver_relax_iterations = 5;
    rc.total_num_solver_relax_calls_made = 7;
    rc.total_num_solver_calls_converged = 8;
    rc.total_num_solver_relax_calls_converged = 9;
    let sh = &mut model.aux.step_hist;
    sh.total_step_attempts = 10;
    sh.total_relax_step_attempts = 11;
    sh.total_step_retries = 12;
    sh.total_relax_step_retries = 13;
    sh.total_step_redos = 14;
    sh.total_relax_step_redos = 15;
    sh.total_steps_finished = 16;
    sh.total_relax_steps_finished = 17;
    let bytes = crate::io::photo_mesa_build::mesa_star_photo_bytes(
        &model,
        &crate::io::photo_mesa_build::MesaPhotoContext::default(),
        "x000",
    )
    .expect("photo bytes");
    let p = crate::io::photo_mesa::MesaStarPhoto::decode(&bytes)
        .expect("decode photo");
    let c = p.counters;
    assert_eq!((c[0], c[2]), (1, 3));
    assert_eq!(c[4], 5);
    assert_eq!(&c[6..17], &[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);
}

#[test]
fn test_before_step_loop_turns_on_v_flag_at_center_ye_limit() {
    // `center_ye <= center_ye_limit_for_v_flag` with neither `v_flag` nor
    // `u_flag` calls `star_set_v_flag(id, .true., ierr)`
    // (`star/job/run_star_support.f90:613-621`); the default limit is 0.45
    // (`star/defaults/star_job.defaults:1519`).
    let (_tmp, _bundle, mut model, mut extras) =
        setup_stage("center_ye_v_flag", "", "");
    assert!(!model.controls.v_flag && !model.controls.u_flag);
    assert_eq!(model.job.center_ye_limit_for_v_flag, 0.45);
    before_step_loop_tail(&mut model, &mut extras, 0.46).expect("above limit");
    assert!(!model.controls.v_flag);
    before_step_loop_tail(&mut model, &mut extras, 0.45).expect("at limit");
    assert!(model.controls.v_flag);
    assert_eq!(model.v.len(), model.nz);
}

#[test]
fn test_before_step_loop_rsp2_flag_change_reaches_set_rsp2_flag() {
    // `change_RSP2_flag_at_model_number` reached at this model calls
    // `star_set_RSP2_flag(id, new_RSP2_flag, ierr)`
    // (`star/job/run_star_support.f90:623-628`). A model without `mlt_vc`
    // fails there as upstream does (`star/private/set_flags.f90:384-387`).
    let (_tmp, _bundle, mut model, mut extras) =
        setup_stage("rsp2_flag_change", "", "");
    assert!(!model.controls.rsp2_flag);
    model.aux.have_mlt_vc = false;
    {
        let val_rhs = isize::try_from(model.model_number).expect("model number");
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.change_rsp2_flag_at_model_number = val_rhs;
        }).unwrap();
    }
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2.new_rsp2_flag = true;
    }).unwrap();
    let err = before_step_loop_tail(&mut model, &mut extras, 0.5)
        .expect_err("set_rsp2_flag true requires mlt_vc");
    assert!(err.to_string().contains("set_flags.f90:384-387"), "{err}");
}

#[test]
fn test_do_saves_writes_the_model_for_save_model_number() {
    // `do_saves` writes `save_model_filename` when the model number equals
    // `save_model_number` (`star/job/run_star_support.f90:1270-1274`).
    let (tmp, bundle, mut model, mut extras) =
        setup_stage("do_saves_model", "", "");
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin stepper");
    {
        let val_rhs = isize::try_from(model.model_number).expect("model number");
        model.override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.save_model_number = val_rhs;
        }).unwrap();
    }
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_filename = String::from("mid.mod");
    }).unwrap();
    stepper
        .do_saves(&mut model, &mut extras, None)
        .expect("do_saves");
    assert!(tmp.root.join("mid.mod").is_file());
    // A model number that matches nothing writes nothing.
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_filename = String::from("other.mod");
        ctl_mut.save_model_number = -111;
    }).unwrap();
    stepper
        .do_saves(&mut model, &mut extras, None)
        .expect("do_saves");
    assert!(!tmp.root.join("other.mod").exists());
}

#[test]
fn test_stop_file_ends_the_run_before_a_step() {
    // `stop_is_requested` on a multiple of 100 with the file present:
    // `result = terminate` before `star_evolve_step`, and no termination
    // code (`star/job/run_star_support.f90:204-208, 1137-1148`).
    let (tmp, bundle, mut model, mut extras) = setup_stage("stop_file", "", "");
    let mut stepper =
        StageStepper::begin(&mut model, &bundle, &mut extras, None, None)
            .expect("begin stepper");
    assert!(!stepper
        .step(&mut model, &mut extras, None)
        .expect("first step"));
    model.model_number = 200;
    fs::write(tmp.root.join("stop_if_this_file_exists"), "")
        .expect("stop file");
    assert!(stepper.step(&mut model, &mut extras, None).expect("step"));
    assert_eq!(model.model_number, 200);
    assert!(!stepper.termination_code_is_set);
}

#[test]
fn test_direct_save_profile_syncs_photo_filenames_when_hist_and_prof_not_due() {
    let (tmp, _bundle, mut model, extras) =
        setup_stage("direct_save_profile_photo_names", "", "");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.history_interval = 50;
        ctl_mut.output.profile_interval = 50;
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.write_controls_info_with_profile = false;
    }).unwrap();
    model.model_number = 7;
    model.aux.step_hist.need_to_update_history_now = false;
    model.aux.step_hist.need_to_save_profiles_now = false;

    let mut lw = crate::io::logs_writer::StarLogsWriter::for_stage(
        &model, &tmp.root, &tmp.root, None, None,
    )
    .expect("logs writer");
    let specs = crate::io::profile::resolve_star_profile_columns(
        &model,
        Some(&tmp.root),
    )
    .expect("profile specs");
    let ctx = crate::io::report::StepReportContext::compute_checked(&model)
        .expect("step report ctx");
    let log_dir = tmp.root.join(model.controls.output.log_directory.trim());
    let mut index = crate::io::profile::ProfilesIndex::default();
    let saved = crate::state::star_lib_io::save_profile(
        &mut index,
        &mut model,
        3,
        &specs,
        &ctx,
        &log_dir,
        &[],
        &[],
        &crate::io::profile::ProfileEvalExtras::default(),
    )
    .expect("direct save_profile");
    assert!(saved.is_some());
    assert_eq!(
        model.aux.step_hist.last_direct_saved_profile_number,
        Some(1)
    );

    // Neither history nor profile is due on model 7, yet the direct profile
    // save must still populate `MesaPhotoContext::filenames`.
    assert!(!lw.is_history_due(&model, false, false));
    assert!(!lw.is_profile_due(&model, false, false));
    super::super::helpers::record_logs_step_with_extras(
        &mut lw, &mut model, &extras, false, false, true,
    )
    .expect("record_logs_step_with_extras");
    assert_eq!(model.aux.step_hist.last_direct_saved_profile_number, None);

    let mut photo_ctx =
        crate::io::photo_mesa_build::MesaPhotoContext::default();
    lw.update_photo_context(&mut photo_ctx)
        .expect("update_photo_context");
    assert_eq!(photo_ctx.filenames[0], "LOGS/controls1.data");
    assert_eq!(photo_ctx.filenames[1], "LOGS/profile1.mod");
    assert_eq!(photo_ctx.filenames[2], "LOGS/profile1.data");
    assert_eq!(photo_ctx.filenames[3], "");
}

#[derive(Default)]
struct CaptureSaveNumbersExtras {
    model_save_num: Option<isize>,
    photo_save_num: Option<isize>,
    pulse_save_num: Option<i64>,
    nml_model_save: Option<String>,
    nml_photo_save: Option<String>,
    nml_pulse_save: Option<String>,
}

impl StarExtras for CaptureSaveNumbersExtras {
    fn extras_after_evolve(
        &mut self,
        m: &mut StarModel,
    ) -> Result<(), StarError> {
        self.model_save_num = Some(m.job.save_model_number);
        self.photo_save_num = Some(m.job.save_photo_number);
        self.pulse_save_num = Some(m.job.save_pulse_data_for_model_number);
        self.nml_model_save =
            Some(crate::state::star_lib_ext::star_get_star_job_namelist(
                m,
                "save_model_number",
            )?);
        self.nml_photo_save =
            Some(crate::state::star_lib_ext::star_get_star_job_namelist(
                m,
                "save_photo_number",
            )?);
        self.nml_pulse_save =
            Some(crate::state::star_lib_ext::star_get_star_job_namelist(
                m,
                "save_pulse_data_for_model_number",
            )?);
        Ok(())
    }
}

#[test]
fn test_1920_termination_mutates_save_numbers_before_extras_after_evolve() {
    let tmp = TempCaseGuard::new("1920_mutate_all");
    let inlist_path = tmp.root.join("inlist");
    fs::write(
        &inlist_path,
        "&star_job\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 'term.mod'\n\
           save_photo_when_terminate = .true.\n\
           save_photo_filename = 'term.photo'\n\
           save_pulse_data_when_terminate = .true.\n\
           save_pulse_data_filename = 'term.gyre'\n\
           required_termination_code_string(1) = 'max_model_number'\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 2\n\
           photo_interval = -1\n\
           pulse_data_format = 'GYRE'\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut extras = CaptureSaveNumbersExtras::default();
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init model");
    let rep = run_inlist_stage(&mut model, &bundle, &mut extras, None)
        .expect("run stage");
    assert_eq!(rep.termination_code, "max_model_number");
    assert_eq!(model.model_number, 2);
    assert_eq!(extras.model_save_num, Some(2));
    assert_eq!(extras.photo_save_num, Some(2));
    assert_eq!(extras.pulse_save_num, Some(2));
    assert_eq!(extras.nml_model_save.as_deref(), Some("2"));
    assert_eq!(extras.nml_photo_save.as_deref(), Some("2"));
    assert_eq!(extras.nml_pulse_save.as_deref(), Some("2"));
    assert_eq!(model.job.save_model_number, 2);
    assert_eq!(model.job.save_photo_number, 2);
    assert_eq!(model.job.save_pulse_data_for_model_number, 2);
    assert!(tmp.root.join("term.mod").is_file());
    assert!(tmp.root.join("term.photo").is_file());
    assert!(tmp.root.join("term.gyre").is_file());
}

#[test]
fn test_1920_termination_save_numbers_gate_on_code_flags_and_normal_reason() {
    // 1. Non-matching `required_termination_code_string` leaves `save_model_number`
    //    and `save_photo_number` unmutated, while `save_pulse_data_when_terminate`
    //    is not gated on termination code string (`run_star_support.f90:789-794`).
    let tmp_mis = TempCaseGuard::new("1920_mismatch");
    let inlist_mis = tmp_mis.root.join("inlist");
    fs::write(
        &inlist_mis,
        "&star_job\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 'withheld.mod'\n\
           save_photo_when_terminate = .true.\n\
           save_photo_filename = 'withheld.photo'\n\
           save_pulse_data_when_terminate = .true.\n\
           save_pulse_data_filename = 'pulse_mis.gyre'\n\
           required_termination_code_string(1) = 'max_age'\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 2\n\
           photo_interval = -1\n\
           pulse_data_format = 'GYRE'\n\
         /\n",
    )
    .expect("write mismatch inlist");
    let bundle_mis =
        InlistBundle::from_file(&inlist_mis).expect("parse mismatch inlist");
    let mut extras_mis = CaptureSaveNumbersExtras::default();
    let mut model_mis =
        init_or_update_model_from_bundle(&bundle_mis, None, &mut extras_mis)
            .expect("init mismatch model");
    let rep_mis =
        run_inlist_stage(&mut model_mis, &bundle_mis, &mut extras_mis, None)
            .expect("run mismatch stage");
    assert_eq!(rep_mis.termination_code, "max_model_number");
    assert_eq!(extras_mis.model_save_num, Some(-111));
    assert_eq!(extras_mis.photo_save_num, Some(-1));
    assert_eq!(extras_mis.pulse_save_num, Some(2));
    assert_eq!(model_mis.job.save_model_number, -111);
    assert_eq!(model_mis.job.save_photo_number, -1);
    assert_eq!(model_mis.job.save_pulse_data_for_model_number, 2);
    assert!(!tmp_mis.root.join("withheld.mod").exists());
    assert!(!tmp_mis.root.join("withheld.photo").exists());
    assert!(tmp_mis.root.join("pulse_mis.gyre").is_file());

    // 2. False `save_*_when_terminate` flags keep all `save_*_number` defaults.
    let tmp_off = TempCaseGuard::new("1920_flags_off");
    let inlist_off = tmp_off.root.join("inlist");
    fs::write(
        &inlist_off,
        "&star_job\n\
           save_model_when_terminate = .false.\n\
           save_photo_when_terminate = .false.\n\
           save_pulse_data_when_terminate = .false.\n\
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
    .expect("write off inlist");
    let bundle_off =
        InlistBundle::from_file(&inlist_off).expect("parse off inlist");
    let mut extras_off = CaptureSaveNumbersExtras::default();
    let mut model_off =
        init_or_update_model_from_bundle(&bundle_off, None, &mut extras_off)
            .expect("init off model");
    let _ =
        run_inlist_stage(&mut model_off, &bundle_off, &mut extras_off, None)
            .expect("run off stage");
    assert_eq!(extras_off.model_save_num, Some(-111));
    assert_eq!(extras_off.photo_save_num, Some(-1));
    assert_eq!(extras_off.pulse_save_num, Some(-111));
    assert_eq!(model_off.job.save_model_number, -111);
    assert_eq!(model_off.job.save_photo_number, -1);
    assert_eq!(model_off.job.save_pulse_data_for_model_number, -111);

    // 3. Abnormal termination (`TimestepLimits`) skips `terminate_normal_evolve_loop`
    //    and leaves all three `save_*_number` fields unmutated.
    let (tmp_abn, bundle_abn, mut model_abn, _) = setup_stage(
        "1920_abnormal",
        "save_photo_when_terminate = .true.\n  save_photo_filename = 'abn.photo'\n  \
         save_pulse_data_when_terminate = .true.\n  save_pulse_data_filename = 'abn.gyre'\n",
        "max_model_number = 10\n  varcontrol_target = 1.0d-12\n  min_allowed_varcontrol_target = 1.0d-4\n",
    );
    let mut extras_abn = CaptureSaveNumbersExtras::default();
    let _ =
        run_inlist_stage(&mut model_abn, &bundle_abn, &mut extras_abn, None)
            .expect("run abnormal stage");
    assert_eq!(
        model_abn.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );
    assert_eq!(extras_abn.model_save_num, Some(-111));
    assert_eq!(extras_abn.photo_save_num, Some(-1));
    assert_eq!(extras_abn.pulse_save_num, Some(-111));
    assert!(!tmp_abn.root.join("stage_end.mod").exists());
    assert!(!tmp_abn.root.join("abn.photo").exists());
    assert!(!tmp_abn.root.join("abn.gyre").exists());

    // 4. Blank `save_model_filename` and blank `save_photo_filename` still
    //    mutate `save_model_number` and `save_photo_number` (`run_star_support.f90:789-792`).
    let (tmp_blank, bundle_blank, mut model_blank, mut extras_blank) =
        setup_stage(
            "1920_blank_names",
            "save_photo_when_terminate = .true.\n  save_photo_filename = ''\n",
            "max_model_number = 2\n",
        );
    model_blank.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.save_model_filename.clear();
    }).unwrap();
    let stepper_blank = run_stepper_to_stop(
        &mut model_blank,
        &bundle_blank,
        &mut extras_blank,
        None,
    );
    let _ = stepper_blank
        .finish(&mut model_blank, &mut extras_blank)
        .expect("finish blank names");
    assert_eq!(model_blank.job.save_model_number, 2);
    assert_eq!(model_blank.job.save_photo_number, 2);
    assert!(tmp_blank.root.join("photos").join("x002").is_file());
}
