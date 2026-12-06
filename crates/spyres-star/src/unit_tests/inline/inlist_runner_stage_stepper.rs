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
