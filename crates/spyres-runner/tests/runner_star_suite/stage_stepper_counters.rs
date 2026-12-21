// SPDX-License-Identifier: GPL-3.0-or-later
//! Run counters of stages run through the resumable stage stepper.
//!
//! A stage reports the counters of its model when it ended
//! (`StageCounters::of_model`), as MESA writes each inlist's counters to
//! `testhub.yml` from `extras_after_evolve` (`star/job/
//! test_suite_extras.inc:16-57`). In a multi-star run every star reaches
//! `after_evolve_loop` (`star/job/multi_stars_extras.inc:91-101`), including
//! a star the loop stopped, so each star reports its counters.

#![forbid(unsafe_code)]

use spyres_runner::{run_test_suite_case_with_extras};
use std::fs;
use std::path::PathBuf;

use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::{run_inlist_stage, DefaultStarExtras, StageCounters, StarLogsOptions};

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "spyres_star_stepper_counters_{tag}_{}",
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

fn star_inlist(mass: f64, max_model: u32) -> String {
    format!(
        "&star_job\n/\n\
         &kap\n  Zbase = 0.02d0\n/\n\
         &controls\n  initial_mass = {mass:.1}d0\n  \
         max_model_number = {max_model}\n  photo_interval = -1\n/\n"
    )
}

#[test]
fn single_stage_reports_counters_of_its_model_at_stage_end() {
    let tmp = TempCaseGuard::new("single");
    let inlist_path = tmp.root.join("inlist");
    fs::write(&inlist_path, star_inlist(1.0, 3)).expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut extras = DefaultStarExtras;
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init model");
    let rep = run_inlist_stage(&mut model, &bundle, &mut extras, None)
        .expect("run stage");
    assert_eq!(rep.termination_code, "max_model_number");
    assert_eq!(rep.counters, Some(StageCounters::of_model(&model)));
    let c = rep.counters.expect("stage counters");
    assert_eq!(c.num_retries, model.num_retries);
    assert!(c.total_num_solver_iterations > 0);
    assert!(c.total_num_solver_calls.is_some_and(|n| n > 0));
}

#[test]
fn two_star_run_reports_counters_for_finished_and_force_stopped_star() {
    let tmp = TempCaseGuard::new("two_star");
    fs::write(tmp.root.join("rn"), "#!/usr/bin/env bash\ndo_one\n")
        .expect("write rn");
    // `stop_when_1st_finishes` defaults to `.true.`: star 1 ends normally at
    // model 3 and the loop stops star 2 before its `max_model_number`.
    fs::write(
        tmp.root.join("inlist_multi_stars_job"),
        "&multi_stars_job\n  num_stars = 2\n  \
         inlist_names(1) = 'inlist_star1'\n  \
         inlist_names(2) = 'inlist_star2'\n/\n",
    )
    .expect("write inlist_multi_stars_job");
    fs::write(tmp.root.join("inlist_star1"), star_inlist(1.0, 3))
        .expect("write inlist_star1");
    fs::write(tmp.root.join("inlist_star2"), star_inlist(1.0, 50))
        .expect("write inlist_star2");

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
                &mut DefaultStarExtras,
            )
        },
    )
    .expect("two-star case runs");
    assert!(rep.passed);
    assert_eq!(rep.stages.len(), 2);
    assert_eq!(rep.stages[0].termination_code, "max_model_number");
    assert_eq!(rep.stages[1].termination_code, "forced_stop");
    for st in &rep.stages {
        let c = st.counters.expect("each star reports its counters");
        assert!(c.total_num_solver_iterations > 0, "{}", st.inlist_name);
        assert!(c.total_num_solver_calls.is_some());
    }
    // Both stars start from the same model at age 0, so the youngest-first
    // loop (`star/job/multi_stars_extras.inc:111-126`, first star on a tie)
    // alternates 1, 2, 1, 2, 1: star 1 reaches `max_model_number = 3` on its
    // third step, after star 2 has taken two.
    let steps: Vec<usize> = rep.stages.iter().map(|s| s.steps_taken).collect();
    assert_eq!(steps, [3, 2]);
}

/// Writes a two-star case whose job adds `job_extra` to
/// `&multi_stars_job`.
fn write_two_star_case(
    root: &std::path::Path,
    job_extra: &str,
    star1: &str,
    star2: &str,
) {
    fs::write(root.join("rn"), "#!/usr/bin/env bash\ndo_one\n")
        .expect("write rn");
    fs::write(
        root.join("inlist_multi_stars_job"),
        format!(
            "&multi_stars_job\n  num_stars = 2\n  \
             inlist_names(1) = 'inlist_star1'\n  \
             inlist_names(2) = 'inlist_star2'\n{job_extra}/\n"
        ),
    )
    .expect("write inlist_multi_stars_job");
    fs::write(root.join("inlist_star1"), star1).expect("write inlist_star1");
    fs::write(root.join("inlist_star2"), star2).expect("write inlist_star2");
}

fn run_case(
    root: &std::path::Path,
) -> spyres_star::inlist::runner::CaseRunReport {
    let cache_dir = root.join(".test_rates_cache");
    spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        &cache_dir,
        || {
            run_test_suite_case_with_extras(
                root,
                true,
                None,
                false,
                StarLogsOptions::default(),
                InlistLoadOptions::default(),
                &mut DefaultStarExtras,
            )
        },
    )
    .expect("two-star case runs")
}

#[test]
fn two_star_run_stops_every_star_once_youngest_reaches_stopping_age() {
    let tmp = TempCaseGuard::new("stopping_age");
    // Neither star reaches `max_model_number`; the loop ends when the
    // youngest unfinished star is at least `stopping_age` old
    // (`star/job/multi_stars_extras.inc:74-77`).
    let stopping_age = STOPPING_AGE_YR;
    write_two_star_case(
        &tmp.root,
        &format!("  stopping_age = {STOPPING_AGE_NML}\n"),
        &star_inlist(1.0, 50),
        &star_inlist(1.0, 50),
    );
    let rep = run_case(&tmp.root);
    assert!(rep.passed);
    assert_eq!(rep.stages.len(), 2);
    for st in &rep.stages {
        assert_eq!(st.termination_code, "forced_stop", "{}", st.inlist_name);
        assert!(
            st.final_history.star_age >= stopping_age,
            "{}: {} < {stopping_age}",
            st.inlist_name,
            st.final_history.star_age
        );
        assert!(st.steps_taken < 50, "{}", st.inlist_name);
    }
    let steps: Vec<usize> = rep.stages.iter().map(|s| s.steps_taken).collect();
    assert_eq!(steps, STOPPING_AGE_STEPS);
}

/// `stopping_age` (years, also as a namelist literal) and the steps each
/// star takes to reach it: both stars step to ages 1e5, 2.2e5, 3.64e5,
/// 5.368e5, 7.4416e5, 9.92992e5 and 1.2915904e6 yr (`dt` grows by 1.2 per
/// step), so each passes 1e6 yr on its seventh step.
const STOPPING_AGE_YR: f64 = 1.0e6;
const STOPPING_AGE_NML: &str = "1d6";
const STOPPING_AGE_STEPS: [usize; 2] = [7, 7];

#[test]
fn two_star_run_without_stop_when_1st_finishes_runs_every_star_to_its_end() {
    let tmp = TempCaseGuard::new("all_finish");
    // With `stop_when_1st_finishes = .false.` the loop goes on after star 1
    // terminates normally (`star/job/multi_stars_extras.inc:82-87`) until
    // star 2 terminates too; star 1 makes its termination model save in its
    // own step (`star/job/run_star_support.f90:252-257,791-792`).
    let star1 = star_inlist(1.0, 3).replace(
        "&star_job\n/",
        "&star_job\n  save_model_when_terminate = .true.\n  \
         save_model_filename = 'star1_final.mod'\n/",
    );
    write_two_star_case(
        &tmp.root,
        "  stop_when_1st_finishes = .false.\n",
        &star1,
        &star_inlist(1.0, 6),
    );
    let rep = run_case(&tmp.root);
    assert!(rep.passed);
    assert_eq!(rep.stages.len(), 2);
    for st in &rep.stages {
        assert_eq!(
            st.termination_code, "max_model_number",
            "{}",
            st.inlist_name
        );
    }
    // Both stars start at model 0, so each takes `max_model_number` steps.
    let steps: Vec<usize> = rep.stages.iter().map(|s| s.steps_taken).collect();
    assert_eq!(steps, [3, 6]);
    // The saved model is star 1's terminal state (model 3), not a later one:
    // star 2 runs on to model 6 in the same loop.
    let saved = std::fs::read_to_string(tmp.root.join("star1_final.mod"))
        .expect("star 1's termination model is written");
    let model_number: Option<u64> = saved.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next() == Some("model_number"))
            .then(|| it.next().and_then(|v| v.parse().ok()))
            .flatten()
    });
    assert_eq!(model_number, Some(3));
}
