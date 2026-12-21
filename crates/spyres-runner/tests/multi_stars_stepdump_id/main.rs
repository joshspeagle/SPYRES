// SPDX-License-Identifier: GPL-3.0-or-later
//! Step-dump records (`SPYRES_STEPDUMP`, `#372`) of a `multi_stars_job` run
//! carry each star's 1-based id (`star/job/multi_stars_extras.inc:37-42`,
//! `#748`) and track per-id model counters independently.
//!
//! This file holds a single test: the dump's settings are read from the
//! environment once per process.

#![forbid(unsafe_code)]

use spyres_runner::{run_test_suite_case_with_extras};
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::inlist::runner::{DefaultStarExtras, StarLogsOptions};

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "spyres_multi_stars_stepdump_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp case dir");
        Self { root }
    }
}

impl Drop for TempDirGuard {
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
fn multi_stars_job_emits_stepdump_records_for_both_stars_with_independent_ids()
{
    let tmp = TempDirGuard::new("two_stars");
    let dump = tmp.root.join("stepdump.txt");
    let rates_cache = tmp.root.join("rates_cache");
    fs::create_dir_all(&rates_cache).expect("create rates cache dir");
    fs::write(tmp.root.join("rn"), "#!/usr/bin/env bash\ndo_one\n")
        .expect("write rn");
    fs::write(
        tmp.root.join("inlist_multi_stars_job"),
        "&multi_stars_job\n  num_stars = 2\n  \
         stop_when_1st_finishes = .false.\n  \
         inlist_names(1) = 'inlist_star1'\n  \
         inlist_names(2) = 'inlist_star2'\n/\n",
    )
    .expect("write inlist_multi_stars_job");
    fs::write(tmp.root.join("inlist_star1"), star_inlist(1.0, 3))
        .expect("write inlist_star1");
    fs::write(tmp.root.join("inlist_star2"), star_inlist(1.0, 3))
        .expect("write inlist_star2");

    std::env::set_var("SPYRES_STEPDUMP", &dump);
    std::env::set_var("SPYRES_STEPDUMP_STEPS", "2");
    std::env::set_var("SPYRES_STEPDUMP_NSTARS", "2");

    let rep = spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        &rates_cache,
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
    .expect("two-star multi_stars_job runs");
    assert!(rep.passed);
    assert_eq!(rep.stages.len(), 2);

    let text = fs::read_to_string(&dump).expect("read stepdump output");
    let lines: Vec<&str> = text.lines().collect();

    let mut names_ids: Vec<&str> = lines
        .iter()
        .filter(|l| l.starts_with("NAMES "))
        .filter_map(|l| l.split_whitespace().nth(1))
        .collect();
    names_ids.sort_unstable();
    assert_eq!(
        names_ids,
        ["1", "2"],
        "both stars emit their own NAMES header once"
    );

    for id in ["1", "2"] {
        let models: BTreeSet<&str> = lines
            .iter()
            .filter_map(|l| {
                let mut parts = l.split_whitespace();
                let tag = parts.next()?;
                let rec_id = parts.next()?;
                let model = parts.next()?;
                (tag == "CALL" && rec_id == id).then_some(model)
            })
            .collect();
        assert_eq!(
            models.len(),
            2,
            "star id {id} must emit SPYRES_STEPDUMP_STEPS=2 distinct models, \
             got {models:?}"
        );
    }

    let done_positions: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, &l)| (l == "DONE").then_some(idx))
        .collect();
    assert_eq!(done_positions.len(), 1, "expected a single DONE line");
    let done_idx = done_positions[0];
    for id in ["1", "2"] {
        let last_call = lines
            .iter()
            .rposition(|l| l.starts_with(&format!("CALL {id} ")))
            .expect("CALL record present");
        assert!(
            done_idx > last_call,
            "DONE (line {done_idx}) must follow star {id}'s last CALL \
             (line {last_call})"
        );
    }
    assert!(
        !lines[done_idx + 1..]
            .iter()
            .any(|l| l.starts_with("NAMES ") || l.starts_with("CALL ")),
        "no records may appear after DONE"
    );
}
