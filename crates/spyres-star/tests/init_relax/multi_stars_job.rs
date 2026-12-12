// SPDX-License-Identifier: GPL-3.0-or-later
//! `inlist_multi_stars_job` is read as upstream's `read_controls`
//! (`star/job/multi_stars_extras.inc:128-171`), with explicit errors where
//! upstream cannot run.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_star::{
    parse_rn_stages_with_multi_stars, read_multi_stars_job, RnStage,
};

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(job: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("spyres_multi_stars_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp test dir");
        fs::write(path.join("rn"), "do_one\n").expect("write rn");
        fs::write(path.join("inlist_multi_stars_job"), job)
            .expect("write inlist_multi_stars_job");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const TWIN: &str = "&multi_stars_job
   num_stars = 2
   inlist_names(1) = 'inlist_star1_header'
   inlist_names(2) = 'inlist_star2_header'
   restart_names(1) = 'x050'
   restart_names(2) = 'x150'
   which_for_pgstar = -1
   stopping_age = 1.013e7
   stop_when_1st_finishes = .false.
/
";

#[test]
fn two_star_job_expands_to_one_stage_per_star_with_stopping_age() {
    let dir = TempDirGuard::new(TWIN);
    let (stages, job) =
        parse_rn_stages_with_multi_stars(dir.path(), true).expect("parse");
    let job = job.expect("multi_stars_job read");
    assert_eq!(job.num_stars, 2);
    assert_eq!(job.stopping_age, 1.013e7);
    assert!(!job.stop_when_1st_finishes);
    assert_eq!(job.first_stage, 0);
    let inlists: Vec<&str> = stages
        .iter()
        .map(|s| match s {
            RnStage::DoOne { inlist, .. } => inlist.as_str(),
            RnStage::CopyCheckpoint { .. } => "cp",
        })
        .collect();
    assert_eq!(inlists, ["inlist_star1_header", "inlist_star2_header"]);
}

#[test]
fn only_the_first_num_stars_inlist_names_are_run() {
    let job = TWIN.replace("num_stars = 2", "num_stars = 1");
    let job = job.replace(
        "stop_when_1st_finishes = .false.",
        "stop_when_1st_finishes = .true.",
    );
    let dir = TempDirGuard::new(&job);
    let job = read_multi_stars_job(dir.path()).expect("one star is runnable");
    assert_eq!(job.inlist_names, ["inlist_star1_header"]);
}

#[test]
fn stopping_age_defaults_to_1d99() {
    let job = TWIN.replace("   stopping_age = 1.013e7\n", "");
    let dir = TempDirGuard::new(&job);
    assert_eq!(
        read_multi_stars_job(dir.path()).unwrap().stopping_age,
        1.0e99
    );
}

#[test]
fn stop_when_1st_finishes_defaults_to_true() {
    // `multi_stars_extras.inc:142`.
    let job = TWIN.replace("   stop_when_1st_finishes = .false.\n", "");
    let dir = TempDirGuard::new(&job);
    assert!(
        read_multi_stars_job(dir.path())
            .unwrap()
            .stop_when_1st_finishes
    );
}

#[test]
fn restart_flag_and_restart_names_are_read() {
    // `okay_to_restart = restart_flag` and `restart_names(i)`, `'undefined'`
    // when unset (`multi_stars_extras.inc:35, 50-53, 135`).
    let job = TWIN
        .replace("num_stars = 2", "num_stars = 2\n   restart_flag = .true.");
    let dir = TempDirGuard::new(&job);
    let ms = read_multi_stars_job(dir.path()).unwrap();
    assert!(ms.restart_flag);
    assert_eq!(ms.restart_names, ["x050", "x150"]);
    let dir = TempDirGuard::new(TWIN);
    assert!(!read_multi_stars_job(dir.path()).unwrap().restart_flag);
}

#[test]
fn num_stars_outside_one_to_max_is_rejected() {
    for n in ["0", "11"] {
        let job = TWIN.replace("num_stars = 2", &format!("num_stars = {n}"));
        let dir = TempDirGuard::new(&job);
        let err = read_multi_stars_job(dir.path()).unwrap_err().to_string();
        assert!(err.contains("num_stars"), "{n}: {err}");
    }
}

#[test]
fn unknown_multi_stars_job_key_is_rejected() {
    let job =
        TWIN.replace("num_stars = 2", "num_stars = 2\n   stoping_age = 1d7");
    let dir = TempDirGuard::new(&job);
    let err = read_multi_stars_job(dir.path()).unwrap_err().to_string();
    assert!(err.contains("stoping_age"), "{err}");
}

#[test]
fn fewer_inlist_names_than_num_stars_is_rejected() {
    let job = TWIN.replace("   inlist_names(2) = 'inlist_star2_header'\n", "");
    let dir = TempDirGuard::new(&job);
    let err = read_multi_stars_job(dir.path()).unwrap_err().to_string();
    assert!(err.contains("inlist_names"), "{err}");
}
