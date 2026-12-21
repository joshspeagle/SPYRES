// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test verifying `SPYRES_STEPDUMP` start-of-run `compare`
//! breaks the multi-stage `./rn` loop via `stage_dump_complete()` and skips
//! `extras_after_evolve` on step-dump truncation while preserving it on
//! `max_model_number` (`#1185`).

use spyres_runner::{run_test_suite_case_with_extras};
use std::fs;
use std::path::{Path, PathBuf};

use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::inlist::runner::{StarExtras, StarLogsOptions};
use spyres_star::io::stepdump;
use spyres_star::{StarError, StarModel};

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir()
            .join(format!("spyres_stepdump_env_{tag}_{}", std::process::id()));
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

#[derive(Default)]
struct RecordingAfterEvolve {
    after_evolve_calls: usize,
}

impl StarExtras for RecordingAfterEvolve {
    fn extras_after_evolve(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        self.after_evolve_calls += 1;
        Ok(())
    }
}

fn write_multi_stage_case(case_dir: &Path) {
    fs::create_dir_all(case_dir).expect("mkdir multi_case");
    fs::write(
        case_dir.join("rn"),
        "#!/usr/bin/env bash\n\
         do_one inlist_s1 stage1.mod\n\
         do_one inlist_s2 final.mod\n",
    )
    .expect("write multi rn");
    fs::write(
        case_dir.join("inlist_s1"),
        "&star_job\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 'stage1.mod'\n\
           required_termination_code_string(1) = 'max_model_number'\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 5\n\
           photo_interval = -1\n\
         /\n",
    )
    .expect("write inlist_s1");
    fs::write(
        case_dir.join("inlist_s2"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'stage1.mod'\n\
           save_model_when_terminate = .true.\n\
           save_model_filename = 'final.mod'\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 6\n\
           photo_interval = -1\n\
         /\n",
    )
    .expect("write inlist_s2");
}

fn write_single_stage_max_model_case(case_dir: &Path) {
    fs::create_dir_all(case_dir).expect("mkdir max_model_case");
    fs::write(case_dir.join("rn"), "#!/usr/bin/env bash\ndo_one inlist\n")
        .expect("write single rn");
    fs::write(
        case_dir.join("inlist"),
        "&star_job\n\
           save_model_when_terminate = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           max_model_number = 1\n\
           photo_interval = -1\n\
         /\n",
    )
    .expect("write single inlist");
}

#[test]
fn test_start_of_run_stepdump_stops_after_stage1_and_skips_after_evolve() {
    let tmp = TempDirGuard::new("multi");
    let dump_path = tmp.root.join("spyres.stepdump");
    std::env::set_var("SPYRES_STEPDUMP", &dump_path);
    std::env::set_var("SPYRES_STEPDUMP_STEPS", "2");
    std::env::remove_var("SPYRES_STEPDUMP_FIRST");
    std::env::remove_var("SPYRES_STEPDUMP_OCCURRENCE");
    std::env::remove_var("SPYRES_STEPDUMP_STAGE");

    // Multi-stage case: Stage 1 saves `stage1.mod` under `max_steps_cap = 2`;
    // Stage 2 loads `stage1.mod` and must not execute once Stage 1 completes
    // the 2-model start-of-run dump.
    let multi_dir = tmp.root.join("multi_case");
    write_multi_stage_case(&multi_dir);

    let cache_dir = tmp.root.join("rates_cache");
    let mut multi_extras = RecordingAfterEvolve::default();
    let multi_report =
        spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
            &cache_dir,
            || {
                run_test_suite_case_with_extras(
                    &multi_dir,
                    true,
                    Some(2),
                    false,
                    StarLogsOptions::default(),
                    InlistLoadOptions::default(),
                    &mut multi_extras,
                )
            },
        )
        .expect("run multi-stage compare");
    assert_eq!(multi_report.stages.len(), 1);
    assert_eq!(multi_report.total_steps, 2);
    assert_eq!(multi_report.termination_code, "max_steps_cap");
    assert_eq!(multi_extras.after_evolve_calls, 0);
    assert!(stepdump::active());
    assert!(stepdump::stage_dump_complete());
    let dump_txt = fs::read_to_string(&dump_path).expect("read stepdump");
    assert!(dump_txt.contains("CALL 1 1 "));
    assert!(dump_txt.contains("CALL 1 2 "));
    assert!(!dump_txt.contains("CALL 1 3 "));

    // Even with `stepdump::active()`, hitting `max_model_number` under
    // `max_steps_per_stage = Some(1)` preserves `extras_after_evolve`.
    let single_dir = tmp.root.join("max_model_case");
    write_single_stage_max_model_case(&single_dir);

    let mut single_extras = RecordingAfterEvolve::default();
    let single_report =
        spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
            &cache_dir,
            || {
                run_test_suite_case_with_extras(
                    &single_dir,
                    true,
                    Some(1),
                    false,
                    StarLogsOptions::default(),
                    InlistLoadOptions::default(),
                    &mut single_extras,
                )
            },
        )
        .expect("run max_model_number case");
    assert_eq!(single_report.termination_code, "max_model_number");
    assert_eq!(single_extras.after_evolve_calls, 1);
}
