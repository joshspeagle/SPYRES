// SPDX-License-Identifier: GPL-3.0-or-later
//! The start of a case run without `STAR_START`
//! ([`spyres_next_lab::intake::start::default_start`]): the case's own
//! start switch in MESA's order (`do_load1_star`,
//! `star/job/run_star_support.f90:1621-1702`), one test per branch.

use std::path::{Path, PathBuf};

use spyres_next_lab::intake::start::default_start;
use spyres_next_lab::intake::CaseConfig;

fn mesa_dir() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

/// A scratch case with `star_job` as its `&star_job` body.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str, star_job: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres-default-start-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).expect("mkdir");
        std::fs::write(dir.join("src/run_star_extras.f90"), "! none\n")
            .expect("extras");
        std::fs::copy(
            mesa_dir().join("star/test_suite/timing/standard_zams.mod"),
            dir.join("ok.mod"),
        )
        .expect("copy mod");
        std::fs::write(
            dir.join("inlist"),
            format!("&star_job\n{star_job}/\n&controls\n/\n"),
        )
        .expect("inlist");
        Self(dir)
    }

    fn start(&self) -> Result<(&'static str, String), String> {
        let c = CaseConfig::read(&self.0.join("inlist"), &mesa_dir())
            .expect("read");
        default_start(&c.report)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(Path::new(&self.0));
    }
}

#[test]
fn a_case_without_a_start_switch_starts_from_mesas_zams_model() {
    let (s, why) = Scratch::new("zams", "").start().expect("start");
    assert_eq!(s, "zams");
    assert!(why.contains("1698-1700"), "{why}");
}

#[test]
fn a_case_that_loads_a_saved_model_starts_from_it() {
    let job = "  load_saved_model = .true.\n  load_model_filename = 'ok.mod'\n";
    let (s, why) = Scratch::new("mod", job).start().expect("start");
    assert_eq!(s, "mod");
    assert!(why.contains("load_saved_model"), "{why}");
}

#[test]
fn a_case_that_creates_a_pre_main_sequence_model_starts_from_it() {
    let job = "  create_pre_main_sequence_model = .true.\n";
    let (s, why) = Scratch::new("prems", job).start().expect("start");
    assert_eq!(s, "prems");
    assert!(why.contains("create_pre_main_sequence_model"), "{why}");
}

#[test]
fn a_case_that_creates_an_initial_model_starts_from_it() {
    let job = "  create_initial_model = .true.\n";
    let (s, why) = Scratch::new("initial", job).start().expect("start");
    assert_eq!(s, "initial_model");
    assert!(why.contains("create_initial_model"), "{why}");
}

#[test]
fn a_start_the_engine_does_not_build_is_refused_by_name() {
    for (tag, sw) in [
        ("photo", "load_saved_photo"),
        ("merger", "create_merger_model"),
        ("rsp", "create_rsp_model"),
        ("rsp2", "create_rsp2_model"),
    ] {
        let job = format!("  {sw} = .true.\n");
        let e = Scratch::new(tag, &job).start().unwrap_err();
        assert!(e.contains(sw) && e.contains("STAR_START=capture"), "{e}");
    }
}

#[test]
fn a_case_that_asks_for_two_starts_is_refused_naming_both() {
    let job =
        "  load_saved_model = .true.\n  load_model_filename = 'ok.mod'\n  \
               create_pre_main_sequence_model = .true.\n";
    let e = Scratch::new("two", job).start().unwrap_err();
    assert!(
        e.contains("load_saved_model")
            && e.contains("create_pre_main_sequence_model"),
        "{e}"
    );
}
