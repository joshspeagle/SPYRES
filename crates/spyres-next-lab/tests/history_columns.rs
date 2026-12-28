// SPDX-License-Identifier: GPL-3.0-or-later
//! The case's history columns that a run does not write
//! ([`spyres_next_lab::intake::history_columns_not_written`]): named one
//! by one, following `include` lines and MESA's default list as
//! `history_specs.f90` does.

use std::path::PathBuf;

use spyres_next_lab::intake::{history_columns_not_written, CaseConfig};

fn mesa_dir() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

/// A scratch case directory with `files` and an inlist whose `&star_job`
/// body is `job`; removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str, job: &str, files: &[(&str, &str)]) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "spyres-history-columns-{tag}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(dir.join("src")).expect("mkdir");
        std::fs::write(dir.join("src/run_star_extras.f90"), "! none\n")
            .expect("extras");
        for (name, text) in files {
            std::fs::write(dir.join(name), text).expect("file");
        }
        std::fs::write(
            dir.join("inlist"),
            format!("&star_job\n{job}/\n&controls\n/\n"),
        )
        .expect("inlist");
        Self(dir)
    }

    fn missing(&self, written: &[&str]) -> Vec<String> {
        let header = self.0.join("inlist");
        let c = CaseConfig::read(&header, &mesa_dir()).expect("read");
        history_columns_not_written(&c.report, &header, &mesa_dir(), written)
            .expect("columns")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_listed_columns_not_written_are_named_with_their_file() {
    let s = Scratch::new(
        "named",
        "  history_columns_file = 'cols.list'\n",
        &[
            (
                "cols.list",
                "! a comment\n  model_number\n  log_Teff ! trailing\n  \
                 log_abs_mdot\n  center h1\n  include 'more.list'\n",
            ),
            ("more.list", "  star_age\n  surf_avg_omega\n"),
        ],
    );
    let m = s.missing(&["model_number", "log_teff", "star_age", "center_h1"]);
    assert_eq!(
        m,
        vec![
            "log_abs_mdot (cols.list)".to_owned(),
            "surf_avg_omega (more.list)".to_owned()
        ]
    );
}

#[test]
fn without_a_columns_file_mesas_default_list_is_read() {
    let s = Scratch::new("default", "", &[]);
    let m = s.missing(&[]);
    assert!(!m.is_empty());
    assert!(
        m.iter().all(|e| e.ends_with("(history_columns.list)")),
        "{m:?}"
    );
    assert!(m.iter().any(|e| e.starts_with("star_age ")), "{m:?}");
}

#[test]
fn a_named_columns_file_that_is_missing_is_an_error() {
    let s = Scratch::new("gone", "  history_columns_file = 'gone.list'\n", &[]);
    let header = s.0.join("inlist");
    let c = CaseConfig::read(&header, &mesa_dir()).expect("read");
    let e = history_columns_not_written(&c.report, &header, &mesa_dir(), &[])
        .unwrap_err();
    assert!(e.contains("gone.list"), "{e}");
}
