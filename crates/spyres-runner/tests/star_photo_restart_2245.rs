// SPDX-License-Identifier: GPL-3.0-or-later
//! Raw-case photo restart (`run_test_suite_restart_with_extras`,
//! `star/work/re`) of `star/hot_cool_wind` against MESA `26.4.1`'s stored
//! history of the same case (`#2245`).
//!
//! A capped straight run and the restart from its model-10 photo
//! (`photo_interval = 10`) must write history rows (`history_interval = 10`)
//! whose every token equals MESA's row of the same model number. The case
//! is a strict pass whose `run_star_extras` only checks the final state.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_runner::{
    run_test_suite_case_with_options, run_test_suite_restart_with_extras,
    TempCaseStaging,
};
use spyres_star::controls::StarError;
use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::inlist::runner::StarLogsOptions;
use spyres_star::{run_do_one_stage, DefaultStarExtras};

const CASE: &str = "star/test_suite/hot_cool_wind";

struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir()
            .join(format!("spyres_restart_2245_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn mesa_history() -> Option<PathBuf> {
    let rel = "runs/star/hot_cool_wind/LOGS/history.data";
    let mut candidates = Vec::new();
    if let Some(v) = std::env::var_os("SPYRES_HISTORIES_DIR") {
        if !v.is_empty() {
            candidates.push(PathBuf::from(v));
        }
    }
    let data = spyres_utils::resolve_spyres_data_dir();
    if let Some(parent) = data.parent() {
        candidates.push(parent.join("mesa_histories"));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            candidates.push(PathBuf::from(xdg).join("spyres/mesa_histories"));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join(".cache/spyres/mesa_histories"));
    }
    candidates.push(PathBuf::from("mesa_histories"));
    for root in &candidates {
        let path = root.join(rel);
        if path.is_file() {
            return Some(path);
        }
    }
    let path = candidates[0].join(rel);
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "missing MESA 26.4.1 reference history `{}` (run `spyres data \
         fetch --include-test-inputs`)",
        path.display()
    );
    eprintln!(
        "NOT RUN: missing {}; this test checks nothing",
        path.display()
    );
    None
}

/// Data rows of a MESA `history.data`, keyed by `model_number`.
fn rows_by_model(path: &Path) -> BTreeMap<String, Vec<String>> {
    let text = std::fs::read_to_string(path).expect("read history.data");
    let mut lines = text.lines().skip(5);
    let names: Vec<&str> = lines
        .next()
        .expect("column names")
        .split_whitespace()
        .collect();
    let col = names
        .iter()
        .position(|n| *n == "model_number")
        .expect("model_number column");
    lines
        .map(|l| l.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
        .filter(|t| t.len() == names.len())
        .map(|t| (t[col].clone(), t))
        .collect()
}

fn find_file(root: &Path, name: &str) -> Option<PathBuf> {
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(hit) = find_file(&p, name) {
                return Some(hit);
            }
        } else if p.file_name().is_some_and(|n| n == name) {
            return Some(p);
        }
    }
    None
}

#[test]
fn hot_cool_wind_restart_from_model_10_photo_reproduces_mesa_history_rows() {
    let (Some(case), Some(mesa)) = (
        spyres_utils::require_mesa_test_input_path(CASE),
        mesa_history(),
    ) else {
        return;
    };
    let reference = rows_by_model(&mesa);
    let compare = |ours: &BTreeMap<String, Vec<String>>, after: usize| {
        let mut compared = 0;
        for (model, row) in ours {
            let n: usize = model.parse().expect("integer model_number");
            if n <= after {
                continue;
            }
            let want = reference
                .get(model)
                .unwrap_or_else(|| panic!("MESA has no row for model {model}"));
            assert_eq!(row, want, "history row of model {model}");
            compared += 1;
        }
        compared
    };

    // A capped straight run: its rows (models 1 and 10) equal MESA's.
    let first = Tmp::new("first");
    let logs = StarLogsOptions {
        output_root: Some(&first.0),
        ..StarLogsOptions::default()
    };
    run_test_suite_case_with_options(
        &case,
        false,
        Some(11),
        false,
        logs,
        InlistLoadOptions::default(),
    )
    .expect("capped straight run");
    let straight = rows_by_model(
        &find_file(&first.0, "history.data").expect("straight history"),
    );
    assert_eq!(compare(&straight, 0), 2, "straight rows compared");

    // The staged runner keeps photos in its temporary copy, so write the
    // model-10 photo by running the stage in a copy of our own. A capped
    // final step ends abnormally and writes no periodic photo
    // (`star/private/evolve.f90:2340-2348`), so step once past model 10.
    let staged = TempCaseStaging::new_temp_copy(&case).expect("stage case");
    run_do_one_stage(
        &staged.staged_dir,
        "inlist_hot_cool_wind_header",
        None,
        None,
        Some(11),
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut DefaultStarExtras,
        Instant::now(),
    )
    .expect("stage run writing photos");
    let photo = staged.staged_dir.join("photos").join("x010");
    assert!(photo.is_file(), "photo x010 written");

    let second = Tmp::new("second");
    let logs = StarLogsOptions {
        output_root: Some(&second.0),
        ..StarLogsOptions::default()
    };
    let rep = run_test_suite_restart_with_extras(
        &case,
        &photo,
        None,
        false,
        Some(20),
        logs,
        InlistLoadOptions::default(),
        &mut DefaultStarExtras,
    )
    .expect("restart from x010");
    assert_eq!(rep.photo_model_number, 10);

    let ours = rows_by_model(
        &find_file(&second.0, "history.data").expect("restart history"),
    );
    let compared = compare(&ours, 10);
    assert!(compared >= 2, "{compared} restarted rows compared");
}

#[test]
fn restart_rejects_a_missing_photo_and_an_unknown_restart_stage() {
    let Some(case) = spyres_utils::require_mesa_test_input_path(CASE) else {
        return;
    };
    let tmp = Tmp::new("errors");
    let missing = tmp.0.join("x999");
    let err = run_test_suite_restart_with_extras(
        &case,
        &missing,
        None,
        false,
        Some(1),
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut DefaultStarExtras,
    )
    .expect_err("missing photo");
    assert!(
        matches!(&err, StarError::IoError(m) if m.contains("does not exist")),
        "{err:?}"
    );

    std::fs::write(&missing, b"not a photo").expect("write");
    let err = run_test_suite_restart_with_extras(
        &case,
        &missing,
        Some("no_such_inlist"),
        false,
        Some(1),
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut DefaultStarExtras,
    )
    .expect_err("unknown restart stage");
    assert!(err.to_string().contains("no_such_inlist"), "{err}");
}
