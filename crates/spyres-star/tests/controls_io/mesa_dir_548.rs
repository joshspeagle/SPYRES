// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for the `&star_job` installation-location key `mesa_dir`
//! (`star/defaults/star_job.defaults:10-18`, `DECISIONS #68`, `#548`).
//!
//! Upstream `mesa_dir` overrides `$MESA_DIR` when non-blank to locate the
//! data tree (`const/public/const_def.f90:186-198`) and, for output only, the
//! default column lists and the `stop_warnings_for_rel_E_err` sentinel.
//! `SPYRES` stores the value and resolves those resources from its
//! verified MESA `26.4.1` copies.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_star::inlist::inventory::STAR_JOB_SUPPORTED;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::{
    load_zams_model, resolve_star_history_columns, StarControls, StarError,
    StarJobControls,
};
use spyres_utils::require_mesa_test_input_path;

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_star_mesa_dir_548_{tag}_{}_{id}",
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

/// `mesa_dir` defaults to the blank string, is a supported key, is stored
/// verbatim, and a non-string value is rejected loudly.
#[test]
fn test_mesa_dir_default_blank_parses_into_job_controls_and_rejects_bad_type() {
    assert_eq!(StarJobControls::default().mesa_dir, "");
    assert!(STAR_JOB_SUPPORTED.contains(&"mesa_dir"));

    let tmp = TempCaseGuard::new("parse");
    let valid = tmp.root.join("inlist_valid");
    fs::write(
        &valid,
        "&star_job\n  mesa_dir = '../../..'\n/\n\
         &controls\n  initial_mass = 1.0d0\n/\n",
    )
    .expect("write valid inlist");
    let bundle = InlistBundle::from_file(&valid)
        .expect("mesa_dir must pass strict validation");
    assert_eq!(bundle.validation_report.unsupported_controls, Vec::new());
    assert_eq!(bundle.job.mesa_dir, "../../..");

    let bad = tmp.root.join("inlist_bad");
    fs::write(&bad, "&star_job\n  mesa_dir = .true.\n/\n")
        .expect("write malformed inlist");
    let err = InlistBundle::from_file(&bad)
        .expect_err("a logical mesa_dir must fail");
    assert!(
        matches!(err, StarError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
}

/// The upstream `star/starspots` inlist chain (the only `26.4.1` test case
/// that sets `mesa_dir`) validates with no unsupported controls.
#[test]
fn test_starspots_inlist_validates_with_no_unsupported_controls() {
    let Some(header) = require_mesa_test_input_path(
        "star/test_suite/starspots/inlist_starspots_header",
    ) else {
        return;
    };
    let bundle = InlistBundle::from_file(&header)
        .expect("starspots inlist must pass strict validation");
    assert_eq!(bundle.validation_report.unsupported_controls, Vec::new());
    assert_eq!(bundle.job.mesa_dir, "../../..");
}

/// A requested `history_columns_file` that does not exist still fails loudly
/// even when `&star_job::mesa_dir` is set (`star/private/history_specs.f90:112`).
#[test]
fn test_missing_history_columns_file_errors_even_with_mesa_dir_set() {
    let tmp = TempCaseGuard::new("missing_columns");
    let ctrl = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        initial_z: 0.02,
        ..StarControls::default()
    };
    let job = StarJobControls {
        mesa_dir: String::from("../../.."),
        history_columns_file: String::from("no_such_history_columns.list"),
        ..StarJobControls::default()
    };
    let model = load_zams_model(ctrl, job).expect("load zams");
    let err = resolve_star_history_columns(&model, Some(&tmp.root))
        .expect_err("missing history_columns_file must fail");
    assert!(
        matches!(err, StarError::IoError(_)),
        "expected IoError, got {err:?}"
    );
}

#[test]
fn test_non_blank_mesa_dir_overrides_default_columns_data_and_energy_warning() {
    let tmp = TempCaseGuard::new("override_all");
    let case_dir = tmp.root.join("case");
    let mesa_root = tmp.root.join("custom_mesa");
    let defaults_dir = mesa_root.join("star").join("defaults");
    let data_dir = mesa_root.join("data");
    fs::create_dir_all(&case_dir).expect("mkdir case");
    fs::create_dir_all(&defaults_dir).expect("mkdir defaults");
    fs::create_dir_all(&data_dir).expect("mkdir data");
    fs::write(data_dir.join("version_number"), "r26.4.1\n")
        .expect("write version_number");
    fs::write(
        defaults_dir.join("history_columns.list"),
        "model_number\nstar_age\n",
    )
    .expect("write default history_columns.list");
    fs::write(defaults_dir.join("profile_columns.list"), "zone\nlogT\n")
        .expect("write default profile_columns.list");
    fs::write(mesa_root.join("stop_warnings_for_rel_E_err"), "")
        .expect("write energy warning sentinel");
    fs::write(
        case_dir.join("inlist"),
        "&star_job\n\
           mesa_dir = '../custom_mesa'\n\
         /\n\
         &kap\n\
           zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
         /\n",
    )
    .expect("write inlist");

    let bundle =
        InlistBundle::from_file(&case_dir.join("inlist")).expect("parse");
    let mut extras = spyres_star::inlist::runner::DefaultStarExtras;
    let model = spyres_star::init::job_init::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut extras,
    )
    .expect("init model with valid mesa_dir");
    assert_eq!(model.controls.output.warn_when_large_rel_run_e_err, 1.0e99);

    let hist_specs = resolve_star_history_columns(&model, Some(&case_dir))
        .expect("resolve mesa_dir default history columns");
    assert_eq!(hist_specs.len(), 2);
    let prof_specs = spyres_star::io::profile::resolve_star_profile_columns(
        &model,
        Some(&case_dir),
    )
    .expect("resolve mesa_dir default profile columns");
    assert_eq!(prof_specs.len(), 2);

    // Local case column lists still take precedence over `<mesa_dir>/star/defaults`.
    fs::write(case_dir.join("history_columns.list"), "model_number\n")
        .expect("write local history_columns.list");
    let local_specs = resolve_star_history_columns(&model, Some(&case_dir))
        .expect("local history_columns.list beats mesa_dir");
    assert_eq!(local_specs.len(), 1);
}

#[test]
fn test_non_blank_missing_mesa_dir_fails_loudly() {
    let tmp = TempCaseGuard::new("missing_mesa_dir");
    fs::write(
        tmp.root.join("inlist"),
        "&star_job\n\
           mesa_dir = 'no_such_mesa_tree'\n\
         /\n\
         &kap\n\
           zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
         /\n",
    )
    .expect("write inlist");
    let bundle =
        InlistBundle::from_file(&tmp.root.join("inlist")).expect("parse");
    let mut extras = spyres_star::inlist::runner::DefaultStarExtras;
    let err = spyres_star::init::job_init::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut extras,
    )
    .expect_err("nonexistent mesa_dir must fail");
    assert!(matches!(err, StarError::IoError(_)), "{err:?}");

    let model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            initial_z: 0.02,
            ..StarControls::default()
        },
        StarJobControls {
            mesa_dir: String::from("no_such_mesa_tree"),
            ..StarJobControls::default()
        },
    )
    .expect("zams in memory");
    let herr = resolve_star_history_columns(&model, Some(&tmp.root))
        .expect_err("missing mesa_dir default history_columns must fail");
    assert!(matches!(herr, StarError::IoError(_)), "{herr:?}");
    let perr = spyres_star::io::profile::resolve_star_profile_columns(
        &model,
        Some(&tmp.root),
    )
    .expect_err("missing mesa_dir default profile_columns must fail");
    assert!(matches!(perr, StarError::IoError(_)), "{perr:?}");
}

#[test]
fn test_stop_warnings_for_rel_e_err_ignores_high_threshold() {
    let tmp = TempCaseGuard::new("warn_threshold");
    fs::write(tmp.root.join("stop_warnings_for_rel_E_err"), "")
        .expect("write sentinel");
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            initial_z: 0.02,
            ..StarControls::default()
        },
        StarJobControls {
            mesa_dir: tmp.root.to_string_lossy().into_owned(),
            ..StarJobControls::default()
        },
    )
    .expect("zams");
    model.controls.output.warn_when_large_rel_run_e_err = 123.0;
    spyres_star::inlist::runner::check_if_want_to_stop_warnings(
        &mut model,
        Some(&tmp.root),
    );
    assert_eq!(model.controls.output.warn_when_large_rel_run_e_err, 123.0);
}
