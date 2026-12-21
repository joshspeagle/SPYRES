// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for the `&star_job` installation-location key `mesa_dir`
//! (`star/defaults/star_job.defaults:10-18`, `#548`).
//!
//! Upstream `mesa_dir` overrides `$MESA_DIR` when non-blank to locate the
//! data tree (`const/public/const_def.f90:186-198`) and, for output only, the
//! default column lists and the `stop_warnings_for_rel_E_err` sentinel.
//! `SPYRES` stores the value and resolves those resources from its
//! verified MESA `26.4.1` copies.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use spyres_star::init::zams::load_zams_model_with_case_dir;
use spyres_star::inlist::inventory::STAR_JOB_SUPPORTED;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::{
    load_zams_model, resolve_star_history_columns, StarControls, StarError,
    StarJobControls, ZamsCatalog,
};
use spyres_utils::require_mesa_test_input_path;

fn write_synthetic_zams_file(path: &std::path::Path) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir zams_models");
    }
    let models: Vec<_> = ZamsCatalog::builtin()
        .models
        .iter()
        .filter(|m| (0.5..=2.0).contains(&m.m_msun))
        .collect();
    assert!(
        !models.is_empty(),
        "builtin ZAMS models around 1 Msun exist"
    );
    let sp_cols =
        ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"].join(" ");
    let mut text = String::from(
        "net_name 'basic.net'\n\
         initial_z 0.02\n\
         initial_y 0.28\n\
         M/Msun n_shells\n",
    );
    for m in &models {
        let _ = writeln!(text, "{:.8} {}", m.index_m_msun, m.nz);
    }
    text.push_str("-1.00000000 -1\n\n");
    for m in &models {
        let _ = writeln!(text, "M/Msun {:.16E}", m.m_msun);
        let _ = writeln!(text, "n_shells {}", m.nz);
        let _ = writeln!(text, "lnd lnT lnR L dq {sp_cols}");
        for k in 0..m.nz {
            let _ = write!(
                text,
                "{} {:.16E} {:.16E} {:.16E} {:.16E} {:.16E}",
                k + 1,
                m.lnd[k],
                m.ln_t[k],
                m.ln_r[k],
                m.lum[k],
                m.dq[k]
            );
            for j in 0..m.species {
                let _ = write!(text, " {:.16E}", m.xa[k * m.species + j]);
            }
            text.push('\n');
        }
        text.push('\n');
    }
    fs::write(path, text).expect("write synthetic zams file");
}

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
    let mut model = load_zams_model(ctrl, StarJobControls::default())
        .expect("load zams from embedded default");
    model.override_job_with("test:mesa_dir_548", "test setup", |__cfg| {
        __cfg.mesa_dir = String::from("../../..");
        __cfg.history_columns_file = String::from("no_such_history_columns.list");
    }).unwrap();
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
    let zams_file = data_dir
        .join("star_data")
        .join("zams_models")
        .join("zams_z2m2_y28.data");
    fs::create_dir_all(&case_dir).expect("mkdir case");
    fs::create_dir_all(&defaults_dir).expect("mkdir defaults");
    fs::create_dir_all(&data_dir).expect("mkdir data");
    fs::write(data_dir.join("version_number"), "r26.4.1\n")
        .expect("write version_number");
    write_synthetic_zams_file(&zams_file);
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

    let zams_err = load_zams_model(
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
    .expect_err("non-blank missing mesa_dir must not fall back to builtin");
    assert!(matches!(zams_err, StarError::IoError(_)), "{zams_err:?}");

    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            initial_z: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams in memory");
    model.override_job_with("test:mesa_dir_548", "test setup", |__cfg| {
        __cfg.mesa_dir = String::from("no_such_mesa_tree");
    }).unwrap();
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
fn test_mesa_dir_missing_version_number_and_zams_no_fallback_semantics() {
    let tmp = TempCaseGuard::new("zams_no_fallback");
    let case_dir = tmp.root.join("case");
    let mesa_root = tmp.root.join("custom_mesa");
    let data_dir = mesa_root.join("data");
    fs::create_dir_all(&case_dir).expect("mkdir case");
    fs::create_dir_all(&data_dir).expect("mkdir data");
    // Missing `<mesa_dir>/data/version_number` must fail loudly even when
    // `mesa_dir` is an existing directory (`star/private/star_private_def.f90:523-527`).
    let zams_path = data_dir
        .join("star_data")
        .join("zams_models")
        .join("zams_z2m2_y28.data");
    write_synthetic_zams_file(&zams_path);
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
        InlistBundle::from_file(&case_dir.join("inlist")).expect("inlist");
    let mut extras = spyres_star::inlist::runner::DefaultStarExtras;
    let ver_err =
        spyres_star::init::job_init::init_or_update_model_from_bundle(
            &bundle,
            None,
            &mut extras,
        )
        .expect_err("missing data/version_number must fail");
    assert!(matches!(ver_err, StarError::IoError(_)), "{ver_err:?}");

    // Blank `zams_filename` under non-blank `mesa_dir` must fail rather than
    // substituting `zams_z2m2_y28.data` (`star/private/init_model.f90:162-173`).
    let blank_err = load_zams_model_with_case_dir(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            initial_z: 0.02,
            zams_filename: String::new(),
            ..StarControls::default()
        },
        StarJobControls {
            mesa_dir: mesa_root.to_string_lossy().into_owned(),
            ..StarJobControls::default()
        },
        Some(&case_dir),
    )
    .expect_err("blank zams_filename with mesa_dir must fail");
    assert!(matches!(blank_err, StarError::IoError(_)), "{blank_err:?}");

    // Missing named ZAMS file under `mesa_dir` must fail rather than falling
    // back to embedded builtin (`star/private/init_model.f90:162-173`).
    let missing_named_err = load_zams_model_with_case_dir(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            initial_z: 0.02,
            zams_filename: String::from("no_such_zams.data"),
            ..StarControls::default()
        },
        StarJobControls {
            mesa_dir: mesa_root.to_string_lossy().into_owned(),
            ..StarJobControls::default()
        },
        Some(&case_dir),
    )
    .expect_err("missing zams file with mesa_dir must fail");
    assert!(
        matches!(missing_named_err, StarError::IoError(_)),
        "{missing_named_err:?}"
    );

    // `case_dir/<zams_filename>` is tried before `<mesa_dir>/data/...`
    // (`star/private/init_model.f90:162-173`). Even if the mesa_dir copy is
    // malformed, the case_dir copy wins and loads cleanly.
    let mesa_local = data_dir
        .join("star_data")
        .join("zams_models")
        .join("local_only_zams.data");
    fs::write(&mesa_local, "not a valid zams file\n").expect("write malformed");
    write_synthetic_zams_file(&case_dir.join("local_only_zams.data"));
    let local_model = load_zams_model_with_case_dir(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            initial_z: 0.02,
            zams_filename: String::from("local_only_zams.data"),
            ..StarControls::default()
        },
        StarJobControls {
            mesa_dir: mesa_root.to_string_lossy().into_owned(),
            ..StarJobControls::default()
        },
        Some(&case_dir),
    )
    .expect("case_dir zams_filename resolves before mesa_dir");
    assert!(local_model.nz > 0);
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
        StarJobControls::default(),
    )
    .expect("zams");
    model.override_job_with("test:mesa_dir_548", "test setup", |__cfg| {
        __cfg.mesa_dir = tmp.root.to_string_lossy().into_owned();
    }).unwrap();
    model.override_controls_with("test:mesa_dir_548", "test setup", |__cfg| {
        __cfg.output.warn_when_large_rel_run_e_err = 123.0;
    }).unwrap();
    spyres_star::inlist::runner::check_if_want_to_stop_warnings(
        &mut model,
        Some(&tmp.root),
    );
    assert_eq!(model.controls.output.warn_when_large_rel_run_e_err, 123.0);
}
