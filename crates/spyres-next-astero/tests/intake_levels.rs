// SPDX-License-Identifier: GPL-3.0-or-later
//! Live intake-level enforcement tests for `spyres-next-astero` (`#2432` 1b).

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use spyres_next_astero::driver::{
    check_astero_intake, run_astero_case_with_policy, write_astero_run_txt,
    AsteroRunOptions,
};
use spyres_next_lab::intake::levels::{
    Policy, FINDING_REPLACEMENT_SAME_FILE, LIVE_DANGEROUSLY_BANNER,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres-astero-intake-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn astero_run_stops_on_same_file_replacement_and_passes_with_acceptance() {
    let dir = temp_dir("same-file");
    let header = dir.join("inlist_header");
    let search = dir.join("inlist_astero_search_controls");
    let out = dir.join("out");
    fs::write(&header, "&star_job\n/\n&controls\n/\n").expect("write header");
    fs::write(
        &search,
        "&astero_search_controls\n  search_type = 'from_file'\n  chi2_seismo_fraction = 0.5d0\n  chi2_seismo_fraction = 0.8d0\n  freq_target(0,1) = 799.7d0\n  freq_target(0,2) = 855.3d0\n  l0_n_obs(:) = -1\n  l0_n_obs(:) = -1\n/\n",
    )
    .expect("write search controls");

    let opts = AsteroRunOptions {
        case_dir: dir.clone(),
        header_inlist: PathBuf::from("inlist_header"),
        mesa_dir: dir.clone(),
        out_dir: out.clone(),
        max_steps_per_trial: 1,
        mesa_ref: None,
        min_magnitude_brunt_b: 0.0,
        brunt_n2_coefficient: 1.0,
        tau: (1.0, 2.0 / 3.0),
        freq_check: None,
    };

    // Strict policy stops before trial 0 step 1 citing
    // CFG_REPLACEMENT_SAME_FILE and chi2_seismo_fraction.
    let err = run_astero_case_with_policy(&opts, &Policy::default())
        .expect_err("expected strict policy refusal");
    assert!(err.contains(FINDING_REPLACEMENT_SAME_FILE), "{err}");
    assert!(err.contains("chi2_seismo_fraction"), "{err}");

    // Accepting CFG_REPLACEMENT_SAME_FILE downgrades only the real replacement
    // to a WARNING (not the 2D subscripts and not the equal duplicate NOTE).
    let mut accept_ids = BTreeSet::new();
    accept_ids.insert(FINDING_REPLACEMENT_SAME_FILE.to_owned());
    let policy = Policy {
        accept_ids,
        live_dangerously: false,
    };
    let warnings =
        check_astero_intake(&dir, &header, &policy).expect("accepted intake");
    assert_eq!(warnings.len(), 1, "warnings: {warnings:?}");
    assert!(warnings[0].contains("WARNING"), "{}", warnings[0]);
    assert!(
        warnings[0].contains("chi2_seismo_fraction"),
        "{}",
        warnings[0]
    );

    let next_err = run_astero_case_with_policy(&opts, &policy)
        .expect_err("synthetic dir lacks parameters/extras");
    assert!(
        !next_err.contains(FINDING_REPLACEMENT_SAME_FILE),
        "should pass replacement check once accepted: {next_err}"
    );

    // run.txt carries the exact formatted warning lines and banner.
    let live = Policy {
        accept_ids: BTreeSet::new(),
        live_dangerously: true,
    };
    let run_txt_path = write_astero_run_txt(
        &out,
        "from_file",
        0,
        0,
        0,
        "",
        &out.join("results.data"),
        &live,
        &warnings,
    )
    .expect("write run.txt");
    let run_txt = fs::read_to_string(run_txt_path).expect("read run.txt");
    assert!(run_txt.contains(LIVE_DANGEROUSLY_BANNER), "{run_txt}");
    assert!(run_txt.contains(&warnings[0]), "{run_txt}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn astero_suite_copy_stops_undeclared_and_prints_declare_command() {
    let tmp = temp_dir("suite-copy");
    let case_dir = tmp.join("astero/test_suite/sample_case");
    fs::create_dir_all(&case_dir).expect("create suite case dir");
    let header = case_dir.join("inlist_header");
    let search = case_dir.join("inlist_astero_search_controls");
    fs::write(&header, "&star_job\n/\n&controls\n/\n").expect("write header");
    fs::write(
        &search,
        "&astero_search_controls\n  chi2_seismo_fraction = 0.5d0\n  chi2_seismo_fraction = 0.8d0\n/\n",
    )
    .expect("write search");
    let prev_file = std::env::var_os("STAR_REPLACEMENTS_FILE");
    let prev_dir = std::env::var_os("STAR_REPLACEMENTS_DIR");
    std::env::remove_var("STAR_REPLACEMENTS_FILE");
    std::env::remove_var("STAR_REPLACEMENTS_DIR");

    let err = check_astero_intake(&case_dir, &header, &Policy::default())
        .expect_err("undeclared astero suite copy must stop");
    match prev_file {
        Some(v) => std::env::set_var("STAR_REPLACEMENTS_FILE", v),
        None => std::env::remove_var("STAR_REPLACEMENTS_FILE"),
    }
    match prev_dir {
        Some(v) => std::env::set_var("STAR_REPLACEMENTS_DIR", v),
        None => std::env::remove_var("STAR_REPLACEMENTS_DIR"),
    }
    let _ = fs::remove_dir_all(&tmp);

    assert!(err.contains(FINDING_REPLACEMENT_SAME_FILE), "{err}");
    assert!(err.contains("spyres-lab declare-replacements"), "{err}");
}
