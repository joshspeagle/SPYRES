// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and optional live-suite tests for `spyres-lab scoreboard` (`G11`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_next_lab::json::Value;
use spyres_next_lab::scoreboard_cmd::{
    build_report, classify_refused_group, parse_manifest, resolve_rn_stages,
    run as run_scoreboard, CaseState, Options, StartProvenance, SCHEMA,
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spyres-scoreboard-test-{}-{label}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_file(path: &Path, text: &str) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(path, text).unwrap();
}

fn write_min_defaults(mesa_dir: &Path) {
    write_file(
        &mesa_dir.join("star/defaults/star_job.defaults"),
        "create_pre_main_sequence_model = .false.\n\
         load_saved_model = .false.\n\
         relax_initial_mass = .false.\n\
         relax_angular_momentum_constant_omega_center = .true.\n",
    );
    write_file(&mesa_dir.join("star/defaults/star_job_dev.defaults"), "\n");
    write_file(
        &mesa_dir.join("star/defaults/controls.defaults"),
        "atm_option = 'T_tau'\n\
         mlt_option = 'TDC'\n\
         opacity_factor = 1d0\n\
         max_model_number = -1\n",
    );
    write_file(&mesa_dir.join("star/defaults/controls_dev.defaults"), "\n");
    write_file(
        &mesa_dir.join("kap/defaults/kap.defaults"),
        "Zbase = -1d0\n",
    );
    write_file(&mesa_dir.join("eos/defaults/eos.defaults"), "\n");
}

#[derive(Clone, Copy)]
struct CaseNamelists<'a> {
    star_job: &'a str,
    controls: &'a str,
    kap: &'a str,
}

fn write_case(
    mesa_dir: &Path,
    suite: &str,
    name: &str,
    rn: &str,
    header_name: &str,
    nml: CaseNamelists<'_>,
) {
    let dir = mesa_dir.join(suite).join("test_suite").join(name);
    write_file(&dir.join("rn"), rn);
    write_file(
        &dir.join(header_name),
        &format!(
            "&star_job\n{}\n/\n\
             &controls\n{}\n/\n\
             &kap\n{}\n/\n\
             &eos\n/\n",
            nml.star_job, nml.controls, nml.kap
        ),
    );
}

#[test]
fn parse_manifest_reads_metadata_and_cases() {
    let text = r#"
[metadata]
mesa_release = "26.4.1"

[[cases]]
suite = "star"
case = "alpha"
reference_status = "mesa_26_4_1"
required_termination = "max_model_number"

[[cases]]
suite = "binary"
case = "beta"
reference_status = "mesa_26_4_1"
"#;
    let m = parse_manifest(text).unwrap();
    assert_eq!(m.mesa_release, "26.4.1");
    assert_eq!(m.cases.len(), 2);
    assert_eq!(m.cases[0].required_termination, "max_model_number");
    assert_eq!(m.cases[1].required_termination, "");
}

#[test]
fn resolve_rn_stages_tracks_active_and_skipped_optional_stages() {
    let root = temp_dir("stages");
    let multi = root.join("multi");
    write_file(
        &multi.join("rn"),
        "if [ -n \"$MESA_SKIP_OPTIONAL\" ]; then\n\
            cp standard_start.mod start.mod\n\
         else\n\
            do_one inlist_opt_header start.mod\n\
         fi\n\
         do_one inlist_p1_header p1.mod\n\
         do_one inlist_p2_header final.mod\n",
    );
    let res = resolve_rn_stages(&multi).unwrap();
    assert_eq!(res.active, vec!["inlist_p1_header", "inlist_p2_header"]);
    assert_eq!(res.optional, vec!["inlist_opt_header"]);

    let bare = root.join("bare");
    write_file(&bare.join("rn"), "do_one\n");
    write_file(&bare.join("inlist"), "");
    let res2 = resolve_rn_stages(&bare).unwrap();
    assert_eq!(res2.active, vec!["inlist"]);
    assert_eq!(res2.optional, Vec::<String>::new());

    let bad_if = root.join("bad_if");
    write_file(
        &bad_if.join("rn"),
        "if [ -n \"$OTHER_VAR\" ]; then\ndo_one inlist_a\nfi\n",
    );
    let err_if = resolve_rn_stages(&bad_if).unwrap_err();
    assert!(err_if.contains("unsupported conditional"), "{err_if}");

    let bad_elif = root.join("bad_elif");
    write_file(
        &bad_elif.join("rn"),
        "if [ -n \"$MESA_SKIP_OPTIONAL\" ]; then\ndo_one inlist_a\n\
         elif [ -n \"$OTHER\" ]; then\ndo_one inlist_b\nfi\n",
    );
    let err_elif = resolve_rn_stages(&bad_elif).unwrap_err();
    assert!(err_elif.contains("unsupported `elif`"), "{err_elif}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cli_rejects_removed_extras_decl_flag() {
    let args = vec![
        "--manifest".to_owned(),
        "manifest.toml".to_owned(),
        "--mesa-dir".to_owned(),
        "mesa".to_owned(),
        "--extras-decl".to_owned(),
        "extras.json".to_owned(),
    ];
    let err = run_scoreboard(&args).unwrap_err();
    assert!(err.contains("unknown option `--extras-decl`"), "{err}");
}

fn build_fixture(root: &Path) -> Options {
    let mesa = root.join("mesa");
    write_min_defaults(&mesa);

    // Multi-stage case: stage 1 sets opacity_factor=2 (mapped) and
    // set_to_this_tsurf_factor=2 (unmapped), stage 2 sets only create_pre_ms.
    let multi_dir = mesa.join("star/test_suite/c_multi");
    write_file(
        &multi_dir.join("rn"),
        "if [ -n \"$MESA_SKIP_OPTIONAL\" ]; then\n\
           cp standard_s0.mod s0.mod\n\
         else\n\
           do_one inlist_s0 s0.mod\n\
         fi\n\
         do_one inlist_s1 s1.mod\n\
         do_one inlist_s2 final.mod\n",
    );
    write_file(
        &multi_dir.join("inlist_s1"),
        "&star_job\nload_saved_model = .true.\nset_to_this_tsurf_factor = 2d0\n/\n\
         &controls\nmlt_option = 'Cox'\nopacity_factor = 2d0\n/\n\
         &kap\nZbase = 0.02d0\n/\n&eos\n/\n",
    );
    write_file(
        &multi_dir.join("inlist_s2"),
        "&star_job\ncreate_pre_main_sequence_model = .true.\n\
         relax_initial_mass = .true.\n/\n\
         &controls\nmlt_option = 'Cox'\n/\n\
         &kap\nZbase = 0.02d0\n/\n&eos\n/\n",
    );

    // Single-stage refused case with same unmapped key (so count = 2).
    write_case(
        &mesa,
        "star",
        "c_refused",
        "do_one inlist_h final.mod\n",
        "inlist_h",
        CaseNamelists {
            star_job: "set_to_this_tsurf_factor = 3d0\n",
            controls: "mlt_option = 'Cox'\n",
            kap: "Zbase = 0.02d0\n",
        },
    );

    // Reader error: missing header file.
    write_file(
        &mesa.join("star/test_suite/c_err/rn"),
        "do_one inlist_missing final.mod\n",
    );

    // Unsupported suite: binary.
    write_file(&mesa.join("binary/test_suite/c_bin/rn"), "do_one\n");
    write_file(
        &mesa.join("binary/test_suite/c_bin/inlist"),
        "&binary_job\n/\n",
    );

    // Template dirs ignored; unlisted dir reported.
    fs::create_dir_all(mesa.join("star/test_suite/test_case_template"))
        .unwrap();
    fs::create_dir_all(mesa.join("star/test_suite/test_memory")).unwrap();
    fs::create_dir_all(mesa.join("star/test_suite/extra_unlisted")).unwrap();

    // Captures dir with verified manifest ONLY for c_multi stage 1.
    let captures = root.join("captures");
    write_file(
        &captures.join("star/c_multi/p1_start/manifest.toml"),
        "[case]\nsuite = \"star\"\ncase = \"c_multi\"\npart = 1\n\n\
         [request]\nwindow = \"start\"\nfirst_model = 1\n\
         missing_models = []\nincomplete_models = []\n",
    );

    // Run report carrying target_file_sha256.
    let runs = root.join("runs");
    write_file(
        &runs.join("star/c_multi.json"),
        "{\"finish\": false, \"within_target\": false, \
         \"target_file_sha256\": \"deadbeef0123\"}",
    );

    let manifest = root.join("case_manifest.toml");
    write_file(
        &manifest,
        "[metadata]\nmesa_release = \"26.4.1\"\n\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_multi\"\n\
         required_termination = \"max_model_number\"\n\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_refused\"\n\
         required_termination = \"max_model_number\"\n\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_err\"\n\
         required_termination = \"max_model_number\"\n\n\
         [[cases]]\nsuite = \"binary\"\ncase = \"c_bin\"\n\
         required_termination = \"max_model_number\"\n",
    );

    Options {
        manifest,
        mesa_dir: mesa,
        tdc: false,
        captures_dir: Some(captures),
        runs_dir: Some(runs),
        include_unlisted: false,
        git_rev: Some("rev0".to_owned()),
        json_out: None,
        md_out: None,
    }
}

#[test]
fn multi_stage_captures_target_hash_and_ranked_unmapped_work_end_to_end() {
    let root = temp_dir("end2end");
    let report = build_report(&build_fixture(&root)).unwrap();

    assert_eq!(report.total.total, 4);
    assert_eq!(report.total.settings_accepted, 0);
    assert_eq!(report.total.start, 0);
    assert_eq!(report.total.starts_outputs_missing, 0);
    assert_eq!(report.total.starts_from_saved_state, 0);
    assert_eq!(report.total.builds_own_start, 0);
    assert_eq!(report.total.refused, 2);
    assert_eq!(report.total.reader_error, 1);
    assert_eq!(report.total.unsupported_suite, 1);
    assert_eq!(
        report.suite_extras.get("star"),
        Some(&vec!["extra_unlisted".to_owned()])
    );

    let multi = report.cases.iter().find(|c| c.case == "c_multi").unwrap();
    assert_eq!(multi.stage_count, 2);
    assert_eq!(multi.optional_stages, vec!["inlist_s0"]);
    assert!(!multi.stages[0].has_verified_capture);
    assert_eq!(
        multi.stages[0].capture_status.as_str(),
        "late_capture",
        "s1.mod is not on disk so expected_first_model is provisional"
    );
    assert!(!multi.stages[1].has_verified_capture);
    assert_eq!(multi.start_provenance, StartProvenance::None);
    assert_eq!(
        multi.start_controls_needed,
        vec!["create_pre_ms", "load_mod", "relax"]
    );
    assert_eq!(multi.target_file_sha256.as_deref(), Some("deadbeef0123"));
    assert!(multi.refused_keys.contains(&"opacity_factor".to_owned()));

    let err = report.cases.iter().find(|c| c.case == "c_err").unwrap();
    assert_eq!(err.state, CaseState::ReaderError);

    let bin = report.cases.iter().find(|c| c.case == "c_bin").unwrap();
    assert_eq!(bin.state, CaseState::UnsupportedSuite);

    assert!(report.other_unmapped_counts.windows(2).all(|w| {
        (w[0].cases > w[1].cases)
            || (w[0].cases == w[1].cases && w[0].key <= w[1].key)
    }));
    assert!(report
        .other_unmapped_counts
        .iter()
        .any(|u| u.key == "set_to_this_tsurf_factor" && u.cases == 2));

    let json = Value::parse(&report.to_json().to_canonical().unwrap()).unwrap();
    let obj = json.as_object().unwrap();
    assert_eq!(obj["schema"].as_str(), Some(SCHEMA));
    assert!(obj.contains_key("other_unmapped_counts"));
    assert!(obj.contains_key("within_target_definition"));
    let md = report.render_markdown();
    assert!(md.contains(&report.headline_line()));
    assert!(md.contains("## Unmapped controls (other)"));
    assert!(md.contains("pinned science targets of the `spyres` engine"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn classify_refused_group_routes_known_and_unknown_keys() {
    assert_eq!(classify_refused_group("controls", "atm_option"), "atm");
    assert_eq!(
        classify_refused_group("controls", "mlt_option"),
        "convection_tdc"
    );
    assert_eq!(
        classify_refused_group("controls", "stop_near_zams"),
        "stopping"
    );
    assert_eq!(classify_refused_group("controls", "x_ctrl"), "hooks_extras");
    assert_eq!(
        classify_refused_group("extras", "run_star_extras"),
        "hooks_extras"
    );
    assert_eq!(
        classify_refused_group("controls", "hot_wind_scheme"),
        "winds_mass_change"
    );
    assert_eq!(
        classify_refused_group("kap", "some_kap_knob"),
        "opacity_mixture"
    );
    assert_eq!(
        classify_refused_group("controls", "totally_unmapped_xyz"),
        "other"
    );
}

#[test]
fn live_manifest_reproduces_baseline_when_env_set() {
    let Ok(mesa_dir) = std::env::var("SPYRES_MESA_TEST_INPUTS") else {
        return;
    };
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/history_harness/case_manifest.toml");
    let report = build_report(&Options {
        manifest,
        mesa_dir: PathBuf::from(mesa_dir),
        tdc: false,
        captures_dir: None,
        runs_dir: None,
        include_unlisted: false,
        git_rev: None,
        json_out: None,
        md_out: None,
    })
    .unwrap();
    assert_eq!(report.manifest_cases, 106);
    assert_eq!(report.by_suite["star"].total, 90);
    assert_eq!(report.by_suite["binary"].total, 8);
    assert_eq!(report.by_suite["binary"].unsupported_suite, 8);
    assert_eq!(report.by_suite["astero"].total, 8);
    assert_eq!(report.total.settings_accepted, 0);
    assert_eq!(report.total.start, 0);
    assert_eq!(report.total.starts_outputs_missing, 0);
    assert_eq!(report.total.finish, 0);
    assert_eq!(report.total.within_target, 0);
    assert_eq!(report.total.starts_from_saved_state, 0);
    assert_eq!(report.total.builds_own_start, 0);
    assert_eq!(
        report.suite_extras.get("star"),
        Some(&vec!["rsp_Cepheid_6M".to_owned()])
    );
    let sum = report.total.start
        + report.total.starts_outputs_missing
        + report.total.settings_accepted
        + report.total.refused
        + report.total.reader_error
        + report.total.unsupported_suite;
    assert_eq!(sum, report.total.total);
}
