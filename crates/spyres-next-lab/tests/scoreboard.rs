// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and optional live-suite tests for `spyres-lab scoreboard` (`G11`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_next_lab::json::Value;
use spyres_next_lab::scoreboard_cmd::{
    build_report, classify_refused_group, parse_declarations_json,
    parse_manifest, resolve_rn_stages, run as run_scoreboard, CaptureAccess,
    CaseState, Options, StartProvenance, SCHEMA,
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
        "adjust_abundances_for_new_isos = .true.\n\
         create_pre_main_sequence_model = .false.\n\
         load_saved_model = .false.\n\
         relax_initial_mass = .false.\n\
         relax_angular_momentum_constant_omega_center = .true.\n",
    );
    write_file(&mesa_dir.join("star/defaults/star_job_dev.defaults"), "\n");
    write_file(
        &mesa_dir.join("star/defaults/controls.defaults"),
        "atm_option = 'T_tau'\n\
         atm_t_tau_relation = 'Eddington'\n\
         atm_t_tau_opacity = 'fixed'\n\
         tau_factor = 1d0\n\
         mlt_option = 'TDC'\n\
         opacity_factor = 1d0\n\
         max_model_number = -1\n\
         x_ctrl(1:num_x_ctrls) = 0d0\n",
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

    let allowed = root.join("allowed.txt");
    write_file(&allowed, "# allowed cases\nstar/c_multi\n");

    Options {
        manifest,
        mesa_dir: mesa,
        tdc: false,
        captures_dir: Some(captures),
        allowed_cases: Some(allowed),
        declarations_json: None,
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
fn live_manifest_reproduces_baseline() {
    let mesa_dir = std::env::var_os("SPYRES_MESA_TEST_INPUTS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(spyres_utils::resolve_mesa_test_inputs_dir);
    assert!(
        mesa_dir.join("star/test_suite").is_dir(),
        "MESA test inputs dir missing star/test_suite: {}",
        mesa_dir.display()
    );
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/history_harness/case_manifest.toml");
    let report = build_report(&Options {
        manifest,
        mesa_dir,
        tdc: false,
        captures_dir: None,
        allowed_cases: None,
        declarations_json: None,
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

    // Regression snapshot (version 38eccdb67) — exact sorted list of
    // accepted cases produced by `spyres_lab scoreboard` (all 8 have
    // `not_reached = [max_logt_for_net]` and `output_missing_count = 1`, so
    // `state = StartsOutputsMissing` and `settings_accepted` is cumulative):
    // - 1.5M_with_diffusion: load_mod
    // - 16M_conv_premix: load_mod
    // - 16M_predictive_mix: load_mod
    // - irradiated_planet: 2 stages (load_mod+relax, then load_mod)
    // - make_metals: create_pre_ms
    // - starspots: create_pre_ms
    // - timing: load_mod
    // - wd_stable_h_burn: load_mod+relax
    let expected_accepted: Vec<(&str, &str)> = vec![
        ("star", "1.5M_with_diffusion"),
        ("star", "16M_conv_premix"),
        ("star", "16M_predictive_mix"),
        ("star", "irradiated_planet"),
        ("star", "make_metals"),
        ("star", "starspots"),
        ("star", "timing"),
        ("star", "wd_stable_h_burn"),
    ];
    let mut got_accepted: Vec<(&str, &str)> = report
        .cases
        .iter()
        .filter(|c| {
            matches!(
                c.state,
                CaseState::SettingsAccepted
                    | CaseState::StartsOutputsMissing
                    | CaseState::Start
            )
        })
        .map(|c| (c.suite.as_str(), c.case.as_str()))
        .collect();
    got_accepted.sort_unstable();
    assert_eq!(got_accepted, expected_accepted);
    assert_eq!(report.total.settings_accepted, expected_accepted.len());
    assert_eq!(report.total.start, 0);
    assert_eq!(report.total.starts_outputs_missing, expected_accepted.len());
    assert_eq!(report.total.finish, 0);
    assert_eq!(report.total.within_target, 0);
    assert_eq!(report.total.starts_from_saved_state, 0);
    assert_eq!(report.total.builds_own_start, 0);
    assert_eq!(
        report.suite_extras.get("star"),
        Some(&vec!["rsp_Cepheid_6M".to_owned()])
    );
    // `settings_accepted` is cumulative over Start, StartsOutputsMissing, and
    // SettingsAccepted, so adding it once gives the disjoint total.
    let sum = report.total.settings_accepted
        + report.total.refused
        + report.total.reader_error
        + report.total.unsupported_suite;
    assert_eq!(sum, report.total.total);
}

#[test]
fn captures_dir_without_allowed_cases_fails_closed() {
    let args = vec![
        "--manifest".to_owned(),
        "manifest.toml".to_owned(),
        "--mesa-dir".to_owned(),
        "mesa".to_owned(),
        "--captures-dir".to_owned(),
        "caps".to_owned(),
    ];
    let err = run_scoreboard(&args).unwrap_err();
    assert!(err.contains("--allowed-cases"), "{err}");
}

fn copy_real_defaults(mesa_dir: &Path) {
    let src = spyres_utils::resolve_mesa_test_inputs_dir();
    for rel in [
        "star/defaults/star_job.defaults",
        "star/defaults/star_job_dev.defaults",
        "star/defaults/controls.defaults",
        "star/defaults/controls_dev.defaults",
        "kap/defaults/kap.defaults",
        "eos/defaults/eos.defaults",
    ] {
        let dst = mesa_dir.join(rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::copy(src.join(rel), dst).unwrap();
    }
}

#[test]
fn allowed_cases_blocks_disallowed_capture_and_allows_listed_capture() {
    let root = temp_dir("allowed");
    let mesa = root.join("mesa");
    copy_real_defaults(&mesa);
    let extras_body = "module run_star_extras\n! synthetic\nend module\n";
    for name in ["c_allowed", "c_blocked"] {
        write_case(
            &mesa,
            "star",
            name,
            "do_one inlist_h final.mod\n",
            "inlist_h",
            CaseNamelists {
                star_job: "",
                controls: "energy_eqn_option = 'dedt'\nmlt_option = 'TDC'\n",
                kap: "Zbase = 0.02d0\n",
            },
        );
        write_file(
            &mesa.join(format!(
                "star/test_suite/{name}/src/run_star_extras.f90"
            )),
            extras_body,
        );
    }
    let digest = spyres_next_lab::intake::extras::read_extras(
        &mesa.join("star/test_suite/c_allowed"),
    )
    .unwrap()
    .digest;
    let decls = root.join("decls.json");
    write_file(
        &decls,
        &format!(
            "[\n\
               {{\"case\": \"c_allowed\", \"extras_sha256\": \"{digest}\", \
                 \"controls\": [], \"other_hooks\": [], \"not_written\": [], \"redo_or_retry\": []}},\n\
               {{\"case\": \"c_blocked\", \"extras_sha256\": \"{digest}\", \
                 \"controls\": [], \"other_hooks\": [], \"not_written\": [], \"redo_or_retry\": []}}\n\
             ]\n"
        ),
    );
    let captures = root.join("captures");
    for name in ["c_allowed", "c_blocked"] {
        write_file(
            &captures.join(format!("star/{name}/p1_start/manifest.toml")),
            &format!(
                "[case]\nsuite = \"star\"\ncase = \"{name}\"\npart = 1\n\n\
                 [request]\nwindow = \"start\"\nfirst_model = 1\n\
                 missing_models = []\nincomplete_models = []\n"
            ),
        );
    }
    let allowed = root.join("allowed.txt");
    write_file(&allowed, "# only c_allowed\n\nstar/c_allowed\n");
    let manifest = root.join("case_manifest.toml");
    write_file(
        &manifest,
        "[metadata]\nmesa_release = \"26.4.1\"\n\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_allowed\"\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_blocked\"\n",
    );

    let report = build_report(&Options {
        manifest,
        mesa_dir: mesa,
        tdc: true,
        captures_dir: Some(captures),
        allowed_cases: Some(allowed),
        declarations_json: Some(decls),
        runs_dir: None,
        include_unlisted: false,
        git_rev: None,
        json_out: None,
        md_out: None,
    })
    .unwrap();

    assert_eq!(
        report.total.settings_accepted,
        2,
        "cases={:?}",
        report
            .cases
            .iter()
            .map(|c| (&c.case, c.state, &c.refused_keys, &c.reader_error))
            .collect::<Vec<_>>()
    );
    assert_eq!(report.total.start, 1);
    assert_eq!(report.total.starts_from_saved_state, 1);
    assert_eq!(report.total.capture_disallowed, 1);

    let ok = report.cases.iter().find(|c| c.case == "c_allowed").unwrap();
    assert_eq!(
        ok.state,
        CaseState::Start,
        "refused={:?} err={:?}",
        ok.refused_keys,
        ok.reader_error
    );
    assert_eq!(ok.start_provenance, StartProvenance::SavedState);
    assert_eq!(ok.capture_access, CaptureAccess::Allowed);

    let blk = report.cases.iter().find(|c| c.case == "c_blocked").unwrap();
    assert_eq!(blk.state, CaseState::SettingsAccepted);
    assert_eq!(blk.start_provenance, StartProvenance::None);
    assert_eq!(blk.capture_access, CaptureAccess::Disallowed);
    assert!(!blk.stages[0].has_verified_capture);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn declarations_json_classifies_output_missing_and_rejects_bad_digest_or_key() {
    let root = temp_dir("decls");
    let mesa = root.join("mesa");
    copy_real_defaults(&mesa);
    let write_extras_case = |name: &str, body: &str| {
        write_case(
            &mesa,
            "star",
            name,
            "do_one inlist_h final.mod\n",
            "inlist_h",
            CaseNamelists {
                star_job: "",
                controls: "energy_eqn_option = 'dedt'\nmlt_option = 'TDC'\n\
                           x_ctrl(1) = 1d0\n",
                kap: "Zbase = 0.02d0\n",
            },
        );
        write_file(
            &mesa.join(format!(
                "star/test_suite/{name}/src/run_star_extras.f90"
            )),
            body,
        );
    };
    let extras_body = "module run_star_extras\n! marker\nend module\n";
    write_extras_case("c_out", extras_body);
    write_extras_case("c_bad_sha", extras_body);
    write_extras_case("c_bad_key", extras_body);

    let digest = spyres_next_lab::intake::extras::read_extras(
        &mesa.join("star/test_suite/c_out"),
    )
    .unwrap()
    .digest;

    let decls = root.join("decls.json");
    write_file(
        &decls,
        &format!(
            "[\n\
               {{\"case\": \"c_out\", \"extras_sha256\": \"{digest}\", \
                 \"controls\": [{{\"name\": \"x_ctrl(1)\", \"usage\": \"output_only\", \
                 \"hook_or_output\": \"diag.txt\", \"reads\": \"run_star_extras.f90:1\"}}], \
                 \"other_hooks\": [], \"not_written\": [\"custom output\"], \"redo_or_retry\": []}},\n\
               {{\"case\": \"c_bad_sha\", \"extras_sha256\": \"0000\", \
                 \"controls\": [], \"other_hooks\": [], \"not_written\": [], \"redo_or_retry\": []}},\n\
               {{\"case\": \"c_bad_key\", \"extras_sha256\": \"{digest}\", \
                 \"controls\": [{{\"name\": \"atm_option\", \"usage\": \"unread\", \
                 \"hook_or_output\": \"\", \"reads\": \"\"}}], \"other_hooks\": [], \"not_written\": [], \
                 \"redo_or_retry\": []}}\n\
             ]\n"
        ),
    );
    let manifest = root.join("case_manifest.toml");
    write_file(
        &manifest,
        "[metadata]\nmesa_release = \"26.4.1\"\n\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_out\"\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_bad_sha\"\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_bad_key\"\n",
    );

    let report = build_report(&Options {
        manifest,
        mesa_dir: mesa,
        tdc: true,
        captures_dir: None,
        allowed_cases: None,
        declarations_json: Some(decls),
        runs_dir: None,
        include_unlisted: false,
        git_rev: None,
        json_out: None,
        md_out: None,
    })
    .unwrap();

    assert_eq!(
        report.total.starts_outputs_missing,
        1,
        "cases={:?}",
        report
            .cases
            .iter()
            .map(|c| (&c.case, c.state, &c.refused_keys, &c.reader_error))
            .collect::<Vec<_>>()
    );
    assert_eq!(report.total.settings_accepted, 1);
    assert_eq!(report.total.start, 0);
    assert_eq!(report.total.reader_error, 2);

    let c_out = report.cases.iter().find(|c| c.case == "c_out").unwrap();
    assert_eq!(c_out.state, CaseState::StartsOutputsMissing);
    assert_eq!(c_out.output_missing_count, 2);

    let bad_sha = report.cases.iter().find(|c| c.case == "c_bad_sha").unwrap();
    assert_eq!(bad_sha.state, CaseState::ReaderError);

    let bad_key = report.cases.iter().find(|c| c.case == "c_bad_key").unwrap();
    assert_eq!(bad_key.state, CaseState::ReaderError);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn declarations_json_refuses_redo_or_retry_by_name() {
    let root = temp_dir("redo_retry");
    let mesa = root.join("mesa");
    copy_real_defaults(&mesa);
    let extras_body = "module run_star_extras\n! synthetic\nend module\n";
    write_case(
        &mesa,
        "star",
        "c_redo",
        "do_one inlist_h final.mod\n",
        "inlist_h",
        CaseNamelists {
            star_job: "",
            controls: "energy_eqn_option = 'dedt'\nmlt_option = 'TDC'\n",
            kap: "Zbase = 0.02d0\n",
        },
    );
    write_file(
        &mesa.join("star/test_suite/c_redo/src/run_star_extras.f90"),
        extras_body,
    );
    let digest = spyres_next_lab::intake::extras::read_extras(
        &mesa.join("star/test_suite/c_redo"),
    )
    .unwrap()
    .digest;
    let decls = root.join("decls.json");
    write_file(
        &decls,
        &format!(
            "[{{\"case\": \"c_redo\", \"extras_sha256\": \"{digest}\", \
               \"controls\": [], \"other_hooks\": [], \"not_written\": [], \
               \"redo_or_retry\": [\"src/run_star_extras.f90:111\"]}}]\n"
        ),
    );
    let manifest = root.join("case_manifest.toml");
    write_file(
        &manifest,
        "[metadata]\nmesa_release = \"26.4.1\"\n\n\
         [[cases]]\nsuite = \"star\"\ncase = \"c_redo\"\n",
    );
    let report = build_report(&Options {
        manifest,
        mesa_dir: mesa,
        tdc: true,
        captures_dir: None,
        allowed_cases: None,
        declarations_json: Some(decls),
        runs_dir: None,
        include_unlisted: false,
        git_rev: None,
        json_out: None,
        md_out: None,
    })
    .unwrap();

    assert_eq!(report.total.settings_accepted, 0);
    assert_eq!(report.total.starts_outputs_missing, 0);
    assert_eq!(report.total.start, 0);
    assert_eq!(report.total.refused, 1);
    let c = report.cases.iter().find(|c| c.case == "c_redo").unwrap();
    assert_eq!(c.state, CaseState::Refused);
    assert!(c.refused_groups.contains(&"hooks_extras".to_owned()));
    assert!(
        c.refused_keys.iter().any(|k| k.contains("run_star_extras")),
        "{:?}",
        c.refused_keys
    );
    assert!(
        c.refused_keys
            .iter()
            .any(|k| k.contains("src/run_star_extras.f90:111")),
        "{:?}",
        c.refused_keys
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn parse_declarations_json_requires_redo_or_retry_array() {
    let missing = "[{\"case\": \"c\", \"extras_sha256\": \"abcd\", \
                    \"controls\": [], \"other_hooks\": [], \"not_written\": []}]";
    let err = parse_declarations_json(missing).unwrap_err();
    assert!(err.contains("redo_or_retry"), "{err}");

    let bad_type = "[{\"case\": \"c\", \"extras_sha256\": \"abcd\", \
                     \"controls\": [], \"other_hooks\": [], \"not_written\": [], \
                     \"redo_or_retry\": [42]}]";
    let err2 = parse_declarations_json(bad_type).unwrap_err();
    assert!(err2.contains("redo_or_retry"), "{err2}");
}

/// The `use_other_*` switches of a declaration survive the JSON form with
/// their reasons, and a listing without the field is refused rather than
/// read as "none declared".
#[test]
fn the_other_hooks_of_a_declaration_are_read_from_the_json_and_required() {
    use spyres_next_lab::intake::{OwnedOtherDecl, OwnedOtherUse};
    use spyres_next_lab::scoreboard_cmd::parse_declarations_json;
    let entry = |other: &str| {
        format!(
            "[{{\"case\": \"c\", \"extras_sha256\": \"0\", \
             \"controls\": [], {other}\"not_written\": [], \
             \"redo_or_retry\": []}}]"
        )
    };
    let one = |usage: &str| {
        entry(&format!(
            "\"other_hooks\": [{{\"name\": \"use_other_a\", \
             \"usage\": \"{usage}\", \"hook_or_reason\": \"w\", \
             \"reads\": \"f.f90:1\"}}], "
        ))
    };
    for (usage, want) in [
        ("hook", OwnedOtherUse::Hook("w".to_owned())),
        ("not_pointed", OwnedOtherUse::NotPointed("w".to_owned())),
    ] {
        let got = parse_declarations_json(&one(usage)).unwrap();
        assert_eq!(
            got["c"].other_hooks,
            [OwnedOtherDecl {
                name: "use_other_a".to_owned(),
                usage: want,
                reads: "f.f90:1".to_owned(),
            }]
        );
    }
    let e = parse_declarations_json(&entry("")).unwrap_err();
    assert!(e.contains("other_hooks"), "{e}");
    let e = parse_declarations_json(&one("unread")).unwrap_err();
    assert!(e.contains("unknown usage"), "{e}");
}
