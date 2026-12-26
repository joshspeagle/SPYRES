// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and optional live-suite tests for `spyres-lab scoreboard` (`G11`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_next_lab::json::Value;
use spyres_next_lab::scoreboard_cmd::{
    build_report, classify_refused_group, parse_manifest, resolve_rn_stages,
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

/// Minimal synthetic defaults files with only the controls these tests touch.
fn write_min_defaults(mesa_dir: &Path) {
    write_file(
        &mesa_dir.join("star/defaults/star_job.defaults"),
        "create_pre_main_sequence_model = .false.\n\
         load_saved_model = .false.\n\
         relax_initial_mass = .false.\n",
    );
    write_file(&mesa_dir.join("star/defaults/star_job_dev.defaults"), "\n");
    write_file(
        &mesa_dir.join("star/defaults/controls.defaults"),
        "atm_option = 'T_tau'\n\
         mlt_option = 'TDC'\n\
         opacity_factor = 1d0\n\
         max_model_number = -1\n\
         overshoot_d_min = 0d0\n\
         min_overshoot_q = 0d0\n\
         limit_overshoot_hp_using_size_of_convection_zone = .false.\n\
         overshoot_alpha = 0d0\n\
         predictive_mix(:) = .false.\n\
         okay_to_remesh = .false.\n\
         energy_eqn_option = 'dedt'\n\
         alt_scale_height_flag = .true.\n\
         mlt_pturb_factor = 0d0\n\
         screening_mode = 'chugunov'\n\
         mesh_adjust_get_t_from_e = .true.\n\
         use_pvsc_art_visc = .false.\n\
         use_dprad_dm_form_of_t_gradient_eqn = .false.\n\
         use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn = .false.\n\
         use_starting_composition_for_kap = .false.\n\
         use_simple_es_for_kap = .false.\n\
         use_mass_corrections = .false.\n\
         make_gradr_sticky_in_solver_iters = .false.\n\
         okay_to_reduce_gradt_excess = .false.\n\
         use_superad_reduction = .false.\n\
         include_mlt_pturb_in_thermodynamic_gradients = .false.\n\
         use_momentum_outer_bc = .false.\n\
         use_compression_outer_bc = .false.\n\
         use_zero_pgas_outer_bc = .false.\n\
         use_fixed_psurf_outer_bc = .false.\n\
         use_fixed_vsurf_outer_bc = .false.\n\
         use_rsp_l_eqn_outer_bc = .false.\n",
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

[defaults.star]
independent_var = "star_age"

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
    assert_eq!(m.cases[0].suite, "star");
    assert_eq!(m.cases[0].case, "alpha");
    assert_eq!(m.cases[0].required_termination, "max_model_number");
    assert_eq!(m.cases[1].suite, "binary");
    assert_eq!(m.cases[1].required_termination, "");
}

#[test]
fn resolve_rn_stages_picks_last_stage_and_handles_bare_do_one() {
    let root = temp_dir("stages");
    let multi = root.join("multi");
    write_file(
        &multi.join("rn"),
        "# comment\n\
         do_one inlist_part1_header part1.mod\n\
         do_one inlist_part2_header final.mod # trailing\n",
    );
    write_file(&multi.join("inlist_part1_header"), "");
    write_file(&multi.join("inlist_part2_header"), "");
    let (h, count) = resolve_rn_stages(&multi).unwrap();
    assert_eq!(h, "inlist_part2_header");
    assert_eq!(count, 2);

    let bare = root.join("bare");
    write_file(&bare.join("rn"), "do_one\n");
    write_file(&bare.join("inlist"), "");
    let (h2, count2) = resolve_rn_stages(&bare).unwrap();
    assert_eq!(h2, "inlist");
    assert_eq!(count2, 1);

    let _ = fs::remove_dir_all(&root);
}

fn build_synthetic_fixture(root: &Path) -> Options {
    let mesa = root.join("mesa");
    write_min_defaults(&mesa);

    // 1. Declared output-only hooks -> starts_outputs_missing, NOT start.
    //    Also exercises own_start provenance + finish + within_target.
    write_case(
        &mesa,
        "star",
        "c_outputs_missing",
        "do_one inlist_s1_header s1.mod\ndo_one inlist_s2_header final.mod\n",
        "inlist_s2_header",
        CaseNamelists {
            star_job: "create_pre_main_sequence_model = .true.\n",
            controls: "mlt_option = 'Cox'\n",
            kap: "Zbase = 0.02d0\n",
        },
    );

    // 2. Refused case with mapped (opacity_factor, atm_option) and unmapped
    //    (set_to_this_tau_factor) controls.
    write_case(
        &mesa,
        "star",
        "c_refused_unmapped",
        "do_one inlist_h final.mod\n",
        "inlist_h",
        CaseNamelists {
            star_job:
                "load_saved_model = .true.\nrelax_initial_mass = .true.\n\
                       set_to_this_tau_factor = 2d0\n",
            controls: "mlt_option = 'Cox'\nopacity_factor = 2d0\n",
            kap: "Zbase = 0.02d0\n",
        },
    );

    // 3. Reader error: missing header file.
    let err_dir = mesa.join("star/test_suite/c_reader_error");
    write_file(&err_dir.join("rn"), "do_one inlist_missing final.mod\n");

    // 4. Unsupported suite: binary fails closed.
    let bin_dir = mesa.join("binary/test_suite/c_bin");
    write_file(&bin_dir.join("rn"), "do_one\n");
    write_file(&bin_dir.join("inlist"), "&binary_job\n/\n");

    // Template dirs must be ignored; unlisted non-template dir reported.
    fs::create_dir_all(mesa.join("star/test_suite/test_case_template"))
        .unwrap();
    fs::create_dir_all(mesa.join("star/test_suite/test_memory")).unwrap();
    fs::create_dir_all(mesa.join("star/test_suite/extra_unlisted")).unwrap();

    let manifest_path = root.join("case_manifest.toml");
    write_file(
        &manifest_path,
        r#"[metadata]
mesa_release = "26.4.1"

[[cases]]
suite = "star"
case = "c_outputs_missing"
required_termination = "max_model_number"

[[cases]]
suite = "star"
case = "c_refused_unmapped"
required_termination = "max_model_number"

[[cases]]
suite = "star"
case = "c_reader_error"
required_termination = "max_model_number"

[[cases]]
suite = "binary"
case = "c_bin"
required_termination = "max_model_number"
"#,
    );

    let extras_path = root.join("extras.json");
    write_file(
        &extras_path,
        r#"{"cases": {"star/c_outputs_missing": ["atm_option"]}}"#,
    );

    let runs_dir = root.join("runs");
    write_file(
        &runs_dir.join("star/c_outputs_missing.json"),
        r#"{"finish": true, "within_target": true, "start_provenance": "own_start"}"#,
    );

    Options {
        manifest: manifest_path,
        mesa_dir: mesa,
        tdc: false,
        extras_decl: Some(extras_path),
        runs_dir: Some(runs_dir),
        include_unlisted: false,
        git_rev: Some("deadbeef".to_owned()),
        json_out: None,
        md_out: None,
    }
}

#[test]
fn synthetic_four_states_provenance_reader_error_and_unmapped_keys() {
    let root = temp_dir("states");
    let report = build_report(&build_synthetic_fixture(&root)).unwrap();

    let out_case = report
        .cases
        .iter()
        .find(|c| c.case == "c_outputs_missing")
        .unwrap();
    assert_eq!(report.total.total, 4);
    assert_eq!(
        report.total.start, 0,
        "outputs_missing must not count as start"
    );
    assert_eq!(
        report.total.starts_outputs_missing, 1,
        "out_case={out_case:?}"
    );
    assert_eq!(report.total.finish, 1);
    assert_eq!(report.total.within_target, 1);
    assert_eq!(report.total.builds_own_start, 1);
    assert_eq!(report.total.starts_from_saved_state, 0);
    assert_eq!(report.total.refused, 1);
    assert_eq!(report.total.reader_error, 1);
    assert_eq!(report.total.unsupported_suite, 1);
    assert_eq!(
        report.suite_extras.get("star"),
        Some(&vec!["extra_unlisted".to_owned()])
    );

    let out_case = report
        .cases
        .iter()
        .find(|c| c.case == "c_outputs_missing")
        .unwrap();
    assert_eq!(out_case.state, CaseState::StartsOutputsMissing);
    assert_eq!(out_case.stage_count, 2);
    assert_eq!(out_case.header, "inlist_s2_header");
    assert_eq!(out_case.start_provenance, StartProvenance::OwnStart);
    assert_eq!(out_case.start_controls_needed, vec!["create_pre_ms"]);

    let ref_case = report
        .cases
        .iter()
        .find(|c| c.case == "c_refused_unmapped")
        .unwrap();
    assert_eq!(ref_case.state, CaseState::Refused);
    assert_eq!(ref_case.start_controls_needed, vec!["load_mod", "relax"]);
    assert!(ref_case.refused_keys.contains(&"opacity_factor".to_owned()));
    assert!(ref_case
        .refused_groups
        .contains(&"opacity_mixture".to_owned()));
    assert!(ref_case.refused_groups.contains(&"atm".to_owned()));
    assert!(ref_case
        .unmapped_keys
        .contains(&"set_to_this_tau_factor".to_owned()));
    assert!(report
        .unmapped_keys
        .contains(&"set_to_this_tau_factor".to_owned()));

    let err_case = report
        .cases
        .iter()
        .find(|c| c.case == "c_reader_error")
        .unwrap();
    assert_eq!(err_case.state, CaseState::ReaderError);
    assert!(err_case.reader_error.is_some());

    let bin_case = report.cases.iter().find(|c| c.case == "c_bin").unwrap();
    assert_eq!(bin_case.state, CaseState::UnsupportedSuite);

    // JSON round-trip and Markdown headline agreement.
    let json_text = report.to_json().to_canonical().unwrap();
    let parsed = Value::parse(&json_text).unwrap();
    assert_eq!(parsed.as_object().unwrap()["schema"].as_str(), Some(SCHEMA));
    let md = report.render_markdown();
    assert!(md.contains(&report.headline_line()));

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
        extras_decl: None,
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
    assert_eq!(
        report.total.start
            + report.total.starts_outputs_missing
            + report.total.refused
            + report.total.reader_error
            + report.total.unsupported_suite,
        report.total.total
    );
}
