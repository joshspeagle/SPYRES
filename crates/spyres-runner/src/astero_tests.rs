// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `search/e2e.rs`.

use std::fs;

use super::{
    copy_generated_staged_artifacts, finalize_astero_case_report,
    is_astero_search_passed, snapshot_staged_files,
};
use spyres_astero::eval::sample::AsteroSampleResult;
use spyres_astero::inlist::controls::{AsteroSearchControls, MAX_CONSTRAINTS};
use spyres_astero::search::driver::AsteroSearchReport;
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::inlist::runner::StageRunReport;
use spyres_star::io::history_cols_legacy::extract_history_row;
use spyres_star::state::model::StarModel;

fn sample_with_model(
    sample_number: usize,
    model_number: usize,
    chi2: f64,
) -> AsteroSampleResult {
    AsteroSampleResult {
        sample_number,
        params: AsteroSearchControls::default().first_params(),
        model_number,
        age_yr: 4.57e9,
        teff: 5777.0,
        logg: 4.44,
        log_l: 0.0,
        log_r: 0.0,
        constraint_values: [f64::NAN; MAX_CONSTRAINTS],
        delta_nu_uhz: 135.0,
        nu_max_uhz: 3090.0,
        a_div_r: 0.0,
        correction_r: 0.0,
        chi2,
        chi2_seismo: chi2,
        chi2_spectro: 0.0,
        chi2_radial: chi2,
        chi2_r010: 0.0,
        chi2_r02: 0.0,
        model_freqs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_freqs_corr: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_inertias: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_orders: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        surf_coef1: 0.0,
        surf_coef2: 0.0,
        ratios_n: 0,
        ratios_l0_first: 0,
        ratios_l1_first: 0,
        obs_r01: Vec::new(),
        obs_r01_sigmas: Vec::new(),
        model_r01: Vec::new(),
        obs_r10: Vec::new(),
        obs_r10_sigmas: Vec::new(),
        model_r10: Vec::new(),
        obs_r02: Vec::new(),
        obs_r02_sigmas: Vec::new(),
        model_r02: Vec::new(),
        model_freqs_alt_up: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_freqs_corr_alt_up: [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        model_inertias_alt_up: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_orders_alt_up: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_freqs_alt_down: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        model_freqs_corr_alt_down: [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        model_inertias_alt_down: [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ],
        model_orders_alt_down: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        op_code: None,
        freq_corr_applied: false,
    }
}

#[test]
fn test_is_astero_search_passed_accepts_xtra1_and_blocks_abnormal() {
    assert!(is_astero_search_passed(true, "xtra1", true, true));
    assert!(is_astero_search_passed(
        true,
        "chi2_search_limit2",
        true,
        true
    ));
    assert!(!is_astero_search_passed(true, "max_steps_cap", true, true));
    assert!(!is_astero_search_passed(true, "xtra1", false, true));
    assert!(!is_astero_search_passed(true, "xtra1", true, false));
}

#[test]
fn test_finalize_astero_case_report_preserves_stage_model_numbers() {
    let mut last_mod = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    last_mod.model_number = 737;
    let mut stage_hr =
        extract_history_row(&last_mod).expect("extract_history_row");
    stage_hr.model_number = 737;

    let track_stage = StageRunReport {
        inlist_name: String::from("inlist"),
        steps_taken: 737,
        total_newton_iterations: 1500,
        total_retries: 0,
        termination_code: String::from("xtra1"),
        has_termination_code: true,
        runtime_sec: 1.5,
        final_history: stage_hr,
        history_rows: vec![stage_hr],
        counters: None,
    };

    let rep = AsteroSearchReport {
        search_type: String::from("use_first_values"),
        samples: vec![sample_with_model(1, 734, 2.800_488)],
        best_sample_idx: Some(0),
        best_chi2: 2.800_488,
        total_steps: 737,
        track_stages: vec![track_stage],
        best_termination: Some(String::from("xtra1")),
        last_termination: String::from("xtra1"),
        last_model: None,
        astero_write_log: None,
    };

    let case_rep = finalize_astero_case_report(
        "example_astero",
        &rep,
        &last_mod,
        1.5,
        None,
        false,
        false,
    )
    .expect("finalize_astero_case_report");
    assert!(case_rep.passed);
    assert_eq!(case_rep.total_steps, 737);
    assert_eq!(case_rep.stages.len(), 1);
    assert_eq!(case_rep.stages[0].final_history.model_number, 737);
    assert_eq!(case_rep.stages[0].termination_code, "xtra1");
    assert!(case_rep.termination_code.ends_with("_term=xtra1"));
}

#[test]
fn test_finalize_astero_case_report_preserves_multitrack_stages() {
    let mut last_mod = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    last_mod.model_number = 508;
    let mut hr0 = extract_history_row(&last_mod).expect("extract_history_row");
    hr0.model_number = 508;
    let mut hr1 = extract_history_row(&last_mod).expect("extract_history_row");
    hr1.model_number = 508;

    let stages = vec![
        StageRunReport {
            inlist_name: String::from("inlist"),
            steps_taken: 508,
            total_newton_iterations: 1000,
            total_retries: 1,
            termination_code: String::from("chi2_search_limit2"),
            has_termination_code: true,
            runtime_sec: 1.0,
            final_history: hr0,
            history_rows: vec![hr0],
            counters: None,
        },
        StageRunReport {
            inlist_name: String::from("inlist"),
            steps_taken: 508,
            total_newton_iterations: 1020,
            total_retries: 2,
            termination_code: String::from("chi2_search_limit2"),
            has_termination_code: true,
            runtime_sec: 1.0,
            final_history: hr1,
            history_rows: vec![hr1],
            counters: None,
        },
    ];

    let rep = AsteroSearchReport {
        search_type: String::from("from_file"),
        samples: vec![
            sample_with_model(1, 490, 3.0),
            sample_with_model(2, 495, 2.5),
        ],
        best_sample_idx: Some(1),
        best_chi2: 2.5,
        total_steps: 1016,
        track_stages: stages,
        best_termination: Some(String::from("chi2_search_limit2")),
        last_termination: String::from("chi2_search_limit2"),
        last_model: None,
        astero_write_log: None,
    };

    let case_rep = finalize_astero_case_report(
        "fast_from_file",
        &rep,
        &last_mod,
        2.0,
        None,
        false,
        false,
    )
    .expect("finalize_astero_case_report");
    assert!(case_rep.passed);
    assert_eq!(case_rep.stages.len(), 2);
    assert_eq!(case_rep.stages[0].final_history.model_number, 508);
    assert_eq!(case_rep.stages[1].final_history.model_number, 508);
    assert_eq!(case_rep.total_steps, 1016);
    assert_eq!(case_rep.total_newton_iterations, 2020);
    assert_eq!(case_rep.total_retries, 3);
}

#[test]
fn test_finalize_astero_case_report_empty_track_stages_uses_measured_iters() {
    let mut last_mod = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    last_mod.model_number = 10;
    last_mod.total_num_solver_iterations = 17;

    let rep = AsteroSearchReport {
        search_type: String::from("use_first_values"),
        samples: vec![sample_with_model(1, 10, 1.2)],
        best_sample_idx: Some(0),
        best_chi2: 1.2,
        total_steps: 10,
        track_stages: Vec::new(),
        best_termination: Some(String::from("xtra1")),
        last_termination: String::from("xtra1"),
        last_model: None,
        astero_write_log: None,
    };

    let case_rep = finalize_astero_case_report(
        "empty_tracks_measured",
        &rep,
        &last_mod,
        0.5,
        None,
        false,
        false,
    )
    .expect("finalize_astero_case_report");
    assert_eq!(case_rep.stages.len(), 1);
    assert_eq!(case_rep.stages[0].total_newton_iterations, 17);
    assert_eq!(case_rep.total_newton_iterations, 17);

    last_mod.total_num_solver_iterations = 0;
    let zero_rep = finalize_astero_case_report(
        "empty_tracks_zero",
        &rep,
        &last_mod,
        0.5,
        None,
        false,
        false,
    )
    .expect("finalize_astero_case_report");
    assert_eq!(zero_rep.stages[0].total_newton_iterations, 0);
    assert_eq!(zero_rep.total_newton_iterations, 0);
}

#[test]
fn test_copy_generated_staged_artifacts_preserves_photos_and_models() {
    let base = std::env::temp_dir()
        .join(format!("spyres_astero_staged_copy_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let staged = base.join("staged");
    let out_root = base.join("out");
    fs::create_dir_all(staged.join("docs")).expect("docs");
    fs::create_dir_all(out_root.join("LOGS")).expect("out LOGS");
    fs::write(staged.join("inlist"), "orig inlist\n").expect("inlist");
    fs::write(staged.join("rn"), "#!/bin/sh\n").expect("rn");
    fs::write(staged.join("input.mod"), "unchanged\n").expect("input.mod");
    fs::write(staged.join("docs").join("readme.txt"), "doc\n").expect("doc");
    fs::write(out_root.join("LOGS").join("history.data"), "streamed\n")
        .expect("streamed hist");

    let pre = snapshot_staged_files(&staged).expect("pre snapshot");

    // Simulate artifacts written inside `TempCaseStaging` during evolution.
    fs::write(staged.join("inlist"), "rewritten driver\n").expect("inlist 2");
    fs::write(staged.join("final.mod"), "final model bytes\n")
        .expect("final.mod");
    fs::create_dir_all(staged.join("photos")).expect("photos");
    fs::write(staged.join("photos").join("x050"), b"photo50").expect("x050");
    fs::create_dir_all(staged.join("LOGS")).expect("staged LOGS");
    fs::write(staged.join("LOGS").join("history.data"), "stale\n")
        .expect("staged hist");

    let copied = copy_generated_staged_artifacts(&staged, &pre, &out_root)
        .expect("copy generated artifacts");
    assert_eq!(copied.len(), 2);
    assert_eq!(
        fs::read_to_string(out_root.join("final.mod")).expect("read final"),
        "final model bytes\n"
    );
    assert_eq!(
        fs::read(out_root.join("photos").join("x050")).expect("read x050"),
        b"photo50"
    );
    assert!(!out_root.join("inlist").exists());
    assert!(!out_root.join("input.mod").exists());
    assert!(!out_root.join("docs").exists());
    assert_eq!(
        fs::read_to_string(out_root.join("LOGS").join("history.data"))
            .expect("streamed history preserved"),
        "streamed\n"
    );

    fs::remove_dir_all(&base).expect("cleanup");
}

#[test]
fn test_finalize_empty_track_stages_keeps_has_termination_code_false() {
    let last_mod = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    let rep = AsteroSearchReport {
        search_type: String::from("from_file"),
        samples: vec![sample_with_model(1, 10, 1.5)],
        best_sample_idx: Some(0),
        best_chi2: 1.5,
        total_steps: 10,
        track_stages: Vec::new(),
        best_termination: Some(String::from("chi2_search_limit2")),
        last_termination: String::from("chi2_search_limit2"),
        last_model: None,
        astero_write_log: None,
    };
    let case_rep = finalize_astero_case_report(
        "empty_tracks_fallback",
        &rep,
        &last_mod,
        0.5,
        None,
        false,
        false,
    )
    .expect("finalize fallback report");
    assert_eq!(case_rep.stages.len(), 1);
    assert!(!case_rep.stages[0].has_termination_code);
    assert_eq!(case_rep.stages[0].termination_code, "");
    assert!(case_rep
        .termination_code
        .ends_with("_term=chi2_search_limit2"));
}

#[test]
fn test_run_astero_search_case_copies_staged_artifacts_on_error() {
    use spyres_star::controls::StarError;
    use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
    use spyres_star::inlist::runner::StarLogsOptions;

    struct FailingSetParamHook;
    impl spyres_astero::search::driver::AsteroCaseHooks for FailingSetParamHook {
        fn set_param(
            &mut self,
            bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            fs::write(bundle.case_dir.join("err_artifact.dat"), b"partial\n")
                .expect("write staged artifact before error");
            Err(StarError::InvalidInput(String::from("boom during search")))
        }

        fn set_constraint_value(
            &mut self,
            _model: &StarModel,
            _ctrl: &AsteroSearchControls,
            _name: &str,
        ) -> Result<f64, StarError> {
            Ok(0.0)
        }
    }

    let base = std::env::temp_dir()
        .join(format!("spyres_astero_err_copy_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src_dir = base.join("err_case");
    let out_root = base.join("out");
    fs::create_dir_all(&src_dir).expect("src_dir");
    fs::create_dir_all(&out_root).expect("out_root");
    fs::write(
        src_dir.join("inlist"),
        "&star_job\n/\n&controls\n/\n&kap\n/\n",
    )
    .expect("inlist");
    fs::write(
        src_dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'use_first_values'\n\
           param_name(1) = 'initial_mass'\n\
         /\n",
    )
    .expect("astero controls");

    let staging = crate::staging::TempCaseStaging::new(&src_dir)
        .expect("create TempCaseStaging");
    let logs_opts = StarLogsOptions {
        output_root: Some(&out_root),
        ..StarLogsOptions::default()
    };
    let mut hook = FailingSetParamHook;
    let err = super::run_astero_search_case_with_run_record(
        &staging,
        "err_case",
        None,
        false,
        logs_opts,
        InlistLoadOptions::default(),
        Some(&mut hook),
    )
    .expect_err("expected search error");
    assert!(
        matches!(err, StarError::InvalidInput(ref m) if m == "boom during search")
    );
    assert_eq!(
        fs::read(out_root.join("err_artifact.dat"))
            .expect("staged artifact copied despite error"),
        b"partial\n"
    );

    drop(staging);
    fs::remove_dir_all(&base).expect("cleanup");
}

const ASTERO_EXTRAS_CFG_TOML: &str = "\
schema = \"spyres-config/1\"
mesa_release = \"26.4.1\"

[run]
suite = \"astero\"
physics = \"mesa-26.4.1\"
arithmetic = \"strict\"
backend = \"rust\"

[extras]
language = \"none\"

[star_job]
astero_just_call_my_extras_check_model = true

[controls]

[astero_search_controls]
";

#[test]
fn test_run_astero_config_just_call_extras_copies_staged_artifacts() {
    use std::path::{Path, PathBuf};

    use spyres_star::controls::StarError;
    use spyres_star::inlist::config_v1::ConfigLoadOptions;
    use spyres_star::inlist::runner::{StarExtras, StarLogsOptions};

    #[derive(Default)]
    struct StagingArtifactExtras {
        staged_dir: Option<PathBuf>,
    }

    impl StarExtras for StagingArtifactExtras {
        fn set_staged_case_dir(&mut self, case_dir: &Path) {
            self.staged_dir = Some(case_dir.to_path_buf());
        }

        fn extras_controls(
            &mut self,
            _model: &mut StarModel,
        ) -> Result<(), StarError> {
            let staged = self
                .staged_dir
                .as_deref()
                .expect("runner must supply staged case dir before stage");
            fs::write(staged.join("adipls-status.log"), b"status ok\n")
                .expect("write extras output");
            fs::write(staged.join("final.mod"), b"model bytes\n")
                .expect("write final model");
            fs::create_dir_all(staged.join("photos")).expect("photos dir");
            fs::write(staged.join("photos").join("x001"), b"photo bytes")
                .expect("write photo");
            Err(StarError::InvalidInput(String::from(
                "stop after staged writes",
            )))
        }
    }

    let base = std::env::temp_dir()
        .join(format!("spyres_astero_cfg_copy_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src_dir = base.join("cfg_case");
    let out_root = base.join("out");
    fs::create_dir_all(&src_dir).expect("src_dir");
    fs::create_dir_all(&out_root).expect("out_root");
    let cfg_path = base.join("spyres.toml");
    fs::write(&cfg_path, ASTERO_EXTRAS_CFG_TOML).expect("write spyres.toml");

    let cfg_opts = ConfigLoadOptions {
        inputs_base_dir: Some(src_dir.clone()),
        verify_input_files: false,
        allow_unsupported_controls: false,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let logs_opts = StarLogsOptions {
        output_root: Some(&out_root),
        ..StarLogsOptions::default()
    };
    let mut extras = StagingArtifactExtras::default();
    let err = super::run_astero_config_with_run_record(
        &cfg_path,
        &cfg_opts,
        true,
        None,
        false,
        logs_opts,
        None,
        Some(&mut extras),
    )
    .expect_err("expected controlled stop after writing staged artifacts");
    assert!(
        matches!(err, StarError::InvalidInput(ref m) if m == "stop after staged writes"),
        "unexpected error: {err}"
    );
    assert_eq!(
        fs::read(out_root.join("adipls-status.log"))
            .expect("extras output copied to output_root"),
        b"status ok\n"
    );
    assert_eq!(
        fs::read(out_root.join("final.mod"))
            .expect("final.mod copied to output_root"),
        b"model bytes\n"
    );
    assert_eq!(
        fs::read(out_root.join("photos").join("x001"))
            .expect("photo copied to output_root"),
        b"photo bytes"
    );
    assert!(
        !src_dir.join("adipls-status.log").exists()
            && !src_dir.join("final.mod").exists()
            && !src_dir.join("photos").exists(),
        "inner TempCaseStaging must keep source dir untouched"
    );

    fs::remove_dir_all(&base).expect("cleanup");
}

#[test]
fn record_harness_tracks_instrument_records_only_when_enabled() {
    let mut rec = crate::provenance::build_suite_run_record(
        "astero",
        "synthetic_case",
        &[],
    );
    let base_len = rec.inputs.len();
    let base_digest = rec.config_digest_sha256.clone();

    super::record_harness_tracks_instrument(&mut rec, false);
    assert_eq!(rec.inputs.len(), base_len);
    assert_eq!(rec.config_digest_sha256, base_digest);

    super::record_harness_tracks_instrument(&mut rec, true);
    assert_eq!(rec.inputs.len(), base_len + 1);
    let inst = rec.inputs.last().expect("instrument entry");
    assert_eq!(inst.stage, "harness");
    assert_eq!(inst.kind, "instrument");
    assert_eq!(inst.path, "save_search_tracks=true");
    assert_eq!(
        rec.config_digest_sha256,
        spyres_utils::sha256::compute_sha256_bytes(
            rec.canonical_provenance_json().as_bytes()
        )
    );
}

#[test]
fn astero_run_options_default_matches_legacy_entry_defaults() {
    let opts = super::AsteroRunOptions::default();
    assert!(opts.skip_optional);
    assert!(opts.max_steps_per_stage.is_none());
    assert!(opts.verify_restart);
    assert_eq!(
        opts.inlist_opts,
        spyres_star::inlist::parser::InlistLoadOptions::default()
    );
    assert!(opts.logs_opts.output_root.is_none());
}
