// SPDX-License-Identifier: GPL-3.0-or-later
//! Relocated runner unit tests from Layer 3 crates (`#1841`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_runner::{
    is_astero_search_passed, run_astero_test_suite_case_with_hooks,
    run_binary_test_suite_case,
};
use spyres_star::controls::{StarControls, StarError, StarJobControls};
use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::inlist::runner::StarLogsOptions;
use spyres_star::io::model_io::write_mod_string;
use spyres_star::load_zams_model;

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir()
            .join(format!("spyres_runner_unit_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn binary_case_runner_rejects_raw_unsupported_controls() {
    let tmp = TempDirGuard::new("bin_unsup");
    fs::write(
        tmp.root.join("inlist"),
        "&binary_job\n  evolve_both_stars = .false.\n/\n\
         &binary_controls\n  m1 = 10.0\n  m2 = 8.0\n  initial_period_in_days = 5.0\n/\n",
    )
    .expect("write synthetic binary inlist");
    fs::write(
        tmp.root.join("inlist1"),
        "&star_job\n  zero_inner_v_by_mass_msun = 1.0\n/\n\
         &controls\n  initial_mass = 10.0\n/\n",
    )
    .expect("write synthetic component inlist1");
    let err = run_binary_test_suite_case(&tmp.root, Some(4))
        .expect_err("unsupported star control must fail strict binary run");
    let msg = err.to_string();
    assert!(
        matches!(err, StarError::InvalidInput(_))
            && msg.contains("unsupported control")
            && msg.contains("zero_inner_v_by_mass_msun"),
        "unexpected binary case error: {msg}"
    );
}

#[test]
fn just_call_my_extras_runs_init_obs_data_at_startup() {
    let tmp = TempDirGuard::new("just_call_init_obs");
    let dir = &tmp.root;
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS model");
    model.model_number = 99;
    let mod_text = write_mod_string(&model).expect("format start.mod");
    fs::write(dir.join("start.mod"), mod_text).expect("write start.mod");
    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           astero_just_call_my_extras_check_model = .true.\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 100\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'use_first_values'\n\
           correction_scheme = 'kjeldsen'\n\
           delta_nu = -1.0d0\n\
           nl(0) = 3\n\
           freq_target(0,1) = 1900.0d0\n\
           freq_target(0,2) = 2035.0d0\n\
           freq_target(0,3) = 2170.0d0\n\
           freq_sigma(0,1:3) = 1.0d0\n\
         /\n",
    )
    .expect("write astero controls");

    let err = run_astero_test_suite_case_with_hooks(
        dir,
        false,
        Some(1),
        false,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        None,
        None,
    )
    .expect_err("just_call_my_extras must still run init_obs_data first");
    assert!(
        matches!(
            err,
            StarError::InvalidInput(ref msg)
                if msg.contains("must supply value for delta_nu")
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn astero_pass_logic_accepts_limit_num_and_rejects_abnormal() {
    assert!(is_astero_search_passed(
        true,
        "limit_num_chi2_too_big",
        true,
        true
    ));
    assert!(is_astero_search_passed(
        true,
        "chi2_search_limit2",
        true,
        true
    ));
    assert!(is_astero_search_passed(true, "max_age", true, true));
    assert!(!is_astero_search_passed(true, "max_steps_cap", true, true));
    assert!(!is_astero_search_passed(
        true,
        "min_timestep_limit",
        true,
        true
    ));
    assert!(!is_astero_search_passed(
        true,
        "limit_num_chi2_too_big",
        false,
        true
    ));
    assert!(!is_astero_search_passed(
        false,
        "limit_num_chi2_too_big",
        true,
        true
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn provenance_run_record_matches_all_five_rtw_and_incon_003_contracts() {
    use spyres_runner::{build_suite_run_record, collect_star_model_logs};
    use spyres_schema::provenance::ProvenanceValue;
    use spyres_schema::run_record::{JsonValue, RUN_RECORD_SCHEMA};

    let base = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            varcontrol_target: 1.0e-4,
            max_years_for_timestep: 1.0e4,
            ..StarControls::default()
        },
        StarJobControls {
            new_omega: 1.0e-4,
            new_surface_rotation_v: 50.0,
            ..StarJobControls::default()
        },
    )
    .expect("load ZAMS");

    // 1. CFG-RTW-001: star_job set_initial_irradiation
    let mut m_irr = base.clone();
    m_irr
        .override_controls_with("test:seed", "seed flux", |c| {
            c.irradiation_flux = 1.0e8;
        })
        .unwrap();
    m_irr.model_number = 0;
    m_irr
        .apply_star_job_control_write(
            "controls",
            "irradiation_flux",
            None,
            &ProvenanceValue::float(1.0e9),
            "star_job:set_initial_irradiation",
        )
        .unwrap();
    let rec_irr = build_suite_run_record(
        "star",
        "cfg_rtw_001_star_job_set_irradiation",
        &collect_star_model_logs("stage_1", &m_irr),
    );
    assert_eq!(rec_irr.schema, RUN_RECORD_SCHEMA);
    assert_eq!(rec_irr.config_digest_sha256.len(), 64);
    assert!(rec_irr.runtime_overrides.iter().any(|f| {
        f.id == "CFG-RTW-001:controls.irradiation_flux"
            && f.severity == "warn"
            && f.details.get("actor")
                == Some(&JsonValue::String(String::from(
                    "star_job:set_initial_irradiation",
                )))
            && f.details.get("effective_bits")
                == Some(&JsonValue::String(format!(
                    "0x{:016x}",
                    1.0e9_f64.to_bits()
                )))
            && f.details.get("prior_bits")
                == Some(&JsonValue::String(format!(
                    "0x{:016x}",
                    1.0e8_f64.to_bits()
                )))
    }));

    // 2. CFG-RTW-002: ExplicitOverride
    let mut m_ovr = base.clone();
    m_ovr.model_number = 250;
    m_ovr
        .override_control(
            "controls",
            "varcontrol_target",
            None,
            &ProvenanceValue::float(3.0e-5),
            "notebook:cell_4",
            "tighten varcontrol near core helium flash",
        )
        .unwrap();
    let rec_ovr = build_suite_run_record(
        "star",
        "cfg_rtw_002_extras_and_override_control",
        &collect_star_model_logs("stage_1", &m_ovr),
    );
    assert!(rec_ovr.runtime_overrides.iter().any(|f| {
        f.id == "CFG-RTW-002:controls.varcontrol_target"
            && f.severity == "warn"
            && f.details.get("actor")
                == Some(&JsonValue::String(String::from("notebook:cell_4")))
            && f.details.get("reason")
                == Some(&JsonValue::String(String::from(
                    "tighten varcontrol near core helium flash",
                )))
            && f.details.get("model_number") == Some(&JsonValue::Int(250))
            && f.details.get("effective_bits")
                == Some(&JsonValue::String(format!(
                    "0x{:016x}",
                    3.0e-5_f64.to_bits()
                )))
    }));

    // 3. CFG-RTW-002: ExtrasHook
    let mut m_hook = base.clone();
    m_hook.model_number = 12;
    m_hook.apply_extras_controls_diff("extras:extras_check_model", |c| {
        c.varcontrol_target = 5.0e-5;
    });
    let rec_hook = build_suite_run_record(
        "star",
        "cfg_rtw_002_extras_hook",
        &collect_star_model_logs("stage_1", &m_hook),
    );
    assert!(rec_hook.runtime_overrides.iter().any(|f| {
        f.id == "CFG-RTW-002:controls.varcontrol_target"
            && f.severity == "warn"
            && f.details.get("actor")
                == Some(&JsonValue::String(String::from(
                    "extras:extras_check_model",
                )))
            && f.details.get("kind")
                == Some(&JsonValue::String(String::from("ExtrasHook")))
            && f.details.get("model_number") == Some(&JsonValue::Int(12))
    }));

    // 4. CFG-RTW-003: MesaInternalWrite deduplicated note
    let mut m_int = base.clone();
    m_int.model_number = 5;
    m_int.with_internal_controls_diff(
        "evolve:hi_t_max_timestep",
        "spyres:test_evolve_hi_t_limit",
        |c| {
            c.max_years_for_timestep = 100.0;
            c.ts_stop.max_timestep = 3_155_760_000.0;
        },
    );
    let rec_int = build_suite_run_record(
        "star",
        "cfg_rtw_003_mesa_internal_max_timestep",
        &collect_star_model_logs("stage_1", &m_int),
    );
    assert_eq!(rec_int.runtime_overrides, []);
    assert!(rec_int.internal_write_notes.iter().any(|f| {
        f.rule == "CFG-RTW-003"
            && f.severity == "note"
            && f.details.get("site_id")
                == Some(&JsonValue::String(String::from(
                    "evolve:hi_t_max_timestep",
                )))
            && f.details.get("key")
                == Some(&JsonValue::String(String::from(
                    "controls.max_years_for_timestep",
                )))
    }));
    let json_int = rec_int.to_json_pretty();
    assert!(json_int.contains("\"schema\": \"spyres-run-record/1\""));
    let JsonValue::Object(root) = rec_int.to_json_value() else {
        panic!("expected object root");
    };
    assert_eq!(root.len(), 15);

    // 5. CFG-INCON-003 / CFG-RTW-001: star_job rotation overwrite
    let mut m_rot = base;
    m_rot.model_number = 0;
    m_rot
        .apply_star_job_control_write(
            "star_job",
            "new_omega",
            None,
            &ProvenanceValue::float(2.0e-4),
            "star_job:set_initial_surface_rotation_v",
        )
        .unwrap();
    let rec_rot = build_suite_run_record(
        "star",
        "cfg_incon_003_competing_rotation_targets",
        &collect_star_model_logs("stage_1", &m_rot),
    );
    assert!(rec_rot.runtime_overrides.iter().any(|f| {
        f.id == "CFG-RTW-001:star_job.new_omega"
            && f.details.get("actor")
                == Some(&JsonValue::String(String::from(
                    "star_job:set_initial_surface_rotation_v",
                )))
            && f.details.get("prior_bits")
                == Some(&JsonValue::String(format!(
                    "0x{:016x}",
                    1.0e-4_f64.to_bits()
                )))
    }));
}

#[test]
#[allow(clippy::too_many_lines)]
fn suite_runners_emit_run_record_json_for_star_binary_and_astero() {
    use spyres_binary::{BinaryLogsOptions, DefaultBinaryExtras};
    use spyres_runner::{
        run_astero_test_suite_case_with_run_record,
        run_binary_test_suite_case_with_run_record,
        run_test_suite_case_with_run_record,
    };
    use spyres_schema::run_record::RUN_RECORD_SCHEMA;
    use spyres_star::DefaultStarExtras;

    let tmp = TempDirGuard::new("suite_run_records");
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load ZAMS");
    model.model_number = 0;
    let mod_text = write_mod_string(&model).expect("format start.mod");

    // Star case writing run_record.json under output_root.
    let star_dir = tmp.root.join("star_case");
    let star_out = tmp.root.join("star_out");
    fs::create_dir_all(&star_dir).unwrap();
    fs::write(star_dir.join("start.mod"), &mod_text).unwrap();
    fs::write(
        star_dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 1\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .unwrap();
    let (_s_rep, s_rec) = run_test_suite_case_with_run_record(
        &star_dir,
        true,
        Some(1),
        false,
        StarLogsOptions {
            output_root: Some(&star_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
            save_search_tracks: false,
        },
        InlistLoadOptions::default(),
        &mut DefaultStarExtras,
    )
    .expect("star run_record run");
    assert_eq!(s_rec.schema, RUN_RECORD_SCHEMA);
    assert_eq!(s_rec.config_digest_sha256.len(), 64);
    assert!(star_out.join("run_record.json").is_file());

    // Binary case writing run_record.json under output_root.
    let bin_dir = tmp.root.join("bin_case");
    let bin_out = tmp.root.join("bin_out");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::write(bin_dir.join("start.mod"), &mod_text).unwrap();
    fs::write(
        bin_dir.join("inlist"),
        "&binary_job\n  evolve_both_stars = .false.\n/\n\
         &binary_controls\n  m1 = 1.0\n  m2 = 0.8\n  initial_period_in_days = 5.0\n/\n",
    )
    .unwrap();
    fs::write(
        bin_dir.join("inlist1"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 1\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .unwrap();
    let (_b_rep, b_rec) = run_binary_test_suite_case_with_run_record(
        &bin_dir,
        Some(1),
        BinaryLogsOptions {
            output_root: Some(&bin_out),
            explicit_binary_history_file: None,
            history_interval_override: Some(1),
            write_star_logs: false,
        },
        InlistLoadOptions::default(),
        &mut DefaultBinaryExtras,
    )
    .expect("binary run_record run");
    assert_eq!(b_rec.schema, RUN_RECORD_SCHEMA);
    assert_eq!(b_rec.config_digest_sha256.len(), 64);
    assert!(bin_out.join("run_record.json").is_file());

    // Astero case (just_call_my_extras delegation) writing run_record.json.
    let ast_dir = tmp.root.join("ast_case");
    let ast_out = tmp.root.join("ast_out");
    fs::create_dir_all(&ast_dir).unwrap();
    fs::write(ast_dir.join("start.mod"), &mod_text).unwrap();
    fs::write(
        ast_dir.join("inlist"),
        "&star_job\n\
           astero_just_call_my_extras_check_model = .true.\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 1\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .unwrap();
    fs::write(
        ast_dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'use_first_values'\n\
           correction_scheme = 'kjeldsen'\n\
           delta_nu = 135.0d0\n\
           nl(0) = 1\n\
           freq_target(0,1) = 2000.0d0\n\
           freq_sigma(0,1) = 1.0d0\n\
         /\n",
    )
    .unwrap();
    let (_a_rep, a_rec) = run_astero_test_suite_case_with_run_record(
        &ast_dir,
        true,
        Some(1),
        false,
        StarLogsOptions {
            output_root: Some(&ast_out),
            explicit_history_file: None,
            history_interval_override: Some(1),
            write_profiles_override: Some(false),
            save_search_tracks: false,
        },
        InlistLoadOptions::default(),
        None,
        None,
    )
    .expect("astero run_record run");
    assert_eq!(a_rec.schema, RUN_RECORD_SCHEMA);
    assert_eq!(a_rec.config_digest_sha256.len(), 64);
    assert!(ast_out.join("run_record.json").is_file());
}
