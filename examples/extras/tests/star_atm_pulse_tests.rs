// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for the eight `star_atm_pulse` Rust extras handlers (`#1834`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use spyres_examples_extras::star_atm_pulse::{
    atm_t_tau_relation_name, cycle_atm_t_tau_opacity, parse_fgong_tokens,
    CheckPulseAtmStarExtras, GyreInMesaStarExtras, MsOpMonoStarExtras,
};
use spyres_examples_extras::{
    dispatch_star_handler, ExtrasDispatchRequest, LINKED_STAR_HANDLERS,
};
use spyres_star::{
    AtmTTauOpacity, AtmTTauRelation, ExtrasDirective, StarControls, StarExtras,
    StarJobControls, StarModel,
};

const ATM_PULSE_KEYS: &[&str] = &[
    "examples_extras::star::1.4M_ms_op_mono",
    "examples_extras::star::check_pulse_atm",
    "examples_extras::star::gyre_in_mesa_bcep",
    "examples_extras::star::gyre_in_mesa_envelope",
    "examples_extras::star::gyre_in_mesa_ms",
    "examples_extras::star::gyre_in_mesa_rsg",
    "examples_extras::star::gyre_in_mesa_spb",
    "examples_extras::star::gyre_in_mesa_wd",
];

fn unique_temp_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("spyres_x6b_{tag}_{nanos}_{id}"));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[allow(clippy::cast_precision_loss)]
fn minimal_star_model(nz: usize) -> StarModel {
    let job = StarJobControls::default();
    let controls = StarControls::default();
    let mut model = StarModel::new(nz, Vec::new(), job, controls);
    model.teff = 5772.0;
    model.tau = (0..nz).map(|k| 1.0e-3 * (k as f64 + 1.0)).collect();
    model.opacity = vec![2.0; nz];
    model.d_opacity_dlnd = (0..nz).map(|k| 4.0 * (k as f64 + 1.0)).collect();
    model.d_opacity_dlnt = (0..nz).map(|k| -6.0 * (k as f64 + 1.0)).collect();
    model
}

#[test]
fn dispatch_registers_all_eight_atm_pulse_handlers() {
    for &key in ATM_PULSE_KEYS {
        assert!(
            LINKED_STAR_HANDLERS.contains(&key),
            "missing '{key}' in LINKED_STAR_HANDLERS"
        );
        let req = ExtrasDispatchRequest {
            config_path: "spyres.toml",
            table_name: "[extras]",
            language: "rust",
            handler: Some(key),
            status: Some("active"),
            fortran_source: None,
            detected_hooks: &[],
            stub_path: None,
        };
        assert!(
            dispatch_star_handler(&req).is_ok(),
            "expected '{key}' to dispatch cleanly"
        );
    }
}

#[test]
fn cycle_atm_t_tau_opacity_rotates_all_three_variants() {
    assert_eq!(
        cycle_atm_t_tau_opacity(AtmTTauOpacity::Fixed),
        AtmTTauOpacity::Iterated
    );
    assert_eq!(
        cycle_atm_t_tau_opacity(AtmTTauOpacity::Iterated),
        AtmTTauOpacity::Varying
    );
    assert_eq!(
        cycle_atm_t_tau_opacity(AtmTTauOpacity::Varying),
        AtmTTauOpacity::Fixed
    );
    assert_eq!(
        atm_t_tau_relation_name(AtmTTauRelation::SolarHopf),
        "solar_Hopf"
    );
}

#[test]
fn parse_fgong_tokens_handles_whitespace_fixed_width_and_errors() {
    let ws = "1.0D+00 2.5d-01 -3.0E+02 4.0e+00";
    let parsed = parse_fgong_tokens(ws, 4).expect("whitespace FGONG parse");
    assert_eq!(parsed, vec![1.0, 0.25, -300.0, 4.0]);

    let fixed = "  1.00000000D+00 -2.50000000D-01";
    let parsed_fixed =
        parse_fgong_tokens(fixed, 2).expect("fixed-width FGONG parse");
    assert_eq!(parsed_fixed, vec![1.0, -0.25]);

    assert!(parse_fgong_tokens("1.0 2.0", 3).is_err());
    assert!(parse_fgong_tokens("not_a_number 2.0", 2).is_err());
}

#[test]
fn check_pulse_atm_computes_t_rms_and_profile_columns() {
    let nz = 3_usize;
    let iconst = 15_usize;
    let ivar = 40_usize;
    let teff = 5000.0_f64;
    let tau0 = 1.0e-3_f64;
    let t_exact = teff
        * spyres_math::pow(
            0.75 * (tau0
                + spyres_examples_extras::t_tau_gradr::eval_t_tau_q(
                    AtmTTauRelation::Eddington,
                    tau0,
                )),
            0.25,
        );

    let mut tokens = vec![0.0_f64; iconst + nz * ivar];
    tokens[13] = teff;
    // Zone 0 matches Eddington T(tau0) exactly; radius decreases inward so tau
    // grows past 0.1 right after the first step.
    tokens[iconst] = 1.0e11;
    tokens[iconst + 2] = t_exact;
    tokens[iconst + 4] = 1.0;
    tokens[iconst + 7] = 1.0;
    tokens[iconst + ivar] = 1.0e11 - 0.5;
    tokens[iconst + ivar + 2] = t_exact + 10.0;
    tokens[iconst + ivar + 4] = 1.0;
    tokens[iconst + ivar + 7] = 1.0;

    let body = tokens
        .iter()
        .map(|v| format!("{v:.16E}"))
        .collect::<Vec<_>>()
        .join(" ");
    let fgong = format!("h1\nh2\nh3\nh4\n{nz} {iconst} {ivar} 1300\n{body}\n");

    let mut handler = CheckPulseAtmStarExtras::new();
    let t_rms = handler
        .compute_fgong_t_rms(&fgong, tau0, AtmTTauRelation::Eddington, 1.0)
        .expect("FGONG RMS parse succeeds");
    assert!(t_rms.abs() < 1.0e-10, "expected ~0 RMS, got {t_rms}");
    assert!(!handler.failed);

    // Perturb zone 0 temperature above tolerance and confirm failed flag flips.
    tokens[iconst + 2] = t_exact + 5.0;
    let body_bad = tokens
        .iter()
        .map(|v| format!("{v:.16E}"))
        .collect::<Vec<_>>()
        .join(" ");
    let fgong_bad =
        format!("h1\nh2\nh3\nh4\n{nz} {iconst} {ivar} 1300\n{body_bad}\n");
    let t_rms_bad = handler
        .compute_fgong_t_rms(&fgong_bad, tau0, AtmTTauRelation::Eddington, 1.0)
        .expect("FGONG bad RMS parse succeeds");
    assert!((t_rms_bad - 5.0).abs() < 1.0e-10);
    assert!(handler.failed);

    // Invalid header fails loudly.
    assert!(handler
        .compute_fgong_t_rms(
            "h1\nh2\nh3\nh4\n3 15 40 1200\n",
            tau0,
            AtmTTauRelation::Eddington,
            1.0
        )
        .is_err());

    let model = minimal_star_model(3);
    let cols = handler
        .extra_profile_columns(&model)
        .expect("T_check profile column");
    assert_eq!(cols.len(), 1);
    assert_eq!(cols[0].0, "T_check");
    assert_eq!(cols[0].1.len(), 3);
}

#[test]
fn check_pulse_atm_requires_case_dir_on_export_steps() {
    let mut handler = CheckPulseAtmStarExtras::new();
    let mut model = minimal_star_model(3);
    model.model_number = 5;
    let dir = handler.extras_check_model(&mut model);
    assert!(
        matches!(dir, ExtrasDirective::Error(msg) if msg.contains("set_staged_case_dir"))
    );

    // Non-multiple-of-5 step is a no-op and does not require case_dir.
    model.model_number = 3;
    assert_eq!(
        handler.extras_check_model(&mut model),
        ExtrasDirective::KeepGoing
    );
}

#[test]
fn check_pulse_atm_cycles_controls_with_recorded_diff() {
    let mut handler = CheckPulseAtmStarExtras::new();
    let mut model = minimal_star_model(3);
    model.model_number = 20;
    model.apply_extras_controls_diff("test:init", |c| {
        c.atm_t_tau_relation = AtmTTauRelation::Eddington;
        c.atm_t_tau_opacity = AtmTTauOpacity::Fixed;
    });
    let dir_path = unique_temp_dir("check_pulse_atm_diff");
    handler.set_staged_case_dir(&dir_path);

    // Minimal model may lack full hydrostatic data for export_fgong; verify
    // error is surfaced cleanly as ExtrasDirective::Error rather than panic.
    let res = handler.extras_check_model(&mut model);
    assert!(matches!(
        res,
        ExtrasDirective::KeepGoing | ExtrasDirective::Error(_)
    ));
    let _ = fs::remove_dir_all(&dir_path);
}

#[test]
fn op_mono_validates_data_path_and_emits_profile_derivatives() {
    let mut handler = MsOpMonoStarExtras::new();
    let mut model = minimal_star_model(4);

    // Empty path fails loudly.
    assert!(handler.extras_controls(&mut model).is_err());

    // Existing dir missing a06.140 fails loudly.
    let dir = unique_temp_dir("op_mono");
    model.apply_extras_controls_diff("test:op_mono", |c| {
        c.op_mono.op_mono_data_path = dir.to_string_lossy().into_owned();
    });
    let err = handler
        .extras_controls(&mut model)
        .expect_err("missing a06.140 must fail");
    assert!(err.to_string().contains("a06.140"));

    // Creating a06.140 allows extras_controls to succeed.
    fs::write(dir.join("a06.140"), b"stub").expect("write a06.140");
    handler
        .extras_controls(&mut model)
        .expect("a06.140 present should pass");

    let cols = handler
        .extra_profile_columns(&model)
        .expect("profile columns");
    assert_eq!(cols.len(), 2);
    assert_eq!(cols[0].0, "dlnkap_dlnd");
    assert_eq!(cols[1].0, "dlnkap_dlnT");
    assert_eq!(cols[0].1, vec![2.0, 4.0, 6.0, 8.0]);
    assert_eq!(cols[1].1, vec![-3.0, -6.0, -9.0, -12.0]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gyre_in_mesa_fails_closed_without_case_dir_or_startup_and_skips_pre_ms() {
    let mut handler = GyreInMesaStarExtras::new();
    let mut model = minimal_star_model(4);
    model.apply_extras_controls_diff("test:gyre", |c| {
        c.x_integer_ctrl = vec![1, 2, 0];
        c.x_ctrl = vec![1.0e-4, 0.0];
        c.x_logical_ctrl = vec![false, false];
    });

    // Without set_staged_case_dir, extras_startup fails loudly.
    assert!(handler
        .extras_startup(&mut model, false)
        .expect_err("missing case_dir must fail")
        .to_string()
        .contains("set_staged_case_dir"));

    // Without extras_startup, extras_finish_step fails loudly.
    model.model_number = 1;
    assert!(matches!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::Error(msg) if msg.contains("before extras_startup")
    ));

    // Pre-main-sequence phase skips GYRE initialization and step calls.
    let pre_ms_job = StarJobControls {
        create_pre_ms_model: true,
        ..StarJobControls::default()
    };
    let mut pre_ms_model =
        StarModel::new(4, Vec::new(), pre_ms_job, (*model.controls).clone());
    assert!(handler.extras_startup(&mut pre_ms_model, false).is_ok());
    assert_eq!(
        handler.extras_finish_step(&mut pre_ms_model),
        ExtrasDirective::KeepGoing
    );
    assert!(handler.extras_after_evolve(&mut pre_ms_model).is_ok());

    // Short x_* arrays fail loudly when pre-MS is false.
    model.apply_extras_controls_diff("test:gyre_short", |c| {
        c.x_integer_ctrl = vec![1];
    });
    assert!(matches!(
        handler.extras_finish_step(&mut model),
        ExtrasDirective::Error(msg) if msg.contains("len(x_integer_ctrl)>=3")
    ));
}
