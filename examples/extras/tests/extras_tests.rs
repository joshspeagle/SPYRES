// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and integration tests for `examples/extras/` (`#1834`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_const::SECDAY;
use spyres_examples_extras::rsp_check_2nd_crossing::{
    format_report_header, parse_track_rows, scan_crossing_rows,
    CrossingScanParams, TrackRow,
};
use spyres_examples_extras::rsp_format::{
    fmt_d, fmt_list_real, fortran_d, fortran_e, list_directed_real,
};
use spyres_examples_extras::rsp_gyre::{
    apply_gyre_modes_to_model, write_eigfunc, GyreModeData, RspGyreExtras,
};
use spyres_examples_extras::rsp_period_limit::RspPeriodLimitExtras;
use spyres_examples_extras::{
    dispatch_astero_handler, dispatch_binary_handler, dispatch_star_handler,
    DispatchError, ExtrasDispatchRequest, LINKED_ASTERO_HANDLERS,
    LINKED_BINARY_HANDLERS, LINKED_STAR_HANDLERS,
};
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::{
    ExtrasDirective, StarControls, StarExtras, StarJobControls, StarModel,
};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("spyres_x6a_{label}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn synthetic_model(nz: usize) -> StarModel {
    let mut controls = StarControls {
        x_ctrl: vec![0.0; 10],
        x_integer_ctrl: vec![0; 10],
        x_character_ctrl: vec![String::new(); 10],
        ..StarControls::default()
    };
    controls.rsp.nmodes = 2;
    controls.rsp_mass = 5.0;
    controls.rsp_l = 1200.0;
    controls.rsp_teff = 5600.0;
    StarModel::new(nz, Vec::new(), StarJobControls::default(), controls)
}

fn dispatch_req<'a>(
    language: &'a str,
    handler: Option<&'a str>,
    status: Option<&'a str>,
) -> ExtrasDispatchRequest<'a> {
    ExtrasDispatchRequest {
        config_path: "spyres.toml",
        table_name: "[extras]",
        language,
        handler,
        status,
        fortran_source: Some("src/run_star_extras.f90"),
        detected_hooks: &["extras_finish_step"],
        stub_path: Some("stubs/extras.rs"),
    }
}

#[test]
fn dispatch_resolves_all_linked_star_handlers() {
    assert_eq!(LINKED_STAR_HANDLERS.len(), 69);
    let rsp_keys = [
        "examples_extras::TTauGradrExtras",
        "examples_extras::star::1M_pre_ms_to_wd",
        "examples_extras::star::T_tau_gradr",
        "examples_extras::star::extended_convective_penetration",
        "examples_extras::star::make_env",
        "examples_extras::star::ns_c",
        "examples_extras::star::ns_h",
        "examples_extras::star::ns_he",
        "examples_extras::star::rsp_BEP",
        "examples_extras::star::rsp_BLAP",
        "examples_extras::star::rsp_Cepheid",
        "examples_extras::star::rsp_Delta_Scuti",
        "examples_extras::star::rsp_RR_Lyrae",
        "examples_extras::star::rsp_Type_II_Cepheid",
        "examples_extras::star::rsp_check_2nd_crossing",
        "examples_extras::star::rsp_gyre",
        "examples_extras::star::rsp_save_and_load_file",
        "examples_extras::star::simplex_solar_calibration",
        "examples_extras::star::twin_studies",
        "examples_extras::star::tzo",
        "examples_extras::star::wd_cool_0.6M",
        "examples_extras::star::wd_nova_burst",
    ];
    for key in rsp_keys {
        assert!(
            LINKED_STAR_HANDLERS.contains(&key),
            "missing '{key}' in LINKED_STAR_HANDLERS"
        );
    }
    for &key in LINKED_STAR_HANDLERS {
        let handler =
            dispatch_star_handler(&dispatch_req("rust", Some(key), None));
        assert!(handler.is_ok(), "expected handler for '{key}'");
    }
    assert_eq!(LINKED_BINARY_HANDLERS.len(), 5);
    for &key in LINKED_BINARY_HANDLERS {
        let handler =
            dispatch_binary_handler(&dispatch_req("rust", Some(key), None));
        assert!(handler.is_ok(), "expected binary handler for '{key}'");
    }
    assert_eq!(LINKED_ASTERO_HANDLERS.len(), 8);
    for &key in LINKED_ASTERO_HANDLERS {
        let handler =
            dispatch_astero_handler(&dispatch_req("rust", Some(key), None));
        assert!(
            matches!(handler, Ok(Some(_))),
            "expected astero handler for '{key}'"
        );
    }
}

#[test]
fn dispatch_rejects_unknown_handler_listing_linked_names() {
    let Err(err) = dispatch_star_handler(&dispatch_req(
        "rust",
        Some("examples_extras::star::does_not_exist"),
        None,
    )) else {
        panic!("unknown handler must fail closed");
    };
    assert!(matches!(err, DispatchError::UnknownHandler { .. }));
    let msg = err.to_string();
    assert!(msg.contains("examples_extras::star::does_not_exist"));
    for &key in LINKED_STAR_HANDLERS {
        assert!(msg.contains(key), "error should list '{key}': {msg}");
    }
}

#[test]
fn format_helpers_match_gfortran_descriptors() {
    assert_eq!(fortran_d(0.0, 16, 5), "     0.00000D+00");
    assert_eq!(fortran_d(-0.0, 16, 5), "     0.00000D+00");
    assert_eq!(fortran_d(1.2345e-100, 16, 5), "     0.12345D-99");
    assert_eq!(fortran_d(1.2345e-101, 16, 5), "     0.12345-100");
    assert_eq!(fortran_d(1.2345e100, 16, 5), "     0.12345+101");
    assert_eq!(fortran_d(f64::NAN, 16, 5), "             NaN");
    assert_eq!(fortran_d(f64::INFINITY, 16, 5), "        Infinity");
    assert_eq!(fortran_d(f64::NEG_INFINITY, 8, 5), "********");

    assert_eq!(fortran_e(0.0, 16, 5), "     0.00000E+00");
    assert_eq!(fortran_e(-0.0, 16, 5), "     0.00000E+00");
    assert_eq!(fortran_e(2.5, 24, 16), "  0.2500000000000000E+01");
    assert_eq!(fortran_e(1.0e120, 24, 16), "  0.1000000000000000+121");

    assert_eq!(fmt_d(5.0, 26, 16), "    5.0000000000000000D+00");
    assert_eq!(fmt_list_real(0.0), "   0.0000000000000000     ");
    assert_eq!(fmt_list_real(5500.0), "   5500.0000000000000     ");
    assert_eq!(fmt_list_real(-0.25), " -0.25000000000000000     ");
    assert_eq!(fmt_list_real(1.0e20), "   1.0000000000000000E+020");
    assert_eq!(fmt_list_real(1.0e-5), "   1.0000000000000001E-005");
    assert_eq!(fmt_list_real(1.0e16), "   10000000000000000.     ");

    assert_eq!(list_directed_real("1.5d+02"), Ok(Some(150.0)));
    assert_eq!(list_directed_real("header"), Ok(None));
    assert!(list_directed_real("nan").is_err());
    assert!(list_directed_real("2*1.0").is_err());
}

#[test]
fn period_limit_writes_lina_file_once_and_skips_on_restart() {
    let tmp = TempDirGuard::new("lina");
    let mut model = synthetic_model(4);
    model.apply_extras_controls_diff("test:rsp_period_limit", |c| {
        c.x_character_ctrl[9] = String::from("LINA_summary.data");
    });
    model.aux.rsp.lina_periods = [1.5, 1.0, 0.7];
    model.aux.rsp.lina_growth_rates = [0.02, -0.01, -0.05];

    let mut extras = RspPeriodLimitExtras::new(true, true, true);
    extras.set_staged_case_dir(&tmp.path);
    extras.extras_startup(&mut model, false).expect("startup");
    assert!(extras.need_lina_file());
    assert_eq!(
        extras.extras_start_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    assert!(!extras.need_lina_file());

    let written =
        fs::read_to_string(tmp.path.join("LINA_summary.data")).expect("read");
    let expected = format!(
        "{}{}{}{}{}{}{}\n",
        fortran_d(5.0, 16, 5),
        fortran_d(1200.0, 16, 5),
        fortran_d(5600.0, 16, 5),
        fortran_d(1.5, 16, 5),
        fortran_d(0.02, 16, 5),
        fortran_d(1.0, 16, 5),
        fortran_d(-0.01, 16, 5),
    );
    assert_eq!(written, expected);

    // Restart suppresses rewrite.
    extras.extras_startup(&mut model, true).expect("restart");
    assert!(!extras.need_lina_file());
}

#[test]
fn period_limit_reports_missing_case_dir_and_nmodes_cap() {
    let mut model = synthetic_model(4);
    model.apply_extras_controls_diff("test:rsp_period_limit", |c| {
        c.x_character_ctrl[9] = String::from("LINA_summary.data");
    });
    let mut extras = RspPeriodLimitExtras::new(false, true, false);
    extras.extras_startup(&mut model, false).expect("startup");
    assert!(matches!(
        extras.extras_start_step(&mut model),
        ExtrasDirective::Error(msg) if msg.contains("set_staged_case_dir")
    ));

    let tmp = TempDirGuard::new("nmodes");
    extras.set_staged_case_dir(&tmp.path);
    model.apply_extras_controls_diff("test:rsp_period_limit", |c| {
        c.rsp.nmodes = 4;
    });
    assert!(matches!(
        extras.extras_start_step(&mut model),
        ExtrasDirective::Error(msg) if msg.contains("lina_periods")
    ));
}

#[test]
fn period_limit_finish_step_and_extra_columns_match_upstream() {
    let mut model = synthetic_model(4);
    model.apply_extras_controls_diff("test:rsp_period_limit", |c| {
        c.x_integer_ctrl[0] = 3;
    });
    model.aux.rsp.num_periods = 2;
    model.aux.rsp.period = 2.5 * SECDAY;
    model.aux.rsp.grekm_avg_abs = 1.0e-3;
    model.aux.rsp.delta_r = 4.2;
    model.aux.rsp.delta_mag = 0.75;
    model.aux.rsp.lc_rsp = vec![-2.0, 0.0, 5.0e-7, 3.0];

    let mut extras = RspPeriodLimitExtras::new(true, false, true);
    assert_eq!(
        extras.extras_finish_step(&mut model),
        ExtrasDirective::KeepGoing
    );
    model.aux.rsp.num_periods = 3;
    assert_eq!(
        extras.extras_finish_step(&mut model),
        ExtrasDirective::Terminate(String::new())
    );

    let hist = extras.extra_history_columns(&model).expect("hist");
    assert_eq!(hist.len(), 8);
    assert_eq!(hist[0], (String::from("num_periods"), 3.0));
    assert!((hist[1].1 - 2.5).abs() < 1.0e-15);
    assert_eq!(hist[2], (String::from("growth"), 1.0e-3));
    assert_eq!(hist[4], (String::from("delta_R"), 4.2));
    assert!((hist[6].1 - 0.3).abs() < 1.0e-15);

    let prof = extras.extra_profile_columns(&model).expect("prof");
    assert_eq!(prof.len(), 1);
    assert_eq!(prof[0].0, "sign_Lc");
    assert_eq!(prof[0].1, vec![-1.0, 0.0, 0.0, 1.0]);

    let mut short_model = synthetic_model(5);
    short_model.aux.rsp.lc_rsp.truncate(2);
    assert!(extras.extra_profile_columns(&short_model).is_err());

    let twin = dispatch_star_handler(&dispatch_req(
        "rust",
        Some("examples_extras::star::twin_studies"),
        None,
    ))
    .expect("twin");
    assert_eq!(twin.extra_history_columns(&model).expect("hist"), []);
    assert_eq!(twin.extra_profile_columns(&model).expect("prof"), []);
}

#[test]
fn rsp_gyre_applies_modes_and_preserves_lina_arrays() {
    let tmp = TempDirGuard::new("gyre");
    let mut model = synthetic_model(4);
    model.apply_extras_controls_diff("test:rsp_gyre", |c| {
        c.x_ctrl[3] = 0.0;
        c.x_ctrl[4] = 0.0;
        c.x_ctrl[5] = 2.0; // km/s
        c.rsp.mode_for_setting_periodlin = 0;
    });
    model.aux.rsp.lina_periods = [9.0, 8.0, 7.0];
    model.aux.rsp.lina_growth_rates = [0.1, 0.2, 0.3];

    let md = GyreModeData {
        n_pg: 1,
        freq_re: 0.25,
        x: vec![0.1, 0.5, 1.0],
        xi_r: vec![(0.2, 0.0), (0.6, 0.0), (1.0, 0.0)],
        xi_h: vec![(0.0, 0.0); 3],
        dw_dx: vec![0.0, 0.1, 0.2],
    };
    apply_gyre_modes_to_model(&mut model, std::slice::from_ref(&md), &tmp.path)
        .expect("apply modes");

    assert!((model.v[3] - 0.4e5).abs() < 1.0e-9);
    assert!((model.v[2] - 1.2e5).abs() < 1.0e-9);
    assert!((model.v[1] - 2.0e5).abs() < 1.0e-9);
    assert!((model.v[0] - model.v[1]).abs() < 1.0e-9);
    assert!((model.v_center - 0.0).abs() < 1.0e-15);
    assert!((model.aux.rsp.period - 4.0).abs() < 1.0e-15);
    assert!((model.aux.rsp.period_lin - 4.0).abs() < 1.0e-15);
    // `rsp_gyre` never overwrites `rsp_LINA_*` (#1727).
    assert_eq!(model.aux.rsp.lina_periods, [9.0, 8.0, 7.0]);
    assert_eq!(model.aux.rsp.lina_growth_rates, [0.1, 0.2, 0.3]);

    let eig = fs::read_to_string(tmp.path.join("eigfunc.1.dat")).expect("eig");
    assert!(eig.starts_with("                    x=r/R"));
    assert_eq!(eig.lines().count(), 4);

    // Invalid n_pg < 1 fails closed (#169).
    let mut bad = md;
    bad.n_pg = 0;
    let err = apply_gyre_modes_to_model(&mut model, &[bad], &tmp.path)
        .expect_err("n_pg < 1 must error");
    assert!(err.to_string().contains("#169"));

    // Mixing sum > 1 fails closed.
    model.apply_extras_controls_diff("test:rsp_gyre", |c| {
        c.x_ctrl[3] = 0.6;
        c.x_ctrl[4] = 0.5;
    });
    assert!(apply_gyre_modes_to_model(&mut model, &[], &tmp.path).is_err());

    // Standalone write_eigfunc works independently.
    let md2 = GyreModeData {
        n_pg: 2,
        freq_re: 0.5,
        x: vec![0.5, 1.0],
        xi_r: vec![(0.5, -0.1), (1.0, 0.0)],
        xi_h: vec![(0.0, 0.0); 2],
        dw_dx: vec![0.0, 1.0],
    };
    write_eigfunc(&tmp.path, &md2).expect("write eigfunc.2.dat");
    assert!(tmp.path.join("eigfunc.2.dat").is_file());

    // Missing set_staged_case_dir fails loudly.
    let mut gyre_extras = RspGyreExtras::new();
    let net = spyres_star::global_basic_net();
    let chem =
        RspChemCache::from_controls(&net.chem_id, &model.job, &model.controls)
            .expect("chem cache");
    let err = gyre_extras
        .other_rsp_linear_analysis(&mut model, &chem, None)
        .expect_err("missing case_dir must fail");
    assert!(err.to_string().contains("set_staged_case_dir"));
}

#[test]
fn rsp_check_2nd_crossing_parses_and_finds_strip_edges() {
    let track_text = "\
skip line
  10  1.0d5  3.75d0  3.10d0
  11  1.1d5
  3.74d0 3.10d0
end_marker ignored
";
    let rows =
        parse_track_rows(track_text, &[1, 1, 2, 3, 4]).expect("parse track");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].model_number, 10);
    assert_eq!(rows[1].model_number, 11);

    let model = synthetic_model(4);
    let header = format_report_header(&model);
    assert_eq!(header.len(), 9);
    assert!(header[0].contains("RSP_mass"));
    assert!(header[8].contains("model_number"));

    let params = CrossingScanParams {
        delta_teff: 50.0,
        log_t3: 3.74,
        log_l3: 3.0,
        log_t4: 3.74,
        log_l4: 3.5,
    };
    let synth_rows = vec![
        TrackRow {
            model_number: 1,
            age: 1.0,
            teff: 5000.0,
            lum: 1000.0,
        },
        TrackRow {
            model_number: 2,
            age: 2.0,
            teff: 5300.0,
            lum: 1000.0,
        },
        TrackRow {
            model_number: 3,
            age: 3.0,
            teff: 5400.0,
            lum: 1000.0,
        },
        TrackRow {
            model_number: 4,
            age: 4.0,
            teff: 5500.0,
            lum: 1000.0,
        },
        TrackRow {
            model_number: 5,
            age: 5.0,
            teff: 5600.0,
            lum: 1000.0,
        },
        TrackRow {
            model_number: 6,
            age: 6.0,
            teff: 5700.0,
            lum: 1000.0,
        },
        TrackRow {
            model_number: 7,
            age: 7.0,
            teff: 5800.0,
            lum: 1000.0,
        },
    ];
    // Growth flips - -> + between 5400/5500 and + -> - between 5600/5700.
    let growths = [-0.03, -0.01, 0.02, 0.03, -0.01, -0.03];
    let mut call_idx = 0_usize;
    let mut out_lines = Vec::new();
    let done = scan_crossing_rows(
        &synth_rows,
        params,
        &mut out_lines,
        |_t, _l, _n| {
            let g = growths[call_idx];
            call_idx += 1;
            Ok((vec![3.0], vec![g]))
        },
    )
    .expect("scan crossing");
    assert!(done);
    assert!(out_lines.iter().any(|l| l.contains("Teff_red_edge")));
    assert!(out_lines.iter().any(|l| l.contains("Teff_blue_edge")));
    assert!(out_lines.iter().any(|l| l.contains("offset")));

    // First sampled point already positive fails with missing red edge.
    let mut fail_lines = Vec::new();
    let err = scan_crossing_rows(
        &synth_rows,
        params,
        &mut fail_lines,
        |_t, _l, _n| Ok((vec![3.0], vec![0.05])),
    )
    .expect_err("positive initial growth must error");
    assert!(err.to_string().contains("failed to find red edge"));
}
