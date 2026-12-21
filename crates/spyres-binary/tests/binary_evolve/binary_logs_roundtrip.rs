// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for MESA `26.4.1` `binary_history.data` round-trip reading,
//! 32-character column formatting, `[donor, accretor] -> [star_1, star_2]` slot
//! mapping, `step_mtransfer_rate` stepping, interval gating, and
//! `append_to_star_history` (`#163`).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::fs;
use std::path::{Path, PathBuf};

use spyres_binary::{
    default_binary_history_specs, evaluate_binary_history_row,
    parse_binary_history_columns, BinaryInlistControls, BinaryLogsWriter,
    BinarySystem, DefaultBinaryExtras, EdotBreakdown,
    IncrementalBinaryHistoryWriter, BINARY_LOG_COL_WIDTH,
};
use spyres_const::{MSUN, SECYER};
use spyres_star::init::relax::apply_uniform_rotation;
use spyres_star::{
    load_zams_model, read_mesa_log_file, read_mesa_log_str, safe_log10,
    set_hydro_vars, InlistLoadOptions, MesaCellValue, MesaHeaderValue,
    OutputControls, StarControls, StarError, StarJobControls,
};

/// Verbatim 8-line prefix (6 header lines + first 2 data rows) from real Fortran
/// MESA `26.4.1` (`binary/test_suite/evolve_both_stars/binary_history.data`).
const REAL_MESA_26_4_1_EVOLVE_BOTH_STARS_BINARY_HISTORY_HEAD: &str = concat!(
    "                               1                                2                                3                                4                                5                                6                                7                                8 \n",
    "                  version_number                 initial_don_mass                 initial_acc_mass              initial_period_days                         compiler                            build                 MESA_SDK_version                             date \n",
    "                       \"r26.4.1\"          1.0000000000000000E+000          8.0000000000000004E-001          5.0000000000000000E-001                       \"gfortran\"                         \"15.2.0\"            \"x86_64-linux-26.6.1\"                       \"20261115\" \n",
    "\n",
    "                               1                                2                                3                                4                                5                                6                                7                                8                                9                               10                               11                               12                               13                               14                               15                               16                               17                               18                               19                               20                               21                               22                               23                               24                               25                               26                               27                               28                               29                               30                               31 \n",
    "                    model_number                              age                      period_days                binary_separation                          v_orb_1                          v_orb_2                             rl_1                             rl_2           rl_relative_overflow_1           rl_relative_overflow_2                      star_1_mass                      star_2_mass                lg_mtransfer_rate                   lg_mstar_dot_1                   lg_mstar_dot_2                 lg_system_mdot_1                 lg_system_mdot_2                   lg_wind_mdot_1                   lg_wind_mdot_2              fixed_xfer_fraction                eff_xfer_fraction                            J_orb                             Jdot                          jdot_mb                          jdot_gr                          jdot_ml                          jdot_ls                jdot_missing_wind                       extra_jdot                      donor_index                 point_mass_index \n",
    "                               5          7.4416000000000000E+005          4.9998763143955111E-001          3.2247902081002859E+000          1.4502665044134557E+002          1.8128331305168197E+002          1.2846914762054187E+000          1.1601902356566174E+000         -3.0749272197402672E-001         -3.8155383404825138E-001          1.0000000000000000E+000          8.0000000000000004E-001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001          1.0000000000000000E+000          1.0000000000000000E+000          6.4695965231490442E+051         -2.2716958557536661E+033          0.0000000000000000E+000         -2.2716958557536661E+033          0.0000000000000000E+000          0.0000000000000000E+000          0.0000000000000000E+000          0.0000000000000000E+000                                1                                0 \n",
    "                              10          2.5958682111999998E+006          4.9995685257157724E-001          3.2246578629458686E+000          1.4502962647451452E+002          1.8128703309314318E+002          1.2846387525611425E+000          1.1601426215341528E+000         -3.0715040857389853E-001         -3.8135548225700222E-001          1.0000000000000000E+000          8.0000000000000004E-001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001         -9.8999999999999986E+001          1.0000000000000000E+000          1.0000000000000000E+000          6.4694637659027416E+051         -2.2719677910928292E+033          0.0000000000000000E+000         -2.2719677910928292E+033          0.0000000000000000E+000          0.0000000000000000E+000          0.0000000000000000E+000          0.0000000000000000E+000                                1                                0 \n",
);

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_bin_163_{label}_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_real_mesa_26_4_1_binary_history_roundtrip_and_loud_parser_errors() {
    let tbl = read_mesa_log_str(
        REAL_MESA_26_4_1_EVOLVE_BOTH_STARS_BINARY_HISTORY_HEAD,
    )
    .expect("parse real MESA 26.4.1 binary_history.data");
    assert_eq!(tbl.header.len(), 8);
    assert_eq!(
        tbl.header_value("version_number"),
        Some(&MesaHeaderValue::Text(String::from("r26.4.1")))
    );
    assert_eq!(
        tbl.header_value("initial_don_mass"),
        Some(&MesaHeaderValue::Float(1.0))
    );
    let specs = default_binary_history_specs();
    let expected_cols: Vec<String> =
        specs.iter().map(|s| s.column_name().to_owned()).collect();
    assert_eq!(tbl.column_names, expected_cols);
    assert_eq!(tbl.num_rows, 2);
    assert_eq!(tbl.column("model_number"), Some(&[5.0, 10.0][..]));
    assert!(
        (tbl.column("period_days").unwrap()[0] - 4.999_876_314_395_511e-1)
            .abs()
            < 1.0e-16
    );

    // Reject unknown names and trailing garbage after an include
    // (`binary/private/binary_history_specs.f90:105-130, 178-201`); all 74
    // upstream names, including `CE_flag` and `extra_edot`, are accepted,
    // and a list with no names is not an error.
    for good_input in ["model_number\nCE_flag\n", "model_number extra_edot\n"] {
        assert!(parse_binary_history_columns(good_input, None).is_ok());
    }
    assert_eq!(
        parse_binary_history_columns("! comment only\n\n", None)
            .expect("empty list")
            .len(),
        0
    );
    for bad_input in [
        "model_number\nbogus_bin_col\n",
        "include '' trailing_garbage\n",
    ] {
        assert!(
            matches!(
                parse_binary_history_columns(bad_input, None),
                Err(StarError::InvalidInput(_))
            ),
            "expected InvalidInput on {bad_input:?}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_binary_history_donor_switch_mapping_and_width_32() {
    let c1 = StarControls {
        initial_mass: 2.0,
        initial_z: 0.02,
        output: OutputControls {
            log_directory: String::from("LOGS1"),
            history_interval: 5,
            write_profiles_flag: false,
            ..OutputControls::default()
        },
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut c2 = c1.clone();
    c2.initial_mass = 1.2;
    c2.output.log_directory = String::from("LOGS2");

    let mut s1 =
        load_zams_model(c1.clone(), StarJobControls::default()).expect("s1");
    let mut s2 = load_zams_model(c2, StarJobControls::default()).expect("s2");
    spyres_star::io::report::set_phot_info(&mut s1);
    spyres_star::io::report::set_phot_info(&mut s2);

    // Verify colliding component `log_directory` paths fail loudly.
    {
        let mut s2_collide = s2.clone();
        s2_collide.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.log_directory = String::from("LOGS1");
        }).unwrap();
        let collide_sys =
            BinarySystem::new_two_stars(s1.clone(), s2_collide, 2.5, 0.0);
        let tmp_col = TempTestDir::new("collide");
        let err = BinaryLogsWriter::for_run(
            &collide_sys,
            tmp_col.path(),
            tmp_col.path(),
            None,
            None,
            true,
        );
        assert!(matches!(err, Err(StarError::InvalidInput(_))));
    }

    let mut sys = BinarySystem::new_two_stars(s1, s2, 2.5, 0.0);
    sys.override_control("binary_job", "history_interval", None, &spyres_schema::provenance::ProvenanceValue::Int(1), "test:binary_evolve", "test setup").unwrap();
    sys.override_control("binary_job", "append_to_star_history", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:binary_evolve", "test setup").unwrap();
    sys.model_number = 1;
    sys.binary_age_yr = 1.0e4;
    sys.step_mtransfer_rate = -1.0e-7 * MSUN / SECYER;
    sys.last_mdot.component_mdot =
        [-1.0e-7 * MSUN / SECYER, 0.8e-7 * MSUN / SECYER];

    let specs = default_binary_history_specs();
    assert_eq!(specs.len(), 31);
    let row_d1 = evaluate_binary_history_row(&sys, &specs)
        .expect("evaluate_binary_history_row");
    let get_val = |row: &[(String, MesaCellValue)], name: &str| -> f64 {
        row.iter()
            .find_map(|(k, v)| {
                (k == name).then_some(match *v {
                    MesaCellValue::Float(x) => x,
                    MesaCellValue::Int(i) => i as f64,
                })
            })
            .unwrap_or_else(|| panic!("missing binary column {name}"))
    };
    assert!((get_val(&row_d1, "star_1_mass") - 2.0).abs() < 1.0e-10);
    assert!((get_val(&row_d1, "star_2_mass") - 1.2).abs() < 1.0e-10);
    assert_eq!(get_val(&row_d1, "donor_index") as i64, 1);
    assert!((get_val(&row_d1, "lg_mstar_dot_1") - (-7.0)).abs() < 1.0e-12);
    assert!(
        (get_val(&row_d1, "lg_mstar_dot_2") - safe_log10(0.8e-6 * 0.1)).abs()
            < 1.0e-12
    );

    // Force donor switch (`donor_i = 2`): star 1 must remain 2.0 Msun and star 2
    // must remain 1.2 Msun, while `donor_slot = 0` now maps to `star_2`!
    sys.rl_relative_gap = [-0.2, 0.05];
    assert!(sys.check_donor_switch(false).expect("check_donor_switch"));
    assert_eq!(sys.donor_i, 2);
    sys.last_mdot.component_mdot = [
        -3.0e-6 * MSUN / SECYER, // donor = star 2
        1.5e-6 * MSUN / SECYER,  // accretor = star 1
    ];
    let row_d2 = evaluate_binary_history_row(&sys, &specs)
        .expect("evaluate_binary_history_row");
    assert_eq!(get_val(&row_d2, "donor_index") as i64, 2);
    assert!((get_val(&row_d2, "star_1_mass") - 2.0).abs() < 1.0e-10);
    assert!((get_val(&row_d2, "star_2_mass") - 1.2).abs() < 1.0e-10);
    assert!(
        (get_val(&row_d2, "lg_mstar_dot_1") - safe_log10(1.5e-6)).abs()
            < 1.0e-12
    );
    assert!(
        (get_val(&row_d2, "lg_mstar_dot_2") - safe_log10(3.0e-6)).abs()
            < 1.0e-12
    );
    assert!((get_val(&row_d2, "eff_xfer_fraction") - 0.5).abs() < 1.0e-12);

    // Verify 32-char column width on flushed `binary_history.data`.
    let tmp = TempTestDir::new("donor_switch");
    {
        let mut bw = IncrementalBinaryHistoryWriter::new(
            tmp.path().join("aborted_binary_history.data"),
            specs.clone(),
        );
        bw.write_step(&sys).expect("write step");
    }
    let raw_bin =
        fs::read_to_string(tmp.path().join("aborted_binary_history.data"))
            .expect("read flushed binary_history.data");
    let data_line = raw_bin.lines().nth(6).expect("row 1");
    assert_eq!(data_line.len(), specs.len() * (BINARY_LOG_COL_WIDTH + 1));
}

#[test]
fn test_binary_logs_writer_coupled_stepping_intervals() {
    let c1 = StarControls {
        initial_mass: 2.0,
        initial_z: 0.02,
        output: OutputControls {
            log_directory: String::from("LOGS1"),
            history_interval: 5,
            write_profiles_flag: false,
            ..OutputControls::default()
        },
        zbase: 0.02,
        ..StarControls::default()
    };

    // Step a close donor + point-mass binary across 5 real `try_step_with_extras`
    // steps (`s1.model_number` starting at 10 vs `sys.model_number` starting at 0,
    // `history_interval = 5`, `history_interval_override = None`, explicit mass transfer).
    let mut donor_pm =
        load_zams_model(c1, StarJobControls::default()).expect("donor_pm");
    donor_pm.model_number = 10;
    donor_pm.dt = 1.0e2 * SECYER;
    donor_pm.dt_next = donor_pm.dt;
    set_hydro_vars(&mut donor_pm, false, false).expect("hydro");
    spyres_star::io::report::set_phot_info(&mut donor_pm);
    donor_pm.save_start_values().expect("save_start_values");

    let mut sys_pm =
        BinarySystem::new_point_mass(donor_pm, 1.4, 0.35, 0.0, false, 0.0);
    sys_pm.override_control("binary_job", "history_interval", None, &spyres_schema::provenance::ProvenanceValue::Int(5), "test:binary_evolve", "test setup").unwrap();
    sys_pm.override_control("binary_job", "append_to_star_history", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:binary_evolve", "test setup").unwrap();
    sys_pm.override_control("binary_controls", "mdot_scheme", None, &spyres_schema::provenance::ProvenanceValue::String(String::from("Ritter")), "test:binary_evolve", "test setup").unwrap();
    sys_pm.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:binary_evolve", "test setup").unwrap(); // explicit Ritter step

    let step_tmp = TempTestDir::new("coupled_steps");
    let mut coord = BinaryLogsWriter::for_run(
        &sys_pm,
        step_tmp.path(),
        step_tmp.path(),
        None,
        None,
        true,
    )
    .expect("BinaryLogsWriter");
    let mut extras = DefaultBinaryExtras;
    let mut dt_step = 1.0e2 * SECYER;
    for _step in 1..=5_usize {
        let star_is_first = [
            sys_pm
                .star_ref(1)
                .is_some_and(|s| s.doing_first_model_of_run),
            sys_pm
                .star_ref(2)
                .is_some_and(|s| s.doing_first_model_of_run),
        ];
        let (next_dt, _) = sys_pm
            .try_step_with_extras(dt_step, &mut extras)
            .expect("coupled binary step");
        dt_step = next_dt;
        coord
            .record_step(&mut sys_pm, star_is_first, false)
            .expect("record coupled step");
    }

    // `binary_history.data` (`history_interval = 5`, `is_terminating = false`)
    // writes ONLY step 5, whereas `LOGS1/history.data` writes step 1 (`is_first_step`)
    // and step 5 (`15 % 5 == 0`) with distinct stellar vs binary `model_number`!
    let bin_tbl =
        read_mesa_log_file(&step_tmp.path().join("binary_history.data"))
            .expect("read binary_history.data");
    assert_eq!(bin_tbl.num_rows, 1);
    assert_eq!(bin_tbl.column("model_number"), Some(&[5.0][..]));
    assert!(sys_pm.step_mtransfer_rate < 0.0);
    let expected_lg_mtr =
        safe_log10((-sys_pm.step_mtransfer_rate) / (MSUN / SECYER));
    assert!(
        (bin_tbl.column("lg_mtransfer_rate").unwrap()[0] - expected_lg_mtr)
            .abs()
            < 1.0e-12
    );

    let star1_hist =
        read_mesa_log_file(&step_tmp.path().join("LOGS1").join("history.data"))
            .expect("read LOGS1/history.data");
    assert_eq!(star1_hist.column_names.len(), 91);
    assert_eq!(star1_hist.num_rows, 2);
    // First-occurrence `columns["model_number"]` retains stellar `model_number` (`11`, `15`),
    // while positional `column_values[60]` holds the appended binary `model_number` (`1`, `5`).
    assert_eq!(star1_hist.column("model_number"), Some(&[11.0, 15.0][..]));
    assert_eq!(&star1_hist.column_values[60], &[1.0, 5.0]);
    assert!(
        (star1_hist.column_values[72][1] - expected_lg_mtr).abs() < 1.0e-12,
        "appended lg_mtransfer_rate in LOGS1/history.data must match binary_history.data"
    );
}

/// `binary_history.f90` writes the stored `b% edot`, `b% edot_tidal` and
/// `b% edot_enhance`. The columns must therefore report the terms the orbital
/// update applied (`BinarySystem::last_edot`), not values recomputed from the
/// end-of-step state.
#[test]
fn test_binary_history_edot_columns_report_applied_terms() {
    let c1 = StarControls {
        initial_mass: 2.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut c2 = c1.clone();
    c2.initial_mass = 1.2;
    let mut s1 = load_zams_model(c1, StarJobControls::default()).expect("s1");
    let mut s2 = load_zams_model(c2, StarJobControls::default()).expect("s2");
    spyres_star::io::report::set_phot_info(&mut s1);
    spyres_star::io::report::set_phot_info(&mut s2);
    let mut sys = BinarySystem::new_two_stars(s1, s2, 2.5, 0.3);
    sys.model_number = 7;
    // Tidal circularisation is switched on so that a recomputed value would
    // be non-zero and would differ from the stored sentinels below.
    sys.override_control("binary_controls", "do_tidal_circ", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:binary_evolve", "test setup").unwrap();
    sys.last_edot = EdotBreakdown {
        edot_tidal: -3.0e-19,
        edot_enhance: 5.0e-20,
        extra_edot: -1.0e-21,
        edot_total: -2.51e-19,
    };

    let specs =
        parse_binary_history_columns("edot\nedot_tidal\nedot_enhance\n", None)
            .expect("edot columns");
    let row = evaluate_binary_history_row(&sys, &specs)
        .expect("evaluate_binary_history_row");
    let get = |name: &str| -> f64 {
        row.iter()
            .find_map(|(k, v)| match *v {
                MesaCellValue::Float(x) if k == name => Some(x),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing binary column {name}"))
    };
    assert_eq!(get("edot").to_bits(), sys.last_edot.edot_total.to_bits());
    assert_eq!(
        get("edot_tidal").to_bits(),
        sys.last_edot.edot_tidal.to_bits()
    );
    assert_eq!(
        get("edot_enhance").to_bits(),
        sys.last_edot.edot_enhance.to_bits()
    );
}

/// `binarydata_init` (`binary/private/binary_evolve.f90:74-87`) initializes
/// `initial_mass(i)` from `b% m1` / `b% m2` directly for point-mass components
/// (no `* Msun / Msun` round-trip) and `s% mstar / Msun` for evolved stars.
#[test]
fn test_binary_history_header_point_mass_preserves_m2_without_msun_roundtrip() {
    let donor_ctrl = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut donor =
        load_zams_model(donor_ctrl, StarJobControls::default()).expect("donor");
    spyres_star::io::report::set_phot_info(&mut donor);
    let sys_pm =
        BinarySystem::new_point_mass(donor.clone(), 1.4, 0.5, 0.0, false, 0.0);
    assert_eq!(sys_pm.initial_mass_msun[1].to_bits(), 1.4_f64.to_bits());
    assert_eq!(
        sys_pm.initial_mass_msun[0].to_bits(),
        (donor.mstar / MSUN).to_bits()
    );

    let specs = default_binary_history_specs();
    let header =
        spyres_binary::format_binary_history_file_header(&sys_pm, &specs);
    let parsed = read_mesa_log_str(&header).expect("parse header");
    assert_eq!(
        parsed.header_value("initial_acc_mass"),
        Some(&MesaHeaderValue::Float(1.4))
    );
    assert!(
        header.contains("1.3999999999999999E+000"),
        "expected MESA verbatim 1.4 double in header:\n{header}"
    );
}

#[test]
fn test_binary_point_mass_model_twins_flag_is_applied() {
    let donor_ctrl = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut donor =
        load_zams_model(donor_ctrl, StarJobControls::default()).expect("donor");
    spyres_star::io::report::set_phot_info(&mut donor);

    for (change_initial, change_any) in [(true, false), (false, true)] {
        let ctrl = BinaryInlistControls {
            m1_msun: 1.0,
            m2_msun: 1.4,
            change_initial_model_twins_flag: change_initial,
            change_model_twins_flag: change_any,
            new_model_twins_flag: true,
            ..BinaryInlistControls::default()
        };
        // `binary/private/binary_evolve.f90:56-58, 81-86` and
        // `run_binary_support.f90:919-922`: star 2 is a point mass whose
        // initial mass is still `m2` (the flag is set after
        // `binarydata_init`), then `set_model_twins_flag` turns it on.
        let sys = BinarySystem::from_controls_point_mass(donor.clone(), ctrl)
            .expect("model twins");
        assert!(sys.model_twins_flag);
        assert!(sys.ignore_rlof_flag);
        assert_eq!(sys.point_mass_i, 2);
        assert_eq!(sys.initial_mass_msun[1].to_bits(), 1.4_f64.to_bits());
        let _ = (change_initial, change_any);
    }

    let ctrl_off = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 1.4,
        change_initial_model_twins_flag: true,
        change_model_twins_flag: false,
        new_model_twins_flag: false,
        ..BinaryInlistControls::default()
    };
    let sys_off =
        BinarySystem::from_controls_point_mass(donor, ctrl_off).expect("ok");
    assert_eq!(sys_off.initial_mass_msun[1].to_bits(), 1.4_f64.to_bits());

    let tmp = TempTestDir::new("model_twins");
    let on_dir = tmp.path().join("on");
    fs::create_dir_all(&on_dir).expect("mkdir on");
    fs::write(
        on_dir.join("inlist"),
        "&binary_job\n  change_initial_model_twins_flag = .true.\n  new_model_twins_flag = .true.\n/\n",
    )
    .expect("write on inlist");
    let on_ctrl = BinaryInlistControls::from_case_dir_with_options(
        &on_dir,
        InlistLoadOptions {
            allow_unsupported_controls: false,
            resolution_factor: None,
        },
    )
    .expect("model_twins_flag controls are read");
    assert!(on_ctrl.model_twins_requested());

    let off_dir = tmp.path().join("off");
    fs::create_dir_all(&off_dir).expect("mkdir off");
    fs::write(
        off_dir.join("inlist"),
        "&binary_job\n  change_initial_model_twins_flag = .true.\n  new_model_twins_flag = .false.\n/\n",
    )
    .expect("write off inlist");
    assert!(BinaryInlistControls::from_case_dir_with_options(
        &off_dir,
        InlistLoadOptions {
            allow_unsupported_controls: true,
            resolution_factor: None,
        },
    )
    .is_ok());
}

/// Verifies `#974`: after `do_initial_orbit_sync_1` runs `star_relax_uniform_omega`
/// (`binary/private/run_binary_support.f90:319-339`, `star/private/evolve.f90:2366`),
/// star 1's `doing_first_model_of_run` is cleared while star 2 (no initial sync)
/// and `BinarySystem` retain `true`. With `history_interval = 10`, `LOGS1` skips
/// `model_number = 1` (writing only `[10]`), while `LOGS2` writes `[1, 10]` and
/// `binary_history.data` (`history_interval = 1`) writes every step.
#[test]
fn test_post_relax_component_logs_skip_model_1_while_companion_and_binary_keep_cadence(
) {
    let tmp = TempTestDir::new("974_post_relax_logs");
    let mut c1 = StarControls {
        initial_mass: 1.5,
        initial_z: 0.02,
        zbase: 0.02,
        rotation_flag: true,
        ..StarControls::default()
    };
    c1.output = OutputControls {
        log_directory: String::from("LOGS1"),
        history_interval: 10,
        write_profiles_flag: false,
        ..OutputControls::default()
    };
    let mut c2 = StarControls {
        initial_mass: 1.2,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    c2.output = OutputControls {
        log_directory: String::from("LOGS2"),
        history_interval: 10,
        write_profiles_flag: false,
        ..OutputControls::default()
    };
    let mut s1 =
        load_zams_model(c1, StarJobControls::default()).expect("1.5 Msun ZAMS");
    let mut s2 =
        load_zams_model(c2, StarJobControls::default()).expect("1.2 Msun ZAMS");
    s1.dt_next = 1.0e2 * SECYER;
    s2.dt_next = 1.0e2 * SECYER;
    set_hydro_vars(&mut s1, false, false).expect("set_hydro_vars s1");
    set_hydro_vars(&mut s2, false, false).expect("set_hydro_vars s2");
    spyres_star::io::report::set_phot_info(&mut s1);
    spyres_star::io::report::set_phot_info(&mut s2);

    let bctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.5,
        m2_msun: 1.2,
        initial_period_in_days: 5.0,
        history_interval: 1,
        append_to_star_history: false,
        do_initial_orbit_sync_1: true,
        do_initial_orbit_sync_2: false,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut sys = BinarySystem::from_controls_two_stars(s1, s2, bctrl)
        .expect("two-star binary");
    assert!(sys.doing_first_model_of_run);
    assert!(
        !sys.star_ref(1).expect("star 1").doing_first_model_of_run,
        "do_initial_orbit_sync_1 clears star 1 doing_first_model_of_run"
    );
    assert!(
        sys.star_ref(2).expect("star 2").doing_first_model_of_run,
        "unsynced star 2 preserves doing_first_model_of_run = true"
    );

    let mut coord = BinaryLogsWriter::for_run(
        &sys,
        tmp.path(),
        tmp.path(),
        None,
        None,
        true,
    )
    .expect("BinaryLogsWriter");
    let mut dt_step = 1.0e2 * SECYER;
    for _step in 1..=10_usize {
        let star_is_first = [
            sys.star_ref(1).is_some_and(|s| s.doing_first_model_of_run),
            sys.star_ref(2).is_some_and(|s| s.doing_first_model_of_run),
        ];
        let (next_dt, _) = sys.try_step(dt_step).expect("coupled step");
        dt_step = next_dt;
        coord
            .record_step(&mut sys, star_is_first, false)
            .expect("record step");
    }

    let bin_tbl = read_mesa_log_file(&tmp.path().join("binary_history.data"))
        .expect("read binary_history.data");
    assert_eq!(bin_tbl.num_rows, 10);

    let logs1 =
        read_mesa_log_file(&tmp.path().join("LOGS1").join("history.data"))
            .expect("read LOGS1/history.data");
    assert_eq!(
        logs1.column("model_number"),
        Some(&[10.0][..]),
        "LOGS1 must skip model_number = 1 when star 1 already completed initial orbit sync"
    );

    let logs2 =
        read_mesa_log_file(&tmp.path().join("LOGS2").join("history.data"))
            .expect("read LOGS2/history.data");
    assert_eq!(
        logs2.column("model_number"),
        Some(&[1.0, 10.0][..]),
        "LOGS2 must still emit model_number = 1 for unsynced star 2"
    );
}

/// Verifies `#974`: `eval_star_stopping_limits` forwards each star's own
/// `doing_first_model_of_run` to `do_check_limits` (`star/private/star_utils.f90:2920`,
/// `binary/private/run_binary_support.f90:523-535`). After `do_initial_orbit_sync_1`,
/// `star_1` (`doing_first_model_of_run == false`) evaluates `PHASE_ZAMS` on step 1
/// and stops on `stop_at_phase_zams`, whereas unsynced `star_2`
/// (`doing_first_model_of_run == true`) evaluates `PHASE_STARTING` on step 1 and
/// stops on `stop_at_phase_zams` only at step 2.
#[test]
fn test_eval_star_stopping_limits_uses_per_star_doing_first_model_of_run() {
    let make_pair = |stop_star1: bool, stop_star2: bool| {
        let mut c1 = StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            rotation_flag: true,
            ..StarControls::default()
        };
        c1.ts_stop.stop_at_phase_zams = stop_star1;
        c1.ts_stop.when_to_stop_rtol = 1.0e99;
        c1.ts_stop.when_to_stop_atol = 1.0e99;
        let mut c2 = StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        };
        c2.ts_stop.stop_at_phase_zams = stop_star2;
        c2.ts_stop.when_to_stop_rtol = 1.0e99;
        c2.ts_stop.when_to_stop_atol = 1.0e99;
        let mut s1 =
            load_zams_model(c1, StarJobControls::default()).expect("1 Msun s1");
        let mut s2 =
            load_zams_model(c2, StarJobControls::default()).expect("1 Msun s2");
        s1.dt_next = 1.0e2 * SECYER;
        s2.dt_next = 1.0e2 * SECYER;
        set_hydro_vars(&mut s1, false, false).expect("set_hydro_vars s1");
        set_hydro_vars(&mut s2, false, false).expect("set_hydro_vars s2");
        spyres_star::io::report::set_phot_info(&mut s1);
        spyres_star::io::report::set_phot_info(&mut s2);
        let bctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 1.0,
            m2_msun: 1.0,
            initial_period_in_days: 5.0,
            do_initial_orbit_sync_1: true,
            do_initial_orbit_sync_2: false,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        BinarySystem::from_controls_two_stars(s1, s2, bctrl)
            .expect("two-star binary")
    };

    let mut sys1 = make_pair(true, false);
    assert!(!sys1.star_ref(1).expect("s1").doing_first_model_of_run);
    let _ = sys1.try_step(1.0e2 * SECYER).expect("step 1 (stop s1)");
    assert_eq!(sys1.model_number, 1);
    assert_eq!(sys1.last_termination_reason.as_deref(), Some("phase_ZAMS"));

    let mut sys2 = make_pair(false, true);
    assert!(sys2.star_ref(2).expect("s2").doing_first_model_of_run);
    let (dt2, _) = sys2.try_step(1.0e2 * SECYER).expect("step 1 (s2)");
    assert_eq!(sys2.model_number, 1);
    assert_eq!(
        sys2.last_termination_reason, None,
        "unsynced star 2 must stay in PHASE_STARTING during step 1"
    );
    let _ = sys2.try_step(dt2).expect("step 2 (stop s2)");
    assert_eq!(sys2.model_number, 2);
    assert_eq!(sys2.last_termination_reason.as_deref(), Some("phase_ZAMS"));
}

/// Verifies `#1013`: `BinarySystem::doing_first_model_of_run` governs `jdot_ls == 0`
/// (`binary/private/binary_jdot.f90:149`), zero `edot` (`binary_evolve.f90:331`),
/// `terminate_if_initial_overflow` (`binary_evolve.f90:464`), and `run_binary_support.f90:781`
/// clearing, independently of `model_number`, and round-trips cleanly through checkpoints.
#[test]
fn test_binary_doing_first_model_of_run_governs_step1_and_checkpoints_independently_of_model_number(
) {
    let make_rotating_detached = |period_days: f64| {
        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 1.5,
                initial_z: 0.02,
                zbase: 0.02,
                rotation_flag: true,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1.5 Msun rotating ZAMS");
        donor.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rotation_flag = true;
        }).unwrap();
        apply_uniform_rotation(&mut donor, 2.0e-5);
        donor.dt_next = 1.0e2 * SECYER;
        set_hydro_vars(&mut donor, false, false).expect("set_hydro_vars");
        spyres_star::io::report::set_phot_info(&mut donor);
        let bctrl = BinaryInlistControls {
            m1_msun: 1.5,
            m2_msun: 1.4,
            initial_period_in_days: period_days,
            initial_eccentricity: 0.2,
            do_jdot_ls: true,
            do_jdot_ml: false,
            do_jdot_gr: false,
            do_jdot_mb: false,
            do_tidal_circ: true,
            circ_type_1: String::from("Hut_rad"),
            do_initial_orbit_sync_1: false,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        BinarySystem::from_controls_point_mass(donor, bctrl).expect("binary")
    };

    // 1. Non-zero starting `model_number = 7` with `doing_first_model_of_run = true`
    //    must still enforce first-step suppression (`jdot_ls == 0`, `edot == 0`),
    //    preserve `doing_first_model_of_run` in binary checkpoints, and clear it on step end.
    let mut sys_first = make_rotating_detached(5.0);
    sys_first.model_number = 7;
    assert!(sys_first.doing_first_model_of_run);
    let chk = sys_first.to_checkpoint_bytes().expect("checkpoint v4");
    let rest = BinarySystem::from_checkpoint_bytes(&chk)
        .expect("restore checkpoint v4");
    assert!(rest.doing_first_model_of_run);
    assert_eq!(rest.model_number, 7);
    assert!(BinarySystem::from_checkpoint_bytes(&chk[..chk.len() - 1]).is_err());

    let _ = sys_first.try_step(1.0e2 * SECYER).expect("step");
    assert_eq!(sys_first.model_number, 8);
    assert_eq!(sys_first.last_jdot.jdot_ls, 0.0);
    assert_eq!(sys_first.last_edot.edot_total, 0.0);
    assert!(!sys_first.doing_first_model_of_run);

    // 2. `model_number = 0` with `doing_first_model_of_run = false` must NOT
    //    suppress `jdot_ls` on the very next step (`binary_jdot.f90:149`).
    let mut sys_later = make_rotating_detached(5.0);
    sys_later.model_number = 0;
    sys_later.doing_first_model_of_run = false;
    let chk_later = sys_later.to_checkpoint_bytes().expect("checkpoint later");
    let rest_later = BinarySystem::from_checkpoint_bytes(&chk_later)
        .expect("restore checkpoint later");
    assert!(!rest_later.doing_first_model_of_run);
    let _ = sys_later.try_step(1.0e2 * SECYER).expect("later step");
    assert_ne!(sys_later.last_jdot.jdot_ls, 0.0);

    // 3. `terminate_if_initial_overflow` keys on `doing_first_model_of_run`, not
    //    `model_number == 1` (`binary_evolve.f90:464`).
    let make_overflow = |model_num: usize, is_first: bool| {
        let mut sys = make_rotating_detached(0.3);
        sys.override_control("binary_controls", "terminate_if_initial_overflow", None, &spyres_schema::provenance::ProvenanceValue::Bool(true), "test:binary_evolve", "test setup").unwrap();
        sys.override_control("binary_controls", "max_tries_to_achieve", None, &spyres_schema::provenance::ProvenanceValue::Int(0), "test:binary_evolve", "test setup").unwrap();
        sys.model_number = model_num;
        sys.doing_first_model_of_run = is_first;
        sys
    };
    let mut ov_first = make_overflow(7, true);
    assert!(ov_first.rl_relative_gap[0] >= 0.0);
    let _ = ov_first.try_step(1.0e2 * SECYER).expect("ov_first step");
    assert_eq!(
        ov_first.last_termination_reason.as_deref(),
        Some("terminate_if_initial_overflow")
    );

    let mut ov_not_first = make_overflow(0, false);
    assert!(ov_not_first.rl_relative_gap[0] >= 0.0);
    let _ = ov_not_first
        .try_step(1.0e2 * SECYER)
        .expect("ov_not_first step");
    assert_ne!(
        ov_not_first.last_termination_reason.as_deref(),
        Some("terminate_if_initial_overflow")
    );
}

fn make_post_relax_binary_test_system() -> BinarySystem {
    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.5,
            initial_z: 0.02,
            zbase: 0.02,
            output: OutputControls {
                log_directory: String::from("LOGS1"),
                history_interval: 10,
                write_profiles_flag: false,
                ..OutputControls::default()
            },
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.5 Msun ZAMS");
    donor.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();
    donor.doing_first_model_of_run = false;
    set_hydro_vars(&mut donor, false, false).expect("set_hydro_vars");
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.5,
        m2_msun: 1.4,
        initial_period_in_days: 5.0,
        history_interval: 5,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    BinarySystem::from_controls_point_mass(donor, bctrl).expect("binary")
}

/// Regression test for `#1011`: when `StarModel` starts post-relax with
/// `need_to_set_history_names_etc = true` (not `doing_first_model_of_run`),
/// `BinaryLogsWriter::record_step_with_extra` must clear the flag on the
/// first written star step and retain all subsequent `LOGS1/history.data` rows.
#[test]
fn test_binary_logs_writer_mut_retains_post_relax_star_history_rows() {
    let tmp = TempTestDir::new("mut_retain");
    let mut sys = make_post_relax_binary_test_system();
    assert!(
        sys.star_ref(1)
            .expect("star 1")
            .controls
            .output
            .need_to_set_history_names_etc
    );
    let mut lw = BinaryLogsWriter::for_run(
        &sys,
        tmp.path(),
        tmp.path(),
        None,
        None,
        true,
    )
    .expect("BinaryLogsWriter mut");

    // Model 1 is neither bin_due (interval=5) nor star_due (interval=10):
    // flag remains armed until the first star history write.
    sys.model_number = 1;
    sys.star_mut(1).expect("star 1 mut").model_number = 1;
    lw.record_step_with_extra(
        &mut sys,
        [false, false],
        false,
        &[],
        &[Vec::new(), Vec::new()],
    )
    .expect("step 1");
    assert!(
        sys.star_ref(1)
            .expect("star 1")
            .controls
            .output
            .need_to_set_history_names_etc
    );

    for &(step, term) in &[
        (5_usize, false),
        (10, false),
        (15, false),
        (20, false),
        (25, true),
    ] {
        sys.model_number = step;
        sys.star_mut(1).expect("star 1 mut").model_number = step;
        // `get_history_info` latch for star `history_interval = 10`
        // (`star/private/do_one_utils.f90:514-515, 534`); a terminating
        // step writes regardless (`star/job/run_star_support.f90:785`).
        sys.star_mut(1)
            .expect("star 1 mut")
            .aux
            .step_hist
            .need_to_update_history_now = step % 10 == 0;
        lw.record_step_with_extra(
            &mut sys,
            [false, false],
            term,
            &[],
            &[Vec::new(), Vec::new()],
        )
        .expect("record step mut");
        if step >= 10 {
            assert!(
                !sys.star_ref(1)
                    .expect("star 1")
                    .controls
                    .output
                    .need_to_set_history_names_etc,
                "step {step} write must clear need_to_set_history_names_etc"
            );
        }
    }

    let bin_tbl = read_mesa_log_file(&tmp.path().join("binary_history.data"))
        .expect("read binary_history.data");
    assert_eq!(
        bin_tbl.column("model_number"),
        Some(&[5.0, 10.0, 15.0, 20.0, 25.0][..])
    );
    let star1_tbl = read_mesa_log_file(&tmp.path().join("LOGS1/history.data"))
        .expect("read LOGS1/history.data mut");
    assert_eq!(
        star1_tbl.column("model_number"),
        Some(&[10.0, 20.0, 25.0][..])
    );
}

/// Regression test for `#1011`: re-arming `need_to_set_history_names_etc` on a
/// binary component star replaces `LOGS1/history.data` once and clears the
/// control flag after the write (`history.f90:312-313, 499`).
#[test]
fn test_binary_logs_writer_rearm_history_names_replaces_once_and_clears() {
    let tmp = TempTestDir::new("rearm_retain");
    let mut sys = make_post_relax_binary_test_system();
    let mut lw = BinaryLogsWriter::for_run(
        &sys,
        tmp.path(),
        tmp.path(),
        None,
        None,
        true,
    )
    .expect("BinaryLogsWriter rearm");
    for &(step, term) in &[(10_usize, false), (20, false)] {
        sys.model_number = step;
        sys.star_mut(1).expect("star 1 mut").model_number = step;
        // `get_history_info` latch for star `history_interval = 10`
        // (`star/private/do_one_utils.f90:514-515, 534`); a terminating
        // step writes regardless (`star/job/run_star_support.f90:785`).
        sys.star_mut(1)
            .expect("star 1 mut")
            .aux
            .step_hist
            .need_to_update_history_now = step % 10 == 0;
        lw.record_step_with_extra(
            &mut sys,
            [false, false],
            term,
            &[],
            &[Vec::new(), Vec::new()],
        )
        .expect("record initial rows");
    }
    let initial_tbl =
        read_mesa_log_file(&tmp.path().join("LOGS1/history.data"))
            .expect("read LOGS1/history.data initial");
    assert_eq!(initial_tbl.column("model_number"), Some(&[10.0, 20.0][..]));

    // Re-arm `need_to_set_history_names_etc = true`: next write replaces once
    // and clears the flag so the following write appends cleanly.
    sys.star_mut(1)
        .expect("star 1 mut")
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.output.need_to_set_history_names_etc = true;
        })
        .unwrap();
    for &(step, term) in &[(25_usize, true), (30, false)] {
        sys.model_number = step;
        sys.star_mut(1).expect("star 1 mut").model_number = step;
        // `get_history_info` latch for star `history_interval = 10`
        // (`star/private/do_one_utils.f90:514-515, 534`); a terminating
        // step writes regardless (`star/job/run_star_support.f90:785`).
        sys.star_mut(1)
            .expect("star 1 mut")
            .aux
            .step_hist
            .need_to_update_history_now = step % 10 == 0;
        lw.record_step_with_extra(
            &mut sys,
            [false, false],
            term,
            &[],
            &[Vec::new(), Vec::new()],
        )
        .expect("record replaced rows");
        assert!(
            !sys.star_ref(1)
                .expect("star 1")
                .controls
                .output
                .need_to_set_history_names_etc
        );
    }
    let replaced_tbl =
        read_mesa_log_file(&tmp.path().join("LOGS1/history.data"))
            .expect("read LOGS1/history.data replaced");
    assert_eq!(replaced_tbl.column("model_number"), Some(&[25.0, 30.0][..]));
}
