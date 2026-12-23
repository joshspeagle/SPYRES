// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#345` (`COV3b`) single-condition coverage tests for
//! `controls/ctrls_io.rs` and `controls/star_job_ctrls_io.rs`.
//!
//! All swept `&controls` and `&star_job` key lists are parsed at test time
//! directly from MESA `26.4.1` `star/defaults/*.defaults` files via
//! [`spyres_schema::parse_defaults_file`], never from a duplicated local table.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use spyres_schema::{parse_defaults_file, ControlDefault, ControlValue};
use spyres_star::controls::ctrls_io::{
    check_controls, format_controls_namelist, get_control, set_control,
    write_controls, ControlsNamelistBuffer, ControlsUnwiredState,
};
use spyres_star::controls::star_job_ctrls_io::{
    check_star_job_controls, do_write_star_job, format_star_job_namelist,
    get_star_job, set_star_job, StarJobNamelistBuffer, StarJobUnwiredState,
};
use spyres_star::controls::{
    AtmIrradiatedOpacity, AtmOption, AtmTTauOpacity, AtmTTauRelation,
    EnergyEqnOption, StarControls, StarError, StarJobControls,
};
use spyres_star::rsp::config::Rsp2Controls;
use spyres_turb::{MltOption, SemiconvectionOption, ThermohalineOption};
use spyres_utils::require_mesa_test_input_path;

/// Seven scalars in `star/defaults/controls.defaults` that upstream MESA
/// declares in `star_controls.inc` and reads/writes inside `store_controls` /
/// `set_controls_for_writing` (`ctrls_io.f90:1099-1101, 1910, 2482-2484,
/// 2820-2822, 3621, 4192, 4199-4200`), but omits from `namelist /controls/`
/// (`star/private/ctrls_io.f90:35-553`). Verified absent from `namelist /controls/`
/// in `controls.defaults:1086, 1794, 2840-2842, 11716-11717`.
const UPSTREAM_NON_NAMELIST_CONTROLS: &[&str] = &[
    "burn_h_mix_region_logt",
    "burn_he_mix_region_logt",
    "burn_z_mix_region_logt",
    "report_max_infall_inside_fe_core",
    "steps_before_start_stress_test",
    "stress_test_relax",
    "surface_accel_div_grav_limit",
];

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "spyres_cov3b_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp test dir");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn load_mesa_defaults_map(
    rel_paths: &[&str],
) -> Option<BTreeMap<String, ControlDefault>> {
    let mut map = BTreeMap::new();
    for rel in rel_paths {
        let path = require_mesa_test_input_path(rel)?;
        let entries = parse_defaults_file(&path).unwrap_or_else(|e| {
            panic!("failed to parse {}: {e}", path.display())
        });
        for entry in entries {
            map.insert(entry.name.to_ascii_lowercase(), entry);
        }
    }
    Some(map)
}

fn format_control_literal(val: &ControlValue) -> String {
    match val {
        ControlValue::Logical(true) => String::from(".true."),
        ControlValue::Logical(false) => String::from(".false."),
        ControlValue::Integer(i) => i.to_string(),
        ControlValue::Float(f) => {
            let s = f.to_string();
            if s.contains(['.', 'e', 'E']) {
                s
            } else {
                format!("{s}.0")
            }
        }
        ControlValue::String(s) => {
            format!("'{}'", s.replace('\'', "''"))
        }
    }
}

struct ControlsState {
    controls: Box<StarControls>,
    job: Box<StarJobControls>,
    unwired: Box<ControlsUnwiredState>,
    nml: Box<ControlsNamelistBuffer>,
}

impl ControlsState {
    fn new() -> Self {
        Self {
            controls: Box::default(),
            job: Box::default(),
            unwired: Box::default(),
            nml: Box::default(),
        }
    }
}

struct StarJobState {
    job: Box<StarJobControls>,
    rsp2: Box<Rsp2Controls>,
    unwired: Box<StarJobUnwiredState>,
    nml: Box<StarJobNamelistBuffer>,
}

impl StarJobState {
    fn new() -> Self {
        Self {
            job: Box::default(),
            rsp2: Box::default(),
            unwired: Box::default(),
            nml: Box::default(),
        }
    }
}

#[test]
fn controls_defaults_sweep_sets_every_mesa_namelist_key() {
    let Some(defaults) = load_mesa_defaults_map(&[
        "star/defaults/controls.defaults",
        "star/defaults/controls_dev.defaults",
    ]) else {
        return;
    };
    let excluded: HashSet<&str> =
        UPSTREAM_NON_NAMELIST_CONTROLS.iter().copied().collect();
    let mut state = ControlsState::new();
    let mut set_keys = Vec::new();
    let mut failures = Vec::new();

    for (key, ctrl) in &defaults {
        if excluded.contains(key.as_str()) {
            continue;
        }
        // Two `.defaults` entries write `d0` suffixes for Fortran `integer`
        // namelist variables (`star_controls_dev.inc:30` (`RSP2_nz_div_IBOTOM
        // = 30d0`), `star_controls.inc:691-692` (`split_merge_amr_nz_r_core
        // = 0d0`)). Format their integral defaults as integers for `set_control`.
        let lit = match (key.as_str(), &ctrl.default_value) {
            (
                "rsp2_nz_div_ibotom" | "split_merge_amr_nz_r_core",
                ControlValue::Float(f),
            ) => format!("{f:.0}"),
            _ => format_control_literal(&ctrl.default_value),
        };
        match set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            &ctrl.name,
            &lit,
        ) {
            Ok(()) => set_keys.push(key.clone()),
            Err(e) => failures.push(format!("{key} = {lit}: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "set_control failed on {} MESA &controls defaults keys:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        set_keys.len() >= 1400,
        "expected >= 1400 &controls namelist keys, swept {}",
        set_keys.len()
    );

    let formatted = format_controls_namelist(&state.nml);
    for key in &set_keys {
        let needle = format!(" {}=", key.to_ascii_uppercase());
        assert!(
            formatted.contains(&needle),
            "format_controls_namelist missing key {key}"
        );
    }
}

#[test]
fn controls_defaults_non_namelist_keys_return_unknown_error() {
    let Some(defaults) = load_mesa_defaults_map(&[
        "star/defaults/controls.defaults",
        "star/defaults/controls_dev.defaults",
    ]) else {
        return;
    };
    let mut state = ControlsState::new();
    for &key in UPSTREAM_NON_NAMELIST_CONTROLS {
        let ctrl = defaults
            .get(key)
            .unwrap_or_else(|| panic!("expected {key} in controls*.defaults"));
        let lit = format_control_literal(&ctrl.default_value);
        let err = set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            &ctrl.name,
            &lit,
        )
        .expect_err("non-namelist key must fail set_control");
        assert!(
            matches!(err, StarError::InvalidInput(_)),
            "expected InvalidInput for {key}, got {err}"
        );
    }
}

#[test]
fn controls_defaults_numeric_overrides_set_subscripted_slots() {
    let Some(defaults) = load_mesa_defaults_map(&[
        "star/defaults/controls.defaults",
        "star/defaults/controls_dev.defaults",
    ]) else {
        return;
    };
    let excluded: HashSet<&str> =
        UPSTREAM_NON_NAMELIST_CONTROLS.iter().copied().collect();
    let mut state = ControlsState::new();
    let mut applied = 0_usize;

    for (key, ctrl) in &defaults {
        if excluded.contains(key.as_str()) {
            continue;
        }
        for (sub, val) in &ctrl.element_overrides {
            if sub.parse::<usize>().is_err() {
                continue;
            }
            let target = format!("{}({sub})", ctrl.name);
            let lit = format_control_literal(val);
            set_control(
                &mut state.controls,
                &mut state.job,
                &mut state.unwired,
                &mut state.nml,
                &target,
                &lit,
            )
            .unwrap_or_else(|e| panic!("override {target} = {lit} failed: {e}"));
            applied += 1;
        }
    }
    assert!(
        applied > 20,
        "expected numeric element overrides in controls defaults, got {applied}"
    );
}

#[test]
fn star_job_defaults_sweep_sets_every_mesa_namelist_key() {
    let Some(defaults) = load_mesa_defaults_map(&[
        "star/defaults/star_job.defaults",
        "star/defaults/star_job_dev.defaults",
    ]) else {
        return;
    };
    let mut state = StarJobState::new();
    let mut set_keys = Vec::new();
    let mut failures = Vec::new();

    for (key, ctrl) in &defaults {
        let lit = format_control_literal(&ctrl.default_value);
        match set_star_job(
            &mut state.job,
            &mut state.rsp2,
            &mut state.unwired,
            &mut state.nml,
            &ctrl.name,
            &lit,
        ) {
            Ok(()) => set_keys.push(key.clone()),
            Err(e) => failures.push(format!("{key} = {lit}: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "set_star_job failed on {} MESA &star_job defaults keys:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        set_keys.len() >= 450,
        "expected >= 450 &star_job namelist keys, swept {}",
        set_keys.len()
    );

    let formatted = format_star_job_namelist(&state.nml);
    for key in &set_keys {
        let needle = format!(" {}=", key.to_ascii_uppercase());
        assert!(
            formatted.contains(&needle),
            "format_star_job_namelist missing key {key}"
        );
    }
}

#[test]
fn controls_set_control_modified_scalar_roundtrips_via_get_control() {
    let mut state = ControlsState::new();
    set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "initial_mass",
        "3.25d0",
    )
    .expect("set initial_mass");
    let got = get_control(
        &state.controls,
        &state.job,
        &state.unwired,
        &mut state.nml,
        "initial_mass",
    )
    .expect("get initial_mass");
    assert_eq!(got.trim(), "3.25");
}

#[test]
fn star_job_set_star_job_modified_scalar_roundtrips_via_get_star_job() {
    let mut state = StarJobState::new();
    set_star_job(
        &mut state.job,
        &mut state.rsp2,
        &mut state.unwired,
        &mut state.nml,
        "new_net_name",
        "'approx21.net'",
    )
    .expect("set new_net_name");
    let got = get_star_job(
        &state.job,
        &state.rsp2,
        &state.unwired,
        &mut state.nml,
        "new_net_name",
    )
    .expect("get new_net_name");
    assert_eq!(got.trim(), "approx21.net");
}

#[test]
fn write_controls_valid_path_writes_parseable_namelist() {
    let tmp = TempDirGuard::new("write_ctrls");
    let out_path = tmp.root.join("controls.nml");
    let mut state = ControlsState::new();
    state.controls.initial_mass = 2.5;
    write_controls(
        &state.controls,
        &state.job,
        &state.unwired,
        &mut state.nml,
        &out_path,
    )
    .expect("write controls file");
    let text = fs::read_to_string(&out_path).expect("read written controls");
    let blocks = spyres_schema::parse_namelist_text(&text)
        .expect("parse written controls");
    assert_eq!(blocks.len(), 1);
    assert!(blocks[0].name.eq_ignore_ascii_case("controls"));
}

#[test]
fn write_controls_unwritable_path_returns_io_error() {
    let tmp = TempDirGuard::new("write_ctrls_err");
    let missing_parent = tmp.root.join("no_such_dir").join("controls.nml");
    let mut state = ControlsState::new();
    let err = write_controls(
        &state.controls,
        &state.job,
        &state.unwired,
        &mut state.nml,
        &missing_parent,
    )
    .expect_err("unwritable controls path must fail");
    assert!(matches!(err, StarError::IoError(_)));
}

#[test]
fn do_write_star_job_valid_path_writes_parseable_namelist() {
    let tmp = TempDirGuard::new("write_sj");
    let out_path = tmp.root.join("star_job.nml");
    let mut state = StarJobState::new();
    state.job.create_pre_ms_model = true;
    do_write_star_job(
        &state.job,
        &state.rsp2,
        &state.unwired,
        &mut state.nml,
        &out_path,
    )
    .expect("write star_job file");
    let text = fs::read_to_string(&out_path).expect("read written star_job");
    let blocks = spyres_schema::parse_namelist_text(&text)
        .expect("parse written star_job");
    assert_eq!(blocks.len(), 1);
    assert!(blocks[0].name.eq_ignore_ascii_case("star_job"));
}

#[test]
fn do_write_star_job_unwritable_path_returns_io_error() {
    let mut state = StarJobState::new();
    let err = do_write_star_job(
        &state.job,
        &state.rsp2,
        &state.unwired,
        &mut state.nml,
        Path::new(""),
    )
    .expect_err("empty star_job filename must fail");
    assert!(matches!(err, StarError::IoError(_)));
}

#[test]
fn mlt_option_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        ("'Cox'", MltOption::Cox, "Cox"),
        ("'TDC'", MltOption::Tdc, "TDC"),
        ("'Henyey'", MltOption::Henyey, "Henyey"),
        ("'ML1'", MltOption::Ml1, "ML1"),
        ("'ML2'", MltOption::Ml2, "ML2"),
        ("'Mihalas'", MltOption::Mihalas, "Mihalas"),
        ("'none'", MltOption::None, "none"),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "MLT_option",
            lit,
        )
        .expect("valid MLT_option");
        assert_eq!(state.controls.mlt_option, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "MLT_option",
        )
        .expect("get MLT_option");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn mlt_option_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "MLT_option",
        "'invalid_mlt'",
    )
    .expect_err("invalid MLT_option must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn semiconvection_option_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        (
            "'Langer_85 mixing; gradT = gradr'",
            SemiconvectionOption::Langer85GradTIsGradr,
            "Langer_85 mixing; gradT = gradr",
        ),
        ("'Langer_85'", SemiconvectionOption::Langer85, "Langer_85"),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "semiconvection_option",
            lit,
        )
        .expect("valid semiconvection_option");
        assert_eq!(state.controls.semiconvection_option, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "semiconvection_option",
        )
        .expect("get semiconvection_option");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn semiconvection_option_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "semiconvection_option",
        "'bogus_semi'",
    )
    .expect_err("invalid semiconvection_option must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn thermohaline_option_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        ("'Kippenhahn'", ThermohalineOption::Kippenhahn, "Kippenhahn"),
        (
            "'Traxler_Garaud_Stellmach_11'",
            ThermohalineOption::TraxlerGaraudStellmach11,
            "Traxler_Garaud_Stellmach_11",
        ),
        (
            "'Brown_Garaud_Stellmach_13'",
            ThermohalineOption::BrownGaraudStellmach13,
            "Brown_Garaud_Stellmach_13",
        ),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "thermohaline_option",
            lit,
        )
        .expect("valid thermohaline_option");
        assert_eq!(state.controls.thermohaline_option, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "thermohaline_option",
        )
        .expect("get thermohaline_option");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn thermohaline_option_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "thermohaline_option",
        "'bogus_thermo'",
    )
    .expect_err("invalid thermohaline_option must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn atm_option_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        ("'T_tau'", AtmOption::TTau, "T_tau"),
        ("'table'", AtmOption::Table, "table"),
        (
            "'irradiated_grey'",
            AtmOption::IrradiatedGrey,
            "irradiated_grey",
        ),
        ("'fixed_Teff'", AtmOption::FixedTeff, "fixed_Teff"),
        ("'fixed_Tsurf'", AtmOption::FixedTsurf, "fixed_Tsurf"),
        ("'fixed_Psurf'", AtmOption::FixedPsurf, "fixed_Psurf"),
        (
            "'fixed_Psurf_and_Tsurf'",
            AtmOption::FixedPsurfAndTsurf,
            "fixed_Psurf_and_Tsurf",
        ),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "atm_option",
            lit,
        )
        .expect("valid atm_option");
        assert_eq!(state.controls.atm_option, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "atm_option",
        )
        .expect("get atm_option");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn atm_option_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "atm_option",
        "'t_tau'",
    )
    .expect_err("wrong case atm_option must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn atm_t_tau_relation_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        ("'Eddington'", AtmTTauRelation::Eddington, "Eddington"),
        ("'solar_Hopf'", AtmTTauRelation::SolarHopf, "solar_Hopf"),
        (
            "'Krishna_Swamy'",
            AtmTTauRelation::KrishnaSwamy,
            "Krishna_Swamy",
        ),
        (
            "'Trampedach_solar'",
            AtmTTauRelation::TrampedachSolar,
            "Trampedach_solar",
        ),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "atm_T_tau_relation",
            lit,
        )
        .expect("valid atm_T_tau_relation");
        assert_eq!(state.controls.atm_t_tau_relation, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "atm_T_tau_relation",
        )
        .expect("get atm_T_tau_relation");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn atm_t_tau_relation_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "atm_T_tau_relation",
        "'eddington'",
    )
    .expect_err("wrong case atm_T_tau_relation must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn atm_t_tau_opacity_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        ("'fixed'", AtmTTauOpacity::Fixed, "fixed"),
        ("'iterated'", AtmTTauOpacity::Iterated, "iterated"),
        ("'varying'", AtmTTauOpacity::Varying, "varying"),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "atm_T_tau_opacity",
            lit,
        )
        .expect("valid atm_T_tau_opacity");
        assert_eq!(state.controls.atm_t_tau_opacity, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "atm_T_tau_opacity",
        )
        .expect("get atm_T_tau_opacity");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn atm_t_tau_opacity_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "atm_T_tau_opacity",
        "'FIXED'",
    )
    .expect_err("wrong case atm_T_tau_opacity must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn atm_irradiated_opacity_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        ("'fixed'", AtmIrradiatedOpacity::Fixed, "fixed"),
        ("'iterated'", AtmIrradiatedOpacity::Iterated, "iterated"),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "atm_irradiated_opacity",
            lit,
        )
        .expect("valid atm_irradiated_opacity");
        assert_eq!(state.controls.atm_irradiated_opacity, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "atm_irradiated_opacity",
        )
        .expect("get atm_irradiated_opacity");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn atm_irradiated_opacity_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "atm_irradiated_opacity",
        "'varying'",
    )
    .expect_err("invalid atm_irradiated_opacity must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn energy_eqn_option_valid_variants_parse_via_set_control() {
    let mut state = ControlsState::new();
    for (lit, expected, expected_str) in [
        ("'dedt'", EnergyEqnOption::Dedt, "dedt"),
        ("'eps_grav'", EnergyEqnOption::EpsGrav, "eps_grav"),
    ] {
        set_control(
            &mut state.controls,
            &mut state.job,
            &mut state.unwired,
            &mut state.nml,
            "energy_eqn_option",
            lit,
        )
        .expect("valid energy_eqn_option");
        assert_eq!(state.controls.energy_eqn_option, expected);
        let got = get_control(
            &state.controls,
            &state.job,
            &state.unwired,
            &mut state.nml,
            "energy_eqn_option",
        )
        .expect("get energy_eqn_option");
        assert_eq!(got.trim(), expected_str);
    }
}

#[test]
fn energy_eqn_option_unknown_value_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "energy_eqn_option",
        "'invalid_energy'",
    )
    .expect_err("invalid energy_eqn_option must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn check_controls_valid_options_succeed() {
    assert!(check_controls("dedt").is_ok());
    assert!(check_controls("eps_grav  ").is_ok());
}

#[test]
fn check_controls_invalid_option_returns_invalid_input() {
    let err = check_controls("DEDT")
        .expect_err("uppercase energy_eqn_option must fail check_controls");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn check_star_job_controls_valid_defaults_succeed() {
    let job = StarJobControls::default();
    assert!(check_star_job_controls(&job).is_ok());
}

#[test]
fn check_star_job_controls_blank_profile_filename_returns_invalid_input() {
    let job = StarJobControls {
        write_profile_when_terminate: true,
        filename_for_profile_when_terminate: String::new(),
        ..StarJobControls::default()
    };
    let err = check_star_job_controls(&job)
        .expect_err("blank profile filename when terminate must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn check_star_job_controls_blank_model_filename_returns_invalid_input() {
    let job = StarJobControls {
        save_model_when_terminate: true,
        save_model_filename: String::new(),
        ..StarJobControls::default()
    };
    let err = check_star_job_controls(&job)
        .expect_err("blank model filename when terminate must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn controls_scalar_with_subscript_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "initial_mass(1)",
        "1.0d0",
    )
    .expect_err("subscripted scalar control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn star_job_scalar_with_subscript_returns_invalid_input() {
    let mut state = StarJobState::new();
    let err = set_star_job(
        &mut state.job,
        &mut state.rsp2,
        &mut state.unwired,
        &mut state.nml,
        "mesa_dir(1)",
        "''",
    )
    .expect_err("subscripted scalar star_job control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_bool_with_non_logical_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "save_controls_namelist",
        "42",
    )
    .expect_err("integer for logical control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_i64_with_non_integer_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "x_integer_ctrl",
        "'bad'",
    )
    .expect_err("string for i64 control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_isize_with_non_integer_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "max_number_retries",
        "1.5d0",
    )
    .expect_err("float for isize control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_usize_with_negative_integer_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "history_interval",
        "-1",
    )
    .expect_err("negative integer for usize control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_usize_with_non_integer_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "history_interval",
        "'ten'",
    )
    .expect_err("string for usize control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_i32_with_overflow_integer_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "accretion_zfracs",
        "99999999999",
    )
    .expect_err("out-of-range i32 must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_f64_with_non_numeric_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "initial_mass",
        ".true.",
    )
    .expect_err("logical for f64 control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn assign_expect_f64_with_integer_coerces_to_float() {
    let mut state = ControlsState::new();
    set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "initial_mass",
        "2",
    )
    .expect("integer must coerce to f64");
    assert_eq!(state.controls.initial_mass.to_bits(), 2.0_f64.to_bits());
}

#[test]
fn assign_expect_str_with_non_string_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "energy_eqn_option",
        "123",
    )
    .expect_err("integer for string control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn resolve_array_index_zero_subscript_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "x_ctrl(0)",
        "1.0d0",
    )
    .expect_err("zero array subscript must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn resolve_array_index_out_of_bounds_subscript_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "x_ctrl(101)",
        "1.0d0",
    )
    .expect_err("out-of-bounds array subscript must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn tdc_num_innermost_cells_negative_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "TDC_num_innermost_cells_forced_nonturbulent",
        "-1.0d0",
    )
    .expect_err("negative tdc_num_innermost_cells must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn tdc_num_outermost_cells_negative_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "TDC_num_outermost_cells_forced_nonturbulent",
        "-1.0d0",
    )
    .expect_err("negative tdc_num_outermost_cells must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_control_unknown_key_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "not_a_real_mesa_control",
        "1",
    )
    .expect_err("unknown &controls key must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_star_job_unknown_key_returns_invalid_input() {
    let mut state = StarJobState::new();
    let err = set_star_job(
        &mut state.job,
        &mut state.rsp2,
        &mut state.unwired,
        &mut state.nml,
        "not_a_real_star_job_control",
        "1",
    )
    .expect_err("unknown &star_job key must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_control_malformed_value_syntax_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "initial_mass",
        "'unclosed",
    )
    .expect_err("malformed namelist syntax must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn set_control_empty_value_assignment_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = set_control(
        &mut state.controls,
        &mut state.job,
        &mut state.unwired,
        &mut state.nml,
        "initial_mass",
        "",
    )
    .expect_err("empty namelist assignment must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_control_missing_key_returns_invalid_input() {
    let mut state = ControlsState::new();
    let err = get_control(
        &state.controls,
        &state.job,
        &state.unwired,
        &mut state.nml,
        "no_such_mesa_control",
    )
    .expect_err("missing key in get_control must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn get_star_job_missing_key_returns_invalid_input() {
    let mut state = StarJobState::new();
    let err = get_star_job(
        &state.job,
        &state.rsp2,
        &state.unwired,
        &mut state.nml,
        "no_such_mesa_star_job",
    )
    .expect_err("missing key in get_star_job must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn format_controls_namelist_nan_real_emits_nan_token() {
    let mut nml = Box::<ControlsNamelistBuffer>::default();
    nml.initial_mass = f64::NAN;
    let formatted = format_controls_namelist(&nml);
    assert!(formatted.contains(" INITIAL_MASS=NaN,\n"));
}

#[test]
fn format_controls_namelist_infinite_reals_emit_infinity_tokens() {
    let mut nml = Box::<ControlsNamelistBuffer>::default();
    nml.initial_mass = f64::INFINITY;
    nml.initial_z = f64::NEG_INFINITY;
    let formatted = format_controls_namelist(&nml);
    assert!(formatted.contains(" INITIAL_MASS=Infinity,\n"));
    assert!(formatted.contains(" INITIAL_Z=-Infinity,\n"));
}

#[test]
fn format_controls_namelist_signed_zero_preserves_minus_sign() {
    let mut nml = Box::<ControlsNamelistBuffer>::default();
    nml.initial_mass = -0.0;
    let formatted = format_controls_namelist(&nml);
    assert!(formatted.contains(" INITIAL_MASS=-0.0,\n"));
}

#[test]
fn format_controls_namelist_integral_float_emits_decimal_point() {
    let mut nml = Box::<ControlsNamelistBuffer>::default();
    nml.initial_mass = 2.0;
    let formatted = format_controls_namelist(&nml);
    assert!(formatted.contains(" INITIAL_MASS=2.0,\n"));
}

#[test]
fn format_controls_namelist_embedded_double_quote_doubles_quote() {
    let mut nml = Box::<ControlsNamelistBuffer>::default();
    nml.controls_data_prefix = String::from("a\"b");
    let formatted = format_controls_namelist(&nml);
    assert!(formatted.contains(" CONTROLS_DATA_PREFIX=\"a\"\"b\",\n"));
}

#[test]
fn get_star_job_long_preceding_line_truncates_scan_safely() {
    let mut state = StarJobState::new();
    let long_dir = "x".repeat(600);
    state.job.mesa_dir = long_dir;
    let got = get_star_job(
        &state.job,
        &state.rsp2,
        &state.unwired,
        &mut state.nml,
        "mesa_dir",
    )
    .expect("scan_namelist_control must handle >512 char lines");
    assert!(got.trim().starts_with("xxxx"));
}

#[test]
fn tdc_num_forced_nonturbulent_save_and_roundtrip_as_real() {
    use spyres_star::inlist::parser::InlistBundle;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let dir = std::env::temp_dir().join(format!(
        "spyres_tdc_nonturb_rt_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // 1. Default values emit `0.0,` and round-trip cleanly.
    std::fs::write(
        dir.join("inlist_default"),
        "&controls\n\
           save_controls_namelist = .true.\n\
           controls_namelist_name = 'saved_default.nml'\n\
         /\n",
    )
    .expect("write default inlist");
    let _b_def =
        InlistBundle::from_file_in_case_dir(&dir, "inlist_default")
            .expect("load default inlist");
    let saved_def = std::fs::read_to_string(dir.join("saved_default.nml"))
        .expect("read saved default namelist");
    assert!(
        saved_def
            .contains(" TDC_NUM_INNERMOST_CELLS_FORCED_NONTURBULENT=0.0,\n"),
        "missing default innermost 0.0"
    );
    assert!(
        saved_def
            .contains(" TDC_NUM_OUTERMOST_CELLS_FORCED_NONTURBULENT=0.0,\n"),
        "missing default outermost 0.0"
    );
    let rt_def =
        InlistBundle::from_file_in_case_dir(&dir, "saved_default.nml")
            .expect("round-trip saved default namelist");
    assert_eq!(
        rt_def
            .controls
            .mix_wind
            .tdc_num_innermost_cells_forced_nonturbulent,
        0.0
    );
    assert_eq!(
        rt_def
            .controls
            .mix_wind
            .tdc_num_outermost_cells_forced_nonturbulent,
        0.0
    );

    // 2. Fractional real(dp) values survive save + reload without truncation.
    std::fs::write(
        dir.join("inlist_frac"),
        "&controls\n\
           TDC_num_innermost_cells_forced_nonturbulent = 2.5d0\n\
           TDC_num_outermost_cells_forced_nonturbulent = 1.5d0\n\
           save_controls_namelist = .true.\n\
           controls_namelist_name = 'saved_frac.nml'\n\
         /\n",
    )
    .expect("write fractional inlist");
    let b_frac = InlistBundle::from_file_in_case_dir(&dir, "inlist_frac")
        .expect("load fractional inlist");
    assert_eq!(
        b_frac
            .controls
            .mix_wind
            .tdc_num_innermost_cells_forced_nonturbulent,
        2.5
    );
    assert_eq!(
        b_frac
            .controls
            .mix_wind
            .tdc_num_outermost_cells_forced_nonturbulent,
        1.5
    );
    let rt_frac = InlistBundle::from_file_in_case_dir(&dir, "saved_frac.nml")
        .expect("round-trip saved fractional namelist");
    assert_eq!(
        rt_frac
            .controls
            .mix_wind
            .tdc_num_innermost_cells_forced_nonturbulent,
        2.5
    );
    assert_eq!(
        rt_frac
            .controls
            .mix_wind
            .tdc_num_outermost_cells_forced_nonturbulent,
        1.5
    );

    let _ = std::fs::remove_dir_all(&dir);
}
