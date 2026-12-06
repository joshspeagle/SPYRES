// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `controls/op_mono.rs`.

use crate::controls::op_mono::*;
use std::ffi::OsString;
use std::path::Path;

#[test]
fn method_accepts_upstream_values_and_ignores_trailing_blanks() {
    assert_eq!(OpMonoMethod::from_control("hu").unwrap(), OpMonoMethod::Hu);
    assert_eq!(
        OpMonoMethod::from_control("hu   ").unwrap(),
        OpMonoMethod::Hu
    );
    assert_eq!(
        OpMonoMethod::from_control("mombarg  ").unwrap(),
        OpMonoMethod::Mombarg
    );
    let mut c = OpMonoControls {
        op_mono_method: String::from("hu   "),
        ..OpMonoControls::default()
    };
    assert!(c.is_hu());
    assert!(!c.is_mombarg());
    assert_eq!(c.method().unwrap(), OpMonoMethod::Hu);
    c.op_mono_method = String::from("mombarg   ");
    assert!(!c.is_hu());
    assert!(c.is_mombarg());
    assert_eq!(c.method().unwrap(), OpMonoMethod::Mombarg);
    for (m, s) in [(OpMonoMethod::Hu, "hu"), (OpMonoMethod::Mombarg, "mombarg")]
    {
        assert_eq!(m.as_str(), s);
        assert!(OpMonoMethod::ACCEPTED.contains(&s));
    }
}

#[test]
fn unknown_or_differently_cased_method_is_an_explicit_error() {
    for bad in [
        "HU",
        "Mombarg",
        "seaton",
        "",
        " hu",
        "hu\t",
        "hu\n",
        "mombarg\t",
        "mombarg\r",
    ] {
        let err = OpMonoMethod::from_control(bad).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("'hu', 'mombarg'"), "{msg}");
        assert!(
            msg.contains("star/private/diffusion_procs.f90:1160-1162"),
            "{msg}"
        );
        let c = OpMonoControls {
            op_mono_method: String::from(bad),
            ..OpMonoControls::default()
        };
        assert!(!c.is_hu(), "is_hu must reject {bad:?}");
        assert!(!c.is_mombarg(), "is_mombarg must reject {bad:?}");
        assert!(c.method().is_err(), "method() must reject {bad:?}");
    }
}

#[test]
fn defaults_match_controls_defaults() {
    let d = OpMonoControls::default();
    assert_eq!(d.op_mono_method, "hu");
    assert!(d.is_hu());
    assert!(!d.is_mombarg());
    assert_eq!(d.method().unwrap(), OpMonoMethod::Hu);
    assert_eq!(d.op_mono_data_path, "");
    assert_eq!(d.op_mono_data_cache_filename, "");
    assert_eq!(d.emesh_data_for_op_mono_path, "");
    assert_eq!(d.high_logt_op_mono_full_off, -99.0);
    assert_eq!(d.high_logt_op_mono_full_on, -99.0);
    assert_eq!(d.low_logt_op_mono_full_off, -99.0);
    assert_eq!(d.low_logt_op_mono_full_on, -99.0);
    assert_eq!(d.op_mono_min_x_to_include, 1.0e-20);
    assert!(!d.use_op_mono_alt_get_kap);
}

#[test]
fn blank_paths_take_environment_values_and_set_paths_are_kept() {
    let env = |name: &str| match name {
        ENV_OP_MONO_DATA_PATH => Some(OsString::from("/data/mono")),
        ENV_OP_MONO_MASTER_GRID => Some(OsString::from("/data/grid.txt")),
        _ => None,
    };
    let mut c = OpMonoControls {
        op_mono_data_path: String::from("   "),
        op_mono_data_cache_filename: String::new(),
        emesh_data_for_op_mono_path: String::from("/explicit/grid.txt"),
        ..OpMonoControls::default()
    };
    c.resolve_environment_defaults_with(Path::new("/case"), env);
    assert_eq!(c.op_mono_data_path, "/data/mono");
    // Unset variable: stays blank, as `get_environment_variable` returns
    // blanks.
    assert_eq!(c.op_mono_data_cache_filename, "");
    assert_eq!(c.emesh_data_for_op_mono_path, "/explicit/grid.txt");
}

#[test]
fn relative_paths_resolve_against_the_case_directory() {
    let mut c = OpMonoControls {
        op_mono_data_path: String::from("OP4STARS_1.3/mono"),
        ..OpMonoControls::default()
    };
    c.resolve_environment_defaults_with(Path::new("/case"), |_| None);
    assert_eq!(c.op_mono_data_path, "/case/OP4STARS_1.3/mono");
}

#[test]
fn populate_and_env_defaults_trim_only_ascii_spaces() {
    let env = |name: &str| match name {
        ENV_OP_MONO_DATA_PATH => Some(OsString::from("/data/mono")),
        _ => None,
    };
    let mut c = OpMonoControls {
        // Tab is non-blank in Fortran `len_trim`, unlike ASCII `' '`.
        op_mono_data_path: String::from("\t"),
        ..OpMonoControls::default()
    };
    c.resolve_environment_defaults_with(Path::new("/case"), env);
    assert_eq!(c.op_mono_data_path, "/case/\t");

    let mut ctrl = crate::inlist::parser::SectionControls::default();
    ctrl.scalars.insert(
        String::from("op_mono_method"),
        spyres_schema::ControlValue::String(String::from("hu\t")),
    );
    let mut parsed = OpMonoControls::default();
    populate_op_mono_controls(&ctrl, &mut parsed)
        .expect("unknown/tabbed op_mono_method allowed at parse");
    assert_eq!(parsed.op_mono_method, "hu\t");
    assert!(!parsed.is_hu());
}
