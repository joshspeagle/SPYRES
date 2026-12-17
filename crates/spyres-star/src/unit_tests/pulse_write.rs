// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `pulse/write.rs`.

use crate::pulse::write::{fortran_0pe, fortran_1pe};

#[test]
fn fortran_0pe_and_1pe_match_gfortran_oracle_across_edge_values() {
    let cases = [
        (0.0_f64, "    0.0000000000E+00"),
        // MESA compiles with `-fno-sign-zero` (`utils/makefile_header:132`).
        (-0.0_f64, "    0.0000000000E+00"),
        (5.539_728_335_2, "    0.5539728335E+01"),
        (0.313_866_296_7, "    0.3138662967E+00"),
        (9.999_999_999_99, "    0.1000000000E+02"),
        (-123.456_789_012_3, "   -0.1234567890E+03"),
        (1.234_567_890_123e6, "    0.1234567890E+07"),
        (1.0e-100, "    0.1000000000E-99"),
        (f64::NAN, "                 NaN"),
    ];
    for (v, expected) in cases {
        assert_eq!(fortran_0pe(v, 20, 10, None), expected, "v={v:?}");
    }
    assert_eq!(fortran_1pe(-0.0_f64, 20, 10, None), "    0.0000000000E+00");
    assert_eq!(
        fortran_1pe(-0.0_f64, 26, 16, None),
        "    0.0000000000000000E+00"
    );
}

#[test]
fn use_other_pulse_data_flags_fail_loudly_without_handlers() {
    use crate::controls::{StarControls, StarJobControls};
    use crate::hydro::vars::set_hydro_vars;
    use crate::init::zams::load_zams_model;
    use crate::pulse::pulse::{
        export_pulse_data, export_pulse_data_with_hooks, get_pulse_data,
        get_pulse_data_with_hooks, PulseDataHooks, PulseDataset,
    };

    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1M ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    crate::io::report::set_phot_info(&mut model);

    model.controls.misc.use_other_get_pulse_data = true;
    let err_get = get_pulse_data(&model, "GYRE", false, false, false)
        .expect_err("use_other_get_pulse_data without hook must fail");
    assert!(err_get.to_string().contains("use_other_get_pulse_data"));

    model.controls.misc.use_other_get_pulse_data = false;
    model.controls.misc.use_other_edit_pulse_data = true;
    let err_edit = get_pulse_data(&model, "GYRE", false, false, false)
        .expect_err("use_other_edit_pulse_data without hook must fail");
    assert!(err_edit.to_string().contains("use_other_edit_pulse_data"));

    let edit_hook = |_: &crate::state::model::StarModel,
                     _: &str,
                     ds: &mut PulseDataset| {
        if let PulseDataset::Gyre { global, .. } = ds {
            if let Some(first) = global.first_mut() {
                *first = -1.0;
            }
        }
        Ok(())
    };
    let hooks = PulseDataHooks {
        use_other_edit_pulse_data: true,
        other_edit_pulse_data: Some(&edit_hook),
        ..PulseDataHooks::default()
    };
    let edited = get_pulse_data_with_hooks(
        &model, "GYRE", false, false, false, &hooks,
    )
    .expect("custom other_edit_pulse_data succeeds");
    if let PulseDataset::Gyre { global, .. } = edited {
        assert_eq!(global[0], -1.0);
    }

    model.controls.misc.use_other_edit_pulse_data = false;
    model.controls.misc.use_other_export_pulse_data = true;
    let tmp_path = std::env::temp_dir().join("spyres_unwired_export_pulse.dat");
    let err_export = export_pulse_data(
        &model, "GYRE", &tmp_path, false, false, false,
    )
    .expect_err("use_other_export_pulse_data without hook must fail");
    assert!(err_export.to_string().contains("use_other_export_pulse_data"));
    let _ = std::fs::remove_file(&tmp_path);

    let export_hook = |_: &crate::state::model::StarModel,
                       _: &str,
                       p: &std::path::Path,
                       _: bool,
                       _: bool,
                       _: bool| {
        std::fs::write(p, b"custom").map_err(|e| {
            crate::pulse::write::PulseWriteError::Upstream(e.to_string())
        })
    };
    let export_hooks = PulseDataHooks {
        use_other_export_pulse_data: true,
        other_export_pulse_data: Some(&export_hook),
        ..PulseDataHooks::default()
    };
    export_pulse_data_with_hooks(
        &model,
        "GYRE",
        &tmp_path,
        false,
        false,
        false,
        &export_hooks,
    )
    .expect("custom other_export_pulse_data succeeds");
    let _ = std::fs::remove_file(&tmp_path);
}
