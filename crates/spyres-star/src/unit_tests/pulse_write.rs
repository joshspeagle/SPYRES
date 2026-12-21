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
fn use_other_pulse_data_flags_match_standard_without_hook_and_call_installed_hooks(
) {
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

    let PulseDataset::Gyre {
        global: base_global,
        point: base_point,
    } = get_pulse_data(&model, "GYRE", false, false, false)
        .expect("baseline GYRE data")
    else {
        unreachable!("GYRE branch returns PulseDataset::Gyre");
    };

    // Upstream `pulse.f90:113,141`: `use_other_get_pulse_data` and
    // `use_other_edit_pulse_data` with no associated hook fall through to the
    // standard producer unchanged.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.misc.use_other_get_pulse_data = true;
    }).unwrap();
    let PulseDataset::Gyre {
        global: get_global,
        point: get_point,
    } = get_pulse_data(&model, "GYRE", false, false, false)
        .expect("use_other_get_pulse_data without hook falls through")
    else {
        unreachable!("GYRE branch returns PulseDataset::Gyre");
    };
    assert_eq!(get_global, base_global);
    assert_eq!(get_point, base_point);

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.misc.use_other_get_pulse_data = false;
        ctl_mut.misc.use_other_edit_pulse_data = true;
    }).unwrap();
    let PulseDataset::Gyre {
        global: edit_global,
        point: edit_point,
    } = get_pulse_data(&model, "GYRE", false, false, false)
        .expect("use_other_edit_pulse_data without hook falls through")
    else {
        unreachable!("GYRE branch returns PulseDataset::Gyre");
    };
    assert_eq!(edit_global, base_global);
    assert_eq!(edit_point, base_point);

    // Custom `other_edit_pulse_data` hook runs when associated.
    let edit_hook =
        |_: &crate::state::model::StarModel, _: &str, ds: &mut PulseDataset| {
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
    let edited =
        get_pulse_data_with_hooks(&model, "GYRE", false, false, false, &hooks)
            .expect("custom other_edit_pulse_data succeeds");
    if let PulseDataset::Gyre { global, .. } = edited {
        assert_eq!(global[0], -1.0);
    }

    // Upstream `pulse.f90:67`: `use_other_export_pulse_data` with no hook falls
    // through to the standard export unchanged.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.misc.use_other_edit_pulse_data = false;
        ctl_mut.misc.use_other_export_pulse_data = false;
    }).unwrap();
    let base_path = std::env::temp_dir().join("spyres_base_export_pulse.dat");
    let fallthrough_path =
        std::env::temp_dir().join("spyres_fallthrough_export_pulse.dat");
    let custom_path =
        std::env::temp_dir().join("spyres_custom_export_pulse.dat");
    export_pulse_data(&model, "GYRE", &base_path, false, false, false)
        .expect("baseline export");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.misc.use_other_export_pulse_data = true;
    }).unwrap();
    export_pulse_data(&model, "GYRE", &fallthrough_path, false, false, false)
        .expect("use_other_export_pulse_data without hook falls through");
    assert_eq!(
        std::fs::read(&fallthrough_path).expect("read fallthrough"),
        std::fs::read(&base_path).expect("read baseline"),
    );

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
        &custom_path,
        false,
        false,
        false,
        &export_hooks,
    )
    .expect("custom other_export_pulse_data succeeds");
    assert_eq!(std::fs::read(&custom_path).expect("read custom"), b"custom");
    let _ = std::fs::remove_file(&base_path);
    let _ = std::fs::remove_file(&fallthrough_path);
    let _ = std::fs::remove_file(&custom_path);
}
