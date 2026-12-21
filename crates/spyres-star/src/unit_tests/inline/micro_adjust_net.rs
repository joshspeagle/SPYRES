// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `micro/adjust_net.rs` (`#[cfg(test)] #[path]`).

use super::*;

#[test]
fn model_number_string_zero_pads_to_five_digits_and_wraps() {
    assert_eq!(string_for_model_number(1, 5), "00001");
    assert_eq!(string_for_model_number(37, 5), "00037");
    assert_eq!(string_for_model_number(123_456, 5), "23456");
    assert_eq!(string_for_model_number(100_000, 5), "100000");
}

#[test]
fn element_n_range_spans_neut_and_the_xtra_placeholders_for_z0() {
    // `chem/data/isotopes.data`: Z = 0 holds neut (N = 1) and the
    // placeholders xtra1 (N = 100) and xtra2 (N = 200).
    let r = element_n_range();
    assert_eq!(r[0], (1, 200));
    assert_eq!(r[1].0, 0);
    assert!(r[1].1 >= 2);
}

#[test]
fn check_adjust_net_preserves_stable_basic_net_and_nan_safe_floor() {
    let mut model = crate::init::zams::load_zams_model(
        crate::controls::StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..crate::controls::StarControls::default()
        },
        crate::controls::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    // Only isotopes with mass fraction >= 1.0 are kept when min_x_for_keep = 2.0,
    // plus the 14 always-included isotopes in `include_iso`; adding `he3`
    // matches `basic.net` or triggers a clean `.temp_net` write when different.
    let tmp = std::env::temp_dir()
        .join(format!("spyres_adjust_net_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir");
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.min_x_for_keep = 2.0;
        ctl_mut.min_x_for_n = 2.0;
        ctl_mut.min_x_for_add = 2.0;
        ctl_mut.net_name = String::from("basic.net   ");
    }).unwrap();
    // Dropping non-baseline `he3` switches from `basic.net   ` to
    // `nets/00001_14.net`, exercising trailing-blank trimming (`adjust_net.f90:226`).
    check_adjust_net(&mut model, &tmp).expect("check_adjust_net switch");
    assert!(model.aux.need_to_setvars);
    assert!(model.job.net_name.starts_with("00001_"));
    assert!(tmp.join("nets").join(&model.job.net_name).is_file());
    // NaN across every zone of `neut` (species 0) keeps `max_x == -f64::MAX` via
    // `f_max_mesa(xa, max_x)` (`adjust_net.o:0x36a`), then floors at `1e-199`
    // (`adjust_net.o:0x1940`) when writing `.temp_net`, while `f_max_mesa` still
    // matches `maxsd(src=NaN, dst=1e-199)` ordering directly.
    let sp = model.species;
    for k in 0..model.nz {
        model.xa[k * sp] = f64::NAN;
    }
    assert_eq!(f_max_mesa(1.0e-199, f64::NAN).to_bits(), f64::NAN.to_bits());
    check_adjust_net(&mut model, &tmp).expect("check_adjust_net nan floor");
    assert!(tmp.join(".temp_net").is_file());
    let temp_net = fs::read_to_string(tmp.join(".temp_net")).expect("read");
    assert!(temp_net.contains("add_isos_and_reactions("));
    assert!(temp_net.contains("neut   ! -199.00000"));
    let _ = fs::remove_dir_all(&tmp);
}
