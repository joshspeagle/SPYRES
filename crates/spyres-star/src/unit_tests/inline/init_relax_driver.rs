// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `init/relax_driver.rs` (`#[cfg(test)] #[path]`).

use super::{
    do_relax_uniform_omega, RelaxHookResult, RelaxHooks, RelaxOmega,
    RelaxOmegaKind, RELAX_FINISHED_OKAY,
};
use crate::controls::{StarControls, StarJobControls};
use crate::init::relax::apply_uniform_rotation;
use crate::init::zams::load_zams_model;
use crate::inlist::runner::DefaultStarExtras;
use crate::io::report::star_surface_omega_crit;

#[test]
fn test_relax_omega_check_model_refreshes_rotation_info_before_check() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    let omega_true = 1.0e-5;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    apply_uniform_rotation(&mut model, omega_true);
    let omega_crit = star_surface_omega_crit(&mut model);
    assert!(omega_crit > 0.0);

    // Make `omega`, `fp_rot`, and `ft_rot` stale while preserving `j_rot`
    // for `omega_true`; `RelaxOmega::check_model` must call
    // `set_rotation_info(model, true)` after `set_i_rot(model, false)` so
    // `model.omega[0]` matches `j_rot[0] / i_rot[0]` before comparing.
    let nz = model.nz;
    model.omega[..nz].fill(0.0);
    model.aux.fp_rot[..nz].fill(0.0);
    model.aux.ft_rot[..nz].fill(0.0);
    model.aux.need_to_setvars = false;
    model.model_number = 1;

    let mut hooks = RelaxOmega {
        kind: RelaxOmegaKind::NewOmegaDivOmegaCrit,
        target_value: omega_true / omega_crit,
        starting_omega: 0.0,
        starting_model_number: 0,
        num_steps_to_use: 10,
    };
    let outcome = hooks.check_model(&mut model).expect("check_model");
    assert_eq!(
        outcome,
        RelaxHookResult::Terminate(String::from(RELAX_FINISHED_OKAY))
    );
    // `set_uniform_omega` still runs on the final step with `frac = 0.1`.
    assert!((model.omega[0] - 0.1 * omega_true).abs() < 1.0e-15);
    assert!(model.aux.fp_rot[0] > 0.0 && model.aux.ft_rot[0] > 0.0);
    assert!(model.aux.need_to_setvars);
}

#[test]
fn test_do_relax_uniform_omega_zeroes_d_omega_and_am_nu_rot() {
    let mut model = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    let omega_0 = 1.0e-5;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    apply_uniform_rotation(&mut model, omega_0);
    let nz = model.nz;
    model.aux.rotmix.d_omega = vec![7.5; nz];
    model.aux.am_nu_rot = vec![3.25; nz];

    let mut extras = DefaultStarExtras;
    do_relax_uniform_omega(
        &mut model,
        RelaxOmegaKind::NewOmega,
        omega_0 * (1.0 + 1.0e-8),
        1,
        1.0e9,
        &mut extras,
    )
    .expect("do_relax_uniform_omega");

    let nz_end = model.nz;
    assert_eq!(model.aux.rotmix.d_omega.len(), nz_end);
    assert!(model.aux.rotmix.d_omega.iter().all(|&v| v == 0.0));
    assert_eq!(model.aux.am_nu_rot.len(), nz_end);
    assert!(model.aux.am_nu_rot.iter().all(|&v| v == 0.0));
}

#[test]
fn test_relax_omega_nan_mesa_order_and_relax_comp_trailing_blanks() {
    // `relax.o:0x2fd5,0x2fd9`: `minsd 1.0, NaN` returns `1.0`, then
    // `maxsd 0.0, 1.0` returns `1.0`.
    assert_eq!(
        super::f_max_mesa(super::f_min_mesa(f64::NAN, 1.0), 0.0).to_bits(),
        1.0_f64.to_bits()
    );
    // `relax.o:0x2ff7`: `f_max_mesa(|NaN|, 1e-10) == 1e-10`.
    assert_eq!(
        super::f_max_mesa(f64::NAN.abs(), 1.0e-10).to_bits(),
        1.0e-10_f64.to_bits()
    );
    // `relax.o:0x662b`: `f_min_mesa(NaN, 1.0) == 1.0` when `timescale` is NaN.
    let lam_nan =
        crate::init::relax_comp::RelaxCompositionInterpolants::eval_lambda(
            1.0,
            f64::NAN,
            2,
            1,
            5,
        );
    assert_eq!(
        lam_nan.expect("no input check").to_bits(),
        1.0_f64.to_bits()
    );
    // Trailing blanks allowed; leading blanks rejected (`run_star_support.f90:2932-2935`).
    assert_eq!(
        crate::init::relax_comp::EntropyProfileSource::from_mesa_str("eosDT  ")
            .unwrap(),
        crate::init::relax_comp::EntropyProfileSource::EosDt
    );
    assert!(
        crate::init::relax_comp::EntropyProfileSource::from_mesa_str(" eosDT")
            .is_err()
    );
}

#[test]
fn test_relax_omega_guards_empty_and_short_omega_slices() {
    let mut model = load_zams_model(
        crate::controls::StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..crate::controls::StarControls::default()
        },
        crate::controls::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    model.omega.pop();
    let mut extras = DefaultStarExtras;
    let short_err = do_relax_uniform_omega(
        &mut model,
        RelaxOmegaKind::NewOmega,
        1.0,
        1,
        1.0,
        &mut extras,
    )
    .unwrap_err();
    assert!(short_err.to_string().contains("#1433"));

    // Empty `nz == 0` exits cleanly in `do_relax_uniform_omega` (`okay = .true.`),
    // while `RelaxOmega::check_model` errors instead of indexing `omega[0]`.
    model.nz = 0;
    model.omega.clear();
    do_relax_uniform_omega(
        &mut model,
        RelaxOmegaKind::NewOmega,
        1.0,
        1,
        1.0,
        &mut extras,
    )
    .expect("nz == 0 skips do_relax_uniform_omega cleanly");
    let mut hooks = RelaxOmega {
        kind: RelaxOmegaKind::NewOmega,
        target_value: 1.0,
        starting_omega: 0.0,
        starting_model_number: 0,
        num_steps_to_use: 1,
    };
    let check_err = hooks.check_model(&mut model).unwrap_err();
    assert!(check_err.to_string().contains("#1433"));
}
