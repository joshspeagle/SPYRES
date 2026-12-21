// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `init/relax.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::init::relax::apply_uniform_rotation;
use crate::init::zams::load_zams_model;

#[test]
fn test_apply_uniform_rotation_sets_need_to_setvars_and_zeroes_rotmix() {
    let mut model =
        load_zams_model(StarControls::default(), StarJobControls::default())
            .expect("1 Msun ZAMS");
    let nz = model.nz;

    // First call with default empty `RotMixArrays` resizes and zeroes all
    // 13 `rotmix` arrays and sets `need_to_setvars = true`.
    model.aux.need_to_setvars = false;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    apply_uniform_rotation(&mut model, 1.0e-5);
    assert!(model.aux.need_to_setvars);

    let rm = &model.aux.rotmix;
    for (name, arr) in [
        ("domega_dlnr", &rm.domega_dlnr),
        ("richardson_number", &rm.richardson_number),
        ("d_visc", &rm.d_visc),
        ("d_dsi", &rm.d_dsi),
        ("d_sh", &rm.d_sh),
        ("d_ssi", &rm.d_ssi),
        ("d_es", &rm.d_es),
        ("d_gsf", &rm.d_gsf),
        ("d_st", &rm.d_st),
        ("nu_st", &rm.nu_st),
        ("omega_shear", &rm.omega_shear),
        ("dynamo_b_r", &rm.dynamo_b_r),
        ("dynamo_b_phi", &rm.dynamo_b_phi),
    ] {
        assert_eq!(arr.len(), nz, "{name} len mismatch");
        assert!(arr.iter().all(|&v| v == 0.0), "{name} not zeroed");
    }

    // Second call clears pre-existing non-zero sentinels in the 13
    // `rotmix` arrays and 7 `am_*`/`d_mix_non_rotation` arrays, while
    // leaving `d_omega`, `grad_density`, `grad_temperature`, and
    // `d_mix_rotation` untouched (`hydro_rotation.f90:509-531`).
    model.aux.need_to_setvars = false;
    let aux = &mut model.aux;
    for arr in [
        &mut aux.am_nu_rot,
        &mut aux.am_nu_non_rot,
        &mut aux.am_nu_omega,
        &mut aux.am_nu_j,
        &mut aux.am_sig_omega,
        &mut aux.am_sig_j,
        &mut aux.mixing.d_mix_non_rotation,
        &mut aux.rotmix.domega_dlnr,
        &mut aux.rotmix.richardson_number,
        &mut aux.rotmix.d_visc,
        &mut aux.rotmix.d_dsi,
        &mut aux.rotmix.d_sh,
        &mut aux.rotmix.d_ssi,
        &mut aux.rotmix.d_es,
        &mut aux.rotmix.d_gsf,
        &mut aux.rotmix.d_st,
        &mut aux.rotmix.nu_st,
        &mut aux.rotmix.omega_shear,
        &mut aux.rotmix.dynamo_b_r,
        &mut aux.rotmix.dynamo_b_phi,
    ] {
        arr.fill(42.0);
    }
    aux.rotmix.d_omega = vec![1.25; nz];
    aux.rotmix.grad_density = vec![2.5; nz];
    aux.rotmix.grad_temperature = vec![3.75; nz];
    aux.rotmix.d_mix_rotation = vec![5.0; nz];

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    apply_uniform_rotation(&mut model, 2.0e-5);
    assert!(model.aux.need_to_setvars);

    let aux = &model.aux;
    for (name, arr) in [
        ("am_nu_rot", &aux.am_nu_rot),
        ("am_nu_non_rot", &aux.am_nu_non_rot),
        ("am_nu_omega", &aux.am_nu_omega),
        ("am_nu_j", &aux.am_nu_j),
        ("am_sig_omega", &aux.am_sig_omega),
        ("am_sig_j", &aux.am_sig_j),
        ("d_mix_non_rotation", &aux.mixing.d_mix_non_rotation),
        ("domega_dlnr", &aux.rotmix.domega_dlnr),
        ("richardson_number", &aux.rotmix.richardson_number),
        ("d_visc", &aux.rotmix.d_visc),
        ("d_dsi", &aux.rotmix.d_dsi),
        ("d_sh", &aux.rotmix.d_sh),
        ("d_ssi", &aux.rotmix.d_ssi),
        ("d_es", &aux.rotmix.d_es),
        ("d_gsf", &aux.rotmix.d_gsf),
        ("d_st", &aux.rotmix.d_st),
        ("nu_st", &aux.rotmix.nu_st),
        ("omega_shear", &aux.rotmix.omega_shear),
        ("dynamo_b_r", &aux.rotmix.dynamo_b_r),
        ("dynamo_b_phi", &aux.rotmix.dynamo_b_phi),
    ] {
        assert!(
            arr.iter().all(|&v| v == 0.0),
            "{name} sentinel was not zeroed"
        );
    }

    assert!(aux
        .rotmix
        .d_omega
        .iter()
        .all(|&v| v.to_bits() == 1.25_f64.to_bits()));
    assert!(aux
        .rotmix
        .grad_density
        .iter()
        .all(|&v| v.to_bits() == 2.5_f64.to_bits()));
    assert!(aux
        .rotmix
        .grad_temperature
        .iter()
        .all(|&v| v.to_bits() == 3.75_f64.to_bits()));
    assert!(aux
        .rotmix
        .d_mix_rotation
        .iter()
        .all(|&v| v.to_bits() == 5.0_f64.to_bits()));
}

#[test]
fn multiply_tolerances_scales_coeffs_and_truncates_max_model_number() {
    // `mesh_delta_coeff` and `time_delta_coeff` times the factor,
    // `max_model_number` divided by it twice and truncated to a default
    // integer (`star/job/run_star_support.f90:3664-3673`).
    use crate::init::run_star_support_extra::multiply_tolerances_with_factor;
    let mut m = crate::state::model::StarModel::new(
        1,
        vec![1, 2],
        crate::controls::StarJobControls::default(),
        crate::controls::StarControls::default(),
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mesh_delta_coeff = 1.5;
        ctl_mut.ts_stop.time_delta_coeff = 0.5;
        ctl_mut.max_model_number = Some(101);
    }).unwrap();
    multiply_tolerances_with_factor(&mut m, Some("2")).expect("factor");
    assert_eq!(m.controls.mesh_delta_coeff, 3.0);
    assert_eq!(m.controls.ts_stop.time_delta_coeff, 1.0);
    assert_eq!(m.controls.max_model_number, Some(25));
}

#[test]
fn multiply_tolerances_turns_no_limit_into_a_zero_limit_above_factor_one() {
    // The default `-1` becomes `-1/f/f`, which truncates to `0` for `f > 1`:
    // a limit, since `max_model_number >= 0` stops the run
    // (`star/private/do_one_utils.f90:798`).
    use crate::init::run_star_support_extra::multiply_tolerances_with_factor;
    let mut m = crate::state::model::StarModel::new(
        1,
        vec![1, 2],
        crate::controls::StarJobControls::default(),
        crate::controls::StarControls::default(),
    );
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_model_number = None;
    }).unwrap();
    multiply_tolerances_with_factor(&mut m, Some("2")).expect("factor");
    assert_eq!(m.controls.max_model_number, Some(0));
    let mut n = m.clone();
    n.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_model_number = None;
    }).unwrap();
    multiply_tolerances_with_factor(&mut n, Some("0.5")).expect("factor");
    assert_eq!(n.controls.max_model_number, None);
}

#[test]
fn multiply_tolerances_with_f64_scales_and_rejects_non_finite() {
    use crate::init::run_star_support_extra::multiply_tolerances_with_f64;
    let mut m = crate::state::model::StarModel::new(
        1,
        vec![1, 2],
        crate::controls::StarJobControls::default(),
        crate::controls::StarControls {
            mesh_delta_coeff: 1.5,
            max_model_number: Some(40),
            ..crate::controls::StarControls::default()
        },
    );
    multiply_tolerances_with_f64(&mut m, None).expect("None is no-op");
    assert_eq!(m.controls.mesh_delta_coeff, 1.5);
    assert_eq!(m.controls.max_model_number, Some(40));
    multiply_tolerances_with_f64(&mut m, Some(2.0)).expect("finite factor");
    assert_eq!(m.controls.mesh_delta_coeff, 3.0);
    assert_eq!(m.controls.max_model_number, Some(10));
    assert!(multiply_tolerances_with_f64(&mut m, Some(f64::NAN)).is_err());
    assert!(multiply_tolerances_with_f64(&mut m, Some(f64::INFINITY)).is_err());
}

/// A list-directed read starts on a new record, continues onto later records
/// while short, skips blank records and drops values left on its last record
/// (`star/job/run_star_support.f90:2810, 2827`).
#[test]
fn list_directed_read_spans_records_and_drops_leftovers() {
    use crate::init::relax_entropy::ListDirectedRecords;
    let mut r = ListDirectedRecords::new("2 3 extra\n\n0.1, 0.2\n0.3 0.4 9\n0.5\n");
    assert_eq!(r.read(2), Some(vec!["2", "3"]));
    assert_eq!(r.read(4), Some(vec!["0.1", "0.2", "0.3", "0.4"]));
    assert_eq!(r.read(1), Some(vec!["0.5"]));
    assert_eq!(r.read(1), None);
}
