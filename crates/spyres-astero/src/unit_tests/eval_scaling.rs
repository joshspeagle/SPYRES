// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `eval_delta_pg_traditional` and `eval_delta_pg_bildsten2012`
//! (`star/private/star_utils.f90:919-1021`).

use spyres_const::PI;
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::io::report::{
    csound_face_at, get_delta_pg_bildsten2012, get_delta_pg_traditional,
};
use spyres_star::state::model::StarModel;

use crate::eval::scaling::{
    eval_delta_pg_bildsten2012, eval_delta_pg_traditional,
};

fn build_report_test_model() -> StarModel {
    let mut model = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = true;
    }).unwrap();
    model.dq = vec![0.1, 0.2, 0.3, 0.4];
    model.r = vec![4.0e10, 3.0e10, 2.0e10, 1.0e10];
    model.rmid = vec![3.5e10, 2.5e10, 1.5e10, 0.5e10];
    model.brunt_n2 = vec![1.0e-5, 4.0e-6, -1.0e-6, 9.0e-6];
    model.csound = vec![1.2e7, 1.8e7, 2.4e7, 3.1e7];
    model
}

#[test]
fn eval_delta_pg_traditional_sub_unit_radius_avoids_clamping() {
    let r = [0.8, 0.4, 0.2];
    let r_mid = [0.6, 0.3, 0.1];
    let brunt_n2 = [0.0, 4.0e-6, 0.0];
    let got = eval_delta_pg_traditional(&r, &r_mid, &brunt_n2);
    let expected_int = 4.0e-6_f64.sqrt() * (0.6 - 0.3) / 0.4;
    let expected = 2.0_f64.sqrt() * PI * PI / expected_int;
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_traditional_negative_dr_preserves_sign() {
    let r = [3.0e10, 2.0e10];
    let r_mid = [1.0e10, 2.0e10];
    let brunt_n2 = [0.0, 4.0e-6];
    let got = eval_delta_pg_traditional(&r, &r_mid, &brunt_n2);
    let expected_int = 4.0e-6_f64.sqrt() * (1.0e10 - 2.0e10) / 2.0e10;
    let expected = 2.0_f64.sqrt() * PI * PI / expected_int;
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_traditional_nan_integral_returns_zero() {
    let r = [2.0e10, 0.0];
    let r_mid = [1.0e10, 1.0e10];
    let brunt_n2 = [0.0, 1.0e-6];
    let got = eval_delta_pg_traditional(&r, &r_mid, &brunt_n2);
    assert_eq!(got.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn eval_delta_pg_traditional_matches_star_report_bitwise() {
    let model = build_report_test_model();
    let got = eval_delta_pg_traditional(
        &model.r,
        &model.rmid,
        &model.brunt_n2,
    );
    let expected = get_delta_pg_traditional(&model);
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_bildsten2012_zero_mode_freq_integrates_radiative_zones() {
    let r = [3.5e10, 2.5e10, 1.5e10];
    let r_mid = [3.0e10, 2.0e10, 1.0e10];
    let brunt_n2 = [1.0e-5, 4.0e-6, 1.0e-6];
    let csound_face = [1.0e7, 1.0e7, 1.0e7];
    let got = eval_delta_pg_bildsten2012(
        &r,
        &r_mid,
        &brunt_n2,
        &csound_face,
        0.0,
    );
    let expected_int = 4.0e-6_f64.sqrt() * (3.0e10 - 2.0e10) / 2.5e10
        + 1.0e-6_f64.sqrt() * (2.0e10 - 1.0e10) / 1.5e10;
    let expected = 2.0_f64.sqrt() * PI * PI / expected_int;
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_bildsten2012_post_cavity_acoustic_zone_is_skipped() {
    let r = [3.0e10, 2.0e10, 1.5e10, 0.5e10];
    let r_mid = [2.5e10, 1.75e10, 0.75e10, 0.25e10];
    let brunt_n2 = [0.0, 1.0e-6, 1.0e-5, 1.0e-6];
    let csound_face = [1.0e7, 1.0e7, 5.0e6, 1.0e7];
    let got = eval_delta_pg_bildsten2012(
        &r,
        &r_mid,
        &brunt_n2,
        &csound_face,
        100.0,
    );
    let int_k1 = 1.0e-6_f64.sqrt() * (2.5e10 - 1.75e10) / 2.0e10;
    let int_k3 = 1.0e-6_f64.sqrt() * (0.75e10 - 0.25e10) / 0.5e10;
    let expected = 2.0_f64.sqrt() * PI * PI / (int_k1 + int_k3);
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_bildsten2012_matches_star_report_bitwise() {
    let model = build_report_test_model();
    let cs_face: Vec<f64> =
        (0..model.nz).map(|k| csound_face_at(&model, k)).collect();
    let nu_uhz = 123.456;
    let got = eval_delta_pg_bildsten2012(
        &model.r,
        &model.rmid,
        &model.brunt_n2,
        &cs_face,
        nu_uhz,
    );
    let expected = get_delta_pg_bildsten2012(&model, nu_uhz);
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_bildsten2012_decay_truncation_stops_after_limit() {
    let r = [3.5e10, 2.5e10, 1.5e10, 0.5e10];
    let r_mid = [3.0e10, 2.0e10, 1.0e10, 0.25e10];
    let brunt_n2 = [0.0, 4.0e-6, -1.0e-6, 4.0e-6];
    let csound_face = [2.0e7, 2.0e7, 2.0e7, 2.0e7];
    let got = eval_delta_pg_bildsten2012(
        &r,
        &r_mid,
        &brunt_n2,
        &csound_face,
        100.0,
    );
    let expected_int = 4.0e-6_f64.sqrt() * (3.0e10 - 2.0e10) / 2.5e10;
    let expected = 2.0_f64.sqrt() * PI * PI / expected_int;
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_bildsten2012_sub_unit_csound_avoids_clamping() {
    let r = [0.8, 0.4, 0.2, 0.1];
    let r_mid = [0.6, 0.3, 0.2, 0.1];
    let brunt_n2 = [0.0, 1.0e-4, 0.0, 1.0e-4];
    let csound_face = [0.5, 0.5, 0.5, 0.5];
    let got = eval_delta_pg_bildsten2012(
        &r,
        &r_mid,
        &brunt_n2,
        &csound_face,
        100.0,
    );
    let expected_int = 1.0e-4_f64.sqrt() * (0.6 - 0.3) / 0.4;
    let expected = 2.0_f64.sqrt() * PI * PI / expected_int;
    assert_eq!(got.to_bits(), expected.to_bits());
}

#[test]
fn eval_delta_pg_bildsten2012_nan_integral_returns_zero() {
    let r = [2.0e10, 0.0];
    let r_mid = [1.0e10, 1.0e10];
    let brunt_n2 = [0.0, 1.0e-6];
    let csound_face = [1.0e7, 1.0e7];
    let got = eval_delta_pg_bildsten2012(
        &r,
        &r_mid,
        &brunt_n2,
        &csound_face,
        100.0,
    );
    assert_eq!(got.to_bits(), 0.0_f64.to_bits());
}
