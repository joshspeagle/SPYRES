// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `StarModel::set_xqs` delegation to `state::star_utils_mesh::set_xqs`
//! (`star/private/star_utils.f90:755-776`).

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::state::model::StarModel;

fn model_with_dq(dq: &[f64]) -> StarModel {
    let mut model = StarModel::new(
        dq.len(),
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dq.copy_from_slice(dq);
    model
}

#[test]
fn star_model_set_xqs_normal_mesh_uses_one_minus_center_dq() {
    let mut model = model_with_dq(&[0.25, 0.25, 0.375]);
    model.set_xqs().expect("normal mesh set_xqs");
    let got: Vec<u64> = model.xq.iter().copied().map(f64::to_bits).collect();
    assert_eq!(
        got,
        vec![0.0_f64.to_bits(), 0.25_f64.to_bits(), 0.625_f64.to_bits()],
    );
}

#[test]
fn star_model_set_xqs_oversized_center_dq_adjusts_center_cell() {
    let mut model = model_with_dq(&[0.25, 0.25, 0.875]);
    model
        .set_xqs()
        .expect("oversized center dq adjusts cleanly");
    let got_xq: Vec<u64> = model.xq.iter().copied().map(f64::to_bits).collect();
    let got_dq: Vec<u64> = model.dq.iter().copied().map(f64::to_bits).collect();
    assert_eq!(
        (got_xq, got_dq),
        (
            vec![0.0_f64.to_bits(), 0.25_f64.to_bits(), 0.5_f64.to_bits()],
            vec![0.25_f64.to_bits(), 0.25_f64.to_bits(), 0.5_f64.to_bits()],
        ),
    );
}

#[test]
fn star_model_set_xqs_zero_corrected_center_dq_returns_error() {
    let mut model = model_with_dq(&[0.5, 0.5, 0.75]);
    let err = model.set_xqs().expect_err("dq(nz) == 0 must error");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn star_model_set_xqs_negative_corrected_center_dq_returns_error() {
    let mut model = model_with_dq(&[0.75, 0.5, 0.75]);
    let err = model.set_xqs().expect_err("dq(nz) < 0 must error");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn star_model_set_xqs_empty_mesh_returns_error() {
    let mut model = model_with_dq(&[]);
    let err = model.set_xqs().expect_err("nz == 0 must error");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn star_model_set_xqs_single_zone_returns_error() {
    let mut model = model_with_dq(&[1.0]);
    let err = model.set_xqs().expect_err("nz == 1 must error");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn star_model_set_xqs_short_xq_returns_error() {
    let mut model = model_with_dq(&[0.25, 0.25, 0.5]);
    model.xq.pop();
    let err = model.set_xqs().expect_err("short xq must error");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
}

#[test]
fn star_model_mesh_sync_sets_one_minus_center_dq() {
    let mut model = model_with_dq(&[0.25, 0.25, 0.375]);
    model.mstar = 1.0;
    model.xmstar = 1.0;
    model.r = vec![3.0e10, 2.0e10, 1.0e10];
    model.ln_r = model.r.iter().copied().map(spyres_math::log).collect();
    model.cgrav = vec![1.0; 3];
    model.sync_mesh_and_pack().expect("sync_mesh_and_pack");
    let got: Vec<u64> = model.xq.iter().copied().map(f64::to_bits).collect();
    assert_eq!(
        got,
        vec![0.0_f64.to_bits(), 0.25_f64.to_bits(), 0.625_f64.to_bits()],
    );
}
