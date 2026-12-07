// SPDX-License-Identifier: GPL-3.0-only
//! Smoke tests for the model files of `model.rs`: versioned MESA data,
//! `evol_model_t` accessors and the `model_util_m` helpers.

use std::fmt::Write;

use crate::constants::GyreConstants;
use crate::model::{
    idx, model_coeff_i, model_coeff_name, model_dcoeff_i, model_dcoeff_name,
    read_mesa_model, snap_points, EvolModel,
};
use crate::par::ModelPar;
use crate::GyreError;

/// A smooth 18/19-column point array with `n` points.
fn rows(n: usize, n_cols: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let global = vec![1.989e33, 6.957e10, 3.828e33];
    let mut out = Vec::new();
    for j in 0..n {
        let x = 0.02
            + 0.98 * f64::from(u32::try_from(j).unwrap())
                / f64::from(u32::try_from(n - 1).unwrap());
        let f = 1.0 - 0.9 * x * x;
        let mut row = vec![
            global[1] * x,
            global[0] * x * x * x,
            global[2] * x * x * x,
            1.0e15 * f,
            1.0e7 * f,
            1.4 * f,
            0.3,
            1.0e-6 * x * x,
            5.0 / 3.0,
            0.4,
            1.0,
            1.0,
            -3.5,
            1.0,
            1.0e-3,
            4.0e-3,
            1.0e-3,
            0.0,
        ];
        if n_cols == 19 {
            row.push(0.0);
        }
        out.push(row);
    }
    (global, out)
}

#[test]
fn every_mesa_data_version_builds_a_model_with_finite_coefficients() {
    let k = GyreConstants::new();
    for (version, n_cols) in
        [(1, 18), (19, 18), (100, 18), (101, 18), (120, 19)]
    {
        let (global, pd) = rows(30, n_cols);
        let ml = EvolModel::from_mesa(
            &ModelPar::default(),
            &global,
            &pd,
            version,
            &k,
        )
        .unwrap_or_else(|e| panic!("version {version}: {e}"));
        let pt = ml.gr.pt[10];
        for i in [idx::V_2, idx::U, idx::C_1, idx::C_EGV, idx::OMEGA_ROT] {
            assert!(ml.coeff(i, pt).unwrap().is_finite(), "{version} {i}");
        }
        assert!(ml.m_r(pt).unwrap().is_finite());
        assert!(ml.p(pt, &k).unwrap().is_finite());
        assert!(ml.rho(pt, &k).unwrap().is_finite());
        assert!(ml.t(pt, &k).unwrap().is_finite());
        assert_eq!(ml.grid().n(), ml.gr.n());
    }
}

#[test]
fn wrong_column_count_and_unknown_version_are_explicit_errors() {
    let k = GyreConstants::new();
    let (global, pd) = rows(10, 18);
    assert!(matches!(
        EvolModel::from_mesa(&ModelPar::default(), &global, &pd, 120, &k),
        Err(GyreError::Assert(_))
    ));
    assert!(matches!(
        EvolModel::from_mesa(&ModelPar::default(), &global, &pd, 7, &k),
        Err(GyreError::Abort(_))
    ));
}

#[test]
fn linear_interpolation_and_repair_as_commit_without_unported_errors() {
    let k = GyreConstants::new();
    let (global, pd) = rows(30, 18);
    let ml_p = ModelPar {
        interp_type: "LINEAR".into(),
        deriv_type: "SPLINE".into(),
        repair_as: true,
        ..ModelPar::default()
    };
    let ml = EvolModel::from_mesa(&ml_p, &global, &pd, 101, &k).unwrap();
    assert!(ml.coeff(idx::V_2, ml.gr.pt[5]).unwrap().is_finite());
    assert!(ml.delta_p(0.0, 1.0).unwrap().is_finite());
    assert!(ml.delta_g(0.0, 1.0, 2.0).unwrap().is_finite());
    let bad = ModelPar {
        interp_type: "BOGUS".into(),
        ..ModelPar::default()
    };
    assert!(EvolModel::from_mesa(&bad, &global, &pd, 101, &k).is_err());
}

#[test]
fn read_mesa_model_parses_a_version_101_file() {
    let k = GyreConstants::new();
    let (global, pd) = rows(12, 18);
    let mut text = format!(
        "{} {:e} {:e} {:e} 101\n",
        pd.len(),
        global[0],
        global[1],
        global[2]
    );
    for (j, row) in pd.iter().enumerate() {
        write!(text, "{}", j + 1).unwrap();
        for v in row {
            write!(text, " {v:e}").unwrap();
        }
        text.push('\n');
    }
    let ml = read_mesa_model(&ModelPar::default(), &text, &k).unwrap();
    assert!(ml.is_defined(idx::V_2));
    assert!(matches!(
        read_mesa_model(&ModelPar::default(), "1 1 1 1 55\n", &k),
        Err(GyreError::Abort(_))
    ));
}

#[test]
fn snap_points_snaps_central_and_close_points() {
    let mut x = [1.0e-9, 0.5, 0.5 + 1.0e-9, 1.0];
    let mut m = [1.0, 2.0, 3.0, 4.0];
    snap_points(1.0e-6, &mut x, Some(&mut m)).unwrap();
    assert_eq!(x[0], 0.0);
    assert_eq!(m[0], 0.0);
    assert_eq!(x[1], x[2]);
    assert_eq!(m[1], m[2]);
    let mut y = [1.0e-9, 1.0];
    snap_points(1.0e-6, &mut y, None).unwrap();
    assert_eq!(y[0], 0.0);
}

#[test]
fn coefficient_names_and_indices_round_trip_where_upstream_has_a_case() {
    for i in 1..=idx::LAST {
        match model_coeff_name(i) {
            Ok(name) => {
                assert_eq!(model_coeff_i(name).unwrap(), i);
                assert_eq!(model_dcoeff_name(i).unwrap(), format!("d{name}"));
                assert_eq!(model_dcoeff_i(&format!("d{name}")).unwrap(), i);
            }
            // `ups_T` and `c_lum` have no case upstream.
            Err(_) => assert!(i == idx::UPS_T || i == idx::C_LUM),
        }
    }
    assert_eq!(model_dcoeff_i("V_2").unwrap(), 0);
    assert!(model_coeff_i("bogus").is_err());
}
