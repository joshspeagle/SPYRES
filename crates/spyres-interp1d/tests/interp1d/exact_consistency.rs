// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke checks of `spyres_interp1d::exact` routines that the MESA
//! `test_output` rows do not reach (`m3` with `average` and `super_bee`,
//! the uniform-grid builders, the multi-table evaluators), against the
//! guarded builders of this crate on valid inputs, which `test_output`
//! validates, and against internal identities. These are not oracles.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use spyres_interp1d::exact::lib_api::{
    interp2_values_and_slopes, interp3_values_and_slopes, interp_m3,
    interp_m3_on_uniform_grid, interp_pm_on_uniform_grid,
    interp_values_and_slopes, interp_weights_lp3, interp_weights_lp4,
};
use spyres_interp1d::exact::misc::{median, minmod, minmod4};
use spyres_interp1d::exact::{AVERAGE, QUARTIC, SUPER_BEE};
use spyres_interp1d::{interp_m3a, interp_m3b, interp_m3q};

fn data(n: usize) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n)
        .map(|i| 0.1 * (i as f64) + 0.01 * ((i * i) % 7) as f64)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&x| spyres_math::sin(3.0 * x) + 0.2 * x)
        .collect();
    (x, y)
}

fn flat(y: &[f64]) -> Vec<f64> {
    let mut f1 = vec![0.0; 4 * y.len()];
    for (k, &v) in y.iter().enumerate() {
        f1[4 * k] = v;
    }
    f1
}

#[test]
fn m3_limiters_match_guarded_builders_on_valid_grids() {
    let (x, y) = data(40);
    for (which, old) in [
        (AVERAGE, interp_m3a as fn(&[f64], &[f64]) -> _),
        (QUARTIC, interp_m3q),
        (SUPER_BEE, interp_m3b),
    ] {
        let want = old(&x, &y).unwrap();
        let mut f1 = flat(&y);
        let mut w = vec![0.0; 14 * x.len()];
        assert_eq!(interp_m3(&x, x.len(), &mut f1, which, 14, &mut w, "t"), 0);
        for (k, c) in want.iter().enumerate() {
            for (i, &v) in c.iter().enumerate() {
                assert_eq!(
                    f1[4 * k + i].to_bits(),
                    v.to_bits(),
                    "which {which} k {k} i {i}"
                );
            }
        }
    }
}

#[test]
fn uniform_grid_builders_agree_with_general_builders_to_rounding() {
    let n = 30;
    let dx = 0.25;
    let x: Vec<f64> = (0..n).map(|i| dx * (i as f64)).collect();
    let y: Vec<f64> = x.iter().map(|&x| spyres_math::sin(x)).collect();
    let mut a = flat(&y);
    let mut b = flat(&y);
    let mut w = vec![0.0; 14 * n];
    assert_eq!(
        interp_m3_on_uniform_grid(dx, n, &mut a, QUARTIC, 14, &mut w, "u"),
        0
    );
    assert_eq!(interp_m3(&x, n, &mut b, QUARTIC, 14, &mut w, "g"), 0);
    for k in 0..n - 1 {
        assert!((a[4 * k + 1] - b[4 * k + 1]).abs() < 1e-12, "slope at {k}");
    }
    let mut c = flat(&y);
    assert_eq!(interp_pm_on_uniform_grid(dx, n, &mut c, 3, &mut w, "u"), 0);
    assert!(c.iter().all(|v| v.is_finite()));
}

#[test]
fn multi_table_evaluators_equal_repeated_single_table_calls() {
    let (x, y) = data(25);
    let z: Vec<f64> = y.iter().map(|v| v * v).collect();
    let (mut f_y, mut f_z) = (flat(&y), flat(&z));
    let mut w = vec![0.0; 14 * x.len()];
    interp_m3(&x, x.len(), &mut f_y, QUARTIC, 14, &mut w, "y");
    interp_m3(&x, x.len(), &mut f_z, QUARTIC, 14, &mut w, "z");
    let q: Vec<f64> = (0..9).map(|k| 0.03 + 0.27 * f64::from(k)).collect();
    let (mut v1, mut s1) = (vec![0.0; 9], vec![0.0; 9]);
    let (mut v2, mut s2) = (vec![0.0; 9], vec![0.0; 9]);
    interp_values_and_slopes(&x, x.len(), &f_y, 9, &q, &mut v1, &mut s1);
    interp_values_and_slopes(&x, x.len(), &f_z, 9, &q, &mut v2, &mut s2);
    let mut out: Vec<Vec<f64>> = vec![vec![0.0; 9]; 4];
    let [a, b, c, d] = &mut out[..] else {
        unreachable!()
    };
    interp2_values_and_slopes(&x, x.len(), [&f_y, &f_z], 9, &q, [a, b, c, d]);
    assert_eq!(out[0], v1);
    assert_eq!(out[1], s1);
    assert_eq!(out[2], v2);
    assert_eq!(out[3], s2);
    let mut o3: Vec<Vec<f64>> = vec![vec![0.0; 9]; 6];
    let [a, b, c, d, e, f] = &mut o3[..] else {
        unreachable!()
    };
    interp3_values_and_slopes(
        &x,
        x.len(),
        [&f_y, &f_z, &f_y],
        9,
        &q,
        [a, b, c, d, e, f],
    );
    assert_eq!(o3[4], v1);
    assert_eq!(o3[5], s1);
}

#[test]
fn array_limiters_and_lagrange_weights_have_their_identities() {
    let a = [1.0, -2.0, 3.0, 0.5];
    let b = [2.0, 1.0, 4.0, -0.5];
    let c = [0.5, -3.0, 1.0, 2.0];
    let mut z = [0.0; 4];
    minmod(&mut z, 4, &a, &b);
    assert_eq!(z, [1.0, 0.0, 3.0, 0.0]);
    let mut z4 = [0.0; 4];
    minmod4(&mut z4, 4, &a, &b, &c, &a);
    assert_eq!(z4[0], 0.5);
    let mut m = [0.0; 4];
    median(&mut m, 4, &a, &b, &c);
    assert_eq!(m[0], 1.0);
    let w3 = interp_weights_lp3(0.3, 0.0, 0.5, 1.0);
    assert!((w3.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    let w4 = interp_weights_lp4(0.3, 0.0, 0.5, 1.0, 2.0);
    assert!((w4.iter().sum::<f64>() - 1.0).abs() < 1e-15);
}
