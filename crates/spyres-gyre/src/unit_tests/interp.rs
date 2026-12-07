// SPDX-License-Identifier: GPL-3.0-only
//! Smoke tests for `interp.rs` and `lapack/gtsv.rs`: the routines run,
//! return finite values where upstream is finite, and have the right
//! shapes. They are not oracles: exact comparison against MESA's GYRE
//! comes from the replay oracles.

use crate::fcomplex::Cplx;
use crate::interp::{
    deriv, dphi_dt_, dpsi_dt_, CubicInterp, Interp, LinearInterp,
};
use crate::GyreError;

fn grid() -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..9).map(|i| 0.125 * f64::from(i)).collect();
    let f: Vec<f64> = x.iter().map(|&x| 1.0 + 2.0 * x + 0.5 * x * x).collect();
    (x, f)
}

#[test]
fn deriv_variants_return_one_finite_value_per_point() {
    let (x, f) = grid();
    for ty in ["SPLINE", "FINDIFF", "MONO"] {
        let d = deriv(&x, &f, ty, None, None).expect(ty);
        assert_eq!(d.len(), x.len());
        assert!(d.iter().all(|v| v.is_finite()), "{ty}");
    }
    assert!(matches!(
        deriv(&x, &f, "BOGUS", None, None),
        Err(GyreError::Abort(_))
    ));
}

#[test]
fn spline_derivative_of_a_quadratic_matches_it_in_the_interior() {
    let (x, f) = grid();
    let d = deriv(&x, &f, "SPLINE", Some(2.0), Some(3.0)).unwrap();
    for (xi, di) in x.iter().zip(&d) {
        assert!((di - (2.0 + xi)).abs() < 1.0e-12, "{xi}: {di}");
    }
}

#[test]
fn complex_spline_has_no_mono_case() {
    let (x, f) = grid();
    let fc: Vec<Cplx> = f.iter().map(|&v| Cplx::new(v, -v)).collect();
    let d = deriv(&x, &fc, "SPLINE", None, None).unwrap();
    assert_eq!(d.len(), x.len());
    assert!(d.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
    assert!(matches!(
        deriv(&x, &fc, "MONO", None, None),
        Err(GyreError::Abort(_))
    ));
}

#[test]
fn cubic_interp_evaluates_inside_and_rejects_outside() {
    let (x, f) = grid();
    let ci =
        CubicInterp::new_eval_derivs(&x, &f, "SPLINE", None, None).unwrap();
    assert_eq!(ci.get_x_min(), 0.0);
    assert_eq!(ci.get_x_max(), 1.0);
    let v = ci.eval_f(0.3).unwrap();
    assert!((v - (1.0 + 0.6 + 0.045)).abs() < 1.0e-3);
    assert!(ci.eval_df_dx(0.3).unwrap().is_finite());
    assert!(matches!(ci.eval_f(1.5), Err(GyreError::Assert(_))));
    assert!(CubicInterp::new(&[0.0, 0.0], &[1.0, 1.0], &[0.0, 0.0]).is_err());
}

#[test]
fn linear_interp_is_exact_on_a_line_and_flags_unset_j() {
    let x = [0.0, 0.5, 1.0];
    let f = [1.0, 2.0, 3.0];
    let li = LinearInterp::new(&x, &f).unwrap();
    assert_eq!(li.eval_f(0.25).unwrap(), 1.5);
    assert_eq!(li.eval_df_dx(0.0).unwrap(), 2.0);
    assert_eq!(li.eval_df_dx(1.0).unwrap(), 2.0);
    // linear_interp_m.fypp:257 reads an unset `j` for interior points.
    assert!(matches!(li.eval_df_dx(0.25), Err(GyreError::Abort(_))));
}

#[test]
fn hermite_basis_derivatives_follow_the_select_case() {
    assert_eq!(dphi_dt_(0.5, 3).unwrap(), -12.0);
    assert_eq!(dphi_dt_(0.5, 5).unwrap(), 0.0);
    assert_eq!(dpsi_dt_(0.5, 3).unwrap(), 6.0);
    assert!(dphi_dt_(0.5, -2).is_err());
    assert!(dpsi_dt_(0.5, -2).is_err());
}
