// SPDX-License-Identifier: GPL-3.0-only
//! Smoke tests for the TAR and tidal modules; structural checks only, not
//! oracles.

use spyres_math::Quad;

use crate::orbit_par_m::OrbitPar;
use crate::tar_eigen_m::{lambda, lambda_a, qsqrt, xi};
use crate::tar_fit_m::{lambda_norm_grav, lambda_norm_ross};
use crate::tidal_coeff_m::{hansen_x, orbit_quad};
use crate::GyreError;

#[test]
fn qsqrt_of_perfect_squares_is_exact() {
    for (a, r) in [(4.0, 2.0), (1.0, 1.0), (0.25, 0.5), (1.0e6, 1.0e3)] {
        assert_eq!(
            qsqrt(Quad::from_f64(a)).to_bits(),
            Quad::from_f64(r).to_bits()
        );
    }
}

#[test]
fn qsqrt_of_two_squares_back_within_one_ulp() {
    let r = qsqrt(Quad::from_f64(2.0));
    let back = r * r;
    let d = (back - Quad::from_f64(2.0)).abs();
    assert!(d.to_f64() < 1e-33);
}

#[test]
fn xi_counts_zero_for_prograde_and_positive_for_strong_retrograde() {
    assert_eq!(xi(1.0, 1, 4, true), 0);
    assert!(xi(100.0, -1, 4, true) > 0);
}

#[test]
fn lambda_zero_for_m0_k0_and_stevr_otherwise() {
    assert_eq!(lambda(1.0, 0, 0).unwrap().to_bits(), 0.0_f64.to_bits());
    // LAPACK and BISECT agree on the A-matrix eigenvalue to rounding.
    let a_l = lambda_a(1.0, 1, 1, 2, "LAPACK").expect("LA_STEVR");
    let a_b = lambda_a(1.0, 1, 1, 2, "BISECT").expect("bisection");
    assert!((a_l - a_b).abs() <= 1e-12 * a_b.abs());
    assert!(matches!(
        lambda_a(1.0, 1, 1, 2, "X"),
        Err(GyreError::Abort(_))
    ));
}

#[test]
fn norms_follow_upstream_branches() {
    assert_eq!(lambda_norm_grav(2.0, 1, 1).unwrap(), 4.0 + 6.0);
    assert!(lambda_norm_grav(2.0, 1, -1).is_err());
    assert_eq!(lambda_norm_ross(-2.0, 1, -1).unwrap(), 4.0);
    assert!(lambda_norm_ross(2.0, 1, -1).is_err());
}

#[test]
fn hansen_circular_orbit_is_kronecker() {
    let or_p = OrbitPar::default();
    assert_eq!(hansen_x(&or_p, -3, 2, 2).unwrap(), 1.0);
    assert_eq!(hansen_x(&or_p, -3, 2, 1).unwrap(), 0.0);
}

#[test]
fn orbit_quad_of_constant_is_two_pi_over_two_times_pi() {
    let pi = crate::math_m::MathConstants::init().pi;
    let v = orbit_quad(&|_, _, _| 1.0, 0.3, 1e-12, None, pi).unwrap();
    assert!((v - 2.0 * pi).abs() < 1e-9);
}
