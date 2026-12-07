// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke tests for the solver-lane routines (`linalg_m`, `diff_factory`,
//! `atmos_m`, transformation sets). Values are exactly representable
//! identities or shape and finiteness checks, not MESA references.

use spyres_gyre::ad::AdTrans;
use spyres_gyre::atmos::atmos_chi_c;
use spyres_gyre::diff::{diff_scheme, DiffScheme};
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::linalg::{
    diagonal, diagonal_matrix, identity_matrix, linear_solve_vec,
    outer_product_l, partition, permutation_matrix,
};
use spyres_gyre::nad::NadTrans;
use spyres_gyre::par::{ModePar, OscPar};
use spyres_gyre::rad::RadTrans;

#[test]
fn linalg_identity_diag_partition_roundtrip() {
    let i3 = identity_matrix(3);
    assert_eq!(diagonal(&i3, 3, 3), vec![1.0, 1.0, 1.0]);
    assert_eq!(diagonal_matrix(&[2.0_f64, 3.0]), vec![2.0, 0.0, 0.0, 3.0]);
    assert_eq!(permutation_matrix(&[1, 2, 3]), i3);
    let m = outer_product_l(&[true, false], &[true, true]);
    assert_eq!(m, vec![true, false, true, false]);
    let a: Vec<f64> = (0..6).map(f64::from).collect();
    let p = partition(&a, 2, 3, &[true, false], &[true, false, true]).unwrap();
    assert_eq!(p, vec![0.0, 4.0]);
}

#[test]
fn linear_solve_real_diagonal_system_is_exact() {
    let a = [2.0_f64, 0.0, 0.0, 4.0];
    let x = linear_solve_vec(2, &a, &[2.0, 8.0]).unwrap();
    assert_eq!(x, vec![1.0, 2.0]);
}

#[test]
fn linear_solve_complex_diagonal_system_is_exact() {
    // Equilibration scales by powers of nothing here: a diagonal system with
    // unit-modulus pivots solves exactly through ZGESVX.
    let a = [
        Cplx::new(2.0, 0.0),
        Cplx::new(0.0, 0.0),
        Cplx::new(0.0, 0.0),
        Cplx::new(0.0, 4.0),
    ];
    let b = [Cplx::new(2.0, 0.0), Cplx::new(-8.0, 0.0)];
    let x = linear_solve_vec(2, &a, &b).unwrap();
    assert_eq!(x[0].re.to_bits(), 1.0_f64.to_bits());
    assert_eq!(x[0].im, 0.0);
    assert_eq!(x[1].re, 0.0);
    assert_eq!(x[1].im, 2.0);
}

#[test]
fn diff_scheme_names_parse_and_reject_unknown() {
    assert!(matches!(diff_scheme("TRAPZ").unwrap(), DiffScheme::Trapz));
    assert!(matches!(
        diff_scheme("COLLOC_GL6").unwrap(),
        DiffScheme::Colloc(_)
    ));
    assert!(matches!(
        diff_scheme("MAGNUS_GL4").unwrap(),
        DiffScheme::Magnus(_)
    ));
    assert!(diff_scheme("BOGUS").is_err());
}

#[test]
fn transformation_sets_construct_for_ad_and_nad() {
    let md_p = ModePar::default();
    for vs in ["GYRE", "DZIEM", "JCD", "LAGP"] {
        let os_p = OscPar {
            variables_set: vs.into(),
            ..OscPar::default()
        };
        assert!(AdTrans::new(&md_p, &os_p).is_ok(), "ad {vs}");
        assert!(NadTrans::new(&md_p, &os_p).is_ok(), "nad {vs}");
        assert!(RadTrans::new(&os_p).is_ok(), "rad {vs}");
    }
    let os_p = OscPar {
        variables_set: "BOGUS".into(),
        ..OscPar::default()
    };
    assert!(NadTrans::new(&md_p, &os_p).is_err());
}

#[test]
fn atmos_chi_branches_are_finite_and_invalid_branch_aborts() {
    let omega = Cplx::new(2.0, 0.05);
    let lambda = Cplx::new(2.0, 0.0);
    for br in ["E_POS", "E_NEG", "F_POS", "F_NEG", "V_POS", "V_NEG"] {
        let chi = atmos_chi_c(5.0, 0.5, 1.0, 5.0 / 3.0, 1.0, omega, lambda, br)
            .unwrap();
        assert!(chi.re.is_finite() && chi.im.is_finite(), "{br}");
    }
    assert!(
        atmos_chi_c(5.0, 0.5, 1.0, 5.0 / 3.0, 1.0, omega, lambda, "X").is_err()
    );
}

#[test]
fn minval_maxval_follow_the_reference_object_for_nan_inf_and_empty() {
    use spyres_gyre::forum::{maxval, minval};
    let nan = f64::from_bits(0x7ff8_0000_0000_0000);
    // Regression snapshots of the semantics read from gyre_mesa_m.o.
    assert_eq!(minval(&[]).to_bits(), f64::MAX.to_bits());
    assert_eq!(maxval(&[]).to_bits(), (-f64::MAX).to_bits());
    assert_eq!(minval(&[nan, nan]).to_bits(), nan.to_bits());
    assert_eq!(maxval(&[nan]).to_bits(), nan.to_bits());
    assert_eq!(minval(&[nan, 3.0, nan, 2.0]).to_bits(), 2.0_f64.to_bits());
    assert_eq!(maxval(&[nan, 3.0, nan, 5.0]).to_bits(), 5.0_f64.to_bits());
    assert_eq!(minval(&[f64::INFINITY]).to_bits(), f64::INFINITY.to_bits());
    assert_eq!(
        maxval(&[f64::NEG_INFINITY]).to_bits(),
        f64::NEG_INFINITY.to_bits()
    );
}
