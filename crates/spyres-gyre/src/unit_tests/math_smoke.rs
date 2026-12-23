// SPDX-License-Identifier: GPL-3.0-only
//! Smoke tests for the `math/` and `forum/` ports: each routine runs on a
//! problem with a known answer and returns finite values of the right
//! shape. They are not parity oracles; exactness is checked against MESA
//! output elsewhere.

use crate::cheb_fit_m::ChebFit;
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::forum::{
    locate, locate_uniform, sort_indices, unique_indices, FStr,
};
use crate::integ::{integral_c, integrate_c};
use crate::math_m::{pow_cc, pow_cr, MathConstants};
use crate::minim_m::solve_minim;
use crate::par::NumPar;
use crate::root_m::{
    expand_bracket_complex, expand_bracket_real, narrow_bracket_complex,
    solve_root_complex, solve_root_real, RootOpts,
};
use crate::search::Stat;
use crate::special_m::{double_factorial, factorial, legendre_p, spherical_y};

fn nm_p() -> NumPar {
    NumPar::default()
}

#[test]
fn solve_root_real_finds_sqrt2_in_f64_and_extended_arithmetic() {
    let mut f = |x: f64| Ok((x * x - 2.0, Stat::Ok));
    let r = solve_root_real(
        &mut f,
        1.0,
        2.0,
        1e-12,
        &nm_p(),
        RootOpts::default(),
        None,
        None,
    )
    .unwrap();
    assert_eq!(r.stat, Stat::Ok);
    assert!((r.x_root.unwrap() - 2.0_f64.sqrt()).abs() < 1e-10);
    assert!(r.n_iter.unwrap() > 0);

    let two = ExtR::from_real(2.0);
    let mut fx = |x: ExtR| Ok((x * x - two, Stat::Ok));
    let rx = solve_root_real(
        &mut fx,
        ExtR::from_real(1.0),
        ExtR::from_real(2.0),
        ExtR::from_real(1e-12),
        &nm_p(),
        RootOpts::default(),
        None,
        None,
    )
    .unwrap();
    assert!((rx.x_root.unwrap().to_real() - 2.0_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn solve_root_real_reports_iteration_limit_and_unbracketed_root() {
    let mut f = |x: f64| Ok((x * x - 2.0, Stat::Ok));
    let opts = RootOpts {
        n_iter_max: Some(1),
        relative_tol: Some(true),
    };
    let r = solve_root_real(&mut f, 1.0, 2.0, 1e-12, &nm_p(), opts, None, None)
        .unwrap();
    assert_eq!(r.stat, Stat::IterMax);
    let mut g = |x: f64| Ok((x * x + 1.0, Stat::Ok));
    assert!(solve_root_real(
        &mut g,
        1.0,
        2.0,
        1e-12,
        &nm_p(),
        RootOpts::default(),
        None,
        None
    )
    .is_err());
}

#[test]
fn solve_root_complex_secant_and_ridders_converge_for_both_types() {
    for solver in ["SECANT", "RIDDERS"] {
        let mut p = nm_p();
        p.c_root_solver = solver.to_string();
        let mut f = |z: Cplx| Ok((z * z - Cplx::new(4.0, 0.0), Stat::Ok));
        let r = solve_root_complex(
            &mut f,
            Cplx::new(1.5, 0.1),
            Cplx::new(2.5, -0.1),
            1e-12,
            &p,
            RootOpts::default(),
            None,
            None,
        )
        .unwrap();
        let z = r.x_root.unwrap();
        assert_eq!(r.stat, Stat::Ok);
        assert!((z.re - 2.0).abs() < 1e-8 && z.im.abs() < 1e-8, "{z:?}");

        let four = ExtC::from_real(4.0);
        let mut fx = |z: ExtC| Ok((z * z - four, Stat::Ok));
        let rx = solve_root_complex(
            &mut fx,
            ExtC::from_cplx(Cplx::new(1.5, 0.1)),
            ExtC::from_cplx(Cplx::new(2.5, -0.1)),
            ExtR::from_real(1e-12),
            &p,
            RootOpts::default(),
            None,
            None,
        )
        .unwrap();
        let zx = rx.x_root.unwrap().to_cplx();
        assert!((zx.re - 2.0).abs() < 1e-8, "{zx:?}");
    }
}

#[test]
fn narrow_bracket_complex_rejects_unknown_solver() {
    let mut p = nm_p();
    p.c_root_solver = "BOGUS".to_string();
    let mut f = |z: Cplx| Ok((z, Stat::Ok));
    let (mut a, mut b) = (Cplx::new(1.0, 0.0), Cplx::new(2.0, 0.0));
    assert!(narrow_bracket_complex(
        &mut f,
        &mut a,
        &mut b,
        1e-12,
        &p,
        RootOpts::default(),
        &mut None,
        &mut None
    )
    .is_err());
}

#[test]
fn expand_bracket_real_and_complex_move_until_the_condition_holds() {
    let g = MathConstants::init().golden_r;
    let mut f = |x: f64| Ok((x - 10.0, Stat::Ok));
    let (mut a, mut b) = (0.0, 1.0);
    let (stat, fab) =
        expand_bracket_real(&mut f, &mut a, &mut b, g, None, None).unwrap();
    assert_eq!(stat, Stat::Ok);
    let (fa, fb) = fab.unwrap();
    assert!(fa * fb < 0.0);
    assert!(a < 10.0 && b > 10.0 || a > 10.0 && b < 10.0);

    let mut fc = |z: Cplx| Ok((z, Stat::Ok));
    let (mut za, mut zb) = (Cplx::new(0.0, 0.0), Cplx::new(1e-30, 0.0));
    let (stat, fab) = expand_bracket_complex(
        &mut fc, &mut za, &mut zb, 1e-3, g, None, None, None,
    )
    .unwrap();
    assert_eq!(stat, Stat::Ok);
    assert!(fab.is_some());
}

#[test]
fn solve_minim_finds_parabola_minimum_in_both_real_types() {
    let g = MathConstants::init().golden_r;
    let mut f = |x: f64| Ok(((x - 0.3) * (x - 0.3), Stat::Ok));
    let r = solve_minim(
        &mut f,
        [0.0, 0.2, 1.0],
        1e-10,
        &nm_p(),
        g,
        RootOpts::default(),
        [None, None, None],
    )
    .unwrap();
    assert_eq!(r.stat, Stat::Ok);
    assert!((r.x_minim.unwrap() - 0.3).abs() < 1e-6);

    let c = ExtR::from_real(0.3);
    let mut fx = |x: ExtR| Ok(((x - c) * (x - c), Stat::Ok));
    let rx = solve_minim(
        &mut fx,
        [
            ExtR::from_real(0.0),
            ExtR::from_real(0.2),
            ExtR::from_real(1.0),
        ],
        ExtR::from_real(1e-10),
        &nm_p(),
        g,
        RootOpts::default(),
        [None, None, None],
    )
    .unwrap();
    assert!((rx.x_minim.unwrap().to_real() - 0.3).abs() < 1e-6);
}

#[test]
fn special_functions_match_closed_forms() {
    assert_eq!(factorial(0).unwrap(), 1.0);
    assert_eq!(factorial(5).unwrap(), 120.0);
    assert_eq!(double_factorial(0).unwrap(), 1.0);
    assert_eq!(double_factorial(6).unwrap(), 48.0);
    assert_eq!(double_factorial(5).unwrap(), 15.0);
    let x = 0.3_f64;
    let p20 = legendre_p(2, 0, x).unwrap();
    assert!((p20 - 0.5 * (3.0 * x * x - 1.0)).abs() < 1e-14);
    let p21 = legendre_p(2, 1, x).unwrap();
    assert!((p21 + 3.0 * x * (1.0 - x * x).sqrt()).abs() < 1e-14);
    assert_eq!(legendre_p(1, 2, x).unwrap(), 0.0);
    assert!(legendre_p(1, 0, 2.0).is_err());
    let pi = MathConstants::init().pi;
    let y00 = spherical_y(0, 0, 0.7, 0.2, pi).unwrap();
    assert!((y00.re - 1.0 / (4.0 * pi).sqrt()).abs() < 1e-14);
    assert!(y00.im.abs() < 1e-15);
}

#[test]
fn cheb_fit_reproduces_a_smooth_function_for_real_and_complex_arguments() {
    let pi = MathConstants::init().pi;
    let cb = ChebFit::from_func(-1.0, 1.0, 16, spyres_math::exp, pi);
    assert_eq!(cb.u.len(), 17);
    assert_eq!(cb.c.len(), 17);
    assert!((cb.eval_r(0.3) - spyres_math::exp(0.3)).abs() < 1e-12);
    assert_eq!(cb.eval_r(1.0), cb.f[16]);
    assert_eq!(cb.eval_r(-1.0), cb.f[0]);
    let z = cb.eval_c(Cplx::new(0.3, 0.0));
    assert!((z.re - spyres_math::exp(0.3)).abs() < 1e-12);
    let tol = ChebFit::from_tol(-1.0, 1.0, 1e-10, spyres_math::exp, pi);
    assert!(tol.n >= 0 && tol.n < 16 * 4);
    assert!((tol.eval_r(-0.7) - spyres_math::exp(-0.7)).abs() < 1e-8);
    let back = ChebFit::from_coeffs(-1.0, 1.0, &cb.c, Some(&cb.u), pi);
    assert!((back.f[3] - cb.f[3]).abs() < 1e-12);
}

#[test]
fn complex_trapezoid_integrals_and_pow_are_finite_and_consistent() {
    let n: usize = 101;
    let x: Vec<f64> = (0..101).map(|i| f64::from(i) / 100.0).collect();
    let y: Vec<Cplx> = x.iter().map(|&v| Cplx::new(v, 2.0 * v)).collect();
    let s = integrate_c(&x, &y, None);
    assert!((s.re - 0.5).abs() < 1e-3 && (s.im - 1.0).abs() < 2e-3);
    let run = integral_c(&x, &y);
    assert_eq!(run.len(), n);
    assert_eq!(run[0], Cplx::new(0.0, 0.0));
    assert_eq!(run[n - 1], s);
    let mask = vec![true; n];
    assert_eq!(integrate_c(&x, &y, Some(&mask)), s);

    let p = pow_cr(Cplx::new(2.0, 0.0), 3.0).unwrap();
    assert!((p.re - 8.0).abs() < 1e-12);
    assert_eq!(
        pow_cc(Cplx::new(0.0, 0.0), Cplx::new(1.0, 1.0)).unwrap().re,
        0.0
    );
}

#[test]
fn locate_uniform_brackets_the_point_on_a_uniform_grid() {
    assert_eq!(locate_uniform(0.0, 1.0, 2.5, false), 3);
    assert_eq!(locate_uniform(0.0, 1.0, 2.5, true), 4);
    assert_eq!(locate_uniform(0.0, 1.0, 3.0, false), 4);
    assert_eq!(locate_uniform(0.0, 1.0, 3.0, true), 4);
}

#[test]
fn ordered_helpers_cover_integer_real_and_character_instantiations() {
    assert_eq!(sort_indices(&[3_i32, 1, 2], false), vec![2, 3, 1]);
    assert_eq!(sort_indices(&[3_i64, 1, 2], true), vec![1, 3, 2]);
    assert_eq!(unique_indices(&[2.0_f32, 1.0, 2.0], false), vec![2, 1]);
    let w = [FStr("b"), FStr("a  "), FStr("a")];
    assert_eq!(sort_indices(&w, false), vec![2, 3, 1]);
    assert_eq!(unique_indices(&w, false), vec![2, 1]);
    let mut i = 1;
    locate(&[1_i32, 3, 5], 4, &mut i, false);
    assert_eq!(i, 2);
}

#[test]
fn locate_right_flag_brackets_duplicate_and_interior_values() {
    let x = [1_i32, 3, 3, 5];
    let mut i_left = 1;
    locate(&x, 3, &mut i_left, false);
    assert_eq!(i_left, 3);
    let mut i_right = 1;
    locate(&x, 3, &mut i_right, true);
    assert_eq!(i_right, 2);
    let mut i_mid = 1;
    locate(&x, 4, &mut i_mid, true);
    assert_eq!(i_mid, 4);
}
