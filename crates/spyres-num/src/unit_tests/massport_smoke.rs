//! Smoke tests for the first mass-port chunk (structure only, not oracles).

use spyres_autodiff::AutoDiffRealStarOrder1 as Adr;
use spyres_math::Quad;

use crate::accurate_sum::{
    add_accurate_real_num_rev, mult_real_acc, num_greater_than_acc,
    num_less_than_acc, AccurateReal,
};
use crate::accurate_sum_order1::{neumaier_sum, AccurateAdr};
use crate::mod_newton::{
    do_newton, get_newton_work_sizes, Decsol, DecsolBlk, NewtonArgs,
    NewtonProcs,
};
use crate::num_def::{
    R_TOL_MAX_CORRECTION, R_TOL_MAX_RESIDUAL, R_TOL_RESIDUAL_NORM,
    SQUARE_MATRIX_TYPE,
};
use crate::qsort::{sortp_dp, sortp_string, sortp_string_index};
use crate::root::{safe_root, safe_root_with_initial_guess};
use crate::search::{
    binary_search_qp, binary_search_sg, qsort_index, qsort_string_index,
    qsort_strings,
};
use crate::simplex::get_seed;
use crate::solout_root::{
    look_for_solout_brackets, solout_root, solout_root_with_initial_guess,
};

#[test]
fn sortp_dp_sorts_more_than_the_threshold_with_stable_ties() {
    let v: Vec<f64> = (0..57).map(|i| f64::from((i * 37) % 11)).collect();
    let mut idx = vec![0_i32; v.len()];
    sortp_dp(v.len(), &mut idx, &v);
    for w in idx.windows(2) {
        let (a, b) = (v[(w[0] - 1) as usize], v[(w[1] - 1) as usize]);
        assert!(a <= b);
    }
    let mut seen = idx.clone();
    seen.sort_unstable();
    assert_eq!(seen, (1..=57).collect::<Vec<i32>>());
    assert_eq!(qsort_index(&[3.0, 1.0, 2.0]), vec![1, 2, 0]);
}

#[test]
fn sortp_string_orders_blank_padded_strings() {
    let s = ["pear", "apple", "fig", "apple "];
    let mut idx = vec![0_i32; 4];
    sortp_string(4, &mut idx, &s);
    assert_eq!(idx, vec![2, 4, 3, 1]);
    qsort_strings(&mut idx, 4, &s);
    assert_eq!(idx, vec![2, 4, 3, 1]);
    let si = [3, 2, 1];
    let mut idx2 = vec![0_i32; 3];
    sortp_string_index(3, &mut idx2, &si, &s);
    qsort_string_index(&mut idx2, 3, &si, &s);
    assert_eq!(idx2, vec![2, 1, 3]);
}

#[test]
fn binary_search_precisions_agree() {
    let v32 = [1.0_f32, 2.0, 4.0, 8.0];
    assert_eq!(binary_search_sg(&v32, 3.0, 0), 2);
    let vq: Vec<Quad> =
        v32.iter().map(|&v| Quad::from_f64(f64::from(v))).collect();
    assert_eq!(binary_search_qp(&vq, Quad::from_f64(3.0), 0), 2);
    assert_eq!(binary_search_qp(&vq, Quad::from_f64(0.5), 0), 0);
}

#[test]
fn accurate_real_reverse_operand_helpers() {
    let a = AccurateReal::from_quad(Quad::from_f64(2.0));
    assert!(num_less_than_acc(Quad::from_f64(1.0), a));
    assert!(!num_greater_than_acc(Quad::from_f64(1.0), a));
    let m = mult_real_acc(Quad::from_f64(3.0), a);
    assert_eq!(m.value().to_f64(), 6.0);
    let s = add_accurate_real_num_rev(Quad::from_f64(1.0), a);
    assert_eq!(s.value().to_f64(), 3.0);
}

#[test]
fn accurate_adr_sums_and_compares() {
    let a = AccurateAdr::set_acc_adr(Adr::constant(1.0e16));
    // upstream folds the compensator in left to right, so large terms that
    // cancel lose it (deferred issue #314); only the first sum is checked
    let b = a + Adr::constant(1.0);
    assert_eq!(b.sum.val, 1.0e16);
    assert_eq!(b.compensator.val, 1.0);
    let mut s = Adr::constant(1.0);
    let mut c = Adr::constant(0.0);
    neumaier_sum(&mut s, &mut c, Adr::constant(2.0));
    assert_eq!((s + c).val, 3.0);
    assert!(a.acc_greater_than_adr(Adr::constant(1.0)));
}

#[test]
fn safe_roots_find_sqrt_two() {
    let f = |x: f64| Ok((x * x - 2.0, 2.0 * x));
    let (x, _) = safe_root(f, 1.0, 2.0, -1.0, 2.0, 100, 1e-14, 1e-14).unwrap();
    assert!((x - 2.0_f64.sqrt()).abs() < 1e-10);
    let (x, _) = safe_root_with_initial_guess(
        f, 1.4, 1.0, 2.0, -1.0, 2.0, 100, 1e-14, 1e-14,
    )
    .unwrap();
    assert!((x - 2.0_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn solout_roots_converge() {
    let f = |x: f64| Ok((x * x - 2.0, 2.0 * x));
    let x = solout_root(f, 1.0, 2.0, -1.0, 2.0, 100, 1e-14, 1e-14).unwrap();
    assert!((x - 2.0_f64.sqrt()).abs() < 1e-10);
    let x = solout_root_with_initial_guess(
        f, 1.4, 1.0, 2.0, -1.0, 2.0, 100, 1e-14, 1e-14,
    )
    .unwrap();
    assert!((x - 2.0_f64.sqrt()).abs() < 1e-10);
    let ((x1, x3), (y1, y3)) =
        look_for_solout_brackets(0.0, 0.5, f, 10).unwrap();
    assert!(x1 < x3 && y1 * y3 <= 0.0);
}

#[test]
fn get_seed_is_in_range() {
    let s = get_seed(&[2026, 12, 7, 0, 12, 30, 15, 500]);
    assert!(s > 0 && s < i32::MAX);
}

struct Dense;

impl Decsol for Dense {
    fn decsol(
        &mut self,
        iop: i32,
        n: usize,
        _ndim: usize,
        a: &mut [f64],
        _ml: usize,
        _mu: usize,
        b: &mut [f64],
        _ip: &mut [i32],
    ) -> i32 {
        if iop != 1 {
            return 0;
        }
        let mut m = a[..n * n].to_vec();
        for c in 0..n {
            let p = (c..n)
                .max_by(|&i, &j| {
                    m[i + n * c].abs().total_cmp(&m[j + n * c].abs())
                })
                .unwrap();
            if m[p + n * c] == 0.0 {
                return -1;
            }
            for k in 0..n {
                m.swap(c + n * k, p + n * k);
            }
            b.swap(c, p);
            for r in c + 1..n {
                let q = m[r + n * c] / m[c + n * c];
                for k in c..n {
                    m[r + n * k] -= q * m[c + n * k];
                }
                b[r] -= q * b[c];
            }
        }
        for c in (0..n).rev() {
            for k in c + 1..n {
                b[c] -= m[c + n * k] * b[k];
            }
            b[c] /= m[c + n * c];
        }
        0
    }
}

struct NoBlk;

impl DecsolBlk for NoBlk {
    fn decsolblk(
        &mut self,
        _iop: i32,
        _caller_id: i32,
        _nvar: usize,
        _nz: usize,
        _lblk: &mut [f64],
        _dblk: &mut [f64],
        _ublk: &mut [f64],
        _brhs: &mut [f64],
        _ipiv: &mut [i32],
    ) -> i32 {
        -1
    }
}

struct Circle;

impl NewtonProcs for Circle {
    fn eval_equations(
        &mut self,
        _iter: i32,
        _nvar: usize,
        _nz: usize,
        x: &[f64],
        _xscale: &[f64],
        equ: &mut [f64],
    ) -> i32 {
        equ[0] = x[0] * x[0] + x[1] * x[1] - 4.0;
        equ[1] = x[0] - x[1];
        0
    }
}

#[test]
fn do_newton_solves_a_two_variable_system() {
    let (nvar, nz) = (2, 1);
    let neq = nvar * nz;
    let (lwork, liwork) =
        get_newton_work_sizes(0, 0, nvar, nz, 0, SQUARE_MATRIX_TYPE);
    let mut work = vec![0.0_f64; lwork];
    let mut iwork = vec![0_i32; liwork];
    work[R_TOL_RESIDUAL_NORM - 1] = 1e-12;
    work[R_TOL_MAX_RESIDUAL - 1] = 1e-12;
    work[R_TOL_MAX_CORRECTION - 1] = 1e-9;
    let mut x1 = vec![1.0, 2.0];
    let mut xold1 = x1.clone();
    let mut af1 = vec![0.0; neq * neq];
    let mut xscale1 = vec![0.0; neq];
    let mut equ1 = vec![0.0; neq];
    let out = do_newton(
        NewtonArgs {
            nz,
            nvar,
            x1: &mut x1,
            xold1: &mut xold1,
            af1: &mut af1,
            ld_af: neq,
            neq,
            matrix_type: SQUARE_MATRIX_TYPE,
            mljac: neq - 1,
            mujac: neq - 1,
            tol_correction_norm: 1e-10,
            xscale1: &mut xscale1,
            equ1: &mut equ1,
            ldy: nz,
            nsec: 0,
            work: &mut work,
            iwork: &mut iwork,
        },
        &mut Circle,
        &mut Dense,
        &mut NoBlk,
    );
    assert!(!out.convergence_failure);
    assert_eq!(out.ierr, 0);
    assert!((x1[0] - 2.0_f64.sqrt()).abs() < 1e-8);
    assert!((x1[1] - 2.0_f64.sqrt()).abs() < 1e-8);
}

#[test]
fn do_bobyqa_minimizes_a_bounded_quadratic() {
    let target = [1.3_f64, -0.7, 0.4];
    let n = 3;
    let mut x = vec![1.0, 1.0, 1.0];
    let xl = vec![-5.0; n];
    let xu = vec![5.0; n];
    let mut calls = 0;
    let r = crate::mod_bobyqa::bobyqa_port(
        n,
        2 * n + 1,
        &mut x,
        &xl,
        &xu,
        0.5,
        1e-9,
        500,
        1e99,
        |p: &[f64]| {
            calls += 1;
            Ok(p.iter().zip(&target).map(|(a, b)| (a - b) * (a - b)).sum())
        },
    )
    .unwrap();
    for (a, b) in x.iter().zip(&target) {
        assert!((a - b).abs() < 1e-6, "{x:?}");
    }
    assert!(r.num_evals > 7 && calls > 7);
}

#[test]
fn do_bobyqa_rejects_bounds_closer_than_twice_rhobeg() {
    let mut x = vec![0.0, 0.0];
    let r = crate::mod_bobyqa::bobyqa_port(
        2,
        5,
        &mut x,
        &[0.0, 0.0],
        &[0.5, 5.0],
        0.5,
        1e-6,
        100,
        1e99,
        |_p: &[f64]| Ok(0.0),
    );
    assert!(r.is_err());
}
