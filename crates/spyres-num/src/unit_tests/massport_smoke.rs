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
use crate::mod_random::get_seed;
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

/// Records the matrices handed to the linear solvers of `mod_dc_decsol`.
#[derive(Default)]
struct RecSolver {
    iops: Vec<i32>,
    first_a: Vec<f64>,
    first_ai: Vec<f64>,
    last_b: Vec<f64>,
}

impl Decsol for RecSolver {
    fn decsol(
        &mut self,
        iop: i32,
        _n: usize,
        _ndim: usize,
        a: &mut [f64],
        _ml: usize,
        _mu: usize,
        b: &mut [f64],
        _ip: &mut [i32],
    ) -> i32 {
        self.iops.push(iop);
        if iop == 0 {
            self.first_a = a.to_vec();
        }
        self.last_b = b.to_vec();
        0
    }
}

impl crate::mod_dc_decsol::Decsols for RecSolver {
    fn decsols(
        &mut self,
        iop: i32,
        _n: usize,
        _nzmax: usize,
        _ia: &[usize],
        _ja: &[usize],
        sa: &mut [f64],
        _b: &mut [f64],
    ) -> i32 {
        self.iops.push(iop);
        if iop == 0 {
            self.first_a = sa.to_vec();
        }
        0
    }
}

impl DecsolBlk for RecSolver {
    fn decsolblk(
        &mut self,
        iop: i32,
        _caller_id: i32,
        _nvar: usize,
        _nz: usize,
        _lblk: &mut [f64],
        _dblk: &mut [f64],
        _ublk: &mut [f64],
        _brhs: &mut [f64],
        _ipiv: &mut [i32],
    ) -> i32 {
        self.iops.push(iop);
        0
    }
}

impl crate::mod_dc_decsol::Decsolc for RecSolver {
    fn decsolc(
        &mut self,
        iop: i32,
        _n: usize,
        _ndim: usize,
        ar: &mut [f64],
        ai: &mut [f64],
        _ml: usize,
        _mu: usize,
        _br: &mut [f64],
        _bi: &mut [f64],
        _ip: &mut [i32],
    ) -> i32 {
        self.iops.push(iop);
        if iop == 0 {
            self.first_a = ar.to_vec();
            self.first_ai = ai.to_vec();
        }
        0
    }
}

impl crate::mod_dc_decsol::Decsolcs for RecSolver {
    fn decsolcs(
        &mut self,
        iop: i32,
        _n: usize,
        _nzmax: usize,
        _ia: &[usize],
        _ja: &[usize],
        _sar: &mut [f64],
        _sai: &mut [f64],
        _br: &mut [f64],
        _bi: &mut [f64],
    ) -> i32 {
        self.iops.push(iop);
        0
    }
}

fn dc_dims(n: usize) -> crate::mod_dc_decsol::HairerDims {
    crate::mod_dc_decsol::HairerDims {
        n,
        ldjac: n,
        ldmas: n,
        nm1: n,
        lde1: n,
        mle: n,
        mue: n,
        m2: 1,
        ..Default::default()
    }
}

#[test]
fn decomr_dense_builds_fac1_minus_jacobian_and_factors() {
    use crate::mod_dc_decsol::{decomr, BlockArgs, SparseArgs};
    let d = dc_dims(2);
    let fjac = [1.0, 2.0, 3.0, 4.0];
    let mut e1 = [0.0; 4];
    let mut ak = [0.0; 2];
    let mut ip = [0_i32; 2];
    let mut sa: [f64; 0] = [];
    let mut s = RecSolver::default();
    let sp = SparseArgs {
        isparse: spyres_mtx::SparseFormat::CompressedColumnSparse,
        nzmax: 0,
        ia: &[],
        ja: &[],
    };
    let mut blk = BlockArgs {
        caller_id: 0,
        nvar: 0,
        nz: 0,
        lblk: &mut [],
        dblk: &mut [],
        ublk: &mut [],
    };
    let ier = decomr(
        &d,
        &fjac,
        &[],
        10.0,
        &mut e1,
        &mut ip,
        &mut ak,
        1,
        &sp,
        &[],
        &mut sa,
        &mut blk,
        (&[], &[], &[]),
        &mut s,
    )
    .unwrap();
    assert_eq!(ier, 0);
    assert_eq!(s.iops, vec![0]);
    assert_eq!(s.first_a, vec![9.0, -2.0, -3.0, 6.0]);
}

#[test]
fn decomc_dense_builds_complex_matrix() {
    use crate::mod_dc_decsol::{decomc, SparseArgs};
    let d = dc_dims(2);
    let fjac = [1.0, 2.0, 3.0, 4.0];
    let mut e2r = [0.0; 4];
    let mut e2i = [9.0; 4];
    let mut ip = [0_i32; 2];
    let (mut br, mut bi) = ([0.0; 2], [0.0; 2]);
    let mut s = RecSolver::default();
    let sp = SparseArgs {
        isparse: spyres_mtx::SparseFormat::CompressedColumnSparse,
        nzmax: 0,
        ia: &[],
        ja: &[],
    };
    let ier = decomc(
        &d,
        &fjac,
        &[],
        5.0,
        7.0,
        &mut e2r,
        &mut e2i,
        &mut ip,
        &mut br,
        &mut bi,
        1,
        &sp,
        &[],
        &mut [],
        &mut [],
        &mut s,
    )
    .unwrap();
    assert_eq!(ier, 0);
    assert_eq!(s.first_a, vec![4.0, -2.0, -3.0, 1.0]);
    assert_eq!(s.first_ai, vec![7.0, 0.0, 0.0, 7.0]);
}

#[test]
fn decsol_done_frees_with_iop_2() {
    use crate::mod_dc_decsol::{decsol_done, BlockArgs, SparseArgs};
    let d = dc_dims(2);
    let mut s = RecSolver::default();
    let sp = SparseArgs {
        isparse: spyres_mtx::SparseFormat::CompressedColumnSparse,
        nzmax: 0,
        ia: &[],
        ja: &[],
    };
    let mut blk = BlockArgs {
        caller_id: 0,
        nvar: 0,
        nz: 0,
        lblk: &mut [],
        dblk: &mut [],
        ublk: &mut [],
    };
    let ier = decsol_done(
        &d,
        &mut [0.0; 4],
        &mut [0; 2],
        &mut [0.0; 2],
        2,
        &sp,
        &mut [],
        &mut blk,
        &mut s,
    );
    assert_eq!((ier, s.iops), (0, vec![2]));
}

#[test]
fn slvrod_stage1_solves_dy_plus_hd_fx() {
    use crate::mod_dc_decsol::{slvrod, BlockArgs, SparseArgs};
    let d = dc_dims(2);
    let mut s = RecSolver::default();
    let sp = SparseArgs {
        isparse: spyres_mtx::SparseFormat::CompressedColumnSparse,
        nzmax: 0,
        ia: &[],
        ja: &[],
    };
    let mut blk = BlockArgs {
        caller_id: 0,
        nvar: 0,
        nz: 0,
        lblk: &mut [],
        dblk: &mut [],
        ublk: &mut [],
    };
    let mut ak = [0.0; 2];
    let ier = slvrod(
        &d,
        &[],
        &mut [0.0; 4],
        &mut [0; 2],
        &[1.0, 2.0],
        &mut ak,
        &[10.0, 20.0],
        &[0.0; 2],
        0.5,
        1,
        false,
        &sp,
        &mut [],
        &mut blk,
        &mut s,
    );
    assert_eq!(ier, 0);
    assert_eq!(s.last_b, vec![6.0, 12.0]);
}

/// Runs `slvrod` on a `RecSolver` and returns the right-hand side it passed
/// to `decsol(iop = 1)`.
fn slvrod_rhs(
    n: usize,
    fmas: &[f64],
    dy: &[f64],
    fx: &[f64],
    ynew: &[f64],
    hd: f64,
    ijob: i32,
    not_stage1: bool,
) -> Vec<f64> {
    use crate::mod_dc_decsol::{slvrod, BlockArgs, SparseArgs};
    let d = dc_dims(n);
    let mut s = RecSolver::default();
    let sp = SparseArgs {
        isparse: spyres_mtx::SparseFormat::CompressedColumnSparse,
        nzmax: 0,
        ia: &[],
        ja: &[],
    };
    let mut blk = BlockArgs {
        caller_id: 0,
        nvar: 0,
        nz: 0,
        lblk: &mut [],
        dblk: &mut [],
        ublk: &mut [],
    };
    let mut ak = vec![0.0; n];
    let ier = slvrod(
        &d,
        fmas,
        &mut vec![0.0; n * n],
        &mut vec![0; n],
        dy,
        &mut ak,
        fx,
        ynew,
        hd,
        ijob,
        not_stage1,
        &sp,
        &mut [],
        &mut blk,
        &mut s,
    );
    assert_eq!(ier, 0);
    s.last_b
}

/// x86 SSE2 default NaN that MESA 26.4.1 writes for an invalid operation;
/// aarch64 hardware would produce `0x7FF8000000000000` instead (#1606).
const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

#[test]
fn slvrod_inf_minus_inf_in_dy_plus_hd_fx_gives_x86_default_nan_bits() {
    // `ak(1) = dy(1) + hd*fx(1) = -Inf + Inf` (`slvrod.dek:47`) is an
    // invalid operation: MESA's `addpd` writes `0xFFF8...`; an unrouted add
    // on aarch64 would write `0x7FF8...`.
    let b = slvrod_rhs(
        3,
        &[],
        &[f64::NEG_INFINITY, 1.0, f64::NEG_INFINITY],
        &[f64::INFINITY, 2.0, f64::INFINITY],
        &[0.0; 3],
        1.0,
        1,
        false,
    );
    assert_eq!(b[0].to_bits(), X86_DEFAULT_NAN);
    assert_eq!(b[1].to_bits(), 3.0_f64.to_bits());
    assert_eq!(b[2].to_bits(), X86_DEFAULT_NAN);
}

#[test]
fn slvrod_zero_mass_times_inf_ynew_gives_x86_default_nan_bits() {
    // Label 5 (`slvrod.dek:341-347`): `sum = sum + fmas(1,1)*ynew(1)` with
    // `0*Inf` is invalid and must give `0xFFF8...` on every host.
    // Column-major `fmas = [[0, 0], [1, 1]]`.
    let fmas = [0.0, 1.0, 0.0, 1.0];
    let b = slvrod_rhs(
        2,
        &fmas,
        &[1.0, 1.0],
        &[0.0, 0.0],
        &[f64::INFINITY, 1.0],
        0.0,
        5,
        true,
    );
    assert_eq!(b[0].to_bits(), X86_DEFAULT_NAN);
    assert_eq!(b[1].to_bits(), f64::INFINITY.to_bits());
}

#[test]
fn slvrod_two_nan_operands_follow_reference_object_operand_order() {
    // With `hd` and `fx(i)` both NaN, the paired `mulpd hd, fx` keeps the
    // `fx` payload and the odd tail `mulsd fx, hd` keeps the `hd` payload
    // (`mod_dc_decsol.o` `slvrod` +0x650, +0x684); the following add keeps
    // the product NaN over a NaN `dy` (#1606).
    let hd = f64::from_bits(0x7FF8_0000_0000_00C0);
    let fx = f64::from_bits(0xFFF8_0000_0000_000B);
    let dy = f64::from_bits(0x7FF8_0000_0000_00D0);
    let b = slvrod_rhs(3, &[], &[dy; 3], &[fx; 3], &[0.0; 3], hd, 1, false);
    assert_eq!(b[0].to_bits(), fx.to_bits());
    assert_eq!(b[1].to_bits(), fx.to_bits());
    assert_eq!(b[2].to_bits(), hd.to_bits());
}

#[test]
#[should_panic(expected = "second order not supported")]
fn slvrod_second_order_is_a_mesa_error() {
    use crate::mod_dc_decsol::{slvrod, BlockArgs, SparseArgs};
    let d = dc_dims(2);
    let mut s = RecSolver::default();
    let sp = SparseArgs {
        isparse: spyres_mtx::SparseFormat::CompressedColumnSparse,
        nzmax: 0,
        ia: &[],
        ja: &[],
    };
    let mut blk = BlockArgs {
        caller_id: 0,
        nvar: 0,
        nz: 0,
        lblk: &mut [],
        dblk: &mut [],
        ublk: &mut [],
    };
    let _ = slvrod(
        &d,
        &[],
        &mut [0.0; 4],
        &mut [0; 2],
        &[1.0, 2.0],
        &mut [0.0; 2],
        &[0.0; 2],
        &[0.0; 2],
        0.0,
        11,
        false,
        &sp,
        &mut [],
        &mut blk,
        &mut s,
    );
}

#[test]
fn contd8_rounds_conpar_to_single_precision_and_flags_unknown_component() {
    use crate::dense_output::contd8;
    // nd = 1, icomp = [7]; rwork = xold, h, con(1..8).
    let iwork = [1, 7];
    let con = [1.0, 0.5, 0.25, 0.125, 0.1, 0.2, 0.3, 0.4];
    let mut rwork = vec![0.0, 2.0];
    rwork.extend_from_slice(&con);
    let (v, ierr) = contd8(7, 1.0, &rwork, &iwork);
    assert_eq!(ierr, 0);
    let (s, s1) = (0.5_f64, 0.5_f64);
    let conpar = f64::from((0.1 + s * (0.2 + s1 * (0.3 + s * 0.4))) as f32);
    let want = 1.0 + s * (0.5 + s1 * (0.25 + s * (0.125 + s1 * conpar)));
    assert_eq!(v.to_bits(), want.to_bits());
    assert_eq!(contd8(8, 1.0, &rwork, &iwork), (0.0, -1));
}

#[test]
fn contro3_and_contro4_interpolate_the_stored_coefficients() {
    use crate::dense_output::{contro3, contro4};
    // n = 1, lrc = 4: cont(1..4), then xold = 0, h = 2.
    let iwork = [4, 1];
    let rwork = [1.0, 2.0, 3.0, 4.0, 0.0, 2.0];
    let (v3, e3) = contro3(1, 1.0, &rwork, &iwork);
    let (v4, e4) = contro4(1, 1.0, &rwork, &iwork);
    assert_eq!((e3, e4), (0, 0));
    assert_eq!(v3, 2.75);
    assert_eq!(v4, 2.75);
}

#[test]
fn cdopri_coefficients_satisfy_the_row_sum_conditions() {
    let c = crate::dense_output::cdopri();
    assert!((c.a21 - c.c[0]).abs() < 1e-15);
    assert!((c.a3[0] + c.a3[1] - c.c[1]).abs() < 1e-15);
    assert!((c.a4[0] + c.a4[1] + c.a4[2] - c.c[2]).abs() < 1e-15);
}

#[test]
fn do_dop853_and_do_dopri5_integrate_exponential_decay_with_dense_output() {
    use crate::mod_dop853::{do_dop853, Fcn, InterpY, Solout};
    use crate::mod_dopri5::do_dopri5;
    for which in 0..2 {
        let mut fcn =
            |_n: usize, _x: f64, _h: f64, y: &[f64], f: &mut [f64]| {
                f[0] = -y[0];
                0
            };
        let mut mid = Vec::new();
        let mut solout = |_nr: i32,
                          xold: f64,
                          x: f64,
                          _n: usize,
                          _y: &mut [f64],
                          rwork: &mut [f64],
                          iwork: &mut [i32],
                          interp: InterpY<'_>,
                          _irtrn: &mut i32| {
            if x > xold {
                let xm = f64::midpoint(xold, x);
                let (v, ierr) = interp(1, xm, rwork, iwork);
                assert_eq!(ierr, 0);
                mid.push((xm, v));
            }
        };
        let mut x = 0.0;
        let mut y = [1.0];
        let mut h = 0.0;
        let mut work = vec![0.0; 20 + 11 + 3 + 8 + 10];
        let mut iwork = vec![0_i32; 21];
        iwork[4] = 1;
        let fcn_ref: &mut Fcn<'_> = &mut fcn;
        let solout_ref: &mut Solout<'_> = &mut solout;
        let idid = if which == 0 {
            do_dop853(
                1,
                fcn_ref,
                &mut x,
                &mut y,
                1.0,
                &mut h,
                0.0,
                0,
                &[1e-10],
                &[1e-10],
                0,
                solout_ref,
                2,
                &mut work,
                &mut iwork,
                0,
            )
            .unwrap()
        } else {
            do_dopri5(
                1,
                fcn_ref,
                &mut x,
                &mut y,
                1.0,
                &mut h,
                0.0,
                0,
                &[1e-10],
                &[1e-10],
                0,
                solout_ref,
                2,
                &mut work,
                &mut iwork,
                0,
            )
            .unwrap()
        };
        assert_eq!(idid, 1, "x={x} h={h} y={y:?} stats={:?}", &iwork[13..20]);
        assert!((y[0] - spyres_math::exp(-1.0)).abs() < 1e-8);
        assert!(mid.len() > 1);
        for (xm, v) in mid {
            assert!((v - spyres_math::exp(-xm)).abs() < 1e-6);
        }
        assert!(iwork[17] > 0);
    }
}

#[test]
fn ros_coeffs_fill_the_method_tables_and_reject_wrong_stage_counts() {
    use crate::ros_coeffs::{
        rodas3_coeffs, rodas4_coeffs, rodasp_coeffs, ros2_coeffs, ros3p_coeffs,
        ros3pl_coeffs, rose2_coeffs,
    };
    for (c, name, ns) in [
        (ros2_coeffs(2).unwrap(), "ros2", 2),
        (rose2_coeffs(3).unwrap(), "rose2", 3),
        (ros3p_coeffs(3).unwrap(), "ros3p", 3),
        (ros3pl_coeffs(4).unwrap(), "ros3pl", 4),
        (rodas3_coeffs(4).unwrap(), "rodas3", 4),
        (rodas4_coeffs(6).unwrap(), "rodas4", 6),
        (rodasp_coeffs(6).unwrap(), "rodasp", 6),
    ] {
        assert_eq!((c.ros_name, c.ns), (name, ns));
        assert!(c.ros_elo >= 2);
        assert_eq!(c.ros_m.len(), ns);
    }
    assert!(ros2_coeffs(3).is_err());
    let c = rodas3_coeffs(4).unwrap();
    assert_eq!(c.rc[3 + 2 * 4], -(8.0 / 3.0));
}

struct ScalarSolver;

impl Decsol for ScalarSolver {
    fn decsol(
        &mut self,
        iop: i32,
        _n: usize,
        _ndim: usize,
        a: &mut [f64],
        _ml: usize,
        _mu: usize,
        b: &mut [f64],
        _ip: &mut [i32],
    ) -> i32 {
        if iop == 1 {
            b[0] /= a[0];
        }
        0
    }
}

impl crate::mod_dc_decsol::Decsols for ScalarSolver {
    fn decsols(
        &mut self,
        _iop: i32,
        _n: usize,
        _nzmax: usize,
        _ia: &[usize],
        _ja: &[usize],
        _sa: &mut [f64],
        _b: &mut [f64],
    ) -> i32 {
        -1
    }
}

impl DecsolBlk for ScalarSolver {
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

/// `y' = -y` with a dense one-by-one Jacobian and a dense-output check.
struct DecayProcs {
    steps: usize,
    max_interp_err: f64,
}

impl crate::mod_rosenbrock::RosProcs for DecayProcs {
    fn fcn(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32 {
        f[0] = -y[0];
        0
    }
    fn fcn_blk_dble(
        &mut self,
        _n: usize,
        _c: i32,
        _nv: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
    ) -> i32 {
        -1
    }
    fn jac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
        dfdy: &mut [f64],
        _ldfy: usize,
    ) -> i32 {
        f[0] = -y[0];
        dfdy[0] = -1.0;
        0
    }
    fn jac_blk_dble(
        &mut self,
        _n: usize,
        _c: i32,
        _nv: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _l: &mut [f64],
        _d: &mut [f64],
        _u: &mut [f64],
    ) -> i32 {
        -1
    }
    fn sjac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _nzmax: usize,
        _ia: &mut [usize],
        _ja: &mut [usize],
        _v: &mut [f64],
    ) -> i32 {
        -1
    }
    fn dfx(&mut self, _n: usize, _x: f64, _y: &[f64], _fx: &mut [f64]) -> i32 {
        -1
    }
    fn mas(&mut self, _n: usize, _am: &mut [f64], _lmas: usize) {}
    fn solout(
        &mut self,
        nr: i32,
        xold: f64,
        x: f64,
        _n: usize,
        y: &mut [f64],
        rwork: &mut [f64],
        iwork: &mut [i32],
        interp_y: crate::mod_dop853::InterpY<'_>,
        _irtrn: &mut i32,
    ) {
        if nr > 0 {
            self.steps += 1;
            let xm = f64::midpoint(xold, x);
            let (v, ierr) = interp_y(1, xm, rwork, iwork);
            assert_eq!(ierr, 0);
            let e = (v - spyres_math::exp(-xm)).abs();
            if e > self.max_interp_err {
                self.max_interp_err = e;
            }
            assert!((y[0] - spyres_math::exp(-x)).abs() < 1e-3);
        }
    }
}

#[test]
fn rodas_family_integrates_scalar_decay_with_dense_output() {
    use crate::mod_dc_decsol::BlockArgs;
    use crate::mod_rosenbrock::{do_rodas4, do_ros2, RodasBlk, RodasSetup};
    let rtol = [1.0e-8];
    let atol = [1.0e-10];
    let mk = |iout: i32| RodasSetup {
        n: 1,
        ifcn: 0,
        xend: 1.0,
        max_step_size: 0.0,
        max_steps: 0,
        rtol: &rtol,
        atol: &atol,
        itol: 0,
        y_min: -1.0e300,
        y_max: 1.0e300,
        ijac: 1,
        nzmax: 0,
        isparse: 0,
        mljac_in: 0,
        mujac_in: 0,
        idfx: 0,
        imas: 0,
        mlmas: 0,
        mumas: 0,
        iout,
        lout: 0,
    };
    for four in [true, false] {
        let mut procs = DecayProcs {
            steps: 0,
            max_interp_err: 0.0,
        };
        let mut solver = ScalarSolver;
        let (mut l, mut d, mut u) = ([0.0; 0], [0.0; 0], [0.0; 0]);
        let (mut a, mut b, mut c) = ([0.0; 0], [0.0; 0], [0.0; 0]);
        let mut bk = RodasBlk {
            blk: BlockArgs {
                caller_id: 0,
                nvar: 0,
                nz: 0,
                lblk: &mut l,
                dblk: &mut d,
                ublk: &mut u,
            },
            uf_lblk: &mut a,
            uf_dblk: &mut b,
            uf_ublk: &mut c,
        };
        let mut x = 0.0;
        let mut y = [1.0];
        let mut h = 1.0e-3;
        let mut work = vec![0.0; 7];
        let mut iwork = vec![0_i32; 20];
        let st = mk(1);
        let idid = if four {
            do_rodas4(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            )
        } else {
            do_ros2(
                &st,
                &mut procs,
                &mut solver,
                &mut bk,
                &mut x,
                &mut y,
                &mut h,
                &mut work,
                &mut iwork,
            )
        }
        .unwrap();
        assert_eq!(idid, 1, "x={x} h={h} y={y:?} stats={:?}", &iwork[13..20]);
        assert!((x - 1.0).abs() < 1e-12);
        let tol = if four { 1e-6 } else { 1e-3 };
        assert!((y[0] - spyres_math::exp(-1.0)).abs() < tol, "{}", y[0]);
        assert!(iwork[15] > 0 && iwork[16] > 0);
        assert_eq!(usize::try_from(iwork[16]).unwrap(), procs.steps);
        assert!(procs.max_interp_err < 1e-2);
    }
}

#[test]
fn num_lib_port_small_routines_behave() {
    use crate::num_lib_port::{
        dfridr, find0_quadratic, i4_uniform, integrate, linear_interp,
        perm_uniform, rk2, rk4, two_piece_linear_coeffs,
    };
    // i4_uniform stays in range and updates the seed; perm is a permutation.
    let mut seed = 123_456_789_i32;
    for _ in 0..50 {
        let v = i4_uniform(3, 9, &mut seed).unwrap();
        assert!((3..=9).contains(&v));
    }
    assert!(i4_uniform(1, 2, &mut 0).is_err());
    let mut p = [0_i32; 6];
    perm_uniform(6, 0, &mut seed, &mut p).unwrap();
    let mut q = p;
    q.sort_unstable();
    assert_eq!(q, [0, 1, 2, 3, 4, 5]);
    // rk2 and rk4 on y' = y.
    let mut derivs = |_n: usize, _x: f64, y: &mut [f64], dydx: &mut [f64]| {
        dydx[0] = y[0];
        0
    };
    let (mut y, dydx, mut yo) = ([1.0], [1.0], [0.0]);
    assert_eq!(rk4(1, &mut y, &dydx, 0.0, 0.1, &mut yo, &mut derivs), Ok(0));
    assert!((yo[0] - spyres_math::exp(0.1)).abs() < 1e-6);
    assert_eq!(rk2(1, &mut y, &dydx, 0.0, 0.1, &mut yo, &mut derivs), Ok(0));
    assert!((yo[0] - spyres_math::exp(0.1)).abs() < 1e-3);
    // dfridr: d/dx exp(x) at 0.
    let (d, err) = dfridr(0.5, &mut |dx| spyres_math::exp(dx));
    assert!((d - 1.0).abs() < 1e-9 && err < 1e-8);
    // integrate x^2 on [0, 3] with Simpson 3/8 (exact for cubics).
    let mut ierr = 0;
    let v = integrate(
        &mut |x, _a, _e| x * x,
        0.0,
        3.0,
        &[],
        1e-12,
        1e-12,
        10,
        &mut ierr,
    );
    assert_eq!(ierr, 0);
    assert!((v - 9.0).abs() < 1e-12);
    // find0_quadratic on y = x^2 - 2 through three points.
    let (x, ierr) = find0_quadratic(1.0, -1.0, 1.5, 0.25, 2.0, 2.0);
    assert_eq!(ierr, 0);
    assert!((x - 2.0_f64.sqrt()).abs() < 1e-6);
    assert_eq!(linear_interp(0.0, 0.0, 2.0, 4.0, 1.0), 2.0);
    let ((a0, a1, a2), ierr) =
        two_piece_linear_coeffs(0.5, 0.0, 1.0, 2.0).unwrap();
    assert_eq!((ierr, a0, a1, a2), (0, 0.5, 0.5, 0.0));
}

struct DiagSolver;

impl Decsol for DiagSolver {
    fn decsol(
        &mut self,
        iop: i32,
        n: usize,
        ndim: usize,
        a: &mut [f64],
        _ml: usize,
        _mu: usize,
        b: &mut [f64],
        _ip: &mut [i32],
    ) -> i32 {
        if iop == 1 {
            for i in 0..n {
                b[i] /= a[i * ndim];
            }
        }
        0
    }
}

impl crate::mod_dc_decsol::Decsols for DiagSolver {
    fn decsols(
        &mut self,
        _iop: i32,
        _n: usize,
        _nzmax: usize,
        _ia: &[usize],
        _ja: &[usize],
        _sa: &mut [f64],
        _b: &mut [f64],
    ) -> i32 {
        -1
    }
}

impl DecsolBlk for DiagSolver {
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

/// `y_i' = -y_i`, finite-difference banded Jacobian only.
struct DecayN;

impl crate::mod_rosenbrock::RosProcs for DecayN {
    fn fcn(
        &mut self,
        n: usize,
        _x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32 {
        for i in 0..n {
            f[i] = -y[i];
        }
        0
    }
    fn fcn_blk_dble(
        &mut self,
        _n: usize,
        _c: i32,
        _nv: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
    ) -> i32 {
        -1
    }
    fn jac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _d: &mut [f64],
        _ldfy: usize,
    ) -> i32 {
        -1
    }
    fn jac_blk_dble(
        &mut self,
        _n: usize,
        _c: i32,
        _nv: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _l: &mut [f64],
        _d: &mut [f64],
        _u: &mut [f64],
    ) -> i32 {
        -1
    }
    fn sjac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _nzmax: usize,
        _ia: &mut [usize],
        _ja: &mut [usize],
        _v: &mut [f64],
    ) -> i32 {
        -1
    }
    fn dfx(&mut self, _n: usize, _x: f64, _y: &[f64], _fx: &mut [f64]) -> i32 {
        -1
    }
    fn mas(&mut self, _n: usize, _am: &mut [f64], _lmas: usize) {}
    fn solout(
        &mut self,
        _nr: i32,
        _xold: f64,
        _x: f64,
        _n: usize,
        _y: &mut [f64],
        _rwork: &mut [f64],
        _iwork: &mut [i32],
        _interp_y: crate::mod_dop853::InterpY<'_>,
        _irtrn: &mut i32,
    ) {
    }
}

#[test]
fn roscor_banded_finite_difference_jacobian_two_stage() {
    use crate::mod_dc_decsol::BlockArgs;
    use crate::mod_rosenbrock::{isolve, RodasBlk, RodasSetup};
    let rtol = [1.0e-8; 3];
    let atol = [1.0e-10; 3];
    let st = RodasSetup {
        n: 3,
        ifcn: 1,
        xend: 1.0,
        max_step_size: 0.0,
        max_steps: 0,
        rtol: &rtol,
        atol: &atol,
        itol: 1,
        y_min: -1.0e300,
        y_max: 1.0e300,
        ijac: 0,
        nzmax: 0,
        isparse: 0,
        mljac_in: 0,
        mujac_in: 0,
        idfx: 1,
        imas: 0,
        mlmas: 0,
        mumas: 0,
        iout: 0,
        lout: 0,
    };
    let (mut l, mut d, mut u) = ([0.0; 0], [0.0; 0], [0.0; 0]);
    let (mut a, mut b, mut c) = ([0.0; 0], [0.0; 0], [0.0; 0]);
    let mut bk = RodasBlk {
        blk: BlockArgs {
            caller_id: 0,
            nvar: 0,
            nz: 0,
            lblk: &mut l,
            dblk: &mut d,
            ublk: &mut u,
        },
        uf_lblk: &mut a,
        uf_dblk: &mut b,
        uf_ublk: &mut c,
    };
    let mut x = 0.0;
    let mut y = [1.0, 2.0, 3.0];
    let mut h = 1.0e-3;
    let mut work = vec![0.0; 7];
    let mut iwork = vec![0_i32; 20];
    let idid = isolve(
        crate::num_def::ROS2_SOLVER,
        &st,
        &mut DecayN,
        &mut DiagSolver,
        &mut bk,
        &mut x,
        &mut y,
        &mut h,
        &mut work,
        &mut iwork,
    )
    .unwrap();
    assert_eq!(idid, 1);
    for (i, v) in y.iter().enumerate() {
        let want = (i as f64 + 1.0) * spyres_math::exp(-1.0);
        assert!((v - want).abs() < 1e-3, "{i} {v} {want}");
    }
    let idid = isolve(
        99,
        &st,
        &mut DecayN,
        &mut DiagSolver,
        &mut bk,
        &mut x,
        &mut y,
        &mut h,
        &mut work,
        &mut iwork,
    )
    .unwrap();
    assert_eq!(idid, -7);
}

#[test]
fn nelder_mead_and_brent_find_quadratic_minima() {
    use crate::mod_brent::{eval_global_min, eval_local_min};
    use crate::mod_simplex::{do_simplex, simplex_info_str, SimplexSetup};
    let (lo, hi, first) = ([-5.0, -5.0], [5.0, 5.0], [3.0, 2.0]);
    let setup = SimplexSetup {
        n: 2,
        x_lower: &lo,
        x_upper: &hi,
        x_first: &first,
        start_from_given_simplex_and_f: false,
        x_atol: 1e-10,
        x_rtol: 1e-10,
        iter_max: 1000,
        fcn_calls_max: 5000,
        centroid_weight_power: 0.0,
        enforce_bounds: true,
        adaptive_random_search: false,
        alpha: 1.0,
        beta: 2.0,
        gamma: 0.5,
        delta: 0.5,
    };
    let mut xf = [0.0; 2];
    let mut sx = [0.0; 6];
    let mut f = [0.0; 3];
    let mut seed = 12345;
    let mut fcn = |_n: usize, x: &[f64], _op: i32, _ierr: &mut i32| {
        (x[0] - 1.0) * (x[0] - 1.0) + (x[1] + 0.5) * (x[1] + 0.5)
    };
    let r = do_simplex(&setup, &mut xf, &mut sx, &mut f, &mut seed, &mut fcn)
        .unwrap();
    assert_eq!(r.ierr, 0);
    assert!((xf[0] - 1.0).abs() < 1e-4 && (xf[1] + 0.5).abs() < 1e-4);
    assert_eq!(simplex_info_str(3), ("expand", 0));
    assert_eq!(simplex_info_str(0), ("", -1));
    let (v, x, ierr) = eval_local_min(100, 0.0, 4.0, 1e-10, 1e-12, &mut |x| {
        (x - 1.5) * (x - 1.5) + 2.0
    });
    assert_eq!(ierr, 0);
    assert!((x - 1.5).abs() < 1e-6 && (v - 2.0).abs() < 1e-10);
    let (v, x, ierr) = eval_global_min(
        1000,
        0.0,
        4.0,
        3.0,
        2.5,
        2.2e-16,
        1e-10,
        1e-10,
        &mut |x| (x - 1.5) * (x - 1.5) + 2.0,
    );
    assert_eq!(ierr, 0);
    assert!((x - 1.5).abs() < 1e-3 && (v - 2.0).abs() < 1e-5, "{x} {v}");
}
