//! The damped Newton solver of `num/private/mod_newton.f90` with the
//! procedure interfaces of `num/public/newton_procs.dek` and the defaults of
//! `num/public/num_newton.dek`.
//!
//! The Fortran code addresses one `work` array and one `iwork` array that
//! hold both the solver's parameters and its scratch space; this port keeps
//! that layout (`pointers`, `mod_newton.f90:1380-1476`) because `xder` and
//! the matrix survive between calls. Arrays of shape `(nvar, nz)` are flat
//! column-major slices. Callback `ierr` values are `i32`, with `0` meaning
//! success; a callback returns `Err(ierr)` or a nonzero `i32`.
//!
//! Debug output (`write_msg`, `newton_core_dump`) is printed in the same
//! field order as upstream but not with its Fortran edit descriptors.

#![allow(
    clippy::missing_errors_doc,
    clippy::struct_excessive_bools,
    clippy::needless_late_init
)]

use crate::num_def::{
    BANDED_MATRIX_TYPE, BLOCK_TRIDIAG_DBLE_MATRIX_TYPE, I_CALLER_ID, I_DEBUG,
    I_DO_CORE_DUMP, I_ITERMIN, I_MAX_ITERATIONS_FOR_JACOBIAN,
    I_MAX_ITER_FOR_ENFORCE_RESID_TOL, I_MAX_ITER_FOR_RESID_TOL2,
    I_MAX_ITER_FOR_RESID_TOL3, I_MAX_TRIES, I_MODEL_NUMBER, I_NUM_JACOBIANS,
    I_NUM_SOLVES, I_TINY_MIN_CORR_COEFF, I_TRY_REALLY_HARD, NUM_IWORK_PARAMS,
    NUM_WORK_PARAMS, R_CORR_NORM_JUMP_LIMIT, R_CORR_PARAM_FACTOR, R_DT,
    R_MAX_CORR_JUMP_LIMIT, R_MAX_RESID_JUMP_LIMIT, R_MIN_CORR_COEFF,
    R_MTX_TIME, R_RESID_NORM_JUMP_LIMIT, R_SCALE_CORRECTION_NORM,
    R_SCALE_MAX_CORRECTION, R_SLOPE_ALERT_LEVEL, R_SLOPE_CRISIS_LEVEL,
    R_TARGET_CORR_FACTOR, R_TEST_TIME, R_TINY_CORR_FACTOR, R_TOL_ABS_SLOPE_MIN,
    R_TOL_CORR_RESID_PRODUCT, R_TOL_MAX_CORRECTION, R_TOL_MAX_RESIDUAL,
    R_TOL_MAX_RESIDUAL2, R_TOL_MAX_RESIDUAL3, R_TOL_RESIDUAL_NORM,
    R_TOL_RESIDUAL_NORM2, R_TOL_RESIDUAL_NORM3, SQUARE_MATRIX_TYPE,
};

/// `decsol` of `mtx/public/mtx_decsol.dek`: `iop` 0 factors, 1 solves and 2
/// deallocates; returns `ier`.
pub trait Decsol {
    /// One call of the dense or banded decomposition and solution routine.
    #[allow(clippy::too_many_arguments)]
    fn decsol(
        &mut self,
        iop: i32,
        n: usize,
        ndim: usize,
        a: &mut [f64],
        ml: usize,
        mu: usize,
        b: &mut [f64],
        ip: &mut [i32],
    ) -> i32;
}

/// `decsolblk` of `mtx/public/mtx_decsolblk_dble.dek`.
pub trait DecsolBlk {
    /// One call of the block-tridiagonal decomposition and solution routine.
    #[allow(clippy::too_many_arguments)]
    fn decsolblk(
        &mut self,
        iop: i32,
        caller_id: i32,
        nvar: usize,
        nz: usize,
        lblk: &mut [f64],
        dblk: &mut [f64],
        ublk: &mut [f64],
        brhs: &mut [f64],
        ipiv: &mut [i32],
    ) -> i32;
}

/// The problem-specific procedures of `newton_procs.dek`. The defaults are
/// the `default_*` routines of `num_newton.dek`; only `eval_equations` has
/// none.
#[allow(clippy::too_many_arguments)]
pub trait NewtonProcs {
    /// `set_primaries`.
    fn set_primaries(&mut self, nvar: usize, nz: usize, x: &[f64]) -> i32 {
        default_set_primaries(nvar, nz, x)
    }
    /// `set_secondaries`.
    fn set_secondaries(&mut self, ivar: i32) -> i32 {
        default_set_secondaries(ivar)
    }
    /// `set_xscale`.
    fn set_xscale(
        &mut self,
        nvar: usize,
        nz: usize,
        xold: &[f64],
        xscale: &mut [f64],
    ) -> i32 {
        default_set_xscale(nvar, nz, xold, xscale)
    }
    /// `sizeB`: `(max_correction, correction_norm)`.
    fn size_b(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        x: &[f64],
        b: &[f64],
        xscale: &[f64],
    ) -> Result<(f64, f64), i32> {
        default_size_b(iter, nvar, nz, x, b, xscale)
    }
    /// `Bdomain`.
    fn bdomain(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        b: &mut [f64],
        x: &[f64],
        xscale: &[f64],
        correction_factor: &mut f64,
    ) -> i32 {
        default_bdomain(iter, nvar, nz, b, x, xscale, correction_factor)
    }
    /// `xdomain`.
    fn xdomain(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        x: &mut [f64],
        dx: &mut [f64],
        xold: &[f64],
    ) -> i32 {
        default_xdomain(iter, nvar, nz, x, dx, xold)
    }
    /// `eval_equations`.
    fn eval_equations(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        x: &[f64],
        xscale: &[f64],
        equ: &mut [f64],
    ) -> i32;
    /// `size_equ`: `(residual_norm, max_residual)`.
    fn size_equ(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        equ: &[f64],
    ) -> Result<(f64, f64), i32> {
        default_size_equ(iter, nvar, nz, equ)
    }
    /// `inspectB`.
    fn inspect_b(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        x: &[f64],
        b: &[f64],
        xscale: &[f64],
    ) -> i32 {
        default_inspect_b(iter, nvar, nz, x, b, xscale)
    }
    /// `enter_setmatrix`: `need_solver_to_eval_jacobian`.
    fn enter_setmatrix(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        neqs: usize,
        x: &[f64],
        xold: &[f64],
        xscale: &[f64],
        xder: &mut [f64],
        ld_a: usize,
        a1: &mut [f64],
        idiag: &mut i32,
    ) -> Result<bool, i32> {
        default_enter_setmatrix(
            iter, nvar, nz, neqs, x, xold, xscale, xder, ld_a, a1, idiag,
        )
    }
    /// `exit_setmatrix`.
    fn exit_setmatrix(
        &mut self,
        iter: i32,
        nvar: usize,
        nz: usize,
        neqs: usize,
        dx: &mut [f64],
        ld_a: usize,
        a1: &mut [f64],
        idiag: &mut i32,
        xscale: &[f64],
    ) -> i32 {
        default_exit_setmatrix(
            iter, nvar, nz, neqs, dx, ld_a, a1, idiag, xscale,
        )
    }
    /// `failed_in_setmatrix`: returns `ierr`.
    fn failed_in_setmatrix(&mut self, j: i32) -> i32 {
        default_failed_in_setmatrix(j)
    }
    /// `force_another_iteration`.
    fn force_another_iteration(&mut self, iter: i32, itermin: i32) -> i32 {
        default_force_another_iter(iter, itermin)
    }
}

/// `default_set_primaries` (`num_newton.dek:153-162`).
#[must_use]
pub fn default_set_primaries(_nvar: usize, _nz: usize, _x: &[f64]) -> i32 {
    0
}

/// `default_set_secondaries` (`num_newton.dek:165-173`).
#[must_use]
pub fn default_set_secondaries(_ivar: i32) -> i32 {
    0
}

/// `default_set_xscale` (`num_newton.dek:177-189`):
/// `xscale = max(1, abs(xold))`, with Fortran's `max` operand order.
#[must_use]
pub fn default_set_xscale(
    nvar: usize,
    nz: usize,
    xold: &[f64],
    xscale: &mut [f64],
) -> i32 {
    let xscale_min = 1.0_f64;
    for i in 0..nvar * nz {
        xscale[i] = crate::mod_newton::fmax(xscale_min, xold[i].abs());
    }
    0
}

/// gfortran `max(a, b)` for two reals: `b` if `b > a`, else `a`
/// (`MAX_EXPR` expands to a compare-and-select on these operands).
#[inline]
#[must_use]
pub fn fmax(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// gfortran `min(a, b)`: `b` if `b < a`, else `a`.
#[inline]
#[must_use]
pub fn fmin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `default_sizeB` (`num_newton.dek:192-205`): `(max_correction,
/// correction_norm)`.
///
/// # Errors
///
/// Never; the `Result` matches the procedure interface.
pub fn default_size_b(
    _iter: i32,
    nvar: usize,
    nz: usize,
    _x: &[f64],
    b: &[f64],
    _xscale: &[f64],
) -> Result<(f64, f64), i32> {
    let n = nvar * nz;
    // maxval(abs(B)) starts from -huge and keeps the larger
    let mut max_correction = -f64::MAX;
    for &v in &b[..n] {
        if v.abs() > max_correction {
            max_correction = v.abs();
        }
    }
    let mut s = 0.0_f64;
    for &v in &b[..n] {
        s += v.abs();
    }
    let correction_norm = s / (n as f64);
    Ok((max_correction, correction_norm))
}

/// `default_Bdomain` (`num_newton.dek:208-218`).
#[must_use]
pub fn default_bdomain(
    _iter: i32,
    _nvar: usize,
    _nz: usize,
    _b: &mut [f64],
    _x: &[f64],
    _xscale: &[f64],
    _correction_factor: &mut f64,
) -> i32 {
    0
}

/// `default_xdomain` (`num_newton.dek:221-230`).
#[must_use]
pub fn default_xdomain(
    _iter: i32,
    _nvar: usize,
    _nz: usize,
    _x: &mut [f64],
    _dx: &mut [f64],
    _xold: &[f64],
) -> i32 {
    0
}

/// `default_size_equ` (`num_newton.dek:233-245`): `(residual_norm,
/// residual_max)`.
///
/// # Errors
///
/// Never; the `Result` matches the procedure interface.
pub fn default_size_equ(
    _iter: i32,
    nvar: usize,
    nz: usize,
    equ: &[f64],
) -> Result<(f64, f64), i32> {
    let n = nvar * nz;
    let mut s = 0.0_f64;
    for &v in &equ[..n] {
        s += v.abs();
    }
    let residual_norm = s / (n as f64);
    let mut residual_max = -f64::MAX;
    for &v in &equ[..n] {
        if v.abs() > residual_max {
            residual_max = v.abs();
        }
    }
    Ok((residual_norm, residual_max))
}

/// `default_inspectB` (`num_newton.dek:248-257`).
#[must_use]
pub fn default_inspect_b(
    _iter: i32,
    _nvar: usize,
    _nz: usize,
    _x: &[f64],
    _b: &[f64],
    _xscale: &[f64],
) -> i32 {
    0
}

/// `default_enter_setmatrix` (`num_newton.dek:261-277`):
/// `xder = epsder*(xscale + abs(xold))`.
///
/// # Errors
///
/// Never; the `Result` matches the procedure interface.
#[allow(clippy::too_many_arguments)]
pub fn default_enter_setmatrix(
    _iter: i32,
    nvar: usize,
    nz: usize,
    _neqs: usize,
    _x: &[f64],
    xold: &[f64],
    xscale: &[f64],
    xder: &mut [f64],
    _ld_a: usize,
    _a1: &mut [f64],
    _idiag: &mut i32,
) -> Result<bool, i32> {
    let epsder = 1e-7_f64;
    for i in 0..nvar * nz {
        xder[i] = epsder * (xscale[i] + xold[i].abs());
    }
    Ok(true)
}

/// `default_exit_setmatrix` (`num_newton.dek:280-293`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn default_exit_setmatrix(
    _iter: i32,
    _nvar: usize,
    _nz: usize,
    _neqs: usize,
    _dx: &mut [f64],
    _ld_a: usize,
    _a1: &mut [f64],
    _idiag: &mut i32,
    _xscale: &[f64],
) -> i32 {
    0
}

/// `default_failed_in_setmatrix` (`num_newton.dek:296-304`).
#[must_use]
pub fn default_failed_in_setmatrix(_j: i32) -> i32 {
    0
}

/// `default_force_another_iter` (`num_newton.dek:310-322`).
#[must_use]
pub fn default_force_another_iter(iter: i32, itermin: i32) -> i32 {
    i32::from(iter < itermin)
}

/// Sizes of the `work` and `iwork` arrays: `get_newton_work_sizes`
/// (`mod_newton.f90:1507-1534`) and `newton_work_sizes`
/// (`num_newton.dek:138-147`). Returns `(lwork, liwork)`.
#[must_use]
pub fn get_newton_work_sizes(
    mljac: usize,
    mujac: usize,
    nvar: usize,
    nz: usize,
    nsec: usize,
    matrix_type: i32,
) -> (usize, usize) {
    let neq = nvar * nz;
    let ndiag = if matrix_type == SQUARE_MATRIX_TYPE {
        neq
    } else if matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
        3 * nvar
    } else {
        mljac + mujac + 1
    };
    let liwork = NUM_IWORK_PARAMS + neq;
    let lwork = NUM_WORK_PARAMS + neq * (ndiag + 9 + 2 * nsec);
    (lwork, liwork)
}

/// `newton_work_sizes` (`num_newton.dek:138-147`).
#[must_use]
pub fn newton_work_sizes(
    mljac: usize,
    mujac: usize,
    nvar: usize,
    nz: usize,
    nsec: usize,
    matrix_type: i32,
) -> (usize, usize) {
    get_newton_work_sizes(mljac, mujac, nvar, nz, nsec, matrix_type)
}

/// Outputs of [`do_newton`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NewtonOutcome {
    /// `convergence_failure`.
    pub convergence_failure: bool,
    /// `ierr`.
    pub ierr: i32,
}

/// Arguments of [`do_newton`] other than the procedures.
pub struct NewtonArgs<'a> {
    /// `nz`: zones.
    pub nz: usize,
    /// `nvar`: variables per zone.
    pub nvar: usize,
    /// `x1(neq)`: new primaries (`x = xold + dx` on entry).
    pub x1: &'a mut [f64],
    /// `xold1(neq)`.
    pub xold1: &'a mut [f64],
    /// `AF1(ldAF*neq)`: factored matrix storage.
    pub af1: &'a mut [f64],
    /// `ldAF`.
    pub ld_af: usize,
    /// `neq`.
    pub neq: usize,
    /// `matrix_type` (`num_def`).
    pub matrix_type: i32,
    /// `mljac`.
    pub mljac: usize,
    /// `mujac`.
    pub mujac: usize,
    /// `tol_correction_norm`.
    pub tol_correction_norm: f64,
    /// `xscale1(neq)`.
    pub xscale1: &'a mut [f64],
    /// `equ1(neq)`.
    pub equ1: &'a mut [f64],
    /// `ldy`.
    pub ldy: usize,
    /// `nsec`.
    pub nsec: usize,
    /// `work(lwork)`.
    pub work: &'a mut [f64],
    /// `iwork(liwork)`.
    pub iwork: &'a mut [i32],
}

const TOL_MSG: [&str; 15] = [
    "avg corr",
    "max corr ",
    "avg+max corr",
    "avg resid",
    "avg corr+resid",
    "max corr, avg resid",
    "avg+max corr, avg resid",
    "max resid",
    "avg corr, max resid",
    "max corr+resid",
    "avg+max corr, max resid",
    "avg+max resid",
    "avg corr, avg+max resid",
    "max corr, avg+max resid",
    "avg+max corr+resid",
];

/// Offsets of the scratch arrays in `work` (0-based), from `pointers`
/// (`mod_newton.f90:1380-1476`).
struct Layout {
    a: usize,
    xsave: usize,
    dxsave: usize,
    b: usize,
    b_init: usize,
    grad_f: usize,
    rhs: usize,
    xder: usize,
    dx: usize,
    end: usize,
}

struct Ctx<'a, P: NewtonProcs, D: Decsol, DB: DecsolBlk> {
    nz: usize,
    nvar: usize,
    neq: usize,
    ld_af: usize,
    matrix_type: i32,
    mljac: usize,
    mujac: usize,
    nsec: usize,
    ndiag: usize,
    tol_correction_norm: f64,
    x: &'a mut [f64],
    xold: &'a mut [f64],
    xscale: &'a mut [f64],
    equ: &'a mut [f64],
    af: &'a mut [f64],
    work: &'a mut [f64],
    iwork: &'a mut [i32],
    procs: &'a mut P,
    decsol: &'a mut D,
    decsolblk: &'a mut DB,
    lay: Layout,
    ipiv_ofs: usize,
    // host variables of do_newton
    iiter: i32,
    dbg_msg: bool,
    caller_id: i32,
    coeff: f64,
    slope: f64,
    f: f64,
    residual_norm: f64,
    max_residual: f64,
    correction_norm: f64,
    max_correction: f64,
    min_corr_coeff: f64,
    do_mtx_timing: bool,
    convergence_failure: bool,
    // A points into AF once overlay_AF has been taken
    a_in_af: bool,
    ld_a: usize,
    idiag: i32,
    overlay_af: bool,
    info: i32,
}

fn is_bad(x: f64) -> bool {
    !x.is_finite()
}

impl<P: NewtonProcs, D: Decsol, DB: DecsolBlk> Ctx<'_, P, D, DB> {
    /// 0-based flat index of `(i, k)`, both 1-based, in an `(nvar, nz)`
    /// array.
    fn fx(&self, i: usize, k: usize) -> usize {
        (i - 1) + self.nvar * (k - 1)
    }

    fn dx_slice(&self) -> &[f64] {
        &self.work[self.lay.dx..self.lay.dx + self.neq]
    }

    fn write_msg_line(&self, msg: &str) -> String {
        let secyer = 3.155_814_998_4e7_f64;
        format!(
            "{:6}  {:3}  coeff{:8.4}  slope {:10.3e}  f {:10.3e}  avg resid \
             {:10.3e}  max resid {:10.3e}  avg corr {:10.3e}  max corr \
             {:10.3e}  lg dt/yr{:6.2}  {}",
            self.iwork[I_MODEL_NUMBER - 1],
            self.iiter,
            self.coeff,
            self.slope,
            self.f,
            self.residual_norm,
            self.max_residual,
            self.correction_norm,
            self.max_correction,
            spyres_math::log10(crate::mod_newton::fmax(
                1e-99,
                self.work[R_DT - 1] / secyer
            )),
            msg
        )
    }

    fn write_msg(&self, msg: &str) {
        if !self.dbg_msg {
            return;
        }
        println!("{}", self.write_msg_line(msg));
    }

    /// `oops` (`:775-781`).
    fn oops(&mut self, msg: &str) {
        let full = format!("{} -- give up", msg.trim_end());
        self.write_msg(&full);
        self.convergence_failure = true;
    }

    /// `setequ` (`:783-795`).
    fn setequ(&mut self) -> i32 {
        let (nvar, nz) = (self.nvar, self.nz);
        let ierr = self.procs.set_primaries(nvar, nz, self.x);
        if ierr != 0 {
            return ierr;
        }
        let ierr = self.procs.set_secondaries(0);
        if ierr != 0 {
            return ierr;
        }
        self.procs.eval_equations(
            self.iiter,
            nvar,
            nz,
            self.x,
            self.xscale,
            self.equ,
        )
    }

    /// `eval_f` (`:1488-1503`).
    fn eval_f(&self) -> f64 {
        let mut f = 0.0_f64;
        for k in 1..=self.nz {
            for i in 1..=self.nvar {
                let q = self.equ[self.fx(i, k)];
                f += q * q;
            }
        }
        f / 2.0
    }

    /// `eval_slope` (`:1478-1486`): `sum_i dot_product(grad_f(i,:), B(i,:))`.
    fn eval_slope(&self) -> f64 {
        let mut slope = 0.0_f64;
        for i in 1..=self.nvar {
            let mut dot = 0.0_f64;
            for k in 1..=self.nz {
                let j = self.fx(i, k);
                dot +=
                    self.work[self.lay.grad_f + j] * self.work[self.lay.b + j];
            }
            slope += dot;
        }
        slope
    }

    /// `apply_coeff` (`:953-996`).
    fn apply_coeff(&mut self, coeff: f64, just_use_x: bool) {
        let (nvar, nz) = (self.nvar, self.nz);
        for k in 1..=nz {
            for i in 1..=nvar {
                let j = self.fx(i, k);
                let b = self.work[self.lay.b + j];
                let xs = self.xscale[j];
                if just_use_x {
                    if coeff == 1.0 {
                        self.x[j] += xs * b;
                    } else {
                        self.x[j] += coeff * xs * b;
                    }
                } else {
                    let xsave = self.work[self.lay.xsave + j];
                    if coeff == 1.0 {
                        self.x[j] = xsave + xs * b;
                    } else {
                        self.x[j] = xsave + coeff * xs * b;
                    }
                }
            }
        }
    }

    fn recompute_dx(&mut self) {
        for k in 1..=self.nz {
            for i in 1..=self.nvar {
                let j = self.fx(i, k);
                self.work[self.lay.dx + j] = self.x[j] - self.xold[j];
            }
        }
    }

    /// `adjust_correction` (`:797-951`). Returns `(f, coeff, ierr, err_msg)`.
    fn adjust_correction(
        &mut self,
        min_corr_coeff_in: f64,
        max_corr_coeff: f64,
        slope: f64,
    ) -> (f64, f64, i32, String) {
        let (nvar, nz) = (self.nvar, self.nz);
        let alf = 1e-2_f64;
        let alam_factor = 0.2_f64;
        let mut err_msg = String::new();
        let mut ierr;
        let mut coeff = 0.0_f64;
        let mut f;
        let skip_eval_f = min_corr_coeff_in == 1.0;
        if skip_eval_f {
            f = 0.0;
        } else {
            for k in 1..=nz {
                for i in 1..=nvar {
                    let j = self.fx(i, k);
                    self.work[self.lay.xsave + j] = self.x[j];
                    self.work[self.lay.dxsave + j] = self.work[self.lay.dx + j];
                }
            }
            f = self.eval_f();
            if is_bad(f) {
                err_msg = "adjust_correction failed in eval_f".into();
                if self.dbg_msg {
                    println!(
                        "adjust_correction: eval_f(nvar,nz,equ) {}",
                        self.eval_f()
                    );
                }
                return (f, coeff, -1, err_msg);
            }
        }
        let fold = f;

        let min_corr_coeff = fmin(min_corr_coeff_in, max_corr_coeff);
        let mut alam = max_corr_coeff;
        let mut first_time = true;
        let mut f2 = 0.0_f64;
        let mut alam2 = 0.0_f64;
        let mut tmplam;
        ierr = 0;

        'search: for _iter in 1..=1000 {
            coeff = fmax(min_corr_coeff, alam);

            self.apply_coeff(coeff, skip_eval_f);
            self.recompute_dx();
            {
                let (lay_dx, neq) = (self.lay.dx, self.neq);
                let dx = &mut self.work[lay_dx..lay_dx + neq];
                ierr = self
                    .procs
                    .xdomain(self.iiter, nvar, nz, self.x, dx, self.xold);
            }
            if ierr != 0 {
                err_msg = "adjust_correction failed in xdomain".into();
                if self.dbg_msg {
                    println!(
                        "adjust_correction failed in xdomain: alam {alam}"
                    );
                }
                if alam <= min_corr_coeff {
                    return (f, coeff, ierr, err_msg);
                }
                ierr = 0;
                alam = fmax(alam * alam_factor, min_corr_coeff);
                continue 'search;
            }

            ierr = self.setequ();
            if ierr != 0 {
                if alam > min_corr_coeff {
                    alam = fmax(alam / 10.0, min_corr_coeff);
                    ierr = 0;
                    continue 'search;
                }
                ierr = -1;
                err_msg = "adjust_correction failed in setequ".into();
                if self.dbg_msg {
                    println!("adjust_correction: setequ returned ierr {ierr}");
                }
                break 'search;
            }

            if min_corr_coeff == 1.0 {
                return (f, coeff, ierr, err_msg);
            }

            f = self.eval_f();
            if is_bad(f) {
                if alam > min_corr_coeff {
                    alam = fmax(alam / 10.0, min_corr_coeff);
                    ierr = 0;
                    continue 'search;
                }
                err_msg = "equ norm is NaN or other bad num".into();
                ierr = -1;
                break 'search;
            }

            let f_target = fmax(fold / 2.0, fold + alf * coeff * slope);
            if f <= f_target {
                return (f, coeff, ierr, err_msg);
            }

            if alam <= min_corr_coeff {
                return (f, coeff, ierr, err_msg);
            }

            if first_time {
                tmplam = -slope / (2.0 * (f - fold - slope));
                first_time = false;
            } else {
                let rhs1 = f - fold - alam * slope;
                let rhs2 = f2 - fold - alam2 * slope;
                let tmp1 = 1.0 / (alam2 * alam2 * (alam - alam2));
                let a1 = (rhs1 - rhs2) * tmp1;
                let a2 = (-alam2 * rhs1 + alam * rhs2) * tmp1;
                if a1 == 0.0 {
                    tmplam = -slope / (2.0 * a2);
                } else {
                    let disc = a2 * a2 - 3.0 * a1 * slope;
                    if disc < 0.0 {
                        tmplam = alam * alam_factor;
                    } else if a2 <= 0.0 {
                        tmplam = (-a2 + disc.sqrt()) / (3.0 * a1);
                    } else {
                        tmplam = -slope / (a2 + disc.sqrt());
                    }
                }
                if tmplam > alam * alam_factor {
                    tmplam = alam * alam_factor;
                }
            }

            alam2 = alam;
            f2 = f;
            alam = fmax(fmax(tmplam, alam * alam_factor), min_corr_coeff);
        }

        for k in 1..=nz {
            for i in 1..=nvar {
                let j = self.fx(i, k);
                self.x[j] = self.work[self.lay.xsave + j];
                self.work[self.lay.dx + j] = self.work[self.lay.dxsave + j];
            }
        }
        (f, coeff, ierr, err_msg)
    }

    /// `get_message` (`:737-749`).
    fn get_message(&self, tol: &Tols) -> String {
        let mut i = 0;
        if self.correction_norm > self.tol_correction_norm * self.coeff {
            i += 1;
        }
        if self.max_correction > tol.max_correction * self.coeff {
            i += 2;
        }
        if self.residual_norm > tol.residual_norm * self.coeff {
            i += 4;
        }
        if self.max_residual > tol.max_residual * self.coeff {
            i += 8;
        }
        if i == 0 {
            "out of tries".into()
        } else {
            TOL_MSG[i - 1].into()
        }
    }

    /// The `A` array as currently addressed.
    fn a_mut(&mut self) -> &mut [f64] {
        if self.a_in_af {
            &mut *self.af
        } else {
            let (a0, n) = (self.lay.a, self.ndiag * self.neq);
            &mut self.work[a0..a0 + n]
        }
    }

    /// `solve_equ` (`:998-1031`); false when singular.
    fn solve_equ(&mut self) -> bool {
        let (nvar, nz) = (self.nvar, self.nz);
        for k in 1..=nz {
            for i in 1..=nvar {
                let j = self.fx(i, k);
                self.work[self.lay.b + j] = -self.equ[j];
            }
        }
        let n = nvar * nz;
        let ldafb = 2 * self.mljac + self.mujac + 1;
        self.info = 0;
        let t0 = std::time::Instant::now();
        self.factor_mtx(n, ldafb);
        if self.info == 0 {
            self.solve_mtx(n, ldafb);
        }
        if self.do_mtx_timing {
            self.work[R_MTX_TIME - 1] += t0.elapsed().as_secs_f64();
        }
        if self.info != 0 {
            for k in 1..=nz {
                for i in 1..=nvar {
                    let j = self.fx(i, k);
                    self.work[self.lay.b + j] = 0.0;
                }
            }
            return false;
        }
        true
    }

    /// `factor_mtx` (`:1033-1067`).
    fn factor_mtx(&mut self, n: usize, ldafb: usize) {
        let (nvar, neq) = (self.nvar, self.neq);
        let (b0, neqb) = (self.lay.b, self.neq);
        let ip0 = self.ipiv_ofs;
        if self.matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
            if !self.overlay_af {
                // lblkF1(k) = lblk1(k) etc.; A's blocks are the first
                // 3*nvar*neq entries of the A array in work
                let a0 = self.lay.a;
                for k in 0..nvar * neq {
                    self.af[k] = self.work[a0 + k]; // ublk
                    self.af[nvar * neq + k] = self.work[a0 + nvar * neq + k]; // dblk
                    self.af[2 * nvar * neq + k] =
                        self.work[a0 + 2 * nvar * neq + k]; // lblk
                }
            }
            let (ublk, rest) = self.af.split_at_mut(nvar * neq);
            let (dblk, lblk) = rest.split_at_mut(nvar * neq);
            let b = &mut self.work[b0..b0 + neqb];
            let ip = &mut self.iwork[ip0..ip0 + neq];
            self.info = self.decsolblk.decsolblk(
                0,
                self.caller_id,
                nvar,
                self.nz,
                lblk,
                dblk,
                ublk,
                b,
                ip,
            );
            if self.info != 0 {
                let _ = self.decsolblk.decsolblk(
                    2,
                    self.caller_id,
                    nvar,
                    self.nz,
                    lblk,
                    dblk,
                    ublk,
                    b,
                    ip,
                );
            }
        } else if self.matrix_type == SQUARE_MATRIX_TYPE {
            let a0 = self.lay.a;
            for k in 0..n * n {
                self.af[k] = if self.a_in_af {
                    self.af[k]
                } else {
                    self.work[a0 + k]
                };
            }
            let b = &mut self.work[b0..b0 + neqb];
            let ip = &mut self.iwork[ip0..ip0 + neq];
            self.info = self.decsol.decsol(0, n, n, self.af, n, n, b, ip);
        } else {
            if !self.overlay_af {
                let a0 = self.lay.a;
                let ld_a = self.ld_a;
                for j in 0..neq {
                    for i in 0..ld_a {
                        // AF(mljac + i, j) = A(i, j), 1-based
                        let a_ij = if self.a_in_af {
                            self.af[i + self.ld_af * j]
                        } else {
                            self.work[a0 + i + ld_a * j]
                        };
                        self.af[(self.mljac + i) + self.ld_af * j] = a_ij;
                    }
                }
            }
            let b = &mut self.work[b0..b0 + neqb];
            let ip = &mut self.iwork[ip0..ip0 + neq];
            self.info = self
                .decsol
                .decsol(0, n, ldafb, self.af, self.mljac, self.mujac, b, ip);
        }
    }

    /// `solve_mtx` (`:1069-1088`).
    fn solve_mtx(&mut self, n: usize, ldafb: usize) {
        let (nvar, neq) = (self.nvar, self.neq);
        let (b0, neqb) = (self.lay.b, self.neq);
        let ip0 = self.ipiv_ofs;
        let (info_solve, info_dealloc);
        if self.matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
            let (ublk, rest) = self.af.split_at_mut(nvar * neq);
            let (dblk, lblk) = rest.split_at_mut(nvar * neq);
            let b = &mut self.work[b0..b0 + neqb];
            let ip = &mut self.iwork[ip0..ip0 + neq];
            info_solve = self.decsolblk.decsolblk(
                1,
                self.caller_id,
                nvar,
                self.nz,
                lblk,
                dblk,
                ublk,
                b,
                ip,
            );
            info_dealloc = self.decsolblk.decsolblk(
                2,
                self.caller_id,
                nvar,
                self.nz,
                lblk,
                dblk,
                ublk,
                b,
                ip,
            );
        } else if self.matrix_type == SQUARE_MATRIX_TYPE {
            let b = &mut self.work[b0..b0 + neqb];
            let ip = &mut self.iwork[ip0..ip0 + neq];
            info_solve = self.decsol.decsol(1, n, n, self.af, n, n, b, ip);
            info_dealloc = self.decsol.decsol(2, n, n, self.af, n, n, b, ip);
        } else {
            let b = &mut self.work[b0..b0 + neqb];
            let ip = &mut self.iwork[ip0..ip0 + neq];
            info_solve = self
                .decsol
                .decsol(1, n, ldafb, self.af, self.mljac, self.mujac, b, ip);
            info_dealloc = self
                .decsol
                .decsol(2, n, ldafb, self.af, self.mljac, self.mujac, b, ip);
        }
        self.info = 0;
        if info_solve != 0 || info_dealloc != 0 {
            self.info = -1;
        }
    }

    /// `do_enter_setmatrix` (`:1090-1105`): `need_solver_to_eval_jacobian`
    /// and `ierr`.
    fn do_enter_setmatrix(&mut self) -> (bool, i32) {
        let (nvar, nz, neq) = (self.nvar, self.nz, self.neq);
        let ld_a_arg = self.size_a_dim1();
        let lay_xder = self.lay.xder;
        let mut idiag = self.idiag;
        let r;
        if self.a_in_af {
            let xder = &mut self.work[lay_xder..lay_xder + neq];
            r = self.procs.enter_setmatrix(
                self.iiter,
                nvar,
                nz,
                neq,
                self.x,
                self.xold,
                self.xscale,
                xder,
                ld_a_arg,
                self.af,
                &mut idiag,
            );
        } else {
            // A precedes xder in work
            let a0 = self.lay.a;
            let (head, tail) = self.work.split_at_mut(lay_xder);
            let a1 = &mut head[a0..];
            let xder = &mut tail[..neq];
            r = self.procs.enter_setmatrix(
                self.iiter,
                nvar,
                nz,
                neq,
                self.x,
                self.xold,
                self.xscale,
                xder,
                ld_a_arg,
                a1,
                &mut idiag,
            );
        }
        self.idiag = idiag;
        match r {
            Ok(need) => (need, 0),
            Err(e) => (true, e),
        }
    }

    /// `size(A, dim=1)`.
    fn size_a_dim1(&self) -> usize {
        if self.a_in_af {
            self.ld_af
        } else {
            self.ndiag
        }
    }

    /// `cleanup_after_setmatrix` (`:1299-1309`).
    fn cleanup_after_setmatrix(&mut self, equsave: &[f64]) {
        for k in 1..=self.nz {
            for i in 1..=self.nvar {
                let j = self.fx(i, k);
                self.x[j] = self.work[self.lay.xsave + j];
                self.work[self.lay.dx + j] = self.work[self.lay.dxsave + j];
                self.equ[j] = equsave[j];
            }
        }
    }

    /// `setmatrix` (`:1107-1297`). Returns `ierr`.
    #[allow(clippy::too_many_lines)]
    fn setmatrix(&mut self) -> i32 {
        let (nvar, nz, neq) = (self.nvar, self.nz, self.neq);
        let (need, ierr) = self.do_enter_setmatrix();
        if ierr != 0 {
            return ierr;
        }
        if !need {
            return 0;
        }

        if self.matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
            println!(
                "sorry: newton numerical jacobian does not support numerical \
                 block triangular jacobians."
            );
            println!("requested matrix_type {}", self.matrix_type);
            println!("try using a banded matrix instead");
            return -1;
        }

        let mut dxd = vec![0.0_f64; neq];
        let mut dxdd = vec![0.0_f64; neq];
        let mut equsave = vec![0.0_f64; neq];

        for k in 1..=nz {
            for j in 1..=nvar {
                let jj = self.fx(j, k);
                self.work[self.lay.xsave + jj] = self.x[jj];
                self.work[self.lay.dxsave + jj] = self.work[self.lay.dx + jj];
                equsave[jj] = self.equ[jj];
            }
        }
        // nsec > 0 is mesa_error upstream
        assert!(
            self.nsec == 0,
            "mesa_error: newton numerical jacobian nsec > 0"
        );

        let gskip = self.mljac / nvar;
        let dskip = self.mujac / nvar;
        let nskip = 1 + dskip + gskip;

        // A = 0
        for v in self.a_mut().iter_mut() {
            *v = 0.0;
        }

        for ivar in 1..=nvar {
            for k in 1..=nz {
                for j in 1..=nvar {
                    let jj = self.fx(j, k);
                    dxd[jj] = self.work[self.lay.dxsave + jj];
                }
            }
            for k in 1..=nz {
                for _ii in 1..=20 {
                    let p = self.fx(ivar, k);
                    dxd[p] += self.work[self.lay.xder + p];
                    if dxd[p] - self.work[self.lay.dxsave + p] != 0.0 {
                        break;
                    }
                    self.work[self.lay.xder + p] *= 2.0;
                }
            }
            for k in 1..=nz {
                for j in 1..=nvar {
                    let jj = self.fx(j, k);
                    self.work[self.lay.dx + jj] = dxd[jj];
                    self.x[jj] = self.xold[jj] + self.work[self.lay.dx + jj];
                    self.work[self.lay.dx + jj] = self.x[jj] - self.xold[jj];
                }
            }
            let ierr = {
                let (lay_dx, n) = (self.lay.dx, self.neq);
                let dx = &mut self.work[lay_dx..lay_dx + n];
                self.procs
                    .xdomain(self.iiter, nvar, nz, self.x, dx, self.xold)
            };
            if ierr != 0 {
                self.cleanup_after_setmatrix(&equsave);
                return self.procs.failed_in_setmatrix(0).max_or(ierr);
            }
            for k in 1..=nz {
                for j in 1..=nvar {
                    let jj = self.fx(j, k);
                    dxd[jj] = self.work[self.lay.dx + jj];
                }
            }
            let ierr = self.procs.set_primaries(nvar, nz, self.x);
            if ierr != 0 {
                self.cleanup_after_setmatrix(&equsave);
                return self.procs.failed_in_setmatrix(0).max_or(ierr);
            }
            let ierr = self.procs.set_secondaries(ivar as i32);
            if ierr != 0 {
                self.cleanup_after_setmatrix(&equsave);
                return self.procs.failed_in_setmatrix(0).max_or(ierr);
            }

            for kk in 0..nskip {
                for k in 1..=nz {
                    for j in 1..=nvar {
                        let jj = self.fx(j, k);
                        self.x[jj] = self.work[self.lay.dxsave + jj];
                    }
                }
                let mut k = 1 + kk;
                while k <= nz {
                    let p = self.fx(ivar, k);
                    self.work[self.lay.dx + p] = dxd[p];
                    k += nskip;
                }
                for k in 1..=nz {
                    for j in 1..=nvar {
                        let jj = self.fx(j, k);
                        self.x[jj] =
                            self.xold[jj] + self.work[self.lay.dx + jj];
                        dxdd[jj] = self.work[self.lay.dx + jj];
                    }
                }
                let ierr = self.procs.set_primaries(nvar, nz, self.x);
                if ierr != 0 {
                    self.cleanup_after_setmatrix(&equsave);
                    return self.procs.failed_in_setmatrix(0).max_or(ierr);
                }
                let ierr = self.procs.eval_equations(
                    self.iiter,
                    nvar,
                    nz,
                    self.x,
                    self.xscale,
                    self.equ,
                );
                if ierr != 0 {
                    self.cleanup_after_setmatrix(&equsave);
                    return self.procs.failed_in_setmatrix(0).max_or(ierr);
                }

                let step = nvar * nskip;
                let mut j = ivar + kk * nvar;
                while j <= neq {
                    let zone = (j - 1) / nvar + 1;
                    let pz = self.fx(ivar, zone);
                    if dxdd[pz] == self.work[self.lay.dxsave + pz] {
                        println!(
                            "failed trying to create numerical derivative \
                             for variable {:5} {:20.10e}{:20.10e}{:20.10e}",
                            j,
                            self.work[self.lay.dxsave + pz],
                            self.work[self.lay.xsave + pz],
                            self.work[self.lay.xder + pz]
                        );
                        self.cleanup_after_setmatrix(&equsave);
                        return self
                            .procs
                            .failed_in_setmatrix(j as i32)
                            .max_or(-1);
                    }
                    let ideb0 = fmax_i(
                        1,
                        (zone as i64 - gskip as i64 - 1) * nvar as i64 + 1,
                    );
                    let ifin0 =
                        fmin_i(neq as i64, (zone + dskip) as i64 * nvar as i64);
                    let ideb = fmax_i(ideb0, j as i64 - self.mljac as i64);
                    let ifin = fmin_i(ifin0, (j + self.mujac) as i64);
                    let mut i = ideb;
                    while i <= ifin {
                        let ik = ((i - 1) / nvar as i64 + 1) as usize;
                        let ij = (i - (ik as i64 - 1) * nvar as i64) as usize;
                        let pe = self.fx(ij, ik);
                        let partial = self.xscale[pz]
                            * (self.equ[pe] - equsave[pe])
                            / (dxdd[pz] - self.work[self.lay.dxsave + pz]);
                        let ld_a = self.size_a_dim1();
                        let col = j - 1;
                        let row = if self.matrix_type == SQUARE_MATRIX_TYPE {
                            (i - 1) as usize
                        } else {
                            (i - j as i64 + i64::from(self.idiag) - 1) as usize
                        };
                        let ofs = row + ld_a * col;
                        self.a_mut()[ofs] = partial;
                        i += 1;
                    }
                    j += step;
                }
            }
        }

        self.cleanup_after_setmatrix(&equsave);

        let (lay_dx, n) = (self.lay.dx, self.neq);
        let ld_a = self.ld_a;
        let mut idiag = self.idiag;
        let ierr = if self.a_in_af {
            let dx = &mut self.work[lay_dx..lay_dx + n];
            self.procs.exit_setmatrix(
                self.iiter,
                nvar,
                nz,
                neq,
                dx,
                ld_a,
                self.af,
                &mut idiag,
                self.xscale,
            )
        } else {
            let a0 = self.lay.a;
            let (head, tail) = self.work.split_at_mut(lay_dx);
            let a1 = &mut head[a0..];
            let dx = &mut tail[..n];
            self.procs.exit_setmatrix(
                self.iiter,
                nvar,
                nz,
                neq,
                dx,
                ld_a,
                a1,
                &mut idiag,
                self.xscale,
            )
        };
        self.idiag = idiag;
        ierr
    }
}

/// `do_multiply_xa` (`mtx/private/mtx_support.f90:715-727`): `b = x*A` for a
/// column-major `A(n, n)`.
fn multiply_xa(n: usize, a: &[f64], x: &[f64], b: &mut [f64]) {
    for j in 0..n {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += x[i] * a[i + n * j];
        }
        b[j] = s;
    }
}

/// `do_multiply_xa_plus_c` (`mtx_support.f90:730-743`): `b = x*A + c`.
fn multiply_xa_plus_c(
    n: usize,
    a: &[f64],
    x: &[f64],
    c: &[f64],
    b: &mut [f64],
) {
    for j in 0..n {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += x[i] * a[i + n * j];
        }
        b[j] = s + c[j];
    }
}

/// `do_block_multiply_xa` (`mtx_support.f90:746-781`), including its
/// pairing of `ublk(k)` with `x(k)` and `lblk(k)` with `x(k+1)` (deferred
/// bug #362).
fn block_multiply_xa(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    x: &[f64],
    b: &mut [f64],
) {
    let nvar2 = nvar * nvar;
    for k in 1..=nz {
        let shift = nvar * (k - 1);
        let shift2 = nvar2 * (k - 1);
        multiply_xa(
            nvar,
            &dblk[shift2..shift2 + nvar2],
            &x[shift..shift + nvar],
            &mut b[shift..shift + nvar],
        );
        if k > 1 {
            let c = b[shift..shift + nvar].to_vec();
            multiply_xa_plus_c(
                nvar,
                &ublk[shift2..shift2 + nvar2],
                &x[shift..shift + nvar],
                &c,
                &mut b[shift..shift + nvar],
            );
        }
        if k < nz {
            let c = b[shift..shift + nvar].to_vec();
            multiply_xa_plus_c(
                nvar,
                &lblk[shift2..shift2 + nvar2],
                &x[shift + nvar..shift + 2 * nvar],
                &c,
                &mut b[shift..shift + nvar],
            );
        }
    }
}

/// `do_band_multiply_xa` (`mtx_support.f90:782-812`): `b = x*A` for band
/// storage `ab(ldab, n)`, column-major.
fn band_multiply_xa(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    x: &[f64],
    b: &mut [f64],
) {
    for j in 1..=n {
        // k = ku + 1 - j (1-based row offset), may be negative
        let k = (ku + 1) as i64 - j as i64;
        b[j - 1] = 0.0;
        let lo = std::cmp::max(1, j as i64 - ku as i64);
        let hi = std::cmp::min(n as i64, (j + kl) as i64);
        let mut i = lo;
        while i <= hi {
            let row = (k + i - 1) as usize;
            b[j - 1] += x[(i - 1) as usize] * ab[row + ldab * (j - 1)];
            i += 1;
        }
    }
}

/// Tolerances that `do_newton` tightens by iteration number.
struct Tols {
    residual_norm: f64,
    max_residual: f64,
    max_correction: f64,
}

trait MaxOr {
    fn max_or(self, ierr: i32) -> i32;
}

impl MaxOr for i32 {
    /// Upstream returns after `call failed_in_setmatrix(...)`, whose `ierr`
    /// output overwrites the failing one; reproduced as that call's value.
    fn max_or(self, _ierr: i32) -> i32 {
        self
    }
}

fn fmax_i(a: i64, b: i64) -> i64 {
    a.max(b)
}

fn fmin_i(a: i64, b: i64) -> i64 {
    a.min(b)
}

/// `do_newton` (`mod_newton.f90:256-1505`): the damped Newton iteration.
///
/// `args.work` and `args.iwork` carry the solver parameters of `num_def`
/// (zero means "use the default", see `set_param_defaults`) and the scratch
/// arrays. On return the new primaries are in `args.x1`.
///
/// # Panics
///
/// Panics where upstream calls `mesa_error`: `nsec > 0` in the numerical
/// Jacobian, or the internal layout self-test in `pointers`.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub fn do_newton<P: NewtonProcs, D: Decsol, DB: DecsolBlk>(
    args: NewtonArgs<'_>,
    procs: &mut P,
    decsol: &mut D,
    decsolblk: &mut DB,
) -> NewtonOutcome {
    let NewtonArgs {
        nz,
        nvar,
        x1,
        xold1,
        af1,
        ld_af,
        neq,
        matrix_type,
        mljac,
        mujac,
        tol_correction_norm,
        xscale1,
        equ1,
        ldy,
        nsec,
        work,
        iwork,
    } = args;
    let lwork = work.len();
    let liwork = iwork.len();

    let do_mtx_timing = work[R_MTX_TIME - 1] != 0.0;
    work[R_MTX_TIME - 1] = 0.0;

    let mut ierr = 0;
    let mut iiter = 0;

    // set_param_defaults (`:751-773`)
    if iwork[I_ITERMIN - 1] == 0 {
        iwork[I_ITERMIN - 1] = 2;
    }
    if iwork[I_MAX_TRIES - 1] == 0 {
        iwork[I_MAX_TRIES - 1] = 50;
    }
    if iwork[I_TINY_MIN_CORR_COEFF - 1] == 0 {
        iwork[I_TINY_MIN_CORR_COEFF - 1] = 25;
    }
    for (r, v) in [
        (R_TOL_RESIDUAL_NORM, 1e99),
        (R_TOL_MAX_RESIDUAL, 1e99),
        (R_TOL_MAX_CORRECTION, 1e99),
        (R_TARGET_CORR_FACTOR, 0.9),
        (R_SCALE_CORRECTION_NORM, 2.0),
        (R_CORR_PARAM_FACTOR, 10.0),
        (R_SCALE_MAX_CORRECTION, 1e99),
        (R_CORR_NORM_JUMP_LIMIT, 1e99),
        (R_MAX_CORR_JUMP_LIMIT, 1e99),
        (R_RESID_NORM_JUMP_LIMIT, 1e99),
        (R_MAX_RESID_JUMP_LIMIT, 1e99),
        (R_MIN_CORR_COEFF, 1e-3),
        (R_SLOPE_ALERT_LEVEL, 1.0),
        (R_SLOPE_CRISIS_LEVEL, 1.0),
        (R_TINY_CORR_FACTOR, 2.0),
    ] {
        if work[r - 1] == 0.0 {
            work[r - 1] = v;
        }
    }

    let dbg_msg = iwork[I_DEBUG - 1] != 0;
    let mut tol_residual_norm = work[R_TOL_RESIDUAL_NORM - 1];
    let mut tol_max_residual = work[R_TOL_MAX_RESIDUAL - 1];
    let tol_max_correction = work[R_TOL_MAX_CORRECTION - 1];
    let tol_abs_slope_min = work[R_TOL_ABS_SLOPE_MIN - 1];
    let tol_corr_resid_product = work[R_TOL_CORR_RESID_PRODUCT - 1];
    let min_corr_coeff = work[R_MIN_CORR_COEFF - 1];

    let max_iter_for_enforce_resid_tol =
        iwork[I_MAX_ITER_FOR_ENFORCE_RESID_TOL - 1];
    let max_iter_for_resid_tol2 = iwork[I_MAX_ITER_FOR_RESID_TOL2 - 1];
    let max_iter_for_resid_tol3 = iwork[I_MAX_ITER_FOR_RESID_TOL3 - 1];
    let caller_id = iwork[I_CALLER_ID - 1];

    if ldy < nz && nsec > 0 {
        return NewtonOutcome {
            convergence_failure: false,
            ierr: -1,
        };
    }

    let mut idiag = 1_i32;
    let ndiag;
    if matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
        ndiag = 3 * nvar;
    } else if matrix_type == SQUARE_MATRIX_TYPE {
        ndiag = neq;
    } else {
        idiag = (mujac + 1) as i32;
        ndiag = mljac + mujac + 1;
    }
    let ld_a = ndiag;

    // pointers (`:1380-1476`)
    let mut i = NUM_WORK_PARAMS;
    let a = i;
    i += ndiag * neq;
    let xsave = i;
    i += neq;
    let dxsave = i;
    i += neq;
    let b = i;
    i += neq;
    let b_init = i;
    i += neq;
    let grad_f = i;
    i += neq;
    let rhs = i;
    i += neq;
    let xder = i;
    i += neq;
    let dx = i;
    i += neq;
    let lay = Layout {
        a,
        xsave,
        dxsave,
        b,
        b_init,
        grad_f,
        rhs,
        xder,
        dx,
        end: i,
    };
    if lay.end > lwork {
        println!(
            "newton: lwork is too small.  must be at least {:6}   but is \
             only  {:6}{:6}{:6}{:6}{:6}",
            lay.end, lwork, neq, ndiag, ld_af, nsec
        );
        return NewtonOutcome {
            convergence_failure: false,
            ierr: -1,
        };
    }
    let ipiv_ofs = NUM_IWORK_PARAMS;
    if ipiv_ofs + neq > liwork {
        println!(
            "newton: liwork is too small.  must be at least {:6}   but is \
             only {:6}",
            ipiv_ofs + neq + 1,
            liwork
        );
        return NewtonOutcome {
            convergence_failure: false,
            ierr: -1,
        };
    }
    if matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
        // the layout self-test of `:1445-1457`
        let k = 2 * nvar * neq - nvar * nvar;
        for ii in 1..=nvar {
            for jj in 1..=nvar {
                let pos = a + k + nvar * (jj - 1) + ii - 1;
                let off = a
                    + nvar * neq
                    + nvar * nvar * (nz - 1)
                    + (jj - 1) * nvar
                    + (ii - 1);
                work[off] = (ii * 100 + jj) as f64;
                assert!(
                    work[off] == work[pos],
                    "mesa_error: pointers self-test in mod_newton.f90:1454"
                );
            }
        }
    }

    let mut ctx = Ctx {
        nz,
        nvar,
        neq,
        ld_af,
        matrix_type,
        mljac,
        mujac,
        nsec,
        ndiag,
        tol_correction_norm,
        x: x1,
        xold: xold1,
        xscale: xscale1,
        equ: equ1,
        af: af1,
        work,
        iwork,
        procs,
        decsol,
        decsolblk,
        lay,
        ipiv_ofs,
        iiter,
        dbg_msg,
        caller_id,
        coeff: 0.0,
        slope: 0.0,
        f: 0.0,
        residual_norm: 0.0,
        max_residual: 0.0,
        correction_norm: 0.0,
        max_correction: 0.0,
        min_corr_coeff,
        do_mtx_timing,
        convergence_failure: false,
        a_in_af: false,
        ld_a,
        idiag,
        overlay_af: false,
        info: 0,
    };

    if ctx.iwork[I_DO_CORE_DUMP - 1] != 0 {
        ctx.newton_core_dump();
        return NewtonOutcome {
            convergence_failure: false,
            ierr,
        };
    }

    let mut passed_tol_tests = false;
    ctx.convergence_failure = false;
    ctx.coeff = 1.0;
    for v in ctx.xscale.iter_mut() {
        *v = 1.0;
    }

    ctx.residual_norm = 0.0;
    ctx.max_residual = 0.0;
    let mut corr_norm_min = 1e99_f64;
    let mut max_corr_min = 1e99_f64;
    let mut max_resid_min = 1e99_f64;
    let mut resid_norm_min = 1e99_f64;
    let mut correction_factor: f64;

    ctx.recompute_dx();

    {
        let (lay_dx, n) = (ctx.lay.dx, ctx.neq);
        let dxs = &mut ctx.work[lay_dx..lay_dx + n];
        ierr = ctx.procs.xdomain(iiter, nvar, nz, ctx.x, dxs, ctx.xold);
    }
    if ierr != 0 {
        if dbg_msg {
            println!("newton failure: xdomain returned ierr {ierr}");
        }
        return NewtonOutcome {
            convergence_failure: true,
            ierr,
        };
    }
    ierr = ctx.procs.set_xscale(nvar, nz, ctx.xold, ctx.xscale);
    if ierr != 0 {
        if dbg_msg {
            println!("newton failure: set_xscale returned ierr {ierr}");
        }
        return NewtonOutcome {
            convergence_failure: true,
            ierr,
        };
    }
    ierr = ctx.setequ();
    if ierr != 0 {
        if dbg_msg {
            println!("newton failure: setequ returned ierr {ierr}");
        }
        return NewtonOutcome {
            convergence_failure: true,
            ierr,
        };
    }
    match ctx.procs.size_equ(iiter, nvar, nz, ctx.equ) {
        Ok((rn, mr)) => {
            ctx.residual_norm = rn;
            ctx.max_residual = mr;
        }
        Err(e) => {
            if dbg_msg {
                println!("newton failure: size_equ returned ierr {e}");
            }
            return NewtonOutcome {
                convergence_failure: true,
                ierr: e,
            };
        }
    }
    let mut first_try = true;
    iiter = 1;
    ctx.iiter = iiter;
    let max_tries = ctx.iwork[I_MAX_TRIES - 1].abs();
    let mut tiny_corr_cnt = 0_i32;
    let _ = tiny_corr_cnt;

    let _max_iterations_for_jacobian =
        if ctx.iwork[I_MAX_ITERATIONS_FOR_JACOBIAN - 1] == 0 {
            1_000_000
        } else {
            ctx.iwork[I_MAX_ITERATIONS_FOR_JACOBIAN - 1]
        };
    tiny_corr_cnt = 0;

    while !passed_tol_tests {
        if dbg_msg && first_try {
            println!();
        }

        if iiter >= max_iter_for_enforce_resid_tol {
            if iiter >= max_iter_for_resid_tol2 {
                if iiter >= max_iter_for_resid_tol3 {
                    tol_residual_norm = 1e200;
                    tol_max_residual = 1e200;
                } else {
                    tol_residual_norm = ctx.work[R_TOL_RESIDUAL_NORM3 - 1];
                    tol_max_residual = ctx.work[R_TOL_MAX_RESIDUAL3 - 1];
                }
            } else {
                tol_residual_norm = ctx.work[R_TOL_RESIDUAL_NORM2 - 1];
                tol_max_residual = ctx.work[R_TOL_MAX_RESIDUAL2 - 1];
            }
        }
        let tols = Tols {
            residual_norm: tol_residual_norm,
            max_residual: tol_max_residual,
            max_correction: tol_max_correction,
        };

        ctx.overlay_af = ctx.min_corr_coeff == 1.0
            && (matrix_type == BANDED_MATRIX_TYPE
                || matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE);

        if ctx.overlay_af {
            ctx.a_in_af = true;
            ctx.ld_a = ld_af;
            if matrix_type == BANDED_MATRIX_TYPE {
                ctx.idiag = (mljac + mujac + 1) as i32;
            }
        } else {
            ctx.idiag = (mujac + 1) as i32;
        }

        let ierr_sm = ctx.setmatrix();
        if ierr_sm != 0 {
            let any_dx = ctx.dx_slice().iter().any(|&v| v != 0.0);
            if any_dx {
                ctx.write_msg(
                    "setmatrix returned ierr /= 0; retry with dx = 0.",
                );
                for k in 0..neq {
                    ctx.x[k] = ctx.xold[k];
                }
                for k in 0..neq {
                    ctx.work[ctx.lay.dx + k] = 0.0;
                }
                iiter += 1;
                ctx.iiter = iiter;
                first_try = false;
                continue;
            }
            ctx.write_msg(
                "setmatrix returned ierr /= 0; dx already = 0, so give up.",
            );
            ctx.convergence_failure = true;
            ierr = ierr_sm;
            break;
        }
        ierr = 0;
        ctx.iwork[I_NUM_JACOBIANS - 1] += 1;

        if !ctx.solve_equ() {
            let msg = format!("info{ierr:5}   bad_matrix");
            ctx.oops(&msg);
            break;
        }
        ctx.iwork[I_NUM_SOLVES - 1] += 1;

        // inspectB
        {
            let lb = ctx.lay.b;
            let bs = &ctx.work[lb..lb + neq];
            ierr = ctx.procs.inspect_b(iiter, nvar, nz, ctx.x, bs, ctx.xscale);
        }
        if ierr != 0 {
            ctx.oops("inspectB returned ierr");
            break;
        }

        // sizeB
        {
            let lb = ctx.lay.b;
            let bs = &ctx.work[lb..lb + neq];
            match ctx.procs.size_b(iiter, nvar, nz, ctx.x, bs, ctx.xscale) {
                Ok((mc, cn)) => {
                    ctx.max_correction = mc;
                    ctx.correction_norm = cn;
                    ierr = 0;
                }
                Err(e) => ierr = e,
            }
        }
        if ierr != 0 {
            ctx.oops("correction rejected by sizeB");
            break;
        }
        ctx.correction_norm = ctx.correction_norm.abs();
        ctx.max_correction = ctx.max_correction.abs();
        corr_norm_min = fmin(ctx.correction_norm, corr_norm_min);
        max_corr_min = fmin(ctx.max_correction, max_corr_min);

        if is_bad(ctx.correction_norm) || is_bad(ctx.max_correction) {
            ctx.oops(
                "bad result from sizeb -- correction info either NaN or Inf",
            );
            break;
        }

        if ctx.correction_norm
            > ctx.work[R_CORR_PARAM_FACTOR - 1]
                * ctx.work[R_SCALE_CORRECTION_NORM - 1]
            && ctx.iwork[I_TRY_REALLY_HARD - 1] == 0
        {
            ctx.oops("avg corr too large");
            break;
        }

        correction_factor = 1.0;
        if ctx.correction_norm * correction_factor
            > ctx.work[R_SCALE_CORRECTION_NORM - 1]
        {
            correction_factor =
                ctx.work[R_SCALE_CORRECTION_NORM - 1] / ctx.correction_norm;
        }
        if ctx.max_correction * correction_factor
            > ctx.work[R_SCALE_MAX_CORRECTION - 1]
        {
            correction_factor =
                ctx.work[R_SCALE_MAX_CORRECTION - 1] / ctx.max_correction;
        }

        // Bdomain
        {
            let (lb, n) = (ctx.lay.b, neq);
            let bs = &mut ctx.work[lb..lb + n];
            ierr = ctx.procs.bdomain(
                iiter,
                nvar,
                nz,
                bs,
                ctx.x,
                ctx.xscale,
                &mut correction_factor,
            );
        }
        if ierr != 0 {
            ctx.oops("correction rejected by Bdomain");
            break;
        }

        let slope = if ctx.min_corr_coeff < 1.0 {
            // gradient of f = equ<dot>jacobian
            let (lg, n) = (ctx.lay.grad_f, neq);
            let mut grad = vec![0.0_f64; n];
            if matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
                let nb = nvar * neq;
                let (ublk, rest): (Vec<f64>, Vec<f64>);
                {
                    let a_src: &[f64] = if ctx.a_in_af {
                        &ctx.af[..3 * nb]
                    } else {
                        &ctx.work[ctx.lay.a..ctx.lay.a + 3 * nb]
                    };
                    ublk = a_src[..nb].to_vec();
                    rest = a_src[nb..3 * nb].to_vec();
                }
                let dblk = &rest[..nb];
                let lblk = &rest[nb..];
                block_multiply_xa(
                    nvar, nz, lblk, dblk, &ublk, ctx.equ, &mut grad,
                );
            } else if matrix_type == SQUARE_MATRIX_TYPE {
                let a_src: Vec<f64> = if ctx.a_in_af {
                    ctx.af[..n * n].to_vec()
                } else {
                    ctx.work[ctx.lay.a..ctx.lay.a + n * n].to_vec()
                };
                multiply_xa(n, &a_src, ctx.equ, &mut grad);
            } else {
                let ld = ctx.ld_a;
                let a_src: Vec<f64> = if ctx.a_in_af {
                    ctx.af[..ld * n].to_vec()
                } else {
                    ctx.work[ctx.lay.a..ctx.lay.a + ld * n].to_vec()
                };
                band_multiply_xa(
                    n, mljac, mujac, &a_src, ld, ctx.equ, &mut grad,
                );
            }
            ctx.work[lg..lg + n].copy_from_slice(&grad);

            let mut sl = ctx.eval_slope();
            if is_bad(sl) || sl > 0.0 {
                sl = 0.0;
                ctx.min_corr_coeff = 1.0;
            }
            sl
        } else {
            0.0
        };
        ctx.slope = slope;

        let (f_new, coeff_new, ierr_adj, err_msg) =
            ctx.adjust_correction(ctx.min_corr_coeff, correction_factor, slope);
        ctx.f = f_new;
        ctx.coeff = coeff_new;
        ierr = ierr_adj;
        if ierr != 0 {
            ctx.oops(&err_msg);
            break;
        }

        if ctx.coeff > ctx.work[R_TINY_CORR_FACTOR - 1] * ctx.min_corr_coeff {
            tiny_corr_cnt = 0;
        } else {
            tiny_corr_cnt += 1;
        }

        match ctx.procs.size_equ(iiter, nvar, nz, ctx.equ) {
            Ok((rn, mr)) => {
                ctx.residual_norm = rn;
                ctx.max_residual = mr;
                ierr = 0;
            }
            Err(e) => ierr = e,
        }
        if ierr != 0 {
            ctx.oops("size_equ returned ierr");
            break;
        }
        if is_bad(ctx.residual_norm) {
            ctx.oops("residual_norm is a bad number (NaN or Infinity)");
            break;
        }
        if is_bad(ctx.max_residual) {
            ctx.oops("max_residual is a bad number (NaN or Infinity)");
            break;
        }
        ctx.residual_norm = ctx.residual_norm.abs();
        ctx.max_residual = ctx.max_residual.abs();
        resid_norm_min = fmin(ctx.residual_norm, resid_norm_min);
        max_resid_min = fmin(ctx.max_residual, max_resid_min);

        let coeff = ctx.coeff;
        if ctx.max_correction > tol_max_correction * coeff
            || ctx.max_residual > tol_max_residual * coeff
        {
            passed_tol_tests = false;
        } else {
            passed_tol_tests = (ctx.correction_norm
                <= tol_correction_norm * coeff
                && ctx.residual_norm <= tol_residual_norm * coeff)
                || (slope.abs() <= tol_abs_slope_min
                    && ctx.correction_norm * ctx.residual_norm
                        <= tol_corr_resid_product * coeff * coeff);
        }

        if !passed_tol_tests {
            if iiter >= max_tries {
                if dbg_msg {
                    let mut message = ctx.get_message(&tols);
                    message.push_str(" -- give up");
                    ctx.write_msg(&message);
                }
                ctx.convergence_failure = true;
                break;
            } else if ctx.iwork[I_TRY_REALLY_HARD - 1] == 0 {
                if coeff < fmin(ctx.min_corr_coeff, correction_factor) {
                    ctx.oops("coeff too small");
                    break;
                } else if ctx.correction_norm > tol_correction_norm * coeff
                    && ctx.correction_norm
                        > ctx.work[R_CORR_NORM_JUMP_LIMIT - 1] * corr_norm_min
                    && !first_try
                {
                    ctx.oops("avg correction jumped");
                    break;
                } else if ctx.residual_norm > tol_residual_norm * coeff
                    && ctx.residual_norm
                        > ctx.work[R_RESID_NORM_JUMP_LIMIT - 1] * resid_norm_min
                    && !first_try
                {
                    ctx.oops("avg residual jumped");
                    break;
                } else if ctx.max_correction > tol_max_correction * coeff
                    && ctx.max_correction
                        > ctx.work[R_MAX_CORR_JUMP_LIMIT - 1] * max_corr_min
                    && !first_try
                {
                    ctx.oops("max correction jumped");
                    break;
                } else if ctx.residual_norm > tol_residual_norm * coeff
                    && ctx.max_residual
                        > ctx.work[R_MAX_RESID_JUMP_LIMIT - 1] * max_resid_min
                    && !first_try
                {
                    ctx.oops("max residual jumped");
                    break;
                } else if tiny_corr_cnt >= ctx.iwork[I_TINY_MIN_CORR_COEFF - 1]
                    && ctx.min_corr_coeff < 1.0
                {
                    ctx.oops("tiny corrections");
                    break;
                }
            }
        }

        if dbg_msg {
            if !passed_tol_tests {
                let message = ctx.get_message(&tols);
                ctx.write_msg(&message);
            } else if iiter < ctx.iwork[I_ITERMIN - 1] {
                ctx.write_msg("iiter < itermin");
            } else {
                ctx.write_msg("okay!");
            }
        }

        if passed_tol_tests && iiter + 1 < max_tries {
            let itermin = ctx.iwork[I_ITERMIN - 1];
            let force_iter_value =
                ctx.procs.force_another_iteration(iiter, itermin);
            if force_iter_value > 0 {
                passed_tol_tests = false;
                tiny_corr_cnt = 0;
                corr_norm_min = 1e99;
                resid_norm_min = 1e99;
                max_corr_min = 1e99;
                max_resid_min = 1e99;
            } else if force_iter_value < 0 {
                ctx.oops("force iter");
                ctx.convergence_failure = true;
                break;
            }
        }

        iiter += 1;
        ctx.iiter = iiter;
        first_try = false;
    }

    let _ = (&ctx.lay.rhs, &ctx.lay.b_init, ctx.ld_af);
    NewtonOutcome {
        convergence_failure: ctx.convergence_failure,
        ierr,
    }
}

impl<P: NewtonProcs, D: Decsol, DB: DecsolBlk> Ctx<'_, P, D, DB> {
    /// `newton_core_dump` (`:1322-1378`). Upstream writes `dx` and `xold`
    /// with `x(j, k)`; reproduced as written.
    fn newton_core_dump_lines(&self) -> Vec<String> {
        let mut lines = vec![
            String::from(" newton core dump"),
            format!("{:>20}{:16}", "nz", self.nz),
            format!("{:>20}{:16}", "nvar", self.nvar),
            format!("{:>20}{:16}", "mljac", self.mljac),
            format!("{:>20}{:16}", "mujac", self.mujac),
            format!("{:>20}{:16}", "liwork", self.iwork.len()),
            format!("{:>20}{:16}", "lwork", self.work.len()),
            format!("{:>20}{:16}", "nsec", self.nsec),
            format!("{:>20}{:16}", "ldAF", self.ld_af),
            format!("{:>20}{:16}", "ndiag", self.ndiag),
            format!(
                "{:>20}{:26.16e}",
                "tol_correction_norm", self.tol_correction_norm
            ),
        ];
        for k in 1..=self.nz {
            for j in 1..=self.nvar {
                let p = self.fx(j, k);
                lines.push(format!(
                    "{:>20}{:6} {:6} {:26.16e}",
                    "x", j, k, self.x[p]
                ));
                lines.push(format!(
                    "{:>20}{:6} {:6} {:26.16e}",
                    "dx", j, k, self.x[p]
                ));
                lines.push(format!(
                    "{:>20}{:6} {:6} {:26.16e}",
                    "xold", j, k, self.x[p]
                ));
            }
        }
        lines
    }

    fn newton_core_dump(&self) {
        for line in self.newton_core_dump_lines() {
            println!("{line}");
        }
    }
}

/// `lapack` of `mtx/public/mtx_def.f90:25`.
pub const LAPACK: i32 = 1;

/// Arguments of [`do_newton_wrapper`] that [`NewtonArgs`] lacks.
pub struct WrapperArgs<'a> {
    /// `which_decsol`.
    pub which_decsol: i32,
    /// `lrd`: size of the decomposition real work array.
    pub lrd: usize,
    /// `lid`: size of the decomposition integer work array.
    pub lid: usize,
    /// `AF`: factored-matrix storage, reallocated when too small.
    pub af: &'a mut Vec<f64>,
}

/// `do_newton_wrapper` (`mod_newton.f90:33-254`) and `newton`
/// (`num_newton.dek:6-135`, which only forwards to it): checks the matrix
/// solver choice and the sizes of its work arrays, sizes `AF`, and calls
/// [`do_newton`]. `args.af1` and `args.ld_af` are replaced by the wrapper's
/// own `AF` and `ldAF`; `args.neq` by `nvar*nz`. Returns the outcome with
/// `ierr` of `-1` for the two argument errors (`:117-132`).
///
/// `lapack_work_sizes` (`mtx_dble_decsol.dek:41-46`) ignores its `n`, which
/// upstream leaves unset here, and returns zero sizes; they are used as zero.
#[must_use]
pub fn do_newton_wrapper<P: NewtonProcs, D: Decsol, DB: DecsolBlk>(
    args: NewtonArgs<'_>,
    wrap: &mut WrapperArgs<'_>,
    procs: &mut P,
    decsol: &mut D,
    decsolblk: &mut DB,
) -> NewtonOutcome {
    let do_test_timing = args.work[R_TEST_TIME - 1] != 0.0;
    args.work[R_TEST_TIME - 1] = 0.0;
    if wrap.which_decsol != LAPACK {
        println!("newton: unknown value for matrix solver option");
        return NewtonOutcome {
            convergence_failure: false,
            ierr: -1,
        };
    }
    // Deferred bug #1367: upstream passes an unset n to lapack_work_sizes,
    // which ignores it.
    let (need_lrd, need_lid) = (0_usize, 0_usize);
    if need_lrd > wrap.lrd || need_lid > wrap.lid {
        println!("bad lrd or lid for newton");
        println!("need_lrd {need_lrd:9}");
        println!("     lrd {:9}", wrap.lrd);
        println!("need_lid {need_lid:9}");
        println!("     lid {:9}", wrap.lid);
        return NewtonOutcome {
            convergence_failure: false,
            ierr: -1,
        };
    }
    let neqns = args.nvar * args.nz;
    let ld_af = if args.matrix_type == BLOCK_TRIDIAG_DBLE_MATRIX_TYPE {
        3 * args.nvar
    } else if args.matrix_type == SQUARE_MATRIX_TYPE {
        neqns
    } else {
        2 * args.mljac + args.mujac + 1
    };
    if wrap.af.len() < ld_af * neqns {
        wrap.af.clear();
        wrap.af.shrink_to_fit();
    }
    if wrap.af.is_empty() {
        *wrap.af = vec![0.0; (ld_af + 2) * (neqns + 200)];
    }
    let t0 = std::time::Instant::now();
    let NewtonArgs {
        nz,
        nvar,
        x1,
        xold1,
        matrix_type,
        mljac,
        mujac,
        tol_correction_norm,
        xscale1,
        equ1,
        ldy,
        nsec,
        work,
        iwork,
        ..
    } = args;
    let out = do_newton(
        NewtonArgs {
            nz,
            nvar,
            x1,
            xold1,
            af1: &mut wrap.af[..],
            ld_af,
            neq: neqns,
            matrix_type,
            mljac,
            mujac,
            tol_correction_norm,
            xscale1,
            equ1,
            ldy,
            nsec,
            work: &mut *work,
            iwork,
        },
        procs,
        decsol,
        decsolblk,
    );
    if do_test_timing {
        work[R_TEST_TIME - 1] += t0.elapsed().as_secs_f64();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        default_enter_setmatrix, default_exit_setmatrix,
        default_failed_in_setmatrix, default_set_xscale, Ctx, Decsol,
        DecsolBlk, Layout, NewtonProcs, Tols,
    };
    use crate::num_def::{
        I_MODEL_NUMBER, NUM_IWORK_PARAMS, NUM_WORK_PARAMS, R_DT,
        SQUARE_MATRIX_TYPE,
    };

    struct NoopProcs;
    impl NewtonProcs for NoopProcs {
        fn eval_equations(
            &mut self,
            _iter: i32,
            _nvar: usize,
            _nz: usize,
            _x: &[f64],
            _xscale: &[f64],
            _equ: &mut [f64],
        ) -> i32 {
            0
        }
    }
    struct NoopDecsol;
    impl Decsol for NoopDecsol {
        fn decsol(
            &mut self,
            _iop: i32,
            _n: usize,
            _ndim: usize,
            _a: &mut [f64],
            _ml: usize,
            _mu: usize,
            _b: &mut [f64],
            _ip: &mut [i32],
        ) -> i32 {
            0
        }
    }
    impl DecsolBlk for NoopDecsol {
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
            0
        }
    }

    #[test]
    fn default_newton_callbacks_match_documented_formulas() {
        let xold = [0.5_f64, -3.25];
        let mut xscale = [0.0_f64; 2];
        assert_eq!(default_set_xscale(2, 1, &xold, &mut xscale), 0);
        assert_eq!(xscale, [1.0, 3.25]);

        let mut xder = [0.0_f64; 2];
        let mut idiag = 0;
        assert_eq!(
            default_enter_setmatrix(
                1,
                2,
                1,
                2,
                &xold,
                &xold,
                &xscale,
                &mut xder,
                2,
                &mut [],
                &mut idiag
            ),
            Ok(true)
        );
        assert_eq!(xder[0], 1.0e-7 * (1.0 + 0.5));
        assert_eq!(xder[1], 1.0e-7 * (3.25 + 3.25));
        assert_eq!(
            default_exit_setmatrix(
                1,
                2,
                1,
                2,
                &mut [],
                2,
                &mut [],
                &mut idiag,
                &xscale
            ),
            0
        );
        assert_eq!(default_failed_in_setmatrix(1), 0);
    }

    #[test]
    fn ctx_helpers_format_messages_dump_and_oops_state() {
        let mut x = [1.5_f64, -2.0];
        let mut xold = [1.0_f64, -1.0];
        let mut xscale = [1.0_f64, 2.0];
        let mut equ = [0.1_f64, -0.2];
        let mut af = [0.0_f64; 4];
        let mut work = vec![0.0_f64; NUM_WORK_PARAMS + 4];
        let mut iwork = vec![0_i32; NUM_IWORK_PARAMS];
        iwork[I_MODEL_NUMBER - 1] = 4;
        work[R_DT - 1] = 3.155_814_998_4e7;
        // grad_f = [2.0, -3.0], b = [4.0, 5.0] -> slope = 8 - 15 = -7.
        let grad_ofs = NUM_WORK_PARAMS;
        let b_ofs = NUM_WORK_PARAMS + 2;
        work[grad_ofs] = 2.0;
        work[grad_ofs + 1] = -3.0;
        work[b_ofs] = 4.0;
        work[b_ofs + 1] = 5.0;
        let mut procs = NoopProcs;
        let mut d1 = NoopDecsol;
        let mut d2 = NoopDecsol;
        let mut ctx = Ctx {
            nz: 1,
            nvar: 2,
            neq: 2,
            ld_af: 2,
            matrix_type: SQUARE_MATRIX_TYPE,
            mljac: 0,
            mujac: 0,
            nsec: 0,
            ndiag: 2,
            tol_correction_norm: 1.0e-3,
            x: &mut x,
            xold: &mut xold,
            xscale: &mut xscale,
            equ: &mut equ,
            af: &mut af,
            work: &mut work,
            iwork: &mut iwork,
            procs: &mut procs,
            decsol: &mut d1,
            decsolblk: &mut d2,
            lay: Layout {
                a: 0,
                xsave: 0,
                dxsave: 0,
                b: b_ofs,
                b_init: 0,
                grad_f: grad_ofs,
                rhs: 0,
                xder: 0,
                dx: 0,
                end: NUM_WORK_PARAMS + 4,
            },
            ipiv_ofs: 0,
            iiter: 2,
            dbg_msg: true,
            caller_id: 0,
            coeff: 1.0,
            slope: -7.0,
            f: 0.025,
            residual_norm: 1.0e-4,
            max_residual: 2.0e-4,
            correction_norm: 1.0e-4,
            max_correction: 2.0e-4,
            min_corr_coeff: 0.1,
            do_mtx_timing: false,
            convergence_failure: false,
            a_in_af: false,
            ld_a: 2,
            idiag: 0,
            overlay_af: false,
            info: 0,
        };
        assert_eq!(ctx.eval_slope(), -7.0);
        let tols = Tols {
            residual_norm: 1.0e-3,
            max_residual: 1.0e-3,
            max_correction: 1.0e-3,
        };
        assert_eq!(ctx.get_message(&tols), "out of tries");
        ctx.correction_norm = 2.0e-3;
        assert_eq!(ctx.get_message(&tols), "avg corr");
        let msg_line = ctx.write_msg_line("status check");
        assert!(msg_line.contains("status check"));
        assert!(msg_line.contains("lg dt/yr  0.00"));
        ctx.write_msg("status check");
        ctx.oops("failed step  ");
        assert!(ctx.convergence_failure);
        let dump = ctx.newton_core_dump_lines();
        assert_eq!(dump[0], " newton core dump");
        assert_eq!(dump.len(), 11 + 6);
        assert!(dump[11].contains('x'));
        ctx.newton_core_dump();
    }
}
