//! Rosenbrock integrators as in `num/private/mod_rosenbrock.f`: `do_rodas`
//! (argument checks and work-array layout), `roscor` (the integration loop)
//! and the seven `do_ros*` and `do_rodas*` wrappers (`ros2`, `rose2`,
//! `ros3p`, `ros3pl`, `rodas3`, `rodas4`, `rodasp`), together with the
//! public entries of `num_ros2.dek` and the like, which only forward.
//!
//! `work` keeps the Fortran layout from `work(21)` (see
//! [`calculate_work_sizes`]); `ak` has room for `ns_max` stages, so the
//! banded finite-difference Jacobian, which writes and reads `ak(:,2)` and
//! `ak(:,3)` whatever the stage count, stays inside the allocation as
//! upstream does (#1419). `ia`, `ja` and `ip` of the sparse and pivot storage are
//! owned by `roscor`. Fortran subscripts are 1-based in comments and 0-based
//! in the code. Messages upstream writes to unit `lout` are not reproduced.
//!
//! The upstream argument lists are grouped into [`RodasSetup`] and
//! [`RodasBlk`], and the user procedures (`fcn`, `jac`, `sjac`, `dfx`, `mas`,
//! `solout` and the block-tridiagonal variants) form the trait
//! [`RosProcs`]; none of this changes the arithmetic.

#![allow(clippy::many_single_char_names)]

use crate::dense_output::{contro3, contro4};
use crate::mod_dc_decsol::{
    decomr, decsol_done, slvrod, BlockArgs, Decsols, HairerDims, SparseArgs,
};
use crate::mod_dop853::{fsign, InterpY};
use crate::mod_newton::{Decsol, DecsolBlk};
use spyres_autodiff::{f_max_mesa, f_min_mesa};

// Operand order of every Fortran `min`/`max` in `roscor` follows the reference
// object (`minsd`/`maxsd dst, src`; a NaN or a tie gives `src`), checked in
// `mod_rosenbrock.o` of the MESA 26.4.1 build: `hmaxn` 0x1df7, `h` 0x1e32 and
// 0x273f, `max(1d-5, .)` 0x244e, 0x34d2 and 0x59a2, `max(|y|,|ynew|)` 0x4b9d
// (the array behind `dst` is inferred from the load order, not proven),
// `fac` 0x5ed3 and 0x5edc, `facgus` 0x624e..0x6257, `erracc` 0x6275 and
// `min(|hnew|,|h|)` 0x6591.
use crate::ros_coeffs::{
    rodas3_coeffs, rodas4_coeffs, rodasp_coeffs, ros2_coeffs, ros3p_coeffs,
    ros3pl_coeffs, rose2_coeffs, RosCoeffs,
};
use crate::NumError;
use spyres_math::pow;
use spyres_mtx::SparseFormat;

/// `ns_max` (`mod_rosenbrock.f:30`): the largest stage count.
pub const NS_MAX: usize = 8;

/// Dense-output evaluator (`contro3` or `contro4`).
pub type Contro = fn(usize, f64, &[f64], &[i32]) -> (f64, i32);

/// A coefficient routine (`ros2_coeffs`, ...).
pub type Coeffs = fn(usize) -> Result<RosCoeffs, NumError>;

/// User procedures of `num_fcn.dek`, `num_fcn_blk_dble.dek`, `num_jac.dek`,
/// `num_jac_blk_dble.dek`, `num_sjac.dek`, `num_dfx.dek`, `num_mas.dek` and
/// `num_solout.dek`. `rpar` and `ipar` belong to the implementor. A nonzero
/// return of `fcn`, `jac`, `sjac`, `dfx` and the block variants is `ierr`.
pub trait RosProcs {
    /// `fcn(n, x, h, y, f, ..., ierr)`.
    fn fcn(
        &mut self,
        n: usize,
        x: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32;
    /// `fcn_blk_dble(n, caller_id, nvar, nz, x, h, y, f, ..., ierr)`.
    #[allow(clippy::too_many_arguments)]
    fn fcn_blk_dble(
        &mut self,
        n: usize,
        caller_id: i32,
        nvar: usize,
        nz: usize,
        x: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32;
    /// `jac(n, x, h, y, f, dfdy, ldfy, ..., ierr)`, `dfdy(ldfy, n)`.
    #[allow(clippy::too_many_arguments)]
    fn jac(
        &mut self,
        n: usize,
        x: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
        dfdy: &mut [f64],
        ldfy: usize,
    ) -> i32;
    /// `jac_blk_dble(n, caller_id, nvar, nz, x, h, y, f, lblk, dblk, ublk,
    /// ..., ierr)`.
    #[allow(clippy::too_many_arguments)]
    fn jac_blk_dble(
        &mut self,
        n: usize,
        caller_id: i32,
        nvar: usize,
        nz: usize,
        x: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
        lblk: &mut [f64],
        dblk: &mut [f64],
        ublk: &mut [f64],
    ) -> i32;
    /// `sjac(n, x, h, y, f, nzmax, ia, ja, values, ..., ierr)`.
    #[allow(clippy::too_many_arguments)]
    fn sjac(
        &mut self,
        n: usize,
        x: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
        nzmax: usize,
        ia: &mut [usize],
        ja: &mut [usize],
        values: &mut [f64],
    ) -> i32;
    /// `dfx(n, x, y, fx, ..., ierr)`.
    fn dfx(&mut self, n: usize, x: f64, y: &[f64], fx: &mut [f64]) -> i32;
    /// `mas(n, am, lmas, ...)`, `am(lmas, n)`.
    fn mas(&mut self, n: usize, am: &mut [f64], lmas: usize);
    /// `solout(nr, xold, x, n, y, rwork, iwork, interp_y, ..., irtrn)`;
    /// `irtrn` is `intent(out)` upstream, so a `solout` that leaves it alone
    /// keeps the value the solver set. Negative stops the integration.
    #[allow(clippy::too_many_arguments)]
    fn solout(
        &mut self,
        nr: i32,
        xold: f64,
        x: f64,
        n: usize,
        y: &mut [f64],
        rwork: &mut [f64],
        iwork: &mut [i32],
        interp_y: InterpY<'_>,
        irtrn: &mut i32,
    );
}

/// The numerical arguments of the `do_ros*` wrappers (`rodas_args.dek`).
#[derive(Debug, Clone, Copy)]
pub struct RodasSetup<'a> {
    /// Dimension of the system.
    pub n: usize,
    /// `ifcn`: 0 for an autonomous system.
    pub ifcn: i32,
    /// Final `x`.
    pub xend: f64,
    /// Maximal step size (0 selects `xend - x`).
    pub max_step_size: f64,
    /// Maximal number of steps (0 selects 100000).
    pub max_steps: i32,
    /// Relative tolerances.
    pub rtol: &'a [f64],
    /// Absolute tolerances.
    pub atol: &'a [f64],
    /// 0 for scalar tolerances.
    pub itol: i32,
    /// Lower bound on the solution.
    pub y_min: f64,
    /// Upper bound on the solution.
    pub y_max: f64,
    /// 0 for a finite-difference Jacobian.
    pub ijac: i32,
    /// Number of stored entries of a sparse Jacobian (0 for none).
    pub nzmax: usize,
    /// `isparse` storage format.
    pub isparse: i32,
    /// `mljac_in`.
    pub mljac_in: i32,
    /// `mujac_in`.
    pub mujac_in: i32,
    /// 0 for a finite-difference `df/dx`.
    pub idfx: i32,
    /// 0 for the identity mass matrix.
    pub imas: i32,
    /// Lower bandwidth of the mass matrix.
    pub mlmas: i32,
    /// Upper bandwidth of the mass matrix.
    pub mumas: i32,
    /// Nonzero to call `solout`.
    pub iout: i32,
    /// Output unit (messages are not reproduced).
    pub lout: i32,
}

/// Block-tridiagonal arguments of the `do_ros*` wrappers.
#[derive(Debug)]
pub struct RodasBlk<'a> {
    /// `caller_id, nvar, nz, lblk, dblk, ublk`.
    pub blk: BlockArgs<'a>,
    /// `uf_lblk`.
    pub uf_lblk: &'a mut [f64],
    /// `uf_dblk`.
    pub uf_dblk: &'a mut [f64],
    /// `uf_ublk`.
    pub uf_ublk: &'a mut [f64],
}

/// Indices (1-based) and sizes from `calculate_work_sizes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkSizes {
    /// `lwork`.
    pub lwork: i64,
    /// `liwork`.
    pub liwork: i64,
    /// `ieynew`.
    pub ieynew: i64,
    /// `iedy1`.
    pub iedy1: i64,
    /// `iedy`.
    pub iedy: i64,
    /// `ieak`.
    pub ieak: i64,
    /// `iefx`.
    pub iefx: i64,
    /// `iecon`.
    pub iecon: i64,
    /// `iejac`.
    pub iejac: i64,
    /// `iemas`.
    pub iemas: i64,
    /// `iee`.
    pub iee: i64,
    /// `iesj`.
    pub iesj: i64,
    /// `iesa`.
    pub iesa: i64,
    /// `ieip`.
    pub ieip: i64,
    /// `ieia`.
    pub ieia: i64,
    /// `ieja`.
    pub ieja: i64,
}

/// `calculate_work_sizes` (`mod_rosenbrock.f:575-600`).
#[must_use]
pub fn calculate_work_sizes(
    n: i64,
    ns_max: i64,
    ldjac: i64,
    nm1: i64,
    ldmas: i64,
    lde: i64,
    nzmax: i64,
) -> WorkSizes {
    let ieynew = 21;
    let iedy1 = ieynew + n;
    let iedy = iedy1 + n;
    let ieak = iedy + n;
    let iefx = ieak + n * ns_max;
    let iecon = iefx + n;
    let iejac = iecon + 2 + 5 * n;
    let iemas = iejac + n * ldjac;
    let iee = iemas + nm1 * ldmas;
    let iesj = iee + nm1 * lde;
    let iesa = iesj + nzmax;
    let lwork = iesa + nzmax - 1;
    let ieip = 21;
    let ieia = ieip + nm1;
    let ieja = ieia + n + 1;
    let liwork = ieja + nzmax - 1;
    WorkSizes {
        lwork,
        liwork,
        ieynew,
        iedy1,
        iedy,
        ieak,
        iefx,
        iecon,
        iejac,
        iemas,
        iee,
        iesj,
        iesa,
        ieip,
        ieia,
        ieja,
    }
}

#[inline]
const fn ix(ld: usize, i: usize, j: usize) -> usize {
    (i - 1) + (j - 1) * ld
}

fn is_bad(x: f64) -> bool {
    !x.is_finite()
}

/// gfortran `minval`: NaNs are skipped, NaN only when all are NaN.
fn minval(a: &[f64]) -> f64 {
    let mut r = f64::NAN;
    let mut found = false;
    for &v in a {
        if v.is_nan() {
            continue;
        }
        if !found || v < r {
            r = v;
            found = true;
        }
    }
    r
}

/// gfortran `maxval`: NaNs are skipped, NaN only when all are NaN.
fn maxval(a: &[f64]) -> f64 {
    let mut r = f64::NAN;
    let mut found = false;
    for &v in a {
        if v.is_nan() {
            continue;
        }
        if !found || v > r {
            r = v;
            found = true;
        }
    }
    r
}

fn to_usize(v: i32, what: &'static str) -> Result<usize, NumError> {
    usize::try_from(v).map_err(|_| NumError::InvalidParameter(what))
}

/// Parameters `do_rodas` passes to `roscor` beyond the arrays.
#[allow(clippy::struct_excessive_bools)]
#[doc(hidden)]
pub struct RosParams {
    /// Number of stages (`ns`).
    pub ns: usize,
    /// System dimension (`n`).
    pub n: usize,
    /// Maximal step size (`hmax`).
    pub hmax: f64,
    /// Machine rounding unit (`uround`).
    pub uround: f64,
    /// Linear-solver structure selector (`ijob`).
    pub ijob: i32,
    /// Step-size shrink bound (`fac1`).
    pub fac1: f64,
    /// Step-size growth bound (`fac2`).
    pub fac2: f64,
    /// Safety factor (`safe`).
    pub safe: f64,
    /// Autonomous ODE flag.
    pub autnms: bool,
    /// Implicit mass-matrix flag.
    pub implct: bool,
    /// Banded Jacobian flag.
    pub banded: bool,
    /// Predictive step controller flag (`pred`).
    pub pred: bool,
    /// Leading dimension of `fjac`.
    pub ldjac: usize,
    /// Leading dimension of `e1`.
    pub lde: usize,
    /// Leading dimension of `fmas`.
    pub ldmas: usize,
    /// Lower Jacobian bandwidth.
    pub mljac: usize,
    /// Upper Jacobian bandwidth.
    pub mujac: usize,
    /// Lower mass bandwidth.
    pub mlmas: usize,
    /// Upper mass bandwidth.
    pub mumas: usize,
    /// First-order auxiliary partition dimension (`m1`).
    pub m1: usize,
    /// Second-order block size (`m2`).
    pub m2: usize,
    /// Reduced differential dimension (`nm1`).
    pub nm1: usize,
    /// Error-estimator component count (`nerror`).
    pub nerror: usize,
    /// Maximal step limit (`nmax`).
    pub nmax: i32,
    /// Tolerance mode (`itol`).
    pub itol: i32,
    /// Lower solution bound (`y_min`).
    pub y_min: f64,
    /// Upper solution bound (`y_max`).
    pub y_max: f64,
    /// Jacobian callback selector (`ijac`).
    pub ijac: i32,
    /// Sparse nonzeros (`nzmax`).
    pub nzmax: usize,
    /// Sparse matrix format.
    pub isparse: SparseFormat,
    /// Explicit time-derivative callback selector (`idfx`).
    pub idfx: i32,
    /// Dense-output callback selector (`iout`).
    pub iout: i32,
}

/// The step statistics `iwork(14:20)`.
#[derive(Debug, Default, Clone, Copy)]
#[doc(hidden)]
pub struct RosStats {
    /// Function evaluations.
    pub nfcn: i32,
    /// Jacobian evaluations.
    pub njac: i32,
    /// Attempted steps.
    pub nstep: i32,
    /// Accepted steps.
    pub naccpt: i32,
    /// Rejected steps.
    pub nrejct: i32,
    /// LU decompositions.
    pub ndec: i32,
    /// Linear solves.
    pub nsol: i32,
}

/// Work arrays of `roscor`, all slices of `work` and `iwork`.
#[doc(hidden)]
pub struct RosArrays<'a> {
    /// Trial state (`ynew`).
    pub ynew: &'a mut [f64],
    /// First right-hand-side scratch (`dy1`).
    pub dy1: &'a mut [f64],
    /// Residual / increment vector (`dy`).
    pub dy: &'a mut [f64],
    /// Stage increments (`ak1`).
    pub ak1: &'a mut [f64],
    /// Time-derivative scratch (`fx`).
    pub fx: &'a mut [f64],
    /// Dense-output history (`rwork`).
    pub rwork: &'a mut [f64],
    /// Jacobian storage (`fjac`).
    pub fjac: &'a mut [f64],
    /// Mass-matrix storage (`fmas`).
    pub fmas: &'a mut [f64],
    /// Factored matrix storage (`e1`).
    pub e1: &'a mut [f64],
    /// Pivot array (`ip`).
    pub ip: &'a mut [i32],
    /// Sparse Jacobian values (`sparse_jac`).
    pub sparse_jac: &'a mut [f64],
    /// Sparse factored matrix values (`sa`).
    pub sa: &'a mut [f64],
}

/// Labels of the `GOTO` graph of `roscor`.
#[derive(Clone, Copy)]
enum Next {
    /// Label 1.
    Top,
    /// Label 2.
    Retry,
    /// Label 80.
    L80,
    /// Label 81.
    L81,
    /// Label 82.
    L82,
    /// Exit with `idid` through label 191.
    Done(i32),
}

/// `do_rodas` (`mod_rosenbrock.f:276-571`): checks the arguments, lays out
/// the work arrays and calls `roscor`. Returns `idid`; the statistics go
/// to `iwork(14:20)`. `work` and `iwork` grow when they are too small
/// (`realloc_double`, `realloc_integer`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `work` or `iwork` is shorter
/// than the entries read before the size check (an out-of-bounds read
/// upstream, #169) or an integer argument is negative where an extent is
/// needed.
#[allow(clippy::too_many_arguments)]
pub fn do_rodas<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    ns: usize,
    contro: Contro,
    coeffs: Coeffs,
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    if work.len() < 7 || iwork.len() < 20 {
        return Err(NumError::InvalidParameter(
            "do_rodas: work(1:7) and iwork(1:20) are read and written (#169)",
        ));
    }
    let n = st.n;
    let n_i = i32::try_from(n)
        .map_err(|_| NumError::InvalidParameter("do_rodas: n too large"))?;
    let lout = st.lout;
    let _ = lout;
    let mut mljac = st.mljac_in;
    let mut mujac = st.mujac_in;
    let mut arret = false;
    let nmax: i32 = if st.max_steps == 0 {
        100_000
    } else {
        if st.max_steps <= 0 {
            arret = true;
        }
        st.max_steps
    };
    let meth: i32 = if iwork[1] == 0 {
        1
    } else {
        if iwork[1] <= 0 || iwork[1] >= 4 {
            arret = true;
        }
        iwork[1]
    };
    let _ = meth;
    let pred = iwork[2] <= 1;
    let m1 = iwork[8];
    let mut m2 = iwork[9];
    let nm1 = n_i - m1;
    if m1 == 0 {
        m2 = n_i;
    }
    if m2 == 0 {
        m2 = m1;
    }
    if m1 < 0 || m2 < 0 || m1 + m2 > n_i {
        arret = true;
    }
    let mut nerror = iwork[10];
    if nerror == 0 {
        nerror = n_i;
    }
    let uround = if work[0] == 0.0 {
        1.0e-16
    } else {
        if work[0] < 1.0e-16 || work[0] >= 1.0 {
            arret = true;
        }
        work[0]
    };
    let hmax = if st.max_step_size == 0.0 {
        st.xend - *x
    } else {
        st.max_step_size
    };
    let fac1 = if work[2] == 0.0 { 5.0 } else { 1.0 / work[2] };
    let fac2 = if work[3] == 0.0 {
        1.0 / 3.0
    } else {
        1.0 / work[3]
    };
    if fac1 < 1.0 || fac2 > 1.0 {
        arret = true;
    }
    let safe = if work[4] == 0.0 {
        0.9
    } else {
        if work[4] <= 0.001 || work[4] >= 1.0 {
            arret = true;
        }
        work[4]
    };
    if st.itol == 0 {
        if st.atol[0] <= 0.0 || st.rtol[0] <= 10.0 * uround {
            arret = true;
        }
    } else {
        for i in 0..n {
            if st.atol[i] <= 0.0 || st.rtol[i] <= 10.0 * uround {
                arret = true;
            }
        }
    }
    let autnms = st.ifcn == 0;
    let implct = st.imas != 0;
    let nzmax_i = i32::try_from(st.nzmax)
        .map_err(|_| NumError::InvalidParameter("do_rodas: nzmax too large"))?;
    let jband = mljac < nm1 && nzmax_i == 0;
    if nzmax_i > 0 && (jband || st.ijac == 0 || m1 != 0) {
        arret = true;
    }
    let ldjac;
    let lde;
    if jband {
        ldjac = mljac + mujac + 1;
        lde = mljac + ldjac;
    } else {
        mljac = nm1;
        mujac = nm1;
        ldjac = nm1;
        lde = nm1;
    }
    let ldmas;
    let ijob: i32;
    if implct {
        if st.mlmas != nm1 {
            ldmas = st.mlmas + st.mumas + 1;
            ijob = if nzmax_i > 0 {
                9
            } else if jband {
                4
            } else {
                3
            };
        } else {
            ldmas = nm1;
            ijob = 5;
        }
        if st.mlmas > mljac || st.mumas > mujac {
            arret = true;
        }
    } else {
        ldmas = 0;
        ijob = if nzmax_i > 0 {
            8
        } else if jband {
            2
        } else {
            1
        };
    }
    let ldmas2 = ldmas.max(1);
    let ws = calculate_work_sizes(
        i64::from(n_i),
        NS_MAX as i64,
        i64::from(ldjac),
        i64::from(nm1),
        i64::from(ldmas),
        i64::from(lde),
        i64::from(nzmax_i),
    );
    if ws.lwork > work.len() as i64 {
        work.resize(ws.lwork as usize, 0.0);
    }
    if ws.liwork > iwork.len() as i64 {
        iwork.resize(ws.liwork as usize, 0);
    }
    if arret {
        return Ok(-1);
    }
    let isparse = if st.nzmax > 0 {
        match st.isparse {
            0 => SparseFormat::CompressedColumnSparse,
            1 => SparseFormat::CompressedRowSparse,
            2 => SparseFormat::CompressedColSparse0Based,
            3 => SparseFormat::CompressedRowSparse0Based,
            _ => {
                return Err(NumError::InvalidParameter(
                    "do_rodas: unknown isparse (#169)",
                ))
            }
        }
    } else {
        SparseFormat::CompressedColumnSparse
    };
    let u = |v: i32, w: &'static str| to_usize(v, w);
    let nm1u = u(nm1, "do_rodas: nm1")?;
    let ldjacu = u(ldjac, "do_rodas: ldjac")?;
    let ldeu = u(lde, "do_rodas: lde")?;
    let ldmasu = u(ldmas, "do_rodas: ldmas")?;
    let p = RosParams {
        ns,
        n,
        hmax,
        uround,
        ijob,
        fac1,
        fac2,
        safe,
        autnms,
        implct,
        banded: jband,
        pred,
        ldjac: ldjacu,
        lde: ldeu,
        ldmas: ldmas2 as usize,
        mljac: u(mljac, "do_rodas: mljac")?,
        mujac: u(mujac, "do_rodas: mujac")?,
        mlmas: u(st.mlmas, "do_rodas: mlmas")?,
        mumas: u(st.mumas, "do_rodas: mumas")?,
        m1: u(m1, "do_rodas: m1")?,
        m2: u(m2, "do_rodas: m2")?,
        nm1: nm1u,
        nerror: u(nerror, "do_rodas: nerror")?,
        nmax,
        itol: st.itol,
        y_min: st.y_min,
        y_max: st.y_max,
        ijac: st.ijac,
        nzmax: st.nzmax,
        isparse,
        idfx: st.idfx,
        iout: st.iout,
    };
    let _ = ldmasu;
    // Storage association of the work array from work(21), then iwork.
    let (_head, rest) = work.split_at_mut(20);
    let (ynew, rest) = rest.split_at_mut(n);
    let (dy1, rest) = rest.split_at_mut(n);
    let (dy, rest) = rest.split_at_mut(n);
    let (ak1, rest) = rest.split_at_mut(n * NS_MAX);
    let (fx, rest) = rest.split_at_mut(n);
    let (rwork, rest) = rest.split_at_mut(2 + 5 * n);
    let (fjac, rest) = rest.split_at_mut(n * ldjacu);
    let (fmas, rest) = rest.split_at_mut(nm1u * ldmasu);
    let (e1, rest) = rest.split_at_mut(nm1u * ldeu);
    let (sparse_jac, rest) = rest.split_at_mut(st.nzmax);
    let (sa, _) = rest.split_at_mut(st.nzmax);
    let (_ihead, irest) = iwork.split_at_mut(20);
    let (ip, _) = irest.split_at_mut(nm1u);
    let mut stats = RosStats::default();
    let arrays = RosArrays {
        ynew,
        dy1,
        dy,
        ak1,
        fx,
        rwork,
        fjac,
        fmas,
        e1,
        ip,
        sparse_jac,
        sa,
    };
    let idid = roscor(
        &p, contro, coeffs, st, procs, solver, bk, x, y, h, arrays, &mut stats,
    )?;
    iwork[13] = stats.nfcn;
    iwork[14] = stats.njac;
    iwork[15] = stats.nstep;
    iwork[16] = stats.naccpt;
    iwork[17] = stats.nrejct;
    iwork[18] = stats.ndec;
    iwork[19] = stats.nsol;
    Ok(idid)
}

/// `roscor` (`mod_rosenbrock.f:606-1199`): the Rosenbrock integration loop
/// with step-size control, optional dense output and the matrix
/// decomposition through [`decomr`].
/// `roscor` (`mod_rosenbrock.f:606-1199`): core Rosenbrock integration loop.
///
/// # Errors
///
/// Propagates stage coefficient or solver/sparse indexing errors.
#[doc(hidden)]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity
)]
pub fn roscor<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    p: &RosParams,
    contro: Contro,
    coeffs: Coeffs,
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    arr: RosArrays<'_>,
    stats: &mut RosStats,
) -> Result<i32, NumError> {
    let ns = p.ns;
    let n = p.n;
    let RosArrays {
        ynew,
        dy1,
        dy,
        ak1,
        fx,
        rwork,
        fjac,
        fmas,
        e1,
        ip,
        sparse_jac,
        sa,
    } = arr;
    let nvar = bk.blk.nvar;
    let nz = bk.blk.nz;
    let caller_id = bk.blk.caller_id;
    let mut ia = vec![0_usize; n + 1];
    let mut ja = vec![0_usize; p.nzmax];
    let mut ijob = p.ijob;
    let (m1, m2, nm1) = (p.m1, p.m2, p.nm1);
    let mut nerror = p.nerror;
    let mut mle = 0_usize;
    let mut mue = 0_usize;
    let mut mbjac = 0_usize;
    let mut mbb = 0_usize;
    let mut mdiag = 0_usize;
    let mut mdiff = 0_usize;
    let mbdiag = p.mumas + 1;
    let mut iwork2 = [0_i32; 2];
    let mut irtrn: i32;
    let lrc = 5 * n;
    if p.implct {
        procs.mas(nm1, fmas, p.ldmas);
    }
    let c = coeffs(ns)?;
    let (ra, rc, rd, ros_d) = (&c.ra, &c.rc, &c.rd, &c.ros_d);
    let (ros_m, ros_e) = (&c.ros_m, &c.ros_e);
    let (ros_alpha, ros_gamma, ros_newf) =
        (&c.ros_alpha, &c.ros_gamma, &c.ros_newf);
    let ros_elo = c.ros_elo;
    let gamma = ros_gamma[0];
    let rd32 = if ns >= 3 { rd[ix(ns, 3, 2)] } else { 0.0 };
    if c.no_aux_in_error && nerror > m2 {
        nerror = m2;
    }
    if m1 > 0 {
        ijob += 10;
    }
    let posneg = fsign(1.0, st.xend - *x);
    let hmaxn = f_min_mesa(p.hmax.abs(), (st.xend - *x).abs());
    // The reference object folds `h = 1d-6` into the `min` (0x273f).
    *h = if h.abs() <= 10.0 * p.uround {
        f_min_mesa(hmaxn, 1.0e-6)
    } else {
        f_min_mesa(h.abs(), hmaxn)
    };
    *h = fsign(*h, posneg);
    let mut reject = false;
    let mut last = false;
    let mut nsing = 0_i32;
    let mut hd = vec![0.0_f64; ns];
    let mut xold: f64;
    let mut hopt = 0.0_f64;
    let mut hacc = 0.0_f64;
    let mut erracc = 0.0_f64;
    let mut hprev: f64 = 0.0;
    let mut fac: f64 = 0.0;
    let mut not_stage1: bool;
    let mut need_free = false;
    let mut ier: i32 = 0;
    let mut ierr: i32;
    let rhc_of = |hh: f64| -> Vec<f64> { rc.iter().map(|v| v / hh).collect() };
    let mut rhc = vec![0.0_f64; ns * ns];
    if p.banded {
        mle = p.mljac;
        mue = p.mujac;
        mbjac = p.mljac + p.mujac + 1;
        mbb = p.mlmas + p.mumas + 1;
        mdiag = mle + mue + 1;
        mdiff = mle + mue - p.mumas;
    }
    let dims = HairerDims {
        n,
        ldjac: p.ldjac,
        mljac: p.mljac,
        mujac: p.mujac,
        ldmas: p.ldmas,
        mlmas: p.mlmas,
        mumas: p.mumas,
        m1,
        m2,
        nm1,
        lde1: p.lde,
        mle,
        mue,
        mbjac,
        mbb,
        mdiag,
        mdiff,
        mbdiag,
    };
    let mut exit: Option<i32> = None;
    if p.iout != 0 {
        xold = *x;
        irtrn = 1;
        iwork2[0] = lrc as i32;
        iwork2[1] = n as i32;
        rwork[lrc] = xold;
        rwork[lrc + 1] = *h;
        let ci = |i: i32, xx: f64, rw: &[f64], iw: &[i32]| {
            contro(i as usize, xx, rw, iw)
        };
        procs.solout(
            stats.naccpt,
            xold,
            *x,
            n,
            y,
            rwork,
            &mut iwork2,
            &ci,
            &mut irtrn,
        );
        if irtrn < 0 {
            exit = Some(2);
        }
    } else {
        irtrn = 1;
    }
    let _ = irtrn;
    let mut next = match exit {
        Some(id) => Next::Done(id),
        None => Next::Top,
    };
    'main: loop {
        match next {
            Next::Top => {
                // label 1
                if stats.nstep > p.nmax {
                    next = Next::Done(-2);
                    continue 'main;
                }
                hprev = *h;
                if 0.1 * h.abs() <= x.abs() * p.uround {
                    next = Next::Done(-3);
                    continue 'main;
                }
                if last {
                    *h = hopt;
                    next = Next::Done(1);
                    continue 'main;
                }
                hopt = *h;
                if (*x + *h * 1.0001 - st.xend) * posneg >= 0.0 {
                    *h = st.xend - *x;
                    last = true;
                }
                stats.njac += 1;
                if p.ijac == 0 {
                    ierr = if nvar > 0 {
                        procs.fcn_blk_dble(
                            n, caller_id, nvar, nz, *x, *h, y, dy1,
                        )
                    } else {
                        procs.fcn(n, *x, *h, y, dy1)
                    };
                    if ierr != 0 {
                        next = Next::Done(-5);
                        continue 'main;
                    }
                    stats.nfcn += 1;
                    if p.banded {
                        let mujacp = p.mujac as isize + 1;
                        let md = mbjac.min(n);
                        for mm in 1..=(m1 / m2 + 1) {
                            for k in 1..=md {
                                let mut j = k + (mm - 1) * m2;
                                loop {
                                    // label 12
                                    ak1[ix(n, j, 2)] = y[j - 1];
                                    ak1[ix(n, j, 3)] = (p.uround
                                        * f_max_mesa(y[j - 1].abs(), 1.0e-5))
                                    .sqrt();
                                    y[j - 1] += ak1[ix(n, j, 3)];
                                    j += md;
                                    if j > mm * m2 {
                                        break;
                                    }
                                }
                                ierr = {
                                    let p1 = &mut ak1[..n];
                                    if nvar > 0 {
                                        procs.fcn_blk_dble(
                                            n, caller_id, nvar, nz, *x, *h, y,
                                            p1,
                                        )
                                    } else {
                                        procs.fcn(n, *x, *h, y, p1)
                                    }
                                };
                                if ierr != 0 {
                                    next = Next::Done(-5);
                                    continue 'main;
                                }
                                j = k + (mm - 1) * m2;
                                let mut j1 = k;
                                let mut lbeg = fmax_us(1, j1, p.mujac) + m1;
                                loop {
                                    // label 14
                                    let lend = m2.min(j1 + p.mljac) + m1;
                                    y[j - 1] = ak1[ix(n, j, 2)];
                                    let mujacj =
                                        mujacp - j1 as isize - m1 as isize;
                                    for l in lbeg..=lend {
                                        let row =
                                            (l as isize + mujacj) as usize;
                                        fjac[ix(p.ldjac, row, j)] =
                                            (ak1[ix(n, l, 1)] - dy1[l - 1])
                                                / ak1[ix(n, j, 3)];
                                    }
                                    j += md;
                                    j1 += md;
                                    lbeg = lend + 1;
                                    if j > mm * m2 {
                                        break;
                                    }
                                }
                            }
                        }
                    } else {
                        for i in 1..=n {
                            let ysafe = y[i - 1];
                            let delt = (p.uround
                                * f_max_mesa(ysafe.abs(), 1.0e-5))
                            .sqrt();
                            y[i - 1] = ysafe + delt;
                            ierr = {
                                let p1 = &mut ak1[..n];
                                if nvar > 0 {
                                    procs.fcn_blk_dble(
                                        n, caller_id, nvar, nz, *x, *h, y, p1,
                                    )
                                } else {
                                    procs.fcn(n, *x, *h, y, p1)
                                }
                            };
                            if ierr != 0 {
                                next = Next::Done(-5);
                                continue 'main;
                            }
                            for j in (m1 + 1)..=n {
                                fjac[ix(p.ldjac, j - m1, i)] =
                                    (ak1[ix(n, j, 1)] - dy1[j - 1]) / delt;
                            }
                            y[i - 1] = ysafe;
                        }
                    }
                } else {
                    if p.nzmax == 0 {
                        ierr = if nvar > 0 {
                            procs.jac_blk_dble(
                                n, caller_id, nvar, nz, *x, *h, y, dy1,
                                bk.uf_lblk, bk.uf_dblk, bk.uf_ublk,
                            )
                        } else {
                            procs.jac(n, *x, *h, y, dy1, fjac, p.ldjac)
                        };
                    } else {
                        ierr = procs.sjac(
                            n, *x, *h, y, dy1, p.nzmax, &mut ia, &mut ja,
                            sparse_jac,
                        );
                    }
                    if ierr != 0 {
                        next = Next::Done(-5);
                        continue 'main;
                    }
                }
                if !p.autnms {
                    if p.idfx == 0 {
                        let delt =
                            (p.uround * f_max_mesa(x.abs(), 1.0e-5)).sqrt();
                        let xdelt = *x + delt;
                        ierr = {
                            let p1 = &mut ak1[..n];
                            if nvar > 0 {
                                procs.fcn_blk_dble(
                                    n, caller_id, nvar, nz, xdelt, *h, y, p1,
                                )
                            } else {
                                procs.fcn(n, xdelt, *h, y, p1)
                            }
                        };
                        if ierr != 0 {
                            next = Next::Done(-5);
                            continue 'main;
                        }
                        for j in 1..=n {
                            fx[j - 1] = (ak1[ix(n, j, 1)] - dy1[j - 1]) / delt;
                        }
                    } else {
                        ierr = procs.dfx(n, *x, y, fx);
                        if ierr != 0 {
                            next = Next::Done(-5);
                            continue 'main;
                        }
                    }
                }
                next = Next::Retry;
            }
            Next::Retry => {
                // label 2
                if *h <= hprev * 1.0e-30 {
                    next = Next::Done(-8);
                    continue 'main;
                }
                fac = 1.0 / (*h * gamma);
                let sp_ia: Vec<usize> = ia.clone();
                let sp_ja: Vec<usize> = ja.clone();
                let sp = SparseArgs {
                    isparse: p.isparse,
                    nzmax: p.nzmax,
                    ia: &sp_ia,
                    ja: &sp_ja,
                };
                if need_free {
                    let _ = decsol_done(
                        &dims,
                        e1,
                        ip,
                        ak1,
                        ijob,
                        &sp,
                        sa,
                        &mut bk.blk,
                        solver,
                    );
                }
                ier = decomr(
                    &dims,
                    fjac,
                    fmas,
                    fac,
                    e1,
                    ip,
                    ak1,
                    ijob,
                    &sp,
                    sparse_jac,
                    sa,
                    &mut bk.blk,
                    (&*bk.uf_lblk, &*bk.uf_dblk, &*bk.uf_ublk),
                    solver,
                )?;
                need_free = true;
                if ier != 0 {
                    next = Next::L80;
                    continue 'main;
                }
                stats.ndec += 1;
                if !p.autnms {
                    for (k, hk) in hd.iter_mut().enumerate() {
                        *hk = *h * ros_gamma[k];
                    }
                }
                if *h <= 0.0 || is_bad(*h) {
                    next = Next::Done(-3);
                    continue 'main;
                }
                rhc = rhc_of(*h);
                if is_bad(*h) {
                    next = Next::Done(-3);
                    continue 'main;
                }
                for is in 1..=ns {
                    if is == 1 {
                        dy.copy_from_slice(dy1);
                        not_stage1 = false;
                    } else {
                        if ros_newf[is - 1] {
                            for j in 1..=n {
                                let mut s = 0.0_f64;
                                for k in 1..is {
                                    s += ra[ix(ns, is, k)] * ak1[ix(n, j, k)];
                                }
                                ynew[j - 1] = y[j - 1] + s;
                                if ynew[j - 1] < p.y_min
                                    || ynew[j - 1] > p.y_max
                                {
                                    next = Next::L82;
                                    continue 'main;
                                }
                            }
                            let xa = *x + ros_alpha[is - 1] * *h;
                            ierr = if nvar > 0 {
                                procs.fcn_blk_dble(
                                    n, caller_id, nvar, nz, xa, *h, ynew, dy,
                                )
                            } else {
                                procs.fcn(n, xa, *h, ynew, dy)
                            };
                            if ierr != 0 {
                                next = Next::L81;
                                continue 'main;
                            }
                            if rd32 != 0.0 {
                                rwork[n..2 * n].copy_from_slice(&dy[..n]);
                            }
                        }
                        for j in 1..=n {
                            let mut s = 0.0_f64;
                            for k in 1..is {
                                s += rhc[ix(ns, is, k)] * ak1[ix(n, j, k)];
                            }
                            rwork[j - 1] = s;
                        }
                        if is == 3 && rd32 != 0.0 {
                            for j in 1..=n {
                                rwork[j - 1] = rwork[j - 1]
                                    + rd32 * rwork[n + j - 1]
                                    + rd[ix(ns, 3, 1)] * dy1[j - 1];
                            }
                        }
                        not_stage1 = true;
                    }
                    ierr = slvrod(
                        &dims,
                        fmas,
                        e1,
                        ip,
                        dy,
                        &mut ak1[(is - 1) * n..n * is],
                        fx,
                        &rwork[..5 * n],
                        hd[is - 1],
                        ijob,
                        not_stage1,
                        &sp,
                        sa,
                        &mut bk.blk,
                        solver,
                    );
                    if ierr != 0 {
                        next = Next::L81;
                        continue 'main;
                    }
                }
                for j in 1..=n {
                    let mut s = 0.0_f64;
                    for k in 1..=ns {
                        s += ros_m[k - 1] * ak1[ix(n, j, k)];
                    }
                    ynew[j - 1] = y[j - 1] + s;
                    if ynew[j - 1] < p.y_min || ynew[j - 1] > p.y_max {
                        next = Next::L82;
                        continue 'main;
                    }
                }
                stats.nsol += ns as i32;
                stats.nfcn += ns as i32 - 1;
                stats.nstep += 1;
                for i in 1..=n {
                    let mut s = 0.0_f64;
                    for k in 1..=ns {
                        s += ros_e[k - 1] * ak1[ix(n, i, k)];
                    }
                    dy[i - 1] = s;
                }
                let mut err = 0.0_f64;
                for i in 1..=nerror {
                    let sk = if p.itol == 0 {
                        st.atol[0]
                            + st.rtol[0]
                                * f_max_mesa(y[i - 1].abs(), ynew[i - 1].abs())
                    } else {
                        st.atol[i - 1]
                            + st.rtol[i - 1]
                                * f_max_mesa(y[i - 1].abs(), ynew[i - 1].abs())
                    };
                    let t = dy[i - 1] / sk;
                    err += t * t;
                }
                err = (err / nerror as f64).sqrt();
                if is_bad(err) {
                    next = Next::L81;
                    continue 'main;
                }
                let eloi = 1.0 / f64::from(ros_elo);
                fac = f_max_mesa(
                    f_min_mesa(pow(err, eloi) / p.safe, p.fac1),
                    p.fac2,
                );
                if minval(&ynew[..n]) < p.y_min || maxval(&ynew[..n]) > p.y_max
                {
                    fac = 100.0;
                    err = 100.0;
                }
                let mut hnew = *h / fac;
                if is_bad(hnew) {
                    next = Next::L81;
                    continue 'main;
                }
                hopt = hnew;
                if err <= 1.0 {
                    stats.naccpt += 1;
                    if p.pred {
                        if stats.naccpt > 1 {
                            let mut facgus = (hacc / *h)
                                * pow(err * err / erracc, eloi)
                                / p.safe;
                            // 0x624e..0x6257: the object evaluates
                            // `max(fac, max(fac2, min(fac1, facgus)))` as
                            // `max(min(facgus, fac1), max(fac, fac2))`.
                            facgus = f_min_mesa(facgus, p.fac1);
                            fac = f_max_mesa(facgus, f_max_mesa(fac, p.fac2));
                            hnew = *h / fac;
                        }
                        hacc = *h;
                        erracc = f_max_mesa(err, 1.0e-2);
                    }
                    if p.iout != 0 {
                        rwork[..n].copy_from_slice(&y[..n]);
                    }
                    y[..n].copy_from_slice(&ynew[..n]);
                    xold = *x;
                    *x += *h;
                    if p.iout != 0 {
                        rwork[n..2 * n].copy_from_slice(&ynew[..n]);
                        if ros_elo >= 4 {
                            for i in 1..=n {
                                let mut s2 = 0.0_f64;
                                let mut s3 = 0.0_f64;
                                for k in 1..ns {
                                    s2 +=
                                        ros_d[ix(ns, 2, k)] * ak1[ix(n, i, k)];
                                }
                                for k in 1..ns {
                                    s3 +=
                                        ros_d[ix(ns, 3, k)] * ak1[ix(n, i, k)];
                                }
                                rwork[i - 1 + 2 * n] = s2;
                                rwork[i - 1 + 3 * n] = s3;
                            }
                            if ros_elo == 5 {
                                for i in 1..=n {
                                    let mut s4 = 0.0_f64;
                                    for k in 1..ns {
                                        s4 += ros_d[ix(ns, 4, k)]
                                            * ak1[ix(n, i, k)];
                                    }
                                    rwork[i - 1 + 4 * n] = s4;
                                }
                            }
                        } else {
                            rwork[2 * n..3 * n].copy_from_slice(&dy1[..n]);
                        }
                        irtrn = 1;
                        iwork2[0] = lrc as i32;
                        iwork2[1] = n as i32;
                        rwork[lrc] = xold;
                        rwork[lrc + 1] = *h;
                        let ci = |i: i32, xx: f64, rw: &[f64], iw: &[i32]| {
                            contro(i as usize, xx, rw, iw)
                        };
                        procs.solout(
                            stats.naccpt,
                            xold,
                            *x,
                            n,
                            y,
                            rwork,
                            &mut iwork2,
                            &ci,
                            &mut irtrn,
                        );
                        if irtrn < 0 {
                            next = Next::Done(2);
                            continue 'main;
                        }
                    }
                    if hnew.abs() > hmaxn {
                        hnew = posneg * hmaxn;
                    }
                    if reject {
                        hnew = posneg * f_min_mesa(hnew.abs(), h.abs());
                    }
                    reject = false;
                    *h = hnew;
                    next = Next::Top;
                } else {
                    reject = true;
                    last = false;
                    *h = hnew;
                    if stats.naccpt >= 1 {
                        stats.nrejct += 1;
                    }
                    next = Next::Retry;
                }
            }
            Next::L80 => {
                nsing += 1;
                if nsing >= 5 {
                    next = Next::Done(-4);
                    continue 'main;
                }
                *h *= 0.5;
                reject = true;
                last = false;
                next = Next::Retry;
            }
            Next::L81 => {
                *h *= 0.5;
                reject = true;
                last = false;
                next = Next::Retry;
            }
            Next::L82 => {
                *h *= 0.1;
                reject = true;
                last = false;
                next = Next::Retry;
            }
            Next::Done(idid) => {
                if need_free {
                    let sp = SparseArgs {
                        isparse: p.isparse,
                        nzmax: p.nzmax,
                        ia: &ia,
                        ja: &ja,
                    };
                    let _ = decsol_done(
                        &dims,
                        e1,
                        ip,
                        &mut ak1[..n],
                        ijob,
                        &sp,
                        sa,
                        &mut bk.blk,
                        solver,
                    );
                }
                let _ = (fac, ier);
                return Ok(idid);
            }
        }
    }
}

/// `max(1, j1 - mujac)` for 1-based unsigned subscripts.
fn fmax_us(one: usize, j1: usize, mujac: usize) -> usize {
    one.max(j1.saturating_sub(mujac))
}

/// `do_ros2` (`mod_rosenbrock.f`, 2 stages): calls [`do_rodas`] with `ros2_coeffs`
/// and `contro3`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn do_ros2<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas(
        2,
        contro3,
        ros2_coeffs,
        st,
        procs,
        solver,
        bk,
        x,
        y,
        h,
        work,
        iwork,
    )
}

/// `ros2` (`num_ros2.dek`): forwards to [`do_ros2`].
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn ros2<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_ros2(st, procs, solver, bk, x, y, h, work, iwork)
}

/// `do_rose2` (`mod_rosenbrock.f`, 3 stages): calls [`do_rodas`] with `rose2_coeffs`
/// and `contro3`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn do_rose2<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas(
        3,
        contro3,
        rose2_coeffs,
        st,
        procs,
        solver,
        bk,
        x,
        y,
        h,
        work,
        iwork,
    )
}

/// `rose2` (`num_rose2.dek`): forwards to [`do_rose2`].
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn rose2<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rose2(st, procs, solver, bk, x, y, h, work, iwork)
}

/// `do_ros3p` (`mod_rosenbrock.f`, 3 stages): calls [`do_rodas`] with `ros3p_coeffs`
/// and `contro3`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn do_ros3p<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas(
        3,
        contro3,
        ros3p_coeffs,
        st,
        procs,
        solver,
        bk,
        x,
        y,
        h,
        work,
        iwork,
    )
}

/// `ros3p` (`num_ros3p.dek`): forwards to [`do_ros3p`].
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn ros3p<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_ros3p(st, procs, solver, bk, x, y, h, work, iwork)
}

/// `do_ros3pl` (`mod_rosenbrock.f`, 4 stages): calls [`do_rodas`] with `ros3pl_coeffs`
/// and `contro3`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn do_ros3pl<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas(
        4,
        contro3,
        ros3pl_coeffs,
        st,
        procs,
        solver,
        bk,
        x,
        y,
        h,
        work,
        iwork,
    )
}

/// `ros3pl` (`num_ros3pl.dek`): forwards to [`do_ros3pl`].
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn ros3pl<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_ros3pl(st, procs, solver, bk, x, y, h, work, iwork)
}

/// `do_rodas3` (`mod_rosenbrock.f`, 4 stages): calls [`do_rodas`] with `rodas3_coeffs`
/// and `contro3`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn do_rodas3<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas(
        4,
        contro3,
        rodas3_coeffs,
        st,
        procs,
        solver,
        bk,
        x,
        y,
        h,
        work,
        iwork,
    )
}

/// `rodas3` (`num_rodas3.dek`): forwards to [`do_rodas3`].
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn rodas3<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas3(st, procs, solver, bk, x, y, h, work, iwork)
}

/// `do_rodas4` (`mod_rosenbrock.f`, 6 stages): calls [`do_rodas`] with `rodas4_coeffs`
/// and `contro4`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn do_rodas4<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas(
        6,
        contro4,
        rodas4_coeffs,
        st,
        procs,
        solver,
        bk,
        x,
        y,
        h,
        work,
        iwork,
    )
}

/// `rodas4` (`num_rodas4.dek`): forwards to [`do_rodas4`].
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn rodas4<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas4(st, procs, solver, bk, x, y, h, work, iwork)
}

/// `do_rodasp` (`mod_rosenbrock.f`, 6 stages): calls [`do_rodas`] with `rodasp_coeffs`
/// and `contro4`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn do_rodasp<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodas(
        6,
        contro4,
        rodasp_coeffs,
        st,
        procs,
        solver,
        bk,
        x,
        y,
        h,
        work,
        iwork,
    )
}

/// `rodasp` (`num_rodasp.dek`): forwards to [`do_rodasp`].
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn rodasp<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    do_rodasp(st, procs, solver, bk, x, y, h, work, iwork)
}

/// `isolve_error` (`num_isolve.dek`): the `idid` for an unknown solver.
pub const ISOLVE_ERROR: i32 = -7;

/// `isolve` (`num_isolve.dek`): dispatches on `which_solver` to the
/// Rosenbrock entries with `ifcn = 0` and `idfx = 0` (autonomous system, no
/// `df/dx`); the `ifcn` and `idfx` of `st` are overridden as upstream. An
/// unknown solver gives `idid = -7`.
///
/// # Errors
///
/// As [`do_rodas`].
#[allow(clippy::too_many_arguments)]
pub fn isolve<P: RosProcs, S: Decsol + Decsols + DecsolBlk>(
    which_solver: i32,
    st: &RodasSetup<'_>,
    procs: &mut P,
    solver: &mut S,
    bk: &mut RodasBlk<'_>,
    x: &mut f64,
    y: &mut [f64],
    h: &mut f64,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
) -> Result<i32, NumError> {
    use crate::num_def::{
        RODAS3_SOLVER, RODAS4_SOLVER, RODASP_SOLVER, ROS2_SOLVER,
        ROS3PL_SOLVER, ROS3P_SOLVER, ROSE2_SOLVER,
    };
    let st = RodasSetup {
        ifcn: 0,
        idfx: 0,
        ..*st
    };
    let st = &st;
    match which_solver {
        ROS2_SOLVER => ros2(st, procs, solver, bk, x, y, h, work, iwork),
        ROSE2_SOLVER => rose2(st, procs, solver, bk, x, y, h, work, iwork),
        ROS3P_SOLVER => ros3p(st, procs, solver, bk, x, y, h, work, iwork),
        ROS3PL_SOLVER => ros3pl(st, procs, solver, bk, x, y, h, work, iwork),
        RODAS3_SOLVER => rodas3(st, procs, solver, bk, x, y, h, work, iwork),
        RODAS4_SOLVER => rodas4(st, procs, solver, bk, x, y, h, work, iwork),
        RODASP_SOLVER => rodasp(st, procs, solver, bk, x, y, h, work, iwork),
        _ => Ok(ISOLVE_ERROR),
    }
}
