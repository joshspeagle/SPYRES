//! Linear-algebra glue of the Hairer-family integrators, from
//! `num/private/mod_dc_decsol.f` and the `.dek` files it includes: `decomc`
//! and `decsolc_done` (`decomc.dek`), `decomr` (`decomr.dek`), `estrad`
//! (`estrad.dek`), `decsol_done` (`decsol_done.dek`), `slvrad`
//! (`slvrad.dek`) and `slvrod` (`slvrod.dek`).
//!
//! Every routine dispatches on `ijob` (1 to 15, labelled `GOTO` in the
//! Fortran) between the dense, banded, mass-matrix, second-order,
//! sparse and block-tridiagonal variants. Arrays are flat column-major
//! slices addressed with the 1-based `(i, j)` of the Fortran through
//! `ix`, with leading dimensions `ldjac`, `ldmas` and `lde1`. The
//! `lrd`/`rpar_decsol`, `lid`/`ipar_decsol` and `lcd`/`cpar_decsol` work
//! arrays of the Fortran interfaces belong to the solver object that
//! implements the traits below, so they are not arguments here.
//!
//! `slvseu.dek` is not included by `mod_dc_decsol.f` (it is not compiled
//! upstream), so it is declared not applicable in the port manifest.

use crate::mod_newton::{Decsol, DecsolBlk};
use crate::NumError;
use spyres_math::{f_add_mesa, f_max_mesa, f_mul_mesa};
use spyres_mtx::{find_loc_in_sparse, SparseFormat};

/// `decsols` of `mtx/public/mtx_decsols.dek`: sparse real factor/solve.
pub trait Decsols {
    /// One call; `iop` 0 factors, 1 solves, 2 deallocates. Returns `ier`.
    fn decsols(
        &mut self,
        iop: i32,
        n: usize,
        nzmax: usize,
        ia: &[usize],
        ja: &[usize],
        sa: &mut [f64],
        b: &mut [f64],
    ) -> i32;
}

/// `decsolc` of `mtx/public/mtx_decsolc.dek`: dense or banded complex
/// factor/solve with the real and imaginary parts in separate arrays.
pub trait Decsolc {
    /// One call; `iop` 0 factors, 1 solves, 2 deallocates. Returns `ier`.
    fn decsolc(
        &mut self,
        iop: i32,
        n: usize,
        ndim: usize,
        ar: &mut [f64],
        ai: &mut [f64],
        ml: usize,
        mu: usize,
        br: &mut [f64],
        bi: &mut [f64],
        ip: &mut [i32],
    ) -> i32;
}

/// `decsolcs` of `mtx/public/mtx_decsolcs.dek`: sparse complex
/// factor/solve.
pub trait Decsolcs {
    /// One call; `iop` 0 factors, 1 solves, 2 deallocates. Returns `ier`.
    fn decsolcs(
        &mut self,
        iop: i32,
        n: usize,
        nzmax: usize,
        ia: &[usize],
        ja: &[usize],
        sar: &mut [f64],
        sai: &mut [f64],
        br: &mut [f64],
        bi: &mut [f64],
    ) -> i32;
}

/// The integer dimensions every routine here receives (`n`, `ldjac`,
/// `mljac`, `mujac`, `ldmas`, `mlmas`, `mumas`, `m1`, `m2`, `nm1`, `lde1`,
/// `mle`, `mue`, `mbjac`, `mbb`, `mdiag`, `mdiff`, `mbdiag`). Routines that
/// do not read `mljac`/`mujac` ignore them.
#[derive(Clone, Copy, Debug, Default)]
pub struct HairerDims {
    /// Order of the system.
    pub n: usize,
    /// Leading dimension of `fjac`.
    pub ldjac: usize,
    /// Lower bandwidth of the Jacobian.
    pub mljac: usize,
    /// Upper bandwidth of the Jacobian.
    pub mujac: usize,
    /// Leading dimension of `fmas`.
    pub ldmas: usize,
    /// Lower bandwidth of the mass matrix.
    pub mlmas: usize,
    /// Upper bandwidth of the mass matrix.
    pub mumas: usize,
    /// Number of second-order-structure (differential) equations.
    pub m1: usize,
    /// Step of the second-order structure.
    pub m2: usize,
    /// `n - m1`.
    pub nm1: usize,
    /// Leading dimension of the decomposed matrices.
    pub lde1: usize,
    /// Lower bandwidth of the decomposed matrix.
    pub mle: usize,
    /// Upper bandwidth of the decomposed matrix.
    pub mue: usize,
    /// Number of Jacobian rows stored in band form.
    pub mbjac: usize,
    /// Number of mass-matrix rows stored in band form.
    pub mbb: usize,
    /// Row of the diagonal in the decomposed band matrix.
    pub mdiag: usize,
    /// Row offset of the mass matrix in the decomposed band matrix.
    pub mdiff: usize,
    /// Row of the diagonal in the band mass matrix.
    pub mbdiag: usize,
}

/// Sparse-matrix description (`isparse`, `nzmax`, `ia`, `ja`).
#[derive(Clone, Copy, Debug)]
pub struct SparseArgs<'a> {
    /// Storage format (`isparse`).
    pub isparse: SparseFormat,
    /// Number of stored entries.
    pub nzmax: usize,
    /// Pointer array, `ia(n+1)`, 1-based.
    pub ia: &'a [usize],
    /// Index array, `ja(nzmax)`, 1-based.
    pub ja: &'a [usize],
}

/// Block-tridiagonal description (`caller_id`, `nvar`, `nz`, and the
/// `lblk`, `dblk`, `ublk` arrays, each `(nvar, nvar, nz)` flat). `nvar = 0`
/// selects the non-block paths.
#[derive(Debug)]
pub struct BlockArgs<'a> {
    /// Caller identity passed to `decsolblk`.
    pub caller_id: i32,
    /// Block size.
    pub nvar: usize,
    /// Number of blocks.
    pub nz: usize,
    /// Lower blocks.
    pub lblk: &'a mut [f64],
    /// Diagonal blocks.
    pub dblk: &'a mut [f64],
    /// Upper blocks.
    pub ublk: &'a mut [f64],
}

/// Column-major offset of the 1-based Fortran element `(i, j)` of an array
/// with leading dimension `ld`.
#[inline]
const fn ix(ld: usize, i: usize, j: usize) -> usize {
    (i - 1) + (j - 1) * ld
}

/// Fortran `max(1, a - b)` for non-negative integers.
#[inline]
fn lo(a: usize, b: usize) -> usize {
    a.saturating_sub(b).max(1)
}

/// Fortran `a - b + c` where the sum is positive.
#[inline]
const fn off(a: usize, c: usize, b: usize) -> usize {
    (a + c) - b
}

/// Target of the computed `GOTO (1,2,...,15), ijob` that opens each routine:
/// a value outside `1..=15` selects no label and execution continues with the
/// next statement, which is label `1` (the full-matrix case) in every routine
/// (`decomr.dek:78`, `decomc.dek:31,332`, `decsol_done.dek:41`,
/// `estrad.dek:48,272`, `slvrad.dek:42`, `slvrod.dek:146`).
const fn goto_label(ijob: i32) -> i32 {
    if ijob >= 1 && ijob <= 15 {
        ijob
    } else {
        1
    }
}

fn invalid(routine: &str, ijob: i32) -> ! {
    // `write(*,*) '<routine>: invalid ijob'; call mesa_error`.
    panic!("{routine}: invalid ijob {ijob}");
}

/// `decomr` (`decomr.dek:1-349`): builds `E1 = fac1*M - J` for `ijob` 1 to
/// 15 (or the block-tridiagonal analogue when `nvar > 0`) and factors it
/// with `decsol`, `decsols` or `decsolblk` at `iop = 0`. `uf` holds the
/// unfactored `(lblk, dblk, ublk)` blocks. Returns `ier`. The debug
/// `if (.false.)` blocks at `decomr.dek:194-206` and `:301-308` never run
/// and are not ported.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] if the sparse location search
/// reads out of bounds upstream (#674, #169).
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`decomr.dek:346-348`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn decomr<S: Decsol + Decsols + DecsolBlk>(
    d: &HairerDims,
    fjac: &[f64],
    fmas: &[f64],
    fac1: f64,
    e1: &mut [f64],
    ip1: &mut [i32],
    ak: &mut [f64],
    ijob: i32,
    sp: &SparseArgs<'_>,
    sparse_jac: &[f64],
    sa: &mut [f64],
    blk: &mut BlockArgs<'_>,
    uf: (&[f64], &[f64], &[f64]),
    solver: &mut S,
) -> Result<i32, NumError> {
    let (n, m1, nm1, lde1) = (d.n, d.m1, d.nm1, d.lde1);
    let (ldjac, ldmas) = (d.ldjac, d.ldmas);
    let (mle, mue) = (d.mle, d.mue);
    if blk.nvar > 0 {
        let nvar = blk.nvar;
        let (uf_l, uf_d, uf_u) = uf;
        for k in 1..=blk.nz {
            for j in 1..=nvar {
                for i in 1..=nvar {
                    let p = i - 1 + nvar * ((j - 1) + nvar * (k - 1));
                    blk.dblk[p] = -uf_d[p];
                    blk.ublk[p] = -uf_u[p];
                    blk.lblk[p] = -uf_l[p];
                }
                let p = j - 1 + nvar * ((j - 1) + nvar * (k - 1));
                blk.dblk[p] += fac1;
            }
        }
        return Ok(solver.decsolblk(
            0,
            blk.caller_id,
            nvar,
            blk.nz,
            blk.lblk,
            blk.dblk,
            blk.ublk,
            ak,
            ip1,
        ));
    }
    // Label 45 (`decomr.dek:146-160`) and label 46 (`:183-213`).
    let tail45 =
        |e1: &mut [f64], ip1: &mut [i32], ak: &mut [f64], s: &mut S| {
            let mm = m1 / d.m2;
            for j in 1..=d.m2 {
                for i in 1..=nm1 {
                    let mut sum = 0.0_f64;
                    for k in 0..mm {
                        sum = (sum + fjac[ix(ldjac, i, j + k * d.m2)]) / fac1;
                    }
                    e1[ix(lde1, i, j)] -= sum;
                }
            }
            s.decsol(0, nm1, lde1, e1, nm1, nm1, ak, ip1)
        };
    let tail46 =
        |e1: &mut [f64], ip1: &mut [i32], ak: &mut [f64], s: &mut S| {
            let mm = m1 / d.m2;
            for j in 1..=d.m2 {
                for i in 1..=d.mbjac {
                    let mut sum = 0.0_f64;
                    for k in 0..mm {
                        sum = (sum + fjac[ix(ldjac, i, j + k * d.m2)]) / fac1;
                    }
                    e1[ix(lde1, i + mle, j)] -= sum;
                }
            }
            s.decsol(0, nm1, lde1, e1, mle, mue, ak, ip1)
        };
    let ier = match goto_label(ijob) {
        1 => {
            for j in 1..=n {
                for i in 1..=n {
                    e1[ix(lde1, i, j)] = -fjac[ix(ldjac, i, j)];
                }
                e1[ix(lde1, j, j)] += fac1;
            }
            solver.decsol(0, n, lde1, e1, n, n, ak, ip1)
        }
        8 => {
            for j in 0..sp.nzmax {
                sa[j] = -sparse_jac[j];
            }
            for j in 1..=n {
                for k in sp.ia[j - 1]..sp.ia[j] {
                    let i = sp.ja[k - 1];
                    if i == j {
                        sa[k - 1] += fac1;
                        break;
                    }
                }
            }
            solver.decsols(0, n, sp.nzmax, sp.ia, sp.ja, sa, ak)
        }
        11 | 13 | 15 => {
            for j in 1..=nm1 {
                let jm1 = j + m1;
                for i in 1..=nm1 {
                    e1[ix(lde1, i, j)] = match ijob {
                        11 | 13 => -fjac[ix(ldjac, i, jm1)],
                        _ => {
                            fmas[ix(ldmas, i, j)] * fac1
                                - fjac[ix(ldjac, i, jm1)]
                        }
                    };
                }
                if ijob == 11 {
                    e1[ix(lde1, j, j)] += fac1;
                } else if ijob == 13 {
                    for i in lo(j, d.mumas)..=nm1.min(j + d.mlmas) {
                        e1[ix(lde1, i, j)] +=
                            fac1 * fmas[ix(ldmas, off(i, d.mbdiag, j), j)];
                    }
                }
            }
            tail45(e1, ip1, ak, solver)
        }
        2 => {
            for j in 1..=n {
                for i in 1..=d.mbjac {
                    e1[ix(lde1, i + mle, j)] = -fjac[ix(ldjac, i, j)];
                }
                e1[ix(lde1, d.mdiag, j)] += fac1;
            }
            solver.decsol(0, n, lde1, e1, mle, mue, ak, ip1)
        }
        12 | 14 => {
            for j in 1..=nm1 {
                let jm1 = j + m1;
                for i in 1..=d.mbjac {
                    e1[ix(lde1, i + mle, j)] = -fjac[ix(ldjac, i, jm1)];
                }
                if ijob == 12 {
                    e1[ix(lde1, d.mdiag, j)] += fac1;
                } else {
                    for i in 1..=d.mbb {
                        let ib = i + d.mdiff;
                        e1[ix(lde1, ib, j)] += fac1 * fmas[ix(ldmas, i, j)];
                    }
                }
            }
            tail46(e1, ip1, ak, solver)
        }
        3 => {
            for j in 1..=n {
                for i in 1..=n {
                    e1[ix(lde1, i, j)] = -fjac[ix(ldjac, i, j)];
                }
                for i in lo(j, d.mumas)..=n.min(j + d.mlmas) {
                    e1[ix(lde1, i, j)] +=
                        fac1 * fmas[ix(ldmas, off(i, d.mbdiag, j), j)];
                }
            }
            solver.decsol(0, n, lde1, e1, n, n, ak, ip1)
        }
        9 => {
            for j in 0..sp.nzmax {
                sa[j] = -sparse_jac[j];
            }
            for j in 1..=n {
                let mut hint = 0_usize;
                for i in lo(j, d.mumas)..=n.min(j + d.mlmas) {
                    let loc = find_loc_in_sparse(
                        sp.isparse,
                        n,
                        sp.nzmax,
                        sp.ia,
                        sp.ja,
                        i,
                        j,
                        Some(hint),
                    )
                    .map_err(|_| {
                        NumError::InvalidParameter(
                            "find_loc_in_sparse out of bounds (#674, #169)",
                        )
                    })?;
                    let bb = fmas[ix(ldmas, off(i, d.mbdiag, j), j)];
                    match loc {
                        Some(k) => {
                            sa[k - 1] += fac1 * bb;
                            hint = k;
                        }
                        // ier = -1 from find_loc_in_sparse: bad sparsity.
                        None if bb != 0.0 => return Ok(-1),
                        // `hint = k` with `k` left at the end of the search
                        // range; the hint only speeds the search up.
                        None => hint = 0,
                    }
                }
            }
            solver.decsols(0, n, sp.nzmax, sp.ia, sp.ja, sa, ak)
        }
        4 => {
            for j in 1..=n {
                for i in 1..=d.mbjac {
                    e1[ix(lde1, i + mle, j)] = -fjac[ix(ldjac, i, j)];
                }
                for i in 1..=d.mbb {
                    let ib = i + d.mdiff;
                    e1[ix(lde1, ib, j)] += fac1 * fmas[ix(ldmas, i, j)];
                }
            }
            solver.decsol(0, n, lde1, e1, mle, mue, ak, ip1)
        }
        5 => {
            for j in 1..=n {
                for i in 1..=n {
                    e1[ix(lde1, i, j)] =
                        fmas[ix(ldmas, i, j)] * fac1 - fjac[ix(ldjac, i, j)];
                }
            }
            solver.decsol(0, n, lde1, e1, n, n, ak, ip1)
        }
        6 => 0,
        _ => invalid("decomr", ijob),
    };
    Ok(ier)
}

/// `decomc` (`decomc.dek:1-299`): builds the complex matrix
/// `E2 = (alphn + i*betan)*M - J` (real part `e2r`, imaginary part `e2i`) for
/// `ijob` 1 to 15 and factors it with `decsolc` or `decsolcs` at
/// `iop = 0`. Returns `ier`. For `ijob` 9 a bad sparsity returns the
/// `find_loc_in_sparse` code `-1` (`decomc.dek:174-203`).
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] if the sparse location search
/// reads out of bounds upstream (#674, #169).
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`decomc.dek:296-298`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn decomc<S: Decsolc + Decsolcs>(
    d: &HairerDims,
    fjac: &[f64],
    fmas: &[f64],
    alphn: f64,
    betan: f64,
    e2r: &mut [f64],
    e2i: &mut [f64],
    ip2: &mut [i32],
    br: &mut [f64],
    bi: &mut [f64],
    ijob: i32,
    sp: &SparseArgs<'_>,
    sparse_jac: &[f64],
    sar: &mut [f64],
    sai: &mut [f64],
    solver: &mut S,
) -> Result<i32, NumError> {
    let (n, m1, nm1, lde1) = (d.n, d.m1, d.nm1, d.lde1);
    let (ldjac, ldmas) = (d.ldjac, d.ldmas);
    let (mle, mue) = (d.mle, d.mue);
    // Label 45 (`decomc.dek:82-103`) and label 46 (`:131-153`).
    let tail45 = |e2r: &mut [f64],
                  e2i: &mut [f64],
                  ip2: &mut [i32],
                  br: &mut [f64],
                  bi: &mut [f64],
                  s: &mut S| {
        let mm = m1 / d.m2;
        let abno = alphn * alphn + betan * betan;
        let alp = alphn / abno;
        let bet = betan / abno;
        for j in 1..=d.m2 {
            for i in 1..=nm1 {
                let mut sumr = 0.0_f64;
                let mut sumi = 0.0_f64;
                for k in 0..mm {
                    let sums = sumr + fjac[ix(ldjac, i, j + k * d.m2)];
                    sumr = sums * alp + sumi * bet;
                    sumi = sumi * alp - sums * bet;
                }
                e2r[ix(lde1, i, j)] -= sumr;
                e2i[ix(lde1, i, j)] -= sumi;
            }
        }
        s.decsolc(0, nm1, lde1, e2r, e2i, nm1, nm1, br, bi, ip2)
    };
    let tail46 = |e2r: &mut [f64],
                  e2i: &mut [f64],
                  ip2: &mut [i32],
                  br: &mut [f64],
                  bi: &mut [f64],
                  s: &mut S| {
        let mm = m1 / d.m2;
        let abno = alphn * alphn + betan * betan;
        let alp = alphn / abno;
        let bet = betan / abno;
        for j in 1..=d.m2 {
            for i in 1..=d.mbjac {
                let mut sumr = 0.0_f64;
                let mut sumi = 0.0_f64;
                for k in 0..mm {
                    let sums = sumr + fjac[ix(ldjac, i, j + k * d.m2)];
                    sumr = sums * alp + sumi * bet;
                    sumi = sumi * alp - sums * bet;
                }
                let imle = i + mle;
                e2r[ix(lde1, imle, j)] -= sumr;
                e2i[ix(lde1, imle, j)] -= sumi;
            }
        }
        s.decsolc(0, nm1, lde1, e2r, e2i, mle, mue, br, bi, ip2)
    };
    let ier = match goto_label(ijob) {
        1 => {
            for j in 1..=n {
                for i in 1..=n {
                    e2r[ix(lde1, i, j)] = -fjac[ix(ldjac, i, j)];
                    e2i[ix(lde1, i, j)] = 0.0;
                }
                e2r[ix(lde1, j, j)] += alphn;
                e2i[ix(lde1, j, j)] = betan;
            }
            solver.decsolc(0, n, lde1, e2r, e2i, n, n, br, bi, ip2)
        }
        8 => {
            for j in 0..sp.nzmax {
                sar[j] = -sparse_jac[j];
            }
            for v in sai.iter_mut().take(sp.nzmax) {
                *v = 0.0;
            }
            for j in 1..=n {
                for k in sp.ia[j - 1]..sp.ia[j] {
                    let i = sp.ja[k - 1];
                    if i == j {
                        sar[k - 1] += alphn;
                        sai[k - 1] = betan;
                        break;
                    }
                }
            }
            solver.decsolcs(0, n, sp.nzmax, sp.ia, sp.ja, sar, sai, br, bi)
        }
        11 | 13 | 15 => {
            for j in 1..=nm1 {
                let jm1 = j + m1;
                for i in 1..=nm1 {
                    if ijob == 15 {
                        e2r[ix(lde1, i, j)] = alphn * fmas[ix(ldmas, i, j)]
                            - fjac[ix(ldjac, i, jm1)];
                        e2i[ix(lde1, i, j)] = betan * fmas[ix(ldmas, i, j)];
                    } else {
                        e2r[ix(lde1, i, j)] = -fjac[ix(ldjac, i, jm1)];
                        e2i[ix(lde1, i, j)] = 0.0;
                    }
                }
                if ijob == 11 {
                    e2r[ix(lde1, j, j)] += alphn;
                    e2i[ix(lde1, j, j)] = betan;
                } else if ijob == 13 {
                    for i in lo(j, d.mumas)..=nm1.min(j + d.mlmas) {
                        let ffma = fmas[ix(ldmas, off(i, d.mbdiag, j), j)];
                        e2r[ix(lde1, i, j)] += alphn * ffma;
                        e2i[ix(lde1, i, j)] += betan * ffma;
                    }
                }
            }
            tail45(e2r, e2i, ip2, br, bi, solver)
        }
        2 => {
            for j in 1..=n {
                for i in 1..=d.mbjac {
                    let imle = i + mle;
                    e2r[ix(lde1, imle, j)] = -fjac[ix(ldjac, i, j)];
                    e2i[ix(lde1, imle, j)] = 0.0;
                }
                e2r[ix(lde1, d.mdiag, j)] += alphn;
                e2i[ix(lde1, d.mdiag, j)] = betan;
            }
            solver.decsolc(0, n, lde1, e2r, e2i, mle, mue, br, bi, ip2)
        }
        12 | 14 => {
            for j in 1..=nm1 {
                let jm1 = j + m1;
                for i in 1..=d.mbjac {
                    e2r[ix(lde1, i + mle, j)] = -fjac[ix(ldjac, i, jm1)];
                    e2i[ix(lde1, i + mle, j)] = 0.0;
                }
                if ijob == 12 {
                    e2r[ix(lde1, d.mdiag, j)] += alphn;
                    e2i[ix(lde1, d.mdiag, j)] += betan;
                } else {
                    for i in 1..=d.mbb {
                        let ib = i + d.mdiff;
                        let ffma = fmas[ix(ldmas, i, j)];
                        e2r[ix(lde1, ib, j)] += alphn * ffma;
                        e2i[ix(lde1, ib, j)] += betan * ffma;
                    }
                }
            }
            tail46(e2r, e2i, ip2, br, bi, solver)
        }
        3 => {
            for j in 1..=n {
                for i in 1..=n {
                    e2r[ix(lde1, i, j)] = -fjac[ix(ldjac, i, j)];
                    e2i[ix(lde1, i, j)] = 0.0;
                }
            }
            for j in 1..=n {
                for i in lo(j, d.mumas)..=n.min(j + d.mlmas) {
                    let bb = fmas[ix(ldmas, off(i, d.mbdiag, j), j)];
                    e2r[ix(lde1, i, j)] += alphn * bb;
                    e2i[ix(lde1, i, j)] = betan * bb;
                }
            }
            solver.decsolc(0, n, lde1, e2r, e2i, n, n, br, bi, ip2)
        }
        9 => {
            for j in 0..sp.nzmax {
                sar[j] = -sparse_jac[j];
            }
            for v in sai.iter_mut().take(sp.nzmax) {
                *v = 0.0;
            }
            for j in 1..=n {
                let mut hint = 0_usize;
                for i in lo(j, d.mumas)..=n.min(j + d.mlmas) {
                    let loc = find_loc_in_sparse(
                        sp.isparse,
                        n,
                        sp.nzmax,
                        sp.ia,
                        sp.ja,
                        i,
                        j,
                        Some(hint),
                    )
                    .map_err(|_| {
                        NumError::InvalidParameter(
                            "find_loc_in_sparse out of bounds (#674, #169)",
                        )
                    })?;
                    let bb = fmas[ix(ldmas, off(i, d.mbdiag, j), j)];
                    match loc {
                        Some(k) => {
                            sar[k - 1] += alphn * bb;
                            sai[k - 1] = betan * bb;
                            hint = k;
                        }
                        // ier = -1 from find_loc_in_sparse: bad sparsity.
                        None if bb != 0.0 => return Ok(-1),
                        // The hint only speeds the search up.
                        None => hint = 0,
                    }
                }
            }
            solver.decsolcs(0, n, sp.nzmax, sp.ia, sp.ja, sar, sai, br, bi)
        }
        4 => {
            for j in 1..=n {
                for i in 1..=d.mbjac {
                    let imle = i + mle;
                    e2r[ix(lde1, imle, j)] = -fjac[ix(ldjac, i, j)];
                    e2i[ix(lde1, imle, j)] = 0.0;
                }
                let lo_i = 1_usize.max((d.mumas + 2).saturating_sub(j));
                let hi_i = d.mbb.min((d.mumas + 1 + n).saturating_sub(j));
                for i in lo_i..=hi_i {
                    let ib = i + d.mdiff;
                    let bb = fmas[ix(ldmas, i, j)];
                    e2r[ix(lde1, ib, j)] += alphn * bb;
                    e2i[ix(lde1, ib, j)] = betan * bb;
                }
            }
            solver.decsolc(0, n, lde1, e2r, e2i, mle, mue, br, bi, ip2)
        }
        5 => {
            for j in 1..=n {
                for i in 1..=n {
                    let bb = fmas[ix(ldmas, i, j)];
                    e2r[ix(lde1, i, j)] = bb * alphn - fjac[ix(ldjac, i, j)];
                    e2i[ix(lde1, i, j)] = bb * betan;
                }
            }
            solver.decsolc(0, n, lde1, e2r, e2i, n, n, br, bi, ip2)
        }
        6 => 0,
        _ => invalid("decomc", ijob),
    };
    Ok(ier)
}

/// `decsolc_done` (`decomc.dek:304-429`): deallocates the complex solver
/// state (`iop = 2`) with the same dispatch as [`decomc`]. Returns `ier`.
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`decomc.dek:426-428`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn decsolc_done<S: Decsolc + Decsolcs>(
    d: &HairerDims,
    e2r: &mut [f64],
    e2i: &mut [f64],
    ip2: &mut [i32],
    br: &mut [f64],
    bi: &mut [f64],
    ijob: i32,
    sp: &SparseArgs<'_>,
    sar: &mut [f64],
    sai: &mut [f64],
    solver: &mut S,
) -> i32 {
    let (n, nm1, lde1) = (d.n, d.nm1, d.lde1);
    match goto_label(ijob) {
        1 | 3 | 5 => solver.decsolc(2, n, lde1, e2r, e2i, n, n, br, bi, ip2),
        8 | 9 => {
            solver.decsolcs(2, n, sp.nzmax, sp.ia, sp.ja, sar, sai, br, bi)
        }
        11 | 13 | 15 => {
            solver.decsolc(2, nm1, lde1, e2r, e2i, nm1, nm1, br, bi, ip2)
        }
        2 | 4 => {
            solver.decsolc(2, n, lde1, e2r, e2i, d.mle, d.mue, br, bi, ip2)
        }
        12 | 14 => {
            solver.decsolc(2, nm1, lde1, e2r, e2i, d.mle, d.mue, br, bi, ip2)
        }
        6 => 0,
        _ => invalid("decsolc_done", ijob),
    }
}

/// `decsol_done` (`decsol_done.dek:1-138`): deallocates the real solver state
/// (`iop = 2`) with the same dispatch as [`decomr`]. Returns `ier`. Labels
/// 13 and 15 branch to label 5, which frees with `n`; label 14 branches to
/// label 12 (`decsol_done.dek:96-127`).
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`decsol_done.dek:135-137`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn decsol_done<S: Decsol + Decsols + DecsolBlk>(
    d: &HairerDims,
    e1: &mut [f64],
    ip1: &mut [i32],
    ak: &mut [f64],
    ijob: i32,
    sp: &SparseArgs<'_>,
    sa: &mut [f64],
    blk: &mut BlockArgs<'_>,
    solver: &mut S,
) -> i32 {
    let (n, nm1, lde1) = (d.n, d.nm1, d.lde1);
    if blk.nvar > 0 {
        return solver.decsolblk(
            2,
            blk.caller_id,
            blk.nvar,
            blk.nz,
            blk.lblk,
            blk.dblk,
            blk.ublk,
            ak,
            ip1,
        );
    }
    match goto_label(ijob) {
        1 | 3 | 5 | 13 | 15 => solver.decsol(2, n, lde1, e1, n, n, ak, ip1),
        8 | 9 => solver.decsols(2, n, sp.nzmax, sp.ia, sp.ja, sa, ak),
        11 => solver.decsol(2, nm1, lde1, e1, nm1, nm1, ak, ip1),
        2 | 4 => solver.decsol(2, n, lde1, e1, d.mle, d.mue, ak, ip1),
        12 | 14 => solver.decsol(2, nm1, lde1, e1, d.mle, d.mue, ak, ip1),
        6 => 0,
        _ => invalid("decsol_done", ijob),
    }
}

/// Right-hand-side callback of `estrad`: `fcn(n, x, h, y, f, lrpar, rpar,
/// lipar, ipar, ier)` of `num_fcn.dek` (the parameter arrays belong to the
/// closure). Returns `ier`.
pub type EstradFcn<'a> =
    dyn FnMut(usize, f64, f64, &[f64], &mut [f64]) -> i32 + 'a;

/// Scalars `estrad` reads.
#[derive(Clone, Copy, Debug)]
pub struct EstradScalars {
    /// Number of components entering the refined error norm (`nerror`).
    pub nerror: usize,
    /// Step size.
    pub h: f64,
    /// Error-estimator weights `dd1`, `dd2`, `dd3`.
    pub dd: [f64; 3],
    /// Current abscissa.
    pub x: f64,
    /// `fac1` of the Radau5 step.
    pub fac1: f64,
    /// First step flag.
    pub first: bool,
    /// Previous step rejected flag.
    pub reject: bool,
}

/// Second-order-structure back substitution shared by labels 48/45 and
/// 41/42 of `estrad.dek` (`:74-90`, `:106-122`, `:278-294`, `:299-315`).
fn estrad_second_order<S: Decsol>(
    d: &HairerDims,
    fjac: &[f64],
    fac1: f64,
    e1: &mut [f64],
    cont: &mut [f64],
    ip1: &mut [i32],
    solver: &mut S,
    banded: bool,
) -> i32 {
    let (m1, m2, nm1, lde1) = (d.m1, d.m2, d.nm1, d.lde1);
    let mm = m1 / m2;
    for j in 1..=m2 {
        let mut sum1 = 0.0_f64;
        for k in (0..mm).rev() {
            sum1 = spyres_math::f_div_mesa(
                spyres_math::f_add_mesa(cont[j + k * m2 - 1], sum1),
                fac1,
            );
            if banded {
                for i in lo(j, d.mujac)..=nm1.min(j + d.mljac) {
                    cont[i + m1 - 1] = spyres_math::f_add_mesa(
                        cont[i + m1 - 1],
                        spyres_math::f_mul_mesa(
                            fjac[ix(d.ldjac, i + d.mujac + 1 - j, j + k * m2)],
                            sum1,
                        ),
                    );
                }
            } else {
                for i in 1..=nm1 {
                    cont[i + m1 - 1] = spyres_math::f_add_mesa(
                        cont[i + m1 - 1],
                        spyres_math::f_mul_mesa(
                            fjac[ix(d.ldjac, i, j + k * m2)],
                            sum1,
                        ),
                    );
                }
            }
        }
    }
    let ier = if banded {
        solver.decsol(1, nm1, lde1, e1, d.mle, d.mue, &mut cont[m1..], ip1)
    } else {
        solver.decsol(1, nm1, lde1, e1, nm1, nm1, &mut cont[m1..], ip1)
    };
    for i in (1..=m1).rev() {
        cont[i - 1] = spyres_math::f_div_mesa(
            spyres_math::f_add_mesa(cont[i - 1], cont[m2 + i - 1]),
            fac1,
        );
    }
    ier
}

/// `estrad` (`estrad.dek:1-332`): the Radau5 error estimate. Forms
/// `cont = (dd1*z1 + dd2*z2 + dd3*z3)/h + y0` (through the mass matrix for
/// `ijob` 3 to 5 and 9 to 15), solves with the factored `E1`, and sets
/// `err` to the scaled rms norm; on the first or a rejected step with
/// `err >= 1` it refines the estimate with one more evaluation of `fcn`.
/// Updates `nfcn` and `err`; returns `ier`.
///
/// Reproduced as upstream: for `ijob = 9` the sparse solve
/// (`estrad.dek:152`) is applied to `z1`, not to `cont`, the vector the
/// other variants solve and `err` is computed from; and the refinement
/// dispatch at `estrad.dek:272` sends `ijob = 8` to the invalid branch
/// although the first dispatch accepts it.
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`estrad.dek:329-331`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn estrad<S: Decsol + Decsols>(
    d: &HairerDims,
    sc: &EstradScalars,
    fjac: &[f64],
    fmas: &[f64],
    fcn: &mut EstradFcn<'_>,
    nfcn: &mut i32,
    y0: &[f64],
    y: &[f64],
    ijob: i32,
    e1: &mut [f64],
    z1: &mut [f64],
    z2: &[f64],
    z3: &[f64],
    cont: &mut [f64],
    f1: &mut [f64],
    f2: &mut [f64],
    ip1: &mut [i32],
    scal: &[f64],
    err: &mut f64,
    sp: &SparseArgs<'_>,
    sa: &mut [f64],
    solver: &mut S,
) -> i32 {
    let (n, m1, nm1, lde1) = (d.n, d.m1, d.nm1, d.lde1);
    let ldmas = d.ldmas;
    let (mle, mue) = (d.mle, d.mue);
    let fac1 = sc.fac1;
    let hee1 = sc.dd[0] / sc.h;
    let hee2 = sc.dd[1] / sc.h;
    let hee3 = sc.dd[2] / sc.h;
    let zsum =
        |z1: &[f64], i: usize| hee1 * z1[i] + hee2 * z2[i] + hee3 * z3[i];
    // Prefix shared by labels 1, 8, 11, 2, 12 (`estrad.dek:50-58`).
    let plain = |z1: &[f64], f2: &mut [f64], cont: &mut [f64], cnt: usize| {
        for i in 0..cnt {
            f2[i] = zsum(z1, i);
            cont[i] = f2[i] + y0[i];
        }
    };
    // Prefix of labels 3, 9, 4 (banded mass) and 5 (full mass).
    let massed =
        |z1: &[f64], f1: &mut [f64], f2: &mut [f64], cont: &mut [f64]| {
            for i in 0..n {
                f1[i] = zsum(z1, i);
            }
            for i in 1..=n {
                let mut sum = 0.0_f64;
                if ijob == 5 {
                    for j in 1..=n {
                        sum += fmas[ix(ldmas, i, j)] * f1[j - 1];
                    }
                } else {
                    for j in lo(i, d.mlmas)..=n.min(i + d.mumas) {
                        sum +=
                            fmas[ix(ldmas, off(i, d.mbdiag, j), j)] * f1[j - 1];
                    }
                }
                f2[i - 1] = sum;
                cont[i - 1] = sum + y0[i - 1];
            }
        };
    // Prefix of labels 13, 14, 15 (second order with mass matrix).
    let massed2 =
        |z1: &[f64], f1: &mut [f64], f2: &mut [f64], cont: &mut [f64]| {
            for i in 0..m1 {
                f2[i] = zsum(z1, i);
                cont[i] = f2[i] + y0[i];
            }
            for i in m1..n {
                f1[i] = zsum(z1, i);
            }
            for i in 1..=nm1 {
                let mut sum = 0.0_f64;
                if ijob == 15 {
                    for j in 1..=nm1 {
                        sum += fmas[ix(ldmas, i, j)] * f1[j + m1 - 1];
                    }
                } else {
                    for j in lo(i, d.mlmas)..=nm1.min(i + d.mumas) {
                        sum += fmas[ix(ldmas, off(i, d.mbdiag, j), j)]
                            * f1[j + m1 - 1];
                    }
                }
                let im1 = i + m1;
                f2[im1 - 1] = sum;
                cont[im1 - 1] = sum + y0[im1 - 1];
            }
        };
    let mut ier = match goto_label(ijob) {
        1 => {
            plain(z1, f2, cont, n);
            solver.decsol(1, n, lde1, e1, n, n, cont, ip1)
        }
        8 => {
            plain(z1, f2, cont, n);
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, cont)
        }
        11 => {
            plain(z1, f2, cont, n);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, false)
        }
        2 => {
            plain(z1, f2, cont, n);
            solver.decsol(1, n, lde1, e1, mle, mue, cont, ip1)
        }
        12 => {
            plain(z1, f2, cont, n);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, true)
        }
        3 | 5 => {
            massed(z1, f1, f2, cont);
            solver.decsol(1, n, lde1, e1, n, n, cont, ip1)
        }
        9 => {
            massed(z1, f1, f2, cont);
            // Upstream solves z1 here (estrad.dek:152, #1401), not cont.
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, z1)
        }
        4 => {
            massed(z1, f1, f2, cont);
            solver.decsol(1, n, lde1, e1, mle, mue, cont, ip1)
        }
        13 | 15 => {
            massed2(z1, f1, f2, cont);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, false)
        }
        14 => {
            massed2(z1, f1, f2, cont);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, true)
        }
        6 => return 0,
        _ => invalid("estrad", ijob),
    };
    // Label 77 (`estrad.dek:254-271`).
    *err = 0.0;
    for i in 0..n {
        let t = cont[i] / scal[i];
        *err += t * t;
    }
    *err = f_max_mesa((*err / n as f64).sqrt(), 1.0e-10);
    if *err < 1.0 {
        return ier;
    }
    if sc.first || sc.reject {
        for i in 0..n {
            cont[i] += y[i];
        }
        ier = fcn(n, sc.x, sc.h, cont, f1);
        if ier != 0 {
            return ier;
        }
        *nfcn += 1;
        for i in 0..n {
            cont[i] = f1[i] + f2[i];
        }
        // `GOTO (31,32,31,32,31,32,55,55,33,55,41,42,41,42,41)`.
        ier = match goto_label(ijob) {
            1 | 3 | 5 => solver.decsol(1, n, lde1, e1, n, n, cont, ip1),
            2 | 4 | 6 => solver.decsol(1, n, lde1, e1, mle, mue, cont, ip1),
            9 => solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, cont),
            11 | 13 | 15 => {
                estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, false)
            }
            12 | 14 => {
                estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, true)
            }
            // ijob 8 is rejected here (estrad.dek:272, #1402).
            _ => invalid("estrad", ijob),
        };
        *err = 0.0;
        for i in 0..sc.nerror {
            let t = cont[i] / scal[i];
            *err += t * t;
        }
        *err = f_max_mesa((*err / sc.nerror as f64).sqrt(), 1.0e-10);
    }
    ier
}

/// The `z` update shared by every `slvrad` variant that has no mass matrix
/// (`slvrad.dek:46-52`), for the first `cnt` components.
fn slvrad_plain(
    z1: &mut [f64],
    z2: &mut [f64],
    z3: &mut [f64],
    f1: &[f64],
    f2: &[f64],
    f3: &[f64],
    fac1: f64,
    alphn: f64,
    betan: f64,
    cnt: usize,
) {
    for i in 0..cnt {
        let s2 = -f2[i];
        let s3 = -f3[i];
        z1[i] -= f1[i] * fac1;
        z2[i] = z2[i] + s2 * alphn - s3 * betan;
        z3[i] = z3[i] + s3 * alphn + s2 * betan;
    }
}

/// `z` update of one component with mass-matrix sums `s1`, `s2`, `s3`.
#[inline]
fn slvrad_mass_update(
    z1: &mut f64,
    z2: &mut f64,
    z3: &mut f64,
    s: (f64, f64, f64),
    fac1: f64,
    alphn: f64,
    betan: f64,
) {
    let (s1, s2, s3) = s;
    *z1 += s1 * fac1;
    *z2 = *z2 + s2 * alphn - s3 * betan;
    *z3 = *z3 + s3 * alphn + s2 * betan;
}

/// Labels 48 (dense) and 45 (banded) and the back transformation at label
/// 49 of `slvrad.dek` (`:85-120`, `:145-172`). Returns `ier` of `decsolc`.
fn slvrad_second_order<S: Decsol + Decsolc>(
    d: &HairerDims,
    fjac: &[f64],
    fac1: f64,
    alphn: f64,
    betan: f64,
    banded: bool,
    z1: &mut [f64],
    z2: &mut [f64],
    z3: &mut [f64],
    e1: &mut [f64],
    e2r: &mut [f64],
    e2i: &mut [f64],
    ip1: &mut [i32],
    ip2: &mut [i32],
    solver: &mut S,
) -> i32 {
    let (m1, m2, nm1, lde1) = (d.m1, d.m2, d.nm1, d.lde1);
    let (mle, mue) = (d.mle, d.mue);
    let abno = alphn * alphn + betan * betan;
    let mm = m1 / m2;
    for j in 1..=m2 {
        let mut sum1 = 0.0_f64;
        let mut sum2 = 0.0_f64;
        let mut sum3 = 0.0_f64;
        for k in (0..mm).rev() {
            let jkm = j + k * m2;
            sum1 = (z1[jkm - 1] + sum1) / fac1;
            let sumh = (z2[jkm - 1] + sum2) / abno;
            sum3 = (z3[jkm - 1] + sum3) / abno;
            sum2 = sumh * alphn + sum3 * betan;
            sum3 = sum3 * alphn - sumh * betan;
            if banded {
                for i in lo(j, d.mujac)..=nm1.min(j + d.mljac) {
                    let im1 = i + m1;
                    let ffja = fjac[ix(d.ldjac, i + d.mujac + 1 - j, jkm)];
                    z1[im1 - 1] += ffja * sum1;
                    z2[im1 - 1] += ffja * sum2;
                    z3[im1 - 1] += ffja * sum3;
                }
            } else {
                for i in 1..=nm1 {
                    let im1 = i + m1;
                    z1[im1 - 1] += fjac[ix(d.ldjac, i, jkm)] * sum1;
                    z2[im1 - 1] += fjac[ix(d.ldjac, i, jkm)] * sum2;
                    z3[im1 - 1] += fjac[ix(d.ldjac, i, jkm)] * sum3;
                }
            }
        }
    }
    let (ml, mu) = if banded { (mle, mue) } else { (nm1, nm1) };
    let _ = solver.decsol(1, nm1, lde1, e1, ml, mu, &mut z1[m1..], ip1);
    let ier = solver.decsolc(
        1,
        nm1,
        lde1,
        e2r,
        e2i,
        ml,
        mu,
        &mut z2[m1..],
        &mut z3[m1..],
        ip2,
    );
    // Label 49.
    for i in (1..=m1).rev() {
        let mpi = m2 + i;
        z1[i - 1] = (z1[i - 1] + z1[mpi - 1]) / fac1;
        let z2i = z2[i - 1] + z2[mpi - 1];
        let z3i = z3[i - 1] + z3[mpi - 1];
        z3[i - 1] = (z3i * alphn - z2i * betan) / abno;
        z2[i - 1] = (z2i * alphn + z3i * betan) / abno;
    }
    ier
}

/// `slvrad` (`slvrad.dek:1-335`): solves the Radau5 linear systems with the
/// factored real matrix `E1` and complex matrix `E2` for `ijob` 1 to 15
/// (14 shares label 13 and then joins label 45). `e2r`, `e2i` are the
/// factored complex matrix; `z1`, `z2`, `z3` hold the right-hand sides and
/// are overwritten with the solution. Returns `ier` of the last solve.
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`slvrad.dek:332-334`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn slvrad<S: Decsol + Decsols + Decsolc + Decsolcs>(
    d: &HairerDims,
    fjac: &[f64],
    fmas: &[f64],
    fac1: f64,
    alphn: f64,
    betan: f64,
    e1: &mut [f64],
    e2r: &mut [f64],
    e2i: &mut [f64],
    z1: &mut [f64],
    z2: &mut [f64],
    z3: &mut [f64],
    f1: &[f64],
    f2: &[f64],
    f3: &[f64],
    ip1: &mut [i32],
    ip2: &mut [i32],
    ijob: i32,
    sp: &SparseArgs<'_>,
    sa: &mut [f64],
    sar: &mut [f64],
    sai: &mut [f64],
    solver: &mut S,
) -> i32 {
    let (n, m1, nm1, lde1) = (d.n, d.m1, d.nm1, d.lde1);
    let (mle, mue, ldmas) = (d.mle, d.mue, d.ldmas);
    // Mass-matrix sums for component `i` over the columns `jr`, with the
    // `f` offset `joff` (0 for n-sized, `m1` for second-order systems).
    let mass_sums = |i: usize,
                     jr: std::ops::RangeInclusive<usize>,
                     full: bool,
                     joff: usize,
                     f1: &[f64],
                     f2: &[f64],
                     f3: &[f64]|
     -> (f64, f64, f64) {
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        for j in jr {
            let bb = if full {
                fmas[ix(ldmas, i, j)]
            } else {
                fmas[ix(ldmas, off(i, d.mbdiag, j), j)]
            };
            s1 -= bb * f1[j + joff - 1];
            s2 -= bb * f2[j + joff - 1];
            s3 -= bb * f3[j + joff - 1];
        }
        (s1, s2, s3)
    };
    match goto_label(ijob) {
        1 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            let _ = solver.decsol(1, n, lde1, e1, n, n, z1, ip1);
            solver.decsolc(1, n, lde1, e2r, e2i, n, n, z2, z3, ip2)
        }
        8 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            let _ = solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, z1);
            solver.decsolcs(1, n, sp.nzmax, sp.ia, sp.ja, sar, sai, z2, z3)
        }
        11 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            slvrad_second_order(
                d, fjac, fac1, alphn, betan, false, z1, z2, z3, e1, e2r, e2i,
                ip1, ip2, solver,
            )
        }
        2 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            let _ = solver.decsol(1, n, lde1, e1, mle, mue, z1, ip1);
            solver.decsolc(1, n, lde1, e2r, e2i, mle, mue, z2, z3, ip2)
        }
        12 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            slvrad_second_order(
                d, fjac, fac1, alphn, betan, true, z1, z2, z3, e1, e2r, e2i,
                ip1, ip2, solver,
            )
        }
        3 | 4 | 5 | 9 => {
            for i in 1..=n {
                let s = if ijob == 5 {
                    mass_sums(i, 1..=n, true, 0, f1, f2, f3)
                } else {
                    mass_sums(
                        i,
                        lo(i, d.mlmas)..=n.min(i + d.mumas),
                        false,
                        0,
                        f1,
                        f2,
                        f3,
                    )
                };
                let (a, b, c) =
                    (&mut z1[i - 1], &mut z2[i - 1], &mut z3[i - 1]);
                slvrad_mass_update(a, b, c, s, fac1, alphn, betan);
            }
            match ijob {
                9 => {
                    let _ =
                        solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, z1);
                    solver.decsolcs(
                        1, n, sp.nzmax, sp.ia, sp.ja, sar, sai, z2, z3,
                    )
                }
                4 => {
                    let _ = solver.decsol(1, n, lde1, e1, mle, mue, z1, ip1);
                    solver.decsolc(1, n, lde1, e2r, e2i, mle, mue, z2, z3, ip2)
                }
                _ => {
                    let _ = solver.decsol(1, n, lde1, e1, n, n, z1, ip1);
                    solver.decsolc(1, n, lde1, e2r, e2i, n, n, z2, z3, ip2)
                }
            }
        }
        13..=15 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, m1);
            for i in 1..=nm1 {
                let im1 = i + m1;
                let s = if ijob == 15 {
                    mass_sums(i, 1..=nm1, true, m1, f1, f2, f3)
                } else {
                    mass_sums(
                        i,
                        lo(i, d.mlmas)..=nm1.min(i + d.mumas),
                        false,
                        m1,
                        f1,
                        f2,
                        f3,
                    )
                };
                let (a, b, c) =
                    (&mut z1[im1 - 1], &mut z2[im1 - 1], &mut z3[im1 - 1]);
                slvrad_mass_update(a, b, c, s, fac1, alphn, betan);
            }
            slvrad_second_order(
                d,
                fjac,
                fac1,
                alphn,
                betan,
                ijob == 14,
                z1,
                z2,
                z3,
                e1,
                e2r,
                e2i,
                ip1,
                ip2,
                solver,
            )
        }
        6 => 0,
        _ => invalid("slvrad", ijob),
    }
}

/// `slvrod` (`slvrod.dek:1-395`): solves the Rosenbrock stage system. Forms
/// `ak = dy + hd*fx` (or `dy` when `hd == 0`), adds the `ynew` (mass
/// matrix times `ynew` for `ijob` 3, 4, 5, 6, 9) when `not_stage1`, and
/// applies the factored matrix. Returns `ier`.
///
/// `ijob` 11, 12, 13, 14 and 15 are the second-order variants, which
/// upstream does not support (`mesa_error`, `slvrod.dek:201-202`, `:256-257`,
/// `:302-303`, `:356-357`); they panic. With `nvar > 0` the block solve is the
/// whole routine; the iterative-refinement code after its `return`
/// (`slvrod.dek:93-143`) is unreachable upstream and is not ported.
///
/// # Panics
///
/// Panics on `nvar*nz != n` (`slvrod.dek:56`, `stop`), on the unsupported
/// second-order `ijob` values and on an invalid `ijob`
/// (`slvrod.dek:392-394`).
pub fn slvrod<S: Decsol + Decsols + DecsolBlk>(
    d: &HairerDims,
    fmas: &[f64],
    e: &mut [f64],
    ip: &mut [i32],
    dy: &[f64],
    ak: &mut [f64],
    fx: &[f64],
    ynew: &[f64],
    hd: f64,
    ijob: i32,
    not_stage1: bool,
    sp: &SparseArgs<'_>,
    sa: &mut [f64],
    blk: &mut BlockArgs<'_>,
    solver: &mut S,
) -> i32 {
    let (n, lde) = (d.n, d.lde1);
    let (mle, mue, ldmas) = (d.mle, d.mue, d.ldmas);
    if hd == 0.0 {
        ak[..n].copy_from_slice(&dy[..n]);
    } else {
        // `ak(i) = dy(i) + hd*fx(i)` (`slvrod.dek:47`). The reference object
        // (`mod_dc_decsol.o` `slvrod` +0x640) runs pairs as
        // `mulpd hd, fx` then `addpd dy` into the product; the odd tail
        // (+0x684) as `mulsd fx, hd` then `addsd dy`. The x86 helpers keep
        // those NaN bits on every host (#1606).
        let paired = n & !1;
        for i in 0..n {
            let prod = if i < paired {
                f_mul_mesa(fx[i], hd)
            } else {
                f_mul_mesa(hd, fx[i])
            };
            ak[i] = f_add_mesa(prod, dy[i]);
        }
    }
    if blk.nvar > 0 {
        assert!(blk.nvar * blk.nz == n, "slvrod: bad nvar*nz /= n");
        if not_stage1 {
            for i in 0..n {
                ak[i] = f_add_mesa(ak[i], ynew[i]);
            }
        }
        return solver.decsolblk(
            1,
            blk.caller_id,
            blk.nvar,
            blk.nz,
            blk.lblk,
            blk.dblk,
            blk.ublk,
            ak,
            ip,
        );
    }
    // `ak(i) = ak(i) + sum_j fmas(.,j)*ynew(j)` of labels 3, 4, 5, 6, 9. The
    // reference object (`mod_dc_decsol.o` `slvrod` +0x840, +0xac0) multiplies
    // with `fmas` as destination, accumulates into `sum`, and adds `ak(i)`
    // into `sum` (`addsd ak(i), sum`), so the helpers take that order (#1606).
    let add_mass = |ak: &mut [f64], full: bool| {
        for i in 1..=n {
            let mut sum = 0.0_f64;
            if full {
                for j in 1..=n {
                    sum = f_add_mesa(
                        sum,
                        f_mul_mesa(fmas[ix(ldmas, i, j)], ynew[j - 1]),
                    );
                }
            } else {
                for j in lo(i, d.mlmas)..=n.min(i + d.mumas) {
                    sum = f_add_mesa(
                        sum,
                        f_mul_mesa(
                            fmas[ix(ldmas, off(i, d.mbdiag, j), j)],
                            ynew[j - 1],
                        ),
                    );
                }
            }
            ak[i - 1] = f_add_mesa(sum, ak[i - 1]);
        }
    };
    // `ak(i) = ak(i) + ynew(i)` (`slvrod.dek:154`): `addsd ynew(i), ak(i)`
    // (`mod_dc_decsol.o` `slvrod` +0x540).
    let add_ynew = |ak: &mut [f64]| {
        for i in 0..n {
            ak[i] = f_add_mesa(ak[i], ynew[i]);
        }
    };
    match goto_label(ijob) {
        1 => {
            if not_stage1 {
                add_ynew(ak);
            }
            solver.decsol(1, n, lde, e, n, n, ak, ip)
        }
        8 => {
            if not_stage1 {
                add_ynew(ak);
            }
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, ak)
        }
        9 => {
            if not_stage1 {
                add_mass(ak, false);
            }
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, ak)
        }
        2 => {
            if not_stage1 {
                add_ynew(ak);
            }
            solver.decsol(1, n, lde, e, mle, mue, ak, ip)
        }
        3 => {
            if not_stage1 {
                add_mass(ak, false);
            }
            solver.decsol(1, n, lde, e, n, n, ak, ip)
        }
        4 => {
            if not_stage1 {
                add_mass(ak, false);
            }
            solver.decsol(1, n, lde, e, mle, mue, ak, ip)
        }
        5 => {
            if not_stage1 {
                add_mass(ak, true);
            }
            solver.decsol(1, n, lde, e, n, n, ak, ip)
        }
        6 => {
            // The solve sits inside the `not_stage1` block
            // (`slvrod.dek:375-388`).
            if not_stage1 {
                add_mass(ak, true);
                solver.decsol(1, n, lde, e, mle, mue, ak, ip)
            } else {
                0
            }
        }
        11..=15 => {
            panic!("SLVROD: second order not supported (ijob {ijob})")
        }
        _ => invalid("slvrod", ijob),
    }
}
