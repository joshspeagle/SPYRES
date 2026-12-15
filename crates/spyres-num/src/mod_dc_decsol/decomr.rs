//! Real matrix build/factorization (`decomr`) and teardown (`decsol_done`)
//! from `decomr.dek` and `decsol_done.dek`.

use super::{
    goto_label, invalid, ix, lo, off, BlockArgs, Decsols, HairerDims,
    SparseArgs,
};
use crate::mod_newton::{Decsol, DecsolBlk};
use crate::NumError;
use spyres_mtx::find_loc_in_sparse;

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
