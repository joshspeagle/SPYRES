//! Complex matrix build/factorization (`decomc`) and teardown (`decsolc_done`)
//! from `decomc.dek`.

use super::{
    goto_label, invalid, ix, lo, off, Decsolc, Decsolcs, HairerDims, SparseArgs,
};
use crate::NumError;
use spyres_mtx::find_loc_in_sparse;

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
