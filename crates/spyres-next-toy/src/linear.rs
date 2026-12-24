// SPDX-License-Identifier: GPL-3.0-or-later
//! Block-tridiagonal LU (block Thomas algorithm) with partial pivoting
//! inside each diagonal block: the baseline linear solver of the toy
//! recipe.
//!
//! Forward elimination from the surface (`k = 0`) to the centre forms
//! `D'_0 = D_0`, `D'_k = D_k - L_k G_{k-1}` and `G_k = D'_k^-1 U_k`; the
//! solve is `y_k = D'_k^-1 (b_k - L_k y_{k-1})` followed by
//! `x_k = y_k - G_k x_{k+1}`. Serial and deterministic: results do not
//! depend on the thread count. The algorithm is generic and belongs in the
//! planned `spyres-next-linalg` crate once prototype `P-LIN` starts.

use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, LinearError,
    WorkEvent,
};

use crate::dense::{lu_factor, lu_solve};

/// A block-tridiagonal factorization held by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockLu {
    n_zones: usize,
    n_vars: usize,
    /// LU factors of `D'_k`, column-major blocks, zone-major.
    lu: Vec<f64>,
    /// Row pivots of each `D'_k`.
    piv: Vec<usize>,
    /// `G_k = D'_k^-1 U_k`, column-major blocks, zone-major.
    g: Vec<f64>,
    /// Copy of the sub-diagonal blocks `L_k`.
    lower: Vec<f64>,
}

/// The block Thomas solver.
#[derive(Debug, Clone, Copy, Default)]
pub struct BlockThomas;

impl BlockTridiagonalSolver for BlockThomas {
    type Factor = BlockLu;

    fn factor(
        &mut self,
        m: &BlockTridiagonal,
        work: &mut CostCounters,
    ) -> Result<BlockLu, LinearError> {
        work.record(WorkEvent::Factorization, 1);
        let (nz, nv) = (m.n_zones(), m.n_vars());
        let bs = nv * nv;
        let mut lu = m.diag.clone();
        let mut piv = vec![0usize; nz * nv];
        let mut g = vec![0.0; nz * bs];
        for k in 0..nz {
            if k > 0 {
                // D'_k = D_k - L_k G_{k-1}.
                let dk = &mut lu[k * bs..(k + 1) * bs];
                let lk = &m.lower[k * bs..(k + 1) * bs];
                let gp = &g[(k - 1) * bs..k * bs];
                for j in 0..nv {
                    for p in 0..nv {
                        let gpj = gp[j * nv + p];
                        if gpj != 0.0 {
                            for i in 0..nv {
                                dk[j * nv + i] -= lk[p * nv + i] * gpj;
                            }
                        }
                    }
                }
            }
            let block = &mut lu[k * bs..(k + 1) * bs];
            if block.iter().any(|v| !v.is_finite()) {
                return Err(LinearError::NonFinite { zone: k });
            }
            lu_factor(block, nv, &mut piv[k * nv..(k + 1) * nv])
                .map_err(|()| LinearError::Singular { zone: k })?;
            if k + 1 < nz {
                let gk = &mut g[k * bs..(k + 1) * bs];
                gk.copy_from_slice(&m.upper[k * bs..(k + 1) * bs]);
                let blk = &lu[k * bs..(k + 1) * bs];
                let pk = &piv[k * nv..(k + 1) * nv];
                for j in 0..nv {
                    lu_solve(blk, nv, pk, &mut gk[j * nv..(j + 1) * nv]);
                }
            }
        }
        Ok(BlockLu {
            n_zones: nz,
            n_vars: nv,
            lu,
            piv,
            g,
            lower: m.lower.clone(),
        })
    }

    fn solve(
        &mut self,
        f: &BlockLu,
        rhs: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), LinearError> {
        work.record(WorkEvent::Solve, 1);
        let (nz, nv) = (f.n_zones, f.n_vars);
        let bs = nv * nv;
        if rhs.len() != nz * nv {
            return Err(LinearError::Shape {
                expected: nz * nv,
                got: rhs.len(),
            });
        }
        let mut tmp = vec![0.0; nv];
        for k in 0..nz {
            if k > 0 {
                let lk = &f.lower[k * bs..(k + 1) * bs];
                tmp.copy_from_slice(&rhs[(k - 1) * nv..k * nv]);
                let bk = &mut rhs[k * nv..(k + 1) * nv];
                for (p, yp) in tmp.iter().enumerate() {
                    for i in 0..nv {
                        bk[i] -= lk[p * nv + i] * yp;
                    }
                }
            }
            lu_solve(
                &f.lu[k * bs..(k + 1) * bs],
                nv,
                &f.piv[k * nv..(k + 1) * nv],
                &mut rhs[k * nv..(k + 1) * nv],
            );
        }
        for k in (0..nz.saturating_sub(1)).rev() {
            tmp.copy_from_slice(&rhs[(k + 1) * nv..(k + 2) * nv]);
            let gk = &f.g[k * bs..(k + 1) * bs];
            let xk = &mut rhs[k * nv..(k + 1) * nv];
            for (p, xp) in tmp.iter().enumerate() {
                for i in 0..nv {
                    xk[i] -= gk[p * nv + i] * xp;
                }
            }
        }
        if let Some(i) = rhs.iter().position(|v| !v.is_finite()) {
            return Err(LinearError::NonFinite { zone: i / nv });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::BlockThomas;
    use spyres_next_num::{
        BlockTridiagonal, BlockTridiagonalSolver, CostCounters,
    };

    /// Multiplies the block-tridiagonal matrix by `x`.
    fn apply(m: &BlockTridiagonal, x: &[f64]) -> Vec<f64> {
        let (nz, nv) = (m.n_zones(), m.n_vars());
        let mut y = vec![0.0; nz * nv];
        for k in 0..nz {
            for i in 0..nv {
                let mut s = 0.0;
                for j in 0..nv {
                    s += m.diag[m.index(k, i, j)] * x[k * nv + j];
                    if k > 0 {
                        s += m.lower[m.index(k, i, j)] * x[(k - 1) * nv + j];
                    }
                    if k + 1 < nz {
                        s += m.upper[m.index(k, i, j)] * x[(k + 1) * nv + j];
                    }
                }
                y[k * nv + i] = s;
            }
        }
        y
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // small test indices
    fn block_thomas_reproduces_a_known_solution_to_rounding() {
        let (nz, nv) = (7, 3);
        let mut m = BlockTridiagonal::zeros(nz, nv);
        // Deterministic entries; a permuted diagonal forces pivoting.
        for k in 0..nz {
            for i in 0..nv {
                for j in 0..nv {
                    let s = (k * 31 + i * 7 + j * 3) as f64;
                    let idx = m.index(k, i, j);
                    m.diag[idx] = if (i + 1) % nv == j {
                        10.0
                    } else {
                        0.1 * (s % 5.0)
                    };
                    if k > 0 {
                        m.lower[idx] = 0.3 * ((s * 1.7) % 3.0 - 1.0);
                    }
                    if k + 1 < nz {
                        m.upper[idx] = 0.2 * ((s * 2.3) % 3.0 - 1.0);
                    }
                }
            }
        }
        let x: Vec<f64> = (0..nz * nv).map(|i| 1.0 + i as f64 * 0.25).collect();
        let mut b = apply(&m, &x);
        let mut w = CostCounters::default();
        let mut s = BlockThomas;
        let f = s.factor(&m, &mut w).unwrap();
        s.solve(&f, &mut b, &mut w).unwrap();
        for (a, e) in b.iter().zip(&x) {
            assert!((a - e).abs() <= 1e-13 * e.abs(), "{a} vs {e}");
        }
        assert_eq!((w.factorizations, w.solves), (1, 1));
    }
}
