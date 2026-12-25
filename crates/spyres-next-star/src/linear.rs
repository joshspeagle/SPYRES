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

use crate::dense::{lu_factor, lu_factor_n, lu_solve, lu_solve_n};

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
        let mut f = BlockLu {
            n_zones: 0,
            n_vars: 0,
            lu: Vec::new(),
            piv: Vec::new(),
            g: Vec::new(),
            lower: Vec::new(),
        };
        self.factor_into(m, &mut f, work)?;
        Ok(f)
    }

    fn factor_into(
        &mut self,
        m: &BlockTridiagonal,
        f: &mut BlockLu,
        work: &mut CostCounters,
    ) -> Result<(), LinearError> {
        let _timer = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::Linear,
        );
        work.record(WorkEvent::Factorization, 1);
        let (nz, nv) = (m.n_zones(), m.n_vars());
        f.n_zones = nz;
        f.n_vars = nv;
        if nv == 4 {
            return factor_fixed::<4, 16>(m, f);
        }
        factor_dyn(m, f)
    }

    fn solve(
        &mut self,
        f: &BlockLu,
        rhs: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), LinearError> {
        let _timer = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::Linear,
        );
        work.record(WorkEvent::Solve, 1);
        let (nz, nv) = (f.n_zones, f.n_vars);
        if rhs.len() != nz * nv {
            return Err(LinearError::Shape {
                expected: nz * nv,
                got: rhs.len(),
            });
        }
        if nv == 4 {
            solve_fixed::<4, 16>(f, rhs);
        } else {
            solve_dyn(f, rhs);
        }
        if let Some(i) = rhs.iter().position(|v| !v.is_finite()) {
            return Err(LinearError::NonFinite { zone: i / nv });
        }
        Ok(())
    }
}

/// The general factorization (any block size).
fn factor_dyn(
    m: &BlockTridiagonal,
    f: &mut BlockLu,
) -> Result<(), LinearError> {
    let (nz, nv) = (m.n_zones(), m.n_vars());
    let bs = nv * nv;
    f.lu.clone_from(&m.diag);

    f.lower.clone_from(&m.lower);
    f.piv.clear();
    f.piv.resize(nz * nv, 0);
    f.g.clear();
    f.g.resize(nz * bs, 0.0);
    let (lu, piv, g) = (&mut f.lu, &mut f.piv, &mut f.g);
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
    Ok(())
}

/// The general solve phase (any block size).
fn solve_dyn(f: &BlockLu, rhs: &mut [f64]) {
    let (nz, nv) = (f.n_zones, f.n_vars);
    let bs = nv * nv;
    {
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
    }
}

/// [`BlockThomas::factor_into`] for blocks of fixed size `N` (`NN = N^2`):
/// the same operations in the same order as the general path, so the
/// factors are bit-identical, on fixed-size arrays without bounds checks
/// (`#2228`).
fn factor_fixed<const N: usize, const NN: usize>(
    m: &BlockTridiagonal,
    f: &mut BlockLu,
) -> Result<(), LinearError> {
    let nz = m.n_zones();
    // Every entry is written below (the last G block stays zero), so the
    // storage is only resized, not cleared.
    f.lu.resize(nz * NN, 0.0);
    f.lower.clone_from(&m.lower);
    f.piv.resize(nz * N, 0);
    f.g.resize(nz * NN, 0.0);
    if nz > 0 {
        f.g[(nz - 1) * NN..].fill(0.0);
    }
    let block = |v: &[f64], k: usize| -> [f64; NN] {
        let mut b = [0.0; NN];
        b.copy_from_slice(&v[k * NN..(k + 1) * NN]);
        b
    };
    let mut gp = [0.0; NN];
    for k in 0..nz {
        let mut dk = block(&m.diag, k);
        if k > 0 {
            // D'_k = D_k - L_k G_{k-1}.
            let lk = block(&m.lower, k);
            for j in 0..N {
                for p in 0..N {
                    let gpj = gp[j * N + p];
                    if gpj != 0.0 {
                        for i in 0..N {
                            dk[j * N + i] -= lk[p * N + i] * gpj;
                        }
                    }
                }
            }
        }
        if dk.iter().any(|v| !v.is_finite()) {
            return Err(LinearError::NonFinite { zone: k });
        }
        let mut piv = [0_usize; N];
        lu_factor_n::<N, NN>(&mut dk, &mut piv)
            .map_err(|()| LinearError::Singular { zone: k })?;
        f.lu[k * NN..(k + 1) * NN].copy_from_slice(&dk);
        f.piv[k * N..(k + 1) * N].copy_from_slice(&piv);
        if k + 1 < nz {
            let mut gk = block(&m.upper, k);
            for j in 0..N {
                let mut col = [0.0; N];
                col.copy_from_slice(&gk[j * N..(j + 1) * N]);
                lu_solve_n::<N, NN>(&dk, &piv, &mut col);
                gk[j * N..(j + 1) * N].copy_from_slice(&col);
            }
            f.g[k * NN..(k + 1) * NN].copy_from_slice(&gk);
            gp = gk;
        }
    }
    Ok(())
}

/// The solve phase for blocks of fixed size `N`, same operations in the
/// same order as [`solve_dyn`].
fn solve_fixed<const N: usize, const NN: usize>(f: &BlockLu, rhs: &mut [f64]) {
    let nz = f.n_zones;
    let blk = |v: &[f64], k: usize| -> [f64; NN] {
        let mut b = [0.0; NN];
        b.copy_from_slice(&v[k * NN..(k + 1) * NN]);
        b
    };
    let mut prev = [0.0; N];
    for k in 0..nz {
        let mut bk = [0.0; N];
        bk.copy_from_slice(&rhs[k * N..(k + 1) * N]);
        if k > 0 {
            let lk = blk(&f.lower, k);
            for (p, yp) in prev.iter().enumerate() {
                for i in 0..N {
                    bk[i] -= lk[p * N + i] * yp;
                }
            }
        }
        let mut piv = [0_usize; N];
        piv.copy_from_slice(&f.piv[k * N..(k + 1) * N]);
        lu_solve_n::<N, NN>(&blk(&f.lu, k), &piv, &mut bk);
        rhs[k * N..(k + 1) * N].copy_from_slice(&bk);
        prev = bk;
    }
    let mut next = [0.0; N];
    if nz > 0 {
        next.copy_from_slice(&rhs[(nz - 1) * N..nz * N]);
    }
    for k in (0..nz.saturating_sub(1)).rev() {
        let gk = blk(&f.g, k);
        let mut xk = [0.0; N];
        xk.copy_from_slice(&rhs[k * N..(k + 1) * N]);
        for (p, xp) in next.iter().enumerate() {
            for i in 0..N {
                xk[i] -= gk[p * N + i] * xp;
            }
        }
        rhs[k * N..(k + 1) * N].copy_from_slice(&xk);
        next = xk;
    }
}

#[cfg(test)]
mod tests {
    use super::BlockThomas;
    use super::{factor_dyn, factor_fixed, solve_dyn, solve_fixed, BlockLu};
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

    #[test]
    fn factoring_into_held_storage_gives_the_same_factor_bit_for_bit() {
        let (nz, nv) = (5, 2);
        let mut a = BlockTridiagonal::zeros(nz, nv);
        let mut b = BlockTridiagonal::zeros(nz, nv);
        for (i, v) in a.diag.iter_mut().enumerate() {
            *v = if i % 3 == 0 { 4.0 } else { 0.5 };
        }
        for (i, v) in b.diag.iter_mut().enumerate() {
            *v = if i % 3 == 0 { 3.0 } else { 0.25 };
        }
        for m in [&mut a, &mut b] {
            for k in 1..nz {
                let idx = m.index(k, 0, 1);
                m.lower[idx] = 0.1;
                let idx = m.index(k - 1, 1, 0);
                m.upper[idx] = -0.2;
            }
        }
        let mut w = CostCounters::default();
        let mut s = BlockThomas;
        let fresh = s.factor(&b, &mut w).unwrap();
        // Storage first holding another matrix's factor.
        let mut held = s.factor(&a, &mut w).unwrap();
        s.factor_into(&b, &mut held, &mut w).unwrap();
        assert_eq!(held, fresh);
        assert_eq!(w.factorizations, 3);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // test random numbers
    fn fixed_size_path_gives_the_bits_of_the_general_path() {
        // Random 4x4 blocks with about a third of the entries zero (the
        // zero skips) and weak diagonals (row swaps), 200 zones.
        let (nz, nv) = (200, 4);
        let mut s: u64 = 0x1234_5678_9abc_def1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            if s.is_multiple_of(3) {
                0.0
            } else {
                2.0 * u - 1.0
            }
        };
        let mut m = BlockTridiagonal::zeros(nz, nv);
        for v in m.lower.iter_mut().chain(m.upper.iter_mut()) {
            *v = 0.3 * next();
        }
        for (q, v) in m.diag.iter_mut().enumerate() {
            // Small but nonzero block diagonals, so rows swap and no column
            // is all zero.
            *v = if q % (nv + 1) == 0 {
                0.05 + 0.01 * next()
            } else {
                next()
            };
        }
        let empty = || BlockLu {
            n_zones: nz,
            n_vars: nv,
            lu: Vec::new(),
            piv: Vec::new(),
            g: Vec::new(),
            lower: Vec::new(),
        };
        let (mut a, mut b) = (empty(), empty());
        factor_dyn(&m, &mut a).unwrap();
        factor_fixed::<4, 16>(&m, &mut b).unwrap();
        let bits =
            |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.lu), bits(&b.lu));
        assert_eq!(bits(&a.g), bits(&b.g));
        assert_eq!(a.piv, b.piv);
        let rhs: Vec<f64> = (0..nz * nv).map(|_| next()).collect();
        let (mut x, mut y) = (rhs.clone(), rhs);
        solve_dyn(&a, &mut x);
        solve_fixed::<4, 16>(&b, &mut y);
        assert_eq!(bits(&x), bits(&y));
    }
}
