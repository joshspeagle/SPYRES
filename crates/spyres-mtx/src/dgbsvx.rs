// SPDX-License-Identifier: GPL-3.0-or-later
//! Scaled banded and block-tridiagonal `DGBSVX` solvers
//! (`mtx/private/DGBSVX_wrapper.f90`).

use crate::band::{dgbtrf, dgbtrs, rcond_banded};
use crate::band_lapack::dgbsvx_fact_n;
use crate::block_tridiag::check_blocks;
use crate::precond::{
    compute_band_preconditioner, compute_block_left_preconditioner,
    compute_block_preconditioner,
};
use crate::MtxError;

/// Solution vector, 1-norm reciprocal condition estimate, and applied scale
/// factors returned by `dgbsvx_*` and equilibrated solvers.
#[derive(Debug, Clone, PartialEq)]
pub struct PreconditionedSolve {
    /// Solution vector $x$ solving $A x = b$.
    pub x: Vec<f64>,
    /// Estimated 1-norm reciprocal condition number of the scaled system.
    pub rcond: f64,
    /// Row scale multipliers (`pc` or `r`) applied to the linear system.
    pub row_scale: Vec<f64>,
    /// Column scale multipliers (`c` or `1.0` when unscaled) applied to $x$.
    pub col_scale: Vec<f64>,
    /// `ierr` of `DGBSVX_tridiagonal_wrapper`: `0`, or `N + 1` when `DGBSVX`
    /// reports `INFO /= 0` or `rcond < 1d-10`
    /// (`DGBSVX_wrapper.f90:252-276`). Always `0` for the other solvers.
    pub ierr: usize,
}

/// Solves a banded system $A x = b$ stored in left-aligned band-major layout
/// `bands` of shape `(ku + kl + 1, n)` using row preconditioning and `dgbtrf` /
/// `dgbtrs` / `rcond_banded`, matching upstream
/// `mtx/private/DGBSVX_wrapper.f90:24-126` (`DGBSVX_banded_wrapper`).
///
/// Upstream's lower-band loop `do j=1,matrix_size + n_lower_bands - i - 1`
/// (`DGBSVX_wrapper.f90:84-89`) reads `pre_conditioner(i+j)` past
/// `matrix_size` for every `kl >= 2` (and writes `AB` past it from
/// `kl >= 3`). Upstream bug, Deferred bug #695: for `kl >= 2` this returns
/// [`MtxError::InvalidParameter`] instead of the out-of-bounds access
/// (#169). For `kl <= 1` the loops match upstream exactly.
///
/// Zero preconditioner sums continue to report [`MtxError::SingularMatrix`]
/// here (`dgbsvx_banded_from_bands`), departing from upstream
/// `mtx/private/DGBSVX_wrapper.f90:63,78,87,94` which divides without checking
/// (deferred to follow-up). Non-finite entries propagate via IEEE-754 arithmetic
/// (`#1213`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`] on
/// invalid shapes or for `kl >= 2` (#695), [`MtxError::SingularMatrix`] if any
/// preconditioner row is zero or LU encounters a zero pivot, or
/// [`MtxError::NonFiniteInput`] from `rcond_banded` (`#1326`).
pub fn dgbsvx_banded_from_bands(
    n: usize,
    kl: usize,
    ku: usize,
    bands: &[f64],
    b: &[f64],
) -> Result<PreconditionedSolve, MtxError> {
    if n == 0 {
        return Err(MtxError::InvalidParameter(
            "n must be >= 1 in dgbsvx_banded_from_bands",
        ));
    }
    if kl >= 2 {
        // DGBSVX_wrapper.f90:84-89 reads pre_conditioner(i+j) out of bounds
        // (Deferred bug #695, #169).
        return Err(MtxError::InvalidParameter(
            "dgbsvx_banded_from_bands: upstream DGBSVX_wrapper.f90:86-87 reads \
             past matrix_size for kl >= 2 (Deferred bug #695)",
        ));
    }
    if b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "rhs b length mismatch in dgbsvx_banded_from_bands",
        ));
    }

    let mut pc = vec![0.0_f64; n];
    compute_band_preconditioner(n, kl, ku, bands, &mut pc)?;
    if let Some((idx, _)) = pc.iter().enumerate().find(|&(_, &v)| v == 0.0) {
        return Err(MtxError::SingularMatrix(idx));
    }

    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        x[i] = b[i] / pc[i];
    }

    let ldab = 2 * kl + ku + 1;
    let diag = ldab - 1 - kl;
    let mut ab_orig = vec![0.0_f64; ldab * n];

    // Upper bands: superdiagonal d = ku - band_row, entry (row = j, col = j + d).
    for b_row in 0..ku {
        let d = ku - b_row;
        let in_off = b_row * n;
        for row in 0..n.saturating_sub(d) {
            let col = row + d;
            ab_orig[(diag - d) * n + col] = bands[in_off + row] / pc[row];
        }
    }

    // Diagonal: (row = i, col = i).
    let diag_in_off = ku * n;
    for i in 0..n {
        ab_orig[diag * n + i] = bands[diag_in_off + i] / pc[i];
    }

    // Lower bands: subdiagonal d = l + 1, entry (row = col + d, col = col).
    // For kl <= 1 the column bound n - d is upstream's (DGBSVX_wrapper.f90:86);
    // kl >= 2 returned above (#695).
    for l in 0..kl {
        let d = l + 1;
        let in_off = (ku + d) * n;
        for col in 0..n.saturating_sub(d) {
            let row = col + d;
            ab_orig[(diag + d) * n + col] = bands[in_off + col] / pc[row];
        }
    }

    let mut lu = ab_orig.clone();
    let mut ipiv = vec![0usize; n];
    dgbtrf(n, kl, ku, &mut lu, ldab, &mut ipiv)?;
    dgbtrs(n, kl, ku, &lu, ldab, &ipiv, &mut x)?;
    let rcond = rcond_banded(n, kl, ku, &ab_orig, &lu, ldab, &ipiv)?;

    Ok(PreconditionedSolve {
        x,
        rcond,
        row_scale: pc,
        col_scale: vec![1.0; n],
        ierr: 0,
    })
}

/// Solves a banded system $A x = b$ stored in `band.rs` `(ldab, n)` layout
/// (`ldab >= 2 * kl + ku + 1`, diagonal at `row = ldab - 1 - kl`) using
/// row-max preconditioning, LU factorization, and `rcond_banded`.
///
/// Zero preconditioner sums continue to report [`MtxError::SingularMatrix`]
/// here (`dgbsvx_banded`), departing from upstream
/// `mtx/private/DGBSVX_wrapper.f90:63,78,87,94` which divides without checking
/// (deferred to follow-up). Non-finite entries propagate via IEEE-754 arithmetic
/// (`#1213`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`] on
/// invalid shapes, [`MtxError::SingularMatrix`] on zero preconditioner row or
/// zero LU pivot, or [`MtxError::NonFiniteInput`] from `rcond_banded`
/// (`#1326`).
pub fn dgbsvx_banded(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    b: &[f64],
) -> Result<PreconditionedSolve, MtxError> {
    if n == 0 || ldab < 2 * kl + ku + 1 {
        return Err(MtxError::InvalidParameter(
            "n must be >= 1 and ldab must be >= 2 * kl + ku + 1",
        ));
    }
    if ab.len() < ldab * n || b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "ab or b length mismatch in dgbsvx_banded",
        ));
    }

    let diag = ldab - 1 - kl;
    let mut pc = vec![0.0_f64; n];
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = (j + kl).min(n - 1);
        for i in i_min..=i_max {
            let row = (diag + i) - j;
            pc[i] = pc[i].max(ab[row * n + j].abs());
        }
    }
    if let Some((idx, _)) = pc.iter().enumerate().find(|&(_, &v)| v == 0.0) {
        return Err(MtxError::SingularMatrix(idx));
    }

    let mut ab_scaled = vec![0.0_f64; ldab * n];
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = (j + kl).min(n - 1);
        for i in i_min..=i_max {
            let row = (diag + i) - j;
            ab_scaled[row * n + j] = ab[row * n + j] / pc[i];
        }
    }
    let mut x: Vec<f64> =
        b.iter().zip(pc.iter()).map(|(&bi, &pi)| bi / pi).collect();

    let mut lu = ab_scaled.clone();
    let mut ipiv = vec![0usize; n];
    dgbtrf(n, kl, ku, &mut lu, ldab, &mut ipiv)?;
    dgbtrs(n, kl, ku, &lu, ldab, &ipiv, &mut x)?;
    let rcond = rcond_banded(n, kl, ku, &ab_scaled, &lu, ldab, &ipiv)?;

    Ok(PreconditionedSolve {
        x,
        rcond,
        row_scale: pc,
        col_scale: vec![1.0; n],
        ierr: 0,
    })
}

/// Solves a `(nz, nvar, nvar)` block-tridiagonal system via two-sided
/// block row/column preconditioning and `DGBSVX(FACT = 'N')` with
/// `KL = KU = 2 * nvar`, matching upstream
/// `mtx/private/DGBSVX_wrapper.f90:140-292` (`DGBSVX_tridiagonal_wrapper`).
///
/// The banded matrix is built as `AB(LDAB,*)` with `LDAB = KL+KU+1`
/// (`DGBSVX_wrapper.f90:181, 205-244`) and solved by
/// [`crate::band_lapack::dgbsvx_fact_n`], which follows
/// `SRC/dgbsvx.f` (`DGBTRF`, `DGBCON`, `DGBTRS`, `DGBRFS`).
/// [`PreconditionedSolve::ierr`] is the wrapper's `ierr`: `N + 1` when
/// `DGBSVX` returns `INFO /= 0` (its `INFO = N + 1` for `rcond < eps`) or when
/// `rcond < 1d-10` (`DGBSVX_wrapper.f90:252-276`), else `0`; `x` is computed in
/// every such case, as upstream does. Upstream's side effects on that path
/// (messages and the `lower.data`, `upper.data`, `diagonal.data` dumps,
/// `DGBSVX_wrapper.f90:253-280`) are not reproduced.
///
/// Non-finite entries propagate via IEEE-754 arithmetic through preconditioners
/// and `DGBTRF`/`DGBCON`/`DGBTRS`/`DGBRFS` matching `DGBSVX_wrapper.f90:217-292`
/// (`#1213`). Zero preconditioner sums continue to be rejected with
/// [`MtxError::SingularMatrix`] in `dgbsvx_banded`,
/// `dgbsvx_banded_from_bands`, and [`compute_block_left_preconditioner`], which
/// is a departure from upstream (`DGBSVX_wrapper.f90:63,78,87,94` and
/// `pre_conditioners.f90:74` divide by `0.0` without checking; deferred to
/// follow-up).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] on shape mismatches, or
/// [`MtxError::SingularMatrix`] on zero preconditioner rows or when `DGBTRF`
/// finds an exactly zero pivot (upstream then reads `x_flat` unset,
/// `DGBSVX_wrapper.f90:287`; Deferred bug #752, #169).
pub fn dgbsvx_block_tridiagonal(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    b: &[f64],
) -> Result<PreconditionedSolve, MtxError> {
    let blk_sz = check_blocks(nvar, nz, lblk, dblk, ublk)?;
    let n = nz * nvar;
    if b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "rhs b length must equal nz * nvar",
        ));
    }

    // DGBSVX_wrapper.f90:184-187
    let mut row_pc = vec![0.0_f64; n];
    compute_block_preconditioner(nvar, nz, lblk, dblk, ublk, &mut row_pc)?;
    if let Some((idx, _)) = row_pc.iter().enumerate().find(|&(_, &v)| v == 0.0)
    {
        return Err(MtxError::SingularMatrix(idx));
    }
    let mut col_pc = vec![0.0_f64; n];
    compute_block_left_preconditioner(
        nvar,
        nz,
        lblk,
        dblk,
        ublk,
        &row_pc,
        &mut col_pc,
    )?;

    // KL = KU = 2*nvar, LDAB = KL+KU+1 (DGBSVX_wrapper.f90:170-181).
    let kl = 2 * nvar;
    let ku = 2 * nvar;
    let ldab = kl + ku + 1;
    // 0-based (row, col) of AB(KU+1+d, col+1) is ku + d.
    let mut ab = vec![0.0_f64; ldab * n];
    // DGBSVX_wrapper.f90:205-220 (dblk), :222-244 (lblk and ublk).
    for i in 0..nz {
        let blk_off = i * blk_sz;
        let eq_off = i * nvar;
        for r in 0..nvar {
            for c in 0..nvar {
                let col_m = eq_off + c;
                ab[(ku + r - c) + col_m * ldab] = dblk[blk_off + r * nvar + c]
                    / row_pc[eq_off + r]
                    / col_pc[col_m];
            }
        }
        if i + 1 < nz {
            let l_off = (i + 1) * blk_sz;
            let u_off = i * blk_sz;
            for r in 0..nvar {
                for c in 0..nvar {
                    let col_l = i * nvar + c;
                    let col_u = (i + 1) * nvar + c;
                    ab[(ku + nvar + r - c) + col_l * ldab] = lblk
                        [l_off + r * nvar + c]
                        / row_pc[(i + 1) * nvar + r]
                        / col_pc[col_l];
                    ab[(ku - nvar + r - c) + col_u * ldab] = ublk
                        [u_off + r * nvar + c]
                        / row_pc[i * nvar + r]
                        / col_pc[col_u];
                }
            }
        }
    }

    // DGBSVX_wrapper.f90:196-203: b_flat(i) = b(i) / pre_conditioner(i).
    let b_flat: Vec<f64> = b
        .iter()
        .zip(row_pc.iter())
        .map(|(&bi, &ri)| bi / ri)
        .collect();

    // DGBSVX_wrapper.f90:246-249
    let sol = dgbsvx_fact_n(b'N', n, kl, ku, &ab, ldab, &b_flat)?;
    // DGBSVX_wrapper.f90:252 and :276
    let ierr = if sol.info != 0 || sol.rcond < 1.0e-10 {
        n + 1
    } else {
        0
    };
    // DGBSVX_wrapper.f90:283-290: x = x_flat / left_pre_conditioner.
    let x: Vec<f64> = sol
        .x
        .iter()
        .zip(col_pc.iter())
        .map(|(&xi, &ci)| xi / ci)
        .collect();

    Ok(PreconditionedSolve {
        x,
        rcond: sol.rcond,
        row_scale: row_pc,
        col_scale: col_pc,
        ierr,
    })
}
