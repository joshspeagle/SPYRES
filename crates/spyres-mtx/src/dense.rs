//! Dense LU factorization, linear system solvers, and implicit autodiff.
//!
//! Stores dense $N \times N$ matrices in row-major order (`a[i * n + j]`).
//! Provides `dgetrf` (LU factorization with partial pivoting), `dgetrs` and
//! `dgetrs_multi` (forward/backward substitution), 1-norm reciprocal condition
//! number estimation (`rcond_dense`), and implicit first-order forward-mode
//! differentiation (`solve_dense_dual`).
//!
//! # Implicit Differentiation
//!
//! Differentiating $A(p)\,x(p) = b(p)$ with respect to parameter $p_m$ yields
//! the tangent linear system:
//! $$A(p)\,\frac{\partial x}{\partial p_m}
//! = \frac{\partial b}{\partial p_m} - \frac{\partial A}{\partial p_m}\,x(p)$$
//! which reuses the primal LU factorization $P A = L U$ across all $K$ tangent
//! directions in $O(K N^2)$ post-factorization operations.

use crate::MtxError;
use spyres_autodiff::DualOrder1;
use spyres_math::f_div_mesa;

/// Computes the in-place LU factorization $P A = L U$ of a row-major
/// $N \times N$ matrix `a` with partial pivoting.
///
/// On exit, the unit lower-triangular factor $L$ is stored strictly below the
/// diagonal of `a`, the upper-triangular factor $U$ is stored on and above the
/// diagonal, and `ipiv[k]` records the 0-based row index swapped with row `k`
/// at step `k`.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `a.len() != n * n` or
/// `ipiv.len() != n`, [`MtxError::InvalidParameter`] if `n == 0`, or
/// [`MtxError::SingularMatrix`] if the last-column pivot is zero (matching
/// `my_getf2` in `mtx/public/mtx_solve_routines.inc:12-46` and
/// `mtx/private/my_lapack95.f90:268-316`, which reset `info = 0` at each column,
/// skip swapping/scaling while still executing the rank-1 trailing update, and
/// only preserve a final-column zero pivot). Non-finite values propagate
/// according to IEEE-754 rules, and pivot search matches gfortran
/// `maxloc(abs(a(k:, k)), dim=1)` (`my_lapack95.o`: skips `NaN`s, keeps first
/// maximum on ties, falls back to row `k` if all candidates are `NaN`).
pub fn dgetrf(
    n: usize,
    a: &mut [f64],
    ipiv: &mut [usize],
) -> Result<(), MtxError> {
    if n == 0 {
        return Err(MtxError::InvalidParameter("n must be >= 1"));
    }
    if a.len() != n * n || ipiv.len() != n {
        return Err(MtxError::DimensionMismatch(
            "a must have length n * n and ipiv must have length n",
        ));
    }

    let mut info = 0usize;
    for k in 0..n {
        info = 0;
        // Match gfortran `maxloc(abs(a(k:, k)), dim=1)` (`my_lapack95.o:6870-6928`):
        // skip NaNs until the first non-NaN candidate, keep the first tie, and
        // fall back to row `k` if every candidate is NaN.
        let mut pivot_row = k;
        let mut best: Option<f64> = None;
        for i in k..n {
            let val = a[i * n + k].abs();
            if val.is_nan() {
                continue;
            }
            if best.is_none_or(|max_val| val > max_val) {
                best = Some(val);
                pivot_row = i;
            }
        }
        ipiv[k] = pivot_row;
        if a[pivot_row * n + k] != 0.0 {
            if pivot_row != k {
                for j in 0..n {
                    a.swap(k * n + j, pivot_row * n + j);
                }
            }
            // Match `my_getf2` (`mtx/private/my_lapack95.f90:280-315` and
            // `mtx/public/mtx_solve_routines.inc:25-45`): scale by `da = 1 / a[k,k]`
            // when `|a[k,k]| >= sfmin`, falling back to direct division near underflow.
            if k + 1 < n {
                let diag = a[k * n + k];
                if diag.abs() >= f64::MIN_POSITIVE {
                    let da = 1.0 / diag;
                    for i in (k + 1)..n {
                        a[i * n + k] *= da;
                    }
                } else {
                    for i in (k + 1)..n {
                        a[i * n + k] /= diag;
                    }
                }
            }
        } else if info == 0 {
            info = k + 1;
        }
        if k + 1 < n {
            for i in (k + 1)..n {
                let mult = a[i * n + k];
                for j in (k + 1)..n {
                    a[i * n + j] -= mult * a[k * n + j];
                }
            }
        }
    }
    if info > 0 {
        return Err(MtxError::SingularMatrix(info - 1));
    }
    Ok(())
}

/// Solves $A x = b$ (or $A^{\top} x = b$ when `trans` is `true`) in-place using
/// the LU factors and pivot indices produced by [`dgetrf`].
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if slice lengths do not match `n`,
/// or [`MtxError::InvalidParameter`] if `n == 0` or any pivot index is out of
/// bounds. Zero diagonals on $U$ and non-finite values propagate according to
/// IEEE-754 rules (`DTRSM`/`DGETRS` skips only exact `b[k] == 0.0` when
/// `!trans`, and divides unconditionally when `trans`, `#1412`).
pub fn dgetrs_trans(
    trans: bool,
    n: usize,
    lu: &[f64],
    ipiv: &[usize],
    rhs: &mut [f64],
) -> Result<(), MtxError> {
    if n == 0 {
        return Err(MtxError::InvalidParameter("n must be >= 1"));
    }
    if lu.len() != n * n || ipiv.len() != n || rhs.len() != n {
        return Err(MtxError::DimensionMismatch(
            "lu must have length n * n and ipiv, rhs must have length n",
        ));
    }
    for &piv in ipiv {
        if piv >= n {
            return Err(MtxError::InvalidParameter(
                "pivot index out of bounds",
            ));
        }
    }

    if !trans {
        // Match `my_getrs` / `my_getrs1` (`mtx/public/mtx_solve_routines.inc:145-168,
        // 218-240`): row swaps, column-oriented forward substitution skipping
        // exact zeros, and downward column-oriented back-substitution (`#1412`).
        for (k, &piv) in ipiv.iter().enumerate() {
            if piv != k {
                rhs.swap(k, piv);
            }
        }
        for k in 0..n {
            let b_k = rhs[k];
            if b_k != 0.0 {
                for i in (k + 1)..n {
                    rhs[i] -= b_k * lu[i * n + k];
                }
            }
        }
        for k in (0..n).rev() {
            if rhs[k] != 0.0 {
                rhs[k] = f_div_mesa(rhs[k], lu[k * n + k]);
                let b_k = rhs[k];
                for i in 0..k {
                    rhs[i] -= b_k * lu[i * n + k];
                }
            }
        }
    } else {
        for i in 0..n {
            let diag = lu[i * n + i];
            let mut sum = rhs[i];
            for j in 0..i {
                sum -= lu[j * n + i] * rhs[j];
            }
            rhs[i] = f_div_mesa(sum, diag);
        }
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for j in (i + 1)..n {
                sum -= lu[j * n + i] * rhs[j];
            }
            rhs[i] = sum;
        }
        for (k, &piv) in ipiv.iter().enumerate().rev() {
            if piv != k {
                rhs.swap(k, piv);
            }
        }
    }
    Ok(())
}

/// Solves $A x = b$ in-place using the LU factors from [`dgetrf`].
///
/// # Errors
///
/// Propagates any error from [`dgetrs_trans`].
pub fn dgetrs(
    n: usize,
    lu: &[f64],
    ipiv: &[usize],
    rhs: &mut [f64],
) -> Result<(), MtxError> {
    dgetrs_trans(false, n, lu, ipiv, rhs)
}

/// Solves $A X = B$ in-place for `nrhs` right-hand sides where `rhs_mat` has
/// row-major shape `(n, nrhs)` (`rhs_mat[i * nrhs + col_idx]`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `rhs_mat.len() != n * nrhs`, or
/// propagates any error from [`dgetrf`] / [`dgetrs`].
pub fn dgetrs_multi(
    n: usize,
    nrhs: usize,
    lu: &[f64],
    ipiv: &[usize],
    rhs_mat: &mut [f64],
) -> Result<(), MtxError> {
    if n == 0 || nrhs == 0 {
        return Err(MtxError::InvalidParameter("n and nrhs must be >= 1"));
    }
    if lu.len() != n * n || ipiv.len() != n || rhs_mat.len() != n * nrhs {
        return Err(MtxError::DimensionMismatch(
            "rhs_mat must have length n * nrhs for dgetrs_multi",
        ));
    }
    for &piv in ipiv {
        if piv >= n {
            return Err(MtxError::InvalidParameter(
                "pivot index out of bounds",
            ));
        }
    }

    for (k, &piv) in ipiv.iter().enumerate() {
        if piv != k {
            for rhs_idx in 0..nrhs {
                rhs_mat.swap(k * nrhs + rhs_idx, piv * nrhs + rhs_idx);
            }
        }
    }
    for rhs_idx in 0..nrhs {
        for k in 0..n {
            let b_k = rhs_mat[k * nrhs + rhs_idx];
            if b_k != 0.0 {
                for i in (k + 1)..n {
                    rhs_mat[i * nrhs + rhs_idx] -= b_k * lu[i * n + k];
                }
            }
        }
        for k in (0..n).rev() {
            let idx = k * nrhs + rhs_idx;
            if rhs_mat[idx] != 0.0 {
                rhs_mat[idx] = f_div_mesa(rhs_mat[idx], lu[k * n + k]);
                let b_k = rhs_mat[idx];
                for i in 0..k {
                    rhs_mat[i * nrhs + rhs_idx] -= b_k * lu[i * n + k];
                }
            }
        }
    }
    Ok(())
}

/// Solves the dense linear system $A x = b$ and returns the solution $x$.
///
/// Copies `a` and `rhs` into workspace buffers, factors $P A = L U$ via
/// [`dgetrf`], and solves via [`dgetrs`].
///
/// # Errors
///
/// Propagates any error from [`dgetrf`] or [`dgetrs`].
pub fn solve_dense(
    n: usize,
    a: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, MtxError> {
    if a.len() != n * n || rhs.len() != n {
        return Err(MtxError::DimensionMismatch(
            "a must have length n * n and rhs must have length n",
        ));
    }
    let mut lu = a.to_vec();
    let mut ipiv = vec![0usize; n];
    let mut sol = rhs.to_vec();
    dgetrf(n, &mut lu, &mut ipiv)?;
    dgetrs(n, &lu, &ipiv, &mut sol)?;
    Ok(sol)
}

/// Solves the dense multi-RHS linear system $A X = B$ for `B` of row-major
/// shape `(n, nrhs)`.
///
/// # Errors
///
/// Propagates any error from [`dgetrf`] or [`dgetrs_multi`].
pub fn solve_dense_multi(
    n: usize,
    nrhs: usize,
    a: &[f64],
    rhs_mat: &[f64],
) -> Result<Vec<f64>, MtxError> {
    if a.len() != n * n || rhs_mat.len() != n * nrhs {
        return Err(MtxError::DimensionMismatch(
            "a must have length n * n and rhs_mat must have length n * nrhs",
        ));
    }
    let mut lu = a.to_vec();
    let mut ipiv = vec![0usize; n];
    let mut sol = rhs_mat.to_vec();
    dgetrf(n, &mut lu, &mut ipiv)?;
    dgetrs_multi(n, nrhs, &lu, &ipiv, &mut sol)?;
    Ok(sol)
}

/// Shared 5-iteration Hager/Higham 1-norm reciprocal condition number estimator
/// matching LAPACK `DLACN2` / `DGECON` / `DGBCON` (`mtx/public/mtx_rcond.dek:27,61`).
#[allow(clippy::cast_precision_loss)]
pub(crate) fn hager_rcond_1norm<F>(
    n: usize,
    anorm: f64,
    mut solve: F,
) -> Result<f64, MtxError>
where
    F: FnMut(bool, &mut [f64]) -> Result<(), MtxError>,
{
    if anorm == 0.0 {
        return Ok(0.0);
    }
    let inv_n = 1.0 / (n as f64);
    let mut trial = vec![inv_n; n];
    let mut ainv_norm = 0.0_f64;
    for _iter in 0..5 {
        let mut sol = trial.clone();
        // Propagate SingularMatrix on singular solves (mtx/public/mtx_rcond.dek:26,60; #1326).
        solve(false, &mut sol)?;
        let est: f64 = sol.iter().map(|v| v.abs()).sum();
        if !est.is_finite() {
            return Err(MtxError::NonFiniteInput(
                "non-finite or zero inverse-norm estimate in hager_rcond_1norm; upstream mtx_rcond.dek:26,60 leaves rcond unset (#1326)",
            ));
        }
        if est <= ainv_norm {
            break;
        }
        ainv_norm = est;
        let mut dual_vec: Vec<f64> = sol
            .iter()
            .map(|&v| if v >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        solve(true, &mut dual_vec)?;
        let mut max_idx = 0;
        let mut max_z = dual_vec[0].abs();
        for (i, &zv) in dual_vec.iter().enumerate().skip(1) {
            if zv.abs() > max_z {
                max_z = zv.abs();
                max_idx = i;
            }
        }
        let z_dot_x: f64 = dual_vec
            .iter()
            .zip(trial.iter())
            .map(|(zi, xi)| zi * xi)
            .sum();
        if !max_z.is_finite() || !z_dot_x.is_finite() || max_z <= z_dot_x {
            break;
        }
        trial.fill(0.0);
        trial[max_idx] = 1.0;
    }
    if ainv_norm == 0.0 || !ainv_norm.is_finite() {
        return Err(MtxError::NonFiniteInput(
            "non-finite or zero inverse-norm estimate in hager_rcond_1norm; upstream mtx_rcond.dek:26,60 leaves rcond unset (#1326)",
        ));
    }
    Ok(1.0 / (anorm * ainv_norm))
}

/// Estimates the 1-norm reciprocal condition number
/// $\mathrm{rcond} = (\|A\|_1 \|A^{-1}\|_1)^{-1}$ from $A$ and its LU factors
/// using Hager's 1-norm estimator (`dgecon`, `mtx/public/mtx_rcond.dek:3-28`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if matrix/vector lengths do not
/// match `n`, [`MtxError::InvalidParameter`] if `ipiv` contains an
/// out-of-bounds pivot index, [`MtxError::SingularMatrix`] if `lu` has a zero
/// diagonal pivot (`mtx/public/mtx_rcond.dek:26,60`, `#1326`), or
/// [`MtxError::NonFiniteInput`] if Hager's inverse-norm estimate is non-finite
/// or zero (`#1326`). Unfactored `a_mat` non-finite entries propagate via
/// `dlange` / IEEE-754 arithmetic.
pub fn rcond_dense(
    n: usize,
    a_mat: &[f64],
    lu: &[f64],
    ipiv: &[usize],
) -> Result<f64, MtxError> {
    if n == 0 || a_mat.len() != n * n || lu.len() != n * n || ipiv.len() != n {
        return Err(MtxError::DimensionMismatch(
            "a_mat and lu must have length n * n and ipiv must have length n",
        ));
    }
    if ipiv.iter().any(|&p| p >= n) {
        return Err(MtxError::InvalidParameter(
            "pivot index out of bounds in rcond_dense",
        ));
    }
    let mut anorm = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0;
        for i in 0..n {
            col_sum += a_mat[i * n + j].abs();
        }
        if anorm < col_sum || col_sum.is_nan() {
            anorm = col_sum;
        }
    }
    hager_rcond_1norm(n, anorm, |trans, v| {
        // Propagate zero-diagonal singularity for singular LU (`mtx_rcond.dek:26`; #1326).
        for i in 0..n {
            if lu[i * n + i] == 0.0 {
                return Err(MtxError::SingularMatrix(i));
            }
        }
        dgetrs_trans(trans, n, lu, ipiv, v)
    })
}

/// Solves $A(p) x(p) = b(p)$ with first-order forward-mode dual numbers
/// [`DualOrder1<K>`] via implicit differentiation:
/// $$A\,\frac{\partial x}{\partial p_m}
///   = \frac{\partial b}{\partial p_m}
///   - \frac{\partial A}{\partial p_m}\,x$$
///
/// # Errors
///
/// Propagates any error from [`dgetrf`] or [`dgetrs`].
pub fn solve_dense_dual<const K: usize>(
    n: usize,
    a: &[DualOrder1<K>],
    rhs: &[DualOrder1<K>],
) -> Result<Vec<DualOrder1<K>>, MtxError> {
    if a.len() != n * n || rhs.len() != n {
        return Err(MtxError::DimensionMismatch(
            "a must have length n * n and rhs must have length n",
        ));
    }
    let mut lu: Vec<f64> = a.iter().map(|v| v.val).collect();
    let mut ipiv = vec![0usize; n];
    dgetrf(n, &mut lu, &mut ipiv)?;

    let mut x_val: Vec<f64> = rhs.iter().map(|v| v.val).collect();
    dgetrs(n, &lu, &ipiv, &mut x_val)?;

    let mut result = vec![DualOrder1::constant(0.0); n];
    for i in 0..n {
        result[i].val = x_val[i];
    }

    let mut tang_rhs = vec![0.0; n];
    for m in 0..K {
        for i in 0..n {
            let mut da_x = 0.0;
            for j in 0..n {
                da_x += a[i * n + j].d1[m] * x_val[j];
            }
            tang_rhs[i] = rhs[i].d1[m] - da_x;
        }
        dgetrs(n, &lu, &ipiv, &mut tang_rhs)?;
        for i in 0..n {
            result[i].d1[m] = tang_rhs[i];
        }
    }
    Ok(result)
}
