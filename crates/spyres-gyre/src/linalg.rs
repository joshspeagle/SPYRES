// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `linalg_m` helpers (`matrix/linalg_m.fypp`) beyond the
//! eigendecompositions in [`crate::magnus`] and the SVD in
//! [`crate::scalar`]: linear solves, commutators, bandwidth measurement,
//! diagonal/identity/permutation matrices, outer products, partitions and
//! the matrix exponential.
//!
//! Matrices are column-major slices; `T` is `real(RD)` or `complex(RD)`
//! ([`Scalar`]).

use crate::crmath::exp_c;
use crate::fcomplex::Cplx;
use crate::magnus::{eigen_decompose_c, eigen_decompose_r};
use crate::scalar::Scalar;
use crate::{GyreError, GyreNumError};

/// `linear_solve_vec_${S}$_(A, b)` (`linalg_m.fypp:420-444`): solves
/// `A x = b` for a square `A (n x n)`.
///
/// # Errors
///
/// As [`linear_solve_mat`].
pub fn linear_solve_vec<T: Scalar>(
    n: usize,
    a: &[T],
    b: &[T],
) -> Result<Vec<T>, GyreError> {
    if a.len() != n * n || b.len() != n {
        return Err(GyreError::Assert("array size mismatch"));
    }
    linear_solve_mat(n, 1, a, b)
}

/// `linear_solve_mat_${S}$_(A, B)` (`linalg_m.fypp:448-493`): solves
/// `A X = B` for a square `A (n x n)` and `B (n x nrhs)` with
/// `XGESVX('E', 'N', ...)`.
///
/// # Errors
///
/// LAPACK errors; non-zero `INFO` (`ASSERT`); complex `T` is
/// [`GyreError::Unported`] (`ZGESVX` is not ported).
pub fn linear_solve_mat<T: Scalar>(
    n: usize,
    nrhs: usize,
    a: &[T],
    b: &[T],
) -> Result<Vec<T>, GyreError> {
    if a.len() != n * n || b.len() != n * nrhs {
        return Err(GyreError::Assert("array size mismatch"));
    }
    T::linear_solve(n, nrhs, a, b)
}

/// `commutator_${S}$_(A, B)` (`linalg_m.fypp:497-516`):
/// `MATMUL(A, B) - MATMUL(B, A)` for square `n x n` matrices.
///
/// # Errors
///
/// [`GyreNumError::MatmulLibraryPath`] beyond the inline `MATMUL` limit.
pub fn commutator<T: Scalar>(
    a: &[T],
    b: &[T],
    n: usize,
) -> Result<Vec<T>, GyreNumError> {
    let ab = T::matmul(a, b, n, n, n)?;
    let ba = T::matmul(b, a, n, n, n)?;
    Ok(ab.iter().zip(ba.iter()).map(|(&x, &y)| x.sub(y)).collect())
}

/// `measure_bandwidth_full_${S}$_(A, n_l, n_u)` (`linalg_m.fypp:520-573`):
/// the lower and upper bandwidths `(n_l, n_u)` of a square `n x n` matrix.
#[must_use]
pub fn measure_bandwidth_full<T: Scalar>(a: &[T], n: usize) -> (usize, usize) {
    let at = |i: usize, j: usize| a[(i - 1) + (j - 1) * n];
    let zero = T::zero();
    // Measure the lower bandwidth: DO k = -(n-1), -1 (k = 0 if no exit)
    let mut n_l = 0;
    'lower: for kk in (1..n).rev() {
        // k = -kk
        let i_min = kk + 1; // MAX(1, 1-k)
        let i_max = n; // MIN(n, n-k) = n
        for i in i_min..=i_max {
            let j = i - kk;
            if at(i, j) != zero {
                n_l = kk;
                break 'lower;
            }
        }
    }
    // Measure the upper bandwidth: DO k = n-1, 1, -1 (k = 0 if no exit)
    let mut n_u = 0;
    'upper: for k in (1..n).rev() {
        let i_min = 1;
        let i_max = n - k;
        for i in i_min..=i_max {
            let j = i + k;
            if at(i, j) != zero {
                n_u = k;
                break 'upper;
            }
        }
    }
    (n_l, n_u)
}

/// `diagonal_${S}$_(A)` (`linalg_m.fypp:577-594`): the diagonal of an
/// `m x n` matrix.
#[must_use]
pub fn diagonal<T: Scalar>(a: &[T], m: usize, n: usize) -> Vec<T> {
    (0..m.min(n)).map(|i| a[i + i * m]).collect()
}

/// `diagonal_matrix_${S}$_(x)` (`linalg_m.fypp:598-617`).
#[must_use]
pub fn diagonal_matrix<T: Scalar>(x: &[T]) -> Vec<T> {
    let n = x.len();
    let mut d = vec![T::from_r(0.0); n * n];
    for i in 0..n {
        d[i + i * n] = x[i];
    }
    d
}

/// `identity_matrix(n)` (`linalg_m.fypp:772-791`).
#[must_use]
pub fn identity_matrix(n: usize) -> Vec<f64> {
    let mut m = vec![0.0_f64; n * n];
    for j in 0..n {
        m[j + j * n] = 1.0;
    }
    m
}

/// `permutation_matrix(ipiv)` (`linalg_m.fypp:795-819`) from the
/// row-exchange vector `ipiv` (1-based, as `XGETRF` returns it).
#[must_use]
pub fn permutation_matrix(ipiv: &[usize]) -> Vec<f64> {
    let n = ipiv.len();
    let mut p = identity_matrix(n);
    for i in 1..=n {
        if ipiv[i - 1] != i {
            let k = ipiv[i - 1];
            for c in 0..n {
                p.swap((i - 1) + c * n, (k - 1) + c * n);
            }
        }
    }
    p
}

/// `matrix_exp_eigen_(lambda, V_l, V_r, t)` (`linalg_m.fypp:823-852`):
/// `exp(A t)` from the eigendecomposition of an `n x n` matrix `A`.
///
/// # Errors
///
/// [`GyreNumError::MatmulLibraryPath`] beyond the inline `MATMUL` limit.
pub fn matrix_exp_eigen(
    lambda: &[Cplx],
    v_l: &[Cplx],
    v_r: &[Cplx],
    t: f64,
) -> Result<Vec<Cplx>, GyreNumError> {
    let n = lambda.len();
    let mut exp_at = vec![Cplx::new(0.0, 0.0); n * n];
    for i in 0..n {
        let f = exp_c(lambda[i].mul_real(t));
        for c in 0..n {
            exp_at[i + c * n] = f * v_l[i + c * n];
        }
    }
    crate::matmul::matmul_cc(v_r, &exp_at, n, n, n)
}

/// `matrix_exp_r_(A, t)` (`linalg_m.fypp:621-654`): `exp(A t)` of a real
/// `n x n` matrix.
///
/// # Errors
///
/// Eigendecomposition and `MATMUL` errors.
pub fn matrix_exp_r(
    a: &[f64],
    n: usize,
    t: f64,
) -> Result<Vec<f64>, GyreError> {
    let mut a_ = a.to_vec();
    let eig = eigen_decompose_r(n, &mut a_, false)?;
    let e = matrix_exp_eigen(&eig.lambda, &eig.vl, &eig.vr, t)?;
    Ok(e.iter().map(|z| z.re).collect())
}

/// `matrix_exp_c_(A, t)` (`linalg_m.fypp:621-654`): `exp(A t)` of a complex
/// `n x n` matrix.
///
/// # Errors
///
/// Eigendecomposition and `MATMUL` errors.
pub fn matrix_exp_c(
    a: &[Cplx],
    n: usize,
    t: f64,
) -> Result<Vec<Cplx>, GyreError> {
    let mut a_ = a.to_vec();
    let eig = eigen_decompose_c(n, &mut a_, false)?;
    Ok(matrix_exp_eigen(&eig.lambda, &eig.vl, &eig.vr, t)?)
}

/// `outer_product_${S}$_(v, w)` (`linalg_m.fypp:658-672`):
/// `SPREAD(v, 2, SIZE(w))*SPREAD(w, 1, SIZE(v))`, `SIZE(v) x SIZE(w)`.
#[must_use]
pub fn outer_product<T: Scalar>(v: &[T], w: &[T]) -> Vec<T> {
    let mut a = Vec::with_capacity(v.len() * w.len());
    for &wj in w {
        for &vi in v {
            a.push(vi.mul(wj));
        }
    }
    a
}

/// `outer_product_l_(v, w)` (`linalg_m.fypp:856-868`), logical.
#[must_use]
pub fn outer_product_l(v: &[bool], w: &[bool]) -> Vec<bool> {
    let mut a = Vec::with_capacity(v.len() * w.len());
    for &wj in w {
        for &vi in v {
            a.push(vi && wj);
        }
    }
    a
}

/// `partition_${S}$_(A, mask_r, mask_c, A_part)` (`linalg_m.fypp:676-699`):
/// `RESHAPE(PACK(A, outer_product(mask_r, mask_c)), SHAPE(A_part))` with
/// `COUNT(mask_r) x COUNT(mask_c)` result, column-major.
///
/// # Errors
///
/// [`GyreError::Assert`] for mask lengths that do not match `A (m x n)`.
pub fn partition<T: Scalar>(
    a: &[T],
    m: usize,
    n: usize,
    mask_r: &[bool],
    mask_c: &[bool],
) -> Result<Vec<T>, GyreError> {
    if mask_r.len() != m || mask_c.len() != n || a.len() != m * n {
        return Err(GyreError::Assert("array size mismatch"));
    }
    let mask = outer_product_l(mask_r, mask_c);
    Ok(a.iter()
        .zip(mask.iter())
        .filter_map(|(&x, &k)| k.then_some(x))
        .collect())
}
