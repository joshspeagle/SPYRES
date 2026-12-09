//! Dense-to-sparse (CSR/CSC, 1-based and 0-based) conversions (`mtx`).
//!
//! Matches upstream `mtx/public/mtx_formats.dek:34-429` and
//! `mtx/private/mtx_support.f90:36-606`; `row_sparse_0_based_to_dense` returns
//! an explicit error where upstream reads out of bounds
//! (`mtx/private/mtx_support.f90:428-447`, deferred bug `#674`, `#169`).
//!
//! # Storage Conventions
//!
//! - **CSR (Compressed Sparse Row)**: `rowptr` has length `n + 1`, `colind`
//!   and `values` have length `nz <= nzmax`. Row `i` spans
//!   `(rowptr[i] - base)..(rowptr[i + 1] - base)`.
//! - **CSC (Compressed Sparse Column)**: `colptr` has length `n + 1`, `rowind`
//!   and `values` have length `nz <= nzmax`. Column `j` spans
//!   `(colptr[j] - base)..(colptr[j + 1] - base)`.

use crate::{MtxError, SparseFormat};

/// Core dense-to-compressed conversion parameterized by orientation
/// (`is_row_major`), diagonal retention (`include_diag`), and index `base`
/// (`0` or `1`).
fn dense_to_compressed_impl(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    ptr: &mut [usize],
    ind: &mut [usize],
    values: &mut [f64],
    is_row_major: bool,
    include_diag: bool,
    base: usize,
) -> Result<usize, MtxError> {
    if ndim < n {
        return Err(MtxError::InvalidParameter("ndim must be >= n"));
    }
    if a.len() < n * ndim
        || ptr.len() < n + 1
        || ind.len() < nzmax
        || values.len() < nzmax
    {
        return Err(MtxError::DimensionMismatch(
            "buffer too small for dense_to_sparse conversion",
        ));
    }
    let mut nz = 0usize;
    for outer in 0..n {
        ptr[outer] = nz + base;
        for inner in 0..n {
            let (i, j) = if is_row_major {
                (outer, inner)
            } else {
                (inner, outer)
            };
            let val = a[i * ndim + j];
            if val == 0.0 && (i != j || !include_diag) {
                continue;
            }
            if nz >= nzmax {
                return Err(MtxError::CapacityExceeded(outer + 1));
            }
            values[nz] = val;
            ind[nz] = inner + base;
            nz += 1;
        }
    }
    ptr[n] = nz + base;
    Ok(nz)
}

/// Core compressed-to-dense conversion parameterized by orientation
/// (`is_row_major`) and index `base` (`0` or `1`).
fn compressed_to_dense_impl(
    n: usize,
    ndim: usize,
    a: &mut [f64],
    nz: usize,
    ptr: &[usize],
    ind: &[usize],
    values: &[f64],
    is_row_major: bool,
    base: usize,
) -> Result<(), MtxError> {
    if ndim < n {
        return Err(MtxError::InvalidParameter("ndim must be >= n"));
    }
    if a.len() < n * ndim
        || ptr.len() < n + 1
        || ind.len() < nz
        || values.len() < nz
    {
        return Err(MtxError::DimensionMismatch(
            "buffer too small for sparse_to_dense conversion",
        ));
    }
    a[..(n * ndim)].fill(0.0);
    for outer in 0..n {
        let start = ptr[outer]
            .checked_sub(base)
            .ok_or(MtxError::InvalidParameter("ptr index < base"))?;
        let end = ptr[outer + 1]
            .checked_sub(base)
            .ok_or(MtxError::InvalidParameter("ptr index < base"))?;
        if end > nz || start > end {
            return Err(MtxError::InvalidParameter("ptr range out of bounds"));
        }
        for k in start..end {
            let inner = ind[k]
                .checked_sub(base)
                .ok_or(MtxError::InvalidParameter("index < base"))?;
            if inner >= n {
                return Err(MtxError::InvalidParameter("index >= n"));
            }
            let (i, j) = if is_row_major {
                (outer, inner)
            } else {
                (inner, outer)
            };
            a[i * ndim + j] = values[k];
        }
    }
    Ok(())
}

/// Converts a row-major dense matrix `a` into 1-based CSR format.
///
/// # Errors
///
/// Returns [`MtxError::CapacityExceeded`] if non-zeros exceed `nzmax`.
pub fn dense_to_row_sparse(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    rowptr: &mut [usize],
    colind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, rowptr, colind, values, true, false, 1,
    )
}

/// Converts a dense matrix `a` into 1-based CSR format, retaining diagonals.
///
/// # Errors
///
/// Propagates any error from [`dense_to_row_sparse`].
pub fn dense_to_row_sparse_with_diag(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    rowptr: &mut [usize],
    colind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, rowptr, colind, values, true, true, 1,
    )
}

/// Converts a dense matrix `a` into 0-based CSR format.
///
/// # Errors
///
/// Propagates any error from [`dense_to_row_sparse`].
pub fn dense_to_row_0_based(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    rowptr: &mut [usize],
    colind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, rowptr, colind, values, true, false, 0,
    )
}

/// Converts a dense matrix `a` into 0-based CSR format, retaining diagonals.
///
/// # Errors
///
/// Propagates any error from [`dense_to_row_sparse`].
pub fn dense_to_row_with_diag_0_based(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    rowptr: &mut [usize],
    colind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, rowptr, colind, values, true, true, 0,
    )
}

/// Converts a 1-based CSR matrix into a row-major dense matrix `a`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`].
pub fn row_sparse_to_dense(
    n: usize,
    ndim: usize,
    a: &mut [f64],
    nz: usize,
    rowptr: &[usize],
    colind: &[usize],
    values: &[f64],
) -> Result<(), MtxError> {
    compressed_to_dense_impl(n, ndim, a, nz, rowptr, colind, values, true, 1)
}

/// `row_sparse_0_based_to_dense(n, ndim, a, nz, rowptr, colind, values,
/// ierr)` (`mtx/public/mtx_formats.dek:122-131`), which calls
/// `do_row_sparse_0_based_to_dense` (`mtx/private/mtx_support.f90:428-447`).
/// Returns `ierr`.
///
/// Upstream declares `rowptr(0:n)` and `colind(0:nz-1)` but `values(nz)` and
/// `a(ndim,n)` 1-based, zeroes `a` (`:436`) and runs
/// `do i = 1, n; do k = rowptr(i), rowptr(i+1)-1` (`:437-438`) with
/// `j = colind(k)`, `ierr = i` and return when `j > n` (`:439-443`), else
/// `a(i,j) = values(k)` (`:444`). `rowptr(i)` is `rowptr[i]` of the
/// `n + 1` actual entries, `colind(k)` is `colind[k]` and `values(k)` is
/// `values[k - 1]`; `a(i,j)` is `a[(i-1)*ndim + (j-1)]` (this crate's dense
/// layout). Those reads are performed in upstream's order; the first one
/// that falls outside its array, which always happens at the latest at
/// `rowptr(n+1)` for `i = n` unless a `j > n` return comes first, has no
/// defined behaviour (deferred upstream bug `#674`, `#169`).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] at the first out-of-bounds read or write
/// upstream (`#674`).
pub fn row_sparse_0_based_to_dense(
    n: usize,
    ndim: usize,
    a: &mut [f64],
    nz: usize,
    rowptr: &[usize],
    colind: &[usize],
    values: &[f64],
) -> Result<i32, MtxError> {
    const OOB: MtxError = MtxError::InvalidParameter(
        "row_sparse_0_based_to_dense reads or writes out of bounds upstream \
         (mtx/private/mtx_support.f90:428-447; deferred bug #674)",
    );
    // mtx/private/mtx_support.f90:435-436: ierr = 0, a = 0 over a(ndim, n).
    let len = ndim.saturating_mul(n).min(a.len());
    a[..len].fill(0.0);
    // mtx/private/mtx_support.f90:437-446
    for i in 1..=n {
        let lo = *rowptr.get(i).ok_or(OOB)?;
        let hi = *rowptr.get(i + 1).ok_or(OOB)?;
        for k in lo..hi {
            if k >= nz || k >= colind.len() {
                return Err(OOB);
            }
            let j = colind[k];
            if j > n {
                return Ok(i32::try_from(i).unwrap_or(i32::MAX));
            }
            if j == 0 || k == 0 || k > values.len() || i > ndim {
                return Err(OOB);
            }
            let idx = (i - 1) * ndim + (j - 1);
            if idx >= a.len() {
                return Err(OOB);
            }
            a[idx] = values[k - 1];
        }
    }
    Ok(0)
}

/// Converts a dense matrix `a` into 1-based CSC format.
///
/// # Errors
///
/// Returns [`MtxError::CapacityExceeded`] if non-zeros exceed `nzmax`.
pub fn dense_to_col_sparse(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, colptr, rowind, values, false, false, 1,
    )
}

/// Converts a dense matrix `a` into 1-based CSC format, retaining diagonals.
///
/// # Errors
///
/// Propagates any error from [`dense_to_col_sparse`].
pub fn dense_to_col_sparse_with_diag(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, colptr, rowind, values, false, true, 1,
    )
}

/// Converts a dense matrix `a` into 0-based CSC format.
///
/// # Errors
///
/// Propagates any error from [`dense_to_col_sparse`].
pub fn dense_to_col_0_based(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, colptr, rowind, values, false, false, 0,
    )
}

/// Converts a dense matrix `a` into 0-based CSC format, retaining diagonals.
///
/// # Errors
///
/// Propagates any error from [`dense_to_col_sparse`].
pub fn dense_to_col_with_diag_0_based(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    dense_to_compressed_impl(
        n, ndim, a, nzmax, colptr, rowind, values, false, true, 0,
    )
}

/// Dispatches dense-to-sparse conversion with diagonal retention across
/// [`SparseFormat`].
///
/// # Errors
///
/// Propagates any error from the underlying CSR/CSC conversion.
pub fn dense_to_sparse_with_diag(
    format: SparseFormat,
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    ptr: &mut [usize],
    ind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    match format {
        SparseFormat::CompressedRowSparse => {
            dense_to_row_sparse_with_diag(n, ndim, a, nzmax, ptr, ind, values)
        }
        SparseFormat::CompressedColumnSparse => {
            dense_to_col_sparse_with_diag(n, ndim, a, nzmax, ptr, ind, values)
        }
        SparseFormat::CompressedRowSparse0Based => {
            dense_to_row_with_diag_0_based(n, ndim, a, nzmax, ptr, ind, values)
        }
        SparseFormat::CompressedColSparse0Based => {
            dense_to_col_with_diag_0_based(n, ndim, a, nzmax, ptr, ind, values)
        }
    }
}

/// Converts a 1-based CSC matrix into a row-major dense matrix `a`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`].
pub fn column_sparse_to_dense(
    n: usize,
    ndim: usize,
    a: &mut [f64],
    nz: usize,
    colptr: &[usize],
    rowind: &[usize],
    values: &[f64],
) -> Result<(), MtxError> {
    compressed_to_dense_impl(n, ndim, a, nz, colptr, rowind, values, false, 1)
}

/// Converts a 0-based CSC matrix into a row-major dense matrix `a`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`].
pub fn col_sparse_0_based_to_dense(
    n: usize,
    ndim: usize,
    a: &mut [f64],
    nz: usize,
    colptr: &[usize],
    rowind: &[usize],
    values: &[f64],
) -> Result<(), MtxError> {
    compressed_to_dense_impl(n, ndim, a, nz, colptr, rowind, values, false, 0)
}
