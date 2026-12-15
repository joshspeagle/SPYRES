//! Banded-to-sparse conversions and sparse entry location lookup (`mtx`).
//!
//! Provides conversions between banded storage `(ldab, n)` and 1-based CSR/CSC
//! formats, plus [`find_loc_in_sparse`] across both 1-based and 0-based sparse
//! conventions.
//!
//! # Band Storage Convention
//!
//! In a banded buffer `ab` of shape `(ldab, n)` (`ldab >= ml + mu + 1`),
//! matrix entry $A_{i,j}$ resides at `row = (ldab - 1 - ml) + i - j` and
//! column `j`.
//! - [`band_to_row_sparse`] and [`band_to_col_sparse`] emit 1-based CSR/CSC
//!   index arrays matching upstream MESA (`mtx/private/mtx_support.f90:74-326`).
//! - [`find_loc_in_sparse`] matches `mtx/public/mtx_formats.dek:237-350` across
//!   both 0-based and 1-based sparse layouts, returning explicit errors where
//!   `find_loc_in_column_0_based` reads out of bounds (deferred bug `#674`,
//!   `#169`).

// Updates are written `a = a - b*c` as in the Fortran.
#![allow(clippy::assign_op_pattern)]

use crate::{MtxError, SparseFormat};

/// Core band-to-compressed conversion parameterized by orientation
/// (`is_row_major`) and diagonal retention (`include_diag`).
///
/// Iterates over the outer index (`i` for CSR, `j` for CSC) and scans only
/// within `[max(0, outer - bw_low)..=min(n - 1, outer + bw_high)]`, writing
/// 1-based pointers and indices into `ptr` and `ind`.
/// Returns the total number of stored non-zero (and retained diagonal) entries.
fn band_to_compressed_scan(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    nzmax: usize,
    ptr: &mut [usize],
    ind: &mut [usize],
    values: &mut [f64],
    is_row_major: bool,
    include_diag: bool,
) -> Result<(usize, i32), MtxError> {
    if ab.len() < ldab * n
        || ptr.len() < n + 1
        || ind.len() < nzmax
        || values.len() < nzmax
    {
        return Err(MtxError::DimensionMismatch("buffer too small"));
    }
    let diag_row = ldab - 1 - ml;
    let mut nz = 0usize;
    for outer in 0..n {
        ptr[outer] = nz + 1;
        let (in_min, in_max) = if is_row_major {
            (outer.saturating_sub(ml), (outer + mu).min(n - 1))
        } else {
            (outer.saturating_sub(mu), (outer + ml).min(n - 1))
        };
        for inner in in_min..=in_max {
            let (i, j) = if is_row_major {
                (outer, inner)
            } else {
                (inner, outer)
            };
            let val = ab[((diag_row + i) - j) * n + j];
            if val == 0.0 && (i != j || !include_diag) {
                continue;
            }
            nz += 1;
            if nz > nzmax {
                return Ok((nz, i32::try_from(outer + 1).unwrap_or(i32::MAX)));
            }
            values[nz - 1] = val;
            ind[nz - 1] = inner + 1;
        }
    }
    ptr[n] = nz + 1;
    Ok((nz, 0))
}

fn band_to_compressed_impl(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    nzmax: usize,
    ptr: &mut [usize],
    ind: &mut [usize],
    values: &mut [f64],
    is_row_major: bool,
    include_diag: bool,
) -> Result<usize, MtxError> {
    if n == 0 || ml + mu + 1 > n || ldab < ml + mu + 1 {
        return Err(MtxError::InvalidParameter("invalid band dimensions"));
    }
    let (nz, ierr) = band_to_compressed_scan(
        n,
        ml,
        mu,
        ab,
        ldab,
        nzmax,
        ptr,
        ind,
        values,
        is_row_major,
        include_diag,
    )?;
    if ierr > 0 {
        return Err(MtxError::CapacityExceeded(ierr.cast_unsigned() as usize));
    }
    Ok(nz)
}

/// Core 1-based compressed-to-band conversion parameterized by orientation
/// (`is_row_major`).
///
/// Zero-fills `ab[..(ldab * n)]`, then reproduces upstream
/// `do_column_sparse_to_band` / `do_row_sparse_to_band`
/// (`mtx/private/mtx_support.f90:113-137, 303-326`), returning `Ok(0)` on
/// success or `Ok(j)` (the 1-based column index) when an entry lies outside the
/// band `[j - mu, j + ml]`. Errors lazily only when an iteration reaches an
/// out-of-bounds read/write (`#169`).
fn compressed_to_band_impl(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &mut [f64],
    ldab: usize,
    nz: usize,
    ptr: &[usize],
    ind: &[usize],
    values: &[f64],
    is_row_major: bool,
) -> Result<i32, MtxError> {
    if n > 0 && ldab < ml + mu + 1 {
        return Err(MtxError::InvalidParameter("invalid band dimensions"));
    }
    if ab.len() < ldab * n
        || ptr.len() < n + 1
        || ind.len() < nz
        || values.len() < nz
    {
        return Err(MtxError::DimensionMismatch("buffer too small"));
    }
    ab[..(ldab * n)].fill(0.0);
    if n == 0 {
        return Ok(0);
    }
    let diag_row = ldab - 1 - ml;
    for outer in 0..n {
        let raw_start = ptr[outer];
        let raw_end = ptr[outer + 1];
        if raw_start >= raw_end {
            // Upstream `do k = ptr(outer), ptr(outer+1)-1` runs 0 iterations.
            continue;
        }
        for k_raw in raw_start..raw_end {
            let k_0 = k_raw
                .checked_sub(1)
                .ok_or(MtxError::InvalidParameter(
                "sparse_to_band reads ind(0)/values(0) out of bounds (#169)",
            ))?;
            if k_0 >= nz {
                return Err(MtxError::InvalidParameter(
                    "sparse_to_band reads past nz out of bounds (#169)",
                ));
            }
            let inner_raw = ind[k_0];
            let (i_1, j_1) = if is_row_major {
                (outer + 1, inner_raw)
            } else {
                (inner_raw, outer + 1)
            };
            let in_band = (i_1 as u128) <= (j_1 as u128) + (ml as u128)
                && (j_1 as u128) <= (i_1 as u128) + (mu as u128);
            if !in_band {
                return Ok(i32::try_from(j_1).unwrap_or(i32::MAX));
            }
            if is_row_major && (j_1 == 0 || j_1 > n) {
                return Err(MtxError::InvalidParameter(
                    "row_sparse_to_band writes column outside ab (#169)",
                ));
            }
            let row = (diag_row + i_1) - j_1;
            ab[row * n + (j_1 - 1)] = values[k_0];
        }
    }
    Ok(0)
}

/// Converts a banded matrix `ab` into 1-based CSC format.
///
/// # Errors
///
/// Returns [`MtxError::CapacityExceeded`] if non-zeros exceed `nzmax`.
pub fn band_to_column_sparse(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    band_to_compressed_impl(
        n, ml, mu, ab, ldab, nzmax, colptr, rowind, values, false, false,
    )
}

/// Converts a banded matrix `ab` into 1-based CSC format, retaining diagonals.
///
/// # Errors
///
/// Propagates any error from [`band_to_column_sparse`].
pub fn band_to_col_sparse_with_diag(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    band_to_compressed_impl(
        n, ml, mu, ab, ldab, nzmax, colptr, rowind, values, false, true,
    )
}

/// `do_band_to_column_sparse(n, ml, mu, ab, ldab, nzmax, nz, colptr, rowind,
/// values, diags, ierr)` (`mtx/private/mtx_support.f90:74-110`): returns
/// `(Some(nz), 0)` normally, `(None, -1)` when `ml + mu + 1 > n` (leaving `nz`
/// and output arrays untouched), or `(Some(nzmax + 1), j)` on capacity overflow.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `ldab < ml + mu + 1` or returns
/// any error from `band_to_compressed_scan` on buffer/index mismatch.
#[allow(clippy::too_many_arguments)]
pub fn band_to_column_sparse_fortran(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [f64],
    diags: bool,
) -> Result<(Option<usize>, i32), MtxError> {
    if n == 0 || ml + mu + 1 > n {
        return Ok((None, -1));
    }
    if ldab < ml + mu + 1 {
        return Err(MtxError::InvalidParameter("invalid band dimensions"));
    }
    let (nz, ierr) = band_to_compressed_scan(
        n, ml, mu, ab, ldab, nzmax, colptr, rowind, values, false, diags,
    )?;
    Ok((Some(nz), ierr))
}

/// Converts a 1-based CSC matrix into band storage `ab` of shape `(ldab, n)`.
///
/// Returns `Ok(0)` on success or `Ok(j)` (1-based column index) when an entry
/// lies outside the band (`mtx/private/mtx_support.f90:113-137`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`] if
/// buffers are undersized or an executed loop step reads out of bounds.
pub fn column_sparse_to_band(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &mut [f64],
    ldab: usize,
    nz: usize,
    colptr: &[usize],
    rowind: &[usize],
    values: &[f64],
) -> Result<i32, MtxError> {
    compressed_to_band_impl(
        n, ml, mu, ab, ldab, nz, colptr, rowind, values, false,
    )
}

/// Converts a banded matrix `ab` into 1-based CSR format.
///
/// # Errors
///
/// Returns [`MtxError::CapacityExceeded`] if non-zeros exceed `nzmax`.
pub fn band_to_row_sparse(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    nzmax: usize,
    rowptr: &mut [usize],
    colind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    band_to_compressed_impl(
        n, ml, mu, ab, ldab, nzmax, rowptr, colind, values, true, false,
    )
}

/// Converts a banded matrix `ab` into 1-based CSR format, retaining diagonals.
///
/// # Errors
///
/// Propagates any error from [`band_to_row_sparse`].
pub fn band_to_row_sparse_with_diag(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    nzmax: usize,
    rowptr: &mut [usize],
    colind: &mut [usize],
    values: &mut [f64],
) -> Result<usize, MtxError> {
    band_to_compressed_impl(
        n, ml, mu, ab, ldab, nzmax, rowptr, colind, values, true, true,
    )
}

/// Converts a 1-based CSR matrix into band storage `ab` of shape `(ldab, n)`.
///
/// Returns `Ok(0)` on success or `Ok(j)` (1-based column index) when an entry
/// lies outside the band (`mtx/private/mtx_support.f90:303-326`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`] if
/// buffers are undersized or an executed loop step reads/writes out of bounds.
pub fn row_sparse_to_band(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &mut [f64],
    ldab: usize,
    nz: usize,
    rowptr: &[usize],
    colind: &[usize],
    values: &[f64],
) -> Result<i32, MtxError> {
    compressed_to_band_impl(
        n, ml, mu, ab, ldab, nz, rowptr, colind, values, true,
    )
}

/// Reproduces upstream `find_loc_in_column_0_based`
/// (`mtx/public/mtx_formats.dek:261-280`): checks the `hint > 0` fast path,
/// then searches `colptr(j) - 1 ..= colptr(j + 1)`, returning an explicit error
/// wherever that search reads outside `colptr(0:n)` or `rowind(0:nz-1)`
/// (deferred upstream bug `#674`, `#169`) and preserving upstream's
/// neighbouring-column matches where the reads stay in bounds.
fn find_loc_in_column_0_based(
    n: usize,
    nz: usize,
    colptr: &[usize],
    rowind: &[usize],
    row_idx: usize,
    col_idx: usize,
    hint: Option<usize>,
) -> Result<Option<usize>, MtxError> {
    if col_idx >= n {
        // Deferred upstream bug #674 (#169): `j = n` reads
        // `colptr(n + 1)` outside `colptr(0:n)` (`mtx_formats.dek:263,273`).
        return Err(MtxError::InvalidParameter(
            "find_loc_in_column_0_based reads colptr out of bounds upstream \
             (mtx/public/mtx_formats.dek:263,273; deferred bug #674)",
        ));
    }
    let start = colptr[col_idx];
    let end = colptr[col_idx + 1];
    if let Some(h) = hint {
        if h > 0 {
            // `k = hint + 1`; `rowind(k)` is read only when
            // `colptr(j) <= k < colptr(j+1)` (`mtx_formats.dek:263-266`).
            if let Some(next_0) = h.checked_add(1) {
                if next_0 >= start && next_0 < end {
                    if next_0 >= nz {
                        return Err(rowind_oob_error());
                    }
                    if rowind[next_0] == row_idx {
                        return Ok(Some(next_0));
                    }
                }
            }
        }
    }
    if start == 0 {
        // Deferred upstream bug #674 (#169): `colptr(j) = 0` makes
        // `do k = colptr(j) - 1, colptr(j + 1)` read `rowind(-1)` outside
        // `rowind(0:nz-1)` (`mtx_formats.dek:273`).
        return Err(MtxError::InvalidParameter(
            "find_loc_in_column_0_based reads rowind(-1) out of bounds \
             upstream (mtx/public/mtx_formats.dek:273; deferred bug #674)",
        ));
    }
    // Upstream `do k = colptr(j) - 1, colptr(j + 1)` (`mtx_formats.dek:273`)
    // executes zero iterations when `start - 1 > end`, returning `ierr = -1`.
    // Each iteration reads `rowind(k)`, which is out of bounds for
    // `k >= nz`; error exactly at that read, after earlier in-bounds
    // iterations have had the chance to match.
    for k in (start - 1)..=end {
        if k >= nz {
            return Err(rowind_oob_error());
        }
        if rowind[k] == row_idx {
            return Ok(Some(k));
        }
    }
    Ok(None)
}

/// Error for the `rowind(k)` read with `k >= nz` in
/// `find_loc_in_column_0_based` (`mtx_formats.dek:266,274`; deferred `#674`).
fn rowind_oob_error() -> MtxError {
    MtxError::InvalidParameter(
        "find_loc_in_column_0_based reads rowind(k >= nz) out of bounds \
         upstream (mtx/public/mtx_formats.dek:266,274; deferred bug #674)",
    )
}

/// Finds the position of entry `(row_idx, col_idx)` in a sparse matrix (`ia`,
/// `ja`) using the index convention of `format` (1-based for
/// `CompressedColumnSparse` / `CompressedRowSparse`, 0-based for
/// `CompressedColSparse0Based` / `CompressedRowSparse0Based`).
///
/// For `CompressedColSparse0Based`, reproduces upstream's
/// `colptr(j) - 1 ..= colptr(j + 1)` search range
/// (`mtx/public/mtx_formats.dek:261-280`) and returns an explicit error
/// wherever that search leaves `colptr(0:n)` or `rowind(0:nz-1)` (deferred
/// upstream bug `#674`, `#169`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`] if
/// pointer arrays or indices are out of bounds, or if `CompressedColSparse0Based`
/// reaches an upstream out-of-bounds read (`#674`).
pub fn find_loc_in_sparse(
    format: SparseFormat,
    n: usize,
    nz: usize,
    ia: &[usize],
    ja: &[usize],
    row_idx: usize,
    col_idx: usize,
    hint: Option<usize>,
) -> Result<Option<usize>, MtxError> {
    if ia.len() < n + 1 || ja.len() < nz {
        return Err(MtxError::DimensionMismatch(
            "ia or ja too short for find_loc_in_sparse",
        ));
    }
    let (base, outer, inner) = match format {
        SparseFormat::CompressedColumnSparse => (1usize, col_idx, row_idx),
        SparseFormat::CompressedRowSparse => (1usize, row_idx, col_idx),
        SparseFormat::CompressedColSparse0Based => {
            return find_loc_in_column_0_based(
                n, nz, ia, ja, row_idx, col_idx, hint,
            );
        }
        SparseFormat::CompressedRowSparse0Based => (0usize, row_idx, col_idx),
    };
    let outer_0 = outer
        .checked_sub(base)
        .ok_or(MtxError::InvalidParameter("row/col index < base"))?;
    if outer_0 >= n {
        return Err(MtxError::InvalidParameter("row/col index out of bounds"));
    }
    let raw_start = ia[outer_0];
    let raw_end = ia[outer_0 + 1];
    if let Some(h) = hint {
        // Upstream checks `if (hint > 0)` (`mtx_formats.dek:243,289,313`).
        if h > 0 {
            if let Some(next_raw) = h.checked_add(1) {
                if next_raw >= raw_start && next_raw < raw_end {
                    let next_0 = next_raw - base;
                    if next_0 >= nz {
                        return Err(MtxError::InvalidParameter(
                            "find_loc_in_sparse reads ja(k >= nz) out of \
                             bounds upstream (mtx/public/mtx_formats.dek:246,\
                             292,316; #169)",
                        ));
                    }
                    if ja[next_0] == inner {
                        return Ok(Some(next_raw));
                    }
                }
            }
        }
    }
    if raw_start >= raw_end {
        // Upstream `do k = ia(outer), ia(outer+1)-1` (`mtx_formats.dek:251,297,321`)
        // runs 0 iterations when start >= end without touching `ja`.
        return Ok(None);
    }
    for k_raw in raw_start..raw_end {
        let k_0 = k_raw.checked_sub(base).ok_or(MtxError::InvalidParameter(
            "find_loc_in_sparse reads ja(k < base) out of bounds upstream \
             (mtx/public/mtx_formats.dek:252,298,322; #169)",
        ))?;
        if k_0 >= nz {
            return Err(MtxError::InvalidParameter(
                "find_loc_in_sparse reads ja(k >= nz) out of bounds upstream \
                 (mtx/public/mtx_formats.dek:252,298,322; #169)",
            ));
        }
        if ja[k_0] == inner {
            return Ok(Some(k_raw));
        }
    }
    Ok(None)
}

/// Shared body of the four `find_loc_in_*` routines of
/// `mtx/public/mtx_formats.dek`, on Fortran integer values.
///
/// `ptr` and `ind` are the actual arrays; the dummy `ptr` has lower bound
/// `ptr_lb` and `n + 1` elements, the dummy `ind` lower bound `ind_lb` and
/// `nz` elements. `outer` selects `ptr(outer)`, `ptr(outer+1)`; `target`
/// is the `ind` value searched for. The scan runs
/// `do k = ptr(outer) + lo_off, ptr(outer+1) + hi_off`. Returns `(k, ierr)`
/// with `k` as the Fortran `DO` variable leaves it on failure.
#[allow(clippy::too_many_arguments)]
fn find_loc_fortran(
    n: i64,
    nz: i64,
    ptr: &[i64],
    ptr_lb: i64,
    ind: &[i64],
    ind_lb: i64,
    outer: i64,
    target: i64,
    hint: i64,
    lo_off: i64,
    hi_off: i64,
) -> Result<(i64, i32), MtxError> {
    const OOB: MtxError = MtxError::InvalidParameter(
        "find_loc_in_*: upstream reads outside colptr/rowptr or \
         rowind/colind (mtx/public/mtx_formats.dek:237-330; deferred bug #674)",
    );
    let get_ptr = |x: i64| -> Result<i64, MtxError> {
        let off = x - ptr_lb;
        if off < 0 || off > n {
            return Err(OOB);
        }
        ptr.get(usize::try_from(off).map_err(|_| OOB)?)
            .copied()
            .ok_or(OOB)
    };
    let get_ind = |x: i64| -> Result<i64, MtxError> {
        let off = x - ind_lb;
        if off < 0 || off >= nz {
            return Err(OOB);
        }
        ind.get(usize::try_from(off).map_err(|_| OOB)?)
            .copied()
            .ok_or(OOB)
    };
    if hint > 0 {
        let k = hint + 1;
        if k >= get_ptr(outer)?
            && k < get_ptr(outer + 1)?
            && get_ind(k)? == target
        {
            return Ok((k, 0));
        }
    }
    let lo = get_ptr(outer)? + lo_off;
    let hi = get_ptr(outer + 1)? + hi_off;
    let mut k = lo;
    while k <= hi {
        if get_ind(k)? == target {
            return Ok((k, 0));
        }
        k += 1;
    }
    Ok((k, -1))
}

/// `find_loc_in_column_0_based(n, nz, colptr, rowind, i, j, hint, k, ierr)`
/// (`mtx/public/mtx_formats.dek:261-280`) on Fortran integers, with
/// `colptr(0:n)` and `rowind(0:nz-1)`: the hint test (`:265-272`), then
/// `do k = colptr(j)-1, colptr(j+1)` (`:273-277`, upstream's off-by-one
/// range reproduced). Returns `(k, ierr)`.
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] at the first read outside `colptr(0:n)`
/// or `rowind(0:nz-1)` (no defined behaviour, deferred bug `#674`, `#169`).
#[allow(clippy::too_many_arguments)]
pub fn find_loc_in_column_0_based_fortran(
    n: i64,
    nz: i64,
    colptr: &[i64],
    rowind: &[i64],
    i: i64,
    j: i64,
    hint: i64,
) -> Result<(i64, i32), MtxError> {
    find_loc_fortran(n, nz, colptr, 0, rowind, 0, j, i, hint, -1, 0)
}

/// `find_loc_in_sparse(isparse, n, nz, ia, ja, i, j, hint, k, ierr)`
/// (`mtx/public/mtx_formats.dek:331-350`) on Fortran integers: dispatches
/// `compressed_column_sparse = 0` (`:237-258`), `compressed_row_sparse = 1`
/// (`:283-304`), `compressed_col_sparse_0_based = 2` (`:261-280`) and
/// `compressed_row_sparse_0_based = 3` (`:307-328`); any other `isparse`
/// gives `ierr = -2` with `k` not assigned (`None`). Returns `(k, ierr)`.
///
/// # Errors
///
/// As [`find_loc_in_column_0_based_fortran`] for every format.
#[allow(clippy::too_many_arguments)]
pub fn find_loc_in_sparse_fortran(
    isparse: i32,
    n: i64,
    nz: i64,
    ia: &[i64],
    ja: &[i64],
    i: i64,
    j: i64,
    hint: i64,
) -> Result<(Option<i64>, i32), MtxError> {
    let r = match isparse {
        0 => find_loc_fortran(n, nz, ia, 1, ja, 1, j, i, hint, 0, -1)?,
        1 => find_loc_fortran(n, nz, ia, 1, ja, 1, i, j, hint, 0, -1)?,
        2 => find_loc_in_column_0_based_fortran(n, nz, ia, ja, i, j, hint)?,
        3 => find_loc_fortran(n, nz, ia, 0, ja, 0, i, j, hint, 0, -1)?,
        _ => return Ok((None, -2)),
    };
    Ok((Some(r.0), r.1))
}
