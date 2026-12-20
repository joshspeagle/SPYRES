//! Unwired fixed-size LU, row-interchange, and negative GEMM helpers (`mtx`).
//!
//! Matches the remaining 12 previously unmapped routines from
//! `mtx/private/my_lapack95.f90` in column-major layout (`a[(i - 1) + (j - 1) * lda]`
//! for 1-based `(i, j)`) with 1-based Fortran pivot indices:
//! - [`my_gemm0`] (`mtx/private/my_lapack95.f90:211-229`)
//! - [`my_getf2_4_by_4`] (`mtx/private/my_lapack95.f90:320-452`)
//! - [`my_getf2_5_by_5`] (`mtx/private/my_lapack95.f90:455-650`)
//! - [`my_laswp`] (`mtx/private/my_lapack95.f90:653-705`)
//! - [`my_laswp_4_by_1`] (`mtx/private/my_lapack95.f90:708-740`)
//! - [`my_laswp_5_by_1`] (`mtx/private/my_lapack95.f90:743-781`)
//! - [`my_laswp_4_by_4`] (`mtx/private/my_lapack95.f90:784-851`)
//! - [`my_laswp_5_by_5`] (`mtx/private/my_lapack95.f90:854-951`)
//! - [`my_getrs_5_by_5`] (`mtx/private/my_lapack95.f90:1005-1152`)
//! - [`my_getrs_5_by_1`] (`mtx/private/my_lapack95.f90:1155-1191`)
//! - [`my_getrs_4_by_4`] (`mtx/private/my_lapack95.f90:1194-1277`)
//! - [`my_getrs_4_by_1`] (`mtx/private/my_lapack95.f90:1280-1309`)

// Updates are written `a = a - b*c` as in the Fortran.
#![allow(clippy::assign_op_pattern)]

use crate::MtxError;
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

#[inline]
const fn col_idx(row_1based: usize, col_1based: usize, ld: usize) -> usize {
    (row_1based - 1) + (col_1based - 1) * ld
}

fn check_col_major(
    rows: usize,
    cols: usize,
    ld: usize,
    len: usize,
    label: &'static str,
) -> Result<(), MtxError> {
    if cols > 0 && ld < rows.max(1) {
        return Err(MtxError::InvalidParameter(label));
    }
    if cols > 0 && rows > 0 {
        let needed = (cols - 1) * ld + rows;
        if len < needed {
            return Err(MtxError::DimensionMismatch(label));
        }
    }
    Ok(())
}

fn validate_pivots_1based(
    ipiv: &[i32],
    count: usize,
    max_row: usize,
) -> Result<(), MtxError> {
    if ipiv.len() < count {
        return Err(MtxError::DimensionMismatch("ipiv buffer too small"));
    }
    for &p in &ipiv[..count] {
        let Ok(pu) = usize::try_from(p) else {
            return Err(MtxError::InvalidParameter(
                "pivot index out of bounds (deferred bug #1342, #169)",
            ));
        };
        if pu == 0 || pu > max_row {
            return Err(MtxError::InvalidParameter(
                "pivot index out of bounds (deferred bug #1342, #169)",
            ));
        }
    }
    Ok(())
}

fn to_i32(val: usize) -> Result<i32, MtxError> {
    i32::try_from(val).map_err(|_| {
        MtxError::InvalidParameter("matrix index exceeds i32 range")
    })
}

pub(crate) fn maxloc_abs_col(
    a: &[f64],
    lda: usize,
    start_row: usize,
    end_row: usize,
    col: usize,
) -> usize {
    // Matches MESA 26.4.1 gfortran `maxloc(abs(...), dim=1)` (`my_lapack95.o:5b7a-5c23, 64e0`):
    // skip NaNs until first non-NaN element, falling back to `start_row` if all NaN.
    let mut best_row = None;
    let mut max_val = 0.0_f64;
    for row in start_row..=end_row {
        let val = a[col_idx(row, col, lda)].abs();
        if val.is_nan() {
            continue;
        }
        if best_row.is_none() || val > max_val {
            max_val = val;
            best_row = Some(row);
        }
    }
    best_row.unwrap_or(start_row)
}

/// `a(i, k) = da*a(i, k)` (`my_lapack95.f90:486-489`). `da = 1/piv` is never a
/// NaN here (`|piv| >= sfmin`), so only `a(i, k)` can carry one; the x86
/// `mulsd` NaN rule is kept for strict-mode NaN bits on every host (#1606).
#[inline]
fn scale_mul(a: &mut [f64], idx: usize, da: f64) {
    a[idx] = f_mul_mesa(da, a[idx]);
}

/// `a(i, k) = a(i, k)/a(k, k)` (`my_lapack95.f90:491-494`): `divsd` with the
/// numerator as destination, so a zero or NaN pivot gives the x86 NaN bits
/// (`my_lapack95.o`, `#1606`).
#[inline]
fn scale_div(a: &mut [f64], idx: usize, piv: f64) {
    a[idx] = f_div_mesa(a[idx], piv);
}

/// `a(i, j) = a(i, j) - a(i, k)*a(k, j)` (`my_lapack95.f90:499-514`): the
/// reference object computes `mulsd a(k,j), a(i,k)` then `subsd` into
/// `a(i, j)` (`my_lapack95.o` `my_getf2_5_by_5`), so `0*Inf` and `Inf-Inf`
/// give `0xFFF8000000000000` on every host (#1606).
#[inline]
fn rank1_sub(a: &mut [f64], dst: usize, l_idx: usize, u: f64) {
    a[dst] = f_sub_mesa(a[dst], f_mul_mesa(a[l_idx], u));
}

fn laswp_fixed_cols(
    n_rows: usize,
    n_cols: usize,
    a: &mut [f64],
    lda: usize,
    ipiv: &[i32],
) -> Result<(), MtxError> {
    check_col_major(n_rows, n_cols, lda, a.len(), "laswp_fixed matrix size")?;
    validate_pivots_1based(ipiv, n_rows, lda)?;
    for i in 1..=n_rows {
        let ip = usize::try_from(ipiv[i - 1]).map_err(|_| {
            MtxError::InvalidParameter(
                "pivot index out of bounds (deferred bug #1342, #169)",
            )
        })?;
        if ip != i {
            for col in 1..=n_cols {
                a.swap(col_idx(i, col, lda), col_idx(ip, col, lda));
            }
        }
    }
    Ok(())
}

fn fixed_getrs_unrolled(
    n: usize,
    nrhs: usize,
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<(), MtxError> {
    check_col_major(n, n, lda, a.len(), "fixed_getrs matrix A size")?;
    check_col_major(n, nrhs, ldb, b.len(), "fixed_getrs matrix B size")?;
    laswp_fixed_cols(n, nrhs, b, ldb, ipiv)?;
    // Forward unit-lower triangular solve over columns 1..=nrhs.
    for col in 1..=nrhs {
        for k in 1..n {
            let bk = b[col_idx(k, col, ldb)];
            for i in (k + 1)..=n {
                // `mulsd b(k), a(i,k)` then `subsd` into `b(i)`
                // (`my_lapack95.o` `my_getrs_5_by_1`, #1606).
                b[col_idx(i, col, ldb)] = f_sub_mesa(
                    b[col_idx(i, col, ldb)],
                    f_mul_mesa(a[col_idx(i, k, lda)], bk),
                );
            }
        }
    }
    // Backward upper triangular solve over columns 1..=nrhs.
    for col in 1..=nrhs {
        for k in (1..=n).rev() {
            let xk = f_div_mesa(b[col_idx(k, col, ldb)], a[col_idx(k, k, lda)]);
            b[col_idx(k, col, ldb)] = xk;
            for i in 1..k {
                // The first update after the division reuses the quotient
                // register as the `mulsd` destination; the others load
                // `a(i, k)` first (`my_lapack95.o` `my_getrs_5_by_1`, #1606).
                let prod = if i == 1 {
                    f_mul_mesa(xk, a[col_idx(i, k, lda)])
                } else {
                    f_mul_mesa(a[col_idx(i, k, lda)], xk)
                };
                b[col_idx(i, col, ldb)] =
                    f_sub_mesa(b[col_idx(i, col, ldb)], prod);
            }
        }
    }
    Ok(())
}

/// Evaluates `c(1..=m, 1..=n) := -a * b` in column-major layout, matching
/// `my_gemm0` (`mtx/private/my_lapack95.f90:211-229`) and `my_gemm`
/// (`mtx/private/my_lapack95.f90:133-154`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if leading dimensions are smaller
/// than matrix row counts, or [`MtxError::DimensionMismatch`] if any slice is
/// shorter than the indexed `(m, k)`, `(k, n)`, or `(m, n)` submatrix.
pub fn my_gemm0(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) -> Result<(), MtxError> {
    check_col_major(m, k, lda, a.len(), "my_gemm0 matrix A dimensions")?;
    check_col_major(k, n, ldb, b.len(), "my_gemm0 matrix B dimensions")?;
    check_col_major(m, n, ldc, c.len(), "my_gemm0 matrix C dimensions")?;
    for j in 1..=n {
        for i in 1..=m {
            c[col_idx(i, j, ldc)] = 0.0;
        }
    }
    // Upstream calls my_gemm (c := c - a*b) on lines 144-153.
    for j in 1..=n {
        for l in 1..=k {
            let tmp = b[col_idx(l, j, ldb)];
            if tmp != 0.0 {
                for i in 1..=m {
                    // `mulsd temp, a(i,l)` then `subsd` into `c(i,j)`
                    // (`my_lapack95.o` `my_gemm`, #1606).
                    c[col_idx(i, j, ldc)] = f_sub_mesa(
                        c[col_idx(i, j, ldc)],
                        f_mul_mesa(a[col_idx(i, l, lda)], tmp),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Computes unrolled 4x4 column-major LU factorization with partial pivoting,
/// matching `my_getf2_4_by_4` (`mtx/private/my_lapack95.f90:320-452`).
///
/// Returns the 1-based Fortran `info` code (`0` on nonsingular factors, or
/// the first 1-based zero-pivot column `1..=4`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `lda < 4` or
/// [`MtxError::DimensionMismatch`] if `a.len() < 4 * lda` or `ipiv.len() < 4`.
pub fn my_getf2_4_by_4(
    a: &mut [f64],
    lda: usize,
    ipiv: &mut [i32],
    sfmin: f64,
) -> Result<i32, MtxError> {
    if lda < 4 {
        return Err(MtxError::InvalidParameter("my_getf2_4_by_4 lda < 4"));
    }
    check_col_major(lda, 4, lda, a.len(), "my_getf2_4_by_4 matrix A")?;
    if ipiv.len() < 4 {
        return Err(MtxError::DimensionMismatch(
            "my_getf2_4_by_4 ipiv length < 4",
        ));
    }
    let mut info = 0_i32;

    // Column 1 (lines 330-368)
    let jp = maxloc_abs_col(a, lda, 1, lda, 1);
    ipiv[0] = to_i32(jp)?;
    if a[col_idx(jp, 1, lda)] != 0.0 {
        if jp != 1 {
            for col in 1..=4 {
                a.swap(col_idx(1, col, lda), col_idx(jp, col, lda));
            }
        }
        let piv = a[col_idx(1, 1, lda)];
        if piv.abs() >= sfmin {
            let da = 1.0 / piv;
            scale_mul(a, col_idx(2, 1, lda), da);
            scale_mul(a, col_idx(3, 1, lda), da);
            scale_mul(a, col_idx(4, 1, lda), da);
        } else {
            scale_div(a, col_idx(2, 1, lda), piv);
            scale_div(a, col_idx(3, 1, lda), piv);
            scale_div(a, col_idx(4, 1, lda), piv);
        }
    } else if info == 0 {
        info = 1;
    }
    for col in 2..=4 {
        let u_1_col = a[col_idx(1, col, lda)];
        for row in 2..=4 {
            rank1_sub(a, col_idx(row, col, lda), col_idx(row, 1, lda), u_1_col);
        }
    }

    // Column 2 (lines 370-401)
    let jp = maxloc_abs_col(a, lda, 2, lda, 2);
    ipiv[1] = to_i32(jp)?;
    if a[col_idx(jp, 2, lda)] != 0.0 {
        if jp != 2 {
            for col in 1..=4 {
                a.swap(col_idx(2, col, lda), col_idx(jp, col, lda));
            }
        }
        let piv = a[col_idx(2, 2, lda)];
        if piv.abs() >= sfmin {
            let da = 1.0 / piv;
            scale_mul(a, col_idx(3, 2, lda), da);
            scale_mul(a, col_idx(4, 2, lda), da);
        } else {
            scale_div(a, col_idx(3, 2, lda), piv);
            scale_div(a, col_idx(4, 2, lda), piv);
        }
    } else if info == 0 {
        info = 2;
    }
    for col in 3..=4 {
        let u_2_col = a[col_idx(2, col, lda)];
        for row in 3..=4 {
            rank1_sub(a, col_idx(row, col, lda), col_idx(row, 2, lda), u_2_col);
        }
    }

    // Column 3 (lines 403-429)
    let jp = maxloc_abs_col(a, lda, 3, lda, 3);
    ipiv[2] = to_i32(jp)?;
    if a[col_idx(jp, 3, lda)] != 0.0 {
        if jp != 3 {
            for col in 1..=4 {
                a.swap(col_idx(3, col, lda), col_idx(jp, col, lda));
            }
        }
        let piv = a[col_idx(3, 3, lda)];
        if piv.abs() >= sfmin {
            let da = 1.0 / piv;
            scale_mul(a, col_idx(4, 3, lda), da);
        } else {
            scale_div(a, col_idx(4, 3, lda), piv);
        }
    } else if info == 0 {
        info = 3;
    }
    rank1_sub(
        a,
        col_idx(4, 4, lda),
        col_idx(4, 3, lda),
        a[col_idx(3, 4, lda)],
    );

    // Column 4 (lines 431-450)
    let jp = maxloc_abs_col(a, lda, 4, lda, 4);
    ipiv[3] = to_i32(jp)?;
    if a[col_idx(jp, 4, lda)] != 0.0 {
        if jp != 4 {
            for col in 1..=4 {
                a.swap(col_idx(4, col, lda), col_idx(jp, col, lda));
            }
        }
    } else if info == 0 {
        info = 4;
    }

    Ok(info)
}

/// Computes unrolled 5x5 column-major LU factorization with partial pivoting,
/// matching `my_getf2_5_by_5` (`mtx/private/my_lapack95.f90:455-650`).
///
/// Reproduces upstream `mtx/private/my_lapack95.f90:584-585` verbatim: in the
/// `|a(3,3)| < sfmin` fallback branch, `a(4, 3)` is divided by `a(3, 3)`
/// twice while `a(5, 3)` is left unscaled (deferred bug `#1342`, `#169`).
///
/// Returns the 1-based Fortran `info` code (`0` on nonsingular factors, or
/// the first 1-based zero-pivot column `1..=5`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `lda < 5` or
/// [`MtxError::DimensionMismatch`] if `a.len() < 5 * lda` or `ipiv.len() < 5`.
pub fn my_getf2_5_by_5(
    a: &mut [f64],
    lda: usize,
    ipiv: &mut [i32],
    sfmin: f64,
) -> Result<i32, MtxError> {
    if lda < 5 {
        return Err(MtxError::InvalidParameter("my_getf2_5_by_5 lda < 5"));
    }
    check_col_major(lda, 5, lda, a.len(), "my_getf2_5_by_5 matrix A")?;
    if ipiv.len() < 5 {
        return Err(MtxError::DimensionMismatch(
            "my_getf2_5_by_5 ipiv length < 5",
        ));
    }
    let mut info = 0_i32;

    // Column 1 (lines 464-514)
    let jp = maxloc_abs_col(a, lda, 1, lda, 1);
    ipiv[0] = to_i32(jp)?;
    if a[col_idx(jp, 1, lda)] != 0.0 {
        if jp != 1 {
            for col in 1..=5 {
                a.swap(col_idx(1, col, lda), col_idx(jp, col, lda));
            }
        }
        let piv = a[col_idx(1, 1, lda)];
        if piv.abs() >= sfmin {
            let da = 1.0 / piv;
            scale_mul(a, col_idx(2, 1, lda), da);
            scale_mul(a, col_idx(3, 1, lda), da);
            scale_mul(a, col_idx(4, 1, lda), da);
            scale_mul(a, col_idx(5, 1, lda), da);
        } else {
            scale_div(a, col_idx(2, 1, lda), piv);
            scale_div(a, col_idx(3, 1, lda), piv);
            scale_div(a, col_idx(4, 1, lda), piv);
            scale_div(a, col_idx(5, 1, lda), piv);
        }
    } else if info == 0 {
        info = 1;
    }
    for col in 2..=5 {
        let u_1_col = a[col_idx(1, col, lda)];
        for row in 2..=5 {
            rank1_sub(a, col_idx(row, col, lda), col_idx(row, 1, lda), u_1_col);
        }
    }

    // Column 2 (lines 516-557)
    let jp = maxloc_abs_col(a, lda, 2, lda, 2);
    ipiv[1] = to_i32(jp)?;
    if a[col_idx(jp, 2, lda)] != 0.0 {
        if jp != 2 {
            for col in 1..=5 {
                a.swap(col_idx(2, col, lda), col_idx(jp, col, lda));
            }
        }
        let piv = a[col_idx(2, 2, lda)];
        if piv.abs() >= sfmin {
            let da = 1.0 / piv;
            scale_mul(a, col_idx(3, 2, lda), da);
            scale_mul(a, col_idx(4, 2, lda), da);
            scale_mul(a, col_idx(5, 2, lda), da);
        } else {
            scale_div(a, col_idx(3, 2, lda), piv);
            scale_div(a, col_idx(4, 2, lda), piv);
            scale_div(a, col_idx(5, 2, lda), piv);
        }
    } else if info == 0 {
        info = 2;
    }
    for col in 3..=5 {
        let u_2_col = a[col_idx(2, col, lda)];
        for row in 3..=5 {
            rank1_sub(a, col_idx(row, col, lda), col_idx(row, 2, lda), u_2_col);
        }
    }

    // Column 3 (lines 559-593)
    let jp = maxloc_abs_col(a, lda, 3, lda, 3);
    ipiv[2] = to_i32(jp)?;
    if a[col_idx(jp, 3, lda)] != 0.0 {
        if jp != 3 {
            for col in 1..=5 {
                a.swap(col_idx(3, col, lda), col_idx(jp, col, lda));
            }
        }
        let piv = a[col_idx(3, 3, lda)];
        if piv.abs() >= sfmin {
            let da = 1.0 / piv;
            scale_mul(a, col_idx(4, 3, lda), da);
            scale_mul(a, col_idx(5, 3, lda), da);
        } else {
            // Upstream mtx/private/my_lapack95.f90:584-585 scales a(4, 3)
            // twice instead of scaling a(5, 3) (#1342, #169).
            scale_div(a, col_idx(4, 3, lda), piv);
            scale_div(a, col_idx(4, 3, lda), piv);
        }
    } else if info == 0 {
        info = 3;
    }
    for col in 4..=5 {
        let u_3_col = a[col_idx(3, col, lda)];
        for row in 4..=5 {
            rank1_sub(a, col_idx(row, col, lda), col_idx(row, 3, lda), u_3_col);
        }
    }

    // Column 4 (lines 595-624)
    let jp = maxloc_abs_col(a, lda, 4, lda, 4);
    ipiv[3] = to_i32(jp)?;
    if a[col_idx(jp, 4, lda)] != 0.0 {
        if jp != 4 {
            for col in 1..=5 {
                a.swap(col_idx(4, col, lda), col_idx(jp, col, lda));
            }
        }
        let piv = a[col_idx(4, 4, lda)];
        if piv.abs() >= sfmin {
            let da = 1.0 / piv;
            scale_mul(a, col_idx(5, 4, lda), da);
        } else {
            scale_div(a, col_idx(5, 4, lda), piv);
        }
    } else if info == 0 {
        info = 4;
    }
    rank1_sub(
        a,
        col_idx(5, 5, lda),
        col_idx(5, 4, lda),
        a[col_idx(4, 5, lda)],
    );

    // Column 5 (lines 626-648)
    let jp = maxloc_abs_col(a, lda, 5, lda, 5);
    ipiv[4] = to_i32(jp)?;
    if a[col_idx(jp, 5, lda)] != 0.0 {
        if jp != 5 {
            for col in 1..=5 {
                a.swap(col_idx(5, col, lda), col_idx(jp, col, lda));
            }
        }
    } else if info == 0 {
        info = 5;
    }

    Ok(info)
}

/// Applies row interchanges `k1..=k2` (1-based) to column-major matrix `a`
/// in 32-column chunks, matching `my_laswp` (`mtx/private/my_lapack95.f90:653-705`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if row indices exceed `lda` or
/// [`MtxError::DimensionMismatch`] if `a` or `ipiv` buffers are too small.
pub fn my_laswp(
    n: usize,
    a: &mut [f64],
    lda: usize,
    k1: usize,
    k2: usize,
    ipiv: &[i32],
    incx: isize,
) -> Result<(), MtxError> {
    if incx == 0 || k2 < k1 {
        return Ok(());
    }
    if k1 == 0 {
        return Err(MtxError::InvalidParameter(
            "my_laswp k1 == 0 reads ipiv(0) and a(0, k) out of bounds (#169)",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    if lda < k2 {
        return Err(MtxError::InvalidParameter("my_laswp lda < k2"));
    }
    check_col_major(k2, n, lda, a.len(), "my_laswp matrix A")?;
    let k1_i = isize::try_from(k1)
        .map_err(|_| MtxError::InvalidParameter("my_laswp k1 exceeds isize"))?;
    let k2_i = isize::try_from(k2)
        .map_err(|_| MtxError::InvalidParameter("my_laswp k2 exceeds isize"))?;
    let (ix0, i1, i2, inc) = if incx > 0 {
        (k1_i, k1_i, k2_i, 1_isize)
    } else {
        (1_isize + (1_isize - k2_i) * incx, k2_i, k1_i, -1_isize)
    };

    // Validate and pair all `(row, ip)` interchanges before mutating `a` (#1342, #169).
    let mut pairs = Vec::with_capacity(k2 - k1 + 1);
    let mut ix_check = ix0;
    let mut row = i1;
    while (inc > 0 && row <= i2) || (inc < 0 && row >= i2) {
        let Ok(ix_pos) = usize::try_from(ix_check - 1) else {
            return Err(MtxError::DimensionMismatch(
                "my_laswp ipiv index out of bounds",
            ));
        };
        if ix_pos >= ipiv.len() {
            return Err(MtxError::DimensionMismatch(
                "my_laswp ipiv index out of bounds",
            ));
        }
        let Ok(ip_u) = usize::try_from(ipiv[ix_pos]) else {
            return Err(MtxError::InvalidParameter(
                "my_laswp pivot row out of bounds",
            ));
        };
        if ip_u == 0 || ip_u > lda {
            return Err(MtxError::InvalidParameter(
                "my_laswp pivot row out of bounds",
            ));
        }
        let iu = usize::try_from(row)
            .map_err(|_| MtxError::InvalidParameter("my_laswp row < 0"))?;
        pairs.push((iu, ip_u));
        ix_check += incx;
        row += inc;
    }

    let n32 = (n / 32) * 32;
    if n32 != 0 {
        for j in (1..=n32).step_by(32) {
            for &(iu, ip) in &pairs {
                if ip != iu {
                    for k in j..=(j + 31) {
                        a.swap(col_idx(iu, k, lda), col_idx(ip, k, lda));
                    }
                }
            }
        }
    }
    if n32 != n {
        let start = n32 + 1;
        for &(iu, ip) in &pairs {
            if ip != iu {
                for k in start..=n {
                    a.swap(col_idx(iu, k, lda), col_idx(ip, k, lda));
                }
            }
        }
    }
    Ok(())
}

/// Applies 4x1 row interchanges matching `my_laswp_4_by_1`
/// (`mtx/private/my_lapack95.f90:708-740`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when `a`, `lda`, or `ipiv` bounds are invalid.
pub fn my_laswp_4_by_1(
    a: &mut [f64],
    lda: usize,
    ipiv: &[i32],
) -> Result<(), MtxError> {
    laswp_fixed_cols(4, 1, a, lda, ipiv)
}

/// Applies 5x1 row interchanges matching `my_laswp_5_by_1`
/// (`mtx/private/my_lapack95.f90:743-781`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when `a`, `lda`, or `ipiv` bounds are invalid.
pub fn my_laswp_5_by_1(
    a: &mut [f64],
    lda: usize,
    ipiv: &[i32],
) -> Result<(), MtxError> {
    laswp_fixed_cols(5, 1, a, lda, ipiv)
}

/// Applies 4x4 row interchanges matching `my_laswp_4_by_4`
/// (`mtx/private/my_lapack95.f90:784-851`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when `a`, `lda`, or `ipiv` bounds are invalid.
pub fn my_laswp_4_by_4(
    a: &mut [f64],
    lda: usize,
    ipiv: &[i32],
) -> Result<(), MtxError> {
    laswp_fixed_cols(4, 4, a, lda, ipiv)
}

/// Applies 5x5 row interchanges matching `my_laswp_5_by_5`
/// (`mtx/private/my_lapack95.f90:854-951`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when `a`, `lda`, or `ipiv` bounds are invalid.
pub fn my_laswp_5_by_5(
    a: &mut [f64],
    lda: usize,
    ipiv: &[i32],
) -> Result<(), MtxError> {
    laswp_fixed_cols(5, 5, a, lda, ipiv)
}

/// Solves a factored 5x5 system with 5 right-hand sides (`my_getrs_5_by_5`,
/// `mtx/private/my_lapack95.f90:1005-1152`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when matrix, vector, or pivot dimensions are invalid.
pub fn my_getrs_5_by_5(
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<(), MtxError> {
    fixed_getrs_unrolled(5, 5, a, lda, ipiv, b, ldb)
}

/// Solves a factored 5x5 system with 1 right-hand side (`my_getrs_5_by_1`,
/// `mtx/private/my_lapack95.f90:1155-1191`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when matrix, vector, or pivot dimensions are invalid.
pub fn my_getrs_5_by_1(
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<(), MtxError> {
    fixed_getrs_unrolled(5, 1, a, lda, ipiv, b, ldb)
}

/// Solves a factored 4x4 system with 4 right-hand sides (`my_getrs_4_by_4`,
/// `mtx/private/my_lapack95.f90:1194-1277`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when matrix, vector, or pivot dimensions are invalid.
pub fn my_getrs_4_by_4(
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<(), MtxError> {
    fixed_getrs_unrolled(4, 4, a, lda, ipiv, b, ldb)
}

/// Solves a factored 4x4 system with 1 right-hand side (`my_getrs_4_by_1`,
/// `mtx/private/my_lapack95.f90:1280-1309`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// when matrix, vector, or pivot dimensions are invalid.
pub fn my_getrs_4_by_1(
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<(), MtxError> {
    fixed_getrs_unrolled(4, 1, a, lda, ipiv, b, ldb)
}

fn check_vec(
    len: usize,
    need: usize,
    label: &'static str,
) -> Result<(), MtxError> {
    if len < need {
        return Err(MtxError::DimensionMismatch(label));
    }
    Ok(())
}

/// `my_gemv(m, n, a, lda, x, y)`: $y \leftarrow y - A x$
/// (`mtx/private/my_lapack95.f90:29-49`; identical text in
/// `mtx/public/mtx_solve_routines.inc:443-464`).
///
/// `a` is the assumed-shape `a(:,:)` in column-major order with first extent
/// `lda` (upstream ignores its `lda` argument and indexes the descriptor).
/// Columns with `x(j) == 0` are skipped (`:42-43`), so `0 * Inf` and
/// `0 * NaN` products are never formed there.
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] / [`MtxError::DimensionMismatch`] when the
/// `(m, n)` block, `x(1:n)` or `y(1:m)` would be read outside the arrays
/// (an out-of-bounds read upstream, `#169`).
pub fn my_gemv(
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    y: &mut [f64],
) -> Result<(), MtxError> {
    check_col_major(m, n, lda, a.len(), "my_gemv matrix A")?;
    check_vec(x.len(), n, "my_gemv x")?;
    check_vec(y.len(), m, "my_gemv y")?;
    for j in 1..=n {
        let tmp = x[j - 1];
        if tmp != 0.0 {
            for i in 1..=m {
                // `my_lapack95.o` `my_gemv+0xc0`: `a(i,j) * tmp`
                // (`mulsd %xmm2,%xmm1`), then `subsd` into `y(i)` (#1621).
                y[i - 1] = f_sub_mesa(
                    y[i - 1],
                    f_mul_mesa(a[col_idx(i, j, lda)], tmp),
                );
            }
        }
    }
    Ok(())
}

/// `my_gemv_p1(m, n, a, lda, x, y)`: $y \leftarrow y + A x$
/// (`mtx/private/my_lapack95.f90:81-101`; identical text in
/// `mtx/public/mtx_solve_routines.inc:499-520`). Layout as [`my_gemv`].
///
/// # Errors
///
/// As [`my_gemv`].
pub fn my_gemv_p1(
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    y: &mut [f64],
) -> Result<(), MtxError> {
    check_col_major(m, n, lda, a.len(), "my_gemv_p1 matrix A")?;
    check_vec(x.len(), n, "my_gemv_p1 x")?;
    check_vec(y.len(), m, "my_gemv_p1 y")?;
    for j in 1..=n {
        let tmp = x[j - 1];
        if tmp != 0.0 {
            for i in 1..=m {
                // `my_lapack95.o` `my_gemv_p1+0xc0`: `a(i,j) * tmp`
                // (`mulsd %xmm1,%xmm0`), then `addsd (%rax),%xmm0` with the
                // product as destination (#1621).
                y[i - 1] = f_add_mesa(
                    f_mul_mesa(a[col_idx(i, j, lda)], tmp),
                    y[i - 1],
                );
            }
        }
    }
    Ok(())
}

/// Shared body of `my_gemv_mv` / `my_gemv_p_mv`; `sub` selects `-` or `+`.
fn gemv_two(
    sub: bool,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    b: &[f64],
    ldb: usize,
    z: &[f64],
    y: &mut [f64],
) -> Result<(), MtxError> {
    check_col_major(m, n, lda, a.len(), "my_gemv_(p_)mv matrix A")?;
    check_col_major(m, n, ldb, b.len(), "my_gemv_(p_)mv matrix B")?;
    check_vec(x.len(), n, "my_gemv_(p_)mv x")?;
    check_vec(z.len(), n, "my_gemv_(p_)mv z")?;
    check_vec(y.len(), m, "my_gemv_(p_)mv y")?;
    for j in 1..=n {
        let tmp_x = x[j - 1];
        let tmp_z = z[j - 1];
        if tmp_x != 0.0 {
            if tmp_z != 0.0 {
                // `my_lapack95.o` (`my_gemv_mv+0x4a0`, `my_gemv_p_mv+0x470`
                // scalar loops for `m <= 19`, packed loops at `+0x200`):
                // `a(i,j) * x(j)` and `b(i,j) * z(j)` with the matrix entry
                // as destination; `my_gemv_mv` subtracts both from `y(i)`
                // in turn, `my_gemv_p_mv` adds `y(i)` into the first
                // product, then the second. The odd last row after the
                // packed loop (`m >= 20`, `+0x287`) forms `x(j) * a(i,j)`
                // and `z(j) * b(i,j)` and accumulates both into `y(i)`
                // (#1621).
                let packed_tail = if m >= 20 && m % 2 == 1 { m } else { 0 };
                for i in 1..=m {
                    let av = a[col_idx(i, j, lda)];
                    let bv = b[col_idx(i, j, ldb)];
                    let yi = y[i - 1];
                    y[i - 1] = if i == packed_tail {
                        let ax = f_mul_mesa(tmp_x, av);
                        let bz = f_mul_mesa(tmp_z, bv);
                        if sub {
                            f_sub_mesa(f_sub_mesa(yi, ax), bz)
                        } else {
                            f_add_mesa(f_add_mesa(yi, ax), bz)
                        }
                    } else {
                        let ax = f_mul_mesa(av, tmp_x);
                        let bz = f_mul_mesa(bv, tmp_z);
                        if sub {
                            f_sub_mesa(f_sub_mesa(yi, ax), bz)
                        } else {
                            f_add_mesa(f_add_mesa(ax, yi), bz)
                        }
                    };
                }
            } else {
                // `+0x3e0` (`my_gemv_mv`), `+0x3b0` (`my_gemv_p_mv`).
                for i in 1..=m {
                    let ax = f_mul_mesa(a[col_idx(i, j, lda)], tmp_x);
                    y[i - 1] = if sub {
                        f_sub_mesa(y[i - 1], ax)
                    } else {
                        f_add_mesa(ax, y[i - 1])
                    };
                }
            }
        } else if tmp_z != 0.0 {
            // `+0x360` (`my_gemv_mv`), `+0x350` (`my_gemv_p_mv`).
            for i in 1..=m {
                let bz = f_mul_mesa(b[col_idx(i, j, ldb)], tmp_z);
                y[i - 1] = if sub {
                    f_sub_mesa(y[i - 1], bz)
                } else {
                    f_add_mesa(bz, y[i - 1])
                };
            }
        }
    }
    Ok(())
}

/// `my_gemv_mv(m, n, a, x, b, z, y)`: $y \leftarrow y - A x - B z$
/// (`mtx/private/my_lapack95.f90:52-78`; identical text in
/// `mtx/public/mtx_solve_routines.inc:411-440`), evaluated left to right as
/// `(y - x(j)*a(i,j)) - z(j)*b(i,j)` with the zero-skip branches of
/// `:61-76`. `a` and `b` are column-major with first extents `lda`, `ldb`.
///
/// # Errors
///
/// As [`my_gemv`].
pub fn my_gemv_mv(
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    b: &[f64],
    ldb: usize,
    z: &[f64],
    y: &mut [f64],
) -> Result<(), MtxError> {
    gemv_two(true, m, n, a, lda, x, b, ldb, z, y)
}

/// `my_gemv_p_mv(m, n, a, x, b, z, y)`: $y \leftarrow y + A x + B z$
/// (`mtx/private/my_lapack95.f90:104-130`; identical text in
/// `mtx/public/mtx_solve_routines.inc:467-496`). Layout as [`my_gemv_mv`].
///
/// # Errors
///
/// As [`my_gemv`].
pub fn my_gemv_p_mv(
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &[f64],
    b: &[f64],
    ldb: usize,
    z: &[f64],
    y: &mut [f64],
) -> Result<(), MtxError> {
    gemv_two(false, m, n, a, lda, x, b, ldb, z, y)
}

/// Shared body of `my_gemm` / `my_gemm_p1`; `sub` selects `-` or `+`.
fn gemm_one(
    sub: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) -> Result<(), MtxError> {
    check_col_major(m, k, lda, a.len(), "my_gemm(_p1) matrix A")?;
    check_col_major(k, n, ldb, b.len(), "my_gemm(_p1) matrix B")?;
    check_col_major(m, n, ldc, c.len(), "my_gemm(_p1) matrix C")?;
    for j in 1..=n {
        for l in 1..=k {
            let tmp = b[col_idx(l, j, ldb)];
            if tmp != 0.0 {
                for i in 1..=m {
                    let ci = col_idx(i, j, ldc);
                    // `my_lapack95.o`: `a(i,l) * tmp` (`mulsd %xmm2,%xmm1`
                    // in `my_gemm`, `mulsd %xmm1,%xmm0` in `my_gemm_p1`),
                    // then `c - p` (`subsd %xmm1,%xmm0`) or `p + c`
                    // (`addsd (%rax),%xmm0`) (#1491).
                    let p = f_mul_mesa(a[col_idx(i, l, lda)], tmp);
                    c[ci] = if sub {
                        f_sub_mesa(c[ci], p)
                    } else {
                        f_add_mesa(p, c[ci])
                    };
                }
            }
        }
    }
    Ok(())
}

/// `my_gemm(m, n, k, a, lda, b, ldb, c, ldc)`: $C \leftarrow C - A B$
/// (`mtx/private/my_lapack95.f90:133-154`; identical text in
/// `mtx/public/mtx_solve_routines.inc:361-383`). `a`, `b`, `c` are
/// column-major with first extents `lda`, `ldb`, `ldc`; `b(l,j) == 0`
/// skips the update (`:146-147`).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] / [`MtxError::DimensionMismatch`] when the
/// indexed blocks lie outside the arrays (`#169`).
pub fn my_gemm(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) -> Result<(), MtxError> {
    gemm_one(true, m, n, k, a, lda, b, ldb, c, ldc)
}

/// `my_gemm_p1(m, n, k, a, lda, b, ldb, c, ldc)`: $C \leftarrow C + A B$
/// (`mtx/private/my_lapack95.f90:157-178`; identical text in
/// `mtx/public/mtx_solve_routines.inc:386-408`). Layout as [`my_gemm`].
///
/// # Errors
///
/// As [`my_gemm`].
pub fn my_gemm_p1(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) -> Result<(), MtxError> {
    gemm_one(false, m, n, k, a, lda, b, ldb, c, ldc)
}

/// `my_gemm0_p1(m, n, k, a, lda, b, ldb, c, ldc)`: `c(1:m,1:n) = 0` then
/// [`my_gemm_p1`], i.e. $C \leftarrow A B$ despite upstream's `c := -a*b`
/// comment (`mtx/private/my_lapack95.f90:232-250`;
/// `mtx/public/mtx_solve_routines.inc:313-325` writes the zeroing as the
/// array section `c(1:m,1:n) = zero`, the same stores).
///
/// # Errors
///
/// As [`my_gemm`].
pub fn my_gemm0_p1(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) -> Result<(), MtxError> {
    check_col_major(m, n, ldc, c.len(), "my_gemm0_p1 matrix C")?;
    check_col_major(m, k, lda, a.len(), "my_gemm0_p1 matrix A")?;
    check_col_major(k, n, ldb, b.len(), "my_gemm0_p1 matrix B")?;
    for j in 1..=n {
        for i in 1..=m {
            c[col_idx(i, j, ldc)] = 0.0;
        }
    }
    my_gemm_p1(m, n, k, a, lda, b, ldb, c, ldc)
}

/// `my_gemm_plus_mm(m, n, k, a, b, d, e, c)`: $C \leftarrow C + A B + D E$
/// (`mtx/private/my_lapack95.f90:181-208`; identical text in
/// `mtx/public/mtx_solve_routines.inc:328-358`), evaluated as
/// `(c + b(l,j)*a(i,l)) + e(l,j)*d(i,l)` with the zero-skip branches of
/// `:191-205`. Every array is column-major with its own first extent.
///
/// # Errors
///
/// As [`my_gemm`].
pub fn my_gemm_plus_mm(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    d: &[f64],
    ldd: usize,
    e: &[f64],
    lde: usize,
    c: &mut [f64],
    ldc: usize,
) -> Result<(), MtxError> {
    check_col_major(m, k, lda, a.len(), "my_gemm_plus_mm matrix A")?;
    check_col_major(k, n, ldb, b.len(), "my_gemm_plus_mm matrix B")?;
    check_col_major(m, k, ldd, d.len(), "my_gemm_plus_mm matrix D")?;
    check_col_major(k, n, lde, e.len(), "my_gemm_plus_mm matrix E")?;
    check_col_major(m, n, ldc, c.len(), "my_gemm_plus_mm matrix C")?;
    for j in 1..=n {
        for l in 1..=k {
            let tmp_b = b[col_idx(l, j, ldb)];
            let tmp_e = e[col_idx(l, j, lde)];
            if tmp_b != 0.0 {
                if tmp_e != 0.0 {
                    // `my_lapack95.o` (`my_gemm_plus_mm`, scalar loop at
                    // `+0x5b0`, and the `m >= 20` packed loop at `+0x360`):
                    // `a*tmp_b` (`mulsd %xmm6,%xmm0`), `+ c` (`addsd
                    // (%rax),%xmm0`), then `+ d*tmp_e` (`mulsd
                    // %xmm3,%xmm4`, `addsd %xmm4,%xmm0`). The odd last
                    // row after the packed loop (`+0x3f8`) instead forms
                    // `tmp_e*d` and `tmp_b*a` and adds both into `c`
                    // (`addsd %xmm6,%xmm1`, `addsd %xmm3,%xmm1`) (#1491).
                    let packed_tail = if m >= 20 && m % 2 == 1 { m } else { 0 };
                    for i in 1..=m {
                        let ci = col_idx(i, j, ldc);
                        let av = a[col_idx(i, l, lda)];
                        let dv = d[col_idx(i, l, ldd)];
                        c[ci] = if i == packed_tail {
                            f_add_mesa(
                                f_add_mesa(c[ci], f_mul_mesa(tmp_b, av)),
                                f_mul_mesa(tmp_e, dv),
                            )
                        } else {
                            f_add_mesa(
                                f_add_mesa(f_mul_mesa(av, tmp_b), c[ci]),
                                f_mul_mesa(dv, tmp_e),
                            )
                        };
                    }
                } else {
                    // `my_lapack95.o` `+0x550`: `a*tmp_b + c` (#1491).
                    for i in 1..=m {
                        let ci = col_idx(i, j, ldc);
                        c[ci] = f_add_mesa(
                            f_mul_mesa(a[col_idx(i, l, lda)], tmp_b),
                            c[ci],
                        );
                    }
                }
            } else if tmp_e != 0.0 {
                // `my_lapack95.o` `+0x4f0`: `d*tmp_e + c` (#1491).
                for i in 1..=m {
                    let ci = col_idx(i, j, ldc);
                    c[ci] = f_add_mesa(
                        f_mul_mesa(d[col_idx(i, l, ldd)], tmp_e),
                        c[ci],
                    );
                }
            }
        }
    }
    Ok(())
}

/// `my_getf2(m, a, lda, ipiv, sfmin, info)`
/// (`mtx/private/my_lapack95.f90:253-317`): unblocked LU with partial
/// pivoting on the column-major `a` with first extent `lda`.
///
/// Dispatches `m == 4` to [`my_getf2_4_by_4`] and `m == 5` to
/// [`my_getf2_5_by_5`] (`:261-267`). Otherwise, for each column `j`:
/// `info = 0` (`:269`, reset every column as upstream, `#1227`), pivot
/// `jp = j - 1 + maxloc(abs(a(j:lda, j)))` over the full first extent
/// (`:270`, gfortran NaN-skipping `maxloc`), whole-row swap over columns
/// `1..m` (`:273-279`), scaling by `da = 1/a(j,j)` when
/// `|a(j,j)| >= sfmin` else division (`:281-300`), `info = j` on a zero
/// pivot (`:302-303`), and the rank-1 update (`:305-312`).
///
/// `info` is `intent` unspecified upstream and is left untouched when
/// `m == 0` (the loop never runs).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] / [`MtxError::DimensionMismatch`] when
/// `lda < m` or the arrays are too small (out-of-bounds upstream, `#169`).
pub fn my_getf2(
    m: usize,
    a: &mut [f64],
    lda: usize,
    ipiv: &mut [i32],
    sfmin: f64,
    info: &mut i32,
) -> Result<(), MtxError> {
    if m == 4 {
        *info = my_getf2_4_by_4(a, lda, ipiv, sfmin)?;
        return Ok(());
    } else if m == 5 {
        *info = my_getf2_5_by_5(a, lda, ipiv, sfmin)?;
        return Ok(());
    }
    if m == 0 {
        return Ok(());
    }
    if lda < m {
        return Err(MtxError::InvalidParameter("my_getf2 lda < m"));
    }
    check_col_major(lda, m, lda, a.len(), "my_getf2 matrix A")?;
    check_vec(ipiv.len(), m, "my_getf2 ipiv")?;
    for j in 1..=m {
        *info = 0;
        let jp = maxloc_abs_col(a, lda, j, lda, j);
        ipiv[j - 1] = to_i32(jp)?;
        if a[col_idx(jp, j, lda)] != 0.0 {
            if jp != j {
                for i in 1..=m {
                    a.swap(col_idx(j, i, lda), col_idx(jp, i, lda));
                }
            }
            if j < m {
                let ajj = a[col_idx(j, j, lda)];
                if ajj.abs() >= sfmin {
                    // `my_lapack95.o` `my_getf2+0x3fc`: `divsd %xmm1,%xmm0`
                    // with `1d0` as destination.
                    let da = f_div_mesa(1.0, ajj);
                    // :285-299 unrolls by 5; each store is `a(j+i,j) * da`
                    // (`mulsd %xmm0,%xmm1`, `+0x7e7`) (#1491).
                    for i in 1..=(m - j) {
                        let idx = col_idx(j + i, j, lda);
                        a[idx] = f_mul_mesa(a[idx], da);
                    }
                } else {
                    // `divsd` with `a(j+i,j)` as destination (`+0x84d`).
                    for i in 1..=(m - j) {
                        let idx = col_idx(j + i, j, lda);
                        a[idx] = f_div_mesa(a[idx], a[col_idx(j, j, lda)]);
                    }
                }
            }
        } else if *info == 0 {
            *info = to_i32(j)?;
        }
        if j < m {
            for jj in (j + 1)..=m {
                for ii in (j + 1)..=m {
                    // `a(ii,j) * a(j,jj)` (`mulsd (%r14,%r11,8),%xmm1`,
                    // `+0x657`; packed `mulpd %xmm2,%xmm1`), then `subsd`
                    // into `a(ii,jj)` (#1491).
                    let idx = col_idx(ii, jj, lda);
                    a[idx] = f_sub_mesa(
                        a[idx],
                        f_mul_mesa(
                            a[col_idx(ii, j, lda)],
                            a[col_idx(j, jj, lda)],
                        ),
                    );
                }
            }
        }
    }
    Ok(())
}

/// `my_getrs(n, nrhs, a, lda, ipiv, b, ldb, info)`
/// (`mtx/private/my_lapack95.f90:954-1002`): solves with the factors of
/// [`my_getf2`].
///
/// Sets `info = 0` (`:960`), dispatches `(n, nrhs) = (4, 1)`, `(5, 1)`,
/// `(4, 4)`, `(5, 5)` to the unrolled routines (`:962-976`), otherwise
/// applies [`my_laswp`]`(nrhs, b, ldb, 1, n, ipiv, 1)` (`:978`) and the
/// zero-skipping unit-lower and upper triangular solves (`:980-1000`).
/// `a` and `b` are column-major with first extents `lda`, `ldb`.
///
/// Returns `info` (always `0`).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] / [`MtxError::DimensionMismatch`] for
/// out-of-bounds pivots or arrays (`#1342`, `#169`).
pub fn my_getrs(
    n: usize,
    nrhs: usize,
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<i32, MtxError> {
    if nrhs == 1 {
        if n == 4 {
            my_getrs_4_by_1(a, lda, ipiv, b, ldb)?;
            return Ok(0);
        }
        if n == 5 {
            my_getrs_5_by_1(a, lda, ipiv, b, ldb)?;
            return Ok(0);
        }
    } else if nrhs == 4 && n == 4 {
        my_getrs_4_by_4(a, lda, ipiv, b, ldb)?;
        return Ok(0);
    } else if nrhs == 5 && n == 5 {
        my_getrs_5_by_5(a, lda, ipiv, b, ldb)?;
        return Ok(0);
    }
    check_col_major(n, n, lda, a.len(), "my_getrs matrix A")?;
    check_col_major(n, nrhs, ldb, b.len(), "my_getrs matrix B")?;
    my_laswp(nrhs, b, ldb, 1, n, ipiv, 1)?;
    // `my_lapack95.o` (`my_getrs`): each inner loop peels its first `i`,
    // which forms `b(k) * a(i,k)` (`+0x205`, `+0x61e`); the rest run a
    // scalar loop with the same operand order when at most 14 rows remain
    // (`cmp $0xd` at `+0x221`, `+0x640`; loops at `+0x9a0`, `+0x8e0`), else
    // a packed loop forming `a(i,k) * b(k)` (`mulpd %xmm2,%xmm1`, `+0x369`,
    // `+0x76a`, odd tail `+0x3ed`, `+0x7e6`). The update is `subsd` into
    // `b(i)` and the back substitution `divsd` into `b(k)` (#1491).
    let getrs_prod = |bk: f64, aik: f64, first: bool, rest: usize| {
        if first || rest <= 14 {
            f_mul_mesa(bk, aik)
        } else {
            f_mul_mesa(aik, bk)
        }
    };
    for j in 1..=nrhs {
        for k in 1..=n {
            let bk = b[col_idx(k, j, ldb)];
            if bk != 0.0 {
                // Rows `k+1..n` (`:984`) are empty when `k == n` (#1869).
                let rest = n.saturating_sub(k + 1);
                for i in (k + 1)..=n {
                    let idx = col_idx(i, j, ldb);
                    let p =
                        getrs_prod(bk, a[col_idx(i, k, lda)], i == k + 1, rest);
                    b[idx] = f_sub_mesa(b[idx], p);
                }
            }
        }
    }
    for j in 1..=nrhs {
        for k in (1..=n).rev() {
            let kj = col_idx(k, j, ldb);
            if b[kj] != 0.0 {
                b[kj] = f_div_mesa(b[kj], a[col_idx(k, k, lda)]);
                let bk = b[kj];
                let rest = k.saturating_sub(2);
                for i in 1..k {
                    let idx = col_idx(i, j, ldb);
                    let p = getrs_prod(bk, a[col_idx(i, k, lda)], i == 1, rest);
                    b[idx] = f_sub_mesa(b[idx], p);
                }
            }
        }
    }
    Ok(0)
}

/// `my_getf2_95(m, a, lda, ipiv, sfmin, info)`
/// (`mtx/public/mtx_lapack95.dek:1-8`): forwards to [`my_getf2`].
///
/// # Errors
///
/// As [`my_getf2`].
pub fn my_getf2_95(
    m: usize,
    a: &mut [f64],
    lda: usize,
    ipiv: &mut [i32],
    sfmin: f64,
    info: &mut i32,
) -> Result<(), MtxError> {
    my_getf2(m, a, lda, ipiv, sfmin, info)
}

/// `my_getrs_95(n, nrhs, a, lda, ipiv, b, ldb, info)`
/// (`mtx/public/mtx_lapack95.dek:10-16`): forwards to [`my_getrs`].
///
/// # Errors
///
/// As [`my_getrs`].
pub fn my_getrs_95(
    n: usize,
    nrhs: usize,
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<i32, MtxError> {
    my_getrs(n, nrhs, a, lda, ipiv, b, ldb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn getrs_4_by_1_zero_pivot_gives_x86_default_nan_bits() {
        // Identity with `a(4,4) = 0`: `b(4) = 1/0 = Inf`, then
        // `b(3) = b(3) - b(4)*a(3,4) = 1 - Inf*0` is invalid; MESA writes
        // `0xFFF8...` and aarch64 hardware would write `0x7FF8...` (#1606).
        let mut a = [0.0; 16];
        for i in 0..3 {
            a[i + 4 * i] = 1.0;
        }
        let ipiv = [1, 2, 3, 4];
        let mut b = [1.0; 4];
        my_getrs_4_by_1(&a, 4, &ipiv, &mut b, 4).expect("getrs_4_by_1");
        assert_eq!(b[3].to_bits(), f64::INFINITY.to_bits());
        for v in &b[..3] {
            assert_eq!(v.to_bits(), 0xFFF8_0000_0000_0000);
        }
    }

    #[test]
    fn my_getrs_general_n_matches_upstream_loops_when_last_rhs_nonzero() {
        // `n = 7`, `nrhs = 1` takes the general path; `b(7) != 0` reaches
        // `k == n` in the forward loop (`my_lapack95.f90:982-989`), whose
        // inner loop is empty upstream (#1869). Identity pivots make
        // `my_laswp` a no-op, so the reference is upstream's two loops.
        let n = 7;
        let mut a = [0.0_f64; 49];
        for k in 0..n {
            for i in 0..n {
                a[i + n * k] = if i == k {
                    2.0 + i as f64
                } else {
                    0.25 * (i as f64 + 1.0) - 0.125 * (k as f64)
                };
            }
        }
        let ipiv: [i32; 7] = [1, 2, 3, 4, 5, 6, 7];
        let b0 = [1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 4.0];
        let mut want = b0;
        for k in 0..n {
            if want[k] != 0.0 {
                for i in (k + 1)..n {
                    want[i] -= want[k] * a[i + n * k];
                }
            }
        }
        for k in (0..n).rev() {
            if want[k] != 0.0 {
                want[k] /= a[k + n * k];
                for i in 0..k {
                    want[i] -= want[k] * a[i + n * k];
                }
            }
        }
        let mut got = b0;
        my_getrs(n, 1, &a, n, &ipiv, &mut got, n).expect("my_getrs n = 7");
        assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits));
    }

    #[test]
    fn my_gemm0_negates_product() {
        let a = [1.0, 3.0, 2.0, 4.0]; // [1 2; 3 4] col-major
        let b = [5.0, 7.0, 6.0, 8.0]; // [5 6; 7 8] col-major
        let mut c = [9.0; 4];
        my_gemm0(2, 2, 2, &a, 2, &b, 2, &mut c, 2).expect("my_gemm0");
        assert_eq!(c, [-19.0, -43.0, -22.0, -50.0]);
    }

    #[test]
    fn my_getf2_and_getrs_4x4_5x5_smoke() {
        let mut a4 = [
            2.0, 4.0, -2.0, 2.0, // col 1
            1.0, 3.0, 2.0, 5.0, // col 2
            -1.0, 3.0, 2.0, 4.0, // col 3
            0.0, 1.0, 3.0, 2.0, // col 4
        ];
        let a4_orig = a4;
        let mut ipiv4 = [0_i32; 4];
        let info4 = my_getf2_4_by_4(&mut a4, 4, &mut ipiv4, f64::MIN_POSITIVE)
            .expect("getf2_4x4");
        assert_eq!(info4, 0);

        let mut x4 = [1.0, -2.0, 3.0, 4.0];
        let mut b4_1 = [0.0; 4];
        for r in 0..4 {
            for c in 0..4 {
                b4_1[r] += a4_orig[r + c * 4] * x4[c];
            }
        }
        my_getrs_4_by_1(&a4, 4, &ipiv4, &mut b4_1, 4).expect("getrs_4x1");
        for i in 0..4 {
            assert!((b4_1[i] - x4[i]).abs() < 1e-13);
        }

        let mut rhs4 = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                rhs4[row + col * 4] = b4_1[row] * (col as f64 + 1.0);
            }
        }
        let mut b4_4 = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += a4_orig[row + k * 4] * rhs4[k + col * 4];
                }
                b4_4[row + col * 4] = s;
            }
        }
        my_getrs_4_by_4(&a4, 4, &ipiv4, &mut b4_4, 4).expect("getrs_4x4");
        for i in 0..16 {
            assert!((b4_4[i] - rhs4[i]).abs() < 1e-12);
        }

        // 5x5 smoke
        let mut a5 = [0.0; 25];
        for i in 0..5 {
            a5[i + i * 5] = 4.0 + i as f64;
            if i + 1 < 5 {
                a5[(i + 1) + i * 5] = 1.0;
                a5[i + (i + 1) * 5] = -0.5;
            }
        }
        let a5_orig = a5;
        let mut ipiv5 = [0_i32; 5];
        let info5 = my_getf2_5_by_5(&mut a5, 5, &mut ipiv5, f64::MIN_POSITIVE)
            .expect("getf2_5x5");
        assert_eq!(info5, 0);

        let x5 = [1.0, 2.0, -1.0, 0.5, 3.0];
        let mut b5_1 = [0.0; 5];
        for r in 0..5 {
            for c in 0..5 {
                b5_1[r] += a5_orig[r + c * 5] * x5[c];
            }
        }
        my_getrs_5_by_1(&a5, 5, &ipiv5, &mut b5_1, 5).expect("getrs_5x1");
        for i in 0..5 {
            assert!((b5_1[i] - x5[i]).abs() < 1e-13);
        }

        let mut b5_5 = [0.0; 25];
        for col in 0..5 {
            for row in 0..5 {
                let mut s = 0.0;
                for k in 0..5 {
                    s += a5_orig[row + k * 5] * (x5[k] * (col as f64 + 1.0));
                }
                b5_5[row + col * 5] = s;
            }
        }
        my_getrs_5_by_5(&a5, 5, &ipiv5, &mut b5_5, 5).expect("getrs_5x5");
        for col in 0..5 {
            for row in 0..5 {
                assert!(
                    (b5_5[row + col * 5] - x5[row] * (col as f64 + 1.0)).abs()
                        < 1e-12
                );
            }
        }

        // Row permutation 32+ columns smoke for my_laswp + laswp_4_by_{1,4} + laswp_5_by_{1,5}
        let mut wide = vec![0.0; 4 * 35];
        for col in 0..35 {
            for row in 0..4 {
                wide[row + col * 4] = (row + 1) as f64 + 0.01 * col as f64;
            }
        }
        my_laswp(35, &mut wide, 4, 1, 2, &[2, 2], 1).expect("my_laswp");
        assert_eq!(wide[0], 2.0);
        assert_eq!(wide[1], 1.0);
        let mut c41 = [1.0, 2.0, 3.0, 4.0];
        my_laswp_4_by_1(&mut c41, 4, &[4, 2, 3, 4]).expect("laswp_4x1");
        assert_eq!(c41, [4.0, 2.0, 3.0, 1.0]);
        let mut c51 = [1.0, 2.0, 3.0, 4.0, 5.0];
        my_laswp_5_by_1(&mut c51, 5, &[5, 2, 3, 4, 5]).expect("laswp_5x1");
        assert_eq!(c51, [5.0, 2.0, 3.0, 4.0, 1.0]);
        assert!(my_laswp(4, &mut wide, 4, 0, 2, &[1, 2], 1).is_err());
        assert!(my_laswp(4, &mut wide, 4, 2, 1, &[1, 2], 1).is_ok());

        // Short a.len() when lda > 4/5 must return Err instead of panicking in maxloc_abs_col
        let mut short4 = vec![1.0; 3 * 5 + 4];
        assert!(matches!(
            my_getf2_4_by_4(&mut short4, 5, &mut [0; 4], f64::MIN_POSITIVE),
            Err(MtxError::DimensionMismatch(_))
        ));
        let mut short5 = vec![1.0; 4 * 6 + 5];
        assert!(matches!(
            my_getf2_5_by_5(&mut short5, 6, &mut [0; 5], f64::MIN_POSITIVE),
            Err(MtxError::DimensionMismatch(_))
        ));

        // Leading NaN is skipped in maxloc_abs_col; all-NaN picks start_row
        let mut nan4 = [
            f64::NAN,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            2.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        let mut ip_nan4 = [0_i32; 4];
        assert_eq!(
            my_getf2_4_by_4(&mut nan4, 4, &mut ip_nan4, f64::MIN_POSITIVE)
                .expect("nan4"),
            0
        );
        assert_eq!(ip_nan4, [2, 3, 4, 4]);

        let mut all_nan4 = [f64::NAN; 16];
        let mut ip_all_nan4 = [0_i32; 4];
        let _ = my_getf2_4_by_4(
            &mut all_nan4,
            4,
            &mut ip_all_nan4,
            f64::MIN_POSITIVE,
        )
        .expect("all_nan4");
        assert_eq!(ip_all_nan4[0], 1);
        let _ = &mut x4;
    }
}
