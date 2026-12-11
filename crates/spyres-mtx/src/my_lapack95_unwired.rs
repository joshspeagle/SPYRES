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

use crate::MtxError;
use spyres_math::{f_div_mesa, f_mul_mesa, f_sub_mesa};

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
