//! Unwired small-system LU, no-pivot LU, row swap, and Householder QR solvers
//! (`mtx`).
//!
//! Matches the 10 previously unmapped routines from
//! `mtx/public/mtx_solve_routines.inc` in Fortran column-major storage
//! (`a[(i - 1) + (j - 1) * lda]`):
//! - [`my_getf2_n4`] (`mtx/public/mtx_solve_routines.inc:50-91`)
//! - [`my_getf2_n5`] (`mtx/public/mtx_solve_routines.inc:94-135`)
//! - [`my_laswp`] (`mtx/public/mtx_solve_routines.inc:173-206`)
//! - [`my_getrs1_n4`] (`mtx/public/mtx_solve_routines.inc:243-275`)
//! - [`my_getrs1_n5`] (`mtx/public/mtx_solve_routines.inc:278-310`)
//! - [`my_getf2_no_pivot`] (`mtx/public/mtx_solve_routines.inc:523-551`)
//! - [`my_getrs_no_pivot`] (`mtx/public/mtx_solve_routines.inc:554-581`)
//! - [`my_getrs1_no_pivot`] (`mtx/public/mtx_solve_routines.inc:584-607`)
//! - [`qrdcmp`] (`mtx/public/mtx_solve_routines.inc:611-663`)
//! - [`qrsolv`] (`mtx/public/mtx_solve_routines.inc:666-693`)

// Updates are written `a = a - b*c` as in the Fortran.
#![allow(clippy::assign_op_pattern)]

use crate::my_lapack95_unwired::maxloc_abs_col;
use crate::MtxError;
use spyres_autodiff::f_max_mesa;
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
    if cols > 0 && rows > 0 && len < (cols - 1) * ld + rows {
        return Err(MtxError::DimensionMismatch(label));
    }
    Ok(())
}

fn my_getf2_fixed_inc<const N: usize>(
    a: &mut [f64],
    ipiv: &mut [i32],
) -> Result<i32, MtxError> {
    if a.len() < N * N || ipiv.len() < N {
        return Err(MtxError::DimensionMismatch(
            "my_getf2 fixed-size matrix or ipiv buffer too small",
        ));
    }
    let mut info = 0_i32;
    for j in 1..=N {
        // Reproduces upstream info = 0 reset inside the column loop (#1227, #1342).
        info = 0;
        let jp = maxloc_abs_col(a, N, j, N, j);
        ipiv[j - 1] = i32::try_from(jp).map_err(|_| {
            MtxError::InvalidParameter("pivot index exceeds i32 range")
        })?;
        if a[col_idx(jp, j, N)] != 0.0 {
            if jp != j {
                for i in 1..=N {
                    a.swap(col_idx(j, i, N), col_idx(jp, i, N));
                }
            }
            if j < N {
                let da = 1.0 / a[col_idx(j, j, N)];
                for i in 1..=(N - j) {
                    a[col_idx(j + i, j, N)] =
                        f_mul_mesa(a[col_idx(j + i, j, N)], da);
                }
            }
        } else if info == 0 {
            info = i32::try_from(j).map_err(|_| {
                MtxError::InvalidParameter("pivot info exceeds i32 range")
            })?;
        }
        if j < N {
            for jj in (j + 1)..=N {
                let u_j_jj = a[col_idx(j, jj, N)];
                for i in (j + 1)..=N {
                    a[col_idx(i, jj, N)] = f_sub_mesa(
                        a[col_idx(i, jj, N)],
                        f_mul_mesa(a[col_idx(i, j, N)], u_j_jj),
                    );
                }
            }
        }
    }
    Ok(info)
}

fn my_getrs1_fixed_inc<const N: usize>(
    a: &[f64],
    ipiv: &[i32],
    b: &mut [f64],
) -> Result<(), MtxError> {
    if a.len() < N * N || ipiv.len() < N || b.len() < N {
        return Err(MtxError::DimensionMismatch(
            "my_getrs1 fixed-size buffers too small",
        ));
    }
    for &p in &ipiv[..N] {
        let Ok(pu) = usize::try_from(p) else {
            return Err(MtxError::InvalidParameter(
                "my_getrs1 pivot index out of bounds (#1342, #169)",
            ));
        };
        if pu == 0 || pu > N {
            return Err(MtxError::InvalidParameter(
                "my_getrs1 pivot index out of bounds (#1342, #169)",
            ));
        }
    }
    for i in 1..=N {
        let ip = usize::try_from(ipiv[i - 1]).map_err(|_| {
            MtxError::InvalidParameter(
                "my_getrs1 pivot index out of bounds (#1342, #169)",
            )
        })?;
        b.swap(i - 1, ip - 1);
    }
    for k in 1..=N {
        let bk = b[k - 1];
        if bk != 0.0 {
            for i in (k + 1)..=N {
                b[i - 1] =
                    f_sub_mesa(b[i - 1], f_mul_mesa(a[col_idx(i, k, N)], bk));
            }
        }
    }
    for k in (1..=N).rev() {
        if b[k - 1] != 0.0 {
            let xk = f_div_mesa(b[k - 1], a[col_idx(k, k, N)]);
            b[k - 1] = xk;
            for i in 1..k {
                b[i - 1] =
                    f_sub_mesa(b[i - 1], f_mul_mesa(a[col_idx(i, k, N)], xk));
            }
        }
    }
    Ok(())
}

/// Computes 4x4 column-major LU factorization matching `my_getf2_n4`
/// (`mtx/public/mtx_solve_routines.inc:50-91`).
///
/// Reproduces `info = 0` inside the column loop (`#1227`, `#1342`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `a.len() < 16` or
/// `ipiv.len() < 4`.
pub fn my_getf2_n4(a: &mut [f64], ipiv: &mut [i32]) -> Result<i32, MtxError> {
    my_getf2_fixed_inc::<4>(a, ipiv)
}

/// Computes 5x5 column-major LU factorization matching `my_getf2_n5`
/// (`mtx/public/mtx_solve_routines.inc:94-135`).
///
/// Reproduces `info = 0` inside the column loop (`#1227`, `#1342`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `a.len() < 25` or
/// `ipiv.len() < 5`.
pub fn my_getf2_n5(a: &mut [f64], ipiv: &mut [i32]) -> Result<i32, MtxError> {
    my_getf2_fixed_inc::<5>(a, ipiv)
}

/// Applies row interchanges `k1..=k2` (1-based) to column-major matrix `a`,
/// matching `my_laswp` (`mtx/public/mtx_solve_routines.inc:173-206`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// if `lda`, `a`, or `ipiv` bounds are violated (`#1342`, `#169`).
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

    for (iu, ip) in pairs {
        if ip != iu {
            for k in 1..=n {
                a.swap(col_idx(iu, k, lda), col_idx(ip, k, lda));
            }
        }
    }
    Ok(())
}

/// Solves a factored 4x4 system for a single RHS vector `b`, matching
/// `my_getrs1_n4` (`mtx/public/mtx_solve_routines.inc:243-275`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// if `a`, `ipiv`, or `b` sizes or pivot bounds are invalid (`#1342`, `#169`).
pub fn my_getrs1_n4(
    a: &[f64],
    ipiv: &[i32],
    b: &mut [f64],
) -> Result<(), MtxError> {
    my_getrs1_fixed_inc::<4>(a, ipiv, b)
}

/// Solves a factored 5x5 system for a single RHS vector `b`, matching
/// `my_getrs1_n5` (`mtx/public/mtx_solve_routines.inc:278-310`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// if `a`, `ipiv`, or `b` sizes or pivot bounds are invalid (`#1342`, `#169`).
pub fn my_getrs1_n5(
    a: &[f64],
    ipiv: &[i32],
    b: &mut [f64],
) -> Result<(), MtxError> {
    my_getrs1_fixed_inc::<5>(a, ipiv, b)
}

/// Computes an unpivoted `m x m` column-major LU factorization matching
/// `my_getf2_no_pivot` (`mtx/public/mtx_solve_routines.inc:523-551`).
///
/// Reproduces `info = 0` inside the column loop (`#1227`, `#1342`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// if `lda < m` or `a` is shorter than `m * lda`.
pub fn my_getf2_no_pivot(
    m: usize,
    a: &mut [f64],
    lda: usize,
) -> Result<i32, MtxError> {
    if m == 0 {
        return Ok(0);
    }
    check_col_major(m, m, lda, a.len(), "my_getf2_no_pivot matrix A")?;
    let mut info = 0_i32;
    for j in 1..=m {
        info = 0;
        let piv = a[col_idx(j, j, lda)];
        if piv != 0.0 {
            if j < m {
                let da = 1.0 / piv;
                for i in 1..=(m - j) {
                    a[col_idx(j + i, j, lda)] =
                        f_mul_mesa(a[col_idx(j + i, j, lda)], da);
                }
            }
        } else if info == 0 {
            info = i32::try_from(j).map_err(|_| {
                MtxError::InvalidParameter("pivot info exceeds i32 range")
            })?;
        }
        if j < m {
            for jj in (j + 1)..=m {
                let u_j_jj = a[col_idx(j, jj, lda)];
                for i in (j + 1)..=m {
                    a[col_idx(i, jj, lda)] = f_sub_mesa(
                        a[col_idx(i, jj, lda)],
                        f_mul_mesa(a[col_idx(i, j, lda)], u_j_jj),
                    );
                }
            }
        }
    }
    Ok(info)
}

/// Solves a system using unpivoted LU factors across `nrhs` right-hand sides,
/// matching `my_getrs_no_pivot` (`mtx/public/mtx_solve_routines.inc:554-581`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// if `a` or `b` dimensions do not match `(lda, n)` and `(ldb, nrhs)`.
pub fn my_getrs_no_pivot(
    n: usize,
    nrhs: usize,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) -> Result<(), MtxError> {
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    check_col_major(n, n, lda, a.len(), "my_getrs_no_pivot matrix A")?;
    check_col_major(n, nrhs, ldb, b.len(), "my_getrs_no_pivot matrix B")?;
    for j in 1..=nrhs {
        for k in 1..=n {
            let bkj = b[col_idx(k, j, ldb)];
            if bkj != 0.0 {
                for i in (k + 1)..=n {
                    b[col_idx(i, j, ldb)] = f_sub_mesa(
                        b[col_idx(i, j, ldb)],
                        f_mul_mesa(a[col_idx(i, k, lda)], bkj),
                    );
                }
            }
        }
    }
    for j in 1..=nrhs {
        for k in (1..=n).rev() {
            if b[col_idx(k, j, ldb)] != 0.0 {
                let xkj =
                    f_div_mesa(b[col_idx(k, j, ldb)], a[col_idx(k, k, lda)]);
                b[col_idx(k, j, ldb)] = xkj;
                for i in 1..k {
                    b[col_idx(i, j, ldb)] = f_sub_mesa(
                        b[col_idx(i, j, ldb)],
                        f_mul_mesa(a[col_idx(i, k, lda)], xkj),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Solves a system using unpivoted LU factors for a single RHS vector `b`,
/// matching `my_getrs1_no_pivot` (`mtx/public/mtx_solve_routines.inc:584-607`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// if `a` or `b` dimensions are insufficient for `n` and `lda`.
pub fn my_getrs1_no_pivot(
    n: usize,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) -> Result<(), MtxError> {
    if n == 0 {
        return Ok(());
    }
    check_col_major(n, n, lda, a.len(), "my_getrs1_no_pivot matrix A")?;
    if ldb < n || b.len() < n {
        return Err(MtxError::DimensionMismatch(
            "my_getrs1_no_pivot b length or ldb < n",
        ));
    }
    for k in 1..=n {
        let bk = b[k - 1];
        if bk != 0.0 {
            for i in (k + 1)..=n {
                b[i - 1] =
                    f_sub_mesa(b[i - 1], f_mul_mesa(a[col_idx(i, k, lda)], bk));
            }
        }
    }
    for k in (1..=n).rev() {
        if b[k - 1] != 0.0 {
            let xk = f_div_mesa(b[k - 1], a[col_idx(k, k, lda)]);
            b[k - 1] = xk;
            for i in 1..k {
                b[i - 1] =
                    f_sub_mesa(b[i - 1], f_mul_mesa(a[col_idx(i, k, lda)], xk));
            }
        }
    }
    Ok(())
}

/// Computes an in-place column-major Householder QR decomposition of `a(n, n)`,
/// matching `qrdcmp` (`mtx/public/mtx_solve_routines.inc:611-663`).
///
/// Returns `true` when singularity is encountered during decomposition.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `n == 0` or
/// [`MtxError::DimensionMismatch`] if `a.len() < n * n`, `c.len() < n`, or
/// `d.len() < n`.
pub fn qrdcmp(
    a: &mut [f64],
    n: usize,
    c: &mut [f64],
    d: &mut [f64],
) -> Result<bool, MtxError> {
    if n == 0 {
        return Err(MtxError::InvalidParameter("qrdcmp n must be >= 1"));
    }
    if a.len() < n * n || c.len() < n || d.len() < n {
        return Err(MtxError::DimensionMismatch(
            "qrdcmp buffer lengths must be at least n * n, n, n",
        ));
    }
    let mut sing = false;
    for k in 1..n {
        let mut scale = 0.0_f64;
        for i in k..=n {
            scale = f_max_mesa(scale, a[col_idx(i, k, n)].abs());
        }
        if scale == 0.0 {
            sing = true;
            c[k - 1] = 0.0;
            d[k - 1] = 0.0;
        } else {
            let dum = f_div_mesa(1.0, scale);
            for i in k..=n {
                let idx = col_idx(i, k, n);
                a[idx] = f_mul_mesa(a[idx], dum);
            }
            let mut sum = 0.0_f64;
            for i in k..=n {
                let val = a[col_idx(i, k, n)];
                sum = f_add_mesa(sum, f_mul_mesa(val, val));
            }
            // `libnet.a:net_burn_support.o:0x5a0..0x6e3` clears sign bit when
            // `a(k,k) == 0.0` (including `-0.0` via `ucomisd`), else copies sign.
            let a_kk = a[col_idx(k, k, n)];
            let sq = spyres_math::f_sqrt_mesa(sum);
            let sigma = if a_kk == 0.0 {
                sq.abs()
            } else {
                sq.copysign(a_kk)
            };
            let new_akk = f_add_mesa(a_kk, sigma);
            a[col_idx(k, k, n)] = new_akk;
            // `net_burn_support.o:0x5c4..0x5d8` computes `mulsd %xmm6, %xmm1`
            // (`scale * sigma`) then `xorpd` sign flip (`#1528`, aarch64-safe).
            c[k - 1] = f_mul_mesa(new_akk, sigma);
            d[k - 1] = f64::from_bits(
                f_mul_mesa(scale, sigma).to_bits() ^ (1_u64 << 63),
            );
            for j in (k + 1)..=n {
                let mut proj = 0.0_f64;
                for i in k..=n {
                    proj = f_add_mesa(
                        proj,
                        f_mul_mesa(a[col_idx(i, k, n)], a[col_idx(i, j, n)]),
                    );
                }
                let tau = f_div_mesa(proj, c[k - 1]);
                for i in k..=n {
                    let house = a[col_idx(i, k, n)];
                    let idx_ij = col_idx(i, j, n);
                    a[idx_ij] = f_sub_mesa(a[idx_ij], f_mul_mesa(house, tau));
                }
            }
        }
    }
    d[n - 1] = a[col_idx(n, n, n)];
    if d[n - 1] == 0.0 {
        sing = true;
    }
    Ok(sing)
}

/// Solves `A * x = b` given Householder QR factors `(a, c, d)` from [`qrdcmp`],
/// matching `qrsolv` (`mtx/public/mtx_solve_routines.inc:666-693`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `n == 0` or
/// [`MtxError::DimensionMismatch`] if `a`, `c`, `d`, or `b` are smaller than
/// `n * n` and `n`.
pub fn qrsolv(
    a: &[f64],
    n: usize,
    c: &[f64],
    d: &[f64],
    b: &mut [f64],
) -> Result<(), MtxError> {
    if n == 0 {
        return Err(MtxError::InvalidParameter("qrsolv n must be >= 1"));
    }
    if a.len() < n * n || c.len() < n || d.len() < n || b.len() < n {
        return Err(MtxError::DimensionMismatch(
            "qrsolv buffer lengths must be at least n * n and n",
        ));
    }
    for j in 1..n {
        let mut sum = 0.0_f64;
        for i in j..=n {
            sum = f_add_mesa(sum, f_mul_mesa(a[col_idx(i, j, n)], b[i - 1]));
        }
        let tau = f_div_mesa(sum, c[j - 1]);
        for i in j..=n {
            b[i - 1] =
                f_sub_mesa(b[i - 1], f_mul_mesa(a[col_idx(i, j, n)], tau));
        }
    }
    b[n - 1] = f_div_mesa(b[n - 1], d[n - 1]);
    for i in (1..n).rev() {
        let mut sum = 0.0_f64;
        for j in (i + 1)..=n {
            sum = f_add_mesa(sum, f_mul_mesa(a[col_idx(i, j, n)], b[j - 1]));
        }
        b[i - 1] = f_div_mesa(f_sub_mesa(b[i - 1], sum), d[i - 1]);
    }
    Ok(())
}

/// `my_getf2(m, a, lda, ipiv, info)` of `mtx/public/mtx_solve_routines.inc:3-47`
/// (the include copy, without `sfmin` and without the 4x4/5x5 dispatch of
/// `mtx/private/my_lapack95.f90`).
///
/// Per column `j`: `info = 0` (`:13`, reset every column, `#1227`), pivot
/// `jp = j - 1 + maxloc(abs(a(j:lda, j)))` (`:14`), whole-row swap
/// (`:17-23`), unconditional scaling by `da = one/a(j,j)` (`:25-30`),
/// `info = j` on a zero pivot (`:32-33`), then `aj = a(:,j)` and the rank-1
/// update `a(i,jj) - aj(i)*a(j,jj)` (`:35-44`). `info` is left untouched
/// when `m == 0`.
///
/// `a` is column-major with first extent `lda`. The copy `aj = a(:,j)` into
/// the automatic array `aj(m)` (`:7,36`) is a non-conforming assignment
/// unless the first extent equals `m`, so `lda != m` returns an explicit
/// error (undefined upstream, `#169`).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] when `lda != m`;
/// [`MtxError::DimensionMismatch`] for short buffers.
pub fn my_getf2(
    m: usize,
    a: &mut [f64],
    lda: usize,
    ipiv: &mut [i32],
    info: &mut i32,
) -> Result<(), MtxError> {
    if m == 0 {
        return Ok(());
    }
    if lda != m {
        return Err(MtxError::InvalidParameter(
            "inc my_getf2: aj(m) = a(:,j) is non-conforming unless the \
             first extent is m (mtx_solve_routines.inc:7,36; #169)",
        ));
    }
    check_col_major(m, m, lda, a.len(), "inc my_getf2 matrix A")?;
    if ipiv.len() < m {
        return Err(MtxError::DimensionMismatch("inc my_getf2 ipiv"));
    }
    let mut aj = vec![0.0_f64; m];
    for j in 1..=m {
        *info = 0;
        let jp = maxloc_abs_col(a, lda, j, lda, j);
        ipiv[j - 1] = i32::try_from(jp).map_err(|_| {
            MtxError::InvalidParameter("pivot index exceeds i32 range")
        })?;
        if a[col_idx(jp, j, lda)] != 0.0 {
            if jp != j {
                for i in 1..=m {
                    a.swap(col_idx(j, i, lda), col_idx(jp, i, lda));
                }
            }
            if j < m {
                // `divsd (a(j,j)),%xmm2` with `one` as destination
                // (`my_getf2+0x69d` of the include compiled with MESA's
                // flags, #1491).
                let da = f_div_mesa(1.0, a[col_idx(j, j, lda)]);
                // The simd loop runs in pairs (`mulpd %xmm1,%xmm0`, `a` as
                // destination, `+0x709`), then an odd last element with
                // `da` as destination (`mulsd (a),%xmm2`, `+0x73b`).
                let n = m - j;
                for i in 1..=n {
                    let idx = col_idx(j + i, j, lda);
                    a[idx] = if n % 2 == 1 && i == n {
                        f_mul_mesa(da, a[idx])
                    } else {
                        f_mul_mesa(a[idx], da)
                    };
                }
            }
        } else if *info == 0 {
            *info = i32::try_from(j).map_err(|_| {
                MtxError::InvalidParameter("pivot info exceeds i32 range")
            })?;
        }
        if j < m {
            for i in 1..=m {
                aj[i - 1] = a[col_idx(i, j, lda)];
            }
            // Pairs: `mulpd %xmm2,%xmm1` with `aj(i)` as destination, then
            // `subpd` into `a(i,jj)` (`+0x4d1`); an odd last element uses
            // `mulsd (aj),%xmm5` with `ajjj` as destination (`+0x50c`),
            // then `subsd` into `a(i,jj)` (#1491).
            let n = m - j;
            for jj in (j + 1)..=m {
                let ajjj = a[col_idx(j, jj, lda)];
                for i in (j + 1)..=m {
                    let idx = col_idx(i, jj, lda);
                    let prod = if n % 2 == 1 && i == m {
                        f_mul_mesa(ajjj, aj[i - 1])
                    } else {
                        f_mul_mesa(aj[i - 1], ajjj)
                    };
                    a[idx] = f_sub_mesa(a[idx], prod);
                }
            }
        }
    }
    Ok(())
}

/// `b(k)*a(i,k)` in the simd update loops of the include `my_getrs` and
/// `my_getrs1` (`mtx_solve_routines.inc:152,164,227,236`). Compiled with
/// MESA's flags, the first element of each loop is peeled and computed by
/// `mulsd (a),%xmm0` with `b(k)` as destination; the remaining elements
/// (packed `mulpd %xmm2,%xmm1` and the odd last `mulsd (b),%xmm1`) take
/// `a(i,k)` as destination. The difference in order matters only for which
/// NaN payload survives (#1491).
#[inline]
fn getrs_update_product(first: bool, bk: f64, aik: f64) -> f64 {
    if first {
        f_mul_mesa(bk, aik)
    } else {
        f_mul_mesa(aik, bk)
    }
}

/// `my_getrs(n, nrhs, a, lda, ipiv, b, ldb, info)` of
/// `mtx/public/mtx_solve_routines.inc:138-170` (no fixed-size dispatch):
/// `info = 0`, [`my_laswp`]`(nrhs, b, ldb, 1, n, ipiv, 1)` (`:144`), then the
/// zero-skipping unit-lower (`:146-155`) and upper (`:157-167`) triangular
/// solves. `a` and `b` are column-major with first extents `lda`, `ldb`.
///
/// Returns `info` (always `0`).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] / [`MtxError::DimensionMismatch`] for
/// out-of-bounds pivots or arrays (`#169`).
pub fn my_getrs(
    n: usize,
    nrhs: usize,
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
    ldb: usize,
) -> Result<i32, MtxError> {
    check_col_major(n, n, lda, a.len(), "inc my_getrs matrix A")?;
    check_col_major(n, nrhs, ldb, b.len(), "inc my_getrs matrix B")?;
    my_laswp(nrhs, b, ldb, 1, n, ipiv, 1)?;
    for j in 1..=nrhs {
        for k in 1..=n {
            if b[col_idx(k, j, ldb)] != 0.0 {
                let bk = b[col_idx(k, j, ldb)];
                for i in (k + 1)..=n {
                    let idx = col_idx(i, j, ldb);
                    let prod = getrs_update_product(
                        i == k + 1,
                        bk,
                        a[col_idx(i, k, lda)],
                    );
                    b[idx] = f_sub_mesa(b[idx], prod);
                }
            }
        }
    }
    for j in 1..=nrhs {
        for k in (1..=n).rev() {
            let kj = col_idx(k, j, ldb);
            if b[kj] != 0.0 {
                // `divsd (a(k,k)),%xmm0` with `b(k,j)` as destination.
                b[kj] = f_div_mesa(b[kj], a[col_idx(k, k, lda)]);
                let bk = b[kj];
                for i in 1..k {
                    let idx = col_idx(i, j, ldb);
                    let prod =
                        getrs_update_product(i == 1, bk, a[col_idx(i, k, lda)]);
                    b[idx] = f_sub_mesa(b[idx], prod);
                }
            }
        }
    }
    Ok(0)
}

/// `my_getrs1(n, a, lda, ipiv, b, ldb, info)` of
/// `mtx/public/mtx_solve_routines.inc:209-240`: `info = 0`, the swaps
/// `b(i) <-> b(ipiv(i))` for `i = 1..n` (`:217-221`), then the zero-skipping
/// unit-lower (`:222-229`) and upper (`:230-238`) solves on the vector `b`.
/// `a` is column-major with first extent `lda`.
///
/// Returns `info` (always `0`).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] when a pivot lies outside `b`, or
/// [`MtxError::DimensionMismatch`] for short buffers (`#169`).
pub fn my_getrs1(
    n: usize,
    a: &[f64],
    lda: usize,
    ipiv: &[i32],
    b: &mut [f64],
) -> Result<i32, MtxError> {
    check_col_major(n, n, lda, a.len(), "inc my_getrs1 matrix A")?;
    if ipiv.len() < n || b.len() < n {
        return Err(MtxError::DimensionMismatch("inc my_getrs1 ipiv or b"));
    }
    for &p in &ipiv[..n] {
        match usize::try_from(p) {
            Ok(pu) if pu >= 1 && pu <= b.len() => {}
            _ => {
                return Err(MtxError::InvalidParameter(
                    "inc my_getrs1 pivot outside b (#169)",
                ))
            }
        }
    }
    for i in 1..=n {
        // temp = b(i); b(i) = b(ipiv(i)); b(ipiv(i)) = temp
        let ip = usize::try_from(ipiv[i - 1]).unwrap_or(1);
        b.swap(i - 1, ip - 1);
    }
    for k in 1..=n {
        if b[k - 1] != 0.0 {
            let bk = b[k - 1];
            for i in (k + 1)..=n {
                let prod =
                    getrs_update_product(i == k + 1, bk, a[col_idx(i, k, lda)]);
                b[i - 1] = f_sub_mesa(b[i - 1], prod);
            }
        }
    }
    for k in (1..=n).rev() {
        if b[k - 1] != 0.0 {
            b[k - 1] = f_div_mesa(b[k - 1], a[col_idx(k, k, lda)]);
            let bk = b[k - 1];
            for i in 1..k {
                let prod =
                    getrs_update_product(i == 1, bk, a[col_idx(i, k, lda)]);
                b[i - 1] = f_sub_mesa(b[i - 1], prod);
            }
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// x86 SSE2 default NaN that MESA 26.4.1 writes for an invalid operation;
    /// aarch64 hardware would produce `0x7FF8000000000000` (#1606).
    const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

    #[test]
    fn getrs1_no_pivot_zero_pivot_gives_x86_default_nan_bits() {
        // Column-major `a = [[1, 0], [0, 0]]`: `b(2) = 1/0 = Inf`, then
        // `b(1) = b(1) - b(2)*a(1,2) = 1 - Inf*0` is invalid.
        let a = [1.0, 0.0, 0.0, 0.0];
        let mut b = [1.0, 1.0];
        my_getrs1_no_pivot(2, &a, 2, &mut b, 2).expect("getrs1");
        assert_eq!(b[0].to_bits(), X86_DEFAULT_NAN);
        assert_eq!(b[1].to_bits(), f64::INFINITY.to_bits());
    }

    #[test]
    fn qrsolv_zero_diagonal_gives_x86_default_nan_bits() {
        // `d = [1, 0]`: `b(2) = 1/0 = Inf`, then `sum = a(1,2)*b(2) = 0*Inf`
        // is invalid (`mtx_solve_routines.inc:685-691`).
        let a = [0.0, 0.0, 0.0, 0.0];
        let c = [1.0, 1.0];
        let d = [1.0, 0.0];
        let mut b = [1.0, 1.0];
        qrsolv(&a, 2, &c, &d, &mut b).expect("qrsolv");
        assert_eq!(b[0].to_bits(), X86_DEFAULT_NAN);
        assert_eq!(b[1].to_bits(), f64::INFINITY.to_bits());
    }

    #[test]
    fn getf2_and_getrs1_n4_n5_smoke() {
        let mut a4 = [
            3.0, 1.0, 0.0, 2.0, // col 1
            1.0, 4.0, 1.0, 0.0, // col 2
            0.0, 2.0, 5.0, 1.0, // col 3
            1.0, 0.0, 1.0, 6.0, // col 4
        ];
        let a4_orig = a4;
        let mut ipiv4 = [0_i32; 4];
        assert_eq!(my_getf2_n4(&mut a4, &mut ipiv4).expect("n4"), 0);
        let x4 = [1.0, -1.0, 2.0, 0.5];
        let mut b4 = [0.0; 4];
        for r in 0..4 {
            for c in 0..4 {
                b4[r] += a4_orig[r + c * 4] * x4[c];
            }
        }
        my_getrs1_n4(&a4, &ipiv4, &mut b4).expect("rs1_n4");
        for i in 0..4 {
            assert!((b4[i] - x4[i]).abs() < 1e-13);
        }

        let mut a5 = [0.0; 25];
        for i in 0..5 {
            a5[i + i * 5] = 5.0;
            if i + 1 < 5 {
                a5[(i + 1) + i * 5] = 1.0;
                a5[i + (i + 1) * 5] = -1.0;
            }
        }
        let a5_orig = a5;
        let mut ipiv5 = [0_i32; 5];
        assert_eq!(my_getf2_n5(&mut a5, &mut ipiv5).expect("n5"), 0);
        let x5 = [2.0, 1.0, 0.0, -1.0, 3.0];
        let mut b5 = [0.0; 5];
        for r in 0..5 {
            for c in 0..5 {
                b5[r] += a5_orig[r + c * 5] * x5[c];
            }
        }
        my_getrs1_n5(&a5, &ipiv5, &mut b5).expect("rs1_n5");
        for i in 0..5 {
            assert!((b5[i] - x5[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn no_pivot_laswp_and_qr_smoke() {
        let mut a = [
            4.0, 2.0, 0.0, // col 1
            1.0, 5.0, 1.0, // col 2
            0.0, 1.0, 6.0, // col 3
        ];
        let a_orig = a;
        assert_eq!(my_getf2_no_pivot(3, &mut a, 3).expect("no_piv"), 0);
        let mut b1 = [
            4.0 * 1.0 + 1.0 * 2.0,
            2.0 * 1.0 + 5.0 * 2.0 + 1.0 * 3.0,
            1.0 * 2.0 + 6.0 * 3.0,
        ];
        my_getrs1_no_pivot(3, &a, 3, &mut b1, 3).expect("rs1_np");
        assert!((b1[0] - 1.0).abs() < 1e-13);
        assert!((b1[1] - 2.0).abs() < 1e-13);
        assert!((b1[2] - 3.0).abs() < 1e-13);

        let mut b2 = [
            b1[0] * 4.0 + b1[1] * 1.0,
            b1[0] * 2.0 + b1[1] * 5.0 + b1[2] * 1.0,
            b1[1] * 1.0 + b1[2] * 6.0,
            -b1[0] * 4.0 - b1[1] * 1.0,
            -b1[0] * 2.0 - b1[1] * 5.0 - b1[2] * 1.0,
            -b1[1] * 1.0 - b1[2] * 6.0,
        ];
        my_getrs_no_pivot(3, 2, &a, 3, &mut b2, 3).expect("rs_np");
        assert!((b2[0] - 1.0).abs() < 1e-13 && (b2[3] + 1.0).abs() < 1e-13);

        // QR smoke
        let mut qr_a = a_orig;
        let mut c = [0.0; 3];
        let mut d = [0.0; 3];
        assert!(!qrdcmp(&mut qr_a, 3, &mut c, &mut d).expect("qrdcmp"));
        let mut rhs = [6.0, 15.0, 20.0];
        qrsolv(&qr_a, 3, &c, &d, &mut rhs).expect("qrsolv");
        assert!((rhs[0] - 1.0).abs() < 1e-13);
        assert!((rhs[1] - 2.0).abs() < 1e-13);
        assert!((rhs[2] - 3.0).abs() < 1e-13);

        // my_laswp reverse stride smoke + k1 == 0 bounds guard
        let mut sw = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        my_laswp(2, &mut sw, 3, 1, 2, &[2, 3], 1).expect("laswp");
        assert_eq!(sw, [2.0, 3.0, 1.0, 20.0, 30.0, 10.0]);
        assert!(my_laswp(2, &mut sw, 3, 0, 2, &[1, 2], 1).is_err());
        assert!(my_laswp(2, &mut sw, 3, 2, 1, &[1, 2], 1).is_ok());

        // MAXLOC NaN skipping in my_getf2_n4: leading NaN is skipped in favor of finite 2.0
        let mut a_nan = [
            f64::NAN,
            2.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        let mut ip_nan = [0_i32; 4];
        assert_eq!(my_getf2_n4(&mut a_nan, &mut ip_nan).expect("nan_pivot"), 0);
        assert_eq!(ip_nan[0], 2);

        // qrdcmp f_max_mesa NaN parity: trailing NaN leaves scale = NaN while later non-NaN overwrites it
        let mut qr_mid_nan = [0.0, f64::NAN, 4.0, 1.0, 2.0, 3.0, 0.0, 1.0, 5.0];
        let mut cm = [0.0; 3];
        let mut dm = [0.0; 3];
        assert!(!qrdcmp(&mut qr_mid_nan, 3, &mut cm, &mut dm).expect("qr_mid"));
        assert_eq!(qr_mid_nan[2], 1.0);

        let mut qr_end_nan = [0.0, 0.0, f64::NAN, 1.0, 2.0, 3.0, 0.0, 1.0, 5.0];
        let mut ce = [0.0; 3];
        let mut de = [0.0; 3];
        assert!(!qrdcmp(&mut qr_end_nan, 3, &mut ce, &mut de).expect("qr_end"));
        assert!(ce[0].is_nan() && de[0].is_nan());
    }
}
