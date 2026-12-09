// SPDX-License-Identifier: GPL-3.0-or-later
//! Condition-number estimates `mtx_rcond` and `mtx_rcond_banded`
//! (`mtx/public/mtx_rcond.dek`), calling the Reference LAPACK
//! transcriptions `DLANGE`/`DGETRF`/`DGECON` and
//! `DLANGB`/`DGBTRF`/`DGBCON` in upstream's order.

use crate::band_lapack::{dgbcon, dgbtrf_col_major, dlangb};
use crate::lapack::aux::dlange;
use crate::lapack::lsame;
use crate::lapack::lu::{dgecon, dgetrf};
use crate::MtxError;

/// First character of a Fortran `character(len=*)` argument as `LSAME`
/// reads it; a zero-length string has no `trans(1:1)` (undefined, `#169`).
fn first_char(trans: &str) -> Result<u8, MtxError> {
    trans
        .as_bytes()
        .first()
        .copied()
        .ok_or(MtxError::InvalidParameter(
            "mtx_rcond: LSAME reads trans(1:1) of an empty string (#169)",
        ))
}

/// `mtx_rcond(trans, n, ldA, A, ipiv, rcond, work, iwork, info)`
/// (`mtx/public/mtx_rcond.dek:2-28`).
///
/// `norm = '1'` when `LSAME(trans, 'N')`, else `'i'` (`:16-21`);
/// `Anorm = DLANGE(norm, n, n, A, ldA, work)` (`:22`); `DGETRF` overwrites
/// `A` with its LU factors and `ipiv` (1-based) (`:24`); on `info /= 0` the
/// routine returns with `rcond` not assigned (`:25`), so `rcond` is left as
/// the caller passed it; otherwise `DGECON(norm, ...)` sets `rcond` and
/// `info` (`:26`). `A` is column-major `A(ldA, n)`.
///
/// Returns `info`.
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] for an empty `trans` or when a LAPACK
/// routine reports an illegal argument (upstream's `XERBLA` stop), and
/// [`MtxError::DimensionMismatch`] for short buffers.
pub fn mtx_rcond(
    trans: &str,
    n: usize,
    lda: usize,
    a: &mut [f64],
    ipiv: &mut [usize],
    rcond: &mut f64,
) -> Result<i32, MtxError> {
    let t = first_char(trans)?;
    if n > 0 && (lda < n || a.len() < lda * (n - 1) + n || ipiv.len() < n) {
        return Err(MtxError::DimensionMismatch("mtx_rcond A or ipiv"));
    }
    // mtx/public/mtx_rcond.dek:15-21
    let notran = lsame(t, b'N');
    let norm = if notran { b'1' } else { b'i' };
    // mtx/public/mtx_rcond.dek:22
    let anorm = dlange(norm, n, n, a, lda)?;
    // mtx/public/mtx_rcond.dek:23-25
    let info = dgetrf(n, n, a, lda, ipiv)?;
    if info != 0 {
        return Ok(to_i32(info));
    }
    // mtx/public/mtx_rcond.dek:26
    let (rc, info) = dgecon(norm, n, a, lda, anorm)?;
    *rcond = rc;
    Ok(info)
}

/// `mtx_rcond_banded(trans, m, n, KU, KL, AB, ldAB, ipiv, rcond, work,
/// iwork, info)` (`mtx/public/mtx_rcond.dek:32-62`).
///
/// `norm = '1'` when `LSAME(trans, 'n')`, else `'i'` (`:51-56`);
/// `anorm = DLANGB(norm, n, kl, ku, AB, ldAB, work)` (`:57`) reads `AB` in
/// `DLANGB`'s `AB(ku+1+i-j, j)` layout although `AB` is in `DGBTRF`'s
/// `AB(kl+ku+1+i-j, j)` layout, so for `kl > 0` the norm is taken over the
/// rows shifted up by `kl`; this is reproduced. `DGBTRF(m, n, ...)`
/// factors `AB` in place (`:59`); on `info /= 0` the routine returns with
/// `rcond` not assigned (`:60`); otherwise `DGBCON` sets `rcond` (`:61`).
/// `ipiv` is 1-based.
///
/// Returns `info`.
///
/// # Errors
///
/// As [`mtx_rcond`].
pub fn mtx_rcond_banded(
    trans: &str,
    m: usize,
    n: usize,
    ku: usize,
    kl: usize,
    ab: &mut [f64],
    ldab: usize,
    ipiv: &mut [usize],
    rcond: &mut f64,
) -> Result<i32, MtxError> {
    let t = first_char(trans)?;
    if n > 0 && ab.len() < ldab * n {
        return Err(MtxError::DimensionMismatch("mtx_rcond_banded AB"));
    }
    if ipiv.len() < m.min(n) {
        return Err(MtxError::DimensionMismatch("mtx_rcond_banded ipiv"));
    }
    // mtx/public/mtx_rcond.dek:51-56
    let notran = lsame(t, b'n');
    let norm = if notran { b'1' } else { b'i' };
    // mtx/public/mtx_rcond.dek:57 (work(3*n))
    let mut work = vec![0.0_f64; 3 * n];
    let anorm = dlangb(norm, n, kl, ku, ab, ldab, &mut work)?;
    // mtx/public/mtx_rcond.dek:58-60
    let info = dgbtrf_col_major(m, n, kl, ku, ab, ldab, ipiv)?;
    if info != 0 {
        return Ok(to_i32(info));
    }
    // mtx/public/mtx_rcond.dek:61
    *rcond = dgbcon(norm, n, kl, ku, ab, ldab, ipiv, anorm)?;
    Ok(0)
}

fn to_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}
