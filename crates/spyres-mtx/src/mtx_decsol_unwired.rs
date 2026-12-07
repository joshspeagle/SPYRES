//! Unwired `decsol` solver callbacks, workspace-size helpers, and 3-point
//! block-tridiagonal-to-banded Jacobian adapters (`mtx`).
//!
//! Covers all 14 remaining unmapped executable routines across four `.dek`
//! files:
//! - `mtx/public/mtx_dble_decsol.dek`: [`lapack_decsol`],
//!   [`lapack_work_sizes`], [`lapack_zwork_sizes`], [`lapack_decsolc`],
//!   [`lapack_decc`], [`lapack_decbc`], [`lapack_solc`], [`lapack_solbc`]
//! - `mtx/public/mtx_bcyclic_dble_decsol.dek`: [`bcyclic_dble_decsolblk`],
//!   [`bcyclic_dble_work_sizes`]
//! - `mtx/public/mtx_tridiag_decsol.dek`: [`tridiag_work_sizes`],
//!   [`tridiag_zwork_sizes`]
//! - `mtx/public/mtx_jac.dek`: [`copy_all_to_3point_jacobian`],
//!   [`copy_one_to_3point_jacobian`]

use crate::band::{dgbtrf, dgbtrs};
use crate::bcyclic::{bcyclic_factor, bcyclic_solve, BcyclicFactorization};
use crate::lapack::lu::{dgetrf, dgetrs};
use crate::zlapack_unwired::{zgbtrf, zgbtrs, zgetrf, zgetrs, Cplx};
use crate::MtxError;

#[inline]
const fn col_idx(row_1based: usize, col_1based: usize, ld: usize) -> usize {
    (row_1based - 1) + (col_1based - 1) * ld
}

fn to_i32(val: usize) -> Result<i32, MtxError> {
    i32::try_from(val)
        .map_err(|_| MtxError::InvalidParameter("integer value exceeds i32"))
}

fn col_to_row_major(rows: usize, cols: usize, col_maj: &[f64]) -> Vec<f64> {
    let mut row_maj = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            row_maj[i * cols + j] = col_maj[j * rows + i];
        }
    }
    row_maj
}

fn row_to_col_major(
    rows: usize,
    cols: usize,
    row_maj: &[f64],
    col_maj: &mut [f64],
) {
    for i in 0..rows {
        for j in 0..cols {
            col_maj[j * rows + i] = row_maj[i * cols + j];
        }
    }
}

/// Real dense/banded `decsol` dispatcher (`lapack_decsol`,
/// `mtx/public/mtx_dble_decsol.dek:2-38`).
///
/// Operates on column-major `a(ndim, n)` with 1-based pivot array `ip(n)`:
/// - `iop == 0`: factor (`ml == n` calls dense `dgetrf`; `ml < n` calls banded
///   `dgbtrf`).
/// - `iop == 1`: solve (`ml == n` calls dense `dgetrs`; `ml < n` calls banded
///   `dgbtrs`).
/// - `iop == 2`: no-op deallocate.
/// - any other `iop`: returns `Ok(-1)`.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`], [`MtxError::InvalidParameter`], or
/// propagates solver errors (returning a 1-based singular pivot code when LU
/// hits an exact zero pivot).
pub fn lapack_decsol(
    iop: i32,
    n: usize,
    ndim: usize,
    a: &mut [f64],
    ml: usize,
    mu: usize,
    b: &mut [f64],
    ip: &mut [usize],
) -> Result<i32, MtxError> {
    if a.len() < ndim * n || ip.len() < n {
        return Err(MtxError::DimensionMismatch(
            "lapack_decsol a or ip buffer too small",
        ));
    }
    if iop == 0 {
        if ml == n {
            if ndim < n.max(1) {
                return Err(MtxError::InvalidParameter(
                    "lapack_decsol dense ndim < n",
                ));
            }
            let info = dgetrf(n, n, a, ndim, ip).map_err(|e| {
                MtxError::InvalidParameter(match e {
                    crate::lapack::LapackError::IllegalArgument { .. } => {
                        "lapack_decsol illegal dgetrf argument"
                    }
                    crate::lapack::LapackError::UnportedPath { .. } => {
                        "lapack_decsol blocked dgetrf unported for n > 64"
                    }
                })
            })?;
            to_i32(info)
        } else {
            let mut ab_rm = col_to_row_major(ndim, n, &a[..ndim * n]);
            let mut ip0 = vec![0_usize; n];
            let res = dgbtrf(n, ml, mu, &mut ab_rm, ndim, &mut ip0);
            row_to_col_major(ndim, n, &ab_rm, &mut a[..ndim * n]);
            for k in 0..n {
                ip[k] = ip0[k] + 1;
            }
            match res {
                Ok(()) => Ok(0),
                Err(MtxError::SingularMatrix(k)) => to_i32(k + 1),
                Err(other) => Err(other),
            }
        }
    } else if iop == 1 {
        if b.len() < n {
            return Err(MtxError::DimensionMismatch(
                "lapack_decsol b buffer length < n",
            ));
        }
        if ml == n {
            if ndim < n.max(1) {
                return Err(MtxError::InvalidParameter(
                    "lapack_decsol dense ndim < n",
                ));
            }
            dgetrs(b'N', n, 1, a, ndim, ip, b, n.max(1)).map_err(|_| {
                MtxError::InvalidParameter("lapack_decsol illegal dgetrs arg")
            })?;
            Ok(0)
        } else {
            let ab_rm = col_to_row_major(ndim, n, &a[..ndim * n]);
            let mut ip0 = Vec::with_capacity(n);
            for &p in &ip[..n] {
                if p == 0 || p > n {
                    return Err(MtxError::InvalidParameter(
                        "lapack_decsol pivot index out of bounds",
                    ));
                }
                ip0.push(p - 1);
            }
            dgbtrs(n, ml, mu, &ab_rm, ndim, &ip0, &mut b[..n])?;
            Ok(0)
        }
    } else if iop == 2 {
        Ok(0)
    } else {
        Ok(-1)
    }
}

/// Returns `(lrd, lid) = (0, 0)` workspace sizes for [`lapack_decsol`], matching
/// `lapack_work_sizes` (`mtx/public/mtx_dble_decsol.dek:41-46`).
#[must_use]
pub const fn lapack_work_sizes(_n: i32) -> (i32, i32) {
    (0, 0)
}

/// Computes complex workspace sizes `(lcd, lrd, lid)` for [`lapack_decsolc`],
/// matching `lapack_zwork_sizes` (`mtx/public/mtx_dble_decsol.dek:52-64`).
#[must_use]
pub const fn lapack_zwork_sizes(n: i32, mu: i32, ml: i32) -> (i32, i32, i32) {
    let lda = if mu == n { n } else { 2 * ml + mu + 1 };
    let lid = 0;
    let lrd = 0;
    let lcd = lda * (n + 1) + n;
    (lcd, lrd, lid)
}

fn validate_complex_factor_buffers(
    n: usize,
    ndim: usize,
    ar: &[f64],
    ai: &[f64],
    ip: &[usize],
    lcd: usize,
    cpar_len: usize,
) -> Result<(), MtxError> {
    if ar.len() < ndim * n || ai.len() < ndim * n || ip.len() < n {
        return Err(MtxError::DimensionMismatch(
            "complex factor buffer ar/ai/ip too small",
        ));
    }
    let needed = n * ndim;
    if cpar_len < needed && lcd >= needed {
        return Err(MtxError::DimensionMismatch(
            "cpar_decsol slice shorter than lcd",
        ));
    }
    Ok(())
}

/// Factors a column-major complex dense matrix `(ar, ai)` of shape `(ndim, n)`
/// via `zgetrf`, matching `lapack_decc`
/// (`mtx/public/mtx_dble_decsol.dek:104-140`).
///
/// Validates `lcd >= n * ndim` before slicing `cpar_decsol`, returning
/// `Ok(-1)` when insufficient (`#1342`, `#169`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`]
/// on buffer size errors or illegal LAPACK dimensions.
pub fn lapack_decc(
    n: usize,
    ndim: usize,
    ar: &mut [f64],
    ai: &mut [f64],
    ip: &mut [usize],
    lcd: usize,
    cpar_decsol: &mut [Cplx],
) -> Result<i32, MtxError> {
    validate_complex_factor_buffers(
        n,
        ndim,
        ar,
        ai,
        ip,
        lcd,
        cpar_decsol.len(),
    )?;
    let needed = n * ndim;
    if needed > lcd || cpar_decsol.len() < needed {
        return Ok(-1);
    }
    for idx in 0..needed {
        cpar_decsol[idx] = Cplx::new(ar[idx], ai[idx]);
    }
    let info =
        zgetrf(n, n, &mut cpar_decsol[..needed], ndim, ip).map_err(|_| {
            MtxError::InvalidParameter("lapack_decc illegal zgetrf argument")
        })?;
    for idx in 0..needed {
        ar[idx] = cpar_decsol[idx].re;
        ai[idx] = cpar_decsol[idx].im;
    }
    to_i32(info)
}

/// Factors a column-major complex banded matrix `(ar, ai)` of shape `(ndim, n)`
/// with bandwidths `(ml, mu)` via `zgbtrf`, matching `lapack_decbc`
/// (`mtx/public/mtx_dble_decsol.dek:143-179`).
///
/// Validates `lcd >= n * ndim` before slicing `cpar_decsol` (`#1342`, `#169`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`]
/// on buffer size errors or illegal LAPACK dimensions.
pub fn lapack_decbc(
    n: usize,
    ndim: usize,
    ar: &mut [f64],
    ai: &mut [f64],
    ml: usize,
    mu: usize,
    ip: &mut [usize],
    lcd: usize,
    cpar_decsol: &mut [Cplx],
) -> Result<i32, MtxError> {
    validate_complex_factor_buffers(
        n,
        ndim,
        ar,
        ai,
        ip,
        lcd,
        cpar_decsol.len(),
    )?;
    let needed = n * ndim;
    if needed > lcd || cpar_decsol.len() < needed {
        return Ok(-1);
    }
    for idx in 0..needed {
        cpar_decsol[idx] = Cplx::new(ar[idx], ai[idx]);
    }
    let info = zgbtrf(n, n, ml, mu, &mut cpar_decsol[..needed], ndim, ip)
        .map_err(|_| {
            MtxError::InvalidParameter("lapack_decbc illegal zgbtrf argument")
        })?;
    for idx in 0..needed {
        ar[idx] = cpar_decsol[idx].re;
        ai[idx] = cpar_decsol[idx].im;
    }
    to_i32(info)
}

/// Solves a factored column-major complex dense system via `zgetrs`, matching
/// `lapack_solc` (`mtx/public/mtx_dble_decsol.dek:182-220`).
///
/// Validates `lcd >= n * (ndim + 1)` before slicing `cpar_decsol`
/// (`#1342`, `#169`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`]
/// on buffer size errors or illegal LAPACK arguments.
pub fn lapack_solc(
    n: usize,
    ndim: usize,
    ar: &[f64],
    ai: &[f64],
    br: &mut [f64],
    bi: &mut [f64],
    ip: &[usize],
    lcd: usize,
    cpar_decsol: &mut [Cplx],
) -> Result<i32, MtxError> {
    if ar.len() < ndim * n
        || ai.len() < ndim * n
        || br.len() < n
        || bi.len() < n
        || ip.len() < n
    {
        return Err(MtxError::DimensionMismatch(
            "lapack_solc ar/ai/br/bi/ip buffer too small",
        ));
    }
    let a_len = n * ndim;
    let total = a_len + n;
    if total > lcd || cpar_decsol.len() < total {
        return Ok(-1);
    }
    for idx in 0..a_len {
        cpar_decsol[idx] = Cplx::new(ar[idx], ai[idx]);
    }
    for j in 0..n {
        cpar_decsol[a_len + j] = Cplx::new(br[j], bi[j]);
    }
    let (a_ws, b_ws) = cpar_decsol[..total].split_at_mut(a_len);
    zgetrs(b'N', n, 1, a_ws, ndim, ip, b_ws, n.max(1)).map_err(|_| {
        MtxError::InvalidParameter("lapack_solc illegal zgetrs argument")
    })?;
    for j in 0..n {
        if ndim > 0 {
            br[j] = b_ws[j].re;
            bi[j] = b_ws[j].im;
        }
    }
    Ok(0)
}

/// Solves a factored column-major complex banded system via `zgbtrs`, matching
/// `lapack_solbc` (`mtx/public/mtx_dble_decsol.dek:223-262`).
///
/// Validates `lcd >= n * (ndim + 1)` before slicing `cpar_decsol`
/// (`#1342`, `#169`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`]
/// on buffer size errors or illegal LAPACK arguments.
pub fn lapack_solbc(
    n: usize,
    ndim: usize,
    ar: &[f64],
    ai: &[f64],
    ml: usize,
    mu: usize,
    br: &mut [f64],
    bi: &mut [f64],
    ip: &[usize],
    lcd: usize,
    cpar_decsol: &mut [Cplx],
) -> Result<i32, MtxError> {
    if ar.len() < ndim * n
        || ai.len() < ndim * n
        || br.len() < n
        || bi.len() < n
        || ip.len() < n
    {
        return Err(MtxError::DimensionMismatch(
            "lapack_solbc ar/ai/br/bi/ip buffer too small",
        ));
    }
    let a_len = n * ndim;
    let total = a_len + n;
    if total > lcd || cpar_decsol.len() < total {
        return Ok(-1);
    }
    for idx in 0..a_len {
        cpar_decsol[idx] = Cplx::new(ar[idx], ai[idx]);
    }
    for j in 0..n {
        cpar_decsol[a_len + j] = Cplx::new(br[j], bi[j]);
    }
    let (a_ws, b_ws) = cpar_decsol[..total].split_at_mut(a_len);
    zgbtrs(b'N', n, ml, mu, 1, a_ws, ndim, ip, b_ws, n.max(1)).map_err(
        |_| MtxError::InvalidParameter("lapack_solbc illegal zgbtrs argument"),
    )?;
    for j in 0..n {
        if ndim > 0 {
            br[j] = b_ws[j].re;
            bi[j] = b_ws[j].im;
        }
    }
    Ok(0)
}

/// Complex dense/banded `decsolc` dispatcher (`lapack_decsolc`,
/// `mtx/public/mtx_dble_decsol.dek:67-101`).
///
/// # Errors
///
/// Propagates errors from [`lapack_decc`], [`lapack_decbc`], [`lapack_solc`],
/// and [`lapack_solbc`].
pub fn lapack_decsolc(
    iop: i32,
    n: usize,
    ndim: usize,
    ar: &mut [f64],
    ai: &mut [f64],
    ml: usize,
    mu: usize,
    br: &mut [f64],
    bi: &mut [f64],
    ip: &mut [usize],
    lcd: usize,
    cpar_decsol: &mut [Cplx],
) -> Result<i32, MtxError> {
    if iop == 0 {
        if ml == n {
            lapack_decc(n, ndim, ar, ai, ip, lcd, cpar_decsol)
        } else {
            lapack_decbc(n, ndim, ar, ai, ml, mu, ip, lcd, cpar_decsol)
        }
    } else if iop == 1 {
        if ml == n {
            lapack_solc(n, ndim, ar, ai, br, bi, ip, lcd, cpar_decsol)
        } else {
            lapack_solbc(n, ndim, ar, ai, ml, mu, br, bi, ip, lcd, cpar_decsol)
        }
    } else if iop == 2 {
        Ok(0)
    } else {
        Ok(-1)
    }
}

/// Block-tridiagonal `bcyclic` solver callback adapter
/// (`bcyclic_dble_decsolblk`, `mtx/public/mtx_bcyclic_dble_decsol.dek:2-36`).
///
/// Delegates to [`crate::bcyclic::bcyclic_factor`] (`iop == 0`),
/// [`crate::bcyclic::bcyclic_solve`] (`iop == 1`), and drops `state` (`iop == 2`),
/// using `(nz, nvar, nvar)` row-major blocks. Returns `Ok(-1)` for invalid `iop`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `iop == 1` is called before
/// factorization (`state.is_none()`), or propagates `bcyclic` errors.
pub fn bcyclic_dble_decsolblk(
    iop: i32,
    state: &mut Option<BcyclicFactorization>,
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    brhs: &mut [f64],
) -> Result<i32, MtxError> {
    if iop == 0 {
        let fact = bcyclic_factor(nvar, nz, lblk, dblk, ublk, false)?;
        *state = Some(fact);
        Ok(0)
    } else if iop == 1 {
        let fact = state.as_ref().ok_or(MtxError::InvalidParameter(
            "bcyclic_dble_decsolblk solve called before factor",
        ))?;
        bcyclic_solve(fact, brhs, false)?;
        Ok(0)
    } else if iop == 2 {
        *state = None;
        Ok(0)
    } else {
        Ok(-1)
    }
}

/// Returns `(lrd, lid) = (0, 0)` workspace sizes for [`bcyclic_dble_decsolblk`],
/// matching `bcyclic_dble_work_sizes` (`mtx/public/mtx_bcyclic_dble_decsol.dek:39-44`).
#[must_use]
pub const fn bcyclic_dble_work_sizes(_nvar: i32, _nz: i32) -> (i32, i32) {
    (0, 0)
}

/// Returns `(lrd, lid) = (4 * n - 4, 0)` workspace sizes for a real
/// tridiagonal `decsol` solver, matching `tridiag_work_sizes`
/// (`mtx/public/mtx_tridiag_decsol.dek:2-7`).
#[must_use]
pub const fn tridiag_work_sizes(n: i32) -> (i32, i32) {
    let lid = 0;
    let lrd = 4 * n - 4;
    (lrd, lid)
}

/// Returns `(lcd, lrd, lid) = (5 * n - 4, 4 * n - 4, 0)` workspace sizes for a
/// complex tridiagonal `decsol` solver, matching `tridiag_zwork_sizes`
/// (`mtx/public/mtx_tridiag_decsol.dek:13-18`).
#[must_use]
pub const fn tridiag_zwork_sizes(n: i32) -> (i32, i32, i32) {
    let (lrd, lid) = tridiag_work_sizes(n);
    let lcd = 5 * n - 4;
    (lcd, lrd, lid)
}

/// Copies all equation rows `1..=nvar` from 3-point stencil block arrays
/// `(em1, e00, ep1)` of shape `(nvar, nvar, ne)` into column-major banded
/// Jacobian `a(ld_a, nvar * nz)`, matching `copy_all_to_3point_jacobian`
/// (`mtx/public/mtx_jac.dek:1-12`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::InvalidParameter`]
/// if buffers or band indices are out of range (`#1342`, `#169`).
pub fn copy_all_to_3point_jacobian(
    nvar: usize,
    nz: usize,
    ld_a: usize,
    a: &mut [f64],
    idiag: usize,
    ne: usize,
    em1: &[f64],
    e00: &[f64],
    ep1: &[f64],
) -> Result<(), MtxError> {
    if nvar == 0 || nz == 0 || nz > ne {
        return Err(MtxError::InvalidParameter(
            "copy_all_to_3point_jacobian requires nvar >= 1 and 1 <= nz <= ne",
        ));
    }
    let total_cols = nvar * nz;
    if a.len() < ld_a * total_cols {
        return Err(MtxError::DimensionMismatch(
            "copy_all_to_3point_jacobian matrix A too small",
        ));
    }
    a[..ld_a * total_cols].fill(0.0);
    for eqn in 1..=nvar {
        copy_one_to_3point_jacobian(
            nvar, nz, ld_a, a, idiag, eqn, ne, em1, e00, ep1,
        )?;
    }
    Ok(())
}

/// Copies equation `eqn` (`1..=nvar`) from `(em1, e00, ep1)` `(nvar, nvar, ne)`
/// into column-major banded Jacobian `a(ld_a, nvar * nz)`, matching
/// `copy_one_to_3point_jacobian` (`mtx/public/mtx_jac.dek:15-46`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`]
/// if `eqn`, `ii = eqn - var - nvar * dk + idiag`, `nz <= ne`, or slice
/// lengths are out of range (`#1342`, `#169`).
pub fn copy_one_to_3point_jacobian(
    nvar: usize,
    nz: usize,
    ld_a: usize,
    a: &mut [f64],
    idiag: usize,
    eqn: usize,
    ne: usize,
    em1: &[f64],
    e00: &[f64],
    ep1: &[f64],
) -> Result<(), MtxError> {
    if nvar == 0 || nz == 0 || nz > ne || eqn == 0 || eqn > nvar {
        return Err(MtxError::InvalidParameter(
            "invalid dimensions or eqn in copy_one_to_3point_jacobian",
        ));
    }
    let blk_sz = nvar * nvar;
    if a.len() < ld_a * nvar * nz
        || em1.len() < blk_sz * ne
        || e00.len() < blk_sz * ne
        || ep1.len() < blk_sz * ne
    {
        return Err(MtxError::DimensionMismatch(
            "copy_one_to_3point_jacobian buffer too small",
        ));
    }
    let blk_idx = |var: usize, k: usize| -> usize {
        (k - 1) * blk_sz + (var - 1) * nvar + (eqn - 1)
    };

    let eqn_i = isize::try_from(eqn)
        .map_err(|_| MtxError::InvalidParameter("eqn exceeds isize"))?;
    let nvar_i = isize::try_from(nvar)
        .map_err(|_| MtxError::InvalidParameter("nvar exceeds isize"))?;
    let idiag_i = isize::try_from(idiag)
        .map_err(|_| MtxError::InvalidParameter("idiag exceeds isize"))?;

    for dk in [-1_isize, 0, 1] {
        for var in 1..=nvar {
            let var_i = isize::try_from(var)
                .map_err(|_| MtxError::InvalidParameter("var exceeds isize"))?;
            let ii = eqn_i - var_i - nvar_i * dk + idiag_i;
            let Ok(ii_u) = usize::try_from(ii) else {
                return Err(MtxError::InvalidParameter(
                    "jacobian band row index out of 1..=ld_a (#1342, #169)",
                ));
            };
            if ii_u == 0 || ii_u > ld_a {
                return Err(MtxError::InvalidParameter(
                    "jacobian band row index out of 1..=ld_a (#1342, #169)",
                ));
            }
            let jj = var_i + nvar_i * (dk - 1);
            match dk {
                -1 => {
                    for k in 2..=nz {
                        let col = usize::try_from(
                            jj + isize::try_from(nvar * k).map_err(|_| {
                                MtxError::InvalidParameter("col exceeds isize")
                            })?,
                        )
                        .map_err(|_| {
                            MtxError::InvalidParameter("jacobian col < 1")
                        })?;
                        a[col_idx(ii_u, col, ld_a)] = em1[blk_idx(var, k)];
                    }
                }
                0 => {
                    for k in 1..=nz {
                        let col = usize::try_from(
                            jj + isize::try_from(nvar * k).map_err(|_| {
                                MtxError::InvalidParameter("col exceeds isize")
                            })?,
                        )
                        .map_err(|_| {
                            MtxError::InvalidParameter("jacobian col < 1")
                        })?;
                        a[col_idx(ii_u, col, ld_a)] = e00[blk_idx(var, k)];
                    }
                }
                _ => {
                    for k in 1..nz {
                        let col = usize::try_from(
                            jj + isize::try_from(nvar * k).map_err(|_| {
                                MtxError::InvalidParameter("col exceeds isize")
                            })?,
                        )
                        .map_err(|_| {
                            MtxError::InvalidParameter("jacobian col < 1")
                        })?;
                        a[col_idx(ii_u, col, ld_a)] = ep1[blk_idx(var, k)];
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lapack_decsol_dense_and_banded_smoke() {
        let mut a_dense = [3.0, 1.0, 2.0, 4.0]; // col-major [3 2; 1 4]
        let mut b_dense = [7.0, 9.0];
        let mut ip_dense = [0_usize; 2];
        assert_eq!(
            lapack_decsol(
                0,
                2,
                2,
                &mut a_dense,
                2,
                0,
                &mut b_dense,
                &mut ip_dense
            )
            .expect("dense factor"),
            0
        );
        assert_eq!(
            lapack_decsol(
                1,
                2,
                2,
                &mut a_dense,
                2,
                0,
                &mut b_dense,
                &mut ip_dense
            )
            .expect("dense solve"),
            0
        );
        assert!((b_dense[0] - 1.0).abs() < 1e-13);
        assert!((b_dense[1] - 2.0).abs() < 1e-13);
        assert_eq!(
            lapack_decsol(
                2,
                2,
                2,
                &mut a_dense,
                2,
                0,
                &mut b_dense,
                &mut ip_dense
            )
            .expect("dense dealloc"),
            0
        );
        assert_eq!(lapack_work_sizes(5), (0, 0));

        // Banded n=3, ml=1, mu=1 -> ldab = 2*ml+mu+1 = 4, diag row = 3 (1-based)
        let mut a_band = [
            0.0, 0.0, 4.0, 1.0, // col 1
            0.0, -1.0, 5.0, 2.0, // col 2
            0.0, 3.0, 6.0, 0.0, // col 3
        ];
        let mut b_band = [4.0 * 1.0 - 1.0 * 2.0, 1.0 + 10.0 + 9.0, 4.0 + 18.0];
        let mut ip_band = [0_usize; 3];
        assert_eq!(
            lapack_decsol(
                0,
                3,
                4,
                &mut a_band,
                1,
                1,
                &mut b_band,
                &mut ip_band
            )
            .expect("band factor"),
            0
        );
        assert_eq!(
            lapack_decsol(
                1,
                3,
                4,
                &mut a_band,
                1,
                1,
                &mut b_band,
                &mut ip_band
            )
            .expect("band solve"),
            0
        );
        assert!((b_band[0] - 1.0).abs() < 1e-13);
        assert!((b_band[1] - 2.0).abs() < 1e-13);
        assert!((b_band[2] - 3.0).abs() < 1e-13);
    }

    #[test]
    fn lapack_decsolc_dense_and_banded_smoke() {
        let (lcd_d_raw, _, _) = lapack_zwork_sizes(2, 2, 2);
        let lcd_d = usize::try_from(lcd_d_raw).expect("lcd_d >= 0");
        assert_eq!(lcd_d, 2 * 3 + 2);
        let mut ar = [2.0, 1.0, 0.0, 3.0];
        let mut ai = [1.0, 0.0, -1.0, -2.0];
        let mut br = [0.5, -1.0];
        let mut bi = [6.0, 5.5];
        let mut ip = [0_usize; 2];
        let mut cpar = vec![Cplx::default(); lcd_d];
        assert_eq!(
            lapack_decsolc(
                0, 2, 2, &mut ar, &mut ai, 2, 2, &mut br, &mut bi, &mut ip,
                lcd_d, &mut cpar,
            )
            .expect("decc"),
            0
        );
        assert_eq!(
            lapack_decsolc(
                1, 2, 2, &mut ar, &mut ai, 2, 2, &mut br, &mut bi, &mut ip,
                lcd_d, &mut cpar,
            )
            .expect("solc"),
            0
        );
        assert!((br[0] - 1.0).abs() < 1e-13 && (bi[0] - 2.0).abs() < 1e-13);
        assert!((br[1] + 1.0).abs() < 1e-13 && (bi[1] - 0.5).abs() < 1e-13);

        // Complex banded smoke
        let (lcd_b_raw, _, _) = lapack_zwork_sizes(2, 1, 1);
        let lcd_b = usize::try_from(lcd_b_raw).expect("lcd_b >= 0");
        assert_eq!(lcd_b, 4 * 3 + 2);
        let mut bar = vec![0.0; 4 * 2];
        let mut bai = vec![0.0; 4 * 2];
        // kv+1 = 3 -> diag at row 3 (1-based)
        bar[col_idx(3, 1, 4)] = 3.0;
        bai[col_idx(3, 1, 4)] = 1.0;
        bar[col_idx(4, 1, 4)] = 1.0;
        bar[col_idx(2, 2, 4)] = -1.0;
        bar[col_idx(3, 2, 4)] = 4.0;
        bai[col_idx(3, 2, 4)] = -1.0;
        let mut bbr =
            [3.0 * 1.0 - 1.0 * 0.0 - 1.0 * 2.0, 1.0 * 1.0 + 4.0 * 2.0];
        let mut bbi = [1.0, -2.0];
        let mut bip = [0_usize; 2];
        let mut bcpar = vec![Cplx::default(); lcd_b];
        assert_eq!(
            lapack_decsolc(
                0, 2, 4, &mut bar, &mut bai, 1, 1, &mut bbr, &mut bbi,
                &mut bip, lcd_b, &mut bcpar,
            )
            .expect("decbc"),
            0
        );
        assert_eq!(
            lapack_decsolc(
                1, 2, 4, &mut bar, &mut bai, 1, 1, &mut bbr, &mut bbi,
                &mut bip, lcd_b, &mut bcpar,
            )
            .expect("solbc"),
            0
        );
        assert!((bbr[0] - 1.0).abs() < 1e-13 && bbi[0].abs() < 1e-13);
        assert!((bbr[1] - 2.0).abs() < 1e-13 && bbi[1].abs() < 1e-13);
    }

    #[test]
    fn bcyclic_tridiag_sizers_and_jacobian_smoke() {
        assert_eq!(bcyclic_dble_work_sizes(4, 10), (0, 0));
        assert_eq!(tridiag_work_sizes(10), (36, 0));
        assert_eq!(tridiag_zwork_sizes(10), (46, 36, 0));

        let lblk = [0.0, 1.0];
        let dblk = [4.0, 5.0];
        let ublk = [2.0, 0.0];
        let mut rhs = [8.0, 11.0];
        let mut state = None;
        assert_eq!(
            bcyclic_dble_decsolblk(
                0, &mut state, 1, 2, &lblk, &dblk, &ublk, &mut rhs
            )
            .expect("bcyclic factor"),
            0
        );
        assert_eq!(
            bcyclic_dble_decsolblk(
                1, &mut state, 1, 2, &lblk, &dblk, &ublk, &mut rhs
            )
            .expect("bcyclic solve"),
            0
        );
        assert!((rhs[0] - 1.0).abs() < 1e-13 && (rhs[1] - 2.0).abs() < 1e-13);
        assert_eq!(
            bcyclic_dble_decsolblk(
                2, &mut state, 1, 2, &lblk, &dblk, &ublk, &mut rhs
            )
            .expect("bcyclic dealloc"),
            0
        );
        assert!(state.is_none());

        // 3-point jacobian copy: nvar=1, nz=2 -> banded diag idiag=2, ld_a=3
        let em1 = [0.0, 3.0];
        let e00 = [2.0, 5.0];
        let ep1 = [4.0, 0.0];
        let mut a = vec![0.0; 3 * 2];
        copy_all_to_3point_jacobian(1, 2, 3, &mut a, 2, 2, &em1, &e00, &ep1)
            .expect("jac copy");
        assert_eq!(a[col_idx(2, 1, 3)], 2.0);
        assert_eq!(a[col_idx(3, 1, 3)], 3.0);
        assert_eq!(a[col_idx(1, 2, 3)], 4.0);
        assert_eq!(a[col_idx(2, 2, 3)], 5.0);
    }
}
