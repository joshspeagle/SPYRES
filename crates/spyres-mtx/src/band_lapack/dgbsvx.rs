// SPDX-License-Identifier: GPL-3.0-or-later
//! `DGBSVX` with `FACT = 'N'`: banded solve with condition estimate and
//! error bounds.

use super::dgbcon::dgbcon;
use super::dgbrfs::dgbrfs;
use super::dgbtf2::dgbtrf_col_major;
use super::dlangb::dlangb;
use super::dlantb::dlantb;
use crate::band::{dgbtrs, dgbtrs_trans};
use crate::lapack::{dlamch, ix, lsame, LapackError};
use crate::MtxError;
use spyres_math::f_max_mesa;

impl From<LapackError> for MtxError {
    fn from(e: LapackError) -> Self {
        match e {
            LapackError::IllegalArgument { .. } => MtxError::InvalidParameter(
                "illegal argument to a LAPACK routine",
            ),
            LapackError::UnportedPath { .. } => MtxError::InvalidParameter(
                "LAPACK branch not ported in spyres_mtx::band_lapack",
            ),
        }
    }
}

/// Result of [`dgbsvx_fact_n`].
#[derive(Debug, Clone, PartialEq)]
pub struct DgbsvxSolution {
    /// Solution `X` (one right-hand side); `None` when `DGBTRF` found an
    /// exactly zero pivot and `DGBSVX` returned without computing `X`
    /// (`dgbsvx.f:546-567`), so the caller's `X` array keeps its contents.
    pub x: Option<Vec<f64>>,
    /// `RCOND`: reciprocal condition number estimate from [`dgbcon`].
    pub rcond: f64,
    /// `WORK(1)`: reciprocal pivot growth factor.
    pub rpvgrw: f64,
    /// `FERR(1)`: forward error bound.
    pub ferr: f64,
    /// `BERR(1)`: backward error.
    pub berr: f64,
    /// `INFO`: `0`; `j` when `U(j,j)` is exactly zero (`dgbsvx.f:542-567`,
    /// with `RCOND = 0`, `FERR`/`BERR` not set and reported as `NaN`
    /// placeholders that no caller reads); or `n + 1` when
    /// `rcond < DLAMCH('E')` (`dgbsvx.f:631-632`).
    pub info: usize,
}

/// `DGBSVX(FACT = 'N', TRANS, N, KL, KU, NRHS = 1, ...)`
/// (`SRC/dgbsvx.f:366-635`) on column-major band storage.
///
/// `ab` is `AB(LDAB,*)` with `A(i,j)` at `AB(ku+1+i-j,j)`, `ldab = kl+ku+1`
/// (`LDAB` may be larger). `FACT = 'N'` forces `EQUED = 'N'`
/// (`dgbsvx.f:417-418`), so no scaling is applied. `DGBTRF` is
/// [`dgbtrf_col_major`] on `AFB`; on a zero pivot the routine returns
/// `INFO = j`, `RCOND = 0` and no `X` (`dgbsvx.f:546-567`). Otherwise
/// `DGBTRS` and the solves inside [`dgbrfs`] are the crate's row-major
/// [`dgbtrs`]/[`dgbtrs_trans`], reached through a transposed copy of `AFB`
/// (same row of the band, `ab[row*n + j]` against `AFB(row+1, j+1)`), with
/// `IPIV` 0-based there and 1-based for [`dgbcon`].
///
/// # Errors
///
/// - Errors from [`dgbtrs`] (bad shapes; non-finite entries propagate via
///   IEEE-754 arithmetic per `#1213`).
/// - [`MtxError::InvalidParameter`] / [`MtxError::DimensionMismatch`] for
///   bad shapes, and converted [`LapackError`]s.
pub fn dgbsvx_fact_n(
    trans: u8,
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    b: &[f64],
) -> Result<DgbsvxSolution, MtxError> {
    if ldab < kl + ku + 1 {
        // dgbsvx.f:445-446 (INFO = -8, XERBLA).
        return Err(LapackError::IllegalArgument {
            routine: "DGBSVX",
            info: -8,
        }
        .into());
    }
    if !lsame(trans, b'N') && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return Err(LapackError::IllegalArgument {
            routine: "DGBSVX",
            info: -2,
        }
        .into());
    }
    if ab.len() < ldab * n || b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "ab or b length mismatch in dgbsvx_fact_n",
        ));
    }
    if n == 0 {
        // N = 0: DGBTRF, DGBTRS and DGBRFS return at once (FERR = BERR = 0),
        // DLANTB gives 0 so RPVGRW = 1, and DGBCON gives RCOND = 1
        // (dgbsvx.f:542-632).
        return Ok(DgbsvxSolution {
            x: Some(Vec::new()),
            rcond: 1.0,
            rpvgrw: 1.0,
            ferr: 0.0,
            berr: 0.0,
            info: 0,
        });
    }
    let notran = lsame(trans, b'N');
    let ldafb = 2 * kl + ku + 1;

    // dgbsvx.f:531-541: AFB(KL+KU+1-J+J1, J) <- AB(KU+1-J+J1, J).
    let mut afb = vec![0.0_f64; ldafb * n];
    for j in 1..=n {
        let j1 = j.saturating_sub(ku).max(1);
        let j2 = (j + kl).min(n);
        for t in 0..=(j2 - j1) {
            afb[ix(kl + ku + 1 + j1 - j + t, j, ldafb)] =
                ab[ix(ku + 1 + j1 - j + t, j, ldab)];
        }
    }
    // dgbsvx.f:542: DGBTRF( N, N, KL, KU, AFB, LDAFB, IPIV, INFO ), which
    // completes the factorisation past a zero pivot (dgbtf2.f:262-267).
    let mut ipiv1 = vec![0usize; n];
    let trf_info = dgbtrf_col_major(n, n, kl, ku, &mut afb, ldafb, &mut ipiv1)?;
    if trf_info > 0 {
        // dgbsvx.f:546-567: reciprocal pivot growth of the leading INFO
        // columns, RCOND = 0, return without X.
        let info = trf_info;
        let mut anorm = 0.0_f64;
        for j in 1..=info {
            let lo = (ku + 2).saturating_sub(j).max(1);
            let hi = (n + ku + 1 - j).min(kl + ku + 1);
            for i in lo..=hi {
                // dgbsvx.o: maxsd |AB(I,J)|, ANORM (result in ANORM).
                anorm = f_max_mesa(anorm, ab[ix(i, j, ldab)].abs());
            }
        }
        let row0 = (kl + ku + 2).saturating_sub(info).max(1);
        let mut work = vec![0.0_f64; n];
        let mut rpvgrw = dlantb(
            b'M',
            b'U',
            b'N',
            info,
            (info - 1).min(kl + ku),
            &afb[ix(row0, 1, ldafb)..],
            ldafb,
            &mut work,
        )?;
        if rpvgrw == 0.0 {
            rpvgrw = 1.0;
        } else {
            rpvgrw = anorm / rpvgrw;
        }
        return Ok(DgbsvxSolution {
            x: None,
            rcond: 0.0,
            rpvgrw,
            ferr: f64::NAN,
            berr: f64::NAN,
            info,
        });
    }
    let ipiv0: Vec<usize> = ipiv1.iter().map(|&p| p - 1).collect();
    // Row-major copy of the factors for the crate's dgbtrs/dgbtrs_trans.
    let mut rm = vec![0.0_f64; ldafb * n];
    for r in 0..ldafb {
        for j in 0..n {
            rm[r * n + j] = afb[r + j * ldafb];
        }
    }

    // dgbsvx.f:574-593
    let norm = if notran { b'1' } else { b'I' };
    let mut work = vec![0.0_f64; n];
    let anorm = dlangb(norm, n, kl, ku, ab, ldab, &mut work)?;
    let mut rpvgrw =
        dlantb(b'M', b'U', b'N', n, kl + ku, &afb, ldafb, &mut work)?;
    if rpvgrw == 0.0 {
        rpvgrw = 1.0;
    } else {
        rpvgrw = dlangb(b'M', n, kl, ku, ab, ldab, &mut work)? / rpvgrw;
    }
    let rcond = dgbcon(norm, n, kl, ku, &afb, ldafb, &ipiv1, anorm)?;
    // dgbsvx.f:594-596: DLACPY then DGBTRS.
    let mut x = b.to_vec();
    if notran {
        dgbtrs(n, kl, ku, &rm, ldafb, &ipiv0, &mut x)?;
    } else {
        dgbtrs_trans(true, n, kl, ku, &rm, ldafb, &ipiv0, &mut x)?;
    }
    // dgbsvx.f:601-603: DGBRFS.
    let mut solve = |tr: u8, v: &mut [f64]| -> Result<(), MtxError> {
        if lsame(tr, b'N') {
            dgbtrs(n, kl, ku, &rm, ldafb, &ipiv0, v)
        } else {
            dgbtrs_trans(true, n, kl, ku, &rm, ldafb, &ipiv0, v)
        }
    };
    let ref_out = dgbrfs(trans, n, kl, ku, ab, ldab, b, &mut x, &mut solve)?;
    // dgbsvx.f:631-632 (EQUED = 'N': no scaling of X or FERR).
    let info = if rcond < dlamch::EPS { n + 1 } else { 0 };
    Ok(DgbsvxSolution {
        x: Some(x),
        rcond,
        rpvgrw,
        ferr: ref_out.ferr,
        berr: ref_out.berr,
        info,
    })
}
