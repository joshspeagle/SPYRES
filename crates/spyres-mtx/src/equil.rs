// SPDX-License-Identifier: GPL-3.0-or-later
//! LAPACK row/column equilibration (`dgeequ`, `dlaqge`, `dgbequ`, `dlaqgb`) and
//! equilibrated linear solvers (`star/private/star_bcyclic.f90:623-681,849-968`).

use crate::band::{dgbtrf, dgbtrs, rcond_banded};
use crate::dense::{dgetrf, dgetrs, rcond_dense};
use crate::dgbsvx::PreconditionedSolve;
use crate::MtxError;
use spyres_math::{f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa};

/// Safe lower positive bound matching LAPACK `DLAMCH('S')`.
const SMLNUM: f64 = f64::MIN_POSITIVE;
/// Safe upper reciprocal bound `1 / DLAMCH('S')`.
const BIGNUM: f64 = 1.0 / SMLNUM;
/// Equilibration ratio threshold (`THRESH = 0.1` in `DLAQGE` / `DLAQGB`).
const EQUED_THRESH: f64 = 0.1;
/// Lower magnitude threshold (`DLAMCH('S') / DLAMCH('P')` in `DLAQGE`/`DLAQGB`).
const EQUED_SMALL: f64 = SMLNUM / f64::EPSILON;
/// Upper magnitude threshold (`1 / EQUED_SMALL` in `DLAQGE`/`DLAQGB`).
const EQUED_LARGE: f64 = 1.0 / EQUED_SMALL;

/// Form of row/column equilibration chosen by [`dgeequ`] / [`dgbequ`],
/// matching LAPACK's `EQUED` (`'N'`, `'R'`, `'C'`, `'B'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Equilibration {
    /// No equilibration applied (`EQUED = 'N'`).
    None,
    /// Row equilibration applied: $D_r A$ (`EQUED = 'R'`).
    Row,
    /// Column equilibration applied: $A D_c$ (`EQUED = 'C'`).
    Col,
    /// Both row and column equilibration applied: $D_r A D_c$ (`EQUED = 'B'`).
    Both,
}

/// Equilibration scale factors and diagnostics from [`dgeequ`] or [`dgbequ`].
#[derive(Debug, Clone, PartialEq)]
pub struct EquilibrationFactors {
    /// Row scale factors $r_i$ of length `n`.
    pub row_scale: Vec<f64>,
    /// Column scale factors $c_j$ of length `n`.
    pub col_scale: Vec<f64>,
    /// Ratio `min(r_i) / max(r_i)` (clamped to `[SMLNUM, BIGNUM]`), or `0.0`
    /// when a zero row was encountered.
    pub rowcnd: f64,
    /// Ratio `min(c_j) / max(c_j)` after row scaling, or `0.0` when a zero
    /// column was encountered.
    pub colcnd: f64,
    /// Maximum entry magnitude $\max_{i,j} |A_{i,j}|$.
    pub amax: f64,
    /// Recommended equilibration mode per LAPACK `DLAQGE` / `DLAQGB` thresholds.
    pub equed: Equilibration,
}

/// Decides which equilibration mode (`None`, `Row`, `Col`, `Both`) applies
/// using LAPACK `DLAQGE` / `DLAQGB` rules.
#[must_use]
fn classify_equilibration(
    rowcnd: f64,
    colcnd: f64,
    amax: f64,
) -> Equilibration {
    if amax == 0.0 || rowcnd == 0.0 || colcnd == 0.0 {
        return Equilibration::None;
    }
    let skip_row =
        rowcnd >= EQUED_THRESH && (EQUED_SMALL..=EQUED_LARGE).contains(&amax);
    let skip_col = colcnd >= EQUED_THRESH;
    match (!skip_row, !skip_col) {
        (false, false) => Equilibration::None,
        (true, false) => Equilibration::Row,
        (false, true) => Equilibration::Col,
        (true, true) => Equilibration::Both,
    }
}

/// Finalizes LAPACK row or column scale factors from raw maxima in `scale`,
/// returning `(rcmax, cnd, has_zero)` with exact MESA SDK `liblapack.a`
/// `maxsd`/`minsd` operand order (`#1411`).
fn finalize_scale_factors(
    scale: &mut [f64],
    sml_first_in_cond: bool,
    big_first_in_cond: bool,
) -> (f64, f64, bool) {
    let mut rcmin = BIGNUM;
    let mut rcmax = 0.0_f64;
    for &v in scale.iter() {
        rcmax = f_max_mesa(rcmax, v);
        rcmin = f_min_mesa(rcmin, v);
    }
    if rcmin == 0.0 {
        return (rcmax, 0.0, true);
    }
    for v in scale.iter_mut() {
        *v = f_div_mesa(1.0, f_min_mesa(f_max_mesa(*v, SMLNUM), BIGNUM));
    }
    let num = if sml_first_in_cond {
        f_max_mesa(SMLNUM, rcmin)
    } else {
        f_max_mesa(rcmin, SMLNUM)
    };
    let den = if big_first_in_cond {
        f_min_mesa(BIGNUM, rcmax)
    } else {
        f_min_mesa(rcmax, BIGNUM)
    };
    let cond = f_div_mesa(num, den);
    (rcmax, cond, false)
}

/// Computes row and column equilibration scale factors for a row-major dense
/// $n \times n$ matrix `a`, matching LAPACK `DGEEQU` (used by `DGESVX(FACT='E')`
/// in `star/private/star_bcyclic.f90:639-652`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `n == 0` or `a.len() != n * n`
/// (`#1213`, `#1411` MESA SDK `liblapack.a` `maxsd`/`minsd` parity for
/// non-finite entries matching LAPACK `DGEEQU`).
pub fn dgeequ(n: usize, a: &[f64]) -> Result<EquilibrationFactors, MtxError> {
    if n == 0 || a.len() != n * n {
        return Err(MtxError::DimensionMismatch(
            "a must have length n * n with n >= 1 in dgeequ",
        ));
    }

    let mut row_scale = vec![0.0_f64; n];
    for (i, ri) in row_scale.iter_mut().enumerate() {
        let mut rmax = 0.0_f64;
        for j in 0..n {
            // `dgeequ_+0x1ce`: `maxsd (%r8,%rax,8), %xmm0` (`#1411`).
            rmax = f_max_mesa(a[i * n + j].abs(), rmax);
        }
        *ri = rmax;
    }
    let (amax, rowcnd, row_zero) =
        finalize_scale_factors(&mut row_scale, false, false);
    if row_zero {
        return Ok(EquilibrationFactors {
            row_scale,
            col_scale: vec![1.0; n],
            rowcnd: 0.0,
            colcnd: 1.0,
            amax,
            equed: Equilibration::None,
        });
    }

    let mut col_scale = vec![0.0_f64; n];
    for j in 0..n {
        let mut cmax = 0.0_f64;
        for (i, &ri) in row_scale.iter().enumerate() {
            // `dgeequ_+0x3cd,+0x3d8`: `maxsd %xmm0, %xmm1` (`#1411`).
            cmax = f_max_mesa(cmax, f_mul_mesa(a[i * n + j].abs(), ri));
        }
        col_scale[j] = cmax;
    }
    // `dgeequ_+0x4d4,+0x4d8`: `maxsd %xmm4 (rcmin), %xmm2 (SMLNUM)`.
    let (_, colcnd, col_zero) =
        finalize_scale_factors(&mut col_scale, true, false);
    let equed = if col_zero {
        Equilibration::None
    } else {
        classify_equilibration(rowcnd, colcnd, amax)
    };

    Ok(EquilibrationFactors {
        row_scale,
        col_scale,
        rowcnd,
        colcnd,
        amax,
        equed,
    })
}

/// Applies the recommended row/column equilibration from `factors` in-place to
/// row-major dense $n \times n$ matrix `a`, matching LAPACK `DLAQGE`.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] on buffer length mismatch (`#1213`
/// IEEE propagation for non-finite entries matching LAPACK `DLAQGE`).
pub fn dlaqge(
    n: usize,
    a: &mut [f64],
    factors: &EquilibrationFactors,
) -> Result<Equilibration, MtxError> {
    if n == 0
        || a.len() != n * n
        || factors.row_scale.len() != n
        || factors.col_scale.len() != n
    {
        return Err(MtxError::DimensionMismatch(
            "matrix or scale length mismatch in dlaqge",
        ));
    }

    let equed = factors.equed;
    match equed {
        Equilibration::None => {}
        Equilibration::Row => {
            for i in 0..n {
                let ri = factors.row_scale[i];
                for j in 0..n {
                    a[i * n + j] *= ri;
                }
            }
        }
        Equilibration::Col => {
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] *= factors.col_scale[j];
                }
            }
        }
        Equilibration::Both => {
            for i in 0..n {
                let ri = factors.row_scale[i];
                for j in 0..n {
                    a[i * n + j] *= ri * factors.col_scale[j];
                }
            }
        }
    }
    Ok(equed)
}

/// Computes row and column equilibration scale factors for a banded matrix `ab`
/// in `band.rs` `(ldab, n)` layout (`ldab >= 2 * kl + ku + 1`), matching LAPACK
/// `DGBEQU`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `n == 0` or `ldab < 2 * kl + ku + 1`,
/// or [`MtxError::DimensionMismatch`] if `ab.len() < ldab * n`. Non-finite
/// entries follow IEEE-754 propagation (`DGBEQU`).
pub fn dgbequ(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
) -> Result<EquilibrationFactors, MtxError> {
    if n == 0 || ldab < 2 * kl + ku + 1 {
        return Err(MtxError::InvalidParameter(
            "n must be >= 1 and ldab must be >= 2 * kl + ku + 1 in dgbequ",
        ));
    }
    if ab.len() < ldab * n {
        return Err(MtxError::DimensionMismatch(
            "ab length must be >= ldab * n in dgbequ",
        ));
    }

    let diag = ldab - 1 - kl;
    let mut row_scale = vec![0.0_f64; n];
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = (j + kl).min(n - 1);
        for i in i_min..=i_max {
            let row = (diag + i) - j;
            // `dgbequ_+0x24d`: `maxsd -0x8(%rbx,%rdx,8), %xmm0` (`#1411`).
            row_scale[i] = f_max_mesa(ab[row * n + j].abs(), row_scale[i]);
        }
    }
    let (amax, rowcnd, row_zero) =
        finalize_scale_factors(&mut row_scale, false, false);
    if row_zero {
        return Ok(EquilibrationFactors {
            row_scale,
            col_scale: vec![1.0; n],
            rowcnd: 0.0,
            colcnd: 1.0,
            amax,
            equed: Equilibration::None,
        });
    }

    let mut col_scale = vec![0.0_f64; n];
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = (j + kl).min(n - 1);
        let mut cmax = 0.0_f64;
        for i in i_min..=i_max {
            let row = (diag + i) - j;
            // `dgbequ_+0x48d,+0x497`: `maxsd %xmm0, %xmm1` (`#1411`).
            cmax = f_max_mesa(
                cmax,
                f_mul_mesa(ab[row * n + j].abs(), row_scale[i]),
            );
        }
        col_scale[j] = cmax;
    }
    // `dgbequ_+0x5d3,+0x5d7`: `minsd %xmm8 (rcmax), %xmm2 (BIGNUM)`.
    let (_, colcnd, col_zero) =
        finalize_scale_factors(&mut col_scale, false, true);
    let equed = if col_zero {
        Equilibration::None
    } else {
        classify_equilibration(rowcnd, colcnd, amax)
    };

    Ok(EquilibrationFactors {
        row_scale,
        col_scale,
        rowcnd,
        colcnd,
        amax,
        equed,
    })
}

/// Applies the recommended row/column equilibration from `factors` in-place to
/// banded matrix `ab` (`band.rs` `(ldab, n)` layout), matching LAPACK `DLAQGB`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`] on
/// invalid sizes (`#1213` IEEE propagation matching LAPACK `DLAQGB`).
pub fn dlaqgb(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &mut [f64],
    ldab: usize,
    factors: &EquilibrationFactors,
) -> Result<Equilibration, MtxError> {
    if n == 0 || ldab < 2 * kl + ku + 1 {
        return Err(MtxError::InvalidParameter(
            "n must be >= 1 and ldab must be >= 2 * kl + ku + 1 in dlaqgb",
        ));
    }
    if ab.len() < ldab * n
        || factors.row_scale.len() != n
        || factors.col_scale.len() != n
    {
        return Err(MtxError::DimensionMismatch(
            "ab or scale length mismatch in dlaqgb",
        ));
    }

    let diag = ldab - 1 - kl;
    let equed = factors.equed;
    match equed {
        Equilibration::None => {}
        Equilibration::Row => {
            for j in 0..n {
                for i in j.saturating_sub(ku)..=(j + kl).min(n - 1) {
                    let row = (diag + i) - j;
                    ab[row * n + j] *= factors.row_scale[i];
                }
            }
        }
        Equilibration::Col => {
            for j in 0..n {
                let cj = factors.col_scale[j];
                for i in j.saturating_sub(ku)..=(j + kl).min(n - 1) {
                    let row = (diag + i) - j;
                    ab[row * n + j] *= cj;
                }
            }
        }
        Equilibration::Both => {
            for j in 0..n {
                let cj = factors.col_scale[j];
                for i in j.saturating_sub(ku)..=(j + kl).min(n - 1) {
                    let row = (diag + i) - j;
                    ab[row * n + j] *= factors.row_scale[i] * cj;
                }
            }
        }
    }
    Ok(equed)
}

/// Applies row scaling `b_eq = D_r b` when equilibration scaled rows.
fn apply_row_equilibration(
    x: &mut [f64],
    factors: &EquilibrationFactors,
    equed: Equilibration,
) {
    if matches!(equed, Equilibration::Row | Equilibration::Both) {
        for (xi, &ri) in x.iter_mut().zip(factors.row_scale.iter()) {
            *xi *= ri;
        }
    }
}

/// Applies column post-scaling `x = D_c y` and packages `PreconditionedSolve`.
fn finish_equilibrated_solve(
    n: usize,
    mut x: Vec<f64>,
    rcond: f64,
    factors: EquilibrationFactors,
    equed: Equilibration,
) -> PreconditionedSolve {
    let row_scale = if matches!(equed, Equilibration::Row | Equilibration::Both)
    {
        factors.row_scale
    } else {
        vec![1.0; n]
    };
    let col_scale = if matches!(equed, Equilibration::Col | Equilibration::Both)
    {
        for (xi, &ci) in x.iter_mut().zip(factors.col_scale.iter()) {
            *xi *= ci;
        }
        factors.col_scale
    } else {
        vec![1.0; n]
    };
    PreconditionedSolve {
        x,
        rcond,
        row_scale,
        col_scale,
        ierr: 0,
    }
}

/// Solves dense system $A x = b$ with automatic LAPACK `DGEEQU`/`DLAQGE`
/// row/column equilibration and `rcond_dense` estimation (matching
/// `DGESVX(FACT='E')` in `star/private/star_bcyclic.f90:639-652,849-968`).
///
/// # Errors
///
/// Propagates dimension, non-finite, or singular errors from [`dgeequ`],
/// [`dlaqge`], [`dgetrf`], [`dgetrs`], or [`rcond_dense`].
pub fn solve_dense_equilibrated(
    n: usize,
    a: &[f64],
    b: &[f64],
) -> Result<PreconditionedSolve, MtxError> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "a or b length mismatch in solve_dense_equilibrated",
        ));
    }

    let factors = dgeequ(n, a)?;
    let mut a_eq = a.to_vec();
    let equed = dlaqge(n, &mut a_eq, &factors)?;
    let mut x = b.to_vec();
    apply_row_equilibration(&mut x, &factors, equed);

    let mut lu = a_eq.clone();
    let mut ipiv = vec![0usize; n];
    dgetrf(n, &mut lu, &mut ipiv)?;
    dgetrs(n, &lu, &ipiv, &mut x)?;
    let rcond = rcond_dense(n, &a_eq, &lu, &ipiv)?;

    Ok(finish_equilibrated_solve(n, x, rcond, factors, equed))
}

/// Solves banded system $A x = b$ (`band.rs` `(ldab, n)` layout) with automatic
/// LAPACK `DGBEQU`/`DLAQGB` equilibration and `rcond_banded` estimation
/// (matching `DGBSVX(FACT='E')`).
///
/// # Errors
///
/// Propagates dimension, parameter, non-finite, or singular errors from
/// [`dgbequ`], [`dlaqgb`], [`dgbtrf`], [`dgbtrs`], or [`rcond_banded`].
pub fn solve_banded_equilibrated(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    b: &[f64],
) -> Result<PreconditionedSolve, MtxError> {
    if n == 0 || ldab < 2 * kl + ku + 1 {
        return Err(MtxError::InvalidParameter(
            "n must be >= 1 and ldab must be >= 2 * kl + ku + 1",
        ));
    }
    if ab.len() < ldab * n || b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "ab or b length mismatch in solve_banded_equilibrated",
        ));
    }

    let factors = dgbequ(n, kl, ku, ab, ldab)?;
    let mut ab_eq = ab[..(ldab * n)].to_vec();
    let equed = dlaqgb(n, kl, ku, &mut ab_eq, ldab, &factors)?;
    let mut x = b.to_vec();
    apply_row_equilibration(&mut x, &factors, equed);

    let mut lu = ab_eq.clone();
    let mut ipiv = vec![0usize; n];
    dgbtrf(n, kl, ku, &mut lu, ldab, &mut ipiv)?;
    dgbtrs(n, kl, ku, &lu, ldab, &ipiv, &mut x)?;
    let rcond = rcond_banded(n, kl, ku, &ab_eq, &lu, ldab, &ipiv)?;

    Ok(finish_equilibrated_solve(n, x, rcond, factors, equed))
}
