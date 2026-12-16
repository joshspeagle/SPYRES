//! Banded matrix storage, LU factorization (`dgbtrf`), and solvers (`dgbtrs`).
//!
//! For an $N \times N$ banded matrix with $k_l$ sub-diagonals and $k_u$
//! super-diagonals stored in a buffer `ab` of shape `(ldab, n)`
//! (`ab[row * n + j]`):
//! - In general band conversions (`dense_to_band`, `band_to_dense`) with
//!   `ldab >= kl + ku + 1`, entry $A_{i,j}$ resides at
//!   `row = (ldab - 1 - kl) + i - j` and column `j`.
//! - In banded LU factorization (`dgbtrf`, `dgbtrs`) with
//!   `ldab >= 2 * kl + ku + 1`, the top `kl` rows (`0..kl`) provide workspace
//!   for pivot fill-in and the original diagonal resides at
//!   `row = ldab - 1 - kl`.
//! - In left band-vector multiplication (`band_multiply_xa`), entry $A_{i,j}$
//!   is stored in compact upper-aligned layout at `row = ku + i - j`.
//! - All banded matrix conversions, factorizations, solves, and condition-number
//!   routines propagate non-finite values according to IEEE-754 rules,
//!   matching upstream MESA/LAPACK behavior.

use crate::MtxError;
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

/// Converts a row-major dense $N \times N$ matrix `a` (row stride `ndim >= n`)
/// into band storage `ab` of shape `(ldab, n)` with `ldab >= ml + mu + 1`.
///
/// Arguments:
/// - `n`: Matrix dimension $N \ge 1$.
/// - `ndim`: Leading row stride of `a` (`ndim >= n`).
/// - `a`: Input row-major dense slice of length $\ge N \cdot \mathrm{ndim}$.
/// - `ml`, `mu`: Lower and upper bandwidths ($m_l + m_u + 1 \le N$).
/// - `ab`: Output band buffer of length $\ge \mathrm{ldab} \cdot N$.
/// - `ldab`: Leading row count of `ab` (`ldab >= ml + mu + 1`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `ml + mu + 1 > n` or
/// `ldab < ml + mu + 1`, or [`MtxError::DimensionMismatch`] if slice lengths
/// are too small.
pub fn dense_to_band(
    n: usize,
    ndim: usize,
    a: &[f64],
    ml: usize,
    mu: usize,
    ab: &mut [f64],
    ldab: usize,
) -> Result<(), MtxError> {
    if n == 0 || ndim < n || ml + mu + 1 > n || ldab < ml + mu + 1 {
        return Err(MtxError::InvalidParameter(
            "invalid band dimensions for dense_to_band",
        ));
    }
    if a.len() < n * ndim || ab.len() < ldab * n {
        return Err(MtxError::DimensionMismatch(
            "a or ab buffer too small for dense_to_band",
        ));
    }
    ab[..(ldab * n)].fill(0.0);
    let diag_row = ldab - 1 - ml;
    for j in 0..n {
        let i_min = j.saturating_sub(mu);
        let i_max = (j + ml).min(n - 1);
        for i in i_min..=i_max {
            let row = (diag_row + i) - j;
            ab[row * n + j] = a[i * ndim + j];
        }
    }
    Ok(())
}

/// Converts a banded matrix `ab` of shape `(ldab, n)` (`ldab >= ml + mu + 1`)
/// into a row-major dense matrix `a` of shape `(n, ndim)`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `ml + mu + 1 > n` or
/// `ldab < ml + mu + 1`, or [`MtxError::DimensionMismatch`] if slice lengths
/// are too small.
pub fn band_to_dense(
    n: usize,
    ml: usize,
    mu: usize,
    ab: &[f64],
    ldab: usize,
    ndim: usize,
    a: &mut [f64],
) -> Result<(), MtxError> {
    if n == 0 || ndim < n || ml + mu + 1 > n || ldab < ml + mu + 1 {
        return Err(MtxError::InvalidParameter(
            "invalid band dimensions for band_to_dense",
        ));
    }
    if ab.len() < ldab * n || a.len() < n * ndim {
        return Err(MtxError::DimensionMismatch(
            "ab or a buffer too small for band_to_dense",
        ));
    }
    a[..(n * ndim)].fill(0.0);
    let diag_row = ldab - 1 - ml;
    for j in 0..n {
        let i_min = j.saturating_sub(mu);
        let i_max = (j + ml).min(n - 1);
        for i in i_min..=i_max {
            let row = (diag_row + i) - j;
            a[i * ndim + j] = ab[row * n + j];
        }
    }
    Ok(())
}

/// Evaluates $b = x^{\top} A = A^{\top} x$ for a compact banded matrix `ab` of
/// shape `(ldab, n)` where $A_{i,j}$ is stored at `row = ku + i - j`
/// (matching upstream `mtx/private/mtx_support.f90:782-812` and
/// `mtx/public/mtx_lib.f90:263-285`).
///
/// When `n == 0`, returns `Ok(())` without requiring `ldab > 0` or reading `ab`.
/// When `n > 0`, requires `ldab >= ku + kl.min(n - 1) + 1`, the exact maximum
/// band row accessed by `ku + i - j` across valid column and row indices.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `x.len() != n`, `b.len() != n`,
/// or (when `n > 0`) `ab.len() < ldab * n`, or [`MtxError::InvalidParameter`]
/// if `n > 0` and `ldab < ku + kl.min(n - 1) + 1` (or band sizes overflow).
pub fn band_multiply_xa(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    x: &[f64],
    b: &mut [f64],
) -> Result<(), MtxError> {
    if x.len() != n || b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "slice lengths do not match (ldab, n) for band_multiply_xa",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    // Upstream `ab(ku + 1 + i - j, j)` (`mtx_support.f90:797,806-810`) peaks at
    // `j = 1, i = min(n, 1 + kl)`, giving 0-based `row <= ku + kl.min(n - 1)`.
    let min_ldab = ku
        .checked_add(kl.min(n - 1))
        .and_then(|v| v.checked_add(1))
        .ok_or(MtxError::InvalidParameter(
            "band dimensions overflow for band_multiply_xa",
        ))?;
    if ldab < min_ldab {
        return Err(MtxError::InvalidParameter(
            "ldab must be >= ku + kl.min(n - 1) + 1 for band_multiply_xa",
        ));
    }
    let required_ab = ldab.checked_mul(n).ok_or(MtxError::InvalidParameter(
        "ldab * n overflows for band_multiply_xa",
    ))?;
    if ab.len() < required_ab {
        return Err(MtxError::DimensionMismatch(
            "slice lengths do not match (ldab, n) for band_multiply_xa",
        ));
    }
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = j.saturating_add(kl).min(n - 1);
        let mut sum = 0.0;
        for i in i_min..=i_max {
            let row = if i >= j { ku + (i - j) } else { ku - (j - i) };
            sum += x[i] * ab[row * n + j];
        }
        if sum.is_nan() {
            sum = band_multiply_xa_nan(n, ku, ab, x, j, i_min, i_max);
        }
        b[j] = sum;
    }
    Ok(())
}

/// Recomputes `band_multiply_xa` column `j` with exact SSE2 NaN propagation.
#[cold]
#[inline(never)]
fn band_multiply_xa_nan(
    n: usize,
    ku: usize,
    ab: &[f64],
    x: &[f64],
    j: usize,
    i_min: usize,
    i_max: usize,
) -> f64 {
    let mut sum = 0.0;
    for i in i_min..=i_max {
        let row = if i >= j { ku + (i - j) } else { ku - (j - i) };
        sum = f_add_mesa(sum, f_mul_mesa(x[i], ab[row * n + j]));
    }
    sum
}

/// Computes the in-place banded LU factorization $P A = L U$ with partial
/// pivoting (`dgbtrf`) for `ab` of shape `(ldab, n)` with
/// `ldab >= 2 * kl + ku + 1` and diagonal at `row = ldab - 1 - kl`.
///
/// As LAPACK `DGBTRF` (`SRC/dgbtrf.f:218-229`), the block size is
/// `NB = ILAENV(1, 'DGBTRF', ...)` (`1` for `ku <= 64`, else `32`,
/// `SRC/ilaenv.f:433-446`): for `NB <= 1` or `NB > kl` the unblocked
/// `DGBTF2` loop below runs; otherwise (`ku > 64` and `kl >= 32`) the
/// blocked code [`crate::band_lapack::dgbtrf::dgbtrf_blocked`]
/// (`dgbtrf.f:230-506`) runs on a column-major copy of the band, and the
/// factorisation is completed before a zero pivot is reported.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `n == 0` or `ldab < 2 * kl + ku + 1`,
/// [`MtxError::DimensionMismatch`] if slice lengths do not match, or
/// [`MtxError::SingularMatrix`] for the first zero-pivot column after completing
/// the factorization (`dgbtf2.f:262-268`, `dgbtrf.f:339-346`, `#1412`).
/// Non-finite entries propagate according to IEEE-754 rules (`dgbtrf`/`dgbtf2`).
pub fn dgbtrf(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &mut [f64],
    ldab: usize,
    ipiv: &mut [usize],
) -> Result<(), MtxError> {
    if n == 0 || ldab < 2 * kl + ku + 1 {
        return Err(MtxError::InvalidParameter(
            "n must be >= 1 and ldab must be >= 2 * kl + ku + 1",
        ));
    }
    if ab.len() < ldab * n || ipiv.len() != n {
        return Err(MtxError::DimensionMismatch(
            "ab must have length >= ldab * n and ipiv must have length n",
        ));
    }

    let diag = ldab - 1 - kl;
    let ku_eff = diag;
    for j in 0..n {
        let fill_end = diag.saturating_sub(ku);
        for row in 0..fill_end {
            ab[row * n + j] = 0.0;
        }
    }

    // dgbtrf.f:218-225: blocked code unless NB <= 1 or NB > KL.
    if crate::band_lapack::dgbtrf::dgbtrf_uses_blocked_code(kl, ku) {
        return dgbtrf_blocked_row_major(n, kl, ku, ab, ldab, ipiv);
    }

    // dgbtrf.f:229: DGBTF2 (SRC/dgbtf2.f): continue through all columns and
    // return the first zero-pivot column after completion.
    let mut first_zero_pivot: Option<usize> = None;
    let mut ju = 0usize;
    for j in 0..n {
        let km = kl.min(n - 1 - j);
        let mut jp = 0usize;
        let mut max_val = ab[diag * n + j].abs();
        for l in 1..=km {
            let val = ab[(diag + l) * n + j].abs();
            if val > max_val {
                max_val = val;
                jp = l;
            }
        }
        ipiv[j] = j + jp;
        if ab[(diag + jp) * n + j] != 0.0 {
            ju = ju.max((j + ku + jp).min(n - 1));
            if jp != 0 {
                for col in j..=ju {
                    let r1 = (diag + j) - col;
                    let r2 = (diag + j + jp) - col;
                    ab.swap(r1 * n + col, r2 * n + col);
                }
            }
            if km > 0 {
                // Match LAPACK `dgbtf2` (`dscal.o` + `dger.o`): scale by `1 / u(j,j)`
                // without `fma` (`-ffp-contract=off`) and compute `temp * (-1)`
                // before `mult * neg_temp + ab[idx]` so NaN operands keep sign (#1491).
                let inv_pivot = f_div_mesa(1.0, ab[diag * n + j]);
                for l in 1..=km {
                    let s_idx = (diag + l) * n + j;
                    ab[s_idx] = f_mul_mesa(ab[s_idx], inv_pivot);
                }
                for col in (j + 1)..=ju {
                    let r_top = (diag + j) - col;
                    let temp = ab[r_top * n + col];
                    if temp != 0.0 {
                        let neg_temp = f_mul_mesa(temp, -1.0);
                        for l in 1..=km {
                            let r_sub = r_top + l;
                            if r_sub <= diag + kl && r_sub <= ku_eff + kl {
                                let mult = ab[(diag + l) * n + j];
                                let idx = r_sub * n + col;
                                ab[idx] = f_add_mesa(
                                    f_mul_mesa(mult, neg_temp),
                                    ab[idx],
                                );
                            }
                        }
                    }
                }
            }
        } else if first_zero_pivot.is_none() {
            first_zero_pivot = Some(j);
        }
    }
    if let Some(col) = first_zero_pivot {
        return Err(MtxError::SingularMatrix(col));
    }
    Ok(())
}

/// Runs the blocked `DGBTRF` code (`SRC/dgbtrf.f:230-506`) for
/// [`dgbtrf`] on a column-major copy `AB(2*kl+ku+1, n)` of the bottom
/// `2 * kl + ku + 1` rows of the row-major band, then copies the factors and
/// the 0-based pivots back.
fn dgbtrf_blocked_row_major(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &mut [f64],
    ldab: usize,
    ipiv: &mut [usize],
) -> Result<(), MtxError> {
    let ldf = 2 * kl + ku + 1;
    let off = ldab - ldf;
    let mut cm = vec![0.0_f64; ldf * n];
    for r in 0..ldf {
        for j in 0..n {
            cm[r + j * ldf] = ab[(off + r) * n + j];
        }
    }
    let mut ipiv1 = vec![0usize; n];
    let info = crate::band_lapack::dgbtrf::dgbtrf_blocked(
        n, n, kl, ku, &mut cm, ldf, &mut ipiv1,
    )?;
    for r in 0..ldf {
        for j in 0..n {
            ab[(off + r) * n + j] = cm[r + j * ldf];
        }
    }
    for (p0, &p1) in ipiv.iter_mut().zip(ipiv1.iter()) {
        *p0 = p1 - 1;
    }
    if info > 0 {
        // DGBTRF INFO = j > 0 (dgbtrf.f:344-345): U(j,j) is exactly zero.
        return Err(MtxError::SingularMatrix(info - 1));
    }
    Ok(())
}

/// Solves $A x = b$ (when `trans == false`) or $A^{\top} x = b$ (when
/// `trans == true`) in-place using the banded LU factorization from
/// [`dgbtrf`], matching LAPACK `DGBTRS`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if dimensions or pivot indices are
/// invalid, or [`MtxError::DimensionMismatch`] on buffer size mismatch. Zero
/// diagonal pivots on $U$ and non-finite values propagate via IEEE-754
/// arithmetic matching LAPACK `DGBTRS` (`dtbsv` skips `b[j] == 0.0` only when
/// `!trans`, `#1412`).
#[allow(clippy::too_many_arguments)]
pub fn dgbtrs_trans(
    trans: bool,
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    ipiv: &[usize],
    b: &mut [f64],
) -> Result<(), MtxError> {
    if n == 0 || ldab < 2 * kl + ku + 1 {
        return Err(MtxError::InvalidParameter(
            "n must be >= 1 and ldab must be >= 2 * kl + ku + 1",
        ));
    }
    if ab.len() < ldab * n || ipiv.len() != n || b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "ab, ipiv, or b length mismatch in dgbtrs",
        ));
    }
    if ipiv.iter().any(|&l| l >= n) {
        return Err(MtxError::InvalidParameter("pivot index out of bounds"));
    }

    let diag = ldab - 1 - kl;
    if !trans {
        for j in 0..n {
            let lm = kl.min(n - 1 - j);
            let l = ipiv[j];
            if l != j {
                b.swap(l, j);
            }
            // dgbtrs.f:206-208: DGER(LM, NRHS, -ONE, AB(KD+1,J), 1, B(J,1),
            // LDB, B(J+1,1), LDB). `dger.o` skips `y(jy) == 0`, forms
            // `temp = y(jy) * alpha` (`mulsd %xmm3,%xmm1`), then
            // `a(i) = x(i) * temp + a(i)` (`mulsd %xmm1,%xmm0`,
            // `addsd -0x8(%rax),%xmm0`); no negation of `x`, so a NaN keeps
            // its sign bit (#1491).
            let bj = b[j];
            if bj != 0.0 {
                let temp = f_mul_mesa(bj, -1.0);
                for i in 1..=lm {
                    let idx = j + i;
                    b[idx] = f_add_mesa(
                        f_mul_mesa(ab[(diag + i) * n + j], temp),
                        b[idx],
                    );
                }
            }
        }

        // dgbtrs.f:213-215: DTBSV('Upper', 'No transpose', 'Non-unit', ...).
        // `dtbsv.o` skips `x(j) == 0`, divides `x(j) / a` (`divsd`), then
        // `x(i) = x(i) - a(l+i,j) * temp` (`mulsd %xmm1,%xmm2`,
        // `subsd %xmm2,%xmm0`) (#1491).
        for j in (0..n).rev() {
            let u_jj = ab[diag * n + j];
            if b[j] == 0.0 {
                continue;
            }
            b[j] = f_div_mesa(b[j], u_jj);
            let bj = b[j];
            let lm = j.min(kl + ku);
            for k in 1..=lm {
                let row = diag - k;
                let idx = j - k;
                b[idx] = f_sub_mesa(b[idx], f_mul_mesa(ab[row * n + j], bj));
            }
        }
    } else {
        // dgbtrs.f:241-247: DTBSV('Upper', 'Transpose', 'Non-unit', N,
        // KL+KU, AB, LDAB, B, 1) divides by `u_jj` per IEEE-754 (`#1412`).
        let k = kl + ku;
        for j in 0..n {
            let mut temp = b[j];
            // DO 90 I = MAX(1,J-K), J-1 (ascending)
            for i in j.saturating_sub(k)..j {
                temp -= ab[(diag + i - j) * n + j] * b[i];
            }
            let u_jj = ab[diag * n + j];
            temp = f_div_mesa(temp, u_jj);
            b[j] = temp;
        }

        // dgbtrs.f:251-260: solve L**T*X = B (LNOTI = KL > 0).
        if kl > 0 {
            // DO 40 J = N-1, 1, -1
            for j in (0..n - 1).rev() {
                let lm = kl.min(n - 1 - j);
                // DGEMV('Transpose', LM, 1, -ONE, B(J+1), LDB, AB(KD+1,J),
                // 1, ONE, B(J), LDB): dgemv.f:303-308 with ALPHA = -ONE.
                let alpha = -1.0_f64;
                let mut temp = 0.0_f64;
                for i in 1..=lm {
                    temp += b[j + i] * ab[(diag + i) * n + j];
                }
                b[j] += alpha * temp;
                let l = ipiv[j];
                if l != j {
                    b.swap(l, j);
                }
            }
        }
    }
    Ok(())
}

/// Solves $A x = b$ in-place using the banded LU factorization from [`dgbtrf`].
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`] on
/// invalid shapes (`#1412`; zero diagonals in `lu` follow IEEE-754 in `dgbtrs`).
pub fn dgbtrs(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    ipiv: &[usize],
    b: &mut [f64],
) -> Result<(), MtxError> {
    dgbtrs_trans(false, n, kl, ku, ab, ldab, ipiv, b)
}

/// Solves a banded system $A x = b$ given `ab` of shape `(ldab, n)` with
/// `ldab >= 2 * kl + ku + 1`.
///
/// # Errors
///
/// Propagates any error from [`dgbtrf`] or [`dgbtrs`].
pub fn solve_banded(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    ldab: usize,
    b: &[f64],
) -> Result<Vec<f64>, MtxError> {
    if ab.len() < ldab * n || b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "ab or b length mismatch in solve_banded",
        ));
    }
    let mut lu = ab[..(ldab * n)].to_vec();
    let mut ipiv = vec![0usize; n];
    let mut x = b.to_vec();
    dgbtrf(n, kl, ku, &mut lu, ldab, &mut ipiv)?;
    dgbtrs(n, kl, ku, &lu, ldab, &ipiv, &mut x)?;
    Ok(x)
}

/// Estimates the 1-norm reciprocal condition number of a banded matrix from its
/// unfactored band buffer `ab` and factored LU buffer `lu_ab` using Hager's
/// 1-norm estimator (matching LAPACK `DGBCON`, `mtx/public/mtx_rcond.dek:32-62`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] on invalid band/pivot bounds,
/// [`MtxError::DimensionMismatch`] on buffer size mismatch,
/// [`MtxError::SingularMatrix`] if `lu_ab` has a zero diagonal pivot
/// (`mtx/public/mtx_rcond.dek:26,60`, `#1326`), or [`MtxError::NonFiniteInput`]
/// if Hager's inverse-norm estimate is non-finite or zero (`#1326`).
/// Unfactored `ab` non-finite entries propagate via `dlangb` / IEEE-754
/// arithmetic.
pub fn rcond_banded(
    n: usize,
    kl: usize,
    ku: usize,
    ab: &[f64],
    lu_ab: &[f64],
    ldab: usize,
    ipiv: &[usize],
) -> Result<f64, MtxError> {
    if n == 0 || ldab < 2 * kl + ku + 1 {
        return Err(MtxError::InvalidParameter(
            "invalid dimensions for rcond_banded",
        ));
    }
    if ab.len() < ldab * n || lu_ab.len() < ldab * n || ipiv.len() != n {
        return Err(MtxError::DimensionMismatch(
            "buffer length mismatch in rcond_banded",
        ));
    }
    if ipiv.iter().any(|&p| p >= n) {
        return Err(MtxError::InvalidParameter(
            "pivot index out of bounds in rcond_banded",
        ));
    }
    let diag = ldab - 1 - kl;
    let mut anorm = 0.0_f64;
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = (j + kl).min(n - 1);
        let mut col_sum = 0.0;
        for i in i_min..=i_max {
            let row = (diag + i) - j;
            col_sum += ab[row * n + j].abs();
        }
        if anorm < col_sum || col_sum.is_nan() {
            anorm = col_sum;
        }
    }
    crate::dense::hager_rcond_1norm(n, anorm, |trans, v| {
        // Propagate zero-diagonal singularity for singular LU (`mtx_rcond.dek:60`; #1326).
        for j in 0..n {
            if lu_ab[diag * n + j] == 0.0 {
                return Err(MtxError::SingularMatrix(j));
            }
        }
        dgbtrs_trans(trans, n, kl, ku, lu_ab, ldab, ipiv, v)
    })
}
