//! Dense row-major block LU and solve kernels for `bcyclic`.

use crate::block_tridiag::add_block_mm;
use crate::lapack::dlamch;
use crate::my_lapack95_unwired::{my_getf2, my_getrs};
use crate::MtxError;

/// Block product $C \leftarrow A B$ in upstream `my_gemm0_p1` order
/// (`mtx/public/mtx_solve_routines.inc:313-325`).
#[inline]
pub(super) fn zero_then_add_block_mm(
    n: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) {
    c.fill(0.0);
    add_block_mm(n, a, b, c);
}

/// LU-factors the row-major `n x n` block `a` in place with partial pivoting,
/// transcribing `my_getf2` / `my_getf2_n4` / `my_getf2_n5`
/// (`mtx/public/mtx_solve_routines.inc:3-135`; the three share one
/// arithmetic), which `dense_factor` calls on the `star_bcyclic` path
/// (`star/private/star_bcyclic.f90:613-619`).
///
/// Returns upstream's `info`: it is reset to `0` at the top of every column
/// (`:13`) and set to the column number on an exactly zero pivot, so only a
/// zero pivot in the last column survives. A zero pivot in an earlier column
/// skips the scaling and continues with the rank-1 update, as upstream does.
/// `ipiv` holds 0-based pivot rows.
fn my_getf2_routines(n: usize, a: &mut [f64], ipiv: &mut [usize]) -> usize {
    let mut info = 0usize;
    for j in 0..n {
        info = 0;
        // `jp = j - 1 + maxloc(abs(a(j:lda,j)), dim=1)`: the first maximum,
        // skipping NaN entries, and the first row when all are NaN.
        let mut jp = j;
        let mut best: Option<f64> = None;
        for r in j..n {
            let v = a[r * n + j].abs();
            if v.is_nan() {
                continue;
            }
            if best.is_none_or(|b| v > b) {
                best = Some(v);
                jp = r;
            }
        }
        ipiv[j] = jp;
        if a[jp * n + j] != 0.0 {
            if jp != j {
                for i in 0..n {
                    a.swap(j * n + i, jp * n + i);
                }
            }
            if j + 1 < n {
                let da = 1.0 / a[j * n + j];
                for i in (j + 1)..n {
                    a[i * n + j] *= da;
                }
            }
        } else if info == 0 {
            info = j + 1;
        }
        if j + 1 < n {
            for jj in (j + 1)..n {
                let ajjj = a[j * n + jj];
                for i in (j + 1)..n {
                    a[i * n + jj] -= a[i * n + j] * ajjj;
                }
            }
        }
    }
    info
}

/// Solves with the row-major factors of [`my_getf2_routines`], transcribing
/// `my_getrs1` / `my_getrs1_n4` / `my_getrs1_n5`
/// (`mtx/public/mtx_solve_routines.inc:209-310`): the pivot swaps, then
/// forward and back substitution that skip exactly zero entries of `b`.
/// Upstream sets `info = 0` and never fails; a zero diagonal divides.
fn my_getrs1_routines(n: usize, a: &[f64], ipiv: &[usize], b: &mut [f64]) {
    for (i, &ip) in ipiv.iter().enumerate().take(n) {
        b.swap(i, ip);
    }
    for k in 0..n {
        if b[k] != 0.0 {
            for i in (k + 1)..n {
                b[i] -= b[k] * a[i * n + k];
            }
        }
    }
    for k in (0..n).rev() {
        if b[k] != 0.0 {
            b[k] /= a[k * n + k];
            for i in 0..k {
                b[i] -= b[k] * a[i * n + k];
            }
        }
    }
}

/// `dense_solve` without `DGESVX` (`star/private/star_bcyclic.f90:849-855`):
/// [`my_getrs1_routines`] on each column of the row-major block `x`.
fn solve_routines_cols(n: usize, a: &[f64], ipiv: &[usize], x: &mut [f64]) {
    let mut col = vec![0.0_f64; n];
    for c in 0..n {
        for (r, v) in col.iter_mut().enumerate() {
            *v = x[r * n + c];
        }
        my_getrs1_routines(n, a, ipiv, &mut col);
        for (r, v) in col.iter().enumerate() {
            x[r * n + c] = *v;
        }
    }
}

/// Dense block kernels of the two upstream cyclic-reduction solvers (`#1616`).
///
/// `star/private/star_bcyclic.f90` (the stellar Newton solver) factors and
/// solves with `my_getf2` / `my_getrs1` of `mtx/public/mtx_solve_routines.inc`;
/// `mtx/private/bcyclic.f90` (`mtx_lib` `bcyclic_dble_decsolblk`, used by
/// element diffusion) uses `my_getf2` / `my_getrs` of
/// `mtx/private/my_lapack95.f90`, whose scaling has an `sfmin` divide branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockKernels {
    /// `mtx/public/mtx_solve_routines.inc` (`star_bcyclic`).
    StarSolveRoutines,
    /// `mtx/private/my_lapack95.f90` (`mtx/private/bcyclic.f90`).
    MyLapack95,
}

/// `sfmin = dlamch('S')` (`mtx/private/bcyclic.f90:143`).
const SFMIN: f64 = dlamch::SFMIN;

/// Copies the row-major `rows x cols` block `src` into column-major `dst`.
fn row_to_col_major(rows: usize, cols: usize, src: &[f64], dst: &mut [f64]) {
    for i in 0..rows {
        for j in 0..cols {
            dst[i + j * rows] = src[i * cols + j];
        }
    }
}

/// Copies the column-major `rows x cols` block `src` into row-major `dst`.
fn col_to_row_major(rows: usize, cols: usize, src: &[f64], dst: &mut [f64]) {
    for i in 0..rows {
        for j in 0..cols {
            dst[i * cols + j] = src[i + j * rows];
        }
    }
}

/// [`my_getf2`] on the row-major block `a` with `lda = n`, storing 0-based
/// pivots. The layout conversion is pure data movement.
fn my_getf2_row_major(
    n: usize,
    a: &mut [f64],
    ipiv: &mut [usize],
) -> Result<i32, MtxError> {
    let mut cm = vec![0.0_f64; n * n];
    row_to_col_major(n, n, a, &mut cm);
    let mut piv = vec![0_i32; n];
    // `info` is set in every column (`my_lapack95.f90:269`); `n >= 1` here.
    let mut info = 0_i32;
    my_getf2(n, &mut cm, n, &mut piv, SFMIN, &mut info)?;
    col_to_row_major(n, n, &cm, a);
    for (dst, &p) in ipiv.iter_mut().zip(&piv) {
        *dst = usize::try_from(p - 1).map_err(|_| {
            MtxError::InvalidParameter("my_getf2 returned a pivot below 1")
        })?;
    }
    Ok(info)
}

/// [`my_getrs`] with the row-major factors of [`my_getf2_row_major`] on the
/// row-major `n x nrhs` right-hand sides `b` (`ldb = n`).
fn my_getrs_row_major(
    n: usize,
    nrhs: usize,
    a: &[f64],
    ipiv: &[usize],
    b: &mut [f64],
) -> Result<(), MtxError> {
    let mut a_cm = vec![0.0_f64; n * n];
    row_to_col_major(n, n, a, &mut a_cm);
    let mut piv = Vec::with_capacity(n);
    for &p in ipiv.iter().take(n) {
        piv.push(i32::try_from(p + 1).map_err(|_| {
            MtxError::InvalidParameter("pivot index exceeds i32 range")
        })?);
    }
    if nrhs == 1 {
        // Upstream `my_getrs` always returns `info = 0` (`:960`).
        my_getrs(n, 1, &a_cm, n, &piv, b, n)?;
        return Ok(());
    }
    let mut b_cm = vec![0.0_f64; n * nrhs];
    row_to_col_major(n, nrhs, b, &mut b_cm);
    my_getrs(n, nrhs, &a_cm, n, &piv, &mut b_cm, n)?;
    col_to_row_major(n, nrhs, &b_cm, b);
    Ok(())
}

/// Factors a diagonal block. Both kernels return upstream's `info`, which is
/// reset at every column and so is nonzero only for an exactly zero pivot in
/// the last column; it becomes `ierr` (`star/private/star_bcyclic.f90:613-619`,
/// `mtx/private/bcyclic.f90:146-150, 356-365`), reported as
/// [`MtxError::SingularMatrix`]`(info - 1)` so the caller can print it.
pub(super) fn factor_block(
    n: usize,
    kernels: BlockKernels,
    a: &mut [f64],
    ipiv: &mut [usize],
) -> Result<(), MtxError> {
    let info = match kernels {
        BlockKernels::StarSolveRoutines => my_getf2_routines(n, a, ipiv),
        BlockKernels::MyLapack95 => {
            let info = my_getf2_row_major(n, a, ipiv)?;
            usize::try_from(info).map_err(|_| {
                MtxError::InvalidParameter("my_getf2 returned a negative info")
            })?
        }
    };
    if info != 0 {
        return Err(MtxError::SingularMatrix(info - 1));
    }
    Ok(())
}

/// Solves one right-hand side with diagonal block factors: `dense_solve1`
/// (`star/private/star_bcyclic.f90:893-899`) or `my_getrs` with `nrhs = 1`
/// (`mtx/private/bcyclic.f90:238, 486`). Upstream never fails here.
pub(super) fn solve_block(
    n: usize,
    kernels: BlockKernels,
    a: &[f64],
    ipiv: &[usize],
    b: &mut [f64],
) -> Result<(), MtxError> {
    match kernels {
        BlockKernels::StarSolveRoutines => {
            my_getrs1_routines(n, a, ipiv, b);
            Ok(())
        }
        BlockKernels::MyLapack95 => my_getrs_row_major(n, 1, a, ipiv, b),
    }
}

/// Solves the `n x n` row-major right-hand-side block `x` in place: the
/// columns of `dense_solve` (`star/private/star_bcyclic.f90:849-855`) or
/// `my_getrs` with `nrhs = nvar` (`mtx/private/bcyclic.f90:379-385`).
pub(super) fn solve_block_cols(
    n: usize,
    kernels: BlockKernels,
    a: &[f64],
    ipiv: &[usize],
    x: &mut [f64],
) -> Result<(), MtxError> {
    match kernels {
        BlockKernels::StarSolveRoutines => {
            solve_routines_cols(n, a, ipiv, x);
            Ok(())
        }
        BlockKernels::MyLapack95 => my_getrs_row_major(n, n, a, ipiv, x),
    }
}
