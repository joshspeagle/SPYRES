//! Odd-even parallel block cyclic reduction (`bcyclic`) for block-tridiagonal
//! linear systems (Hirshman et al. 2010, *J. Comput. Phys.* 229, 8392).
//!
//! Solves a coupled $N_z$-shell block-tridiagonal system with $N_{\mathrm{var}}
//! \times N_{\mathrm{var}}$ blocks:
//! $$L_k x_{k-1} + D_k x_k + U_k x_{k+1} = b_k, \qquad k \in 0..N_z,$$
//! in $\lceil \log_2 N_z \rceil$ odd-even reduction levels rather than $N_z$
//! sequential Thomas elimination steps.
//!
//! # Algorithm
//!
//! Mirrors upstream MESA `mtx/private/bcyclic.f90` and
//! `star/private/star_bcyclic.f90` (`cycle_onestep`, `cycle_rhs`, `cycle_solve`)
//! in upstream's exact floating-point operation order (`#165`):
//!
//! At reduction level $s \ge 0$ with stride $p = 2^s$:
//! 1. **Odd-Row Normalization**: For every eliminated row $j = (2m + 1)p < N_z$
//!    (upstream 1-based even block index `ns = 2, 4, ...`), factor
//!    $D_j^{(s)} = P_j^{-1} L_j^{(D)} U_j^{(D)}$, negate the normalized
//!    off-diagonal blocks $\hat{L}_j = -(D_j^{(s)})^{-1} L_j^{(s)}$ and
//!    $\hat{U}_j = -(D_j^{(s)})^{-1} U_j^{(s)}$, and solve
//!    $\hat{b}_j = (D_j^{(s)})^{-1} b_j^{(s)}$.
//! 2. **Surviving-Row Schur Update**: For every surviving row $k = 2m p < N_z$
//!    (upstream 1-based odd block index `ns = 1, 3, ...`), update
//!    $D_k^{(s+1)} = D_k^{(s)} + U_k^{(s)} \hat{L}_{k+p} + L_k^{(s)} \hat{U}_{k-p}$
//!    via `my_gemm_plus_mm` (`umat0 * lnext` interleaved with `lmat0 * uprev`),
//!    $L_k^{(s+1)} = L_k^{(s)} \hat{L}_{k-p}$, $U_k^{(s+1)} = U_k^{(s)} \hat{U}_{k+p}$,
//!    and $b_k^{(s+1)} = b_k^{(s)} - U_k^{(s)} \hat{b}_{k+p} - L_k^{(s)} \hat{b}_{k-p}$
//!    via `my_gemv_mv`.
//! 3. **Root Solve & Backward Substitution**: Once $2^s \ge N_z$, solve row
//!    $k = 0$ via $x_0 = \left(D_0^{(s)}\right)^{-1} b_0^{(s)}$, then traverse
//!    levels $s = S-1 \dots 0$ in reverse via `my_gemv_p_mv`:
//!    $$x_j = \hat{b}_j + \hat{U}_j x_{j+p} + \hat{L}_j x_{j-p}.$$

use std::ops::Range;

use rayon::prelude::*;

use crate::block_tridiag::{
    add_block_mm, add_block_mv, add_two_block_mm, add_two_block_mv,
    check_blocks, sub_block_mv, sub_two_block_mv,
};
use crate::lapack::aux::{dlacpy, dlange, dlantr};
use crate::lapack::lu::{dgecon, dgerfs, dgesvx, dgetrs as lapack_dgetrs};
use crate::lapack::{dlamch, lsame, LapackError};
use crate::my_lapack95_unwired::{my_getf2, my_getrs};
use crate::MtxError;

/// An `A55` item of MESA's `formats` include: right-justified in 55 columns
/// (twin of `spyres_kap::op_mono::fortran_write::a55`, which this crate cannot
/// depend on).
fn fmt_a55(s: &str) -> String {
    format!("{s:>55}")
}

/// One `1PD26.16` item of MESA's `formats` include (twin of
/// `spyres_kap::op_mono::fortran_write::d26_16`).
fn fmt_d26_16(x: f64) -> String {
    if x.is_nan() {
        return format!("{:>26}", "NaN");
    }
    if x.is_infinite() {
        let s = if x > 0.0 { "Infinity" } else { "-Infinity" };
        return format!("{s:>26}");
    }
    let x = if x == 0.0 { 0.0 } else { x };
    let sci = format!("{x:.16e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let e: i32 = exp.parse().unwrap_or(0);
    let sign = if e < 0 { '-' } else { '+' };
    let ea = e.unsigned_abs();
    let num = if ea > 99 {
        format!("{mant}{sign}{ea:03}")
    } else {
        format!("{mant}D{sign}{ea:02}")
    };
    format!("{num:>26}")
}

/// Minimum number of active odd or even rows required to dispatch a cyclic
/// reduction level across the `rayon` thread pool.
const MIN_PARALLEL_ROWS: usize = 16;

/// Returns the flat slice range for shell `r` in a `(nz, nvar, nvar)` block
/// buffer (`blk_sz = nvar * nvar`).
#[inline]
const fn blk_range(r: usize, blk_sz: usize) -> Range<usize> {
    (r * blk_sz)..((r + 1) * blk_sz)
}

/// Returns the flat slice range for shell `r` in a `(nz, nvar)` vector buffer.
#[inline]
const fn vec_range(r: usize, nvar: usize) -> Range<usize> {
    (r * nvar)..((r + 1) * nvar)
}

/// Block product $C \leftarrow A B$ in upstream `my_gemm0_p1` order
/// (`mtx/public/mtx_solve_routines.inc:313-325`).
#[inline]
fn zero_then_add_block_mm(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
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
enum BlockKernels {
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
fn factor_block(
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
fn solve_block(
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
fn solve_block_cols(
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

/// Normalizes an eliminated matrix row $j = (2m + 1)p$ in place matching
/// `cycle_onestep` (`mtx/private/bcyclic.f90:349-385`,
/// `star/private/star_bcyclic.f90:262-355`): factors $D_j$ and stores
/// $\hat{L}_j = -D_j^{-1} L_j$ and $\hat{U}_j = -D_j^{-1} U_j$.
#[allow(clippy::too_many_arguments)]
fn normalize_odd_matrix(
    nvar: usize,
    has_right: bool,
    kernels: BlockKernels,
    l_j: &mut [f64],
    d_j: &mut [f64],
    u_j: &mut [f64],
    ipiv: &mut [usize],
) -> Result<(), MtxError> {
    factor_block(nvar, kernels, d_j, ipiv)?;
    solve_block_cols(nvar, kernels, d_j, ipiv, l_j)?;
    for val in l_j.iter_mut() {
        *val = -*val;
    }
    if has_right {
        solve_block_cols(nvar, kernels, d_j, ipiv, u_j)?;
        for val in u_j.iter_mut() {
            *val = -*val;
        }
    } else {
        u_j.fill(0.0);
    }
    Ok(())
}

fn map_lapack_err(err: &LapackError) -> MtxError {
    // Explicit errors for unported LAPACK paths (`nvar > 64`, `dgecon`
    // `anorm` / `scale != 1.0`, tracked in `#1240` under `#1064`).
    match err {
        LapackError::IllegalArgument { .. }
        | LapackError::UnportedPath { .. } => MtxError::InvalidParameter(
            "LAPACK DGESVX reported an illegal argument",
        ),
    }
}

#[inline]
fn transpose_square(n: usize, src: &[f64], dst: &mut [f64]) {
    for r in 0..n {
        for c in 0..n {
            dst[r + c * n] = src[r * n + c];
        }
    }
}

/// Dense diagonal factorization matching `factor_with_DGESVX`
/// (`star/private/star_bcyclic.f90:623-681`): copies row-major `mtx_f` into
/// column-major `a`, invokes Reference LAPACK `DGESVX(FACT='E'/'N', NRHS=0)`,
/// writes the equilibrated matrix back into row-major `mtx_equil` and the LU
/// factors into row-major `mtx_f`, and returns `(rcond, rpvgrw)`.
#[allow(clippy::too_many_arguments)]
fn factor_with_dgesvx(
    nvar: usize,
    row_idx: usize,
    use_equilibration: bool,
    mtx_equil: &mut [f64],
    mtx_f: &mut [f64],
    ipiv: &mut [usize],
    row_scale: &mut [f64],
    col_scale: &mut [f64],
    equed: &mut u8,
) -> Result<(f64, f64), MtxError> {
    let blk_sz = nvar * nvar;
    let mut a = vec![0.0_f64; blk_sz];
    let mut af = vec![0.0_f64; blk_sz];
    transpose_square(nvar, mtx_f, &mut a);
    let fact = if use_equilibration { b'E' } else { b'N' };
    let out = dgesvx(
        fact,
        b'N',
        nvar,
        0,
        &mut a,
        &mut af,
        ipiv,
        b'N',
        &[],
        &[],
        &mut [],
        &mut [],
    )
    .map_err(|e| map_lapack_err(&e))?;
    if out.info > 0 && out.info <= nvar {
        // `write(*,3) 'singular matrix for DGESVX', k, ierr` before
        // `mesa_error` (`star/private/star_bcyclic.f90:654-657`).
        println!(
            "{}{:>12}{:>12}",
            fmt_a55("singular matrix for DGESVX"),
            row_idx + 1,
            out.info
        );
        return Err(MtxError::SingularMatrix(row_idx));
    }
    // `ierr == nvar + 1` (`rcond < eps`) is non-fatal during `factor_with_DGESVX`
    // (`star/private/star_bcyclic.f90:658-661`), after its `write(*,2)` line.
    if out.info == nvar + 1 {
        println!(
            "{}{:>12}{}",
            fmt_a55("DGESVX reports bad matrix conditioning: k, rcond"),
            row_idx + 1,
            fmt_d26_16(out.rcond)
        );
    }
    transpose_square(nvar, &a, mtx_equil);
    transpose_square(nvar, &af, mtx_f);
    row_scale.copy_from_slice(&out.r);
    col_scale.copy_from_slice(&out.c);
    *equed = out.equed;
    Ok((out.rcond, out.rpvgrw))
}

/// Core `DGESVX(FACT='F', TRANS='N')` solver in column-major order matching
/// Reference LAPACK 3.12.0 (`SRC/dgesvx.f`) for `solve_with_DGESVX` and
/// `solve1_with_DGESVX` (`star/private/star_bcyclic.f90:849-894, 927-967`).
#[allow(clippy::too_many_arguments)]
fn dgesvx_factored_col_major(
    nvar: usize,
    nrhs: usize,
    row_idx: usize,
    a_col: &[f64],
    af_col: &[f64],
    ipiv: &[usize],
    equed: u8,
    row_scale: &[f64],
    col_scale: &[f64],
    b_col: &mut [f64],
    x_col: &mut [f64],
) -> Result<(), MtxError> {
    let rowequ = lsame(equed, b'R') || lsame(equed, b'B');
    let colequ = lsame(equed, b'C') || lsame(equed, b'B');
    if rowequ {
        for c in 0..nrhs {
            for r in 0..nvar {
                b_col[r + c * nvar] *= row_scale[r];
            }
        }
    }
    let anorm = dlange(b'1', nvar, nvar, a_col, nvar)
        .map_err(|e| map_lapack_err(&e))?;
    let _rpvgrw = dlantr(b'M', b'U', b'N', nvar, nvar, af_col, nvar)
        .map_err(|e| map_lapack_err(&e))?;
    let (rcond, _) = dgecon(b'1', nvar, af_col, nvar, anorm)
        .map_err(|e| map_lapack_err(&e))?;
    dlacpy(b'F', nvar, nrhs, b_col, nvar, x_col, nvar);
    lapack_dgetrs(b'N', nvar, nrhs, af_col, nvar, ipiv, x_col, nvar)
        .map_err(|e| map_lapack_err(&e))?;
    dgerfs(
        b'N', nvar, nrhs, a_col, nvar, af_col, nvar, ipiv, b_col, nvar, x_col,
        nvar,
    )
    .map_err(|e| map_lapack_err(&e))?;
    if colequ {
        for c in 0..nrhs {
            for r in 0..nvar {
                x_col[r + c * nvar] *= col_scale[r];
            }
        }
    }
    // Reference LAPACK 3.12.0 `SRC/dgesvx.f` tests only `RCOND .LT. EPS`.
    if rcond < dlamch::EPS {
        return Err(MtxError::SingularMatrix(row_idx));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve_with_dgesvx(
    nvar: usize,
    row_idx: usize,
    mtx_equil: &[f64],
    mtx_f: &[f64],
    ipiv: &[usize],
    equed: u8,
    row_scale: &[f64],
    col_scale: &[f64],
    x_mtx_row_major: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = nvar * nvar;
    let mut a_col = vec![0.0_f64; blk_sz];
    let mut af_col = vec![0.0_f64; blk_sz];
    let mut b_col = vec![0.0_f64; blk_sz];
    let mut x_col = vec![0.0_f64; blk_sz];
    transpose_square(nvar, mtx_equil, &mut a_col);
    transpose_square(nvar, mtx_f, &mut af_col);
    transpose_square(nvar, x_mtx_row_major, &mut b_col);
    if let Err(e) = dgesvx_factored_col_major(
        nvar, nvar, row_idx, &a_col, &af_col, ipiv, equed, row_scale,
        col_scale, &mut b_col, &mut x_col,
    ) {
        // `write(*,2) 'solve_with_DGESVX failed', k`
        // (`star/private/star_bcyclic.f90:883-885`).
        println!("{}{:>12}", fmt_a55("solve_with_DGESVX failed"), row_idx + 1);
        return Err(e);
    }
    transpose_square(nvar, &x_col, x_mtx_row_major);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve1_with_dgesvx(
    nvar: usize,
    row_idx: usize,
    mtx_equil: &[f64],
    mtx_f: &[f64],
    ipiv: &[usize],
    equed: u8,
    row_scale: &[f64],
    col_scale: &[f64],
    x_vec: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = nvar * nvar;
    let mut a_col = vec![0.0_f64; blk_sz];
    let mut af_col = vec![0.0_f64; blk_sz];
    let mut b_col = x_vec.to_vec();
    let mut x_col = vec![0.0_f64; nvar];
    transpose_square(nvar, mtx_equil, &mut a_col);
    transpose_square(nvar, mtx_f, &mut af_col);
    dgesvx_factored_col_major(
        nvar, 1, row_idx, &a_col, &af_col, ipiv, equed, row_scale, col_scale,
        &mut b_col, &mut x_col,
    )?;
    x_vec.copy_from_slice(&x_col);
    Ok(())
}

/// Normalizes an eliminated matrix row $j = (2m + 1)p$ using `DGESVX`
/// (`star/private/star_bcyclic.f90:280-295, 312-355, 623-681, 849-894`).
#[allow(clippy::too_many_arguments)]
fn normalize_odd_matrix_dgesvx(
    nvar: usize,
    row_idx: usize,
    has_right: bool,
    use_equilibration: bool,
    l_j: &mut [f64],
    d_equil_j: &mut [f64],
    d_f_j: &mut [f64],
    u_j: &mut [f64],
    ipiv: &mut [usize],
    row_scale: &mut [f64],
    col_scale: &mut [f64],
    equed: &mut u8,
) -> Result<(f64, f64), MtxError> {
    let (rcond, rpvgrw) = factor_with_dgesvx(
        nvar,
        row_idx,
        use_equilibration,
        d_equil_j,
        d_f_j,
        ipiv,
        row_scale,
        col_scale,
        equed,
    )?;
    solve_with_dgesvx(
        nvar, row_idx, d_equil_j, d_f_j, ipiv, *equed, row_scale, col_scale,
        l_j,
    )?;
    for val in l_j.iter_mut() {
        *val = -*val;
    }
    if has_right {
        solve_with_dgesvx(
            nvar, row_idx, d_equil_j, d_f_j, ipiv, *equed, row_scale,
            col_scale, u_j,
        )?;
        for val in u_j.iter_mut() {
            *val = -*val;
        }
    } else {
        u_j.fill(0.0);
    }
    Ok((rcond, rpvgrw))
}

/// Normalizes an eliminated matrix row $j = (2m + 1)p$ in place for the
/// one-shot [`solve_block_tridiag_bcyclic`] with the `mtx/private/bcyclic.f90`
/// kernels: `cycle_onestep` (`mtx/private/bcyclic.f90:349-385`) factors $D_j$,
/// solves and negates $\hat{L}_j = -D_j^{-1} L_j$ and
/// $\hat{U}_j = -D_j^{-1} U_j$, and `cycle_rhs` (`mtx/private/bcyclic.f90:486`)
/// solves $\hat{b}_j = D_j^{-1} b_j$.
#[allow(clippy::too_many_arguments)]
fn normalize_odd_row(
    nvar: usize,
    has_right: bool,
    l_j: &mut [f64],
    d_j: &mut [f64],
    u_j: &mut [f64],
    b_j: &mut [f64],
    ipiv: &mut [usize],
) -> Result<(), MtxError> {
    let kernels = BlockKernels::MyLapack95;
    normalize_odd_matrix(nvar, has_right, kernels, l_j, d_j, u_j, ipiv)?;
    solve_block(nvar, kernels, d_j, ipiv, b_j)
}

/// Computes the Schur complement matrix update for surviving row $k = 2m p$ from
/// normalized neighbors $k - p$ and $k + p$ in upstream `cycle_onestep` order
/// (`mtx/private/bcyclic.f90:400-452`).
#[allow(clippy::too_many_arguments)]
fn update_even_matrix(
    nvar: usize,
    k: usize,
    stride: usize,
    nz: usize,
    l_cur: &[f64],
    u_cur: &[f64],
    d_k: &mut [f64],
    l_next: &mut [f64],
    u_next: &mut [f64],
) {
    let blk_sz = nvar * nvar;
    let l_k = &l_cur[blk_range(k, blk_sz)];
    let u_k = &u_cur[blk_range(k, blk_sz)];

    let has_left = k >= stride;
    let has_right = k + stride < nz;

    if k >= 2 * stride {
        let l_jm = &l_cur[blk_range(k - stride, blk_sz)];
        zero_then_add_block_mm(nvar, l_k, l_jm, l_next);
    } else {
        l_next.fill(0.0);
    }

    if k + 2 * stride < nz {
        let u_jp = &u_cur[blk_range(k + stride, blk_sz)];
        zero_then_add_block_mm(nvar, u_k, u_jp, u_next);
    } else {
        u_next.fill(0.0);
    }

    match (has_right, has_left) {
        (true, true) => {
            let l_jp = &l_cur[blk_range(k + stride, blk_sz)];
            let u_jm = &u_cur[blk_range(k - stride, blk_sz)];
            add_two_block_mm(nvar, u_k, l_jp, l_k, u_jm, d_k);
        }
        (true, false) => {
            add_block_mm(nvar, u_k, &l_cur[blk_range(k + stride, blk_sz)], d_k);
        }
        (false, true) => {
            add_block_mm(nvar, l_k, &u_cur[blk_range(k - stride, blk_sz)], d_k);
        }
        (false, false) => {}
    }
}

/// Computes the forward RHS update for surviving row $k = 2m p$ from solved
/// neighbors $k - p$ and $k + p$ in upstream `cycle_rhs` order
/// (`mtx/private/bcyclic.f90:495-525`).
#[allow(clippy::too_many_arguments)]
fn update_even_rhs(
    nvar: usize,
    k: usize,
    stride: usize,
    nz: usize,
    l_k: &[f64],
    u_k: &[f64],
    b_cur: &[f64],
    b_next: &mut [f64],
) {
    b_next.copy_from_slice(&b_cur[vec_range(k, nvar)]);
    let has_left = k >= stride;
    let has_right = k + stride < nz;
    match (has_right, has_left) {
        (true, true) => {
            let b_jp = &b_cur[vec_range(k + stride, nvar)];
            let b_jm = &b_cur[vec_range(k - stride, nvar)];
            sub_two_block_mv(u_k, b_jp, l_k, b_jm, b_next);
        }
        (true, false) => {
            sub_block_mv(u_k, &b_cur[vec_range(k + stride, nvar)], b_next);
        }
        (false, true) => {
            sub_block_mv(l_k, &b_cur[vec_range(k - stride, nvar)], b_next);
        }
        (false, false) => {}
    }
}

/// Computes the Schur complement update for surviving row $k = 2m p$ from
/// normalized neighbors $k - p$ and $k + p$ in upstream `cycle_onestep` /
/// `cycle_rhs` order (`star/private/star_bcyclic.f90:402-426, 506-524`).
#[allow(clippy::too_many_arguments)]
fn update_even_row(
    nvar: usize,
    k: usize,
    stride: usize,
    nz: usize,
    l_cur: &[f64],
    u_cur: &[f64],
    b_cur: &[f64],
    d_k: &mut [f64],
    l_next: &mut [f64],
    u_next: &mut [f64],
    b_next: &mut [f64],
) {
    let blk_sz = nvar * nvar;
    update_even_matrix(nvar, k, stride, nz, l_cur, u_cur, d_k, l_next, u_next);
    update_even_rhs(
        nvar,
        k,
        stride,
        nz,
        &l_cur[blk_range(k, blk_sz)],
        &u_cur[blk_range(k, blk_sz)],
        b_cur,
        b_next,
    );
}

/// In-place backward substitution across reduction strides in reverse order
/// matching `cycle_solve` (`mtx/private/bcyclic.f90:541-582`).
fn back_substitute_bcyclic(
    nvar: usize,
    nz: usize,
    strides: &[usize],
    l_work: &[f64],
    u_work: &[f64],
    x: &mut [f64],
) {
    let blk_sz = nvar * nvar;
    for &p in strides.iter().rev() {
        let step = 2 * p;
        let n_odd = (nz.saturating_sub(p)).div_ceil(step);
        for m in 0..n_odd {
            let j = (2 * m + 1) * p;
            let jm = j - p;
            let (left, rest) = x.split_at_mut(j * nvar);
            let (x_j, right) = rest.split_at_mut(nvar);
            let l_hat = &l_work[blk_range(j, blk_sz)];
            let x_prev = &left[vec_range(jm, nvar)];
            if j + p < nz {
                let right_off = (p - 1) * nvar;
                let u_hat = &u_work[blk_range(j, blk_sz)];
                let x_next = &right[right_off..right_off + nvar];
                add_two_block_mv(u_hat, x_next, l_hat, x_prev, x_j);
            } else {
                add_block_mv(l_hat, x_prev, x_j);
            }
        }
    }
}

/// Options controlling optional LAPACK `DGESVX` dense-block factorization and
/// iterative refinement inside [`bcyclic_factor_with_options`] and
/// [`bcyclic_solve`] (`star/private/star_bcyclic.f90:71, 608-681, 835-967`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BcyclicDgesvxOptions {
    /// Use LAPACK `DGESVX` (`FACT = 'E'/'N'` on factor, `'F'` on solve) instead
    /// of `my_getf2` / `my_getrs1` (`use_DGESVX_in_bcyclic`).
    pub use_dgesvx: bool,
    /// Enable row/column equilibration (`FACT = 'E'`) in `DGESVX`
    /// (`use_equilibration_in_DGESVX`).
    pub use_equilibration: bool,
    /// Track the minimum reciprocal condition number `rcond` across factored
    /// blocks (`report_min_rcond_from_DGESXV`).
    pub report_min_rcond: bool,
}

/// Conditioning summary recorded when `DGESVX` runs with `report_min_rcond`
/// (`star/private/star_bcyclic.f90:71-72, 186-189, 673-679`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DgesvxDiagnostics {
    /// Minimum reciprocal 1-norm condition number across all factored blocks.
    pub min_rcond: f64,
    /// 0-based shell index achieving `min_rcond`.
    pub min_rcond_row: usize,
    /// Reciprocal pivot growth factor (`WORK(1)`) at `min_rcond_row`.
    pub rpvgrw: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct DgesvxFactorMeta {
    d_equil: Vec<f64>,
    r_scale: Vec<f64>,
    c_scale: Vec<f64>,
    equed: Vec<u8>,
    diagnostics: Option<DgesvxDiagnostics>,
}

/// Reusable cyclic-reduction LU factorization produced by [`bcyclic_factor`],
/// storing per-level odd/even block factors (`odd_storage`) for repeated
/// solves via [`bcyclic_solve`] (`mtx/private/bcyclic.f90:44-270`,
/// `star/private/star_bcyclic.f90:43-200`).
#[derive(Debug, Clone, PartialEq)]
pub struct BcyclicFactorization {
    nvar: usize,
    nz: usize,
    blk_sz: usize,
    strides: Vec<usize>,
    l_work: Vec<f64>,
    d_work: Vec<f64>,
    u_work: Vec<f64>,
    ipiv_work: Vec<usize>,
    level_even_l: Vec<Vec<f64>>,
    level_even_u: Vec<Vec<f64>>,
    dgesvx_meta: Option<DgesvxFactorMeta>,
    kernels: BlockKernels,
}

impl BcyclicFactorization {
    /// Returns the number of variables per block (`nvar`).
    #[must_use]
    pub const fn nvar(&self) -> usize {
        self.nvar
    }

    /// Returns the number of block rows (`nz`).
    #[must_use]
    pub const fn nz(&self) -> usize {
        self.nz
    }

    /// Returns `DGESVX` minimum condition-number diagnostics when
    /// `use_dgesvx && report_min_rcond` was enabled during factorization.
    #[must_use]
    pub fn dgesvx_diagnostics(&self) -> Option<DgesvxDiagnostics> {
        self.dgesvx_meta.as_ref().and_then(|m| m.diagnostics)
    }

    /// Solves $A x = b$ for right-hand side `rhs` without mutating the caller
    /// slice, using `bcyclic_solve`.
    ///
    /// # Errors
    ///
    /// Propagates any dimension, non-finite, or singular error from
    /// [`bcyclic_solve`].
    pub fn solve(
        &self,
        rhs: &[f64],
        parallel: bool,
    ) -> Result<Vec<f64>, MtxError> {
        let mut x = rhs.to_vec();
        bcyclic_solve(self, &mut x, parallel)?;
        Ok(x)
    }
}

/// Factors a `(nz, nvar, nvar)` block-tridiagonal matrix for repeated solves
/// with [`bcyclic_solve`], matching upstream `mtx/private/bcyclic.f90:44-165`
/// (`bcyclic_factor`), with that file's dense kernels `my_getf2` / `my_getrs`
/// of `mtx/private/my_lapack95.f90` (`#1616`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`], or [`MtxError::SingularMatrix`]
/// `(info - 1)` when `my_getf2` returns a nonzero `info` (an exactly zero
/// pivot in the last column of a diagonal block or Schur complement).
/// Non-finite values follow IEEE-754 propagation.
pub fn bcyclic_factor(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    parallel: bool,
) -> Result<BcyclicFactorization, MtxError> {
    factor_with_kernels(
        nvar,
        nz,
        lblk,
        dblk,
        ublk,
        parallel,
        BcyclicDgesvxOptions::default(),
        BlockKernels::MyLapack95,
    )
}

/// Factors a `(nz, nvar, nvar)` block-tridiagonal matrix as the stellar
/// solver's `star/private/star_bcyclic.f90:43-200` does: with `DGESVX` when
/// `options.use_dgesvx`, otherwise with `my_getf2` / `my_getrs1` of
/// `mtx/public/mtx_solve_routines.inc` (`dense_factor`, `dense_solve`,
/// `dense_solve1`, `#1453`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`], [`MtxError::InvalidParameter`], or
/// [`MtxError::SingularMatrix`]`(info - 1)` when `my_getf2` returns a nonzero
/// `info`. Non-finite values follow IEEE-754 propagation.
pub fn bcyclic_factor_with_options(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    parallel: bool,
    options: BcyclicDgesvxOptions,
) -> Result<BcyclicFactorization, MtxError> {
    factor_with_kernels(
        nvar,
        nz,
        lblk,
        dblk,
        ublk,
        parallel,
        options,
        BlockKernels::StarSolveRoutines,
    )
}

#[allow(clippy::too_many_arguments)]
fn factor_with_kernels(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    parallel: bool,
    options: BcyclicDgesvxOptions,
    kernels: BlockKernels,
) -> Result<BcyclicFactorization, MtxError> {
    let blk_sz = check_blocks(nvar, nz, lblk, dblk, ublk)?;

    let mut l_work = lblk.to_vec();
    let mut d_work = dblk.to_vec();
    let mut u_work = ublk.to_vec();
    let mut l_tmp = vec![0.0_f64; nz * blk_sz];
    let mut u_tmp = vec![0.0_f64; nz * blk_sz];
    let mut ipiv_work = vec![0usize; nz * nvar];

    let mut d_equil = if options.use_dgesvx {
        dblk.to_vec()
    } else {
        Vec::new()
    };
    let mut r_scale = if options.use_dgesvx {
        vec![0.0_f64; nz * nvar]
    } else {
        Vec::new()
    };
    let mut c_scale = if options.use_dgesvx {
        vec![0.0_f64; nz * nvar]
    } else {
        Vec::new()
    };
    let mut equed = if options.use_dgesvx {
        vec![b'N'; nz]
    } else {
        Vec::new()
    };
    // `min_rcond_from_DGESVX = 1d99` (`star/private/star_bcyclic.f90:70-71`),
    // lowered in factorization order under `rcond < min`
    // (`:673-679`): `(min_rcond, 0-based row, rpgfac)`.
    let track_rcond = options.use_dgesvx && options.report_min_rcond;
    let mut rcond_min: (f64, Option<usize>, f64) = (1.0e99_f64, None, 0.0);
    let mut note_rcond = |row: usize, (rc, rp): (f64, f64)| {
        if track_rcond && rc < rcond_min.0 {
            rcond_min = (rc, Some(row), rp);
        }
    };

    let mut stride = 1usize;
    let mut strides = Vec::new();
    let mut level_even_l = Vec::new();
    let mut level_even_u = Vec::new();

    while stride < nz {
        strides.push(stride);
        let step = 2 * stride;
        let n_even = nz.div_ceil(step);
        let mut even_l = vec![0.0_f64; n_even * blk_sz];
        let mut even_u = vec![0.0_f64; n_even * blk_sz];
        for m in 0..n_even {
            let k = 2 * m * stride;
            let src = blk_range(k, blk_sz);
            let dst = blk_range(m, blk_sz);
            even_l[dst.clone()].copy_from_slice(&l_work[src.clone()]);
            even_u[dst].copy_from_slice(&u_work[src]);
        }
        level_even_l.push(even_l);
        level_even_u.push(even_u);

        let n_odd = (nz.saturating_sub(stride)).div_ceil(step);
        if options.use_dgesvx {
            for m in 0..n_odd {
                let j = (2 * m + 1) * stride;
                let pair = normalize_odd_matrix_dgesvx(
                    nvar,
                    j,
                    j + stride < nz,
                    options.use_equilibration,
                    &mut l_work[blk_range(j, blk_sz)],
                    &mut d_equil[blk_range(j, blk_sz)],
                    &mut d_work[blk_range(j, blk_sz)],
                    &mut u_work[blk_range(j, blk_sz)],
                    &mut ipiv_work[vec_range(j, nvar)],
                    &mut r_scale[vec_range(j, nvar)],
                    &mut c_scale[vec_range(j, nvar)],
                    &mut equed[j],
                )?;
                note_rcond(j, pair);
            }
        } else if parallel && n_odd >= MIN_PARALLEL_ROWS {
            let blk_step = step * blk_sz;
            let vec_step = step * nvar;
            let b_off = stride * blk_sz;
            let v_off = stride * nvar;
            l_work
                .par_chunks_mut(blk_step)
                .zip(d_work.par_chunks_mut(blk_step))
                .zip(u_work.par_chunks_mut(blk_step))
                .zip(ipiv_work.par_chunks_mut(vec_step))
                .enumerate()
                .try_for_each(|(m, (((l_c, d_c), u_c), ipiv_c))| {
                    let j = (2 * m + 1) * stride;
                    if j >= nz {
                        return Ok(());
                    }
                    normalize_odd_matrix(
                        nvar,
                        j + stride < nz,
                        kernels,
                        &mut l_c[b_off..b_off + blk_sz],
                        &mut d_c[b_off..b_off + blk_sz],
                        &mut u_c[b_off..b_off + blk_sz],
                        &mut ipiv_c[v_off..v_off + nvar],
                    )
                })?;
        } else {
            for m in 0..n_odd {
                let j = (2 * m + 1) * stride;
                normalize_odd_matrix(
                    nvar,
                    j + stride < nz,
                    kernels,
                    &mut l_work[blk_range(j, blk_sz)],
                    &mut d_work[blk_range(j, blk_sz)],
                    &mut u_work[blk_range(j, blk_sz)],
                    &mut ipiv_work[vec_range(j, nvar)],
                )?;
            }
        }

        if parallel && n_even >= MIN_PARALLEL_ROWS {
            let blk_step = step * blk_sz;
            d_work
                .par_chunks_mut(blk_step)
                .zip(l_tmp.par_chunks_mut(blk_step))
                .zip(u_tmp.par_chunks_mut(blk_step))
                .enumerate()
                .for_each(|(m, ((dk_c, ln_c), un_c))| {
                    let k = 2 * m * stride;
                    update_even_matrix(
                        nvar,
                        k,
                        stride,
                        nz,
                        &l_work,
                        &u_work,
                        &mut dk_c[..blk_sz],
                        &mut ln_c[..blk_sz],
                        &mut un_c[..blk_sz],
                    );
                });
        } else {
            for m in 0..n_even {
                let k = 2 * m * stride;
                let bs = blk_range(k, blk_sz);
                update_even_matrix(
                    nvar,
                    k,
                    stride,
                    nz,
                    &l_work,
                    &u_work,
                    &mut d_work[bs.clone()],
                    &mut l_tmp[bs.clone()],
                    &mut u_tmp[bs],
                );
            }
        }
        for m in 0..n_even {
            let k = 2 * m * stride;
            let bs = blk_range(k, blk_sz);
            l_work[bs.clone()].copy_from_slice(&l_tmp[bs.clone()]);
            u_work[bs.clone()].copy_from_slice(&u_tmp[bs]);
        }

        stride = step;
    }

    if options.use_dgesvx {
        let pair = factor_with_dgesvx(
            nvar,
            0,
            options.use_equilibration,
            &mut d_equil[0..blk_sz],
            &mut d_work[0..blk_sz],
            &mut ipiv_work[0..nvar],
            &mut r_scale[0..nvar],
            &mut c_scale[0..nvar],
            &mut equed[0],
        )?;
        note_rcond(0, pair);
    } else {
        // Row 1 (`star/private/star_bcyclic.f90:153-169`,
        // `mtx/private/bcyclic.f90:141-150`).
        factor_block(
            nvar,
            kernels,
            &mut d_work[0..blk_sz],
            &mut ipiv_work[0..nvar],
        )
        .inspect_err(|_| match kernels {
            // `write(*,*) 'dense_factor failed'`
            // (`star/private/star_bcyclic.f90:171-175`).
            BlockKernels::StarSolveRoutines => println!(" dense_factor failed"),
            // `write(*,*) 'row 1 factor failed in bcyclic_factor'`
            // (`mtx/private/bcyclic.f90:146-150`).
            BlockKernels::MyLapack95 => {
                println!(" row 1 factor failed in bcyclic_factor");
            }
        })?;
    }

    let dgesvx_meta = if options.use_dgesvx {
        let diagnostics = if options.report_min_rcond {
            let (min_rcond, min_row, min_rpvgrw) = rcond_min;
            // No `rcond < 1d99` (every `rcond` NaN) leaves
            // `k_min_rcond_from_DGESVX` and `rpgfac` unset before the report
            // line reads them (`star/private/star_bcyclic.f90:186-189`); there
            // is no defined value to reproduce (#169).
            let Some(min_row) = min_row else {
                return Err(MtxError::InvalidParameter(
                    "report_min_rcond_from_DGESXV: no rcond below 1d99, so \
                     k_min_rcond_from_DGESVX is unset (star_bcyclic.f90:186-189)",
                ));
            };
            Some(DgesvxDiagnostics {
                min_rcond,
                min_rcond_row: min_row,
                rpvgrw: min_rpvgrw,
            })
        } else {
            None
        };
        Some(DgesvxFactorMeta {
            d_equil,
            r_scale,
            c_scale,
            equed,
            diagnostics,
        })
    } else {
        None
    };

    Ok(BcyclicFactorization {
        nvar,
        nz,
        blk_sz,
        strides,
        l_work,
        d_work,
        u_work,
        ipiv_work,
        level_even_l,
        level_even_u,
        dgesvx_meta,
        kernels,
    })
}

/// Solves a block-tridiagonal system in-place using a precomputed
/// [`BcyclicFactorization`], matching upstream `mtx/private/bcyclic.f90:168-270`
/// (`bcyclic_solve`).
///
/// Produces bit-identical (`0-ULP`) solutions to [`solve_block_tridiag_bcyclic`]
/// while reusing the cyclic-reduction LU factorization across multiple right-hand
/// sides.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `rhs.len() != nz * nvar`, or
/// propagates any `my_getrs` dimension error. Non-finite values follow IEEE-754
/// propagation.
pub fn bcyclic_solve(
    factor: &BcyclicFactorization,
    rhs: &mut [f64],
    parallel: bool,
) -> Result<(), MtxError> {
    let nvar = factor.nvar;
    let nz = factor.nz;
    let blk_sz = factor.blk_sz;
    if rhs.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "rhs length mismatch in bcyclic_solve",
        ));
    }

    let mut b_tmp = vec![0.0_f64; nz * nvar];
    for (lvl, &stride) in factor.strides.iter().enumerate() {
        let step = 2 * stride;
        let n_odd = (nz.saturating_sub(stride)).div_ceil(step);
        if let Some(ref meta) = factor.dgesvx_meta {
            for m in 0..n_odd {
                let j = (2 * m + 1) * stride;
                solve1_with_dgesvx(
                    nvar,
                    j,
                    &meta.d_equil[blk_range(j, blk_sz)],
                    &factor.d_work[blk_range(j, blk_sz)],
                    &factor.ipiv_work[vec_range(j, nvar)],
                    meta.equed[j],
                    &meta.r_scale[vec_range(j, nvar)],
                    &meta.c_scale[vec_range(j, nvar)],
                    &mut rhs[vec_range(j, nvar)],
                )?;
            }
        } else if parallel && n_odd >= MIN_PARALLEL_ROWS {
            let vec_step = step * nvar;
            let v_off = stride * nvar;
            rhs.par_chunks_mut(vec_step).enumerate().try_for_each(
                |(m, b_c)| {
                    let j = (2 * m + 1) * stride;
                    if j >= nz {
                        return Ok(());
                    }
                    solve_block(
                        nvar,
                        factor.kernels,
                        &factor.d_work[blk_range(j, blk_sz)],
                        &factor.ipiv_work[vec_range(j, nvar)],
                        &mut b_c[v_off..v_off + nvar],
                    )
                },
            )?;
        } else {
            for m in 0..n_odd {
                let j = (2 * m + 1) * stride;
                solve_block(
                    nvar,
                    factor.kernels,
                    &factor.d_work[blk_range(j, blk_sz)],
                    &factor.ipiv_work[vec_range(j, nvar)],
                    &mut rhs[vec_range(j, nvar)],
                )?;
            }
        }

        let n_even = nz.div_ceil(step);
        let even_l = &factor.level_even_l[lvl];
        let even_u = &factor.level_even_u[lvl];
        if parallel && n_even >= MIN_PARALLEL_ROWS {
            let vec_step = step * nvar;
            b_tmp
                .par_chunks_mut(vec_step)
                .enumerate()
                .for_each(|(m, bn_c)| {
                    let k = 2 * m * stride;
                    let bs = blk_range(m, blk_sz);
                    update_even_rhs(
                        nvar,
                        k,
                        stride,
                        nz,
                        &even_l[bs.clone()],
                        &even_u[bs],
                        rhs,
                        &mut bn_c[..nvar],
                    );
                });
        } else {
            for m in 0..n_even {
                let k = 2 * m * stride;
                let bs = blk_range(m, blk_sz);
                let vs = vec_range(k, nvar);
                update_even_rhs(
                    nvar,
                    k,
                    stride,
                    nz,
                    &even_l[bs.clone()],
                    &even_u[bs],
                    rhs,
                    &mut b_tmp[vs],
                );
            }
        }
        for m in 0..n_even {
            let k = 2 * m * stride;
            let vs = vec_range(k, nvar);
            rhs[vs.clone()].copy_from_slice(&b_tmp[vs]);
        }
    }

    let root = if let Some(ref meta) = factor.dgesvx_meta {
        solve1_with_dgesvx(
            nvar,
            0,
            &meta.d_equil[0..blk_sz],
            &factor.d_work[0..blk_sz],
            &factor.ipiv_work[0..nvar],
            meta.equed[0],
            &meta.r_scale[0..nvar],
            &meta.c_scale[0..nvar],
            &mut rhs[0..nvar],
        )
    } else {
        solve_block(
            nvar,
            factor.kernels,
            &factor.d_work[0..blk_sz],
            &factor.ipiv_work[0..nvar],
            &mut rhs[0..nvar],
        )
    };
    if let Err(e) = root {
        // `write(*,*) 'failed in my_getrs1'`
        // (`star/private/star_bcyclic.f90:768-773`).
        println!(" failed in my_getrs1");
        return Err(e);
    }

    back_substitute_bcyclic(
        nvar,
        nz,
        &factor.strides,
        &factor.l_work,
        &factor.u_work,
        rhs,
    );
    Ok(())
}

/// Solves a block-tridiagonal system $A x = b$ using Hirshman et al. (2010)
/// odd-even block cyclic reduction (`bcyclic`).
///
/// When `parallel` is `true`, odd-row block factorizations and even-row Schur
/// updates at each reduction level with at least `16` active rows execute in
/// parallel across the enclosing `rayon` thread pool.
///
/// # Arguments
/// * `nvar` - Number of variables per shell ($N_{\mathrm{var}} \ge 1$).
/// * `nz` - Number of radial shells ($N_z \ge 1$).
/// * `lblk` - Sub-diagonal blocks of shape `(nz, nvar, nvar)`.
/// * `dblk` - Diagonal blocks of shape `(nz, nvar, nvar)`.
/// * `ublk` - Super-diagonal blocks of shape `(nz, nvar, nvar)`.
/// * `rhs` - Right-hand side vector of length `nz * nvar`.
/// * `parallel` - Whether to parallelize each cyclic reduction level with
///   `rayon`.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::SingularMatrix`]
/// (carrying the 0-based singular shell index) if any diagonal block is
/// singular. Non-finite values follow IEEE-754 propagation.
pub fn solve_block_tridiag_bcyclic(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    rhs: &[f64],
    parallel: bool,
) -> Result<Vec<f64>, MtxError> {
    let blk_sz = check_blocks(nvar, nz, lblk, dblk, ublk)?;
    if rhs.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "rhs length mismatch in solve_block_tridiag_bcyclic",
        ));
    }

    let mut l_work = lblk.to_vec();
    let mut d_work = dblk.to_vec();
    let mut u_work = ublk.to_vec();
    let mut b_work = rhs.to_vec();
    let mut l_tmp = vec![0.0_f64; nz * blk_sz];
    let mut u_tmp = vec![0.0_f64; nz * blk_sz];
    let mut b_tmp = vec![0.0_f64; nz * nvar];
    let mut ipiv_work = vec![0usize; nz * nvar];

    let mut stride = 1usize;
    let mut strides = Vec::new();

    while stride < nz {
        strides.push(stride);
        let step = 2 * stride;
        let n_odd = (nz.saturating_sub(stride)).div_ceil(step);

        // Step 1: Normalize odd multiples j = (2m + 1) * stride in-place.
        if parallel && n_odd >= MIN_PARALLEL_ROWS {
            let blk_step = step * blk_sz;
            let vec_step = step * nvar;
            let b_off = stride * blk_sz;
            let v_off = stride * nvar;
            l_work
                .par_chunks_mut(blk_step)
                .zip(d_work.par_chunks_mut(blk_step))
                .zip(u_work.par_chunks_mut(blk_step))
                .zip(b_work.par_chunks_mut(vec_step))
                .zip(ipiv_work.par_chunks_mut(vec_step))
                .enumerate()
                .try_for_each(|(m, ((((l_c, d_c), u_c), b_c), ipiv_c))| {
                    let j = (2 * m + 1) * stride;
                    if j >= nz {
                        return Ok(());
                    }
                    normalize_odd_row(
                        nvar,
                        j + stride < nz,
                        &mut l_c[b_off..b_off + blk_sz],
                        &mut d_c[b_off..b_off + blk_sz],
                        &mut u_c[b_off..b_off + blk_sz],
                        &mut b_c[v_off..v_off + nvar],
                        &mut ipiv_c[v_off..v_off + nvar],
                    )
                })?;
        } else {
            for m in 0..n_odd {
                let j = (2 * m + 1) * stride;
                normalize_odd_row(
                    nvar,
                    j + stride < nz,
                    &mut l_work[blk_range(j, blk_sz)],
                    &mut d_work[blk_range(j, blk_sz)],
                    &mut u_work[blk_range(j, blk_sz)],
                    &mut b_work[vec_range(j, nvar)],
                    &mut ipiv_work[vec_range(j, nvar)],
                )?;
            }
        }

        // Step 2: Schur complement update on even multiples k = 2m * stride.
        let n_even = nz.div_ceil(step);
        if parallel && n_even >= MIN_PARALLEL_ROWS {
            let blk_step = step * blk_sz;
            let vec_step = step * nvar;
            d_work
                .par_chunks_mut(blk_step)
                .zip(l_tmp.par_chunks_mut(blk_step))
                .zip(u_tmp.par_chunks_mut(blk_step))
                .zip(b_tmp.par_chunks_mut(vec_step))
                .enumerate()
                .for_each(|(m, (((dk_c, ln_c), un_c), bn_c))| {
                    let k = 2 * m * stride;
                    update_even_row(
                        nvar,
                        k,
                        stride,
                        nz,
                        &l_work,
                        &u_work,
                        &b_work,
                        &mut dk_c[..blk_sz],
                        &mut ln_c[..blk_sz],
                        &mut un_c[..blk_sz],
                        &mut bn_c[..nvar],
                    );
                });
        } else {
            for m in 0..n_even {
                let k = 2 * m * stride;
                let bs = blk_range(k, blk_sz);
                let vs = vec_range(k, nvar);
                update_even_row(
                    nvar,
                    k,
                    stride,
                    nz,
                    &l_work,
                    &u_work,
                    &b_work,
                    &mut d_work[bs.clone()],
                    &mut l_tmp[bs.clone()],
                    &mut u_tmp[bs],
                    &mut b_tmp[vs],
                );
            }
        }
        for m in 0..n_even {
            let k = 2 * m * stride;
            let bs = blk_range(k, blk_sz);
            let vs = vec_range(k, nvar);
            l_work[bs.clone()].copy_from_slice(&l_tmp[bs.clone()]);
            u_work[bs.clone()].copy_from_slice(&u_tmp[bs]);
            b_work[vs.clone()].copy_from_slice(&b_tmp[vs]);
        }

        stride = step;
    }

    // Step 3: Solve root shell k = 0 (`mtx/private/bcyclic.f90:141-150, 238`).
    factor_block(
        nvar,
        BlockKernels::MyLapack95,
        &mut d_work[0..blk_sz],
        &mut ipiv_work[0..nvar],
    )?;
    solve_block(
        nvar,
        BlockKernels::MyLapack95,
        &d_work[0..blk_sz],
        &ipiv_work[0..nvar],
        &mut b_work[0..nvar],
    )?;

    // Step 4: In-place backward substitution across strides in reverse order
    // matching `cycle_solve` (`star/private/star_bcyclic.f90:561-585`).
    let mut x = b_work;
    back_substitute_bcyclic(nvar, nz, &strides, &l_work, &u_work, &mut x);

    Ok(x)
}
