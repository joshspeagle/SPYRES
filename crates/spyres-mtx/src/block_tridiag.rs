//! Block-tridiagonal matrix-vector products and Thomas LU factorization.
//!
//! Represents a block-tridiagonal matrix across `nz` shells and `nvar`
//! variables per shell via three contiguous row-major block arrays `lblk`,
//! `dblk`, and `ublk` of shape `(nz, nvar, nvar)` (`len == nz * nvar * nvar`),
//! where shell `k` has sub-diagonal block `lblk[k]` ($k > 0$), diagonal block
//! `dblk[k]`, and super-diagonal block `ublk[k]` ($k + 1 < n_z$).
//!
//! # Block Thomas Elimination
//!
//! 1. Forward sweep ($k = 0..n_z - 1$): factor $\hat{D}_k = P_k^{-1} L_k U_k$,
//!    replace $\hat{U}_k \leftarrow \hat{D}_k^{-1} U_k$, and update
//!    $\hat{D}_{k+1} \leftarrow D_{k+1} - L_{k+1} \hat{U}_k$.
//! 2. Forward RHS sweep ($k = 0..n_z - 1$): update
//!    $b_k \leftarrow \hat{D}_k^{-1} (b_k - L_k b_{k-1})$.
//! 3. Backward RHS sweep ($k = n_z - 2..=0$): update
//!    $x_k \leftarrow b_k - \hat{U}_k x_{k+1}$.

use crate::dense::{dgetrf, dgetrs, dgetrs_multi};
use crate::dense_ops::{
    lu_factored_square_mv, multiply_xa, multiply_xa_plus_c,
};
use crate::MtxError;
use spyres_math::{f_add_mesa, f_mul_mesa, f_sub_mesa};

/// Validates block-tridiagonal slice lengths for `(nz, nvar)`, allowing
/// `nvar == 0` or `nz == 0` with matching empty buffers
/// (`mtx/private/pre_conditioners.f90:23-87`, `mtx/private/mtx_support.f90:609-650,746-779`).
pub(crate) fn check_block_slices_allow_empty(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
) -> Result<usize, MtxError> {
    let Some(blk_sz) = nvar.checked_mul(nvar) else {
        return Err(MtxError::InvalidParameter(
            "nvar * nvar overflows usize in block-tridiagonal",
        ));
    };
    let Some(total_blk) = nz.checked_mul(blk_sz) else {
        return Err(MtxError::InvalidParameter(
            "nz * nvar * nvar overflows usize in block-tridiagonal",
        ));
    };
    if lblk.len() != total_blk
        || dblk.len() != total_blk
        || ublk.len() != total_blk
    {
        return Err(MtxError::DimensionMismatch(
            "slice lengths do not match (nz, nvar) for block-tridiagonal",
        ));
    }
    Ok(blk_sz)
}

/// Validates common non-empty block-tridiagonal dimensions `(nvar, nz)` and
/// slice lengths for `lblk`, `dblk`, and `ublk`.
pub(crate) fn check_blocks(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
) -> Result<usize, MtxError> {
    let blk_sz = check_block_slices_allow_empty(nvar, nz, lblk, dblk, ublk)?;
    if nvar == 0 || nz == 0 {
        return Err(MtxError::DimensionMismatch(
            "slice lengths do not match (nz, nvar) for block-tridiagonal",
        ));
    }
    Ok(blk_sz)
}

/// Accumulates $y \leftarrow y + B x$ in upstream column-major `my_gemv_p1`
/// order (`mtx/public/mtx_solve_routines.inc:499-520`).
#[inline]
pub(crate) fn add_block_mv(blk: &[f64], x: &[f64], y: &mut [f64]) {
    let nvar = y.len();
    for (j, &tmp) in x.iter().enumerate().take(nvar) {
        if tmp != 0.0 {
            for (i, y_i) in y.iter_mut().enumerate() {
                let prev = *y_i;
                let entry = blk[i * nvar + j];
                let r = prev + tmp * entry;
                // `mulsd tmp, a(i,j)` then `addsd y(i)` into the product
                // (`my_lapack95.o` `my_gemv_p1`); exact x86 NaN bits on the
                // cold path (#1606).
                *y_i = if r.is_nan() {
                    f_add_mesa(f_mul_mesa(entry, tmp), prev)
                } else {
                    r
                };
            }
        }
    }
}

/// Subtracts $y \leftarrow y - B x$ in upstream column-major `my_gemv` order
/// (`mtx/public/mtx_solve_routines.inc:443-464`).
#[inline]
pub(crate) fn sub_block_mv(blk: &[f64], x: &[f64], y: &mut [f64]) {
    let nvar = y.len();
    for (j, &tmp) in x.iter().enumerate().take(nvar) {
        if tmp != 0.0 {
            for (i, y_i) in y.iter_mut().enumerate() {
                let prev = *y_i;
                let entry = blk[i * nvar + j];
                let r = prev - tmp * entry;
                // `mulsd tmp, a(i,j)` then `subsd` into `y(i)`
                // (`my_lapack95.o` `my_gemv`); exact x86 NaN bits on the
                // cold path (#1606).
                *y_i = if r.is_nan() {
                    f_sub_mesa(prev, f_mul_mesa(entry, tmp))
                } else {
                    r
                };
            }
        }
    }
}

/// Subtracts $y \leftarrow y - A x - B z$ in upstream `my_gemv_mv` interleaved
/// column order (`mtx/public/mtx_solve_routines.inc:411-440`).
#[inline]
pub(crate) fn sub_two_block_mv(
    a: &[f64],
    x: &[f64],
    b: &[f64],
    z: &[f64],
    y: &mut [f64],
) {
    let nvar = y.len();
    for j in 0..nvar {
        let tmp_x = x[j];
        let tmp_z = z[j];
        match (tmp_x != 0.0, tmp_z != 0.0) {
            (true, true) => {
                for (i, y_i) in y.iter_mut().enumerate() {
                    *y_i = *y_i
                        - tmp_x * a[i * nvar + j]
                        - tmp_z * b[i * nvar + j];
                }
            }
            (true, false) => {
                for (i, y_i) in y.iter_mut().enumerate() {
                    *y_i -= tmp_x * a[i * nvar + j];
                }
            }
            (false, true) => {
                for (i, y_i) in y.iter_mut().enumerate() {
                    *y_i -= tmp_z * b[i * nvar + j];
                }
            }
            (false, false) => {}
        }
    }
}

/// Accumulates $y \leftarrow y + A x + B z$ in upstream `my_gemv_p_mv`
/// interleaved column order (`mtx/public/mtx_solve_routines.inc:467-496`).
#[inline]
pub(crate) fn add_two_block_mv(
    a: &[f64],
    x: &[f64],
    b: &[f64],
    z: &[f64],
    y: &mut [f64],
) {
    let nvar = y.len();
    for j in 0..nvar {
        let tmp_x = x[j];
        let tmp_z = z[j];
        match (tmp_x != 0.0, tmp_z != 0.0) {
            (true, true) => {
                for (i, y_i) in y.iter_mut().enumerate() {
                    *y_i = *y_i
                        + tmp_x * a[i * nvar + j]
                        + tmp_z * b[i * nvar + j];
                }
            }
            (true, false) => {
                for (i, y_i) in y.iter_mut().enumerate() {
                    *y_i += tmp_x * a[i * nvar + j];
                }
            }
            (false, true) => {
                for (i, y_i) in y.iter_mut().enumerate() {
                    *y_i += tmp_z * b[i * nvar + j];
                }
            }
            (false, false) => {}
        }
    }
}

/// Subtracts a block matrix-matrix product $C \leftarrow C - A B$ for
/// $n \times n$ row-major blocks in upstream `my_gemm` order
/// (`mtx/public/mtx_solve_routines.inc:361-383`).
#[inline]
pub(crate) fn sub_block_mm(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    for j in 0..n {
        for l in 0..n {
            let tmp = b[l * n + j];
            if tmp != 0.0 {
                for i in 0..n {
                    c[i * n + j] -= tmp * a[i * n + l];
                }
            }
        }
    }
}

/// Accumulates a block matrix-matrix product $C \leftarrow C + A B$ for
/// $n \times n$ row-major blocks in upstream `my_gemm_p1` order
/// (`mtx/public/mtx_solve_routines.inc:386-408`).
#[inline]
pub(crate) fn add_block_mm(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    for j in 0..n {
        for l in 0..n {
            let tmp = b[l * n + j];
            if tmp != 0.0 {
                for i in 0..n {
                    c[i * n + j] += tmp * a[i * n + l];
                }
            }
        }
    }
}

/// Accumulates $C \leftarrow C + A B + D E$ in upstream `my_gemm_plus_mm`
/// interleaved order (`mtx/public/mtx_solve_routines.inc:328-358`).
#[inline]
pub(crate) fn add_two_block_mm(
    n: usize,
    a: &[f64],
    b: &[f64],
    d: &[f64],
    e: &[f64],
    c: &mut [f64],
) {
    for j in 0..n {
        for l in 0..n {
            let tmp_b = b[l * n + j];
            let tmp_e = e[l * n + j];
            match (tmp_b != 0.0, tmp_e != 0.0) {
                (true, true) => {
                    for i in 0..n {
                        c[i * n + j] = c[i * n + j]
                            + tmp_b * a[i * n + l]
                            + tmp_e * d[i * n + l];
                    }
                }
                (true, false) => {
                    for i in 0..n {
                        c[i * n + j] += tmp_b * a[i * n + l];
                    }
                }
                (false, true) => {
                    for i in 0..n {
                        c[i * n + j] += tmp_e * d[i * n + l];
                    }
                }
                (false, false) => {}
            }
        }
    }
}

/// Evaluates the block-tridiagonal matrix-vector product
/// $y_k = L_k b_{k-1} + D_k b_k + U_k b_{k+1}$ for $k \in 0..n_z$.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if any slice length does not match
/// `(nz, nvar)`.
pub fn block_dble_mv(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    vec_b: &[f64],
    prod: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = check_block_slices_allow_empty(nvar, nz, lblk, dblk, ublk)?;
    if vec_b.len() != nz * nvar || prod.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "vec_b or prod length mismatch in block_dble_mv",
        ));
    }
    prod.fill(0.0);
    for k in 0..nz {
        let out_k = &mut prod[k * nvar..(k + 1) * nvar];
        let b_s = k * blk_sz..(k + 1) * blk_sz;
        add_block_mv(
            &dblk[b_s.clone()],
            &vec_b[k * nvar..(k + 1) * nvar],
            out_k,
        );
        if k > 0 {
            let b_km1 = &vec_b[(k - 1) * nvar..k * nvar];
            add_block_mv(&lblk[b_s.clone()], b_km1, out_k);
        }
        if k + 1 < nz {
            let b_kp1 = &vec_b[(k + 1) * nvar..(k + 2) * nvar];
            add_block_mv(&ublk[b_s], b_kp1, out_k);
        }
    }
    Ok(())
}

/// Evaluates upstream `do_block_multiply_xa` (`mtx/private/mtx_support.f90:746-781`),
/// documented upstream as the left product $b = x^{\top} A$.
///
/// Upstream pairs the off-diagonal blocks with $x$ as
/// $b_k = x_k D_k + x_k U_k + x_{k+1} L_k$, where the $U$ term is present for
/// $k > 0$ and the $L$ term for $k < n_z - 1$, not as the true left product
/// $x_k D_k + x_{k-1} U_{k-1} + x_{k+1} L_{k+1}$. The
/// star solver uses this for the line-search slope (`star_solver.f90:425`),
/// so it is reproduced as written (deferred upstream bug `#362`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if any slice length does not match.
pub fn block_multiply_xa(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    vec_x: &[f64],
    out_b: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = check_block_slices_allow_empty(nvar, nz, lblk, dblk, ublk)?;
    if vec_x.len() != nz * nvar || out_b.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "vec_x or out_b length mismatch in block_multiply_xa",
        ));
    }
    let mut tmp = vec![0.0; nvar];
    for k in 0..nz {
        let blk = k * blk_sz..(k + 1) * blk_sz;
        let x_k = &vec_x[k * nvar..(k + 1) * nvar];
        let b_k = &mut out_b[k * nvar..(k + 1) * nvar];
        multiply_xa(nvar, &dblk[blk.clone()], x_k, b_k)?;
        // Upstream bug #362: `ublk(k)` with `x(k)` (mtx_support.f90:763-769).
        if k > 0 {
            tmp.copy_from_slice(b_k);
            multiply_xa_plus_c(nvar, &ublk[blk.clone()], x_k, &tmp, b_k)?;
        }
        // Upstream bug #362: `lblk(k)` with `x(k+1)` (mtx_support.f90:770-776).
        if k + 1 < nz {
            let x_kp1 = &vec_x[(k + 1) * nvar..(k + 2) * nvar];
            tmp.copy_from_slice(b_k);
            multiply_xa_plus_c(nvar, &lblk[blk], x_kp1, &tmp, b_k)?;
        }
    }
    Ok(())
}

/// Accumulates $y \leftarrow y + B x$ matching BLAS `dgemv('N', ...)` in
/// `do_LU_factored_block_dble_mv` (`mtx/private/mtx_support.f90:643,646`),
/// without skipping `x[j] == 0.0` so `0.0 * Inf`/`NaN` propagates `NaN`.
#[cold]
#[inline(never)]
fn add_block_mv_nan(prev: f64, tmp: f64, entry: f64) -> f64 {
    f_add_mesa(prev, f_mul_mesa(tmp, entry))
}

#[inline]
fn add_block_mv_dgemv(blk: &[f64], x: &[f64], y: &mut [f64]) {
    let nvar = y.len();
    for (j, &tmp) in x.iter().enumerate().take(nvar) {
        for (i, y_i) in y.iter_mut().enumerate() {
            let prev = *y_i;
            let entry = blk[i * nvar + j];
            let r = prev + tmp * entry;
            *y_i = if r.is_nan() {
                add_block_mv_nan(prev, tmp, entry)
            } else {
                r
            };
        }
    }
}

/// Evaluates $y = A b$ when each diagonal block `dblk[k]` has been LU-factored
/// with pivot indices `ipiv[k * nvar..(k + 1) * nvar]` (matching upstream
/// `do_LU_factored_block_dble_mv`, `mtx/private/mtx_support.f90:629-650`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] on invalid slice sizes or
/// [`MtxError::InvalidParameter`] on dimension overflow.
#[allow(clippy::too_many_arguments)]
pub fn lu_factored_block_dble_mv(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    ipiv: &[usize],
    vec_b: &[f64],
    prod: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = check_block_slices_allow_empty(nvar, nz, lblk, dblk, ublk)?;
    if ipiv.len() != nz * nvar
        || vec_b.len() != nz * nvar
        || prod.len() != nz * nvar
    {
        return Err(MtxError::DimensionMismatch(
            "slice lengths do not match in lu_factored_block_dble_mv",
        ));
    }
    for k in 0..nz {
        let b_s = k * blk_sz..(k + 1) * blk_sz;
        let ipiv_k = &ipiv[k * nvar..(k + 1) * nvar];
        let b_k = &vec_b[k * nvar..(k + 1) * nvar];
        let p_k = &mut prod[k * nvar..(k + 1) * nvar];
        lu_factored_square_mv(nvar, &dblk[b_s.clone()], ipiv_k, b_k, p_k)?;
        if k > 0 {
            let b_km1 = &vec_b[(k - 1) * nvar..k * nvar];
            add_block_mv_dgemv(&lblk[b_s.clone()], b_km1, p_k);
        }
        if k + 1 < nz {
            let b_kp1 = &vec_b[(k + 1) * nvar..(k + 2) * nvar];
            add_block_mv_dgemv(&ublk[b_s], b_kp1, p_k);
        }
    }
    Ok(())
}

/// Factors a block-tridiagonal system in-place using the block Thomas algorithm
/// with partial pivoting on each $N_{\mathrm{var}} \times N_{\mathrm{var}}$
/// diagonal block.
///
/// For $k = 0..n_z - 1$:
/// 1. Factors $\hat{D}_k = P_k^{-1} L_k^{(D)} U_k^{(D)}$.
/// 2. If $k + 1 < n_z$, updates $\hat{U}_k = \hat{D}_k^{-1} U_k$ in-place and
///    eliminates $\hat{D}_{k+1} \leftarrow D_{k+1} - L_{k+1} \hat{U}_k$.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or [`MtxError::SingularMatrix`] if
/// any diagonal block is singular (`#1213` IEEE propagation for non-finite
/// entries).
pub fn block_thomas_factor(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &mut [f64],
    ublk: &mut [f64],
    ipiv: &mut [usize],
) -> Result<(), MtxError> {
    let blk_sz = check_blocks(nvar, nz, lblk, dblk, ublk)?;
    if ipiv.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "ipiv length mismatch in block_thomas_factor",
        ));
    }

    for k in 0..nz {
        let d_slice = &mut dblk[k * blk_sz..(k + 1) * blk_sz];
        let ipiv_slice = &mut ipiv[k * nvar..(k + 1) * nvar];
        dgetrf(nvar, d_slice, ipiv_slice)?;
        if k + 1 < nz {
            let d_factored = &dblk[k * blk_sz..(k + 1) * blk_sz];
            let u_k = &mut ublk[k * blk_sz..(k + 1) * blk_sz];
            dgetrs_multi(nvar, nvar, d_factored, ipiv_slice, u_k)?;
            let l_kp1 = &lblk[(k + 1) * blk_sz..(k + 2) * blk_sz];
            let u_k_ref = &ublk[k * blk_sz..(k + 1) * blk_sz];
            let d_kp1 = &mut dblk[(k + 1) * blk_sz..(k + 2) * blk_sz];
            sub_block_mm(nvar, l_kp1, u_k_ref, d_kp1);
        }
    }
    Ok(())
}

/// Solves a block-tridiagonal system in-place using factors from
/// [`block_thomas_factor`].
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] or propagates errors from
/// [`dgetrs`] (`#1213` IEEE propagation for non-finite `rhs`).
pub fn block_thomas_solve(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    ipiv: &[usize],
    rhs: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = check_blocks(nvar, nz, lblk, dblk, ublk)?;
    if ipiv.len() != nz * nvar || rhs.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "ipiv or rhs length mismatch in block_thomas_solve",
        ));
    }

    for k in 0..nz {
        if k > 0 {
            let (prev, curr) = rhs.split_at_mut(k * nvar);
            let l_k = &lblk[k * blk_sz..(k + 1) * blk_sz];
            let p_km1 = &prev[(k - 1) * nvar..k * nvar];
            sub_block_mv(l_k, p_km1, &mut curr[..nvar]);
        }
        let d_k = &dblk[k * blk_sz..(k + 1) * blk_sz];
        let ipiv_k = &ipiv[k * nvar..(k + 1) * nvar];
        dgetrs(nvar, d_k, ipiv_k, &mut rhs[k * nvar..(k + 1) * nvar])?;
    }

    for k in (0..nz.saturating_sub(1)).rev() {
        let (curr, next) = rhs.split_at_mut((k + 1) * nvar);
        let u_k = &ublk[k * blk_sz..(k + 1) * blk_sz];
        let c_k = &mut curr[k * nvar..(k + 1) * nvar];
        sub_block_mv(u_k, &next[..nvar], c_k);
    }
    Ok(())
}

/// Factors and solves a block-tridiagonal system $A x = b$, returning $x$.
///
/// # Errors
///
/// Propagates any error from [`block_thomas_factor`] or [`block_thomas_solve`].
pub fn solve_block_tridiagonal(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, MtxError> {
    let _ = check_blocks(nvar, nz, lblk, dblk, ublk)?;
    if rhs.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "rhs length does not match nz * nvar in solve_block_tridiagonal",
        ));
    }
    let mut d_work = dblk.to_vec();
    let mut u_work = ublk.to_vec();
    let mut ipiv = vec![0usize; nz * nvar];
    let mut sol = rhs.to_vec();
    block_thomas_factor(nvar, nz, lblk, &mut d_work, &mut u_work, &mut ipiv)?;
    block_thomas_solve(nvar, nz, lblk, &d_work, &u_work, &ipiv, &mut sol)?;
    Ok(sol)
}

/// Clips off-diagonal entries of a single $m \times m$ block with magnitude
/// below `clip_limit` to zero and returns the count of non-zero entries.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `dmat.len() != mblk * mblk`.
pub fn clip_block(
    mblk: usize,
    clip_limit: f64,
    dmat: &mut [f64],
) -> Result<usize, MtxError> {
    if dmat.len() != mblk * mblk {
        return Err(MtxError::DimensionMismatch(
            "dmat must have length mblk * mblk",
        ));
    }
    let mut nnz = 0usize;
    for i in 0..mblk {
        for j in 0..mblk {
            let idx = i * mblk + j;
            if i != j && dmat[idx].abs() < clip_limit {
                dmat[idx] = 0.0;
            }
            if dmat[idx] != 0.0 {
                nnz += 1;
            }
        }
    }
    Ok(nnz)
}

/// Clips off-diagonal entries of `(lmat, dmat, umat)` below `clip_limit` and
/// returns `(dmat_nnz, total_nnz)`.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if any slice length does not equal
/// `mblk * mblk`.
pub fn clip_blocks(
    mblk: usize,
    clip_limit: f64,
    lmat: &mut [f64],
    dmat: &mut [f64],
    umat: &mut [f64],
) -> Result<(usize, usize), MtxError> {
    let sz = mblk * mblk;
    if lmat.len() != sz || dmat.len() != sz || umat.len() != sz {
        return Err(MtxError::DimensionMismatch(
            "lmat, dmat, umat must have length mblk * mblk",
        ));
    }
    let l_nnz = clip_block(mblk, clip_limit, lmat)?;
    let d_nnz = clip_block(mblk, clip_limit, dmat)?;
    let u_nnz = clip_block(mblk, clip_limit, umat)?;
    Ok((d_nnz, l_nnz + d_nnz + u_nnz))
}
