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

mod kernels;
mod solver;

pub use solver::{
    bcyclic_factor, bcyclic_factor_with_options, bcyclic_solve,
    solve_block_tridiag_bcyclic,
};

use std::ops::Range;

use crate::MtxError;
use kernels::BlockKernels;

/// Returns the flat slice range for shell `r` in a `(nz, nvar, nvar)` block
/// buffer (`blk_sz = nvar * nvar`).
#[inline]
pub(super) const fn blk_range(r: usize, blk_sz: usize) -> Range<usize> {
    (r * blk_sz)..((r + 1) * blk_sz)
}

/// Returns the flat slice range for shell `r` in a `(nz, nvar)` vector buffer.
#[inline]
pub(super) const fn vec_range(r: usize, nvar: usize) -> Range<usize> {
    (r * nvar)..((r + 1) * nvar)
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
