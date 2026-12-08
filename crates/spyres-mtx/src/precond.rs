// SPDX-License-Identifier: GPL-3.0-or-later
//! Band and block-tridiagonal matrix preconditioners
//! (`mtx/private/pre_conditioners.f90`).

use crate::block_tridiag::check_block_slices_allow_empty;
use crate::MtxError;
use spyres_autodiff::f_max_mesa;
use spyres_math::{f_add_mesa, f_div_mesa};

/// Computes row preconditioner factors for a banded matrix stored in left-aligned
/// band-major format `(ku + kl + 1, n)`, matching upstream
/// `mtx/private/pre_conditioners.f90:98-134` (`compute_band_preconditioner`).
///
/// Band row ordering in `bands` is `u_{ku}, ..., u_1, diag, l_1, ..., l_{kl}`,
/// where superdiagonal `d in 1..=ku` (`row = ku - d`) has valid column indices
/// `0..(n - d)` at `A[col, col + d]` and subdiagonal `d in 1..=kl`
/// (`row = ku + d`) has valid column indices `0..(n - d)` at `A[col + d, col]`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if the band buffer size
/// overflows, or [`MtxError::DimensionMismatch`] if `bands` or
/// `pre_conditioner` lengths do not match `(ku + kl + 1) * n` and `n`.
/// Non-finite values follow `pre_conditioners.o` (`maxsd (%rdx), %xmm0`:
/// `f_max_mesa(pre_conditioner[i], abs(entry))`, leaving previous finite
/// value unchanged on `NaN`).
pub fn compute_band_preconditioner(
    n: usize,
    kl: usize,
    ku: usize,
    bands: &[f64],
    pre_conditioner: &mut [f64],
) -> Result<(), MtxError> {
    let n_bands = ku
        .checked_add(kl)
        .and_then(|s| s.checked_add(1))
        .ok_or(MtxError::InvalidParameter("band count overflow"))?;
    let expected = n_bands
        .checked_mul(n)
        .ok_or(MtxError::InvalidParameter("band buffer size overflow"))?;
    if bands.len() != expected || pre_conditioner.len() != n {
        return Err(MtxError::DimensionMismatch(
            "bands or pre_conditioner length mismatch",
        ));
    }

    pre_conditioner.fill(0.0);

    // Upper bands (superdiagonal d = ku - b, entry A[i, i + d]).
    for b in 0..ku {
        let d = ku - b;
        let row_off = b * n;
        for (i, pc_i) in pre_conditioner
            .iter_mut()
            .enumerate()
            .take(n.saturating_sub(d))
        {
            // pre_conditioners.o:0x113 (`maxsd (%rdx), %xmm0`, dst=abs, src=pc)
            *pc_i = f_max_mesa(bands[row_off + i].abs(), *pc_i);
        }
    }

    // Diagonal band (entry A[i, i]).
    let diag_off = ku * n;
    for (i, pc_i) in pre_conditioner.iter_mut().enumerate() {
        // pre_conditioners.o:0x192 (`maxsd (%rdx), %xmm0`, dst=abs, src=pc)
        *pc_i = f_max_mesa(bands[diag_off + i].abs(), *pc_i);
    }

    // Lower bands (subdiagonal d = l + 1, entry A[col + d, col]).
    for l in 0..kl {
        let d = l + 1;
        let row_off = (ku + d) * n;
        for col in 0..n.saturating_sub(d) {
            let row = col + d;
            // pre_conditioners.o:0x212 (`maxsd (%rdx), %xmm0`, dst=abs, src=pc)
            pre_conditioner[row] =
                f_max_mesa(bands[row_off + col].abs(), pre_conditioner[row]);
        }
    }

    Ok(())
}

/// Computes row preconditioner factors (`row_scale[j * nvar + k]`) for a
/// `(nz, nvar, nvar)` block-tridiagonal system, matching upstream
/// `mtx/private/pre_conditioners.f90:23-46` (`compute_block_preconditioner`).
///
/// Uses `spyres-mtx` block-tridiagonal layout where `lblk[j]` is the
/// subdiagonal block in block row `j > 0` and `ublk[j]` is the superdiagonal
/// block in block row `j < nz - 1`.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] on mismatched block or output slice
/// lengths. Non-finite values follow IEEE-754 propagation.
pub fn compute_block_preconditioner(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    pre_conditioner: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = check_block_slices_allow_empty(nvar, nz, lblk, dblk, ublk)?;
    if pre_conditioner.len() != nz * nvar {
        return Err(MtxError::DimensionMismatch(
            "pre_conditioner length must equal nz * nvar",
        ));
    }

    pre_conditioner.fill(0.0);
    for j in 0..nz {
        let blk_off = j * blk_sz;
        for k in 0..nvar {
            let row_off = blk_off + k * nvar;
            // `pre_conditioner(k,j) = pre_conditioner(k,j) + sum(abs(...))`
            // for `dblk`, then `ublk`, then `lblk`
            // (`mtx/private/pre_conditioners.f90:31-44`,
            // `pre_conditioners.o:0x9af-0xade`): each `sum` is its own
            // left-to-right reduction and preserves SSE2 `addsd` operand
            // order under `--profile ci` (#662).
            let row_sum = |blk: &[f64]| -> f64 {
                let mut s = 0.0_f64;
                for m in 0..nvar {
                    s = f_add_mesa(s, blk[row_off + m].abs());
                }
                s
            };
            let mut p = 0.0_f64;
            p = f_add_mesa(row_sum(dblk), p);
            if j + 1 < nz {
                p = f_add_mesa(p, row_sum(ublk));
            }
            if j > 0 {
                p = f_add_mesa(row_sum(lblk), p);
            }
            pre_conditioner[j * nvar + k] = p;
        }
    }
    Ok(())
}

/// Computes column (left-scaling of $x$) preconditioner factors for a
/// `(nz, nvar, nvar)` block-tridiagonal system given `right_pre_conditioner`
/// from [`compute_block_preconditioner`], matching upstream
/// `mtx/private/pre_conditioners.f90:60-87`.
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] on mismatched block or preconditioner
/// lengths, or [`MtxError::InvalidParameter`] on dimension overflow. Zero
/// `right_pre_conditioner` and non-finite entries follow IEEE-754 division
/// (`mtx/private/pre_conditioners.f90:74,77,81`).
pub fn compute_block_left_preconditioner(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    right_pre_conditioner: &[f64],
    pre_conditioner: &mut [f64],
) -> Result<(), MtxError> {
    let blk_sz = check_block_slices_allow_empty(nvar, nz, lblk, dblk, ublk)?;
    let n_eq = nz * nvar;
    if right_pre_conditioner.len() != n_eq || pre_conditioner.len() != n_eq {
        return Err(MtxError::DimensionMismatch(
            "preconditioner lengths must equal nz * nvar",
        ));
    }

    pre_conditioner.fill(0.0);
    for j in 0..nz {
        let j_blk = j * blk_sz;
        for k in 0..nvar {
            let mut sum = 0.0_f64;
            for k2 in 0..nvar {
                // `pre_conditioners.o:0x564-0x5a7`: `divsd` + `abs` + `addsd`
                // with `sum` as destination operand.
                sum = f_add_mesa(
                    sum,
                    f_div_mesa(
                        dblk[j_blk + k2 * nvar + k],
                        right_pre_conditioner[j * nvar + k2],
                    )
                    .abs(),
                );
                if j + 1 < nz {
                    sum = f_add_mesa(
                        sum,
                        f_div_mesa(
                            lblk[(j + 1) * blk_sz + k2 * nvar + k],
                            right_pre_conditioner[(j + 1) * nvar + k2],
                        )
                        .abs(),
                    );
                }
                if j > 0 {
                    sum = f_add_mesa(
                        sum,
                        f_div_mesa(
                            ublk[(j - 1) * blk_sz + k2 * nvar + k],
                            right_pre_conditioner[(j - 1) * nvar + k2],
                        )
                        .abs(),
                    );
                }
            }
            pre_conditioner[j * nvar + k] = sum;
        }
    }
    Ok(())
}
