// SPDX-License-Identifier: GPL-3.0-or-later
//! `DGBTF2` and the `DGBTRF` driver on column-major band storage for general
//! `m`-by-`n` band matrices.
//!
//! Transcribed from Reference LAPACK 3.12.0 `SRC/dgbtf2.f` (274 lines,
//! SHA-256 `35677a592638644da52d0bc9187a40554d5b744cd173ce982ab9af3a398494f4`)
//! and the driver part of `SRC/dgbtrf.f:191-229`. Unlike the square
//! row-major [`crate::band::dgbtrf`], a zero pivot does not stop the
//! factorisation: `INFO` records the first one and the loop continues
//! (`dgbtf2.f:262-268`), as upstream.

use super::dgbtrf::{dgbtrf_blocked, dgbtrf_uses_blocked_code};
use crate::lapack::blas::idamax;
use crate::lapack::{ix, LapackError};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa};

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `DGBTF2(M, N, KL, KU, AB, LDAB, IPIV, INFO)` (`SRC/dgbtf2.f:145-274`).
///
/// `ab` is `AB(LDAB,*)` with `A(i,j)` at `AB(KL+KU+1+i-j, j)` (rows
/// `1..KL` are fill-in workspace); `ipiv` receives the 1-based `IPIV`.
/// Returns `INFO`: `0`, or the first `j` with `U(j,j) == 0`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `LDAB < 2*KL+KU+1` (`:196-197`,
/// upstream's `XERBLA`).
pub fn dgbtf2(
    m: usize,
    n: usize,
    kl: usize,
    ku: usize,
    ab: &mut [f64],
    ldab: usize,
    ipiv: &mut [usize],
) -> Result<usize, LapackError> {
    // dgbtf2.f:182
    let kv = ku + kl;
    // dgbtf2.f:186-202
    let mut info = 0usize;
    if ldab < kl + kv + 1 {
        return Err(bad("DGBTF2", -6));
    }
    // dgbtf2.f:206-207
    if m == 0 || n == 0 {
        return Ok(info);
    }
    // dgbtf2.f:212-216: fill-in elements in columns KU+2 to KV.
    for j in (ku + 2)..=kv.min(n) {
        for i in (kv + 2 - j)..=kl {
            ab[ix(i, j, ldab)] = 0.0;
        }
    }
    // dgbtf2.f:221
    let mut ju = 1usize;
    // dgbtf2.f:223-269
    for j in 1..=m.min(n) {
        // dgbtf2.f:227-231
        if j + kv <= n {
            for i in 1..=kl {
                ab[ix(i, j + kv, ldab)] = 0.0;
            }
        }
        // dgbtf2.f:236-238
        let km = kl.min(m - j);
        let jp = idamax(km + 1, &ab[ix(kv + 1, j, ldab)..], 1);
        ipiv[j - 1] = jp + j - 1;
        if ab[ix(kv + jp, j, ldab)] != 0.0 {
            // dgbtf2.f:240
            ju = ju.max((j + ku + jp - 1).min(n));
            // dgbtf2.f:244-246: DSWAP(JU-J+1, AB(KV+JP,J), LDAB-1,
            //                         AB(KV+1,J), LDAB-1)
            if jp != 1 {
                let ox = ix(kv + jp, j, ldab);
                let oy = ix(kv + 1, j, ldab);
                for k in 0..=(ju - j) {
                    ab.swap(ox + k * (ldab - 1), oy + k * (ldab - 1));
                }
            }
            if km > 0 {
                // dgbtf2.f:252: DSCAL(KM, ONE / AB(KV+1,J), AB(KV+2,J), 1)
                let da = f_div_mesa(1.0, ab[ix(kv + 1, j, ldab)]);
                if da != 1.0 {
                    let o = ix(kv + 2, j, ldab);
                    for k in 0..km {
                        // `dscal.o`: `mulsd %xmm6,%xmm0`, `dx(i) * da`.
                        ab[o + k] = f_mul_mesa(ab[o + k], da);
                    }
                }
                // dgbtf2.f:256-259: DGER(KM, JU-J, -ONE, AB(KV+2,J), 1,
                //   AB(KV,J+1), LDAB-1, AB(KV+1,J+1), LDAB-1), with
                //   BLAS/SRC/dger.f's loop (y(jy) /= 0 skip, temp = alpha*y).
                if ju > j {
                    let ox = ix(kv + 2, j, ldab);
                    let oy = ix(kv, j + 1, ldab);
                    let oa = ix(kv + 1, j + 1, ldab);
                    let lda = ldab - 1;
                    for jj in 0..(ju - j) {
                        let yj = ab[oy + jj * lda];
                        if yj != 0.0 {
                            // `dger.o`: `temp = y(jy) * alpha`, then
                            // `a(i) = x(i) * temp + a(i)` (#1491).
                            let temp = f_mul_mesa(yj, -1.0);
                            for i in 0..km {
                                let idx = oa + i + jj * lda;
                                ab[idx] = f_add_mesa(
                                    f_mul_mesa(ab[ox + i], temp),
                                    ab[idx],
                                );
                            }
                        }
                    }
                }
            }
        } else if info == 0 {
            // dgbtf2.f:262-267
            info = j;
        }
    }
    Ok(info)
}

/// `DGBTRF(M, N, KL, KU, AB, LDAB, IPIV, INFO)` (`SRC/dgbtrf.f:191-229`):
/// argument checks, then the blocked code
/// ([`dgbtrf_blocked`], `dgbtrf.f:230-506`) when `NB > 1` and `NB <= KL`,
/// else [`dgbtf2`]. Layout and return value as [`dgbtf2`].
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `LDAB < 2*KL+KU+1`
/// (`dgbtrf.f:205-206`, upstream's `XERBLA`).
pub fn dgbtrf_col_major(
    m: usize,
    n: usize,
    kl: usize,
    ku: usize,
    ab: &mut [f64],
    ldab: usize,
    ipiv: &mut [usize],
) -> Result<usize, LapackError> {
    if ldab < 2 * kl + ku + 1 {
        return Err(bad("DGBTRF", -6));
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    if dgbtrf_uses_blocked_code(kl, ku) {
        dgbtrf_blocked(m, n, kl, ku, ab, ldab, ipiv)
    } else {
        dgbtf2(m, n, kl, ku, ab, ldab, ipiv)
    }
}
