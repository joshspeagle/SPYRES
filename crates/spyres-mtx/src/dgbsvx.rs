// SPDX-License-Identifier: GPL-3.0-or-later
//! Scaled banded and block-tridiagonal `DGBSVX` solvers
//! (`mtx/private/DGBSVX_wrapper.f90`).

use crate::band::{dgbtrf, dgbtrs, rcond_banded};
use crate::band_lapack::dgbsvx_fact_n;
use crate::block_tridiag::check_block_slices_allow_empty;
use crate::fortran_io::{
    fortran_open, fortran_write_record, list_directed_int, list_directed_real,
};
use crate::precond::{
    compute_band_preconditioner, compute_block_left_preconditioner,
    compute_block_preconditioner,
};
use crate::MtxError;
use spyres_math::{f_div_mesa, f_max_mesa};

/// Solution vector, 1-norm reciprocal condition estimate, and applied scale
/// factors returned by `dgbsvx_*` and equilibrated solvers.
#[derive(Debug, Clone, PartialEq)]
pub struct PreconditionedSolve {
    /// Solution vector $x$ solving $A x = b$.
    pub x: Vec<f64>,
    /// Estimated 1-norm reciprocal condition number of the scaled system.
    pub rcond: f64,
    /// Row scale multipliers (`pc` or `r`) applied to the linear system.
    pub row_scale: Vec<f64>,
    /// Column scale multipliers (`c` or `1.0` when unscaled) applied to $x$.
    pub col_scale: Vec<f64>,
    /// `ierr` of the `DGBSVX_wrapper.f90` routines: for
    /// `DGBSVX_banded_wrapper`, `DGBSVX`'s `INFO` (`0`, the zero-pivot column
    /// `j`, or `N + 1`; `DGBSVX_wrapper.f90:98-100`); for
    /// `DGBSVX_tridiagonal_wrapper`, `0` or `N + 1` when `DGBSVX` reports
    /// `INFO /= 0` or `rcond < 1d-10` (`DGBSVX_wrapper.f90:252-276`).
    /// Always `0` for the other solvers.
    pub ierr: usize,
}

/// `real(dp)` local arrays of `DGBSVX_wrapper.o` are filled with the
/// `-finit-real=snan` pattern (`.LC1 = 0x7FF4000000000000`, loaded 5 times
/// in `dgbsvx_banded_wrapper` and 9 times in `dgbsvx_tridiagonal_wrapper`),
/// so an `x_tmp` / `x_flat` that `DGBSVX` leaves unset holds this value
/// (`#1491`).
const SNAN_INIT: u64 = 0x7FF4_0000_0000_0000;
/// `x_flat(i) / left_pre_conditioner(i)` with `x_flat(i)` the signalling
/// NaN above: x86-64 `divsd` returns the first operand quietened.
const QNAN_FROM_SNAN_INIT: u64 = 0x7FFC_0000_0000_0000;

fn io_err(_: std::io::Error) -> MtxError {
    MtxError::InvalidParameter(
        "DGBSVX_wrapper.f90 diagnostic dump: Fortran OPEN/WRITE failed",
    )
}

/// `DGBSVX_banded_wrapper(matrix_size, n_upper_bands, n_lower_bands, bands,
/// x, b, pre_conditioner, ierr)` (`mtx/private/DGBSVX_wrapper.f90:24-126`).
///
/// `bands` holds upstream's `bands(ku+kl+1, n)` row by row
/// (`bands[(i-1)*n + (j-1)] = bands(i,j)`), ordered `u_ku..u_1, diag,
/// l_1..l_kl`. Steps, in upstream order:
///
/// 1. `compute_band_preconditioner` (`:59`) and `b_conditioned = b / pc`
///    (`:62-64`); a zero preconditioner divides as IEEE-754 does.
/// 2. `AB(kl+ku+1, n) = 0`, then the upper bands
///    `AB(i, ku-i+j+1) = bands(i,j) / pc(j)` (`:76-80`), the lower bands
///    `AB(ku+1+i, j) = bands(i+ku+1, j) / pc(i+j)` for
///    `j = 1..n+kl-i-1` (`:85-89`), and the diagonal (`:93-95`).
/// 3. `DGBSVX(FACT='N', TRANS='N', ...)` (`:98-100`, [`dgbsvx_fact_n`]).
/// 4. When `RCOND < 1d-12` or `ierr == n+1`, the messages of `:104-107`
///    and the dump of `bands` to unit 10, `bands.data` (`:109-114`); else
///    when `ierr /= 0`, the messages of `:116-118`.
/// 5. `x = x_tmp(:,1)` (`:122-124`); when `DGBSVX` stopped at a zero pivot,
///    `x_tmp` keeps its `-finit-real=snan` fill `0x7FF4000000000000`.
///
/// The lower-band loop reads `pre_conditioner(i+j)` past `matrix_size` for
/// every `kl >= 2` (`:86-87`), an out-of-bounds read: for `kl >= 2` this
/// returns [`MtxError::InvalidParameter`] (Deferred bug #695, #169).
///
/// # Errors
///
/// [`MtxError::InvalidParameter`] for `kl >= 2` (#695) or when the
/// diagnostic file cannot be written; [`MtxError::DimensionMismatch`] for
/// bad shapes; converted LAPACK argument errors.
pub fn dgbsvx_banded_from_bands(
    n: usize,
    kl: usize,
    ku: usize,
    bands: &[f64],
    b: &[f64],
) -> Result<PreconditionedSolve, MtxError> {
    if kl >= 2 {
        // DGBSVX_wrapper.f90:84-89 reads pre_conditioner(i+j) out of bounds
        // (Deferred bug #695, #169).
        return Err(MtxError::InvalidParameter(
            "dgbsvx_banded_from_bands: upstream DGBSVX_wrapper.f90:86-87 reads \
             past matrix_size for kl >= 2 (Deferred bug #695)",
        ));
    }
    if b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "rhs b length mismatch in dgbsvx_banded_from_bands",
        ));
    }

    // DGBSVX_wrapper.f90:59
    let mut pc = vec![0.0_f64; n];
    compute_band_preconditioner(n, kl, ku, bands, &mut pc)?;

    // DGBSVX_wrapper.f90:62-64
    let b_cond: Vec<f64> = (0..n).map(|i| f_div_mesa(b[i], pc[i])).collect();

    // DGBSVX_wrapper.f90:55,71: AB(LDAB, n) = 0 with LDAB = kl+ku+1.
    let ldab = kl + ku + 1;
    let mut ab = vec![0.0_f64; ldab * n];
    let at = |r: usize, c: usize| (r - 1) + (c - 1) * ldab;
    let bd = |r: usize, c: usize| (r - 1) * n + (c - 1);
    // DGBSVX_wrapper.f90:76-80
    for i in 1..=ku {
        for j in 1..=(n + i).saturating_sub(ku + 1) {
            ab[at(i, ku - i + j + 1)] = f_div_mesa(bands[bd(i, j)], pc[j - 1]);
        }
    }
    // DGBSVX_wrapper.f90:85-89 (kl <= 1 here)
    for i in 1..=kl {
        for j in 1..=(n + kl).saturating_sub(i + 1) {
            ab[at(ku + 1 + i, j)] =
                f_div_mesa(bands[bd(i + ku + 1, j)], pc[i + j - 1]);
        }
    }
    // DGBSVX_wrapper.f90:93-95
    for i in 1..=n {
        ab[at(ku + 1, i)] = f_div_mesa(bands[bd(ku + 1, i)], pc[i - 1]);
    }

    // DGBSVX_wrapper.f90:98-100
    let sol = dgbsvx_fact_n(b'N', n, kl, ku, &ab, ldab, &b_cond)?;
    let ierr = sol.info;
    let rcond = sol.rcond;

    // DGBSVX_wrapper.f90:103-119
    if rcond < 1.0e-12 || ierr == n + 1 {
        println!(" Matrix is singular to machine precision.");
        println!(" RCOND = {}", list_directed_real(rcond));
        println!(
            " ierr = {}",
            list_directed_int(i64::try_from(ierr).unwrap_or(i64::MAX))
        );
        println!(
            " N = {}",
            list_directed_int(i64::try_from(n).unwrap_or(i64::MAX))
        );
        fortran_open(10, "bands.data").map_err(io_err)?;
        for j in 1..=ldab {
            for i in 1..=n {
                fortran_write_record(10, &list_directed_real(bands[bd(j, i)]))
                    .map_err(io_err)?;
            }
        }
    } else if ierr != 0 {
        println!(" Matrix is exactly singular.");
        println!(
            " ierr = {}",
            list_directed_int(i64::try_from(ierr).unwrap_or(i64::MAX))
        );
        println!(
            " N = {}",
            list_directed_int(i64::try_from(n).unwrap_or(i64::MAX))
        );
    }

    // DGBSVX_wrapper.f90:122-124
    let x = sol.x.unwrap_or_else(|| vec![f64::from_bits(SNAN_INIT); n]);

    Ok(PreconditionedSolve {
        x,
        rcond,
        row_scale: pc,
        col_scale: vec![1.0; n],
        ierr,
    })
}

/// `DGBSVX_banded(matrix_size, n_upper_bands, n_lower_bands, bands, x, b,
/// ierr)` (`mtx/public/mtx_lib.f90:169-187`): [`dgbsvx_banded_from_bands`]
/// with the preconditioner discarded. Returns `(x, ierr)`.
///
/// # Errors
///
/// As [`dgbsvx_banded_from_bands`].
pub fn mtx_dgbsvx_banded(
    n: usize,
    ku: usize,
    kl: usize,
    bands: &[f64],
    b: &[f64],
) -> Result<(Vec<f64>, usize), MtxError> {
    let sol = dgbsvx_banded_from_bands(n, kl, ku, bands, b)?;
    Ok((sol.x, sol.ierr))
}

/// `DGBSVX_banded_pc(matrix_size, n_upper_bands, n_lower_bands, bands, x, b,
/// pre_conditioner, ierr)` (`mtx/public/mtx_lib.f90:143-158`). Returns
/// `(x, pre_conditioner, ierr)`.
///
/// # Errors
///
/// As [`dgbsvx_banded_from_bands`].
pub fn mtx_dgbsvx_banded_pc(
    n: usize,
    ku: usize,
    kl: usize,
    bands: &[f64],
    b: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, usize), MtxError> {
    let sol = dgbsvx_banded_from_bands(n, kl, ku, bands, b)?;
    Ok((sol.x, sol.row_scale, sol.ierr))
}

/// Solves a banded system $A x = b$ stored in `band.rs` `(ldab, n)` layout
/// (`ldab >= 2 * kl + ku + 1`, diagonal at `row = ldab - 1 - kl`) using
/// row-max preconditioning, LU factorization, and `rcond_banded`.
///
/// Zero preconditioner entries follow IEEE-754 division without throwing an
/// invented preconditioner `SingularMatrix` error (`#1412`), matching upstream
/// `mtx/private/DGBSVX_wrapper.f90:63,78,87,94`; `DGBTRF`/`DGBCON` still
/// report `SingularMatrix` or `NonFiniteInput` (`#1213`, `#1326`).
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] or [`MtxError::DimensionMismatch`] on
/// invalid shapes, [`MtxError::SingularMatrix`] on zero LU pivot in `dgbtrf` /
/// `rcond_banded`, or [`MtxError::NonFiniteInput`] from `rcond_banded`
/// (`#1326`).
pub fn dgbsvx_banded(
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
            "ab or b length mismatch in dgbsvx_banded",
        ));
    }

    let diag = ldab - 1 - kl;
    let mut pc = vec![0.0_f64; n];
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = (j + kl).min(n - 1);
        for i in i_min..=i_max {
            let row = (diag + i) - j;
            // `pre_conditioners.o:0x113,0x192,0x212`: `maxsd (%rdx), %xmm0` (#1411).
            pc[i] = f_max_mesa(ab[row * n + j].abs(), pc[i]);
        }
    }

    let mut ab_scaled = vec![0.0_f64; ldab * n];
    for j in 0..n {
        let i_min = j.saturating_sub(ku);
        let i_max = (j + kl).min(n - 1);
        for i in i_min..=i_max {
            let row = (diag + i) - j;
            ab_scaled[row * n + j] = f_div_mesa(ab[row * n + j], pc[i]);
        }
    }
    let mut x: Vec<f64> = b
        .iter()
        .zip(pc.iter())
        .map(|(&bi, &pi)| f_div_mesa(bi, pi))
        .collect();

    let mut lu = ab_scaled.clone();
    let mut ipiv = vec![0usize; n];
    dgbtrf(n, kl, ku, &mut lu, ldab, &mut ipiv)?;
    dgbtrs(n, kl, ku, &lu, ldab, &ipiv, &mut x)?;
    let rcond = rcond_banded(n, kl, ku, &ab_scaled, &lu, ldab, &ipiv)?;

    Ok(PreconditionedSolve {
        x,
        rcond,
        row_scale: pc,
        col_scale: vec![1.0; n],
        ierr: 0,
    })
}

/// `DGBSVX_tridiagonal_wrapper(ublk, lblk, dblk, pre_conditioner, x, b,
/// nblocks, nvar, rcond, ierr)` (`mtx/private/DGBSVX_wrapper.f90:140-292`)
/// on the padded layout: `lblk[k]` is the sub-diagonal block of block row
/// `k > 0` (upstream's `lblk(:,:,k-1)`, `lblk[0]` unread) and `ublk[k]` the
/// super-diagonal block of block row `k < nz-1` (`ublk[nz-1]` unread); each
/// block is row-major `blk[r*nvar + c] = blk(r+1, c+1)`.
///
/// In upstream order: `compute_block_preconditioner` and
/// `compute_block_left_preconditioner` (`:185-187`), `b_flat = b / pc`
/// (`:197-203`), `AB(4*nvar+1, N) = 0` then the `dblk` (`:206-220`) and
/// `lblk`/`ublk` (`:222-244`) entries divided by both preconditioners,
/// `DGBSVX(FACT='N', ..., KL = KU = 2*nvar)` (`:247-249`), `ierr = N+1`
/// with the messages and the `lower.data`/`upper.data`/`diagonal.data`
/// dumps on units 10-12 when `ierr /= 0 .or. rcond < 1d-10` (`:252-276`),
/// and `x = x_flat / left_pre_conditioner` (`:284-290`). A zero
/// preconditioner divides as IEEE-754 does. When `DGBSVX` stopped at a zero
/// pivot, `x_flat` keeps its `-finit-real=snan` fill and every `x` is
/// `0x7FFC000000000000` (the `divsd` of that signalling NaN).
///
/// # Errors
///
/// [`MtxError::DimensionMismatch`] on shape mismatches;
/// [`MtxError::InvalidParameter`] when the diagnostic files cannot be
/// written; converted LAPACK argument errors.
pub fn dgbsvx_block_tridiagonal(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    dblk: &[f64],
    ublk: &[f64],
    b: &[f64],
) -> Result<PreconditionedSolve, MtxError> {
    let blk_sz = check_block_slices_allow_empty(nvar, nz, lblk, dblk, ublk)?;
    let n = nz * nvar;
    if b.len() != n {
        return Err(MtxError::DimensionMismatch(
            "rhs b length must equal nz * nvar",
        ));
    }

    // DGBSVX_wrapper.f90:184-187
    let mut row_pc = vec![0.0_f64; n];
    compute_block_preconditioner(nvar, nz, lblk, dblk, ublk, &mut row_pc)?;
    let mut col_pc = vec![0.0_f64; n];
    compute_block_left_preconditioner(
        nvar,
        nz,
        lblk,
        dblk,
        ublk,
        &row_pc,
        &mut col_pc,
    )?;

    // DGBSVX_wrapper.f90:196-203: b_flat(i) = b(i) / pre_conditioner(i).
    let b_flat: Vec<f64> = b
        .iter()
        .zip(row_pc.iter())
        .map(|(&bi, &ri)| f_div_mesa(bi, ri))
        .collect();

    // KL = KU = 2*nvar, LDAB = KL+KU+1 (DGBSVX_wrapper.f90:170-181).
    let kl = 2 * nvar;
    let ku = 2 * nvar;
    let ldab = kl + ku + 1;
    // 0-based (row, col) of AB(KU+1+d, col+1) is ku + d.
    let mut ab = vec![0.0_f64; ldab * n];
    // DGBSVX_wrapper.f90:205-220 (dblk), :222-244 (lblk and ublk).
    for i in 0..nz {
        let blk_off = i * blk_sz;
        let eq_off = i * nvar;
        for r in 0..nvar {
            for c in 0..nvar {
                let col_m = eq_off + c;
                ab[(ku + r - c) + col_m * ldab] = f_div_mesa(
                    f_div_mesa(
                        dblk[blk_off + r * nvar + c],
                        row_pc[eq_off + r],
                    ),
                    col_pc[col_m],
                );
            }
        }
    }
    for i in 0..nz.saturating_sub(1) {
        let l_off = (i + 1) * blk_sz;
        let u_off = i * blk_sz;
        for r in 0..nvar {
            for c in 0..nvar {
                let col_l = i * nvar + c;
                let col_u = (i + 1) * nvar + c;
                ab[(ku + nvar + r - c) + col_l * ldab] = f_div_mesa(
                    f_div_mesa(
                        lblk[l_off + r * nvar + c],
                        row_pc[(i + 1) * nvar + r],
                    ),
                    col_pc[col_l],
                );
                ab[(ku - nvar + r - c) + col_u * ldab] = f_div_mesa(
                    f_div_mesa(
                        ublk[u_off + r * nvar + c],
                        row_pc[i * nvar + r],
                    ),
                    col_pc[col_u],
                );
            }
        }
    }

    // DGBSVX_wrapper.f90:246-249
    let sol = dgbsvx_fact_n(b'N', n, kl, ku, &ab, ldab, &b_flat)?;
    let mut ierr = sol.info;
    // DGBSVX_wrapper.f90:252-281
    if ierr != 0 || sol.rcond < 1.0e-10 {
        println!(" WARNING: Matrix is singular to machine precision.");
        println!(" RCOND = {}", list_directed_real(sol.rcond));
        println!(
            " ierr = {}",
            list_directed_int(i64::try_from(ierr).unwrap_or(i64::MAX))
        );
        println!(
            " N = {}",
            list_directed_int(i64::try_from(n).unwrap_or(i64::MAX))
        );
        println!(
            " nvars, nblocks{}{}",
            list_directed_int(i64::try_from(nvar).unwrap_or(i64::MAX)),
            list_directed_int(i64::try_from(nz).unwrap_or(i64::MAX))
        );
        fortran_open(10, "lower.data").map_err(io_err)?;
        fortran_open(11, "upper.data").map_err(io_err)?;
        fortran_open(12, "diagonal.data").map_err(io_err)?;
        for k in 0..nz {
            for k1 in 0..nvar {
                for k2 in 0..nvar {
                    if k + 1 < nz {
                        // lblk(k1,k2,k) of the unpadded call (block row k+1).
                        let l = lblk[(k + 1) * blk_sz + k1 * nvar + k2];
                        let u = ublk[k * blk_sz + k1 * nvar + k2];
                        fortran_write_record(10, &list_directed_real(l))
                            .map_err(io_err)?;
                        fortran_write_record(11, &list_directed_real(u))
                            .map_err(io_err)?;
                    }
                    let d = dblk[k * blk_sz + k1 * nvar + k2];
                    fortran_write_record(12, &list_directed_real(d))
                        .map_err(io_err)?;
                }
            }
        }
        for unit in 10..=12 {
            fortran_write_record(unit, " ---").map_err(io_err)?;
        }
        ierr = n + 1;
    }

    // DGBSVX_wrapper.f90:283-290: x = x_flat / left_pre_conditioner.
    let x: Vec<f64> = match sol.x {
        Some(xf) => xf
            .iter()
            .zip(col_pc.iter())
            .map(|(&xi, &ci)| f_div_mesa(xi, ci))
            .collect(),
        None => vec![f64::from_bits(QNAN_FROM_SNAN_INIT); n],
    };

    Ok(PreconditionedSolve {
        x,
        rcond: sol.rcond,
        row_scale: row_pc,
        col_scale: col_pc,
        ierr,
    })
}

/// Builds the padded layout of [`dgbsvx_block_tridiagonal`] from the
/// `(nblocks-1)`-block `ublk`/`lblk` of `DGBSVX_block_tridiagonal(_pc)`.
fn pad_blocks(
    nvar: usize,
    nz: usize,
    lblk: &[f64],
    ublk: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), MtxError> {
    let blk_sz = nvar * nvar;
    let m = nz.saturating_sub(1) * blk_sz;
    if lblk.len() < m || ublk.len() < m {
        return Err(MtxError::DimensionMismatch(
            "lblk/ublk must hold nblocks-1 blocks",
        ));
    }
    let mut lp = vec![0.0_f64; nz * blk_sz];
    let mut up = vec![0.0_f64; nz * blk_sz];
    if nz > 0 {
        lp[blk_sz..].copy_from_slice(&lblk[..m]);
        up[..m].copy_from_slice(&ublk[..m]);
    }
    Ok((lp, up))
}

/// `DGBSVX_block_tridiagonal(ublk, lblk, dblk, x, b, nblocks, nvar, ierr)`
/// (`mtx/public/mtx_lib.f90:112-130`): `lblk(:,:,i)` and `ublk(:,:,i)`
/// (`i = 1..nblocks-1`) couple block rows `i+1`/`i`, passed unchanged to the
/// wrapper. Returns `(x, ierr)`.
///
/// # Errors
///
/// As [`dgbsvx_block_tridiagonal`].
pub fn mtx_dgbsvx_block_tridiagonal(
    nvar: usize,
    nz: usize,
    ublk: &[f64],
    lblk: &[f64],
    dblk: &[f64],
    b: &[f64],
) -> Result<(Vec<f64>, usize), MtxError> {
    let (lp, up) = pad_blocks(nvar, nz, lblk, ublk)?;
    let sol = dgbsvx_block_tridiagonal(nvar, nz, &lp, dblk, &up, b)?;
    Ok((sol.x, sol.ierr))
}

/// `DGBSVX_block_tridiagonal_pc(ublk, lblk, dblk, pre_conditioner, x, b,
/// nblocks, nvar, ierr)` (`mtx/public/mtx_lib.f90:82-100`). Returns
/// `(pre_conditioner, x, ierr)`.
///
/// # Errors
///
/// As [`dgbsvx_block_tridiagonal`].
pub fn mtx_dgbsvx_block_tridiagonal_pc(
    nvar: usize,
    nz: usize,
    ublk: &[f64],
    lblk: &[f64],
    dblk: &[f64],
    b: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, usize), MtxError> {
    let (lp, up) = pad_blocks(nvar, nz, lblk, ublk)?;
    let sol = dgbsvx_block_tridiagonal(nvar, nz, &lp, dblk, &up, b)?;
    Ok((sol.row_scale, sol.x, sol.ierr))
}

/// `DGBSVX_block_tridiagonal_padded(ublk, lblk, dblk, x, b, nblocks, nvar,
/// rcond, ierr)` (`mtx/public/mtx_lib.f90:50-68`): passes
/// `ublk(:,:,1:nblocks-1)` and `lblk(:,:,2:nblocks)` to the wrapper, which
/// is [`dgbsvx_block_tridiagonal`]'s own layout. Returns `(x, rcond, ierr)`.
///
/// # Errors
///
/// As [`dgbsvx_block_tridiagonal`].
pub fn mtx_dgbsvx_block_tridiagonal_padded(
    nvar: usize,
    nz: usize,
    ublk: &[f64],
    lblk: &[f64],
    dblk: &[f64],
    b: &[f64],
) -> Result<(Vec<f64>, f64, usize), MtxError> {
    let sol = dgbsvx_block_tridiagonal(nvar, nz, lblk, dblk, ublk, b)?;
    Ok((sol.x, sol.rcond, sol.ierr))
}
