// SPDX-License-Identifier: GPL-3.0-or-later
//! Odd-even block cyclic reduction (`mtx/private/bcyclic.f90`), transcribed
//! on upstream's flat column-major storage.
//!
//! `lblk1`, `dblk1`, `ublk1` hold `nz` blocks of `nvar x nvar` reals, block
//! `k` (1-based) at `nvar2*(k-1) + 1 ..` and column-major inside the block
//! (`dmat(1:nvar,1:nvar) => dblk1(...)`); `ipivot1` and `brhs1` hold `nz`
//! segments of `nvar`. Upstream keeps the copies of the odd `u`/`l` blocks
//! in the module variable `odd_storage` (`bcyclic.f90:33-38`), shared
//! between `bcyclic_factor` and the following `bcyclic_solve`; here that
//! state is an [`OddStorage`] value the caller passes to both.
//!
//! The OpenMP loops (`!$omp parallel do`) have independent iterations and
//! are run in order; where several iterations set `ierr`, the last one in
//! loop order wins, as with one thread.

// Updates are written `a = a - b*c` as in the Fortran.
#![allow(clippy::assign_op_pattern)]

use crate::lapack::dlamch;
use crate::my_lapack95_unwired::{
    my_gemm0_p1, my_gemm_p1, my_gemm_plus_mm, my_gemv, my_gemv_mv, my_gemv_p1,
    my_gemv_p_mv, my_getf2, my_getrs,
};
use crate::MtxError;

/// One entry of upstream's `type(ulstore)` (`bcyclic.f90:33-36`).
#[derive(Debug, Clone, Default)]
struct UlStore {
    ul_size: usize,
    umat1: Vec<f64>,
    lmat1: Vec<f64>,
}

/// Upstream's module variable `odd_storage` (`bcyclic.f90:38`):
/// `None` until the first `bcyclic_factor` allocates it.
#[derive(Debug, Clone, Default)]
pub struct OddStorage {
    levels: Option<Vec<UlStore>>,
}

impl OddStorage {
    /// The unassociated `odd_storage => null()` of `bcyclic.f90:38`.
    #[must_use]
    pub const fn new() -> Self {
        Self { levels: None }
    }

    /// `clear_storage` (`bcyclic.f90:273-285`): deallocate and nullify.
    pub fn clear_storage(&mut self) {
        self.levels = None;
    }

    fn level(&self, nlevel: usize) -> Result<&UlStore, MtxError> {
        self.levels.as_ref().and_then(|v| v.get(nlevel - 1)).ok_or(
            MtxError::InvalidParameter(
                "bcyclic: odd_storage level not allocated (unassociated \
                 pointer read upstream, #169)",
            ),
        )
    }
}

fn blk(v: &[f64], off: usize, len: usize) -> Result<&[f64], MtxError> {
    v.get(off..off + len).ok_or(MtxError::DimensionMismatch(
        "bcyclic: block section outside the array (#169)",
    ))
}

fn blk_mut(
    v: &mut [f64],
    off: usize,
    len: usize,
) -> Result<&mut [f64], MtxError> {
    v.get_mut(off..off + len).ok_or(MtxError::DimensionMismatch(
        "bcyclic: block section outside the array (#169)",
    ))
}

fn piv(v: &[i32], off: usize, len: usize) -> Result<&[i32], MtxError> {
    v.get(off..off + len).ok_or(MtxError::DimensionMismatch(
        "bcyclic: pivot section outside the array (#169)",
    ))
}

fn piv_mut(
    v: &mut [i32],
    off: usize,
    len: usize,
) -> Result<&mut [i32], MtxError> {
    v.get_mut(off..off + len).ok_or(MtxError::DimensionMismatch(
        "bcyclic: pivot section outside the array (#169)",
    ))
}

/// `maxlevels` of `bcyclic.f90:73-79` and `:195-201`.
fn max_levels(nz: usize) -> usize {
    let mut ncycle = 1usize;
    let mut maxlevels = 0usize;
    while ncycle < nz {
        ncycle *= 2;
        maxlevels += 1;
    }
    maxlevels.max(1)
}

/// `bcyclic_factor(lblk1, dblk1, ublk1, ipivot1, brhs1, nvar, nz, sparse,
/// lrd, rpar_decsol, lid, ipar_decsol, ierr)` (`mtx/private/bcyclic.f90:44-165`).
///
/// Reallocates `odd_storage` with `maxlevels + 3` levels when it is
/// unassociated or holds fewer than `maxlevels` (`:81-98`); returns
/// `ierr = -1` with upstream's message for `sparse` (`:103-107`); runs
/// [`cycle_onestep`] per level (`:115-138`), then factors block 1 with
/// `my_getf2` and `sfmin = dlamch('S')` (`:143-151`). Returns `ierr`
/// (`brhs1`, `rpar_decsol` and `ipar_decsol` are not read).
///
/// # Errors
///
/// [`MtxError`] for array sections outside the arrays (`#169`).
pub fn bcyclic_factor(
    storage: &mut OddStorage,
    lblk1: &mut [f64],
    dblk1: &mut [f64],
    ublk1: &mut [f64],
    ipivot1: &mut [i32],
    nvar: usize,
    nz: usize,
    sparse: bool,
) -> Result<i32, MtxError> {
    // bcyclic.f90:73-79
    let maxlevels = max_levels(nz);
    // bcyclic.f90:81-98
    let mut have_odd_storage = storage.levels.is_some();
    if have_odd_storage
        && storage.levels.as_ref().map_or(0, Vec::len) < maxlevels
    {
        storage.clear_storage();
        have_odd_storage = false;
    }
    if !have_odd_storage {
        storage.levels = Some(vec![UlStore::default(); maxlevels + 3]);
    }
    // bcyclic.f90:100: nslevel(maxlevels)
    let mut nslevel = vec![0usize; maxlevels];
    // bcyclic.f90:103-107
    if sparse {
        println!(" no support for sparse matrix in bcyclic");
        return Ok(-1);
    }
    // bcyclic.f90:109-138
    let mut ncycle = 1usize;
    let mut nstemp = nz;
    let mut nlevel = 1usize;
    loop {
        nslevel[nlevel - 1] = nstemp;
        let ierr = cycle_onestep(
            storage, nvar, nz, nstemp, ncycle, nlevel, sparse, lblk1, dblk1,
            ublk1, ipivot1,
        )?;
        if ierr != 0 {
            return Ok(ierr);
        }
        if nstemp == 1 {
            break;
        }
        nstemp = nstemp.div_ceil(2);
        nlevel += 1;
        ncycle *= 2;
        if nlevel > maxlevels {
            break;
        }
    }
    // bcyclic.f90:143-151
    let nvar2 = nvar * nvar;
    let sfmin = dlamch::SFMIN;
    let mut ierr = 0_i32;
    my_getf2(
        nvar,
        blk_mut(dblk1, 0, nvar2)?,
        nvar,
        piv_mut(ipivot1, 0, nvar)?,
        sfmin,
        &mut ierr,
    )?;
    if ierr != 0 {
        println!(" row 1 factor failed in bcyclic_factor");
        return Ok(ierr);
    }
    Ok(0)
}

/// `bcyclic_solve(...)` (`mtx/private/bcyclic.f90:168-270`): forward
/// [`cycle_rhs`] per level (`:212-231`), `my_getrs` on block 1 (`:235-243`),
/// then [`cycle_solve`] back up the levels (`:246-256`; `ierr = -1` if the
/// level count runs below 1). Returns `ierr`.
///
/// # Errors
///
/// [`MtxError`] for array sections outside the arrays or an
/// unallocated `odd_storage` level (`#169`).
pub fn bcyclic_solve(
    storage: &OddStorage,
    lblk1: &[f64],
    dblk1: &[f64],
    ublk1: &[f64],
    ipivot1: &[i32],
    brhs1: &mut [f64],
    nvar: usize,
    nz: usize,
    sparse: bool,
) -> Result<i32, MtxError> {
    // bcyclic.f90:193-201
    let nvar2 = nvar * nvar;
    let maxlevels = max_levels(nz);
    let mut nslevel = vec![0usize; maxlevels];
    // bcyclic.f90:206-231
    let mut ncycle = 1usize;
    let mut nstemp = nz;
    let mut nlevel = 1usize;
    loop {
        nslevel[nlevel - 1] = nstemp;
        let ierr = cycle_rhs(
            storage, nstemp, nvar, ncycle, nlevel, sparse, dblk1, brhs1,
            ipivot1,
        )?;
        if ierr != 0 {
            return Ok(ierr);
        }
        if nstemp == 1 {
            break;
        }
        nstemp = nstemp.div_ceil(2);
        nlevel += 1;
        ncycle *= 2;
        if nlevel > maxlevels {
            break;
        }
    }
    // bcyclic.f90:235-243
    let ierr = my_getrs(
        nvar,
        1,
        blk(dblk1, 0, nvar2)?,
        nvar,
        piv(ipivot1, 0, nvar)?,
        blk_mut(brhs1, 0, nvar)?,
        nvar,
    )?;
    if ierr != 0 {
        println!(" failed in bcyclic_solve");
        return Ok(ierr);
    }
    // bcyclic.f90:246-256
    let mut ierr = 0_i32;
    while ncycle > 1 {
        ncycle /= 2;
        if nlevel <= 1 {
            ierr = -1;
            break;
        }
        nlevel -= 1;
        nstemp = nslevel[nlevel - 1];
        cycle_solve(
            nvar, nz, ncycle, nstemp, nlevel, sparse, lblk1, ublk1, brhs1,
        )?;
    }
    Ok(ierr)
}

/// `cycle_onestep(nvar, nz, nblk, ncycle, nlevel, sparse, lblk1, dblk1,
/// ublk1, ipivot1, ierr)` (`mtx/private/bcyclic.f90:288-453`).
///
/// Grows `odd_storage(nlevel)` to `FLOOR(min_sz*1.1) + 100` (default-real
/// product) when smaller than `min_sz = nvar2*kcount` (`:313-324`), copies
/// the odd `u`/`l` blocks (`:327-335`), factors the even diagonal blocks
/// with `my_getf2` (`:346-365`), replaces the even `l`/`u` by
/// `-d^{-1} l`, `-d^{-1} u` with `my_getrs` (`:369-390`), and forms the new
/// odd blocks with `my_gemm0_p1`, `my_gemm_plus_mm` and `my_gemm_p1`
/// (`:394-449`). Returns `ierr`.
///
/// # Errors
///
/// [`MtxError`] for array sections outside the arrays (`#169`).
pub fn cycle_onestep(
    storage: &mut OddStorage,
    nvar: usize,
    _nz: usize,
    nblk: usize,
    ncycle: usize,
    nlevel: usize,
    _sparse: bool,
    lblk1: &mut [f64],
    dblk1: &mut [f64],
    ublk1: &mut [f64],
    ipivot1: &mut [i32],
) -> Result<i32, MtxError> {
    // bcyclic.f90:307-312
    let mut ierr = 0_i32;
    let sfmin = dlamch::SFMIN;
    let nvar2 = nvar * nvar;
    let nmin = 1usize;
    // Fortran integer division truncates toward zero: (0-1)/2 == 0.
    let kcount = 1 + nblk.saturating_sub(nmin) / 2;
    let min_sz = nvar2 * kcount;
    // bcyclic.f90:313-324
    {
        let levels =
            storage.levels.as_mut().ok_or(MtxError::InvalidParameter(
                "cycle_onestep: odd_storage unassociated (#169)",
            ))?;
        let lv =
            levels
                .get_mut(nlevel - 1)
                .ok_or(MtxError::InvalidParameter(
                    "cycle_onestep: odd_storage(nlevel) out of bounds (#169)",
                ))?;
        if lv.ul_size < min_sz {
            // FLOOR(min_sz*1.1): integer * default real 1.1 (single
            // precision) then FLOOR.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let new_sz = ((min_sz as f32) * 1.1_f32).floor() as usize + 100;
            lv.ul_size = new_sz;
            lv.umat1 = vec![0.0; new_sz];
            lv.lmat1 = vec![0.0; new_sz];
        }
        // bcyclic.f90:327-335 (OpenMP private kcount)
        let mut ns = nmin;
        while ns <= nblk {
            let kc = (ns - nmin) / 2 + 1;
            let shift = nvar2 * (kc - 1);
            let shift2 = nvar2 * ncycle * (ns - 1);
            for i in 0..nvar2 {
                lv.umat1[shift + i] = blk(ublk1, shift2 + i, 1)?[0];
                lv.lmat1[shift + i] = blk(lblk1, shift2 + i, 1)?[0];
            }
            ns += 2;
        }
        // bcyclic.f90:338-342 (kcount keeps its pre-loop value).
        if nvar2 * kcount > lv.ul_size {
            println!(" nvar2*kcount > ul_size in cycle_onestep");
            return Ok(-1);
        }
    }

    // bcyclic.f90:346-365: LU of the even diagonal blocks.
    let nmin = 2usize;
    let mut ns = nmin;
    while ns <= nblk {
        let k = ncycle * (ns - 1) + 1;
        let shift1 = nvar * (k - 1);
        let shift2 = nvar * shift1;
        let mut ierr_loc = 0_i32;
        my_getf2(
            nvar,
            blk_mut(dblk1, shift2, nvar2)?,
            nvar,
            piv_mut(ipivot1, shift1, nvar)?,
            sfmin,
            &mut ierr_loc,
        )?;
        if ierr_loc != 0 {
            ierr = ierr_loc;
        }
        ns += 2;
    }
    if ierr != 0 {
        return Ok(ierr);
    }

    // bcyclic.f90:369-390: l = -d^{-1} l, u = -d^{-1} u for even blocks.
    let mut ns = nmin;
    while ns <= nblk {
        let k = ncycle * (ns - 1) + 1;
        let shift1 = nvar * (k - 1);
        let shift2 = nvar * shift1;
        let dmat = blk(dblk1, shift2, nvar2)?;
        let ipivot = piv(ipivot1, shift1, nvar)?;
        let lmat = blk_mut(lblk1, shift2, nvar2)?;
        let ierr_loc = my_getrs(nvar, nvar, dmat, nvar, ipivot, lmat, nvar)?;
        if ierr_loc != 0 {
            ierr = ierr_loc;
        }
        for v in lmat.iter_mut() {
            *v = -*v;
        }
        let umat = blk_mut(ublk1, shift2, nvar2)?;
        let ierr_loc = my_getrs(nvar, nvar, dmat, nvar, ipivot, umat, nvar)?;
        if ierr_loc != 0 {
            ierr = ierr_loc;
        }
        for v in umat.iter_mut() {
            *v = -*v;
        }
        ns += 2;
    }
    if ierr != 0 {
        return Ok(ierr);
    }

    // bcyclic.f90:394-449: new odd blocks.
    let lv = storage.level(nlevel)?;
    let nmin = 1usize;
    let ntask = 3 * (1 + nblk.saturating_sub(nmin) / 2);
    for i in 1..=ntask {
        let ns = 2 * ((i - 1) / 3) + nmin;
        let k = ncycle * (ns - 1) + 1;
        let shift2 = nvar2 * (k - 1);
        let next = (ns < nblk).then(|| nvar2 * ncycle * ns);
        let prev = (ns > 1).then(|| nvar2 * ncycle * (ns - 2));
        let kc = 1 + (ns - nmin) / 2;
        let shift = nvar2 * (kc - 1);
        let lmat0 = blk(&lv.lmat1, shift, nvar2)?;
        let umat0 = blk(&lv.umat1, shift, nvar2)?;
        match (i - 1) % 3 {
            0 => {
                if let Some(p) = prev {
                    // lmat = matmul(lmat0, lprev)
                    let lprev = blk(lblk1, p, nvar2)?.to_vec();
                    let lmat = blk_mut(lblk1, shift2, nvar2)?;
                    my_gemm0_p1(
                        nvar, nvar, nvar, lmat0, nvar, &lprev, nvar, lmat, nvar,
                    )?;
                }
            }
            1 => {
                if let Some(nx) = next {
                    // umat = matmul(umat0, unext)
                    let unext = blk(ublk1, nx, nvar2)?.to_vec();
                    let umat = blk_mut(ublk1, shift2, nvar2)?;
                    my_gemm0_p1(
                        nvar, nvar, nvar, umat0, nvar, &unext, nvar, umat, nvar,
                    )?;
                }
            }
            _ => {
                if let Some(nx) = next {
                    let lnext = blk(lblk1, nx, nvar2)?;
                    let dmat = blk_mut(dblk1, shift2, nvar2)?;
                    if let Some(p) = prev {
                        // dmat = dmat + matmul(umat0, lnext) + matmul(lmat0,uprev)
                        let uprev = blk(ublk1, p, nvar2)?;
                        my_gemm_plus_mm(
                            nvar, nvar, nvar, umat0, nvar, lnext, nvar, lmat0,
                            nvar, uprev, nvar, dmat, nvar,
                        )?;
                    } else {
                        // dmat = dmat + matmul(umat0, lnext)
                        my_gemm_p1(
                            nvar, nvar, nvar, umat0, nvar, lnext, nvar, dmat,
                            nvar,
                        )?;
                    }
                } else if let Some(p) = prev {
                    // dmat = dmat + matmul(lmat0,uprev)
                    let uprev = blk(ublk1, p, nvar2)?;
                    let dmat = blk_mut(dblk1, shift2, nvar2)?;
                    my_gemm_p1(
                        nvar, nvar, nvar, lmat0, nvar, uprev, nvar, dmat, nvar,
                    )?;
                }
            }
        }
    }
    Ok(0)
}

/// `cycle_rhs(nblk, nvar, ncycle, nlevel, sparse, dblk1, brhs1, ipivot1,
/// ierr)` (`mtx/private/bcyclic.f90:456-531`): `b = d^{-1} b` for the even
/// blocks with `my_getrs` (`:475-490`), then the odd right-hand sides with
/// `my_gemv_mv` / `my_gemv` against the stored odd `u`/`l` (`:493-523`).
/// The closing size check (`:525-529`) reads `kcount`, which is OpenMP
/// `private` in the loop and so still holds its pre-loop `0`; it never
/// fires. Returns `ierr`.
///
/// # Errors
///
/// [`MtxError`] for array sections outside the arrays or an
/// unallocated `odd_storage` level (`#169`).
pub fn cycle_rhs(
    storage: &OddStorage,
    nblk: usize,
    nvar: usize,
    ncycle: usize,
    nlevel: usize,
    _sparse: bool,
    dblk1: &[f64],
    brhs1: &mut [f64],
    ipivot1: &[i32],
) -> Result<i32, MtxError> {
    let mut ierr = 0_i32;
    let nvar2 = nvar * nvar;
    // bcyclic.f90:475-490
    let mut ns = 2usize;
    while ns <= nblk {
        let k = ncycle * (ns - 1) + 1;
        let shift1 = nvar * (k - 1);
        let shift2 = nvar * shift1;
        let ierr_loc = my_getrs(
            nvar,
            1,
            blk(dblk1, shift2, nvar2)?,
            nvar,
            piv(ipivot1, shift1, nvar)?,
            blk_mut(brhs1, shift1, nvar)?,
            nvar,
        )?;
        if ierr_loc != 0 {
            ierr = ierr_loc;
        }
        ns += 2;
    }
    if ierr != 0 {
        return Ok(ierr);
    }
    // bcyclic.f90:493-523
    let lv = storage.level(nlevel)?;
    let nmin = 1usize;
    let kcount_after = 0usize;
    let mut ns = nmin;
    while ns <= nblk {
        let shift1 = nvar * ncycle * (ns - 1);
        let kc = 1 + (ns - nmin) / 2;
        let shift = nvar2 * (kc - 1);
        let umat = blk(&lv.umat1, shift, nvar2)?;
        let lmat = blk(&lv.lmat1, shift, nvar2)?;
        let bprev = if ns > 1 {
            Some(blk(brhs1, nvar * ncycle * (ns - 2), nvar)?.to_vec())
        } else {
            None
        };
        if ns < nblk {
            let bnext = blk(brhs1, nvar * ncycle * ns, nvar)?.to_vec();
            let bptr = blk_mut(brhs1, shift1, nvar)?;
            if let Some(bp) = bprev {
                // bptr = bptr - matmul(umat,bnext) - matmul(lmat,bprev)
                my_gemv_mv(
                    nvar, nvar, umat, nvar, &bnext, lmat, nvar, &bp, bptr,
                )?;
            } else {
                // bptr = bptr - matmul(umat,bnext)
                my_gemv(nvar, nvar, umat, nvar, &bnext, bptr)?;
            }
        } else if let Some(bp) = bprev {
            // bptr = bptr - matmul(lmat,bprev)
            let bptr = blk_mut(brhs1, shift1, nvar)?;
            my_gemv(nvar, nvar, lmat, nvar, &bp, bptr)?;
        }
        ns += 2;
    }
    // bcyclic.f90:525-529
    if nvar2 * kcount_after > lv.ul_size {
        println!(" nvar2*kcount > ul_size in cycle_rhs");
        return Ok(-1);
    }
    Ok(0)
}

/// `cycle_solve(nvar, nz, ncycle, nblk, nlevel, sparse, lblk1, ublk1,
/// brhs1)` (`mtx/private/bcyclic.f90:541-582`): even-index solutions from
/// the odd ones with `my_gemv_p_mv` / `my_gemv_p1`.
///
/// # Errors
///
/// [`MtxError`] for array sections outside the arrays (`#169`).
pub fn cycle_solve(
    nvar: usize,
    _nz: usize,
    ncycle: usize,
    nblk: usize,
    _nlevel: usize,
    _sparse: bool,
    lblk1: &[f64],
    ublk1: &[f64],
    brhs1: &mut [f64],
) -> Result<(), MtxError> {
    let nvar2 = nvar * nvar;
    let mut ns = 2usize;
    while ns <= nblk {
        let shift1 = ncycle * nvar * (ns - 1);
        let shift2 = nvar * shift1;
        let lmat = blk(lblk1, shift2, nvar2)?;
        let bprev = if ns > 1 {
            Some(blk(brhs1, ncycle * nvar * (ns - 2), nvar)?.to_vec())
        } else {
            None
        };
        if ns < nblk {
            let umat = blk(ublk1, shift2, nvar2)?;
            let bnext = blk(brhs1, ncycle * nvar * ns, nvar)?.to_vec();
            let bptr = blk_mut(brhs1, shift1, nvar)?;
            if let Some(bp) = bprev {
                // bptr = bptr + matmul(umat,bnext) + matmul(lmat,bprev)
                my_gemv_p_mv(
                    nvar, nvar, umat, nvar, &bnext, lmat, nvar, &bp, bptr,
                )?;
            } else {
                // bptr = bptr + matmul(umat,bnext)
                my_gemv_p1(nvar, nvar, umat, nvar, &bnext, bptr)?;
            }
        } else if let Some(bp) = bprev {
            // bptr = bptr + matmul(lmat,bprev)
            let bptr = blk_mut(brhs1, shift1, nvar)?;
            my_gemv_p1(nvar, nvar, lmat, nvar, &bp, bptr)?;
        }
        ns += 2;
    }
    Ok(())
}

/// `bcyclic_dble_decsolblk(iop, caller_id, nvar, nz, lblk, dblk, ublk,
/// brhs, ipiv, lrd, rpar_decsol, lid, ipar_decsol, ierr)`
/// (`mtx/public/mtx_bcyclic_dble_decsol.dek:2-36`) with `sparse = .false.`:
/// `iop = 0` factor, `1` solve, `2` `bcyclic_deallocate` (`ierr = 0`,
/// `bcyclic.f90:585-601`), anything else `ierr = -1`. Returns `ierr`.
///
/// # Errors
///
/// As [`bcyclic_factor`] and [`bcyclic_solve`].
pub fn bcyclic_dble_decsolblk(
    iop: i32,
    storage: &mut OddStorage,
    nvar: usize,
    nz: usize,
    lblk: &mut [f64],
    dblk: &mut [f64],
    ublk: &mut [f64],
    brhs: &mut [f64],
    ipiv: &mut [i32],
) -> Result<i32, MtxError> {
    let sparse = false;
    match iop {
        0 => bcyclic_factor(storage, lblk, dblk, ublk, ipiv, nvar, nz, sparse),
        1 => bcyclic_solve(
            storage, lblk, dblk, ublk, ipiv, brhs, nvar, nz, sparse,
        ),
        2 => Ok(0),
        _ => Ok(-1),
    }
}
