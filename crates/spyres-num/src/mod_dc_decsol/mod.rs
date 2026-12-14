//! Linear-algebra glue of the Hairer-family integrators, from
//! `num/private/mod_dc_decsol.f` and the `.dek` files it includes: `decomc`
//! and `decsolc_done` (`decomc.dek`), `decomr` (`decomr.dek`), `estrad`
//! (`estrad.dek`), `decsol_done` (`decsol_done.dek`), `slvrad`
//! (`slvrad.dek`) and `slvrod` (`slvrod.dek`).
//!
//! Every routine dispatches on `ijob` (1 to 15, labelled `GOTO` in the
//! Fortran) between the dense, banded, mass-matrix, second-order,
//! sparse and block-tridiagonal variants. Arrays are flat column-major
//! slices addressed with the 1-based `(i, j)` of the Fortran through
//! `ix`, with leading dimensions `ldjac`, `ldmas` and `lde1`. The
//! `lrd`/`rpar_decsol`, `lid`/`ipar_decsol` and `lcd`/`cpar_decsol` work
//! arrays of the Fortran interfaces belong to the solver object that
//! implements the traits below, so they are not arguments here.
//!
//! `slvseu.dek` is not included by `mod_dc_decsol.f` (it is not compiled
//! upstream), so it is declared not applicable in the port manifest.

mod decomc;
mod decomr;
mod estrad;
mod slvrad;
mod slvrod;

pub use decomc::{decomc, decsolc_done};
pub use decomr::{decomr, decsol_done};
pub use estrad::{estrad, EstradFcn, EstradScalars};
pub use slvrad::slvrad;
pub use slvrod::slvrod;

use spyres_mtx::SparseFormat;

/// `decsols` of `mtx/public/mtx_decsols.dek`: sparse real factor/solve.
pub trait Decsols {
    /// One call; `iop` 0 factors, 1 solves, 2 deallocates. Returns `ier`.
    fn decsols(
        &mut self,
        iop: i32,
        n: usize,
        nzmax: usize,
        ia: &[usize],
        ja: &[usize],
        sa: &mut [f64],
        b: &mut [f64],
    ) -> i32;
}

/// `decsolc` of `mtx/public/mtx_decsolc.dek`: dense or banded complex
/// factor/solve with the real and imaginary parts in separate arrays.
pub trait Decsolc {
    /// One call; `iop` 0 factors, 1 solves, 2 deallocates. Returns `ier`.
    fn decsolc(
        &mut self,
        iop: i32,
        n: usize,
        ndim: usize,
        ar: &mut [f64],
        ai: &mut [f64],
        ml: usize,
        mu: usize,
        br: &mut [f64],
        bi: &mut [f64],
        ip: &mut [i32],
    ) -> i32;
}

/// `decsolcs` of `mtx/public/mtx_decsolcs.dek`: sparse complex
/// factor/solve.
pub trait Decsolcs {
    /// One call; `iop` 0 factors, 1 solves, 2 deallocates. Returns `ier`.
    fn decsolcs(
        &mut self,
        iop: i32,
        n: usize,
        nzmax: usize,
        ia: &[usize],
        ja: &[usize],
        sar: &mut [f64],
        sai: &mut [f64],
        br: &mut [f64],
        bi: &mut [f64],
    ) -> i32;
}

/// The integer dimensions every routine here receives (`n`, `ldjac`,
/// `mljac`, `mujac`, `ldmas`, `mlmas`, `mumas`, `m1`, `m2`, `nm1`, `lde1`,
/// `mle`, `mue`, `mbjac`, `mbb`, `mdiag`, `mdiff`, `mbdiag`). Routines that
/// do not read `mljac`/`mujac` ignore them.
#[derive(Clone, Copy, Debug, Default)]
pub struct HairerDims {
    /// Order of the system.
    pub n: usize,
    /// Leading dimension of `fjac`.
    pub ldjac: usize,
    /// Lower bandwidth of the Jacobian.
    pub mljac: usize,
    /// Upper bandwidth of the Jacobian.
    pub mujac: usize,
    /// Leading dimension of `fmas`.
    pub ldmas: usize,
    /// Lower bandwidth of the mass matrix.
    pub mlmas: usize,
    /// Upper bandwidth of the mass matrix.
    pub mumas: usize,
    /// Number of second-order-structure (differential) equations.
    pub m1: usize,
    /// Step of the second-order structure.
    pub m2: usize,
    /// `n - m1`.
    pub nm1: usize,
    /// Leading dimension of the decomposed matrices.
    pub lde1: usize,
    /// Lower bandwidth of the decomposed matrix.
    pub mle: usize,
    /// Upper bandwidth of the decomposed matrix.
    pub mue: usize,
    /// Number of Jacobian rows stored in band form.
    pub mbjac: usize,
    /// Number of mass-matrix rows stored in band form.
    pub mbb: usize,
    /// Row of the diagonal in the decomposed band matrix.
    pub mdiag: usize,
    /// Row offset of the mass matrix in the decomposed band matrix.
    pub mdiff: usize,
    /// Row of the diagonal in the band mass matrix.
    pub mbdiag: usize,
}

/// Sparse-matrix description (`isparse`, `nzmax`, `ia`, `ja`).
#[derive(Clone, Copy, Debug)]
pub struct SparseArgs<'a> {
    /// Storage format (`isparse`).
    pub isparse: SparseFormat,
    /// Number of stored entries.
    pub nzmax: usize,
    /// Pointer array, `ia(n+1)`, 1-based.
    pub ia: &'a [usize],
    /// Index array, `ja(nzmax)`, 1-based.
    pub ja: &'a [usize],
}

/// Block-tridiagonal description (`caller_id`, `nvar`, `nz`, and the
/// `lblk`, `dblk`, `ublk` arrays, each `(nvar, nvar, nz)` flat). `nvar = 0`
/// selects the non-block paths.
#[derive(Debug)]
pub struct BlockArgs<'a> {
    /// Caller identity passed to `decsolblk`.
    pub caller_id: i32,
    /// Block size.
    pub nvar: usize,
    /// Number of blocks.
    pub nz: usize,
    /// Lower blocks.
    pub lblk: &'a mut [f64],
    /// Diagonal blocks.
    pub dblk: &'a mut [f64],
    /// Upper blocks.
    pub ublk: &'a mut [f64],
}

/// Column-major offset of the 1-based Fortran element `(i, j)` of an array
/// with leading dimension `ld`.
#[inline]
pub(super) const fn ix(ld: usize, i: usize, j: usize) -> usize {
    (i - 1) + (j - 1) * ld
}

/// Fortran `max(1, a - b)` for non-negative integers.
#[inline]
pub(super) fn lo(a: usize, b: usize) -> usize {
    a.saturating_sub(b).max(1)
}

/// Fortran `a - b + c` where the sum is positive.
#[inline]
pub(super) const fn off(a: usize, c: usize, b: usize) -> usize {
    (a + c) - b
}

/// Target of the computed `GOTO (1,2,...,15), ijob` that opens each routine:
/// a value outside `1..=15` selects no label and execution continues with the
/// next statement, which is label `1` (the full-matrix case) in every routine
/// (`decomr.dek:78`, `decomc.dek:31,332`, `decsol_done.dek:41`,
/// `estrad.dek:48,272`, `slvrad.dek:42`, `slvrod.dek:146`).
pub(super) const fn goto_label(ijob: i32) -> i32 {
    if ijob >= 1 && ijob <= 15 {
        ijob
    } else {
        1
    }
}

pub(super) fn invalid(routine: &str, ijob: i32) -> ! {
    // `write(*,*) '<routine>: invalid ijob'; call mesa_error`.
    panic!("{routine}: invalid ijob {ijob}");
}
