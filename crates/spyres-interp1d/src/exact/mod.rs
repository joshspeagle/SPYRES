//! Line-for-line transcriptions of MESA `26.4.1` `interp_1d`
//! (`interp_1d/private/interp_1d_{misc,mp,pm}.f90`,
//! `interp_1d/public/interp_1d_{def,lib}.f90` and their `_sg` single-precision
//! twins), written once over [`Real`] (`f64` for the default build, `f32` for
//! the `_sg` files).
//!
//! These routines keep upstream's calling convention: coefficient arrays are
//! flat slices `f1(1:4*nx)` with `f(i, k) = f1[4*(k-1) + (i-1)]`, work arrays
//! are flat slices `work1(1:nx*nwork)`, `ierr` is returned, and nothing is
//! validated that upstream does not validate. Index arguments are 1-based in
//! the comments and 0-based in the slices.

pub mod ad;
pub mod lib_api;
pub mod misc;
pub mod mp;
pub mod pm;
pub mod real;

pub use real::Real;

/// `mp_work_size` (`interp_1d_def.f90`).
pub const MP_WORK_SIZE: i32 = 14;
/// `pm_work_size` (`interp_1d_def.f90`).
pub const PM_WORK_SIZE: i32 = 3;
/// `average` (`interp_1d_def.f90`).
pub const AVERAGE: i32 = 1;
/// `quartic` (`interp_1d_def.f90`).
pub const QUARTIC: i32 = 2;
/// `super_bee` (`interp_1d_def.f90`).
pub const SUPER_BEE: i32 = 3;

/// Index of `f(i, k)` in the flat coefficient array `f1(1:4*nx)` (1-based
/// `i` in `1..=4` and `k`).
#[inline]
#[must_use]
pub(crate) fn fx(i: usize, k: usize) -> usize {
    4 * (k - 1) + (i - 1)
}

/// The message upstream writes to standard output when two abscissae
/// coincide (`'(a,1x,2i5,1x,a)'`, e.g. `interp_1d_pm.f90:68`).
pub(crate) fn report_same_x(i: usize, ip1: usize, str: &str) {
    println!(
        "same interpolation x values at {i:5}{ip1:5} for {}",
        str.trim_end()
    );
}
