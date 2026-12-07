//! Slice-based entry points over the line-for-line transcriptions in
//! [`crate::exact`].
//!
//! Each function packs its arguments into upstream's flat layout, calls the
//! `interp_1d_lib.f90` routine of the same name and unpacks the result. Nothing
//! is validated that upstream does not validate: an upstream `ierr` other than
//! zero becomes [`Interp1dError::Upstream`], and everything else (zero-width
//! or reversed intervals, non-finite data, unsorted queries) takes upstream's
//! path, including its index panics where Fortran would read out of bounds.

use spyres_autodiff::AutoDiffReal2VarOrder1;

use crate::exact::ad::Ad;
use crate::exact::{lib_api, Real, PM_WORK_SIZE};
use crate::{CubicCoeffs, Interp1dError, MpLimiter};

fn check(ierr: i32) -> Result<(), Interp1dError> {
    if ierr == 0 {
        Ok(())
    } else {
        Err(Interp1dError::Upstream { ierr })
    }
}

/// `f1(1:4*nx)` with `f(1, k) = y(k)`.
fn pack_values<T: Real>(y: &[T]) -> Vec<T> {
    let mut f1 = vec![T::zero(); 4 * y.len()];
    for (k, &v) in y.iter().enumerate() {
        f1[4 * k] = v;
    }
    f1
}

fn pack_coeffs(coeffs: &[CubicCoeffs]) -> Vec<f64> {
    coeffs.iter().flatten().copied().collect()
}

fn unpack_coeffs(f1: &[f64]) -> Vec<CubicCoeffs> {
    f1.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
}

/// `interp_pm` (`interp_1d_lib.f90:507-518`): piecewise-monotonic cubic
/// coefficients for values `y` on knots `x`.
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_pm(
    x: &[f64],
    y: &[f64],
) -> Result<Vec<CubicCoeffs>, Interp1dError> {
    let nx = x.len();
    let mut f1 = pack_values(&y[..nx]);
    let mut work = vec![0.0; nx * PM_WORK_SIZE as usize];
    check(lib_api::interp_pm(x, nx, &mut f1, PM_WORK_SIZE, &mut work, ""))?;
    Ok(unpack_coeffs(&f1))
}

/// `interp_pm_slopes_only` (`interp_1d_lib.f90:533-546`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_pm_slopes_only(
    x: &[f64],
    y: &[f64],
) -> Result<Vec<CubicCoeffs>, Interp1dError> {
    let nx = x.len();
    let mut f1 = pack_values(&y[..nx]);
    let mut work = vec![0.0; nx * PM_WORK_SIZE as usize];
    check(lib_api::interp_pm_slopes_only(
        x,
        nx,
        &mut f1,
        PM_WORK_SIZE,
        &mut work,
        "",
    ))?;
    Ok(unpack_coeffs(&f1))
}

/// `interp_4pt_pm` (`interp_1d_lib.f90:549-572`): the three cubic
/// coefficients on the middle interval of four points.
#[must_use]
pub fn interp_4pt_pm(x: &[f64; 4], y: &[f64; 4]) -> [f64; 3] {
    let mut a = [0.0; 3];
    lib_api::interp_4pt_pm(x, y, &mut a);
    a
}

fn m3(
    x: &[f64],
    y: &[f64],
    which: i32,
) -> Result<Vec<CubicCoeffs>, Interp1dError> {
    let nx = x.len();
    let mut f1 = pack_values(&y[..nx]);
    let nwork = crate::exact::MP_WORK_SIZE;
    let mut work = vec![0.0; nx * nwork as usize];
    check(lib_api::interp_m3(x, nx, &mut f1, which, nwork, &mut work, ""))?;
    Ok(unpack_coeffs(&f1))
}

/// `interp_m3` (`interp_1d_lib.f90:599-612`) with the chosen limiter.
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_m3(
    x: &[f64],
    y: &[f64],
    limiter: MpLimiter,
) -> Result<Vec<CubicCoeffs>, Interp1dError> {
    m3(x, y, limiter as i32)
}

/// `interp_m3a` (`interp_1d_lib.f90:615-627`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_m3a(
    x: &[f64],
    y: &[f64],
) -> Result<Vec<CubicCoeffs>, Interp1dError> {
    m3(x, y, crate::exact::AVERAGE)
}

/// `interp_m3b` (`interp_1d_lib.f90`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_m3b(
    x: &[f64],
    y: &[f64],
) -> Result<Vec<CubicCoeffs>, Interp1dError> {
    m3(x, y, crate::exact::SUPER_BEE)
}

/// `interp_m3q` (`interp_1d_lib.f90:630-642`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_m3q(
    x: &[f64],
    y: &[f64],
) -> Result<Vec<CubicCoeffs>, Interp1dError> {
    m3(x, y, crate::exact::QUARTIC)
}

/// `interp_values` (`interp_1d_lib.f90:245-258`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_values(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    x: &[f64],
) -> Result<Vec<f64>, Interp1dError> {
    let f1 = pack_coeffs(coeffs);
    let mut vals = vec![0.0; x.len()];
    check(lib_api::interp_values(
        init_x,
        init_x.len(),
        &f1,
        x.len(),
        x,
        &mut vals,
    ))?;
    Ok(vals)
}

/// `interp_value` (`interp_1d_lib.f90:276-290`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_value(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    xval: f64,
) -> Result<f64, Interp1dError> {
    let f1 = pack_coeffs(coeffs);
    let (v, ierr) = lib_api::interp_value(init_x, init_x.len(), &f1, xval);
    check(ierr)?;
    Ok(v)
}

/// `interp_values_and_slopes` (`interp_1d_lib.f90:293-307`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_values_and_slopes(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    x: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), Interp1dError> {
    let f1 = pack_coeffs(coeffs);
    let (mut vals, mut slopes) = (vec![0.0; x.len()], vec![0.0; x.len()]);
    check(lib_api::interp_values_and_slopes(
        init_x,
        init_x.len(),
        &f1,
        x.len(),
        x,
        &mut vals,
        &mut slopes,
    ))?;
    Ok((vals, slopes))
}

/// `interp_value_and_slope` (`interp_1d_lib.f90:310-325`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_value_and_slope(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    xval: f64,
) -> Result<(f64, f64), Interp1dError> {
    let f1 = pack_coeffs(coeffs);
    let (v, s, ierr) =
        lib_api::interp_value_and_slope(init_x, init_x.len(), &f1, xval);
    check(ierr)?;
    Ok((v, s))
}

/// `integrate_values` (`interp_1d_lib.f90:475-492`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] (`ierr = -1`) when `x` leaves the
/// table, as upstream does.
pub fn integrate_values(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    x: &[f64],
) -> Result<Vec<f64>, Interp1dError> {
    let f1 = pack_coeffs(coeffs);
    let mut vals = vec![0.0; x.len()];
    check(lib_api::integrate_values(
        init_x,
        init_x.len(),
        &f1,
        x.len(),
        x,
        &mut vals,
    ))?;
    Ok(vals)
}

/// `interpolate_vector` (`interp_1d_lib.f90:29-70`) with the interpolant
/// builder `builder(x, y) -> coefficients`.
///
/// # Errors
///
/// Returns the builder's error, or [`Interp1dError::Upstream`].
pub fn interpolate_vector<F>(
    x_old: &[f64],
    v_old: &[f64],
    x_new: &[f64],
    builder: F,
) -> Result<Vec<f64>, Interp1dError>
where
    F: FnOnce(&[f64], &[f64]) -> Result<Vec<CubicCoeffs>, Interp1dError>,
{
    let coeffs = builder(x_old, v_old)?;
    interp_values(x_old, &coeffs, x_new)
}

/// `interpolate_vector_pm` (`interp_1d_lib.f90:118-145`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interpolate_vector_pm(
    x_old: &[f64],
    v_old: &[f64],
    x_new: &[f64],
) -> Result<Vec<f64>, Interp1dError> {
    let mut v_new = vec![0.0; x_new.len()];
    let mut work = vec![0.0; x_old.len() * PM_WORK_SIZE as usize];
    check(lib_api::interpolate_vector_pm(
        x_old.len(),
        x_old,
        x_new.len(),
        x_new,
        v_old,
        &mut v_new,
        &mut work,
        "",
    ))?;
    Ok(v_new)
}

/// `interp_3_to_1` (`interp_1d_lib.f90:179-205`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_3_to_1(
    pdqm1: f64,
    pdq00: f64,
    ndqm1: f64,
    pfm1: f64,
    pf00: f64,
    pfp1: f64,
) -> Result<f64, Interp1dError> {
    let (v, ierr) =
        lib_api::interp_3_to_1(pdqm1, pdq00, ndqm1, pfm1, pf00, pfp1, "");
    check(ierr)?;
    Ok(v)
}

/// `interp_3_to_2` (`interp_1d_lib.f90:208-236`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
pub fn interp_3_to_2(
    pdqm1: f64,
    pdq00: f64,
    ndqm1: f64,
    ndq00: f64,
    pfm1: f64,
    pf00: f64,
    pfp1: f64,
) -> Result<(f64, f64), Interp1dError> {
    let (a, b, ierr) = lib_api::interp_3_to_2(
        pdqm1, pdq00, ndqm1, ndq00, pfm1, pf00, pfp1, "",
    );
    check(ierr)?;
    Ok((a, b))
}

/// `interp_4_to_1` (`interp_1d_lib.f90:148-176`).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr`.
#[allow(clippy::too_many_arguments)]
pub fn interp_4_to_1(
    pdqm1: f64,
    pdq00: f64,
    pdqp1: f64,
    ndq00: f64,
    pfm1: f64,
    pf00: f64,
    pfp1: f64,
    pfp2: f64,
) -> Result<f64, Interp1dError> {
    let (v, ierr) = lib_api::interp_4_to_1(
        pdqm1, pdq00, pdqp1, ndq00, pfm1, pf00, pfp1, pfp2, "",
    );
    check(ierr)?;
    Ok(v)
}

/// `interpolate_vector_pm` over `auto_diff_real_2var_order1`
/// (`interp_1d_lib.f90`, `_autodiff` variant), with upstream's dual-real
/// operator overloads (see [`crate::exact::ad`]).
///
/// # Errors
///
/// Returns [`Interp1dError::Upstream`] with upstream's `ierr` (`-1` for a
/// decreasing table, where upstream reads an unset variable).
pub fn interpolate_vector_pm_autodiff(
    x_old: &[AutoDiffReal2VarOrder1],
    v_old: &[AutoDiffReal2VarOrder1],
    x_new: &[AutoDiffReal2VarOrder1],
) -> Result<Vec<AutoDiffReal2VarOrder1>, Interp1dError> {
    let wrap = |s: &[AutoDiffReal2VarOrder1]| -> Vec<Ad> {
        s.iter().map(|&d| Ad::new(d)).collect()
    };
    let (xo, vo, xn) = (wrap(x_old), wrap(v_old), wrap(x_new));
    let mut v_new = vec![Ad::zero(); xn.len()];
    let mut work = vec![Ad::zero(); xo.len() * PM_WORK_SIZE as usize];
    check(lib_api::interpolate_vector_pm(
        xo.len(),
        &xo,
        xn.len(),
        &xn,
        &vo,
        &mut v_new,
        &mut work,
        "",
    ))?;
    Ok(v_new.iter().map(|a| a.d).collect())
}
