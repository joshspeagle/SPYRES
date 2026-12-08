//! Slice-based entry points over the line-for-line transcriptions in
//! [`crate::exact`].
//!
//! Tables are stored as upstream does, four coefficients `f(1:4)` per grid
//! point, but indexed `ix * ny + iy` (`z[ix * ny + iy] = f(x[ix], y[iy])`)
//! instead of Fortran's `ix + nx * iy`; the functions here permute between
//! the two (data movement only, no arithmetic). Nothing is validated that
//! upstream does not validate: an upstream `ierr` other than zero becomes
//! [`Interp2dError::Upstream`], and where upstream's behaviour is undefined
//! (see [`crate::exact::UndefinedUpstream`]) the result is
//! [`Interp2dError::UndefinedUpstream`].

use crate::exact::bicub_db::{fvbicub_db, herm2xy_db};
use crate::exact::lib_api;
use crate::exact::{hint_matters, nan_hits_int, nan_int_error};
use crate::{BicubicBc, BicubicEval, Interp2dError};

fn check(ierr: i32) -> Result<(), Interp2dError> {
    if ierr == 0 {
        Ok(())
    } else {
        Err(Interp2dError::Upstream { ierr })
    }
}

/// Fortran `f1(1:4, 1:nx, 1:ny)` with `f(1, i, j) = z[i * ny + j]`.
fn pack_values(z: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut f1 = vec![0.0; 4 * nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            f1[4 * (ix + nx * iy)] = z[ix * ny + iy];
        }
    }
    f1
}

fn unpack_coeffs(f1: &[f64], nx: usize, ny: usize) -> Vec<[f64; 4]> {
    let mut out = vec![[0.0; 4]; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let o = 4 * (ix + nx * iy);
            out[ix * ny + iy] = [f1[o], f1[o + 1], f1[o + 2], f1[o + 3]];
        }
    }
    out
}

/// `interp_mkbicub_db` (`interp_2d_lib_db.f90:127-149`). Returns the
/// coefficients `[f, f_xx, f_yy, f_xxyy]` per point, indexed `ix * ny + iy`,
/// and whether each axis is uniform (`ilinx == 1`, `iliny == 1`).
///
/// # Errors
///
/// Returns [`Interp2dError::Upstream`] with upstream's `ier`.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
#[allow(clippy::cast_possible_wrap)]
pub fn interp_mkbicub_db(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    ibcxmin: BicubicBc,
    bcxmin: &[f64],
    ibcxmax: BicubicBc,
    bcxmax: &[f64],
    ibcymin: BicubicBc,
    bcymin: &[f64],
    ibcymax: BicubicBc,
    bcymax: &[f64],
) -> Result<(Vec<[f64; 4]>, bool, bool), Interp2dError> {
    let (nx, ny) = (x.len(), y.len());
    let mut f1 = pack_values(z, nx, ny);
    let (ilinx, iliny, ierr) = lib_api::interp_mkbicub_db(
        x,
        nx as i32,
        y,
        ny as i32,
        &mut f1,
        nx as i32,
        ibcxmin as i32,
        bcxmin,
        ibcxmax as i32,
        bcxmax,
        ibcymin as i32,
        bcymin,
        ibcymax as i32,
        bcymax,
    );
    check(ierr)?;
    Ok((unpack_coeffs(&f1, nx, ny), ilinx == 1, iliny == 1))
}

/// `interp_evbicub_db` (`interp_2d_lib_db.f90:152-173`) with
/// `ict = [1, 1, 1, 1, 1, 1]`: the value, `df/dx`, `df/dy`, `d2f/dx2`,
/// `d2f/dy2` and `d2f/dxdy` at `(xget, yget)`.
///
/// The bicubic Hermite form reads only the four corners of the cell that
/// `herm2xy_db` selects, so they are gathered into a 2 by 2 table and passed
/// to `fvbicub_db` in place of the whole table.
///
/// # Errors
///
/// Returns [`Interp2dError::Upstream`] with upstream's `ier` (`1` when the
/// query lies outside the table beyond the `4e-7` relative tolerance), and
/// [`Interp2dError::UndefinedUpstream`] for a `NaN` query on a uniform axis or
/// a query at an interior knot of a non-uniform axis, where `interp_evbicub_db`
/// reads unset locals (see [`crate::exact::lib_api::interp_evbicub_db`]).
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#[allow(clippy::cast_sign_loss)]
pub fn interp_evbicub_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
    coeffs: &[[f64; 4]],
) -> Result<BicubicEval, Interp2dError> {
    let (nx, ny) = (x.len() as i32, y.len() as i32);
    let (lx, ly) = (if ilinx { 1 } else { 2 }, if iliny { 1 } else { 2 });
    if nan_hits_int(xget, yget, lx, ly) {
        return Err(Interp2dError::UndefinedUpstream(nan_int_error().0));
    }
    let (i, j, xparam, yparam, hx, hxi, hy, hyi, ierr) =
        herm2xy_db(xget, yget, x, nx, y, ny, lx, ly, 0, 0);
    check(ierr)?;
    // Deferred bug #1410: unset hint locals i, j read by herm2xy.
    if hint_matters(x, nx, xget, lx) || hint_matters(y, ny, yget, ly) {
        return Err(Interp2dError::UndefinedUpstream(
            "interp_evbicub_db passes the unset locals i, j (declared \
             interp_2d_lib_db.f90:165) to herm2xy_db, which reads them at \
             bicub_db.f:2140,2160 at an interior knot when ilinx or iliny is \
             not 1",
        ));
    }
    let (iu, ju) = ((i - 1) as usize, (j - 1) as usize);
    let at = |dx: usize, dy: usize| coeffs[(iu + dx) * ny as usize + ju + dy];
    let mut patch = [0.0; 16];
    for (n, c) in [at(0, 0), at(1, 0), at(0, 1), at(1, 1)].iter().enumerate() {
        patch[4 * n..4 * n + 4].copy_from_slice(c);
    }
    let mut fval = [0.0; 6];
    fvbicub_db(
        &[1; 6],
        1,
        1,
        &mut fval,
        &[1],
        &[1],
        &[xparam],
        &[yparam],
        &[hx],
        &[hxi],
        &[hy],
        &[hyi],
        &patch,
        2,
        2,
    );
    Ok(BicubicEval {
        f: fval[0],
        df_dx: fval[1],
        df_dy: fval[2],
        d2f_dx2: fval[3],
        d2f_dy2: fval[4],
        d2f_dxdy: fval[5],
    })
}

/// `interp_mkbipm_db`: 2D piecewise-monotonic coefficients (`4` per point,
/// indexed `ix * ny + iy`).
///
/// # Errors
///
/// Returns [`Interp2dError::Upstream`] with upstream's `ierr`.
pub fn interp_mkbipm_db(
    x: &[f64],
    y: &[f64],
    z: &[f64],
) -> Result<Vec<[f64; 4]>, Interp2dError> {
    let (nx, ny) = (x.len(), y.len());
    let mut f1 = pack_values(z, nx, ny);
    check(lib_api::interp_mkbipm(x, nx, ny, &mut f1, nx))?;
    Ok(unpack_coeffs(&f1, nx, ny))
}

/// `interp_evbipm_db`: the 2D piecewise-monotonic value at `(xget, yget)`.
///
/// # Errors
///
/// Returns [`Interp2dError::Upstream`] with upstream's `ierr`.
pub fn interp_evbipm_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    coeffs: &[[f64; 4]],
) -> Result<f64, Interp2dError> {
    let (nx, ny) = (x.len(), y.len());
    let mut f1 = vec![0.0; 4 * nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let o = 4 * (ix + nx * iy);
            f1[o..o + 4].copy_from_slice(&coeffs[ix * ny + iy]);
        }
    }
    let mut v = 0.0;
    check(lib_api::interp_evbipm(xget, yget, x, nx, y, ny, &f1, nx, &mut v))?;
    Ok(v)
}
