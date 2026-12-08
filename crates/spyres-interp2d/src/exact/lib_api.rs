// SPDX-License-Identifier: GPL-3.0-or-later
//! `interp_2d/public/interp_2d_lib_{db,sg}.f90` (MESA `26.4.1`): the
//! procedure interface of the library. Each wrapper forwards its arguments
//! unchanged to the private routine, as upstream does.
//!
//! The Akima, Renka and bipm routines are written once over [`Real`], so
//! their `_db` and `_sg` wrappers are the same generic function; the bicubic
//! routines have separate `f64` and `f32` transcriptions.

#![allow(
    clippy::missing_errors_doc,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use super::akima::{do_rgbi3p, do_rgsf3p};
use super::bicub_db::{do_mkbicub_db, fvbicub_db, herm2xy_db, mkspline_db};
use super::bicub_sg::{do_mkbicub, fvbicub, herm2xy};
use super::bipm::{do_evbipm, do_mkbipm};
use super::renka::{do_cs2grd, do_cs2val, do_cshep2};
use super::{
    hint_matters, nan_hits_int, nan_int_error, Real, UndefinedUpstream,
};

/// `interp_rgbi3p_db` / `interp_rgbi3p_sg` (`interp_2d_lib_db.f90:6-13`,
/// `interp_2d_lib_sg.f90:59-128`). Returns `ierr`.
pub fn interp_rgbi3p<T: Real>(
    md: i32,
    nxd: usize,
    nyd: usize,
    xd: &[T],
    yd: &[T],
    zd: &[T],
    nip: usize,
    xi: &[T],
    yi: &[T],
    zi: &mut [T],
    wk: &mut [T],
) -> i32 {
    do_rgbi3p(md, nxd, nyd, xd, yd, zd, nip, xi, yi, zi, wk)
}

/// `interp_rgsf3p_db` / `interp_rgsf3p_sg`. Returns `ierr`.
pub fn interp_rgsf3p<T: Real>(
    md: i32,
    nxd: usize,
    nyd: usize,
    xd: &[T],
    yd: &[T],
    zd: &[T],
    nxi: usize,
    xi: &[T],
    nyi: usize,
    yi: &[T],
    zi: &mut [T],
    wk: &mut [T],
) -> i32 {
    do_rgsf3p(md, nxd, nyd, xd, yd, zd, nxi, xi, nyi, yi, zi, wk)
}

/// `interp_cshep2_db` / `interp_cshep2_sg`. Returns `ierr`.
pub fn interp_cshep2<T: Real>(
    n: usize,
    x: &[T],
    y: &[T],
    f: &[T],
    nc: i32,
    nw: i32,
    nr: usize,
    lcell: &mut [i32],
    lnext: &mut [i32],
    xmin: &mut T,
    ymin: &mut T,
    dx: &mut T,
    dy: &mut T,
    rmax: &mut T,
    rw: &mut [T],
    a: &mut [T],
) -> i32 {
    do_cshep2(
        n, x, y, f, nc, nw, nr, lcell, lnext, xmin, ymin, dx, dy, rmax, rw, a,
    )
}

/// `interp_cs2val_db` / `interp_cs2val_sg`. Returns `(value, ierr)`.
pub fn interp_cs2val<T: Real>(
    px: T,
    py: T,
    n: usize,
    x: &[T],
    y: &[T],
    f: &[T],
    nr: usize,
    lcell: &[i32],
    lnext: &[i32],
    xmin: T,
    ymin: T,
    dx: T,
    dy: T,
    rmax: T,
    rw: &[T],
    a: &[T],
) -> (T, i32) {
    do_cs2val(
        px, py, n, x, y, f, nr, lcell, lnext, xmin, ymin, dx, dy, rmax, rw, a,
    )
}

/// `interp_cs2grd_db` / `interp_cs2grd_sg`. Returns `ierr`.
pub fn interp_cs2grd<T: Real>(
    px: T,
    py: T,
    n: usize,
    x: &[T],
    y: &[T],
    f: &[T],
    nr: usize,
    lcell: &[i32],
    lnext: &[i32],
    xmin: T,
    ymin: T,
    dx: T,
    dy: T,
    rmax: T,
    rw: &[T],
    a: &[T],
    c: &mut T,
    cx: &mut T,
    cy: &mut T,
) -> i32 {
    do_cs2grd(
        px, py, n, x, y, f, nr, lcell, lnext, xmin, ymin, dx, dy, rmax, rw, a,
        c, cx, cy,
    )
}

/// `interp_mkbicub_db` (`interp_2d_lib_db.f90:127-149`). `f1` is
/// `f(4,nf2,ny)`. Returns `(ilinx, iliny, ierr)`.
pub fn interp_mkbicub_db(
    x: &[f64],
    nx: i32,
    y: &[f64],
    ny: i32,
    f1: &mut [f64],
    nf2: i32,
    ibcxmin: i32,
    bcxmin: &[f64],
    ibcxmax: i32,
    bcxmax: &[f64],
    ibcymin: i32,
    bcymin: &[f64],
    ibcymax: i32,
    bcymax: &[f64],
) -> (i32, i32, i32) {
    do_mkbicub_db(
        x, nx, y, ny, f1, nf2, ibcxmin, bcxmin, ibcxmax, bcxmax, ibcymin,
        bcymin, ibcymax, bcymax,
    )
}

/// `interp_mkbicub_sg` (`interp_2d_lib_sg.f90:502-601`). Returns
/// `(ilinx, iliny, ierr)`.
pub fn interp_mkbicub_sg(
    x: &[f32],
    nx: i32,
    y: &[f32],
    ny: i32,
    f1: &mut [f32],
    nf2: i32,
    ibcxmin: i32,
    bcxmin: &[f32],
    ibcxmax: i32,
    bcxmax: &[f32],
    ibcymin: i32,
    bcymin: &[f32],
    ibcymax: i32,
    bcymax: &[f32],
) -> (i32, i32, i32) {
    do_mkbicub(
        x, nx, y, ny, f1, nf2, ibcxmin, bcxmin, ibcxmax, bcxmax, ibcymin,
        bcymin, ibcymax, bcymax,
    )
}

/// `interp_evbicub_db` (`interp_2d_lib_db.f90:152-173`). The cell indices
/// `i`, `j` are uninitialised locals that `herm2xy_db` reads when `ilinx` or
/// `iliny` is not 1; the result depends on them only at an interior knot or a
/// `NaN` query after the range check ([`super::hint_matters`]), which is an
/// explicit error here (#1410). Returns `ierr`.
pub fn interp_evbicub_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    nx: i32,
    y: &[f64],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    f1: &[f64],
    inf2: i32,
    ict: &[i32],
    fval: &mut [f64],
) -> Result<i32, UndefinedUpstream> {
    if nan_hits_int(xget, yget, ilinx, iliny) {
        return Err(nan_int_error());
    }
    let (i, j, xparam, yparam, hx, hxi, hy, hyi, ierr) =
        herm2xy_db(xget, yget, x, nx, y, ny, ilinx, iliny, 0, 0);
    if ierr != 0 {
        return Ok(ierr);
    }
    if hint_matters(x, nx, xget, ilinx) || hint_matters(y, ny, yget, iliny) {
        return Err(UndefinedUpstream(
            "interp_evbicub_db passes the unset locals i, j (declared \
             interp_2d_lib_db.f90:165) to herm2xy_db, which reads them at \
             bicub_db.f:2140,2160 at an interior knot when ilinx or iliny is not 1, or at a NaN query (#1410)",
        ));
    }
    fvbicub_db(
        ict,
        1,
        1,
        fval,
        &[i],
        &[j],
        &[xparam],
        &[yparam],
        &[hx],
        &[hxi],
        &[hy],
        &[hyi],
        f1,
        inf2,
        ny,
    );
    Ok(ierr)
}

/// `interp_evbicub_sg` (`interp_2d_lib_sg.f90:603-711`); see
/// [`interp_evbicub_db`].
pub fn interp_evbicub_sg(
    xget: f32,
    yget: f32,
    x: &[f32],
    nx: i32,
    y: &[f32],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    f1: &[f32],
    inf2: i32,
    ict: &[i32],
    fval: &mut [f32],
) -> Result<i32, UndefinedUpstream> {
    if nan_hits_int(xget, yget, ilinx, iliny) {
        return Err(nan_int_error());
    }
    let (i, j, xparam, yparam, hx, hxi, hy, hyi, ierr) =
        herm2xy(xget, yget, x, nx, y, ny, ilinx, iliny, 0, 0);
    if ierr != 0 {
        return Ok(ierr);
    }
    if hint_matters(x, nx, xget, ilinx) || hint_matters(y, ny, yget, iliny) {
        return Err(UndefinedUpstream(
            "interp_evbicub_sg passes the unset locals i, j (declared \
             interp_2d_lib_sg.f90:702) to herm2xy, which reads them at \
             bicub_sg.f:1616,1636 at an interior knot when ilinx or iliny is not 1, or at a NaN query (#1410)",
        ));
    }
    fvbicub(
        ict,
        1,
        1,
        fval,
        &[i],
        &[j],
        &[xparam],
        &[yparam],
        &[hx],
        &[hxi],
        &[hy],
        &[hyi],
        f1,
        inf2,
        ny,
    );
    Ok(ierr)
}

/// `interp_mkspline_db` (`interp_2d_lib_db.f90:175-189`). `fspl` is
/// `fspl(2,nx)`. Returns `(ilinx, ierr)`.
pub fn interp_mkspline_db(
    x: &[f64],
    nx: i32,
    fspl: &mut [f64],
    ibcxmin: i32,
    bcxmin: f64,
    ibcxmax: i32,
    bcxmax: f64,
) -> (i32, i32) {
    mkspline_db(x, nx, fspl, ibcxmin, bcxmin, ibcxmax, bcxmax)
}

/// `interp_mkbipm_db` / `interp_mkbipm_sg`. Returns `ierr`.
pub fn interp_mkbipm<T: Real>(
    x: &[T],
    nx: usize,
    ny: usize,
    f1: &mut [T],
    nf2: usize,
) -> i32 {
    do_mkbipm(x, nx, ny, f1, nf2)
}

/// `interp_evbipm_db` / `interp_evbipm_sg`. Returns `ierr`.
pub fn interp_evbipm<T: Real>(
    xget: T,
    yget: T,
    x: &[T],
    nx: usize,
    y: &[T],
    ny: usize,
    f1: &[T],
    nf2: usize,
    z: &mut T,
) -> i32 {
    do_evbipm(xget, yget, x, nx, y, ny, f1, nf2, z)
}
