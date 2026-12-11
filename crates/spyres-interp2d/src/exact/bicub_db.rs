// SPDX-License-Identifier: GPL-3.0-or-later
//! `interp_2d/private/bicub_db.f` (MESA `26.4.1`): bicubic spline
//! interpolation in double precision, transcribed statement by statement
//! (`// L<n>` is the line in that file).
//!
//! Fortran arrays are flat column-major slices; indices are 1-based in the
//! Fortran and 0-based in the slices. Subroutine outputs are returned in
//! argument order.
//!
//! Several routines in this file have no `implicit none`, so their
//! undeclared locals are default `REAL` (`f32`) while the arguments are
//! `real(dp)` (deferred upstream bug #680 for `fvbicub_db`; the same holds
//! for `dx`, `dy` of `bcspevfn_db`, `zxtol`, `zytol` of `bcspevxy_db` and the
//! basis scalars of `herm2fcn_db`). They are `f32` locals here, widened to
//! `f64` where Fortran widens them.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::collapsible_else_if,
    clippy::collapsible_if,
    clippy::double_parens,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::identity_op,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::needless_late_init,
    clippy::needless_return,
    clippy::neg_multiply,
    clippy::nonminimal_bool,
    clippy::overly_complex_bool_expr,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::unreadable_literal,
    clippy::useless_conversion,
    clippy::zero_prefixed_literal,
    clippy::manual_range_contains,
    clippy::if_same_then_else,
    clippy::bool_to_int_with_if,
    clippy::int_plus_one,
    clippy::range_plus_one,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::manual_swap,
    clippy::cognitive_complexity,
    clippy::branches_sharing_code,
    clippy::redundant_else,
    clippy::needless_bool,
    clippy::if_not_else
)]

use spyres_interp1d::exact::Real;
use std::sync::atomic::{AtomicI32, Ordering};

use super::{fmax, hint_matters, imax, imin, zonfind_impl, UndefinedUpstream};

/// `integer :: i=0` of `bcspeval_db` (`bicub_db.f:47`): a local with an
/// initialiser is `SAVE`d, so the cell hint persists between calls.
static BCSPEVAL_I: AtomicI32 = AtomicI32::new(0);
/// `integer :: j=0` of `bcspeval_db` (`bicub_db.f:48`).
static BCSPEVAL_J: AtomicI32 = AtomicI32::new(0);

/// `zonfind_db` (`bicub_db.f:3397-3485`); see [`zonfind_impl`].
#[must_use]
pub fn zonfind_db(x: &[f64], nx: i32, zxget: f64, i: i32) -> i32 {
    zonfind_impl(x, nx, zxget, i)
}

/// `bcspeval_db` (`bicub_db.f:41-154`): single-point evaluation. `i`, `j` are
/// the saved cell hints. Returns `ier`.
pub fn bcspeval_db(
    xget: f64,
    yget: f64,
    iselect: &[i32],
    fval: &mut [f64],
    x: &[f64],
    nx: i32,
    y: &[f64],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    f: &[f64],
    inf3: i32,
) -> i32 {
    let i0 = BCSPEVAL_I.load(Ordering::Relaxed);
    let j0 = BCSPEVAL_J.load(Ordering::Relaxed);
    let (i, j, dx, dy, ier) =
        bcspevxy_db(xget, yget, x, nx, y, ny, ilinx, iliny, i0, j0);
    BCSPEVAL_I.store(i, Ordering::Relaxed);
    BCSPEVAL_J.store(j, Ordering::Relaxed);
    if ier != 0 {
        return ier;
    }
    bcspevfn_db(iselect, 1, 1, fval, &[i], &[j], &[dx], &[dy], f, inf3, ny);
    ier
}

/// `evbicub_db` (`bicub_db.f:1237-1363`). `i`, `j` are uninitialised locals
/// upstream (deferred bug #1410); `herm2xy_db` reads them only when `ilinx` or
/// `iliny` is not 1 and the query passes the range check, and the result
/// depends on them only at an interior knot or a `NaN` query
/// ([`super::hint_matters`]), which is an explicit error.
pub fn evbicub_db(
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
    let (i, j, xparam, yparam, hx, hxi, hy, hyi, ier) =
        herm2xy_db(xget, yget, x, nx, y, ny, ilinx, iliny, 0, 0);
    if ier != 0 {
        return Ok(ier);
    }
    if hint_matters(x, nx, xget, ilinx) || hint_matters(y, ny, yget, iliny) {
        return Err(UndefinedUpstream(
            "evbicub_db reads the unset cell hints i, j of herm2xy_db \
             (declared bicub_db.f:1334, read bicub_db.f:2140,2160) at an interior knot when ilinx or iliny is not 1, or at a NaN query (#1410)",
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
    Ok(ier)
}

/// `herm2ev_db` (`bicub_db.f:1945-2036`): Hermite evaluation with the same
/// unset-hint restriction as [`evbicub_db`].
pub fn herm2ev_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    nx: i32,
    y: &[f64],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    f: &[f64],
    inf2: i32,
    ict: &[i32],
    fval: &mut [f64],
) -> Result<i32, UndefinedUpstream> {
    let (i, j, xparam, yparam, hx, hxi, hy, hyi, ier) =
        herm2xy_db(xget, yget, x, nx, y, ny, ilinx, iliny, 0, 0);
    if ier != 0 {
        return Ok(ier);
    }
    if hint_matters(x, nx, xget, ilinx) || hint_matters(y, ny, yget, iliny) {
        return Err(UndefinedUpstream(
            "herm2ev_db reads the unset cell hints i, j of herm2xy_db \
             (declared bicub_db.f:2008, read bicub_db.f:2140,2160) at an interior knot when ilinx or iliny is not 1, or at a NaN query (#1410)",
        ));
    }
    herm2fcn_db(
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
        f,
        inf2,
        ny,
    );
    Ok(ier)
}

/// `bcspevxy_db` (`bicub_db.f:162-274`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn bcspevxy_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    nx: i32,
    y: &[f64],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    mut i: i32,
    mut j: i32,
) -> (i32, i32, f64, f64, i32) {
    let mut zxget: f64 = 0.0_f64;
    let mut zyget: f64 = 0.0_f64;
    // Deferred bug #1407: implicit-REAL locals (bicub_db.f, dead code in MESA).
    let mut zxtol: f32 = 0.0_f32;
    let mut zytol: f32 = 0.0_f32;
    let mut nxm: i32 = 0;
    let mut nym: i32 = 0;
    let mut ii: i32 = 0;
    let mut jj: i32 = 0;
    let mut dx: f64 = 0.0_f64;
    let mut dy: f64 = 0.0_f64;
    let mut ier: i32 = 0;
    ier = 0; // L184
    zxget = xget; // L188
    zyget = yget; // L189
    if xget < x[0 as usize] || xget > x[(nx - 1) as usize] {
        // L191
        zxtol = (4.0e-7_f64
            * fmax(x[0 as usize].abs(), x[(nx - 1) as usize].abs()))
            as f32; // L192
        if xget < x[0 as usize] - f64::from(zxtol)
            || xget > x[(nx - 1) as usize] + f64::from(zxtol)
        {
            // L193
            ier = 1; // L194
        } else {
            if xget < x[0 as usize] {
                // L200
                zxget = x[0 as usize]; // L201
            } else {
                zxget = x[(nx - 1) as usize]; // L203
            }
        }
    }
    if yget < y[0 as usize] || yget > y[(ny - 1) as usize] {
        // L207
        zytol = (4.0e-7_f64
            * fmax(y[0 as usize].abs(), y[(ny - 1) as usize].abs()))
            as f32; // L208
        if yget < y[0 as usize] - f64::from(zytol)
            || yget > y[(ny - 1) as usize] + f64::from(zytol)
        {
            // L209
            ier = 1; // L210
        } else {
            if yget < y[0 as usize] {
                // L216
                zyget = y[0 as usize]; // L217
            } else {
                zyget = y[(ny - 1) as usize]; // L219
            }
        }
    }
    if ier != 0 {
        // L223
        return (i, j, dx, dy, ier); // L223
    }
    nxm = nx - 1; // L227
    nym = ny - 1; // L228
    if ilinx == 1 {
        // L230
        ii = (f64::from(1)
            + f64::from(nxm) * (zxget - x[0 as usize])
                / (x[(nx - 1) as usize] - x[0 as usize])) as i32; // L231
        i = imin(nxm, ii); // L232
        if zxget < x[(i - 1) as usize] {
            // L233
            i = i - 1; // L234
        } else if zxget > x[(i + 1 - 1) as usize] {
            // L235
            i = i + 1; // L236
        }
    } else {
        if 1 <= i && i < nxm {
            // L239
            if x[(i - 1) as usize] <= zxget && zxget <= x[(i + 1 - 1) as usize]
            { // L240
            } else {
                {
                    let o243_0 = zonfind_db(x, nx, zxget, i); // L243
                    i = o243_0;
                }
            }
        } else {
            {
                let o246_0 = zonfind_db(x, nx, zxget, i); // L246
                i = o246_0;
            }
        }
    }
    if iliny == 1 {
        // L250
        jj = (f64::from(1)
            + f64::from(nym) * (zyget - y[0 as usize])
                / (y[(ny - 1) as usize] - y[0 as usize])) as i32; // L251
        j = imin(nym, jj); // L252
        if zyget < y[(j - 1) as usize] {
            // L253
            j = j - 1; // L254
        } else if zyget > y[(j + 1 - 1) as usize] {
            // L255
            j = j + 1; // L256
        }
    } else {
        if 1 <= j && j < nym {
            // L259
            if y[(j - 1) as usize] <= zyget && zyget <= y[(j + 1 - 1) as usize]
            { // L260
            } else {
                {
                    let o263_0 = zonfind_db(y, ny, zyget, j); // L263
                    j = o263_0;
                }
            }
        } else {
            {
                let o266_0 = zonfind_db(y, ny, zyget, j); // L266
                j = o266_0;
            }
        }
    }
    dx = zxget - x[(i - 1) as usize]; // L270
    dy = zyget - y[(j - 1) as usize]; // L271
    (i, j, dx, dy, ier) // L273
}

/// `bcspevfn_db` (`bicub_db.f:279-634`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn bcspevfn_db(
    ict: &[i32],
    ivec: i32,
    ivd: i32,
    fval: &mut [f64],
    iv: &[i32],
    jv: &[i32],
    dxv: &[f64],
    dyv: &[f64],
    f: &[f64],
    inf3: i32,
    ny: i32,
) {
    let mut v: i32 = 0;
    let mut iaval: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    // Deferred bug #1407: implicit-REAL locals (bicub_db.f, dead code in MESA).
    let mut dx: f32 = 0.0_f32;
    let mut dy: f32 = 0.0_f32;
    let ix_fval = move |a: i32, b: i32| (a - 1 + ivd * (b - 1)) as usize;
    let ix_f = move |a: i32, b: i32, c: i32, d: i32| {
        (a - 1 + 4 * (b - 1 + 4 * (c - 1 + inf3 * (d - 1)))) as usize
    };
    iaval = 0; // L371
    if ict[0 as usize] <= 2 {
        // L373
        if ict[0 as usize] > 0 || ict[0 as usize] == -1 {
            // L374
            iaval = iaval + 1; // L376
            {
                let (lo377, hi377) = (1, ivec); // L377
                for v_ in lo377..=hi377 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L378
                    j = jv[(v - 1) as usize]; // L379
                    dx = dxv[(v - 1) as usize] as f32; // L380
                    dy = dyv[(v - 1) as usize] as f32; // L381
                    fval[ix_fval(v, iaval)] = f[ix_f(1, 1, i, j)]
                        + f64::from(dy)
                            * (f[ix_f(1, 2, i, j)]
                                + f64::from(dy)
                                    * (f[ix_f(1, 3, i, j)]
                                        + f64::from(dy) * f[ix_f(1, 4, i, j)]))
                        + f64::from(dx)
                            * (f[ix_f(2, 1, i, j)]
                                + f64::from(dy)
                                    * (f[ix_f(2, 2, i, j)]
                                        + f64::from(dy)
                                            * (f[ix_f(2, 3, i, j)]
                                                + f64::from(dy)
                                                    * f[ix_f(2, 4, i, j)]))
                                + f64::from(dx)
                                    * (f[ix_f(3, 1, i, j)]
                                        + f64::from(dy)
                                            * (f[ix_f(3, 2, i, j)]
                                                + f64::from(dy)
                                                    * (f[ix_f(3, 3, i, j)]
                                                        + f64::from(dy)
                                                            * f[ix_f(
                                                                3, 4, i, j,
                                                            )]))
                                        + f64::from(dx)
                                            * (f[ix_f(4, 1, i, j)]
                                                + f64::from(dy)
                                                    * (f[ix_f(4, 2, i, j)]
                                                        + f64::from(dy)
                                                            * (f[ix_f(
                                                                4, 3, i, j,
                                                            )] + f64::from(
                                                                dy,
                                                            )
                                                                * f[ix_f(
                                                                    4, 4, i, j,
                                                                )]))))); // L382
                }
                v = if lo377 <= hi377 { hi377 + 1 } else { lo377 };
            }
        }
        if ict[1 as usize] > 0 && ict[0 as usize] != -1 {
            // L390
            iaval = iaval + 1; // L392
            {
                let (lo393, hi393) = (1, ivec); // L393
                for v_ in lo393..=hi393 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L394
                    j = jv[(v - 1) as usize]; // L395
                    dx = dxv[(v - 1) as usize] as f32; // L396
                    dy = dyv[(v - 1) as usize] as f32; // L397
                    fval[ix_fval(v, iaval)] = f[ix_f(2, 1, i, j)]
                        + f64::from(dy)
                            * (f[ix_f(2, 2, i, j)]
                                + f64::from(dy)
                                    * (f[ix_f(2, 3, i, j)]
                                        + f64::from(dy) * f[ix_f(2, 4, i, j)]))
                        + 2.0e0_f64
                            * f64::from(dx)
                            * (f[ix_f(3, 1, i, j)]
                                + f64::from(dy)
                                    * (f[ix_f(3, 2, i, j)]
                                        + f64::from(dy)
                                            * (f[ix_f(3, 3, i, j)]
                                                + f64::from(dy)
                                                    * f[ix_f(3, 4, i, j)]))
                                + 1.5e0_f64
                                    * f64::from(dx)
                                    * (f[ix_f(4, 1, i, j)]
                                        + f64::from(dy)
                                            * (f[ix_f(4, 2, i, j)]
                                                + f64::from(dy)
                                                    * (f[ix_f(4, 3, i, j)]
                                                        + f64::from(dy)
                                                            * f[ix_f(
                                                                4, 4, i, j,
                                                            )])))); // L398
                }
                v = if lo393 <= hi393 { hi393 + 1 } else { lo393 };
            }
        }
        if ict[2 as usize] > 0 && ict[0 as usize] != -1 {
            // L408
            iaval = iaval + 1; // L410
            {
                let (lo411, hi411) = (1, ivec); // L411
                for v_ in lo411..=hi411 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L412
                    j = jv[(v - 1) as usize]; // L413
                    dx = dxv[(v - 1) as usize] as f32; // L414
                    dy = dyv[(v - 1) as usize] as f32; // L415
                    fval[ix_fval(v, iaval)] = f[ix_f(1, 2, i, j)]
                        + f64::from(dy)
                            * (2.0e0_f64 * f[ix_f(1, 3, i, j)]
                                + f64::from(dy)
                                    * 3.0e0_f64
                                    * f[ix_f(1, 4, i, j)])
                        + f64::from(dx)
                            * (f[ix_f(2, 2, i, j)]
                                + f64::from(dy)
                                    * (2.0e0_f64 * f[ix_f(2, 3, i, j)]
                                        + f64::from(dy)
                                            * 3.0e0_f64
                                            * f[ix_f(2, 4, i, j)])
                                + f64::from(dx)
                                    * (f[ix_f(3, 2, i, j)]
                                        + f64::from(dy)
                                            * (2.0e0_f64
                                                * f[ix_f(3, 3, i, j)]
                                                + f64::from(dy)
                                                    * 3.0e0_f64
                                                    * f[ix_f(3, 4, i, j)])
                                        + f64::from(dx)
                                            * (f[ix_f(4, 2, i, j)]
                                                + f64::from(dy)
                                                    * (2.0e0_f64
                                                        * f[ix_f(
                                                            4, 3, i, j,
                                                        )]
                                                        + f64::from(dy)
                                                            * 3.0e0_f64
                                                            * f[ix_f(
                                                                4, 4, i, j,
                                                            )])))); // L416
                }
                v = if lo411 <= hi411 { hi411 + 1 } else { lo411 };
            }
        }
        if ict[3 as usize] > 0 || ict[0 as usize] == -1 {
            // L425
            iaval = iaval + 1; // L427
            {
                let (lo428, hi428) = (1, ivec); // L428
                for v_ in lo428..=hi428 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L429
                    j = jv[(v - 1) as usize]; // L430
                    dx = dxv[(v - 1) as usize] as f32; // L431
                    dy = dyv[(v - 1) as usize] as f32; // L432
                    fval[ix_fval(v, iaval)] = 2.0e0_f64
                        * (f[ix_f(3, 1, i, j)]
                            + f64::from(dy)
                                * (f[ix_f(3, 2, i, j)]
                                    + f64::from(dy)
                                        * (f[ix_f(3, 3, i, j)]
                                            + f64::from(dy)
                                                * f[ix_f(3, 4, i, j)])))
                        + 6.0e0_f64
                            * f64::from(dx)
                            * (f[ix_f(4, 1, i, j)]
                                + f64::from(dy)
                                    * (f[ix_f(4, 2, i, j)]
                                        + f64::from(dy)
                                            * (f[ix_f(4, 3, i, j)]
                                                + f64::from(dy)
                                                    * f[ix_f(4, 4, i, j)]))); // L433
                }
                v = if lo428 <= hi428 { hi428 + 1 } else { lo428 };
            }
        }
        if ict[4 as usize] > 0 || ict[0 as usize] == -1 {
            // L441
            iaval = iaval + 1; // L443
            {
                let (lo444, hi444) = (1, ivec); // L444
                for v_ in lo444..=hi444 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L445
                    j = jv[(v - 1) as usize]; // L446
                    dx = dxv[(v - 1) as usize] as f32; // L447
                    dy = dyv[(v - 1) as usize] as f32; // L448
                    fval[ix_fval(v, iaval)] = 2.0e0_f64 * f[ix_f(1, 3, i, j)]
                        + 6.0e0_f64 * f64::from(dy) * f[ix_f(1, 4, i, j)]
                        + f64::from(dx)
                            * (2.0e0_f64 * f[ix_f(2, 3, i, j)]
                                + 6.0e0_f64
                                    * f64::from(dy)
                                    * f[ix_f(2, 4, i, j)]
                                + f64::from(dx)
                                    * (2.0e0_f64 * f[ix_f(3, 3, i, j)]
                                        + 6.0e0_f64
                                            * f64::from(dy)
                                            * f[ix_f(3, 4, i, j)]
                                        + f64::from(dx)
                                            * (2.0e0_f64
                                                * f[ix_f(4, 3, i, j)]
                                                + 6.0e0_f64
                                                    * f64::from(dy)
                                                    * f[ix_f(4, 4, i, j)]))); // L449
                }
                v = if lo444 <= hi444 { hi444 + 1 } else { lo444 };
            }
        }
        if ict[5 as usize] > 0 && ict[0 as usize] != -1 {
            // L457
            iaval = iaval + 1; // L459
            {
                let (lo460, hi460) = (1, ivec); // L460
                for v_ in lo460..=hi460 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L461
                    j = jv[(v - 1) as usize]; // L462
                    dx = dxv[(v - 1) as usize] as f32; // L463
                    dy = dyv[(v - 1) as usize] as f32; // L464
                    fval[ix_fval(v, iaval)] = f[ix_f(2, 2, i, j)]
                        + f64::from(dy)
                            * (2.0e0_f64 * f[ix_f(2, 3, i, j)]
                                + f64::from(dy)
                                    * 3.0e0_f64
                                    * f[ix_f(2, 4, i, j)])
                        + 2.0e0_f64
                            * f64::from(dx)
                            * (f[ix_f(3, 2, i, j)]
                                + f64::from(dy)
                                    * (2.0e0_f64 * f[ix_f(3, 3, i, j)]
                                        + f64::from(dy)
                                            * 3.0e0_f64
                                            * f[ix_f(3, 4, i, j)])
                                + 1.5e0_f64
                                    * f64::from(dx)
                                    * (f[ix_f(4, 2, i, j)]
                                        + f64::from(dy)
                                            * (2.0e0_f64
                                                * f[ix_f(4, 3, i, j)]
                                                + f64::from(dy)
                                                    * 3.0e0_f64
                                                    * f[ix_f(4, 4, i, j)]))); // L465
                }
                v = if lo460 <= hi460 { hi460 + 1 } else { lo460 };
            }
        }
        if ict[0 as usize] == -1 {
            // L473
            iaval = iaval + 1; // L474
            {
                let (lo475, hi475) = (1, ivec); // L475
                for v_ in lo475..=hi475 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L476
                    j = jv[(v - 1) as usize]; // L477
                    dx = dxv[(v - 1) as usize] as f32; // L478
                    dy = dyv[(v - 1) as usize] as f32; // L479
                    fval[ix_fval(v, iaval)] = 4.0e0_f64 * f[ix_f(3, 3, i, j)]
                        + 12.0e0_f64 * f64::from(dy) * f[ix_f(3, 4, i, j)]
                        + f64::from(dx)
                            * (12.0e0_f64 * f[ix_f(4, 3, i, j)]
                                + 36.0e0_f64
                                    * f64::from(dy)
                                    * f[ix_f(4, 4, i, j)]); // L480
                }
                v = if lo475 <= hi475 { hi475 + 1 } else { lo475 };
            }
        }
    } else if ict[0 as usize] == 3 {
        // L489
        if ict[1 as usize] == 1 {
            // L490
            iaval = iaval + 1; // L492
            {
                let (lo493, hi493) = (1, ivec); // L493
                for v_ in lo493..=hi493 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L494
                    j = jv[(v - 1) as usize]; // L495
                    dy = dyv[(v - 1) as usize] as f32; // L496
                    fval[ix_fval(v, iaval)] = 6.0e0_f64
                        * (f[ix_f(4, 1, i, j)]
                            + f64::from(dy)
                                * (f[ix_f(4, 2, i, j)]
                                    + f64::from(dy)
                                        * (f[ix_f(4, 3, i, j)]
                                            + f64::from(dy)
                                                * f[ix_f(4, 4, i, j)]))); // L497
                }
                v = if lo493 <= hi493 { hi493 + 1 } else { lo493 };
            }
        }
        if ict[2 as usize] == 1 {
            // L503
            iaval = iaval + 1; // L505
            {
                let (lo506, hi506) = (1, ivec); // L506
                for v_ in lo506..=hi506 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L507
                    j = jv[(v - 1) as usize]; // L508
                    dx = dxv[(v - 1) as usize] as f32; // L509
                    dy = dyv[(v - 1) as usize] as f32; // L510
                    fval[ix_fval(v, iaval)] = 2.0e0_f64
                        * (f[ix_f(3, 2, i, j)]
                            + f64::from(dy)
                                * (2.0e0_f64 * f[ix_f(3, 3, i, j)]
                                    + f64::from(dy)
                                        * 3.0e0_f64
                                        * f[ix_f(3, 4, i, j)]))
                        + 6.0e0_f64
                            * f64::from(dx)
                            * (f[ix_f(4, 2, i, j)]
                                + f64::from(dy)
                                    * (2.0e0_f64 * f[ix_f(4, 3, i, j)]
                                        + f64::from(dy)
                                            * 3.0e0_f64
                                            * f[ix_f(4, 4, i, j)])); // L511
                }
                v = if lo506 <= hi506 { hi506 + 1 } else { lo506 };
            }
        }
        if ict[3 as usize] == 1 {
            // L519
            iaval = iaval + 1; // L521
            {
                let (lo522, hi522) = (1, ivec); // L522
                for v_ in lo522..=hi522 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L523
                    j = jv[(v - 1) as usize]; // L524
                    dx = dxv[(v - 1) as usize] as f32; // L525
                    dy = dyv[(v - 1) as usize] as f32; // L526
                    fval[ix_fval(v, iaval)] = 2.0e0_f64 * f[ix_f(2, 3, i, j)]
                        + 6.0e0_f64 * f64::from(dy) * f[ix_f(2, 4, i, j)]
                        + 2.0e0_f64
                            * f64::from(dx)
                            * (2.0e0_f64 * f[ix_f(3, 3, i, j)]
                                + 6.0e0_f64
                                    * f64::from(dy)
                                    * f[ix_f(3, 4, i, j)]
                                + 1.5e0_f64
                                    * f64::from(dx)
                                    * (2.0e0_f64 * f[ix_f(4, 3, i, j)]
                                        + 6.0e0_f64
                                            * f64::from(dy)
                                            * f[ix_f(4, 4, i, j)])); // L527
                }
                v = if lo522 <= hi522 { hi522 + 1 } else { lo522 };
            }
        }
        if ict[4 as usize] == 1 {
            // L535
            iaval = iaval + 1; // L537
            {
                let (lo538, hi538) = (1, ivec); // L538
                for v_ in lo538..=hi538 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L539
                    j = jv[(v - 1) as usize]; // L540
                    dx = dxv[(v - 1) as usize] as f32; // L541
                    fval[ix_fval(v, iaval)] = 6.0e0_f64
                        * (f[ix_f(1, 4, i, j)]
                            + f64::from(dx)
                                * (f[ix_f(2, 4, i, j)]
                                    + f64::from(dx)
                                        * (f[ix_f(3, 4, i, j)]
                                            + f64::from(dx)
                                                * f[ix_f(4, 4, i, j)]))); // L542
                }
                v = if lo538 <= hi538 { hi538 + 1 } else { lo538 };
            }
        }
    } else if ict[0 as usize] == 4 {
        // L550
        if ict[1 as usize] == 1 {
            // L551
            iaval = iaval + 1; // L553
            {
                let (lo554, hi554) = (1, ivec); // L554
                for v_ in lo554..=hi554 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L555
                    j = jv[(v - 1) as usize]; // L556
                    dy = dyv[(v - 1) as usize] as f32; // L557
                    fval[ix_fval(v, iaval)] = 6.0e0_f64
                        * (f[ix_f(4, 2, i, j)]
                            + f64::from(dy)
                                * 2.0e0_f64
                                * (f[ix_f(4, 3, i, j)]
                                    + f64::from(dy)
                                        * 1.5e0_f64
                                        * f[ix_f(4, 4, i, j)])); // L558
                }
                v = if lo554 <= hi554 { hi554 + 1 } else { lo554 };
            }
        }
        if ict[2 as usize] == 1 {
            // L564
            iaval = iaval + 1; // L566
            {
                let (lo567, hi567) = (1, ivec); // L567
                for v_ in lo567..=hi567 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L568
                    j = jv[(v - 1) as usize]; // L569
                    dx = dxv[(v - 1) as usize] as f32; // L570
                    dy = dyv[(v - 1) as usize] as f32; // L571
                    fval[ix_fval(v, iaval)] = 4.0e0_f64 * f[ix_f(3, 3, i, j)]
                        + 12.0e0_f64 * f64::from(dy) * f[ix_f(3, 4, i, j)]
                        + f64::from(dx)
                            * (12.0e0_f64 * f[ix_f(4, 3, i, j)]
                                + 36.0e0_f64
                                    * f64::from(dy)
                                    * f[ix_f(4, 4, i, j)]); // L572
                }
                v = if lo567 <= hi567 { hi567 + 1 } else { lo567 };
            }
        }
        if ict[3 as usize] == 1 {
            // L578
            iaval = iaval + 1; // L580
            {
                let (lo581, hi581) = (1, ivec); // L581
                for v_ in lo581..=hi581 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L582
                    j = jv[(v - 1) as usize]; // L583
                    dx = dxv[(v - 1) as usize] as f32; // L584
                    fval[ix_fval(v, iaval)] = 6.0e0_f64
                        * (f[ix_f(2, 4, i, j)]
                            + 2.0e0_f64
                                * f64::from(dx)
                                * (f[ix_f(3, 4, i, j)]
                                    + 1.5e0_f64
                                        * f64::from(dx)
                                        * f[ix_f(4, 4, i, j)])); // L585
                }
                v = if lo581 <= hi581 { hi581 + 1 } else { lo581 };
            }
        }
    } else if ict[0 as usize] == 5 {
        // L594
        if ict[1 as usize] == 1 {
            // L595
            iaval = iaval + 1; // L597
            {
                let (lo598, hi598) = (1, ivec); // L598
                for v_ in lo598..=hi598 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L599
                    j = jv[(v - 1) as usize]; // L600
                    dy = dyv[(v - 1) as usize] as f32; // L601
                    fval[ix_fval(v, iaval)] = 12.0e0_f64
                        * (f[ix_f(4, 3, i, j)]
                            + f64::from(dy) * 3.0e0_f64 * f[ix_f(4, 4, i, j)]); // L602
                }
                v = if lo598 <= hi598 { hi598 + 1 } else { lo598 };
            }
        }
        if ict[2 as usize] == 1 {
            // L607
            iaval = iaval + 1; // L609
            {
                let (lo610, hi610) = (1, ivec); // L610
                for v_ in lo610..=hi610 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L611
                    j = jv[(v - 1) as usize]; // L612
                    dx = dxv[(v - 1) as usize] as f32; // L613
                    fval[ix_fval(v, iaval)] = 12.0e0_f64
                        * (f[ix_f(3, 4, i, j)]
                            + f64::from(dx) * 3.0e0_f64 * f[ix_f(4, 4, i, j)]); // L614
                }
                v = if lo610 <= hi610 { hi610 + 1 } else { lo610 };
            }
        }
    } else if ict[0 as usize] == 6 {
        // L622
        iaval = iaval + 1; // L624
        {
            let (lo625, hi625) = (1, ivec); // L625
            for v_ in lo625..=hi625 {
                v = v_;
                i = iv[(v - 1) as usize]; // L626
                j = jv[(v - 1) as usize]; // L627
                fval[ix_fval(v, iaval)] = 36.0e0_f64 * f[ix_f(4, 4, i, j)]; // L628
            }
            v = if lo625 <= hi625 { hi625 + 1 } else { lo625 };
        }
    }
}

/// `splinck_db` (`bicub_db.f:3059-3099`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn splinck_db(x: &[f64], inx: i32, ztol: f64) -> (i32, i32) {
    let mut zeps: f64 = 0.0_f64;
    let mut zdiffx: f64 = 0.0_f64;
    let mut zdiff: f64 = 0.0_f64;
    let mut dxavg: f64 = 0.0_f64;
    let mut ix: i32 = 0;
    let mut ilinx: i32 = 0;
    let mut ier: i32 = 0;
    ier = 0; // L3081
    ilinx = 1; // L3082
    if inx <= 1 {
        // L3083
        return (ilinx, ier); // L3083
    }
    dxavg = (x[(inx - 1) as usize] - x[0 as usize]) / f64::from(inx - 1); // L3085
    zeps = (ztol * dxavg).abs(); // L3086
    {
        let (lo3088, hi3088) = (2, inx); // L3088
        for ix_ in lo3088..=hi3088 {
            ix = ix_;
            zdiffx = x[(ix - 1) as usize] - x[(ix - 1 - 1) as usize]; // L3089
            if zdiffx <= f64::from(0.0_f32) {
                // L3090
                ier = 2; // L3090
            }
            zdiff = zdiffx - dxavg; // L3091
            if zdiff.abs() > zeps {
                // L3092
                ilinx = 2; // L3093
            }
        }
        ix = if lo3088 <= hi3088 { hi3088 + 1 } else { lo3088 };
    }
    (ilinx, ier) // L3098
}

/// `ibc_ck_db` (`bicub_db.f:2593-2617`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn ibc_ck_db(
    ibc: i32,
    slbl: &str,
    xlbl: &str,
    imin: i32,
    imax: i32,
    mut ier: i32,
) -> i32 {
    if ibc < imin || ibc > imax {
        // L2609
        ier = 1; // L2610
    }
    ier // L2616
}

/// `cspline_db` (`bicub_db.f:1076-1234`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn cspline_db(
    x: &[f64],
    nx: i32,
    fspl: &mut [f64],
    ibcxmin: i32,
    bcxmin: f64,
    ibcxmax: i32,
    bcxmax: f64,
    wk: &mut [f64],
    iwk: i32,
) -> (i32, i32) {
    let half: f64 = 0.5e0_f64;
    let sixth: f64 = 1.0e0_f64 / 6.0e0_f64;
    let mut inum: i32 = 0;
    let mut i: i32 = 0;
    let mut ierx: i32 = 0;
    let mut ilinx: i32 = 0;
    let mut ier: i32 = 0;
    let ix_fspl = move |a: i32, b: i32| (a - 1 + 4 * (b - 1)) as usize;
    ier = 0; // L1182
    if nx < 4 {
        // L1183
        ier = 1; // L1185
    }
    {
        let o1187_0 = ibc_ck_db(ibcxmin, "cspline", "xmin", -1, 7, ier); // L1187
        ier = o1187_0;
    }
    if ibcxmin >= 0 {
        // L1188
        {
            let o1188_0 = ibc_ck_db(ibcxmax, "cspline", "xmax", 0, 7, ier); // L1188
            ier = o1188_0;
        }
    }
    {
        let (o1192_0, o1192_1) = splinck_db(x, nx, 1.0e-3_f64); // L1192
        ilinx = o1192_0;
        ierx = o1192_1;
    }
    if ierx != 0 {
        // L1193
        ier = 2; // L1193
    }
    if ibcxmin == -1 {
        // L1199
        inum = nx; // L1200
        if iwk < inum {
            // L1201
            ier = 3; // L1206
        }
    }
    if ier != 0 {
        // L1210
        return (ilinx, ier); // L1210
    }
    if ibcxmin == 1 {
        // L1214
        fspl[ix_fspl(2, 1)] = bcxmin; // L1215
    } else if ibcxmin == 2 {
        // L1216
        fspl[ix_fspl(3, 1)] = bcxmin; // L1217
    }
    if ibcxmax == 1 {
        // L1220
        fspl[ix_fspl(2, nx)] = bcxmax; // L1221
    } else if ibcxmax == 2 {
        // L1222
        fspl[ix_fspl(3, nx)] = bcxmax; // L1223
    }
    v_spline_db(ibcxmin, ibcxmax, nx, x, fspl, wk); // L1226
    {
        let (lo1228, hi1228) = (1, nx); // L1228
        for i_ in lo1228..=hi1228 {
            i = i_;
            fspl[ix_fspl(3, i)] = half * fspl[ix_fspl(3, i)]; // L1229
            fspl[ix_fspl(4, i)] = sixth * fspl[ix_fspl(4, i)]; // L1230
        }
        i = if lo1228 <= hi1228 { hi1228 + 1 } else { lo1228 };
    }
    (ilinx, ier) // L1233
}

/// `mkspline_db` (`bicub_db.f:2918-3056`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn mkspline_db(
    x: &[f64],
    nx: i32,
    fspl: &mut [f64],
    ibcxmin: i32,
    bcxmin: f64,
    ibcxmax: i32,
    bcxmax: f64,
) -> (i32, i32) {
    let mut i: i32 = 0;
    let mut inwk: i32 = 0;
    let mut fspl4: Vec<f64> = Vec::new();
    let mut wk: Vec<f64> = Vec::new();
    let mut ilinx: i32 = 0;
    let mut ier: i32 = 0;
    let ix_fspl = move |a: i32, b: i32| (a - 1 + 2 * (b - 1)) as usize;
    fspl4 = vec![0.0_f64; (4) as usize * (nx) as usize]; // L3027
    let ix_fspl4 = move |a: i32, b: i32| (a - 1 + 4 * (b - 1)) as usize;
    wk = vec![0.0_f64; (nx) as usize]; // L3027
    {
        let (lo3031, hi3031) = (1, nx); // L3031
        for i_ in lo3031..=hi3031 {
            i = i_;
            fspl4[ix_fspl4(1, i)] = fspl[ix_fspl(1, i)]; // L3032
            fspl[ix_fspl(2, i)] = 0.0e0_f64; // L3033
        }
        i = if lo3031 <= hi3031 { hi3031 + 1 } else { lo3031 };
    }
    inwk = nx; // L3036
    {
        let (o3040_0, o3040_1) = cspline_db(
            x, nx, &mut fspl4, ibcxmin, bcxmin, ibcxmax, bcxmax, &mut wk, inwk,
        ); // L3040
        ilinx = o3040_0;
        ier = o3040_1;
    }
    if ier == 0 {
        // L3043
        {
            let (lo3047, hi3047) = (1, nx - 1); // L3047
            for i_ in lo3047..=hi3047 {
                i = i_;
                fspl[ix_fspl(2, i)] = 2.0e0_f64 * fspl4[ix_fspl4(3, i)]; // L3048
            }
            i = if lo3047 <= hi3047 { hi3047 + 1 } else { lo3047 };
        }
        fspl[ix_fspl(2, nx)] = 2.0e0_f64 * fspl4[ix_fspl4(3, nx - 1)]
            + (x[(nx - 1) as usize] - x[(nx - 1 - 1) as usize])
                * 6.0e0_f64
                * fspl4[ix_fspl4(4, nx - 1)]; // L3050
    }
    // deallocate(fspl4,wk)  // L3053
    (ilinx, ier) // L3055
}

/// `v_spline_db` (`bicub_db.f:3101-3394`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn v_spline_db(
    k_bc1: i32,
    k_bcn: i32,
    n: i32,
    x: &[f64],
    f: &mut [f64],
    wk: &mut [f64],
) {
    let mut i: i32 = 0;
    let mut ib: i32 = 0;
    let mut imax: i32 = 0;
    let mut imin: i32 = 0;
    let mut a1: f64 = 0.0_f64;
    let mut an: f64 = 0.0_f64;
    let mut b1: f64 = 0.0_f64;
    let mut bn: f64 = 0.0_f64;
    let mut q: f64 = 0.0_f64;
    let mut t: f64 = 0.0_f64;
    let mut hn: f64 = 0.0_f64;
    let mut elem21: f64 = 0.0_f64;
    let mut elemnn1: f64 = 0.0_f64;
    let ix_f = move |a: i32, b: i32| (a - 1 + 4 * (b - 1)) as usize;
    imin = 1; // L3188
    imax = n; // L3189
    a1 = 0.0e0_f64; // L3191
    b1 = 0.0e0_f64; // L3192
    an = 0.0e0_f64; // L3193
    bn = 0.0e0_f64; // L3194
    if k_bc1 == 1 {
        // L3195
        a1 = f[ix_f(2, 1)]; // L3196
    } else if k_bc1 == 2 {
        // L3197
        b1 = f[ix_f(3, 1)]; // L3198
    } else if k_bc1 == 5 {
        // L3199
        a1 = (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / (x[1 as usize] - x[0 as usize]); // L3200
    } else if k_bc1 == 6 {
        // L3201
        b1 = 2.0e0_f64
            * ((f[ix_f(1, 3)] - f[ix_f(1, 2)])
                / (x[2 as usize] - x[1 as usize])
                - (f[ix_f(1, 2)] - f[ix_f(1, 1)])
                    / (x[1 as usize] - x[0 as usize]))
            / (x[2 as usize] - x[0 as usize]); // L3202
    }
    if k_bcn == 1 {
        // L3204
        an = f[ix_f(2, n)]; // L3205
    } else if k_bcn == 2 {
        // L3206
        bn = f[ix_f(3, n)]; // L3207
    } else if k_bcn == 5 {
        // L3208
        an = (f[ix_f(1, n)] - f[ix_f(1, n - 1)])
            / (x[(n - 1) as usize] - x[(n - 1 - 1) as usize]); // L3209
    } else if k_bcn == 6 {
        // L3210
        bn = 2.0e0_f64
            * ((f[ix_f(1, n)] - f[ix_f(1, n - 1)])
                / (x[(n - 1) as usize] - x[(n - 1 - 1) as usize])
                - (f[ix_f(1, n - 1)] - f[ix_f(1, n - 2)])
                    / (x[(n - 1 - 1) as usize] - x[(n - 2 - 1) as usize]))
            / (x[(n - 1) as usize] - x[(n - 2 - 1) as usize]); // L3211
    }
    f[ix_f(2, n)] = 0.0e0_f64; // L3214
    f[ix_f(3, n)] = 0.0e0_f64; // L3215
    f[ix_f(4, n)] = 0.0e0_f64; // L3216
    if n == 2 {
        // L3217
        f[ix_f(2, 1)] =
            (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / (x[1 as usize] - x[0 as usize]); // L3219
        f[ix_f(3, 1)] = 0.0e0_f64; // L3220
        f[ix_f(4, 1)] = 0.0e0_f64; // L3221
        f[ix_f(2, 2)] = f[ix_f(2, 1)]; // L3222
        f[ix_f(3, 2)] = 0.0e0_f64; // L3223
        f[ix_f(4, 2)] = 0.0e0_f64; // L3224
    } else if n > 2 {
        // L3225
        f[ix_f(4, 1)] = x[1 as usize] - x[0 as usize]; // L3231
        f[ix_f(3, 2)] = (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / f[ix_f(4, 1)]; // L3232
        {
            let (lo3233, hi3233) = (2, n - 1); // L3233
            for i_ in lo3233..=hi3233 {
                i = i_;
                f[ix_f(4, i)] = x[(i + 1 - 1) as usize] - x[(i - 1) as usize]; // L3234
                f[ix_f(2, i)] = 2.0e0_f64 * (f[ix_f(4, i - 1)] + f[ix_f(4, i)]); // L3235
                f[ix_f(3, i + 1)] =
                    (f[ix_f(1, i + 1)] - f[ix_f(1, i)]) / f[ix_f(4, i)]; // L3236
                f[ix_f(3, i)] = f[ix_f(3, i + 1)] - f[ix_f(3, i)]; // L3237
            }
            i = if lo3233 <= hi3233 { hi3233 + 1 } else { lo3233 };
        }
        elem21 = f[ix_f(4, 1)]; // L3242
        elemnn1 = f[ix_f(4, n - 1)]; // L3243
        if k_bc1 == -1 {
            // L3247
            f[ix_f(2, 1)] = 2.0e0_f64 * (f[ix_f(4, 1)] + f[ix_f(4, n - 1)]); // L3248
            f[ix_f(3, 1)] = (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / f[ix_f(4, 1)]
                - (f[ix_f(1, n)] - f[ix_f(1, n - 1)]) / f[ix_f(4, n - 1)]; // L3249
            wk[0 as usize] = f[ix_f(4, n - 1)]; // L3250
            {
                let (lo3251, hi3251) = (2, n - 3); // L3251
                for i_ in lo3251..=hi3251 {
                    i = i_;
                    wk[(i - 1) as usize] = 0.0e0_f64; // L3252
                }
                i = if lo3251 <= hi3251 { hi3251 + 1 } else { lo3251 };
            }
            wk[(n - 2 - 1) as usize] = f[ix_f(4, n - 2)]; // L3254
            wk[(n - 1 - 1) as usize] = f[ix_f(4, n - 1)]; // L3255
        } else if k_bc1 == 1 || k_bc1 == 3 || k_bc1 == 5 {
            // L3256
            f[ix_f(2, 1)] = 2.0e0_f64 * f[ix_f(4, 1)]; // L3257
            f[ix_f(3, 1)] =
                (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / f[ix_f(4, 1)] - a1; // L3258
        } else if k_bc1 == 2 || k_bc1 == 4 || k_bc1 == 6 {
            // L3259
            f[ix_f(2, 1)] = 2.0e0_f64 * f[ix_f(4, 1)]; // L3260
            f[ix_f(3, 1)] = f[ix_f(4, 1)] * b1 / 3.0e0_f64; // L3261
            f[ix_f(4, 1)] = 0.0e0_f64; // L3262
        } else if k_bc1 == 7 {
            // L3263
            f[ix_f(2, 1)] = -f[ix_f(4, 1)]; // L3264
            f[ix_f(3, 1)] = f[ix_f(3, 3)] / (x[3 as usize] - x[1 as usize])
                - f[ix_f(3, 2)] / (x[2 as usize] - x[0 as usize]); // L3265
            f[ix_f(3, 1)] = f[ix_f(3, 1)] * f[ix_f(4, 1)] * f[ix_f(4, 1)]
                / (x[3 as usize] - x[0 as usize]); // L3266
        } else {
            imin = 2; // L3268
            f[ix_f(2, 2)] = f[ix_f(4, 1)] + 2.0e0_f64 * f[ix_f(4, 2)]; // L3269
            f[ix_f(3, 2)] =
                f[ix_f(3, 2)] * f[ix_f(4, 2)] / (f[ix_f(4, 1)] + f[ix_f(4, 2)]);
            // L3270
        }
        if k_bcn == 1 || k_bcn == 3 || k_bcn == 5 {
            // L3273
            f[ix_f(2, n)] = 2.0e0_f64 * f[ix_f(4, n - 1)]; // L3274
            f[ix_f(3, n)] =
                -((f[ix_f(1, n)] - f[ix_f(1, n - 1)]) / f[ix_f(4, n - 1)]) + an;
        // L3275
        } else if k_bcn == 2 || k_bcn == 4 || k_bcn == 6 {
            // L3276
            f[ix_f(2, n)] = 2.0e0_f64 * f[ix_f(4, n - 1)]; // L3277
            f[ix_f(3, n)] = f[ix_f(4, n - 1)] * bn / 3.0e0_f64; // L3278
            elemnn1 = 0.0e0_f64; // L3280
        } else if k_bcn == 7 {
            // L3281
            f[ix_f(2, n)] = -f[ix_f(4, n - 1)]; // L3282
            f[ix_f(3, n)] = f[ix_f(3, n - 1)]
                / (x[(n - 1) as usize] - x[(n - 2 - 1) as usize])
                - f[ix_f(3, n - 2)]
                    / (x[(n - 1 - 1) as usize] - x[(n - 3 - 1) as usize]); // L3283
            f[ix_f(3, n)] =
                -(f[ix_f(3, n)] * f[ix_f(4, n - 1)] * f[ix_f(4, n - 1)]
                    / (x[(n - 1) as usize] - x[(n - 3 - 1) as usize])); // L3284
        } else if k_bc1 != -1 {
            // L3285
            imax = n - 1; // L3286
            f[ix_f(2, n - 1)] =
                2.0e0_f64 * f[ix_f(4, n - 2)] + f[ix_f(4, n - 1)]; // L3287
            f[ix_f(3, n - 1)] = f[ix_f(3, n - 1)] * f[ix_f(4, n - 2)]
                / (f[ix_f(4, n - 1)] + f[ix_f(4, n - 2)]); // L3288
        }
        if n == 3 {
            // L3291
            f[ix_f(3, 1)] = 0.0e0_f64; // L3292
            f[ix_f(3, n)] = 0.0e0_f64; // L3293
        }
        if k_bc1 == -1 {
            // L3295
            {
                let (lo3299, hi3299) = (2, n - 2); // L3299
                for i_ in lo3299..=hi3299 {
                    i = i_;
                    t = f[ix_f(4, i - 1)] / f[ix_f(2, i - 1)]; // L3300
                    f[ix_f(2, i)] = f[ix_f(2, i)] - t * f[ix_f(4, i - 1)]; // L3301
                    f[ix_f(3, i)] = f[ix_f(3, i)] - t * f[ix_f(3, i - 1)]; // L3302
                    wk[(i - 1) as usize] =
                        wk[(i - 1) as usize] - t * wk[(i - 1 - 1) as usize]; // L3303
                    q = wk[(n - 1 - 1) as usize] / f[ix_f(2, i - 1)]; // L3304
                    wk[(n - 1 - 1) as usize] = -(q * f[ix_f(4, i - 1)]); // L3305
                    f[ix_f(2, n - 1)] =
                        f[ix_f(2, n - 1)] - q * wk[(i - 1 - 1) as usize]; // L3306
                    f[ix_f(3, n - 1)] =
                        f[ix_f(3, n - 1)] - q * f[ix_f(3, i - 1)]; // L3307
                }
                i = if lo3299 <= hi3299 { hi3299 + 1 } else { lo3299 };
            }
            wk[(n - 1 - 1) as usize] =
                wk[(n - 1 - 1) as usize] + f[ix_f(4, n - 2)]; // L3310
            t = wk[(n - 1 - 1) as usize] / f[ix_f(2, n - 2)]; // L3313
            f[ix_f(2, n - 1)] =
                f[ix_f(2, n - 1)] - t * wk[(n - 2 - 1) as usize]; // L3314
            f[ix_f(3, n - 1)] = f[ix_f(3, n - 1)] - t * f[ix_f(3, n - 2)]; // L3315
            f[ix_f(3, n - 1)] = f[ix_f(3, n - 1)] / f[ix_f(2, n - 1)]; // L3317
            f[ix_f(3, n - 2)] = (f[ix_f(3, n - 2)]
                - wk[(n - 2 - 1) as usize] * f[ix_f(3, n - 1)])
                / f[ix_f(2, n - 2)]; // L3318
            {
                let (lo3319, hi3319) = (3, n - 1); // L3319
                for ib_ in lo3319..=hi3319 {
                    ib = ib_;
                    i = n - ib; // L3320
                    f[ix_f(3, i)] = (f[ix_f(3, i)]
                        - f[ix_f(4, i)] * f[ix_f(3, i + 1)]
                        - wk[(i - 1) as usize] * f[ix_f(3, n - 1)])
                        / f[ix_f(2, i)]; // L3321
                }
                ib = if lo3319 <= hi3319 { hi3319 + 1 } else { lo3319 };
            }
            f[ix_f(3, n)] = f[ix_f(3, 1)]; // L3323
        } else {
            {
                let (lo3328, hi3328) = (imin + 1, imax); // L3328
                for i_ in lo3328..=hi3328 {
                    i = i_;
                    if i == n - 1 && imax == n - 1 {
                        // L3329
                        t = (f[ix_f(4, i - 1)] - f[ix_f(4, i)])
                            / f[ix_f(2, i - 1)]; // L3330
                    } else {
                        if i == 2 {
                            // L3332
                            t = elem21 / f[ix_f(2, i - 1)]; // L3333
                        } else if i == n {
                            // L3334
                            t = elemnn1 / f[ix_f(2, i - 1)]; // L3335
                        } else {
                            t = f[ix_f(4, i - 1)] / f[ix_f(2, i - 1)]; // L3337
                        }
                    }
                    if i == imin + 1 && imin == 2 {
                        // L3340
                        f[ix_f(2, i)] = f[ix_f(2, i)].sub_strict(t.mul_strict(
                            f[ix_f(4, i - 1)].sub_strict(f[ix_f(4, i - 2)]),
                        ));
                    } else {
                        f[ix_f(2, i)] = f[ix_f(2, i)]
                            .sub_strict(t.mul_strict(f[ix_f(4, i - 1)])); // L3343
                    }
                    f[ix_f(3, i)] = f[ix_f(3, i)]
                        .sub_strict(t.mul_strict(f[ix_f(3, i - 1)])); // L3345
                }
                i = if lo3328 <= hi3328 { hi3328 + 1 } else { lo3328 };
            }
            f[ix_f(3, imax)] = f[ix_f(3, imax)].div_strict(f[ix_f(2, imax)]); // L3348
            {
                let (lo3349, hi3349) = (1, imax - imin); // L3349
                for ib_ in lo3349..=hi3349 {
                    ib = ib_;
                    i = imax - ib; // L3350
                    if i == 2 && imin == 2 {
                        // L3351
                        f[ix_f(3, i)] = f[ix_f(3, i)]
                            .sub_strict(
                                f[ix_f(4, i)]
                                    .sub_strict(f[ix_f(4, i - 1)])
                                    .mul_strict(f[ix_f(3, i + 1)]),
                            )
                            .div_strict(f[ix_f(2, i)]); // L3352
                    } else {
                        f[ix_f(3, i)] = f[ix_f(3, i)]
                            .sub_strict(
                                f[ix_f(4, i)].mul_strict(f[ix_f(3, i + 1)]),
                            )
                            .div_strict(f[ix_f(2, i)]); // L3354
                    }
                }
                ib = if lo3349 <= hi3349 { hi3349 + 1 } else { lo3349 };
            }
            f[ix_f(4, 1)] = x[1 as usize].sub_strict(x[0 as usize]); // L3358
            f[ix_f(4, n - 1)] =
                x[(n - 1) as usize].sub_strict(x[(n - 1 - 1) as usize]); // L3359
            if k_bc1 <= 0 || k_bc1 > 7 {
                // L3361
                f[ix_f(3, 1)] = f[ix_f(3, 2)]
                    .mul_strict(f[ix_f(4, 1)].add_strict(f[ix_f(4, 2)]))
                    .sub_strict(f[ix_f(3, 3)].mul_strict(f[ix_f(4, 1)]))
                    .div_strict(f[ix_f(4, 2)]); // L3362
            }
            if k_bcn <= 0 || k_bcn > 7 {
                // L3365
                f[ix_f(3, n)] = f[ix_f(3, n - 1)].add_strict(
                    f[ix_f(3, n - 1)]
                        .sub_strict(f[ix_f(3, n - 2)])
                        .mul_strict(f[ix_f(4, n - 1)])
                        .div_strict(f[ix_f(4, n - 2)]),
                ); // L3366
            }
        }
        {
            let (lo3371, hi3371) = (1, n - 1); // L3371
            for i_ in lo3371..=hi3371 {
                i = i_;
                f[ix_f(2, i)] =
                    f[ix_f(1, i + 1)]
                        .sub_strict(f[ix_f(1, i)])
                        .div_strict(f[ix_f(4, i)])
                        .sub_strict(f[ix_f(4, i)].mul_strict(
                            f[ix_f(3, i + 1)].add_strict(
                                2.0e0_f64.mul_strict(f[ix_f(3, i)]),
                            ),
                        )); // L3372
                f[ix_f(4, i)] = f[ix_f(3, i + 1)]
                    .sub_strict(f[ix_f(3, i)])
                    .div_strict(f[ix_f(4, i)]); // L3373
                f[ix_f(3, i)] = 6.0e0_f64.mul_strict(f[ix_f(3, i)]); // L3374
                f[ix_f(4, i)] = 6.0e0_f64.mul_strict(f[ix_f(4, i)]); // L3375
            }
            i = if lo3371 <= hi3371 { hi3371 + 1 } else { lo3371 };
        }
        if k_bc1 == -1 {
            // L3377
            f[ix_f(2, n)] = f[ix_f(2, 1)]; // L3378
            f[ix_f(3, n)] = f[ix_f(3, 1)]; // L3379
            f[ix_f(4, n)] = f[ix_f(4, 1)]; // L3380
        } else {
            hn = x[(n - 1) as usize].sub_strict(x[(n - 1 - 1) as usize]); // L3382
            f[ix_f(2, n)] = f[ix_f(2, n - 1)].add_strict(hn.mul_strict(
                f[ix_f(3, n - 1)].add_strict(
                    0.5e0_f64.mul_strict(hn).mul_strict(f[ix_f(4, n - 1)]),
                ),
            )); // L3383
            f[ix_f(3, n)] =
                f[ix_f(3, n - 1)].add_strict(hn.mul_strict(f[ix_f(4, n - 1)])); // L3384
            f[ix_f(4, n)] = f[ix_f(4, n - 1)]; // L3385
            if k_bcn == 1 || k_bcn == 3 || k_bcn == 5 {
                // L3386
                f[ix_f(2, n)] = an; // L3387
            } else if k_bcn == 2 || k_bcn == 4 || k_bcn == 6 {
                // L3388
                f[ix_f(3, n)] = bn; // L3389
            }
        }
    }
}

/// `fvbicub_db` (`bicub_db.f:1371-1942`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn fvbicub_db(
    ict: &[i32],
    ivec: i32,
    ivecd: i32,
    fval: &mut [f64],
    ii: &[i32],
    jj: &[i32],
    xparam: &[f64],
    yparam: &[f64],
    hx: &[f64],
    hxi: &[f64],
    hy: &[f64],
    hyi: &[f64],
    f1: &[f64],
    inf2: i32,
    ny: i32,
) {
    let mut v: i32 = 0;
    let mut sum: f64 = 0.0_f64;
    let sixth: f64 = 1.0e0_f64 / 6.0e0_f64;
    let mut z36th: f32 = 0.0_f32;
    let mut iadr: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut xp: f32 = 0.0_f32;
    let mut xpi: f32 = 0.0_f32;
    let mut xp2: f32 = 0.0_f32;
    let mut xpi2: f32 = 0.0_f32;
    let mut cx: f32 = 0.0_f32;
    let mut cxi: f32 = 0.0_f32;
    let mut hx2: f32 = 0.0_f32;
    let mut yp: f32 = 0.0_f32;
    let mut ypi: f32 = 0.0_f32;
    let mut yp2: f32 = 0.0_f32;
    let mut ypi2: f32 = 0.0_f32;
    let mut cy: f32 = 0.0_f32;
    let mut cyi: f32 = 0.0_f32;
    let mut hy2: f32 = 0.0_f32;
    let mut cxd: f32 = 0.0_f32;
    let mut cxdi: f32 = 0.0_f32;
    let mut cyd: f32 = 0.0_f32;
    let mut cydi: f32 = 0.0_f32;
    let ix_fval = move |a: i32, b: i32| (a - 1 + ivecd * (b - 1)) as usize;
    let ix_fin = move |a: i32, b: i32, c: i32| {
        (a + (3 - 0 + 1) * (b - 1 + inf2 * (c - 1))) as usize
    };
    z36th = (sixth * sixth) as f32; // L1420
    iadr = 0; // L1421
    if ict[0 as usize] <= 2 {
        // L1423
        if ict[0 as usize] == 1 {
            // L1427
            iadr = iadr + 1; // L1431
            {
                let (lo1432, hi1432) = (1, ivec); // L1432
                for v_ in lo1432..=hi1432 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1433
                    j = jj[(v - 1) as usize]; // L1434
                    xp = xparam[(v - 1) as usize] as f32; // L1438
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1439
                    xp2 = xp * xp; // L1440
                    xpi2 = xpi * xpi; // L1441
                    cx = (f64::from(xp) * (f64::from(xp2) - 1.0e0_f64)) as f32; // L1443
                    cxi =
                        (f64::from(xpi) * (f64::from(xpi2) - 1.0e0_f64)) as f32; // L1444
                    hx2 = (hx[(v - 1) as usize] * hx[(v - 1) as usize]) as f32; // L1445
                    yp = yparam[(v - 1) as usize] as f32; // L1449
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1450
                    yp2 = yp * yp; // L1451
                    ypi2 = ypi * ypi; // L1452
                    cy = (f64::from(yp) * (f64::from(yp2) - 1.0e0_f64)) as f32; // L1454
                    cyi =
                        (f64::from(ypi) * (f64::from(ypi2) - 1.0e0_f64)) as f32; // L1455
                    hy2 = (hy[(v - 1) as usize] * hy[(v - 1) as usize]) as f32; // L1456
                    sum = f64::from(xpi)
                        * (f64::from(ypi) * f1[ix_fin(0, i, j)]
                            + f64::from(yp) * f1[ix_fin(0, i, j + 1)])
                        + f64::from(xp)
                            * (f64::from(ypi) * f1[ix_fin(0, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(0, i + 1, j + 1)]); // L1458
                    sum = sum
                        + sixth
                            * f64::from(hx2)
                            * (f64::from(cxi)
                                * (f64::from(ypi) * f1[ix_fin(1, i, j)]
                                    + f64::from(yp) * f1[ix_fin(1, i, j + 1)])
                                + f64::from(cx)
                                    * (f64::from(ypi)
                                        * f1[ix_fin(1, i + 1, j)]
                                        + f64::from(yp)
                                            * f1[ix_fin(1, i + 1, j + 1)])); // L1461
                    sum = sum
                        + sixth
                            * f64::from(hy2)
                            * (f64::from(xpi)
                                * (f64::from(cyi) * f1[ix_fin(2, i, j)]
                                    + f64::from(cy) * f1[ix_fin(2, i, j + 1)])
                                + f64::from(xp)
                                    * (f64::from(cyi)
                                        * f1[ix_fin(2, i + 1, j)]
                                        + f64::from(cy)
                                            * f1[ix_fin(2, i + 1, j + 1)])); // L1465
                    sum = sum
                        + f64::from(z36th * hx2 * hy2)
                            * (f64::from(cxi)
                                * (f64::from(cyi) * f1[ix_fin(3, i, j)]
                                    + f64::from(cy) * f1[ix_fin(3, i, j + 1)])
                                + f64::from(cx)
                                    * (f64::from(cyi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(cy)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1469
                    fval[ix_fval(v, iadr)] = sum; // L1473
                }
                v = if lo1432 <= hi1432 { hi1432 + 1 } else { lo1432 };
            }
        }
        if ict[1 as usize] == 1 {
            // L1477
            iadr = iadr + 1; // L1481
            {
                let (lo1482, hi1482) = (1, ivec); // L1482
                for v_ in lo1482..=hi1482 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1483
                    j = jj[(v - 1) as usize]; // L1484
                    xp = xparam[(v - 1) as usize] as f32; // L1488
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1489
                    xp2 = xp * xp; // L1490
                    xpi2 = xpi * xpi; // L1491
                    cxd = (3.0e0_f64 * f64::from(xp2) - 1.0e0_f64) as f32; // L1493
                    cxdi = (-(3.0e0_f64 * f64::from(xpi2)) + 1.0e0_f64) as f32; // L1494
                    yp = yparam[(v - 1) as usize] as f32; // L1498
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1499
                    yp2 = yp * yp; // L1500
                    ypi2 = ypi * ypi; // L1501
                    cy = (f64::from(yp) * (f64::from(yp2) - 1.0e0_f64)) as f32; // L1503
                    cyi =
                        (f64::from(ypi) * (f64::from(ypi2) - 1.0e0_f64)) as f32; // L1504
                    hy2 = (hy[(v - 1) as usize] * hy[(v - 1) as usize]) as f32; // L1505
                    sum = hxi[(v - 1) as usize]
                        * (-(f64::from(ypi) * f1[ix_fin(0, i, j)]
                            + f64::from(yp) * f1[ix_fin(0, i, j + 1)])
                            + (f64::from(ypi) * f1[ix_fin(0, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(0, i + 1, j + 1)])); // L1507
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * (f64::from(cxdi)
                                * (f64::from(ypi) * f1[ix_fin(1, i, j)]
                                    + f64::from(yp) * f1[ix_fin(1, i, j + 1)])
                                + f64::from(cxd)
                                    * (f64::from(ypi)
                                        * f1[ix_fin(1, i + 1, j)]
                                        + f64::from(yp)
                                            * f1[ix_fin(1, i + 1, j + 1)])); // L1511
                    sum = sum
                        + sixth
                            * hxi[(v - 1) as usize]
                            * f64::from(hy2)
                            * (-(f64::from(cyi) * f1[ix_fin(2, i, j)]
                                + f64::from(cy) * f1[ix_fin(2, i, j + 1)])
                                + (f64::from(cyi) * f1[ix_fin(2, i + 1, j)]
                                    + f64::from(cy)
                                        * f1[ix_fin(2, i + 1, j + 1)])); // L1515
                    sum = sum
                        + f64::from(z36th)
                            * hx[(v - 1) as usize]
                            * f64::from(hy2)
                            * (f64::from(cxdi)
                                * (f64::from(cyi) * f1[ix_fin(3, i, j)]
                                    + f64::from(cy) * f1[ix_fin(3, i, j + 1)])
                                + f64::from(cxd)
                                    * (f64::from(cyi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(cy)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1519
                    fval[ix_fval(v, iadr)] = sum; // L1523
                }
                v = if lo1482 <= hi1482 { hi1482 + 1 } else { lo1482 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1527
            iadr = iadr + 1; // L1531
            {
                let (lo1532, hi1532) = (1, ivec); // L1532
                for v_ in lo1532..=hi1532 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1533
                    j = jj[(v - 1) as usize]; // L1534
                    xp = xparam[(v - 1) as usize] as f32; // L1538
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1539
                    xp2 = xp * xp; // L1540
                    xpi2 = xpi * xpi; // L1541
                    cx = (f64::from(xp) * (f64::from(xp2) - 1.0e0_f64)) as f32; // L1543
                    cxi =
                        (f64::from(xpi) * (f64::from(xpi2) - 1.0e0_f64)) as f32; // L1544
                    hx2 = (hx[(v - 1) as usize] * hx[(v - 1) as usize]) as f32; // L1545
                    yp = yparam[(v - 1) as usize] as f32; // L1549
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1550
                    yp2 = yp * yp; // L1551
                    ypi2 = ypi * ypi; // L1552
                    cyd = (3.0e0_f64 * f64::from(yp2) - 1.0e0_f64) as f32; // L1554
                    cydi = (-(3.0e0_f64 * f64::from(ypi2)) + 1.0e0_f64) as f32; // L1555
                    sum = hyi[(v - 1) as usize]
                        * (f64::from(xpi)
                            * (-f1[ix_fin(0, i, j)] + f1[ix_fin(0, i, j + 1)])
                            + f64::from(xp)
                                * (-f1[ix_fin(0, i + 1, j)]
                                    + f1[ix_fin(0, i + 1, j + 1)])); // L1557
                    sum = sum
                        + sixth
                            * f64::from(hx2)
                            * hyi[(v - 1) as usize]
                            * (f64::from(cxi)
                                * (-f1[ix_fin(1, i, j)]
                                    + f1[ix_fin(1, i, j + 1)])
                                + f64::from(cx)
                                    * (-f1[ix_fin(1, i + 1, j)]
                                        + f1[ix_fin(1, i + 1, j + 1)])); // L1561
                    sum = sum
                        + sixth
                            * hy[(v - 1) as usize]
                            * (f64::from(xpi)
                                * (f64::from(cydi) * f1[ix_fin(2, i, j)]
                                    + f64::from(cyd)
                                        * f1[ix_fin(2, i, j + 1)])
                                + f64::from(xp)
                                    * (f64::from(cydi)
                                        * f1[ix_fin(2, i + 1, j)]
                                        + f64::from(cyd)
                                            * f1[ix_fin(2, i + 1, j + 1)])); // L1565
                    sum = sum
                        + f64::from(z36th * hx2)
                            * hy[(v - 1) as usize]
                            * (f64::from(cxi)
                                * (f64::from(cydi) * f1[ix_fin(3, i, j)]
                                    + f64::from(cyd)
                                        * f1[ix_fin(3, i, j + 1)])
                                + f64::from(cx)
                                    * (f64::from(cydi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(cyd)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1569
                    fval[ix_fval(v, iadr)] = sum; // L1573
                }
                v = if lo1532 <= hi1532 { hi1532 + 1 } else { lo1532 };
            }
        }
        if ict[3 as usize] == 1 {
            // L1577
            iadr = iadr + 1; // L1581
            {
                let (lo1582, hi1582) = (1, ivec); // L1582
                for v_ in lo1582..=hi1582 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1583
                    j = jj[(v - 1) as usize]; // L1584
                    xp = xparam[(v - 1) as usize] as f32; // L1588
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1589
                    yp = yparam[(v - 1) as usize] as f32; // L1593
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1594
                    yp2 = yp * yp; // L1595
                    ypi2 = ypi * ypi; // L1596
                    cy = (f64::from(yp) * (f64::from(yp2) - 1.0e0_f64)) as f32; // L1598
                    cyi =
                        (f64::from(ypi) * (f64::from(ypi2) - 1.0e0_f64)) as f32; // L1599
                    hy2 = (hy[(v - 1) as usize] * hy[(v - 1) as usize]) as f32; // L1600
                    sum = f64::from(xpi)
                        * (f64::from(ypi) * f1[ix_fin(1, i, j)]
                            + f64::from(yp) * f1[ix_fin(1, i, j + 1)])
                        + f64::from(xp)
                            * (f64::from(ypi) * f1[ix_fin(1, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(1, i + 1, j + 1)]); // L1602
                    sum = sum
                        + sixth
                            * f64::from(hy2)
                            * (f64::from(xpi)
                                * (f64::from(cyi) * f1[ix_fin(3, i, j)]
                                    + f64::from(cy) * f1[ix_fin(3, i, j + 1)])
                                + f64::from(xp)
                                    * (f64::from(cyi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(cy)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1606
                    fval[ix_fval(v, iadr)] = sum; // L1610
                }
                v = if lo1582 <= hi1582 { hi1582 + 1 } else { lo1582 };
            }
        }
        if ict[4 as usize] == 1 {
            // L1614
            iadr = iadr + 1; // L1618
            {
                let (lo1619, hi1619) = (1, ivec); // L1619
                for v_ in lo1619..=hi1619 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1620
                    j = jj[(v - 1) as usize]; // L1621
                    xp = xparam[(v - 1) as usize] as f32; // L1625
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1626
                    xp2 = xp * xp; // L1627
                    xpi2 = xpi * xpi; // L1628
                    cx = (f64::from(xp) * (f64::from(xp2) - 1.0e0_f64)) as f32; // L1630
                    cxi =
                        (f64::from(xpi) * (f64::from(xpi2) - 1.0e0_f64)) as f32; // L1631
                    hx2 = (hx[(v - 1) as usize] * hx[(v - 1) as usize]) as f32; // L1632
                    yp = yparam[(v - 1) as usize] as f32; // L1636
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1637
                    sum = f64::from(xpi)
                        * (f64::from(ypi) * f1[ix_fin(2, i, j)]
                            + f64::from(yp) * f1[ix_fin(2, i, j + 1)])
                        + f64::from(xp)
                            * (f64::from(ypi) * f1[ix_fin(2, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(2, i + 1, j + 1)]); // L1639
                    sum = sum
                        + sixth
                            * f64::from(hx2)
                            * (f64::from(cxi)
                                * (f64::from(ypi) * f1[ix_fin(3, i, j)]
                                    + f64::from(yp) * f1[ix_fin(3, i, j + 1)])
                                + f64::from(cx)
                                    * (f64::from(ypi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(yp)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1643
                    fval[ix_fval(v, iadr)] = sum; // L1647
                }
                v = if lo1619 <= hi1619 { hi1619 + 1 } else { lo1619 };
            }
        }
        if ict[5 as usize] == 1 {
            // L1651
            iadr = iadr + 1; // L1655
            {
                let (lo1656, hi1656) = (1, ivec); // L1656
                for v_ in lo1656..=hi1656 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1657
                    j = jj[(v - 1) as usize]; // L1658
                    xp = xparam[(v - 1) as usize] as f32; // L1662
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1663
                    xp2 = xp * xp; // L1664
                    xpi2 = xpi * xpi; // L1665
                    cxd = (3.0e0_f64 * f64::from(xp2) - 1.0e0_f64) as f32; // L1667
                    cxdi = (-(3.0e0_f64 * f64::from(xpi2)) + 1.0e0_f64) as f32; // L1668
                    yp = yparam[(v - 1) as usize] as f32; // L1672
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1673
                    yp2 = yp * yp; // L1674
                    ypi2 = ypi * ypi; // L1675
                    cyd = (3.0e0_f64 * f64::from(yp2) - 1.0e0_f64) as f32; // L1677
                    cydi = (-(3.0e0_f64 * f64::from(ypi2)) + 1.0e0_f64) as f32; // L1678
                    sum = hxi[(v - 1) as usize]
                        * hyi[(v - 1) as usize]
                        * (f1[ix_fin(0, i, j)]
                            - f1[ix_fin(0, i, j + 1)]
                            - f1[ix_fin(0, i + 1, j)]
                            + f1[ix_fin(0, i + 1, j + 1)]); // L1680
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * hyi[(v - 1) as usize]
                            * (f64::from(cxdi)
                                * (-f1[ix_fin(1, i, j)]
                                    + f1[ix_fin(1, i, j + 1)])
                                + f64::from(cxd)
                                    * (-f1[ix_fin(1, i + 1, j)]
                                        + f1[ix_fin(1, i + 1, j + 1)])); // L1684
                    sum = sum
                        + sixth
                            * hxi[(v - 1) as usize]
                            * hy[(v - 1) as usize]
                            * (-(f64::from(cydi) * f1[ix_fin(2, i, j)]
                                + f64::from(cyd) * f1[ix_fin(2, i, j + 1)])
                                + (f64::from(cydi) * f1[ix_fin(2, i + 1, j)]
                                    + f64::from(cyd)
                                        * f1[ix_fin(2, i + 1, j + 1)])); // L1688
                    sum = sum
                        + f64::from(z36th)
                            * hx[(v - 1) as usize]
                            * hy[(v - 1) as usize]
                            * (f64::from(cxdi)
                                * (f64::from(cydi) * f1[ix_fin(3, i, j)]
                                    + f64::from(cyd)
                                        * f1[ix_fin(3, i, j + 1)])
                                + f64::from(cxd)
                                    * (f64::from(cydi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(cyd)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1692
                    fval[ix_fval(v, iadr)] = sum; // L1696
                }
                v = if lo1656 <= hi1656 { hi1656 + 1 } else { lo1656 };
            }
        }
    } else if ict[0 as usize] == 3 {
        // L1702
        if ict[1 as usize] == 1 {
            // L1703
            iadr = iadr + 1; // L1705
            {
                let (lo1706, hi1706) = (1, ivec); // L1706
                for v_ in lo1706..=hi1706 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1707
                    j = jj[(v - 1) as usize]; // L1708
                    yp = yparam[(v - 1) as usize] as f32; // L1709
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1710
                    yp2 = yp * yp; // L1711
                    ypi2 = ypi * ypi; // L1712
                    cy = (f64::from(yp) * (f64::from(yp2) - 1.0e0_f64)) as f32; // L1713
                    cyi =
                        (f64::from(ypi) * (f64::from(ypi2) - 1.0e0_f64)) as f32; // L1714
                    hy2 = (hy[(v - 1) as usize] * hy[(v - 1) as usize]) as f32; // L1715
                    sum = hxi[(v - 1) as usize]
                        * (-(f64::from(ypi) * f1[ix_fin(1, i, j)]
                            + f64::from(yp) * f1[ix_fin(1, i, j + 1)])
                            + (f64::from(ypi) * f1[ix_fin(1, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(1, i + 1, j + 1)])); // L1716
                    sum = sum
                        + sixth
                            * f64::from(hy2)
                            * hxi[(v - 1) as usize]
                            * (-(f64::from(cyi) * f1[ix_fin(3, i, j)]
                                + f64::from(cy) * f1[ix_fin(3, i, j + 1)])
                                + (f64::from(cyi) * f1[ix_fin(3, i + 1, j)]
                                    + f64::from(cy)
                                        * f1[ix_fin(3, i + 1, j + 1)])); // L1720
                    fval[ix_fval(v, iadr)] = sum; // L1724
                }
                v = if lo1706 <= hi1706 { hi1706 + 1 } else { lo1706 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1728
            iadr = iadr + 1; // L1730
            {
                let (lo1731, hi1731) = (1, ivec); // L1731
                for v_ in lo1731..=hi1731 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1732
                    j = jj[(v - 1) as usize]; // L1733
                    xp = xparam[(v - 1) as usize] as f32; // L1734
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1735
                    yp = yparam[(v - 1) as usize] as f32; // L1736
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1737
                    yp2 = yp * yp; // L1738
                    ypi2 = ypi * ypi; // L1739
                    cyd = (3.0e0_f64 * f64::from(yp2) - 1.0e0_f64) as f32; // L1740
                    cydi = (-(3.0e0_f64 * f64::from(ypi2)) + 1.0e0_f64) as f32; // L1741
                    sum = hyi[(v - 1) as usize]
                        * (f64::from(xpi)
                            * (-f1[ix_fin(1, i, j)] + f1[ix_fin(1, i, j + 1)])
                            + f64::from(xp)
                                * (-f1[ix_fin(1, i + 1, j)]
                                    + f1[ix_fin(1, i + 1, j + 1)])); // L1743
                    sum = sum
                        + sixth
                            * hy[(v - 1) as usize]
                            * (f64::from(xpi)
                                * (f64::from(cydi) * f1[ix_fin(3, i, j)]
                                    + f64::from(cyd)
                                        * f1[ix_fin(3, i, j + 1)])
                                + f64::from(xp)
                                    * (f64::from(cydi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(cyd)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1747
                    fval[ix_fval(v, iadr)] = sum; // L1751
                }
                v = if lo1731 <= hi1731 { hi1731 + 1 } else { lo1731 };
            }
        }
        if ict[3 as usize] == 1 {
            // L1755
            iadr = iadr + 1; // L1757
            {
                let (lo1758, hi1758) = (1, ivec); // L1758
                for v_ in lo1758..=hi1758 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1759
                    j = jj[(v - 1) as usize]; // L1760
                    xp = xparam[(v - 1) as usize] as f32; // L1761
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1762
                    xp2 = xp * xp; // L1763
                    xpi2 = xpi * xpi; // L1764
                    cxd = (3.0e0_f64 * f64::from(xp2) - 1.0e0_f64) as f32; // L1765
                    cxdi = (-(3.0e0_f64 * f64::from(xpi2)) + 1.0e0_f64) as f32; // L1766
                    yp = yparam[(v - 1) as usize] as f32; // L1767
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1768
                    sum = hxi[(v - 1) as usize]
                        * (-(f64::from(ypi) * f1[ix_fin(2, i, j)]
                            + f64::from(yp) * f1[ix_fin(2, i, j + 1)])
                            + (f64::from(ypi) * f1[ix_fin(2, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(2, i + 1, j + 1)])); // L1770
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * (f64::from(cxdi)
                                * (f64::from(ypi) * f1[ix_fin(3, i, j)]
                                    + f64::from(yp) * f1[ix_fin(3, i, j + 1)])
                                + f64::from(cxd)
                                    * (f64::from(ypi)
                                        * f1[ix_fin(3, i + 1, j)]
                                        + f64::from(yp)
                                            * f1[ix_fin(3, i + 1, j + 1)])); // L1774
                    fval[ix_fval(v, iadr)] = sum; // L1778
                }
                v = if lo1758 <= hi1758 { hi1758 + 1 } else { lo1758 };
            }
        }
        if ict[4 as usize] == 1 {
            // L1782
            iadr = iadr + 1; // L1784
            {
                let (lo1785, hi1785) = (1, ivec); // L1785
                for v_ in lo1785..=hi1785 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1786
                    j = jj[(v - 1) as usize]; // L1787
                    xp = xparam[(v - 1) as usize] as f32; // L1789
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1790
                    xp2 = xp * xp; // L1791
                    xpi2 = xpi * xpi; // L1792
                    cx = (f64::from(xp) * (f64::from(xp2) - 1.0e0_f64)) as f32; // L1794
                    cxi =
                        (f64::from(xpi) * (f64::from(xpi2) - 1.0e0_f64)) as f32; // L1795
                    hx2 = (hx[(v - 1) as usize] * hx[(v - 1) as usize]) as f32; // L1796
                    sum = hyi[(v - 1) as usize]
                        * (f64::from(xpi)
                            * (-f1[ix_fin(2, i, j)] + f1[ix_fin(2, i, j + 1)])
                            + f64::from(xp)
                                * (-f1[ix_fin(2, i + 1, j)]
                                    + f1[ix_fin(2, i + 1, j + 1)])); // L1798
                    sum = sum
                        + sixth
                            * f64::from(hx2)
                            * hyi[(v - 1) as usize]
                            * (f64::from(cxi)
                                * (-f1[ix_fin(3, i, j)]
                                    + f1[ix_fin(3, i, j + 1)])
                                + f64::from(cx)
                                    * (-f1[ix_fin(3, i + 1, j)]
                                        + f1[ix_fin(3, i + 1, j + 1)])); // L1802
                    fval[ix_fval(v, iadr)] = sum; // L1806
                }
                v = if lo1785 <= hi1785 { hi1785 + 1 } else { lo1785 };
            }
        }
    } else if ict[0 as usize] == 4 {
        // L1813
        if ict[1 as usize] == 1 {
            // L1814
            iadr = iadr + 1; // L1816
            {
                let (lo1817, hi1817) = (1, ivec); // L1817
                for v_ in lo1817..=hi1817 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1818
                    j = jj[(v - 1) as usize]; // L1819
                    yp = yparam[(v - 1) as usize] as f32; // L1820
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1821
                    yp2 = yp * yp; // L1822
                    ypi2 = ypi * ypi; // L1823
                    cyd = (3.0e0_f64 * f64::from(yp2) - 1.0e0_f64) as f32; // L1824
                    cydi = (-(3.0e0_f64 * f64::from(ypi2)) + 1.0e0_f64) as f32; // L1825
                    sum = hxi[(v - 1) as usize]
                        * hyi[(v - 1) as usize]
                        * (f1[ix_fin(1, i, j)] - f1[ix_fin(1, i, j + 1)]
                            + (-f1[ix_fin(1, i + 1, j)]
                                + f1[ix_fin(1, i + 1, j + 1)])); // L1827
                    sum = sum
                        + sixth
                            * hy[(v - 1) as usize]
                            * hxi[(v - 1) as usize]
                            * (-(f64::from(cydi) * f1[ix_fin(3, i, j)]
                                + f64::from(cyd) * f1[ix_fin(3, i, j + 1)])
                                + (f64::from(cydi) * f1[ix_fin(3, i + 1, j)]
                                    + f64::from(cyd)
                                        * f1[ix_fin(3, i + 1, j + 1)])); // L1831
                    fval[ix_fval(v, iadr)] = sum; // L1835
                }
                v = if lo1817 <= hi1817 { hi1817 + 1 } else { lo1817 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1839
            iadr = iadr + 1; // L1841
            {
                let (lo1842, hi1842) = (1, ivec); // L1842
                for v_ in lo1842..=hi1842 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1843
                    j = jj[(v - 1) as usize]; // L1844
                    xp = xparam[(v - 1) as usize] as f32; // L1846
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1847
                    yp = yparam[(v - 1) as usize] as f32; // L1848
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1849
                    sum = f64::from(xpi)
                        * (f64::from(ypi) * f1[ix_fin(3, i, j)]
                            + f64::from(yp) * f1[ix_fin(3, i, j + 1)])
                        + f64::from(xp)
                            * (f64::from(ypi) * f1[ix_fin(3, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(3, i + 1, j + 1)]); // L1851
                    fval[ix_fval(v, iadr)] = sum; // L1854
                }
                v = if lo1842 <= hi1842 { hi1842 + 1 } else { lo1842 };
            }
        }
        if ict[3 as usize] == 1 {
            // L1858
            iadr = iadr + 1; // L1860
            {
                let (lo1861, hi1861) = (1, ivec); // L1861
                for v_ in lo1861..=hi1861 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1862
                    j = jj[(v - 1) as usize]; // L1863
                    xp = xparam[(v - 1) as usize] as f32; // L1865
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1866
                    xp2 = xp * xp; // L1867
                    xpi2 = xpi * xpi; // L1868
                    cxd = (3.0e0_f64 * f64::from(xp2) - 1.0e0_f64) as f32; // L1870
                    cxdi = (-(3.0e0_f64 * f64::from(xpi2)) + 1.0e0_f64) as f32; // L1871
                    sum = hyi[(v - 1) as usize]
                        * hxi[(v - 1) as usize]
                        * (f1[ix_fin(2, i, j)] - f1[ix_fin(2, i, j + 1)]
                            + (-f1[ix_fin(2, i + 1, j)]
                                + f1[ix_fin(2, i + 1, j + 1)])); // L1873
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * hyi[(v - 1) as usize]
                            * (f64::from(cxdi)
                                * (-f1[ix_fin(3, i, j)]
                                    + f1[ix_fin(3, i, j + 1)])
                                + f64::from(cxd)
                                    * (-f1[ix_fin(3, i + 1, j)]
                                        + f1[ix_fin(3, i + 1, j + 1)])); // L1877
                    fval[ix_fval(v, iadr)] = sum; // L1881
                }
                v = if lo1861 <= hi1861 { hi1861 + 1 } else { lo1861 };
            }
        }
    } else if ict[0 as usize] == 5 {
        // L1888
        if ict[1 as usize] == 1 {
            // L1889
            iadr = iadr + 1; // L1891
            {
                let (lo1892, hi1892) = (1, ivec); // L1892
                for v_ in lo1892..=hi1892 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1893
                    j = jj[(v - 1) as usize]; // L1894
                    yp = yparam[(v - 1) as usize] as f32; // L1896
                    ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L1897
                    sum = hxi[(v - 1) as usize]
                        * (-(f64::from(ypi) * f1[ix_fin(3, i, j)]
                            + f64::from(yp) * f1[ix_fin(3, i, j + 1)])
                            + (f64::from(ypi) * f1[ix_fin(3, i + 1, j)]
                                + f64::from(yp) * f1[ix_fin(3, i + 1, j + 1)])); // L1899
                    fval[ix_fval(v, iadr)] = sum; // L1903
                }
                v = if lo1892 <= hi1892 { hi1892 + 1 } else { lo1892 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1907
            iadr = iadr + 1; // L1909
            {
                let (lo1910, hi1910) = (1, ivec); // L1910
                for v_ in lo1910..=hi1910 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1911
                    j = jj[(v - 1) as usize]; // L1912
                    xp = xparam[(v - 1) as usize] as f32; // L1914
                    xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L1915
                    sum = hyi[(v - 1) as usize]
                        * (f64::from(xpi)
                            * (-f1[ix_fin(3, i, j)] + f1[ix_fin(3, i, j + 1)])
                            + f64::from(xp)
                                * (-f1[ix_fin(3, i + 1, j)]
                                    + f1[ix_fin(3, i + 1, j + 1)])); // L1917
                    fval[ix_fval(v, iadr)] = sum; // L1921
                }
                v = if lo1910 <= hi1910 { hi1910 + 1 } else { lo1910 };
            }
        }
    } else if ict[0 as usize] == 6 {
        // L1928
        iadr = iadr + 1; // L1930
        {
            let (lo1931, hi1931) = (1, ivec); // L1931
            for v_ in lo1931..=hi1931 {
                v = v_;
                i = ii[(v - 1) as usize]; // L1932
                j = jj[(v - 1) as usize]; // L1933
                sum = hxi[(v - 1) as usize]
                    * hyi[(v - 1) as usize]
                    * (f1[ix_fin(3, i, j)] - f1[ix_fin(3, i, j + 1)]
                        + (-f1[ix_fin(3, i + 1, j)]
                            + f1[ix_fin(3, i + 1, j + 1)])); // L1934
                fval[ix_fval(v, iadr)] = sum; // L1937
            }
            v = if lo1931 <= hi1931 { hi1931 + 1 } else { lo1931 };
        }
    }
}

/// `herm2xy_db` (`bicub_db.f:2043-2181`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn herm2xy_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    nx: i32,
    y: &[f64],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    mut i: i32,
    mut j: i32,
) -> (i32, i32, f64, f64, f64, f64, f64, f64, i32) {
    let mut zxget: f64 = 0.0_f64;
    let mut zyget: f64 = 0.0_f64;
    let mut zxtol: f64 = 0.0_f64;
    let mut zytol: f64 = 0.0_f64;
    let mut nxm: i32 = 0;
    let mut nym: i32 = 0;
    let mut ii: i32 = 0;
    let mut jj: i32 = 0;
    let mut xparam: f64 = 0.0_f64;
    let mut yparam: f64 = 0.0_f64;
    let mut hx: f64 = 0.0_f64;
    let mut hxi: f64 = 0.0_f64;
    let mut hy: f64 = 0.0_f64;
    let mut hyi: f64 = 0.0_f64;
    let mut ier: i32 = 0;
    ier = 0; // L2086
    zxget = xget; // L2090
    zyget = yget; // L2091
    if xget < x[0 as usize] || xget > x[(nx - 1) as usize] {
        // L2092
        // fmax operand order: maxsd %xmm6,%xmm1 at bicub_db.o:0x2928 (dest = |x(1)|, src = |x(nx)|), MESA 26.4.1 build.
        zxtol =
            4.0e-7_f64 * fmax(x[0 as usize].abs(), x[(nx - 1) as usize].abs()); // L2093
        if xget < x[0 as usize] - zxtol || xget > x[(nx - 1) as usize] + zxtol {
            // L2094
            ier = 1; // L2095
        } else {
            if xget < x[0 as usize] {
                // L2101
                zxget = x[0 as usize]; // L2102
            } else {
                zxget = x[(nx - 1) as usize]; // L2104
            }
        }
    }
    if yget < y[0 as usize] || yget > y[(ny - 1) as usize] {
        // L2108
        // fmax operand order: maxsd %xmm5,%xmm2 at bicub_db.o:0x2978 (dest = |y(1)|, src = |y(ny)|), MESA 26.4.1 build.
        zytol =
            4.0e-7_f64 * fmax(y[0 as usize].abs(), y[(ny - 1) as usize].abs()); // L2109
        if yget < y[0 as usize] - zytol || yget > y[(ny - 1) as usize] + zytol {
            // L2110
            ier = 1; // L2111
        } else {
            if yget < y[0 as usize] {
                // L2117
                zyget = y[0 as usize]; // L2118
            } else {
                zyget = y[(ny - 1) as usize]; // L2120
            }
        }
    }
    if ier != 0 {
        // L2124
        return (i, j, xparam, yparam, hx, hxi, hy, hyi, ier); // L2124
    }
    nxm = nx - 1; // L2128
    nym = ny - 1; // L2129
    if ilinx == 1 {
        // L2131
        ii = (f64::from(1)
            + f64::from(nxm) * (zxget - x[0 as usize])
                / (x[(nx - 1) as usize] - x[0 as usize])) as i32; // L2132
        i = imin(nxm, ii); // L2133
        if zxget < x[(i - 1) as usize] {
            // L2134
            i = i - 1; // L2135
        } else if zxget > x[(i + 1 - 1) as usize] {
            // L2136
            i = i + 1; // L2137
        }
    } else {
        if 1 <= i && i < nxm {
            // L2140
            if x[(i - 1) as usize] <= zxget && zxget <= x[(i + 1 - 1) as usize]
            { // L2141
            } else {
                {
                    let o2144_0 = zonfind_db(x, nx, zxget, i); // L2144
                    i = o2144_0;
                }
            }
        } else {
            {
                let o2147_0 = zonfind_db(x, nx, zxget, i); // L2147
                i = o2147_0;
            }
        }
    }
    if iliny == 1 {
        // L2151
        jj = (f64::from(1)
            + f64::from(nym) * (zyget - y[0 as usize])
                / (y[(ny - 1) as usize] - y[0 as usize])) as i32; // L2152
        j = imin(nym, jj); // L2153
        if zyget < y[(j - 1) as usize] {
            // L2154
            j = j - 1; // L2155
        } else if zyget > y[(j + 1 - 1) as usize] {
            // L2156
            j = j + 1; // L2157
        }
    } else {
        if 1 <= j && j < nym {
            // L2160
            if y[(j - 1) as usize] <= zyget && zyget <= y[(j + 1 - 1) as usize]
            { // L2161
            } else {
                {
                    let o2164_0 = zonfind_db(y, ny, zyget, j); // L2164
                    j = o2164_0;
                }
            }
        } else {
            {
                let o2167_0 = zonfind_db(y, ny, zyget, j); // L2167
                j = o2167_0;
            }
        }
    }
    hx = x[(i + 1 - 1) as usize] - x[(i - 1) as usize]; // L2171
    hy = y[(j + 1 - 1) as usize] - y[(j - 1) as usize]; // L2172
    hxi = 1.0e0_f64 / hx; // L2174
    hyi = 1.0e0_f64 / hy; // L2175
    xparam = (zxget - x[(i - 1) as usize]) * hxi; // L2177
    yparam = (zyget - y[(j - 1) as usize]) * hyi; // L2178
    (i, j, xparam, yparam, hx, hxi, hy, hyi, ier) // L2180
}

/// `herm2fcn_db` (`bicub_db.f:2188-2382`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn herm2fcn_db(
    ict: &[i32],
    ivec: i32,
    ivecd: i32,
    fval: &mut [f64],
    ii: &[i32],
    jj: &[i32],
    xparam: &[f64],
    yparam: &[f64],
    hx: &[f64],
    hxi: &[f64],
    hy: &[f64],
    hyi: &[f64],
    fin: &[f64],
    inf2: i32,
    ny: i32,
) {
    let mut sum: f64 = 0.0_f64;
    let mut v: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut xp: f32 = 0.0_f32;
    let mut xpi: f32 = 0.0_f32;
    let mut xp2: f32 = 0.0_f32;
    let mut xpi2: f32 = 0.0_f32;
    let mut ax: f32 = 0.0_f32;
    let mut axbar: f32 = 0.0_f32;
    let mut bx: f32 = 0.0_f32;
    let mut bxbar: f32 = 0.0_f32;
    let mut yp: f32 = 0.0_f32;
    let mut ypi: f32 = 0.0_f32;
    let mut yp2: f32 = 0.0_f32;
    let mut ypi2: f32 = 0.0_f32;
    let mut ay: f32 = 0.0_f32;
    let mut aybar: f32 = 0.0_f32;
    let mut by: f32 = 0.0_f32;
    let mut bybar: f32 = 0.0_f32;
    let mut axp: f32 = 0.0_f32;
    let mut axbarp: f32 = 0.0_f32;
    let mut bxp: f32 = 0.0_f32;
    let mut bxbarp: f32 = 0.0_f32;
    let mut ayp: f32 = 0.0_f32;
    let mut aybarp: f32 = 0.0_f32;
    let mut byp: f32 = 0.0_f32;
    let mut bybarp: f32 = 0.0_f32;
    let mut iadr: i32 = 0;
    let ix_fin = move |a: i32, b: i32, c: i32| {
        (a + (3 - 0 + 1) * (b - 1 + inf2 * (c - 1))) as usize
    };
    let ix_fval = move |a: i32, b: i32| (a - 1 + ivecd * (b - 1)) as usize;
    {
        let (lo2239, hi2239) = (1, ivec); // L2239
        for v_ in lo2239..=hi2239 {
            v = v_;
            i = ii[(v - 1) as usize]; // L2240
            j = jj[(v - 1) as usize]; // L2241
            xp = xparam[(v - 1) as usize] as f32; // L2245
            xpi = (1.0e0_f64 - f64::from(xp)) as f32; // L2246
            xp2 = xp * xp; // L2247
            xpi2 = xpi * xpi; // L2248
            ax = (f64::from(xp2) * (3.0e0_f64 - 2.0e0_f64 * f64::from(xp)))
                as f32; // L2249
            axbar = (1.0e0_f64 - f64::from(ax)) as f32; // L2250
            bx = -(xp2 * xpi); // L2251
            bxbar = xpi2 * xp; // L2252
            yp = yparam[(v - 1) as usize] as f32; // L2256
            ypi = (1.0e0_f64 - f64::from(yp)) as f32; // L2257
            yp2 = yp * yp; // L2258
            ypi2 = ypi * ypi; // L2259
            ay = (f64::from(yp2) * (3.0e0_f64 - 2.0e0_f64 * f64::from(yp)))
                as f32; // L2260
            aybar = (1.0e0_f64 - f64::from(ay)) as f32; // L2261
            by = -(yp2 * ypi); // L2262
            bybar = ypi2 * yp; // L2263
            axp = (6.0e0_f64 * f64::from(xp) * f64::from(xpi)) as f32; // L2267
            axbarp = -axp; // L2268
            bxp = (f64::from(xp) * (3.0e0_f64 * f64::from(xp) - 2.0e0_f64))
                as f32; // L2269
            bxbarp = (f64::from(xpi) * (3.0e0_f64 * f64::from(xpi) - 2.0e0_f64))
                as f32; // L2270
            ayp = (6.0e0_f64 * f64::from(yp) * f64::from(ypi)) as f32; // L2272
            aybarp = -ayp; // L2273
            byp = (f64::from(yp) * (3.0e0_f64 * f64::from(yp) - 2.0e0_f64))
                as f32; // L2274
            bybarp = (f64::from(ypi) * (3.0e0_f64 * f64::from(ypi) - 2.0e0_f64))
                as f32; // L2275
            iadr = 0; // L2277
            if ict[0 as usize] == 1 {
                // L2281
                iadr = iadr + 1; // L2285
                sum = f64::from(axbar)
                    * (f64::from(aybar) * fin[ix_fin(0, i, j)]
                        + f64::from(ay) * fin[ix_fin(0, i, j + 1)])
                    + f64::from(ax)
                        * (f64::from(aybar) * fin[ix_fin(0, i + 1, j)]
                            + f64::from(ay) * fin[ix_fin(0, i + 1, j + 1)]); // L2286
                sum = sum
                    + hx[(v - 1) as usize]
                        * (f64::from(bxbar)
                            * (f64::from(aybar) * fin[ix_fin(1, i, j)]
                                + f64::from(ay) * fin[ix_fin(1, i, j + 1)])
                            + f64::from(bx)
                                * (f64::from(aybar)
                                    * fin[ix_fin(1, i + 1, j)]
                                    + f64::from(ay)
                                        * fin[ix_fin(1, i + 1, j + 1)])); // L2289
                sum = sum
                    + hy[(v - 1) as usize]
                        * (f64::from(axbar)
                            * (f64::from(bybar) * fin[ix_fin(2, i, j)]
                                + f64::from(by) * fin[ix_fin(2, i, j + 1)])
                            + f64::from(ax)
                                * (f64::from(bybar)
                                    * fin[ix_fin(2, i + 1, j)]
                                    + f64::from(by)
                                        * fin[ix_fin(2, i + 1, j + 1)])); // L2293
                sum = sum
                    + hx[(v - 1) as usize]
                        * hy[(v - 1) as usize]
                        * (f64::from(bxbar)
                            * (f64::from(bybar) * fin[ix_fin(3, i, j)]
                                + f64::from(by) * fin[ix_fin(3, i, j + 1)])
                            + f64::from(bx)
                                * (f64::from(bybar)
                                    * fin[ix_fin(3, i + 1, j)]
                                    + f64::from(by)
                                        * fin[ix_fin(3, i + 1, j + 1)])); // L2297
                fval[ix_fval(v, iadr)] = sum; // L2301
            }
            if ict[1 as usize] == 1 {
                // L2304
                iadr = iadr + 1; // L2308
                sum = hxi[(v - 1) as usize]
                    * (f64::from(axbarp)
                        * (f64::from(aybar) * fin[ix_fin(0, i, j)]
                            + f64::from(ay) * fin[ix_fin(0, i, j + 1)])
                        + f64::from(axp)
                            * (f64::from(aybar) * fin[ix_fin(0, i + 1, j)]
                                + f64::from(ay)
                                    * fin[ix_fin(0, i + 1, j + 1)])); // L2310
                sum = sum
                    + f64::from(bxbarp)
                        * (f64::from(aybar) * fin[ix_fin(1, i, j)]
                            + f64::from(ay) * fin[ix_fin(1, i, j + 1)])
                    + f64::from(bxp)
                        * (f64::from(aybar) * fin[ix_fin(1, i + 1, j)]
                            + f64::from(ay) * fin[ix_fin(1, i + 1, j + 1)]); // L2314
                sum = sum
                    + hxi[(v - 1) as usize]
                        * hy[(v - 1) as usize]
                        * (f64::from(axbarp)
                            * (f64::from(bybar) * fin[ix_fin(2, i, j)]
                                + f64::from(by) * fin[ix_fin(2, i, j + 1)])
                            + f64::from(axp)
                                * (f64::from(bybar)
                                    * fin[ix_fin(2, i + 1, j)]
                                    + f64::from(by)
                                        * fin[ix_fin(2, i + 1, j + 1)])); // L2318
                sum = sum
                    + hy[(v - 1) as usize]
                        * (f64::from(bxbarp)
                            * (f64::from(bybar) * fin[ix_fin(3, i, j)]
                                + f64::from(by) * fin[ix_fin(3, i, j + 1)])
                            + f64::from(bxp)
                                * (f64::from(bybar)
                                    * fin[ix_fin(3, i + 1, j)]
                                    + f64::from(by)
                                        * fin[ix_fin(3, i + 1, j + 1)])); // L2322
                fval[ix_fval(v, iadr)] = sum; // L2326
            }
            if ict[2 as usize] == 1 {
                // L2329
                iadr = iadr + 1; // L2333
                sum = hyi[(v - 1) as usize]
                    * (f64::from(axbar)
                        * (f64::from(aybarp) * fin[ix_fin(0, i, j)]
                            + f64::from(ayp) * fin[ix_fin(0, i, j + 1)])
                        + f64::from(ax)
                            * (f64::from(aybarp) * fin[ix_fin(0, i + 1, j)]
                                + f64::from(ayp)
                                    * fin[ix_fin(0, i + 1, j + 1)])); // L2335
                sum = sum
                    + hx[(v - 1) as usize]
                        * hyi[(v - 1) as usize]
                        * (f64::from(bxbar)
                            * (f64::from(aybarp) * fin[ix_fin(1, i, j)]
                                + f64::from(ayp) * fin[ix_fin(1, i, j + 1)])
                            + f64::from(bx)
                                * (f64::from(aybarp)
                                    * fin[ix_fin(1, i + 1, j)]
                                    + f64::from(ayp)
                                        * fin[ix_fin(1, i + 1, j + 1)])); // L2339
                sum = sum
                    + f64::from(axbar)
                        * (f64::from(bybarp) * fin[ix_fin(2, i, j)]
                            + f64::from(byp) * fin[ix_fin(2, i, j + 1)])
                    + f64::from(ax)
                        * (f64::from(bybarp) * fin[ix_fin(2, i + 1, j)]
                            + f64::from(byp) * fin[ix_fin(2, i + 1, j + 1)]); // L2343
                sum = sum
                    + hx[(v - 1) as usize]
                        * (f64::from(bxbar)
                            * (f64::from(bybarp) * fin[ix_fin(3, i, j)]
                                + f64::from(byp) * fin[ix_fin(3, i, j + 1)])
                            + f64::from(bx)
                                * (f64::from(bybarp)
                                    * fin[ix_fin(3, i + 1, j)]
                                    + f64::from(byp)
                                        * fin[ix_fin(3, i + 1, j + 1)])); // L2347
                fval[ix_fval(v, iadr)] = sum; // L2351
            }
            if ict[3 as usize] == 1 {
                // L2354
                iadr = iadr + 1; // L2358
                sum = hxi[(v - 1) as usize]
                    * hyi[(v - 1) as usize]
                    * (f64::from(axbarp)
                        * (f64::from(aybarp) * fin[ix_fin(0, i, j)]
                            + f64::from(ayp) * fin[ix_fin(0, i, j + 1)])
                        + f64::from(axp)
                            * (f64::from(aybarp) * fin[ix_fin(0, i + 1, j)]
                                + f64::from(ayp)
                                    * fin[ix_fin(0, i + 1, j + 1)])); // L2360
                sum = sum
                    + hyi[(v - 1) as usize]
                        * (f64::from(bxbarp)
                            * (f64::from(aybarp) * fin[ix_fin(1, i, j)]
                                + f64::from(ayp) * fin[ix_fin(1, i, j + 1)])
                            + f64::from(bxp)
                                * (f64::from(aybarp)
                                    * fin[ix_fin(1, i + 1, j)]
                                    + f64::from(ayp)
                                        * fin[ix_fin(1, i + 1, j + 1)])); // L2364
                sum = sum
                    + hxi[(v - 1) as usize]
                        * (f64::from(axbarp)
                            * (f64::from(bybarp) * fin[ix_fin(2, i, j)]
                                + f64::from(byp) * fin[ix_fin(2, i, j + 1)])
                            + f64::from(axp)
                                * (f64::from(bybarp)
                                    * fin[ix_fin(2, i + 1, j)]
                                    + f64::from(byp)
                                        * fin[ix_fin(2, i + 1, j + 1)])); // L2368
                sum = sum
                    + f64::from(bxbarp)
                        * (f64::from(bybarp) * fin[ix_fin(3, i, j)]
                            + f64::from(byp) * fin[ix_fin(3, i, j + 1)])
                    + f64::from(bxp)
                        * (f64::from(bybarp) * fin[ix_fin(3, i + 1, j)]
                            + f64::from(byp) * fin[ix_fin(3, i + 1, j + 1)]); // L2372
                fval[ix_fval(v, iadr)] = sum; // L2376
            }
        }
        v = if lo2239 <= hi2239 { hi2239 + 1 } else { lo2239 };
    }
}

/// `do_mkbicub_db` (`bicub_db.f:2620-2916`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn do_mkbicub_db(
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
    let mut ierx: i32 = 0;
    let mut iery: i32 = 0;
    let mut fwk: Vec<f64> = Vec::new();
    let mut zbcmin: f64 = 0.0_f64;
    let mut zbcmax: f64 = 0.0_f64;
    let mut ix: i32 = 0;
    let mut iy: i32 = 0;
    let mut ibcmin: i32 = 0;
    let mut ibcmax: i32 = 0;
    let mut fcorr: Vec<f64> = Vec::new();
    let mut iflg2: i32 = 0;
    let mut zdiff = [0.0_f64; 2];
    let mut hy: f64 = 0.0_f64;
    let mut ilinx: i32 = 0;
    let mut iliny: i32 = 0;
    let mut ier: i32 = 0;
    let ix_f = move |a: i32, b: i32, c: i32| {
        (a - 1 + 4 * (b - 1 + nf2 * (c - 1))) as usize
    };
    iflg2 = 0; // L2747
    if ibcymin != -1 {
        // L2748
        if ibcymin == 1 || ibcymin == 2 {
            // L2749
            {
                let (lo2750, hi2750) = (1, nx); // L2750
                for ix_ in lo2750..=hi2750 {
                    ix = ix_;
                    if bcymin[(ix - 1) as usize] != 0.0e0_f64 {
                        // L2751
                        iflg2 = 1; // L2751
                    }
                }
                ix = if lo2750 <= hi2750 { hi2750 + 1 } else { lo2750 };
            }
        }
        if ibcymax == 1 || ibcymax == 2 {
            // L2754
            {
                let (lo2755, hi2755) = (1, nx); // L2755
                for ix_ in lo2755..=hi2755 {
                    ix = ix_;
                    if bcymax[(ix - 1) as usize] != 0.0e0_f64 {
                        // L2756
                        iflg2 = 1; // L2756
                    }
                }
                ix = if lo2755 <= hi2755 { hi2755 + 1 } else { lo2755 };
            }
        }
    }
    ier = 0; // L2763
    {
        let o2765_0 = ibc_ck_db(ibcxmin, "bcspline", "xmin", -1, 7, ier); // L2765
        ier = o2765_0;
    }
    if ibcxmin >= 0 {
        // L2766
        {
            let o2766_0 = ibc_ck_db(ibcxmax, "bcspline", "xmax", 0, 7, ier); // L2766
            ier = o2766_0;
        }
    }
    {
        let o2767_0 = ibc_ck_db(ibcymin, "bcspline", "ymin", -1, 7, ier); // L2767
        ier = o2767_0;
    }
    if ibcymin >= 0 {
        // L2768
        {
            let o2768_0 = ibc_ck_db(ibcymax, "bcspline", "ymax", 0, 7, ier); // L2768
            ier = o2768_0;
        }
    }
    {
        let (o2772_0, o2772_1) = splinck_db(x, nx, 1.0e-3_f64); // L2772
        ilinx = o2772_0;
        ierx = o2772_1;
    }
    if ierx != 0 {
        // L2773
        ier = 2; // L2773
    }
    {
        let (o2781_0, o2781_1) = splinck_db(y, ny, 1.0e-3_f64); // L2781
        iliny = o2781_0;
        iery = o2781_1;
    }
    if iery != 0 {
        // L2782
        ier = 3; // L2782
    }
    if ier != 0 {
        // L2788
        return (ilinx, iliny, ier); // L2788
    }
    fwk = vec![0.0_f64; (2) as usize * (imax(nx, ny)) as usize]; // L2791
    let ix_fwk = move |a: i32, b: i32| (a - 1 + 2 * (b - 1)) as usize;
    zbcmin = f64::from(0); // L2795
    zbcmax = f64::from(0); // L2796
    {
        let (lo2797, hi2797) = (1, ny); // L2797
        for iy_ in lo2797..=hi2797 {
            iy = iy_;
            for s0 in 0..nx {
                fwk[ix_fwk(1, 1 + s0)] = f1[ix_f(1, 1 + s0, iy)]; // L2798
            }
            if ibcxmin == 1 || ibcxmin == 2 {
                // L2799
                zbcmin = bcxmin[(iy - 1) as usize]; // L2799
            }
            if ibcxmax == 1 || ibcxmax == 2 {
                // L2800
                zbcmax = bcxmax[(iy - 1) as usize]; // L2800
            }
            {
                let (o2801_0, o2801_1) = mkspline_db(
                    x, nx, &mut fwk, ibcxmin, zbcmin, ibcxmax, zbcmax,
                ); // L2801
                ilinx = o2801_0;
                ier = o2801_1;
            }
            if ier != 0 {
                // L2802
                // deallocate(fwk)  // L2803
                return (ilinx, iliny, ier); // L2804
            }
            for s0 in 0..nx {
                f1[ix_f(2, 1 + s0, iy)] = fwk[ix_fwk(2, 1 + s0)]; // L2806
            }
        }
        iy = if lo2797 <= hi2797 { hi2797 + 1 } else { lo2797 };
    }
    zbcmin = f64::from(0); // L2812
    zbcmax = f64::from(0); // L2813
    ibcmin = ibcymin; // L2814
    ibcmax = ibcymax; // L2815
    {
        let (lo2816, hi2816) = (1, nx); // L2816
        for ix_ in lo2816..=hi2816 {
            ix = ix_;
            for s0 in 0..ny {
                fwk[ix_fwk(1, 1 + s0)] = f1[ix_f(1, ix, 1 + s0)]; // L2817
            }
            if iflg2 == 1 {
                // L2818
                if ibcymin == 1 || ibcymin == 2 {
                    // L2819
                    ibcmin = 0; // L2819
                }
                if ibcymax == 1 || ibcymax == 2 {
                    // L2820
                    ibcmax = 0; // L2820
                }
            }
            {
                let (o2822_0, o2822_1) = mkspline_db(
                    y, ny, &mut fwk, ibcmin, zbcmin, ibcmax, zbcmax,
                ); // L2822
                iliny = o2822_0;
                ier = o2822_1;
            }
            if ier != 0 {
                // L2823
                // deallocate(fwk)  // L2824
                return (ilinx, iliny, ier); // L2825
            }
            for s0 in 0..ny {
                f1[ix_f(3, ix, 1 + s0)] = fwk[ix_fwk(2, 1 + s0)]; // L2827
            }
        }
        ix = if lo2816 <= hi2816 { hi2816 + 1 } else { lo2816 };
    }
    zbcmin = f64::from(0); // L2833
    zbcmax = f64::from(0); // L2834
    ibcmin = ibcymin; // L2835
    ibcmax = ibcymax; // L2836
    {
        let (lo2837, hi2837) = (1, nx); // L2837
        for ix_ in lo2837..=hi2837 {
            ix = ix_;
            for s0 in 0..ny {
                fwk[ix_fwk(1, 1 + s0)] = f1[ix_f(2, ix, 1 + s0)]; // L2838
            }
            if iflg2 == 1 {
                // L2839
                if ibcymin == 1 || ibcymin == 2 {
                    // L2840
                    ibcmin = 0; // L2840
                }
                if ibcymax == 1 || ibcymax == 2 {
                    // L2841
                    ibcmax = 0; // L2841
                }
            }
            {
                let (o2843_0, o2843_1) = mkspline_db(
                    y, ny, &mut fwk, ibcmin, zbcmin, ibcmax, zbcmax,
                ); // L2843
                iliny = o2843_0;
                ier = o2843_1;
            }
            if ier != 0 {
                // L2845
                // deallocate(fwk)  // L2846
                return (ilinx, iliny, ier); // L2847
            }
            for s0 in 0..ny {
                f1[ix_f(4, ix, 1 + s0)] = fwk[ix_fwk(2, 1 + s0)]; // L2849
            }
        }
        ix = if lo2837 <= hi2837 { hi2837 + 1 } else { lo2837 };
    }
    if iflg2 == 1 {
        // L2852
        fcorr = vec![0.0_f64; (2) as usize * (nx) as usize * (ny) as usize]; // L2853
        let ix_fcorr = move |a: i32, b: i32, c: i32| {
            (a - 1 + 2 * (b - 1 + nx * (c - 1))) as usize
        };
        {
            let (lo2857, hi2857) = (1, nx); // L2857
            for ix_ in lo2857..=hi2857 {
                ix = ix_;
                zdiff[0 as usize] = 0.0e0_f64; // L2861
                if ibcymin == 1 {
                    // L2862
                    hy = y[1 as usize] - y[0 as usize]; // L2863
                    zdiff[0 as usize] =
                        (f1[ix_f(1, ix, 2)] - f1[ix_f(1, ix, 1)]) / hy
                            + hy * (-(f64::from(2) * f1[ix_f(3, ix, 1)])
                                - f1[ix_f(3, ix, 2)])
                                / f64::from(6); // L2864
                    zdiff[0 as usize] =
                        bcymin[(ix - 1) as usize] - zdiff[0 as usize]; // L2866
                } else if ibcymin == 2 {
                    // L2867
                    zdiff[0 as usize] =
                        bcymin[(ix - 1) as usize] - f1[ix_f(3, ix, 1)]; // L2868
                }
                zdiff[1 as usize] = 0.0e0_f64; // L2871
                if ibcymax == 1 {
                    // L2872
                    hy = y[(ny - 1) as usize] - y[(ny - 1 - 1) as usize]; // L2873
                    zdiff[1 as usize] =
                        (f1[ix_f(1, ix, ny)] - f1[ix_f(1, ix, ny - 1)]) / hy
                            + hy * (f64::from(2) * f1[ix_f(3, ix, ny)]
                                + f1[ix_f(3, ix, ny - 1)])
                                / f64::from(6); // L2874
                    zdiff[1 as usize] =
                        bcymax[(ix - 1) as usize] - zdiff[1 as usize]; // L2876
                } else if ibcymax == 2 {
                    // L2877
                    zdiff[1 as usize] =
                        bcymax[(ix - 1) as usize] - f1[ix_f(3, ix, ny)]; // L2878
                }
                for s0 in 0..ny {
                    fwk[ix_fwk(1, 1 + s0)] = 0.0e0_f64; // L2881
                }
                {
                    let (o2882_0, o2882_1) = mkspline_db(
                        y,
                        ny,
                        &mut fwk,
                        ibcymin,
                        zdiff[0 as usize],
                        ibcymax,
                        zdiff[1 as usize],
                    ); // L2882
                    iliny = o2882_0;
                    ier = o2882_1;
                }
                if ier != 0 {
                    // L2884
                    // deallocate(fwk,fcorr)  // L2885
                    return (ilinx, iliny, ier); // L2886
                }
                for s0 in 0..ny {
                    fcorr[ix_fcorr(1, ix, 1 + s0)] = fwk[ix_fwk(2, 1 + s0)]; // L2888
                }
            }
            ix = if lo2857 <= hi2857 { hi2857 + 1 } else { lo2857 };
        }
        zbcmin = f64::from(0); // L2891
        zbcmax = f64::from(0); // L2892
        {
            let (lo2893, hi2893) = (1, ny); // L2893
            for iy_ in lo2893..=hi2893 {
                iy = iy_;
                for s0 in 0..nx {
                    fwk[ix_fwk(1, 1 + s0)] = fcorr[ix_fcorr(1, 1 + s0, iy)]; // L2894
                }
                {
                    let (o2895_0, o2895_1) = mkspline_db(
                        x, nx, &mut fwk, ibcxmin, zbcmin, ibcxmax, zbcmax,
                    ); // L2895
                    ilinx = o2895_0;
                    ier = o2895_1;
                }
                if ier != 0 {
                    // L2896
                    // deallocate(fwk,fcorr)  // L2897
                    return (ilinx, iliny, ier); // L2898
                }
                for s0 in 0..nx {
                    fcorr[ix_fcorr(2, 1 + s0, iy)] = fwk[ix_fwk(2, 1 + s0)]; // L2900
                }
            }
            iy = if lo2893 <= hi2893 { hi2893 + 1 } else { lo2893 };
        }
        for s0 in 0..2 {
            for s1 in 0..nx {
                for s2 in 0..ny {
                    f1[ix_f(3 + s0, 1 + s1, 1 + s2)] = f1
                        [ix_f(3 + s0, 1 + s1, 1 + s2)]
                        + fcorr[ix_fcorr(1 + s0, 1 + s1, 1 + s2)]; // L2903
                }
            }
        }
        // deallocate(fcorr)  // L2905
    }
    // deallocate(fwk)  // L2910
    (ilinx, iliny, ier) // L2915
}

/// `herm2fcn_mesa_db` (`bicub_db.f:2389-2590`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn herm2fcn_mesa_db(
    ict: &[i32],
    ivec: i32,
    ivecd: i32,
    fval: &mut [f64],
    ii: &[i32],
    jj: &[i32],
    xparam: &[f64],
    yparam: &[f64],
    hx: &[f64],
    hxi: &[f64],
    hy: &[f64],
    hyi: &[f64],
    f1: &[f64],
    inf2: i32,
    ny: i32,
) {
    let mut sum: f64 = 0.0_f64;
    let mut v: i32 = 0;
    let mut iadr: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut xp: f64 = 0.0_f64;
    let mut yp: f64 = 0.0_f64;
    let mut xpi: f64 = 0.0_f64;
    let mut ypi: f64 = 0.0_f64;
    let mut xp2: f64 = 0.0_f64;
    let mut yp2: f64 = 0.0_f64;
    let mut xpi2: f64 = 0.0_f64;
    let mut ypi2: f64 = 0.0_f64;
    let mut ax: f64 = 0.0_f64;
    let mut bx: f64 = 0.0_f64;
    let mut axbar: f64 = 0.0_f64;
    let mut bxbar: f64 = 0.0_f64;
    let mut ay: f64 = 0.0_f64;
    let mut by: f64 = 0.0_f64;
    let mut aybar: f64 = 0.0_f64;
    let mut bybar: f64 = 0.0_f64;
    let mut axp: f64 = 0.0_f64;
    let mut axbarp: f64 = 0.0_f64;
    let mut bxp: f64 = 0.0_f64;
    let mut bxbarp: f64 = 0.0_f64;
    let mut ayp: f64 = 0.0_f64;
    let mut aybarp: f64 = 0.0_f64;
    let mut bybarp: f64 = 0.0_f64;
    let mut byp: f64 = 0.0_f64;
    let ix_fval = move |a: i32, b: i32| (a - 1 + ivecd * (b - 1)) as usize;
    let ix_fin = move |a: i32, b: i32, c: i32| {
        (a + (3 - 0 + 1) * (b - 1 + inf2 * (c - 1))) as usize
    };
    {
        let (lo2447, hi2447) = (1, ivec); // L2447
        for v_ in lo2447..=hi2447 {
            v = v_;
            i = ii[(v - 1) as usize]; // L2448
            j = jj[(v - 1) as usize]; // L2449
            xp = xparam[(v - 1) as usize]; // L2453
            xpi = 1.0e0_f64 - xp; // L2454
            xp2 = xp * xp; // L2455
            xpi2 = xpi * xpi; // L2456
            ax = xp2 * (3.0e0_f64 - 2.0e0_f64 * xp); // L2457
            axbar = 1.0e0_f64 - ax; // L2458
            bx = -(xp2 * xpi); // L2459
            bxbar = xpi2 * xp; // L2460
            yp = yparam[(v - 1) as usize]; // L2464
            ypi = 1.0e0_f64 - yp; // L2465
            yp2 = yp * yp; // L2466
            ypi2 = ypi * ypi; // L2467
            ay = yp2 * (3.0e0_f64 - 2.0e0_f64 * yp); // L2468
            aybar = 1.0e0_f64 - ay; // L2469
            by = -(yp2 * ypi); // L2470
            bybar = ypi2 * yp; // L2471
            axp = 6.0e0_f64 * xp * xpi; // L2475
            axbarp = -axp; // L2476
            bxp = xp * (3.0e0_f64 * xp - 2.0e0_f64); // L2477
            bxbarp = xpi * (3.0e0_f64 * xpi - 2.0e0_f64); // L2478
            ayp = 6.0e0_f64 * yp * ypi; // L2480
            aybarp = -ayp; // L2481
            byp = yp * (3.0e0_f64 * yp - 2.0e0_f64); // L2482
            bybarp = ypi * (3.0e0_f64 * ypi - 2.0e0_f64); // L2483
            iadr = 0; // L2485
            if ict[0 as usize] == 1 {
                // L2489
                iadr = iadr + 1; // L2493
                sum = axbar
                    * (aybar * f1[ix_fin(0, i, j)]
                        + ay * f1[ix_fin(0, i, j + 1)])
                    + ax * (aybar * f1[ix_fin(0, i + 1, j)]
                        + ay * f1[ix_fin(0, i + 1, j + 1)]); // L2494
                sum = sum
                    + hx[(v - 1) as usize]
                        * (bxbar
                            * (aybar * f1[ix_fin(1, i, j)]
                                + ay * f1[ix_fin(1, i, j + 1)])
                            + bx * (aybar * f1[ix_fin(1, i + 1, j)]
                                + ay * f1[ix_fin(1, i + 1, j + 1)])); // L2497
                sum = sum
                    + hy[(v - 1) as usize]
                        * (axbar
                            * (bybar * f1[ix_fin(2, i, j)]
                                + by * f1[ix_fin(2, i, j + 1)])
                            + ax * (bybar * f1[ix_fin(2, i + 1, j)]
                                + by * f1[ix_fin(2, i + 1, j + 1)])); // L2501
                sum = sum
                    + hx[(v - 1) as usize]
                        * hy[(v - 1) as usize]
                        * (bxbar
                            * (bybar * f1[ix_fin(3, i, j)]
                                + by * f1[ix_fin(3, i, j + 1)])
                            + bx * (bybar * f1[ix_fin(3, i + 1, j)]
                                + by * f1[ix_fin(3, i + 1, j + 1)])); // L2505
                fval[ix_fval(v, iadr)] = sum; // L2509
            }
            if ict[1 as usize] == 1 {
                // L2512
                iadr = iadr + 1; // L2516
                sum = hxi[(v - 1) as usize]
                    * (axbarp
                        * (aybar * f1[ix_fin(0, i, j)]
                            + ay * f1[ix_fin(0, i, j + 1)])
                        + axp
                            * (aybar * f1[ix_fin(0, i + 1, j)]
                                + ay * f1[ix_fin(0, i + 1, j + 1)])); // L2518
                sum = sum
                    + bxbarp
                        * (aybar * f1[ix_fin(1, i, j)]
                            + ay * f1[ix_fin(1, i, j + 1)])
                    + bxp
                        * (aybar * f1[ix_fin(1, i + 1, j)]
                            + ay * f1[ix_fin(1, i + 1, j + 1)]); // L2522
                sum = sum
                    + hxi[(v - 1) as usize]
                        * hy[(v - 1) as usize]
                        * (axbarp
                            * (bybar * f1[ix_fin(2, i, j)]
                                + by * f1[ix_fin(2, i, j + 1)])
                            + axp
                                * (bybar * f1[ix_fin(2, i + 1, j)]
                                    + by * f1[ix_fin(2, i + 1, j + 1)])); // L2526
                sum = sum
                    + hy[(v - 1) as usize]
                        * (bxbarp
                            * (bybar * f1[ix_fin(3, i, j)]
                                + by * f1[ix_fin(3, i, j + 1)])
                            + bxp
                                * (bybar * f1[ix_fin(3, i + 1, j)]
                                    + by * f1[ix_fin(3, i + 1, j + 1)])); // L2530
                fval[ix_fval(v, iadr)] = sum; // L2534
            }
            if ict[2 as usize] == 1 {
                // L2537
                iadr = iadr + 1; // L2541
                sum = hyi[(v - 1) as usize]
                    * (axbar
                        * (aybarp * f1[ix_fin(0, i, j)]
                            + ayp * f1[ix_fin(0, i, j + 1)])
                        + ax * (aybarp * f1[ix_fin(0, i + 1, j)]
                            + ayp * f1[ix_fin(0, i + 1, j + 1)])); // L2543
                sum = sum
                    + hx[(v - 1) as usize]
                        * hyi[(v - 1) as usize]
                        * (bxbar
                            * (aybarp * f1[ix_fin(1, i, j)]
                                + ayp * f1[ix_fin(1, i, j + 1)])
                            + bx * (aybarp * f1[ix_fin(1, i + 1, j)]
                                + ayp * f1[ix_fin(1, i + 1, j + 1)])); // L2547
                sum = sum
                    + axbar
                        * (bybarp * f1[ix_fin(2, i, j)]
                            + byp * f1[ix_fin(2, i, j + 1)])
                    + ax * (bybarp * f1[ix_fin(2, i + 1, j)]
                        + byp * f1[ix_fin(2, i + 1, j + 1)]); // L2551
                sum = sum
                    + hx[(v - 1) as usize]
                        * (bxbar
                            * (bybarp * f1[ix_fin(3, i, j)]
                                + byp * f1[ix_fin(3, i, j + 1)])
                            + bx * (bybarp * f1[ix_fin(3, i + 1, j)]
                                + byp * f1[ix_fin(3, i + 1, j + 1)])); // L2555
                fval[ix_fval(v, iadr)] = sum; // L2559
            }
            if ict[3 as usize] == 1 {
                // L2562
                iadr = iadr + 1; // L2566
                sum = hxi[(v - 1) as usize]
                    * hyi[(v - 1) as usize]
                    * (axbarp
                        * (aybarp * f1[ix_fin(0, i, j)]
                            + ayp * f1[ix_fin(0, i, j + 1)])
                        + axp
                            * (aybarp * f1[ix_fin(0, i + 1, j)]
                                + ayp * f1[ix_fin(0, i + 1, j + 1)])); // L2568
                sum = sum
                    + hyi[(v - 1) as usize]
                        * (bxbarp
                            * (aybarp * f1[ix_fin(1, i, j)]
                                + ayp * f1[ix_fin(1, i, j + 1)])
                            + bxp
                                * (aybarp * f1[ix_fin(1, i + 1, j)]
                                    + ayp * f1[ix_fin(1, i + 1, j + 1)])); // L2572
                sum = sum
                    + hxi[(v - 1) as usize]
                        * (axbarp
                            * (bybarp * f1[ix_fin(2, i, j)]
                                + byp * f1[ix_fin(2, i, j + 1)])
                            + axp
                                * (bybarp * f1[ix_fin(2, i + 1, j)]
                                    + byp * f1[ix_fin(2, i + 1, j + 1)])); // L2576
                sum = sum
                    + bxbarp
                        * (bybarp * f1[ix_fin(3, i, j)]
                            + byp * f1[ix_fin(3, i, j + 1)])
                    + bxp
                        * (bybarp * f1[ix_fin(3, i + 1, j)]
                            + byp * f1[ix_fin(3, i + 1, j + 1)]); // L2580
                fval[ix_fval(v, iadr)] = sum; // L2584
            }
        }
        v = if lo2447 <= hi2447 { hi2447 + 1 } else { lo2447 };
    }
}

/// `bcspline_db` (`bicub_db.f:660-1068`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn bcspline_db(
    x: &[f64],
    inx: i32,
    th: &[f64],
    inth: i32,
    fspl: &mut [f64],
    inf3: i32,
    ibcxmin: i32,
    bcxmin: &[f64],
    ibcxmax: i32,
    bcxmax: &[f64],
    ibcthmin: i32,
    bcthmin: &[f64],
    ibcthmax: i32,
    bcthmax: &[f64],
    wk: &mut [f64],
    nwk: i32,
) -> (i32, i32, i32) {
    let mut iselect1 = [0; 10];
    let mut iselect2 = [0; 10];
    let mut iflg2: i32 = 0;
    let mut ix: i32 = 0;
    let mut itest: i32 = 0;
    let mut ierx: i32 = 0;
    let mut inxo: i32 = 0;
    let mut ith: i32 = 0;
    let mut jth: i32 = 0;
    let mut ii: i32 = 0;
    let mut iadr: i32 = 0;
    let mut ia5w: i32 = 0;
    let mut iaspl: i32 = 0;
    let mut ierth: i32 = 0;
    let mut intho: i32 = 0;
    let mut ic: i32 = 0;
    let mut ibcthmina: i32 = 0;
    let mut ibcthmaxa: i32 = 0;
    let mut iasc: i32 = 0;
    let mut iinc: i32 = 0;
    let mut iawk: i32 = 0;
    let mut jx: i32 = 0;
    let mut xo2: f64 = 0.0_f64;
    let mut xo6: f64 = 0.0_f64;
    let mut zcur: f64 = 0.0_f64;
    let mut zdiff1: f64 = 0.0_f64;
    let mut zhxn: f64 = 0.0_f64;
    let mut zhth: f64 = 0.0_f64;
    let mut zdiff2: f64 = 0.0_f64;
    let mut fval = [0.0_f64; 6];
    let mut ilinx: i32 = 0;
    let mut ilinth: i32 = 0;
    let mut ier: i32 = 0;
    let ix_fspl = move |a: i32, b: i32, c: i32, d: i32| {
        (a - 1 + 4 * (b - 1 + 4 * (c - 1 + inf3 * (d - 1)))) as usize
    };
    iflg2 = 0; // L756
    if ibcthmin != -1 {
        // L757
        if ibcthmin == 1 || ibcthmin == 2 {
            // L758
            {
                let (lo759, hi759) = (1, inx); // L759
                for ix_ in lo759..=hi759 {
                    ix = ix_;
                    if bcthmin[(ix - 1) as usize] != 0.0e0_f64 {
                        // L760
                        iflg2 = 1; // L760
                    }
                }
                ix = if lo759 <= hi759 { hi759 + 1 } else { lo759 };
            }
        }
        if ibcthmax == 1 || ibcthmax == 2 {
            // L763
            {
                let (lo764, hi764) = (1, inx); // L764
                for ix_ in lo764..=hi764 {
                    ix = ix_;
                    if bcthmax[(ix - 1) as usize] != 0.0e0_f64 {
                        // L765
                        iflg2 = 1; // L765
                    }
                }
                ix = if lo764 <= hi764 { hi764 + 1 } else { lo764 };
            }
        }
    }
    ier = 0; // L770
    itest = 5 * imax(inx, inth); // L771
    if iflg2 == 1 {
        // L772
        itest = itest + 4 * inx * inth; // L773
    }
    if nwk < itest {
        // L776
        // terminal output omitted: write(6,9901) nwk,itest  // L777
        ier = 1; // L782
    }
    if inx < 4 {
        // L784
        // terminal output omitted: write(6,'('' ?bcspline:  at least 4 x points required.'')')  // L785
        ier = 1; // L786
    }
    if inth < 4 {
        // L788
        // terminal output omitted: write(6,'('' ?bcspline:  need at least 4 theta points.'')')  // L789
        ier = 1; // L790
    }
    {
        let o793_0 = ibc_ck_db(ibcxmin, "bcspline", "xmin", -1, 7, ier); // L793
        ier = o793_0;
    }
    if ibcxmin >= 0 {
        // L794
        {
            let o794_0 = ibc_ck_db(ibcxmax, "bcspline", "xmax", 0, 7, ier); // L794
            ier = o794_0;
        }
    }
    {
        let o795_0 = ibc_ck_db(ibcthmin, "bcspline", "thmin", -1, 7, ier); // L795
        ier = o795_0;
    }
    if ibcthmin >= 0 {
        // L796
        {
            let o796_0 = ibc_ck_db(ibcthmax, "bcspline", "thmax", 0, 7, ier); // L796
            ier = o796_0;
        }
    }
    {
        let (o800_0, o800_1) = splinck_db(x, inx, 1.0e-3_f64); // L800
        ilinx = o800_0;
        ierx = o800_1;
    }
    if ierx != 0 {
        // L801
        ier = 2; // L801
    }
    if ier == 2 { // L803
         // terminal output omitted: write(6,'('' ?bcspline:  x axis not strict ascending'')')  // L804
    }
    {
        let (o809_0, o809_1) = splinck_db(th, inth, 1.0e-3_f64); // L809
        ilinth = o809_0;
        ierth = o809_1;
    }
    if ierth != 0 {
        // L810
        ier = 3; // L810
    }
    if ier != 0 {
        // L816
        return (ilinx, ilinth, ier); // L816
    }
    xo2 = 0.5e0_f64; // L820
    xo6 = 1.0e0_f64 / 6.0e0_f64; // L821
    inxo = 4 * (inx - 1); // L825
    {
        let (lo826, hi826) = (1, inth); // L826
        for ith_ in lo826..=hi826 {
            ith = ith_;
            {
                let (lo830, hi830) = (1, inx); // L830
                for ix_ in lo830..=hi830 {
                    ix = ix_;
                    wk[(4 * (ix - 1) + 1 - 1) as usize] =
                        fspl[ix_fspl(1, 1, ix, ith)]; // L831
                }
                ix = if lo830 <= hi830 { hi830 + 1 } else { lo830 };
            }
            if ibcxmin == 1 {
                // L834
                wk[1 as usize] = bcxmin[(ith - 1) as usize]; // L835
            } else if ibcxmin == 2 {
                // L836
                wk[2 as usize] = bcxmin[(ith - 1) as usize]; // L837
            }
            if ibcxmax == 1 {
                // L840
                wk[(inxo + 2 - 1) as usize] = bcxmax[(ith - 1) as usize]; // L841
            } else if ibcxmax == 2 {
                // L842
                wk[(inxo + 3 - 1) as usize] = bcxmax[(ith - 1) as usize]; // L843
            }
            {
                let (lo_s848, hi_s848) =
                    wk.split_at_mut((4 * inx + 1 - 1) as usize);
                v_spline_db(
                    ibcxmin,
                    ibcxmax,
                    inx,
                    x,
                    &mut lo_s848[(0) as usize..],
                    &mut hi_s848[..],
                ); // L848
            }
            {
                let (lo852, hi852) = (1, inx); // L852
                for ix_ in lo852..=hi852 {
                    ix = ix_;
                    fspl[ix_fspl(2, 1, ix, ith)] =
                        wk[(4 * (ix - 1) + 2 - 1) as usize]; // L853
                    fspl[ix_fspl(3, 1, ix, ith)] =
                        wk[(4 * (ix - 1) + 3 - 1) as usize] * xo2; // L854
                    fspl[ix_fspl(4, 1, ix, ith)] =
                        wk[(4 * (ix - 1) + 4 - 1) as usize] * xo6; // L855
                }
                ix = if lo852 <= hi852 { hi852 + 1 } else { lo852 };
            }
        }
        ith = if lo826 <= hi826 { hi826 + 1 } else { lo826 };
    }
    intho = 4 * (inth - 1); // L864
    {
        let (lo865, hi865) = (1, inx); // L865
        for ix_ in lo865..=hi865 {
            ix = ix_;
            {
                let (lo869, hi869) = (1, 4); // L869
                for ic_ in lo869..=hi869 {
                    ic = ic_;
                    {
                        let (lo873, hi873) = (1, inth); // L873
                        for ith_ in lo873..=hi873 {
                            ith = ith_;
                            wk[(4 * (ith - 1) + 1 - 1) as usize] =
                                fspl[ix_fspl(ic, 1, ix, ith)]; // L874
                        }
                        ith = if lo873 <= hi873 { hi873 + 1 } else { lo873 };
                    }
                    wk[1 as usize] = 0.0e0_f64; // L880
                    wk[2 as usize] = 0.0e0_f64; // L881
                    wk[(intho + 2 - 1) as usize] = 0.0e0_f64; // L882
                    wk[(intho + 3 - 1) as usize] = 0.0e0_f64; // L883
                    ibcthmina = ibcthmin; // L885
                    ibcthmaxa = ibcthmax; // L886
                    if iflg2 == 1 {
                        // L887
                        if ibcthmin == 1 || ibcthmin == 2 {
                            // L888
                            ibcthmina = 0; // L888
                        }
                        if ibcthmax == 1 || ibcthmax == 2 {
                            // L889
                            ibcthmaxa = 0; // L889
                        }
                    }
                    {
                        let (lo_s892, hi_s892) =
                            wk.split_at_mut((4 * inth + 1 - 1) as usize);
                        v_spline_db(
                            ibcthmina,
                            ibcthmaxa,
                            inth,
                            th,
                            &mut lo_s892[(0) as usize..],
                            &mut hi_s892[..],
                        ); // L892
                    }
                    {
                        let (lo896, hi896) = (1, inth); // L896
                        for ith_ in lo896..=hi896 {
                            ith = ith_;
                            fspl[ix_fspl(ic, 2, ix, ith)] =
                                wk[(4 * (ith - 1) + 2 - 1) as usize]; // L897
                            fspl[ix_fspl(ic, 3, ix, ith)] =
                                wk[(4 * (ith - 1) + 3 - 1) as usize] * xo2; // L898
                            fspl[ix_fspl(ic, 4, ix, ith)] =
                                wk[(4 * (ith - 1) + 4 - 1) as usize] * xo6; // L899
                        }
                        ith = if lo896 <= hi896 { hi896 + 1 } else { lo896 };
                    }
                }
                ic = if lo869 <= hi869 { hi869 + 1 } else { lo869 };
            }
        }
        ix = if lo865 <= hi865 { hi865 + 1 } else { lo865 };
    }
    if iflg2 == 1 {
        // L908
        iasc = 1; // L910
        iinc = 4 * inth; // L911
        iawk = iasc + 4 * inth * inx; // L912
        zhxn = x[(inx - 1) as usize] - x[(inx - 1 - 1) as usize]; // L916
        jx = inx - 1; // L917
        zhth = th[(inth - 1) as usize] - th[(inth - 1 - 1) as usize]; // L918
        jth = inth - 1; // L919
        {
            let (lo921, hi921) = (1, 10); // L921
            for ii_ in lo921..=hi921 {
                ii = ii_;
                iselect1[(ii - 1) as usize] = 0; // L922
                iselect2[(ii - 1) as usize] = 0; // L923
            }
            ii = if lo921 <= hi921 { hi921 + 1 } else { lo921 };
        }
        if ibcthmin == 1 {
            // L925
            iselect1[2 as usize] = 1; // L925
        }
        if ibcthmin == 2 {
            // L926
            iselect1[4 as usize] = 1; // L926
        }
        if ibcthmax == 1 {
            // L927
            iselect2[2 as usize] = 1; // L927
        }
        if ibcthmax == 2 {
            // L928
            iselect2[4 as usize] = 1; // L928
        }
        {
            let (lo932, hi932) = (1, inx); // L932
            for ix_ in lo932..=hi932 {
                ix = ix_;
                if ibcthmin == 1 {
                    // L936
                    if ix < inx {
                        // L937
                        zcur = fspl[ix_fspl(1, 2, ix, 1)]; // L938
                    } else {
                        zcur = fspl[ix_fspl(1, 2, jx, 1)]
                            + zhxn
                                * (fspl[ix_fspl(2, 2, jx, 1)]
                                    + zhxn
                                        * (fspl[ix_fspl(3, 2, jx, 1)]
                                            + zhxn
                                                * fspl[ix_fspl(4, 2, jx, 1)])); // L940
                    }
                    zdiff1 = bcthmin[(ix - 1) as usize] - zcur; // L943
                } else if ibcthmin == 2 {
                    // L944
                    if ix < inx {
                        // L945
                        zcur = 2.0e0_f64 * fspl[ix_fspl(1, 3, ix, 1)]; // L946
                    } else {
                        zcur = 2.0e0_f64
                            * (fspl[ix_fspl(1, 3, jx, 1)]
                                + zhxn
                                    * (fspl[ix_fspl(2, 3, jx, 1)]
                                        + zhxn
                                            * (fspl[ix_fspl(3, 3, jx, 1)]
                                                + zhxn
                                                    * fspl[ix_fspl(
                                                        4, 3, jx, 1,
                                                    )]))); // L948
                    }
                    zdiff1 = bcthmin[(ix - 1) as usize] - zcur; // L951
                } else {
                    zdiff1 = 0.0e0_f64; // L953
                }
                if ibcthmax == 1 {
                    // L958
                    if ix < inx {
                        // L959
                        zcur = fspl[ix_fspl(1, 2, ix, jth)]
                            + zhth
                                * (2.0e0_f64 * fspl[ix_fspl(1, 3, ix, jth)]
                                    + zhth
                                        * 3.0e0_f64
                                        * fspl[ix_fspl(1, 4, ix, jth)]); // L961
                    } else {
                        {
                            let o964_0 = bcspeval_db(
                                x[(inx - 1) as usize],
                                th[(inth - 1) as usize],
                                &iselect2,
                                &mut fval,
                                x,
                                inx,
                                th,
                                inth,
                                ilinx,
                                ilinth,
                                fspl,
                                inf3,
                            ); // L964
                            ier = o964_0;
                        }
                        zcur = fval[0 as usize]; // L966
                        if ier != 0 {
                            // L967
                            return (ilinx, ilinth, ier); // L967
                        }
                    }
                    zdiff2 = bcthmax[(ix - 1) as usize] - zcur; // L969
                } else if ibcthmax == 2 {
                    // L970
                    if ix < inx {
                        // L971
                        zcur = 2.0e0_f64 * fspl[ix_fspl(1, 3, ix, jth)]
                            + 6.0e0_f64 * zhth * fspl[ix_fspl(1, 4, ix, jth)]; // L973
                    } else {
                        {
                            let o976_0 = bcspeval_db(
                                x[(inx - 1) as usize],
                                th[(inth - 1) as usize],
                                &iselect2,
                                &mut fval,
                                x,
                                inx,
                                th,
                                inth,
                                ilinx,
                                ilinth,
                                fspl,
                                inf3,
                            ); // L976
                            ier = o976_0;
                        }
                        zcur = fval[0 as usize]; // L978
                        if ier != 0 {
                            // L979
                            return (ilinx, ilinth, ier); // L979
                        }
                    }
                    zdiff2 = bcthmax[(ix - 1) as usize] - zcur; // L981
                } else {
                    zdiff2 = 0.0e0_f64; // L983
                }
                iadr = iasc + (ix - 1) * iinc; // L990
                {
                    let (lo991, hi991) = (1, inth); // L991
                    for ith_ in lo991..=hi991 {
                        ith = ith_;
                        wk[(iadr + 4 * (ith - 1) - 1) as usize] = 0.0e0_f64; // L992
                    }
                    ith = if lo991 <= hi991 { hi991 + 1 } else { lo991 };
                }
                wk[(iadr + 1 - 1) as usize] = 0.0e0_f64; // L995
                wk[(iadr + 2 - 1) as usize] = 0.0e0_f64; // L996
                wk[(iadr + intho + 1 - 1) as usize] = 0.0e0_f64; // L997
                wk[(iadr + intho + 2 - 1) as usize] = 0.0e0_f64; // L998
                if ibcthmin == 1 {
                    // L1000
                    wk[(iadr + 1 - 1) as usize] = zdiff1; // L1001
                } else if ibcthmin == 2 {
                    // L1002
                    wk[(iadr + 2 - 1) as usize] = zdiff1; // L1003
                }
                if ibcthmax == 1 {
                    // L1006
                    wk[(iadr + intho + 1 - 1) as usize] = zdiff2; // L1007
                } else if ibcthmax == 2 {
                    // L1008
                    wk[(iadr + intho + 2 - 1) as usize] = zdiff2; // L1009
                }
                {
                    let (lo_s1012, hi_s1012) =
                        wk.split_at_mut((iawk - 1) as usize);
                    v_spline_db(
                        ibcthmin,
                        ibcthmax,
                        inth,
                        th,
                        &mut lo_s1012[(iadr - 1) as usize..],
                        &mut hi_s1012[..],
                    ); // L1012
                }
            }
            ix = if lo932 <= hi932 { hi932 + 1 } else { lo932 };
        }
        {
            let (lo1017, hi1017) = (1, inx); // L1017
            for ix_ in lo1017..=hi1017 {
                ix = ix_;
                iadr = iasc + (ix - 1) * iinc; // L1018
                {
                    let (lo1019, hi1019) = (1, inth - 1); // L1019
                    for ith_ in lo1019..=hi1019 {
                        ith = ith_;
                        wk[(iadr + 4 * (ith - 1) + 2 - 1) as usize] =
                            wk[(iadr + 4 * (ith - 1) + 2 - 1) as usize] * xo2; // L1020
                        wk[(iadr + 4 * (ith - 1) + 3 - 1) as usize] =
                            wk[(iadr + 4 * (ith - 1) + 3 - 1) as usize] * xo6; // L1021
                        if ix < inx {
                            // L1022
                            fspl[ix_fspl(1, 2, ix, ith)] = fspl
                                [ix_fspl(1, 2, ix, ith)]
                                + wk[(iadr + 4 * (ith - 1) + 1 - 1) as usize]; // L1023
                            fspl[ix_fspl(1, 3, ix, ith)] = fspl
                                [ix_fspl(1, 3, ix, ith)]
                                + wk[(iadr + 4 * (ith - 1) + 2 - 1) as usize]; // L1024
                            fspl[ix_fspl(1, 4, ix, ith)] = fspl
                                [ix_fspl(1, 4, ix, ith)]
                                + wk[(iadr + 4 * (ith - 1) + 3 - 1) as usize]; // L1025
                        }
                    }
                    ith = if lo1019 <= hi1019 { hi1019 + 1 } else { lo1019 };
                }
            }
            ix = if lo1017 <= hi1017 { hi1017 + 1 } else { lo1017 };
        }
        ia5w = iawk + 4 * inx; // L1032
        {
            let (lo1034, hi1034) = (1, inth - 1); // L1034
            for ith_ in lo1034..=hi1034 {
                ith = ith_;
                {
                    let (lo1035, hi1035) = (2, 4); // L1035
                    for ic_ in lo1035..=hi1035 {
                        ic = ic_;
                        {
                            let (lo1036, hi1036) = (1, inx); // L1036
                            for ix_ in lo1036..=hi1036 {
                                ix = ix_;
                                iaspl = iasc + iinc * (ix - 1); // L1037
                                wk[(iawk + 4 * (ix - 1) - 1) as usize] = wk
                                    [(iaspl + 4 * (ith - 1) + (ic - 1) - 1)
                                        as usize]; // L1038
                            }
                            ix = if lo1036 <= hi1036 {
                                hi1036 + 1
                            } else {
                                lo1036
                            };
                        }
                        wk[(iawk + 1 - 1) as usize] = 0.0e0_f64; // L1043
                        wk[(iawk + 2 - 1) as usize] = 0.0e0_f64; // L1044
                        wk[(iawk + inxo + 1 - 1) as usize] = 0.0e0_f64; // L1045
                        wk[(iawk + inxo + 2 - 1) as usize] = 0.0e0_f64; // L1046
                        {
                            // interp_2d/private/bicub_db.f:1051: ia5w = iawk + 4*inx > iawk.
                            let (lo_s1051, hi_s1051) = wk
                                [(iawk - 1) as usize..]
                                .split_at_mut((ia5w - iawk) as usize);
                            v_spline_db(
                                ibcxmin, ibcxmax, inx, x, lo_s1051, hi_s1051,
                            ); // L1051
                        }
                        {
                            let (lo1053, hi1053) = (1, inx - 1); // L1053
                            for ix_ in lo1053..=hi1053 {
                                ix = ix_;
                                fspl[ix_fspl(2, ic, ix, ith)] = fspl
                                    [ix_fspl(2, ic, ix, ith)]
                                    + wk[(iawk + 4 * (ix - 1) + 1 - 1)
                                        as usize]; // L1054
                                fspl[ix_fspl(3, ic, ix, ith)] = fspl
                                    [ix_fspl(3, ic, ix, ith)]
                                    + wk[(iawk + 4 * (ix - 1) + 2 - 1)
                                        as usize]
                                        * xo2; // L1056
                                fspl[ix_fspl(4, ic, ix, ith)] = fspl
                                    [ix_fspl(4, ic, ix, ith)]
                                    + wk[(iawk + 4 * (ix - 1) + 3 - 1)
                                        as usize]
                                        * xo6; // L1058
                            }
                            ix = if lo1053 <= hi1053 {
                                hi1053 + 1
                            } else {
                                lo1053
                            };
                        }
                    }
                    ic = if lo1035 <= hi1035 { hi1035 + 1 } else { lo1035 };
                }
            }
            ith = if lo1034 <= hi1034 { hi1034 + 1 } else { lo1034 };
        }
    }
    (ilinx, ilinth, ier) // L1067
}
