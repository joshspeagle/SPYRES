// SPDX-License-Identifier: GPL-3.0-or-later
//! `interp_2d/private/bicub_sg.f` (MESA `26.4.1`): bicubic spline
//! interpolation in default (single) precision, transcribed statement by
//! statement (`// L<n>` is the line in that file).
//!
//! `fvbicub` declares `z36th` as `integer` (`bicub_sg.f:978`), so
//! `z36th = sixth*sixth` is `0` and the mixed-derivative term of every
//! evaluation is multiplied by zero; the transcription keeps that.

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

use super::{fmax, hint_matters, imax, imin, zonfind_impl, UndefinedUpstream};

/// `zonfind` (`bicub_sg.f`); see [`zonfind_impl`].
#[must_use]
pub fn zonfind(x: &[f32], nx: i32, zxget: f32, i: i32) -> i32 {
    zonfind_impl(x, nx, zxget, i)
}

/// `bcspeval` (`bicub_sg.f:37-150`): passes the literals `0, 0` for `i`, `j`
/// of `bcspevxy` (`bicub_sg.f:142-143`), which assigns to them, so the call
/// writes to a constant. Undefined upstream: explicit error.
// Deferred bug #1409: literal 0, 0 passed for assigned indices.
pub fn bcspeval() -> Result<i32, UndefinedUpstream> {
    Err(UndefinedUpstream(
        "bcspeval passes literal 0, 0 for the cell indices that bcspevxy          assigns (bicub_sg.f:142-143)",
    ))
}

/// `evbicub` (`bicub_sg.f:805-930`). `i`, `j` are uninitialised locals
/// upstream; `herm2xy` reads them only when `ilinx` or `iliny` is not 1, so
/// that case is an explicit error.
pub fn evbicub(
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
    let (i, j, xparam, yparam, hx, hxi, hy, hyi, ier) =
        herm2xy(xget, yget, x, nx, y, ny, ilinx, iliny, 0, 0);
    if ier != 0 {
        return Ok(ier);
    }
    if hint_matters(x, nx, xget, ilinx) || hint_matters(y, ny, yget, iliny) {
        return Err(UndefinedUpstream(
            "evbicub reads the unset cell hints i, j of herm2xy \
             (declared bicub_sg.f:901, read bicub_sg.f:1616,1636) at an interior knot when ilinx or iliny is not 1, or at a NaN query (#1410)",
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
    Ok(ier)
}

/// `bcspevxy` (`bicub_sg.f:159-273`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn bcspevxy(
    xget: f32,
    yget: f32,
    x: &[f32],
    nx: i32,
    y: &[f32],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    mut i: i32,
    mut j: i32,
) -> (i32, i32, f32, f32, i32) {
    let mut zxget: f32 = 0.0_f32;
    let mut zyget: f32 = 0.0_f32;
    let mut zxtol: f32 = 0.0_f32;
    let mut zytol: f32 = 0.0_f32;
    let mut nxm: i32 = 0;
    let mut nym: i32 = 0;
    let mut ii: i32 = 0;
    let mut jj: i32 = 0;
    let mut dx: f32 = 0.0_f32;
    let mut dy: f32 = 0.0_f32;
    let mut ier: i32 = 0;
    ier = 0; // L183
    zxget = xget; // L187
    zyget = yget; // L188
    if xget < x[0 as usize] || xget > x[(nx - 1) as usize] {
        // L190
        zxtol =
            4.0e-7_f32 * fmax(x[0 as usize].abs(), x[(nx - 1) as usize].abs()); // L191
        if xget < x[0 as usize] - zxtol || xget > x[(nx - 1) as usize] + zxtol {
            // L192
            ier = 1; // L193
        } else {
            if xget < x[0 as usize] {
                // L199
                zxget = x[0 as usize]; // L200
            } else {
                zxget = x[(nx - 1) as usize]; // L202
            }
        }
    }
    if yget < y[0 as usize] || yget > y[(ny - 1) as usize] {
        // L206
        zytol =
            4.0e-7_f32 * fmax(y[0 as usize].abs(), y[(ny - 1) as usize].abs()); // L207
        if yget < y[0 as usize] - zytol || yget > y[(ny - 1) as usize] + zytol {
            // L208
            ier = 1; // L209
        } else {
            if yget < y[0 as usize] {
                // L215
                zyget = y[0 as usize]; // L216
            } else {
                zyget = y[(ny - 1) as usize]; // L218
            }
        }
    }
    if ier != 0 {
        // L222
        return (i, j, dx, dy, ier); // L222
    }
    nxm = nx - 1; // L226
    nym = ny - 1; // L227
    if ilinx == 1 {
        // L229
        ii = ((1 as f32)
            + (nxm as f32) * (zxget - x[0 as usize])
                / (x[(nx - 1) as usize] - x[0 as usize])) as i32; // L230
        i = imin(nxm, ii); // L231
        if zxget < x[(i - 1) as usize] {
            // L232
            i = i - 1; // L233
        } else if zxget > x[(i + 1 - 1) as usize] {
            // L234
            i = i + 1; // L235
        }
    } else {
        if 1 <= i && i < nxm {
            // L238
            if x[(i - 1) as usize] <= zxget && zxget <= x[(i + 1 - 1) as usize]
            { // L239
            } else {
                {
                    let o242_0 = zonfind(x, nx, zxget, i); // L242
                    i = o242_0;
                }
            }
        } else {
            {
                let o245_0 = zonfind(x, nx, zxget, i); // L245
                i = o245_0;
            }
        }
    }
    if iliny == 1 {
        // L249
        jj = ((1 as f32)
            + (nym as f32) * (zyget - y[0 as usize])
                / (y[(ny - 1) as usize] - y[0 as usize])) as i32; // L250
        j = imin(nym, jj); // L251
        if zyget < y[(j - 1) as usize] {
            // L252
            j = j - 1; // L253
        } else if zyget > y[(j + 1 - 1) as usize] {
            // L254
            j = j + 1; // L255
        }
    } else {
        if 1 <= j && j < nym {
            // L258
            if y[(j - 1) as usize] <= zyget && zyget <= y[(j + 1 - 1) as usize]
            { // L259
            } else {
                {
                    let o262_0 = zonfind(y, ny, zyget, j); // L262
                    j = o262_0;
                }
            }
        } else {
            {
                let o265_0 = zonfind(y, ny, zyget, j); // L265
                j = o265_0;
            }
        }
    }
    dx = zxget - x[(i - 1) as usize]; // L269
    dy = zyget - y[(j - 1) as usize]; // L270
    (i, j, dx, dy, ier) // L272
}

/// `bcspevfn` (`bicub_sg.f:279-637`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn bcspevfn(
    ict: &[i32],
    ivec: i32,
    ivd: i32,
    fval: &mut [f32],
    iv: &[i32],
    jv: &[i32],
    dxv: &[f32],
    dyv: &[f32],
    f: &[f32],
    inf3: i32,
    ny: i32,
) {
    let mut v: i32 = 0;
    let mut iaval: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut dx: f32 = 0.0_f32;
    let mut dy: f32 = 0.0_f32;
    let ix_fval = move |a: i32, b: i32| (a - 1 + ivd * (b - 1)) as usize;
    let ix_f = move |a: i32, b: i32, c: i32, d: i32| {
        (a - 1 + 4 * (b - 1 + 4 * (c - 1 + inf3 * (d - 1)))) as usize
    };
    iaval = 0; // L375
    if ict[0 as usize] <= 2 {
        // L377
        if ict[0 as usize] > 0 || ict[0 as usize] == -1 {
            // L378
            iaval = iaval + 1; // L380
            {
                let (lo381, hi381) = (1, ivec); // L381
                for v_ in lo381..=hi381 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L382
                    j = jv[(v - 1) as usize]; // L383
                    dx = dxv[(v - 1) as usize]; // L384
                    dy = dyv[(v - 1) as usize]; // L385
                    fval[ix_fval(v, iaval)] = f[ix_f(1, 1, i, j)]
                        + dy * (f[ix_f(1, 2, i, j)]
                            + dy * (f[ix_f(1, 3, i, j)]
                                + dy * f[ix_f(1, 4, i, j)]))
                        + dx * (f[ix_f(2, 1, i, j)]
                            + dy * (f[ix_f(2, 2, i, j)]
                                + dy * (f[ix_f(2, 3, i, j)]
                                    + dy * f[ix_f(2, 4, i, j)]))
                            + dx * (f[ix_f(3, 1, i, j)]
                                + dy * (f[ix_f(3, 2, i, j)]
                                    + dy * (f[ix_f(3, 3, i, j)]
                                        + dy * f[ix_f(3, 4, i, j)]))
                                + dx * (f[ix_f(4, 1, i, j)]
                                    + dy * (f[ix_f(4, 2, i, j)]
                                        + dy * (f[ix_f(4, 3, i, j)]
                                            + dy * f[ix_f(4, 4, i, j)]))))); // L386
                }
                v = if lo381 <= hi381 { hi381 + 1 } else { lo381 };
            }
        }
        if ict[1 as usize] > 0 && ict[0 as usize] != -1 {
            // L394
            iaval = iaval + 1; // L396
            {
                let (lo397, hi397) = (1, ivec); // L397
                for v_ in lo397..=hi397 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L398
                    j = jv[(v - 1) as usize]; // L399
                    dx = dxv[(v - 1) as usize]; // L400
                    dy = dyv[(v - 1) as usize]; // L401
                    fval[ix_fval(v, iaval)] = f[ix_f(2, 1, i, j)]
                        + dy * (f[ix_f(2, 2, i, j)]
                            + dy * (f[ix_f(2, 3, i, j)]
                                + dy * f[ix_f(2, 4, i, j)]))
                        + 2.0_f32
                            * dx
                            * (f[ix_f(3, 1, i, j)]
                                + dy * (f[ix_f(3, 2, i, j)]
                                    + dy * (f[ix_f(3, 3, i, j)]
                                        + dy * f[ix_f(3, 4, i, j)]))
                                + 1.5_f32
                                    * dx
                                    * (f[ix_f(4, 1, i, j)]
                                        + dy * (f[ix_f(4, 2, i, j)]
                                            + dy * (f[ix_f(4, 3, i, j)]
                                                + dy * f[ix_f(4, 4, i, j)])))); // L402
                }
                v = if lo397 <= hi397 { hi397 + 1 } else { lo397 };
            }
        }
        if ict[2 as usize] > 0 && ict[0 as usize] != -1 {
            // L412
            iaval = iaval + 1; // L414
            {
                let (lo415, hi415) = (1, ivec); // L415
                for v_ in lo415..=hi415 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L416
                    j = jv[(v - 1) as usize]; // L417
                    dx = dxv[(v - 1) as usize]; // L418
                    dy = dyv[(v - 1) as usize]; // L419
                    fval[ix_fval(v, iaval)] = f[ix_f(1, 2, i, j)]
                        + dy * (2.0_f32 * f[ix_f(1, 3, i, j)]
                            + dy * 3.0_f32 * f[ix_f(1, 4, i, j)])
                        + dx * (f[ix_f(2, 2, i, j)]
                            + dy * (2.0_f32 * f[ix_f(2, 3, i, j)]
                                + dy * 3.0_f32 * f[ix_f(2, 4, i, j)])
                            + dx * (f[ix_f(3, 2, i, j)]
                                + dy * (2.0_f32 * f[ix_f(3, 3, i, j)]
                                    + dy * 3.0_f32 * f[ix_f(3, 4, i, j)])
                                + dx * (f[ix_f(4, 2, i, j)]
                                    + dy * (2.0_f32 * f[ix_f(4, 3, i, j)]
                                        + dy * 3.0_f32
                                            * f[ix_f(4, 4, i, j)])))); // L420
                }
                v = if lo415 <= hi415 { hi415 + 1 } else { lo415 };
            }
        }
        if ict[3 as usize] > 0 || ict[0 as usize] == -1 {
            // L429
            iaval = iaval + 1; // L431
            {
                let (lo432, hi432) = (1, ivec); // L432
                for v_ in lo432..=hi432 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L433
                    j = jv[(v - 1) as usize]; // L434
                    dx = dxv[(v - 1) as usize]; // L435
                    dy = dyv[(v - 1) as usize]; // L436
                    fval[ix_fval(v, iaval)] = 2.0_f32
                        * (f[ix_f(3, 1, i, j)]
                            + dy * (f[ix_f(3, 2, i, j)]
                                + dy * (f[ix_f(3, 3, i, j)]
                                    + dy * f[ix_f(3, 4, i, j)])))
                        + 6.0_f32
                            * dx
                            * (f[ix_f(4, 1, i, j)]
                                + dy * (f[ix_f(4, 2, i, j)]
                                    + dy * (f[ix_f(4, 3, i, j)]
                                        + dy * f[ix_f(4, 4, i, j)]))); // L437
                }
                v = if lo432 <= hi432 { hi432 + 1 } else { lo432 };
            }
        }
        if ict[4 as usize] > 0 || ict[0 as usize] == -1 {
            // L445
            iaval = iaval + 1; // L447
            {
                let (lo448, hi448) = (1, ivec); // L448
                for v_ in lo448..=hi448 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L449
                    j = jv[(v - 1) as usize]; // L450
                    dx = dxv[(v - 1) as usize]; // L451
                    dy = dyv[(v - 1) as usize]; // L452
                    fval[ix_fval(v, iaval)] = 2.0_f32 * f[ix_f(1, 3, i, j)]
                        + 6.0_f32 * dy * f[ix_f(1, 4, i, j)]
                        + dx * (2.0_f32 * f[ix_f(2, 3, i, j)]
                            + 6.0_f32 * dy * f[ix_f(2, 4, i, j)]
                            + dx * (2.0_f32 * f[ix_f(3, 3, i, j)]
                                + 6.0_f32 * dy * f[ix_f(3, 4, i, j)]
                                + dx * (2.0_f32 * f[ix_f(4, 3, i, j)]
                                    + 6.0_f32 * dy * f[ix_f(4, 4, i, j)]))); // L453
                }
                v = if lo448 <= hi448 { hi448 + 1 } else { lo448 };
            }
        }
        if ict[5 as usize] > 0 && ict[0 as usize] != -1 {
            // L461
            iaval = iaval + 1; // L463
            {
                let (lo464, hi464) = (1, ivec); // L464
                for v_ in lo464..=hi464 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L465
                    j = jv[(v - 1) as usize]; // L466
                    dx = dxv[(v - 1) as usize]; // L467
                    dy = dyv[(v - 1) as usize]; // L468
                    fval[ix_fval(v, iaval)] = f[ix_f(2, 2, i, j)]
                        + dy * (2.0_f32 * f[ix_f(2, 3, i, j)]
                            + dy * 3.0_f32 * f[ix_f(2, 4, i, j)])
                        + 2.0_f32
                            * dx
                            * (f[ix_f(3, 2, i, j)]
                                + dy * (2.0_f32 * f[ix_f(3, 3, i, j)]
                                    + dy * 3.0_f32 * f[ix_f(3, 4, i, j)])
                                + 1.5_f32
                                    * dx
                                    * (f[ix_f(4, 2, i, j)]
                                        + dy * (2.0_f32
                                            * f[ix_f(4, 3, i, j)]
                                            + dy * 3.0_f32
                                                * f[ix_f(4, 4, i, j)]))); // L469
                }
                v = if lo464 <= hi464 { hi464 + 1 } else { lo464 };
            }
        }
        if ict[0 as usize] == -1 {
            // L477
            iaval = iaval + 1; // L478
            {
                let (lo479, hi479) = (1, ivec); // L479
                for v_ in lo479..=hi479 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L480
                    j = jv[(v - 1) as usize]; // L481
                    dx = dxv[(v - 1) as usize]; // L482
                    dy = dyv[(v - 1) as usize]; // L483
                    fval[ix_fval(v, iaval)] = 4.0_f32 * f[ix_f(3, 3, i, j)]
                        + 12.0_f32 * dy * f[ix_f(3, 4, i, j)]
                        + dx * (12.0_f32 * f[ix_f(4, 3, i, j)]
                            + 36.0_f32 * dy * f[ix_f(4, 4, i, j)]); // L484
                }
                v = if lo479 <= hi479 { hi479 + 1 } else { lo479 };
            }
        }
    } else if ict[0 as usize] == 3 {
        // L493
        if ict[1 as usize] == 1 {
            // L494
            iaval = iaval + 1; // L496
            {
                let (lo497, hi497) = (1, ivec); // L497
                for v_ in lo497..=hi497 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L498
                    j = jv[(v - 1) as usize]; // L499
                    dy = dyv[(v - 1) as usize]; // L500
                    fval[ix_fval(v, iaval)] = 6.0_f32
                        * (f[ix_f(4, 1, i, j)]
                            + dy * (f[ix_f(4, 2, i, j)]
                                + dy * (f[ix_f(4, 3, i, j)]
                                    + dy * f[ix_f(4, 4, i, j)]))); // L501
                }
                v = if lo497 <= hi497 { hi497 + 1 } else { lo497 };
            }
        }
        if ict[2 as usize] == 1 {
            // L507
            iaval = iaval + 1; // L509
            {
                let (lo510, hi510) = (1, ivec); // L510
                for v_ in lo510..=hi510 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L511
                    j = jv[(v - 1) as usize]; // L512
                    dx = dxv[(v - 1) as usize]; // L513
                    dy = dyv[(v - 1) as usize]; // L514
                    fval[ix_fval(v, iaval)] = 2.0_f32
                        * (f[ix_f(3, 2, i, j)]
                            + dy * (2.0_f32 * f[ix_f(3, 3, i, j)]
                                + dy * 3.0_f32 * f[ix_f(3, 4, i, j)]))
                        + 6.0_f32
                            * dx
                            * (f[ix_f(4, 2, i, j)]
                                + dy * (2.0_f32 * f[ix_f(4, 3, i, j)]
                                    + dy * 3.0_f32 * f[ix_f(4, 4, i, j)])); // L515
                }
                v = if lo510 <= hi510 { hi510 + 1 } else { lo510 };
            }
        }
        if ict[3 as usize] == 1 {
            // L523
            iaval = iaval + 1; // L525
            {
                let (lo526, hi526) = (1, ivec); // L526
                for v_ in lo526..=hi526 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L527
                    j = jv[(v - 1) as usize]; // L528
                    dx = dxv[(v - 1) as usize]; // L529
                    dy = dyv[(v - 1) as usize]; // L530
                    fval[ix_fval(v, iaval)] = 2.0_f32 * f[ix_f(2, 3, i, j)]
                        + 6.0_f32 * dy * f[ix_f(2, 4, i, j)]
                        + 2.0_f32
                            * dx
                            * (2.0_f32 * f[ix_f(3, 3, i, j)]
                                + 6.0_f32 * dy * f[ix_f(3, 4, i, j)]
                                + 1.5_f32
                                    * dx
                                    * (2.0_f32 * f[ix_f(4, 3, i, j)]
                                        + 6.0_f32 * dy * f[ix_f(4, 4, i, j)])); // L531
                }
                v = if lo526 <= hi526 { hi526 + 1 } else { lo526 };
            }
        }
        if ict[4 as usize] == 1 {
            // L539
            iaval = iaval + 1; // L541
            {
                let (lo542, hi542) = (1, ivec); // L542
                for v_ in lo542..=hi542 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L543
                    j = jv[(v - 1) as usize]; // L544
                    dx = dxv[(v - 1) as usize]; // L545
                    fval[ix_fval(v, iaval)] = 6.0_f32
                        * (f[ix_f(1, 4, i, j)]
                            + dx * (f[ix_f(2, 4, i, j)]
                                + dx * (f[ix_f(3, 4, i, j)]
                                    + dx * f[ix_f(4, 4, i, j)]))); // L546
                }
                v = if lo542 <= hi542 { hi542 + 1 } else { lo542 };
            }
        }
    } else if ict[0 as usize] == 4 {
        // L554
        if ict[1 as usize] == 1 {
            // L555
            iaval = iaval + 1; // L557
            {
                let (lo558, hi558) = (1, ivec); // L558
                for v_ in lo558..=hi558 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L559
                    j = jv[(v - 1) as usize]; // L560
                    dy = dyv[(v - 1) as usize]; // L561
                    fval[ix_fval(v, iaval)] = 6.0_f32
                        * (f[ix_f(4, 2, i, j)]
                            + dy * 2.0_f32
                                * (f[ix_f(4, 3, i, j)]
                                    + dy * 1.5_f32 * f[ix_f(4, 4, i, j)])); // L562
                }
                v = if lo558 <= hi558 { hi558 + 1 } else { lo558 };
            }
        }
        if ict[2 as usize] == 1 {
            // L568
            iaval = iaval + 1; // L570
            {
                let (lo571, hi571) = (1, ivec); // L571
                for v_ in lo571..=hi571 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L572
                    j = jv[(v - 1) as usize]; // L573
                    dx = dxv[(v - 1) as usize]; // L574
                    dy = dyv[(v - 1) as usize]; // L575
                    fval[ix_fval(v, iaval)] = 4.0_f32 * f[ix_f(3, 3, i, j)]
                        + 12.0_f32 * dy * f[ix_f(3, 4, i, j)]
                        + dx * (12.0_f32 * f[ix_f(4, 3, i, j)]
                            + 36.0_f32 * dy * f[ix_f(4, 4, i, j)]); // L576
                }
                v = if lo571 <= hi571 { hi571 + 1 } else { lo571 };
            }
        }
        if ict[3 as usize] == 1 {
            // L582
            iaval = iaval + 1; // L584
            {
                let (lo585, hi585) = (1, ivec); // L585
                for v_ in lo585..=hi585 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L586
                    j = jv[(v - 1) as usize]; // L587
                    dx = dxv[(v - 1) as usize]; // L588
                    fval[ix_fval(v, iaval)] = 6.0_f32
                        * (f[ix_f(2, 4, i, j)]
                            + 2.0_f32
                                * dx
                                * (f[ix_f(3, 4, i, j)]
                                    + 1.5_f32 * dx * f[ix_f(4, 4, i, j)])); // L589
                }
                v = if lo585 <= hi585 { hi585 + 1 } else { lo585 };
            }
        }
    } else if ict[0 as usize] == 5 {
        // L598
        if ict[1 as usize] == 1 {
            // L599
            iaval = iaval + 1; // L601
            {
                let (lo602, hi602) = (1, ivec); // L602
                for v_ in lo602..=hi602 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L603
                    j = jv[(v - 1) as usize]; // L604
                    dy = dyv[(v - 1) as usize]; // L605
                    fval[ix_fval(v, iaval)] = 12.0_f32
                        * (f[ix_f(4, 3, i, j)]
                            + dy * 3.0_f32 * f[ix_f(4, 4, i, j)]); // L606
                }
                v = if lo602 <= hi602 { hi602 + 1 } else { lo602 };
            }
        }
        if ict[2 as usize] == 1 {
            // L611
            iaval = iaval + 1; // L613
            {
                let (lo614, hi614) = (1, ivec); // L614
                for v_ in lo614..=hi614 {
                    v = v_;
                    i = iv[(v - 1) as usize]; // L615
                    j = jv[(v - 1) as usize]; // L616
                    dx = dxv[(v - 1) as usize]; // L617
                    fval[ix_fval(v, iaval)] = 12.0_f32
                        * (f[ix_f(3, 4, i, j)]
                            + dx * 3.0_f32 * f[ix_f(4, 4, i, j)]); // L618
                }
                v = if lo614 <= hi614 { hi614 + 1 } else { lo614 };
            }
        }
    } else if ict[0 as usize] == 6 {
        // L626
        iaval = iaval + 1; // L628
        {
            let (lo629, hi629) = (1, ivec); // L629
            for v_ in lo629..=hi629 {
                v = v_;
                i = iv[(v - 1) as usize]; // L630
                j = jv[(v - 1) as usize]; // L631
                fval[ix_fval(v, iaval)] = 36.0_f32 * f[ix_f(4, 4, i, j)]; // L632
            }
            v = if lo629 <= hi629 { hi629 + 1 } else { lo629 };
        }
    }
}

/// `splinck` (`bicub_sg.f:2318-2356`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn splinck(x: &[f32], inx: i32, ztol: f32) -> (i32, i32) {
    let mut dxavg: f32 = 0.0_f32;
    let mut zeps: f32 = 0.0_f32;
    let mut zdiffx: f32 = 0.0_f32;
    let mut zdiff: f32 = 0.0_f32;
    let mut ix: i32 = 0;
    let mut ilinx: i32 = 0;
    let mut ier: i32 = 0;
    ier = 0; // L2338
    ilinx = 1; // L2339
    if inx <= 1 {
        // L2340
        return (ilinx, ier); // L2340
    }
    dxavg = (x[(inx - 1) as usize] - x[0 as usize]) / ((inx - 1) as f32); // L2342
    zeps = (ztol * dxavg).abs(); // L2343
    {
        let (lo2345, hi2345) = (2, inx); // L2345
        for ix_ in lo2345..=hi2345 {
            ix = ix_;
            zdiffx = x[(ix - 1) as usize] - x[(ix - 1 - 1) as usize]; // L2346
            if zdiffx <= 0.0_f32 {
                // L2347
                ier = 2; // L2347
            }
            zdiff = zdiffx - dxavg; // L2348
            if zdiff.abs() > zeps {
                // L2349
                ilinx = 2; // L2350
            }
        }
        ix = if lo2345 <= hi2345 { hi2345 + 1 } else { lo2345 };
    }
    (ilinx, ier) // L2355
}

/// `ibc_ck` (`bicub_sg.f:1860-1882`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn ibc_ck(
    ibc: i32,
    slbl: &str,
    xlbl: &str,
    imin: i32,
    imax: i32,
    mut ier: i32,
) -> i32 {
    if ibc < imin || ibc > imax {
        // L1875
        ier = 1; // L1876
    }
    ier // L1881
}

/// `cspline` (`bicub_sg.f:647-803`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn cspline(
    x: &[f32],
    nx: i32,
    fspl: &mut [f32],
    ibcxmin: i32,
    bcxmin: f32,
    ibcxmax: i32,
    bcxmax: f32,
    wk: &mut [f32],
    iwk: i32,
) -> (i32, i32) {
    let half: f32 = 0.5_f32;
    let sixth: f32 = 1.0_f32 / 6.0_f32;
    let mut ierx: i32 = 0;
    let mut inum: i32 = 0;
    let mut i: i32 = 0;
    let mut ilinx: i32 = 0;
    let mut ier: i32 = 0;
    let ix_fspl = move |a: i32, b: i32| (a - 1 + 4 * (b - 1)) as usize;
    ier = 0; // L751
    if nx < 4 {
        // L752
        // terminal output omitted: write(6,'('' ?cspline:  at least 4 x points required.'')')  // L753
        ier = 1; // L754
    }
    {
        let o756_0 = ibc_ck(ibcxmin, "cspline", "xmin", -1, 7, ier); // L756
        ier = o756_0;
    }
    if ibcxmin >= 0 {
        // L757
        {
            let o757_0 = ibc_ck(ibcxmax, "cspline", "xmax", 0, 7, ier); // L757
            ier = o757_0;
        }
    }
    {
        let (o761_0, o761_1) = splinck(x, nx, 1.0e-3_f32); // L761
        ilinx = o761_0;
        ierx = o761_1;
    }
    if ierx != 0 {
        // L762
        ier = 2; // L762
    }
    if ier == 2 { // L764
         // terminal output omitted: write(6,'('' ?cspline:  x axis not strict ascending'')')  // L765
    }
    if ibcxmin == -1 {
        // L768
        inum = nx; // L769
        if iwk < inum {
            // L770
            // terminal output omitted: write(6,1009) inum,iwk,nx  // L771
            ier = 3; // L775
        }
    }
    if ier != 0 {
        // L779
        return (ilinx, ier); // L779
    }
    if ibcxmin == 1 {
        // L783
        fspl[ix_fspl(2, 1)] = bcxmin; // L784
    } else if ibcxmin == 2 {
        // L785
        fspl[ix_fspl(3, 1)] = bcxmin; // L786
    }
    if ibcxmax == 1 {
        // L789
        fspl[ix_fspl(2, nx)] = bcxmax; // L790
    } else if ibcxmax == 2 {
        // L791
        fspl[ix_fspl(3, nx)] = bcxmax; // L792
    }
    v_spline(ibcxmin, ibcxmax, nx, x, fspl, wk); // L795
    {
        let (lo797, hi797) = (1, nx); // L797
        for i_ in lo797..=hi797 {
            i = i_;
            fspl[ix_fspl(3, i)] = half * fspl[ix_fspl(3, i)]; // L798
            fspl[ix_fspl(4, i)] = sixth * fspl[ix_fspl(4, i)]; // L799
        }
        i = if lo797 <= hi797 { hi797 + 1 } else { lo797 };
    }
    (ilinx, ier) // L802
}

/// `mkspline` (`bicub_sg.f:2180-2316`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn mkspline(
    x: &[f32],
    nx: i32,
    fspl: &mut [f32],
    ibcxmin: i32,
    bcxmin: f32,
    ibcxmax: i32,
    bcxmax: f32,
) -> (i32, i32) {
    let mut fspl4: Vec<f32> = Vec::new();
    let mut wk: Vec<f32> = Vec::new();
    let mut i: i32 = 0;
    let mut inwk: i32 = 0;
    let mut ilinx: i32 = 0;
    let mut ier: i32 = 0;
    let ix_fspl = move |a: i32, b: i32| (a - 1 + 2 * (b - 1)) as usize;
    fspl4 = vec![0.0_f32; (4) as usize * (nx) as usize]; // L2287
    let ix_fspl4 = move |a: i32, b: i32| (a - 1 + 4 * (b - 1)) as usize;
    wk = vec![0.0_f32; (nx) as usize]; // L2287
    {
        let (lo2291, hi2291) = (1, nx); // L2291
        for i_ in lo2291..=hi2291 {
            i = i_;
            fspl4[ix_fspl4(1, i)] = fspl[ix_fspl(1, i)]; // L2292
            fspl[ix_fspl(2, i)] = 0.0_f32; // L2293
        }
        i = if lo2291 <= hi2291 { hi2291 + 1 } else { lo2291 };
    }
    inwk = nx; // L2296
    {
        let (o2300_0, o2300_1) = cspline(
            x, nx, &mut fspl4, ibcxmin, bcxmin, ibcxmax, bcxmax, &mut wk, inwk,
        ); // L2300
        ilinx = o2300_0;
        ier = o2300_1;
    }
    if ier == 0 {
        // L2303
        {
            let (lo2307, hi2307) = (1, nx - 1); // L2307
            for i_ in lo2307..=hi2307 {
                i = i_;
                fspl[ix_fspl(2, i)] = 2.0_f32 * fspl4[ix_fspl4(3, i)]; // L2308
            }
            i = if lo2307 <= hi2307 { hi2307 + 1 } else { lo2307 };
        }
        fspl[ix_fspl(2, nx)] = 2.0_f32 * fspl4[ix_fspl4(3, nx - 1)]
            + (x[(nx - 1) as usize] - x[(nx - 1 - 1) as usize])
                * 6.0_f32
                * fspl4[ix_fspl4(4, nx - 1)]; // L2310
    }
    // deallocate(fspl4,wk)  // L2313
    (ilinx, ier) // L2315
}

/// `v_spline` (`bicub_sg.f:2358-2656`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn v_spline(
    k_bc1: i32,
    k_bcn: i32,
    n: i32,
    x: &[f32],
    f: &mut [f32],
    wk: &mut [f32],
) {
    let mut i: i32 = 0;
    let mut ib: i32 = 0;
    let mut imax: i32 = 0;
    let mut imin: i32 = 0;
    let mut a1: f32 = 0.0_f32;
    let mut an: f32 = 0.0_f32;
    let mut b1: f32 = 0.0_f32;
    let mut bn: f32 = 0.0_f32;
    let mut q: f32 = 0.0_f32;
    let mut t: f32 = 0.0_f32;
    let mut hn: f32 = 0.0_f32;
    let mut elem21: f32 = 0.0_f32;
    let mut elemnn1: f32 = 0.0_f32;
    let ix_f = move |a: i32, b: i32| (a - 1 + 4 * (b - 1)) as usize;
    imin = 1; // L2445
    imax = n; // L2446
    a1 = 0.0_f32; // L2448
    b1 = 0.0_f32; // L2449
    an = 0.0_f32; // L2450
    bn = 0.0_f32; // L2451
    if k_bc1 == 1 {
        // L2452
        a1 = f[ix_f(2, 1)]; // L2453
    } else if k_bc1 == 2 {
        // L2454
        b1 = f[ix_f(3, 1)]; // L2455
    } else if k_bc1 == 5 {
        // L2456
        a1 = (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / (x[1 as usize] - x[0 as usize]); // L2457
    } else if k_bc1 == 6 {
        // L2458
        b1 = 2.0_f32
            * ((f[ix_f(1, 3)] - f[ix_f(1, 2)])
                / (x[2 as usize] - x[1 as usize])
                - (f[ix_f(1, 2)] - f[ix_f(1, 1)])
                    / (x[1 as usize] - x[0 as usize]))
            / (x[2 as usize] - x[0 as usize]); // L2459
    }
    if k_bcn == 1 {
        // L2462
        an = f[ix_f(2, n)]; // L2463
    } else if k_bcn == 2 {
        // L2464
        bn = f[ix_f(3, n)]; // L2465
    } else if k_bcn == 5 {
        // L2466
        an = (f[ix_f(1, n)] - f[ix_f(1, n - 1)])
            / (x[(n - 1) as usize] - x[(n - 1 - 1) as usize]); // L2467
    } else if k_bcn == 6 {
        // L2468
        bn = 2.0_f32
            * ((f[ix_f(1, n)] - f[ix_f(1, n - 1)])
                / (x[(n - 1) as usize] - x[(n - 1 - 1) as usize])
                - (f[ix_f(1, n - 1)] - f[ix_f(1, n - 2)])
                    / (x[(n - 1 - 1) as usize] - x[(n - 2 - 1) as usize]))
            / (x[(n - 1) as usize] - x[(n - 2 - 1) as usize]); // L2469
    }
    f[ix_f(2, n)] = 0.0_f32; // L2473
    f[ix_f(3, n)] = 0.0_f32; // L2474
    f[ix_f(4, n)] = 0.0_f32; // L2475
    if n == 2 {
        // L2476
        f[ix_f(2, 1)] =
            (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / (x[1 as usize] - x[0 as usize]); // L2478
        f[ix_f(3, 1)] = 0.0_f32; // L2479
        f[ix_f(4, 1)] = 0.0_f32; // L2480
        f[ix_f(2, 2)] = f[ix_f(2, 1)]; // L2481
        f[ix_f(3, 2)] = 0.0_f32; // L2482
        f[ix_f(4, 2)] = 0.0_f32; // L2483
    } else if n > 2 {
        // L2484
        f[ix_f(4, 1)] = x[1 as usize] - x[0 as usize]; // L2490
        f[ix_f(3, 2)] = (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / f[ix_f(4, 1)]; // L2491
        {
            let (lo2492, hi2492) = (2, n - 1); // L2492
            for i_ in lo2492..=hi2492 {
                i = i_;
                f[ix_f(4, i)] = x[(i + 1 - 1) as usize] - x[(i - 1) as usize]; // L2493
                f[ix_f(2, i)] = 2.0_f32 * (f[ix_f(4, i - 1)] + f[ix_f(4, i)]); // L2494
                f[ix_f(3, i + 1)] =
                    (f[ix_f(1, i + 1)] - f[ix_f(1, i)]) / f[ix_f(4, i)]; // L2495
                f[ix_f(3, i)] = f[ix_f(3, i + 1)] - f[ix_f(3, i)]; // L2496
            }
            i = if lo2492 <= hi2492 { hi2492 + 1 } else { lo2492 };
        }
        elem21 = f[ix_f(4, 1)]; // L2501
        elemnn1 = f[ix_f(4, n - 1)]; // L2502
        if k_bc1 == -1 {
            // L2506
            f[ix_f(2, 1)] = 2.0_f32 * (f[ix_f(4, 1)] + f[ix_f(4, n - 1)]); // L2507
            f[ix_f(3, 1)] = (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / f[ix_f(4, 1)]
                - (f[ix_f(1, n)] - f[ix_f(1, n - 1)]) / f[ix_f(4, n - 1)]; // L2508
            wk[0 as usize] = f[ix_f(4, n - 1)]; // L2509
            {
                let (lo2510, hi2510) = (2, n - 3); // L2510
                for i_ in lo2510..=hi2510 {
                    i = i_;
                    wk[(i - 1) as usize] = 0.0_f32; // L2511
                }
                i = if lo2510 <= hi2510 { hi2510 + 1 } else { lo2510 };
            }
            wk[(n - 2 - 1) as usize] = f[ix_f(4, n - 2)]; // L2513
            wk[(n - 1 - 1) as usize] = f[ix_f(4, n - 1)]; // L2514
        } else if k_bc1 == 1 || k_bc1 == 3 || k_bc1 == 5 {
            // L2515
            f[ix_f(2, 1)] = 2.0_f32 * f[ix_f(4, 1)]; // L2516
            f[ix_f(3, 1)] =
                (f[ix_f(1, 2)] - f[ix_f(1, 1)]) / f[ix_f(4, 1)] - a1; // L2517
        } else if k_bc1 == 2 || k_bc1 == 4 || k_bc1 == 6 {
            // L2518
            f[ix_f(2, 1)] = 2.0_f32 * f[ix_f(4, 1)]; // L2519
            f[ix_f(3, 1)] = f[ix_f(4, 1)] * b1 / 3.0_f32; // L2520
            f[ix_f(4, 1)] = 0.0_f32; // L2521
        } else if k_bc1 == 7 {
            // L2522
            f[ix_f(2, 1)] = -f[ix_f(4, 1)]; // L2523
            f[ix_f(3, 1)] = f[ix_f(3, 3)] / (x[3 as usize] - x[1 as usize])
                - f[ix_f(3, 2)] / (x[2 as usize] - x[0 as usize]); // L2524
            f[ix_f(3, 1)] = f[ix_f(3, 1)] * (f[ix_f(4, 1)] * f[ix_f(4, 1)])
                / (x[3 as usize] - x[0 as usize]); // L2525
        } else {
            imin = 2; // L2527
            f[ix_f(2, 2)] = f[ix_f(4, 1)] + 2.0_f32 * f[ix_f(4, 2)]; // L2528
            f[ix_f(3, 2)] =
                f[ix_f(3, 2)] * f[ix_f(4, 2)] / (f[ix_f(4, 1)] + f[ix_f(4, 2)]);
            // L2529
        }
        if k_bcn == 1 || k_bcn == 3 || k_bcn == 5 {
            // L2532
            f[ix_f(2, n)] = 2.0_f32 * f[ix_f(4, n - 1)]; // L2533
            f[ix_f(3, n)] =
                -((f[ix_f(1, n)] - f[ix_f(1, n - 1)]) / f[ix_f(4, n - 1)]) + an;
        // L2534
        } else if k_bcn == 2 || k_bcn == 4 || k_bcn == 6 {
            // L2535
            f[ix_f(2, n)] = 2.0_f32 * f[ix_f(4, n - 1)]; // L2536
            f[ix_f(3, n)] = f[ix_f(4, n - 1)] * bn / 3.0_f32; // L2537
            elemnn1 = 0.0_f32; // L2539
        } else if k_bcn == 7 {
            // L2540
            f[ix_f(2, n)] = -f[ix_f(4, n - 1)]; // L2541
            f[ix_f(3, n)] = f[ix_f(3, n - 1)]
                / (x[(n - 1) as usize] - x[(n - 2 - 1) as usize])
                - f[ix_f(3, n - 2)]
                    / (x[(n - 1 - 1) as usize] - x[(n - 3 - 1) as usize]); // L2542
            f[ix_f(3, n)] = -(f[ix_f(3, n)]
                * (f[ix_f(4, n - 1)] * f[ix_f(4, n - 1)])
                / (x[(n - 1) as usize] - x[(n - 3 - 1) as usize])); // L2543
        } else if k_bc1 != -1 {
            // L2544
            imax = n - 1; // L2545
            f[ix_f(2, n - 1)] = 2.0_f32 * f[ix_f(4, n - 2)] + f[ix_f(4, n - 1)]; // L2546
            f[ix_f(3, n - 1)] = f[ix_f(3, n - 1)] * f[ix_f(4, n - 2)]
                / (f[ix_f(4, n - 1)] + f[ix_f(4, n - 2)]); // L2547
        }
        if n == 3 {
            // L2550
            f[ix_f(3, 1)] = 0.0_f32; // L2551
            f[ix_f(3, n)] = 0.0_f32; // L2552
        }
        if k_bc1 == -1 {
            // L2554
            {
                let (lo2558, hi2558) = (2, n - 2); // L2558
                for i_ in lo2558..=hi2558 {
                    i = i_;
                    t = f[ix_f(4, i - 1)] / f[ix_f(2, i - 1)]; // L2559
                    f[ix_f(2, i)] = f[ix_f(2, i)] - t * f[ix_f(4, i - 1)]; // L2560
                    f[ix_f(3, i)] = f[ix_f(3, i)] - t * f[ix_f(3, i - 1)]; // L2561
                    wk[(i - 1) as usize] =
                        wk[(i - 1) as usize] - t * wk[(i - 1 - 1) as usize]; // L2562
                    q = wk[(n - 1 - 1) as usize] / f[ix_f(2, i - 1)]; // L2563
                    wk[(n - 1 - 1) as usize] = -(q * f[ix_f(4, i - 1)]); // L2564
                    f[ix_f(2, n - 1)] =
                        f[ix_f(2, n - 1)] - q * wk[(i - 1 - 1) as usize]; // L2565
                    f[ix_f(3, n - 1)] =
                        f[ix_f(3, n - 1)] - q * f[ix_f(3, i - 1)]; // L2566
                }
                i = if lo2558 <= hi2558 { hi2558 + 1 } else { lo2558 };
            }
            wk[(n - 1 - 1) as usize] =
                wk[(n - 1 - 1) as usize] + f[ix_f(4, n - 2)]; // L2569
            t = wk[(n - 1 - 1) as usize] / f[ix_f(2, n - 2)]; // L2572
            f[ix_f(2, n - 1)] =
                f[ix_f(2, n - 1)] - t * wk[(n - 2 - 1) as usize]; // L2573
            f[ix_f(3, n - 1)] = f[ix_f(3, n - 1)] - t * f[ix_f(3, n - 2)]; // L2574
            f[ix_f(3, n - 1)] = f[ix_f(3, n - 1)] / f[ix_f(2, n - 1)]; // L2576
            f[ix_f(3, n - 2)] = (f[ix_f(3, n - 2)]
                - wk[(n - 2 - 1) as usize] * f[ix_f(3, n - 1)])
                / f[ix_f(2, n - 2)]; // L2577
            {
                let (lo2578, hi2578) = (3, n - 1); // L2578
                for ib_ in lo2578..=hi2578 {
                    ib = ib_;
                    i = n - ib; // L2579
                    f[ix_f(3, i)] = (f[ix_f(3, i)]
                        - f[ix_f(4, i)] * f[ix_f(3, i + 1)]
                        - wk[(i - 1) as usize] * f[ix_f(3, n - 1)])
                        / f[ix_f(2, i)]; // L2580
                }
                ib = if lo2578 <= hi2578 { hi2578 + 1 } else { lo2578 };
            }
            f[ix_f(3, n)] = f[ix_f(3, 1)]; // L2582
        } else {
            {
                let (lo2587, hi2587) = (imin + 1, imax); // L2587
                for i_ in lo2587..=hi2587 {
                    i = i_;
                    if i == n - 1 && imax == n - 1 {
                        // L2588
                        t = (f[ix_f(4, i - 1)] - f[ix_f(4, i)])
                            / f[ix_f(2, i - 1)]; // L2589
                    } else {
                        if i == 2 {
                            // L2591
                            t = elem21 / f[ix_f(2, i - 1)]; // L2592
                        } else if i == n {
                            // L2593
                            t = elemnn1 / f[ix_f(2, i - 1)]; // L2594
                        } else {
                            t = f[ix_f(4, i - 1)] / f[ix_f(2, i - 1)]; // L2596
                        }
                    }
                    if i == imin + 1 && imin == 2 {
                        // L2599
                        f[ix_f(2, i)] = f[ix_f(2, i)]
                            - t * (f[ix_f(4, i - 1)] - f[ix_f(4, i - 2)]); // L2600
                    } else {
                        f[ix_f(2, i)] = f[ix_f(2, i)] - t * f[ix_f(4, i - 1)]; // L2602
                    }
                    f[ix_f(3, i)] = f[ix_f(3, i)] - t * f[ix_f(3, i - 1)]; // L2604
                }
                i = if lo2587 <= hi2587 { hi2587 + 1 } else { lo2587 };
            }
            f[ix_f(3, imax)] = f[ix_f(3, imax)] / f[ix_f(2, imax)]; // L2607
            {
                let (lo2608, hi2608) = (1, imax - imin); // L2608
                for ib_ in lo2608..=hi2608 {
                    ib = ib_;
                    i = imax - ib; // L2609
                    if f[ix_f(3, i)].abs() > 1.0e20_f32 {
                        // L2610
                        f[ix_f(3, i)] = 0.0_f32; // L2611
                    } else if i == 2 && imin == 2 {
                        // L2612
                        f[ix_f(3, i)] = (f[ix_f(3, i)]
                            - (f[ix_f(4, i)] - f[ix_f(4, i - 1)])
                                * f[ix_f(3, i + 1)])
                            / f[ix_f(2, i)]; // L2613
                    } else {
                        f[ix_f(3, i)] = (f[ix_f(3, i)]
                            - f[ix_f(4, i)] * f[ix_f(3, i + 1)])
                            / f[ix_f(2, i)]; // L2615
                    }
                }
                ib = if lo2608 <= hi2608 { hi2608 + 1 } else { lo2608 };
            }
            f[ix_f(4, 1)] = x[1 as usize] - x[0 as usize]; // L2619
            f[ix_f(4, n - 1)] = x[(n - 1) as usize] - x[(n - 1 - 1) as usize]; // L2620
            if k_bc1 <= 0 || k_bc1 > 7 {
                // L2622
                f[ix_f(3, 1)] = (f[ix_f(3, 2)]
                    * (f[ix_f(4, 1)] + f[ix_f(4, 2)])
                    - f[ix_f(3, 3)] * f[ix_f(4, 1)])
                    / f[ix_f(4, 2)]; // L2623
            }
            if k_bcn <= 0 || k_bcn > 7 {
                // L2626
                f[ix_f(3, n)] = f[ix_f(3, n - 1)]
                    + (f[ix_f(3, n - 1)] - f[ix_f(3, n - 2)])
                        * f[ix_f(4, n - 1)]
                        / f[ix_f(4, n - 2)]; // L2627
            }
        }
        {
            let (lo2632, hi2632) = (1, n - 1); // L2632
            for i_ in lo2632..=hi2632 {
                i = i_;
                f[ix_f(2, i)] = (f[ix_f(1, i + 1)] - f[ix_f(1, i)])
                    / f[ix_f(4, i)]
                    - f[ix_f(4, i)]
                        * (f[ix_f(3, i + 1)] + 2.0_f32 * f[ix_f(3, i)]); // L2633
                f[ix_f(4, i)] =
                    (f[ix_f(3, i + 1)] - f[ix_f(3, i)]) / f[ix_f(4, i)]; // L2635
                f[ix_f(3, i)] = 6.0_f32 * f[ix_f(3, i)]; // L2636
                f[ix_f(4, i)] = 6.0_f32 * f[ix_f(4, i)]; // L2637
            }
            i = if lo2632 <= hi2632 { hi2632 + 1 } else { lo2632 };
        }
        if k_bc1 == -1 {
            // L2639
            f[ix_f(2, n)] = f[ix_f(2, 1)]; // L2640
            f[ix_f(3, n)] = f[ix_f(3, 1)]; // L2641
            f[ix_f(4, n)] = f[ix_f(4, 1)]; // L2642
        } else {
            hn = x[(n - 1) as usize] - x[(n - 1 - 1) as usize]; // L2644
            f[ix_f(2, n)] = f[ix_f(2, n - 1)]
                + hn * (f[ix_f(3, n - 1)] + 0.5_f32 * hn * f[ix_f(4, n - 1)]); // L2645
            f[ix_f(3, n)] = f[ix_f(3, n - 1)] + hn * f[ix_f(4, n - 1)]; // L2646
            f[ix_f(4, n)] = f[ix_f(4, n - 1)]; // L2647
            if k_bcn == 1 || k_bcn == 3 || k_bcn == 5 {
                // L2648
                f[ix_f(2, n)] = an; // L2649
            } else if k_bcn == 2 || k_bcn == 4 || k_bcn == 6 {
                // L2650
                f[ix_f(3, n)] = bn; // L2651
            }
        }
    }
}

/// `fvbicub` (`bicub_sg.f:938-1513`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn fvbicub(
    ict: &[i32],
    ivec: i32,
    ivecd: i32,
    fval: &mut [f32],
    ii: &[i32],
    jj: &[i32],
    xparam: &[f32],
    yparam: &[f32],
    hx: &[f32],
    hxi: &[f32],
    hy: &[f32],
    hyi: &[f32],
    f1: &[f32],
    inf2: i32,
    ny: i32,
) {
    let mut v: i32 = 0;
    // Deferred bug #1406: `z36th` is declared integer upstream (bicub_sg.f:978).
    let mut z36th: i32 = 0;
    let mut iadr: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut sum: f32 = 0.0_f32;
    let mut xp: f32 = 0.0_f32;
    let mut yp: f32 = 0.0_f32;
    let mut xpi: f32 = 0.0_f32;
    let mut ypi: f32 = 0.0_f32;
    let mut xp2: f32 = 0.0_f32;
    let mut yp2: f32 = 0.0_f32;
    let mut xpi2: f32 = 0.0_f32;
    let mut ypi2: f32 = 0.0_f32;
    let mut cx: f32 = 0.0_f32;
    let mut cy: f32 = 0.0_f32;
    let mut cyd: f32 = 0.0_f32;
    let mut cxi: f32 = 0.0_f32;
    let mut cyi: f32 = 0.0_f32;
    let mut cydi: f32 = 0.0_f32;
    let mut hx2: f32 = 0.0_f32;
    let mut hy2: f32 = 0.0_f32;
    let mut cxd: f32 = 0.0_f32;
    let mut cxdi: f32 = 0.0_f32;
    let sixth: f32 = 0.166666666666666667_f32;
    let ix_fval = move |a: i32, b: i32| (a - 1 + ivecd * (b - 1)) as usize;
    let ix_fin = move |a: i32, b: i32, c: i32| {
        (a + (3 - 0 + 1) * (b - 1 + inf2 * (c - 1))) as usize
    };
    z36th = (sixth * sixth) as i32; // L991
    iadr = 0; // L992
    if ict[0 as usize] <= 2 {
        // L994
        if ict[0 as usize] == 1 {
            // L998
            iadr = iadr + 1; // L1002
            {
                let (lo1003, hi1003) = (1, ivec); // L1003
                for v_ in lo1003..=hi1003 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1004
                    j = jj[(v - 1) as usize]; // L1005
                    xp = xparam[(v - 1) as usize]; // L1009
                    xpi = 1.0_f32 - xp; // L1010
                    xp2 = xp * xp; // L1011
                    xpi2 = xpi * xpi; // L1012
                    cx = xp * (xp2 - 1.0_f32); // L1014
                    cxi = xpi * (xpi2 - 1.0_f32); // L1015
                    hx2 = hx[(v - 1) as usize] * hx[(v - 1) as usize]; // L1016
                    yp = yparam[(v - 1) as usize]; // L1020
                    ypi = 1.0_f32 - yp; // L1021
                    yp2 = yp * yp; // L1022
                    ypi2 = ypi * ypi; // L1023
                    cy = yp * (yp2 - 1.0_f32); // L1025
                    cyi = ypi * (ypi2 - 1.0_f32); // L1026
                    hy2 = hy[(v - 1) as usize] * hy[(v - 1) as usize]; // L1027
                    sum = xpi
                        * (ypi * f1[ix_fin(0, i, j)]
                            + yp * f1[ix_fin(0, i, j + 1)])
                        + xp * (ypi * f1[ix_fin(0, i + 1, j)]
                            + yp * f1[ix_fin(0, i + 1, j + 1)]); // L1029
                    sum = sum
                        + sixth
                            * hx2
                            * (cxi
                                * (ypi * f1[ix_fin(1, i, j)]
                                    + yp * f1[ix_fin(1, i, j + 1)])
                                + cx * (ypi * f1[ix_fin(1, i + 1, j)]
                                    + yp * f1[ix_fin(1, i + 1, j + 1)])); // L1032
                    sum = sum
                        + sixth
                            * hy2
                            * (xpi
                                * (cyi * f1[ix_fin(2, i, j)]
                                    + cy * f1[ix_fin(2, i, j + 1)])
                                + xp * (cyi * f1[ix_fin(2, i + 1, j)]
                                    + cy * f1[ix_fin(2, i + 1, j + 1)])); // L1036
                    sum = sum
                        + (z36th as f32)
                            * hx2
                            * hy2
                            * (cxi
                                * (cyi * f1[ix_fin(3, i, j)]
                                    + cy * f1[ix_fin(3, i, j + 1)])
                                + cx * (cyi * f1[ix_fin(3, i + 1, j)]
                                    + cy * f1[ix_fin(3, i + 1, j + 1)])); // L1040
                    fval[ix_fval(v, iadr)] = sum; // L1044
                }
                v = if lo1003 <= hi1003 { hi1003 + 1 } else { lo1003 };
            }
        }
        if ict[1 as usize] == 1 {
            // L1048
            iadr = iadr + 1; // L1052
            {
                let (lo1053, hi1053) = (1, ivec); // L1053
                for v_ in lo1053..=hi1053 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1054
                    j = jj[(v - 1) as usize]; // L1055
                    xp = xparam[(v - 1) as usize]; // L1059
                    xpi = 1.0_f32 - xp; // L1060
                    xp2 = xp * xp; // L1061
                    xpi2 = xpi * xpi; // L1062
                    cxd = 3.0_f32 * xp2 - 1.0_f32; // L1064
                    cxdi = -(3.0_f32 * xpi2) + 1.0_f32; // L1065
                    yp = yparam[(v - 1) as usize]; // L1069
                    ypi = 1.0_f32 - yp; // L1070
                    yp2 = yp * yp; // L1071
                    ypi2 = ypi * ypi; // L1072
                    cy = yp * (yp2 - 1.0_f32); // L1074
                    cyi = ypi * (ypi2 - 1.0_f32); // L1075
                    hy2 = hy[(v - 1) as usize] * hy[(v - 1) as usize]; // L1076
                    sum = hxi[(v - 1) as usize]
                        * (-(ypi * f1[ix_fin(0, i, j)]
                            + yp * f1[ix_fin(0, i, j + 1)])
                            + (ypi * f1[ix_fin(0, i + 1, j)]
                                + yp * f1[ix_fin(0, i + 1, j + 1)])); // L1078
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * (cxdi
                                * (ypi * f1[ix_fin(1, i, j)]
                                    + yp * f1[ix_fin(1, i, j + 1)])
                                + cxd
                                    * (ypi * f1[ix_fin(1, i + 1, j)]
                                        + yp * f1[ix_fin(1, i + 1, j + 1)])); // L1082
                    sum = sum
                        + sixth
                            * hxi[(v - 1) as usize]
                            * hy2
                            * (-(cyi * f1[ix_fin(2, i, j)]
                                + cy * f1[ix_fin(2, i, j + 1)])
                                + (cyi * f1[ix_fin(2, i + 1, j)]
                                    + cy * f1[ix_fin(2, i + 1, j + 1)])); // L1086
                    sum = sum
                        + (z36th as f32)
                            * hx[(v - 1) as usize]
                            * hy2
                            * (cxdi
                                * (cyi * f1[ix_fin(3, i, j)]
                                    + cy * f1[ix_fin(3, i, j + 1)])
                                + cxd
                                    * (cyi * f1[ix_fin(3, i + 1, j)]
                                        + cy * f1[ix_fin(3, i + 1, j + 1)])); // L1090
                    fval[ix_fval(v, iadr)] = sum; // L1094
                }
                v = if lo1053 <= hi1053 { hi1053 + 1 } else { lo1053 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1098
            iadr = iadr + 1; // L1102
            {
                let (lo1103, hi1103) = (1, ivec); // L1103
                for v_ in lo1103..=hi1103 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1104
                    j = jj[(v - 1) as usize]; // L1105
                    xp = xparam[(v - 1) as usize]; // L1109
                    xpi = 1.0_f32 - xp; // L1110
                    xp2 = xp * xp; // L1111
                    xpi2 = xpi * xpi; // L1112
                    cx = xp * (xp2 - 1.0_f32); // L1114
                    cxi = xpi * (xpi2 - 1.0_f32); // L1115
                    hx2 = hx[(v - 1) as usize] * hx[(v - 1) as usize]; // L1116
                    yp = yparam[(v - 1) as usize]; // L1120
                    ypi = 1.0_f32 - yp; // L1121
                    yp2 = yp * yp; // L1122
                    ypi2 = ypi * ypi; // L1123
                    cyd = 3.0_f32 * yp2 - 1.0_f32; // L1125
                    cydi = -(3.0_f32 * ypi2) + 1.0_f32; // L1126
                    sum = hyi[(v - 1) as usize]
                        * (xpi
                            * (-f1[ix_fin(0, i, j)] + f1[ix_fin(0, i, j + 1)])
                            + xp * (-f1[ix_fin(0, i + 1, j)]
                                + f1[ix_fin(0, i + 1, j + 1)])); // L1128
                    sum = sum
                        + sixth
                            * hx2
                            * hyi[(v - 1) as usize]
                            * (cxi
                                * (-f1[ix_fin(1, i, j)]
                                    + f1[ix_fin(1, i, j + 1)])
                                + cx * (-f1[ix_fin(1, i + 1, j)]
                                    + f1[ix_fin(1, i + 1, j + 1)])); // L1132
                    sum = sum
                        + sixth
                            * hy[(v - 1) as usize]
                            * (xpi
                                * (cydi * f1[ix_fin(2, i, j)]
                                    + cyd * f1[ix_fin(2, i, j + 1)])
                                + xp * (cydi * f1[ix_fin(2, i + 1, j)]
                                    + cyd * f1[ix_fin(2, i + 1, j + 1)])); // L1136
                    sum = sum
                        + (z36th as f32)
                            * hx2
                            * hy[(v - 1) as usize]
                            * (cxi
                                * (cydi * f1[ix_fin(3, i, j)]
                                    + cyd * f1[ix_fin(3, i, j + 1)])
                                + cx * (cydi * f1[ix_fin(3, i + 1, j)]
                                    + cyd * f1[ix_fin(3, i + 1, j + 1)])); // L1140
                    fval[ix_fval(v, iadr)] = sum; // L1144
                }
                v = if lo1103 <= hi1103 { hi1103 + 1 } else { lo1103 };
            }
        }
        if ict[3 as usize] == 1 {
            // L1148
            iadr = iadr + 1; // L1152
            {
                let (lo1153, hi1153) = (1, ivec); // L1153
                for v_ in lo1153..=hi1153 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1154
                    j = jj[(v - 1) as usize]; // L1155
                    xp = xparam[(v - 1) as usize]; // L1159
                    xpi = 1.0_f32 - xp; // L1160
                    yp = yparam[(v - 1) as usize]; // L1164
                    ypi = 1.0_f32 - yp; // L1165
                    yp2 = yp * yp; // L1166
                    ypi2 = ypi * ypi; // L1167
                    cy = yp * (yp2 - 1.0_f32); // L1169
                    cyi = ypi * (ypi2 - 1.0_f32); // L1170
                    hy2 = hy[(v - 1) as usize] * hy[(v - 1) as usize]; // L1171
                    sum = xpi
                        * (ypi * f1[ix_fin(1, i, j)]
                            + yp * f1[ix_fin(1, i, j + 1)])
                        + xp * (ypi * f1[ix_fin(1, i + 1, j)]
                            + yp * f1[ix_fin(1, i + 1, j + 1)]); // L1173
                    sum = sum
                        + sixth
                            * hy2
                            * (xpi
                                * (cyi * f1[ix_fin(3, i, j)]
                                    + cy * f1[ix_fin(3, i, j + 1)])
                                + xp * (cyi * f1[ix_fin(3, i + 1, j)]
                                    + cy * f1[ix_fin(3, i + 1, j + 1)])); // L1177
                    fval[ix_fval(v, iadr)] = sum; // L1181
                }
                v = if lo1153 <= hi1153 { hi1153 + 1 } else { lo1153 };
            }
        }
        if ict[4 as usize] == 1 {
            // L1185
            iadr = iadr + 1; // L1189
            {
                let (lo1190, hi1190) = (1, ivec); // L1190
                for v_ in lo1190..=hi1190 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1191
                    j = jj[(v - 1) as usize]; // L1192
                    xp = xparam[(v - 1) as usize]; // L1196
                    xpi = 1.0_f32 - xp; // L1197
                    xp2 = xp * xp; // L1198
                    xpi2 = xpi * xpi; // L1199
                    cx = xp * (xp2 - 1.0_f32); // L1201
                    cxi = xpi * (xpi2 - 1.0_f32); // L1202
                    hx2 = hx[(v - 1) as usize] * hx[(v - 1) as usize]; // L1203
                    yp = yparam[(v - 1) as usize]; // L1207
                    ypi = 1.0_f32 - yp; // L1208
                    sum = xpi
                        * (ypi * f1[ix_fin(2, i, j)]
                            + yp * f1[ix_fin(2, i, j + 1)])
                        + xp * (ypi * f1[ix_fin(2, i + 1, j)]
                            + yp * f1[ix_fin(2, i + 1, j + 1)]); // L1210
                    sum = sum
                        + sixth
                            * hx2
                            * (cxi
                                * (ypi * f1[ix_fin(3, i, j)]
                                    + yp * f1[ix_fin(3, i, j + 1)])
                                + cx * (ypi * f1[ix_fin(3, i + 1, j)]
                                    + yp * f1[ix_fin(3, i + 1, j + 1)])); // L1214
                    fval[ix_fval(v, iadr)] = sum; // L1218
                }
                v = if lo1190 <= hi1190 { hi1190 + 1 } else { lo1190 };
            }
        }
        if ict[5 as usize] == 1 {
            // L1222
            iadr = iadr + 1; // L1226
            {
                let (lo1227, hi1227) = (1, ivec); // L1227
                for v_ in lo1227..=hi1227 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1228
                    j = jj[(v - 1) as usize]; // L1229
                    xp = xparam[(v - 1) as usize]; // L1233
                    xpi = 1.0_f32 - xp; // L1234
                    xp2 = xp * xp; // L1235
                    xpi2 = xpi * xpi; // L1236
                    cxd = 3.0_f32 * xp2 - 1.0_f32; // L1238
                    cxdi = -(3.0_f32 * xpi2) + 1.0_f32; // L1239
                    yp = yparam[(v - 1) as usize]; // L1243
                    ypi = 1.0_f32 - yp; // L1244
                    yp2 = yp * yp; // L1245
                    ypi2 = ypi * ypi; // L1246
                    cyd = 3.0_f32 * yp2 - 1.0_f32; // L1248
                    cydi = -(3.0_f32 * ypi2) + 1.0_f32; // L1249
                    sum = hxi[(v - 1) as usize]
                        * hyi[(v - 1) as usize]
                        * (f1[ix_fin(0, i, j)]
                            - f1[ix_fin(0, i, j + 1)]
                            - f1[ix_fin(0, i + 1, j)]
                            + f1[ix_fin(0, i + 1, j + 1)]); // L1251
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * hyi[(v - 1) as usize]
                            * (cxdi
                                * (-f1[ix_fin(1, i, j)]
                                    + f1[ix_fin(1, i, j + 1)])
                                + cxd
                                    * (-f1[ix_fin(1, i + 1, j)]
                                        + f1[ix_fin(1, i + 1, j + 1)])); // L1255
                    sum = sum
                        + sixth
                            * hxi[(v - 1) as usize]
                            * hy[(v - 1) as usize]
                            * (-(cydi * f1[ix_fin(2, i, j)]
                                + cyd * f1[ix_fin(2, i, j + 1)])
                                + (cydi * f1[ix_fin(2, i + 1, j)]
                                    + cyd * f1[ix_fin(2, i + 1, j + 1)])); // L1259
                    sum = sum
                        + (z36th as f32)
                            * hx[(v - 1) as usize]
                            * hy[(v - 1) as usize]
                            * (cxdi
                                * (cydi * f1[ix_fin(3, i, j)]
                                    + cyd * f1[ix_fin(3, i, j + 1)])
                                + cxd
                                    * (cydi * f1[ix_fin(3, i + 1, j)]
                                        + cyd * f1[ix_fin(3, i + 1, j + 1)])); // L1263
                    fval[ix_fval(v, iadr)] = sum; // L1267
                }
                v = if lo1227 <= hi1227 { hi1227 + 1 } else { lo1227 };
            }
        }
    } else if ict[0 as usize] == 3 {
        // L1273
        if ict[1 as usize] == 1 {
            // L1274
            iadr = iadr + 1; // L1276
            {
                let (lo1277, hi1277) = (1, ivec); // L1277
                for v_ in lo1277..=hi1277 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1278
                    j = jj[(v - 1) as usize]; // L1279
                    yp = yparam[(v - 1) as usize]; // L1280
                    ypi = 1.0_f32 - yp; // L1281
                    yp2 = yp * yp; // L1282
                    ypi2 = ypi * ypi; // L1283
                    cy = yp * (yp2 - 1.0_f32); // L1284
                    cyi = ypi * (ypi2 - 1.0_f32); // L1285
                    hy2 = hy[(v - 1) as usize] * hy[(v - 1) as usize]; // L1286
                    sum = hxi[(v - 1) as usize]
                        * (-(ypi * f1[ix_fin(1, i, j)]
                            + yp * f1[ix_fin(1, i, j + 1)])
                            + (ypi * f1[ix_fin(1, i + 1, j)]
                                + yp * f1[ix_fin(1, i + 1, j + 1)])); // L1287
                    sum = sum
                        + sixth
                            * hy2
                            * hxi[(v - 1) as usize]
                            * (-(cyi * f1[ix_fin(3, i, j)]
                                + cy * f1[ix_fin(3, i, j + 1)])
                                + (cyi * f1[ix_fin(3, i + 1, j)]
                                    + cy * f1[ix_fin(3, i + 1, j + 1)])); // L1291
                    fval[ix_fval(v, iadr)] = sum; // L1295
                }
                v = if lo1277 <= hi1277 { hi1277 + 1 } else { lo1277 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1299
            iadr = iadr + 1; // L1301
            {
                let (lo1302, hi1302) = (1, ivec); // L1302
                for v_ in lo1302..=hi1302 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1303
                    j = jj[(v - 1) as usize]; // L1304
                    xp = xparam[(v - 1) as usize]; // L1305
                    xpi = 1.0_f32 - xp; // L1306
                    yp = yparam[(v - 1) as usize]; // L1307
                    ypi = 1.0_f32 - yp; // L1308
                    yp2 = yp * yp; // L1309
                    ypi2 = ypi * ypi; // L1310
                    cyd = 3.0_f32 * yp2 - 1.0_f32; // L1311
                    cydi = -(3.0_f32 * ypi2) + 1.0_f32; // L1312
                    sum = hyi[(v - 1) as usize]
                        * (xpi
                            * (-f1[ix_fin(1, i, j)] + f1[ix_fin(1, i, j + 1)])
                            + xp * (-f1[ix_fin(1, i + 1, j)]
                                + f1[ix_fin(1, i + 1, j + 1)])); // L1314
                    sum = sum
                        + sixth
                            * hy[(v - 1) as usize]
                            * (xpi
                                * (cydi * f1[ix_fin(3, i, j)]
                                    + cyd * f1[ix_fin(3, i, j + 1)])
                                + xp * (cydi * f1[ix_fin(3, i + 1, j)]
                                    + cyd * f1[ix_fin(3, i + 1, j + 1)])); // L1318
                    fval[ix_fval(v, iadr)] = sum; // L1322
                }
                v = if lo1302 <= hi1302 { hi1302 + 1 } else { lo1302 };
            }
        }
        if ict[3 as usize] == 1 {
            // L1326
            iadr = iadr + 1; // L1328
            {
                let (lo1329, hi1329) = (1, ivec); // L1329
                for v_ in lo1329..=hi1329 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1330
                    j = jj[(v - 1) as usize]; // L1331
                    xp = xparam[(v - 1) as usize]; // L1332
                    xpi = 1.0_f32 - xp; // L1333
                    xp2 = xp * xp; // L1334
                    xpi2 = xpi * xpi; // L1335
                    cxd = 3.0_f32 * xp2 - 1.0_f32; // L1336
                    cxdi = -(3.0_f32 * xpi2) + 1.0_f32; // L1337
                    yp = yparam[(v - 1) as usize]; // L1338
                    ypi = 1.0_f32 - yp; // L1339
                    sum = hxi[(v - 1) as usize]
                        * (-(ypi * f1[ix_fin(2, i, j)]
                            + yp * f1[ix_fin(2, i, j + 1)])
                            + (ypi * f1[ix_fin(2, i + 1, j)]
                                + yp * f1[ix_fin(2, i + 1, j + 1)])); // L1341
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * (cxdi
                                * (ypi * f1[ix_fin(3, i, j)]
                                    + yp * f1[ix_fin(3, i, j + 1)])
                                + cxd
                                    * (ypi * f1[ix_fin(3, i + 1, j)]
                                        + yp * f1[ix_fin(3, i + 1, j + 1)])); // L1345
                    fval[ix_fval(v, iadr)] = sum; // L1349
                }
                v = if lo1329 <= hi1329 { hi1329 + 1 } else { lo1329 };
            }
        }
        if ict[4 as usize] == 1 {
            // L1353
            iadr = iadr + 1; // L1355
            {
                let (lo1356, hi1356) = (1, ivec); // L1356
                for v_ in lo1356..=hi1356 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1357
                    j = jj[(v - 1) as usize]; // L1358
                    xp = xparam[(v - 1) as usize]; // L1360
                    xpi = 1.0_f32 - xp; // L1361
                    xp2 = xp * xp; // L1362
                    xpi2 = xpi * xpi; // L1363
                    cx = xp * (xp2 - 1.0_f32); // L1365
                    cxi = xpi * (xpi2 - 1.0_f32); // L1366
                    hx2 = hx[(v - 1) as usize] * hx[(v - 1) as usize]; // L1367
                    sum = hyi[(v - 1) as usize]
                        * (xpi
                            * (-f1[ix_fin(2, i, j)] + f1[ix_fin(2, i, j + 1)])
                            + xp * (-f1[ix_fin(2, i + 1, j)]
                                + f1[ix_fin(2, i + 1, j + 1)])); // L1369
                    sum = sum
                        + sixth
                            * hx2
                            * hyi[(v - 1) as usize]
                            * (cxi
                                * (-f1[ix_fin(3, i, j)]
                                    + f1[ix_fin(3, i, j + 1)])
                                + cx * (-f1[ix_fin(3, i + 1, j)]
                                    + f1[ix_fin(3, i + 1, j + 1)])); // L1373
                    fval[ix_fval(v, iadr)] = sum; // L1377
                }
                v = if lo1356 <= hi1356 { hi1356 + 1 } else { lo1356 };
            }
        }
    } else if ict[0 as usize] == 4 {
        // L1384
        if ict[1 as usize] == 1 {
            // L1385
            iadr = iadr + 1; // L1387
            {
                let (lo1388, hi1388) = (1, ivec); // L1388
                for v_ in lo1388..=hi1388 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1389
                    j = jj[(v - 1) as usize]; // L1390
                    yp = yparam[(v - 1) as usize]; // L1391
                    ypi = 1.0_f32 - yp; // L1392
                    yp2 = yp * yp; // L1393
                    ypi2 = ypi * ypi; // L1394
                    cyd = 3.0_f32 * yp2 - 1.0_f32; // L1395
                    cydi = -(3.0_f32 * ypi2) + 1.0_f32; // L1396
                    sum = hxi[(v - 1) as usize]
                        * hyi[(v - 1) as usize]
                        * (f1[ix_fin(1, i, j)] - f1[ix_fin(1, i, j + 1)]
                            + (-f1[ix_fin(1, i + 1, j)]
                                + f1[ix_fin(1, i + 1, j + 1)])); // L1398
                    sum = sum
                        + sixth
                            * hy[(v - 1) as usize]
                            * hxi[(v - 1) as usize]
                            * (-(cydi * f1[ix_fin(3, i, j)]
                                + cyd * f1[ix_fin(3, i, j + 1)])
                                + (cydi * f1[ix_fin(3, i + 1, j)]
                                    + cyd * f1[ix_fin(3, i + 1, j + 1)])); // L1402
                    fval[ix_fval(v, iadr)] = sum; // L1406
                }
                v = if lo1388 <= hi1388 { hi1388 + 1 } else { lo1388 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1410
            iadr = iadr + 1; // L1412
            {
                let (lo1413, hi1413) = (1, ivec); // L1413
                for v_ in lo1413..=hi1413 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1414
                    j = jj[(v - 1) as usize]; // L1415
                    xp = xparam[(v - 1) as usize]; // L1417
                    xpi = 1.0_f32 - xp; // L1418
                    yp = yparam[(v - 1) as usize]; // L1419
                    ypi = 1.0_f32 - yp; // L1420
                    sum = xpi
                        * (ypi * f1[ix_fin(3, i, j)]
                            + yp * f1[ix_fin(3, i, j + 1)])
                        + xp * (ypi * f1[ix_fin(3, i + 1, j)]
                            + yp * f1[ix_fin(3, i + 1, j + 1)]); // L1422
                    fval[ix_fval(v, iadr)] = sum; // L1425
                }
                v = if lo1413 <= hi1413 { hi1413 + 1 } else { lo1413 };
            }
        }
        if ict[3 as usize] == 1 {
            // L1429
            iadr = iadr + 1; // L1431
            {
                let (lo1432, hi1432) = (1, ivec); // L1432
                for v_ in lo1432..=hi1432 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1433
                    j = jj[(v - 1) as usize]; // L1434
                    xp = xparam[(v - 1) as usize]; // L1436
                    xpi = 1.0_f32 - xp; // L1437
                    xp2 = xp * xp; // L1438
                    xpi2 = xpi * xpi; // L1439
                    cxd = 3.0_f32 * xp2 - 1.0_f32; // L1441
                    cxdi = -(3.0_f32 * xpi2) + 1.0_f32; // L1442
                    sum = hyi[(v - 1) as usize]
                        * hxi[(v - 1) as usize]
                        * (f1[ix_fin(2, i, j)] - f1[ix_fin(2, i, j + 1)]
                            + (-f1[ix_fin(2, i + 1, j)]
                                + f1[ix_fin(2, i + 1, j + 1)])); // L1444
                    sum = sum
                        + sixth
                            * hx[(v - 1) as usize]
                            * hyi[(v - 1) as usize]
                            * (cxdi
                                * (-f1[ix_fin(3, i, j)]
                                    + f1[ix_fin(3, i, j + 1)])
                                + cxd
                                    * (-f1[ix_fin(3, i + 1, j)]
                                        + f1[ix_fin(3, i + 1, j + 1)])); // L1448
                    fval[ix_fval(v, iadr)] = sum; // L1452
                }
                v = if lo1432 <= hi1432 { hi1432 + 1 } else { lo1432 };
            }
        }
    } else if ict[0 as usize] == 5 {
        // L1459
        if ict[1 as usize] == 1 {
            // L1460
            iadr = iadr + 1; // L1462
            {
                let (lo1463, hi1463) = (1, ivec); // L1463
                for v_ in lo1463..=hi1463 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1464
                    j = jj[(v - 1) as usize]; // L1465
                    yp = yparam[(v - 1) as usize]; // L1467
                    ypi = 1.0_f32 - yp; // L1468
                    sum = hxi[(v - 1) as usize]
                        * (-(ypi * f1[ix_fin(3, i, j)]
                            + yp * f1[ix_fin(3, i, j + 1)])
                            + (ypi * f1[ix_fin(3, i + 1, j)]
                                + yp * f1[ix_fin(3, i + 1, j + 1)])); // L1470
                    fval[ix_fval(v, iadr)] = sum; // L1474
                }
                v = if lo1463 <= hi1463 { hi1463 + 1 } else { lo1463 };
            }
        }
        if ict[2 as usize] == 1 {
            // L1478
            iadr = iadr + 1; // L1480
            {
                let (lo1481, hi1481) = (1, ivec); // L1481
                for v_ in lo1481..=hi1481 {
                    v = v_;
                    i = ii[(v - 1) as usize]; // L1482
                    j = jj[(v - 1) as usize]; // L1483
                    xp = xparam[(v - 1) as usize]; // L1485
                    xpi = 1.0_f32 - xp; // L1486
                    sum = hyi[(v - 1) as usize]
                        * (xpi
                            * (-f1[ix_fin(3, i, j)] + f1[ix_fin(3, i, j + 1)])
                            + xp * (-f1[ix_fin(3, i + 1, j)]
                                + f1[ix_fin(3, i + 1, j + 1)])); // L1488
                    fval[ix_fval(v, iadr)] = sum; // L1492
                }
                v = if lo1481 <= hi1481 { hi1481 + 1 } else { lo1481 };
            }
        }
    } else if ict[0 as usize] == 6 {
        // L1499
        iadr = iadr + 1; // L1501
        {
            let (lo1502, hi1502) = (1, ivec); // L1502
            for v_ in lo1502..=hi1502 {
                v = v_;
                i = ii[(v - 1) as usize]; // L1503
                j = jj[(v - 1) as usize]; // L1504
                sum = hxi[(v - 1) as usize]
                    * hyi[(v - 1) as usize]
                    * (f1[ix_fin(3, i, j)] - f1[ix_fin(3, i, j + 1)]
                        + (-f1[ix_fin(3, i + 1, j)]
                            + f1[ix_fin(3, i + 1, j + 1)])); // L1505
                fval[ix_fval(v, iadr)] = sum; // L1508
            }
            v = if lo1502 <= hi1502 { hi1502 + 1 } else { lo1502 };
        }
    }
}

/// `herm2xy` (`bicub_sg.f:1521-1657`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn herm2xy(
    xget: f32,
    yget: f32,
    x: &[f32],
    nx: i32,
    y: &[f32],
    ny: i32,
    ilinx: i32,
    iliny: i32,
    mut i: i32,
    mut j: i32,
) -> (i32, i32, f32, f32, f32, f32, f32, f32, i32) {
    let mut zxget: f32 = 0.0_f32;
    let mut zyget: f32 = 0.0_f32;
    let mut zxtol: f32 = 0.0_f32;
    let mut zytol: f32 = 0.0_f32;
    let mut nxm: i32 = 0;
    let mut nym: i32 = 0;
    let mut ii: i32 = 0;
    let mut jj: i32 = 0;
    let mut xparam: f32 = 0.0_f32;
    let mut yparam: f32 = 0.0_f32;
    let mut hx: f32 = 0.0_f32;
    let mut hxi: f32 = 0.0_f32;
    let mut hy: f32 = 0.0_f32;
    let mut hyi: f32 = 0.0_f32;
    let mut ier: i32 = 0;
    ier = 0; // L1562
    zxget = xget; // L1566
    zyget = yget; // L1567
    if xget < x[0 as usize] || xget > x[(nx - 1) as usize] {
        // L1568
        // fmax operand order: maxss %xmm2,%xmm1 at bicub_sg.o:0x1c35 (dest = |x(1)|, src = |x(nx)|), MESA 26.4.1 build.
        zxtol =
            4.0e-7_f32 * fmax(x[0 as usize].abs(), x[(nx - 1) as usize].abs()); // L1569
        if xget < x[0 as usize] - zxtol || xget > x[(nx - 1) as usize] + zxtol {
            // L1570
            ier = 1; // L1571
        } else {
            if xget < x[0 as usize] {
                // L1577
                zxget = x[0 as usize]; // L1578
            } else {
                zxget = x[(nx - 1) as usize]; // L1580
            }
        }
    }
    if yget < y[0 as usize] || yget > y[(ny - 1) as usize] {
        // L1584
        // fmax operand order: maxss %xmm5,%xmm2 at bicub_sg.o:0x1c74 (dest = |y(1)|, src = |y(ny)|), MESA 26.4.1 build.
        zytol =
            4.0e-7_f32 * fmax(y[0 as usize].abs(), y[(ny - 1) as usize].abs()); // L1585
        if yget < y[0 as usize] - zytol || yget > y[(ny - 1) as usize] + zytol {
            // L1586
            ier = 1; // L1587
        } else {
            if yget < y[0 as usize] {
                // L1593
                zyget = y[0 as usize]; // L1594
            } else {
                zyget = y[(ny - 1) as usize]; // L1596
            }
        }
    }
    if ier != 0 {
        // L1600
        return (i, j, xparam, yparam, hx, hxi, hy, hyi, ier); // L1600
    }
    nxm = nx - 1; // L1604
    nym = ny - 1; // L1605
    if ilinx == 1 {
        // L1607
        ii = ((1 as f32)
            + (nxm as f32) * (zxget - x[0 as usize])
                / (x[(nx - 1) as usize] - x[0 as usize])) as i32; // L1608
        i = imin(nxm, ii); // L1609
        if zxget < x[(i - 1) as usize] {
            // L1610
            i = i - 1; // L1611
        } else if zxget > x[(i + 1 - 1) as usize] {
            // L1612
            i = i + 1; // L1613
        }
    } else {
        if 1 <= i && i < nxm {
            // L1616
            if x[(i - 1) as usize] <= zxget && zxget <= x[(i + 1 - 1) as usize]
            { // L1617
            } else {
                {
                    let o1620_0 = zonfind(x, nx, zxget, i); // L1620
                    i = o1620_0;
                }
            }
        } else {
            {
                let o1623_0 = zonfind(x, nx, zxget, i); // L1623
                i = o1623_0;
            }
        }
    }
    if iliny == 1 {
        // L1627
        jj = ((1 as f32)
            + (nym as f32) * (zyget - y[0 as usize])
                / (y[(ny - 1) as usize] - y[0 as usize])) as i32; // L1628
        j = imin(nym, jj); // L1629
        if zyget < y[(j - 1) as usize] {
            // L1630
            j = j - 1; // L1631
        } else if zyget > y[(j + 1 - 1) as usize] {
            // L1632
            j = j + 1; // L1633
        }
    } else {
        if 1 <= j && j < nym {
            // L1636
            if y[(j - 1) as usize] <= zyget && zyget <= y[(j + 1 - 1) as usize]
            { // L1637
            } else {
                {
                    let o1640_0 = zonfind(y, ny, zyget, j); // L1640
                    j = o1640_0;
                }
            }
        } else {
            {
                let o1643_0 = zonfind(y, ny, zyget, j); // L1643
                j = o1643_0;
            }
        }
    }
    hx = x[(i + 1 - 1) as usize] - x[(i - 1) as usize]; // L1647
    hy = y[(j + 1 - 1) as usize] - y[(j - 1) as usize]; // L1648
    hxi = 1.0_f32 / hx; // L1650
    hyi = 1.0_f32 / hy; // L1651
    xparam = (zxget - x[(i - 1) as usize]) * hxi; // L1653
    yparam = (zyget - y[(j - 1) as usize]) * hyi; // L1654
    (i, j, xparam, yparam, hx, hxi, hy, hyi, ier) // L1656
}

/// `herm2fcn` (`bicub_sg.f:1659-1857`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn herm2fcn(
    ict: &[i32],
    ivec: i32,
    ivecd: i32,
    fval: &mut [f32],
    ii: &[i32],
    jj: &[i32],
    xparam: &[f32],
    yparam: &[f32],
    hx: &[f32],
    hxi: &[f32],
    hy: &[f32],
    hyi: &[f32],
    fin: &[f32],
    inf2: i32,
    ny: i32,
) {
    let mut sum: f32 = 0.0_f32;
    let mut v: i32 = 0;
    let mut iadr: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut xp: f32 = 0.0_f32;
    let mut yp: f32 = 0.0_f32;
    let mut xpi: f32 = 0.0_f32;
    let mut ypi: f32 = 0.0_f32;
    let mut xp2: f32 = 0.0_f32;
    let mut yp2: f32 = 0.0_f32;
    let mut xpi2: f32 = 0.0_f32;
    let mut ypi2: f32 = 0.0_f32;
    let mut ax: f32 = 0.0_f32;
    let mut bx: f32 = 0.0_f32;
    let mut axbar: f32 = 0.0_f32;
    let mut bxbar: f32 = 0.0_f32;
    let mut ay: f32 = 0.0_f32;
    let mut by: f32 = 0.0_f32;
    let mut aybar: f32 = 0.0_f32;
    let mut bybar: f32 = 0.0_f32;
    let mut axp: f32 = 0.0_f32;
    let mut axbarp: f32 = 0.0_f32;
    let mut bxp: f32 = 0.0_f32;
    let mut bxbarp: f32 = 0.0_f32;
    let mut ayp: f32 = 0.0_f32;
    let mut aybarp: f32 = 0.0_f32;
    let mut bybarp: f32 = 0.0_f32;
    let mut byp: f32 = 0.0_f32;
    let ix_fin = move |a: i32, b: i32, c: i32| {
        (a + (3 - 0 + 1) * (b - 1 + inf2 * (c - 1))) as usize
    };
    let ix_fval = move |a: i32, b: i32| (a - 1 + ivecd * (b - 1)) as usize;
    {
        let (lo1714, hi1714) = (1, ivec); // L1714
        for v_ in lo1714..=hi1714 {
            v = v_;
            i = ii[(v - 1) as usize]; // L1715
            j = jj[(v - 1) as usize]; // L1716
            xp = xparam[(v - 1) as usize]; // L1720
            xpi = 1.0_f32 - xp; // L1721
            xp2 = xp * xp; // L1722
            xpi2 = xpi * xpi; // L1723
            ax = xp2 * (3.0_f32 - 2.0_f32 * xp); // L1724
            axbar = 1.0_f32 - ax; // L1725
            bx = -(xp2 * xpi); // L1726
            bxbar = xpi2 * xp; // L1727
            yp = yparam[(v - 1) as usize]; // L1731
            ypi = 1.0_f32 - yp; // L1732
            yp2 = yp * yp; // L1733
            ypi2 = ypi * ypi; // L1734
            ay = yp2 * (3.0_f32 - 2.0_f32 * yp); // L1735
            aybar = 1.0_f32 - ay; // L1736
            by = -(yp2 * ypi); // L1737
            bybar = ypi2 * yp; // L1738
            axp = 6.0_f32 * xp * xpi; // L1742
            axbarp = -axp; // L1743
            bxp = xp * (3.0_f32 * xp - 2.0_f32); // L1744
            bxbarp = xpi * (3.0_f32 * xpi - 2.0_f32); // L1745
            ayp = 6.0_f32 * yp * ypi; // L1747
            aybarp = -ayp; // L1748
            byp = yp * (3.0_f32 * yp - 2.0_f32); // L1749
            bybarp = ypi * (3.0_f32 * ypi - 2.0_f32); // L1750
            iadr = 0; // L1752
            if ict[0 as usize] == 1 {
                // L1756
                iadr = iadr + 1; // L1760
                sum = axbar
                    * (aybar * fin[ix_fin(0, i, j)]
                        + ay * fin[ix_fin(0, i, j + 1)])
                    + ax * (aybar * fin[ix_fin(0, i + 1, j)]
                        + ay * fin[ix_fin(0, i + 1, j + 1)]); // L1761
                sum = sum
                    + hx[(v - 1) as usize]
                        * (bxbar
                            * (aybar * fin[ix_fin(1, i, j)]
                                + ay * fin[ix_fin(1, i, j + 1)])
                            + bx * (aybar * fin[ix_fin(1, i + 1, j)]
                                + ay * fin[ix_fin(1, i + 1, j + 1)])); // L1764
                sum = sum
                    + hy[(v - 1) as usize]
                        * (axbar
                            * (bybar * fin[ix_fin(2, i, j)]
                                + by * fin[ix_fin(2, i, j + 1)])
                            + ax * (bybar * fin[ix_fin(2, i + 1, j)]
                                + by * fin[ix_fin(2, i + 1, j + 1)])); // L1768
                sum = sum
                    + hx[(v - 1) as usize]
                        * hy[(v - 1) as usize]
                        * (bxbar
                            * (bybar * fin[ix_fin(3, i, j)]
                                + by * fin[ix_fin(3, i, j + 1)])
                            + bx * (bybar * fin[ix_fin(3, i + 1, j)]
                                + by * fin[ix_fin(3, i + 1, j + 1)])); // L1772
                fval[ix_fval(v, iadr)] = sum; // L1776
            }
            if ict[1 as usize] == 1 {
                // L1779
                iadr = iadr + 1; // L1783
                sum = hxi[(v - 1) as usize]
                    * (axbarp
                        * (aybar * fin[ix_fin(0, i, j)]
                            + ay * fin[ix_fin(0, i, j + 1)])
                        + axp
                            * (aybar * fin[ix_fin(0, i + 1, j)]
                                + ay * fin[ix_fin(0, i + 1, j + 1)])); // L1785
                sum = sum
                    + bxbarp
                        * (aybar * fin[ix_fin(1, i, j)]
                            + ay * fin[ix_fin(1, i, j + 1)])
                    + bxp
                        * (aybar * fin[ix_fin(1, i + 1, j)]
                            + ay * fin[ix_fin(1, i + 1, j + 1)]); // L1789
                sum = sum
                    + hxi[(v - 1) as usize]
                        * hy[(v - 1) as usize]
                        * (axbarp
                            * (bybar * fin[ix_fin(2, i, j)]
                                + by * fin[ix_fin(2, i, j + 1)])
                            + axp
                                * (bybar * fin[ix_fin(2, i + 1, j)]
                                    + by * fin[ix_fin(2, i + 1, j + 1)])); // L1793
                sum = sum
                    + hy[(v - 1) as usize]
                        * (bxbarp
                            * (bybar * fin[ix_fin(3, i, j)]
                                + by * fin[ix_fin(3, i, j + 1)])
                            + bxp
                                * (bybar * fin[ix_fin(3, i + 1, j)]
                                    + by * fin[ix_fin(3, i + 1, j + 1)])); // L1797
                fval[ix_fval(v, iadr)] = sum; // L1801
            }
            if ict[2 as usize] == 1 {
                // L1804
                iadr = iadr + 1; // L1808
                sum = hyi[(v - 1) as usize]
                    * (axbar
                        * (aybarp * fin[ix_fin(0, i, j)]
                            + ayp * fin[ix_fin(0, i, j + 1)])
                        + ax * (aybarp * fin[ix_fin(0, i + 1, j)]
                            + ayp * fin[ix_fin(0, i + 1, j + 1)])); // L1810
                sum = sum
                    + hx[(v - 1) as usize]
                        * hyi[(v - 1) as usize]
                        * (bxbar
                            * (aybarp * fin[ix_fin(1, i, j)]
                                + ayp * fin[ix_fin(1, i, j + 1)])
                            + bx * (aybarp * fin[ix_fin(1, i + 1, j)]
                                + ayp * fin[ix_fin(1, i + 1, j + 1)])); // L1814
                sum = sum
                    + axbar
                        * (bybarp * fin[ix_fin(2, i, j)]
                            + byp * fin[ix_fin(2, i, j + 1)])
                    + ax * (bybarp * fin[ix_fin(2, i + 1, j)]
                        + byp * fin[ix_fin(2, i + 1, j + 1)]); // L1818
                sum = sum
                    + hx[(v - 1) as usize]
                        * (bxbar
                            * (bybarp * fin[ix_fin(3, i, j)]
                                + byp * fin[ix_fin(3, i, j + 1)])
                            + bx * (bybarp * fin[ix_fin(3, i + 1, j)]
                                + byp * fin[ix_fin(3, i + 1, j + 1)])); // L1822
                fval[ix_fval(v, iadr)] = sum; // L1826
            }
            if ict[3 as usize] == 1 {
                // L1829
                iadr = iadr + 1; // L1833
                sum = hxi[(v - 1) as usize]
                    * hyi[(v - 1) as usize]
                    * (axbarp
                        * (aybarp * fin[ix_fin(0, i, j)]
                            + ayp * fin[ix_fin(0, i, j + 1)])
                        + axp
                            * (aybarp * fin[ix_fin(0, i + 1, j)]
                                + ayp * fin[ix_fin(0, i + 1, j + 1)])); // L1835
                sum = sum
                    + hyi[(v - 1) as usize]
                        * (bxbarp
                            * (aybarp * fin[ix_fin(1, i, j)]
                                + ayp * fin[ix_fin(1, i, j + 1)])
                            + bxp
                                * (aybarp * fin[ix_fin(1, i + 1, j)]
                                    + ayp * fin[ix_fin(1, i + 1, j + 1)])); // L1839
                sum = sum
                    + hxi[(v - 1) as usize]
                        * (axbarp
                            * (bybarp * fin[ix_fin(2, i, j)]
                                + byp * fin[ix_fin(2, i, j + 1)])
                            + axp
                                * (bybarp * fin[ix_fin(2, i + 1, j)]
                                    + byp * fin[ix_fin(2, i + 1, j + 1)])); // L1843
                sum = sum
                    + bxbarp
                        * (bybarp * fin[ix_fin(3, i, j)]
                            + byp * fin[ix_fin(3, i, j + 1)])
                    + bxp
                        * (bybarp * fin[ix_fin(3, i + 1, j)]
                            + byp * fin[ix_fin(3, i + 1, j + 1)]); // L1847
                fval[ix_fval(v, iadr)] = sum; // L1851
            }
        }
        v = if lo1714 <= hi1714 { hi1714 + 1 } else { lo1714 };
    }
}

/// `do_mkbicub` (`bicub_sg.f:1885-2178`).
#[allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::too_many_arguments
)]
pub fn do_mkbicub(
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
    let mut ierx: i32 = 0;
    let mut iery: i32 = 0;
    let mut fwk: Vec<f32> = Vec::new();
    let mut zbcmin: f32 = 0.0_f32;
    let mut zbcmax: f32 = 0.0_f32;
    let mut ix: i32 = 0;
    let mut iy: i32 = 0;
    let mut ibcmin: i32 = 0;
    let mut ibcmax: i32 = 0;
    let mut fcorr: Vec<f32> = Vec::new();
    let mut iflg2: i32 = 0;
    let mut zdiff = [0.0_f32; 2];
    let mut hy: f32 = 0.0_f32;
    let mut ilinx: i32 = 0;
    let mut iliny: i32 = 0;
    let mut ier: i32 = 0;
    let ix_f = move |a: i32, b: i32, c: i32| {
        (a - 1 + 4 * (b - 1 + nf2 * (c - 1))) as usize
    };
    iflg2 = 0; // L2011
    if ibcymin != -1 {
        // L2012
        if ibcymin == 1 || ibcymin == 2 {
            // L2013
            {
                let (lo2014, hi2014) = (1, nx); // L2014
                for ix_ in lo2014..=hi2014 {
                    ix = ix_;
                    if bcymin[(ix - 1) as usize] != 0.0_f32 {
                        // L2015
                        iflg2 = 1; // L2015
                    }
                }
                ix = if lo2014 <= hi2014 { hi2014 + 1 } else { lo2014 };
            }
        }
        if ibcymax == 1 || ibcymax == 2 {
            // L2018
            {
                let (lo2019, hi2019) = (1, nx); // L2019
                for ix_ in lo2019..=hi2019 {
                    ix = ix_;
                    if bcymax[(ix - 1) as usize] != 0.0_f32 {
                        // L2020
                        iflg2 = 1; // L2020
                    }
                }
                ix = if lo2019 <= hi2019 { hi2019 + 1 } else { lo2019 };
            }
        }
    }
    ier = 0; // L2027
    {
        let o2029_0 = ibc_ck(ibcxmin, "bcspline", "xmin", -1, 7, ier); // L2029
        ier = o2029_0;
    }
    if ibcxmin >= 0 {
        // L2030
        {
            let o2030_0 = ibc_ck(ibcxmax, "bcspline", "xmax", 0, 7, ier); // L2030
            ier = o2030_0;
        }
    }
    {
        let o2031_0 = ibc_ck(ibcymin, "bcspline", "ymin", -1, 7, ier); // L2031
        ier = o2031_0;
    }
    if ibcymin >= 0 {
        // L2032
        {
            let o2032_0 = ibc_ck(ibcymax, "bcspline", "ymax", 0, 7, ier); // L2032
            ier = o2032_0;
        }
    }
    {
        let (o2036_0, o2036_1) = splinck(x, nx, 1.0e-3_f32); // L2036
        ilinx = o2036_0;
        ierx = o2036_1;
    }
    if ierx != 0 {
        // L2037
        ier = 2; // L2037
    }
    if ier == 2 { // L2039
         // terminal output omitted: write(6,'('' ?bcspline:  x axis not strict ascending'')')  // L2040
    }
    {
        let (o2045_0, o2045_1) = splinck(y, ny, 1.0e-3_f32); // L2045
        iliny = o2045_0;
        iery = o2045_1;
    }
    if iery != 0 {
        // L2046
        ier = 3; // L2046
    }
    if ier == 3 { // L2048
         // terminal output omitted: write(6,'('' ?bcspline:  y axis not strict ascending'')')  // L2049
    }
    if ier != 0 {
        // L2052
        return (ilinx, iliny, ier); // L2052
    }
    fwk = vec![0.0_f32; (2) as usize * (imax(nx, ny)) as usize]; // L2055
    let ix_fwk = move |a: i32, b: i32| (a - 1 + 2 * (b - 1)) as usize;
    zbcmin = 0 as f32; // L2059
    zbcmax = 0 as f32; // L2060
    {
        let (lo2061, hi2061) = (1, ny); // L2061
        for iy_ in lo2061..=hi2061 {
            iy = iy_;
            for s0 in 0..nx {
                fwk[ix_fwk(1, 1 + s0)] = f1[ix_f(1, 1 + s0, iy)]; // L2062
            }
            if ibcxmin == 1 || ibcxmin == 2 {
                // L2063
                zbcmin = bcxmin[(iy - 1) as usize]; // L2063
            }
            if ibcxmax == 1 || ibcxmax == 2 {
                // L2064
                zbcmax = bcxmax[(iy - 1) as usize]; // L2064
            }
            {
                let (o2065_0, o2065_1) =
                    mkspline(x, nx, &mut fwk, ibcxmin, zbcmin, ibcxmax, zbcmax); // L2065
                ilinx = o2065_0;
                ier = o2065_1;
            }
            if ier != 0 {
                // L2066
                // deallocate(fwk)  // L2067
                return (ilinx, iliny, ier); // L2068
            }
            for s0 in 0..nx {
                f1[ix_f(2, 1 + s0, iy)] = fwk[ix_fwk(2, 1 + s0)]; // L2070
            }
        }
        iy = if lo2061 <= hi2061 { hi2061 + 1 } else { lo2061 };
    }
    zbcmin = 0 as f32; // L2076
    zbcmax = 0 as f32; // L2077
    ibcmin = ibcymin; // L2078
    ibcmax = ibcymax; // L2079
    {
        let (lo2080, hi2080) = (1, nx); // L2080
        for ix_ in lo2080..=hi2080 {
            ix = ix_;
            for s0 in 0..ny {
                fwk[ix_fwk(1, 1 + s0)] = f1[ix_f(1, ix, 1 + s0)]; // L2081
            }
            if iflg2 == 1 {
                // L2082
                if ibcymin == 1 || ibcymin == 2 {
                    // L2083
                    ibcmin = 0; // L2083
                }
                if ibcymax == 1 || ibcymax == 2 {
                    // L2084
                    ibcmax = 0; // L2084
                }
            }
            {
                let (o2086_0, o2086_1) =
                    mkspline(y, ny, &mut fwk, ibcmin, zbcmin, ibcmax, zbcmax); // L2086
                iliny = o2086_0;
                ier = o2086_1;
            }
            if ier != 0 {
                // L2087
                // deallocate(fwk)  // L2088
                return (ilinx, iliny, ier); // L2089
            }
            for s0 in 0..ny {
                f1[ix_f(3, ix, 1 + s0)] = fwk[ix_fwk(2, 1 + s0)]; // L2091
            }
        }
        ix = if lo2080 <= hi2080 { hi2080 + 1 } else { lo2080 };
    }
    zbcmin = 0 as f32; // L2097
    zbcmax = 0 as f32; // L2098
    ibcmin = ibcymin; // L2099
    ibcmax = ibcymax; // L2100
    {
        let (lo2101, hi2101) = (1, nx); // L2101
        for ix_ in lo2101..=hi2101 {
            ix = ix_;
            for s0 in 0..ny {
                fwk[ix_fwk(1, 1 + s0)] = f1[ix_f(2, ix, 1 + s0)]; // L2102
            }
            if iflg2 == 1 {
                // L2103
                if ibcymin == 1 || ibcymin == 2 {
                    // L2104
                    ibcmin = 0; // L2104
                }
                if ibcymax == 1 || ibcymax == 2 {
                    // L2105
                    ibcmax = 0; // L2105
                }
            }
            {
                let (o2107_0, o2107_1) =
                    mkspline(y, ny, &mut fwk, ibcmin, zbcmin, ibcmax, zbcmax); // L2107
                iliny = o2107_0;
                ier = o2107_1;
            }
            if ier != 0 {
                // L2108
                // deallocate(fwk)  // L2109
                return (ilinx, iliny, ier); // L2110
            }
            for s0 in 0..ny {
                f1[ix_f(4, ix, 1 + s0)] = fwk[ix_fwk(2, 1 + s0)]; // L2112
            }
        }
        ix = if lo2101 <= hi2101 { hi2101 + 1 } else { lo2101 };
    }
    if iflg2 == 1 {
        // L2115
        fcorr = vec![0.0_f32; (2) as usize * (nx) as usize * (ny) as usize]; // L2116
        let ix_fcorr = move |a: i32, b: i32, c: i32| {
            (a - 1 + 2 * (b - 1 + nx * (c - 1))) as usize
        };
        {
            let (lo2120, hi2120) = (1, nx); // L2120
            for ix_ in lo2120..=hi2120 {
                ix = ix_;
                zdiff[0 as usize] = 0.0_f32; // L2124
                if ibcymin == 1 {
                    // L2125
                    hy = y[1 as usize] - y[0 as usize]; // L2126
                    zdiff[0 as usize] =
                        (f1[ix_f(1, ix, 2)] - f1[ix_f(1, ix, 1)]) / hy
                            + hy * (-((2 as f32) * f1[ix_f(3, ix, 1)])
                                - f1[ix_f(3, ix, 2)])
                                / (6 as f32); // L2127
                    zdiff[0 as usize] =
                        bcymin[(ix - 1) as usize] - zdiff[0 as usize]; // L2129
                } else if ibcymin == 2 {
                    // L2130
                    zdiff[0 as usize] =
                        bcymin[(ix - 1) as usize] - f1[ix_f(3, ix, 1)]; // L2131
                }
                zdiff[1 as usize] = 0.0_f32; // L2134
                if ibcymax == 1 {
                    // L2135
                    hy = y[(ny - 1) as usize] - y[(ny - 1 - 1) as usize]; // L2136
                    zdiff[1 as usize] =
                        (f1[ix_f(1, ix, ny)] - f1[ix_f(1, ix, ny - 1)]) / hy
                            + hy * ((2 as f32) * f1[ix_f(3, ix, ny)]
                                + f1[ix_f(3, ix, ny - 1)])
                                / (6 as f32); // L2137
                    zdiff[1 as usize] =
                        bcymax[(ix - 1) as usize] - zdiff[1 as usize]; // L2139
                } else if ibcymax == 2 {
                    // L2140
                    zdiff[1 as usize] =
                        bcymax[(ix - 1) as usize] - f1[ix_f(3, ix, ny)]; // L2141
                }
                for s0 in 0..ny {
                    fwk[ix_fwk(1, 1 + s0)] = 0.0_f32; // L2144
                }
                {
                    let (o2145_0, o2145_1) = mkspline(
                        y,
                        ny,
                        &mut fwk,
                        ibcymin,
                        zdiff[0 as usize],
                        ibcymax,
                        zdiff[1 as usize],
                    ); // L2145
                    iliny = o2145_0;
                    ier = o2145_1;
                }
                if ier != 0 {
                    // L2146
                    // deallocate(fwk,fcorr)  // L2147
                    return (ilinx, iliny, ier); // L2148
                }
                for s0 in 0..ny {
                    fcorr[ix_fcorr(1, ix, 1 + s0)] = fwk[ix_fwk(2, 1 + s0)]; // L2150
                }
            }
            ix = if lo2120 <= hi2120 { hi2120 + 1 } else { lo2120 };
        }
        zbcmin = 0 as f32; // L2153
        zbcmax = 0 as f32; // L2154
        {
            let (lo2155, hi2155) = (1, ny); // L2155
            for iy_ in lo2155..=hi2155 {
                iy = iy_;
                for s0 in 0..nx {
                    fwk[ix_fwk(1, 1 + s0)] = fcorr[ix_fcorr(1, 1 + s0, iy)]; // L2156
                }
                {
                    let (o2157_0, o2157_1) = mkspline(
                        x, nx, &mut fwk, ibcxmin, zbcmin, ibcxmax, zbcmax,
                    ); // L2157
                    ilinx = o2157_0;
                    ier = o2157_1;
                }
                if ier != 0 {
                    // L2158
                    // deallocate(fwk,fcorr)  // L2159
                    return (ilinx, iliny, ier); // L2160
                }
                for s0 in 0..nx {
                    fcorr[ix_fcorr(2, 1 + s0, iy)] = fwk[ix_fwk(2, 1 + s0)]; // L2162
                }
            }
            iy = if lo2155 <= hi2155 { hi2155 + 1 } else { lo2155 };
        }
        for s0 in 0..2 {
            for s1 in 0..nx {
                for s2 in 0..ny {
                    f1[ix_f(3 + s0, 1 + s1, 1 + s2)] = f1
                        [ix_f(3 + s0, 1 + s1, 1 + s2)]
                        + fcorr[ix_fcorr(1 + s0, 1 + s1, 1 + s2)]; // L2165
                }
            }
        }
        // deallocate(fcorr)  // L2167
    }
    // deallocate(fwk)  // L2172
    (ilinx, iliny, ier) // L2177
}

#[cfg(test)]
mod tests {
    use super::{bcspeval, UndefinedUpstream};

    #[test]
    fn bcspeval_returns_undefined_upstream_error() {
        let err = bcspeval().expect_err("bcspeval must fail explicitly");
        assert!(
            matches!(err, UndefinedUpstream(msg) if msg.contains("literal 0, 0")),
            "unexpected error: {err:?}"
        );
    }
}
