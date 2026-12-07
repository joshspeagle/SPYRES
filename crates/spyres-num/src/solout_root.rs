//! Root finding on the dense output of an ODE step
//! (`num/private/mod_solout_root.f90` and `num/public/num_solout_root.dek`).
//!
//! Upstream's callback `f(x, dfdx, rwork_y, iwork_y, interp_y, ...)` reads
//! the interpolation state through `rwork_y`, `iwork_y` and `interp_y`; here
//! the closure captures that state and returns `(f(x), df/dx)`. Upstream's
//! `ierr /= 0` is an `Err` from the closure.

#![allow(clippy::manual_midpoint)]

use crate::NumError;

/// `arg_not_provided` (`const/public/const_def.f90:145`).
const ARG_NOT_PROVIDED: f64 = -9e99;

/// Bracket pair `((x1, x3), (y1, y3))` of [`do_solout_brackets`].
pub type BracketPair = ((f64, f64), (f64, f64));

/// `do_solout_root` (`mod_solout_root.f90:27-168`): alternating bisection,
/// Newton and inverse parabolic interpolation.
///
/// # Errors
///
/// An error from `f`; [`NumError::BracketingFailed`] when `y1*y3 > 0`
/// (`ierr = -1`, `:68-72`); [`NumError::ConvergenceFailed`] after `imax`
/// iterations (`ierr = -1`, `:143`).
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn do_solout_root<F>(
    mut f: F,
    x_guess: f64,
    x1_in: f64,
    x3_in: f64,
    y1_in: f64,
    y3_in: f64,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<f64, NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    let mut x1 = x1_in;
    let mut x3 = x3_in;
    let mut y1 = y1_in;
    let mut y3 = y3_in;

    let mut dx = (x3 - x1).abs();
    let mut dydx = 0.0_f64;
    let mut converged = false;

    if y1 == 0.0 {
        return Ok(x1);
    }
    if y3 == 0.0 {
        return Ok(x3);
    }
    if y1 * y3 > 0.0 {
        return Err(NumError::BracketingFailed(
            "do_solout_root: f(x1) and f(x3) have the same sign",
        ));
    }

    let xfirst = if x_guess == ARG_NOT_PROVIDED {
        (x1 + x3) / 2.0
    } else {
        x_guess
    };

    let mut x2: f64;
    let mut y2;
    // get_y (`:161-166`)
    let mut get_y = |x: f64,
                     dydx: &mut f64,
                     converged: &mut bool|
     -> Result<f64, NumError> {
        let (y, d) = f(x)?;
        *dydx = d;
        *converged = y.abs() <= epsy;
        Ok(y)
    };

    for i in 1..=imax {
        if i == 1 {
            x2 = xfirst;
        } else {
            x2 = (x1 + x3) / 2.0;
        }
        let dxold = dx;
        dx = (x3 - x1).abs();
        y2 = get_y(x2, &mut dydx, &mut converged)?;
        if converged || dx <= epsx {
            return Ok(x2);
        }

        if y1 * y2 > 0.0 {
            std::mem::swap(&mut x1, &mut x3);
            std::mem::swap(&mut y1, &mut y3);
        }

        let mut try_xm = false;
        let mut xm = x2;
        let mut ym = y2;
        while dydx != 0.0 && (2.0 * ym).abs() < (dxold * dydx).abs() {
            xm -= ym / dydx;
            try_xm = (xm - x1) * (xm - x2) < 0.0;
            if !try_xm {
                break;
            }
            // eval_xm (`:148-159`)
            ym = get_y(xm, &mut dydx, &mut converged)?;
            if converged {
                return Ok(xm);
            }
            if ym * y1 < 0.0 {
                x2 = xm;
                y2 = ym;
            } else {
                x1 = xm;
                y1 = ym;
            }
        }

        if !try_xm {
            let y21 = y2 - y1;
            let y32 = y3 - y2;
            if y32 != 0.0 {
                let y31 = y3 - y1;
                let b = (x2 - x1) / y21;
                let c = (y21 - y32) / (y32 * y31);
                if y3 * y31 >= 2.0 * y2 * y21 {
                    xm = x1 - b * y1 * (1.0 - c * y2);
                    try_xm = true;
                }
            }
        }

        if try_xm {
            ym = get_y(xm, &mut dydx, &mut converged)?;
            if converged {
                return Ok(xm);
            }
            if ym * y1 < 0.0 {
                x2 = xm;
                y2 = ym;
            } else {
                x1 = xm;
                y1 = ym;
            }
        }

        x3 = x2;
        y3 = y2;
    }

    Err(NumError::ConvergenceFailed(
        "do_solout_root: no convergence in imax iterations",
    ))
}

/// `do_solout_brackets` (`mod_solout_root.f90:170-246`): the search of
/// `do_look_for_brackets` on the dense output. Upstream's `2**i` is a
/// default integer, which overflows at `i = 31` (#669); that is an explicit
/// error here (`#169`).
///
/// # Errors
///
/// An error from `f`; [`NumError::BracketingFailed`] after `imax` tries
/// (`ierr = -1`).
pub fn do_solout_brackets<F>(
    x: f64,
    dx: f64,
    mut f: F,
    imax: usize,
) -> Result<BracketPair, NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    let mut y1 = 0.0_f64;
    let mut y3 = 0.0_f64;
    let mut x1 = x;
    let mut x3 = x;
    for i in 1..=imax {
        if i >= 31 {
            return Err(NumError::ConvergenceFailed(
                "do_solout_brackets reached i = 31, where upstream's integer \
                 2**i overflows (num/private/mod_solout_root.f90:195, #669)",
            ));
        }
        let jump = f64::from(1_u32 << i) * dx;
        let (move_x1, move_x3);
        if i == 1 {
            x1 -= jump;
            x3 += jump;
            move_x1 = true;
            move_x3 = true;
        } else if y1 > 0.0 {
            if y1 < y3 {
                x1 -= jump;
                move_x1 = true;
                move_x3 = false;
            } else {
                x3 += jump;
                move_x3 = true;
                move_x1 = false;
            }
        } else if y1 > y3 {
            x1 -= jump;
            move_x1 = true;
            move_x3 = false;
        } else {
            x3 += jump;
            move_x3 = true;
            move_x1 = false;
        }
        if move_x1 {
            y1 = f(x1)?.0;
        }
        if move_x3 {
            y3 = f(x3)?.0;
        }
        if y1 * y3 <= 0.0 {
            return Ok(((x1, x3), (y1, y3)));
        }
    }
    Err(NumError::BracketingFailed(
        "failed to bracket root in do_solout_brackets",
    ))
}

/// `solout_root` (`num_solout_root.dek:6-32`): `do_solout_root` with
/// `x_guess = arg_not_provided`.
///
/// # Errors
///
/// Errors of [`do_solout_root`].
#[allow(clippy::too_many_arguments)]
pub fn solout_root<F>(
    f: F,
    x1: f64,
    x3: f64,
    y1: f64,
    y3: f64,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<f64, NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    do_solout_root(f, ARG_NOT_PROVIDED, x1, x3, y1, y3, imax, epsx, epsy)
}

/// `solout_root_with_initial_guess` (`num_solout_root.dek:34-61`).
///
/// # Errors
///
/// Errors of [`do_solout_root`].
#[allow(clippy::too_many_arguments)]
pub fn solout_root_with_initial_guess<F>(
    f: F,
    x_guess: f64,
    x1: f64,
    x3: f64,
    y1: f64,
    y3: f64,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<f64, NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    do_solout_root(f, x_guess, x1, x3, y1, y3, imax, epsx, epsy)
}

/// `look_for_solout_brackets` (`num_solout_root.dek:65-85`).
///
/// # Errors
///
/// Errors of [`do_solout_brackets`].
pub fn look_for_solout_brackets<F>(
    x: f64,
    dx: f64,
    f: F,
    imax: usize,
) -> Result<BracketPair, NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    do_solout_brackets(x, dx, f, imax)
}
