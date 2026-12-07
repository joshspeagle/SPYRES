//! Evaluation, differentiation, and definite integration for 1D cubic splines.
//!
//! Provides scalar and vectorized polynomial evaluation (`interp_value`,
//! `interp_values`, `interp_value_and_slope`, `interp_values_and_slopes`) and
//! exact piecewise-cubic definite integration (`integrate_values`) on both
//! strictly ascending and strictly descending knot grids.

use crate::{CubicCoeffs, Interp1dError};

/// Clamps `xval` to the knot domain and locates the interval index
/// `k in 0..(n - 1)` for a strictly monotonic grid `init_x` (`n >= 2`).
///
/// Returns `(k, delta)` where `delta = x_clamped - init_x[k]` is the signed
/// local offset from the left knot of subinterval `k`.
#[inline]
pub(crate) fn locate_clamped_interval(
    init_x: &[f64],
    xval: f64,
    increasing: bool,
) -> (usize, f64) {
    let n = init_x.len();
    let x0 = init_x[0];
    let xn = init_x[n - 1];
    // Upstream clamps with comparisons (`interp_1d_misc.f90:144-156, 281-293`),
    // so +/-Inf clamps to boundary knots while NaN leaves x_clamped as NaN
    // instead of panicking in `f64::clamp`.
    let x_clamped = if increasing {
        if xval > xn {
            xn
        } else if xval < x0 {
            x0
        } else {
            xval
        }
    } else if xval < xn {
        xn
    } else if xval > x0 {
        x0
    } else {
        xval
    };
    // Binary search for the first knot exceeding x_clamped along grid order.
    let idx = if increasing {
        init_x.partition_point(|&xk| xk < x_clamped)
    } else {
        init_x.partition_point(|&xk| xk > x_clamped)
    };
    let k = if idx == 0 {
        0
    } else if idx >= n {
        n - 2
    } else {
        idx - 1
    };
    (k, x_clamped - init_x[k])
}

/// Validates `init_x` and `coeffs` for evaluation.
///
/// Confirms matching non-zero length and checks strict monotonicity on finite
/// `init_x` steps, returning `Ok(init_x[0] < init_x[n - 1])`
/// (`interp_1d/private/interp_1d_misc.f90:47,137,276`). The sign-reversal check
/// and `NaN` carve-out depart from upstream
/// (`interp_1d/private/interp_1d_misc.f90:128-141` performs no grid
/// monotonicity check; deferred to follow-up). Non-finite `init_x` and `coeffs`
/// propagate via IEEE-754 arithmetic (`#1211`).
fn validate_eval_inputs(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
) -> Result<bool, Interp1dError> {
    if init_x.len() != coeffs.len() {
        return Err(Interp1dError::LengthMismatch {
            x_len: init_x.len(),
            y_len: coeffs.len(),
        });
    }
    let n = init_x.len();
    if n == 0 {
        return Err(Interp1dError::InsufficientPoints {
            min_points: 1,
            actual: 0,
        });
    }
    if n == 1 {
        return Ok(true);
    }
    let h0 = init_x[1] - init_x[0];
    if h0 == 0.0 {
        return Err(Interp1dError::NonMonotonicGrid { index: 0 });
    }
    let dir_h0 = h0 > 0.0;
    for i in 1..(n - 1) {
        let hi = init_x[i + 1] - init_x[i];
        if hi == 0.0 || (!h0.is_nan() && !hi.is_nan() && (hi > 0.0) != dir_h0) {
            return Err(Interp1dError::NonMonotonicGrid { index: i });
        }
    }
    Ok(init_x[0] < init_x[n - 1])
}

/// Evaluates a 1D cubic spline at a single abscissa `xval`, clamping
/// out-of-range queries to the domain boundaries.
///
/// # Errors
///
/// Returns [`Interp1dError`] if `init_x` and `coeffs` are invalid. Non-finite
/// queries and coefficients propagate via IEEE-754 arithmetic (`#1211`).
pub fn interp_value(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    xval: f64,
) -> Result<f64, Interp1dError> {
    let increasing = validate_eval_inputs(init_x, coeffs)?;
    if init_x.len() == 1 {
        return Ok(coeffs[0][0]);
    }
    let (k, delta) = locate_clamped_interval(init_x, xval, increasing);
    let c = &coeffs[k];
    Ok(c[0] + delta * (c[1] + delta * (c[2] + delta * c[3])))
}

/// Evaluates a 1D cubic spline at a slice of query abscissas `x`, clamping
/// out-of-range queries to the domain boundaries.
///
/// # Errors
///
/// Returns [`Interp1dError`] if `init_x` and `coeffs` are invalid. Non-finite
/// queries and coefficients propagate via IEEE-754 arithmetic (`#1211`).
pub fn interp_values(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    x: &[f64],
) -> Result<Vec<f64>, Interp1dError> {
    let increasing = validate_eval_inputs(init_x, coeffs)?;
    if init_x.len() == 1 {
        return Ok(vec![coeffs[0][0]; x.len()]);
    }
    let mut vals = Vec::with_capacity(x.len());
    for &xk in x {
        let (k, delta) = locate_clamped_interval(init_x, xk, increasing);
        let c = &coeffs[k];
        vals.push(c[0] + delta * (c[1] + delta * (c[2] + delta * c[3])));
    }
    Ok(vals)
}

/// Evaluates both the interpolated value $p(x)$ and first derivative $p'(x)$ at
/// a single abscissa `xval`.
///
/// # Errors
///
/// Returns [`Interp1dError`] if `init_x` and `coeffs` are invalid. Non-finite
/// queries and coefficients propagate via IEEE-754 arithmetic (`#1211`).
pub fn interp_value_and_slope(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    xval: f64,
) -> Result<(f64, f64), Interp1dError> {
    let increasing = validate_eval_inputs(init_x, coeffs)?;
    let n = init_x.len();
    if n == 1 {
        return Ok((coeffs[0][0], 0.0));
    }
    let (k, delta) = locate_clamped_interval(init_x, xval, increasing);
    let c = &coeffs[k];
    let val = c[0] + delta * (c[1] + delta * (c[2] + delta * c[3]));
    // Clamp exterior queries to the boundary knot and evaluate the boundary
    // cubic's derivative, matching upstream MESA do_interp_values_and_slopes
    // (interp_1d/private/interp_1d_misc.f90:280-314).
    let slope = c[1] + 2.0 * delta * (c[2] + 1.5 * delta * c[3]);
    Ok((val, slope))
}

/// Evaluates both the interpolated values and first derivatives at a slice of
/// query abscissas `x`.
///
/// # Errors
///
/// Returns [`Interp1dError`] if `init_x` and `coeffs` are invalid. Non-finite
/// queries and coefficients propagate via IEEE-754 arithmetic (`#1211`).
pub fn interp_values_and_slopes(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    x: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), Interp1dError> {
    let increasing = validate_eval_inputs(init_x, coeffs)?;
    let n = init_x.len();
    if n == 1 {
        return Ok((vec![coeffs[0][0]; x.len()], vec![0.0; x.len()]));
    }
    let mut vals = Vec::with_capacity(x.len());
    let mut slopes = Vec::with_capacity(x.len());
    for &xk in x {
        let (k, delta) = locate_clamped_interval(init_x, xk, increasing);
        let c = &coeffs[k];
        vals.push(c[0] + delta * (c[1] + delta * (c[2] + delta * c[3])));
        // Clamp exterior queries to the boundary knot and evaluate the boundary
        // cubic's derivative, matching upstream MESA do_interp_values_and_slopes
        // (interp_1d/private/interp_1d_misc.f90:280-314).
        let slope = c[1] + 2.0 * delta * (c[2] + 1.5 * delta * c[3]);
        slopes.push(slope);
    }
    Ok((vals, slopes))
}

/// Evaluates the cubic antiderivative polynomial on interval `k` at offset `d`:
/// $$\int_0^d p_k(x_k + u)\,du = d\,(c_0 + d\,(\tfrac{1}{2} c_1 + d\,(
///   \tfrac{1}{3} c_2 + \tfrac{1}{4} c_3\,d)))$$
#[inline]
fn poly_antideriv(c: &CubicCoeffs, d: f64) -> f64 {
    d * (c[0] + d * (0.5 * c[1] + d * (c[2] / 3.0 + 0.25 * d * c[3])))
}

/// Accumulates the integral of the cubic of knot cell `k` (left knot `x0`)
/// from `x1` to `x2` and updates `*xk_prev` to `x2`.
///
/// Mirrors `add_to_integral` in upstream MESA `26.4.1`
/// `interp_1d/private/interp_1d_misc.f90:86-105`. Returns zero immediately
/// when `x1 == x2`, leaving `*xk_prev` unchanged as upstream does.
#[inline]
fn accum_segment(
    c: &CubicCoeffs,
    x0: f64,
    x1: f64,
    x2: f64,
    xk_prev: &mut f64,
) -> f64 {
    if x1 == x2 {
        return 0.0;
    }
    let a2 = poly_antideriv(c, x2 - x0);
    // Upstream tests `x1 > x0` (interp_1d_misc.f90:97). On a decreasing grid
    // this never holds, so the lower sub-interval is not subtracted. This is
    // reproduced on purpose; see deferred issue #218.
    let area = if x1 > x0 {
        a2 - poly_antideriv(c, x1 - x0)
    } else {
        a2
    };
    *xk_prev = x2;
    area
}

/// Evaluates the definite integral of the piecewise cubic spline over
/// consecutive sub-intervals $[x_{m-1}, x_m]$ for $m = 1, \dots, N_v - 1$, with
/// `vals[0] = 0.0`.
///
/// Reproduces upstream MESA `26.4.1` `do_integrate_values`
/// (`interp_1d/private/interp_1d_misc.f90:29-109`), including two properties
/// recorded in deferred issue #218: on a decreasing grid the lower
/// sub-interval is not subtracted, and the sweep starts at the first cell, so
/// `x[0]` is expected to lie in it.
///
/// # Errors
///
/// Returns [`Interp1dError`] if `x` lies outside `[init_x[0], init_x[n - 1]]`
/// or is not monotonic in the same direction as `init_x`.
pub fn integrate_values(
    init_x: &[f64],
    coeffs: &[CubicCoeffs],
    x: &[f64],
) -> Result<Vec<f64>, Interp1dError> {
    let increasing = validate_eval_inputs(init_x, coeffs)?;
    let nx = init_x.len();
    if nx < 2 {
        return Err(Interp1dError::InsufficientPoints {
            min_points: 2,
            actual: nx,
        });
    }
    let nv = x.len();
    if nv == 0 {
        return Ok(Vec::new());
    }
    // Verify that integration endpoints lie within the knot domain and follow
    // the same monotonic orientation as init_x.
    if (increasing && (x[0] < init_x[0] || x[nv - 1] > init_x[nx - 1]))
        || (!increasing && (x[0] > init_x[0] || x[nv - 1] < init_x[nx - 1]))
    {
        return Err(Interp1dError::IntegrationDomainError);
    }
    for i in 1..nv {
        if (increasing && x[i] < x[i - 1]) || (!increasing && x[i] > x[i - 1]) {
            return Err(Interp1dError::IntegrationDomainError);
        }
    }

    let mut vals = vec![0.0_f64; nv];
    // Upstream always starts the sweep at the first cell
    // (interp_1d_misc.f90:56), whatever cell holds x[0] (#218).
    let mut k_old = 0_usize;
    let mut xkp1_old = init_x[k_old + 1];
    let mut xk_prev = x[0];

    // Sweep monotonically across knot cells, accumulating full and partial
    // cell antiderivatives in O(nx + nv) total operations.
    for (out_slot, &xk_target) in vals.iter_mut().skip(1).zip(x.iter().skip(1))
    {
        let mut xk_new = xk_target;
        let mut sum = 0.0_f64;

        while (increasing && xk_new > xkp1_old)
            || (!increasing && xk_new < xkp1_old)
        {
            k_old += 1;
            if k_old >= nx - 1 {
                k_old = nx - 2;
                xk_new = xkp1_old;
                break;
            }
            sum += accum_segment(
                &coeffs[k_old - 1],
                init_x[k_old - 1],
                xk_prev,
                xkp1_old,
                &mut xk_prev,
            );
            xkp1_old = init_x[k_old + 1];
        }

        sum += accum_segment(
            &coeffs[k_old],
            init_x[k_old],
            xk_prev,
            xk_new,
            &mut xk_prev,
        );
        *out_slot = sum;
    }

    Ok(vals)
}
