//! Verbatim ports of small `num` routines whose earlier Rust versions depart
//! from upstream: `rk2` and `rk4` (`num_rk2.dek`, `num_rk4.dek`), `dfridr`
//! (`num_dfridr.dek`), `linear_interp`, `two_piece_linear_coeffs`,
//! `find0_quadratic`, `get_i4_uniform`, `get_perm_uniform` and `integrate`
//! (`num_lib.f90`), `integrator` and `simp38` (`mod_integrate.f90`), and
//! `i4_uniform` and `perm_uniform` (`mod_random.f90`).
//!
//! Fortran subscripts are 1-based in comments and 0-based in the code.

#![allow(
    clippy::assign_op_pattern,
    clippy::manual_midpoint,
    clippy::excessive_precision,
    clippy::manual_swap
)]

use crate::NumError;
use spyres_autodiff::{f_max_mesa, f_min_mesa};

/// `derivs` of `num_rk2.dek`: `(n, x, y, dydx) -> ierr`.
pub type Derivs<'a> = dyn FnMut(usize, f64, &mut [f64], &mut [f64]) -> i32 + 'a;

/// `rk2` (`num_rk2.dek:4-41`): one midpoint step. `yout` is set only when
/// `derivs` succeeds. Returns `ierr`.
pub fn rk2(
    n: usize,
    y: &mut [f64],
    dydx: &[f64],
    x: f64,
    h: f64,
    yout: &mut [f64],
    derivs: &mut Derivs<'_>,
) -> i32 {
    let hh = h * 0.5;
    let mut yt = vec![0.0_f64; n];
    let mut dyt = vec![0.0_f64; n];
    for i in 0..n {
        yt[i] = y[i] + hh * dydx[i];
    }
    let ierr = derivs(n, x + hh, &mut yt, &mut dyt);
    if ierr != 0 {
        return ierr;
    }
    for i in 0..n {
        yout[i] = y[i] + h * dyt[i];
    }
    ierr
}

/// `rk4` (`num_rk4.dek:4-53`): one classical fourth-order step. Returns
/// `ierr`.
pub fn rk4(
    n: usize,
    y: &mut [f64],
    dydx: &[f64],
    x: f64,
    h: f64,
    yout: &mut [f64],
    derivs: &mut Derivs<'_>,
) -> i32 {
    let hh = h * 0.5;
    let xh = x + hh;
    let mut yt = vec![0.0_f64; n];
    let mut dyt = vec![0.0_f64; n];
    let mut dym = vec![0.0_f64; n];
    for i in 0..n {
        yt[i] = y[i] + hh * dydx[i];
    }
    let ierr = derivs(n, xh, &mut yt, &mut dyt);
    if ierr != 0 {
        return ierr;
    }
    for i in 0..n {
        yt[i] = y[i] + hh * dyt[i];
    }
    let ierr = derivs(n, xh, &mut yt, &mut dym);
    if ierr != 0 {
        return ierr;
    }
    for i in 0..n {
        yt[i] = y[i] + h * dym[i];
        dym[i] = dyt[i] + dym[i];
    }
    let ierr = derivs(n, x + h, &mut yt, &mut dyt);
    if ierr != 0 {
        return ierr;
    }
    for i in 0..n {
        yout[i] = y[i] + (dydx[i] + dyt[i] + 2.0 * dym[i]) * h / 6.0;
    }
    ierr
}

/// `dfridr` (`num_dfridr.dek:1-45`): Ridders' derivative of `func` at 0 with
/// initial step `hx`. Returns `(derivative, err)`.
pub fn dfridr(hx: f64, func: &mut dyn FnMut(f64) -> f64) -> (f64, f64) {
    const NTAB: usize = 20;
    let con2 = 2.0_f64;
    let con = con2.sqrt();
    let big = 1.0e50_f64;
    let safe = 2.0_f64;
    let mut a = [[0.0_f64; NTAB]; NTAB];
    let mut dfridr = 0.0_f64;
    let mut hh = hx;
    a[0][0] = (func(hh) - func(-hh)) / (2.0 * hh);
    let mut err = big;
    for i in 2..=NTAB {
        hh /= con;
        a[0][i - 1] = (func(hh) - func(-hh)) / (2.0 * hh);
        let mut fac = con2;
        for j in 2..=i {
            a[j - 1][i - 1] =
                (a[j - 2][i - 1] * fac - a[j - 2][i - 2]) / (fac - 1.0);
            fac *= con2;
            // `maxpd` of `num_lib.o` (`__num_lib_MOD_dfridr+0x1b8`): the
            // destination is `|a(j,i) - a(j-1,i-1)|`, the second argument of
            // `num_dfridr.dek:41`.
            let errt = f_max_mesa(
                (a[j - 1][i - 1] - a[j - 2][i - 2]).abs(),
                (a[j - 1][i - 1] - a[j - 2][i - 1]).abs(),
            );
            if errt <= err {
                err = errt;
                dfridr = a[j - 1][i - 1];
            }
        }
        if (a[i - 1][i - 1] - a[i - 2][i - 2]).abs() >= safe * err {
            return (dfridr, err);
        }
    }
    (dfridr, err)
}

/// `linear_interp` (`num_lib.f90`): the line through `(x1, y1)`, `(x2, y2)`
/// at `x`; the mean of `y1` and `y2` when `x2 == x1`.
#[must_use]
pub fn linear_interp(x1: f64, y1: f64, x2: f64, y2: f64, x: f64) -> f64 {
    if x2 == x1 {
        (y1 + y2) / 2.0
    } else {
        y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    }
}

/// `two_piece_linear_coeffs` (`num_lib.f90`): weights `(a0, a1, a2)` of the
/// two-piece linear interpolant. `ierr = -1` when `x0, x1, x2` are not
/// monotonic.
///
/// # Errors
///
/// Returns [`NumError::NonFiniteValue`] for a NaN `x`, where upstream
/// leaves `a0`, `a1`, `a2` unset and returns `ierr = 0` (#169, #696).
pub fn two_piece_linear_coeffs(
    x: f64,
    x0: f64,
    x1: f64,
    x2: f64,
) -> Result<((f64, f64, f64), i32), NumError> {
    let nan_err = NumError::NonFiniteValue(
        "two_piece_linear_coeffs: NaN x leaves the weights unset upstream (#696, #169)",
    );
    if x0 < x1 && x1 < x2 {
        if x <= x0 {
            Ok(((1.0, 0.0, 0.0), 0))
        } else if x >= x2 {
            Ok(((0.0, 0.0, 1.0), 0))
        } else if x <= x1 {
            let a1 = f_min_mesa(f_max_mesa((x - x0) / (x1 - x0), 0.0), 1.0);
            Ok(((1.0 - a1, a1, 0.0), 0))
        } else if x < x2 {
            let a2 = f_min_mesa(f_max_mesa((x - x1) / (x2 - x1), 0.0), 1.0);
            Ok(((0.0, 1.0 - a2, a2), 0))
        } else {
            Err(nan_err)
        }
    } else if x0 > x1 && x1 > x2 {
        if x >= x0 {
            Ok(((1.0, 0.0, 0.0), 0))
        } else if x <= x2 {
            Ok(((0.0, 0.0, 1.0), 0))
        } else if x >= x1 {
            let a1 = f_min_mesa(f_max_mesa((x - x0) / (x1 - x0), 0.0), 1.0);
            Ok(((1.0 - a1, a1, 0.0), 0))
        } else if x > x2 {
            let a2 = f_min_mesa(f_max_mesa((x - x1) / (x2 - x1), 0.0), 1.0);
            Ok(((0.0, 1.0 - a2, a2), 0))
        } else {
            Err(nan_err)
        }
    } else {
        // ierr = -1; the weights stay unset upstream and are not read.
        Ok(((0.0, 0.0, 0.0), -1))
    }
}

/// `find0_quadratic` (`num_lib.f90:536-556`): the zero of the quadratic
/// through three points. Returns `(x, ierr)`.
#[must_use]
pub fn find0_quadratic(
    xx1: f64,
    yy1: f64,
    xx2: f64,
    yy2: f64,
    xx3: f64,
    yy3: f64,
) -> (f64, i32) {
    let s2 = {
        let t1 = xx3 * xx3 * (-yy1 + yy2)
            + xx2 * xx2 * (yy1 - yy3)
            + xx1 * xx1 * (-yy2 + yy3);
        t1 * t1
            - 4.0
                * (xx3 * (-yy1 + yy2) + xx2 * (yy1 - yy3) + xx1 * (-yy2 + yy3))
                * (xx1 * xx3 * (-xx1 + xx3) * yy2
                    + xx2 * xx2 * (xx3 * yy1 - xx1 * yy3)
                    + xx2 * (-(xx3 * xx3) * yy1 + xx1 * xx1 * yy3))
    };
    if s2 < 0.0 {
        return (0.0, -1);
    }
    let b = s2.sqrt();
    let a = xx3 * xx3 * (yy1 - yy2)
        + xx1 * xx1 * (yy2 - yy3)
        + xx2 * xx2 * (-yy1 + yy3);
    let denom =
        2.0 * (xx3 * (yy1 - yy2) + xx1 * (yy2 - yy3) + xx2 * (-yy1 + yy3));
    let mut x = (a + b) / denom;
    // `maxsd`/`minsd` chain of `num_lib.o` (`__num_lib_MOD_find0_quadratic
    // +0x15e..0x191`): the second abscissa is the destination of the first.
    let mx = f_max_mesa(f_max_mesa(xx2, xx1), xx3);
    let mn = f_min_mesa(f_min_mesa(xx2, xx1), xx3);
    if x > mx {
        x = (a - b) / denom;
    }
    let ierr = if x < mn || x > mx { -1 } else { 0 };
    (x, ierr)
}

/// `integrand` of `num_lib.f90`: `(x, args, ierr) -> value`.
pub type Integrand<'a> = dyn FnMut(f64, &[f64], &mut i32) -> f64 + 'a;

/// `simp38` (`mod_integrate.f90:82-111`): Simpson's 3/8 rule on
/// `[minx, maxx]`. `ierr` is set by `func`.
pub fn simp38(
    func: &mut Integrand<'_>,
    minx: f64,
    maxx: f64,
    args: &[f64],
    ierr: &mut i32,
) -> f64 {
    *ierr = 0;
    let mut x = minx;
    let mut r = func(x, args, ierr);
    if *ierr != 0 {
        return r;
    }
    x = (2.0 * minx + maxx) / 3.0;
    r += 3.0 * func(x, args, ierr);
    if *ierr != 0 {
        return r;
    }
    x = (minx + 2.0 * maxx) / 3.0;
    r += 3.0 * func(x, args, ierr);
    if *ierr != 0 {
        return r;
    }
    x = maxx;
    r += func(x, args, ierr);
    if *ierr != 0 {
        return r;
    }
    (maxx - minx) / 8.0 * r
}

/// `integrator` (`mod_integrate.f90:30-79`): adaptive Simpson 3/8
/// integration. On the early returns (`max_steps < 1`, `maxx < minx` and the
/// `ierr` returns) upstream leaves `res` unset; the value is 0 here and is
/// not read by callers that check `ierr`.
pub fn integrator(
    func: &mut Integrand<'_>,
    minx: f64,
    maxx: f64,
    args: &[f64],
    atol: f64,
    rtol: f64,
    max_steps: i32,
    ierr: &mut i32,
) -> f64 {
    if max_steps < 1 {
        *ierr = -1;
        return 0.0;
    }
    *ierr = 0;
    let xlow = minx;
    let xhigh = maxx;
    let xmid = (xhigh + xlow) / 2.0;
    if xhigh < xlow {
        *ierr = -1;
        return 0.0;
    }
    let mut val1 = simp38(func, xlow, xhigh, args, ierr);
    if *ierr != 0 {
        return 0.0;
    }
    let left = simp38(func, xlow, xmid, args, ierr);
    let right = simp38(func, xmid, xhigh, args, ierr);
    let mut val2 = left + right;
    if *ierr != 0 {
        return 0.0;
    }
    if val1 == 0.0 || val2 == 0.0 {
        return val2;
    }
    if (val1 - val2).abs() < atol || (val1 - val2).abs() / val1 < rtol {
        val2
    } else {
        val1 =
            integrator(func, xlow, xmid, args, atol, rtol, max_steps - 1, ierr);
        val2 = integrator(
            func,
            xmid,
            xhigh,
            args,
            atol,
            rtol,
            max_steps - 1,
            ierr,
        );
        let res = val1 + val2;
        if *ierr != 0 {
            return res;
        }
        res
    }
}

/// `integrate` (`num_lib.f90`): sets `ierr = 0` and calls [`integrator`].
pub fn integrate(
    func: &mut Integrand<'_>,
    minx: f64,
    maxx: f64,
    args: &[f64],
    atol: f64,
    rtol: f64,
    max_steps: i32,
    ierr: &mut i32,
) -> f64 {
    *ierr = 0;
    integrator(func, minx, maxx, args, atol, rtol, max_steps, ierr)
}

/// `i4_uniform` (`mod_random.f90`): a uniform integer in `[min(a, b),
/// max(a, b)]` from the Park-Miller generator, with the single-precision
/// arithmetic upstream uses (`real(kind=4)`). `seed` is updated.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] for `seed == 0`, where upstream
/// prints a message and `stop`s (#660).
pub fn i4_uniform(a: i32, b: i32, seed: &mut i32) -> Result<i32, NumError> {
    const I4_HUGE: i32 = 2_147_483_647;
    if *seed == 0 {
        return Err(NumError::InvalidParameter(
            "i4_uniform: input value of seed = 0 stops upstream (#660)",
        ));
    }
    let k = *seed / 127_773;
    *seed = 16807_i32
        .wrapping_mul(seed.wrapping_sub(k.wrapping_mul(127_773)))
        .wrapping_sub(k.wrapping_mul(2836));
    if *seed < 0 {
        *seed = seed.wrapping_add(I4_HUGE);
    }
    let mut r: f32 = *seed as f32 * 4.656_612_875e-10_f32;
    r = (1.0_f32 - r) * (a.min(b) as f32 - 0.5_f32)
        + r * (a.max(b) as f32 + 0.5_f32);
    let mut value = r.round() as i32;
    value = value.max(a.min(b));
    value = value.min(a.max(b));
    Ok(value)
}

/// `perm_uniform` (`mod_random.f90`): a random permutation of
/// `base..base + n - 1` into `p`.
///
/// # Errors
///
/// Propagates the zero-seed error of [`i4_uniform`].
pub fn perm_uniform(
    n: i32,
    base: i32,
    seed: &mut i32,
    p: &mut [i32],
) -> Result<(), NumError> {
    for i in 1..=n {
        p[(i - 1) as usize] = (i - 1) + base;
    }
    for i in 1..=n {
        let j = i4_uniform(i, n, seed)?;
        let k = p[(i - 1) as usize];
        p[(i - 1) as usize] = p[(j - 1) as usize];
        p[(j - 1) as usize] = k;
    }
    Ok(())
}

/// `get_i4_uniform` (`num_lib.f90`): forwards to [`i4_uniform`].
///
/// # Errors
///
/// As [`i4_uniform`].
pub fn get_i4_uniform(a: i32, b: i32, seed: &mut i32) -> Result<i32, NumError> {
    i4_uniform(a, b, seed)
}

/// `get_perm_uniform` (`num_lib.f90`): forwards to [`perm_uniform`].
///
/// # Errors
///
/// As [`perm_uniform`].
pub fn get_perm_uniform(
    n: i32,
    base: i32,
    seed: &mut i32,
    p: &mut [i32],
) -> Result<(), NumError> {
    perm_uniform(n, base, seed, p)
}
