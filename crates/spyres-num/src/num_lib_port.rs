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
use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa,
};

/// gfortran `-finit-real=snan` default local `real(dp)` bit pattern (`#1491`,
/// e.g. `mod_integrate.o` `.LC2`).
const SNAN_LOCAL: f64 = f64::from_bits(0x7FF4_0000_0000_0000);

/// `derivs` of `num_rk2.dek`: `(n, x, y, dydx) -> ierr`.
pub type Derivs<'a> = dyn FnMut(usize, f64, &mut [f64], &mut [f64]) -> i32 + 'a;

/// `rk2` (`num_rk2.dek:4-41`): one midpoint step. `yout` is set only when
/// `derivs` succeeds. Returns `ierr`.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `y`, `dydx`, or `yout` has
/// fewer than `n` elements (upstream indexes assumed-shape slices up to `n`
/// without bounds checks, `#169`, `#1801`).
pub fn rk2(
    n: usize,
    y: &mut [f64],
    dydx: &[f64],
    x: f64,
    h: f64,
    yout: &mut [f64],
    derivs: &mut Derivs<'_>,
) -> Result<i32, NumError> {
    if y.len() < n || dydx.len() < n || yout.len() < n {
        return Err(NumError::InvalidParameter(
            "rk2: y, dydx, and yout must have length at least n (#169, #1801)",
        ));
    }
    let hh = f_mul_mesa(h, 0.5);
    let mut yt = vec![SNAN_LOCAL; n];
    let mut dyt = vec![SNAN_LOCAL; n];
    for i in 0..n {
        yt[i] = f_add_mesa(y[i], f_mul_mesa(hh, dydx[i]));
    }
    let ierr = derivs(n, f_add_mesa(x, hh), &mut yt, &mut dyt);
    if ierr != 0 {
        return Ok(ierr);
    }
    for i in 0..n {
        yout[i] = f_add_mesa(y[i], f_mul_mesa(h, dyt[i]));
    }
    Ok(ierr)
}

/// `rk4` (`num_rk4.dek:4-53`): one classical fourth-order step. `yout` is set
/// only when all three `derivs` stages succeed. Returns `ierr`.
///
/// # Errors
///
/// Returns [`NumError::InvalidParameter`] when `y`, `dydx`, or `yout` has
/// fewer than `n` elements (upstream indexes assumed-shape slices up to `n`
/// without bounds checks, `#169`, `#1801`).
pub fn rk4(
    n: usize,
    y: &mut [f64],
    dydx: &[f64],
    x: f64,
    h: f64,
    yout: &mut [f64],
    derivs: &mut Derivs<'_>,
) -> Result<i32, NumError> {
    if y.len() < n || dydx.len() < n || yout.len() < n {
        return Err(NumError::InvalidParameter(
            "rk4: y, dydx, and yout must have length at least n (#169, #1801)",
        ));
    }
    let hh = f_mul_mesa(h, 0.5);
    let xh = f_add_mesa(x, hh);
    let mut yt = vec![SNAN_LOCAL; n];
    let mut dyt = vec![SNAN_LOCAL; n];
    let mut dym = vec![SNAN_LOCAL; n];
    for i in 0..n {
        yt[i] = f_add_mesa(y[i], f_mul_mesa(hh, dydx[i]));
    }
    let ierr = derivs(n, xh, &mut yt, &mut dyt);
    if ierr != 0 {
        return Ok(ierr);
    }
    for i in 0..n {
        yt[i] = f_add_mesa(y[i], f_mul_mesa(hh, dyt[i]));
    }
    let ierr = derivs(n, xh, &mut yt, &mut dym);
    if ierr != 0 {
        return Ok(ierr);
    }
    for i in 0..n {
        yt[i] = f_add_mesa(y[i], f_mul_mesa(h, dym[i]));
        dym[i] = f_add_mesa(dyt[i], dym[i]);
    }
    let ierr = derivs(n, f_add_mesa(x, h), &mut yt, &mut dyt);
    if ierr != 0 {
        return Ok(ierr);
    }
    for i in 0..n {
        let sum =
            f_add_mesa(f_add_mesa(dydx[i], dyt[i]), f_mul_mesa(2.0, dym[i]));
        yout[i] = f_add_mesa(y[i], f_div_mesa(f_mul_mesa(sum, h), 6.0));
    }
    Ok(ierr)
}

/// `dfridr` (`num_dfridr.dek:1-45`): Ridders' derivative of `func` at 0 with
/// initial step `hx`. Returns `(derivative, err)`.
pub fn dfridr(hx: f64, func: &mut dyn FnMut(f64) -> f64) -> (f64, f64) {
    const NTAB: usize = 20;
    let con2 = 2.0_f64;
    let con = f_sqrt_mesa(con2);
    let big = 1.0e50_f64;
    let safe = 2.0_f64;
    let mut a = [[0.0_f64; NTAB]; NTAB];
    let mut dfridr = 0.0_f64;
    let mut hh = hx;
    a[0][0] = f_div_mesa(f_sub_mesa(func(hh), func(-hh)), f_mul_mesa(2.0, hh));
    let mut err = big;
    for i in 2..=NTAB {
        hh = f_div_mesa(hh, con);
        a[0][i - 1] =
            f_div_mesa(f_sub_mesa(func(hh), func(-hh)), f_mul_mesa(2.0, hh));
        let mut fac = con2;
        for j in 2..=i {
            a[j - 1][i - 1] = f_div_mesa(
                f_sub_mesa(f_mul_mesa(a[j - 2][i - 1], fac), a[j - 2][i - 2]),
                f_sub_mesa(fac, 1.0),
            );
            fac = f_mul_mesa(fac, con2);
            // `maxpd` of `num_lib.o` (`__num_lib_MOD_dfridr+0x1b8`): the
            // destination is `|a(j,i) - a(j-1,i-1)|`, the second argument of
            // `num_dfridr.dek:41`.
            let errt = f_max_mesa(
                f_sub_mesa(a[j - 1][i - 1], a[j - 2][i - 2]).abs(),
                f_sub_mesa(a[j - 1][i - 1], a[j - 2][i - 1]).abs(),
            );
            if errt <= err {
                err = errt;
                dfridr = a[j - 1][i - 1];
            }
        }
        if f_sub_mesa(a[i - 1][i - 1], a[i - 2][i - 2]).abs()
            >= f_mul_mesa(safe, err)
        {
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
        f_div_mesa(f_add_mesa(y1, y2), 2.0)
    } else {
        f_add_mesa(
            y1,
            f_div_mesa(
                f_mul_mesa(f_sub_mesa(y2, y1), f_sub_mesa(x, x1)),
                f_sub_mesa(x2, x1),
            ),
        )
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
    // Operand order of `__num_lib_MOD_find0_quadratic` (`num_lib.o`
    // `+0x410..+0x5fc`): every `f_*_mesa` takes the destination register of
    // the SSE instruction first, which decides the NaN an operation returns
    // (and the default NaN of an invalid one). `x**2` is `x*x`; `-y1 + y2`
    // is `y2 - y1`.
    let (x3s, x2s, x1s) = (xx3 * xx3, xx2 * xx2, xx1 * xx1);
    // `+0x44b..+0x474`.
    let d21 = f_sub_mesa(yy2, yy1);
    let d13 = f_sub_mesa(yy1, yy3);
    let d32 = f_sub_mesa(yy3, yy2);
    let e31 = f_sub_mesa(xx3, xx1);
    // `+0x487..+0x4c6`: the squared factor `t` and `s = 4 * (...)`.
    let p1 = f_mul_mesa(d21, x3s);
    let p2 = f_mul_mesa(d13, x2s);
    let q = f_mul_mesa(yy3, xx1);
    let r1 = f_mul_mesa(d21, xx3);
    let r2 = f_mul_mesa(d13, xx2);
    let t = f_add_mesa(p1, p2);
    let p3 = f_mul_mesa(d32, x1s);
    let r3 = f_mul_mesa(d32, xx1);
    let sum_r = f_add_mesa(r1, r2);
    let t = f_add_mesa(t, p3);
    let x13 = f_mul_mesa(xx3, xx1);
    let sum_r = f_add_mesa(sum_r, r3);
    let four_s = f_mul_mesa(sum_r, 4.0);
    let t2 = f_mul_mesa(t, t);
    // `+0x4d7..+0x518`.
    let u1 = f_mul_mesa(f_mul_mesa(x13, e31), yy2);
    let w = f_sub_mesa(f_mul_mesa(yy1, xx3), q);
    let y1x3s = f_mul_mesa(yy1, x3s);
    let u2 = f_mul_mesa(w, x2s);
    let u = f_add_mesa(u1, u2);
    let z = f_sub_mesa(f_mul_mesa(yy3, x1s), y1x3s);
    let u3 = f_mul_mesa(z, xx2);
    let u = f_add_mesa(u, u3);
    // `+0x51d..+0x526`.
    let s2 = f_sub_mesa(t2, f_mul_mesa(u, four_s));
    if s2 < 0.0 {
        return (0.0, -1);
    }
    let b = s2.sqrt();
    // `+0x535..+0x5a5`.
    let d12 = f_sub_mesa(yy1, yy2);
    let d23 = f_sub_mesa(yy2, yy3);
    let d31 = f_sub_mesa(yy3, yy1);
    let a2 = f_mul_mesa(x1s, d23);
    let a3 = f_mul_mesa(x2s, d31);
    let dd1 = f_mul_mesa(d12, xx3);
    let dd2 = f_mul_mesa(d23, xx1);
    let a1 = f_mul_mesa(x3s, d12);
    let dd2 = f_add_mesa(dd2, dd1);
    let dd3 = f_mul_mesa(d31, xx2);
    let a = f_add_mesa(f_add_mesa(a1, a2), a3);
    let sum_d = f_add_mesa(dd3, dd2);
    let denom = f_add_mesa(sum_d, sum_d);
    // `maxsd`/`minsd` chain (`+0x56e..+0x591`): the second abscissa is the
    // destination of the first.
    let mx = f_max_mesa(f_max_mesa(xx2, xx1), xx3);
    let mn = f_min_mesa(f_min_mesa(xx2, xx1), xx3);
    // `+0x599..+0x5b3`: `(b + a) / denom`, else `(a - b) / denom`.
    let mut x = f_div_mesa(f_add_mesa(b, a), denom);
    if x > mx {
        x = f_div_mesa(f_sub_mesa(a, b), denom);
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
    x = f_div_mesa(f_add_mesa(f_add_mesa(minx, minx), maxx), 3.0);
    r = f_add_mesa(r, f_mul_mesa(func(x, args, ierr), 3.0));
    if *ierr != 0 {
        return r;
    }
    x = f_div_mesa(f_add_mesa(minx, f_add_mesa(maxx, maxx)), 3.0);
    r = f_add_mesa(r, f_mul_mesa(func(x, args, ierr), 3.0));
    if *ierr != 0 {
        return r;
    }
    x = maxx;
    r = f_add_mesa(r, func(x, args, ierr));
    if *ierr != 0 {
        return r;
    }
    f_mul_mesa(r, f_mul_mesa(0.125, f_sub_mesa(maxx, minx)))
}

/// `integrator` (`mod_integrate.f90:30-79`): adaptive Simpson 3/8
/// integration. On the early returns (`max_steps < 1`, `maxx < minx`, and the
/// `simp38` `ierr != 0` exits) upstream gfortran `-finit-real=snan` returns
/// `0x7FF4_0000_0000_0000` (`#1491`, `mod_integrate.o` `.LC2` at `0x327`).
#[allow(clippy::too_many_arguments)]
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
        return SNAN_LOCAL;
    }
    *ierr = 0;
    let xlow = minx;
    let xhigh = maxx;
    let xmid = f_mul_mesa(f_add_mesa(xlow, xhigh), 0.5);
    if xhigh < xlow {
        *ierr = -1;
        return SNAN_LOCAL;
    }
    let mut val1 = simp38(func, xlow, xhigh, args, ierr);
    if *ierr != 0 {
        return SNAN_LOCAL;
    }
    let left = simp38(func, xlow, xmid, args, ierr);
    let right = simp38(func, xmid, xhigh, args, ierr);
    if *ierr != 0 {
        return SNAN_LOCAL;
    }
    let mut val2 = f_add_mesa(right, left);
    if val1 == 0.0 || val2 == 0.0 {
        return val2;
    }
    let diff = f_sub_mesa(val1, val2).abs();
    if diff < atol || f_div_mesa(diff, val1) < rtol {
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
        let res = f_add_mesa(val2, val1);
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

#[cfg(test)]
mod tests {
    use super::{get_i4_uniform, get_perm_uniform, i4_uniform, perm_uniform};

    #[test]
    fn uniform_int_and_perm_wrappers_delegate_cleanly() {
        let mut s1 = 12345;
        let mut s2 = 12345;
        let a = get_i4_uniform(3, 17, &mut s1).expect("get_i4_uniform");
        let b = i4_uniform(3, 17, &mut s2).expect("i4_uniform");
        assert_eq!(a, b);
        assert_eq!(s1, s2);
        assert!((3..=17).contains(&a));

        let mut p1 = [0_i32; 6];
        let mut p2 = [0_i32; 6];
        get_perm_uniform(6, 1, &mut s1, &mut p1).expect("get_perm_uniform");
        perm_uniform(6, 1, &mut s2, &mut p2).expect("perm_uniform");
        assert_eq!(p1, p2);
        assert_eq!(s1, s2);
        p1.sort_unstable();
        assert_eq!(p1, [1, 2, 3, 4, 5, 6]);
    }
}
