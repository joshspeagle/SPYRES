//! Brent's one-dimensional minimizers as in `num/private/mod_brent.f90`:
//! `eval_global_min` (`:14-260`) and `eval_local_min` (`:263-510`), with the
//! public entries `brent_global_min` and `brent_local_min` of
//! `num_brent.dek`. Upstream returns the minimum value and sets `x` and
//! `ierr`; here the three come back as `(value, x, ierr)`. `ierr = -1` when
//! `max_tries` is exhausted. Fortran `max` follows gfortran SSE2 `maxsd`
//! operand order (`mod_brent.o:0x103f`).

#![allow(clippy::manual_midpoint, clippy::assign_op_pattern)]

use spyres_math::f_max_mesa;

/// `eval_global_min` (`mod_brent.f90:14-260`): global minimum of `f` on
/// `[a, b]` given a bound `m` on the second derivative. Returns
/// `(value, x, ierr)`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn eval_global_min(
    max_tries: i32,
    a: f64,
    b: f64,
    c: f64,
    m: f64,
    machep: f64,
    e: f64,
    t: f64,
    f: &mut dyn FnMut(f64) -> f64,
) -> (f64, f64, i32) {
    let mut ierr = 0;
    let mut a0 = b;
    let mut x = a0;
    let mut a2 = a;
    let mut y0 = f(b);
    let yb = y0;
    let mut y2 = f(a);
    let mut y = y2;
    if y0 < y {
        y = y0;
    } else {
        x = a;
    }
    if m <= 0.0 || b <= a {
        return (y, x, ierr);
    }
    let m2 = 0.5 * (1.0 + 16.0 * machep) * m;
    let mut sc = if c <= a || b <= c { 0.5 * (a + b) } else { c };
    let mut y1 = f(sc);
    let mut k: i32 = 3;
    let mut d0 = a2 - sc;
    let mut h = 9.0 / 11.0;
    if y1 < y {
        x = sc;
        y = y1;
    }
    let mut y3;
    let mut iter = 1_i32;
    while i64::from(iter) <= i64::from(max_tries) + 1 {
        if iter > max_tries {
            ierr = -1;
            break;
        }
        let d1 = a2 - a0;
        let d2 = sc - a0;
        let z2 = b - a2;
        let z0 = y2 - y1;
        let z1 = y2 - y0;
        let mut r = d1 * d1 * z0 - d0 * d0 * z1;
        let mut p = r;
        let qs = 2.0 * (d0 * z1 - d1 * z0);
        let mut q = qs;
        let mut a3;
        if k < 1_000_000 || y2 <= y {
            loop {
                if q * (r * (yb - y2) + z2 * q * ((y2 - y) + t))
                    < z2 * m2 * r * (z2 * q - r)
                {
                    a3 = a2 + r / q;
                    y3 = f(a3);
                    if y3 < y {
                        x = a3;
                        y = y3;
                    }
                }
                k = (1611 * k) % 1_048_576;
                q = 1.0;
                r = (b - a) * 0.00001 * f64::from(k);
                if z2 <= r {
                    break;
                }
            }
        } else {
            k = (1611 * k) % 1_048_576;
            q = 1.0;
            r = (b - a) * 0.00001 * f64::from(k);
            while r < z2 {
                if q * (r * (yb - y2) + z2 * q * ((y2 - y) + t))
                    < z2 * m2 * r * (z2 * q - r)
                {
                    a3 = a2 + r / q;
                    y3 = f(a3);
                    if y3 < y {
                        x = a3;
                        y = y3;
                    }
                }
                k = (1611 * k) % 1_048_576;
                q = 1.0;
                r = (b - a) * 0.00001 * f64::from(k);
            }
        }
        r = m2 * d0 * d1 * d2;
        let s = (((y2 - y) + t) / m2).sqrt();
        h = 0.5 * (1.0 + h);
        p = h * (p + 2.0 * r * s);
        q += 0.5 * qs;
        r = -0.5 * (d0 + (z0 + 2.01 * e) / (d0 * m2));
        if r < s || d0 < 0.0 {
            r = a2 + s;
        } else {
            r = a2 + r;
        }
        a3 = if 0.0 < p * q { a2 + p / q } else { r };
        loop {
            a3 = f_max_mesa(a3, r);
            if b <= a3 {
                a3 = b;
                y3 = yb;
            } else {
                y3 = f(a3);
            }
            if y3 < y {
                x = a3;
                y = y3;
            }
            d0 = a3 - a2;
            if a3 <= r {
                break;
            }
            p = 2.0 * (y2 - y3) / (m * d0);
            if (1.0 + 9.0 * machep) * d0 <= p.abs() {
                break;
            }
            if 0.5 * m2 * (d0 * d0 + p * p) <= (y2 - y) + (y3 - y) + 2.0 * t {
                break;
            }
            a3 = 0.5 * (a2 + a3);
            h *= 0.9;
        }
        if b <= a3 {
            break;
        }
        a0 = sc;
        sc = a2;
        a2 = a3;
        y0 = y1;
        y1 = y2;
        y2 = y3;
        iter += 1;
    }
    (y, x, ierr)
}

/// `eval_local_min` (`mod_brent.f90:263-510`): local minimum of `f` on
/// `[a, b]`. Returns `(value, x, ierr)`.
#[allow(clippy::too_many_lines)]
pub fn eval_local_min(
    max_tries: i32,
    a: f64,
    b: f64,
    eps: f64,
    t: f64,
    f: &mut dyn FnMut(f64) -> f64,
) -> (f64, f64, i32) {
    let mut ierr = 0;
    let c = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut sa = a;
    let mut sb = b;
    let mut x = sa + c * (sb - sa);
    let mut fx = f(x);
    let mut w = x;
    let mut v = w;
    let mut e = 0.0_f64;
    let mut fw = fx;
    let mut fv = fw;
    let mut d = 0.0_f64;
    let mut iter = 1_i32;
    while i64::from(iter) <= i64::from(max_tries) + 1 {
        let m = 0.5 * (sa + sb);
        let tol = eps * x.abs() + t;
        let t2 = 2.0 * tol;
        if (x - m).abs() <= t2 - 0.5 * (sb - sa) {
            break;
        }
        if iter > max_tries {
            ierr = -1;
            break;
        }
        let mut r = 0.0_f64;
        let mut q = r;
        let mut p = q;
        if tol < e.abs() {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if 0.0 < q {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = d;
        }
        let mut u;
        if p.abs() < (0.5 * q * r).abs() && q * (sa - x) < p && p < q * (sb - x)
        {
            d = p / q;
            u = x + d;
            if (u - sa) < t2 || (sb - u) < t2 {
                d = if x < m { tol } else { -tol };
            }
        } else {
            e = if x < m { sb - x } else { sa - x };
            d = c * e;
        }
        if tol <= d.abs() {
            u = x + d;
        } else if 0.0 < d {
            u = x + tol;
        } else {
            u = x - tol;
        }
        let fu = f(u);
        if fu <= fx {
            if u < x {
                sb = x;
            } else {
                sa = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                sa = u;
            } else {
                sb = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
        iter += 1;
    }
    (fx, x, ierr)
}

/// `brent_global_min` (`num_brent.dek`): forwards to [`eval_global_min`].
#[allow(clippy::too_many_arguments)]
pub fn brent_global_min(
    max_tries: i32,
    a: f64,
    b: f64,
    c: f64,
    m: f64,
    machep: f64,
    e: f64,
    t: f64,
    f: &mut dyn FnMut(f64) -> f64,
) -> (f64, f64, i32) {
    eval_global_min(max_tries, a, b, c, m, machep, e, t, f)
}

/// `brent_local_min` (`num_brent.dek`): forwards to [`eval_local_min`].
pub fn brent_local_min(
    max_tries: i32,
    a: f64,
    b: f64,
    eps: f64,
    t: f64,
    f: &mut dyn FnMut(f64) -> f64,
) -> (f64, f64, i32) {
    eval_local_min(max_tries, a, b, eps, t, f)
}
