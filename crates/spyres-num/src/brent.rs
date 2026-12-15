//! Brent (1973) root-finding (`num`).
//!
//! Ports `num/private/mod_brent.f90` (`eval_brent_safe_zero`) and
//! `num/public/num_brent.dek` (`brent_safe_zero`) into Safe Rust in `f64`
//! precision. Univariate minimizers (`brent_local_min`, `brent_global_min`,
//! `eval_local_min`, `eval_global_min`) live in [`mod_brent`](crate::mod_brent).
//!
//! # Algorithmic Overview & Guarantees
//!
//! - [`brent_safe_zero`] combines bisection, linear secant interpolation, and
//!   inverse quadratic interpolation so that the bracket width $[b, c]$
//!   contracts superlinearly on smooth functions while never converging slower
//!   than bisection.
//! - [`brent_safe_zero`] forwards directly to [`eval_brent_safe_zero`]
//!   (`num/public/num_brent.dek:163-175`), matching upstream's unbounded loop,
//!   absent sign-change rejection, and absent finiteness checks (`#1114`).

use crate::NumError;

/// Finds a root $x \in [a, b]$ of $f(x) = 0$ via Brent's (1973) inverse
/// quadratic, secant, and bisection algorithm (`num/public/num_brent.dek:163-175`).
///
/// Takes pre-evaluated endpoint values `fa = f(a)` and `fb = f(b)` and
/// delegates directly to [`eval_brent_safe_zero`] (matching upstream's unbounded
/// loop, no upfront sign-change check, and no finiteness guard).
///
/// # Errors
///
/// Propagates any error returned by `func` (`ierr /= 0` upstream).
pub fn brent_safe_zero<F>(
    a: f64,
    b: f64,
    eps: f64,
    t: f64,
    epsy: f64,
    func: F,
    fa: f64,
    fb: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<f64, NumError>,
{
    eval_brent_safe_zero(a, b, eps, t, epsy, func, fa, fb)
}

/// `eval_brent_safe_zero` as upstream writes it
/// (`num/private/mod_brent.f90:513-705`): Brent's zero on the change-of-sign
/// interval `[a, b]` with the caller's `fa_in = f(a)` and `fb_in = f(b)`.
///
/// No iteration cap (the loop at `:615` is an unbounded `do`), no finiteness
/// tests, and no check that `fa_in` and `fb_in` differ in sign. It stops when
/// `abs(m) <= tol`, `fb == 0` or `abs(fb) < epsy`, and returns `(sb, fb)`.
/// The interpolation keeps upstream's `a` in place of `q` (`:653`, #194).
///
/// # Errors
///
/// Propagates an error from `func`, as upstream returns on `ierr /= 0`
/// (`:683-684`).
pub fn eval_brent_safe_zero<F>(
    a: f64,
    b: f64,
    machep: f64,
    t: f64,
    epsy: f64,
    mut func: F,
    fa_in: f64,
    fb_in: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<f64, NumError>,
{
    let mut sa = a;
    let mut sb = b;
    let mut fa = fa_in;
    let mut fb = fb_in;
    let mut c = sa;
    let mut fc = fa;
    let mut e = sb - sa;
    let mut d = e;
    loop {
        if fc.abs() < fb.abs() {
            sa = sb;
            sb = c;
            c = sa;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 2.0 * machep * sb.abs() + t;
        let m = 0.5 * (c - sb);
        if m.abs() <= tol || fb == 0.0 {
            break;
        }
        if e.abs() < tol || fa.abs() <= fb.abs() {
            e = m;
            d = e;
        } else {
            let mut s = spyres_math::f_div_mesa(fb, fa);
            let (mut p, mut q);
            if sa == c {
                p = spyres_math::f_mul_mesa(spyres_math::f_mul_mesa(2.0, m), s);
                q = spyres_math::f_sub_mesa(1.0, s);
            } else {
                q = spyres_math::f_div_mesa(fa, fc);
                let r = spyres_math::f_div_mesa(fb, fc);
                p = spyres_math::f_mul_mesa(
                    s,
                    spyres_math::f_sub_mesa(
                        spyres_math::f_mul_mesa(
                            spyres_math::f_mul_mesa(
                                spyres_math::f_mul_mesa(2.0, m),
                                a,
                            ),
                            spyres_math::f_sub_mesa(q, r),
                        ),
                        spyres_math::f_mul_mesa(
                            spyres_math::f_sub_mesa(sb, sa),
                            spyres_math::f_sub_mesa(r, 1.0),
                        ),
                    ),
                );
                q = spyres_math::f_mul_mesa(
                    spyres_math::f_mul_mesa(
                        spyres_math::f_sub_mesa(q, 1.0),
                        spyres_math::f_sub_mesa(r, 1.0),
                    ),
                    spyres_math::f_sub_mesa(s, 1.0),
                );
            }
            if 0.0 < p {
                q = -q;
            } else {
                p = -p;
            }
            s = e;
            e = d;
            if spyres_math::f_mul_mesa(2.0, p)
                < spyres_math::f_sub_mesa(
                    spyres_math::f_mul_mesa(spyres_math::f_mul_mesa(3.0, m), q),
                    spyres_math::f_mul_mesa(tol, q).abs(),
                )
                && p < spyres_math::f_mul_mesa(
                    spyres_math::f_mul_mesa(0.5, s),
                    q,
                )
                .abs()
            {
                d = spyres_math::f_div_mesa(p, q);
            } else {
                e = m;
                d = e;
            }
        }
        sa = sb;
        fa = fb;
        if tol < d.abs() {
            sb += d;
        } else if 0.0 < m {
            sb += tol;
        } else {
            sb -= tol;
        }
        fb = func(sb)?;
        if fb.abs() < epsy {
            break;
        }
        if (0.0 < fb && 0.0 < fc) || (fb <= 0.0 && fc <= 0.0) {
            c = sa;
            fc = fa;
            e = sb - sa;
            d = e;
        }
    }
    Ok((sb, fb))
}
