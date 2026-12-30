// SPDX-License-Identifier: GPL-3.0-only
//! GYRE minimum finding (`math/minim_m.fypp`): `solve_minim`,
//! `narrow_bracket` and `narrow_bisect` for `real(RD)` and `ext_rt` values.
//!
//! Optional arguments are `Option`s as in [`crate::root_m`]; an early
//! return after a failed evaluation leaves the brackets untouched.

#![allow(
    clippy::too_many_arguments,
    clippy::ref_option,
    clippy::missing_panics_doc
)]

use crate::par::NumPar;
use crate::root_m::{initial, EvalFn, Narrowed, RootOpts, RootReal};
use crate::search::Stat;
use crate::GyreError;

/// `sqrt(EPSILON(0._RD))` (`2**-26`, exact).
const SQRT_EPS: f64 = f64::from_bits(0x3E50_0000_0000_0000);

/// Result of `solve_minim`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolvedMinim<T> {
    /// `x_minim` (`None`: upstream returned before setting it).
    pub x_minim: Option<T>,
    /// `stat`.
    pub stat: Stat,
    /// `n_iter` (`None`: not set).
    pub n_iter: Option<i32>,
}

/// `solve_minim_r_` / `solve_minim_xr_` (`minim_m.fypp:57-128`).
/// `golden_r` is `GOLDEN_R`.
///
/// # Errors
///
/// `invalid bracket` or `minimum is not bracketed` (`@:ASSERT`) or callback
/// errors.
pub fn solve_minim<T: RootReal>(
    eval: &mut EvalFn<'_, T>,
    x_abc: [T; 3],
    x_tol: T,
    nm_p: &NumPar,
    golden_r: f64,
    opts: RootOpts,
    f_x_abc: [Option<T>; 3],
) -> Result<SolvedMinim<T>, GyreError> {
    let [mut a, mut b, mut c] = x_abc;
    let mut f = [None; 3];
    for (i, x) in [a, b, c].into_iter().enumerate() {
        if let Some(v) = f_x_abc[i] {
            f[i] = Some(v);
        } else {
            let (fv, stat) = eval(x)?;
            if stat != Stat::Ok {
                return Ok(SolvedMinim {
                    x_minim: None,
                    stat,
                    n_iter: None,
                });
            }
            f[i] = Some(fv);
        }
    }
    let [mut f_a, mut f_b, mut f_c] = f;
    let r = narrow_bracket(
        eval, &mut a, &mut b, &mut c, x_tol, nm_p, golden_r, opts, &mut f_a,
        &mut f_b, &mut f_c,
    )?;
    Ok(SolvedMinim {
        x_minim: Some(b),
        stat: r.stat,
        n_iter: r.n_iter,
    })
}

/// `narrow_bracket_r_` / `narrow_bracket_xr_` (`minim_m.fypp:132-167`).
///
/// # Errors
///
/// Errors of [`narrow_bisect`].
pub fn narrow_bracket<T: RootReal>(
    eval: &mut EvalFn<'_, T>,
    x_a: &mut T,
    x_b: &mut T,
    x_c: &mut T,
    x_tol: T,
    _nm_p: &NumPar,
    golden_r: f64,
    opts: RootOpts,
    f_x_a: &mut Option<T>,
    f_x_b: &mut Option<T>,
    f_x_c: &mut Option<T>,
) -> Result<Narrowed, GyreError> {
    narrow_bisect(
        eval, x_a, x_b, x_c, x_tol, golden_r, opts, f_x_a, f_x_b, f_x_c,
    )
}

/// `narrow_bisect_r_` / `narrow_bisect_xr_` (`minim_m.fypp:171-342`).
///
/// `1._RD/GOLDEN_R` and `1._RD-1._RD/GOLDEN_R` are real expressions that
/// multiply the (possibly extended) points, as in upstream.
///
/// # Errors
///
/// `invalid bracket` or `minimum is not bracketed` (`@:ASSERT`, `:216-220`)
/// or callback errors.
pub fn narrow_bisect<T: RootReal>(
    eval: &mut EvalFn<'_, T>,
    x_a: &mut T,
    x_b: &mut T,
    x_c: &mut T,
    x_tol: T,
    golden_r: f64,
    opts: RootOpts,
    f_x_a: &mut Option<T>,
    f_x_b: &mut Option<T>,
    f_x_c: &mut Option<T>,
) -> Result<Narrowed, GyreError> {
    let relative_tol = opts.relative_tol.unwrap_or(false);
    let mut a = *x_a;
    let mut b = *x_b;
    let mut c = *x_c;
    let mut f_a = match initial(eval, a, f_x_a)? {
        Ok(f) => f,
        Err(stat) => return Ok(early(stat)),
    };
    let mut f_b = match initial(eval, b, f_x_b)? {
        Ok(f) => f,
        Err(stat) => return Ok(early(stat)),
    };
    let mut f_c = match initial(eval, c, f_x_c)? {
        Ok(f) => f,
        Err(stat) => return Ok(early(stat)),
    };
    if !b.gt(a) || !c.gt(b) {
        return Err(GyreError::Assert("invalid bracket"));
    }
    if !(f_a.gt(f_b) && f_c.gt(f_b)) {
        return Err(GyreError::Assert("minimum is not bracketed"));
    }
    let mut i_iter = 0;
    let mut stat = Stat::Ok;
    loop {
        i_iter += 1;
        if let Some(lim) = opts.n_iter_max {
            if i_iter > lim {
                stat = Stat::IterMax;
                break;
            }
        }
        let tol = if relative_tol {
            T::from_r(SQRT_EPS)
                .add(T::from_r(0.5).mul(x_tol))
                .mul(a.abs().add(c.abs()))
        } else {
            T::from_r(SQRT_EPS).mul(a.abs().add(c.abs())).add(x_tol)
        };
        if c.sub(a).abs().le(tol) {
            break;
        }
        let w_b = 1.0 - 1.0 / golden_r;
        let w_e = 1.0 / golden_r;
        if b.sub(a).gt(c.sub(b)) {
            // New point in left interval
            let d = T::from_r(w_b).mul(b).add(T::from_r(w_e).mul(a));
            let (f_d, st) = eval(d)?;
            if st != Stat::Ok {
                return Ok(early(st));
            }
            if f_d.lt(f_b) {
                c = b;
                b = d;
                f_c = f_b;
                f_b = f_d;
            } else {
                a = d;
                f_a = f_d;
            }
        } else {
            // New point in right interval
            let d = T::from_r(w_b).mul(b).add(T::from_r(w_e).mul(c));
            let (f_d, st) = eval(d)?;
            if st != Stat::Ok {
                return Ok(early(st));
            }
            if f_d.lt(f_b) {
                a = b;
                b = d;
                f_a = f_b;
                f_b = f_d;
            } else {
                c = d;
                f_c = f_d;
            }
        }
    }
    *x_a = a;
    *x_b = b;
    *x_c = c;
    if let Some(v) = f_x_a {
        *v = f_a;
    }
    if let Some(v) = f_x_b {
        *v = f_b;
    }
    if let Some(v) = f_x_c {
        *v = f_c;
    }
    Ok(Narrowed {
        stat,
        n_iter: Some(i_iter),
    })
}

fn early(stat: Stat) -> Narrowed {
    Narrowed { stat, n_iter: None }
}
