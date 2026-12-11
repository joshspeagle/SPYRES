// SPDX-License-Identifier: GPL-3.0-only
//! GYRE root solvers (`math/root_m.fypp`): `solve_root`, `narrow_bracket`,
//! `narrow_brent` (real and extended-real values), `narrow_secant`,
//! `narrow_ridders` (complex and extended-complex values) and
//! `expand_bracket`, for the four instantiations `real(RD)`, `ext_real`,
//! `complex(RD)` and `ext_complex`.
//!
//! Upstream's optional arguments are `Option`s: an absent `f_x_a` is
//! evaluated, a present one is read on entry and written on exit
//! (`&mut Option<T>`). Where upstream returns early with a non-zero status
//! it leaves `n_iter` and the brackets untouched, which the `Option`
//! returns reproduce.

#![allow(
    clippy::too_many_arguments,
    clippy::ref_option,
    clippy::missing_panics_doc
)]

use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::grid::fmax;
use crate::par::NumPar;
use crate::search::Stat;
use crate::GyreError;

/// `EPSILON(0._RD)`.
const EPS: f64 = f64::EPSILON;

/// Real-valued instance (`real(RD)` or `ext_rt`) of `root_m`'s `${T}$`.
pub trait RootReal: Copy {
    /// `${T}$(r)` for a real constant `r`.
    fn from_r(r: f64) -> Self;
    /// `a + b`.
    #[must_use]
    fn add(self, b: Self) -> Self;
    /// `a - b`.
    #[must_use]
    fn sub(self, b: Self) -> Self;
    /// `a*b`.
    #[must_use]
    fn mul(self, b: Self) -> Self;
    /// `a/b`.
    #[must_use]
    fn div(self, b: Self) -> Self;
    /// `-a`.
    #[must_use]
    fn neg(self) -> Self;
    /// `abs(a)`.
    #[must_use]
    fn abs(self) -> Self;
    /// `a == b`.
    fn eq(self, b: Self) -> bool;
    /// `a < b`.
    fn lt(self, b: Self) -> bool;
    /// `a > b`.
    fn gt(self, b: Self) -> bool;
    /// `a <= b`.
    fn le(self, b: Self) -> bool;
    /// `a >= b`.
    fn ge(self, b: Self) -> bool;
    /// `max(a, b)`.
    #[must_use]
    fn max(a: Self, b: Self) -> Self;
}

// Text-order arithmetic through the x86 NaN helpers (#1606).
impl RootReal for f64 {
    fn from_r(r: f64) -> Self {
        r
    }
    fn add(self, b: Self) -> Self {
        spyres_math::f_add_mesa(self, b)
    }
    fn sub(self, b: Self) -> Self {
        spyres_math::f_sub_mesa(self, b)
    }
    fn mul(self, b: Self) -> Self {
        spyres_math::f_mul_mesa(self, b)
    }
    fn div(self, b: Self) -> Self {
        spyres_math::f_div_mesa(self, b)
    }
    fn neg(self) -> Self {
        -self
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn eq(self, b: Self) -> bool {
        self == b
    }
    fn lt(self, b: Self) -> bool {
        self < b
    }
    fn gt(self, b: Self) -> bool {
        self > b
    }
    fn le(self, b: Self) -> bool {
        self <= b
    }
    fn ge(self, b: Self) -> bool {
        self >= b
    }
    fn max(a: Self, b: Self) -> Self {
        // `max(abs(f_a), abs(f_b))` in `expand_bracket_c_` (`root_m.o`
        // +0x447c: `maxsd` with `abs(f_a)` as source, `abs(f_b)` as
        // destination).
        fmax(b, a)
    }
}

impl RootReal for ExtR {
    fn from_r(r: f64) -> Self {
        Self::from_real(r)
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn sub(self, b: Self) -> Self {
        self - b
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn div(self, b: Self) -> Self {
        self / b
    }
    fn neg(self) -> Self {
        -self
    }
    fn abs(self) -> Self {
        ExtR::abs(self)
    }
    fn eq(self, b: Self) -> bool {
        self.ext_eq(b)
    }
    fn lt(self, b: Self) -> bool {
        ExtR::lt(self, b)
    }
    fn gt(self, b: Self) -> bool {
        ExtR::gt(self, b)
    }
    fn le(self, b: Self) -> bool {
        ExtR::le(self, b)
    }
    fn ge(self, b: Self) -> bool {
        ExtR::ge(self, b)
    }
    fn max(a: Self, b: Self) -> Self {
        ExtR::max(a, b)
    }
}

/// Complex-valued instance (`complex(RD)` or `ext_ct`) of `root_m`'s
/// `${T}$`; [`RootNum::Re`] is `${T_R}$`.
pub trait RootNum: Copy {
    /// The matching real type `${T_R}$`.
    type Re: RootReal;
    /// `${T}$(r)` for a real constant `r` (imaginary part `+0`).
    fn from_r(r: f64) -> Self;
    /// `a + b`.
    #[must_use]
    fn add(self, b: Self) -> Self;
    /// `a - b`.
    #[must_use]
    fn sub(self, b: Self) -> Self;
    /// `a*b`.
    #[must_use]
    fn mul(self, b: Self) -> Self;
    /// `a/b`.
    #[must_use]
    fn div(self, b: Self) -> Self;
    /// `r*a` with `r` a real constant.
    #[must_use]
    fn rmul(r: f64, a: Self) -> Self;
    /// `sqrt(a)`.
    #[must_use]
    fn sqrt(self) -> Self;
    /// `abs(a)`.
    fn abs(self) -> Self::Re;
    /// `a == b`.
    fn eq(self, b: Self) -> bool;
}

impl RootNum for Cplx {
    type Re = f64;
    fn from_r(r: f64) -> Self {
        Self::from_real(r)
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn sub(self, b: Self) -> Self {
        self - b
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn div(self, b: Self) -> Self {
        self / b
    }
    fn rmul(r: f64, a: Self) -> Self {
        Self::real_mul(r, a)
    }
    fn sqrt(self) -> Self {
        crate::crmath::sqrt_c(self)
    }
    fn abs(self) -> f64 {
        crate::crmath::abs_c(self)
    }
    fn eq(self, b: Self) -> bool {
        self.feq(b)
    }
}

impl RootNum for ExtC {
    type Re = ExtR;
    fn from_r(r: f64) -> Self {
        Self::from_real(r)
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn sub(self, b: Self) -> Self {
        self - b
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn div(self, b: Self) -> Self {
        self / b
    }
    fn rmul(r: f64, a: Self) -> Self {
        Self::from_real(r) * a
    }
    fn sqrt(self) -> Self {
        ExtC::sqrt(self)
    }
    fn abs(self) -> ExtR {
        ExtC::abs(self)
    }
    fn eq(self, b: Self) -> bool {
        self.ext_eq(b)
    }
}

/// Optional arguments shared by the narrowing routines.
#[derive(Debug, Clone, Copy, Default)]
pub struct RootOpts {
    /// `n_iter_max` (absent: no iteration limit).
    pub n_iter_max: Option<i32>,
    /// `relative_tol` (absent: `.FALSE.`).
    pub relative_tol: Option<bool>,
}

/// Result of a narrowing routine: the status and, when the iteration
/// started, `n_iter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Narrowed {
    /// `stat`.
    pub stat: Stat,
    /// `n_iter` (`None`: upstream returned before setting it).
    pub n_iter: Option<i32>,
}

/// Result of `solve_root`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solved<T> {
    /// `x_root` (`None`: upstream returned before setting it).
    pub x_root: Option<T>,
    /// `stat`.
    pub stat: Stat,
    /// `n_iter` (`None`: not set).
    pub n_iter: Option<i32>,
}

/// An evaluation callback `eval_func(x, func, stat)`.
pub type EvalFn<'a, T> = dyn FnMut(T) -> Result<(T, Stat), GyreError> + 'a;

/// Evaluate the optional initial value: `f_x` if present, else the callback.
/// Returns `Err(stat)` when the callback fails.
pub(crate) fn initial<T: Copy>(
    eval: &mut EvalFn<'_, T>,
    x: T,
    f_x: &Option<T>,
) -> Result<Result<T, Stat>, GyreError> {
    if let Some(f) = f_x {
        Ok(Ok(*f))
    } else {
        let (f, stat) = eval(x)?;
        if stat != Stat::Ok {
            return Ok(Err(stat));
        }
        Ok(Ok(f))
    }
}

/// `solve_root_r_` / `solve_root_rx_` (`math/root_m.fypp:69-128`).
///
/// # Errors
///
/// Unbracketed interval, invalid `r_root_solver`, or callback errors.
pub fn solve_root_real<T: RootReal>(
    eval: &mut EvalFn<'_, T>,
    x_a: T,
    x_b: T,
    x_tol: T,
    nm_p: &NumPar,
    opts: RootOpts,
    f_x_a: Option<T>,
    f_x_b: Option<T>,
) -> Result<Solved<T>, GyreError> {
    let mut a = x_a;
    let mut b = x_b;
    let f_a = match initial(eval, a, &f_x_a)? {
        Ok(f) => f,
        Err(stat) => {
            return Ok(Solved {
                x_root: None,
                stat,
                n_iter: None,
            })
        }
    };
    let f_b = match initial(eval, b, &f_x_b)? {
        Ok(f) => f,
        Err(stat) => {
            return Ok(Solved {
                x_root: None,
                stat,
                n_iter: None,
            })
        }
    };
    let mut fa = Some(f_a);
    let mut fb = Some(f_b);
    let r = narrow_bracket_real(
        eval, &mut a, &mut b, x_tol, nm_p, opts, &mut fa, &mut fb,
    )?;
    Ok(Solved {
        x_root: Some(b),
        stat: r.stat,
        n_iter: r.n_iter,
    })
}

/// `solve_root_c_` / `solve_root_cx_` (`math/root_m.fypp:136-195`).
///
/// # Errors
///
/// Invalid `c_root_solver`, unbracketed or singular iteration, or callback
/// errors.
pub fn solve_root_complex<T: RootNum>(
    eval: &mut EvalFn<'_, T>,
    z_a: T,
    z_b: T,
    z_tol: T::Re,
    nm_p: &NumPar,
    opts: RootOpts,
    f_z_a: Option<T>,
    f_z_b: Option<T>,
) -> Result<Solved<T>, GyreError> {
    let mut a = z_a;
    let mut b = z_b;
    let f_a = match initial(eval, a, &f_z_a)? {
        Ok(f) => f,
        Err(stat) => {
            return Ok(Solved {
                x_root: None,
                stat,
                n_iter: None,
            })
        }
    };
    let f_b = match initial(eval, b, &f_z_b)? {
        Ok(f) => f,
        Err(stat) => {
            return Ok(Solved {
                x_root: None,
                stat,
                n_iter: None,
            })
        }
    };
    let mut fa = Some(f_a);
    let mut fb = Some(f_b);
    let r = narrow_bracket_complex(
        eval, &mut a, &mut b, z_tol, nm_p, opts, &mut fa, &mut fb,
    )?;
    Ok(Solved {
        x_root: Some(b),
        stat: r.stat,
        n_iter: r.n_iter,
    })
}

/// `narrow_bracket_r_` / `narrow_bracket_rx_` (`root_m.fypp:203-240`).
///
/// # Errors
///
/// `r_root_solver` other than `BRENT`, or [`narrow_brent`] errors.
pub fn narrow_bracket_real<T: RootReal>(
    eval: &mut EvalFn<'_, T>,
    x_a: &mut T,
    x_b: &mut T,
    x_tol: T,
    nm_p: &NumPar,
    opts: RootOpts,
    f_x_a: &mut Option<T>,
    f_x_b: &mut Option<T>,
) -> Result<Narrowed, GyreError> {
    match nm_p.r_root_solver.as_str() {
        "BRENT" => narrow_brent(eval, x_a, x_b, x_tol, opts, f_x_a, f_x_b),
        _ => Err(GyreError::Abort("invalid r_root_solver")),
    }
}

/// `narrow_brent_r_` / `narrow_brent_rx_` (`root_m.fypp:244-459`).
///
/// `d` and `e` are unset on entry upstream; the first pass of the loop
/// always sets them (`c = b` makes the sign test true), so the zero start
/// value is never read.
///
/// # Errors
///
/// `root is not bracketed` (`@:ASSERT`, `:296`) or callback errors.
pub fn narrow_brent<T: RootReal>(
    eval: &mut EvalFn<'_, T>,
    x_a: &mut T,
    x_b: &mut T,
    x_tol: T,
    opts: RootOpts,
    f_x_a: &mut Option<T>,
    f_x_b: &mut Option<T>,
) -> Result<Narrowed, GyreError> {
    let relative_tol = opts.relative_tol.unwrap_or(false);
    let zero = T::from_r(0.0);
    let mut a = *x_a;
    let mut b = *x_b;
    let mut f_a = match initial(eval, a, f_x_a)? {
        Ok(f) => f,
        Err(stat) => return Ok(Narrowed { stat, n_iter: None }),
    };
    let mut f_b = match initial(eval, b, f_x_b)? {
        Ok(f) => f,
        Err(stat) => return Ok(Narrowed { stat, n_iter: None }),
    };
    let mut c = b;
    let mut f_c = f_b;
    let mut d = zero;
    let mut e = zero;
    if !((f_a.ge(zero) && f_b.le(zero)) || (f_a.le(zero) && f_b.ge(zero))) {
        return Err(GyreError::Assert("root is not bracketed"));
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
        if f_b.gt(zero) == f_c.gt(zero) {
            c = a;
            f_c = f_a;
            d = b.sub(a);
            e = d;
        }
        if f_c.abs().lt(f_b.abs()) {
            a = b;
            b = c;
            c = a;
            f_a = f_b;
            f_b = f_c;
            f_c = f_a;
        }
        let tol = if relative_tol {
            T::from_r(2.0 * EPS).add(x_tol).mul(b.abs())
        } else {
            T::from_r(2.0 * EPS).mul(b.abs()).add(x_tol)
        };
        let m = T::from_r(0.5).mul(c.sub(b));
        if m.abs().le(tol) || f_b.eq(zero) {
            break;
        }
        if e.abs().lt(tol) || f_a.abs().lt(f_b.abs()) {
            d = m;
            e = d;
        } else {
            let mut s = f_b.div(f_a);
            let (mut p, mut q);
            if a.eq(c) {
                p = T::from_r(2.0).mul(m).mul(s);
                q = T::from_r(1.0).sub(s);
            } else {
                q = f_a.div(f_c);
                let r = f_b.div(f_c);
                p = s.mul(
                    T::from_r(2.0)
                        .mul(m)
                        .mul(q)
                        .mul(q.sub(r))
                        .sub(b.sub(a).mul(r.sub(T::from_r(1.0)))),
                );
                q = q
                    .sub(T::from_r(1.0))
                    .mul(r.sub(T::from_r(1.0)))
                    .mul(s.sub(T::from_r(1.0)));
            }
            if p.gt(zero) {
                q = q.neg();
            } else {
                p = p.neg();
            }
            s = e;
            e = d;
            if T::from_r(2.0)
                .mul(p)
                .lt(T::from_r(3.0).mul(m).mul(q).sub(tol.mul(q).abs()))
                && p.lt(T::from_r(0.5).mul(s).mul(q).abs())
            {
                d = p.div(q);
            } else {
                d = m;
                e = d;
            }
        }
        a = b;
        f_a = f_b;
        if d.abs().gt(tol) {
            b = b.add(d);
        } else if m.gt(zero) {
            b = b.add(tol);
        } else {
            b = b.sub(tol);
        }
        let (f, st) = eval(b)?;
        f_b = f;
        stat = st;
        if stat != Stat::Ok {
            break;
        }
    }
    *x_a = a;
    *x_b = b;
    if let Some(v) = f_x_a {
        *v = f_a;
    }
    if let Some(v) = f_x_b {
        *v = f_b;
    }
    Ok(Narrowed {
        stat,
        n_iter: Some(i_iter),
    })
}

/// `expand_bracket_r_` / `expand_bracket_rx_` (`root_m.fypp:463-556`).
/// Returns `(stat, f_a, f_b)`; `golden_r` is `GOLDEN_R`.
///
/// # Errors
///
/// `cannot clamp both points` or `invalid initial bracket` (`@:ASSERT`),
/// or callback errors.
pub fn expand_bracket_real<T: RootReal>(
    eval: &mut EvalFn<'_, T>,
    x_a: &mut T,
    x_b: &mut T,
    golden_r: f64,
    clamp_a: Option<bool>,
    clamp_b: Option<bool>,
) -> Result<(Stat, Option<(T, T)>), GyreError> {
    let clamp_a_ = clamp_a.unwrap_or(false);
    let clamp_b_ = clamp_b.unwrap_or(false);
    let zero = T::from_r(0.0);
    if clamp_a_ && clamp_b_ {
        return Err(GyreError::Assert("cannot clamp both points"));
    }
    if x_a.eq(*x_b) {
        return Err(GyreError::Assert("invalid initial bracket"));
    }
    let (mut f_a, st) = eval(*x_a)?;
    if st != Stat::Ok {
        return Ok((st, None));
    }
    let (mut f_b, st) = eval(*x_b)?;
    if st != Stat::Ok {
        return Ok((st, None));
    }
    let mut stat = Stat::Ok;
    loop {
        if (f_a.gt(zero) && f_b.lt(zero)) || (f_a.lt(zero) && f_b.gt(zero)) {
            break;
        }
        let move_a = if clamp_a_ {
            false
        } else if clamp_b_ {
            true
        } else {
            f_b.abs().gt(f_a.abs())
        };
        if move_a {
            *x_a = x_a.add(T::from_r(golden_r).mul(x_a.sub(*x_b)));
            let (f, st) = eval(*x_a)?;
            f_a = f;
            stat = st;
        } else {
            *x_b = x_b.add(T::from_r(golden_r).mul(x_b.sub(*x_a)));
            let (f, st) = eval(*x_b)?;
            f_b = f;
            stat = st;
        }
        if stat != Stat::Ok {
            break;
        }
    }
    Ok((stat, Some((f_a, f_b))))
}

/// `narrow_bracket_c_` / `narrow_bracket_cx_` (`root_m.fypp:564-605`).
///
/// # Errors
///
/// `c_root_solver` other than `SECANT` or `RIDDERS`, or the errors of the
/// chosen solver.
pub fn narrow_bracket_complex<T: RootNum>(
    eval: &mut EvalFn<'_, T>,
    z_a: &mut T,
    z_b: &mut T,
    z_tol: T::Re,
    nm_p: &NumPar,
    opts: RootOpts,
    f_z_a: &mut Option<T>,
    f_z_b: &mut Option<T>,
) -> Result<Narrowed, GyreError> {
    match nm_p.c_root_solver.as_str() {
        "SECANT" => narrow_secant(eval, z_a, z_b, z_tol, opts, f_z_a, f_z_b),
        "RIDDERS" => narrow_ridders(eval, z_a, z_b, z_tol, opts, f_z_a, f_z_b),
        _ => Err(GyreError::Abort("invalid c_root_solver")),
    }
}

/// `narrow_secant_c_` / `narrow_secant_cx_` (`root_m.fypp:609-749`).
///
/// # Errors
///
/// `singular correction in secant` (`@:ABORT`, `:704`) or callback errors.
pub fn narrow_secant<T: RootNum>(
    eval: &mut EvalFn<'_, T>,
    z_a: &mut T,
    z_b: &mut T,
    z_tol: T::Re,
    opts: RootOpts,
    f_z_a: &mut Option<T>,
    f_z_b: &mut Option<T>,
) -> Result<Narrowed, GyreError> {
    type R<T> = <T as RootNum>::Re;
    let relative_tol = opts.relative_tol.unwrap_or(false);
    let zero = T::from_r(0.0);
    let mut a = *z_a;
    let mut b = *z_b;
    let mut f_a = match initial(eval, a, f_z_a)? {
        Ok(f) => f,
        Err(stat) => return Ok(Narrowed { stat, n_iter: None }),
    };
    let mut f_b = match initial(eval, b, f_z_b)? {
        Ok(f) => f,
        Err(stat) => return Ok(Narrowed { stat, n_iter: None }),
    };
    if f_a.abs().lt(f_b.abs()) {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut f_a, &mut f_b);
    }
    let mut i_iter = 0;
    let mut stat = Stat::Ok;
    loop {
        if f_b.eq(zero) {
            break;
        }
        i_iter += 1;
        if let Some(lim) = opts.n_iter_max {
            if i_iter > lim {
                stat = Stat::IterMax;
                break;
            }
        }
        let f_dz = f_b.mul(b.sub(a));
        let rho = f_b.sub(f_a);
        if b.mul(rho)
            .abs()
            .lt(R::<T>::from_r(8.0 * EPS).mul(f_dz.abs()))
        {
            return Err(GyreError::Abort("singular correction in secant"));
        }
        a = b;
        f_a = f_b;
        b = b.sub(f_dz.div(rho));
        let (f, st) = eval(b)?;
        f_b = f;
        stat = st;
        if stat != Stat::Ok {
            break;
        }
        let tol = if relative_tol {
            R::<T>::from_r(4.0 * EPS).add(z_tol).mul(b.abs())
        } else {
            R::<T>::from_r(4.0 * EPS).mul(b.abs()).add(z_tol)
        };
        if b.sub(a).abs().le(tol) {
            break;
        }
    }
    *z_a = a;
    *z_b = b;
    if let Some(v) = f_z_a {
        *v = f_a;
    }
    if let Some(v) = f_z_b {
        *v = f_b;
    }
    Ok(Narrowed {
        stat,
        n_iter: Some(i_iter),
    })
}

/// `narrow_ridders_c_` / `narrow_ridders_cx_` (`root_m.fypp:753-919`).
///
/// # Errors
///
/// `invalid initial bracket` (`@:ASSERT`, `:793`), `singular correction in
/// secant` (`@:ABORT`, `:884`) or callback errors.
pub fn narrow_ridders<T: RootNum>(
    eval: &mut EvalFn<'_, T>,
    z_a: &mut T,
    z_b: &mut T,
    z_tol: T::Re,
    opts: RootOpts,
    f_z_a: &mut Option<T>,
    f_z_b: &mut Option<T>,
) -> Result<Narrowed, GyreError> {
    type R<T> = <T as RootNum>::Re;
    let relative_tol = opts.relative_tol.unwrap_or(false);
    let zero = T::from_r(0.0);
    if z_a.eq(*z_b) {
        return Err(GyreError::Assert("invalid initial bracket"));
    }
    let mut a = *z_a;
    let mut b = *z_b;
    let mut f_a = match initial(eval, a, f_z_a)? {
        Ok(f) => f,
        Err(stat) => return Ok(Narrowed { stat, n_iter: None }),
    };
    let mut f_b = match initial(eval, b, f_z_b)? {
        Ok(f) => f,
        Err(stat) => return Ok(Narrowed { stat, n_iter: None }),
    };
    if f_a.abs().lt(f_b.abs()) {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut f_a, &mut f_b);
    }
    let mut i_iter = 0;
    let mut stat = Stat::Ok;
    loop {
        if f_b.eq(zero) {
            break;
        }
        i_iter += 1;
        if let Some(lim) = opts.n_iter_max {
            if i_iter > lim {
                stat = Stat::IterMax;
                break;
            }
        }
        let c = T::rmul(0.5, a.add(b));
        let (f_c, st) = eval(c)?;
        stat = st;
        if stat != Stat::Ok {
            break;
        }
        let root = f_c.mul(f_c).sub(f_a.mul(f_b)).sqrt();
        let exp_q_p = f_c.add(root).div(f_b);
        let exp_q_m = f_c.sub(root).div(f_b);
        let one = T::from_r(1.0);
        let exp_q = if exp_q_p.sub(one).abs().lt(exp_q_m.sub(one).abs()) {
            exp_q_p
        } else {
            exp_q_m
        };
        let f_dz = f_b.mul(exp_q.mul(exp_q)).mul(b.sub(a));
        let rho = f_b.mul(exp_q.mul(exp_q)).sub(f_a);
        if b.mul(rho)
            .abs()
            .lt(R::<T>::from_r(8.0 * EPS).mul(f_dz.abs()))
        {
            return Err(GyreError::Abort("singular correction in secant"));
        }
        a = b;
        f_a = f_b;
        b = b.sub(f_dz.div(rho));
        let (f, st) = eval(b)?;
        f_b = f;
        stat = st;
        if stat != Stat::Ok {
            break;
        }
        let tol = if relative_tol {
            R::<T>::from_r(4.0 * EPS).add(z_tol).mul(b.abs())
        } else {
            R::<T>::from_r(4.0 * EPS).mul(b.abs()).add(z_tol)
        };
        if b.sub(a).abs().le(tol) {
            break;
        }
    }
    *z_a = a;
    *z_b = b;
    if let Some(v) = f_z_a {
        *v = f_a;
    }
    if let Some(v) = f_z_b {
        *v = f_b;
    }
    Ok(Narrowed {
        stat,
        n_iter: Some(i_iter),
    })
}

/// `expand_bracket_c_` / `expand_bracket_cx_` (`root_m.fypp:923-1026`).
/// Returns `(stat, f_a, f_b)`; `golden_r` is `GOLDEN_R`.
///
/// # Errors
///
/// `cannot clamp both points` or `invalid initial bracket` (`@:ASSERT`),
/// or callback errors.
pub fn expand_bracket_complex<T: RootNum>(
    eval: &mut EvalFn<'_, T>,
    z_a: &mut T,
    z_b: &mut T,
    f_z_tol: T::Re,
    golden_r: f64,
    clamp_a: Option<bool>,
    clamp_b: Option<bool>,
    relative_tol: Option<bool>,
) -> Result<(Stat, Option<(T, T)>), GyreError> {
    type R<T> = <T as RootNum>::Re;
    let clamp_a_ = clamp_a.unwrap_or(false);
    let clamp_b_ = clamp_b.unwrap_or(false);
    if clamp_a_ && clamp_b_ {
        return Err(GyreError::Assert("cannot clamp both points"));
    }
    let relative_tol_ = relative_tol.unwrap_or(false);
    if z_a.eq(*z_b) {
        return Err(GyreError::Assert("invalid initial bracket"));
    }
    let (mut f_a, st) = eval(*z_a)?;
    if st != Stat::Ok {
        return Ok((st, None));
    }
    let (mut f_b, st) = eval(*z_b)?;
    if st != Stat::Ok {
        return Ok((st, None));
    }
    let mut stat = Stat::Ok;
    loop {
        let m = <R<T> as RootReal>::max(f_a.abs(), f_b.abs());
        let tol = if relative_tol_ {
            R::<T>::from_r(4.0 * EPS).add(f_z_tol).mul(m)
        } else {
            R::<T>::from_r(4.0 * EPS).mul(m).add(f_z_tol)
        };
        if f_a.sub(f_b).abs().gt(tol) {
            break;
        }
        let move_a = if clamp_a_ {
            false
        } else if clamp_b_ {
            true
        } else {
            f_b.abs().gt(f_a.abs())
        };
        if move_a {
            *z_a = z_a.add(T::rmul(golden_r, z_a.sub(*z_b)));
            let (f, st) = eval(*z_a)?;
            f_a = f;
            stat = st;
        } else {
            *z_b = z_b.add(T::rmul(golden_r, z_b.sub(*z_a)));
            let (f, st) = eval(*z_b)?;
            f_b = f;
            stat = st;
        }
        if stat != Stat::Ok {
            break;
        }
    }
    Ok((stat, Some((f_a, f_b))))
}
