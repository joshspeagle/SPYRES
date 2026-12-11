// SPDX-License-Identifier: GPL-3.0-only
//! GYRE interpolation: monotone, spline and finite-difference derivatives
//! (`interp/deriv_m.fypp`), Hermite cubic interpolation
//! (`interp/cubic_interp_m.fypp`) and linear interpolation
//! (`interp/linear_interp_m.fypp`), in the `rt` (`real(RD)`) and `ct`
//! (`complex(RD)`) instantiations through [`Scalar`]. `interp_m.fypp` holds
//! only the abstract `interp_rt`/`interp_ct` types, which [`Interp`] and
//! [`InterpR`] play. HDF5 `read`/`write` of the interpolants is file I/O and
//! is declared not applicable.

use crate::fcomplex::Cplx;
use crate::forum::locate;
use crate::grid::fmin;
use crate::scalar::Scalar;
use crate::GyreError;
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};

/// `dphi_dt_(t, n)` (`cubic_interp_m.fypp:305-334`).
///
/// # Errors
///
/// [`GyreError::Abort`] for `n < -1` (`invalid n`).
pub fn dphi_dt_(t: f64, n: i32) -> Result<f64, GyreError> {
    let t2 = t * t;
    let t3 = t * t2;
    let t4 = t2 * t2;
    Ok(match n {
        -1 => t3 - t4 / 2.0,
        0 => 3.0 * t2 - 2.0 * t3,
        1 => 6.0 * t - 6.0 * t2,
        2 => 6.0 - 12.0 * t,
        3 => -12.0,
        4.. => 0.0,
        _ => return Err(GyreError::Abort("invalid n")),
    })
}

/// `dpsi_dt_(t, n)` (`cubic_interp_m.fypp:338-367`).
///
/// # Errors
///
/// [`GyreError::Abort`] for `n < -1` (`invalid n`).
pub fn dpsi_dt_(t: f64, n: i32) -> Result<f64, GyreError> {
    let t2 = t * t;
    let t3 = t * t2;
    let t4 = t2 * t2;
    Ok(match n {
        -1 => t4 / 4.0 - t3 / 3.0,
        0 => t3 - t2,
        1 => 3.0 * t2 - 2.0 * t,
        2 => 6.0 * t - 2.0,
        3 => 6.0,
        4.. => 0.0,
        _ => return Err(GyreError::Abort("invalid n")),
    })
}

/// The instantiation-specific part of `deriv_${S}$_`: `deriv_mono_r_` exists
/// for `real(RD)` only (`deriv_m.fypp:131-134`).
pub trait DerivScalar: Scalar {
    /// `deriv_mono_${S}$_` (`MONO` case of `deriv_m.fypp:62-66`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] (`invalid deriv_type`) for the complex
    /// instantiation, which has no `MONO` case.
    fn deriv_mono(
        x: &[f64],
        f: &[Self],
        df_dx_a: Option<Self>,
        df_dx_b: Option<Self>,
    ) -> Result<Vec<Self>, GyreError>;
}

impl DerivScalar for f64 {
    fn deriv_mono(
        x: &[f64],
        f: &[f64],
        df_dx_a: Option<f64>,
        df_dx_b: Option<f64>,
    ) -> Result<Vec<f64>, GyreError> {
        Ok(deriv_mono_r_(x, f, df_dx_a, df_dx_b))
    }
}

impl DerivScalar for Cplx {
    fn deriv_mono(
        _x: &[f64],
        _f: &[Self],
        _df_dx_a: Option<Self>,
        _df_dx_b: Option<Self>,
    ) -> Result<Vec<Self>, GyreError> {
        Err(GyreError::Abort("invalid deriv_type"))
    }
}

/// `deriv(x, f, deriv_type, df_dx_a, df_dx_b)` (`deriv_${S}$_`,
/// `deriv_m.fypp:46-76`).
///
/// # Errors
///
/// [`GyreError::Abort`] for an invalid `deriv_type`; spline errors.
pub fn deriv<T: DerivScalar>(
    x: &[f64],
    f: &[T],
    deriv_type: &str,
    df_dx_a: Option<T>,
    df_dx_b: Option<T>,
) -> Result<Vec<T>, GyreError> {
    match deriv_type {
        "SPLINE" => deriv_spline_(x, f, df_dx_a, df_dx_b),
        "FINDIFF" => deriv_findiff_(x, f, df_dx_a, df_dx_b),
        "MONO" => T::deriv_mono(x, f, df_dx_a, df_dx_b),
        _ => Err(GyreError::Abort("invalid deriv_type")),
    }
}

/// `deriv_spline_${S}$_` (`deriv_m.fypp:89-160`).
///
/// # Errors
///
/// [`GyreError::Assert`] for mismatched sizes or a non-zero `XGTSV` info.
pub fn deriv_spline_<T: Scalar>(
    x: &[f64],
    f: &[T],
    df_dx_a: Option<T>,
    df_dx_b: Option<T>,
) -> Result<Vec<T>, GyreError> {
    let n = x.len();
    if f.len() != n {
        return Err(GyreError::Assert("array size mismatch"));
    }
    if n < 2 {
        return Err(GyreError::Assert("array too shaort"));
    }
    // h = x(2:) - x(:n-1); element h(k) is h[k-1].
    let h: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let mut l = vec![T::zero(); n - 1];
    let mut d = vec![T::zero(); n];
    let mut u = vec![T::zero(); n - 1];
    let mut b = vec![T::zero(); n];
    // Inner boundary
    d[0] = T::from_r(1.0);
    u[0] = T::from_r(0.0);
    b[0] = match df_dx_a {
        Some(a) => a,
        None => f[1].sub(f[0]).div_r(h[0]),
    };
    // Internal points
    for i in 1..n.saturating_sub(1) {
        l[i - 1] = T::from_r(2.0 / h[i - 1]);
        d[i] = T::from_r(4.0 / h[i - 1] + 4.0 / h[i]);
        u[i] = T::from_r(2.0 / h[i]);
        let h2m = h[i - 1] * h[i - 1];
        let h2p = h[i] * h[i];
        let t1 = T::real_mul(6.0, f[i - 1]).div_r(h2m).neg();
        let t2 = T::real_mul(6.0, f[i]).div_r(h2m);
        let t3 = T::real_mul(6.0, f[i + 1]).div_r(h2p);
        let t4 = T::real_mul(6.0, f[i]).div_r(h2p);
        b[i] = t1.add(t2).add(t3).sub(t4);
    }
    // Outer boundary
    l[n - 2] = T::from_r(0.0);
    d[n - 1] = T::from_r(1.0);
    b[n - 1] = match df_dx_b {
        Some(v) => v,
        None => f[n - 1].sub(f[n - 2]).div_r(h[n - 2]),
    };
    // Solve the tridiagonal system
    let info = T::gtsv(n, &mut l, &mut d, &mut u, &mut b);
    if info != 0 {
        return Err(GyreError::Assert("non-zero return from XTGSV"));
    }
    Ok(b)
}

/// `deriv_findiff_${S}$_` (`deriv_m.fypp:164-206`).
///
/// # Errors
///
/// [`GyreError::Assert`] for mismatched or too-short arrays.
pub fn deriv_findiff_<T: Scalar>(
    x: &[f64],
    f: &[T],
    df_dx_a: Option<T>,
    df_dx_b: Option<T>,
) -> Result<Vec<T>, GyreError> {
    let n = x.len();
    if f.len() != n {
        return Err(GyreError::Assert("array size mismatch"));
    }
    if n < 2 {
        return Err(GyreError::Assert("array too short"));
    }
    let h: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let s: Vec<T> =
        (0..n - 1).map(|i| f[i + 1].sub(f[i]).div_r(h[i])).collect();
    let mut df_dx = vec![T::zero(); n];
    df_dx[0] = df_dx_a.unwrap_or(s[0]);
    for i in 1..n - 1 {
        df_dx[i] = T::real_mul(0.5, s[i - 1].add(s[i]));
    }
    df_dx[n - 1] = df_dx_b.unwrap_or(s[n - 2]);
    Ok(df_dx)
}

/// `deriv_mono_r_` (`deriv_m.fypp:212-270`): the Steffen (1990) monotone
/// derivatives.
#[must_use]
pub fn deriv_mono_r_(
    x: &[f64],
    f: &[f64],
    df_dx_a: Option<f64>,
    df_dx_b: Option<f64>,
) -> Vec<f64> {
    let n = x.len();
    // NaN-producing operations go through the x86 helpers with the
    // operand order of `deriv_m.o` `__deriv_m_MOD_deriv_r_` (#1606):
    // `h` and `s` in text order (+0x1da4 subsd, +0x1e60 subsd, +0x1e66
    // divsd); `p(i)` adds `s(i)*h(i-1)` (destination) and `s(i-1)*h(i)`
    // (+0x1f25..0x1f35), with denominator `h(i-1) + h(i)`.
    let h: Vec<f64> = (0..n - 1).map(|i| f_sub_mesa(x[i + 1], x[i])).collect();
    let s: Vec<f64> = (0..n - 1)
        .map(|i| f_div_mesa(f_sub_mesa(f[i + 1], f[i]), h[i]))
        .collect();
    let mut p = vec![0.0; n];
    p[0] = df_dx_a.unwrap_or(s[0]);
    for i in 1..n - 1 {
        p[i] = f_div_mesa(
            f_add_mesa(f_mul_mesa(s[i], h[i - 1]), f_mul_mesa(s[i - 1], h[i])),
            f_add_mesa(h[i - 1], h[i]),
        );
    }
    p[n - 1] = df_dx_b.unwrap_or(s[n - 2]);
    let mut df_dx = vec![0.0; n];
    df_dx[0] = p[0];
    for i in 1..n - 1 {
        // MIN(abs(s(i-1)), abs(s(i)), 0.5*abs(p(i))) as `deriv_m.o`
        // `deriv_r_` (+0x1feb, +0x1ff0) compiles it: `0.5*abs(p)` against
        // `abs(s(i))`, then against `abs(s(i-1))`. The product (+0x1ff4
        // mulsd) has the MIN as destination; `0*Inf` creates the NaN.
        let m = fmin(fmin(0.5 * p[i].abs(), s[i].abs()), s[i - 1].abs());
        df_dx[i] =
            f_mul_mesa(m, 1.0_f64.copysign(s[i - 1]) + 1.0_f64.copysign(s[i]));
    }
    df_dx[n - 1] = p[n - 1];
    df_dx
}

/// The abstract `interp_${S}$` interface (`interp_m.fypp`).
pub trait Interp<T: Scalar> {
    /// `get_x_min(x_min)`.
    fn get_x_min(&self) -> f64;
    /// `get_x_max(x_max)`.
    fn get_x_max(&self) -> f64;
    /// `eval_f(x, f)`.
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] for out-of-bounds interpolation.
    fn eval_f(&self, x: f64) -> Result<T, GyreError>;
    /// `eval_df_dx(x, df_dx)`.
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] for out-of-bounds interpolation.
    fn eval_df_dx(&self, x: f64) -> Result<T, GyreError>;
}

/// The bracket `j` (0-based, `j = MIN(i, n-1)`) and `(h, w)` that
/// `eval_f_`/`eval_df_dx_` of both interpolants compute
/// (`cubic_interp_m.fypp:228-237`). Upstream keeps the `locate` guess in a
/// thread-private `SAVE` variable; the bracket `locate` returns does not
/// depend on the guess for a strictly increasing abscissa.
fn bracket(x_arr: &[f64], x: f64) -> Result<(usize, f64, f64), GyreError> {
    let n_i = i32::try_from(x_arr.len())
        .map_err(|_| GyreError::Assert("grid too long"))?;
    let mut i: i32 = 1;
    locate(x_arr, x, &mut i, false);
    if !(i >= 1 && i <= n_i) {
        return Err(GyreError::Assert("out-of-bounds interpolation"));
    }
    let j = usize::try_from(i.min(n_i - 1) - 1)
        .map_err(|_| GyreError::Assert("out-of-bounds interpolation"))?;
    let h = x_arr[j + 1] - x_arr[j];
    let w = (x - x_arr[j]) / h;
    Ok((j, h, w))
}

fn check_monotonic(x: &[f64]) -> Result<(), GyreError> {
    if !x.windows(2).all(|w| w[1] > w[0]) {
        return Err(GyreError::Assert("non-monotonic abscissa"));
    }
    Ok(())
}

/// `cubic_interp_${S}$`: Hermite cubic interpolation from values and
/// first derivatives.
#[derive(Debug, Clone, PartialEq)]
pub struct CubicInterp<T: Scalar> {
    x: Vec<f64>,
    f: Vec<T>,
    df_dx: Vec<T>,
}

impl<T: Scalar> CubicInterp<T> {
    /// `cubic_interp_${S}$_(x, f, df_dx)` (`cubic_interp_m.fypp:85-111`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] for mismatched sizes or a non-monotonic
    /// abscissa.
    pub fn new(x: &[f64], f: &[T], df_dx: &[T]) -> Result<Self, GyreError> {
        if f.len() != x.len() || df_dx.len() != x.len() {
            return Err(GyreError::Assert("array size mismatch"));
        }
        check_monotonic(x)?;
        Ok(Self {
            x: x.to_vec(),
            f: f.to_vec(),
            df_dx: df_dx.to_vec(),
        })
    }

    /// `cubic_interp_${S}$_eval_derivs_(x, f, deriv_type, df_dx_a, df_dx_b)`
    /// (`cubic_interp_m.fypp:115-135`).
    ///
    /// # Errors
    ///
    /// As [`deriv`] and [`Self::new`].
    pub fn new_eval_derivs(
        x: &[f64],
        f: &[T],
        deriv_type: &str,
        df_dx_a: Option<T>,
        df_dx_b: Option<T>,
    ) -> Result<Self, GyreError>
    where
        T: DerivScalar,
    {
        if f.len() != x.len() {
            return Err(GyreError::Assert("array size mismatch"));
        }
        let df_dx = deriv(x, f, deriv_type, df_dx_a, df_dx_b)?;
        Self::new(x, f, &df_dx)
    }
}

impl<T: Scalar> Interp<T> for CubicInterp<T> {
    /// `get_x_min_${S}$_` (`cubic_interp_m.fypp:185-198`).
    fn get_x_min(&self) -> f64 {
        self.x[0]
    }

    /// `get_x_max_${S}$_` (`cubic_interp_m.fypp:202-215`).
    fn get_x_max(&self) -> f64 {
        self.x[self.x.len() - 1]
    }

    /// `eval_f_${S}$_` (`cubic_interp_m.fypp:219-258`).
    fn eval_f(&self, x: f64) -> Result<T, GyreError> {
        let (j, h, w) = bracket(&self.x, x)?;
        let hm1 = 1.0 / h;
        let a = T::real_mul(dphi_dt_(1.0 - w, 0)?, self.f[j]);
        let b = T::real_mul(dphi_dt_(w, 0)?, self.f[j + 1]);
        let c = T::real_mul(dpsi_dt_(1.0 - w, 0)?, self.df_dx[j]).div_r(hm1);
        let d = T::real_mul(dpsi_dt_(w, 0)?, self.df_dx[j + 1]).div_r(hm1);
        Ok(a.add(b).sub(c).add(d))
    }

    /// `eval_df_dx_${S}$_` (`cubic_interp_m.fypp:262-299`).
    fn eval_df_dx(&self, x: f64) -> Result<T, GyreError> {
        let (j, h, w) = bracket(&self.x, x)?;
        let a = T::real_mul(dphi_dt_(1.0 - w, 1)?, self.f[j]).div_r(h).neg();
        let b = T::real_mul(dphi_dt_(w, 1)?, self.f[j + 1]).div_r(h);
        let c = T::real_mul(dpsi_dt_(1.0 - w, 1)?, self.df_dx[j]);
        let d = T::real_mul(dpsi_dt_(w, 1)?, self.df_dx[j + 1]);
        Ok(a.add(b).add(c).add(d))
    }
}

/// `linear_interp_${S}$`: piecewise-linear interpolation.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearInterp<T: Scalar> {
    x: Vec<f64>,
    f: Vec<T>,
    df_dx: Vec<T>,
}

impl<T: Scalar> LinearInterp<T> {
    /// `linear_interp_${S}$_(x, f)` (`linear_interp_m.fypp:83-112`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] for mismatched sizes or a non-monotonic
    /// abscissa.
    pub fn new(x: &[f64], f: &[T]) -> Result<Self, GyreError> {
        if f.len() != x.len() {
            return Err(GyreError::Assert("array size mismatch"));
        }
        check_monotonic(x)?;
        let n = x.len();
        let df_dx = (0..n - 1)
            .map(|i| f[i + 1].sub(f[i]).div_r(x[i + 1] - x[i]))
            .collect();
        Ok(Self {
            x: x.to_vec(),
            f: f.to_vec(),
            df_dx,
        })
    }
}

impl<T: Scalar> Interp<T> for LinearInterp<T> {
    /// `get_x_min_${S}$_` (`linear_interp_m.fypp:159-172`).
    fn get_x_min(&self) -> f64 {
        self.x[0]
    }

    /// `get_x_max_${S}$_` (`linear_interp_m.fypp:176-189`).
    fn get_x_max(&self) -> f64 {
        self.x[self.x.len() - 1]
    }

    /// `eval_f_${S}$_` (`linear_interp_m.fypp:193-226`).
    fn eval_f(&self, x: f64) -> Result<T, GyreError> {
        let (j, _h, w) = bracket(&self.x, x)?;
        Ok(T::real_mul(1.0 - w, self.f[j]).add(T::real_mul(w, self.f[j + 1])))
    }

    /// `eval_df_dx_${S}$_` (`linear_interp_m.fypp:230-271`).
    ///
    /// Upstream tests `x == this%x(j)` and reads `this%df_dx(j)` with `j`
    /// never assigned in this routine (deferred #1309) (`linear_interp_m.fypp:257-263`): an
    /// unset-variable read, so every interior abscissa returns an explicit
    /// error instead of a value (`#169`).
    fn eval_df_dx(&self, x: f64) -> Result<T, GyreError> {
        let n_i = i32::try_from(self.x.len())
            .map_err(|_| GyreError::Assert("grid too long"))?;
        let mut i: i32 = 1;
        locate(&self.x, x, &mut i, false);
        if !(i >= 1 && i <= n_i) {
            return Err(GyreError::Assert("out-of-bounds interpolation"));
        }
        let n = self.x.len();
        if x == self.x[0] {
            Ok(self.df_dx[0])
        } else if x == self.x[n - 1] {
            Ok(self.df_dx[n - 2])
        } else {
            Err(GyreError::Abort(
                "linear_interp eval_df_dx reads unset j (linear_interp_m.fypp:257, #1309)",
            ))
        }
    }
}

/// The real interpolants `class(interp_rt)` an `evol_model_t` stores.
#[derive(Debug, Clone, PartialEq)]
pub enum InterpR {
    /// `linear_interp_rt`.
    Linear(LinearInterp<f64>),
    /// `cubic_interp_rt`.
    Cubic(CubicInterp<f64>),
}

impl InterpR {
    /// Dispatch of `eval_f`.
    ///
    /// # Errors
    ///
    /// As [`Interp::eval_f`].
    pub fn eval_f(&self, x: f64) -> Result<f64, GyreError> {
        match self {
            Self::Linear(i) => i.eval_f(x),
            Self::Cubic(i) => i.eval_f(x),
        }
    }

    /// Dispatch of `eval_df_dx`.
    ///
    /// # Errors
    ///
    /// As [`Interp::eval_df_dx`].
    pub fn eval_df_dx(&self, x: f64) -> Result<f64, GyreError> {
        match self {
            Self::Linear(i) => i.eval_df_dx(x),
            Self::Cubic(i) => i.eval_df_dx(x),
        }
    }
}
