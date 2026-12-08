//! One-dimensional piecewise-monotonic and monotonicity-preserving cubic
//! spline interpolation for `SPYRES`.
//!
//! This crate ports upstream MESA `interp_1d` (`interp_1d_def.f90`,
//! `interp_1d_lib.f90`, `interp_1d_pm.f90`, `interp_1d_mp.f90`, and
//! `interp_1d_misc.f90`) into Safe Rust in `f64` precision.
//!
//! # Coefficient Convention
//!
//! Given $N$ strictly monotonic knot abscissas $x_0, x_1, \dots, x_{N-1}$ and
//! values $y_0, y_1, \dots, y_{N-1}$, each spline builder returns a vector of
//! $N$ four-element coefficient arrays `[c0, c1, c2, c3]`. On interval
//! $[x_i, x_{i+1}]$ (or $[x_{i+1}, x_i]$ when $x$ is strictly decreasing), the
//! cubic polynomial for displacement $\Delta x = x - x_i$ is:
//! $$p_i(x) = c_{0,i} + \Delta x\,(c_{1,i} + \Delta x\,(
//!   c_{2,i} + \Delta x\,c_{3,i}))$$
//! where $c_{0,i} = y_i$, $c_{1,i} = p_i'(x_i)$,
//! $c_{2,i} = \tfrac{1}{2} p_i''(x_i)$, and
//! $c_{3,i} = \tfrac{1}{6} p_i'''(x_i)$.

#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::similar_names
)]

pub mod api;
pub mod exact;

use std::error::Error;
use std::fmt;

pub use api::{
    integrate_values, interp_3_to_1, interp_3_to_2, interp_4_to_1,
    interp_4pt_pm, interp_m3, interp_m3a, interp_m3b, interp_m3q, interp_pm,
    interp_pm_slopes_only, interp_value, interp_value_and_slope,
    interp_values, interp_values_and_slopes, interpolate_vector,
    interpolate_vector_pm, interpolate_vector_pm_autodiff,
};

/// Work array multiplier for Steffen (1990) piecewise-monotonic splines in
/// upstream MESA `interp_1d_def`.
pub const PM_WORK_SIZE: usize = 3;

/// Work array multiplier for Huynh (1993) monotonicity-preserving splines in
/// upstream MESA `interp_1d_def`.
pub const MP_WORK_SIZE: usize = 14;

/// Four cubic polynomial coefficients `[c0, c1, c2, c3]` at a single knot.
pub type CubicCoeffs = [f64; 4];

/// Slope-limiter variant for Huynh (1993) monotonicity-preserving cubic
/// interpolation (`interp_m3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum MpLimiter {
    /// Average slope limiter (`interp_m3a`, upstream `average = 1`).
    Average = 1,
    /// Quartic median slope limiter (`interp_m3q`, upstream `quartic = 2`).
    Quartic = 2,
    /// Superbee slope limiter (`interp_m3b`, upstream `super_bee = 3`).
    SuperBee = 3,
}

/// Error returned by the 1D entry points: upstream's own nonzero `ierr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interp1dError {
    /// A routine returned `ierr != 0` (`interp_1d_pm.f90`, `interp_1d_mp.f90`,
    /// `interp_1d_misc.f90`).
    Upstream {
        /// The `ierr` upstream returned.
        ierr: i32,
    },
}

impl fmt::Display for Interp1dError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Upstream { ierr } => {
                write!(f, "interp_1d routine returned ierr = {ierr}")
            }
        }
    }
}

impl Error for Interp1dError {}
