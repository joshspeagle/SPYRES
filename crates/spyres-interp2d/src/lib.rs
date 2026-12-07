//! Two-dimensional bicubic spline, piecewise-monotonic cubic, and Akima (1996)
//! bivariate surface interpolation for `SPYRES`.
//!
//! This crate ports upstream MESA `interp_2d` (`interp_2d_lib_db.f90`,
//! `bicub_db.f`, `bipm_db.f90`, and `akima760_db.f`) into Safe Rust in `f64`
//! precision.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

pub mod api;
pub mod exact;

use std::error::Error;
use std::fmt;

pub use api::{
    interp_evbicub_db, interp_evbipm_db, interp_mkbicub_db, interp_mkbipm_db,
};

/// Boundary condition selector for 1D and 2D cubic splines (`mkspline_db` and
/// `interp_mkbicub_db`), matching upstream PSPLINE / MESA codes `-1..=7`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum BicubicBc {
    /// Periodic boundary condition (`-1`).
    Periodic = -1,
    /// Not-a-knot boundary condition (`0`, default in MESA).
    NotAKnot = 0,
    /// Match specified first derivative (`1`).
    FirstDeriv = 1,
    /// Match specified second derivative (`2`).
    SecondDeriv = 2,
    /// Zero first derivative (`3`).
    ZeroFirstDeriv = 3,
    /// Zero second derivative / natural spline (`4`).
    ZeroSecondDeriv = 4,
    /// Match first divided difference (`5`).
    DividedDiff1 = 5,
    /// Match second divided difference (`6`).
    DividedDiff2 = 6,
    /// Match third divided difference (`7`).
    DividedDiff3 = 7,
}

impl BicubicBc {
    /// Converts an integer code in `-1..=7` to [`BicubicBc`].
    ///
    /// # Errors
    ///
    /// Returns [`Interp2dError::InvalidBoundaryCondition`] if `code` is outside
    /// `-1..=7`.
    pub fn from_code(code: i32) -> Result<Self, Interp2dError> {
        match code {
            -1 => Ok(Self::Periodic),
            0 => Ok(Self::NotAKnot),
            1 => Ok(Self::FirstDeriv),
            2 => Ok(Self::SecondDeriv),
            3 => Ok(Self::ZeroFirstDeriv),
            4 => Ok(Self::ZeroSecondDeriv),
            5 => Ok(Self::DividedDiff1),
            6 => Ok(Self::DividedDiff2),
            7 => Ok(Self::DividedDiff3),
            _ => Err(Interp2dError::InvalidBoundaryCondition(code)),
        }
    }
}

/// Complete set of value and first/second partial derivatives evaluated from a
/// 2D bicubic spline at $(x, y)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BicubicEval {
    /// Interpolated value $f(x, y)$.
    pub f: f64,
    /// First partial derivative $\partial f / \partial x$.
    pub df_dx: f64,
    /// First partial derivative $\partial f / \partial y$.
    pub df_dy: f64,
    /// Second partial derivative $\partial^2 f / \partial x^2$.
    pub d2f_dx2: f64,
    /// Second partial derivative $\partial^2 f / \partial y^2$.
    pub d2f_dy2: f64,
    /// Mixed second partial derivative $\partial^2 f / \partial x\,\partial y$.
    pub d2f_dxdy: f64,
}

/// Error returned by the 2D entry points.
#[derive(Debug, Clone, PartialEq)]
pub enum Interp2dError {
    /// A routine returned `ier != 0` (for `herm2xy_db`, `1` when the query
    /// lies outside the table beyond the `4e-7` relative tolerance,
    /// `bicub_db.f:2092-2124`).
    Upstream {
        /// The `ier` upstream returned.
        ierr: i32,
    },
    /// Upstream's behaviour is undefined here (see
    /// [`exact::UndefinedUpstream`]); the message cites the lines.
    UndefinedUpstream(&'static str),
    /// A boundary-condition code outside `-1..=7` passed to
    /// [`BicubicBc::from_code`].
    InvalidBoundaryCondition(i32),
}

impl fmt::Display for Interp2dError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Upstream { ierr } => {
                write!(f, "interp_2d routine returned ier = {ierr}")
            }
            Self::UndefinedUpstream(msg) => {
                write!(f, "undefined upstream behaviour: {msg}")
            }
            Self::InvalidBoundaryCondition(code) => {
                write!(f, "invalid boundary condition code {code}")
            }
        }
    }
}

impl Error for Interp2dError {}
