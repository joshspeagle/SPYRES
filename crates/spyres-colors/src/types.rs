// SPDX-License-Identifier: GPL-3.0-or-later
//! Scalar trait, physical constants, error types, and enumerations for
//! `spyres-colors` (`colors/public/colors_def.f90` and
//! `colors/defaults/colors.defaults`).

use core::fmt::Debug;
use core::ops::{Add, Div, Mul, Sub};

use spyres_autodiff::DualOrder1;

/// Trait abstracting over primal IEEE-754 scalars (`f64`) and first-order
/// forward-mode dual numbers ([`DualOrder1<N>`]) for `colors` kernels.
pub trait RealScalar:
    Copy
    + Clone
    + Debug
    + core::ops::Neg<Output = Self>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    /// Additive identity $0$.
    #[must_use]
    fn zero() -> Self;

    /// Multiplicative identity $1$.
    #[must_use]
    fn one() -> Self;

    /// Embeds a constant `f64` scalar with zero derivatives.
    #[must_use]
    fn from_f64(v: f64) -> Self;

    /// Extracts the primal `f64` value.
    #[must_use]
    fn val(self) -> f64;

    /// Base-10 logarithm $\log_{10}(x)$.
    #[must_use]
    fn log10(self) -> Self;

    /// Exact IEEE-754 division by a scalar `f64` denominator, matching primal
    /// `self / rhs` in `Strict` mode.
    #[must_use]
    fn div_f64(self, rhs: f64) -> Self;

    /// Strictly IEEE-ordered addition matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn add_strict(self, rhs: Self) -> Self {
        self + rhs
    }

    /// Strictly IEEE-ordered subtraction matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn sub_strict(self, rhs: Self) -> Self {
        self - rhs
    }

    /// Strictly IEEE-ordered multiplication matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn mul_strict(self, rhs: Self) -> Self {
        self * rhs
    }

    /// Strictly IEEE-ordered division matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn div_strict(self, rhs: Self) -> Self {
        self / rhs
    }
}

impl RealScalar for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn val(self) -> f64 {
        self
    }
    #[inline]
    fn log10(self) -> Self {
        // `colors/private/{bolometric.f90:106, synthetic.f90:111}` omit `use math_lib` (#198).
        spyres_math::libm_log10(self)
    }
    #[inline]
    fn div_f64(self, rhs: f64) -> Self {
        spyres_math::f_div_mesa(self, rhs)
    }
    #[inline]
    fn add_strict(self, rhs: Self) -> Self {
        spyres_math::f_add_mesa(self, rhs)
    }
    #[inline]
    fn sub_strict(self, rhs: Self) -> Self {
        spyres_math::f_sub_mesa(self, rhs)
    }
    #[inline]
    fn mul_strict(self, rhs: Self) -> Self {
        spyres_math::f_mul_mesa(self, rhs)
    }
    #[inline]
    fn div_strict(self, rhs: Self) -> Self {
        spyres_math::f_div_mesa(self, rhs)
    }
}

impl<const N: usize> RealScalar for DualOrder1<N> {
    #[inline]
    fn zero() -> Self {
        Self::constant(0.0)
    }
    #[inline]
    fn one() -> Self {
        Self::constant(1.0)
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(v)
    }
    #[inline]
    fn val(self) -> f64 {
        self.val
    }
    #[inline]
    fn log10(self) -> Self {
        // `colors/private/{bolometric.f90:106, synthetic.f90:111}` omit `use math_lib` (#198).
        let z_val = spyres_math::libm_log10(self.val);
        // `d log10(x)/dx = (1/ln 10) * x**(-1)`, text order (no Fortran
        // object: MESA colors has no derivatives), routed so a `NaN`
        // carries the x86 bits on every host (#1606).
        let z_d1x = spyres_math::f_mul_mesa(
            spyres_const::ILN10,
            spyres_math::powm1(self.val),
        );
        self.make_unary_operator(z_val, z_d1x)
    }
    #[inline]
    fn div_f64(self, rhs: f64) -> Self {
        Self {
            val: spyres_math::f_div_mesa(self.val, rhs),
            d1: self.d1.map(|d| spyres_math::f_div_mesa(d, rhs)),
        }
    }
}

/// Default reference distance in $\mathrm{cm}$ ($10\,\mathrm{pc}$) for
/// absolute magnitudes (`colors/defaults/colors.defaults`).
pub const D_10PC_CM: f64 = 3.0857e19;

/// Default solar metal-to-hydrogen reference ratio $(Z/X)_\odot$ for the GS98
/// mixture used by `Kurucz2003all` (`colors/defaults/colors.defaults`).
pub const Z_OVER_X_REF_GS98: f64 = 2.30057173972e-2;

/// Minimum stellar model count for parallel `rayon` zone evaluation.
pub const PARALLEL_ZONE_THRESHOLD: usize = 16;

/// Error type for `spyres-colors` routines.
#[derive(Debug, Clone, PartialEq)]
pub enum ColorsError {
    /// Input arrays have mismatched or insufficient lengths.
    InvalidArrayLength {
        /// Context string describing the failed routine.
        context: &'static str,
        /// Provided array length.
        got: usize,
        /// Minimum or expected array length.
        expected: usize,
    },
    /// Integrated bolometric or synthetic flux is non-positive.
    NonPositiveFlux {
        /// Context string describing the failed routine.
        context: &'static str,
        /// Evaluated flux value.
        flux: f64,
    },
    /// Unknown photometric magnitude system name.
    UnknownMagSystem(String),
    /// Unknown SED interpolation method name.
    UnknownInterpMethod(String),
    /// Malformed binary SED cube data.
    BinaryParseError(&'static str),
    /// Failed I/O operation with explicit filesystem path and reason.
    IoError {
        /// Path that failed to open, read, or write.
        path: String,
        /// Underlying OS/I/O error description.
        detail: String,
    },
    /// Invalid or malformed `colors` table, filter curve, or SED file.
    InvalidData {
        /// Context string describing what failed validation.
        context: &'static str,
        /// Detailed failure explanation.
        detail: String,
    },
    /// Invalid `&colors` control value (`z_over_x_ref`, `distance`, etc.).
    InvalidControl {
        /// Name of the invalid control.
        name: &'static str,
        /// Detailed validation message.
        detail: String,
    },
    /// Synthetic SED CSV write failed; carries MESA's `huge(1.0_dp)` fallback
    /// return value alongside path and OS error (`synthetic.f90:84-88`, `#1156`).
    SyntheticCsvIo {
        /// Fallback magnitude (`f64::MAX`) returned by MESA on CSV open failure.
        fallback_mag: f64,
        /// Path that failed to open or write.
        path: String,
        /// Underlying OS/I/O error description.
        detail: String,
    },
    /// History evaluation encountered an error (`ierr = 1`) such as
    /// `t_eff < 0` or CSV write failure while still populating fallback
    /// history outputs (`colors_history.f90:140-144`, `#1156`).
    HistoryEvalFailed {
        /// Populated history values (filter magnitudes set to `-1.0`).
        output: Box<crate::loader::ColorsEvalOutput>,
        /// Whether the failure originated from CSV filesystem I/O.
        is_io: bool,
        /// Human-readable reason.
        reason: String,
    },
}

impl core::fmt::Display for ColorsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidArrayLength {
                context,
                got,
                expected,
            } => write!(
                f,
                "{context}: invalid array length \
                 (got {got}, expected {expected})"
            ),
            Self::NonPositiveFlux { context, flux } => {
                write!(f, "{context}: non-positive flux ({flux:e})")
            }
            Self::UnknownMagSystem(s) => {
                write!(f, "unknown magnitude system: {s}")
            }
            Self::UnknownInterpMethod(s) => {
                write!(f, "unknown SED interpolation method: {s}")
            }
            Self::BinaryParseError(msg) => {
                write!(f, "binary SED cube parse error: {msg}")
            }
            Self::IoError { path, detail } => {
                write!(f, "colors I/O error at '{path}': {detail}")
            }
            Self::InvalidData { context, detail } => {
                write!(f, "{context}: {detail}")
            }
            Self::InvalidControl { name, detail } => {
                write!(f, "invalid '&colors::{name}': {detail}")
            }
            Self::SyntheticCsvIo { path, detail, .. } => {
                write!(f, "colors SED CSV I/O error at '{path}': {detail}")
            }
            Self::HistoryEvalFailed { reason, .. } => {
                write!(f, "colors history evaluation failed: {reason}")
            }
        }
    }
}

impl std::error::Error for ColorsError {}

/// Photometric zero-point system (`colors/defaults/colors.defaults`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagSystem {
    /// Vega magnitude system ($m = 0$ for $\alpha\,\mathrm{Lyr}$).
    Vega,
    /// AB magnitude system ($f_\nu = 3631\,\mathrm{Jy}$).
    Ab,
    /// ST magnitude system
    /// ($f_\lambda = 3.63 \times 10^{-9}\,$
    /// $\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$).
    St,
}

impl MagSystem {
    /// Parses a magnitude system identifier case-insensitively.
    ///
    /// # Errors
    /// Returns [`ColorsError::UnknownMagSystem`] if `name` is not `"Vega"`,
    /// `"AB"`, or `"ST"`.
    pub fn parse(name: &str) -> Result<Self, ColorsError> {
        match name.trim().to_ascii_uppercase().as_str() {
            "VEGA" => Ok(Self::Vega),
            "AB" => Ok(Self::Ab),
            "ST" => Ok(Self::St),
            _ => Err(ColorsError::UnknownMagSystem(name.to_string())),
        }
    }

    /// The system `data_for_colors_history_columns` selects for `name`
    /// (`colors/private/colors_history.f90:119-128`): `trim(mag_system)`
    /// matched exactly against `VEGA`/`Vega`/`vega`, `AB`/`ab` and
    /// `ST`/`st`. Any other name selects no system, and upstream then uses
    /// a zero point of `-1`.
    #[must_use]
    pub fn from_upstream(name: &str) -> Option<Self> {
        match name.trim_end_matches(' ') {
            "VEGA" | "Vega" | "vega" => Some(Self::Vega),
            "AB" | "ab" => Some(Self::Ab),
            "ST" | "st" => Some(Self::St),
            _ => None,
        }
    }
}

/// 3D stellar atmosphere SED interpolation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SedInterpMethod {
    /// Cubic Hermite tensor interpolation with finite-difference slopes.
    Hermite,
    /// Log-fallback trilinear interpolation over the $2 \times 2 \times 2$
    /// cell.
    Linear,
    /// 4-nearest-neighbor inverse-distance-weighted interpolation.
    Knn,
}

impl SedInterpMethod {
    /// Parses an interpolation method identifier case-insensitively.
    ///
    /// # Errors
    /// Returns [`ColorsError::UnknownInterpMethod`] if `name` is not
    /// `"Hermite"`, `"Linear"`, or `"KNN"`.
    pub fn parse(name: &str) -> Result<Self, ColorsError> {
        match name.trim().to_ascii_uppercase().as_str() {
            "HERMITE" => Ok(Self::Hermite),
            "LINEAR" => Ok(Self::Linear),
            "KNN" => Ok(Self::Knn),
            _ => Err(ColorsError::UnknownInterpMethod(name.to_string())),
        }
    }
}
