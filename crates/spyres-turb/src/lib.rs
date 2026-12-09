// SPDX-License-Identifier: GPL-3.0-or-later
//! Convective and diffusive turbulent mixing (`turb`) for `SPYRES`.
//!
//! Ports upstream MESA's `turb` module (`turb/public/turb.f90` and
//! `turb/private/{mlt,tdc,tdc_support,semiconvection,thermohaline}.f90`) to
//! Safe Rust, supporting both IEEE-754 double precision (`f64`) and
//! const-generic first-order forward-mode dual numbers ([`DualOrder1<N>`]).
//!
//! # Physical Scope and Units
//! All physical quantities use CGS units (`cm`, `g`, `s`, `erg`, `K`, `dyn`):
//! - Temperature gradients ($\nabla_{\mathrm{rad}}, \nabla_{\mathrm{ad}},
//!   \nabla_L, \nabla_T$) and superadiabaticity $Y_{\mathrm{face}}$ are
//!   dimensionless logarithmic derivatives $d\ln T / d\ln P$.
//! - Convective speeds $v_{\mathrm{conv}}$ are in $\mathrm{cm\,s^{-1}}$.
//! - Chemical diffusion coefficients $D$ are in $\mathrm{cm^2\,s^{-1}}$.
//!
//! # Provided Submodules
//! - [`mlt`]: Local Mixing-Length Theory (`Cox`, `TDC`, `Henyey`, `ML1`, `ML2`,
//!   `Mihalas`) solving the cubic convective efficiency equation
//!   $a_0 \Gamma^3 + \Gamma^2 + \Gamma - a_0 B^3 = 0$.
//! - [`tdc`]: Kuhfuss (1986) / Smolec time-dependent convection (`set_tdc`)
//!   with bisection-bracketed Newton root-finding over $Z = \ln|Y|$ and
//!   [`tdc_dual::AutoDiffRealTdc`] Newton-iteration derivative propagation.
//! - [`semiconvection`]: Langer, El Eid, & Fricke (1985) semiconvective
//!   diffusivity and quadratic radiative/semiconvective flux partitioning.
//! - [`thermohaline`]: Kippenhahn et al. (1980), Traxler et al. (2011), and
//!   Brown et al. (2013) salt-finger thermohaline mixing diffusivities.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::wrong_self_convention
)]

pub mod mlt;
pub mod semiconvection;
pub mod tdc;
pub mod tdc_dual;
pub mod tdc_gen;
#[doc(hidden)]
pub mod tdc_search;
#[doc(hidden)]
pub mod tdc_support;
pub mod thermohaline;

use std::error::Error;
use std::fmt::{self, Debug, Display};
use std::ops::{Add, Div, Mul, Neg, Sub};

use spyres_autodiff::DualOrder1;
pub use spyres_const::MixingType;
use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa, pow2, powm1,
};

#[inline]
fn f_neg_bits(x: f64) -> f64 {
    std::hint::black_box(f64::from_bits(
        std::hint::black_box(x).to_bits() ^ (1_u64 << 63),
    ))
}

pub use mlt::{set_mlt, MltInputs, MltOption, MltParams};
pub use semiconvection::{
    set_semiconvection, SemiconvectionInputs, SemiconvectionOption,
    SemiconvectionParams,
};
pub use tdc::{set_tdc, TdcInputs, TdcOutput, TdcParams};
pub use thermohaline::{
    get_d_thermohaline, set_thermohaline, DrivingSpecies, ThermohalineInputs,
    ThermohalineOption, ThermohalineParams,
};

/// Errors returned by [`spyres_turb`](crate) routines.
#[derive(Debug, Clone, PartialEq)]
pub enum TurbError {
    /// Unrecognized MLT prescription name.
    UnknownMltOption(String),

    /// Unrecognized semiconvection prescription name.
    UnknownSemiconvectionOption(String),

    /// Unrecognized thermohaline prescription name.
    UnknownThermohalineOption(String),

    /// Invalid input parameter (`dt <= 0`, `mixing_length_alpha == 0`, or
    /// `NaN`).
    InvalidParameter(&'static str),

    /// Non-convergence or invalid bracket in the TDC root solver.
    TdcConvergenceFailure(&'static str),
}

impl Display for TurbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownMltOption(s) => write!(f, "unknown MLT option: {s}"),
            Self::UnknownSemiconvectionOption(s) => {
                write!(f, "unknown semiconvection option: {s}")
            }
            Self::UnknownThermohalineOption(s) => {
                write!(f, "unknown thermohaline option: {s}")
            }
            Self::InvalidParameter(msg) => {
                write!(f, "invalid turb input parameter: {msg}")
            }
            Self::TdcConvergenceFailure(msg) => {
                write!(f, "TDC solver failed to converge: {msg}")
            }
        }
    }
}

impl Error for TurbError {}

/// Convenience result alias for [`spyres_turb`](crate).
pub type TurbResult<T> = Result<T, TurbError>;

/// Common output structure for convective and diffusive mixing prescriptions.
///
/// Matches the standard output tuple `(Gamma, gradT, Y_face, conv_vel, D,
/// mixing_type)` returned by `set_MLT`, `set_TDC`, `set_semiconvection`, and
/// `set_thermohaline` in `turb/public/turb.f90`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurbOutput<T> {
    /// Convective efficiency parameter $\Gamma$ (dimensionless, `-1e99` in
    /// radiative zones for `set_mlt`, `0.0` for `semiconvection` and
    /// `thermohaline`).
    pub gamma: T,
    /// Actual temperature gradient $\nabla_T = d\ln T / d\ln P$
    /// (dimensionless).
    pub grad_t: T,
    /// Superadiabaticity $Y_{\mathrm{face}}$ ($\nabla_T - \nabla_L$ for MLT and
    /// TDC; $\nabla_T - \nabla_{\mathrm{ad}}$ for semiconvection and
    /// thermohaline).
    pub y_face: T,
    /// Convective or effective mixing speed $v_{\mathrm{conv}}$ in
    /// $\mathrm{cm\,s^{-1}}$.
    pub conv_vel: T,
    /// Chemical compositional diffusion coefficient $D$ in
    /// $\mathrm{cm^2\,s^{-1}}$.
    pub d: T,
    /// Active mixing classification ([`MixingType`]).
    pub mixing_type: MixingType,
}

/// Trait abstracting over primal IEEE-754 scalars (`f64`) and first-order
/// forward-mode dual numbers ([`DualOrder1<N>`]).
///
/// Enables a single generic implementation of `set_mlt`, `set_tdc`,
/// `set_semiconvection`, and `set_thermohaline` that evaluates either scalar
/// values or exact analytical partial derivatives without code duplication.
pub trait TurbScalar:
    Copy
    + Clone
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Embeds a constant `f64` scalar with zero derivatives.
    #[must_use]
    fn from_f64(v: f64) -> Self;

    /// Extracts the primal `f64` scalar value.
    #[must_use]
    fn val(self) -> f64;

    /// Replaces the primal `f64` scalar value while preserving derivatives.
    ///
    /// Matches upstream Fortran's `conv_vel%val = max_conv_vel` in `mlt.f90`.
    #[must_use]
    fn with_val(self, new_val: f64) -> Self;

    /// Divides `self` by `rhs` using upstream `auto_diff`'s `x * powm1(y)`
    /// (`x * (1.0 / y)`) semantics (`auto_diff_real_star_order1_module.f90:1073`
    /// and `auto_diff_real_tdc_module.f90:1334`), so `f64` primal calls match
    /// `DualOrder1` and upstream MESA `set_TDC` / `set_MLT` bit for bit.
    #[must_use]
    fn div_ad(self, rhs: Self) -> Self;

    /// Evaluates `self + rhs` (`add_self_real`).
    #[must_use]
    fn add_real(self, rhs: f64) -> Self;

    /// Evaluates `lhs + self` (`add_real_self`).
    #[must_use]
    fn real_add(self, lhs: f64) -> Self;

    /// Evaluates `self - rhs` (`sub_self_real`).
    #[must_use]
    fn sub_real(self, rhs: f64) -> Self;

    /// Evaluates `lhs - self` (`sub_real_self`).
    #[must_use]
    fn real_sub(self, lhs: f64) -> Self;

    /// Evaluates `self * rhs` (`mul_self_real`).
    #[must_use]
    fn mul_real(self, rhs: f64) -> Self;

    /// Evaluates `lhs * self` (`mul_real_self`).
    #[must_use]
    fn real_mul(self, lhs: f64) -> Self;

    /// Divides by the real constant `c` as upstream `div_self_real` does
    /// (`auto_diff/private/auto_diff_real_star_order1_module.f90:1078-1084`):
    /// value and every derivative multiplied by `powm1(c)`. Dividing by
    /// `from_f64(c)` instead applies the quotient rule, whose derivatives
    /// round differently.
    #[must_use]
    fn div_real(self, c: f64) -> Self;

    /// Evaluates `lhs / self` as upstream `div_real_self` does
    /// (`lhs * powm1(self)` without promoting `lhs` to a dual operand).
    #[must_use]
    fn real_div(self, lhs: f64) -> Self;

    /// Evaluates $|x|$.
    #[must_use]
    fn abs(self) -> Self;

    /// Evaluates $\sqrt{x}$.
    #[must_use]
    fn sqrt(self) -> Self;

    /// Evaluates $\exp(x)$.
    #[must_use]
    fn exp(self) -> Self;

    /// Evaluates $\ln(x)$.
    #[must_use]
    fn log(self) -> Self;

    /// Evaluates $x^p$ for a constant `f64` exponent $p$.
    #[must_use]
    fn powf(self, p: f64) -> Self;

    /// Evaluates $x^2$.
    #[must_use]
    fn pow2(self) -> Self;

    /// Evaluates $x^3$.
    #[must_use]
    fn pow3(self) -> Self;

    /// Evaluates $x^4$.
    #[must_use]
    fn pow4(self) -> Self;

    /// Evaluates $\tanh(x)$.
    #[must_use]
    fn tanh(self) -> Self;

    /// Evaluates $\tan(x)$.
    #[must_use]
    fn tan(self) -> Self;

    /// Evaluates $\arctan(x)$.
    #[must_use]
    fn atan(self) -> Self;

    /// Evaluates `self + rhs` with upstream `add_self` NaN operand ordering.
    #[must_use]
    #[inline]
    fn add_ad(self, rhs: Self) -> Self {
        self + rhs
    }

    /// Evaluates `self - rhs` with upstream `sub_self` NaN operand ordering.
    #[must_use]
    #[inline]
    fn sub_ad(self, rhs: Self) -> Self {
        self - rhs
    }

    /// Evaluates `self * rhs` with upstream `mul_self` NaN operand ordering.
    #[must_use]
    #[inline]
    fn mul_ad(self, rhs: Self) -> Self {
        self * rhs
    }

    /// Evaluates `-self` preserving quiet-`NaN` sign bits (`f_neg_bits`).
    #[must_use]
    #[inline]
    fn neg_ad(self) -> Self {
        -self
    }

    /// Evaluates the `eval_xis` subexpressions that upstream computes in the
    /// structure (`auto_diff_real_star_order1`) type before `convert` lifts
    /// them (`turb/private/tdc_support.f90:537-557`).
    ///
    /// Only the lifted Newton-solver scalar overrides this, because only
    /// there do the structure-type quotient and power rules round the
    /// partials differently from the lifted type's own. Value-only and
    /// structure-type scalars return `None` and use the generic path.
    #[must_use]
    fn star_xi_terms(
        _info: &tdc_support::TdcInfo<Self>,
    ) -> Option<tdc_support::StarXiTerms<Self>> {
        None
    }
}

impl TurbScalar for f64 {
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline]
    fn add_ad(self, rhs: Self) -> Self {
        f_add_mesa(self, rhs)
    }

    #[inline]
    fn sub_ad(self, rhs: Self) -> Self {
        f_sub_mesa(self, rhs)
    }

    #[inline]
    fn mul_ad(self, rhs: Self) -> Self {
        f_mul_mesa(self, rhs)
    }

    #[inline]
    fn neg_ad(self) -> Self {
        f_neg_bits(self)
    }

    #[inline]
    fn div_ad(self, rhs: Self) -> Self {
        f_mul_mesa(self, f_div_mesa(1.0, rhs))
    }

    #[inline]
    fn add_real(self, rhs: f64) -> Self {
        f_add_mesa(self, rhs)
    }

    #[inline]
    fn real_add(self, lhs: f64) -> Self {
        f_add_mesa(self, lhs)
    }

    #[inline]
    fn sub_real(self, rhs: f64) -> Self {
        f_sub_mesa(self, rhs)
    }

    #[inline]
    fn real_sub(self, lhs: f64) -> Self {
        f_sub_mesa(lhs, self)
    }

    #[inline]
    fn mul_real(self, rhs: f64) -> Self {
        f_mul_mesa(self, rhs)
    }

    #[inline]
    fn real_mul(self, lhs: f64) -> Self {
        f_mul_mesa(self, lhs)
    }

    #[inline]
    fn div_real(self, c: f64) -> Self {
        f_mul_mesa(f_div_mesa(1.0, c), self)
    }

    #[inline]
    fn real_div(self, lhs: f64) -> Self {
        f_mul_mesa(lhs, f_div_mesa(1.0, self))
    }

    #[inline]
    fn val(self) -> f64 {
        self
    }

    #[inline]
    fn with_val(self, new_val: f64) -> Self {
        new_val
    }

    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        f_sqrt_mesa(self)
    }

    #[inline]
    fn exp(self) -> Self {
        spyres_math::exp(self)
    }

    #[inline]
    fn log(self) -> Self {
        spyres_math::log(self)
    }

    #[inline]
    fn powf(self, p: f64) -> Self {
        spyres_math::pow(self, p)
    }

    #[inline]
    fn pow2(self) -> Self {
        spyres_math::pow2(self)
    }

    #[inline]
    fn pow3(self) -> Self {
        spyres_math::pow3(self)
    }

    #[inline]
    fn pow4(self) -> Self {
        spyres_math::pow4(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        spyres_math::tanh(self)
    }

    #[inline]
    fn tan(self) -> Self {
        spyres_math::tan(self)
    }

    #[inline]
    fn atan(self) -> Self {
        spyres_math::atan(self)
    }
}

impl<const N: usize> TurbScalar for DualOrder1<N> {
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(v)
    }

    #[inline]
    fn add_ad(self, rhs: Self) -> Self {
        if matches!(N, 2 | 4 | 15) {
            return self + rhs;
        }
        // `auto_diff_real_star_order1_module.o` `add_self`: scalar `val` puts
        // `rhs.val` in DST (`addsd x%val, y%val`) while SIMD `d1Array` puts
        // `self.d1` in DST (`addpd y%d1, x%d1`).
        Self {
            val: f_add_mesa(rhs.val, self.val),
            d1: std::array::from_fn(|i| f_add_mesa(self.d1[i], rhs.d1[i])),
        }
    }

    #[inline]
    fn sub_ad(self, rhs: Self) -> Self {
        if matches!(N, 2 | 4 | 15) {
            return self - rhs;
        }
        // `auto_diff_real_star_order1_module.o` `sub_self`: `self` in DST
        // for both `val` (`subsd`) and `d1Array` (`subpd`).
        Self {
            val: f_sub_mesa(self.val, rhs.val),
            d1: std::array::from_fn(|i| f_sub_mesa(self.d1[i], rhs.d1[i])),
        }
    }

    #[inline]
    fn mul_ad(self, rhs: Self) -> Self {
        if matches!(N, 2 | 4 | 15) {
            return self * rhs;
        }
        // `auto_diff_real_star_order1_module.o` `mul_self`: `self` in DST for
        // `val` and `dx*y + dy*x`.
        Self {
            val: f_mul_mesa(self.val, rhs.val),
            d1: std::array::from_fn(|i| {
                f_add_mesa(
                    f_mul_mesa(self.d1[i], rhs.val),
                    f_mul_mesa(rhs.d1[i], self.val),
                )
            }),
        }
    }

    #[inline]
    fn neg_ad(self) -> Self {
        Self {
            val: f_neg_bits(self.val),
            d1: std::array::from_fn(|i| f_neg_bits(self.d1[i])),
        }
    }

    #[inline]
    fn div_ad(self, rhs: Self) -> Self {
        if matches!(N, 2 | 4 | 15) {
            return self / rhs;
        }
        // `auto_diff_real_star_order1_module.o` `div_self` (`libauto_diff.a`):
        // preserves `x` DST operand order `(dx*y - dy*x) * powm1(pow2(y))`.
        let q0 = powm1(pow2(rhs.val));
        let d1 = std::array::from_fn(|i| {
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(self.d1[i], rhs.val),
                    f_mul_mesa(rhs.d1[i], self.val),
                ),
                q0,
            )
        });
        Self {
            val: f_mul_mesa(self.val, powm1(rhs.val)),
            d1,
        }
    }

    #[inline]
    fn add_real(self, rhs: f64) -> Self {
        self + rhs
    }

    #[inline]
    fn real_add(self, lhs: f64) -> Self {
        lhs + self
    }

    #[inline]
    fn sub_real(self, rhs: f64) -> Self {
        self - rhs
    }

    #[inline]
    fn real_sub(self, lhs: f64) -> Self {
        Self {
            val: f_sub_mesa(lhs, self.val),
            d1: std::array::from_fn(|i| f_neg_bits(self.d1[i])),
        }
    }

    #[inline]
    fn mul_real(self, rhs: f64) -> Self {
        self * rhs
    }

    #[inline]
    fn real_mul(self, lhs: f64) -> Self {
        lhs * self
    }

    #[inline]
    fn div_real(self, c: f64) -> Self {
        let q0 = powm1(c);
        Self {
            val: f_mul_mesa(q0, self.val),
            d1: std::array::from_fn(|i| f_mul_mesa(q0, self.d1[i])),
        }
    }

    #[inline]
    fn real_div(self, lhs: f64) -> Self {
        if matches!(N, 2 | 4) {
            return lhs / self;
        }
        // `auto_diff_real_star_order1_module.o` `div_real_self` (`libauto_diff.a`):
        // `-(dx * z * powm1(pow2(x)))` via trailing `xorpd` sign flip.
        let inv_x2 = powm1(pow2(self.val));
        let d1 = std::array::from_fn(|i| {
            f_neg_bits(f_mul_mesa(f_mul_mesa(self.d1[i], lhs), inv_x2))
        });
        Self {
            val: f_mul_mesa(lhs, powm1(self.val)),
            d1,
        }
    }

    #[inline]
    fn val(self) -> f64 {
        self.val
    }

    #[inline]
    fn with_val(mut self, new_val: f64) -> Self {
        self.val = new_val;
        self
    }

    #[inline]
    fn abs(self) -> Self {
        Self::abs(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }

    #[inline]
    fn exp(self) -> Self {
        Self::exp(self)
    }

    #[inline]
    fn log(self) -> Self {
        Self::log(self)
    }

    #[inline]
    fn powf(self, p: f64) -> Self {
        Self::powf(self, p)
    }

    #[inline]
    fn pow2(self) -> Self {
        Self::pow2(self)
    }

    #[inline]
    fn pow3(self) -> Self {
        Self::pow3(self)
    }

    #[inline]
    fn pow4(self) -> Self {
        Self::pow4(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        Self::tanh(self)
    }

    #[inline]
    fn tan(self) -> Self {
        Self::tan(self)
    }

    #[inline]
    fn atan(self) -> Self {
        Self::atan(self)
    }
}

#[cfg(test)]
mod unit_tests;
