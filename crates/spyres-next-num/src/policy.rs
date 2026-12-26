// SPDX-License-Identifier: GPL-3.0-or-later
//! The arithmetic axis: `exact` and `fast` math policies.
//!
//! A math policy is a zero-sized type parameter, monomorphised into every
//! kernel. It replaces the frozen engine's process-wide numerics mode, so
//! two engines (or two policies) can run in one process and the choice
//! costs nothing inside a zone loop. Every elementary function and every
//! fused multiply-add in the `spyres` engine goes through a policy; the
//! workspace lint that forbids platform transcendentals applies to every
//! `spyres-next-*` crate.
//!
//! Prototype: `P-KERN` measures both policies on the kernels.

use std::fmt;
use std::str::FromStr;

/// The run-level arithmetic setting recorded in every run record.
///
/// Independent of the speed preset. The resolved run default depends on the
/// engine: `fast` for the `spyres` engine once the shadow and error-budget
/// evidence supports it, `exact` for `mesa-26.4.1` (where `fast` is allowed
/// with a warning). The type's own default is `Exact`, the safe value for a
/// caller that does not resolve a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Arithmetic {
    /// Correctly rounded elementary functions, no fused multiply-add,
    /// fixed reduction order: bit-identical across machines and thread
    /// counts (verification level 1).
    #[default]
    Exact,
    /// Platform or vectorised elementary functions and fused multiply-add
    /// allowed; validated against `Exact` within stated tolerances.
    Fast,
}

impl Arithmetic {
    /// The setting's name as written in configuration files and records.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fast => "fast",
        }
    }
}

impl fmt::Display for Arithmetic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when an arithmetic setting is not `exact` or `fast`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseArithmeticError(pub String);

impl fmt::Display for ParseArithmeticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown arithmetic {:?}: expected exact or fast", self.0)
    }
}

impl std::error::Error for ParseArithmeticError {}

impl FromStr for Arithmetic {
    type Err = ParseArithmeticError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "exact" => Ok(Self::Exact),
            "fast" => Ok(Self::Fast),
            other => Err(ParseArithmeticError(other.to_owned())),
        }
    }
}

/// Elementary-function and contraction policy, as a zero-sized type.
///
/// Contract: every function is a pure function of its arguments (no global
/// state). Under [`Exact`] each result is correctly rounded to nearest and
/// identical on every machine; under [`Fast`] results may differ in the last
/// bits between machines but never between thread counts on one machine.
/// Arguments and results are plain `f64` in whatever units the caller uses.
pub trait MathPolicy:
    Copy + Default + Send + Sync + fmt::Debug + 'static
{
    /// The run setting this policy implements.
    const ARITHMETIC: Arithmetic;

    /// Natural exponential `e^x`.
    fn exp(x: f64) -> f64;
    /// Natural logarithm `ln x`.
    fn ln(x: f64) -> f64;
    /// Base-10 logarithm.
    fn log10(x: f64) -> f64;
    /// Power `x^y`.
    fn pow(x: f64, y: f64) -> f64;
    /// `10^x`; [`MathPolicy::pow`] with base 10 unless a policy says
    /// otherwise.
    #[must_use]
    fn exp10(x: f64) -> f64 {
        Self::pow(10.0, x)
    }
    /// Square root (correctly rounded under both policies by IEEE 754).
    #[must_use]
    fn sqrt(x: f64) -> f64 {
        x.sqrt()
    }
    /// `a * b + c`: two roundings under [`Exact`], possibly one under [`Fast`].
    fn mul_add(a: f64, b: f64, c: f64) -> f64;
}

/// The `exact` policy: correctly rounded `crlibm` functions (round to
/// nearest), never a fused multiply-add.
///
/// It calls the round-to-nearest `crlibm` transcriptions directly, not the
/// frozen engine's mode-dependent wrappers, so it never reads the frozen
/// engine's global numerics mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Exact;

impl MathPolicy for Exact {
    const ARITHMETIC: Arithmetic = Arithmetic::Exact;

    #[inline]
    fn exp(x: f64) -> f64 {
        spyres_math::crlibm::exp_rn(x)
    }

    #[inline]
    fn ln(x: f64) -> f64 {
        spyres_math::crlibm::log_rn(x)
    }

    #[inline]
    fn log10(x: f64) -> f64 {
        spyres_math::crlibm::log10_rn(x)
    }

    #[inline]
    fn pow(x: f64, y: f64) -> f64 {
        spyres_math::crlibm::pow_rn(x, y)
    }

    #[inline]
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

impl Exact {
    /// Correctly rounded `atan(x)` (round to nearest, `crlibm`).
    ///
    /// Inherent rather than on [`MathPolicy`] so policies without an
    /// `atan` kernel do not need to supply one (`#2205`).
    #[must_use]
    #[inline]
    pub fn atan(x: f64) -> f64 {
        spyres_math::crlibm::atan_rn(x)
    }
}

/// The `fast` policy: platform or vectorised elementary functions and
/// fused multiply-add, once its lint carve-out is in place.
///
/// Until then it routes every function to the same correctly rounded
/// routines as [`Exact`] and never fuses, so `Fast` results currently equal
/// `Exact` results. The workspace governance test in the frozen
/// `spyres-math` crate rejects any lint suppression under `crates/`
/// outside `spyres-math`, and the freeze forbids editing it; where the
/// carve-out lives is an open question of the interface RFC (`#2220`).
/// Only this impl changes when it is settled; no caller changes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Fast;

impl MathPolicy for Fast {
    const ARITHMETIC: Arithmetic = Arithmetic::Fast;

    #[inline]
    fn exp(x: f64) -> f64 {
        Exact::exp(x)
    }

    #[inline]
    fn ln(x: f64) -> f64 {
        Exact::ln(x)
    }

    #[inline]
    fn log10(x: f64) -> f64 {
        Exact::log10(x)
    }

    #[inline]
    fn pow(x: f64, y: f64) -> f64 {
        Exact::pow(x, y)
    }

    #[inline]
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

/// A computation generic over the math policy, run by [`with_policy`].
///
/// The arithmetic setting is a run-time value but the policy is a type, so
/// a run picks its monomorphised engine once, at the top:
/// `with_policy(settings.arithmetic, RunCase { .. })`.
pub trait WithPolicy {
    /// The computation's result.
    type Output;
    /// Runs the computation under policy `P`.
    fn call<P: MathPolicy>(self) -> Self::Output;
}

/// Runs `w` under the policy that `arithmetic` names. This is the only
/// place a run-time arithmetic value becomes a policy type.
pub fn with_policy<W: WithPolicy>(arithmetic: Arithmetic, w: W) -> W::Output {
    match arithmetic {
        Arithmetic::Exact => w.call::<Exact>(),
        Arithmetic::Fast => w.call::<Fast>(),
    }
}

#[cfg(test)]
mod tests {
    use super::{with_policy, Arithmetic, Exact, Fast, MathPolicy, WithPolicy};

    #[test]
    fn exact_policy_gives_exact_values_at_exactly_representable_points() {
        assert_eq!(Exact::exp(0.0), 1.0);
        assert_eq!(Exact::ln(1.0), 0.0);
        assert_eq!(Exact::log10(1000.0), 3.0);
        assert_eq!(Exact::pow(2.0, 10.0), 1024.0);
        assert_eq!(Exact::sqrt(9.0), 3.0);
    }

    #[test]
    fn exact_mul_add_rounds_the_product_before_adding() {
        // (1 + eps)(1 - eps) = 1 - eps^2 rounds to 1.0, so the unfused
        // result is exactly 0; a fused result would be -eps^2.
        let (a, b, c) = (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0);
        assert_eq!(Exact::mul_add(a, b, c), 0.0);
        assert!(Fast::mul_add(a, b, c) <= 0.0); // -eps^2 once Fast fuses
    }

    #[test]
    fn arithmetic_round_trips_through_its_name() {
        for a in [Arithmetic::Exact, Arithmetic::Fast] {
            assert_eq!(a.as_str().parse::<Arithmetic>(), Ok(a));
        }
        assert!("strict".parse::<Arithmetic>().is_err());
    }

    #[test]
    fn with_policy_selects_the_policy_type_named_by_the_setting() {
        struct Name;
        impl WithPolicy for Name {
            type Output = Arithmetic;
            fn call<P: MathPolicy>(self) -> Arithmetic {
                P::ARITHMETIC
            }
        }
        assert_eq!(with_policy(Arithmetic::Fast, Name), Arithmetic::Fast);
        assert_eq!(with_policy(Arithmetic::Exact, Name), Arithmetic::Exact);
    }
}
