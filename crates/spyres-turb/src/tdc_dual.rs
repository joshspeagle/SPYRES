// SPDX-License-Identifier: GPL-3.0-or-later
//! Dual number of the TDC Newton solver (`auto_diff_real_tdc` in
//! `auto_diff/private/auto_diff_real_tdc_module.f90`).
//!
//! The TDC solver iterates on $Z = \ln|Y|$ and has to return a root that still
//! carries the partial derivatives the stellar-structure solver needs.
//! Upstream does this with a number that holds a value, its derivative with
//! respect to $Z$ (`d1val1`), its partials with respect to the structure
//! variables (`d1Array`), and the mixed second partials (`d1val1_d1Array`).
//! The Newton update `Z + (-Q / dQdZ)` then carries structure partials forward
//! from one iterate to the next (`turb/private/tdc.f90:253-345`).
//!
//! Each operation delegates directly to the corresponding generated
//! `auto_diff_real_tdc` kernel in [`crate::tdc_gen`] (including distinct
//! `*_self_real` and `*_real_self` overloads for real operands, `#1459`).

use std::array;
use std::ops::{Add, Div, Mul, Neg, Sub};

#[doc(hidden)]
pub use spyres_autodiff::DualOrder1;
use spyres_autodiff::{arrays_have_nan, f_max_mesa, f_min_mesa, heaviside};
#[cfg(test)]
use spyres_math::{atan, exp, log, pow, pow2, pow3, pow4, tan, tanh};
use spyres_math::{f_add_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa};

use crate::tdc_gen;
use crate::tdc_support::TdcInfo;
use crate::TurbScalar;

/// Value, derivative with respect to the Newton variable, `N` structure
/// partials, and the `N` mixed partials (`auto_diff_real_tdc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoDiffRealTdc<const N: usize> {
    /// Value (`val`).
    pub val: f64,
    /// Derivative with respect to the Newton variable $Z$ (`d1val1`).
    pub d1val1: f64,
    /// Partials with respect to the structure variables (`d1Array`).
    pub d1_array: [f64; N],
    /// Mixed second partials (`d1val1_d1Array`).
    pub d1val1_d1_array: [f64; N],
}

impl<const N: usize> AutoDiffRealTdc<N> {
    /// Sets `d1val1` and leaves every other component as it is, as the
    /// assignment `Z%d1val1 = 1d0` does (`turb/private/tdc.f90:272`, `:343`).
    #[must_use]
    pub const fn with_d1val1(mut self, d1val1: f64) -> Self {
        self.d1val1 = d1val1;
        self
    }

    /// Derivative with respect to the Newton variable as a number of the same
    /// type (`differentiate_auto_diff_real_tdc_1`).
    #[must_use]
    pub const fn differentiate_1(self) -> Self {
        Self {
            val: self.d1val1,
            d1val1: 0.0,
            d1_array: self.d1val1_d1_array,
            d1val1_d1_array: [0.0; N],
        }
    }

    #[inline]
    fn scale_derivs(self, q: f64, val: f64) -> Self {
        let d1val1 = q * self.d1val1;
        let d1_array = array::from_fn(|i| q * self.d1_array[i]);
        let d1val1_d1_array = array::from_fn(|i| q * self.d1val1_d1_array[i]);
        if arrays_have_nan(val + d1val1, &d1_array, &d1val1_d1_array) {
            return scale_derivs_nan(self, q, val);
        }
        Self {
            val,
            d1val1,
            d1_array,
            d1val1_d1_array,
        }
    }

    #[inline]
    fn combine_derivs(self, other: Self, val: f64, q0: f64, q1: f64) -> Self {
        let d1val1 = q0 * self.d1val1 + q1 * other.d1val1;
        let d1_array =
            array::from_fn(|i| q0 * self.d1_array[i] + q1 * other.d1_array[i]);
        let d1val1_d1_array = array::from_fn(|i| {
            q0 * self.d1val1_d1_array[i] + q1 * other.d1val1_d1_array[i]
        });
        if arrays_have_nan(val + d1val1, &d1_array, &d1val1_d1_array) {
            return combine_derivs_nan(self, other, val, q0, q1);
        }
        Self {
            val,
            d1val1,
            d1_array,
            d1val1_d1_array,
        }
    }

    /// `max_self` (`auto_diff/private/auto_diff_real_tdc_module.f90:1482-1494`,
    /// `#1148`, `#1176`).
    #[must_use]
    #[inline]
    pub fn max(self, other: Self) -> Self {
        let q0 = heaviside(f_sub_mesa(self.val, other.val));
        let q1 = heaviside(f_add_mesa(-self.val, other.val));
        self.combine_derivs(other, f_max_mesa(self.val, other.val), q0, q1)
    }

    /// `max_self_real`
    /// (`auto_diff/private/auto_diff_real_tdc_module.f90:1496-1506`,
    /// `#1148`, `#1176`).
    #[must_use]
    #[inline]
    pub fn max_scalar(self, c: f64) -> Self {
        self.scale_derivs(
            heaviside(f_sub_mesa(self.val, c)),
            f_max_mesa(self.val, c),
        )
    }

    /// `max_real_self(z, x)`
    /// (`auto_diff/private/auto_diff_real_tdc_module.f90:1508-1518`,
    /// `#1148`, `#1176`).
    #[must_use]
    #[inline]
    pub fn max_real_self(z: f64, x: Self) -> Self {
        x.scale_derivs(heaviside(f_sub_mesa(x.val, z)), f_max_mesa(x.val, z))
    }

    /// `min_self` (`auto_diff/private/auto_diff_real_tdc_module.f90:1548-1560`,
    /// `#1148`, `#1176`).
    ///
    /// Matches `libauto_diff.a`'s swapped `minsd dst=y%val, src=x%val`
    /// lowering (`f_min_mesa(other.val, self.val)`).
    #[must_use]
    #[inline]
    pub fn min(self, other: Self) -> Self {
        let q0 = heaviside(f_add_mesa(-self.val, other.val));
        let q1 = heaviside(f_sub_mesa(self.val, other.val));
        self.combine_derivs(other, f_min_mesa(other.val, self.val), q0, q1)
    }

    /// `min_self_real`
    /// (`auto_diff/private/auto_diff_real_tdc_module.f90:1562-1572`,
    /// `#1148`, `#1176`).
    ///
    /// Matches `libauto_diff.a`'s swapped `minsd dst=y, src=x%val`
    /// lowering (`f_min_mesa(c, self.val)`).
    #[must_use]
    #[inline]
    pub fn min_scalar(self, c: f64) -> Self {
        self.scale_derivs(
            heaviside(f_add_mesa(-self.val, c)),
            f_min_mesa(c, self.val),
        )
    }

    /// `min_real_self(z, x)`
    /// (`auto_diff/private/auto_diff_real_tdc_module.f90:1574-1584`,
    /// `#1148`, `#1176`).
    ///
    /// Matches `libauto_diff.a`'s swapped `minsd dst=z, src=x%val`
    /// lowering (`f_min_mesa(z, x.val)`).
    #[must_use]
    #[inline]
    pub fn min_real_self(z: f64, x: Self) -> Self {
        x.scale_derivs(heaviside(f_add_mesa(-x.val, z)), f_min_mesa(z, x.val))
    }
}

/// Scalars the TDC solver can lift into [`AutoDiffRealTdc`] and bring back
/// (`convert` and `unconvert` in `turb/private/tdc_support.f90:424-447`).
pub trait TdcLift: TurbScalar {
    /// The lifted type.
    type Tdc: TurbScalar;

    /// Copies the value and structure partials and zeroes the rest (`convert`).
    #[must_use]
    fn convert(self) -> Self::Tdc;

    /// Keeps the value and structure partials and drops the rest
    /// (`unconvert`).
    #[must_use]
    fn unconvert(lifted: Self::Tdc) -> Self;

    /// See [`AutoDiffRealTdc::with_d1val1`].
    #[must_use]
    fn with_d1val1(lifted: Self::Tdc, d1val1: f64) -> Self::Tdc;

    /// See [`AutoDiffRealTdc::differentiate_1`].
    #[must_use]
    fn differentiate_1(lifted: Self::Tdc) -> Self::Tdc;
}

impl TdcLift for f64 {
    type Tdc = AutoDiffRealTdc<0>;

    fn convert(self) -> Self::Tdc {
        AutoDiffRealTdc {
            val: self,
            d1val1: 0.0,
            d1_array: [],
            d1val1_d1_array: [],
        }
    }

    fn unconvert(lifted: Self::Tdc) -> Self {
        lifted.val
    }

    fn with_d1val1(lifted: Self::Tdc, d1val1: f64) -> Self::Tdc {
        lifted.with_d1val1(d1val1)
    }

    fn differentiate_1(lifted: Self::Tdc) -> Self::Tdc {
        lifted.differentiate_1()
    }
}

impl<const N: usize> TdcLift for DualOrder1<N> {
    type Tdc = AutoDiffRealTdc<N>;

    fn convert(self) -> Self::Tdc {
        AutoDiffRealTdc {
            val: self.val,
            d1val1: 0.0,
            d1_array: self.d1,
            d1val1_d1_array: [0.0; N],
        }
    }

    fn unconvert(lifted: Self::Tdc) -> Self {
        Self {
            val: lifted.val,
            d1: lifted.d1_array,
        }
    }

    fn with_d1val1(lifted: Self::Tdc, d1val1: f64) -> Self::Tdc {
        lifted.with_d1val1(d1val1)
    }

    fn differentiate_1(lifted: Self::Tdc) -> Self::Tdc {
        lifted.differentiate_1()
    }
}

impl<const N: usize> Add for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `add_self`.
    #[inline]
    fn add(self, y: Self) -> Self {
        tdc_gen::add_self(self, y)
    }
}

impl<const N: usize> Sub for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `sub_self`.
    #[inline]
    fn sub(self, y: Self) -> Self {
        tdc_gen::sub_self(self, y)
    }
}

impl<const N: usize> Mul for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `mul_self`.
    #[inline]
    fn mul(self, y: Self) -> Self {
        tdc_gen::mul_self(self, y)
    }
}

impl<const N: usize> Div for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `div_self`.
    #[inline]
    fn div(self, y: Self) -> Self {
        tdc_gen::div_self(self, y)
    }
}

impl<const N: usize> Neg for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `unary_minus_self`.
    #[inline]
    fn neg(self) -> Self {
        tdc_gen::unary_minus_self(self)
    }
}

impl<const N: usize> TurbScalar for AutoDiffRealTdc<N> {
    #[inline]
    fn div_ad(self, rhs: Self) -> Self {
        tdc_gen::div_self(self, rhs)
    }

    #[inline]
    fn add_real(self, rhs: f64) -> Self {
        tdc_gen::add_self_real(self, rhs)
    }

    #[inline]
    fn real_add(self, lhs: f64) -> Self {
        tdc_gen::add_real_self(lhs, self)
    }

    #[inline]
    fn sub_real(self, rhs: f64) -> Self {
        tdc_gen::sub_self_real(self, rhs)
    }

    #[inline]
    fn real_sub(self, lhs: f64) -> Self {
        tdc_gen::sub_real_self(lhs, self)
    }

    #[inline]
    fn mul_real(self, rhs: f64) -> Self {
        tdc_gen::mul_self_real(self, rhs)
    }

    #[inline]
    fn real_mul(self, lhs: f64) -> Self {
        tdc_gen::mul_real_self(lhs, self)
    }

    /// `div_self_real` (`auto_diff/private/auto_diff_real_tdc_module.f90:1342-1352`).
    #[inline]
    fn div_real(self, c: f64) -> Self {
        tdc_gen::div_self_real(self, c)
    }

    #[inline]
    fn real_div(self, lhs: f64) -> Self {
        tdc_gen::div_real_self(lhs, self)
    }

    /// Evaluates the structure-type subexpressions of `eval_xis`
    /// (`turb/private/tdc_support.f90:537-557`) with the structure type's
    /// own rules, then lifts them with `convert`. Every structure quantity
    /// in `info` was lifted from that type, so only its value and `d1_array`
    /// are nonzero.
    fn star_xi_terms(
        info: &TdcInfo<Self>,
    ) -> Option<crate::tdc_support::StarXiTerms<Self>> {
        use crate::tdc_support::{StarXiTerms, X_ALFAS, X_CEDE};
        use spyres_const::BOLTZ_SIGMA;
        let star = |x: Self| DualOrder1::<N> {
            val: x.val,
            d1: x.d1_array,
        };
        let (t, rho, cp, kap, hp, h) = (
            star(info.t),
            star(info.rho),
            star(info.cp),
            star(info.kap),
            star(info.hp),
            star(info.h),
        );
        let x_gammar = f_mul_mesa(2.0, f_sqrt_mesa(3.0));
        let alpha_hp = info.mixing_length_alpha * hp;
        let gammar_div_alfa = (info.tdc_alpha_r * x_gammar) / alpha_hp;
        let s0_pref =
            (info.tdc_alpha_s * X_ALFAS * info.mixing_length_alpha * cp * t)
                / hp;
        let dr0 = (4.0 * BOLTZ_SIGMA * gammar_div_alfa.pow2() * t.pow3())
            / (rho.pow2() * cp * kap);
        let d0 = (info.tdc_alpha_d * X_CEDE) / alpha_hp;
        Some(StarXiTerms {
            cp_t_div_h: (cp * t / h).convert(),
            s0_pref: s0_pref.convert(),
            d0: d0.convert(),
            dr0: dr0.convert(),
        })
    }

    fn from_f64(v: f64) -> Self {
        Self {
            val: v,
            d1val1: 0.0,
            d1_array: [0.0; N],
            d1val1_d1_array: [0.0; N],
        }
    }

    fn val(self) -> f64 {
        self.val
    }

    fn with_val(mut self, new_val: f64) -> Self {
        self.val = new_val;
        self
    }

    /// `abs_self`.
    #[inline]
    fn abs(self) -> Self {
        tdc_gen::abs_self(self)
    }

    /// `sqrt_self`.
    #[inline]
    fn sqrt(self) -> Self {
        tdc_gen::sqrt_self(self)
    }

    /// `exp_self`.
    #[inline]
    fn exp(self) -> Self {
        tdc_gen::exp_self(self)
    }

    /// `log_self`.
    #[inline]
    fn log(self) -> Self {
        tdc_gen::log_self(self)
    }

    /// `pow_self_real`.
    #[inline]
    fn powf(self, y: f64) -> Self {
        tdc_gen::pow_self_real(self, y)
    }

    /// `pow2_self`.
    #[inline]
    fn pow2(self) -> Self {
        tdc_gen::pow2_self(self)
    }

    /// `pow3_self`.
    #[inline]
    fn pow3(self) -> Self {
        tdc_gen::pow3_self(self)
    }

    /// `pow4_self`.
    #[inline]
    fn pow4(self) -> Self {
        tdc_gen::pow4_self(self)
    }

    /// `tanh_self`.
    #[inline]
    fn tanh(self) -> Self {
        tdc_gen::tanh_self(self)
    }

    /// `tan_self`.
    #[inline]
    fn tan(self) -> Self {
        tdc_gen::tan_self(self)
    }

    /// `atan_self`.
    #[inline]
    fn atan(self) -> Self {
        tdc_gen::atan_self(self)
    }
}

#[cold]
#[inline(never)]
fn scale_derivs_nan<const N: usize>(
    x: AutoDiffRealTdc<N>,
    q: f64,
    val: f64,
) -> AutoDiffRealTdc<N> {
    AutoDiffRealTdc {
        val,
        d1val1: f_mul_mesa(q, x.d1val1),
        d1_array: array::from_fn(|i| f_mul_mesa(q, x.d1_array[i])),
        d1val1_d1_array: array::from_fn(|i| {
            f_mul_mesa(q, x.d1val1_d1_array[i])
        }),
    }
}

#[cold]
#[inline(never)]
fn combine_derivs_nan<const N: usize>(
    lhs: AutoDiffRealTdc<N>,
    rhs: AutoDiffRealTdc<N>,
    val: f64,
    q0: f64,
    q1: f64,
) -> AutoDiffRealTdc<N> {
    AutoDiffRealTdc {
        val,
        d1val1: f_add_mesa(
            f_mul_mesa(q0, lhs.d1val1),
            f_mul_mesa(q1, rhs.d1val1),
        ),
        d1_array: array::from_fn(|i| {
            f_add_mesa(
                f_mul_mesa(q0, lhs.d1_array[i]),
                f_mul_mesa(q1, rhs.d1_array[i]),
            )
        }),
        d1val1_d1_array: array::from_fn(|i| {
            f_add_mesa(
                f_mul_mesa(q0, lhs.d1val1_d1_array[i]),
                f_mul_mesa(q1, rhs.d1val1_d1_array[i]),
            )
        }),
    }
}

#[cfg(test)]
#[path = "unit_tests/inline/tdc_dual.rs"]
mod tests;
