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
//! Each operation below evaluates the formula of the upstream routine of the
//! same name. Where upstream has a separate routine for a real operand
//! (`mul_self_real`, `div_self_real`, ...), generic code here promotes the real
//! with [`TurbScalar::from_f64`] and uses the routine for two dual operands, so
//! the value is the same and a partial can differ from upstream's in the last
//! place.

use std::array;
use std::ops::{Add, Div, Mul, Neg, Sub};

use spyres_autodiff::{
    f_max_mesa, f_min_mesa, f_neg_bits, heaviside, DualOrder1,
};
use spyres_math::{
    atan, cos, cosh, exp, log, pow, pow2, pow3, pow4, tan, tanh,
};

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
        Self {
            val,
            d1val1: q * self.d1val1,
            d1_array: array::from_fn(|i| q * self.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| q * self.d1val1_d1_array[i]),
        }
    }

    #[inline]
    fn combine_derivs(self, other: Self, val: f64, q0: f64, q1: f64) -> Self {
        Self {
            val,
            d1val1: q0 * self.d1val1 + q1 * other.d1val1,
            d1_array: array::from_fn(|i| {
                q0 * self.d1_array[i] + q1 * other.d1_array[i]
            }),
            d1val1_d1_array: array::from_fn(|i| {
                q0 * self.d1val1_d1_array[i] + q1 * other.d1val1_d1_array[i]
            }),
        }
    }

    /// `max_self` (`auto_diff/private/auto_diff_real_tdc_module.f90:1482-1494`,
    /// `#1148`, `#1176`).
    #[must_use]
    #[inline]
    pub fn max(self, other: Self) -> Self {
        let q0 = heaviside(self.val - other.val);
        let q1 = heaviside(-self.val + other.val);
        self.combine_derivs(other, f_max_mesa(self.val, other.val), q0, q1)
    }

    /// `max_self_real`
    /// (`auto_diff/private/auto_diff_real_tdc_module.f90:1496-1506`,
    /// `#1148`, `#1176`).
    #[must_use]
    #[inline]
    pub fn max_scalar(self, c: f64) -> Self {
        self.scale_derivs(heaviside(self.val - c), f_max_mesa(self.val, c))
    }

    /// `max_real_self(z, x)`
    /// (`auto_diff/private/auto_diff_real_tdc_module.f90:1508-1518`,
    /// `#1148`, `#1176`).
    #[must_use]
    #[inline]
    pub fn max_real_self(z: f64, x: Self) -> Self {
        x.scale_derivs(heaviside(x.val - z), f_max_mesa(x.val, z))
    }

    /// `min_self` (`auto_diff/private/auto_diff_real_tdc_module.f90:1548-1560`,
    /// `#1148`, `#1176`).
    ///
    /// Matches `libauto_diff.a`'s swapped `minsd dst=y%val, src=x%val`
    /// lowering (`f_min_mesa(other.val, self.val)`).
    #[must_use]
    #[inline]
    pub fn min(self, other: Self) -> Self {
        let q0 = heaviside(-self.val + other.val);
        let q1 = heaviside(self.val - other.val);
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
        self.scale_derivs(heaviside(-self.val + c), f_min_mesa(c, self.val))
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
        x.scale_derivs(heaviside(-x.val + z), f_min_mesa(z, x.val))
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

/// `powm1` of `math_lib`: the reciprocal.
#[inline]
fn powm1(x: f64) -> f64 {
    1.0 / x
}

impl<const N: usize> Add for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `add_self`.
    fn add(self, y: Self) -> Self {
        Self {
            val: self.val + y.val,
            d1val1: self.d1val1 + y.d1val1,
            d1_array: array::from_fn(|i| self.d1_array[i] + y.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                self.d1val1_d1_array[i] + y.d1val1_d1_array[i]
            }),
        }
    }
}

impl<const N: usize> Sub for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `sub_self`.
    fn sub(self, y: Self) -> Self {
        Self {
            val: self.val - y.val,
            d1val1: self.d1val1 - y.d1val1,
            d1_array: array::from_fn(|i| self.d1_array[i] - y.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                self.d1val1_d1_array[i] - y.d1val1_d1_array[i]
            }),
        }
    }
}

impl<const N: usize> Mul for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `mul_self`.
    fn mul(self, y: Self) -> Self {
        let x = self;
        Self {
            val: x.val * y.val,
            d1val1: x.d1val1 * y.val + x.val * y.d1val1,
            d1_array: array::from_fn(|i| {
                x.d1_array[i] * y.val + x.val * y.d1_array[i]
            }),
            d1val1_d1_array: array::from_fn(|i| {
                x.d1_array[i] * y.d1val1
                    + x.d1val1 * y.d1_array[i]
                    + x.d1val1_d1_array[i] * y.val
                    + x.val * y.d1val1_d1_array[i]
            }),
        }
    }
}

impl<const N: usize> Div for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `div_self`.
    fn div(self, y: Self) -> Self {
        let x = self;
        let q0 = pow2(y.val);
        let q1 = powm1(q0);
        let q2 = x.val * y.d1val1;
        let inv_y3 = powm1(pow3(y.val));
        Self {
            val: x.val * powm1(y.val),
            d1val1: q1 * (x.d1val1 * y.val - q2),
            d1_array: array::from_fn(|i| {
                q1 * (x.d1_array[i] * y.val - x.val * y.d1_array[i])
            }),
            d1val1_d1_array: array::from_fn(|i| {
                (2.0 * q2 * y.d1_array[i] + q0 * x.d1val1_d1_array[i]
                    - y.val
                        * (x.d1_array[i] * y.d1val1
                            + x.d1val1 * y.d1_array[i]
                            + x.val * y.d1val1_d1_array[i]))
                    * inv_y3
            }),
        }
    }
}

impl<const N: usize> Neg for AutoDiffRealTdc<N> {
    type Output = Self;

    /// `unary_minus_self`.
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d1val1: -self.d1val1,
            d1_array: array::from_fn(|i| -self.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| -self.d1val1_d1_array[i]),
        }
    }
}

impl<const N: usize> TurbScalar for AutoDiffRealTdc<N> {
    fn div_ad(self, rhs: Self) -> Self {
        self / rhs
    }

    /// `div_self_real` (`auto_diff/private/auto_diff_real_tdc_module.f90:1342-1352`).
    fn div_real(self, c: f64) -> Self {
        let q0 = powm1(c);
        Self {
            val: q0 * self.val,
            d1val1: q0 * self.d1val1,
            d1_array: array::from_fn(|i| q0 * self.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| q0 * self.d1val1_d1_array[i]),
        }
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
        let x_gammar = 2.0 * 3.0_f64.sqrt();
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
    fn abs(self) -> Self {
        let x = self;
        // `sgn` of `auto_diff/private/support_functions.f90:48-57`.
        let q0 = if x.val < 0.0 {
            -1.0
        } else if x.val == 0.0 {
            0.0
        } else {
            1.0
        };
        Self {
            val: x.val.abs(),
            d1val1: q0 * x.d1val1,
            d1_array: array::from_fn(|i| q0 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| q0 * x.d1val1_d1_array[i]),
        }
    }

    /// `sqrt_self`.
    fn sqrt(self) -> Self {
        let x = self;
        let q0 = x.val.sqrt();
        let q1 = 0.5 * powm1(q0);
        let inv = powm1(pow3(x.val.sqrt()));
        Self {
            val: q0,
            d1val1: q1 * x.d1val1,
            d1_array: array::from_fn(|i| q1 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                0.25 * (2.0 * x.d1val1_d1_array[i] * x.val
                    - x.d1_array[i] * x.d1val1)
                    * inv
            }),
        }
    }

    /// `exp_self`.
    fn exp(self) -> Self {
        let x = self;
        let q0 = exp(x.val);
        Self {
            val: q0,
            d1val1: q0 * x.d1val1,
            d1_array: array::from_fn(|i| q0 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                q0 * (x.d1_array[i] * x.d1val1 + x.d1val1_d1_array[i])
            }),
        }
    }

    /// `log_self`.
    fn log(self) -> Self {
        let x = self;
        let q0 = powm1(x.val);
        let inv = powm1(pow2(x.val));
        Self {
            val: log(x.val),
            d1val1: q0 * x.d1val1,
            d1_array: array::from_fn(|i| q0 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                // `auto_diff_real_tdc_module.f90:739`: GCC lowers `-a + b` as `subpd` (`b - a`).
                (x.d1val1_d1_array[i] * x.val - x.d1_array[i] * x.d1val1) * inv
            }),
        }
    }

    /// `pow_self_real`.
    fn powf(self, y: f64) -> Self {
        let x = self;
        let q0 = y * pow(x.val, y - 1.0);
        let tail = pow(x.val, -2.0 + y);
        Self {
            val: pow(x.val, y),
            d1val1: q0 * x.d1val1,
            d1_array: array::from_fn(|i| q0 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                let q1 = x.d1_array[i] * x.d1val1;
                y * (q1 * y - q1 + x.d1val1_d1_array[i] * x.val) * tail
            }),
        }
    }

    /// `pow2_self`.
    fn pow2(self) -> Self {
        let x = self;
        let q0 = 2.0 * x.val;
        Self {
            val: pow2(x.val),
            d1val1: q0 * x.d1val1,
            d1_array: array::from_fn(|i| q0 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                2.0 * x.d1_array[i] * x.d1val1 + q0 * x.d1val1_d1_array[i]
            }),
        }
    }

    /// `pow3_self`.
    fn pow3(self) -> Self {
        let x = self;
        let q0 = 3.0 * pow2(x.val);
        Self {
            val: pow3(x.val),
            d1val1: q0 * x.d1val1,
            d1_array: array::from_fn(|i| q0 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                3.0 * x.val
                    * (2.0 * x.d1_array[i] * x.d1val1
                        + x.d1val1_d1_array[i] * x.val)
            }),
        }
    }

    /// `pow4_self`.
    fn pow4(self) -> Self {
        let x = self;
        let q0 = 4.0 * pow3(x.val);
        let sq = pow2(x.val);
        Self {
            val: pow4(x.val),
            d1val1: q0 * x.d1val1,
            d1_array: array::from_fn(|i| q0 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                4.0 * (3.0 * x.d1_array[i] * x.d1val1
                    + x.d1val1_d1_array[i] * x.val)
                    * sq
            }),
        }
    }

    /// `tanh_self`.
    fn tanh(self) -> Self {
        let x = self;
        let q0 = tanh(x.val);
        let q1 = pow2(q0) - 1.0;
        let inv = powm1(pow2(cosh(x.val)));
        // `auto_diff_real_tdc_module.f90:927-929`: unary `-` regroups over `*`.
        Self {
            val: q0,
            d1val1: f_neg_bits(q1 * x.d1val1),
            d1_array: array::from_fn(|i| f_neg_bits(q1 * x.d1_array[i])),
            d1val1_d1_array: array::from_fn(|i| {
                f_neg_bits(
                    (2.0 * q0 * x.d1_array[i] * x.d1val1
                        - x.d1val1_d1_array[i])
                        * inv,
                )
            }),
        }
    }

    /// `tan_self`.
    fn tan(self) -> Self {
        let x = self;
        let q0 = tan(x.val);
        let q1 = pow2(q0) + 1.0;
        let inv = powm1(pow2(cos(x.val)));
        Self {
            val: q0,
            d1val1: q1 * x.d1val1,
            d1_array: array::from_fn(|i| q1 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                (2.0 * q0 * x.d1_array[i] * x.d1val1 + x.d1val1_d1_array[i])
                    * inv
            }),
        }
    }

    /// `atan_self`.
    fn atan(self) -> Self {
        let x = self;
        let q0 = pow2(x.val) + 1.0;
        let q1 = powm1(q0);
        let inv = powm1(pow2(q0));
        Self {
            val: atan(x.val),
            d1val1: q1 * x.d1val1,
            d1_array: array::from_fn(|i| q1 * x.d1_array[i]),
            d1val1_d1_array: array::from_fn(|i| {
                // `auto_diff_real_tdc_module.f90:970`: GCC lowers `-a + b` as `subpd` (`b - a`).
                (q0 * x.d1val1_d1_array[i]
                    - 2.0 * x.d1_array[i] * x.d1val1 * x.val)
                    * inv
            }),
        }
    }
}

#[cfg(test)]
#[path = "unit_tests/inline/tdc_dual.rs"]
mod tests;
