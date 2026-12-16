// SPDX-License-Identifier: GPL-3.0-or-later
//! Neumaier compensated summation in `real(qp)` (`accurate_real` and
//! `neumaier_sum` in `num/public/accurate_sum.f90`).
//!
//! Upstream uses this type where sums of quantities of very different size
//! must not lose the small terms, for example the mass bookkeeping in
//! `star/private/mass_utils.f90` and `star/private/eps_mdot.f90`. An
//! [`AccurateReal`] holds a running sum and a compensator, both `real(qp)`
//! ([`spyres_math::Quad`], `#1279`); its value is their sum.
//!
//! Each operator below is a line-for-line translation of the upstream
//! procedure named in its documentation, including the order in which the
//! two parts are folded in. Upstream's overloads take `real(qp)` scalars;
//! a `real(dp)` operand is converted with `Quad::from` at the call site, as
//! Fortran does on assignment.

use std::ops::{Add, Div, Mul, Sub};

use spyres_math::Quad;

/// `type accurate_real` (`num/public/accurate_sum.f90:13-21`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AccurateReal {
    /// Running sum.
    pub sum: Quad,
    /// Accumulated rounding error of the running sum.
    pub compensator: Quad,
}

/// One step of Neumaier's algorithm (`neumaier_sum`,
/// `num/public/accurate_sum.f90:80-95`).
#[inline]
pub fn neumaier_sum_qp(sum: &mut Quad, compensator: &mut Quad, summand: Quad) {
    // Upstream's left-to-right order adds the compensator before the error
    // term, which loses it when large terms cancel. Reproduced as written;
    // see deferred issue #314. GCC `accurate_sum.o` (`__accurate_sum_MOD_neumaier_sum`)
    // computes `(sum - provisional) + compensator + summand`.
    let provisional = *sum + summand;
    if sum.abs() >= summand.abs() {
        *compensator = ((*sum - provisional) + *compensator) + summand;
    } else {
        *compensator = ((summand - provisional) + *compensator) + *sum;
    }
    *sum = provisional;
}

#[inline]
fn neumaier_sub_qp(sum: &mut Quad, compensator: &mut Quad, neg_operand: Quad) {
    // Matches `gfortran -O2` lowering in `accurate_sum.o` (`sub_accurate_real*`):
    // `provisional = sum - x` directly without flipping `x`'s NaN sign bit first.
    let provisional = *sum - neg_operand;
    if sum.abs() >= neg_operand.abs() {
        *compensator = ((*sum - provisional) + *compensator) - neg_operand;
    } else {
        *compensator = ((-neg_operand - provisional) + *compensator) + *sum;
    }
    *sum = provisional;
}

impl AccurateReal {
    /// Zero sum and zero compensator.
    pub const ZERO: Self = Self {
        sum: Quad::ZERO,
        compensator: Quad::ZERO,
    };

    /// `value` (`accurate_sum.f90:63-69`): `sum + compensator`.
    #[inline]
    #[must_use]
    pub fn value(self) -> Quad {
        self.sum + self.compensator
    }

    /// `set_accurate_real_num` (`accurate_sum.f90`): assignment from a
    /// `real(qp)` number, with a zero compensator.
    #[inline]
    #[must_use]
    pub const fn from_quad(new: Quad) -> Self {
        Self {
            sum: new,
            compensator: Quad::ZERO,
        }
    }

    /// `sub_accurate_real_num_rev` (`accurate_sum.f90:275-283`): `op1 - self`
    /// for a `real(qp)` `op1`.
    #[inline]
    #[must_use]
    pub fn rsub(self, op1: Quad) -> Self {
        // `accurate_sum.o` (`__accurate_sum_MOD_sub_accurate_real_num_rev`):
        // `>=` branch computes `(op1 - provisional) - self.compensator - self.sum`;
        // `<` branch computes `(-self.sum - provisional) - self.compensator + op1`.
        let provisional = op1 - self.sum;
        let compensator = if op1.abs() >= self.sum.abs() {
            ((op1 - provisional) - self.compensator) - self.sum
        } else {
            ((-self.sum - provisional) - self.compensator) + op1
        };
        Self {
            sum: provisional,
            compensator,
        }
    }

    /// `div_real_acc` (`accurate_sum.f90:149-156`): `op1 / self` for a
    /// `real(qp)` `op1`; the result has a zero compensator.
    #[inline]
    #[must_use]
    pub fn rdiv(self, op1: Quad) -> Self {
        Self::from_quad(op1 / self.value())
    }

    /// `acc_less_than_num` (`accurate_sum.f90`): `self%value() < num`.
    #[inline]
    #[must_use]
    pub fn lt(self, num: Quad) -> bool {
        self.value() < num
    }

    /// `acc_greater_than_num` (`accurate_sum.f90`): `self%value() > num`.
    #[inline]
    #[must_use]
    pub fn gt(self, num: Quad) -> bool {
        self.value() > num
    }
}

impl From<Quad> for AccurateReal {
    #[inline]
    fn from(new: Quad) -> Self {
        Self::from_quad(new)
    }
}

/// `add_accurate_real`: fold in `op2%sum`, then `op2%compensator`.
impl Add for AccurateReal {
    type Output = Self;
    #[inline]
    fn add(self, op2: Self) -> Self {
        let mut ret = self;
        neumaier_sum_qp(&mut ret.sum, &mut ret.compensator, op2.sum);
        neumaier_sum_qp(&mut ret.sum, &mut ret.compensator, op2.compensator);
        ret
    }
}

/// `add_accurate_real_num`; `add_accurate_real_num_rev` (number first) gives
/// the same result, since it also starts from the `accurate_real` operand.
impl Add<Quad> for AccurateReal {
    type Output = Self;
    #[inline]
    fn add(self, op2: Quad) -> Self {
        let mut ret = self;
        neumaier_sum_qp(&mut ret.sum, &mut ret.compensator, op2);
        ret
    }
}

/// `sub_accurate_real`: `provisional = self.sum - op2.sum`, then `- op2.compensator` (`accurate_sum.f90:254-263`).
impl Sub for AccurateReal {
    type Output = Self;
    #[inline]
    fn sub(self, op2: Self) -> Self {
        let mut ret = self;
        neumaier_sub_qp(&mut ret.sum, &mut ret.compensator, op2.sum);
        neumaier_sub_qp(&mut ret.sum, &mut ret.compensator, op2.compensator);
        ret
    }
}

/// `sub_accurate_real_num` (`accurate_sum.f90:265-273`).
impl Sub<Quad> for AccurateReal {
    type Output = Self;
    #[inline]
    fn sub(self, op2: Quad) -> Self {
        let mut ret = self;
        neumaier_sub_qp(&mut ret.sum, &mut ret.compensator, op2);
        ret
    }
}

/// `mult_acc_acc` (`accurate_sum.f90:100-110`).
impl Mul for AccurateReal {
    type Output = Self;
    #[inline]
    fn mul(self, op2: Self) -> Self {
        let mut ret = Self {
            sum: self.sum * op2.sum,
            compensator: self.compensator * op2.sum,
        };
        neumaier_sum_qp(
            &mut ret.sum,
            &mut ret.compensator,
            self.sum * op2.compensator,
        );
        neumaier_sum_qp(
            &mut ret.sum,
            &mut ret.compensator,
            self.compensator * op2.compensator,
        );
        ret
    }
}

/// `mult_acc_real`; `mult_real_acc` (number first) multiplies the same two
/// parts by the same number.
impl Mul<Quad> for AccurateReal {
    type Output = Self;
    #[inline]
    fn mul(self, op2: Quad) -> Self {
        Self {
            sum: self.sum * op2,
            compensator: self.compensator * op2,
        }
    }
}

/// `div_acc_acc`: the quotient of the two values, with a zero compensator.
impl Div for AccurateReal {
    type Output = Self;
    #[inline]
    fn div(self, op2: Self) -> Self {
        Self::from_quad(self.value() / op2.value())
    }
}

/// `div_acc_real`: both parts divided by the number.
impl Div<Quad> for AccurateReal {
    type Output = Self;
    #[inline]
    fn div(self, op2: Quad) -> Self {
        Self {
            sum: self.sum / op2,
            compensator: self.compensator / op2,
        }
    }
}

/// `mult_real_acc` (`accurate_sum.f90:121-128`): `op1 * op2` for a
/// `real(qp)` `op1`.
#[inline]
#[must_use]
pub fn mult_real_acc(op1: Quad, op2: AccurateReal) -> AccurateReal {
    AccurateReal {
        sum: op2.sum * op1,
        compensator: op2.compensator * op1,
    }
}

/// `set_num_accurate_real` (`accurate_sum.f90:166-170`): `this = new%value()`.
#[inline]
#[must_use]
pub fn set_num_accurate_real(new: AccurateReal) -> Quad {
    new.value()
}

/// `num_less_than_acc` (`accurate_sum.f90:190-198`): `num < acc%value()`.
#[inline]
#[must_use]
pub fn num_less_than_acc(num: Quad, acc: AccurateReal) -> bool {
    num < acc.value()
}

/// `num_greater_than_acc` (`accurate_sum.f90:211-219`): `num > acc%value()`.
#[inline]
#[must_use]
pub fn num_greater_than_acc(num: Quad, acc: AccurateReal) -> bool {
    num > acc.value()
}

/// `add_accurate_real_num_rev` (`accurate_sum.f90:243-251`): `op1 + op2`
/// for a `real(qp)` `op1`; the sum starts from the `accurate_real` operand.
#[inline]
#[must_use]
pub fn add_accurate_real_num_rev(op1: Quad, op2: AccurateReal) -> AccurateReal {
    let mut ret = op2;
    neumaier_sum_qp(&mut ret.sum, &mut ret.compensator, op1);
    ret
}
