// SPDX-License-Identifier: GPL-3.0-or-later
//! Neumaier compensated arithmetic on `auto_diff_real_star_order1`
//! (`num/public/accurate_sum_auto_diff_star_order1.f90`).
//!
//! Each function is a line-for-line translation of the upstream procedure
//! named in its documentation; operator overloads carry the upstream
//! procedure name in their documentation. The dual number is
//! `AutoDiffRealStarOrder1`; `real(dp)` is `f64`.

use std::ops::{Add, Div, Mul, Sub};

use spyres_autodiff::AutoDiffRealStarOrder1 as Adr;

/// `type accurate_auto_diff_real_star_order1` (`:13-21`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AccurateAdr {
    /// Running sum.
    pub sum: Adr,
    /// Accumulated rounding error of the running sum.
    pub compensator: Adr,
}

/// `neumaier_sum` (`:83-98`): one step of Neumaier's algorithm.
#[inline]
pub fn neumaier_sum(sum: &mut Adr, compensator: &mut Adr, summand: Adr) {
    let provisional = *sum + summand;
    if sum.abs() >= summand.abs() {
        *compensator = *compensator + (*sum - provisional) + summand;
    } else {
        *compensator = *compensator + (summand - provisional) + *sum;
    }
    *sum = provisional;
}

impl AccurateAdr {
    /// `value` (`:70-76`): `sum + compensator`.
    #[inline]
    #[must_use]
    pub fn value(self) -> Adr {
        self.sum + self.compensator
    }

    /// `set_acc_adr` (`:199-204`): assignment from a dual number.
    #[inline]
    #[must_use]
    pub fn set_acc_adr(new: Adr) -> Self {
        Self {
            sum: new,
            compensator: Adr::constant(0.0),
        }
    }

    /// `set_adr_acc` (`:206-210`): `this = new%value()`.
    #[inline]
    #[must_use]
    pub fn set_adr_acc(new: Self) -> Adr {
        new.value()
    }

    /// `set_acc_acc` (`:212-217`).
    #[inline]
    #[must_use]
    pub fn set_acc_acc(new: Self) -> Self {
        Self {
            sum: new.sum,
            compensator: new.compensator,
        }
    }

    /// `acc_less_than_adr` (`:220-228`).
    #[inline]
    #[must_use]
    pub fn acc_less_than_adr(self, num: Adr) -> bool {
        self.value() < num
    }

    /// `acc_greater_than_adr` (`:241-249`).
    #[inline]
    #[must_use]
    pub fn acc_greater_than_adr(self, num: Adr) -> bool {
        self.value() > num
    }

    /// `sub_adr_acc` (`:315-323`): `op1 - self`.
    #[inline]
    #[must_use]
    pub fn sub_adr_acc(self, op1: Adr) -> Self {
        let mut ret = Self {
            sum: op1,
            compensator: -self.compensator,
        };
        neumaier_sum(&mut ret.sum, &mut ret.compensator, -self.sum);
        ret
    }

    /// `div_adr_acc` (`:171-178`): `op1 / self`.
    #[inline]
    #[must_use]
    pub fn div_adr_acc(self, op1: Adr) -> Self {
        Self {
            sum: op1 / self.value(),
            compensator: Adr::constant(0.0),
        }
    }

    /// `div_rdp_acc` (`:189-196`): `op1 / self` for `real(dp)` `op1`.
    ///
    /// Upstream `auto_diff/private/auto_diff_real_star_order1_module.f90:1092`
    /// writes `-x%d1Array(1:33)*z*powm1(pow2(x%val))`, which GCC evaluates as
    /// `-(dx * z * powm1(pow2(x%val)))` (`xorpd` after multiplication).
    #[inline]
    #[must_use]
    pub fn div_rdp_acc(self, op1: f64) -> Self {
        let x = self.value();
        let inv_x2 = spyres_math::powm1(spyres_math::pow2(x.val));
        let mut d1 = [0.0; 33];
        for (slot, &dx) in d1.iter_mut().zip(&x.d1) {
            *slot = spyres_autodiff::f_neg_bits(spyres_math::f_mul_mesa(
                spyres_math::f_mul_mesa(dx, op1),
                inv_x2,
            ));
        }
        Self {
            sum: Adr::new(
                spyres_math::f_mul_mesa(op1, spyres_math::powm1(x.val)),
                d1,
            ),
            compensator: Adr::constant(0.0),
        }
    }

    /// `mult_adr_acc` (`:125-132`): `op1 * self`.
    #[inline]
    #[must_use]
    pub fn mult_adr_acc(self, op1: Adr) -> Self {
        Self {
            sum: self.sum * op1,
            compensator: self.compensator * op1,
        }
    }

    /// `mult_rdp_acc` (`:143-150`): `op1 * self` for `real(dp)` `op1`.
    #[inline]
    #[must_use]
    pub fn mult_rdp_acc(self, op1: f64) -> Self {
        Self {
            sum: self.sum * op1,
            compensator: self.compensator * op1,
        }
    }

    /// `mult_acc_rdp` (`:134-141`). Upstream ignores `op2` and multiplies
    /// by `op1` itself (`ret%sum = op1%sum*op1`, which resolves to
    /// `mult_adr_acc(op1%sum, op1)` and the `set_adr_acc` assignment);
    /// reproduced as written. The `real(dp)` argument is unused.
    #[inline]
    #[must_use]
    // Deferred bug #1366: upstream multiplies by op1 itself, not op2.
    pub fn mult_acc_rdp(self, _op2: f64) -> Self {
        Self {
            sum: self.mult_adr_acc(self.sum).value(),
            compensator: self.mult_adr_acc(self.compensator).value(),
        }
    }

    /// `num_less_than_acc` (`:230-238`): `num < self%value()`.
    #[inline]
    #[must_use]
    pub fn num_less_than_acc(self, num: Adr) -> bool {
        num < self.value()
    }

    /// `num_greater_than_acc` (`:251-259`): `num > self%value()`.
    #[inline]
    #[must_use]
    pub fn num_greater_than_acc(self, num: Adr) -> bool {
        num > self.value()
    }

    /// `add_adr_acc` (`:283-291`): `op1 + self`.
    #[inline]
    #[must_use]
    pub fn add_adr_acc(self, op1: Adr) -> Self {
        let mut ret = self;
        neumaier_sum(&mut ret.sum, &mut ret.compensator, op1);
        ret
    }
}

/// `add_acc_acc` (`:262-271`).
impl Add for AccurateAdr {
    type Output = Self;
    #[inline]
    fn add(self, op2: Self) -> Self {
        let mut ret = self;
        neumaier_sum(&mut ret.sum, &mut ret.compensator, op2.sum);
        neumaier_sum(&mut ret.sum, &mut ret.compensator, op2.compensator);
        ret
    }
}

/// `add_acc_adr` (`:273-281`).
impl Add<Adr> for AccurateAdr {
    type Output = Self;
    #[inline]
    fn add(self, op2: Adr) -> Self {
        let mut ret = self;
        neumaier_sum(&mut ret.sum, &mut ret.compensator, op2);
        ret
    }
}

/// `sub_acc_acc` (`:294-303`).
impl Sub for AccurateAdr {
    type Output = Self;
    #[inline]
    fn sub(self, op2: Self) -> Self {
        let mut ret = self;
        neumaier_sum(&mut ret.sum, &mut ret.compensator, -op2.sum);
        neumaier_sum(&mut ret.sum, &mut ret.compensator, -op2.compensator);
        ret
    }
}

/// `sub_acc_adr` (`:305-313`).
impl Sub<Adr> for AccurateAdr {
    type Output = Self;
    #[inline]
    fn sub(self, op2: Adr) -> Self {
        let mut ret = self;
        neumaier_sum(&mut ret.sum, &mut ret.compensator, -op2);
        ret
    }
}

/// `mult_acc_acc` (`:104-114`).
impl Mul for AccurateAdr {
    type Output = Self;
    #[inline]
    fn mul(self, op2: Self) -> Self {
        let mut ret = Self {
            sum: self.sum * op2.sum,
            compensator: self.compensator * op2.sum,
        };
        neumaier_sum(
            &mut ret.sum,
            &mut ret.compensator,
            self.sum * op2.compensator,
        );
        neumaier_sum(
            &mut ret.sum,
            &mut ret.compensator,
            self.compensator * op2.compensator,
        );
        ret
    }
}

/// `mult_acc_adr` (`:116-123`).
impl Mul<Adr> for AccurateAdr {
    type Output = Self;
    #[inline]
    fn mul(self, op2: Adr) -> Self {
        self.mult_adr_acc(op2)
    }
}

/// `div_acc_acc` (`:153-160`).
impl Div for AccurateAdr {
    type Output = Self;
    #[inline]
    fn div(self, op2: Self) -> Self {
        Self {
            sum: self.value() / op2.value(),
            compensator: Adr::constant(0.0),
        }
    }
}

/// `div_acc_adr` (`:162-169`).
impl Div<Adr> for AccurateAdr {
    type Output = Self;
    #[inline]
    fn div(self, op2: Adr) -> Self {
        Self {
            sum: self.sum / op2,
            compensator: self.compensator / op2,
        }
    }
}

/// `div_acc_rdp` (`:180-187`).
impl Div<f64> for AccurateAdr {
    type Output = Self;
    #[inline]
    fn div(self, op2: f64) -> Self {
        Self {
            sum: self.sum / op2,
            compensator: self.compensator / op2,
        }
    }
}

/// `mult_acc_rdp` as an operator (`:134-141`), with upstream's use of `op1`
/// in place of `op2`; see [`AccurateAdr::mult_acc_rdp`].
impl Mul<f64> for AccurateAdr {
    type Output = Self;
    #[inline]
    fn mul(self, op2: f64) -> Self {
        self.mult_acc_rdp(op2)
    }
}
