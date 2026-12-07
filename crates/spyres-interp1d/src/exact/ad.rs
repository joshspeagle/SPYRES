//! `type(auto_diff_real_2var_order1)` as a [`Real`] kind, for the
//! `_autodiff` files (`interp_1d_mp_autodiff.f90`,
//! `interp_1d_pm_autodiff.f90`, the `_autodiff` routines of
//! `interp_1d_misc.f90` and `interp_1d_lib.f90`).
//!
//! Those files are the `dp` routines with `real(dp)` replaced by the dual
//! type, `sign(1d0, x)` by the one-argument `sign(x)` (here
//! `DualOrder1::sign`, which has zero derivatives), and `dabs`/`min`/`max`
//! by the dual `abs`/`min`/`max`. The Fortran type overloads `+ - * /`
//! separately for dual-dual, dual-real and real-dual operands, with
//! different derivative arithmetic (for example `x*y` gives
//! `dx*y + dy*x`, while `x*2d0` gives `dx*2d0`), so a literal here carries
//! a `lit` flag that selects the real overload; [`Real::zero`] and every
//! stored value clear it.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use spyres_autodiff::DualOrder1;

use super::Real;

/// `auto_diff_real_2var_order1`.
pub type Dual = DualOrder1<2>;

/// A dual value, or a real literal operand (`lit`).
#[derive(Clone, Copy, Debug)]
pub struct Ad {
    /// The value and its two partial derivatives.
    pub d: Dual,
    /// `true` for an unassigned literal (`0.5d0`, `3`), which upstream
    /// combines through the dual-real overloads.
    lit: bool,
}

impl Ad {
    /// A stored dual (an `auto_diff_real_2var_order1` variable).
    #[must_use]
    pub fn new(d: Dual) -> Self {
        Self { d, lit: false }
    }
}

impl PartialEq for Ad {
    fn eq(&self, o: &Self) -> bool {
        self.d.val == o.d.val
    }
}
impl PartialOrd for Ad {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        self.d.val.partial_cmp(&o.d.val)
    }
}

macro_rules! binop {
    ($tr:ident, $f:ident, $op:tt) => {
        impl $tr for Ad {
            type Output = Ad;
            #[inline]
            fn $f(self, r: Ad) -> Ad {
                match (self.lit, r.lit) {
                    (true, true) => Ad { d: Dual::from(self.d.val $op r.d.val), lit: true },
                    (true, false) => Ad::new(self.d.val $op r.d),
                    (false, true) => Ad::new(self.d $op r.d.val),
                    (false, false) => Ad::new(self.d $op r.d),
                }
            }
        }
    };
}
binop!(Add, add, +);
binop!(Sub, sub, -);
binop!(Mul, mul, *);
binop!(Div, div, /);

impl Neg for Ad {
    type Output = Ad;
    #[inline]
    fn neg(self) -> Ad {
        if self.lit {
            Ad {
                d: Dual::from(-self.d.val),
                lit: true,
            }
        } else {
            Ad::new(-self.d)
        }
    }
}

impl Real for Ad {
    const IS_SINGLE: bool = false;
    const IS_AD: bool = true;
    #[inline]
    fn c(x: f64) -> Self {
        Ad {
            d: Dual::from(x),
            lit: true,
        }
    }
    #[inline]
    fn int(i: i32) -> Self {
        Ad {
            d: Dual::from(f64::from(i)),
            lit: true,
        }
    }
    #[inline]
    fn zero() -> Self {
        Ad::new(Dual::from(0.0))
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self.d.val
    }
    #[inline]
    fn sqrt(self) -> Self {
        Ad::new(self.d.sqrt())
    }
    #[inline]
    fn abs(self) -> Self {
        Ad::new(self.d.abs())
    }
    /// Upstream's one-argument `sign(x)`: the sign of the value with zero
    /// derivatives (not `sign(1d0, x)`).
    #[inline]
    fn sign1(self) -> Self {
        Ad::new(self.d.sign())
    }
    #[inline]
    fn min2(a: Self, b: Self) -> Self {
        Ad::new(a.d.min(b.d))
    }
    #[inline]
    fn max2(a: Self, b: Self) -> Self {
        Ad::new(a.d.max(b.d))
    }
}
