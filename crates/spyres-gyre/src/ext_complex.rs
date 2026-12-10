// SPDX-License-Identifier: GPL-3.0-only
//! Extended-exponent complex numbers: GYRE `ext_complex_m`
//! (`gyre/gyre/src/ext/ext_complex_m.fypp`).
//!
//! An [`ExtC`] holds a complex fraction `f` (the larger-exponent component
//! normalised by `frexp`, the other scaled to the same exponent) and an
//! integer exponent `e`. The operations follow upstream's order, including
//! one asymmetry: `op_plus_cx_cx_` adds the exponent shift directly
//! (`cx%e = cx%e + e`) instead of calling `scale`, so a sum that cancels to
//! zero keeps a non-zero exponent, while `op_minus_cx_cx_` calls `scale`
//! and resets it.

use crate::crmath::{abs_c, exp_c, sqrt_c};
use crate::ext_real::{exponent, fraction, ExtR, MINEXPONENT, RADIX_RD};
use crate::fcomplex::Cplx;
use crate::powi::powi_var;
use spyres_math::{f_add_mesa, f_mul_mesa, f_sub_mesa};

/// `DIGITS(0._RD)`.
const DIGITS: i32 = 53;

/// `f*p` with the real `p` widened to `(p, 0)`, in the operand order of
/// `ext_complex_m.o` `cmplx_` (`mulsd`/`subsd`/`addsd` destinations first).
fn widen_mul(f: Cplx, p: f64) -> Cplx {
    let re_0 = f_mul_mesa(f.re, 0.0);
    let im_0 = f_mul_mesa(f.im, 0.0);
    Cplx::new(
        f_sub_mesa(f_mul_mesa(f.re, p), im_0),
        f_add_mesa(f_mul_mesa(f.im, p), re_0),
    )
}

/// GYRE `ext_ct`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtC {
    /// Fractional part.
    pub f: Cplx,
    /// Exponent.
    pub e: i32,
}

/// `split_` (`ext_complex_m.fypp:860-919`).
#[must_use]
pub fn split(c: Cplx) -> (Cplx, i32) {
    let c_r = c.re;
    let c_i = c.im;
    let mut f_r = fraction(c_r);
    let mut f_i = fraction(c_i);
    if f_r == 0.0 && f_i == 0.0 {
        return (Cplx::new(0.0, 0.0), 0);
    }
    let e_r = exponent(c_r);
    let e_i = exponent(c_i);
    // MAXVAL([e_r, e_i], MASK=[f_r, f_i] /= 0)
    let e_ref = match (f_r != 0.0, f_i != 0.0) {
        (true, true) => e_r.max(e_i),
        (true, false) => e_r,
        _ => e_i,
    };
    if f_r != 0.0 {
        // Two's-complement difference, as `ext_complex_m.o` `split_`
        // computes it (`sub` then `cmp $-1021`), so an Inf/NaN partner
        // (EXPONENT = HUGE) wraps instead of trapping.
        if e_r.wrapping_sub(e_ref) < MINEXPONENT {
            f_r = 0.0;
        } else {
            f_r *= powi_var(RADIX_RD, e_r.wrapping_sub(e_ref));
        }
    }
    if f_i != 0.0 {
        // Two's-complement difference, as `ext_complex_m.o` `split_`
        // computes it (`sub` then `cmp $-1021`), so an Inf/NaN partner
        // (EXPONENT = HUGE) wraps instead of trapping.
        if e_i.wrapping_sub(e_ref) < MINEXPONENT {
            f_i = 0.0;
        } else {
            f_i *= powi_var(RADIX_RD, e_i.wrapping_sub(e_ref));
        }
    }
    (Cplx::new(f_r, f_i), e_ref)
}

impl ExtC {
    /// Structure constructor `ext_ct(f, e)` (no normalisation).
    #[must_use]
    #[inline]
    pub const fn raw(f: Cplx, e: i32) -> Self {
        Self { f, e }
    }

    /// `ext_ct(c)` (`ext_ct_c_`).
    #[must_use]
    #[inline]
    pub fn from_cplx(c: Cplx) -> Self {
        let (f, e) = split(c);
        Self { f, e }
    }

    /// `ext_ct(r)` (`ext_ct_r_`: `split_(CMPLX(r, KIND=RD))`).
    #[must_use]
    #[inline]
    pub fn from_real(r: f64) -> Self {
        Self::from_cplx(Cplx::from_real(r))
    }

    /// `ext_ct(r, i)` (`ext_ct_r_i_`).
    #[must_use]
    #[inline]
    pub fn from_parts(r: f64, i: f64) -> Self {
        Self::from_cplx(Cplx::new(r, i))
    }

    /// `ext_ct(rx)` (`ext_ct_rx_`).
    #[must_use]
    pub fn from_extr(rx: ExtR) -> Self {
        Self::from_cplx(Cplx::from_real(rx.f)).scale(rx.e)
    }

    /// `ext_ct(rx, ix)` (`ext_ct_rx_ix_`: `ext_ct(rx) + ext_ct(0,1)*ext_ct(ix)`).
    #[must_use]
    pub fn from_extr_parts(rx: ExtR, ix: ExtR) -> Self {
        Self::from_extr(rx)
            .plus(Self::from_parts(0.0, 1.0).times(Self::from_extr(ix)))
    }

    /// `scale(cx, de)` (`scale_`): exponent shift; a zero fraction resets
    /// the exponent to 0, while nonzero fractions wrap two's-complement
    /// integer addition (`ext_complex_m.fypp:836-856`, `#1175`,
    /// `#1148`).
    #[must_use]
    #[inline]
    pub fn scale(self, de: i32) -> Self {
        if self.f.is_zero() {
            Self { f: self.f, e: 0 }
        } else {
            Self {
                f: self.f,
                // Reference-build signed-overflow emulation (`#1148`).
                e: self.e.wrapping_add(de),
            }
        }
    }

    /// `cmplx(cx)` (`cmplx_`, `ext_complex_m.fypp` `cmplx_`).
    ///
    /// `cx%f*RADIX_RD**e` widens the real factor to `(p, 0)`. The operand
    /// order of every SSE instruction follows `ext_complex_m.o`
    /// `__ext_complex_m_MOD_cmplx_` (+0x7e8..+0x8c4): `re = f_r*p - f_i*0`,
    /// `im = f_i*p + f_r*0`, so a NaN produced by `Inf*0` keeps the
    /// object's NaN sign (`f_add_mesa` and friends select it explicitly).
    #[must_use]
    pub fn to_cplx(self) -> Cplx {
        if self.f.is_zero() {
            Cplx::new(0.0, 0.0)
        } else if self.e >= MINEXPONENT {
            widen_mul(self.f, powi_var(RADIX_RD, self.e))
        } else {
            widen_mul(
                widen_mul(
                    self.f,
                    powi_var(
                        RADIX_RD,
                        (self.e.wrapping_sub(MINEXPONENT)).max(-DIGITS - 1),
                    ),
                ),
                powi_var(RADIX_RD, MINEXPONENT),
            )
        }
    }

    /// `real(cx)` (`real_`: `REAL(cmplx(cx))`).
    #[must_use]
    pub fn to_real(self) -> f64 {
        self.to_cplx().re
    }

    /// `ext_rt(cx)` (`ext_rt_cx_`).
    #[must_use]
    pub fn to_extr(self) -> ExtR {
        ExtR::from_real(self.f.re).scale(self.e)
    }

    /// `real_part(cx)`.
    #[must_use]
    pub fn real_part(self) -> ExtR {
        ExtR::from_real(self.f.re).scale(self.e)
    }

    /// `imag_part(cx)`.
    #[must_use]
    pub fn imag_part(self) -> ExtR {
        ExtR::from_real(self.f.im).scale(self.e)
    }

    /// `valid(cx)` (`valid_`: tests the real part of the fraction only).
    #[must_use]
    pub fn valid(self) -> bool {
        self.f.re.abs() >= powi_var(RADIX_RD, -1) && self.f.re.abs() < 1.0
    }

    /// `conjg(cx)`.
    #[must_use]
    pub fn conj(self) -> Self {
        Self {
            f: self.f.conj(),
            e: self.e,
        }
    }

    /// Unary minus (`op_minus_cx_`).
    #[must_use]
    pub fn negate(self) -> Self {
        Self {
            f: -self.f,
            e: self.e,
        }
    }

    /// `this + that` (`op_plus_cx_cx_`; exponent shift added without `scale`).
    #[must_use]
    pub fn plus(self, that: Self) -> Self {
        if self.f.is_zero() {
            that
        } else if that.f.is_zero() {
            self
        } else {
            let (f, e) = if self.e > that.e {
                (
                    self.f
                        + Self::raw(that.f, that.e.wrapping_sub(self.e))
                            .to_cplx(),
                    self.e,
                )
            } else {
                (
                    Self::raw(self.f, self.e.wrapping_sub(that.e)).to_cplx()
                        + that.f,
                    that.e,
                )
            };
            let (sf, se) = split(f);
            Self {
                f: sf,
                e: se.wrapping_add(e),
            }
        }
    }

    /// `this - that` (`op_minus_cx_cx_`).
    #[must_use]
    pub fn minus(self, that: Self) -> Self {
        if self.f.is_zero() {
            Self {
                f: -that.f,
                e: that.e,
            }
        } else if that.f.is_zero() {
            self
        } else {
            let (f, e) = if self.e > that.e {
                (
                    self.f
                        - Self::raw(that.f, that.e.wrapping_sub(self.e))
                            .to_cplx(),
                    self.e,
                )
            } else {
                (
                    Self::raw(self.f, self.e.wrapping_sub(that.e)).to_cplx()
                        - that.f,
                    that.e,
                )
            };
            Self::from_cplx(f).scale(e)
        }
    }

    /// `this * that` (`op_times_cx_cx_`).
    #[must_use]
    pub fn times(self, that: Self) -> Self {
        if self.f.is_zero() || that.f.is_zero() {
            Self::from_real(0.0)
        } else {
            Self::from_cplx(self.f * that.f).scale(self.e.wrapping_add(that.e))
        }
    }

    /// `this / that` (`op_divide_cx_cx_`).
    #[must_use]
    pub fn divide(self, that: Self) -> Self {
        if self.f.is_zero() && !that.f.is_zero() {
            Self::from_real(0.0)
        } else {
            Self::from_cplx(self.f / that.f).scale(self.e.wrapping_sub(that.e))
        }
    }

    /// `this == that` (`op_eq_cx_cx_`).
    #[must_use]
    pub fn ext_eq(self, that: Self) -> bool {
        self.e == that.e && self.f.feq(that.f)
    }

    /// `abs(cx)` (`abs_`: `scale(ext_rt(abs(f)), e)`).
    #[must_use]
    pub fn abs(self) -> ExtR {
        ExtR::from_real(abs_c(self.f)).scale(self.e)
    }

    /// `exp(cx)` (`exp_`).
    #[must_use]
    pub fn exp(self) -> Self {
        let exp_ex = self.to_extr().exp();
        let phase = exp_c(Cplx::new(0.0, 1.0).mul_real(self.to_cplx().im));
        Self {
            f: Cplx::real_mul(exp_ex.f, phase),
            e: exp_ex.e,
        }
    }

    /// `sqrt(cx)` (`sqrt_`).
    #[must_use]
    pub fn sqrt(self) -> Self {
        let s = Self::from_cplx(sqrt_c(self.f));
        if self.e % 2 == 0 {
            s.scale(self.e / 2)
        } else {
            s.scale(self.e.wrapping_sub(1) / 2)
                .times(Self::from_real(2.0_f64.sqrt()))
        }
    }
    /// `this /= that` (`op_neq_cx_cx_`: `.NOT. this == that`).
    #[must_use]
    pub fn neq(self, that: Self) -> bool {
        !self.ext_eq(that)
    }

    /// `fraction(cx)` (`fraction_`, `ext_complex_m.fypp:802-815`).
    #[must_use]
    pub fn fraction(self) -> Cplx {
        self.f
    }

    /// `exponent(cx)` (`exponent_`, `ext_complex_m.fypp:819-832`).
    #[must_use]
    pub fn exponent(self) -> i32 {
        self.e
    }

    /// `this + ext_ct(that)` (`op_plus_cx_rx_`).
    #[must_use]
    pub fn plus_rx(self, that: ExtR) -> Self {
        self.plus(Self::from_extr(that))
    }

    /// `this - ext_ct(that)` (`op_minus_cx_rx_`).
    #[must_use]
    pub fn minus_rx(self, that: ExtR) -> Self {
        self.minus(Self::from_extr(that))
    }

    /// `this * ext_ct(that)` (`op_times_cx_rx_`).
    #[must_use]
    pub fn times_rx(self, that: ExtR) -> Self {
        self.times(Self::from_extr(that))
    }

    /// `this / ext_ct(that)` (`op_divide_cx_rx_`).
    #[must_use]
    pub fn divide_rx(self, that: ExtR) -> Self {
        self.divide(Self::from_extr(that))
    }

    /// `this == ext_ct(that)` (`op_eq_cx_rx_`).
    #[must_use]
    pub fn eq_rx(self, that: ExtR) -> bool {
        self.ext_eq(Self::from_extr(that))
    }

    /// `this /= ext_ct(that)` (`op_neq_cx_rx_`).
    #[must_use]
    pub fn neq_rx(self, that: ExtR) -> bool {
        self.neq(Self::from_extr(that))
    }

    /// `this + ext_ct(that)` (`op_plus_cx_c_`).
    #[must_use]
    pub fn plus_c(self, that: Cplx) -> Self {
        self.plus(Self::from_cplx(that))
    }

    /// `this - ext_ct(that)` (`op_minus_cx_c_`).
    #[must_use]
    pub fn minus_c(self, that: Cplx) -> Self {
        self.minus(Self::from_cplx(that))
    }

    /// `this * ext_ct(that)` (`op_times_cx_c_`).
    #[must_use]
    pub fn times_c(self, that: Cplx) -> Self {
        self.times(Self::from_cplx(that))
    }

    /// `this / ext_ct(that)` (`op_divide_cx_c_`).
    #[must_use]
    pub fn divide_c(self, that: Cplx) -> Self {
        self.divide(Self::from_cplx(that))
    }

    /// `this == ext_ct(that)` (`op_eq_cx_c_`).
    #[must_use]
    pub fn eq_c(self, that: Cplx) -> bool {
        self.ext_eq(Self::from_cplx(that))
    }

    /// `this /= ext_ct(that)` (`op_neq_cx_c_`).
    #[must_use]
    pub fn neq_c(self, that: Cplx) -> bool {
        self.neq(Self::from_cplx(that))
    }

    /// `this + ext_ct(that)` (`op_plus_cx_r_`).
    #[must_use]
    pub fn plus_r(self, that: f64) -> Self {
        self.plus(Self::from_real(that))
    }

    /// `this - ext_ct(that)` (`op_minus_cx_r_`).
    #[must_use]
    pub fn minus_r(self, that: f64) -> Self {
        self.minus(Self::from_real(that))
    }

    /// `this * ext_ct(that)` (`op_times_cx_r_`).
    #[must_use]
    pub fn times_r(self, that: f64) -> Self {
        self.times(Self::from_real(that))
    }

    /// `this / ext_ct(that)` (`op_divide_cx_r_`).
    #[must_use]
    pub fn divide_r(self, that: f64) -> Self {
        self.divide(Self::from_real(that))
    }

    /// `this == ext_ct(that)` (`op_eq_cx_r_`).
    #[must_use]
    pub fn eq_r(self, that: f64) -> bool {
        self.ext_eq(Self::from_real(that))
    }

    /// `this /= ext_ct(that)` (`op_neq_cx_r_`).
    #[must_use]
    pub fn neq_r(self, that: f64) -> bool {
        self.neq(Self::from_real(that))
    }

    /// `ext_ct(this) + that` (`op_plus_rx_cx_`).
    #[must_use]
    pub fn rx_plus(this: ExtR, that: Self) -> Self {
        Self::from_extr(this).plus(that)
    }

    /// `ext_ct(this) - that` (`op_minus_rx_cx_`).
    #[must_use]
    pub fn rx_minus(this: ExtR, that: Self) -> Self {
        Self::from_extr(this).minus(that)
    }

    /// `ext_ct(this) * that` (`op_times_rx_cx_`).
    #[must_use]
    pub fn rx_times(this: ExtR, that: Self) -> Self {
        Self::from_extr(this).times(that)
    }

    /// `ext_ct(this) / that` (`op_divide_rx_cx_`).
    #[must_use]
    pub fn rx_divide(this: ExtR, that: Self) -> Self {
        Self::from_extr(this).divide(that)
    }

    /// `ext_ct(this) == that` (`op_eq_rx_cx_`).
    #[must_use]
    pub fn rx_eq(this: ExtR, that: Self) -> bool {
        Self::from_extr(this).ext_eq(that)
    }

    /// `ext_ct(this) /= that` (`op_neq_rx_cx_`).
    #[must_use]
    pub fn rx_neq(this: ExtR, that: Self) -> bool {
        Self::from_extr(this).neq(that)
    }

    /// `ext_ct(this) + that` (`op_plus_c_cx_`).
    #[must_use]
    pub fn c_plus(this: Cplx, that: Self) -> Self {
        Self::from_cplx(this).plus(that)
    }

    /// `ext_ct(this) - that` (`op_minus_c_cx_`).
    #[must_use]
    pub fn c_minus(this: Cplx, that: Self) -> Self {
        Self::from_cplx(this).minus(that)
    }

    /// `ext_ct(this) * that` (`op_times_c_cx_`).
    #[must_use]
    pub fn c_times(this: Cplx, that: Self) -> Self {
        Self::from_cplx(this).times(that)
    }

    /// `ext_ct(this) / that` (`op_divide_c_cx_`).
    #[must_use]
    pub fn c_divide(this: Cplx, that: Self) -> Self {
        Self::from_cplx(this).divide(that)
    }

    /// `ext_ct(this) == that` (`op_eq_c_cx_`).
    #[must_use]
    pub fn c_eq(this: Cplx, that: Self) -> bool {
        Self::from_cplx(this).ext_eq(that)
    }

    /// `ext_ct(this) /= that` (`op_neq_c_cx_`).
    #[must_use]
    pub fn c_neq(this: Cplx, that: Self) -> bool {
        Self::from_cplx(this).neq(that)
    }

    /// `ext_ct(this) + that` (`op_plus_r_cx_`).
    #[must_use]
    pub fn r_plus(this: f64, that: Self) -> Self {
        Self::from_real(this).plus(that)
    }

    /// `ext_ct(this) - that` (`op_minus_r_cx_`).
    #[must_use]
    pub fn r_minus(this: f64, that: Self) -> Self {
        Self::from_real(this).minus(that)
    }

    /// `ext_ct(this) * that` (`op_times_r_cx_`).
    #[must_use]
    pub fn r_times(this: f64, that: Self) -> Self {
        Self::from_real(this).times(that)
    }

    /// `ext_ct(this) / that` (`op_divide_r_cx_`).
    #[must_use]
    pub fn r_divide(this: f64, that: Self) -> Self {
        Self::from_real(this).divide(that)
    }

    /// `ext_ct(this) == that` (`op_eq_r_cx_`).
    #[must_use]
    pub fn r_eq(this: f64, that: Self) -> bool {
        Self::from_real(this).ext_eq(that)
    }

    /// `ext_ct(this) /= that` (`op_neq_r_cx_`).
    #[must_use]
    pub fn r_neq(this: f64, that: Self) -> bool {
        Self::from_real(this).neq(that)
    }
}

/// `product(cx)` (`product_`).
#[must_use]
pub fn product(cx: &[ExtC]) -> ExtC {
    let mut p = ExtC {
        f: Cplx::new(1.0, 0.0),
        e: cx.iter().fold(0_i32, |a, x| a.wrapping_add(x.e)),
    };
    for x in cx {
        let (f, e) = split(p.f * x.f);
        p.f = f;
        p = p.scale(e);
    }
    p
}

impl std::ops::Add for ExtC {
    type Output = Self;
    fn add(self, that: Self) -> Self {
        self.plus(that)
    }
}

impl std::ops::Sub for ExtC {
    type Output = Self;
    fn sub(self, that: Self) -> Self {
        self.minus(that)
    }
}

impl std::ops::Mul for ExtC {
    type Output = Self;
    fn mul(self, that: Self) -> Self {
        self.times(that)
    }
}

impl std::ops::Div for ExtC {
    type Output = Self;
    fn div(self, that: Self) -> Self {
        self.divide(that)
    }
}

impl std::ops::Neg for ExtC {
    type Output = Self;
    fn neg(self) -> Self {
        self.negate()
    }
}
