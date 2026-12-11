// SPDX-License-Identifier: LGPL-2.1-or-later
//! The x87 extended-precision (`long double`, 64-bit significand)
//! operations glibc 2.39's `x86_64` `__gamma_product` performs
//! (`sysdeps/ieee754/ldbl-96/gamma_product.c:32-44`, selected for `x86_64`
//! over the `dbl-64` version): `fldl`/`fildl` loads, `fadd`, `fmul`, `fsubl`,
//! `fdivl` in round-to-nearest-even at the Linux default precision control
//! (64-bit significand), and `fstl` rounding to `binary64`.
//!
//! Only finite values occur there (products of at most twelve factors of
//! size below 13), so [`F80`] covers finite values and zero; the exponent
//! range of the format is never approached.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

/// A finite x87 extended value `(-1)^neg * mant * 2^(exp - 63)`, with
/// `mant` normalized (top bit set) or zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct F80 {
    neg: bool,
    exp: i32,
    mant: u64,
}

/// Round `v * 2^k` (`v > 0`) to a 64-bit significand, ties to even.
fn round_u128(neg: bool, v: u128, k: i32, sticky: bool) -> F80 {
    debug_assert!(v != 0);
    let p = 127 - v.leading_zeros() as i32; // leading bit position
    if p <= 63 {
        let m = (v << (63 - p)) as u64;
        return F80 {
            neg,
            exp: k + p,
            mant: m,
        };
    }
    let sh = (p - 63) as u32;
    let mut m = (v >> sh) as u64;
    let rem = v & ((1_u128 << sh) - 1);
    let half = 1_u128 << (sh - 1);
    let mut exp = k + p;
    let round_up = rem > half || (rem == half && (sticky || m & 1 == 1));
    if round_up {
        let (mm, carry) = m.overflowing_add(1);
        if carry {
            m = 1 << 63;
            exp += 1;
        } else {
            m = mm;
        }
    }
    F80 { neg, exp, mant: m }
}

impl F80 {
    const ZERO: Self = Self {
        neg: false,
        exp: 0,
        mant: 0,
    };

    /// `fldl`: exact extension of a finite `binary64`.
    #[allow(clippy::many_single_char_names)]
    pub(super) fn from_f64(x: f64) -> Self {
        debug_assert!(x.is_finite());
        let b = x.to_bits();
        let neg = b >> 63 == 1;
        let e = ((b >> 52) & 0x7ff) as i32;
        let f = b & ((1 << 52) - 1);
        if e == 0 && f == 0 {
            return Self { neg, ..Self::ZERO };
        }
        let (m, ex) = if e == 0 {
            (f, -1074)
        } else {
            (f | (1 << 52), e - 1075)
        };
        round_u128(neg, u128::from(m), ex, false)
    }

    /// `fildl`: exact load of a 32-bit integer.
    pub(super) fn from_i32(i: i32) -> Self {
        if i == 0 {
            return Self::ZERO;
        }
        round_u128(i < 0, u128::from(i.unsigned_abs()), 0, false)
    }

    fn is_zero(self) -> bool {
        self.mant == 0
    }

    /// `fadd` (and `fsub` with a negated operand).
    pub(super) fn add(self, b: Self) -> Self {
        if b.is_zero() {
            return if self.is_zero() {
                Self {
                    neg: self.neg && b.neg,
                    ..Self::ZERO
                }
            } else {
                self
            };
        }
        if self.is_zero() {
            return b;
        }
        // Order by magnitude.
        let (a, b) = if (self.exp, self.mant) >= (b.exp, b.mant) {
            (self, b)
        } else {
            (b, self)
        };
        // Significands scaled by 2^62 leave two bits of headroom.
        let va = u128::from(a.mant) << 62;
        let d = (a.exp - b.exp) as u32;
        let (vb, sticky) = if d >= 126 {
            (0_u128, true)
        } else {
            let full = u128::from(b.mant) << 62;
            let vb = full >> d;
            (vb, (vb << d) != full)
        };
        let k = a.exp - 63 - 62;
        if a.neg == b.neg {
            round_u128(a.neg, va + vb + u128::from(sticky), k, false)
        } else {
            // A borrowed sticky bit keeps the difference just below the
            // exact one, so rounding sees "above half" as it should.
            let diff = va - vb - u128::from(sticky);
            if diff == 0 {
                return Self::ZERO;
            }
            round_u128(a.neg, diff, k, sticky)
        }
    }

    /// `fsub`.
    pub(super) fn sub(self, b: Self) -> Self {
        self.add(Self { neg: !b.neg, ..b })
    }

    /// `fmul`.
    pub(super) fn mul(self, b: Self) -> Self {
        let neg = self.neg != b.neg;
        if self.is_zero() || b.is_zero() {
            return Self { neg, ..Self::ZERO };
        }
        let v = u128::from(self.mant) * u128::from(b.mant);
        round_u128(neg, v, self.exp + b.exp - 126, false)
    }

    /// `fdiv` (divisor non-zero).
    pub(super) fn div(self, b: Self) -> Self {
        debug_assert!(!b.is_zero());
        let neg = self.neg != b.neg;
        if self.is_zero() {
            return Self { neg, ..Self::ZERO };
        }
        let num = u128::from(self.mant) << 64;
        let den = u128::from(b.mant);
        // At least 64 quotient bits, then two more and the sticky bit.
        let q = num / den;
        let r = num % den;
        let q2 = (q << 2) | ((r << 2) / den);
        let r2 = (r << 2) % den;
        round_u128(neg, q2, self.exp - b.exp - 66, r2 != 0)
    }

    /// `fstl`: rounding to `binary64` (normal range), ties to even.
    pub(super) fn to_f64(self) -> f64 {
        if self.is_zero() {
            return if self.neg { -0.0 } else { 0.0 };
        }
        let mut m = self.mant >> 11;
        let rem = self.mant & 0x7ff;
        let mut exp = self.exp;
        if rem > 0x400 || (rem == 0x400 && m & 1 == 1) {
            m += 1;
            if m == 1 << 53 {
                m >>= 1;
                exp += 1;
            }
        }
        debug_assert!((-1022..=1023).contains(&exp));
        let bits = (u64::from(self.neg) << 63)
            | (((exp + 1023) as u64) << 52)
            | (m & ((1 << 52) - 1));
        f64::from_bits(bits)
    }
}
