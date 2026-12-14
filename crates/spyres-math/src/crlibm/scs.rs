// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-size 240-bit Software Carry-Save (`scs_lib`) multiprecision
//! arithmetic transcribed from INRIA `crlibm 1.0beta4` (`scs_lib/*`,
//! LGPL-2.1-or-later) with `SCS_NB_BITS = 30`, `SCS_NB_WORDS = 8`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::dd::{from_i32_lo, hi_i32, hi_u32, x86_default_nan};
use super::tables::scs::{
    SCS_MAX_DOUBLE, SCS_MIN_DOUBLE, SCS_RADIX_MTWO_DOUBLE,
    SCS_RADIX_RNG_DOUBLE, SCS_RADIX_TWO_DOUBLE, SCS_ZERO,
};

pub(crate) const SCS_NB_BITS: i32 = 30;
pub(crate) const SCS_NB_WORDS: usize = 8;
pub(crate) const SCS_RADIX: u32 = 1 << 30;
pub(crate) const SCS_RADIX_I32: i32 = 1 << 30;
pub(crate) const SCS_MASK_RADIX: u32 = SCS_RADIX - 1;

/// Fixed-precision 8x30-bit (`240`-bit) multiprecision scalar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scs {
    pub h_word: [u32; SCS_NB_WORDS],
    pub exception: f64,
    pub index: i32,
    pub sign: i32,
}

impl Scs {
    /// Convert a signed `i32` to `Scs` (`scs_set_si`).
    #[inline]
    pub(crate) fn from_si(x: i32) -> Self {
        let (sign, ux) = if x >= 0 {
            (1, x as u32)
        } else {
            (-1, x.wrapping_neg() as u32)
        };
        let mut h_word = [0_u32; SCS_NB_WORDS];
        let index = if ux > SCS_RADIX {
            h_word[0] = (ux - SCS_RADIX) >> SCS_NB_BITS;
            h_word[1] = ux - (h_word[0] << SCS_NB_BITS);
            1
        } else {
            h_word[0] = ux;
            0
        };
        let exception = if x != 0 { 1.0 } else { 0.0 };
        Self {
            h_word,
            exception,
            index,
            sign,
        }
    }

    /// Convert an IEEE-754 `f64` to `Scs` (`scs_set_d`).
    pub(crate) fn from_f64(x: f64) -> Self {
        let (sign, mut nb) = if x >= 0.0 { (1, x) } else { (-1, -x) };
        let mut exponent = hi_i32(nb) & 0x7ff0_0000;
        if exponent == 0x7ff0_0000 {
            return Self {
                h_word: [0; SCS_NB_WORDS],
                exception: x,
                index: 0,
                sign: 1,
            };
        }

        let mut r_ind = if exponent == 0 {
            nb *= SCS_RADIX_TWO_DOUBLE;
            exponent = hi_i32(nb) & 0x7ff0_0000;
            -2
        } else {
            0
        };
        exponent >>= 20;
        let ind = ((exponent + (100 * SCS_NB_BITS - 1023)) / SCS_NB_BITS) - 100;
        let exponent_remainder = exponent - 1022 - (SCS_NB_BITS * ind);
        r_ind += ind;

        let mut mantissa =
            (nb.to_bits() & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
        let mut h_word = [0_u32; SCS_NB_WORDS];
        h_word[0] = (mantissa >> (53 - exponent_remainder)) as u32;
        mantissa <<= exponent_remainder + 11;
        h_word[1] =
            ((mantissa >> 32) as u32 >> (32 - SCS_NB_BITS)) & SCS_MASK_RADIX;
        mantissa <<= SCS_NB_BITS;
        h_word[2] =
            ((mantissa >> 32) as u32 >> (32 - SCS_NB_BITS)) & SCS_MASK_RADIX;

        Self {
            h_word,
            exception: 1.0,
            index: r_ind,
            sign,
        }
    }

    /// Convert `self` to IEEE-754 `f64` rounded to nearest-even (`scs_get_d`).
    pub(crate) fn to_f64_rn(self) -> f64 {
        if self.exception != 1.0 {
            return self.exception;
        }
        let nb_init = f64::from(self.h_word[0]);
        let mut nb_bits = nb_init.to_bits();
        let t1 = u64::from(self.h_word[1]);
        let mut lowpart = (t1 << SCS_NB_BITS) + u64::from(self.h_word[2]);
        let expo = ((hi_i32(nb_init) & 0x7ff0_0000) >> 20) - 1023;
        let expofinal = expo + SCS_NB_BITS * self.index;

        let mut res = if expofinal > 1023 {
            SCS_RADIX_RNG_DOUBLE * SCS_RADIX_RNG_DOUBLE
        } else if expofinal >= -1022 {
            let shift = (expo + 2 * SCS_NB_BITS - 53) as u32;
            let mut roundbits = lowpart << (64 - shift);
            lowpart >>= shift;
            let rndcorr = if (lowpart & 1) != 0 {
                if roundbits == 0 {
                    for &w in &self.h_word[3..SCS_NB_WORDS] {
                        roundbits |= u64::from(w);
                    }
                }
                if roundbits == 0 {
                    if (lowpart & 2) != 0 {
                        from_i32_lo((expo - 52 + 1023) << 20, 0)
                    } else {
                        0.0
                    }
                } else {
                    from_i32_lo((expo - 52 + 1023) << 20, 0)
                }
            } else {
                0.0
            };
            lowpart >>= 1;
            nb_bits |= lowpart;
            let mut r = f64::from_bits(nb_bits) + rndcorr;
            if self.index * SCS_NB_BITS + 1023 > 0 {
                let scale =
                    from_i32_lo((self.index * SCS_NB_BITS + 1023) << 20, 0);
                r *= scale;
            } else {
                let scale = from_i32_lo(
                    (self.index * SCS_NB_BITS + 1023 + 2 * SCS_NB_BITS) << 20,
                    0,
                );
                r *= SCS_RADIX_MTWO_DOUBLE;
                r *= scale;
            }
            r
        } else if expofinal < -1022 - 53 {
            0.0
        } else {
            lowpart >>= (expo + 2 * SCS_NB_BITS - 52) as u32;
            nb_bits |= lowpart;
            nb_bits = (nb_bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
            nb_bits >>= (-1023 - expofinal) as u32;
            let rndcorr = if (nb_bits & 1) != 0 {
                f64::from_bits(1)
            } else {
                0.0
            };
            0.5 * (f64::from_bits(nb_bits) + rndcorr)
        };

        if self.sign < 0 {
            res = -res;
        }
        res
    }

    /// Convert `self` to `f64` using directed rounding (`get_d_directed`).
    fn to_f64_directed(self, rnd_mantissa_up: bool) -> f64 {
        if self.exception != 1.0 {
            return self.exception;
        }
        let nb_init = f64::from(self.h_word[0]);
        let mut nb_bits = nb_init.to_bits();
        let t1 = u64::from(self.h_word[1]);
        let mut lowpart = (t1 << SCS_NB_BITS) + u64::from(self.h_word[2]);
        let expo = ((hi_i32(nb_init) & 0x7ff0_0000) >> 20) - 1023;
        let mut not_null =
            (lowpart << (64 + 52 - 2 * SCS_NB_BITS - expo) as u32) != 0;
        for &w in &self.h_word[3..SCS_NB_WORDS] {
            if w != 0 {
                not_null = true;
            }
        }
        let expofinal = expo + SCS_NB_BITS * self.index;

        let mut res = if expofinal > 1023 {
            if rnd_mantissa_up {
                SCS_RADIX_RNG_DOUBLE * SCS_RADIX_RNG_DOUBLE
            } else {
                SCS_MAX_DOUBLE
            }
        } else if expofinal >= -1022 {
            lowpart >>= (expo + 2 * SCS_NB_BITS - 52) as u32;
            nb_bits |= lowpart;
            let rndcorr = if rnd_mantissa_up && not_null {
                from_i32_lo((expo - 52 + 1023) << 20, 0)
            } else {
                0.0
            };
            let mut r = f64::from_bits(nb_bits) + rndcorr;
            if self.index * SCS_NB_BITS + 1023 > 0 {
                let scale =
                    from_i32_lo((self.index * SCS_NB_BITS + 1023) << 20, 0);
                r *= scale;
            } else {
                let scale = from_i32_lo(
                    (self.index * SCS_NB_BITS + 1023 + 2 * SCS_NB_BITS) << 20,
                    0,
                );
                r *= SCS_RADIX_MTWO_DOUBLE;
                r *= scale;
            }
            r
        } else if expofinal < -1022 - 53 {
            if rnd_mantissa_up {
                SCS_MIN_DOUBLE
            } else {
                0.0
            }
        } else {
            lowpart >>= (expo + 2 * SCS_NB_BITS - 52) as u32;
            nb_bits |= lowpart;
            nb_bits = (nb_bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
            if rnd_mantissa_up && not_null {
                nb_bits >>= (-1022 - expofinal) as u32;
                nb_bits += 1;
            } else {
                nb_bits >>= (-1022 - expofinal) as u32;
            }
            f64::from_bits(nb_bits)
        };

        if self.sign < 0 {
            res = -res;
        }
        res
    }

    /// Round toward `-Inf` (`scs_get_d_minf`).
    #[inline]
    pub(crate) fn to_f64_rd(self) -> f64 {
        self.to_f64_directed(self.sign < 0)
    }

    /// Round toward `+Inf` (`scs_get_d_pinf`).
    #[inline]
    pub(crate) fn to_f64_ru(self) -> f64 {
        self.to_f64_directed(self.sign >= 0)
    }

    /// Round toward `0` (`scs_get_d_zero`).
    #[inline]
    pub(crate) fn to_f64_rz(self) -> f64 {
        self.to_f64_directed(false)
    }

    /// `scs_add`: compute `x + y` normalized.
    #[inline]
    pub(crate) fn add(self, other: Self) -> Self {
        if hi_u32(self.exception) == 0 {
            return other;
        }
        if hi_u32(other.exception) == 0 {
            return self;
        }
        if self.sign == other.sign {
            if self.index >= other.index {
                do_add(self, other)
            } else {
                do_add(other, self)
            }
        } else if self.index >= other.index {
            do_sub(self, other)
        } else {
            do_sub(other, self)
        }
    }

    /// `scs_sub`: compute `x - y` normalized.
    #[inline]
    pub(crate) fn sub(self, other: Self) -> Self {
        if hi_u32(self.exception) == 0 {
            let mut r = other;
            r.sign = -r.sign;
            return r;
        }
        if hi_u32(other.exception) == 0 {
            return self;
        }
        if self.sign == other.sign {
            if self.index >= other.index {
                do_sub(self, other)
            } else {
                let mut r = do_sub(other, self);
                r.sign = -r.sign;
                r
            }
        } else if self.index >= other.index {
            do_add(self, other)
        } else {
            let mut r = do_add(other, self);
            r.sign = -r.sign;
            r
        }
    }

    /// `scs_mul`: multiply `x * y` (`SCS_NB_WORDS = 8` unrolled path).
    pub(crate) fn mul(self, other: Self) -> Self {
        let exc = self.exception * other.exception;
        let exception = if exc.is_nan()
            && !self.exception.is_nan()
            && !other.exception.is_nan()
        {
            x86_default_nan()
        } else {
            exc
        };
        let sign = self.sign * other.sign;
        let mut index = self.index + other.index;

        let x0 = u64::from(self.h_word[0]);
        let x1 = u64::from(self.h_word[1]);
        let x2 = u64::from(self.h_word[2]);
        let x3 = u64::from(self.h_word[3]);
        let x4 = u64::from(self.h_word[4]);
        let x5 = u64::from(self.h_word[5]);
        let x6 = u64::from(self.h_word[6]);
        let x7 = u64::from(self.h_word[7]);

        let y0 = u64::from(other.h_word[0]);
        let y1 = u64::from(other.h_word[1]);
        let y2 = u64::from(other.h_word[2]);
        let y3 = u64::from(other.h_word[3]);
        let y4 = u64::from(other.h_word[4]);
        let y5 = u64::from(other.h_word[5]);
        let y6 = u64::from(other.h_word[6]);
        let y7 = u64::from(other.h_word[7]);

        let mut r8 =
            x7 * y1 + x6 * y2 + x5 * y3 + x4 * y4 + x3 * y5 + x2 * y6 + x1 * y7;
        let mut r7 = x7 * y0
            + x6 * y1
            + x5 * y2
            + x4 * y3
            + x3 * y4
            + x2 * y5
            + x1 * y6
            + x0 * y7;
        let mut r6 =
            x6 * y0 + x5 * y1 + x4 * y2 + x3 * y3 + x2 * y4 + x1 * y5 + x0 * y6;
        let mut r5 = x5 * y0 + x4 * y1 + x3 * y2 + x2 * y3 + x1 * y4 + x0 * y5;
        let mut r4 = x4 * y0 + x3 * y1 + x2 * y2 + x1 * y3 + x0 * y4;
        let mut r3 = x3 * y0 + x2 * y1 + x1 * y2 + x0 * y3;
        let mut r2 = x2 * y0 + x1 * y1 + x0 * y2;
        let mut r1 = x1 * y0 + x0 * y1;
        let mut r0 = x0 * y0;
        let mut val = 0_u64;

        carry_prop(&mut r8, &mut r7);
        carry_prop(&mut r7, &mut r6);
        carry_prop(&mut r6, &mut r5);
        carry_prop(&mut r5, &mut r4);
        carry_prop(&mut r4, &mut r3);
        carry_prop(&mut r3, &mut r2);
        carry_prop(&mut r2, &mut r1);
        carry_prop(&mut r1, &mut r0);
        carry_prop(&mut r0, &mut val);

        let h_word = if val != 0 {
            index += 1;
            [
                val as u32, r0 as u32, r1 as u32, r2 as u32, r3 as u32,
                r4 as u32, r5 as u32, r6 as u32,
            ]
        } else {
            [
                r0 as u32, r1 as u32, r2 as u32, r3 as u32, r4 as u32,
                r5 as u32, r6 as u32, r7 as u32,
            ]
        };

        Self {
            h_word,
            exception,
            index,
            sign,
        }
    }

    /// `scs_square`: square `self` (`SCS_NB_WORDS = 8` unrolled path).
    pub(crate) fn square(self) -> Self {
        let exception = self.exception * self.exception;
        let mut index = self.index + self.index;

        let x0 = u64::from(self.h_word[0]);
        let x1 = u64::from(self.h_word[1]);
        let x2 = u64::from(self.h_word[2]);
        let x3 = u64::from(self.h_word[3]);
        let x4 = u64::from(self.h_word[4]);
        let x5 = u64::from(self.h_word[5]);
        let x6 = u64::from(self.h_word[6]);
        let x7 = u64::from(self.h_word[7]);

        let mut r0 = x0 * x0;
        let mut r1 = (x0 * x1) * 2;
        let mut r2 = x1 * x1 + (x0 * x2 * 2);
        let mut r3 = (x1 * x2 + x0 * x3) * 2;
        let mut r4 = x2 * x2 + (x1 * x3 + x0 * x4) * 2;
        let mut r5 = (x2 * x3 + x1 * x4 + x0 * x5) * 2;
        let mut r6 = x3 * x3 + (x2 * x4 + x1 * x5 + x0 * x6) * 2;
        let mut r7 = (x3 * x4 + x2 * x5 + x1 * x6 + x0 * x7) * 2;
        let mut r8 = x4 * x4 + (x3 * x5 + x2 * x6 + x1 * x7) * 2;
        let mut val = 0_u64;

        carry_prop(&mut r8, &mut r7);
        carry_prop(&mut r7, &mut r6);
        carry_prop(&mut r6, &mut r5);
        carry_prop(&mut r5, &mut r4);
        carry_prop(&mut r4, &mut r3);
        carry_prop(&mut r3, &mut r2);
        carry_prop(&mut r2, &mut r1);
        carry_prop(&mut r1, &mut r0);
        carry_prop(&mut r0, &mut val);

        let h_word = if val != 0 {
            index += 1;
            [
                val as u32, r0 as u32, r1 as u32, r2 as u32, r3 as u32,
                r4 as u32, r5 as u32, r6 as u32,
            ]
        } else {
            [
                r0 as u32, r1 as u32, r2 as u32, r3 as u32, r4 as u32,
                r5 as u32, r6 as u32, r7 as u32,
            ]
        };

        Self {
            h_word,
            exception,
            index,
            sign: 1,
        }
    }

    /// `scs_inv`: reciprocal `1 / x` via two Newton iterations.
    pub(crate) fn inv(self) -> Self {
        let mut tmp = self;
        tmp.index = 0;
        let app_x = tmp.to_f64_rn();
        let scstwo = Self::from_si(2);
        let inv_approx = 1.0 / app_x;
        let mut res = Self::from_f64(inv_approx);
        res.index -= self.index;

        let res1 = scstwo.sub(self.mul(res));
        res = res.mul(res1);
        let res2 = scstwo.sub(self.mul(res));
        res.mul(res2)
    }

    /// `scs_div`: quotient `x / y`.
    pub(crate) fn div(self, denom: Self) -> Self {
        if self.exception != 1.0 {
            let exc = self.exception / denom.exception;
            let exception = if exc.is_nan()
                && !self.exception.is_nan()
                && !denom.exception.is_nan()
            {
                x86_default_nan()
            } else {
                exc
            };
            return Self {
                h_word: [0; SCS_NB_WORDS],
                exception,
                index: 0,
                sign: 1,
            };
        }
        denom.inv().mul(self)
    }
}

#[inline]
fn carry_prop(r1: &mut u64, r0: &mut u64) {
    let tmp = *r1 >> SCS_NB_BITS;
    *r0 += tmp;
    *r1 -= tmp << SCS_NB_BITS;
}

/// `do_add`: assumes `x.sign == y.sign` and `x.index >= y.index`.
fn do_add(x: Scs, y: Scs) -> Scs {
    let diff = x.index - y.index;
    let exception = x.exception + y.exception - 1.0;
    let mut index = x.index;
    let sign = x.sign;

    let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, mut r7) =
        match diff {
            0 => (
                x.h_word[0] + y.h_word[0],
                x.h_word[1] + y.h_word[1],
                x.h_word[2] + y.h_word[2],
                x.h_word[3] + y.h_word[3],
                x.h_word[4] + y.h_word[4],
                x.h_word[5] + y.h_word[5],
                x.h_word[6] + y.h_word[6],
                x.h_word[7] + y.h_word[7],
            ),
            1 => (
                x.h_word[0],
                x.h_word[1] + y.h_word[0],
                x.h_word[2] + y.h_word[1],
                x.h_word[3] + y.h_word[2],
                x.h_word[4] + y.h_word[3],
                x.h_word[5] + y.h_word[4],
                x.h_word[6] + y.h_word[5],
                x.h_word[7] + y.h_word[6],
            ),
            2 => (
                x.h_word[0],
                x.h_word[1],
                x.h_word[2] + y.h_word[0],
                x.h_word[3] + y.h_word[1],
                x.h_word[4] + y.h_word[2],
                x.h_word[5] + y.h_word[3],
                x.h_word[6] + y.h_word[4],
                x.h_word[7] + y.h_word[5],
            ),
            3 => (
                x.h_word[0],
                x.h_word[1],
                x.h_word[2],
                x.h_word[3] + y.h_word[0],
                x.h_word[4] + y.h_word[1],
                x.h_word[5] + y.h_word[2],
                x.h_word[6] + y.h_word[3],
                x.h_word[7] + y.h_word[4],
            ),
            4 => (
                x.h_word[0],
                x.h_word[1],
                x.h_word[2],
                x.h_word[3],
                x.h_word[4] + y.h_word[0],
                x.h_word[5] + y.h_word[1],
                x.h_word[6] + y.h_word[2],
                x.h_word[7] + y.h_word[3],
            ),
            5 => (
                x.h_word[0],
                x.h_word[1],
                x.h_word[2],
                x.h_word[3],
                x.h_word[4],
                x.h_word[5] + y.h_word[0],
                x.h_word[6] + y.h_word[1],
                x.h_word[7] + y.h_word[2],
            ),
            6 => (
                x.h_word[0],
                x.h_word[1],
                x.h_word[2],
                x.h_word[3],
                x.h_word[4],
                x.h_word[5],
                x.h_word[6] + y.h_word[0],
                x.h_word[7] + y.h_word[1],
            ),
            7 => (
                x.h_word[0],
                x.h_word[1],
                x.h_word[2],
                x.h_word[3],
                x.h_word[4],
                x.h_word[5],
                x.h_word[6],
                x.h_word[7] + y.h_word[0],
            ),
            _ => {
                return Scs {
                    h_word: x.h_word,
                    exception,
                    index,
                    sign,
                };
            }
        };

    let mut carry = r7 >> SCS_NB_BITS;
    r6 += carry;
    r7 &= SCS_MASK_RADIX;
    carry = r6 >> SCS_NB_BITS;
    r5 += carry;
    r6 &= SCS_MASK_RADIX;
    carry = r5 >> SCS_NB_BITS;
    r4 += carry;
    r5 &= SCS_MASK_RADIX;
    carry = r4 >> SCS_NB_BITS;
    r3 += carry;
    r4 &= SCS_MASK_RADIX;
    carry = r3 >> SCS_NB_BITS;
    r2 += carry;
    r3 &= SCS_MASK_RADIX;
    carry = r2 >> SCS_NB_BITS;
    r1 += carry;
    r2 &= SCS_MASK_RADIX;
    carry = r1 >> SCS_NB_BITS;
    r0 += carry;
    r1 &= SCS_MASK_RADIX;
    carry = r0 >> SCS_NB_BITS;

    let h_word = if carry != 0 {
        index += 1;
        [1, r0 & SCS_MASK_RADIX, r1, r2, r3, r4, r5, r6]
    } else {
        [r0, r1, r2, r3, r4, r5, r6, r7]
    };
    Scs {
        h_word,
        exception,
        index,
        sign,
    }
}

/// `do_sub`: assumes `x.index >= y.index`, subtracts magnitudes and renormalizes.
fn do_sub(x: Scs, y: Scs) -> Scs {
    let exception = x.exception + y.exception - 1.0;
    let diff = x.index - y.index;
    let mut index = x.index;
    if diff >= SCS_NB_WORDS as i32 {
        return Scs {
            h_word: x.h_word,
            exception,
            index,
            sign: x.sign,
        };
    }

    let mut res = [0_i32; SCS_NB_WORDS];
    let mut carry = 0_i32;
    let sign;
    if diff == 0 {
        let mut i = 0_usize;
        while i < SCS_NB_WORDS && x.h_word[i] == y.h_word[i] {
            i += 1;
        }
        if i == SCS_NB_WORDS {
            return SCS_ZERO;
        }
        if x.h_word[i] > y.h_word[i] {
            sign = x.sign;
            for idx in (0..SCS_NB_WORDS).rev() {
                let s = x.h_word[idx] as i32 - y.h_word[idx] as i32 - carry;
                carry = (s & SCS_RADIX_I32) >> SCS_NB_BITS;
                res[idx] = (s & SCS_RADIX_I32) + s;
            }
        } else {
            sign = -x.sign;
            for idx in (0..SCS_NB_WORDS).rev() {
                let s = -(x.h_word[idx] as i32) + y.h_word[idx] as i32 - carry;
                carry = (s & SCS_RADIX_I32) >> SCS_NB_BITS;
                res[idx] = (s & SCS_RADIX_I32) + s;
            }
        }
    } else {
        sign = x.sign;
        let mut j = (SCS_NB_WORDS as i32 - 1) - diff;
        for i in (0..SCS_NB_WORDS).rev() {
            let s = if j >= 0 {
                x.h_word[i] as i32 - y.h_word[j as usize] as i32 - carry
            } else {
                x.h_word[i] as i32 - carry
            };
            carry = (s & SCS_RADIX_I32) >> SCS_NB_BITS;
            res[i] = (s & SCS_RADIX_I32) + s;
            j -= 1;
        }
    }

    let mut cancel = 0_usize;
    while cancel < SCS_NB_WORDS && res[cancel] == 0 {
        cancel += 1;
    }
    let mut h_word = [0_u32; SCS_NB_WORDS];
    if cancel > 0 {
        index -= cancel as i32;
        for (dst, &src) in h_word.iter_mut().zip(&res[cancel..]) {
            *dst = src as u32;
        }
    } else {
        for (dst, &src) in h_word.iter_mut().zip(&res) {
            *dst = src as u32;
        }
    }
    Scs {
        h_word,
        exception,
        index,
        sign,
    }
}
