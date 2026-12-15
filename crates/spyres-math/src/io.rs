// SPDX-License-Identifier: GPL-3.0-or-later
//! Sign, Heaviside step, and Fortran `math_io` string conversion helpers
//! (`math/private/math_io.f90` and `auto_diff/private/support_functions.f90`).

use core::fmt::Write as _;
use core::num::ParseFloatError;

/// Evaluate the three-valued signum function $\operatorname{sgn}(x)$ matching
/// `auto_diff/private/support_functions.f90`.
#[must_use]
#[inline]
pub fn sgn(x: f64) -> f64 {
    // auto_diff/private/support_functions.f90:48-57 at 26.4.1: `x < 0` gives
    // -1, `x == 0` gives 0 (also for -0.0), anything else, NaN included, 1.
    if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        1.0
    }
}

/// Evaluate the symmetric Heaviside step function $H(x)$ matching
/// `auto_diff/private/support_functions.f90`.
#[must_use]
#[inline]
pub fn heaviside(x: f64) -> f64 {
    // auto_diff/private/support_functions.f90:59-68 at 26.4.1: NaN falls
    // through both tests and gives 1.
    if x < 0.0 {
        0.0
    } else if x == 0.0 {
        0.5
    } else {
        1.0
    }
}

/// Parse a single Fortran or IEEE-754 floating-point token into `f64`
/// (`math/private/math_io.f90:84-92`), including `D`/`d`/`Q`/`q` exponents,
/// 3-digit bare Fortran exponents such as `9.9999999999999997-106`,
/// `NaN(...)` payloads, and trailing list-directed `,` / `/` terminators.
///
/// # Errors
/// Returns [`ParseFloatError`] if the string cannot be parsed as a number.
pub fn str_to_double(token: &str) -> Result<f64, ParseFloatError> {
    let mut trimmed = token.trim();
    if trimmed.is_empty() || !trimmed.is_ascii() {
        return trimmed.parse::<f64>();
    }
    if let Some(term) = trimmed.find([',', '/']) {
        trimmed = trimmed[..term].trim_end();
        if trimmed.is_empty() {
            return "".parse::<f64>();
        }
    }
    let (neg_nan, nan_rest) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    if nan_rest.len() >= 3 && nan_rest[..3].eq_ignore_ascii_case("nan") {
        let suffix = &nan_rest[3..];
        let valid_nan = suffix.is_empty()
            || suffix
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .is_some_and(|inner| {
                    inner.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                });
        if valid_nan {
            let bits = if neg_nan {
                0xFFF8_0000_0000_0000_u64
            } else {
                0x7FF8_0000_0000_0000_u64
            };
            return Ok(f64::from_bits(bits));
        }
    }

    let bytes = trimmed.as_bytes();
    let mut has_exp_letter = false;
    let mut has_d_exp = false;
    let mut bare_sign_idx = None;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'e' | b'E' => has_exp_letter = true,
            b'd' | b'D' | b'q' | b'Q' => {
                has_exp_letter = true;
                has_d_exp = true;
            }
            b'+' | b'-' if idx > 0 => {
                let prev = bytes[idx - 1];
                if prev.is_ascii_digit() || prev == b'.' {
                    bare_sign_idx = Some(idx);
                }
            }
            _ => {}
        }
    }

    if !has_d_exp && (has_exp_letter || bare_sign_idx.is_none()) {
        return trimmed.parse::<f64>();
    }

    if bytes.len() < 63 {
        let mut buf = [0_u8; 64];
        let mut out_len = 0_usize;
        let insert_e_at = if has_exp_letter { None } else { bare_sign_idx };
        for (idx, &b) in bytes.iter().enumerate() {
            if insert_e_at == Some(idx) {
                buf[out_len] = b'e';
                out_len += 1;
            }
            buf[out_len] = if matches!(b, b'd' | b'D' | b'q' | b'Q') {
                b'e'
            } else {
                b
            };
            out_len += 1;
        }
        let s = core::str::from_utf8(&buf[..out_len]).unwrap_or(trimmed);
        s.parse::<f64>()
    } else {
        let mut norm = String::with_capacity(bytes.len() + 1);
        let insert_e_at = if has_exp_letter { None } else { bare_sign_idx };
        for (idx, ch) in trimmed.char_indices() {
            if insert_e_at == Some(idx) {
                norm.push('e');
            }
            norm.push(if matches!(ch, 'd' | 'D' | 'q' | 'Q') {
                'e'
            } else {
                ch
            });
        }
        norm.parse::<f64>()
    }
}

/// Parse a whitespace-delimited string of Fortran/IEEE-754 numbers into a
/// `Vec<f64>` (`math/private/math_io.f90:34-81`).
///
/// # Errors
/// Returns [`ParseFloatError`] if any whitespace-separated token is invalid.
pub fn str_to_vector(input: &str) -> Result<Vec<f64>, ParseFloatError> {
    input.split_whitespace().map(str_to_double).collect()
}

const TEN_16: u64 = 10_000_000_000_000_000;
const TEN_17: u64 = 100_000_000_000_000_000;
const POW5_27: u64 = 7_450_580_596_923_828_125;

/// Fixed-capacity little-endian base-$2^{64}$ unsigned integer with `1,408`
/// bits of capacity — sufficient for exact binary64-to-decimal conversion up to
/// `2^-1074` (`5^340` < `800` bits plus shift headroom) without heap allocation.
#[derive(Clone, Copy)]
struct BigUint {
    limbs: [u64; 22],
}

impl BigUint {
    const fn from_u64(v: u64) -> Self {
        let mut limbs = [0_u64; 22];
        limbs[0] = v;
        Self { limbs }
    }

    fn mul_u64(&mut self, rhs: u64) {
        let rhs = u128::from(rhs);
        let mask = u128::from(u64::MAX);
        let mut carry = 0_u128;
        for limb in &mut self.limbs {
            let prod = u128::from(*limb) * rhs + carry;
            *limb = u64::try_from(prod & mask).unwrap_or(0);
            carry = prod >> 64;
        }
        debug_assert_eq!(carry, 0);
    }

    fn mul_pow5(&mut self, mut exp: u32) {
        while exp >= 27 {
            self.mul_u64(POW5_27);
            exp -= 27;
        }
        if exp > 0 {
            self.mul_u64(5_u64.pow(exp));
        }
    }

    fn shl(&mut self, bits: u32) {
        if bits == 0 {
            return;
        }
        let words = usize::try_from(bits / 64).unwrap_or(0);
        let rem = bits % 64;
        for i in (0..self.limbs.len()).rev() {
            let hi = if i >= words {
                self.limbs[i - words] << rem
            } else {
                0
            };
            let lo = if rem != 0 && i > words {
                self.limbs[i - words - 1] >> (64 - rem)
            } else {
                0
            };
            self.limbs[i] = hi | lo;
        }
    }

    fn shr1(&mut self) {
        let mut carry = 0_u64;
        for limb in self.limbs.iter_mut().rev() {
            let next_carry = (*limb & 1) << 63;
            *limb = (*limb >> 1) | carry;
            carry = next_carry;
        }
    }

    fn sub_assign(&mut self, rhs: &Self) {
        let mut borrow = 0_u64;
        for (a, b) in self.limbs.iter_mut().zip(rhs.limbs.iter()) {
            let (d1, b1) = a.overflowing_sub(*b);
            let (d2, b2) = d1.overflowing_sub(borrow);
            *a = d2;
            borrow = u64::from(b1 || b2);
        }
        debug_assert_eq!(borrow, 0);
    }

    fn cmp_val(&self, rhs: &Self) -> core::cmp::Ordering {
        for (a, b) in self.limbs.iter().rev().zip(rhs.limbs.iter().rev()) {
            match a.cmp(b) {
                core::cmp::Ordering::Equal => {}
                ord => return ord,
            }
        }
        core::cmp::Ordering::Equal
    }
}

fn scaled_copy(base: &BigUint, factor: u64) -> BigUint {
    let mut out = *base;
    out.mul_u64(factor);
    out
}

/// Format an `f64` into MESA's 26-character `1PD26.16` string representation
/// (`math/private/math_io.f90:95-105`), matching `gfortran` `-fno-sign-zero`
/// (`utils/makefile_header:132`) and `ROUND='COMPATIBLE'` (half away from zero).
#[must_use]
pub fn double_to_str(x: f64) -> String {
    if x.is_nan() {
        return format!("{:>26}", "NaN");
    }
    if x.is_infinite() {
        let tok = if x.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        };
        return format!("{tok:>26}");
    }
    if x == 0.0 {
        // MESA compiles with `-fno-sign-zero` (`utils/makefile_header:132`), so
        // `-0.0` formats identically to `+0.0`.
        return "    0.0000000000000000D+00".to_owned();
    }
    let sign_prefix = if x.is_sign_negative() { '-' } else { ' ' };
    let bits = x.abs().to_bits();
    let biased = i32::try_from(bits >> 52).unwrap_or(0);
    let frac = bits & ((1_u64 << 52) - 1);
    let (mut mant, mut e2) = if biased == 0 {
        (frac, -1074_i32)
    } else {
        ((1_u64 << 52) | frac, biased - 1075)
    };
    let tz = mant.trailing_zeros();
    mant >>= tz;
    e2 += i32::try_from(tz).unwrap_or(0);

    let top_bit = i32::try_from(mant.ilog2()).unwrap_or(0) + e2;
    let mut k = (top_bit * 1233) >> 12;
    let p5 = 16 - k;
    let p2 = e2 + p5;
    let mut num = BigUint::from_u64(mant);
    let mut den = BigUint::from_u64(1);
    if p5 >= 0 {
        num.mul_pow5(p5.unsigned_abs());
    } else {
        den.mul_pow5(p5.unsigned_abs());
    }
    if p2 >= 0 {
        num.shl(p2.unsigned_abs());
    } else {
        den.shl(p2.unsigned_abs());
    }

    while num.cmp_val(&scaled_copy(&den, TEN_16)) == core::cmp::Ordering::Less {
        num.mul_u64(10);
        k -= 1;
    }
    while num.cmp_val(&scaled_copy(&den, TEN_17)) != core::cmp::Ordering::Less {
        den.mul_u64(10);
        k += 1;
    }

    let mut rem = num;
    let mut cur = den;
    cur.shl(56);
    let mut q = 0_u64;
    for bit in (0..57_u32).rev() {
        if rem.cmp_val(&cur) != core::cmp::Ordering::Less {
            rem.sub_assign(&cur);
            q |= 1_u64 << bit;
        }
        cur.shr1();
    }

    rem.shl(1);
    if rem.cmp_val(&den) != core::cmp::Ordering::Less {
        q += 1;
        if q == TEN_17 {
            q = TEN_16;
            k += 1;
        }
    }

    let digits = format!("{q:017}");
    let (lead, rest) = digits.split_at(1);
    let exp_sign = if k < 0 { '-' } else { '+' };
    let exp_abs = k.unsigned_abs();
    let mut out = String::with_capacity(26);
    if exp_abs >= 100 {
        let _ =
            write!(out, "   {sign_prefix}{lead}.{rest}{exp_sign}{exp_abs:03}");
    } else {
        let _ =
            write!(out, "   {sign_prefix}{lead}.{rest}D{exp_sign}{exp_abs:02}");
    }
    out
}
