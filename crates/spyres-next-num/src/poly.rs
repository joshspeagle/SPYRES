// SPDX-License-Identifier: GPL-3.0-or-later
//! Elementary functions as plain-arithmetic polynomials and Newton steps.
//!
//! Prototype for the `fast` policy (`#2228`): no platform call, no fused
//! multiply-add, so the results are identical on every IEEE-754 machine
//! that evaluates `f64` arithmetic in order. They are not correctly rounded;
//! the stated bounds are measured in the prototype report, not proven here.
//!
//! Domain: finite positive arguments for the roots; `exp` saturates to `0`
//! below `-745` and to `+inf` above `709.78`. Callers outside these domains
//! use the `exact` routines.

/// High part of ln 2 (Cody-Waite split, 32 significant bits).
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
/// Low part of ln 2.
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
/// 1 / ln 2 (`log2(e) = 1.4426950408889634`, exact IEEE-754 `f64`; absent
/// from frozen `spyres_const`).
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);

/// `e^x` by Cody-Waite reduction `x = n ln 2 + r`, `|r| <= ln 2 / 2`, and a
/// degree-13 Taylor polynomial for `e^r` (truncation below `5e-18`).
#[must_use]
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub fn exp(x: f64) -> f64 {
    if x > 709.78 {
        return f64::INFINITY;
    }
    if x < -745.0 {
        return 0.0;
    }
    if x.is_nan() {
        return x;
    }
    let n = (x * INV_LN2).round();
    let r = (x - n * LN2_HI) - n * LN2_LO;
    // Horner, highest order first.
    let mut p = 1.0 / 6_227_020_800.0; // 1/13!
    p = p * r + 1.0 / 479_001_600.0; // 1/12!
    p = p * r + 1.0 / 39_916_800.0;
    p = p * r + 1.0 / 3_628_800.0;
    p = p * r + 1.0 / 362_880.0;
    p = p * r + 1.0 / 40_320.0;
    p = p * r + 1.0 / 5_040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    scale2(p, n as i32)
}

/// `p * 2^n` for `p` in `[0.5, 2]`, exact while the result is normal;
/// split in two steps so subnormal results round once at most twice.
#[inline]
fn scale2(p: f64, n: i32) -> f64 {
    if (-1021..=1023).contains(&n) {
        p * pow2i(n)
    } else if n > 1023 {
        p * pow2i(1023) * pow2i(n - 1023)
    } else {
        p * pow2i(-1000) * pow2i(n + 1000)
    }
}

/// `2^n` for `-1022 <= n <= 1023` from its bit pattern.
#[inline]
#[allow(clippy::cast_sign_loss)]
fn pow2i(n: i32) -> f64 {
    let n = n.clamp(-1022, 1023);
    f64::from_bits(((n + 1023) as u64) << 52)
}

/// `x^(-1/3)` for finite `x > 0`: a bit-pattern first guess (error below
/// 4%) and four Newton steps `y <- y (4 - x y^3) / 3` (quadratic, final
/// error at the rounding level).
#[must_use]
#[inline]
pub fn rcbrt(x: f64) -> f64 {
    // Normalise to avoid subnormal intermediates.
    let (xs, back) = if x < 1e-300 {
        (x * 1e300, 1e100)
    } else if x > 1e300 {
        (x * 1e-300, 1e-100)
    } else {
        (x, 1.0)
    };
    // y0 ~ 2^(-e/3): exponent bits divided by -3 around the bias.
    let bits = xs.to_bits();
    let guess = 0x553E_AAAA_AAAA_AAAA_u64.wrapping_sub(bits / 3);
    let mut y = f64::from_bits(guess);
    for _ in 0..4 {
        y = y * (4.0 - xs * y * y * y) * (1.0 / 3.0);
    }
    // One last step in the residual form, which rounds better.
    let e = 1.0 - xs * y * y * y;
    y += y * e * (1.0 / 3.0);
    y * back
}

/// `x^(1/3)` for finite `x > 0`, as `x * rcbrt(x)^2`, with one Newton
/// correction on the cube.
#[must_use]
#[inline]
pub fn cbrt(x: f64) -> f64 {
    let r = rcbrt(x);
    let c = x * r * r;
    // c^3 - x = 0: c <- c - (c^3 - x) / (3 c^2) = c - (c - x r^2... ) use r
    c - (c * c * c - x) * (r * r) * (1.0 / 3.0)
}

#[cfg(test)]
mod tests {
    use super::{cbrt, exp, rcbrt};

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]
    fn exp_matches_correctly_rounded_exp_within_a_few_ulp() {
        let mut worst: f64 = 0.0;
        let mut x = -700.0;
        while x < 700.0 {
            worst = worst.max(rel(exp(x), spyres_math::crlibm::exp_rn(x)));
            x += 0.137_731;
        }
        assert!(worst < 1e-15, "worst {worst:e}");
    }

    /// Veltkamp split (no FMA): `a = hi + lo` with 26-bit halves.
    fn split(a: f64) -> (f64, f64) {
        let t = 134_217_729.0 * a; // 2^27 + 1
        let hi = t - (t - a);
        (hi, a - hi)
    }

    /// Dekker product: `a * b = p + e` exactly.
    fn two_prod(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        let (ah, al) = split(a);
        let (bh, bl) = split(b);
        let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
        (p, e)
    }

    /// `(hi, lo) * b` in double-double (relative error ~1e-32).
    fn dd_mul(h: f64, l: f64, b: f64) -> (f64, f64) {
        let (p, e) = two_prod(h, b);
        let e = e + l * b;
        let s = p + e;
        (s, e - (s - p))
    }

    /// Relative error of `c` as a cube root of `x`: `(c^3 - x) / (3 x)`,
    /// with `c^3` formed in double-double, so the reference adds no
    /// rounding at the 1e-16 level.
    fn cbrt_err(x: f64, c: f64) -> f64 {
        let (h, l) = two_prod(c, c);
        let (h, l) = dd_mul(h, l, c);
        (((h - x) + l) / (3.0 * x)).abs()
    }

    /// Relative error of `r` as `x^(-1/3)`: `(x r^3 - 1) / 3`.
    fn rcbrt_err(x: f64, r: f64) -> f64 {
        let (h, l) = two_prod(r, r);
        let (h, l) = dd_mul(h, l, r);
        let (h, l) = dd_mul(h, l, x);
        (((h - 1.0) + l) / 3.0).abs()
    }

    #[test]
    fn roots_are_within_1e_15_of_the_true_cube_root() {
        let (mut wc, mut wr): (f64, f64) = (0.0, 0.0);
        let mut x = 1e-300;
        while x < 1e300 {
            for k in 0..7 {
                let xx = x * (1.0 + 0.0123 * f64::from(k));
                wc = wc.max(cbrt_err(xx, cbrt(xx)));
                wr = wr.max(rcbrt_err(xx, rcbrt(xx)));
            }
            x *= 1.093_1;
        }
        eprintln!("worst cbrt {wc:e}, rcbrt {wr:e}");
        assert!(wc < 1e-15 && wr < 1e-15, "worst cbrt {wc:e}, rcbrt {wr:e}");
    }
}
