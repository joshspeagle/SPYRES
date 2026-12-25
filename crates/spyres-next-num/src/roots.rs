// SPDX-License-Identifier: GPL-3.0-or-later
//! Correctly rounded `pow(x, 1/3)` and `pow(x, -1/3)` without `pow` (`#2228`).
//!
//! [`cbrt_rn`] and [`rcbrt_rn`] return exactly the bits of crlibm's
//! `pow_rn(x, 1.0 / 3.0)` and `pow_rn(x, -1.0 / 3.0)`, in about half the
//! time. The exponent is the double `c = f64(1/3) = 1/3 - delta` with
//! `delta = 2^-54 / 3` exactly, so the values are `x^(1/3) x^(-delta)` and
//! `x^(-1/3) x^(delta)`.
//!
//! # Method
//!
//! 1. **Starting root.** `x = 2^(3k + j) m`, `m` in `[1, 2)`, `j` in
//!    `{0, 1, 2}`. A 768-entry grid holds `(2^j m_i)^(-1/3)` (crlibm `pow`)
//!    and `ln(2^j m_i)` (crlibm `log`) at `m_i = 1 + (i + 1/2)/256`. With
//!    `v = (m - m_i) / m_i`, `|v| < 2^-9`, the guess is `r = grid * P(v) *
//!    2^-k`, `P` the degree-5 Taylor polynomial of `(1 + v)^(-1/3)`
//!    (truncation below `2^-60`). For the root itself `y0 = x r^2`.
//! 2. **Newton step in double-double.** For `x^(-1/3)`: `e = 1 - x r^3`
//!    and `r1 = r + r e / 3`. For `x^(1/3)`: `e = x - y0^3` and `y1 = y0 + e
//!    r^2 / 3`. The cube and `x` times the cube are formed as unevaluated
//!    sums with Dekker's error-free product (Veltkamp splitting, plain
//!    multiplications and additions; **no fused multiply-add** anywhere,
//!    so the bits are the same on every IEEE-754 machine). `1 - g` and
//!    `x - c` are exact (Sterbenz).
//! 3. **The `delta` factor.** `x^(∓delta) = 1 ∓ delta ln x + ...`, with
//!    `ln x = 3k ln 2 + ln(2^j m_i) + v - v^2/2 + v^3/3`.
//! 4. **One rounding.** `s = y0 + w`, `t` the exact remainder (`w` the sum
//!    of the Newton correction and the `delta` term, `|w| <= |y0|`, so
//!    `Fast2Sum` applies). `s` is returned only when `|t|` plus the error
//!    bound below is less than half the spacing on `t`'s side of `s`;
//!    then `s` is the correctly rounded value. Otherwise `None`, and the
//!    public functions call crlibm `pow`.
//!
//! # Error bound (relative to the result)
//!
//! | term | bound |
//! | :--- | :--- |
//! | starting root `u`: grid value, `P` truncation and evaluation, scaling | `|u| < 2^-48` (checked at run time: the Newton correction must be below `3.6e-15` of `y0`, else `None`) |
//! | Newton step: quadratic remainder `2u^2` (reciprocal) or `u^2` (root) | `2^-95` |
//! | Newton step: residual `e` in double-double (products error-free, one rounded low-order product near `2^-106`) | `2^-103` |
//! | Newton step: rounding of the correction `d` (a few ulp of `|d| < 2^-48`) and the `r^2` vs `1/y0^2` mismatch | `2^-97` |
//! | `delta` factor: `ln x` error (`v^4/4` with `|v| < 2^-9`, plus roundings, about `1e-9` absolute) times `delta` | `2^-85` |
//! | `delta` factor: dropped `(delta ln x)^2 / 2`, `|delta ln x| < 1.3e-14` | `2^-93` |
//! | `delta` factor: dropped `d * delta ln x` | `2^-94` |
//! | rounding of `y0 * delta ln x` and of `w` (`|w| < 2^-45`) | `2^-98` |
//!
//! Sum: below `2^-84`. The rounding test uses `2^-70` (`8.5e-22`), a
//! safety factor above `2^13`. Inputs within `2^-70` of a rounding
//! boundary go to crlibm: measured about 1 in 10^5 (1,090 and 1,070 of
//! 10^8 random inputs).
//!
//! # Range
//!
//! The fast path takes `x` in `[1e-270, 1e270]`. There every intermediate
//! (`r^3`, `x r^3`, `y0^3` and their split halves and error terms) is a
//! normal number, so Veltkamp splitting and Dekker's product are exact.
//! Zero, negative, subnormal, huge, infinite and NaN inputs go to crlibm.
//!
//! # Assumption
//!
//! The functions agree with crlibm `pow` bit for bit because both are
//! correctly rounded. crlibm `pow_rn` is designed to round correctly (its
//! accurate phase works to about `2^-120`), but that is not proven for
//! every input. If crlibm were wrong on some input in the fast-path range,
//! these functions would return the correctly rounded value and differ
//! from it there. No such input was found in the tests.

use crate::policy::{Exact, MathPolicy};

/// `x^(1/3)` with the bits of crlibm `pow_rn(x, 1.0 / 3.0)`.
#[must_use]
#[inline]
pub fn cbrt_rn(x: f64) -> f64 {
    third_power(x, false).unwrap_or_else(|| Exact::pow(x, 1.0 / 3.0))
}

/// `x^(-1/3)` with the bits of crlibm `pow_rn(x, -1.0 / 3.0)`.
#[must_use]
#[inline]
pub fn rcbrt_rn(x: f64) -> f64 {
    third_power(x, true).unwrap_or_else(|| Exact::pow(x, -1.0 / 3.0))
}

/// `1/3 - f64(1/3) = 2^-54 / 3` (as a double; needed to about 1e-9).
const DELTA_THIRD: f64 = 1.850_371_707_708_594e-17;

/// Relative error allowance of the rounding test: `2^-70`.
const ROUND_GUARD: f64 = 8.470_329_472_543_003e-22;

/// Veltkamp split: `a = hi + lo` with 26-bit halves.
#[inline]
fn split(a: f64) -> (f64, f64) {
    let t = 134_217_729.0 * a; // 2^27 + 1
    let hi = t - (t - a);
    (hi, a - hi)
}

/// Dekker product: `a * b = p + e` exactly (no overflow or underflow).
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// Starting-root grid (see the module docs).
struct Grid {
    rc: [[f64; 256]; 3],
    ln: [[f64; 256]; 3],
    inv_m: [f64; 256],
}

fn grid() -> &'static Grid {
    static G: std::sync::OnceLock<Box<Grid>> = std::sync::OnceLock::new();
    G.get_or_init(|| {
        let mut g = Box::new(Grid {
            rc: [[0.0; 256]; 3],
            ln: [[0.0; 256]; 3],
            inv_m: [0.0; 256],
        });
        for iu in 0..256_u16 {
            let i = usize::from(iu);
            let m = 1.0 + (f64::from(iu) + 0.5) / 256.0;
            g.inv_m[i] = 1.0 / m;
            for j in 0..3 {
                let xm = m * f64::from(1u8 << j);
                g.rc[j][i] = Exact::pow(xm, -1.0 / 3.0);
                g.ln[j][i] = Exact::ln(xm);
            }
        }
        g
    })
}

/// The fast path: `pow(x, f64(1/3))` (`recip = false`) or `pow(x,
/// f64(-1/3))` (`recip = true`) rounded to nearest, or `None` outside the
/// range or near a rounding boundary.
#[must_use]
#[inline]
#[allow(
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub fn third_power(x: f64, recip: bool) -> Option<f64> {
    if !(1.0e-270..=1.0e270).contains(&x) {
        return None;
    }
    // Starting root and ln x from the grid.
    let g = grid();
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let k = e.div_euclid(3);
    let j = (e - 3 * k) as usize;
    let i = ((bits >> 44) & 0xff) as usize;
    let m =
        f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let mi = f64::from_bits(
        0x3ff0_0000_0000_0000 | ((i as u64) << 44) | (1u64 << 43),
    );
    let v = (m - mi) * g.inv_m[i];
    let p = 1.0
        + v * (-1.0 / 3.0
            + v * (2.0 / 9.0
                + v * (-14.0 / 81.0
                    + v * (35.0 / 243.0 + v * (-91.0 / 729.0)))));
    let scale = f64::from_bits(((1023 - k) as u64) << 52);
    let r = g.rc[j][i] * p * scale;
    let ln_x = f64::from(3 * k) * core::f64::consts::LN_2
        + g.ln[j][i]
        + v * (1.0 + v * (-0.5 + v * (1.0 / 3.0)));
    // Newton step with the residual in double-double.
    let (y0, d) = if recip {
        let (a, b) = two_prod(r, r);
        let (c, dd) = two_prod(a, r);
        let f = b * r;
        let (gx, h) = two_prod(x, c);
        let kx = x * (dd + f);
        let e = (1.0 - gx) - (h + kx);
        (r, r * e * (1.0 / 3.0))
    } else {
        let y0 = x * r * r;
        let (a, b) = two_prod(y0, y0);
        let (c, dd) = two_prod(a, y0);
        let f = b * y0;
        let e = (x - c) - (dd + f);
        (y0, e * (r * r) * (1.0 / 3.0))
    };
    if d.is_nan() || d.abs() > y0 * 3.6e-15 {
        return None;
    }
    // delta factor and one rounding.
    let eps = DELTA_THIRD * ln_x;
    let w = if recip { d + y0 * eps } else { d - y0 * eps };
    let s = y0 + w;
    let t = w - (s - y0);
    let sb = s.to_bits();
    let ulp = f64::from_bits(sb + 1) - s;
    let half = if t < 0.0 && sb.trailing_zeros() >= 52 {
        0.25 * ulp
    } else {
        0.5 * ulp
    };
    (t.abs() + s * ROUND_GUARD < half).then_some(s)
}

#[cfg(test)]
#[allow(clippy::many_single_char_names, clippy::float_cmp)]
mod tests {
    use super::{cbrt_rn, rcbrt_rn, third_power};
    use crate::policy::{Exact, MathPolicy};

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn check(x: f64) {
        assert_eq!(
            cbrt_rn(x).to_bits(),
            Exact::pow(x, 1.0 / 3.0).to_bits(),
            "cbrt {x:e}"
        );
        assert_eq!(
            rcbrt_rn(x).to_bits(),
            Exact::pow(x, -1.0 / 3.0).to_bits(),
            "rcbrt {x:e}"
        );
    }

    #[test]
    fn random_inputs_give_the_bits_of_crlibm_pow() {
        let mut s = 0x9e37_79b9_7f4a_7c15;
        for n in 0..500_000_u32 {
            let u = xorshift(&mut s);
            let x = if n % 2 == 0 {
                // Whole fast-path range and beyond: 2^-1000..2^1000.
                f64::from_bits(
                    (((u >> 52) % 2000 + 23) << 52)
                        | (u & 0x000f_ffff_ffff_ffff),
                )
            } else {
                // 2^-5..2^11, the values the network meets.
                f64::from_bits(
                    (((u >> 60) + 1018) << 52) | (u & 0x000f_ffff_ffff_ffff),
                )
            };
            check(x);
        }
    }

    /// `x` whose `x^(±f64(1/3))` lies within about 1/6 ulp of `y + h`
    /// (`h` a multiple of ulp(y)/2), with the `delta` shift of the
    /// exponent included; the caller also tries the neighbours of `x`.
    fn preimage(y: f64, h: f64, recip: bool) -> f64 {
        use super::{two_prod, DELTA_THIRD};
        // y^3 = c + cl exactly enough (double-double).
        let (a, b) = two_prod(y, y);
        let (c, d) = two_prod(a, y);
        let cl = d + b * y;
        let ln_mu = Exact::ln(y + h);
        if recip {
            // mu^-3 (1 + eta), eta = -9 delta ln mu; mu^-3 = y^-3 (1 - 3h/y).
            let q0 = 1.0 / c;
            let (p, pe) = two_prod(q0, c);
            let res = ((1.0 - p) - pe) - q0 * cl;
            let q_lo = q0 * res;
            let eta = -9.0 * DELTA_THIRD * ln_mu;
            q0 + (q_lo + q0 * (eta - 3.0 * h / y))
        } else {
            // mu^3 (1 + eta), eta = 9 delta ln mu; mu^3 = y^3 + 3 y^2 h.
            let eta = 9.0 * DELTA_THIRD * ln_mu;
            c + (cl + 3.0 * a * h + c * eta)
        }
    }

    #[test]
    fn inputs_near_rounding_boundaries_give_the_bits_of_crlibm_pow() {
        // Inputs whose result sits near a double (h = 0) or near a midpoint
        // between neighbouring doubles (h = ulp/2, the rounding boundary),
        // and the four nearest doubles around each. Rounding x to a double
        // leaves the result about 1/6 ulp from the target at best, so these
        // probe the test's margin, not the rare inputs closer than 2^-70.
        // SPYRES_ROOTS_BOUNDARY_N raises the count for a recorded long run.
        let n: u32 = std::env::var("SPYRES_ROOTS_BOUNDARY_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40_000);
        let mut s = 0x2545_f491_4f6c_dd1d;
        for _ in 0..n {
            let u = xorshift(&mut s);
            let y = f64::from_bits(
                (((u >> 60) + 1016) << 52) | (u & 0x000f_ffff_ffff_ffff),
            );
            let half = 0.5 * (f64::from_bits(y.to_bits() + 1) - y);
            for h in [0.0, half] {
                for recip in [false, true] {
                    let x = preimage(y, h, recip).to_bits();
                    // The construction must hit its target: y, or y / its
                    // upper neighbour for the midpoint.
                    let got = if recip {
                        rcbrt_rn(f64::from_bits(x))
                    } else {
                        cbrt_rn(f64::from_bits(x))
                    };
                    let yn = f64::from_bits(y.to_bits() + 1);
                    let yp = f64::from_bits(y.to_bits() - 1);
                    assert!(
                        got == y || got == yn || (h == 0.0 && got == yp),
                        "target missed"
                    );
                    for off in [-2_i64, -1, 0, 1, 2] {
                        check(f64::from_bits(x.wrapping_add_signed(off)));
                    }
                }
            }
        }
    }

    #[test]
    fn special_inputs_fall_back_to_crlibm() {
        for x in [
            0.0,
            -0.0,
            -1.0,
            1e-310,
            5e-324,
            1e300,
            f64::INFINITY,
            f64::NAN,
            f64::MAX,
        ] {
            assert!(
                third_power(x, false).is_none()
                    && third_power(x, true).is_none()
            );
            assert_eq!(
                cbrt_rn(x).to_bits(),
                Exact::pow(x, 1.0 / 3.0).to_bits()
            );
            assert_eq!(
                rcbrt_rn(x).to_bits(),
                Exact::pow(x, -1.0 / 3.0).to_bits()
            );
        }
        assert_eq!(cbrt_rn(1.0), 1.0);
        assert_eq!(
            rcbrt_rn(8.0).to_bits(),
            Exact::pow(8.0, -1.0 / 3.0).to_bits()
        );
    }
}
