// SPDX-License-Identifier: LGPL-2.1-or-later
//! Deterministic transcription of glibc 2.39's `cabs` -> `hypot` path
//! (`cabs@@GLIBC_2.2.5` -> `__hypot_finite@GLIBC_2.15`,
//! `sysdeps/ieee754/dbl-64/e_hypot.c`), as dispatched in host `libm.so.6`
//! (`Ubuntu GLIBC 2.39-0ubuntu8.8`) on `x86_64` Linux (`#198`, `#823`,
//! `#198`).
//!
//! Unlike `log`, `exp`, and `pow`, glibc 2.39 `hypot` / `cabs` has no FMA or
//! AVX2 `ifunc` variant on `x86_64` and uses no lookup tables: every step is an
//! uncontracted IEEE-754 binary64 arithmetic operation or `u64` signaling-NaN
//! check following the compiled instruction stream of `__hypot_finite`
//! (`0x28450..0x2880e` in `libm.so.6`). `NaN` results reproduce `x86_64` SSE2
//! `addsd` propagation (the first `NaN` operand, quieted).

const QUIET_BIT: u64 = 0x0008_0000_0000_0000;
/// `0x1p511`: upper threshold requiring scale-down by `2^-600` (`LARGE_VAL`).
const LARGE_VAL: f64 = f64::from_bits(0x5fe0_0000_0000_0000);
/// `0x1p-459`: lower threshold requiring scale-up by `2^600` (`TINY_VAL`).
const TINY_VAL: f64 = f64::from_bits(0x2340_0000_0000_0000);
/// `0x1p-54`: aspect-ratio cutoff (`b <= a * 2^-54` returns `a + b`).
const EPS: f64 = f64::from_bits(0x3c90_0000_0000_0000);
/// `0x1p54`: reciprocal aspect-ratio cutoff (`a >= b * 2^54` returns `a + b`).
const INV_EPS: f64 = f64::from_bits(0x4350_0000_0000_0000);
/// `0x1p-600`: down-scaling factor preventing square overflow.
const SCALE_DOWN: f64 = f64::from_bits(0x1a70_0000_0000_0000);
/// `0x1p600`: up-scaling factor preventing square underflow.
const SCALE_UP: f64 = f64::from_bits(0x6570_0000_0000_0000);

#[inline]
const fn issignaling(x: f64) -> bool {
    let b = x.to_bits();
    ((b ^ QUIET_BIT).wrapping_shl(1)) > 0xfff0_0000_0000_0000
}

#[inline]
const fn quieted(x: f64) -> f64 {
    f64::from_bits(x.to_bits() | QUIET_BIT)
}

#[inline]
fn sse_add(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        quieted(x)
    } else if y.is_nan() {
        quieted(y)
    } else {
        x + y
    }
}

/// Core `__hypot_finite` high-low square-root refinement on ordered finite
/// operands `a >= b > 0` scaled safely away from overflow/underflow.
#[inline]
fn hypot_kernel(a: f64, b: f64) -> f64 {
    let y = (a * a + b * b).sqrt();
    let two_b = b + b;
    let sum = if two_b >= y {
        let h = y - b;
        let t1 = (h + h - a) * a;
        let dbl_diff = (a - b) + (a - b);
        let t2 = h * (h - dbl_diff);
        t1 + t2
    } else {
        let h = y - a;
        let t1 = (h + h) * (a - two_b);
        let t2 = (4.0 * h - b) * b + h * h;
        t1 + t2
    };
    y - sum / (y + y)
}

/// Compute `hypot(x, y)` (`cabs(x + i y)`) bit-identically to host `glibc 2.39`
/// (`Ubuntu GLIBC 2.39-0ubuntu8.8` `libm.so.6`, `__hypot_finite`).
#[must_use]
pub fn hypot(x: f64, y: f64) -> f64 {
    let ax = x.abs();
    let ay = y.abs();
    if ax > f64::MAX || ax.is_nan() || ay > f64::MAX || ay.is_nan() {
        let x_inf = !ax.is_nan() && ax > f64::MAX;
        let y_inf = !ay.is_nan() && ay > f64::MAX;
        if (x_inf || y_inf) && !issignaling(x) && !issignaling(y) {
            return f64::INFINITY;
        }
        return sse_add(x, y);
    }

    let (a, b) = if ay > ax { (ay, ax) } else { (ax, ay) };
    if a > LARGE_VAL {
        if a * EPS >= b {
            return a + b;
        }
        return hypot_kernel(a * SCALE_DOWN, b * SCALE_DOWN) * SCALE_UP;
    }
    if b < TINY_VAL {
        if a >= b * INV_EPS {
            return a + b;
        }
        return hypot_kernel(a * SCALE_UP, b * SCALE_UP) * SCALE_DOWN;
    }
    if a * EPS >= b {
        return a + b;
    }
    hypot_kernel(a, b)
}
