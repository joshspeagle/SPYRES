// SPDX-License-Identifier: GPL-3.0-only
//! GYRE waves and modes: `wave_t` (`mode/wave_m.fypp`), its construction
//! from the radial BVP (`rad/rad_bvp_m.fypp:152-339`), and `mode_t` with
//! radial classification (`mode/mode_m.fypp:79-317`).

mod classify;
mod wave;
mod wave_integrals;

pub use classify::{
    find_turn_parfait, rad_wave_hom, rad_wave_inhom, rad_wave_y, Mode,
};
pub use wave::Wave;

use spyres_math::{f_max_mesa, f_min_mesa};

pub(super) fn sq(x: f64) -> f64 {
    x * x
}

/// gfortran's masked `MINVAL` (`min = true`) or `MAXVAL` of `x` with
/// `MASK = x /= 0` as `wave_m.o` compiles it for `dx_min`/`dx_max`.
pub(super) fn masked_extremum(x: &[f64], min: bool) -> f64 {
    let mut seen_nan = false;
    let mut start = None;
    for (i, &v) in x.iter().enumerate() {
        if v != 0.0 {
            let ok = if min {
                v <= f64::INFINITY
            } else {
                v >= f64::NEG_INFINITY
            };
            if ok {
                start = Some(i);
                break;
            }
            seen_nan = true;
        }
    }
    let Some(i0) = start else {
        return if seen_nan {
            f64::from_bits(0x7FF8_0000_0000_0000)
        } else if min {
            f64::MAX
        } else {
            -f64::MAX
        };
    };
    let mut limit = x[i0];
    for &v in &x[i0 + 1..] {
        if v != 0.0 {
            limit = if min {
                f_min_mesa(v, limit)
            } else {
                f_max_mesa(v, limit)
            };
        }
    }
    limit
}
