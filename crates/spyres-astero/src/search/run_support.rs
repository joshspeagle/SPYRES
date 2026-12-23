// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of remaining `astero/private/astero_run_support.f90`
//! parameter scaling helpers (`simplex_param`, `simplex_inverse`).

/// Upstream default `scale_simplex_params = .false.`
/// (`astero/private/astero_run_support.f90:30`).
pub const SCALE_SIMPLEX_PARAMS: bool = false;

/// Maps normalized simplex coordinate `x` to physical parameter value
/// (`astero/private/astero_run_support.f90:775-786`).
///
/// Uses `SCALE_SIMPLEX_PARAMS = false`, returning `x` verbatim just as upstream
/// does by default.
#[must_use]
pub fn simplex_param(x: f64, first: f64, min: f64, max: f64) -> f64 {
    simplex_param_scaled(x, first, min, max, SCALE_SIMPLEX_PARAMS)
}

/// Variant of [`simplex_param`] taking explicit `scale_simplex_params` flag to
/// cover both upstream branches (`astero/private/astero_run_support.f90:777-785`).
#[must_use]
pub fn simplex_param_scaled(
    x: f64,
    first: f64,
    min: f64,
    max: f64,
    scale_simplex_params: bool,
) -> f64 {
    if !scale_simplex_params {
        x
    } else if x > 0.0 {
        first + x * (max - first)
    } else {
        first + x * (first - min)
    }
}

/// Maps physical parameter value `param` back to simplex coordinate `x`
/// (`astero/private/astero_run_support.f90:789-808`).
///
/// Uses `SCALE_SIMPLEX_PARAMS = false`, returning `param` verbatim just as
/// upstream does by default.
#[must_use]
pub fn simplex_inverse(param: f64, first: f64, min: f64, max: f64) -> f64 {
    simplex_inverse_scaled(param, first, min, max, SCALE_SIMPLEX_PARAMS)
}

/// Variant of [`simplex_inverse`] taking explicit `scale_simplex_params` flag
/// (`astero/private/astero_run_support.f90:791-807`).
#[must_use]
pub fn simplex_inverse_scaled(
    param: f64,
    first: f64,
    min: f64,
    max: f64,
    scale_simplex_params: bool,
) -> f64 {
    if !scale_simplex_params {
        param
    } else if param > first {
        if max == first {
            1.0
        } else {
            (param - first) / (max - first)
        }
    } else if first == min {
        -1.0
    } else {
        (param - first) / (first - min)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        simplex_inverse, simplex_inverse_scaled, simplex_param,
        simplex_param_scaled,
    };

    #[test]
    fn smoke_simplex_param_and_inverse() {
        assert_eq!(simplex_param(1.25, 1.0, 0.8, 1.4), 1.25);
        assert_eq!(simplex_inverse(1.25, 1.0, 0.8, 1.4), 1.25);

        let p = simplex_param_scaled(0.5, 1.0, 0.8, 1.4, true);
        assert!((p - 1.2).abs() < 1.0e-14);
        let x = simplex_inverse_scaled(p, 1.0, 0.8, 1.4, true);
        assert!((x - 0.5).abs() < 1.0e-14);
        assert_eq!(simplex_inverse_scaled(1.2, 1.0, 0.8, 1.0, true), 1.0);
        assert_eq!(simplex_inverse_scaled(0.8, 1.0, 1.0, 1.4, true), -1.0);
    }
}
