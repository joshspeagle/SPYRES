// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired `rates/private/ratelib.f90` utilities, Mazurek (1973) `ni56`
//! electron-capture evaluator, and N14 electron-capture estimate.

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::ONE_THIRD;

use crate::tfactors::TFactors;
use crate::types::{RatesError, DEFAULT_REACLIB_MIN_T9};

use super::LOW_T9_CUTOFF;

const MAZUREK_R_KNOTS: [f64; 6] = [6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
const MAZUREK_T_KNOTS: [f64; 7] = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0];

// Mazurek (1973) log10(rate) and log10(neutrino loss) tables (`datn(ii, ik, ij)`
// indexed as `[ii][ij][ik]` where `ii` is quantity 0..2, `ij` is T9 knot 0..7,
// and `ik` is log10(rho*Ye) knot 0..6, matching `ratelib.f90:4334-4349`).
#[rustfmt::skip]
const MAZUREK_DATN: [[[f64; 6]; 7]; 2] = [
    [
        [-3.98, -2.84, -1.41, 0.20, 1.89, 3.63],
        [-3.45, -2.62, -1.32, 0.22, 1.89, 3.63],
        [-2.68, -2.30, -1.19, 0.27, 1.91, 3.62],
        [-2.04, -1.87, -1.01, 0.34, 1.94, 3.62],
        [-1.50, -1.41, -0.80, 0.45, 1.99, 3.60],
        [-1.00, -0.95, -0.54, 0.60, 2.06, 3.58],
        [-0.52, -0.49, -0.21, 0.79, 2.15, 3.55],
    ],
    [
        [-3.68, -2.45, -0.80, 1.12, 3.13, 5.19],
        [-2.91, -2.05, -0.64, 1.16, 3.14, 5.18],
        [-1.95, -1.57, -0.40, 1.24, 3.16, 5.18],
        [-1.16, -0.99, -0.11, 1.37, 3.20, 5.18],
        [-0.48, -0.40,  0.22, 1.54, 3.28, 5.16],
        [ 0.14,  0.19,  0.61, 1.78, 3.38, 5.14],
        [ 0.75,  0.78,  1.06, 2.07, 3.51, 5.11],
    ],
];

/// Precomputed cubic Lagrange denominators for [`mazurek`]
/// (`rates_def.f90:633`, `ratelib.f90:4290-4309`).
///
/// Indices `0..3` for density weights correspond to Fortran `k = 2..=4`;
/// indices `0..4` for temperature weights correspond to Fortran `j = 2..=5`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MazurekCoeffs {
    /// Density grid $\log_{10}(\rho Y_e)$ knots (`[6..=11]`).
    pub rv: [f64; 6],
    /// Temperature grid $T_9$ knots (`[2, 4, 6, 8, 10, 12, 14]`).
    pub tv: [f64; 7],
    /// Density cubic Lagrange basis inverse denominators for node $k - 1$.
    pub rfdm: [f64; 3],
    /// Density cubic Lagrange basis inverse denominators for node $k$.
    pub rfd0: [f64; 3],
    /// Density cubic Lagrange basis inverse denominators for node $k + 1$.
    pub rfd1: [f64; 3],
    /// Density cubic Lagrange basis inverse denominators for node $k + 2$.
    pub rfd2: [f64; 3],
    /// Temperature cubic Lagrange basis inverse denominators for node $j - 1$.
    pub tfdm: [f64; 4],
    /// Temperature cubic Lagrange basis inverse denominators for node $j$.
    pub tfd0: [f64; 4],
    /// Temperature cubic Lagrange basis inverse denominators for node $j + 1$.
    pub tfd1: [f64; 4],
    /// Temperature cubic Lagrange basis inverse denominators for node $j + 2$.
    pub tfd2: [f64; 4],
}

impl Default for MazurekCoeffs {
    fn default() -> Self {
        mazurek_init()
    }
}

/// Evaluates a single 7-parameter REACLIB exponential rate term
/// (`rates/private/ratelib.f90:4226-4252`, `do_reaclib`).
///
/// Returns `Ok(0.0)` when `tf.t9 < DEFAULT_REACLIB_MIN_T9`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the evaluated exponential is
/// non-finite (`NaN` or `+/-inf`), corresponding to MESA `is_bad(term)`.
#[must_use = "rate evaluation has no side effects unless checked"]
pub fn do_reaclib(
    tf: &TFactors,
    a1: f64,
    a2: f64,
    a3: f64,
    a4: f64,
    a5: f64,
    a6: f64,
    a7: f64,
) -> Result<f64, RatesError> {
    if tf.t9 < DEFAULT_REACLIB_MIN_T9 {
        return Ok(0.0);
    }
    let exponent = a1
        + a2 * tf.t9i
        + a3 * tf.t9i13
        + a4 * tf.t913
        + a5 * tf.t9
        + a6 * tf.t953
        + a7 * tf.ln_t9;
    let term = spyres_math::exp(exponent);
    if !term.is_finite() {
        return Err(RatesError::InvalidTableData(format!(
            "do_reaclib non-finite term={term} for exponent={exponent} at t9={}",
            tf.t9
        )));
    }
    Ok(term)
}

#[inline]
fn lagrange4_inv_denoms(knots: &[f64], k: usize) -> (f64, f64, f64, f64) {
    let x_m = knots[k - 1];
    let x_0 = knots[k];
    let x_1 = knots[k + 1];
    let x_2 = knots[k + 2];
    (
        1.0 / ((x_m - x_0) * (x_m - x_1) * (x_m - x_2)),
        1.0 / ((x_0 - x_m) * (x_0 - x_1) * (x_0 - x_2)),
        1.0 / ((x_1 - x_m) * (x_1 - x_0) * (x_1 - x_2)),
        1.0 / ((x_2 - x_m) * (x_2 - x_0) * (x_2 - x_1)),
    )
}

/// Initializes Mazurek (1973) Lagrange interpolation grids and basis weights
/// (`rates/private/ratelib.f90:4290-4309`, `mazurek_init`).
#[must_use]
pub fn mazurek_init() -> MazurekCoeffs {
    let rv = MAZUREK_R_KNOTS;
    let tv = MAZUREK_T_KNOTS;
    let mut rfdm = [0.0; 3];
    let mut rfd0 = [0.0; 3];
    let mut rfd1 = [0.0; 3];
    let mut rfd2 = [0.0; 3];
    for idx in 0..3 {
        // Fortran `k = 2..=4` -> 0-based central knot `k_zero = idx + 1`.
        let (dm, d0, d1, d2) = lagrange4_inv_denoms(&rv, idx + 1);
        rfdm[idx] = dm;
        rfd0[idx] = d0;
        rfd1[idx] = d1;
        rfd2[idx] = d2;
    }

    let mut tfdm = [0.0; 4];
    let mut tfd0 = [0.0; 4];
    let mut tfd1 = [0.0; 4];
    let mut tfd2 = [0.0; 4];
    for idx in 0..4 {
        // Fortran `j = 2..=5` -> 0-based central knot `j_zero = idx + 1`.
        let (dm, d0, d1, d2) = lagrange4_inv_denoms(&tv, idx + 1);
        tfdm[idx] = dm;
        tfd0[idx] = d0;
        tfd1[idx] = d1;
        tfd2[idx] = d2;
    }

    MazurekCoeffs {
        rv,
        tv,
        rfdm,
        rfd0,
        rfd1,
        rfd2,
        tfdm,
        tfd0,
        tfd1,
        tfd2,
    }
}

/// Evaluates Mazurek's (1973) bicubic Lagrange fits for the ${}^{56}\mathrm{Ni}$
/// electron-capture rate `rn56ec` ($\mathrm{s^{-1}}$) and neutrino loss rate
/// `sn56ec` ($\mathrm{erg\,g^{-1}\,s^{-1}}$), returning `(rn56ec, sn56ec)`
/// (`rates/private/ratelib.f90:4311-4393`, `mazurek`).
#[must_use]
pub fn mazurek(
    coeffs: &MazurekCoeffs,
    btemp: f64,
    bden: f64,
    y56: f64,
    ye: f64,
) -> (f64, f64) {
    if btemp * 1.0e-9 < LOW_T9_CUTOFF {
        return (0.0, 0.0);
    }
    if btemp < 2.0e9 || bden * ye < 1.0e6 {
        return (0.0, 0.0);
    }

    // Upstream `ratelib.f90:4358-4359` lowers in `ratelib.o`
    // (`__ratelib_MOD_mazurek`) to `minsd .LC47(%rip), %xmm0` at `0xaa5`
    // (`src = 1.4e10`, `dst = btemp`) and `minsd .LC48(%rip), %xmm0` at `0xada`
    // (`src = 11.0`, `dst = log10(bden*ye)`) followed by
    // `maxsd .LC14(%rip), %xmm0` at `0xae2` (`src = 6.0`).
    let t9 = f_min_mesa(btemp, 1.4e10) * 1.0e-9;
    let r = f_max_mesa(f_min_mesa(spyres_math::log10(bden * ye), 11.0), 6.0);
    // Fortran `jp = min(max(2, int(0.5d0*t9)), 5)` -> 0-based `j_zero` in `1..=4`,
    // `tfd_idx = jp - 2` in `0..=3`.
    let jp = ((0.5 * t9) as i32).clamp(2, 5) as usize;
    // Fortran `kp = min(max(2, int(r)-5), 4)` -> 0-based `k_zero` in `1..=3`,
    // `rfd_idx = kp - 2` in `0..=2`.
    let kp = ((r as i32) - 5).clamp(2, 4) as usize;
    let r_idx = kp - 2;
    let t_idx = jp - 2;

    let rfm = r - coeffs.rv[kp - 2];
    let rf0 = r - coeffs.rv[kp - 1];
    let rf1 = r - coeffs.rv[kp];
    let rf2 = r - coeffs.rv[kp + 1];
    let dfacm = rf0 * rf1 * rf2 * coeffs.rfdm[r_idx];
    let dfac0 = rfm * rf1 * rf2 * coeffs.rfd0[r_idx];
    let dfac1 = rfm * rf0 * rf2 * coeffs.rfd1[r_idx];
    let dfac2 = rfm * rf0 * rf1 * coeffs.rfd2[r_idx];

    let tfm = t9 - coeffs.tv[jp - 2];
    let tf0 = t9 - coeffs.tv[jp - 1];
    let tf1 = t9 - coeffs.tv[jp];
    let tf2 = t9 - coeffs.tv[jp + 1];
    let tfacm = tf0 * tf1 * tf2 * coeffs.tfdm[t_idx];
    let tfac0 = tfm * tf1 * tf2 * coeffs.tfd0[t_idx];
    let tfac1 = tfm * tf0 * tf2 * coeffs.tfd1[t_idx];
    let tfac2 = tfm * tf0 * tf1 * coeffs.tfd2[t_idx];

    let mut rnt = [0.0; 2];
    for jr in 0..2 {
        let mut rne_vals = [0.0; 4];
        for (offset, slot) in rne_vals.iter_mut().enumerate() {
            let jd = (jp - 2) + offset;
            *slot = dfacm * MAZUREK_DATN[jr][jd][kp - 2]
                + dfac0 * MAZUREK_DATN[jr][jd][kp - 1]
                + dfac1 * MAZUREK_DATN[jr][jd][kp]
                + dfac2 * MAZUREK_DATN[jr][jd][kp + 1];
        }
        rnt[jr] = tfacm * rne_vals[0]
            + tfac0 * rne_vals[1]
            + tfac1 * rne_vals[2]
            + tfac2 * rne_vals[3];
    }

    let rn56ec = spyres_math::exp10(rnt[0]);
    let sn56ec = 6.022_548e23 * 8.186_83e-7 * y56 * spyres_math::exp10(rnt[1]);
    (rn56ec, sn56ec)
}

/// Estimates the degenerate electron-capture rate on ${}^{14}\mathrm{N}$ in
/// $\mathrm{s^{-1}}$ from Lars Bildsten's fitting formula
/// (`rates/private/ratelib.f90:4396-4454`, `n14_electron_capture_rate`).
#[must_use]
pub fn n14_electron_capture_rate(temp: f64, rho: f64, ue: f64) -> f64 {
    let q = 667.479;
    let amc2 = 510.999;
    let amultip = 0.693 / 1.104e9;
    let al92 = spyres_math::log(9.0 / 2.0);
    let t8 = temp / 1.0e8;
    let x = 8.617 * t8 / q;

    let xfer = spyres_math::pow(rho / (0.9739e6 * ue), ONE_THIRD);
    let ef = spyres_math::f_mul_mesa(
        amc2,
        spyres_math::f_sqrt_mesa(spyres_math::f_add_mesa(
            1.0,
            spyres_math::f_mul_mesa(xfer, xfer),
        )),
    );
    let y = ef / q;
    let guess = if y < (1.0 + al92 * x) {
        let aa = (y - 1.0) / x;
        2.0 * x * x * x * spyres_math::exp(aa)
    } else {
        spyres_math::pow3(y - 1.0 + (3.0 - al92) * x) / 3.0
    };
    guess * amultip
}
