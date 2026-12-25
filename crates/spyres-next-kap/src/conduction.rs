// SPDX-License-Identifier: GPL-3.0-or-later
//! Electron conduction opacity (Potekhin table with the Blouin et al. 2020
//! correction), with the constants of each call computed once (#2225, K4).
//!
//! Same operations, in the same order, on the same inputs as the frozen
//! `do_electron_conduction_blouin` (`kap/private/condint.f90`), so the
//! result is bit-identical. What changes is structure:
//! - `sin`/`cos` of the four constant Blouin angles, `log10 2`, `log10 3`
//!   and `log10(16 sigma / 3)` are computed once per provider;
//! - `log10(zbar)` is computed once per zone and shared by the Potekhin
//!   metallicity lookup and the Blouin H/He fractions;
//! - the Potekhin grid cell is found by arithmetic on the uniform grid,
//!   then checked against the frozen search conditions.

// Names follow the frozen code; negated comparisons send NaN to the frozen
// route on purpose.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::neg_cmp_op_on_partial_ord
)]

use spyres_autodiff::{f_max_mesa, f_min_mesa, AutoDiffReal2VarOrder1 as Ad};
use spyres_const::{BOLTZ_SIGMA, ILN10};
use spyres_kap::conduction::{potekhin_table, PotekhinTable};
use spyres_kap::spline::do_kap_interpolations;
use spyres_kap::KapError;
use spyres_math::exp10;

use crate::bicubic::{self, accumulate, Cell};

const NUM_LOG_RHOS: usize = 71;
const NUM_LOG_TS: usize = 29;
const NUM_LOG_ZS: usize = 15;

/// One Blouin correction's constants (`condint.f90`).
#[derive(Debug, Clone, Copy)]
struct Blouin {
    log10_a: f64,
    inv_st2: f64,
    inv_sr2: f64,
    log_rho0: f64,
    log_t0: f64,
    sin_a: f64,
    cos_a: f64,
    sig_t: f64,
    sig_rho: f64,
    a: f64,
    b: f64,
}

impl Blouin {
    fn new(
        log_rho0: f64,
        log_t0: f64,
        alpha: f64,
        sig_t: f64,
        sig_rho: f64,
        a: f64,
        b: f64,
    ) -> Self {
        Self {
            log10_a: spyres_math::log10(a),
            inv_st2: 1.0 / (sig_t * sig_t),
            inv_sr2: 1.0 / (sig_rho * sig_rho),
            log_rho0,
            log_t0,
            sin_a: spyres_math::sin(alpha),
            cos_a: spyres_math::cos(alpha),
            sig_t,
            sig_rho,
            a,
            b,
        }
    }

    /// The log correction as a jet in `(ln rho, ln T)`.
    fn corr(&self, log_rho_ad: Ad, log_t_ad: Ad) -> Ad {
        let rhostar = log_rho_ad - self.log_rho0;
        let tstar = log_t_ad - self.log_t0;
        let term1 = (tstar * self.cos_a + rhostar * self.sin_a).pow2()
            / (self.sig_t * self.sig_t);
        let term2 = (tstar * self.sin_a - rhostar * self.cos_a).pow2()
            / (self.sig_rho * self.sig_rho);
        let g = self.a * (-term1 - term2).exp();
        let h = 0.5 * (self.b * (g - 0.5)).tanh() + 0.5;
        -(1.0 + g * h).ln()
    }
}

impl Blouin {
    /// The log correction and its partials in `(ln rho, ln T)`, in closed
    /// form (#2225, K5): `h = 1/(1 + exp(-2y))` for `0.5 tanh(y) + 0.5`, and
    /// `ln(1 + g h)` as the frozen code (only its absolute error matters: it
    /// is added to `ln kap`, and `log1p` costs eight times as much).
    ///
    /// `skip_log10` is `log10` of a bound on how much the correction can move
    /// the final opacity, apart from the factors `g = a exp(-q)` and `1 + (1 +
    /// 2b) |dq|` (see
    /// [`Conduction::eval_fast`]); when `log10 g + skip_log10 < -17` the
    /// correction is skipped (zero).
    #[allow(clippy::similar_names)]
    fn corr_closed(
        &self,
        log_rho: f64,
        log_t: f64,
        skip_log10: f64,
    ) -> (f64, f64, f64) {
        let rhostar = log_rho - self.log_rho0;
        let tstar = log_t - self.log_t0;
        let u = tstar * self.cos_a + rhostar * self.sin_a;
        let v = tstar * self.sin_a - rhostar * self.cos_a;
        let q = u * u * self.inv_st2 + v * v * self.inv_sr2;
        // d/d ln rho and d/d ln T of q (log10 arguments: factor 1/ln 10).
        let qr = 2.0
            * (u * self.sin_a * self.inv_st2 - v * self.cos_a * self.inv_sr2)
            * ILN10;
        let qt = 2.0
            * (u * self.cos_a * self.inv_st2 + v * self.sin_a * self.inv_sr2)
            * ILN10;
        // With g <= 1: |ln(1 + g h)| <= g and each partial is at most
        // g (1 + 2b) |dq|.
        if skip_log10.is_finite() {
            let log10_g = self.log10_a - q * ILN10;
            let dq = (1.0 + 2.0 * self.b) * (qr.abs() + qt.abs());
            if log10_g < 0.0
                && log10_g + skip_log10 + log10_upper(1.0 + dq) < -17.0
            {
                return (0.0, 0.0, 0.0);
            }
        }
        let g = self.a * spyres_math::exp(-q);
        let h = 1.0 / (1.0 + spyres_math::exp(-2.0 * self.b * (g - 0.5)));
        let s = g * h;
        // d(g h)/dx = dg (h + g dh/dg), dh/dg = 2 b h (1 - h), dg = -g dq.
        let ds_dq = -g * (h + g * 2.0 * self.b * h * (1.0 - h));
        let k = -1.0 / (1.0 + s);
        (-spyres_math::log(1.0 + s), k * ds_dq * qr, k * ds_dq * qt)
    }
}

/// `log10 6`.
const LOG10_6: f64 = 0.778_151_250_383_643_6;

/// An upper bound on `log10 x` for finite `x >= 1` from its binary exponent
/// (`+inf` otherwise).
fn log10_upper(x: f64) -> f64 {
    // `log10(2) = 0.3010299956639812`, exact IEEE-754 `f64`; absent from
    // frozen `spyres_const`.
    const LOG10_2: f64 = f64::from_bits(0x3fd3_4413_509f_79ff);
    if !(x >= 1.0 && x.is_finite()) {
        return f64::INFINITY;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let e = ((x.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    #[allow(clippy::cast_precision_loss)]
    let r = (e + 1) as f64 * LOG10_2;
    r
}

/// Conduction opacity with per-provider constants.
#[allow(missing_debug_implementations)]
pub struct Conduction {
    tbl: &'static PotekhinTable,
    h: Blouin,
    he: Blouin,
    log10_2: f64,
    log10_3: f64,
    log10_16sig3: f64,
    uniform: Option<((f64, f64), (f64, f64))>,
}

impl Conduction {
    /// Loads the Potekhin table and the constants.
    ///
    /// # Errors
    ///
    /// When the Potekhin table cannot be loaded.
    pub fn new() -> Result<Self, KapError> {
        let tbl = potekhin_table()?;
        let uniform =
            uniform_step(&tbl.log_rhos).zip(uniform_step(&tbl.log_ts));
        Ok(Self {
            tbl,
            h: Blouin::new(5.45, 8.40, -0.52, 0.45, 5.14, 2.0, 10.0),
            he: Blouin::new(6.50, 8.57, -0.46, 0.55, 6.20, 1.25, 2.5),
            log10_2: spyres_math::log10(2.0_f64),
            log10_3: spyres_math::log10(3.0_f64),
            log10_16sig3: spyres_math::log10(16.0 * BOLTZ_SIGMA / 3.0),
            uniform,
        })
    }

    /// `do_electron_conduction_blouin(zbar, log_rho, log_t)`: `(kap_ec,
    /// dlnkap_dln_rho, dlnkap_dln_t)`.
    ///
    /// # Errors
    ///
    /// As the frozen function (a failed metallicity lookup).
    #[allow(clippy::similar_names)]
    pub fn eval(
        &self,
        zbar: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        // `log10(max(zbar, 1e-30))` is `log10(zbar)` for every zbar >= 1e-30,
        // the only case where the Blouin branch below uses it.
        let lz_pot = spyres_math::log10(f_max_mesa(zbar, 1.0e-30));
        let (mut kap, mut dlnkap_dln_rho, mut dlnkap_dln_t) =
            self.potekhin(lz_pot, log_rho, log_t)?;
        let lz = if zbar >= 1.0e-30 {
            lz_pot
        } else {
            spyres_math::log10(zbar)
        };
        let (frac_h, frac_he) = if zbar <= 1.0 {
            (1.0, 0.0)
        } else if zbar <= 2.0 {
            let alfa = lz / self.log10_2;
            (1.0 - alfa, alfa)
        } else if zbar <= 3.0 {
            let alfa = (lz - self.log10_2) / (self.log10_3 - self.log10_2);
            (0.0, 1.0 - alfa)
        } else {
            return Ok((kap, dlnkap_dln_rho, dlnkap_dln_t));
        };
        let log_rho_ad = Ad {
            val: log_rho,
            d1: [ILN10, 0.0],
        };
        let log_t_ad = Ad {
            val: log_t,
            d1: [0.0, ILN10],
        };
        let zero = Ad::from(0.0);
        let log_corr_h = if frac_h > 0.0 {
            self.h.corr(log_rho_ad, log_t_ad)
        } else {
            zero
        };
        let log_corr_he = if frac_he > 0.0 {
            self.he.corr(log_rho_ad, log_t_ad)
        } else {
            zero
        };
        let log_correction = frac_h * log_corr_h + frac_he * log_corr_he;
        kap = spyres_math::exp(spyres_math::log(kap) + log_correction.val);
        dlnkap_dln_rho += log_correction.d1[0];
        dlnkap_dln_t += log_correction.d1[1];
        Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
    }

    /// [`Conduction::eval`] to rounding (#2225, K3 and K5): the two
    /// Potekhin metallicity slices are combined before one bicubic
    /// evaluation, the Blouin corrections are in closed form, and the
    /// corrected opacity is one `exp10`.
    ///
    /// # Errors
    ///
    /// As [`Conduction::eval`].
    #[allow(clippy::similar_names)]
    ///
    /// With `rad = Some((log10 kap_rad, dlnkap_rad/dln rho, dlnkap_rad/dln
    /// T))`, a Blouin correction is skipped where it provably moves the final
    /// `kap` (relative) and its log partials (absolute) by less than `1e-17`:
    /// the final opacity depends on `ln kap_ec` with weight `w = kap / kap_ec
    /// <= kap_rad / kap_ec`, a correction moves `ln kap_ec` by at most `g` and
    /// its partials by at most `g (1 + 2b) |dq|`, and the weight moves the
    /// partials by at most `w g (|d_ec| + |d_rad|)`.
    pub fn eval_fast(
        &self,
        zbar: f64,
        log_rho_in: f64,
        log_t_in: f64,
        rad: Option<(f64, f64, f64)>,
    ) -> Result<(f64, f64, f64), KapError> {
        if !(zbar >= 1.0e-30)
            || !log_rho_in.is_finite()
            || !log_t_in.is_finite()
        {
            return self.eval(zbar, log_rho_in, log_t_in);
        }
        let tbl = self.tbl;
        let lz = spyres_math::log10(zbar);
        let (log_rho, clipped_log_rho) =
            clip(log_rho_in, tbl.log_rhos[0], tbl.log_rhos[NUM_LOG_RHOS - 1]);
        let (log_t, clipped_log_t) =
            clip(log_t_in, tbl.log_ts[0], tbl.log_ts[NUM_LOG_TS - 1]);
        let zlog = f_max_mesa(
            f_min_mesa(lz, tbl.log_zs[NUM_LOG_ZS - 1]),
            tbl.log_zs[0],
        );
        let (i, j) = match self.uniform {
            Some((r, t)) => {
                (cell(&tbl.log_rhos, log_rho, r), cell(&tbl.log_ts, log_t, t))
            }
            None => {
                (search(&tbl.log_rhos, log_rho), search(&tbl.log_ts, log_t))
            }
        };
        let mut c: Cell = [[0.0; 4]; 4];
        let interpolated = if zlog <= tbl.log_zs[0] {
            accumulate(&mut c, &tbl.f_ary[0], NUM_LOG_TS, i, j, 1.0);
            false
        } else if zlog >= tbl.log_zs[NUM_LOG_ZS - 1] {
            accumulate(
                &mut c,
                &tbl.f_ary[NUM_LOG_ZS - 1],
                NUM_LOG_TS,
                i,
                j,
                1.0,
            );
            false
        } else {
            let i1 = (1..NUM_LOG_ZS)
                .find(|&iz| {
                    zlog >= tbl.log_zs[iz - 1] && zlog <= tbl.log_zs[iz]
                })
                .ok_or(KapError::NumericalFailure("zlog lookup failed"))?
                - 1;
            let alfa =
                (zlog - tbl.log_zs[i1]) / (tbl.log_zs[i1 + 1] - tbl.log_zs[i1]);
            accumulate(&mut c, &tbl.f_ary[i1], NUM_LOG_TS, i, j, 1.0 - alfa);
            accumulate(&mut c, &tbl.f_ary[i1 + 1], NUM_LOG_TS, i, j, alfa);
            true
        };
        let (log_k, mut dlk_dr, mut dlk_dt) = bicubic::eval(
            &c,
            tbl.log_rhos[i],
            log_rho,
            tbl.log_rhos[i + 1],
            tbl.log_ts[j],
            log_t,
            tbl.log_ts[j + 1],
        );
        if interpolated && clipped_log_rho {
            dlk_dr = 0.0;
        }
        if interpolated && clipped_log_t {
            dlk_dt = 0.0;
        }
        let mut logkap =
            3.0 * log_t_in - log_rho_in - log_k + self.log10_16sig3;
        let mut d_rho = -1.0 - dlk_dr;
        let mut d_t = 3.0 - dlk_dt;
        let (frac_h, frac_he) = if zbar <= 1.0 {
            (1.0, 0.0)
        } else if zbar <= 2.0 {
            let alfa = lz / self.log10_2;
            (1.0 - alfa, alfa)
        } else if zbar <= 3.0 {
            let alfa = (lz - self.log10_2) / (self.log10_3 - self.log10_2);
            (0.0, 1.0 - alfa)
        } else {
            (0.0, 0.0)
        };
        // log10 of 6 w0 (1 + |d_ec| + |d_rad|), without `g` and the partials
        // of q: w0 = kap_rad / kap_ec before the corrections, and the other
        // correction can raise w by at most 1 + a <= 3 (factor 2 margin).
        let skip_log10 = rad.map_or(f64::INFINITY, |(lk, dr, dt)| {
            LOG10_6
                + (lk - logkap)
                + log10_upper(
                    1.0 + d_rho.abs() + d_t.abs() + dr.abs() + dt.abs(),
                )
        });
        for (frac, b) in [(frac_h, &self.h), (frac_he, &self.he)] {
            if frac > 0.0 {
                let (lc, lc_r, lc_t) =
                    b.corr_closed(log_rho_in, log_t_in, skip_log10);
                logkap += frac * lc * ILN10;
                d_rho += frac * lc_r;
                d_t += frac * lc_t;
            }
        }
        Ok((exp10(logkap), d_rho, d_t))
    }

    /// Probe (timing): the H correction alone, and whether it was skipped.
    #[doc(hidden)]
    #[must_use]
    pub fn probe_h(&self, log_rho: f64, log_t: f64) -> f64 {
        self.h.corr_closed(log_rho, log_t, f64::INFINITY).1
    }

    /// `eval_potekhin_with_table` with `zlog_inner` given.
    fn potekhin(
        &self,
        zlog_inner: f64,
        log_rho_in: f64,
        log_t_in: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        let tbl = self.tbl;
        let (log_rho, clipped_log_rho) = if log_rho_in < tbl.log_rhos[0] {
            (tbl.log_rhos[0], true)
        } else if log_rho_in > tbl.log_rhos[NUM_LOG_RHOS - 1] {
            (tbl.log_rhos[NUM_LOG_RHOS - 1], true)
        } else {
            (log_rho_in, false)
        };
        let (log_t, clipped_log_t) = if log_t_in < tbl.log_ts[0] {
            (tbl.log_ts[0], true)
        } else if log_t_in > tbl.log_ts[NUM_LOG_TS - 1] {
            (tbl.log_ts[NUM_LOG_TS - 1], true)
        } else {
            (log_t_in, false)
        };
        let zlog = f_max_mesa(
            f_min_mesa(zlog_inner, tbl.log_zs[NUM_LOG_ZS - 1]),
            tbl.log_zs[0],
        );
        let (log_k, dlog_k_dlog_rho, dlog_k_dlog_t) = if zlog <= tbl.log_zs[0] {
            self.slice(0, log_rho, log_t)
        } else if zlog >= tbl.log_zs[NUM_LOG_ZS - 1] {
            self.slice(NUM_LOG_ZS - 1, log_rho, log_t)
        } else {
            let mut iz1 = None;
            for iz in 1..NUM_LOG_ZS {
                if zlog >= tbl.log_zs[iz - 1] && zlog <= tbl.log_zs[iz] {
                    iz1 = Some(iz - 1);
                    break;
                }
            }
            let i1 =
                iz1.ok_or(KapError::NumericalFailure("zlog lookup failed"))?;
            let i2 = i1 + 1;
            let (lk1, dlk1_dr, dlk1_dt) = self.slice(i1, log_rho, log_t);
            let (lk2, dlk2_dr, dlk2_dt) = self.slice(i2, log_rho, log_t);
            let alfa =
                (zlog - tbl.log_zs[i1]) / (tbl.log_zs[i2] - tbl.log_zs[i1]);
            let beta = 1.0 - alfa;
            let dlk_dr = if clipped_log_rho {
                0.0
            } else {
                alfa * dlk2_dr + beta * dlk1_dr
            };
            let dlk_dt = if clipped_log_t {
                0.0
            } else {
                alfa * dlk2_dt + beta * dlk1_dt
            };
            (alfa * lk2 + beta * lk1, dlk_dr, dlk_dt)
        };
        let logkap = 3.0 * log_t_in - log_rho_in - log_k + self.log10_16sig3;
        let kap = exp10(logkap);
        Ok((kap, -1.0 - dlog_k_dlog_rho, 3.0 - dlog_k_dlog_t))
    }

    /// `eval_potekhin_z_slice` with the cell found arithmetically.
    fn slice(&self, iz: usize, log_rho: f64, log_t: f64) -> (f64, f64, f64) {
        let tbl = self.tbl;
        let (i, j) = match self.uniform {
            Some((r, t)) => {
                (cell(&tbl.log_rhos, log_rho, r), cell(&tbl.log_ts, log_t, t))
            }
            None => {
                (search(&tbl.log_rhos, log_rho), search(&tbl.log_ts, log_t))
            }
        };
        do_kap_interpolations(
            &tbl.f_ary[iz],
            NUM_LOG_RHOS,
            NUM_LOG_TS,
            i,
            j,
            tbl.log_rhos[i],
            log_rho,
            tbl.log_rhos[i + 1],
            tbl.log_ts[j],
            log_t,
            tbl.log_ts[j + 1],
        )
    }
}

/// `(x clipped to [lo, hi], clipped)`.
fn clip(x: f64, lo: f64, hi: f64) -> (f64, bool) {
    if x < lo {
        (lo, true)
    } else if x > hi {
        (hi, true)
    } else {
        (x, false)
    }
}

/// `(first, step)` when the grid points are exactly `first + k step`.
fn uniform_step(g: &[f64]) -> Option<(f64, f64)> {
    let step = g[1] - g[0];
    #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
    let ok = step > 0.0
        && g.iter()
            .enumerate()
            .all(|(k, &v)| v == g[0] + k as f64 * step);
    ok.then_some((g[0], step))
}

/// The frozen cell search: 0 below `g[1]`, else the `k` with
/// `g[k] <= x < g[k + 1]`, else the last cell.
fn search(g: &[f64], x: f64) -> usize {
    let n = g.len();
    if x < g[1] {
        return 0;
    }
    (1..n - 1)
        .find(|&k| x >= g[k] && x < g[k + 1])
        .unwrap_or(n - 2)
}

/// [`search`] by arithmetic on a uniform grid, checked against the search
/// conditions (falls back to the search if the guess does not satisfy them).
fn cell(g: &[f64], x: f64, (first, step): (f64, f64)) -> usize {
    let n = g.len();
    if !(x >= g[1]) {
        return search(g, x);
    }
    let guess = (x - first) / step;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let k = (guess as usize).clamp(1, n - 2);
    if x >= g[k] && x < g[k + 1] {
        k
    } else {
        search(g, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conduction_is_bit_identical_to_the_frozen_blouin_function_on_a_grid() {
        let c = Conduction::new().unwrap();
        for zbar in [0.5, 1.0, 1.1, 1.7, 2.0, 2.4, 3.0, 6.0, 7.9, 26.0] {
            for i in 0..240 {
                for j in 0..160 {
                    let lr = -9.0 + 0.0937 * f64::from(i);
                    let lt = 2.5 + 0.0491 * f64::from(j);
                    let f =
                        spyres_kap::conduction::do_electron_conduction_blouin(
                            zbar, lr, lt,
                        );
                    let n = c.eval(zbar, lr, lt);
                    match (f, n) {
                        (Ok(f), Ok(n)) => {
                            assert_eq!(
                                f.0.to_bits(),
                                n.0.to_bits(),
                                "kap at {zbar} {lr} {lt}"
                            );
                            assert_eq!(
                                f.1.to_bits(),
                                n.1.to_bits(),
                                "d rho at {zbar} {lr} {lt}"
                            );
                            assert_eq!(
                                f.2.to_bits(),
                                n.2.to_bits(),
                                "d T at {zbar} {lr} {lt}"
                            );
                        }
                        (Err(_), Err(_)) => {}
                        (f, n) => {
                            panic!("frozen {f:?} new {n:?} at {zbar} {lr} {lt}")
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn arithmetic_cell_matches_the_frozen_search_including_grid_points_and_edges(
    ) {
        let tbl = potekhin_table().unwrap();
        for g in [&tbl.log_rhos[..], &tbl.log_ts[..]] {
            let u = uniform_step(g).expect("uniform grid");
            let mut xs: Vec<f64> = g.to_vec();
            xs.extend(g.iter().map(|v| v - 1e-12));
            xs.extend(g.iter().map(|v| v + 1e-12));
            xs.extend([g[0] - 5.0, g[g.len() - 1] + 5.0]);
            for x in xs {
                assert_eq!(cell(g, x, u), search(g, x), "at {x}");
            }
        }
    }
}
