// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's limits on mass fractions during and after a Newton solve of the
//! composition (`#2228`), transcribed from MESA `26.4.1`:
//!
//! - **Damping** (`star/private/solver_support.f90:680-706`, `Bdomain`):
//!   iterates may carry mass fractions slightly below zero. A species whose
//!   current value is above `1e-90` and whose corrected value would be
//!   negative limits the step to `alpha = -(old + eps) / dx` with `eps =
//!   -0.5 min_xa_hard_limit`, so the iterate stops at half the hard limit;
//!   one `alpha` (the smallest) for all cells, floored at
//!   `corr_coeff_limit`.
//! - **Hard limits** (`star_utils.f90:3162-3196`): `min_xa_hard_limit` and
//!   `sum_xa_hard_limit` are interpolated linearly in the central `log T`
//!   between their low- and high-temperature values.
//! - **Clean-up** (`solver_support.f90:1384-1477`, `check1_chem`): a trial
//!   with a mass fraction below `min_xa_hard_limit` is rejected; otherwise
//!   each mass fraction is clipped to `[0, 1]`, the cell is rescaled when
//!   its sum differs from 1 by more than `1e-12`, rejected when by more
//!   than `sum_xa_hard_limit`, and values below `xa_clip_limit` are set to
//!   zero. The physics of each iteration sees the cleaned values; the
//!   Newton unknown keeps the raw ones.
//!
//! A converged solution can hold small negative mass fractions that the
//! clean-up then clips: in the 1.3 Msun run after core hydrogen exhaustion,
//! He-3 ends at down to -6.5e-9 in 50 to 190 cells under the hydrogen shell.
//! That is the stop criterion of the Newton iteration (corrections below
//! `compose_stop`, 1e-5 in X) acting on an abundance whose equilibrium is
//! close to zero, not physics. The mass the clean-up moves is counted and
//! reported in `run.txt` with its energy equivalent.
//!
//! Defaults are those of `star/defaults/controls.defaults`.

/// The controls, in MESA's names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XaLimits {
    /// `min_xa_hard_limit` (default `-1e-5`).
    pub min_xa_hard_limit: f64,
    /// `min_xa_hard_limit_for_highT` (default `-3e-5`).
    pub min_xa_hard_limit_for_high_t: f64,
    /// `logT_max_for_min_xa_hard_limit` (default `9.49`).
    pub log_t_max_for_min_xa_hard_limit: f64,
    /// `logT_min_for_min_xa_hard_limit_for_highT` (default `9.51`).
    pub log_t_min_for_min_xa_hard_limit_for_high_t: f64,
    /// `sum_xa_hard_limit` (default `5e-4`).
    pub sum_xa_hard_limit: f64,
    /// `sum_xa_hard_limit_for_highT` (default `1e-3`).
    pub sum_xa_hard_limit_for_high_t: f64,
    /// `logT_max_for_sum_xa_hard_limit` (default `9.40`).
    pub log_t_max_for_sum_xa_hard_limit: f64,
    /// `logT_min_for_sum_xa_hard_limit_for_highT` (default `9.44`).
    pub log_t_min_for_sum_xa_hard_limit_for_high_t: f64,
    /// `corr_coeff_limit` (default `1e-2`): floor of the damping factor.
    pub corr_coeff_limit: f64,
    /// `xa_clip_limit` (default `1e-99`).
    pub xa_clip_limit: f64,
}

impl Default for XaLimits {
    fn default() -> Self {
        XaLimits {
            min_xa_hard_limit: -1e-5,
            min_xa_hard_limit_for_high_t: -3e-5,
            log_t_max_for_min_xa_hard_limit: 9.49,
            log_t_min_for_min_xa_hard_limit_for_high_t: 9.51,
            sum_xa_hard_limit: 5e-4,
            sum_xa_hard_limit_for_high_t: 1e-3,
            log_t_max_for_sum_xa_hard_limit: 9.40,
            log_t_min_for_sum_xa_hard_limit_for_high_t: 9.44,
            corr_coeff_limit: 1e-2,
            xa_clip_limit: 1e-99,
        }
    }
}

/// A current value at or below this is not damped (`Bdomain`).
const DAMP_SKIP: f64 = 1e-90;
/// A cell is rescaled when its sum differs from 1 by more than this.
const SUM_RESCALE: f64 = 1e-12;

/// MESA's linear interpolation in the central `log T`
/// (`current_min_xa_hard_limit`, `current_sum_xa_hard_limit`).
fn interpolate(log_tc: f64, t_lo: f64, t_hi: f64, v_lo: f64, v_hi: f64) -> f64 {
    if log_tc <= t_lo {
        v_lo
    } else if log_tc >= t_hi {
        v_hi
    } else {
        let alfa = (log_tc - t_lo) / (t_hi - t_lo);
        alfa * v_hi + (1.0 - alfa) * v_lo
    }
}

/// Why a trial composition is rejected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rejection {
    /// Mass fraction `x` of `species` in cell `cell` below the hard limit.
    Negative {
        /// Cell.
        cell: usize,
        /// Species index.
        species: usize,
        /// The mass fraction.
        x: f64,
    },
    /// Sum of the clipped mass fractions of `cell` off 1 by more than the
    /// limit.
    Sum {
        /// Cell.
        cell: usize,
        /// The sum.
        sum: f64,
    },
}

impl XaLimits {
    /// `min_xa_hard_limit` at central `log10 T` `log_tc`.
    #[must_use]
    pub fn min_xa_hard_limit_at(&self, log_tc: f64) -> f64 {
        interpolate(
            log_tc,
            self.log_t_max_for_min_xa_hard_limit,
            self.log_t_min_for_min_xa_hard_limit_for_high_t,
            self.min_xa_hard_limit,
            self.min_xa_hard_limit_for_high_t,
        )
    }

    /// `sum_xa_hard_limit` at central `log10 T` `log_tc`.
    #[must_use]
    pub fn sum_xa_hard_limit_at(&self, log_tc: f64) -> f64 {
        interpolate(
            log_tc,
            self.log_t_max_for_sum_xa_hard_limit,
            self.log_t_min_for_sum_xa_hard_limit_for_high_t,
            self.sum_xa_hard_limit,
            self.sum_xa_hard_limit_for_high_t,
        )
    }

    /// The damping factor of `Bdomain` for current mass fractions `x` and
    /// corrections `dx` (both cell-major, `n` species per cell), with hard
    /// limit `min_limit`: 1 when no species would go negative, else the
    /// smallest `alpha` that takes a species to half the limit, at least
    /// `corr_coeff_limit`. Returns the factor and the limiting `(cell,
    /// species)`, if any.
    #[must_use]
    pub fn damping(
        &self,
        x: &[f64],
        dx: &[f64],
        n: usize,
        min_limit: f64,
    ) -> (f64, Option<(usize, usize)>) {
        let eps = -0.5 * min_limit;
        let mut min_alpha = 1.0_f64;
        let mut bad = None;
        for (q, (&old, &d)) in x.iter().zip(dx).enumerate() {
            if old <= DAMP_SKIP {
                continue;
            }
            let new = old + d;
            if new >= 0.0 {
                continue;
            }
            let alpha = -(old + eps) / d;
            if alpha < min_alpha {
                min_alpha = alpha;
                bad = Some((q / n, q % n));
            }
        }
        (min_alpha.max(self.corr_coeff_limit), bad)
    }

    /// `check1_chem` on one cell: rejects mass fractions below `min_limit`
    /// or a clipped sum off 1 by more than `sum_limit`; otherwise writes
    /// the cleaned mass fractions into `out` (same length as `x`).
    ///
    /// # Errors
    ///
    /// The [`Rejection`].
    pub fn clean(
        &self,
        cell: usize,
        x: &[f64],
        min_limit: f64,
        sum_limit: f64,
        out: &mut [f64],
    ) -> Result<(), Rejection> {
        for (species, &v) in x.iter().enumerate() {
            if v < min_limit {
                return Err(Rejection::Negative {
                    cell,
                    species,
                    x: v,
                });
            }
        }
        for (o, &v) in out.iter_mut().zip(x) {
            *o = v.clamp(0.0, 1.0);
        }
        let sum: f64 = out.iter().sum();
        if sum.is_nan() || (sum - 1.0).abs() > sum_limit {
            return Err(Rejection::Sum { cell, sum });
        }
        if (sum - 1.0).abs() > SUM_RESCALE {
            for o in out.iter_mut() {
                *o /= sum;
            }
        }
        if self.xa_clip_limit > 0.0 {
            for o in out.iter_mut() {
                if *o < self.xa_clip_limit {
                    *o = 0.0;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Rejection, XaLimits};

    #[test]
    fn hard_limits_interpolate_linearly_in_central_log_t() {
        let l = XaLimits::default();
        assert_eq!(l.min_xa_hard_limit_at(7.0), -1e-5);
        assert_eq!(l.min_xa_hard_limit_at(9.49), -1e-5);
        assert_eq!(l.min_xa_hard_limit_at(9.6), -3e-5);
        // Half way: alfa 0.5 in MESA's formula, to rounding.
        let mid = l.min_xa_hard_limit_at(9.50);
        assert!((mid - (-2e-5)).abs() < 1e-18, "{mid:e}");
        assert_eq!(l.sum_xa_hard_limit_at(9.0), 5e-4);
        assert_eq!(l.sum_xa_hard_limit_at(9.44), 1e-3);
        let s = l.sum_xa_hard_limit_at(9.41);
        assert!((s - 6.25e-4).abs() < 1e-15, "{s:e}");
    }

    #[test]
    fn damping_stops_the_iterate_at_half_the_limit() {
        let l = XaLimits::default();
        // Cell 1, species 0: 1e-6 with correction -1e-4 would reach
        // -9.9e-5; alpha takes it to -5e-6.
        let x = [0.5, 0.5, 1e-6, 0.3];
        let dx = [0.0, 0.0, -1e-4, 0.0];
        let (a, at) = l.damping(&x, &dx, 2, -1e-5);
        assert_eq!(at, Some((1, 0)));
        let new = 1e-6 + a * -1e-4;
        assert!((new - -5e-6).abs() < 1e-20, "{new:e}");
        // With correction -1e-3 alpha would be 6e-3; the floor 1e-2 takes
        // the iterate to -9e-6 instead, still above the hard limit.
        let (a1, _) = l.damping(&[1e-6], &[-1e-3], 1, -1e-5);
        assert_eq!(a1, 1e-2);
        // A value at or below 1e-90 is not damped, and the floor holds.
        let (a2, at2) = l.damping(&[1e-91, 1.0], &[-1.0, -0.999], 2, -1e-5);
        assert_eq!((a2, at2), (1.0, None));
        let (a3, _) = l.damping(&[1e-10], &[-1.0], 1, -1e-5);
        assert_eq!(a3, 1e-2);
    }

    #[test]
    fn at_high_central_t_the_iterate_stops_at_half_the_interpolated_limit() {
        let l = XaLimits::default();
        // log Tc 9.5: limit -2e-5, so the iterate stops at -1e-5.
        let lim = l.min_xa_hard_limit_at(9.5);
        let (a, _) = l.damping(&[1e-6], &[-1e-3], 1, lim);
        let new = 1e-6 + a * -1e-3;
        assert!((new - 0.5 * lim).abs() < 1e-19, "{new:e}");
        assert!((new - -1e-5).abs() < 1e-18, "{new:e}");
        // That iterate passes the clean-up there, but not below 9.49.
        let mut out = [0.0; 2];
        assert!(l.clean(0, &[new, 1.0], lim, 5e-4, &mut out).is_ok());
        assert!(l
            .clean(
                0,
                &[-1.5e-5, 1.0],
                l.min_xa_hard_limit_at(9.0),
                5e-4,
                &mut out
            )
            .is_err());
    }

    #[test]
    fn clean_clips_rescales_and_rejects_like_check1_chem() {
        let l = XaLimits::default();
        let mut out = [0.0; 3];
        // Small negative within the limit: clipped to 0; sum 1 kept.
        l.clean(0, &[-4e-6, 0.4, 0.6], -1e-5, 5e-4, &mut out)
            .unwrap();
        assert_eq!(out, [0.0, 0.4, 0.6]);
        // Below the hard limit: rejected.
        assert_eq!(
            l.clean(3, &[-2e-5, 0.4, 0.6], -1e-5, 5e-4, &mut out),
            Err(Rejection::Negative {
                cell: 3,
                species: 0,
                x: -2e-5
            })
        );
        // Sum off by 1e-4: rescaled; by 1e-3: rejected.
        l.clean(0, &[0.1, 0.4, 0.5001], -1e-5, 5e-4, &mut out)
            .unwrap();
        assert!((out.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!(l
            .clean(0, &[0.1, 0.4, 0.501], -1e-5, 5e-4, &mut out)
            .is_err());
        // Below xa_clip_limit: zero.
        l.clean(0, &[1e-100, 0.4, 0.6], -1e-5, 5e-4, &mut out)
            .unwrap();
        assert_eq!(out[0], 0.0);
    }
}
