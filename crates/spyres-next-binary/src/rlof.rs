// SPDX-License-Identifier: GPL-3.0-or-later
//! Implicit conservative Ritter (1988) Roche-lobe overflow solver matching
//! MESA `26.4.1` (`binary/private/binary_mdot.f90:36-425`,
//! `binary/private/binary_evolve.f90:506-519`,
//! `num/public/num_lib.f90:517-556`).
//!
//! Covers circular, 100% conservative (`eff_xfer_fraction = 1.0`, zero
//! winds/tides/`jdot_ml`/`jdot_ls`) mass transfer between two evolved stars.
//! All rates are in `g s^-1` (`mtransfer_rate <= 0` for mass loss from the
//! donor); control thresholds in [`RlofControls`] use `Msun yr^-1` matching
//! `binary_controls.defaults`.

use std::sync::atomic::{AtomicU64, Ordering};

use spyres_const::{AMU, CRAD, KERG, MSUN, SECYER};
use spyres_math::exp;
use spyres_next_engine::state::{Derived, State};

use crate::ritter::DonorSurfaceState;
use crate::{require_positive, BinaryKernelError};

/// Implicit mass-transfer scheme selector (`&binary_controls::mdot_scheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MdotScheme {
    /// Optically thin Ritter (1988) scheme (`"Ritter"`, MESA default).
    #[default]
    Ritter,
    /// Implicit Roche-lobe radius constraint (`"roche_lobe"`).
    RocheLobe,
    /// Optically thin + thick Kolb & Ritter (1990) scheme (`"Kolb"`).
    Kolb,
    /// Contact binary equipotential scheme (`"contact"`,
    /// `binary/private/binary_mdot.f90:113-147`).
    Contact,
}

/// Bracketed root-finding strategy matching `&binary_controls::solver_type`
/// (`binary/private/binary_mdot.f90:342-354`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImplicitSolverType {
    /// Use 3-point quadratic interpolation (with secant fallback) on every
    /// bracketed iteration (`"cubic"`).
    Cubic,
    /// Use midpoint bisection on every bracketed iteration (`"bisect"`).
    Bisect,
    /// Alternate quadratic interpolation on even tries and bisection on odd
    /// tries (`"both"`, MESA default).
    #[default]
    Both,
}

/// Controls for implicit conservative Ritter RLOF matching MESA `26.4.1`
/// `binary_controls.defaults`.
#[derive(Debug, Clone, PartialEq)]
pub struct RlofControls {
    /// Convergence tolerance on `|(explicit - mdot) / explicit|`
    /// (`implicit_scheme_tolerance`, default `1e-2`).
    pub implicit_scheme_tolerance: f64,
    /// Relative bracket-width early exit (`implicit_scheme_tiny_factor`,
    /// default `1e-6`).
    pub implicit_scheme_tiny_factor: f64,
    /// Maximum implicit iterations per step before cutting `dt`
    /// (`max_tries_to_achieve`, default `20`).
    pub max_tries_to_achieve: u32,
    /// Bracketed root-finding mode (`solver_type`, default `Both`).
    pub solver_type: ImplicitSolverType,
    /// Initial multiplicative step factor (`initial_change_factor`, default
    /// `1.5`).
    pub initial_change_factor: f64,
    /// Upper clamp on `change_factor` (`max_change_factor`, default `1.5`).
    pub max_change_factor: f64,
    /// Lower clamp on `change_factor` (`min_change_factor`, default `1.05`).
    pub min_change_factor: f64,
    /// Step-ratio adaptation weight (`change_factor_fraction`, default `0.9`).
    pub change_factor_fraction: f64,
    /// Smoothing weight for end-of-step `change_factor` adaptation
    /// (`implicit_lambda`, default `0.25`).
    pub implicit_lambda: f64,
    /// Unbracketed try interval between `change_factor` boosts
    /// (`num_tries_for_increase_change_factor`, default `20`).
    pub num_tries_for_increase_change_factor: u32,
    /// Multiplier applied to `change_factor` on unbracketed boosts
    /// (`change_factor_increase`, default `1.1`).
    pub change_factor_increase: f64,
    /// Initial trial `|mdot|` when starting from `0` (`starting_mdot`,
    /// `Msun yr^-1`, default `1e-12`).
    pub starting_mdot_msun_yr: f64,
    /// Explicit-rate floor below which the step is accepted without iterating
    /// (`min_mdot_for_implicit`, `Msun yr^-1`, default `1e-16`).
    pub min_mdot_for_implicit_msun_yr: f64,
    /// Upper cap on `|mdot|` (`max_implicit_abs_mdot`, `Msun yr^-1`, default
    /// `1e99`).
    pub max_implicit_abs_mdot_msun_yr: f64,
    /// Implicit mass-transfer scheme (`mdot_scheme`, default `Ritter`).
    pub mdot_scheme: MdotScheme,
    /// Detachment floor for `"roche_lobe"` (`roche_min_mdot`, `Msun yr^-1`,
    /// default `1e-16`).
    pub roche_min_mdot_msun_yr: f64,
    /// Smoothing weight on the previous step's `mtransfer_rate` for explicit
    /// mass transfer (`cur_mdot_frac`, default `0.5`).
    pub cur_mdot_frac: f64,
    /// Upper cap on `|mdot|` for explicit mass transfer
    /// (`max_explicit_abs_mdot`, `Msun yr^-1`, default `1e-7`).
    pub max_explicit_abs_mdot_msun_yr: f64,
}

impl Default for RlofControls {
    fn default() -> Self {
        Self {
            implicit_scheme_tolerance: 1.0e-2,
            implicit_scheme_tiny_factor: 1.0e-6,
            max_tries_to_achieve: 20,
            solver_type: ImplicitSolverType::Both,
            initial_change_factor: 1.5,
            max_change_factor: 1.5,
            min_change_factor: 1.05,
            change_factor_fraction: 0.9,
            implicit_lambda: 0.25,
            num_tries_for_increase_change_factor: 20,
            change_factor_increase: 1.1,
            starting_mdot_msun_yr: 1.0e-12,
            min_mdot_for_implicit_msun_yr: 1.0e-16,
            max_implicit_abs_mdot_msun_yr: 1.0e99,
            mdot_scheme: MdotScheme::Ritter,
            roche_min_mdot_msun_yr: 1.0e-16,
            cur_mdot_frac: 0.5,
            max_explicit_abs_mdot_msun_yr: 1.0e-7,
        }
    }
}

static EXPLICIT_MDOT_POSITIVE_CLAMPS: AtomicU64 = AtomicU64::new(0);

/// Total number of positive finite raw explicit mass-transfer rates clamped
/// to `0.0` by [`smooth_and_cap_explicit_mdot`].
#[must_use]
pub fn explicit_mdot_positive_clamps() -> u64 {
    EXPLICIT_MDOT_POSITIVE_CLAMPS.load(Ordering::Relaxed)
}

/// Smooths and caps an explicit mass-transfer rate (`g s^-1`, `<= 0` for
/// donor mass loss) matching MESA `26.4.1` `binary_evolve.f90:439-446`:
/// `new_mdot = cur_mdot_frac * prev_mdot + (1 - cur_mdot_frac) * raw_mdot`,
/// then clamped to `|new_mdot| <= max_explicit_abs_mdot * Msun / secyer`.
///
/// Only a positive finite `raw_mdot_g_s` is clamped to `0.0` (incrementing
/// [`explicit_mdot_positive_clamps`]).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `prev_mdot_g_s` or
/// `raw_mdot_g_s` is non-finite (`NaN` or `±inf`), so the caller retries
/// instead of silently turning a failed rate evaluation into `0.0`.
pub fn smooth_and_cap_explicit_mdot(
    prev_mdot_g_s: f64,
    raw_mdot_g_s: f64,
    controls: &RlofControls,
) -> Result<f64, BinaryKernelError> {
    if !prev_mdot_g_s.is_finite() {
        return Err(BinaryKernelError::InvalidInput(
            "explicit prev_mdot must be finite",
        ));
    }
    if !raw_mdot_g_s.is_finite() {
        return Err(BinaryKernelError::InvalidInput(
            "explicit raw_mdot must be finite",
        ));
    }
    let clamped_raw = if raw_mdot_g_s > 0.0 {
        EXPLICIT_MDOT_POSITIVE_CLAMPS.fetch_add(1, Ordering::Relaxed);
        0.0
    } else {
        raw_mdot_g_s
    };
    let f = controls.cur_mdot_frac;
    let smoothed = f * prev_mdot_g_s + (1.0 - f) * clamped_raw;
    let max_abs = controls.max_explicit_abs_mdot_msun_yr * MSUN / SECYER;
    Ok(if -smoothed > max_abs {
        -max_abs
    } else {
        smoothed
    })
}

/// Decision returned by [`ImplicitRitterSolver::evaluate_try`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImplicitAction {
    /// Step converged; commit with the given `mtransfer_rate` (`g s^-1`,
    /// `<= 0`).
    Accept(f64),
    /// Repeat the same step (`Engine::redo`) with the given trial
    /// `mtransfer_rate` (`g s^-1`, `<= 0`).
    Redo(f64),
    /// Iteration cap exceeded; roll back both stars and retry at smaller `dt`.
    Retry,
}

/// Linear secant root finder matching `find0` (`num/public/num_lib.f90:517-534`).
#[must_use]
#[allow(clippy::manual_midpoint)]
pub fn find0(xx1: f64, yy1: f64, xx2: f64, yy2: f64) -> f64 {
    let a = xx1 * yy2 - xx2 * yy1;
    let b = yy2 - yy1;
    let mut x = if (a.abs() >= b.abs() * 1.0e99
        && ((yy1 >= 0.0 && yy2 <= 0.0) || (yy1 <= 0.0 && yy2 >= 0.0)))
        || b == 0.0
    {
        0.5 * (xx1 + xx2)
    } else {
        a / b
    };
    if yy1 * yy2 <= 0.0 {
        x = x.clamp(xx1.min(xx2), xx1.max(xx2));
    }
    x
}

/// Three-point quadratic root finder matching `find0_quadratic`
/// (`num/public/num_lib.f90:536-556`); returns `None` when upstream sets
/// `ierr /= 0`.
#[must_use]
pub fn find0_quadratic(
    xx1: f64,
    yy1: f64,
    xx2: f64,
    yy2: f64,
    xx3: f64,
    yy3: f64,
) -> Option<f64> {
    let (x1s, x2s, x3s) = (xx1 * xx1, xx2 * xx2, xx3 * xx3);
    let t1 = x3s * (-yy1 + yy2) + x2s * (yy1 - yy3) + x1s * (-yy2 + yy3);
    let c1 = xx3 * (-yy1 + yy2) + xx2 * (yy1 - yy3) + xx1 * (-yy2 + yy3);
    let c0 = xx1 * xx3 * (-xx1 + xx3) * yy2
        + x2s * (xx3 * yy1 - xx1 * yy3)
        + xx2 * (-x3s * yy1 + x1s * yy3);
    let s2 = t1 * t1 - 4.0 * c1 * c0;
    if s2 < 0.0 {
        return None;
    }
    let b = s2.sqrt();
    let a = x3s * (yy1 - yy2) + x1s * (yy2 - yy3) + x2s * (-yy1 + yy3);
    let denom =
        2.0 * (xx3 * (yy1 - yy2) + xx1 * (yy2 - yy3) + xx2 * (-yy1 + yy3));
    if denom == 0.0 || !denom.is_finite() {
        return None;
    }
    let lo = xx1.min(xx2).min(xx3);
    let hi = xx1.max(xx2).max(xx3);
    let mut x = (a + b) / denom;
    if x > hi {
        x = (a - b) / denom;
    }
    if x < lo || x > hi || !x.is_finite() {
        return None;
    }
    Some(x)
}

/// Per-step stateful bracket solver transcribing `check_implicit_rlo` and
/// `pick_mdot_for_implicit_rlo` for the explicit Ritter scheme
/// (`binary/private/binary_mdot.f90:36-425`).
#[derive(Debug, Clone)]
pub struct ImplicitRitterSolver {
    controls: RlofControls,
    /// Current step's multiplicative search factor (may be boosted when
    /// unbracketed).
    pub change_factor: f64,
    /// Number of tries evaluated so far on the current step.
    pub num_tries: u32,
    /// Fixed additive step used in `"contact"` mode when `use_sum` is active
    /// (`binary/private/binary_mdot.f90:219,399-421`).
    pub fixed_delta_mdot: f64,
    have_lo: bool,
    have_hi: bool,
    mdot_lo: f64,
    mdot_hi: f64,
    f_lo: f64,
    f_hi: f64,
}

impl ImplicitRitterSolver {
    /// Creates a fresh solver for one synchronized binary step starting at
    /// `change_factor`.
    #[must_use]
    pub const fn new(controls: RlofControls, change_factor: f64) -> Self {
        Self {
            controls,
            change_factor,
            num_tries: 0,
            fixed_delta_mdot: 0.0,
            have_lo: false,
            have_hi: false,
            mdot_lo: 0.0,
            mdot_hi: 0.0,
            f_lo: 0.0,
            f_hi: 0.0,
        }
    }

    /// Swaps and negates bracket endpoints after a mid-step `"contact"` donor
    /// switch (`binary/private/binary_evolve.f90:222-233`).
    ///
    /// Matches upstream MESA `26.4.1` verbatim: only `mdot_lo`/`mdot_hi` are
    /// swapped and negated while `f_lo`/`f_hi` remain unswapped (upstream
    /// `#274`).
    pub fn flip_for_contact_donor_switch(&mut self, report_progress: bool) {
        if report_progress {
            eprintln!("switching donor");
        }
        let mdot_hi_temp = self.mdot_hi;
        self.mdot_hi = -self.mdot_lo;
        self.mdot_lo = -mdot_hi_temp;
        if !self.have_lo {
            self.have_hi = false;
        }
        self.have_lo = true;
        self.fixed_delta_mdot /= 2.0;
    }

    /// Returns bracket state `(have_lo, have_hi, mdot_lo, mdot_hi)` for
    /// diagnostics and unit tests.
    #[must_use]
    pub const fn bracket(&self) -> (bool, bool, f64, f64) {
        (self.have_lo, self.have_hi, self.mdot_lo, self.mdot_hi)
    }

    /// Evaluates one completed try with trial rate `current_mdot` (`g s^-1`,
    /// `<= 0`) and end-of-step explicit Ritter rate `explicit_mdot` (`g s^-1`,
    /// `<= 0`).
    ///
    /// Returns [`ImplicitAction::Accept`], [`ImplicitAction::Redo`], or
    /// [`ImplicitAction::Retry`].
    #[allow(clippy::float_cmp)]
    pub fn evaluate_try(
        &mut self,
        current_mdot: f64,
        explicit_mdot: f64,
    ) -> ImplicitAction {
        let mut new_mdot = current_mdot;
        self.num_tries += 1;
        if !explicit_mdot.is_finite() {
            return ImplicitAction::Retry;
        }
        if explicit_mdot > 0.0 {
            return ImplicitAction::Accept(0.0);
        }
        let f = if explicit_mdot != 0.0 {
            (explicit_mdot - new_mdot) / explicit_mdot
        } else if new_mdot != 0.0 {
            (explicit_mdot - new_mdot) / new_mdot
        } else {
            0.0
        };
        let min_imp =
            self.controls.min_mdot_for_implicit_msun_yr * MSUN / SECYER;
        if explicit_mdot.abs() <= min_imp && new_mdot.abs() <= min_imp {
            return ImplicitAction::Accept(explicit_mdot);
        }
        if f.abs() <= self.controls.implicit_scheme_tolerance {
            return ImplicitAction::Accept(new_mdot);
        }
        if self.num_tries > self.controls.max_tries_to_achieve {
            return ImplicitAction::Retry;
        }

        new_mdot = self.pick_next_mdot(f, current_mdot, false);
        let max_abs =
            self.controls.max_implicit_abs_mdot_msun_yr * MSUN / SECYER;
        if current_mdot == -max_abs && current_mdot > new_mdot {
            return ImplicitAction::Accept(-max_abs);
        }
        if -new_mdot > max_abs {
            new_mdot = -max_abs;
        }

        if self.have_hi && self.have_lo {
            let min_mag = self.mdot_hi.abs().min(self.mdot_lo.abs());
            if (self.mdot_hi - self.mdot_lo).abs()
                < self.controls.implicit_scheme_tiny_factor * min_mag
            {
                return ImplicitAction::Accept(current_mdot);
            }
        }

        let boost_every = self.controls.num_tries_for_increase_change_factor;
        if boost_every > 0
            && self.controls.change_factor_increase > 1.0
            && !(self.have_lo && self.have_hi)
            && self.num_tries.is_multiple_of(boost_every)
        {
            self.change_factor = self
                .controls
                .max_change_factor
                .min(self.controls.change_factor_increase * self.change_factor);
        }

        ImplicitAction::Redo(new_mdot)
    }

    /// Evaluates one completed try for `mdot_scheme = "roche_lobe"` matching
    /// MESA `26.4.1` (`binary/private/binary_mdot.f90:102-112, 252-261`).
    ///
    /// Uses `f = 2 * (rl_relative_gap_donor + 0.5 * implicit_scheme_tolerance)`
    /// so converged solutions satisfy `-tol < (R - R_L) / R_L < 0`.
    pub fn evaluate_roche_lobe_try(
        &mut self,
        current_mdot: f64,
        rl_relative_gap_donor: f64,
    ) -> ImplicitAction {
        let tol = self.controls.implicit_scheme_tolerance;
        let f = (rl_relative_gap_donor + 0.5 * tol) * 2.0;
        self.evaluate_gap_residual_try(current_mdot, f, false, false)
    }

    /// Evaluates the dimensionless residual for `mdot_scheme = "contact"`
    /// matching MESA `26.4.1` (`binary/private/binary_mdot.f90:113-147`).
    ///
    /// `q = m_accretor / m_donor`, `slope_contact = q^(-0.52)`. Returns
    /// `(f, in_contact)`: when `in_contact` is `false`, falls back to the
    /// detached/regular `roche_lobe` residual.
    #[must_use]
    pub fn contact_residual(
        gap_donor: f64,
        gap_accretor: f64,
        m_donor: f64,
        m_accretor: f64,
        tol: f64,
    ) -> (f64, bool) {
        let q = m_accretor / m_donor;
        let slope = q.powf(-0.52);
        if gap_accretor < 0.0
            && (gap_donor * slope - gap_accretor > tol || gap_donor < -tol)
        {
            ((gap_donor + 0.5 * tol) * 2.0, false)
        } else if q < 1.0 {
            (gap_donor * slope - gap_accretor, true)
        } else {
            (gap_donor - gap_accretor / slope, true)
        }
    }

    /// Evaluates one completed try for `mdot_scheme = "contact"` matching
    /// MESA `26.4.1` (`binary/private/binary_mdot.f90:113-147`).
    pub fn evaluate_contact_try(
        &mut self,
        current_mdot: f64,
        gap_donor: f64,
        gap_accretor: f64,
        m_donor: f64,
        m_accretor: f64,
    ) -> ImplicitAction {
        if !(m_donor.is_finite()
            && m_donor > 0.0
            && m_accretor.is_finite()
            && m_accretor > 0.0
            && gap_donor.is_finite()
            && gap_accretor.is_finite())
        {
            self.num_tries += 1;
            return ImplicitAction::Retry;
        }
        let tol = self.controls.implicit_scheme_tolerance;
        let (f, in_contact) = Self::contact_residual(
            gap_donor,
            gap_accretor,
            m_donor,
            m_accretor,
            tol,
        );
        let both_overflow = gap_donor >= -tol && gap_accretor >= -tol;
        self.evaluate_gap_residual_try(
            current_mdot,
            f,
            in_contact,
            both_overflow,
        )
    }

    #[allow(clippy::float_cmp)]
    fn evaluate_gap_residual_try(
        &mut self,
        current_mdot: f64,
        f: f64,
        use_sum: bool,
        both_overflow: bool,
    ) -> ImplicitAction {
        let mut new_mdot = current_mdot;
        self.num_tries += 1;
        if !f.is_finite() {
            return ImplicitAction::Retry;
        }
        let tol = self.controls.implicit_scheme_tolerance;
        if f < 0.0 && current_mdot.abs() == 0.0 {
            // MESA `binary_mdot.f90:133`: detached early-accept applies only
            // outside the `use_sum` contact branch. When both stars overflow
            // with `|f| > tol`, never accept silent zero transfer.
            if use_sum && both_overflow && f.abs() > tol {
                eprintln!(
                    "contact RLOF: refusing silent Accept(0.0) with both \
                     stars overflowing (f={f:.3e}, tol={tol:.3e})"
                );
            } else {
                return ImplicitAction::Accept(0.0);
            }
        }
        if f.abs() <= tol {
            return ImplicitAction::Accept(new_mdot);
        }
        if self.num_tries > self.controls.max_tries_to_achieve {
            return ImplicitAction::Retry;
        }
        if self.num_tries == 1 {
            // `binary_mdot.f90:214-220`: initialize bracket and contact step.
            self.have_lo = false;
            self.have_hi = false;
            self.mdot_lo = 0.0;
            self.mdot_hi = 0.0;
            self.fixed_delta_mdot = current_mdot * (1.0 - self.change_factor);
        }

        new_mdot = self.pick_next_mdot(f, current_mdot, use_sum);
        let roche_min = self.controls.roche_min_mdot_msun_yr * MSUN / SECYER;
        // `binary_mdot.f90:252-254`: detachment floor applies only to
        // `roche_lobe` or non-`use_sum` contact; never clamp `new_mdot` to
        // zero when `use_sum` is driving it across zero to switch donor.
        if -new_mdot < roche_min && f < 0.0 && !use_sum {
            return ImplicitAction::Accept(0.0);
        }
        let max_abs =
            self.controls.max_implicit_abs_mdot_msun_yr * MSUN / SECYER;
        if current_mdot == -max_abs && current_mdot > new_mdot {
            return ImplicitAction::Accept(-max_abs);
        }
        if -new_mdot > max_abs {
            new_mdot = -max_abs;
        }
        if self.have_hi && self.have_lo {
            let min_mag = self.mdot_hi.abs().min(self.mdot_lo.abs());
            if (self.mdot_hi - self.mdot_lo).abs()
                < self.controls.implicit_scheme_tiny_factor * min_mag
            {
                return ImplicitAction::Accept(current_mdot);
            }
        }
        let boost_every = self.controls.num_tries_for_increase_change_factor;
        if boost_every > 0
            && self.controls.change_factor_increase > 1.0
            && !(self.have_lo && self.have_hi)
            && self.num_tries.is_multiple_of(boost_every)
        {
            self.change_factor = self
                .controls
                .max_change_factor
                .min(self.controls.change_factor_increase * self.change_factor);
        }
        ImplicitAction::Redo(new_mdot)
    }

    #[allow(clippy::manual_midpoint)]
    fn pick_next_mdot(
        &mut self,
        f: f64,
        mdot_current: f64,
        use_sum: bool,
    ) -> f64 {
        let starting_mdot =
            -self.controls.starting_mdot_msun_yr * MSUN / SECYER;
        if self.have_lo && self.have_hi {
            let do_cubic = (self.num_tries.is_multiple_of(2)
                && self.controls.solver_type == ImplicitSolverType::Both)
                || self.controls.solver_type == ImplicitSolverType::Cubic;
            let mut next = 0.0;
            if do_cubic {
                next = find0_quadratic(
                    self.mdot_lo,
                    self.f_lo,
                    mdot_current,
                    f,
                    self.mdot_hi,
                    self.f_hi,
                )
                .unwrap_or_else(|| {
                    find0(self.mdot_lo, self.f_lo, self.mdot_hi, self.f_hi)
                });
            }
            if f >= 0.0 {
                self.mdot_lo = mdot_current;
                self.f_lo = f;
            } else {
                self.mdot_hi = mdot_current;
                self.f_hi = f;
            }
            if do_cubic {
                next
            } else {
                0.5 * (self.mdot_hi + self.mdot_lo)
            }
        } else if self.have_lo {
            if f < 0.0 {
                self.mdot_hi = mdot_current;
                self.f_hi = f;
                self.have_hi = true;
                0.5 * (self.mdot_hi + self.mdot_lo)
            } else {
                self.mdot_lo = mdot_current;
                self.f_lo = f;
                self.mdot_lo * self.change_factor
            }
        } else if self.have_hi {
            if f >= 0.0 {
                self.mdot_lo = mdot_current;
                self.f_lo = f;
                self.have_lo = true;
                0.5 * (self.mdot_hi + self.mdot_lo)
            } else {
                self.mdot_hi = mdot_current;
                self.f_hi = f;
                if use_sum && self.num_tries.is_multiple_of(2) {
                    self.mdot_hi + self.fixed_delta_mdot
                } else {
                    self.mdot_hi / self.change_factor
                }
            }
        } else if mdot_current > starting_mdot && mdot_current.abs() == 0.0 {
            starting_mdot
        } else if f >= 0.0 {
            self.mdot_lo = mdot_current;
            self.f_lo = f;
            self.have_lo = true;
            self.mdot_lo * self.change_factor
        } else {
            self.mdot_hi = mdot_current;
            self.f_hi = f;
            self.have_hi = true;
            if use_sum && self.num_tries.is_multiple_of(2) {
                self.mdot_hi + self.fixed_delta_mdot
            } else {
                self.mdot_hi / self.change_factor
            }
        }
    }
}

/// Adapts `change_factor` at the end of a committed step matching
/// `binary_finish_step` (`binary/private/binary_evolve.f90:506-519`).
#[must_use]
#[allow(clippy::float_cmp)]
pub fn update_change_factor(
    change_factor: f64,
    mdot_old: f64,
    mdot_new: f64,
    controls: &RlofControls,
) -> f64 {
    if mdot_old == mdot_new || mdot_new == 0.0 || mdot_old == 0.0 {
        return change_factor;
    }
    let ratio = if mdot_new < mdot_old {
        mdot_new / mdot_old
    } else {
        mdot_old / mdot_new
    };
    let next = change_factor * (1.0 - controls.implicit_lambda)
        + controls.implicit_lambda
            * (1.0 + controls.change_factor_fraction * (ratio - 1.0));
    next.clamp(controls.min_change_factor, controls.max_change_factor)
}

/// Builds a [`DonorSurfaceState`] from the donor's outer zone (`k = 0`) and
/// orbital parameters (`g`, `cm`, `g cm^-3`, `dyn cm^-2`, `K`).
///
/// Because `EosOut` does not carry MESA's `res(i_mu)`, computes
/// `P_gas = P_eos - (CRAD / 3) * T^4` and `mu = rho * KERG * T / (AMU * P_gas)`.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if the donor has no zones or
/// any derived surface quantity is non-positive or non-finite.
pub fn donor_surface_state(
    state: &State,
    derived: &Derived,
    m_donor: f64,
    m_accretor: f64,
    r_donor: f64,
    roche_donor: f64,
) -> Result<DonorSurfaceState, BinaryKernelError> {
    if state.n_zones() == 0 || derived.eos.ln_p.val.is_empty() {
        return Err(BinaryKernelError::InvalidInput("donor surface zone"));
    }
    let rho_surf = exp(state.ln_rho[0]);
    let t_surf = exp(state.ln_t[0]);
    let p_surf = exp(derived.eos.ln_p.val[0]);
    require_positive(rho_surf, "rho_surf")?;
    require_positive(t_surf, "t_surf")?;
    require_positive(p_surf, "p_surf")?;
    let t2 = t_surf * t_surf;
    let p_rad = (CRAD / 3.0) * (t2 * t2);
    let p_gas = p_surf - p_rad;
    require_positive(p_gas, "p_gas_surf")?;
    let mu_surf = (rho_surf * KERG * t_surf) / (AMU * p_gas);
    require_positive(mu_surf, "mu_surf")?;
    Ok(DonorSurfaceState {
        m_donor,
        m_accretor,
        r_donor,
        rl_donor: roche_donor,
        rho_surf,
        p_surf,
        t_surf,
        mu_surf,
    })
}

/// Mass-weighted composition removed from the outer `dm_remove` (`g`, `>= 0`)
/// of `donor_state`, matching MESA's `xa_removed` in
/// `set_accretion_composition` (`binary/private/binary_mdot.f90:988-1021`).
///
/// For `dm_remove == 0.0` (or smaller than `dm[0]`), returns zone `0`'s mass
/// fractions. Normalizes only if rounding shifts `sum` slightly away from
/// `1.0` so [`spyres_next_engine::mesh::MassRate::validate`] always accepts.
#[must_use]
pub fn removed_surface_x(donor_state: &State, dm_remove: f64) -> Vec<f64> {
    let ns = donor_state.x.n_species();
    let nz = donor_state.n_zones();
    if ns == 0 || nz == 0 {
        return Vec::new();
    }
    let mut xa = vec![0.0_f64; ns];
    if dm_remove <= 0.0 || dm_remove <= donor_state.dm[0] {
        for (s, v) in xa.iter_mut().enumerate() {
            *v = donor_state.x.get(s, 0);
        }
    } else {
        let mut remaining = dm_remove;
        let mut taken = 0.0_f64;
        for k in 0..nz {
            if remaining <= 0.0 {
                break;
            }
            let take = donor_state.dm[k].min(remaining);
            for (s, v) in xa.iter_mut().enumerate() {
                *v += take * donor_state.x.get(s, k);
            }
            taken += take;
            remaining -= take;
        }
        if taken > 0.0 {
            for v in &mut xa {
                *v /= taken;
            }
        }
    }
    let sum: f64 = xa.iter().sum();
    if sum > 0.0 && (sum - 1.0).abs() > 1.0e-15 {
        for v in &mut xa {
            *v /= sum;
        }
    }
    xa
}

#[cfg(test)]
mod contact_tests {
    use super::*;

    #[test]
    fn contact_residual_matches_mesa_branches_for_q_below_and_above_one() {
        let tol = 2.0e-4;
        // Detached: accretor underfills and donor below -tol.
        let (f_det, in_c) = ImplicitRitterSolver::contact_residual(
            -1.0e-2, -0.2, 70.0, 65.0, tol,
        );
        assert!(!in_c);
        assert!((f_det - 2.0 * (-1.0e-2 + 0.5 * tol)).abs() <= 1.0e-15);
        // Contact, q < 1.
        let q_lo = 65.0_f64 / 70.0;
        let slope_lo = q_lo.powf(-0.52);
        let (f_lo, in_lo) =
            ImplicitRitterSolver::contact_residual(0.05, 0.03, 70.0, 65.0, tol);
        assert!(in_lo);
        assert!((f_lo - (0.05 * slope_lo - 0.03)).abs() <= 1.0e-15);
        // Contact, q >= 1.
        let q_hi = 70.0_f64 / 65.0;
        let slope_hi = q_hi.powf(-0.52);
        let (f_hi, in_hi) =
            ImplicitRitterSolver::contact_residual(0.05, 0.03, 65.0, 70.0, tol);
        assert!(in_hi);
        assert!((f_hi - (0.05 - 0.03 / slope_hi)).abs() <= 1.0e-15);
    }

    #[test]
    fn evaluate_contact_try_accepts_detached_and_converged_contact() {
        let ctl = RlofControls {
            implicit_scheme_tolerance: 2.0e-4,
            mdot_scheme: MdotScheme::Contact,
            ..RlofControls::default()
        };
        let mut s = ImplicitRitterSolver::new(ctl.clone(), 1.2);
        assert_eq!(
            s.evaluate_contact_try(0.0, -0.05, -0.1, 70.0, 65.0),
            ImplicitAction::Accept(0.0)
        );
        let mut s2 = ImplicitRitterSolver::new(ctl, 1.2);
        let q = 65.0_f64 / 70.0;
        let gap_a = 0.02 * q.powf(-0.52);
        assert_eq!(
            s2.evaluate_contact_try(-1.0e-6, 0.02, gap_a, 70.0, 65.0),
            ImplicitAction::Accept(-1.0e-6)
        );
    }

    #[test]
    fn contact_overflow_never_accepts_silent_zero_and_uses_sum_step() {
        let ctrl = RlofControls {
            implicit_scheme_tolerance: 2.0e-4,
            mdot_scheme: MdotScheme::Contact,
            roche_min_mdot_msun_yr: 1.0e-12,
            ..RlofControls::default()
        };
        // Both stars overflowing with |f| > tol at mdot = 0: must NOT Accept(0).
        let mut s0 = ImplicitRitterSolver::new(ctrl.clone(), 1.2);
        match s0.evaluate_contact_try(0.0, 0.0195, 0.0215, 69.1, 65.4) {
            ImplicitAction::Redo(next) => {
                assert!(next < 0.0, "expected nonzero redo, got {next}");
            }
            other => panic!("expected Redo, got {other:?}"),
        }
        // Negative f with tiny negative mdot in contact use_sum must Redo via
        // fixed_delta_mdot (crossing zero to trigger donor switch), NOT Accept(0).
        let mut s1 = ImplicitRitterSolver::new(ctrl, 1.2);
        let m0 = -1.0e-6 * MSUN / SECYER;
        let first = s1.evaluate_contact_try(m0, 0.0195, 0.0205, 69.1, 65.4);
        assert!(matches!(first, ImplicitAction::Redo(_)), "got {first:?}");
        let m_tiny = -1.0e-13 * MSUN / SECYER;
        let second =
            s1.evaluate_contact_try(m_tiny, 0.0195, 0.0205, 69.1, 65.4);
        match second {
            ImplicitAction::Redo(next) => {
                assert!(
                    next > 0.0,
                    "expected contact use_sum step to cross zero, got {next}"
                );
            }
            other => panic!("expected Redo crossing zero, got {other:?}"),
        }
    }

    #[test]
    fn flip_for_contact_donor_switch_swaps_negates_and_halves_delta() {
        let ctrl = RlofControls {
            implicit_scheme_tolerance: 2.0e-4,
            mdot_scheme: MdotScheme::Contact,
            ..RlofControls::default()
        };
        let mut s = ImplicitRitterSolver::new(ctrl, 1.5);
        // Prime bracket on try 1 (f < 0 -> have_hi = true, have_lo = false).
        let m0 = -2.0e-6 * MSUN / SECYER;
        let _ = s.evaluate_contact_try(m0, 0.01, 0.03, 70.0, 65.0);
        let d0 = s.fixed_delta_mdot;
        assert!(d0 > 0.0);
        let (h_lo, h_hi, _, m_hi) = s.bracket();
        assert!(!h_lo && h_hi && m_hi == m0);
        s.flip_for_contact_donor_switch(false);
        let (h_lo2, h_hi2, m_lo2, m_hi2) = s.bracket();
        assert!(h_lo2 && !h_hi2);
        assert_eq!(m_lo2, -m0);
        assert_eq!(m_hi2, 0.0);
        assert!((s.fixed_delta_mdot - 0.5 * d0).abs() <= 1.0e-30);
    }
}
