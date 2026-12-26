// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `make_gradr_sticky_in_solver_iters` (`#2222`): a face found
//! with `no_mixing` in a Newton evaluation after the fourth correction
//! stays radiative for the rest of the solve.
//!
//! MESA (`star/private/turb_info.f90:48-62, 213-224`) sets
//! `fixed_gradr_for_rest_of_solver_iters(k)` when face `k` comes out of
//! `do1_mlt_2` with `mlt_mixing_type == no_mixing` in an evaluation with
//! `solver_iter > 3`; while the flag is set, `do1_mlt_2` makes the face
//! `no_mixing` with `gradT = gradr` before calling the mixing-length theory
//! (`set_no_mixing('gradr_sticky')`, `:291-330`). The rule is on when the
//! switch is, or when `min_logT_for_make_gradr_sticky_in_solver_iters <
//! 1d20` and the largest start-of-step `log10 T` reaches it (`:213-219`).
//!
//! Counting: MESA evaluates the state after its `n`-th correction with
//! `solver_iter = n` (`star_solver.f90:189-191, 266, 284, 610`), the first
//! evaluation at `solver_iter = 0`. The engine's Newton evaluates once per
//! iteration, at the start of it, so evaluation `e` of a solve (from 1)
//! has `solver_iter = e - 1`, and latching starts at `e = 5`.
//!
//! Clearing: MESA clears the flags in `set_vars` while mixing information
//! may still change (`hydro_vars.f90:567-570`, `okay_to_set_mixing_info`
//! set at `evolve.f90:569` for each try); the solver's own `set_vars`
//! skips mixing information (`solver_support.f90:835`), so the flags hold
//! through the solve and through the evaluations after it, which honour a
//! latched face whatever `solver_iter` is (`turb_info.f90:220`). Here they
//! are Newton state: cleared at the start of each structure solve
//! ([`GradrSticky::start_solve`]) and held until the next.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use crate::mlt::MixClass;

/// MESA's `solver_iter` above which an evaluation latches
/// (`turb_info.f90:56`).
const LATCH_AFTER_SOLVER_ITER: u32 = 3;

/// First Newton iteration at which [`crate::time::RemainingError`] may
/// report a growing correction as divergence while the rule holds: the
/// latch first acts in evaluation `LATCH_AFTER_SOLVER_ITER + 2` (5), whose
/// correction is iteration 5, and the growth test waits until two
/// corrections after it have been compared, from iteration 7. MESA's own
/// jump limits are off at their defaults (`corr_norm_jump_limit = 1d99`,
/// `max_corr_jump_limit = 1d12`, `controls.defaults:8927-8957`,
/// `star_solver.f90:543-553`), so a solve of a latching star cycles until
/// the latch acts and converges after it; an earlier growth test stops it
/// first (`#2222`).
pub const GROWTH_TEST_FROM_WHEN_LATCHING: u32 = LATCH_AFTER_SOLVER_ITER + 4;

/// MESA's `1d20` below which `min_logT_for_make_gradr_sticky_in_solver_iters`
/// is read (`turb_info.f90:215`).
const MIN_LOG_T_READ_BELOW: f64 = 1e20;

/// The settings and Newton state of the latch; the default is MESA's,
/// off (`controls.defaults:2457-2458`).
#[derive(Debug)]
pub struct GradrSticky {
    /// `make_gradr_sticky_in_solver_iters` (MESA default `.false.`).
    pub on: bool,
    /// `min_logT_for_make_gradr_sticky_in_solver_iters` (MESA default
    /// `1d99`: never).
    pub min_log_t: f64,
    /// The rule holds in this solve.
    active: bool,
    /// [`GradrSticky::active`] shared with the Newton termination
    /// ([`GradrSticky::active_flag`]); clones share it.
    active_flag: Arc<AtomicBool>,
    /// Evaluations of this solve so far.
    evals: AtomicU32,
    /// Latched faces (entry `k` is face `k`, 0 the surface face).
    latched: Vec<AtomicBool>,
}

impl Default for GradrSticky {
    fn default() -> Self {
        Self {
            on: false,
            min_log_t: 1e99,
            active: false,
            active_flag: Arc::new(AtomicBool::new(false)),
            evals: AtomicU32::new(0),
            latched: Vec::new(),
        }
    }
}

impl Clone for GradrSticky {
    fn clone(&self) -> Self {
        Self {
            on: self.on,
            min_log_t: self.min_log_t,
            active: self.active,
            active_flag: Arc::clone(&self.active_flag),
            evals: AtomicU32::new(self.evals.load(Ordering::Relaxed)),
            latched: self
                .latched
                .iter()
                .map(|b| AtomicBool::new(b.load(Ordering::Relaxed)))
                .collect(),
        }
    }
}

impl GradrSticky {
    /// The latch with MESA's settings `on` and `min_log_t`.
    #[must_use]
    pub fn new(on: bool, min_log_t: f64) -> Self {
        Self {
            on,
            min_log_t,
            ..Self::default()
        }
    }

    /// Starts a structure solve over `nz` faces whose start-of-step
    /// `ln T` values are `ln_t_start`: decides whether the rule holds
    /// (`turb_info.f90:213-219`, MESA's `ln10`) and clears every flag and
    /// the evaluation count.
    pub fn start_solve(&mut self, ln_t_start: &[f64], nz: usize) {
        self.active = self.on
            || (self.min_log_t < MIN_LOG_T_READ_BELOW
                && ln_t_start.iter().copied().reduce(f64::max).is_some_and(
                    |t| t / crate::consts::LN10 >= self.min_log_t,
                ));
        self.active_flag.store(self.active, Ordering::Relaxed);
        *self.evals.get_mut() = 0;
        self.latched.clear();
        if self.active {
            self.latched.resize_with(nz, || AtomicBool::new(false));
        }
    }

    /// Whether the rule holds in this solve.
    #[must_use]
    pub const fn active(&self) -> bool {
        self.active
    }

    /// A handle that reads [`GradrSticky::active`] of the current solve,
    /// for the Newton termination
    /// ([`crate::time::RemainingError::latch`]).
    #[must_use]
    pub fn active_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.active_flag)
    }

    /// Counts one evaluation of the solve (call once per evaluation,
    /// before its rows).
    pub fn begin_evaluation(&self) {
        if self.active {
            self.evals.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether face `k` is latched radiative.
    #[must_use]
    pub fn is_latched(&self, k: usize) -> bool {
        self.active
            && self
                .latched
                .get(k)
                .is_some_and(|b| b.load(Ordering::Relaxed))
    }

    /// Whether the current evaluation latches: MESA's `solver_iter =
    /// evaluations - 1 > 3`.
    #[must_use]
    pub fn latching(&self) -> bool {
        self.active
            && self.evals.load(Ordering::Relaxed) > LATCH_AFTER_SOLVER_ITER + 1
    }

    /// Records face `k`'s mixing class of the current evaluation: latches
    /// it when the evaluation latches and the class is `no_mixing`.
    pub fn record(&self, k: usize, class: MixClass) {
        if self.latching() && class == MixClass::None {
            if let Some(b) = self.latched.get(k) {
                b.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Number of latched faces.
    #[must_use]
    pub fn n_latched(&self) -> usize {
        self.latched
            .iter()
            .filter(|b| b.load(Ordering::Relaxed))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::GradrSticky;
    use crate::mlt::MixClass;

    fn evaluate(s: &GradrSticky, classes: &[MixClass]) {
        s.begin_evaluation();
        for (k, c) in classes.iter().enumerate() {
            s.record(k, *c);
        }
    }

    #[test]
    fn a_face_radiative_after_the_fourth_correction_stays_latched_and_earlier_ones_do_not(
    ) {
        let mut s = GradrSticky::new(true, 1e99);
        s.start_solve(&[20.0; 3], 3);
        let (n, c) = (MixClass::None, MixClass::Convective);
        // Evaluations 1-4 (solver_iter 0-3): face 0 radiative, no latch.
        for _ in 0..4 {
            evaluate(&s, &[n, c, c]);
            assert!(!s.is_latched(0));
        }
        // Evaluation 5 (solver_iter 4): faces 0 and 2 radiative latch.
        evaluate(&s, &[n, c, n]);
        assert!(s.is_latched(0) && !s.is_latched(1) && s.is_latched(2));
        // Later evaluations never unlatch; face 1 latches when radiative.
        evaluate(&s, &[c, n, c]);
        assert_eq!(s.n_latched(), 3);
        // A new solve clears every flag and the count.
        s.start_solve(&[20.0; 3], 3);
        assert_eq!(s.n_latched(), 0);
        evaluate(&s, &[n, n, n]);
        assert_eq!(s.n_latched(), 0);
    }

    #[test]
    fn the_rule_holds_with_the_switch_or_from_min_log_t_on_the_hottest_start_cell(
    ) {
        let ln10 = crate::consts::LN10;
        let hot = [9.0 * ln10, 9.6 * ln10];
        let mut off = GradrSticky::new(false, 1e99);
        off.start_solve(&hot, 2);
        assert!(!off.active() && !off.latching());
        let mut by_t = GradrSticky::new(false, 9.5);
        by_t.start_solve(&hot, 2);
        assert!(by_t.active());
        let mut too_cool = GradrSticky::new(false, 9.7);
        too_cool.start_solve(&hot, 2);
        assert!(!too_cool.active());
        // MESA reads the threshold only below 1d20.
        let mut unread = GradrSticky::new(false, 1e20);
        unread.start_solve(&[1e30], 1);
        assert!(!unread.active());
    }

    #[test]
    fn an_inactive_latch_never_latches() {
        let mut s = GradrSticky::new(false, 1e99);
        s.start_solve(&[20.0; 2], 2);
        for _ in 0..8 {
            evaluate(&s, &[MixClass::None, MixClass::None]);
        }
        assert_eq!(s.n_latched(), 0);
        assert!(!s.is_latched(0));
    }

    /// `#2222`: the flag handed to the Newton termination follows the rule
    /// of each solve, through clones as well.
    #[test]
    fn the_shared_flag_follows_the_rule_of_each_solve() {
        use std::sync::atomic::Ordering;
        let ln10 = crate::consts::LN10;
        let mut s = GradrSticky::new(false, 9.5);
        let flag = s.active_flag();
        let copy = s.clone();
        assert!(!flag.load(Ordering::Relaxed));
        s.start_solve(&[9.6 * ln10], 1);
        assert!(flag.load(Ordering::Relaxed));
        assert!(copy.active_flag().load(Ordering::Relaxed));
        s.start_solve(&[9.4 * ln10], 1);
        assert!(!flag.load(Ordering::Relaxed));
    }
}
