// SPDX-License-Identifier: GPL-3.0-or-later
//! Hold of the radiative TDC root at a face whose convective root has
//! cycled late in one structure solve (`#2225`, `#2378`, on by default).
//!
//! Departure from MESA (#2378): a face whose TDC solution switches from a
//! convective root to the radiative root (`Y = radY`, no speed at the end
//! of the step) twice after solver iteration 10 of one solve takes the
//! radiative root for the rest of that solve wherever it is a root of `Q`
//! (`Af(radY) = 0`); MESA always prefers the convective root while one
//! exists (`turb/private/tdc.f90:96-160`).
//!
//! Why: at a face near `gradr = grada` with a start speed, `Q(Y)` can have
//! three negative roots (the coasting root near `Y = 0`, a middle root,
//! and `Y = radY` where the convection dies within the step). Holding `Y`
//! fixed over the step is what makes the roots several. When the
//! structure's root lies where all three exist, preferring the coasting
//! root sends each Newton iterate across the fold where it vanishes, and
//! the next back, a two-cycle with no fixed point; MESA meets the same
//! cycle and accepts an iterate after its tenth iteration under loosened
//! residual tolerances and a damped correction (`star_solver.f90:395-497`),
//! or retries the step. The radiative root is a solution of the same step
//! equations, and with it held the solve converges.
//!
//! Last resort: switches count only after solver iteration
//! [`TdcHold::after_iter`] (default `10`, where MESA itself turns to its
//! loosest residual tolerances, `gold_iter_for_resid_tol3` and
//! `gold2_iter_for_resid_tol3`, `controls.defaults:9333, 9383`), so a solve
//! that converges within 11 iterations is MESA's bit for bit, and before
//! that iteration the faces are not even classified
//! ([`TdcHold::recording`]). Only the second
//! switch holds: a poor iterate may throw a healthy face across the fold
//! once, and there the coasting root exists and is the one taken; a return
//! trip shows the cycle. Per solve the summary line `tdc-hold:` on
//! standard error counts the faces held and the faces that switched once
//! and came back to the convective root by themselves.
//!
//! State: the per-face record is shared by every clone (the structure's
//! context, the mixing's copy and the post-solve gradients read the same
//! faces, [`crate::conv_speed::TdcStart`]), cleared at the start of each
//! structure solve and resized to its zones.

use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};

use crate::mlt::MixClass;

/// Last class unknown (no evaluation of the face yet in this solve).
const UNSEEN: u8 = 0;
/// Last class convective.
const CONV: u8 = 1;
/// Last class radiative.
const RAD: u8 = 2;
/// Switches to the radiative root after which a face is held.
pub const HOLD_AT_SWITCH: u8 = 2;

/// Per-face record of one solve.
#[derive(Debug, Default)]
struct Faces {
    last: Vec<AtomicU8>,
    switches: Vec<AtomicU8>,
}

/// The hold: its setting and the shared per-face record.
#[derive(Debug, Clone, Default)]
pub struct TdcHold {
    /// The setting (default on, [`crate::StarConfig::tdc_hold`]).
    pub on: bool,
    /// MESA's `solver_iter` after which switches count (`0`: from the
    /// first evaluation). At `10` the hold is a last resort: it touches no
    /// solve before MESA itself turns to its loosest residual tolerances
    /// (`gold_iter_for_resid_tol3` and `gold2_iter_for_resid_tol3`, both
    /// `10`, `controls.defaults:9333, 9383`).
    pub after_iter: u32,
    /// Evaluations of the current solve, shared by every clone.
    evals: Arc<AtomicU32>,
    faces: Arc<RwLock<Faces>>,
    /// Model number and step of the current solve, for its summary.
    solve: Arc<RwLock<(u64, f64)>>,
}

/// Equal when the settings are: the record is solve state, not a setting.
impl PartialEq for TdcHold {
    fn eq(&self, other: &Self) -> bool {
        self.on == other.on && self.after_iter == other.after_iter
    }
}

impl TdcHold {
    /// The hold with the setting `on`.
    #[must_use]
    pub fn new(on: bool, after_iter: u32) -> Self {
        Self {
            on,
            after_iter,
            ..Self::default()
        }
    }

    /// Counts one evaluation of the solve (once per evaluation, before its
    /// rows, as [`crate::sticky::GradrSticky::begin_evaluation`]).
    pub fn begin_evaluation(&self) {
        if self.on {
            self.evals.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether this evaluation's classes matter: from solver iteration
    /// [`Self::after_iter`] on (that iteration sets the last class the
    /// next one's switch is judged from); before it the faces need not be
    /// classified at all.
    #[must_use]
    pub fn recording(&self) -> bool {
        self.on
            && (self.after_iter == 0
                || self.evals.load(Ordering::Relaxed) > self.after_iter)
    }

    /// Whether switches count in the current evaluation: MESA's
    /// `solver_iter = evaluations - 1` above [`Self::after_iter`].
    fn counting(&self) -> bool {
        self.after_iter == 0
            || self.evals.load(Ordering::Relaxed) > self.after_iter + 1
    }

    /// Starts a structure solve of `nz` zones of model `model` over `dt`
    /// (s): prints the previous solve's summary and clears the record.
    pub fn start_solve(&self, model: u64, dt: f64, nz: usize) {
        if !self.on {
            return;
        }
        self.summary();
        if let Ok(mut f) = self.faces.write() {
            f.last.clear();
            f.last.resize_with(nz, || AtomicU8::new(UNSEEN));
            f.switches.clear();
            f.switches.resize_with(nz, || AtomicU8::new(0));
        }
        if let Ok(mut s) = self.solve.write() {
            *s = (model, dt);
        }
        self.evals.store(0, Ordering::Relaxed);
    }

    /// Clears the record and the evaluation count without a summary: the
    /// solve starts over from the same start (`#2382`).
    pub fn restart(&self) {
        if !self.on {
            return;
        }
        if let Ok(f) = self.faces.read() {
            for (l, s) in f.last.iter().zip(&f.switches) {
                l.store(UNSEEN, Ordering::Relaxed);
                s.store(0, Ordering::Relaxed);
            }
        }
        self.evals.store(0, Ordering::Relaxed);
    }

    /// Whether face `k` is held radiative in this solve.
    #[must_use]
    pub fn is_held(&self, k: usize) -> bool {
        self.on
            && self.faces.read().is_ok_and(|f| {
                f.switches.get(k).is_some_and(|s| {
                    s.load(Ordering::Relaxed) >= HOLD_AT_SWITCH
                })
            })
    }

    /// Records face `k`'s class in the current evaluation (call only for
    /// faces with a start speed under TDC).
    pub fn record(&self, k: usize, class: MixClass) {
        if !self.on {
            return;
        }
        let Ok(f) = self.faces.read() else { return };
        let (Some(last), Some(sw)) = (f.last.get(k), f.switches.get(k)) else {
            return;
        };
        let now = if class == MixClass::None { RAD } else { CONV };
        let before = last.swap(now, Ordering::Relaxed);
        if before == CONV && now == RAD && self.counting() {
            let n = sw.load(Ordering::Relaxed);
            if n < HOLD_AT_SWITCH {
                sw.store(n + 1, Ordering::Relaxed);
            }
        }
    }

    /// Prints the current solve's summary when a face was held or
    /// switched once: `held` faces, faces that switched once and ended
    /// convective (`once-returned`) or radiative (`once-stayed`).
    pub fn summary(&self) {
        let Ok(f) = self.faces.read() else { return };
        let (mut held, mut back, mut stayed) = (Vec::new(), Vec::new(), 0);
        for (k, (s, l)) in f.switches.iter().zip(&f.last).enumerate() {
            match (s.load(Ordering::Relaxed), l.load(Ordering::Relaxed)) {
                (n, _) if n >= HOLD_AT_SWITCH => held.push(k),
                (1, CONV) => back.push(k),
                (1, _) => stayed += 1,
                _ => {}
            }
        }
        if held.is_empty() && back.is_empty() {
            return;
        }
        let (model, dt) = self.solve.read().map_or((0, 0.0), |s| *s);
        eprintln!(
            "tdc-hold: model {model} dt {dt:.4e} held {} {held:?} \
             once-returned {} {back:?} once-stayed {stayed}",
            held.len(),
            back.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::TdcHold;
    use crate::mlt::MixClass::{Convective, None};

    #[test]
    fn a_face_is_held_at_its_second_switch_to_radiative_and_not_at_its_first() {
        let h = TdcHold::new(true, 0);
        h.start_solve(1, 1.0, 3);
        for c in [None, Convective, None] {
            h.record(1, c);
        }
        assert!(!h.is_held(1), "one switch does not hold");
        h.record(1, Convective);
        h.record(1, None);
        assert!(h.is_held(1));
        assert!(!h.is_held(0) && !h.is_held(2));
        h.start_solve(2, 1.0, 3);
        assert!(!h.is_held(1), "a new solve clears the hold");
    }

    #[test]
    fn the_setting_off_holds_nothing() {
        let h = TdcHold::new(false, 0);
        h.start_solve(1, 1.0, 2);
        for c in [Convective, None, Convective, None, Convective, None] {
            h.record(0, c);
        }
        assert!(!h.is_held(0));
    }

    #[test]
    fn as_a_last_resort_no_switch_counts_before_solver_iteration_ten() {
        let h = TdcHold::new(true, 10);
        h.start_solve(1, 1.0, 1);
        // Evaluations 1-11 are solver_iter 0-10: switches there do not count.
        for i in 0..11 {
            h.begin_evaluation();
            h.record(0, if i % 2 == 0 { Convective } else { None });
        }
        assert!(!h.is_held(0));
        // From solver_iter 11 on, two switches hold.
        for c in [Convective, None, Convective, None] {
            h.begin_evaluation();
            h.record(0, c);
        }
        assert!(h.is_held(0));
        h.start_solve(2, 1.0, 1);
        h.begin_evaluation();
        h.record(0, Convective);
        h.begin_evaluation();
        h.record(0, None);
        assert!(!h.is_held(0), "a new solve counts its evaluations afresh");
    }

    #[test]
    fn clones_share_the_record() {
        let h = TdcHold::new(true, 0);
        let c = h.clone();
        h.start_solve(1, 1.0, 1);
        for k in [Convective, None, Convective, None] {
            h.record(0, k);
        }
        assert!(c.is_held(0));
    }
}
