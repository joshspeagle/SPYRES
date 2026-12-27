// SPDX-License-Identifier: GPL-3.0-or-later
//! Hold of the radiative TDC root at a face whose convective root has
//! cycled within one structure solve (`#2225`, lab setting, off by
//! default).
//!
//! Departure from MESA (#2225): with the setting on, a face whose TDC
//! solution has switched from a convective root to the radiative root
//! (`Y = radY`, no speed at the end of the step) twice in one solve takes
//! the radiative root for the rest of that solve wherever it is a root of
//! `Q` (`Af(radY) = 0`); MESA always prefers the convective root while one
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
//! residual tolerances and a damped correction (`star_solver.f90:395-497`).
//! The radiative root is a solution of the same step equations, and with
//! it held the solve converges.
//!
//! Only the second switch holds: a poor first iterate may throw a healthy
//! face across the fold once, and there the coasting root exists and is
//! the one taken; a return trip shows the cycle. Per solve the summary
//! line `tdc-hold:` on standard error counts the faces held and the faces
//! that switched once and came back to the convective root by themselves.
//!
//! State: the per-face record is shared by every clone (the structure's
//! context, the mixing's copy and the post-solve gradients read the same
//! faces, [`crate::conv_speed::TdcStart`]), cleared at the start of each
//! structure solve and resized to its zones.

use std::sync::atomic::{AtomicU8, Ordering};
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
    /// The setting (lab, default off).
    pub on: bool,
    faces: Arc<RwLock<Faces>>,
    /// Model number and step of the current solve, for its summary.
    solve: Arc<RwLock<(u64, f64)>>,
}

/// Equal when the settings are: the record is solve state, not a setting.
impl PartialEq for TdcHold {
    fn eq(&self, other: &Self) -> bool {
        self.on == other.on
    }
}

impl TdcHold {
    /// The hold with the setting `on`.
    #[must_use]
    pub fn new(on: bool) -> Self {
        Self {
            on,
            ..Self::default()
        }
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
        if before == CONV && now == RAD {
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
        let h = TdcHold::new(true);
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
        let h = TdcHold::new(false);
        h.start_solve(1, 1.0, 2);
        for c in [Convective, None, Convective, None, Convective, None] {
            h.record(0, c);
        }
        assert!(!h.is_held(0));
    }

    #[test]
    fn clones_share_the_record() {
        let h = TdcHold::new(true);
        let c = h.clone();
        h.start_solve(1, 1.0, 1);
        for k in [Convective, None, Convective, None] {
            h.record(0, k);
        }
        assert!(c.is_held(0));
    }
}
