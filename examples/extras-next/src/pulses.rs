// SPDX-License-Identifier: GPL-3.0-or-later
//! `c13_pocket`: the run stops after a count of thermal pulses (`#2225`).

use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, StarHooks, StepAction,
};

/// `c13_pocket`'s `extras_finish_step` (`src/run_star_extras.f90:317-463`),
/// the parts that stop the run. A thermal pulse starts when
/// `power_he_burn` passes `1e4` Lsun and ends when
/// `power_h_burn / power_he_burn` passes 10 (`:377-398`, `:426-437`).
/// Part 2 (`x_integer_ctrl(1) == 2`) watches the helium-core mass for
/// third dredge-up and stops once the second pulse after the first one
/// with dredge-up is over (`:400-420`); part 4 stops once the first pulse
/// is over (`:439-446`). Parts 1 and 3 never stop: part 1 records
/// lifetimes and the depth of first dredge-up for its end-of-run values
/// only (`:335-373`), which this run does not write.
#[derive(Debug, Clone, Copy)]
pub struct C13Pocket {
    /// `x_integer_ctrl(1)`, the part number.
    pub part: i64,
    /// `TP_count`, pulses so far (0 at the start, `:150`, `:157`).
    pub tp_count: i64,
    /// `in_LHe_peak` (false at the start, `:154`, `:158`).
    pub in_lhe_peak: bool,
    /// `mcore_at_TP`, `he_core_mass` (Msun) at the start of the last
    /// pulse (part 2; 0 at the start, `:148`).
    pub mcore_at_tp: f64,
    /// `mcore_min_after_TP`, the least `he_core_mass` (Msun) since then
    /// (part 2; 0 at the start, `:149`).
    pub mcore_min_after_tp: f64,
    /// `TP_with_3DUP`, the pulse at which dredge-up was first seen
    /// (part 2; 0 at the start, `:153`).
    pub tp_with_3dup: i64,
}

/// Part 2's termination text (`:416`).
pub const THIRD_PULSE: &str = "third pulse with 3DUP has occurred";
/// Part 4's termination text (`:442`), also the case's
/// `required_termination_code_string` (`inlist_c13_pocket:10`).
pub const ONE_PULSE: &str = "one thermal pulse cycle complete";

const C13_POCKET: Declaration = Declaration {
    extras_sha256:
        "53885d7bc9a6c6e037b6a943f7030f80d803c9b54262ce9e68848f0a0d88730d",
    controls: &[
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:53, 76, 137, 334, 451, 484",
        },
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::OutputOnly("after_evolve"),
            reads: "src/run_star_extras.f90:548",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::OutputOnly("after_evolve"),
            reads: "src/run_star_extras.f90:549",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::OutputOnly("after_evolve"),
            reads: "src/run_star_extras.f90:550",
        },
        ControlDecl {
            name: "x_ctrl(4)",
            usage: ControlUse::OutputOnly("after_evolve"),
            reads: "src/run_star_extras.f90:551",
        },
    ],
    redo_or_retry: &[],
    not_written: &[
        "part 4's end-of-run values max_c13, mass_max_c13, pocket_mass_c13 \
         and delta_surface_c12, and their check against x_ctrl(1:4) \
         (src/run_star_extras.f90:515-576; delta_surface_c12 needs \
         surface_c12 at startup, :159)",
        "parts 1 and 2's end-of-run values (src/run_star_extras.f90:485-512) \
         and what part 1 records for them (:335-373)",
        "the pulse and lifetime records in the photo, for a restart \
         (src/run_star_extras.f90:44-88)",
        "part 4's pgstar Abundance axis limits \
         (src/run_star_extras.f90:451-461)",
    ],
};

impl C13Pocket {
    /// The state of part `part` at the start of a run (`:136-160`).
    #[must_use]
    pub const fn new(part: i64) -> Self {
        Self {
            part,
            tp_count: 0,
            in_lhe_peak: false,
            mcore_at_tp: 0.0,
            mcore_min_after_tp: 0.0,
            tp_with_3dup: 0,
        }
    }

    /// One step's pulse bookkeeping, from `power_h_burn` `l_h` and
    /// `power_he_burn` `l_he` (Lsun) and, in part 2 only, `he_core` giving
    /// `he_core_mass` (Msun). Returns the termination text when the run
    /// stops. Upstream's tests as written, so a NaN ratio (both powers
    /// zero) does not end a pulse, as there.
    ///
    /// # Errors
    /// As `he_core`.
    pub fn step<E>(
        &mut self,
        l_h: f64,
        l_he: f64,
        he_core: impl FnOnce() -> Result<f64, E>,
    ) -> Result<Option<&'static str>, E> {
        match self.part {
            2 => {
                let he = he_core()?;
                if !self.in_lhe_peak {
                    if l_he > 1e4 {
                        self.in_lhe_peak = true;
                        self.tp_count += 1;
                        self.mcore_at_tp = he;
                        self.mcore_min_after_tp = self.mcore_at_tp;
                    }
                } else if l_h / l_he > 10.0 {
                    self.in_lhe_peak = false;
                }
                if self.tp_count > 0 {
                    self.mcore_min_after_tp = self.mcore_min_after_tp.min(he);
                }
                if self.tp_with_3dup == 0
                    && (self.mcore_min_after_tp - self.mcore_at_tp) < -1e-4
                {
                    self.tp_with_3dup = self.tp_count;
                }
                Ok((!self.in_lhe_peak
                    && self.tp_with_3dup > 0
                    && self.tp_count - self.tp_with_3dup == 2)
                    .then_some(THIRD_PULSE))
            }
            4 => {
                // `mcore_min_after_TP = mcore_at_TP` (`:433`) is not kept:
                // part 4 never reads it.
                if !self.in_lhe_peak {
                    if l_he > 1e4 {
                        self.in_lhe_peak = true;
                        self.tp_count += 1;
                    }
                } else if l_h / l_he > 10.0 {
                    self.in_lhe_peak = false;
                }
                Ok((!self.in_lhe_peak && self.tp_count == 1)
                    .then_some(ONE_PULSE))
            }
            _ => Ok(None),
        }
    }
}

impl StarHooks for C13Pocket {
    fn declaration(&self) -> &Declaration {
        &C13_POCKET
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.part != 2 && self.part != 4 {
            return Ok(StepAction::Continue);
        }
        let r = view.report;
        let ph = r.power_h_burn().map_err(|e| e.to_string())?;
        let phe = r.power_he_burn().map_err(|e| e.to_string())?;
        let stop = self
            .step(ph, phe, || r.he_core_mass())
            .map_err(|e| e.to_string())?;
        Ok(stop.map_or(StepAction::Continue, |t| {
            StepAction::Terminate(t.to_owned())
        }))
    }
}
