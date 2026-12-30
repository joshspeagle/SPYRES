// SPDX-License-Identifier: GPL-3.0-or-later
//! `c13_pocket`: the run stops after a count of thermal pulses, and part 4
//! reports its carbon-13 pocket at the end (`#2225`).

use spyres_next_star::consts::M_SUN;
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StartView, StepAction,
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
///
/// Part 4 also records `surface_c12` at startup (`:159`) and at the end
/// reports the pocket: the peak `c13` abundance and its mass coordinate,
/// the mass where `c13` exceeds `5e-3`, and the change of `surface_c12`,
/// checked against `x_ctrl(1:4)` as upstream does (`:515-576`).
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
    /// `x_ctrl(1:4)`: the expected `max_c13`, `mass_max_c13`,
    /// `pocket_mass_c13` and `delta_surface_c12` of part 4 (`:548-551`).
    pub expected: [f64; 4],
    /// `initial_surface_c12`, `surface_c12` at startup (part 4, `:159`;
    /// 0 until then).
    pub initial_surface_c12: f64,
}

/// Part 4's tolerances of its check (`:553`, `:558`, `:563`, `:568`).
const TOLERANCES: [f64; 4] = [1e-2, 1e-2, 1e-5, 6e-4];
/// Names of part 4's end-of-run values, upstream's order (`:540-543`).
const ENDING_NAMES: [&str; 4] = [
    "max_c13",
    "mass_max_c13",
    "pocket_mass_c13",
    "delta_surface_c12",
];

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
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:548",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:549",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:550",
        },
        ControlDecl {
            name: "x_ctrl(4)",
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:551",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "part 4's TestHub file of its end-of-run values \
         (src/run_star_extras.f90:540-543); the values and the check go to \
         the run record",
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
            expected: [0.0; 4],
            initial_surface_c12: 0.0,
        }
    }

    /// As [`Self::new`], with part 4's expected values `x_ctrl(1:4)`.
    #[must_use]
    pub const fn with_expected(mut self, expected: [f64; 4]) -> Self {
        self.expected = expected;
        self
    }

    /// Part 4's end-of-run values from the last state (`:519-538`):
    /// `max_c13`, the first largest `c13` abundance; `mass_max_c13`
    /// (Msun), `mstar*(q + dq/2)/Msun` at its cell; `pocket_mass_c13`
    /// (Msun), the `dq` of every cell with `c13 > 5e-3` times
    /// `star_mass`; and `delta_surface_c12`, `surface_c12` less its value
    /// at startup. `x(k)` is the `c13` abundance of cell `k` (surface
    /// first), `q`, `dq` and `mstar` (g) as MESA's, `surface_c12` now.
    #[must_use]
    pub fn pocket(
        &self,
        x: impl Fn(usize) -> f64,
        q: &[f64],
        dq: &[f64],
        mstar: f64,
        surface_c12: f64,
    ) -> [f64; 4] {
        // Fortran `maxloc`: the first cell holding the largest value.
        let mut k_max = 0;
        for k in 1..q.len() {
            if x(k) > x(k_max) {
                k_max = k;
            }
        }
        let max_c13 = x(k_max);
        let mass_max_c13 = mstar * (q[k_max] + dq[k_max] / 2.0) / M_SUN;
        let mut pocket = 0.0;
        for (k, &d) in dq.iter().enumerate() {
            if x(k) > 5e-3 {
                pocket += d;
            }
        }
        let star_mass = mstar / M_SUN;
        pocket *= star_mass;
        [
            max_c13,
            mass_max_c13,
            pocket,
            surface_c12 - self.initial_surface_c12,
        ]
    }

    /// Upstream's check of part 4's values against [`Self::expected`]:
    /// returns `Ok(lines)` with actual, expected, difference, and tolerance
    /// for all four values when within tolerance, or `Err(msg)` naming the
    /// first failing value with its tolerance (`:553-575`).
    ///
    /// # Errors
    /// Returns the formatted `BAD` verdict message when any value exceeds its
    /// tolerance or is non-finite.
    pub fn check_verdict(&self, values: &[f64; 4]) -> Result<String, String> {
        let mut parts = Vec::with_capacity(4);
        for i in 0..4 {
            let diff = values[i] - self.expected[i];
            if !diff.is_finite() || diff.abs() > TOLERANCES[i] {
                return Err(format!(
                    "BAD: bad value for {}: {:e}, expected {:e}, \
                     difference {:e}, tol {:e}",
                    ENDING_NAMES[i],
                    values[i],
                    self.expected[i],
                    diff,
                    TOLERANCES[i]
                ));
            }
            parts.push(format!(
                "{}={:e} (expected {:e}, diff {:e}, tol {:e})",
                ENDING_NAMES[i],
                values[i],
                self.expected[i],
                diff,
                TOLERANCES[i]
            ));
        }
        Ok(format!(
            "GOOD: all values are within tolerance: {}",
            parts.join("; ")
        ))
    }

    /// Upstream's check of part 4's values against [`Self::expected`],
    /// returning the verdict line whether passing or failing.
    #[must_use]
    pub fn verdict(&self, values: &[f64; 4]) -> String {
        match self.check_verdict(values) {
            Ok(s) | Err(s) => s,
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

    fn startup(&mut self, view: &StartView<'_>) -> Result<(), String> {
        if self.part == 4 {
            self.tp_count = 0;
            self.in_lhe_peak = false;
            self.initial_surface_c12 =
                view.report.surface_avg_x(view.species.c12);
        }
        Ok(())
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.part != 4 {
            return Ok(None);
        }
        // `s% net_iso(ic13)` is 0 without c13, and the reads at `:523-531`
        // would leave the array: no defined value.
        let c13 = view.species.index("c13").ok_or_else(|| {
            "c13_pocket part 4 reads c13 at the end \
             (src/run_star_extras.f90:519-531), and the network has none"
                .to_owned()
        })?;
        let r = view.report;
        let values = self.pocket(
            |k| view.state.x.get(c13, k),
            r.q(),
            r.dq(),
            r.mstar(),
            r.surface_avg_x(view.species.c12),
        );
        let (line, verdict) = if view.stop.starts_with("max_steps") {
            (self.verdict(&values), CheckVerdict::None)
        } else {
            match self.check_verdict(&values) {
                Ok(s) => (s, CheckVerdict::Passed),
                Err(s) => (s, CheckVerdict::Failed),
            }
        };
        Ok(Some(Ending {
            values: ENDING_NAMES.iter().copied().zip(values).collect(),
            lines: vec![line],
            verdict,
        }))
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

#[cfg(test)]
mod tests {
    use super::{C13Pocket, ENDING_NAMES, TOLERANCES};

    #[test]
    fn check_verdict_prints_actual_expected_and_tol_and_errs_when_bad() {
        let pocket = C13Pocket::new(4).with_expected([0.05, 0.6, 1e-4, -1e-4]);
        let good = pocket.check_verdict(&pocket.expected).expect("in tol");
        assert!(good.starts_with("GOOD:"), "{good}");
        for name in ENDING_NAMES {
            assert!(good.contains(name), "missing {name} in {good}");
        }
        assert!(good.contains("tol "), "{good}");

        let mut bad_vals = pocket.expected;
        bad_vals[0] += 2.0 * TOLERANCES[0];
        let err = pocket.check_verdict(&bad_vals).unwrap_err();
        assert!(err.starts_with("BAD:"), "{err}");
        assert!(
            err.contains(ENDING_NAMES[0]) && err.contains("tol "),
            "{err}"
        );
        assert!(spyres_next_star::hooks::require_good_verdict(
            "c13_pocket",
            "one thermal pulse cycle complete",
            Some(&pocket.verdict(&bad_vals)),
        )
        .is_err());
        assert!(spyres_next_star::hooks::require_good_verdict(
            "c13_pocket",
            "one thermal pulse cycle complete",
            None,
        )
        .is_err());
    }
}
