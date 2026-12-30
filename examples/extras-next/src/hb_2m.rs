// SPDX-License-Identifier: GPL-3.0-or-later
//! `hb_2M` part 3 (`inlist_hb_2M`): record `mass_conv_core` at the first step
//! with `center_he4 < 0.5` and check it at the end of the run against
//! `x_ctrl(1)` and `x_ctrl(2)` (`src/run_star_extras.f90:104-106, 123-147,
//! 232-237`).

use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StartView, StepAction,
};

use crate::stops::{int, real};
use crate::CaseValues;

/// Part number for `inlist_hb_2M` (`inlist_hb_2M_header:28`).
pub const HB_2M_PART: i64 = 3;

/// Declaration for `star/test_suite/hb_2M/src/run_star_extras.f90` at
/// MESA `26.4.1`.
pub const HB_2M_DECL: Declaration = Declaration {
    extras_sha256:
        "2176023213d4aad34bb37e2ae938338b8facf46e4f069309ec0a880a1b067a6d",
    controls: &[
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook("finish_step, after_evolve"),
            reads: "src/run_star_extras.f90:48, 64, 123, 232",
        },
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:135",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:136",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "history column mass_conv_core_y050 (src/run_star_extras.f90:172-186), \
         set by extras_finish_step at the first step with center_he4 < 0.5 \
         (:232-237)",
        "profile column zbar_div_abar (src/run_star_extras.f90:198-217)",
        "photo record of mass_conv_core_y050 (src/run_star_extras.f90:48-67)",
    ],
};

/// Hook implementing `hb_2M`'s part-3 `mass_conv_core_y050` capture and
/// end-of-run range check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hb2m {
    /// `x_integer_ctrl(1)`, the part number (`3` for `inlist_hb_2M`).
    pub part: i64,
    /// `x_ctrl(1)`, minimum allowed `mass_conv_core_y050` (Msun).
    pub min_mass_conv_core: f64,
    /// `x_ctrl(2)`, maximum allowed `mass_conv_core_y050` (Msun).
    pub max_mass_conv_core: f64,
    /// Convective core mass (Msun) captured on the first step with
    /// `center_he4 < 0.5`; `None` represents Fortran's unset `-1`.
    pub mass_conv_core_y050: Option<f64>,
}

impl Hb2m {
    /// Creates a new `hb_2M` hook for `part` and `[min_mass, max_mass]`
    /// (Msun).
    #[must_use]
    pub const fn new(
        part: i64,
        min_mass_conv_core: f64,
        max_mass_conv_core: f64,
    ) -> Self {
        Self {
            part,
            min_mass_conv_core,
            max_mass_conv_core,
            mass_conv_core_y050: None,
        }
    }

    /// Builds [`Hb2m`] from intake values.
    ///
    /// # Errors
    /// Returns an error if `x_integer_ctrl(1)`, `x_ctrl(1)`, or `x_ctrl(2)`
    /// cannot be parsed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        Ok(Self::new(
            int(values, "x_integer_ctrl(1)")?,
            real(values, "x_ctrl(1)")?,
            real(values, "x_ctrl(2)")?,
        ))
    }

    /// Records `mass_conv_core` (Msun) the first time `center_he4 < 0.5`
    /// during part 3 (`src/run_star_extras.f90:232-237`).
    pub fn record_step(&mut self, center_he4: f64, mass_conv_core: f64) {
        if self.part == HB_2M_PART
            && center_he4 < 0.5
            && self.mass_conv_core_y050.is_none()
        {
            self.mass_conv_core_y050 = Some(mass_conv_core);
        }
    }

    /// Evaluates the part-3 end-of-run check
    /// (`src/run_star_extras.f90:123-147`). Returns `Ok(None)` for other
    /// parts and `Ok(Some(Ending))` with explicit [`CheckVerdict`] otherwise.
    ///
    /// # Errors
    /// Never fails directly; out-of-range or unrecorded values return
    /// [`CheckVerdict::Failed`].
    pub fn evaluate_end(&self, stop: &str) -> Result<Option<Ending>, String> {
        if self.part != HB_2M_PART {
            return Ok(None);
        }
        if stop.starts_with("max_steps") {
            let mut values = Vec::new();
            let mut lines = Vec::new();
            if let Some(val) = self.mass_conv_core_y050 {
                values.push(("mass_conv_core_y050", val));
                lines.push(testhub_line(val));
            }
            lines.push(format!("hb_2M: end check not reached ({stop})"));
            return Ok(Some(Ending {
                values,
                lines,
                verdict: CheckVerdict::None,
            }));
        }
        let val = self.mass_conv_core_y050.unwrap_or(-1.0);
        let th_line = testhub_line(val);
        let ok = val.is_finite()
            && self.min_mass_conv_core.is_finite()
            && self.max_mass_conv_core.is_finite()
            && val >= self.min_mass_conv_core
            && val <= self.max_mass_conv_core;
        if ok {
            return Ok(Some(Ending {
                values: vec![("mass_conv_core_y050", val)],
                lines: vec![
                    th_line,
                    "all values are within tolerance".to_owned(),
                ],
                verdict: CheckVerdict::Passed,
            }));
        }
        let msg = format!(
            "bad value for mass_conv_core_y050 (min {:e}, val {val:e}, \
             max {:e})",
            self.min_mass_conv_core, self.max_mass_conv_core
        );
        eprintln!("{th_line}");
        eprintln!("{msg}");
        Ok(Some(Ending {
            values: vec![("mass_conv_core_y050", val)],
            lines: vec![th_line, msg],
            verdict: CheckVerdict::Failed,
        }))
    }
}

fn testhub_line(val: f64) -> String {
    format!(
        "{:<70}{val:8.3}",
        "[TestHub] Convective core mass at Yc = 0.5 (Msun): "
    )
}

impl StarHooks for Hb2m {
    fn declaration(&self) -> &Declaration {
        &HB_2M_DECL
    }

    fn startup(&mut self, _view: &StartView<'_>) -> Result<(), String> {
        self.mass_conv_core_y050 = None;
        Ok(())
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.part == HB_2M_PART && self.mass_conv_core_y050.is_none() {
            let center_he4 = view.report.center_avg_x(Some(view.species.he4));
            self.record_step(center_he4, view.row.mass_conv_core);
        }
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        self.evaluate_end(view.stop)
    }
}

#[cfg(test)]
mod tests {
    use super::{testhub_line, Hb2m};
    use spyres_next_star::hooks::CheckVerdict;

    #[test]
    fn records_once_on_first_step_below_half_and_ignores_other_parts() {
        let mut h = Hb2m::new(3, 0.14, 0.25);
        h.record_step(0.50, 0.18);
        assert_eq!(h.mass_conv_core_y050, None);
        h.record_step(0.499, 0.195);
        h.record_step(0.400, 0.220);
        assert_eq!(h.mass_conv_core_y050, Some(0.195));

        let mut other = Hb2m::new(2, 0.14, 0.25);
        other.record_step(0.40, 0.19);
        assert_eq!(other.mass_conv_core_y050, None);
        assert!(other
            .evaluate_end("xa_central_lower_limit")
            .unwrap()
            .is_none());
    }

    #[test]
    fn checks_inclusive_bounds_and_rejects_missing_value() {
        for val in [0.14, 0.25] {
            let mut h = Hb2m::new(3, 0.14, 0.25);
            h.record_step(0.49, val);
            let ending = h
                .evaluate_end("xa_central_lower_limit")
                .expect("in range")
                .expect("part 3 produces ending");
            assert_eq!(ending.verdict, CheckVerdict::Passed);
            assert_eq!(ending.values, vec![("mass_conv_core_y050", val)]);
            assert_eq!(ending.lines[0], testhub_line(val));
            assert_eq!(ending.lines[1], "all values are within tolerance");
        }

        for val in [0.139, 0.251] {
            let mut h = Hb2m::new(3, 0.14, 0.25);
            h.record_step(0.49, val);
            let ending = h
                .evaluate_end("xa_central_lower_limit")
                .expect("out of range returns ending")
                .expect("part 3 produces ending");
            assert_eq!(ending.verdict, CheckVerdict::Failed);
            assert!(
                ending.lines[1].contains("bad value for mass_conv_core_y050"),
                "{}",
                ending.lines[1]
            );
        }

        let unset = Hb2m::new(3, 0.14, 0.25);
        let ending = unset
            .evaluate_end("xa_central_lower_limit")
            .expect("missing value returns ending")
            .expect("part 3 produces ending");
        assert_eq!(ending.verdict, CheckVerdict::Failed);
        assert!(
            ending.lines[1].contains("bad value for mass_conv_core_y050"),
            "{}",
            ending.lines[1]
        );
        let early = unset
            .evaluate_end("max_steps 10")
            .expect("cap")
            .expect("ending");
        assert_eq!(early.verdict, CheckVerdict::None);
    }
}
