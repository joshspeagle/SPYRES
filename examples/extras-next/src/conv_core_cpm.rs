// SPDX-License-Identifier: GPL-3.0-or-later
//! `conv_core_cpm` end-of-run convective-core mass check
//! (`star/test_suite/conv_core_cpm/src/run_star_extras.f90:93-107`).

use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StartView, StepAction,
};

use crate::stops::real;
use crate::CaseValues;

/// Declaration for `star/test_suite/conv_core_cpm/src/run_star_extras.f90`
/// at MESA `26.4.1`.
pub const CONV_CORE_CPM_DECL: Declaration = Declaration {
    extras_sha256:
        "eaca8e274a87bf3e9a15b0d26a415c2544482c33f8a2b40548381facd7f14c66",
    controls: &[
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:93",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("after_evolve"),
            reads: "src/run_star_extras.f90:94",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Hook implementing `conv_core_cpm`'s `extras_after_evolve` check on
/// `mass_conv_core` against `[x_ctrl(1), x_ctrl(2)]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvCoreCpm {
    /// `x_ctrl(1)`, minimum allowed `mass_conv_core` (`Msun`).
    pub min_mass_conv_core: f64,
    /// `x_ctrl(2)`, maximum allowed `mass_conv_core` (`Msun`).
    pub max_mass_conv_core: f64,
    /// Latest step's `mass_conv_core` (`Msun`), recorded in `finish_step`.
    pub last_mass_conv_core: Option<f64>,
}

impl ConvCoreCpm {
    /// Creates a new hook with inclusive range `[min_mass, max_mass]` (`Msun`).
    #[must_use]
    pub const fn new(min_mass_conv_core: f64, max_mass_conv_core: f64) -> Self {
        Self {
            min_mass_conv_core,
            max_mass_conv_core,
            last_mass_conv_core: None,
        }
    }

    /// Builds [`ConvCoreCpm`] from intake values.
    ///
    /// # Errors
    /// Returns an error if `x_ctrl(1)` or `x_ctrl(2)` cannot be parsed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        Ok(Self::new(
            real(values, "x_ctrl(1)")?,
            real(values, "x_ctrl(2)")?,
        ))
    }

    /// Evaluates the termination range check (`src/run_star_extras.f90:98-107`).
    #[must_use]
    pub fn evaluate_end(&self, stop: &str) -> Ending {
        if stop.starts_with("max_steps") {
            let mut values = Vec::new();
            let mut lines = Vec::new();
            if let Some(val) = self.last_mass_conv_core {
                values.push(("mass_conv_core", val));
            }
            lines
                .push(format!("conv_core_cpm: end check not reached ({stop})"));
            return Ending {
                values,
                lines,
                verdict: CheckVerdict::None,
            };
        }
        let Some(val) = self.last_mass_conv_core else {
            return Ending {
                values: Vec::new(),
                lines: vec![
                    "bad value for mass_conv_core at termination (0 checked)"
                        .to_owned(),
                ],
                verdict: CheckVerdict::Failed,
            };
        };
        let values = vec![
            ("mass_conv_core", val),
            ("min_mass_conv_core", self.min_mass_conv_core),
            ("max_mass_conv_core", self.max_mass_conv_core),
        ];
        let ok = val.is_finite()
            && self.min_mass_conv_core.is_finite()
            && self.max_mass_conv_core.is_finite()
            && val >= self.min_mass_conv_core
            && val <= self.max_mass_conv_core;
        if ok {
            Ending {
                values,
                lines: vec![format!(
                    "Test passed: mass_conv_core within specified range \
                     ({val:.6} in [{:.6}, {:.6}])",
                    self.min_mass_conv_core, self.max_mass_conv_core
                )],
                verdict: CheckVerdict::Passed,
            }
        } else {
            Ending {
                values,
                lines: vec![format!(
                    "bad value for mass_conv_core at termination \
                     (min {:.6}, val {val:.6}, max {:.6})",
                    self.min_mass_conv_core, self.max_mass_conv_core
                )],
                verdict: CheckVerdict::Failed,
            }
        }
    }
}

impl StarHooks for ConvCoreCpm {
    fn declaration(&self) -> &Declaration {
        &CONV_CORE_CPM_DECL
    }

    fn startup(&mut self, _view: &StartView<'_>) -> Result<(), String> {
        self.last_mass_conv_core = None;
        Ok(())
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        self.last_mass_conv_core = Some(view.row.mass_conv_core);
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        Ok(Some(self.evaluate_end(view.stop)))
    }
}

#[cfg(test)]
mod tests {
    use super::ConvCoreCpm;
    use spyres_next_star::hooks::CheckVerdict;

    #[test]
    fn checks_inclusive_mass_conv_core_bounds_and_missing() {
        for val in [0.125, 0.130, 0.135] {
            let mut h = ConvCoreCpm::new(0.125, 0.135);
            h.last_mass_conv_core = Some(val);
            let e = h.evaluate_end("xa_central_lower_limit");
            assert_eq!(e.verdict, CheckVerdict::Passed);
            assert!(e.lines[0].contains("Test passed"));
        }

        for val in [0.124, 0.136] {
            let mut h = ConvCoreCpm::new(0.125, 0.135);
            h.last_mass_conv_core = Some(val);
            let e = h.evaluate_end("xa_central_lower_limit");
            assert_eq!(e.verdict, CheckVerdict::Failed);
            assert!(e.lines[0].contains("bad value for mass_conv_core"));
        }

        let missing = ConvCoreCpm::new(0.125, 0.135);
        assert_eq!(
            missing.evaluate_end("xa_central_lower_limit").verdict,
            CheckVerdict::Failed
        );
        assert_eq!(
            missing.evaluate_end("max_steps 10").verdict,
            CheckVerdict::None
        );
    }
}
