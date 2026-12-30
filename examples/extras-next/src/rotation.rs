// SPDX-License-Identifier: GPL-3.0-or-later
//! `conserve_angular_momentum`'s extras (`#2225`, rotation wiring): the
//! run fails once the star's total angular momentum leaves its value
//! after the first step by more than `1e-9` of it
//! (`src/run_star_extras.f90:91-114`).

use spyres_next_star::hooks::{
    CheckVerdict, Declaration, EndView, Ending, FinishView, StarHooks,
    StepAction,
};
use spyres_next_star::rotation::total_angular_momentum;

const CONSERVE_ANGULAR_MOMENTUM: Declaration = Declaration {
    extras_sha256:
        "4af7ec9cf19c731d11f9ea83e0535fabea6c196ca86857db7bde8215fe769484",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &["end-of-run total-J report (src/run_star_extras.f90:80-85)"],
};

/// `extras_check_model`'s test (`src/run_star_extras.f90:101-111`) on the
/// held `j_init` and the step's total angular momentum `j` (g cm^2 s^-1):
/// `j_init` takes `j` while it is `0` (`:101-104`); after that a step
/// with `|j_init - j| > 1e-9 j_init` fails, in that order of operations
/// (a NaN passes, as in upstream's comparison).
///
/// # Errors
/// The failure, with upstream's message and values (`:107-109`).
pub fn conserve_j_check(j_init: &mut f64, j: f64) -> Result<(), String> {
    if *j_init == 0.0 {
        *j_init = j;
        return Ok(());
    }
    if (*j_init - j).abs() > 1e-9 * *j_init {
        return Err(format!(
            "failed to keep constant total angular momentum: J_init - J = \
             {:e}, J_init = {:e}, J = {j:e} (conserve_angular_momentum \
             src/run_star_extras.f90:105-110)",
            *j_init - j,
            *j_init
        ));
    }
    Ok(())
}

/// The hook set: upstream terminates the run, and the test then fails on
/// its required termination code; here `check_model` terminates with the
/// recorded failure and `after_evolve` emits [`CheckVerdict::Failed`] (so
/// `star_run` writes `own_check conserve_angular_momentum bad ...` before
/// failing the run). Upstream skips the test in its pre-main-sequence part
/// (`:100`); there rotation is off, the total angular momentum is `0` on
/// every step, and the test as written keeps `j_init = 0` and never fails,
/// so the hook needs no part number. `total_angular_momentum` is upstream's
/// `s% total_angular_momentum` of the accepted step (`evolve.f90:717`),
/// formed on its state.
#[derive(Debug, Clone, Default)]
pub struct ConserveAngularMomentum {
    /// The module's `total_angular_momentum`, `0` at the start
    /// (`src/run_star_extras.f90:47`).
    pub j_init: f64,
    /// Failure recorded by `check_model` when drift exceeds `1e-9`.
    pub failed: Option<(f64, String)>,
}

impl ConserveAngularMomentum {
    /// Evaluates the end-of-run verdict against `1e-9` relative drift
    /// (`src/run_star_extras.f90:105-111`).
    #[must_use]
    pub fn evaluate_end(&self, j_end: f64) -> Option<Ending> {
        if self.j_init == 0.0 && self.failed.is_none() {
            return None;
        }
        let (j_val, err_msg) = match &self.failed {
            Some((jf, msg)) => (*jf, Some(msg.clone())),
            None => (j_end, None),
        };
        let rel_err = (self.j_init - j_val) / self.j_init;
        let values = vec![
            ("j_init", self.j_init),
            ("j_end", j_val),
            ("rel_err_total_j", rel_err),
        ];
        let failed = err_msg.is_some()
            || (self.j_init - j_val).abs() > 1e-9 * self.j_init;
        if let Some(msg) = err_msg {
            return Some(Ending {
                values,
                lines: vec![msg],
                verdict: CheckVerdict::Failed,
            });
        }
        if failed {
            return Some(Ending {
                values,
                lines: vec![format!(
                    "failed to keep constant total angular momentum: \
                     rel_err={rel_err:e}, limit 1e-9"
                )],
                verdict: CheckVerdict::Failed,
            });
        }
        Some(Ending {
            values,
            lines: vec![format!(
                "conserve_angular_momentum: rel_err={rel_err:e}, limit 1e-9, \
                 GOOD"
            )],
            verdict: CheckVerdict::Passed,
        })
    }
}

impl StarHooks for ConserveAngularMomentum {
    fn declaration(&self) -> &Declaration {
        &CONSERVE_ANGULAR_MOMENTUM
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let j = total_angular_momentum(view.state);
        if let Err(msg) = conserve_j_check(&mut self.j_init, j) {
            self.failed = Some((j, msg.clone()));
            return Ok(StepAction::Terminate(msg));
        }
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        Ok(self.evaluate_end(total_angular_momentum(view.state)))
    }
}

#[cfg(test)]
mod tests {
    use super::ConserveAngularMomentum;
    use spyres_next_star::hooks::CheckVerdict;

    #[test]
    fn evaluate_end_reports_passed_failed_and_skips_nonrotating() {
        let nonrot = ConserveAngularMomentum::default();
        assert!(nonrot.evaluate_end(0.0).is_none());

        let ok = ConserveAngularMomentum {
            j_init: 1.0e50,
            failed: None,
        };
        let pass = ok.evaluate_end(1.0e50 + 5.0e40).expect("ending");
        assert_eq!(pass.verdict, CheckVerdict::Passed);

        let fail = ok.evaluate_end(1.0e50 + 2.0e41).expect("ending");
        assert_eq!(fail.verdict, CheckVerdict::Failed);
        assert!(fail.lines[0].contains("failed to keep constant"));
    }
}
