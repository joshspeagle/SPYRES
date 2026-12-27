// SPDX-License-Identifier: GPL-3.0-or-later
//! `conserve_angular_momentum`'s extras (`#2225`, rotation wiring): the
//! run fails once the star's total angular momentum leaves its value
//! after the first step by more than `1e-9` of it
//! (`src/run_star_extras.f90:91-114`).

use spyres_next_star::hooks::{Declaration, FinishView, StarHooks, StepAction};
use spyres_next_star::rotation::total_angular_momentum;

const CONSERVE_ANGULAR_MOMENTUM: Declaration = Declaration {
    extras_sha256:
        "4af7ec9cf19c731d11f9ea83e0535fabea6c196ca86857db7bde8215fe769484",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "per-step '(Jinit-J)/Jinit' terminal line \
         (src/run_star_extras.f90:112-113)",
        "end-of-run total-J report (src/run_star_extras.f90:80-85)",
    ],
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
/// its required termination code; here the failure is an error of the
/// run, so it can never read as a normal stop. Upstream skips the test in
/// its pre-main-sequence part (`:100`); there rotation is off, the total
/// angular momentum is `0` on every step, and the test as written keeps
/// `j_init = 0` and never fails, so the hook needs no part number.
/// `total_angular_momentum` is upstream's `s% total_angular_momentum` of
/// the accepted step (`evolve.f90:717`), formed on its state.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConserveAngularMomentum {
    /// The module's `total_angular_momentum`, `0` at the start
    /// (`src/run_star_extras.f90:47`).
    pub j_init: f64,
}

impl StarHooks for ConserveAngularMomentum {
    fn declaration(&self) -> &Declaration {
        &CONSERVE_ANGULAR_MOMENTUM
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        conserve_j_check(&mut self.j_init, total_angular_momentum(view.state))?;
        Ok(StepAction::Continue)
    }
}
