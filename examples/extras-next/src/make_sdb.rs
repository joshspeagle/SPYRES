// SPDX-License-Identifier: GPL-3.0-or-later
//! `make_sdb`'s extras (`#2225`): `extras_startup` and `extras_check_model`
//! read `x_ctrl(1)` and `x_ctrl(2)` and guard `Reimers_scaling_factor` /
//! `Blocker_scaling_factor` (`src/run_star_extras.f90:68-115`).
//!
//! With `Reimers_scaling_factor = 0` and `Blocker_scaling_factor = 0` (the
//! defaults in `inlist_make_sdb`), both routines are exact no-ops and the
//! `retry` branch at `src/run_star_extras.f90:111` is unreachable. Non-zero
//! `Reimers_scaling_factor` is refused explicitly.

use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, StarHooks, StartView,
    StepAction,
};

use crate::stops::real;
use crate::CaseValues;

const MAKE_SDB_CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("extras_startup/extras_check_model"),
        reads: "src/run_star_extras.f90:68, 101",
    },
    ControlDecl {
        name: "x_ctrl(2)",
        usage: ControlUse::Hook("extras_check_model"),
        reads: "src/run_star_extras.f90:102",
    },
];

/// Declaration for `star/test_suite/make_sdb/src/run_star_extras.f90` at
/// MESA `26.4.1`.
pub static MAKE_SDB_DECLARATION: Declaration = Declaration {
    extras_sha256:
        "eb465cc5c9dc70fbe2325a8afad8868096668a5083ea3199b73cb509200c3746",
    controls: MAKE_SDB_CONTROLS,
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// Wind-guard hook set for `star/test_suite/make_sdb`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MakeSdb {
    /// Value of `&controls reimers_scaling_factor` (`0.0` when unset).
    pub reimers_scaling_factor: f64,
}

impl MakeSdb {
    /// Builds [`MakeSdb`] from the intake values (`Unset` defaults to `0.0`).
    ///
    /// # Errors
    /// Returns an error if `reimers_scaling_factor` cannot be parsed as a
    /// float.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let reimers_scaling_factor = real(values, "reimers_scaling_factor")?;
        Ok(Self {
            reimers_scaling_factor,
        })
    }

    /// Checks that `reimers_scaling_factor` is `0.0` (the unreachable retry
    /// branch condition at `src/run_star_extras.f90:108-111`).
    ///
    /// # Errors
    /// Returns an error naming `src/run_star_extras.f90:111` if non-zero.
    pub fn guard_winds(&self) -> Result<(), String> {
        if self.reimers_scaling_factor == 0.0 {
            Ok(())
        } else {
            Err(format!(
                "make_sdb extras retry branch (src/run_star_extras.f90:111) \
                 requires Reimers_scaling_factor == 0 (got {})",
                self.reimers_scaling_factor
            ))
        }
    }
}

impl StarHooks for MakeSdb {
    fn declaration(&self) -> &Declaration {
        &MAKE_SDB_DECLARATION
    }

    fn startup(&mut self, _view: &StartView<'_>) -> Result<(), String> {
        self.guard_winds()
    }

    fn check_model(
        &mut self,
        _view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        self.guard_winds().map(|()| StepAction::Continue)
    }
}
