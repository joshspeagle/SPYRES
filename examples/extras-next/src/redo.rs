// SPDX-License-Identifier: GPL-3.0-or-later
//! `check_redo`'s extras (`#2225`): from model 10 on, every step is redone
//! once (`src/run_star_extras.f90:100-117, 172-185`).

use spyres_next_star::hooks::{
    Declaration, FinishView, StarHooks, StepAction, TryAction, TryView,
};

const CHECK_REDO: Declaration = Declaration {
    extras_sha256:
        "e305face08eb6655118f2eff66626f5b3aa5800a7731ac7076526eb811fe7220",
    controls: &[],
    redo_or_retry: &[],
    redo: &["src/run_star_extras.f90:111"],
    other_hooks: &[],
    not_written: &[
        "per-step 'check radius' message printed by extras_finish_step \
         (src/run_star_extras.f90:173-185)",
    ],
};

/// `check_redo`'s `extras_check_model` and `extras_finish_step`: the first
/// try of each step from model 10 on asks for a redo
/// (`src/run_star_extras.f90:109-113`), and each accepted step clears the
/// flag (`:179-181`). The run starts fresh, as upstream's
/// `extras_startup` without a restart (`:66-68`); the restart branch
/// (`:69-72`) is not taken, since the engine's runs never start from a
/// photo.
#[derive(Debug, Clone, Copy, Default)]
pub struct CheckRedo {
    /// `done_redo`.
    done_redo: bool,
    /// Redos asked so far.
    pub redos: u64,
}

impl StarHooks for CheckRedo {
    fn declaration(&self) -> &Declaration {
        &CHECK_REDO
    }

    fn redoes(&self) -> bool {
        true
    }

    fn check_try(&mut self, view: &TryView<'_>) -> Result<TryAction, String> {
        if !self.done_redo && view.model_number >= 10 {
            self.done_redo = true;
            self.redos += 1;
            return Ok(TryAction::Redo);
        }
        Ok(TryAction::Keep)
    }

    fn finish_step(
        &mut self,
        _view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        self.done_redo = false;
        Ok(StepAction::Continue)
    }
}
