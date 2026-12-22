// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of `star/check_redo` from
//! `tests/case_extras/star_extras.py` (`#1834`).

use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

/// One-shot step-redo hook from
/// `star/test_suite/check_redo/src/run_star_extras.f90:60-128`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CheckRedoStarExtras {
    done_redo: bool,
    doing_restart: bool,
}

impl CheckRedoStarExtras {
    /// Constructs a new `star/check_redo` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            done_redo: false,
            doing_restart: false,
        }
    }
}

impl StarExtras for CheckRedoStarExtras {
    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        self.done_redo = restart;
        self.doing_restart = restart;
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if !self.done_redo && !self.doing_restart && model.model_number >= 10 {
            self.done_redo = true;
            return ExtrasDirective::Redo;
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(
        &mut self,
        _model: &mut StarModel,
    ) -> ExtrasDirective {
        self.done_redo = false;
        ExtrasDirective::KeepGoing
    }
}
