// SPDX-License-Identifier: GPL-3.0-or-later
//! `twin_studies` extras handler (`star/test_suite/twin_studies/src/run_star_extras.f90`).
//!
//! Upstream `twin_studies` includes `multi_stars_extras.inc`, whose multi-star
//! orchestration loop lives in the runner (`spyres_star::run_multi_stars_stage`)
//! rather than inside [`StarExtras`]. Its `run_star_extras.f90` defines only
//! the period-limit `extras_finish_step` matched to
//! [`RspPeriodLimitExtras`] with all three optional outputs disabled
//! (`emit_eight_history_columns = false`, `write_lina_file = false`,
//! `emit_sign_lc = false`).
//!
//! Gap noted for `#1833`: `run_multi_stars_stage` shares one
//! `&mut dyn StarExtras` instance across every star in `multi_stars_job`.
//! `twin_studies` carries no per-star mutable state today, so sharing is
//! harmless here, though multi-star cases needing isolated state will require
//! a per-star factory or cloneable hook API.

use spyres_star::{ExtrasDirective, StarExtras, StarModel};

use crate::rsp_period_limit::RspPeriodLimitExtras;

/// `twin_studies` extras handler wrapping [`RspPeriodLimitExtras`] with
/// `(emit_eight_history_columns = false, write_lina_file = false, emit_sign_lc = false)`.
#[derive(Debug, Clone)]
pub struct TwinStudiesExtras {
    base: RspPeriodLimitExtras,
}

impl Default for TwinStudiesExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl TwinStudiesExtras {
    /// Constructs a `twin_studies` extras handler matching upstream flags.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: RspPeriodLimitExtras::new(false, false, false),
        }
    }
}

impl StarExtras for TwinStudiesExtras {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        self.base.extras_finish_step(model)
    }
}
