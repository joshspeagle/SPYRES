// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-track asteroseismic search driver (`run_star_astero`) and case hook
//! interface (`astero/private/astero_run_support.f90:36-256`).

mod hooks;
mod run;
#[cfg(test)]
mod tests;
mod track;

#[cfg(test)]
pub(crate) use hooks::apply_params_to_bundle;
pub use hooks::{zero_best_info, AsteroCaseHooks};
pub use run::{
    run_star_astero, run_star_astero_from_bundle_with_case_hooks,
    run_star_astero_from_frozen_bundle_with_case_hooks,
    run_star_astero_frozen_with_case_hooks, run_star_astero_with_case_hooks,
    run_star_astero_with_logs, run_star_astero_with_options,
};
#[cfg(test)]
pub(crate) use track::failed_sample_result;
pub use track::{
    init_obs_controls_for_bundle,
    run_single_astero_track_from_frozen_with_case_hooks,
    run_single_astero_track_with_case_hooks, validate_astero_case_controls,
};

use spyres_schema::provenance::ControlWriteLog;
use spyres_star::inlist::runner::StageRunReport;
use spyres_star::state::model::StarModel;

use crate::eval::sample::AsteroSampleResult;

/// Complete multi-track optimization report returned by [`run_star_astero`].
#[derive(Debug, Clone)]
pub struct AsteroSearchReport {
    /// Optimization driver name (`search_type`).
    pub search_type: String,
    /// Per-track best-fitting sample summaries in evaluation order.
    pub samples: Vec<AsteroSampleResult>,
    /// 0-based index of the minimum-$\chi^2$ sample in `samples`.
    pub best_sample_idx: Option<usize>,
    /// Minimum $\chi^2$ achieved across all evaluated tracks.
    pub best_chi2: f64,
    /// Total Henyey evolutionary steps taken across all tracks.
    pub total_steps: usize,
    /// Per-track evolutionary stage reports in evaluation order.
    pub track_stages: Vec<StageRunReport>,
    /// Termination code of the track that achieved `best_chi2`, if any.
    pub best_termination: Option<String>,
    /// Termination code of the last evaluated track.
    pub last_termination: String,
    /// Final model of the last evaluated track (for restart parity checks).
    pub last_model: Option<StarModel>,
    /// Propagated session write log covering `mesa_dir`, caps, and `init_obs`.
    pub astero_write_log: Option<ControlWriteLog>,
}
