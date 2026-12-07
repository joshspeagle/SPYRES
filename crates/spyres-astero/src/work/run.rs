// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `astero/work/src/run.f90` (`program run`).

use std::path::Path;

use spyres_star::controls::StarError;
use spyres_star::inlist::parser::InlistLoadOptions;
use spyres_star::inlist::runner::StarLogsOptions;

use crate::inlist::parser::parse_astero_search_controls;
use crate::search::driver::{
    run_star_astero_with_case_hooks, AsteroSearchReport,
};
use crate::work::WorkRunStarExtras;

/// Runs the work-directory asteroseismic search using [`WorkRunStarExtras`]
/// (`astero/work/src/run.f90:1-10`).
///
/// # Errors
/// Propagates any [`StarError`] from [`parse_astero_search_controls`] or
/// [`run_star_astero_with_case_hooks`].
pub fn run(case_dir: &Path) -> Result<AsteroSearchReport, StarError> {
    let ctrl = parse_astero_search_controls(
        &case_dir.join("inlist_astero_search_controls"),
    )?;
    let mut extras = WorkRunStarExtras::default();
    run_star_astero_with_case_hooks(
        case_dir,
        "inlist",
        None,
        &ctrl,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        Some(&mut extras),
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::run;

    #[test]
    fn smoke_work_run_rejects_missing_case_dir() {
        let missing = Path::new("/nonexistent_spyres_astero_work_case_dir");
        assert!(run(missing).is_err());
    }
}
