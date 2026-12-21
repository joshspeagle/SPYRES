// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/work/src/binary_run.f90`
//! (`program binary_run`).

use std::path::Path;

use spyres_star::{InlistLoadOptions, StarError};

use crate::step::session::{
    run_binary_case, BinaryCaseRunReport, BinaryLogsOptions,
};
use crate::work::run_binary_extras::WorkBinaryExtras;

/// Runs the binary work-directory driver (`do_run_binary(.true.)`,
/// `binary/work/src/binary_run.f90:1-9`) using caller-supplied
/// [`InlistLoadOptions`] (for example, `resolution_factor` parsed from
/// `MESA_TEST_SUITE_RESOLUTION_FACTOR` by `spyres-runner`,
/// `star/job/run_star_support.f90:390-391,3647`).
///
/// # Errors
/// Propagates [`StarError`] from [`run_binary_case`].
pub fn binary_run(
    case_dir: &Path,
    inlist_opts: InlistLoadOptions,
) -> Result<BinaryCaseRunReport, StarError> {
    let mut extras = WorkBinaryExtras;
    run_binary_case(
        case_dir,
        None,
        BinaryLogsOptions::default(),
        inlist_opts,
        &mut extras,
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use spyres_star::InlistLoadOptions;

    use super::binary_run;

    #[test]
    fn smoke_binary_run_rejects_missing_dir() {
        let missing = Path::new("/nonexistent_spyres_binary_work_case_dir");
        assert!(binary_run(missing, InlistLoadOptions::default()).is_err());
    }
}
