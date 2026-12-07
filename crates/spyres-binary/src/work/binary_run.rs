// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/work/src/binary_run.f90`
//! (`program binary_run`).

use std::path::Path;

use spyres_star::{InlistLoadOptions, StarError};

use crate::step::e2e::{
    run_binary_test_suite_case_with_extras, BinaryCaseRunReport,
    BinaryLogsOptions,
};
use crate::work::run_binary_extras::WorkBinaryExtras;

/// Runs the binary work-directory driver (`do_run_binary(.true.)`,
/// `binary/work/src/binary_run.f90:1-9`).
///
/// # Errors
/// Propagates [`StarError`] from [`run_binary_test_suite_case_with_extras`].
pub fn binary_run(case_dir: &Path) -> Result<BinaryCaseRunReport, StarError> {
    let mut extras = WorkBinaryExtras;
    run_binary_test_suite_case_with_extras(
        case_dir,
        None,
        BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut extras,
    )
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::binary_run;

    #[test]
    fn smoke_binary_run_rejects_missing_dir() {
        let missing = Path::new("/nonexistent_spyres_binary_work_case_dir");
        assert!(binary_run(missing).is_err());
    }
}
