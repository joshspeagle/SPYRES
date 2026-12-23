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

    #[test]
    fn binary_run_executes_minimal_point_mass_case_dir() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_binary_run_work_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create case dir");
        std::fs::write(
            dir.join("inlist"),
            "&binary_job\n\
             read_extra_binary_job_inlist(1) = .true.\n\
             extra_binary_job_inlist_name(1) = 'inlist_project'\n\
             /\n\
             &binary_controls\n\
             read_extra_binary_controls_inlist(1) = .true.\n\
             extra_binary_controls_inlist_name(1) = 'inlist_project'\n\
             /\n",
        )
        .expect("write inlist");
        std::fs::write(
            dir.join("inlist_project"),
            "&binary_job\n\
             inlist_names(1) = 'inlist1'\n\
             evolve_both_stars = .false.\n\
             /\n\
             &binary_controls\n\
             m1 = 1.0\n\
             m2 = 0.8\n\
             initial_period_in_days = 10.0\n\
             terminate_if_initial_overflow = .false.\n\
             /\n",
        )
        .expect("write inlist_project");
        std::fs::write(
            dir.join("inlist1"),
            "&star_job\n/\n&eos\n/\n&kap\nZbase = 0.02\n/\n&controls\n\
             initial_mass = 1.0\n\
             max_model_number = 0\n\
             /\n",
        )
        .expect("write inlist1");
        let report =
            binary_run(&dir, InlistLoadOptions::default()).expect("binary_run");
        assert!(report.passed);
        assert_eq!(report.total_steps, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
