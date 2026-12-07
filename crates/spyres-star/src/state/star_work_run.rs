// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA standalone driver entry point (`star/work/src/run.f90`).

use crate::controls::StarError;

/// Standalone work-directory driver mirroring `program run`
/// (`star/work/src/run.f90:1-19`): sets `inlist_fname = "inlist"`, invokes
/// `do_read_star_job` (halting loudly if it fails, matching `if (ierr /= 0)
/// stop 1`), and delegates to `do_run_star`.
///
/// # Errors
/// Propagates any error from `do_read_star_job` or `do_run_star`.
pub fn run<FRead, FRun>(
    mut do_read_star_job: FRead,
    mut do_run_star: FRun,
) -> Result<(), StarError>
where
    FRead: FnMut(&str) -> Result<(), StarError>,
    FRun: FnMut(&str) -> Result<(), StarError>,
{
    let inlist_fname = "inlist";
    do_read_star_job(inlist_fname)?;
    do_run_star(inlist_fname)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::inlist::runner::{ExtrasDirective, StarExtras};
    use crate::state::model::StarModel;

    pub(in crate::state) struct TerminatingExtras;

    impl StarExtras for TerminatingExtras {
        fn extras_check_model(
            &mut self,
            _m: &mut StarModel,
        ) -> ExtrasDirective {
            ExtrasDirective::Terminate(String::from("custom"))
        }

        fn extras_finish_step(
            &mut self,
            _m: &mut StarModel,
        ) -> ExtrasDirective {
            ExtrasDirective::Terminate(String::from("finish"))
        }
    }

    #[test]
    fn work_run_executes_read_then_run_and_halts_on_read_error() {
        let order = std::cell::RefCell::new(Vec::new());
        run(
            |fname| {
                order.borrow_mut().push(format!("read:{fname}"));
                Ok(())
            },
            |fname| {
                order.borrow_mut().push(format!("run:{fname}"));
                Ok(())
            },
        )
        .expect("run");
        assert_eq!(*order.borrow(), ["read:inlist", "run:inlist"]);

        let mut ran = false;
        let err = run(
            |_| Err(StarError::InvalidInput(String::from("bad star_job"))),
            |_| {
                ran = true;
                Ok(())
            },
        );
        assert!(err.is_err());
        assert!(!ran);
    }
}
