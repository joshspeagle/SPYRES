// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `inlist/runner/mod.rs`.

use crate::inlist::runner::StageCounters;
use crate::{StarControls, StarJobControls, StarModel};

#[test]
fn test_stage_counters_read_model_totals_and_omit_rsp_solver_calls() {
    let mut model = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.num_retries = 2;
    model.total_num_solver_iterations = 17;
    model.total_num_solver_calls = 5;
    assert_eq!(
        StageCounters::of_model(&model),
        StageCounters {
            num_retries: 2,
            total_num_solver_iterations: 17,
            total_num_solver_calls: Some(5),
        }
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
    }).unwrap();
    assert_eq!(StageCounters::of_model(&model).total_num_solver_calls, None);
}

/// `star/job/other_extras.f90:38-178`: every `null_*` hook returns its
/// upstream value with `warn_run_star_extras = .false.`, and every hook
/// except `null_extras_start_step` (whose call is commented out, `:81`)
/// stops the run with `warn_run_star_extras = .true.` (`:185-201`).
#[test]
fn test_null_extras_hooks_return_upstream_values_and_stop_when_warned() {
    use crate::inlist::runner::extras_traits::{
        null_data_for_extra_history_columns,
        null_data_for_extra_profile_columns, null_extras_after_evolve,
        null_extras_check_model, null_extras_finish_step,
        null_extras_start_step, null_extras_startup,
        null_how_many_extra_history_columns,
        null_how_many_extra_profile_columns, warn_run_star_extras,
    };
    use crate::inlist::runner::ExtrasDirective;
    use crate::StarError;
    let mut model = StarModel::new(
        3,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.model_number = 7;
    let mut names = vec![String::from("a")];
    let mut vals = vec![1.5_f64];
    assert_eq!(null_extras_startup(&model, false, false), Ok(()));
    assert_eq!(
        null_extras_check_model(&model, false),
        Ok(ExtrasDirective::KeepGoing)
    );
    assert_eq!(null_extras_start_step(&model), ExtrasDirective::KeepGoing);
    assert_eq!(
        null_extras_finish_step(&model, false),
        Ok(ExtrasDirective::KeepGoing)
    );
    assert_eq!(null_extras_after_evolve(&model, false), Ok(()));
    assert_eq!(null_how_many_extra_history_columns(&model, false), Ok(0));
    assert_eq!(null_how_many_extra_profile_columns(&model, false), Ok(0));
    assert_eq!(
        null_data_for_extra_history_columns(
            &model, &mut names, &mut vals, false
        ),
        Ok(())
    );
    assert_eq!(
        null_data_for_extra_profile_columns(
            &model, &mut names, &mut vals, false
        ),
        Ok(())
    );
    assert_eq!(names, vec![String::from("a")]);
    assert_eq!(vals[0].to_bits(), 1.5_f64.to_bits());

    let stop = Err(StarError::Terminated {
        model_number: 7,
        reason: String::from("MESA exited due to run_star_extras warning."),
    });
    assert_eq!(warn_run_star_extras(true, "extras_startup", 7), stop);
    assert_eq!(null_extras_startup(&model, true, true), stop);
    assert!(null_extras_check_model(&model, true).is_err());
    assert!(null_extras_finish_step(&model, true).is_err());
    assert_eq!(null_extras_after_evolve(&model, true), stop);
    assert!(null_how_many_extra_history_columns(&model, true).is_err());
    assert!(null_how_many_extra_profile_columns(&model, true).is_err());
    assert_eq!(
        null_data_for_extra_history_columns(
            &model, &mut names, &mut vals, true
        ),
        stop
    );
    assert_eq!(
        null_data_for_extra_profile_columns(
            &model, &mut names, &mut vals, true
        ),
        stop
    );
}
