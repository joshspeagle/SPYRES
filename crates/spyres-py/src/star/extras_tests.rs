// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `extras_*_py` directives and profile cadence logic
//! (`#87`, `#1013`).

#[cfg(test)]
mod surface_cut_tests {
    use spyres_star::inlist::runner::ExtrasDirective;
    use spyres_star::StarError;

    use crate::star::extras_directives_py::surface_cut_directive;

    #[test]
    fn failed_surface_cut_terminates_like_an_extras_finish_step_terminate() {
        let dir = surface_cut_directive(
            ExtrasDirective::KeepGoing,
            514,
            Err(StarError::ConvergenceFailure(String::from("relax failed"))),
        );
        assert!(matches!(
            dir,
            ExtrasDirective::Terminate(ref code) if code == "extras_finish_step"
        ));
    }

    #[test]
    fn failed_surface_cut_keeps_the_hooks_own_terminate_code() {
        let dir = surface_cut_directive(
            ExtrasDirective::Terminate(String::from("xtra1")),
            514,
            Err(StarError::ConvergenceFailure(String::from("relax failed"))),
        );
        assert!(matches!(
            dir,
            ExtrasDirective::Terminate(ref code) if code == "xtra1"
        ));
    }

    #[test]
    fn unported_surface_cut_path_is_an_explicit_error_not_a_terminate() {
        let dir = surface_cut_directive(
            ExtrasDirective::KeepGoing,
            2,
            Err(StarError::InvalidInput(String::from("not ported (#153)"))),
        );
        assert!(matches!(
            dir,
            ExtrasDirective::Error(ref msg) if msg.contains("#153")
        ));
    }

    #[test]
    fn successful_surface_cut_returns_the_hooks_directive() {
        let dir =
            surface_cut_directive(ExtrasDirective::KeepGoing, 514, Ok(()));
        assert!(matches!(dir, ExtrasDirective::KeepGoing));
    }
}

#[cfg(test)]
mod need_to_save_profiles_tests {
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use crate::star::extras_snapshot_scalars_py::eval_need_to_save_profiles_now;

    /// `need_to_save_profiles_now` must follow `s% doing_first_model_of_run`
    /// (`star/private/do_one_utils.f90:1524-1535`) rather than falling back to
    /// `generations == 2 && model_number_old == init_model_number`, which would
    /// falsely trigger step-1 profile writes after a post-init relax cleared
    /// `doing_first_model_of_run` (`#1013`).
    #[test]
    fn eval_need_to_save_profiles_now_follows_doing_first_model_of_run_not_counters(
    ) {
        let mut model = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                initial_z: 0.02,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        model.controls.output.write_profiles_flag = true;
        model.controls.output.profile_interval = 10;
        model.controls.output.profile_model = -1;
        model.init_model_number = 0;
        model.model_number_old = 0;
        model.model_number = 1;
        model.generations = 2;
        model.aux.step_hist.termination_code = None;

        model.doing_first_model_of_run = true;
        assert!(eval_need_to_save_profiles_now(&model, true));
        assert!(!eval_need_to_save_profiles_now(&model, false));

        model.doing_first_model_of_run = false;
        assert!(
            !eval_need_to_save_profiles_now(&model, true),
            "cleared doing_first_model_of_run must not fall back to generation/model counters"
        );

        model.model_number = 10;
        assert!(eval_need_to_save_profiles_now(&model, true));

        model.model_number = 3;
        model.controls.output.profile_model = 3;
        assert!(eval_need_to_save_profiles_now(&model, true));

        model.controls.output.profile_model = -1;
        model.aux.step_hist.termination_code = Some(String::from("max_age"));
        assert!(eval_need_to_save_profiles_now(&model, true));
    }
}

#[cfg(test)]
mod directive_tests {
    use pyo3::types::{PyDict, PyDictMethods};
    use pyo3::Python;
    use spyres_star::inlist::runner::ExtrasDirective;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use crate::star::extras_directives_py::parse_star_directive;

    #[test]
    fn blank_runtime_termination_code_str_parses_to_terminate_blank() {
        let mut dummy_model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        Python::attach(|py| {
            let dict_blank = PyDict::new(py);
            dict_blank.set_item("action", "terminate").unwrap();
            dict_blank
                .set_item("termination_code_slot", "t_xtra2")
                .unwrap();
            dict_blank.set_item("termination_code_str", "   ").unwrap();
            let blank_dir = parse_star_directive(
                dict_blank.as_any(),
                "",
                true,
                &mut dummy_model,
            )
            .unwrap();
            assert!(matches!(blank_dir, ExtrasDirective::TerminateBlank));
        });
    }
}
