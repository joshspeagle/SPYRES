// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `extras_*_py` directives and profile cadence logic
//! (`#87`, `#1013`).

#[cfg(test)]
mod surface_cut_tests {
    use spyres_star::inlist::runner::ExtrasDirective;
    use spyres_star::StarError;

    use crate::star::extras_directives_py::surface_cut_directive;

    #[test]
    fn failed_surface_cut_terminates_with_no_termination_code() {
        // `star/test_suite/make_co_wd/src/run_star_extras.f90:207-211` returns
        // `terminate` and sets no `s% termination_code`.
        let dir = surface_cut_directive(
            ExtrasDirective::KeepGoing,
            514,
            Err(StarError::ConvergenceFailure(String::from("relax failed"))),
        );
        assert!(matches!(
            dir,
            ExtrasDirective::Terminate(ref code) if code.is_empty()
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
        model
            .override_controls_with("test:extras_tests", "test setup", |c| {
                c.output.write_profiles_flag = true;
                c.output.profile_interval = 10;
                c.output.profile_model = -1;
            })
            .unwrap();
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
        model
            .override_controls_with("test:extras_tests", "test setup", |c| {
                c.output.profile_model = 3;
            })
            .unwrap();
        assert!(eval_need_to_save_profiles_now(&model, true));

        model
            .override_controls_with("test:extras_tests", "test setup", |c| {
                c.output.profile_model = -1;
            })
            .unwrap();
        model.aux.step_hist.termination_code = Some(String::from("max_age"));
        assert!(eval_need_to_save_profiles_now(&model, true));
    }
}

#[cfg(test)]
mod directive_tests {
    use pyo3::types::{PyDict, PyDictMethods, PyString};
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

    #[test]
    fn plain_terminate_leaves_the_termination_code_unset() {
        let mut dummy_model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        Python::attach(|py| {
            let plain = PyString::new(py, "terminate");
            let dir = parse_star_directive(
                plain.as_any(),
                "extras_check_model",
                true,
                &mut dummy_model,
            )
            .unwrap();
            assert!(matches!(
                dir,
                ExtrasDirective::Terminate(ref code) if code.is_empty()
            ));
        });
    }

    #[test]
    fn named_termination_slot_sets_the_upstream_code_string() {
        let mut dummy_model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        Python::attach(|py| {
            let d = PyDict::new(py);
            d.set_item("action", "terminate").unwrap();
            d.set_item("termination_code_slot", "t_extras_finish_step")
                .unwrap();
            let dir = parse_star_directive(
                d.as_any(),
                "extras_finish_step",
                true,
                &mut dummy_model,
            )
            .unwrap();
            assert!(matches!(
                dir,
                ExtrasDirective::Terminate(ref code)
                    if code == "extras_finish_step"
            ));
            d.set_item("termination_code_str", "custom").unwrap();
            assert!(parse_star_directive(
                d.as_any(),
                "extras_finish_step",
                true,
                &mut dummy_model,
            )
            .is_err());
        });
    }
}

#[cfg(test)]
mod photo_read_snapshot_tests {
    use pyo3::types::{PyAnyMethods, PyDictMethods};
    use pyo3::Python;
    use spyres_star::{
        eval_photosphere_info, load_zams_model, StarControls, StarJobControls,
    };

    use crate::star::extras_snapshot_arrays_py::{
        build_star_snapshot, build_star_snapshot_for_photo_read,
    };

    #[test]
    fn photo_read_snapshot_allows_empty_photosphere_while_strict_rejects() {
        let mut model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        model.aux.doing_finish_load_model = false;
        model.photosphere = None;

        Python::attach(|py| {
            let err = build_star_snapshot(py, &model, "", false)
                .expect_err("strict snapshot must reject empty photosphere");
            assert!(err.to_string().contains("photosphere cache is empty"));

            let snap_empty =
                build_star_snapshot_for_photo_read(py, &model, "", false)
                    .expect("photo_read snapshot tolerates empty photosphere");
            assert!(!snap_empty.contains("l_phot").unwrap());
            assert!(!snap_empty.contains("photosphere_r").unwrap());
        });

        let phot = eval_photosphere_info(&model);
        model.photosphere = Some(phot);
        Python::attach(|py| {
            let snap_pop =
                build_star_snapshot_for_photo_read(py, &model, "", false)
                    .expect("photo_read snapshot populates cached photosphere");
            let l_phot: f64 = snap_pop
                .get_item("l_phot")
                .unwrap()
                .expect("l_phot")
                .extract()
                .unwrap();
            let phot_r: f64 = snap_pop
                .get_item("photosphere_r")
                .unwrap()
                .expect("photosphere_r")
                .extract()
                .unwrap();
            assert_eq!(l_phot.to_bits(), phot.l_lsun.to_bits());
            assert_eq!(phot_r.to_bits(), phot.r_rsun.to_bits());
        });
    }
}

#[cfg(test)]
mod unconditional_hooks_py_adapter_tests {
    use std::ffi::CString;
    use std::path::Path;

    use pyo3::types::{PyAnyMethods, PyModule};
    use pyo3::Python;
    use spyres_astero::{AsteroCaseHooks, AsteroSearchControls};
    use spyres_binary::{
        BinaryExtras, BinaryExtrasAction, BinaryInlistControls, BinarySystem,
    };
    use spyres_const::MSUN;
    use spyres_star::inlist::parser::InlistBundle;
    use spyres_star::inlist::runner::StarExtras;
    use spyres_star::micro::micro::{resolve_model_net, set_net_with_extras};
    use spyres_star::micro::net::current_rate_factors;
    use spyres_star::{
        load_zams_model, StarControls, StarJobControls, StarModel,
    };

    use crate::binary_astero::astero_case_hooks_py::PyAsteroCaseHooksAdapter;
    use crate::binary_astero::binary_extras_adapter_py::PyBinaryExtrasAdapter;
    use crate::star::extras_adapter_setup_py::PyStarExtrasAdapter;
    use crate::star::star_py::PyStarModel;

    fn init_py() {
        static PY_INIT: std::sync::Once = std::sync::Once::new();
        PY_INIT.call_once(Python::initialize);
    }

    fn py_instance(
        py: Python<'_>,
        src: &str,
        class_name: &str,
    ) -> pyo3::Py<pyo3::PyAny> {
        let code = CString::new(src).expect("valid cstr");
        let module = PyModule::from_code(
            py,
            &code,
            c"test_unconditional_hooks.py",
            c"test_unconditional_hooks",
        )
        .expect("compile test module");
        module
            .getattr(class_name)
            .expect("class attr")
            .call0()
            .expect("instantiate")
            .unbind()
    }

    fn make_binary_point_mass() -> BinarySystem {
        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("zams");
        spyres_star::io::report::set_phot_info(&mut donor);
        BinarySystem::from_controls_point_mass(
            donor,
            BinaryInlistControls {
                m1_msun: 1.0,
                m2_msun: 0.8,
                initial_period_in_days: 5.0,
                terminate_if_initial_overflow: false,
                ..BinaryInlistControls::default()
            },
        )
        .expect("binary")
    }

    #[test]
    fn binary_start_step_py_adapter_absent_returns_keep_going() {
        init_py();
        let mut sys = make_binary_point_mass();
        let mut absent = Python::attach(|py| {
            let obj = py_instance(py, "class Empty:\n    pass\n", "Empty");
            PyBinaryExtrasAdapter::new(py, obj).expect("adapter")
        });
        assert_eq!(
            absent.start_step(&mut sys).expect("absent start_step"),
            BinaryExtrasAction::KeepGoing
        );
    }

    #[test]
    fn binary_start_step_py_adapter_applies_returned_updates() {
        init_py();
        let mut sys = make_binary_point_mass();
        let mut updater = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Hook:\n\
                 \x20   def extras_binary_start_step(self, s):\n\
                 \x20       assert s['model_number'] == 0\n\
                 \x20       return ('keep_going', {'max_implicit_abs_mdot': 1234.0})\n",
                "Hook",
            );
            PyBinaryExtrasAdapter::new(py, obj).expect("adapter")
        });
        assert_eq!(
            updater.start_step(&mut sys).expect("updater start_step"),
            BinaryExtrasAction::KeepGoing
        );
        assert_eq!(
            sys.controls.max_implicit_abs_mdot.to_bits(),
            1234.0_f64.to_bits()
        );
    }

    #[test]
    fn binary_start_step_py_adapter_parses_terminate() {
        init_py();
        let mut sys = make_binary_point_mass();
        let mut terminator = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Stop:\n\
                 \x20   def extras_binary_start_step(self, s):\n\
                 \x20       return 'terminate'\n",
                "Stop",
            );
            PyBinaryExtrasAdapter::new(py, obj).expect("adapter")
        });
        assert_eq!(
            terminator
                .start_step(&mut sys)
                .expect("terminate start_step"),
            BinaryExtrasAction::Terminate(String::from(
                "extras_binary_start_step"
            ))
        );
    }

    #[test]
    fn binary_start_step_py_adapter_propagates_python_exception() {
        init_py();
        let mut sys = make_binary_point_mass();
        let mut failing = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Bad:\n\
                 \x20   def extras_binary_start_step(self, s):\n\
                 \x20       raise RuntimeError('py start_step boom')\n",
                "Bad",
            );
            PyBinaryExtrasAdapter::new(py, obj).expect("adapter")
        });
        let err = failing
            .start_step(&mut sys)
            .expect_err("python error must fail start_step");
        assert!(err.to_string().contains("py start_step boom"));
    }

    fn make_empty_inlist_bundle() -> InlistBundle {
        let inlist_path = std::env::temp_dir().join(format!(
            "spyres_py_astero_hooks_{}.inlist",
            std::process::id()
        ));
        std::fs::write(&inlist_path, "&star_job\n/\n&controls\n/\n")
            .expect("write temp inlist");
        let bundle = InlistBundle::from_file(&inlist_path).expect("bundle");
        let _ = std::fs::remove_file(&inlist_path);
        bundle
    }

    #[test]
    fn astero_case_hooks_py_adapter_optional_hooks_absent_succeed_as_noop() {
        init_py();
        let mut model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        spyres_star::io::report::set_phot_info(&mut model);
        let mut bundle = make_empty_inlist_bundle();
        let ctrl = AsteroSearchControls::default();

        let (mut minimal, min_py) = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Minimal:\n\
                 \x20   def set_param(self, s, name, val): return None\n\
                 \x20   def set_constraint_value(self, s, name): return 0.0\n",
                "Minimal",
            );
            let cloned = obj.clone_ref(py);
            (
                PyAsteroCaseHooksAdapter::new(py, obj).expect("adapter"),
                cloned,
            )
        });
        minimal
            .extras_controls(&mut bundle, &ctrl)
            .expect("controls");
        minimal.extras_startup(&mut model, false).expect("startup");
        assert_eq!(
            minimal
                .extra_history_columns(&model)
                .expect("absent extra_history_columns"),
            Vec::new()
        );
        drop(min_py);
    }

    #[test]
    fn astero_case_hooks_py_adapter_extras_controls_applies_updates() {
        init_py();
        let mut bundle = make_empty_inlist_bundle();
        let ctrl = AsteroSearchControls::default();
        let mut adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Hook:\n\
                 \x20   def set_param(self, s, name, val): return None\n\
                 \x20   def set_constraint_value(self, s, name): return 0.0\n\
                 \x20   def extras_controls(self, s):\n\
                 \x20       return {'initial_y': 0.275, 'x_ctrl': [3.5]}\n",
                "Hook",
            );
            PyAsteroCaseHooksAdapter::new(py, obj).expect("adapter")
        });
        adapter
            .extras_controls(&mut bundle, &ctrl)
            .expect("py controls");
        assert_eq!(bundle.controls.initial_y.to_bits(), 0.275_f64.to_bits());
        assert_eq!(bundle.controls.x_ctrl[0].to_bits(), 3.5_f64.to_bits());
    }

    #[test]
    fn astero_case_hooks_py_adapter_extras_controls_rejects_oversized_x_ctrl() {
        init_py();
        let mut bundle = make_empty_inlist_bundle();
        let ctrl = AsteroSearchControls::default();
        let over = bundle.controls.x_ctrl.len() + 1;
        let src = format!(
            "class TooLong:\n\
             \x20   def set_param(self, s, name, val): return None\n\
             \x20   def set_constraint_value(self, s, name): return 0.0\n\
             \x20   def extras_controls(self, s):\n\
             \x20       return {{'x_ctrl': [1.0] * {over}}}\n"
        );
        let mut adapter = Python::attach(|py| {
            let obj = py_instance(py, &src, "TooLong");
            PyAsteroCaseHooksAdapter::new(py, obj).expect("adapter")
        });
        let err = adapter
            .extras_controls(&mut bundle, &ctrl)
            .expect_err("oversized x_ctrl must raise ValueError");
        assert!(err.to_string().contains("exceeding slot capacity"));
    }

    #[test]
    fn astero_case_hooks_py_adapter_extras_startup_applies_updates() {
        init_py();
        let mut model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        spyres_star::io::report::set_phot_info(&mut model);
        let mut adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Hook:\n\
                 \x20   def set_param(self, s, name, val): return None\n\
                 \x20   def set_constraint_value(self, s, name): return 0.0\n\
                 \x20   def extras_startup(self, s, restart):\n\
                 \x20       return {'xtra': [9.0 if restart else 4.0]}\n",
                "Hook",
            );
            PyAsteroCaseHooksAdapter::new(py, obj).expect("adapter")
        });
        adapter
            .extras_startup(&mut model, true)
            .expect("py startup");
        assert_eq!(model.aux.step_hist.xtra[0].to_bits(), 9.0_f64.to_bits());
    }

    #[test]
    fn astero_case_hooks_py_adapter_extra_history_columns_returns_values() {
        init_py();
        let mut model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        spyres_star::io::report::set_phot_info(&mut model);
        let adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Hook:\n\
                 \x20   def set_param(self, s, name, val): return None\n\
                 \x20   def set_constraint_value(self, s, name): return 0.0\n\
                 \x20   def extra_history_columns(self, s):\n\
                 \x20       return [('astero_py_col', 7.25)]\n",
                "Hook",
            );
            PyAsteroCaseHooksAdapter::new(py, obj).expect("adapter")
        });
        assert_eq!(
            adapter
                .extra_history_columns(&model)
                .expect("astero py extra_history_columns"),
            vec![(String::from("astero_py_col"), 7.25)]
        );
    }

    #[test]
    fn astero_case_hooks_py_adapter_extra_history_columns_propagates_error_directly(
    ) {
        init_py();
        let mut model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("zams");
        spyres_star::io::report::set_phot_info(&mut model);
        let bad_hist = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class BadHist:\n\
                 \x20   def set_param(self, s, name, val): return None\n\
                 \x20   def set_constraint_value(self, s, name): return 0.0\n\
                 \x20   def extra_history_columns(self, s):\n\
                 \x20       raise ValueError('bad astero hist col')\n",
                "BadHist",
            );
            PyAsteroCaseHooksAdapter::new(py, obj).expect("adapter")
        });
        let err = bad_hist.extra_history_columns(&model).expect_err(
            "extra_history_columns exception must propagate directly",
        );
        assert!(err.to_string().contains("bad astero hist col"));
    }

    fn make_pre_photo_rate_model(
    ) -> (StarModel, std::sync::Arc<spyres_star::NetGeneralInfo>) {
        let g = resolve_model_net(&StarModel::new(
            0,
            load_zams_model(
                StarControls::default(),
                StarJobControls::default(),
            )
            .expect("zams")
            .chem_id,
            StarJobControls {
                net_name: String::from("basic.net"),
                ..Default::default()
            },
            StarControls::default(),
        ))
        .expect("resolve");
        let mut m = StarModel::new(
            0,
            g.chem_id.clone(),
            StarJobControls {
                net_name: String::from("basic.net"),
                num_special_rate_factors: 1,
                reaction_for_special_factor: vec![String::from("r_c12_ag_o16")],
                special_rate_factor: vec![0.4],
                ..Default::default()
            },
            StarControls {
                initial_mass: 1.0,
                ..Default::default()
            },
        );
        m.mstar = MSUN;
        m.photosphere = None;
        (m, g)
    }

    #[test]
    fn star_set_rate_factors_py_adapter_dict_override_works_without_photosphere(
    ) {
        init_py();
        let (mut m_dict, _) = make_pre_photo_rate_model();
        let mut dict_adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class DictHook:\n\
                 \x20   def set_rate_factors(self, s):\n\
                 \x20       assert 'r_c12_ag_o16' in s['reaction_names']\n\
                 \x20       return {'r_c12_ag_o16': 3.25}\n",
                "DictHook",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        set_net_with_extras(&mut m_dict, "basic.net", None, &mut dict_adapter)
            .expect("dict set_rate_factors");
        let dict_info = resolve_model_net(&m_dict).expect("info");
        let idx = dict_info
            .reaction_index_by_name("r_c12_ag_o16")
            .expect("idx");
        assert_eq!(
            current_rate_factors(&m_dict, &dict_info).expect("rf")[idx - 1]
                .to_bits(),
            3.25_f64.to_bits()
        );
    }

    #[test]
    fn star_set_rate_factors_py_adapter_two_arg_sequence_works() {
        init_py();
        let (mut m_vec, _) = make_pre_photo_rate_model();
        let mut vec_adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class VecHook:\n\
                 \x20   def set_rate_factors(self, s, names):\n\
                 \x20       return [2.0 if n == 'r_c12_ag_o16' else 1.0 for n in names]\n",
                "VecHook",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        set_net_with_extras(&mut m_vec, "basic.net", None, &mut vec_adapter)
            .expect("vec set_rate_factors");
        let dict_info = resolve_model_net(&m_vec).expect("info");
        let idx = dict_info
            .reaction_index_by_name("r_c12_ag_o16")
            .expect("idx");
        assert_eq!(
            current_rate_factors(&m_vec, &dict_info).expect("rf")[idx - 1]
                .to_bits(),
            2.0_f64.to_bits()
        );
    }

    #[test]
    fn star_set_rate_factors_py_adapter_rejects_uninspectable_callable() {
        init_py();
        let (mut m_bad, info) = make_pre_photo_rate_model();
        let mut bad_sig = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class CustomCallable:\n\
                 \x20   @property\n\
                 \x20   def __signature__(self):\n\
                 \x20       raise RuntimeError('cannot inspect signature')\n\
                 \x20   def __call__(self, s): return {}\n\
                 class Holder:\n\
                 \x20   set_rate_factors = CustomCallable()\n",
                "Holder",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        let err = bad_sig
            .set_rate_factors(&mut m_bad, &info)
            .expect_err("failed signature inspection must fail loudly");
        assert!(err.to_string().contains("cannot inspect signature"));
    }

    #[test]
    fn star_set_rate_factors_py_adapter_rejects_unknown_reaction_key() {
        init_py();
        let (mut m_bad, dict_info) = make_pre_photo_rate_model();
        let mut bad_adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Bad:\n    def set_rate_factors(self, s): return {'no_such_rxn': 1.0}\n",
                "Bad",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        let err = bad_adapter
            .set_rate_factors(&mut m_bad, &dict_info)
            .expect_err("unknown reaction key must fail");
        assert!(err.to_string().contains("unknown reaction"));
    }

    #[test]
    fn star_set_rate_factors_py_adapter_rejects_wrong_sequence_length() {
        init_py();
        let (mut m_bad, dict_info) = make_pre_photo_rate_model();
        let mut bad_adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Bad:\n    def set_rate_factors(self, s): return [1.0, 2.0]\n",
                "Bad",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        let err = bad_adapter
            .set_rate_factors(&mut m_bad, &dict_info)
            .expect_err("length mismatch must fail");
        assert!(err.to_string().contains("rate factors"));
    }

    #[test]
    fn star_set_rate_factors_py_adapter_rejects_bool_factor() {
        init_py();
        let (mut m_bad, dict_info) = make_pre_photo_rate_model();
        let mut bad_adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Bad:\n    def set_rate_factors(self, s): return {'r_c12_ag_o16': True}\n",
                "Bad",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        let err = bad_adapter
            .set_rate_factors(&mut m_bad, &dict_info)
            .expect_err("bool factor must fail");
        assert!(err.to_string().contains("got bool"));
    }

    #[test]
    fn star_set_rate_factors_py_adapter_rejects_non_finite_factor() {
        init_py();
        let (mut m_bad, dict_info) = make_pre_photo_rate_model();
        let mut bad_adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Bad:\n    def set_rate_factors(self, s): return {'r_c12_ag_o16': float('nan')}\n",
                "Bad",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        let err = bad_adapter
            .set_rate_factors(&mut m_bad, &dict_info)
            .expect_err("NaN factor must fail");
        assert!(err.to_string().contains("non-finite"));
    }

    #[test]
    fn star_set_rate_factors_py_adapter_rejects_none_return() {
        init_py();
        let (mut m_bad, dict_info) = make_pre_photo_rate_model();
        let mut bad_adapter = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Bad:\n    def set_rate_factors(self, s): return None\n",
                "Bad",
            );
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        });
        let err = bad_adapter
            .set_rate_factors(&mut m_bad, &dict_info)
            .expect_err("None return must fail");
        assert!(err.to_string().contains("expected length-"));
        let _ = Path::new(".");
    }

    #[test]
    fn py_override_control_and_actor_tags_emit_run_record_json() {
        init_py();
        let mut model = PyStarModel {
            inner: load_zams_model(
                StarControls {
                    initial_mass: 1.0,
                    zbase: 0.02,
                    varcontrol_target: 1.0e-4,
                    ..StarControls::default()
                },
                StarJobControls::default(),
            )
            .expect("zams"),
        };
        Python::attach(|py| {
            let bad_reason = model.override_control(
                "controls",
                "varcontrol_target",
                pyo3::types::PyFloat::new(py, 3.0e-5).as_any(),
                "notebook:cell_4",
                "   ",
                None,
            );
            assert!(bad_reason.is_err());
            let bad_bool = model.override_control(
                "controls",
                "max_model_number",
                pyo3::types::PyBool::new(py, true).as_any(),
                "notebook:cell_4",
                "reject bool as int",
                None,
            );
            assert!(bad_bool.is_err());
            model
                .override_control(
                    "controls",
                    "varcontrol_target",
                    pyo3::types::PyFloat::new(py, 3.0e-5).as_any(),
                    "notebook:cell_4",
                    "tighten varcontrol",
                    None,
                )
                .expect("override_control succeeds");
            let upd = pyo3::types::PyDict::new(py);
            upd.set_item("tau_factor", 2.0).unwrap();
            crate::star::extras_updates_py::apply_star_updates(
                &mut model.inner,
                &upd,
                "extras:extras_check_model",
            )
            .expect("apply_star_updates succeeds");
            let log = model.provenance_write_log(py).expect("write log");
            assert_eq!(log.len(), 2);
            let actors: Vec<String> = log
                .iter()
                .map(|d| {
                    d.get_item("actor").unwrap().extract::<String>().unwrap()
                })
                .collect();
            assert_eq!(
                actors,
                vec![
                    String::from("notebook:cell_4"),
                    String::from("extras:extras_check_model"),
                ]
            );
            let json = model.run_record_json("stage_1");
            assert!(json.contains("\"schema\": \"spyres-run-record/1\""));
            assert!(json.contains("CFG-RTW-002:controls.varcontrol_target"));
            assert!(json.contains("extras:extras_check_model"));
        });
    }

    #[test]
    fn py_binary_updates_tag_hook_actor_and_export_run_record_json() {
        init_py();
        let mut sys = crate::binary_astero::binary_system_py::PyBinarySystem {
            inner: make_binary_point_mass(),
        };
        let mut hook = Python::attach(|py| {
            let obj = py_instance(
                py,
                "class Hook:\n\
                 \x20   def extras_binary_start_step(self, s):\n\
                 \x20       return ('keep_going', {'max_implicit_abs_mdot': 1234.0})\n",
                "Hook",
            );
            PyBinaryExtrasAdapter::new(py, obj).expect("adapter")
        });
        assert_eq!(
            hook.start_step(&mut sys.inner).expect("start_step"),
            BinaryExtrasAction::KeepGoing
        );
        Python::attach(|py| {
            sys.override_control(
                "binary_controls",
                "terminate_if_l2_overflow",
                pyo3::types::PyBool::new(py, true).as_any(),
                "notebook:bin_cell",
                "enable L2 stop",
                None,
            )
            .expect("binary override_control");
            let log = sys.provenance_write_log(py).expect("binary write log");
            let actors: Vec<String> = log
                .iter()
                .filter_map(|d| {
                    d.get_item("actor").unwrap().extract::<String>().ok()
                })
                .collect();
            assert!(actors
                .contains(&String::from("extras:extras_binary_start_step")));
            assert!(actors.contains(&String::from("notebook:bin_cell")));
            let json = sys.run_record_json("stage_1");
            assert!(json.contains("\"schema\": \"spyres-run-record/1\""));
            assert!(json.contains("binary_controls.max_implicit_abs_mdot"));
            assert!(json.contains("extras:extras_binary_start_step"));
        });
    }
}
