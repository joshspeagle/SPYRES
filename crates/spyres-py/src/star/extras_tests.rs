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

    const HOOK_IS_ACTIVE_PROBE_SCRIPT: &str =
        "from spyres.extras import AsteroExtras, BinaryExtras, StarExtras\n\
         class BareStar(StarExtras):\n\
         \x20   pass\n\
         class OneStar(StarExtras):\n\
         \x20   def other_wind(self, model, l, m, r, t):\n\
         \x20       return None\n\
         class InstStar(StarExtras):\n\
         \x20   pass\n\
         inst_star = InstStar()\n\
         inst_star.other_cgrav = lambda model: None\n\
         class BareBinary(BinaryExtras):\n\
         \x20   pass\n\
         class OneBinary(BinaryExtras):\n\
         \x20   def finish_step(self, b):\n\
         \x20       return 'keep_going'\n\
         class BareAstero(AsteroExtras):\n\
         \x20   pass\n\
         class StarModeAstero(AsteroExtras):\n\
         \x20   def extras_check_model(self, model):\n\
         \x20       return 'keep_going'\n\
         class SearchAstero(AsteroExtras):\n\
         \x20   def set_param(self, model, name, val):\n\
         \x20       return {}\n\
         \x20   def set_constraint_value(self, model, name):\n\
         \x20       return 0.0\n\
         class Duck:\n\
         \x20   def other_wind(self, *a):\n\
         \x20       return None\n\
         \x20   def set_param(self, *a):\n\
         \x20       return {}\n\
         bare_star = BareStar()\n\
         one_star = OneStar()\n\
         bare_bin = BareBinary()\n\
         one_bin = OneBinary()\n\
         bare_ast = BareAstero()\n\
         star_ast = StarModeAstero()\n\
         search_ast = SearchAstero()\n\
         duck = Duck()\n";

    const BARE_STAR_HOOK_NAMES: [&str; 20] = [
        "extras_controls",
        "extras_startup",
        "other_surface_pt",
        "other_astero_freq_corr",
        "other_diffusion",
        "other_diffusion_coefficients",
        "other_diffusion_factor",
        "other_eps_grav",
        "other_kap_get_op_mono",
        "other_net_derivs",
        "other_net_get",
        "other_screening",
        "other_kap_get",
        "other_rate_get",
        "set_op_mono_factors",
        "other_photo_read",
        "other_photo_write",
        "other_wind",
        "other_rsp_linear_analysis",
        "set_rate_factors",
    ];

    #[test]
    #[allow(clippy::too_many_lines)]
    fn hook_is_active_distinguishes_base_defaults_overrides_and_duck_types() {
        use std::ffi::CString;
        use std::path::Path;

        use crate::star::extras_adapter_setup_py::hook_is_active;

        init_py();
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../src")
            .canonicalize()
            .expect("canonical src dir");
        Python::attach(|py| {
            let sys_path = py.import("sys").unwrap().getattr("path").unwrap();
            let src_str = src_dir.to_string_lossy().into_owned();
            let present: bool = sys_path
                .call_method1("__contains__", (&src_str,))
                .unwrap()
                .extract()
                .unwrap();
            if !present {
                sys_path.call_method1("insert", (0, &src_str)).unwrap();
            }

            let code = CString::new(HOOK_IS_ACTIVE_PROBE_SCRIPT).expect("cstr");
            let ns = pyo3::types::PyDict::new(py);
            py.run(code.as_c_str(), Some(&ns), Some(&ns)).expect("run");

            // Bare StarExtras subclass activates zero hooks; parallel_safe
            // microphysics hooks stay None and photo_read error is preserved.
            let bare_star = ns.get_item("bare_star").unwrap();
            for name in BARE_STAR_HOOK_NAMES {
                assert!(
                    !hook_is_active(&bare_star, name).unwrap(),
                    "bare StarExtras must not activate {name}"
                );
            }
            let mut bare_adapter =
                PyStarExtrasAdapter::new(py, bare_star.unbind())
                    .expect("bare adapter");
            assert!(bare_adapter.other_screening_handle().is_none());
            assert!(bare_adapter.other_kap_get_handle().is_none());
            assert!(bare_adapter.other_rate_get_handle().is_none());
            assert!(bare_adapter.set_op_mono_factors_handle().is_none());
            assert!(bare_adapter.other_surface_pt_handle().is_none());
            assert!(bare_adapter.other_astero_freq_corr_handle().is_none());
            assert!(bare_adapter.other_diffusion_handle().is_none());
            assert!(bare_adapter
                .other_diffusion_coefficients_handle()
                .is_none());
            assert!(bare_adapter.other_diffusion_factor_handle().is_none());
            assert!(bare_adapter.other_eps_grav_handle().is_none());
            assert!(bare_adapter.other_kap_get_op_mono_handle().is_none());
            assert!(bare_adapter.other_net_derivs_handle().is_none());
            assert!(bare_adapter.other_net_get_handle().is_none());
            let mut model = StarModel::new(
                0,
                Vec::new(),
                spyres_star::StarJobControls::default(),
                spyres_star::StarControls::default(),
            );
            let photo_err = bare_adapter
                .other_photo_read(&mut model, &[vec![1_u8]])
                .expect_err("non-empty photo records must still fail");
            assert!(photo_err
                .to_string()
                .contains("provides no other_photo_read handler"));

            // Single class override activates exactly that one hook.
            let one_star = ns.get_item("one_star").unwrap();
            assert!(hook_is_active(&one_star, "other_wind").unwrap());
            assert!(!hook_is_active(&one_star, "other_cgrav").unwrap());
            assert!(!hook_is_active(&one_star, "other_screening").unwrap());

            // Single instance-dict override activates exactly that one hook.
            let inst_star = ns.get_item("inst_star").unwrap();
            assert!(hook_is_active(&inst_star, "other_cgrav").unwrap());
            assert!(!hook_is_active(&inst_star, "other_wind").unwrap());

            // BinaryExtras: bare activates zero; single override activates one.
            let bare_bin = ns.get_item("bare_bin").unwrap();
            assert!(
                !hook_is_active(&bare_bin, "extras_binary_startup").unwrap()
            );
            assert!(!hook_is_active(&bare_bin, "finish_step").unwrap());
            assert!(!hook_is_active(&bare_bin, "other_wind_msun_yr").unwrap());
            let one_bin = ns.get_item("one_bin").unwrap();
            assert!(hook_is_active(&one_bin, "finish_step").unwrap());
            assert!(!hook_is_active(&one_bin, "check_model").unwrap());

            // AsteroExtras(StarExtras): bare rejects PyAsteroCaseHooksAdapter;
            // star-mode subclass activates only its override (not set_param).
            let bare_ast = ns.get_item("bare_ast").unwrap();
            assert!(!hook_is_active(&bare_ast, "set_param").unwrap());
            assert!(!hook_is_active(&bare_ast, "set_constraint_value").unwrap());
            assert!(!hook_is_active(&bare_ast, "extras_check_model").unwrap());
            assert!(!hook_is_active(&bare_ast, "other_wind").unwrap());
            assert!(
                PyAsteroCaseHooksAdapter::new(py, bare_ast.unbind()).is_err()
            );
            let star_ast = ns.get_item("star_ast").unwrap();
            assert!(!hook_is_active(&star_ast, "set_param").unwrap());
            assert!(hook_is_active(&star_ast, "extras_check_model").unwrap());
            let search_ast = ns.get_item("search_ast").unwrap();
            assert!(hook_is_active(&search_ast, "set_param").unwrap());
            assert!(
                hook_is_active(&search_ast, "set_constraint_value").unwrap()
            );
            assert!(
                !hook_is_active(&search_ast, "extras_after_evolve").unwrap()
            );
            assert!(
                PyAsteroCaseHooksAdapter::new(py, search_ast.unbind()).is_ok()
            );

            // Duck-typed non-subclass keeps hasattr behavior.
            let duck = ns.get_item("duck").unwrap();
            assert!(hook_is_active(&duck, "other_wind").unwrap());
            assert!(hook_is_active(&duck, "set_param").unwrap());
            assert!(!hook_is_active(&duck, "other_cgrav").unwrap());
        });
    }
}

#[cfg(test)]
mod new_other_hooks_py_tests {
    use std::ffi::CString;
    use std::path::Path;

    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};
    use pyo3::{Py, PyAny, Python};
    use spyres_const::LN10;
    use spyres_eos::EosConfig;
    use spyres_math::Quad;
    use spyres_net::types::NUM_RVS;
    use spyres_net::{NetGeneralInfo, OtherNetDerivsArgs};
    use spyres_star::diffusion::element::do_element_diffusion_step;
    use spyres_star::hydro::eps_grav::eval_eps_grav;
    use spyres_star::inlist::runner::{install_star_aux_hooks, StarExtras};
    use spyres_star::io::report::set_phot_info;
    use spyres_star::micro::micro::{do_eos, set_basic_vars};
    use spyres_star::micro::net::do_net;
    use spyres_star::micro::other_hooks::OtherKapGetOpMonoArgs;
    use spyres_star::state::aux_hooks::{
        OtherAsteroFreqCorrArgs, OtherDiffusionCoefficientsArgs,
    };
    use spyres_star::state::star_ad::NUM_STAR_AD_VARS;
    use spyres_star::{
        load_zams_model, set_hydro_vars, DiffusionControls, StarControls,
        StarJobControls, StarModel,
    };

    use crate::star::extras_adapter_setup_py::PyStarExtrasAdapter;

    fn ensure_src_on_sys_path(py: Python<'_>) {
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../src")
            .canonicalize()
            .expect("canonical src dir");
        let sys_path = py.import("sys").unwrap().getattr("path").unwrap();
        let src_str = src_dir.to_string_lossy().into_owned();
        let present: bool = sys_path
            .call_method1("__contains__", (&src_str,))
            .unwrap()
            .extract()
            .unwrap();
        if !present {
            sys_path.call_method1("insert", (0, &src_str)).unwrap();
        }
    }

    fn py_subclass_instance(
        py: Python<'_>,
        script: &str,
        var: &str,
    ) -> Py<PyAny> {
        ensure_src_on_sys_path(py);
        let code = CString::new(script).expect("cstr");
        let ns = PyDict::new(py);
        py.run(code.as_c_str(), Some(&ns), Some(&ns))
            .expect("python script");
        ns.get_item(var)
            .expect("get_item")
            .expect("var present")
            .unbind()
    }

    fn init_py() {
        static PY_INIT: std::sync::Once = std::sync::Once::new();
        PY_INIT.call_once(Python::initialize);
    }

    fn make_adapter(script: &str, var: &str) -> PyStarExtrasAdapter {
        init_py();
        Python::attach(|py| {
            let obj = py_subclass_instance(py, script, var);
            PyStarExtrasAdapter::new(py, obj).expect("adapter")
        })
    }

    fn base_diff_model() -> StarModel {
        let ctrl = StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            do_element_diffusion: true,
            diffusion: DiffusionControls {
                diffusion_dt_limit: 0.0,
                diffusion_use_full_net: true,
                diffusion_use_cgs_solver: true,
                ..DiffusionControls::default()
            },
            ..StarControls::default()
        };
        let mut m =
            load_zams_model(ctrl, StarJobControls::default()).expect("1M ZAMS");
        set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
        let _ = set_phot_info(&mut m);
        m
    }

    fn build_net_zone() -> (StarModel, NetGeneralInfo) {
        let g = NetGeneralInfo::from_name("basic.net").expect("basic.net");
        let job = StarJobControls {
            net_name: String::from("basic.net"),
            ..StarJobControls::default()
        };
        let ctrls = StarControls {
            initial_z: 0.02,
            zbase: 0.02,
            max_logt_for_net: 10.0,
            max_abar_for_burning: 100.0,
            eps_nuc_factor: 1.0,
            dxdt_nuc_factor: 1.0,
            ..StarControls::default()
        };
        let mut model = StarModel::new(1, g.chem_id.clone(), job, ctrls);
        model.restore_controls_snapshot(
            "stage_1",
            "test_setup",
            None,
            None,
            Some(EosConfig::default()),
            None,
        );
        model.lnd[0] = 2.0 * LN10;
        model.ln_t[0] = 7.2 * LN10;
        model.ln_r[0] = 20.0;
        model.dq[0] = 1.0;
        model.mstar = 1.988_409_870_698_051e33;
        model.xmstar = model.mstar;
        model.dm[0] = model.mstar;
        let sp = model.species;
        model.xa.fill(1.0 / (sp as f64));
        set_basic_vars(&mut model).expect("set_basic_vars");
        do_eos(&mut model).expect("do_eos");
        (model, g)
    }

    #[test]
    fn py_other_astero_freq_corr_dispatches_and_rejects_bad_returns() {
        let ok_adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_astero_freq_corr(self, model, args):\n\
             \x20       return {\n\
             \x20           'corrected': [f - 1.5 for f in args['model_freqs']],\n\
             \x20           'a_div_r': 0.1,\n\
             \x20           'correction_r': 4.8,\n\
             \x20           'surf_coef1': 2.0,\n\
             \x20           'surf_coef2': -0.5,\n\
             \x20           'delta_nu_uhz': args['delta_nu_uhz'] + 0.25,\n\
             \x20       }\n\
             h = H()\n",
            "h",
        );
        let handle = ok_adapter
            .other_astero_freq_corr_handle()
            .expect("handle present");
        let model = base_diff_model();
        let args = OtherAsteroFreqCorrArgs {
            model: &model,
            radial_only: true,
            model_freqs: &[100.0, 200.0],
            model_inertias: &[1.0, 2.0],
            freq_target: &[99.0, 198.0],
            freq_sigma: &[0.1, 0.2],
            dnu_obs: 100.0,
            numax_obs: 2000.0,
            nu_max_uhz: 2010.0,
            delta_nu_uhz: 99.5,
        };
        let out = handle.0.call(&args).expect("ok call");
        assert_eq!(out.corrected, vec![98.5, 198.5]);
        assert_eq!(out.surf_coef1, 2.0);
        assert_eq!(out.delta_nu_uhz, 99.75);

        let bad_adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class BadLen(StarExtras):\n\
             \x20   def other_astero_freq_corr(self, model, args):\n\
             \x20       return {\n\
             \x20           'corrected': [1.0],\n\
             \x20           'a_div_r': 0.0, 'correction_r': 0.0,\n\
             \x20           'surf_coef1': 0.0, 'surf_coef2': 0.0,\n\
             \x20           'delta_nu_uhz': 0.0,\n\
             \x20       }\n\
             class BadKey(StarExtras):\n\
             \x20   def other_astero_freq_corr(self, model, args):\n\
             \x20       return {'corrected': [1.0, 2.0], 'extra': 0.0}\n\
             bad_len = BadLen()\n\
             bad_key = BadKey()\n",
            "bad_len",
        );
        assert!(bad_adapter
            .other_astero_freq_corr_handle()
            .unwrap()
            .0
            .call(&args)
            .is_err());

        let bad_key = make_adapter(
            "from spyres.extras import StarExtras\n\
             class BadKey(StarExtras):\n\
             \x20   def other_astero_freq_corr(self, model, args):\n\
             \x20       raise RuntimeError('boom')\n\
             h = BadKey()\n",
            "h",
        );
        let err = bad_key
            .other_astero_freq_corr_handle()
            .unwrap()
            .0
            .call(&args)
            .expect_err("exception propagates");
        assert!(err.to_string().contains("boom"));
    }

    #[test]
    fn py_other_diffusion_dispatches_end_to_end_and_rejects_bad_returns() {
        let adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_diffusion(self, model, dt):\n\
             \x20       return {'edv': [1.234e-7] * (model['nz'] * model['species'])}\n\
             h = H()\n",
            "h",
        );
        assert!(adapter.other_diffusion_handle().is_some());
        let mut m = base_diff_model();
        install_star_aux_hooks(&adapter, &mut m);
        m.override_controls_with("test", "test setup", |c| {
            c.diffusion.use_other_diffusion = true;
        })
        .unwrap();
        do_element_diffusion_step(&mut m, 1.0e11)
            .expect("py other_diffusion step");
        assert!(m
            .aux
            .edv
            .iter()
            .all(|&v| v.to_bits() == 1.234e-7_f64.to_bits()));

        let bad = make_adapter(
            "from spyres.extras import StarExtras\n\
             class Bad(StarExtras):\n\
             \x20   def other_diffusion(self, model, dt):\n\
             \x20       return {'edv': [1.0], 'oops': 2.0}\n\
             h = Bad()\n",
            "h",
        );
        assert!(bad
            .other_diffusion_handle()
            .unwrap()
            .0
            .call(&mut m, 1.0e11)
            .is_err());
    }

    #[test]
    fn py_other_diffusion_factor_dispatches_end_to_end_and_rejects_bad_returns()
    {
        let mut m_std = base_diff_model();
        do_element_diffusion_step(&mut m_std, 1.0e11).expect("baseline step");

        let adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_diffusion_factor(self, model, current):\n\
             \x20       return [2.5] * len(current)\n\
             h = H()\n",
            "h",
        );
        let mut m_fac = base_diff_model();
        install_star_aux_hooks(&adapter, &mut m_fac);
        m_fac
            .override_controls_with("test", "test setup", |c| {
                c.diffusion.use_other_diffusion_factor = true;
            })
            .unwrap();
        do_element_diffusion_step(&mut m_fac, 1.0e11).expect("factor step");
        assert!(m_fac
            .aux
            .extra_diffusion_factor
            .iter()
            .all(|&v| v.to_bits() == 2.5_f64.to_bits()));
        assert_ne!(
            m_fac
                .aux
                .edv
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            m_std
                .aux
                .edv
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );

        let bad = make_adapter(
            "from spyres.extras import StarExtras\n\
             class Bad(StarExtras):\n\
             \x20   def other_diffusion_factor(self, model, current):\n\
             \x20       return [float('nan')] * len(current)\n\
             h = Bad()\n",
            "h",
        );
        let mut buf = vec![1.0_f64; 4];
        assert!(bad
            .other_diffusion_factor_handle()
            .unwrap()
            .0
            .call(&m_fac, &mut buf)
            .is_err());
    }

    #[test]
    fn py_other_diffusion_coefficients_dispatches_and_records_errors() {
        let mut m_paq = base_diff_model();
        m_paq
            .override_controls_with("test", "test setup", |c| {
                c.diffusion.diffusion_use_paquette = true;
            })
            .unwrap();
        do_element_diffusion_step(&mut m_paq, 1.0e11)
            .expect("paquette baseline");

        let adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_diffusion_coefficients(self, args, state):\n\
             \x20       return {'k_diff': [v * 3.0 for v in state['k_diff']]}\n\
             h = H()\n",
            "h",
        );
        let mut m_coef = base_diff_model();
        install_star_aux_hooks(&adapter, &mut m_coef);
        m_coef
            .override_controls_with("test", "test setup", |c| {
                c.diffusion.use_other_diffusion_coefficients = true;
            })
            .unwrap();
        do_element_diffusion_step(&mut m_coef, 1.0e11).expect("coeffs step");
        adapter.take_pending_py_err().expect("no pending err");
        assert_ne!(
            m_coef
                .aux
                .edv
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            m_paq
                .aux
                .edv
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );

        let bad = make_adapter(
            "from spyres.extras import StarExtras\n\
             class Bad(StarExtras):\n\
             \x20   def other_diffusion_coefficients(self, args, state):\n\
             \x20       return {'unknown': [1.0]}\n\
             h = Bad()\n",
            "h",
        );
        let args = OtherDiffusionCoefficientsArgs {
            k: 0,
            nc: 1,
            m: 2,
            rho: 1.0,
            t: 1.0e6,
            a: &[1.0, 4.0],
            x: &[0.7, 0.3],
            z: &[1.0, 2.0],
            c: &[0.7, 0.075],
            charge: &[1.0, 2.0],
            na: &[1.0, 1.0],
        };
        let mut d_diff = [1.0; 4];
        let mut k_diff = [2.0; 4];
        let mut z_diff = [3.0; 4];
        let mut z_diff1 = [4.0; 4];
        let mut z_diff2 = [5.0; 4];
        let mut ath = [6.0; 4];
        bad.other_diffusion_coefficients_handle().unwrap().0.call(
            &args,
            &mut d_diff,
            &mut k_diff,
            &mut z_diff,
            &mut z_diff1,
            &mut z_diff2,
            &mut ath,
        );
        assert_eq!(k_diff, [2.0; 4]);
        let err = bad
            .take_pending_py_err()
            .expect_err("invalid key must record pending error");
        assert!(err.to_string().contains("unknown"));
    }

    #[test]
    fn py_other_eps_grav_dispatches_end_to_end_and_rejects_bad_returns() {
        let adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_eps_grav(self, model, k, dt):\n\
             \x20       return 123.0 + k\n\
             h = H()\n",
            "h",
        );
        let mut m = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                initial_z: 0.02,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1M ZAMS");
        set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
        let _ = set_phot_info(&mut m);
        m.dt = 1.0e12;
        install_star_aux_hooks(&adapter, &mut m);
        m.override_controls_with("test", "test setup", |c| {
            c.use_other_eps_grav = true;
            c.eps_grav_factor = 0.5;
        })
        .unwrap();
        eval_eps_grav(&mut m).expect("eval_eps_grav with py hook");
        for (k, eg) in m.eps_grav_ad.iter().enumerate().take(m.nz) {
            assert_eq!(
                eg.val.to_bits(),
                f64::midpoint(123.0, k as f64).to_bits()
            );
        }

        let dict_adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_eps_grav(self, model, k, dt):\n\
             \x20       return {'val': 42.0, 'd1': [1.0] + [0.0] * 26}\n\
             h = H()\n",
            "h",
        );
        dict_adapter
            .other_eps_grav_handle()
            .unwrap()
            .0
            .call(&mut m, 0, 1.0)
            .expect("dict update");
        assert_eq!(m.eps_grav_ad[0].val, 42.0);
        assert_eq!(m.eps_grav_ad[0].d1[0], 1.0);
        assert_eq!(m.eps_grav_ad[0].d1.len(), NUM_STAR_AD_VARS);

        let bad = make_adapter(
            "from spyres.extras import StarExtras\n\
             class Bad(StarExtras):\n\
             \x20   def other_eps_grav(self, model, k, dt):\n\
             \x20       return {'val': 1.0, 'd1': [0.0]}\n\
             h = Bad()\n",
            "h",
        );
        assert!(bad
            .other_eps_grav_handle()
            .unwrap()
            .0
            .call(&mut m, 0, 1.0)
            .is_err());
    }

    #[test]
    fn py_other_kap_get_op_mono_dispatches_and_records_errors() {
        let args = OtherKapGetOpMonoArgs {
            zbar: 1.5,
            log10_rho: -1.0,
            log10_t: 6.0,
            use_op_mono_alt_get_kap: false,
            nel: 2,
            izzp: &[1, 2],
            fap: &[0.9, 0.1],
            fac: &[1.0, 1.0],
            screening: true,
        };
        let tup_adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_kap_get_op_mono(self, call):\n\
             \x20       return (1.25, -0.5, -2.5)\n\
             h = H()\n",
            "h",
        );
        let out = tup_adapter
            .other_kap_get_op_mono_handle()
            .unwrap()
            .0
            .call(&args);
        assert_eq!(out.ierr, 0);
        assert_eq!(out.kap, 1.25);
        assert_eq!(out.dlnkap_dlnrho, -0.5);
        assert_eq!(out.dlnkap_dlnt, -2.5);
        tup_adapter.take_pending_py_err().expect("no error");

        let dict_adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_kap_get_op_mono(self, call):\n\
             \x20       return {'kap': 2.0, 'dlnkap_dlnrho': 0.1, 'dlnkap_dlnt': -1.0, 'ierr': 0}\n\
             h = H()\n",
            "h",
        );
        let out_d = dict_adapter
            .other_kap_get_op_mono_handle()
            .unwrap()
            .0
            .call(&args);
        assert_eq!(out_d.ierr, 0);
        assert_eq!(out_d.kap, 2.0);
        dict_adapter.take_pending_py_err().expect("no error");

        let bad = make_adapter(
            "from spyres.extras import StarExtras\n\
             class Bad(StarExtras):\n\
             \x20   def other_kap_get_op_mono(self, call):\n\
             \x20       return (1.0, 2.0)\n\
             h = Bad()\n",
            "h",
        );
        let out_bad = bad.other_kap_get_op_mono_handle().unwrap().0.call(&args);
        assert_eq!(out_bad.ierr, -1);
        assert_eq!(out_bad.kap, 0.0);
        assert!(bad.take_pending_py_err().is_err());
    }

    #[test]
    fn py_other_net_derivs_and_net_get_dispatch_end_to_end() {
        let (mut base, g) = build_net_zone();
        do_net(&mut base, &g, true).expect("baseline net");

        let get_adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_net_get(self, call):\n\
             \x20       eps, dt, dr, neu = call.net_get()\n\
             \x20       return (eps + 100.0, dt, dr, neu)\n\
             h = H()\n",
            "h",
        );
        let (mut m_get, g_get) = build_net_zone();
        install_star_aux_hooks(&get_adapter, &mut m_get);
        m_get
            .override_controls_with("test", "test setup", |c| {
                c.misc.use_other_net_get = true;
            })
            .unwrap();
        do_net(&mut m_get, &g_get, true).expect("py other_net_get");
        assert!((m_get.eps_nuc[0] - (base.eps_nuc[0] + 100.0)).abs() < 1e-12);

        let no_call = make_adapter(
            "from spyres.extras import StarExtras\n\
             class Bad(StarExtras):\n\
             \x20   def other_net_get(self, call):\n\
             \x20       return (1.0, 0.0, 0.0, 0.0)\n\
             h = Bad()\n",
            "h",
        );
        let (mut m_bad_get, g_bad_get) = build_net_zone();
        install_star_aux_hooks(&no_call, &mut m_bad_get);
        m_bad_get
            .override_controls_with("test", "test setup", |c| {
                c.misc.use_other_net_get = true;
            })
            .unwrap();
        let err = do_net(&mut m_bad_get, &g_bad_get, true)
            .expect_err("missing call.net_get() must error");
        assert!(err.to_string().contains("call.net_get()"));

        let der_adapter = make_adapter(
            "from spyres.extras import StarExtras\n\
             class H(StarExtras):\n\
             \x20   def other_net_derivs(self, args, dydt, eps_nuc_mev):\n\
             \x20       eps = list(eps_nuc_mev)\n\
             \x20       eps[0] += 1.0e-12\n\
             \x20       return {'eps_nuc_mev': eps}\n\
             h = H()\n",
            "h",
        );
        let (mut m_der, g_der) = build_net_zone();
        install_star_aux_hooks(&der_adapter, &mut m_der);
        m_der
            .override_controls_with("test", "test setup", |c| {
                c.misc.use_other_net_derivs = true;
            })
            .unwrap();
        do_net(&mut m_der, &g_der, true).expect("py other_net_derivs");
        assert!(m_der.eps_nuc[0] > base.eps_nuc[0]);

        let bad_der = make_adapter(
            "from spyres.extras import StarExtras\n\
             class Bad(StarExtras):\n\
             \x20   def other_net_derivs(self, args, dydt, eps_nuc_mev):\n\
             \x20       return {'eps_nuc_mev': [1.0]}\n\
             h = Bad()\n",
            "h",
        );
        let mut dydt = vec![[Quad::from_f64(0.0); NUM_RVS]; g.num_isos];
        let mut eps_mev = [Quad::from_f64(0.0); NUM_RVS];
        let args = OtherNetDerivsArgs {
            g: &g,
            eta: 0.0,
            ye: 0.5,
            logtemp: 7.2,
            temp: 1.58e7,
            den: 100.0,
            abar: 1.3,
            zbar: 1.1,
            num_reactions: g.num_reactions,
            rate_factors: &vec![1.0; g.num_reactions],
            symbolic: false,
            just_dydt: false,
        };
        assert!(bad_der
            .other_net_derivs_handle()
            .unwrap()
            .0
            .call(&args, &mut dydt, &mut eps_mev)
            .is_err());
    }

    #[test]
    fn py_apply_star_updates_sets_profile_extra_and_rejects_invalid_inputs() {
        use crate::star::extras_updates_py::apply_star_updates;
        init_py();
        let mut model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("1M ZAMS");
        let nz = model.nz;
        Python::attach(|py| {
            let upd = PyDict::new(py);
            let vals = PyDict::new(py);
            vals.set_item(1_usize, vec![5.25_f64; nz]).unwrap();
            let names = PyDict::new(py);
            names.set_item(1_usize, "py_dbg").unwrap();
            upd.set_item("profile_extra", vals).unwrap();
            upd.set_item("profile_extra_name", names).unwrap();
            apply_star_updates(&mut model, &upd, "extras:test_2009")
                .expect("valid profile_extra updates");
            assert_eq!(model.aux.profile_extra[0].len(), nz);
            assert_eq!(
                model.aux.profile_extra[0][0].to_bits(),
                5.25_f64.to_bits()
            );
            assert_eq!(model.aux.profile_extra_name[0], "py_dbg");

            let bad_slot = PyDict::new(py);
            let slot0 = PyDict::new(py);
            slot0.set_item(0_usize, vec![1.0_f64; nz]).unwrap();
            bad_slot.set_item("profile_extra", slot0).unwrap();
            assert!(apply_star_updates(
                &mut model,
                &bad_slot,
                "extras:test_2009"
            )
            .is_err());

            let bad_len = PyDict::new(py);
            let short = PyDict::new(py);
            short
                .set_item(1_usize, vec![1.0_f64; nz.saturating_sub(1)])
                .unwrap();
            bad_len.set_item("profile_extra", short).unwrap();
            assert!(apply_star_updates(
                &mut model,
                &bad_len,
                "extras:test_2009"
            )
            .is_err());

            let bad_bool = PyDict::new(py);
            let bkey = PyDict::new(py);
            bkey.set_item(true, "bad").unwrap();
            bad_bool.set_item("profile_extra_name", bkey).unwrap();
            assert!(apply_star_updates(
                &mut model,
                &bad_bool,
                "extras:test_2009"
            )
            .is_err());

            let bad_nan = PyDict::new(py);
            let nval = PyDict::new(py);
            let mut v = vec![1.0_f64; nz];
            v[0] = f64::NAN;
            nval.set_item(1_usize, v).unwrap();
            bad_nan.set_item("profile_extra", nval).unwrap();
            assert!(apply_star_updates(
                &mut model,
                &bad_nan,
                "extras:test_2009"
            )
            .is_err());
        });
    }
}
