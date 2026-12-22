// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `io/logs_writer.rs`.

use crate::io::logs_writer::*;

#[test]
fn test_star_logs_writer_record_step_clears_history_names_after_write_and_retains_rows(
) {
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let dir = std::env::temp_dir()
        .join(format!("spyres_star_hist_mut_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let mut model = crate::load_zams_model(
        crate::StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            output: crate::OutputControls {
                history_interval: 10,
                write_profiles_flag: false,
                ..crate::OutputControls::default()
            },
            ..crate::StarControls::default()
        },
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();

    let mut slw =
        StarLogsWriter::for_stage(&model, &dir, &dir, None, Some(false))
            .expect("for_stage");
    let hist_path = dir.join("LOGS/history.data");

    model.model_number = 10;
    // `get_history_info` latch (`do_one_utils.f90:534`).
    model.aux.step_hist.need_to_update_history_now = true;
    slw.record_step(&mut model, false, false).expect("row 10");
    assert!(
        !model.controls.output.need_to_set_history_names_etc,
        "need_to_set_history_names_etc must clear after the history write"
    );
    model.model_number = 20;
    // `get_history_info` latch (`do_one_utils.f90:534`).
    model.aux.step_hist.need_to_update_history_now = true;
    slw.record_step(&mut model, false, false).expect("row 20");

    let tbl =
        crate::read_mesa_log_file(&hist_path).expect("read retained rows");
    assert_eq!(tbl.column("model_number"), Some(&[10.0, 20.0][..]));

    // `sync_history_target` does not clear `need_to_set_history_names_etc`
    // before the write (`history.f90:499`); `record_step` replaces and clears.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();
    slw.sync_history_target(&model);
    assert!(model.controls.output.need_to_set_history_names_etc);
    assert!(slw.needs_history_header_for(&model, false));
    model.model_number = 30;
    // `get_history_info` latch (`do_one_utils.f90:534`).
    model.aux.step_hist.need_to_update_history_now = true;
    slw.record_step(&mut model, false, false).expect("row 30");
    assert!(!model.controls.output.need_to_set_history_names_etc);

    let tbl_reset =
        crate::read_mesa_log_file(&hist_path).expect("read reset history");
    assert_eq!(tbl_reset.column("model_number"), Some(&[30.0][..]));
}

#[test]
fn test_star_logs_writer_history_follows_latched_flag_not_interval_cadence() {
    // `finish_step` writes history only when `need_to_update_history_now`
    // is set (`star/private/evolve.f90:2325-2335`), whatever the
    // `history_interval` cadence, and clears the flag after the write.
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let dir = std::env::temp_dir()
        .join(format!("spyres_star_hist_latch_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let mut model = crate::load_zams_model(
        crate::StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            output: crate::OutputControls {
                history_interval: 0,
                write_profiles_flag: false,
                ..crate::OutputControls::default()
            },
            ..crate::StarControls::default()
        },
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    let mut slw =
        StarLogsWriter::for_stage(&model, &dir, &dir, None, Some(false))
            .expect("for_stage");
    let hist_path = dir.join("LOGS/history.data");

    // `history_interval = 0` but the first-model latch is set
    // (`star/private/evolve.f90:1942`): the row is written.
    model.model_number = 1;
    model.aux.step_hist.need_to_update_history_now = true;
    assert!(slw.is_history_due(&model, true, false));
    slw.record_step(&mut model, true, false).expect("row 1");
    assert!(!model.aux.step_hist.need_to_update_history_now);

    // No latch: no row, even on a multiple of any interval.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.history_interval = 2;
    }).unwrap();
    model.model_number = 2;
    assert!(!slw.is_history_due(&model, false, false));
    slw.record_step(&mut model, false, false).expect("no row 2");

    let tbl = crate::read_mesa_log_file(&hist_path).expect("read rows");
    assert_eq!(tbl.column("model_number"), Some(&[1.0][..]));
}

#[test]
fn test_star_logs_options_respecting_intervals_never_sets_history_override() {
    // The strict harness always respects intervals, so its writers carry no
    // every-step override and history follows upstream's latched flag
    // (`star/private/do_one_utils.f90:534`).
    let target = std::path::Path::new("LOGS");
    for is_logs_dir in [true, false] {
        for write_profiles in [true, false] {
            let strict = crate::StarLogsOptions::from_target(
                target,
                is_logs_dir,
                true,
                write_profiles,
            );
            assert_eq!(strict.history_interval_override, None);
            let trace = crate::StarLogsOptions::from_target(
                target,
                is_logs_dir,
                false,
                write_profiles,
            );
            assert_eq!(trace.history_interval_override, Some(1));
        }
    }
}

#[test]
fn test_1923_pgstar_populates_extra_profile_cols_and_star_lib_io_reads_them() {
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct ExtraProfExtras {
        fail: bool,
    }

    impl crate::inlist::runner::StarExtras for ExtraProfExtras {
        fn extra_profile_columns(
            &self,
            m: &crate::StarModel,
        ) -> Result<Vec<(String, Vec<f64>)>, crate::StarError> {
            if self.fail {
                return Err(crate::StarError::InvalidInput(String::from(
                    "synthetic extra_profile_columns error",
                )));
            }
            let c1 = (0..m.nz).map(|k| 10.0 + k as f64).collect();
            let c2 = vec![-3.25; m.nz];
            Ok(vec![
                (String::from("custom_a"), c1),
                (String::from("custom_b"), c2),
            ])
        }
    }

    let dir = std::env::temp_dir()
        .join(format!("spyres_1923_pgstar_prof_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let mut model = crate::load_zams_model(
        crate::StarControls::default(),
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    assert_eq!(model.num_extra_profile_cols(), 0);
    assert_eq!(model.extra_profile_col_names(), [] as [String; 0]);
    assert_eq!(model.extra_profile_col_vals(), [] as [Vec<f64>; 0]);

    let slw = StarLogsWriter::for_stage(&model, &dir, &dir, None, Some(false))
        .expect("for_stage");
    let extras = ExtraProfExtras { fail: false };
    slw.update_pgstar_history_row(&mut model, &extras)
        .expect("update_pgstar_history_row");

    assert_eq!(model.num_extra_profile_cols(), 2);
    assert_eq!(
        model.extra_profile_col_names(),
        &[String::from("custom_a"), String::from("custom_b")]
    );
    assert_eq!(model.extra_profile_col_vals().len(), 2);
    assert_eq!(model.extra_profile_col_vals()[0].len(), model.nz);

    let id_b =
        crate::state::star_lib_io::star_get_profile_id(&model, "custom_b", &[])
            .expect("star_get_profile_id")
            .expect("custom_b id");
    let eval_extras = crate::io::profile::eval::ProfileEvalExtras::default();
    let val_b = crate::state::star_lib_io::star_get_profile_val(
        &model,
        id_b,
        1,
        &eval_extras,
        &[],
    )
    .expect("star_get_profile_val");
    assert!((val_b - (-3.25)).abs() < 1.0e-12);

    let val_a = crate::state::star_lib_io::star_get_profile_output(
        &model,
        "custom_a",
        model.nz,
        &eval_extras,
        &[],
        &[],
    )
    .expect("star_get_profile_output");
    let expected_last = 10.0 + (model.nz - 1) as f64;
    assert!((val_a - expected_last).abs() < 1.0e-12);

    // `set_extra_profile_cols` clears stored columns and returns `Err` when any
    // column length mismatches `model.nz`, and `Ok(())` on empty input.
    let mismatch_err = model
        .set_extra_profile_cols(vec![(
            String::from("bad_len"),
            vec![1.0; model.nz + 1],
        )])
        .expect_err("wrong column length must return Err");
    assert!(mismatch_err.to_string().contains("bad_len"));
    assert_eq!(model.num_extra_profile_cols(), 0);
    assert_eq!(model.extra_profile_col_names(), [] as [String; 0]);
    assert_eq!(model.extra_profile_col_vals(), [] as [Vec<f64>; 0]);

    model
        .set_extra_profile_cols(vec![(String::from("ok"), vec![2.0; model.nz])])
        .expect("valid extra_profile_cols");
    assert_eq!(model.num_extra_profile_cols(), 1);
    model
        .set_extra_profile_cols(Vec::new())
        .expect("empty extra_profile_cols is Ok(())");
    assert_eq!(model.num_extra_profile_cols(), 0);

    // Matching MESA `pgstar_full.f90:1395-1402`, a failed fetch clears
    // `num_extra_profile_cols` back to 0 without propagating an error.
    let failing = ExtraProfExtras { fail: true };
    model
        .set_extra_profile_cols(vec![(String::from("ok"), vec![2.0; model.nz])])
        .expect("seed before failing update");
    model.update_pgstar_extra_profile_cols(&failing);
    assert_eq!(model.num_extra_profile_cols(), 0);
    assert_eq!(model.extra_profile_col_names(), [] as [String; 0]);
    assert_eq!(model.extra_profile_col_vals(), [] as [Vec<f64>; 0]);
}

#[test]
fn test_1923_pgstar_updates_history_before_extra_profile_cols_and_stops_on_err()
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct OrderExtras {
        events: Mutex<Vec<&'static str>>,
        prof_calls: AtomicUsize,
        saw_updated_hist: Mutex<Option<(i64, usize)>>,
    }

    impl crate::inlist::runner::StarExtras for OrderExtras {
        fn extra_history_columns(
            &self,
            _m: &crate::StarModel,
        ) -> Result<Vec<(String, f64)>, crate::StarError> {
            self.events.lock().expect("lock").push("hist");
            Ok(Vec::new())
        }

        fn extra_profile_columns(
            &self,
            m: &crate::StarModel,
        ) -> Result<Vec<(String, Vec<f64>)>, crate::StarError> {
            self.events.lock().expect("lock").push("prof");
            self.prof_calls.fetch_add(1, Ordering::SeqCst);
            *self.saw_updated_hist.lock().expect("lock") = Some((
                m.aux.step_hist.history_data_model_number,
                m.aux.step_hist.pgstar_hist_vals.len(),
            ));
            Ok(vec![(String::from("ordered_col"), vec![1.5; m.nz])])
        }
    }

    let dir = std::env::temp_dir()
        .join(format!("spyres_1923_pgstar_order_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");
    std::fs::write(
        dir.join("history_columns.list"),
        "model_number\nstar_age\n",
    )
    .expect("write history_columns.list");

    let mut model = crate::load_zams_model(
        crate::StarControls::default(),
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    model.model_number = 7;

    let slw = StarLogsWriter::for_stage(&model, &dir, &dir, None, Some(false))
        .expect("for_stage");
    let extras = OrderExtras {
        events: Mutex::new(Vec::new()),
        prof_calls: AtomicUsize::new(0),
        saw_updated_hist: Mutex::new(None),
    };
    slw.update_pgstar_history_row(&mut model, &extras)
        .expect("pgstar history + extra profile cols");

    assert_eq!(*extras.events.lock().expect("lock"), vec!["hist", "prof"]);
    assert_eq!(*extras.saw_updated_hist.lock().expect("lock"), Some((7, 2)));
    assert_eq!(model.num_extra_profile_cols(), 1);

    // Matching MESA `pgstar_full.f90:1293-1296` (`if (failed('update_pgstar_data')) return`),
    // a history error skips `update_pgstar_extra_profile_cols`.
    let bad_extras = OrderExtras {
        events: Mutex::new(Vec::new()),
        prof_calls: AtomicUsize::new(0),
        saw_updated_hist: Mutex::new(None),
    };
    model.model_number = 8;
    model.dq.clear();
    let _ = slw
        .update_pgstar_history_row(&mut model, &bad_extras)
        .expect_err(
            "corrupted dq makes StepReportContext::compute_checked fail",
        );
    assert_eq!(bad_extras.prof_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn test_1923_rsp_after_step_map_respects_pgstar_flag_extra_profile_cols() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct CountingProfExtras {
        calls: AtomicUsize,
    }

    impl crate::inlist::runner::StarExtras for CountingProfExtras {
        fn extra_profile_columns(
            &self,
            m: &crate::StarModel,
        ) -> Result<Vec<(String, Vec<f64>)>, crate::StarError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![(String::from("custom_rsp_col"), vec![42.5; m.nz])])
        }
    }

    let dir = std::env::temp_dir()
        .join(format!("spyres_1923_rsp_map_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");
    std::fs::write(dir.join("map_columns.list"), "zone\ncustom_rsp_col\n")
        .expect("write map_columns.list");

    let mut model = crate::load_zams_model(
        crate::StarControls::default(),
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp_flag = true;
        ctl_mut.rsp.write_map = true;
        ctl_mut.rsp.map_first_period = 1;
        ctl_mut.rsp.map_last_period = 5;
        ctl_mut.rsp.map_zone_interval = 1;
        ctl_mut.rsp.nz_div_ibotom = 2.0;
        ctl_mut.rsp.map_columns_filename = String::from("map_columns.list");
        ctl_mut.rsp.map_filename = String::from("map.data");
    }).unwrap();
    model.aux.rsp.num_periods = 0;
    model.aux.rsp.period = 1.0e5;

    let extras = CountingProfExtras {
        calls: AtomicUsize::new(0),
    };

    // Subcase A: `pgstar_flag = false` keeps `num_extra_profile_cols = 0`, and
    // `rsp_after_step_map` must not invoke `extras.extra_profile_columns`.
    let err = crate::rsp::driver::rsp_after_step_map(
        &mut model,
        &dir,
        Some(&dir),
        &extras,
    )
    .expect_err("custom_rsp_col unavailable when pgstar_flag = false");
    assert_eq!(extras.calls.load(Ordering::SeqCst), 0);
    assert!(err.to_string().contains("custom_rsp_col"));

    // Subcase B: once `pgstar_flag = true` updates `StarModel`, `rsp_after_step_map`
    // uses stored `extra_profile_col_*` without calling `extras` again.
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pgstar_flag = true;
    }).unwrap();
    model.update_pgstar_extra_profile_cols(&extras);
    assert_eq!(extras.calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.num_extra_profile_cols(), 1);
    model.aux.rsp.writing_map = false;

    crate::rsp::driver::rsp_after_step_map(
        &mut model,
        &dir,
        Some(&dir),
        &extras,
    )
    .expect("rsp_after_step_map reads stored extra_profile_col_*");
    assert_eq!(extras.calls.load(Ordering::SeqCst), 1);
    let map_text =
        std::fs::read_to_string(dir.join("map.data")).expect("read map.data");
    assert!(map_text.contains("custom_rsp_col"));
    assert!(
        map_text.contains("0.4250000000"),
        "expected formatted 42.5 row in map.data, got:\n{map_text}"
    );
}

#[test]
fn test_2009_profile_extra_model_storage_names_errors_and_resize() {
    use crate::io::profile::columns::ProfileColumnSpec;
    use crate::io::profile::eval::ProfileEvalExtras;
    use crate::io::profile::writer::format_star_profile_text;
    use crate::io::profile_getval_extra::{
        do_get_data_for_profile_columns_with_extras, get_profile_val,
        EXTRA_OFFSET,
    };

    let mut model = crate::load_zams_model(
        crate::StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..crate::StarControls::default()
        },
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    crate::set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    let _ = crate::io::report::set_phot_info(&mut model);
    model.aux.center_degeneracy = Some(0.0);
    let nz = model.nz;
    let default_specs = [ProfileColumnSpec::Scalar("zone")];
    let base_text = format_star_profile_text(&model, &default_specs);

    // Bounds and length errors fail loudly.
    assert!(model.set_profile_extra(0, vec![0.0; nz]).is_err());
    assert!(model.set_profile_extra(101, vec![0.0; nz]).is_err());
    assert!(model.set_profile_extra(1, vec![0.0; nz + 1]).is_err());
    assert!(model
        .set_profile_extra_name(0, String::from("bad"))
        .is_err());
    assert!(model
        .set_profile_extra_name(101, String::from("bad"))
        .is_err());

    // Unset slot errors loudly even with model storage allocated.
    let col1: Vec<f64> = (0..nz).map(|k| 100.0 + k as f64).collect();
    model
        .set_profile_extra(1, col1.clone())
        .expect("set slot 1");
    model
        .set_profile_extra_name(1, String::from("dbg_slot1"))
        .expect("set name 1");
    let unset_err = do_get_data_for_profile_columns_with_extras(
        &model,
        &[ProfileColumnSpec::Extra(2)],
        &[],
        &ProfileEvalExtras::default(),
    )
    .expect_err("unset slot 2 must fail");
    assert!(unset_err.to_string().contains("extra 2"));

    // Default profile evaluation stays bit-identical when no extra N is asked.
    let after_text = format_star_profile_text(&model, &default_specs);
    assert_eq!(after_text, base_text);

    // Custom name on slot 1, default fallback profile_extra_3 on slot 3.
    let col3: Vec<f64> = (0..nz).map(|k| -5.0 - k as f64).collect();
    model
        .set_profile_extra(3, col3.clone())
        .expect("set slot 3");
    let data = do_get_data_for_profile_columns_with_extras(
        &model,
        &[ProfileColumnSpec::Extra(1), ProfileColumnSpec::Extra(3)],
        &[],
        &ProfileEvalExtras::default(),
    )
    .expect("extra 1 and extra 3 data");
    assert_eq!(data.names, vec!["dbg_slot1", "profile_extra_3"]);
    assert_eq!(data.vals[0][0].to_bits(), col1[0].to_bits());
    assert_eq!(data.vals[1][nz - 1].to_bits(), col3[nz - 1].to_bits());

    let val1 = get_profile_val(
        &model,
        EXTRA_OFFSET + 1,
        1,
        &ProfileEvalExtras::default(),
        &[],
    )
    .expect("get_profile_val extra 1");
    assert_eq!(val1.to_bits(), col1[0].to_bits());
    assert!(get_profile_val(
        &model,
        EXTRA_OFFSET + 2,
        1,
        &ProfileEvalExtras::default(),
        &[],
    )
    .is_err());

    // Resizing keeps populated slots resized and leaves unset slot 2 empty.
    let new_nz = nz + 2;
    model.aux.resize(new_nz, model.species);
    assert_eq!(model.aux.profile_extra[0].len(), new_nz);
    assert_eq!(model.aux.profile_extra[1], [] as [f64; 0]);
    assert_eq!(model.aux.profile_extra[2].len(), new_nz);
    assert_eq!(model.aux.profile_extra[0][0].to_bits(), col1[0].to_bits());
}
