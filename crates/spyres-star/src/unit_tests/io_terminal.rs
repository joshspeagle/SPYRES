// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `io/terminal.rs`, the copy of the terminal output in
//! `extra_terminal_output_file` (`star/private/do_one_utils.f90:58-65,
//! 116-501`).

use crate::inlist::runner::StarExtras;
use crate::io::terminal::*;
use crate::state::aux_hooks::TerminalOutputTarget;

/// The terminal header MESA `26.4.1` printed for `binary/jdot_gr_check`
/// (lines 73-79 of its stored `out.txt` in `mesa-histories-v4`):
/// `initial_z = 0.02`, no `si28` in the net, ages and timesteps in years with
/// `log10` of the timestep.
const MESA_HEADER_LINES: [&str; 7] = [
        "__________________________________________________________________________________________________________________________________________________",
        "",
        "       step    lg_Tmax     Teff     lg_LH      lg_Lnuc_tot Mass       H_rich     H_cntr     N_cntr     Y_surf   eta_cntr   zones  retry",
        "  lg_dt_yrs    lg_Tcntr    lg_R     lg_L3a     lg_Lneu     lg_Mdot    He_core    He_cntr    O_cntr     Z_surf   gam_cntr   iters  ",
        "    age_yrs    lg_Dcntr    lg_L     lg_LZ      lg_Lphoto   lg_Dsurf   CO_core    C_cntr     Ne_cntr    Z_cntr   v_div_cs       dt_limit",
        "__________________________________________________________________________________________________________________________________________________",
        "",
];

fn zams_model() -> crate::StarModel {
    crate::load_zams_model(
        crate::StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            ..crate::StarControls::default()
        },
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS")
}

#[test]
fn test_terminal_header_matches_mesa_header_for_default_units_without_si28() {
    let model = zams_model();
    let mut expected = MESA_HEADER_LINES.join("\n");
    expected.push('\n');
    assert_eq!(output_terminal_header(&model), expected);
}

#[test]
fn test_terminal_header_stops_after_unrecognized_timestep_units() {
    let mut model = zams_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.terminal_show_timestep_units = String::from("Years");
    }).unwrap();
    let mut expected = MESA_HEADER_LINES[..3].join("\n");
    expected.push('\n');
    assert_eq!(output_terminal_header(&model), expected);
}

#[test]
fn test_extra_terminal_output_file_gets_header_once_per_model_and_save_lines() {
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir()
        .join(format!("spyres_terminal_copy_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let mut model = zams_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.extra_terminal_output_file = String::from("log1 ");
    }).unwrap();
    model.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.clone(),
        star_id: None,
    });
    model.model_number = 10;
    // `write_terminal_header` writes once for model 10, then not again for
    // the same model (`recent_log_header`, `do_one_utils.f90:60-62`).
    write_terminal_header(&mut model);
    write_terminal_header(&mut model);
    // `do_profile_info` writes its two save lines without advancing; closing
    // the file ends each record (`profile.f90:671-673, 711-716`).
    write_profile_save_lines(&model, "LOGS1/profile1.data");
    let text = std::fs::read_to_string(dir.join("log1")).expect("read log1");
    let mut expected = MESA_HEADER_LINES.join("\n");
    expected.push_str("\nsave LOGS1/profile1.data\n for model 10\n");
    assert_eq!(text, expected);
}

#[test]
fn test_no_terminal_copy_without_a_target_or_file_name() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_terminal_none_{}", std::process::id()));
    let mut model = zams_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.extra_terminal_output_file = String::new();
    }).unwrap();
    model.aux.step_hist.terminal_output = Some(TerminalOutputTarget {
        root: dir.clone(),
        star_id: None,
    });
    write_profile_save_lines(&model, "LOGS/profile1.data");
    assert!(!dir.exists());
}

/// `run_star_extras` with one extra history column.
struct ExtraColumnExtras;

impl crate::inlist::runner::StarExtras for ExtraColumnExtras {
    fn extra_history_columns(
        &self,
        _m: &crate::StarModel,
    ) -> Result<Vec<(String, f64)>, crate::controls::StarError> {
        Ok(vec![(String::from("extra_core_mass"), 1.25)])
    }
}

#[test]
fn test_trace_name_that_is_not_a_history_column_needs_get1() {
    let mut model = zams_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.num_trace_history_values = 1;
        ctl_mut.output.trace_history_value_name[0] =
            String::from("star_age");
    }).unwrap();
    assert!(!trace_history_needs_get1(&model));
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.trace_history_value_name[0] =
            String::from("extra_core_mass ");
    }).unwrap();
    assert!(trace_history_needs_get1(&model));
}

#[test]
fn test_get1_hist_value_while_the_dictionary_is_defined_reads_extras_then_binary(
) {
    // `do_get_data_for_history_columns` defines `history_names_dict` in the
    // trace's own call (`history.f90:584-595`).
    let mut model = zams_model();
    model.history_names.define_on_next_row = true;
    model.doing_first_model_of_run = false;
    let extras = ExtraColumnExtras;
    let sources = HistoryValueSources {
        extras: &extras,
        binary: Some(BinaryHistoryValues {
            columns: vec![(String::from("period_days"), 3.5)],
            in_star_history: true,
        }),
    };
    // Trailing blanks do not count in Fortran `==` (`history.f90:3305`).
    assert_eq!(
        get1_hist_value(&model, "extra_core_mass  ", &sources).expect("extras"),
        Some(1.25)
    );
    assert_eq!(
        get1_hist_value(&model, "period_days", &sources).expect("binary"),
        Some(3.5)
    );
    assert_eq!(
        get1_hist_value(&model, "not_a_column", &sources).expect("absent"),
        None
    );
}

#[test]
fn test_get1_hist_value_while_the_dictionary_is_defined_misses_binary_columns_not_in_the_star_history(
) {
    // Without `append_to_star_history` the binary columns are not in
    // `history_names_dict`, so the lookup fails first (`history.f90:
    // 3281-3282`).
    let mut model = zams_model();
    model.history_names.define_on_next_row = true;
    let extras = crate::inlist::runner::DefaultStarExtras;
    let sources = HistoryValueSources {
        extras: &extras,
        binary: Some(BinaryHistoryValues {
            columns: vec![(String::from("period_days"), 3.5)],
            in_star_history: false,
        }),
    };
    assert_eq!(
        get1_hist_value(&model, "period_days", &sources).expect("lookup"),
        None
    );
}

#[test]
fn test_get1_hist_value_with_pgstar_reads_stored_history_row() {
    let mut model = zams_model();
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.pgstar_flag = true;
    }).unwrap();
    let extras = ExtraColumnExtras;
    let sources = HistoryValueSources::single(&extras);
    // Before `update_pgstar_data` populates `pgstar_hist_vals`, `get1_hist_value`
    // falls through to live extras (`history.f90:3283-3335`).
    model.history_names.define_on_next_row = true;
    model.doing_first_model_of_run = true;
    assert_eq!(
        get1_hist_value(&model, "extra_core_mass", &sources)
            .expect("before pgstar row"),
        Some(1.25)
    );
    // Once `history_names_dict` and `pgstar_hist_vals` are stored, reads come
    // from the stored row (`history.f90:3283-3291`).
    model.doing_first_model_of_run = false;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();
    crate::io::history::names::define_history_names(
        &mut model,
        ["star_age", "extra_core_mass"],
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = false;
    }).unwrap();
    model.aux.step_hist.pgstar_hist_vals = vec![1.0e6, 9.5];
    assert_eq!(
        get1_hist_value(&model, "star_age", &sources).expect("stored star_age"),
        Some(1.0e6)
    );
    assert_eq!(
        get1_hist_value(&model, "extra_core_mass  ", &sources)
            .expect("stored extra"),
        Some(9.5)
    );
}

#[test]
fn test_get1_hist_value_with_a_defined_dictionary_finds_only_its_names() {
    // Once defined, `history_names_dict` decides (`history.f90:3281-3282`):
    // a binary column that is not in it is not found even when the binary
    // history is appended to the star's.
    let mut model = zams_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();
    crate::io::history::names::define_history_names(
        &mut model,
        ["star_age", "extra_core_mass"],
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.need_to_set_history_names_etc = false;
    }).unwrap();
    let extras = ExtraColumnExtras;
    let sources = HistoryValueSources {
        extras: &extras,
        binary: Some(BinaryHistoryValues {
            columns: vec![(String::from("period_days"), 3.5)],
            in_star_history: true,
        }),
    };
    assert_eq!(
        get1_hist_value(&model, "extra_core_mass", &sources).expect("extras"),
        Some(1.25)
    );
    assert_eq!(
        get1_hist_value(&model, "period_days", &sources).expect("lookup"),
        None
    );
}

fn setup_pgstar_history_writer(
    suffix: &str,
) -> (
    std::path::PathBuf,
    crate::StarModel,
    crate::io::logs_writer::StarLogsWriter,
) {
    let dir = std::env::temp_dir().join(format!(
        "spyres_pgstar_hist_test_{}_{}",
        std::process::id(),
        suffix
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(
        dir.join("history_columns.list"),
        "model_number\nstar_age\n",
    )
    .expect("write history_columns.list");

    let mut model = zams_model();
    model.model_number = 1;
    model.star_age = 100.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.do_history_file = true;
        ctl_mut.output.history_interval = 1;
        ctl_mut.output.need_to_set_history_names_etc = true;
    }).unwrap();
    model.aux.step_hist.need_to_update_history_now = true;

    let lw = crate::io::logs_writer::StarLogsWriter::for_stage(
        &model,
        &dir,
        &dir,
        None,
        Some(false),
    )
    .expect("StarLogsWriter::for_stage");
    (dir, model, lw)
}

#[test]
fn test_update_pgstar_history_row_reuses_written_step_row() {
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let (dir, mut model, mut lw) =
        setup_pgstar_history_writer("reuses_written");
    let _cleanup = Cleanup(dir);
    let extras = ExtraColumnExtras;

    let extra_cols = extras.extra_history_columns(&model).expect("extra cols");
    lw.record_step_with_extra(&mut model, true, false, &extra_cols)
        .expect("record step 1");
    lw.update_pgstar_history_row(&mut model, &extras)
        .expect("pgstar step 1");

    assert_eq!(lw.history_rows_written(), 1);
    assert_eq!(model.aux.step_hist.history_data_model_number, 1);
    assert_eq!(model.aux.step_hist.pgstar_hist_vals, vec![1.0, 100.0, 1.25]);
}

#[test]
fn test_update_pgstar_history_row_evaluates_unwritten_step_without_disk_io() {
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let (dir, mut model, mut lw) = setup_pgstar_history_writer("unwritten_mem");
    let _cleanup = Cleanup(dir);
    let extras = ExtraColumnExtras;

    let extra_cols = extras.extra_history_columns(&model).expect("extra cols");
    lw.record_step_with_extra(&mut model, true, false, &extra_cols)
        .expect("record step 1");
    model.model_number = 2;
    model.star_age = 250.0;
    lw.update_pgstar_history_row(&mut model, &extras)
        .expect("pgstar step 2");

    assert_eq!(lw.history_rows_written(), 1);
    assert_eq!(model.aux.step_hist.history_data_model_number, 2);
    assert_eq!(model.aux.step_hist.pgstar_hist_vals, vec![2.0, 250.0, 1.25]);
    let sources = HistoryValueSources::single(&extras);
    assert_eq!(
        get1_hist_value(&model, "star_age", &sources).expect("stored age"),
        Some(250.0)
    );
    assert_eq!(
        get1_hist_value(&model, "extra_core_mass", &sources)
            .expect("stored extra"),
        Some(1.25)
    );
}
