// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression tests for `#2432` `&astero_search_controls` refusal of
//! unsupported sample-averaging bounds and `run.txt` reporting of unwritten
//! output/trace flags.

use std::path::PathBuf;

use spyres_astero::inlist::controls::AsteroSearchControls;
use spyres_next_astero::{
    append_astero_not_written_outputs, astero_not_written_outputs,
    format_astero_not_written_outputs, parse_search_controls,
    read_parameter_table, validate_supported_controls, write_astero_run_txt,
};
use spyres_next_lab::intake::levels::Policy;

struct TempDir {
    dir: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_astero_2432_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.dir.join(name);
        std::fs::write(&p, body).expect("write temp file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn search_ctrl(search_type: &str) -> AsteroSearchControls {
    let mut ctrl = AsteroSearchControls::default();
    ctrl.search_type = search_type.to_owned();
    ctrl.avg_age_sigma_limit = 9999.0;
    ctrl.avg_model_number_sigma_limit = 9999.0;
    ctrl
}

#[test]
fn validate_supported_controls_refuses_custom_sample_avg_bounds() {
    for stype in ["simplex", "newuoa", "scan_grid", "from_file"] {
        // MESA defaults (2, 10) and disabled (>= 9999) both pass.
        let def = search_ctrl(stype);
        validate_supported_controls(&def).expect("defaults pass");

        let mut off = search_ctrl(stype);
        off.min_num_samples_for_avg = 9999;
        off.max_num_samples_for_avg = 9999;
        validate_supported_controls(&off).expect("9999 disabled passes");

        // Custom active min_num_samples_for_avg must fail loudly.
        let mut bad_min = search_ctrl(stype);
        bad_min.min_num_samples_for_avg = 5;
        let err = validate_supported_controls(&bad_min)
            .expect_err("custom min_num_samples_for_avg must be refused");
        assert!(
            err.contains("min_num_samples_for_avg"),
            "{stype} min: {err}"
        );

        // Custom active max_num_samples_for_avg must fail loudly.
        let mut bad_max = search_ctrl(stype);
        bad_max.max_num_samples_for_avg = 20;
        let err = validate_supported_controls(&bad_max)
            .expect_err("custom max_num_samples_for_avg must be refused");
        assert!(
            err.contains("max_num_samples_for_avg"),
            "{stype} max: {err}"
        );
    }

    // Single-track `use_first_values` never forms multi-sample averages.
    let mut single = search_ctrl("use_first_values");
    single.min_num_samples_for_avg = 5;
    single.max_num_samples_for_avg = 20;
    validate_supported_controls(&single)
        .expect("use_first_values ignores sample averages");
}

#[test]
fn astero_not_written_outputs_named_in_run_txt() {
    // All file-output & trace flags off + default dir -> none.
    let mut quiet = AsteroSearchControls::default();
    quiet.write_best_model_data_for_each_sample = false;
    assert!(astero_not_written_outputs(&quiet).is_empty());
    assert_eq!(
        format_astero_not_written_outputs(&quiet),
        "astero_not_written_outputs: none"
    );

    // Enable the unwritten output & trace flags and verify run.txt names every
    // single one as `(not written)`.
    let mut loud = AsteroSearchControls::default();
    loud.astero_results_directory = "custom_out".to_owned();
    loud.write_best_model_data_for_each_sample = true;
    loud.write_fgong_for_each_model = true;
    loud.write_fgong_for_best_model = true;
    loud.write_gyre_for_each_model = true;
    loud.write_gyre_for_best_model = true;
    loud.write_profile_for_best_model = true;
    loud.save_model_for_best_model = true;
    loud.save_next_best_at_higher_frequency = true;
    loud.save_next_best_at_lower_frequency = true;
    loud.trace_limits = true;

    let tmp = TempDir::new("run_txt");
    let out_file = tmp.dir.join("from_file_results.data");
    let run_txt = write_astero_run_txt(
        &tmp.dir,
        "from_file",
        1,
        10,
        0,
        "ok",
        &out_file,
        &Policy::default(),
        &[],
    )
    .expect("write run.txt");
    append_astero_not_written_outputs(&run_txt, &loud)
        .expect("append not written outputs");

    let text = std::fs::read_to_string(&run_txt).expect("read run.txt");
    let line = text
        .lines()
        .find(|l| l.starts_with("astero_not_written_outputs:"))
        .expect("missing astero_not_written_outputs line in run.txt");
    assert!(line.contains("(not written)"), "{line}");
    for expected in [
        "astero_results_directory",
        "write_best_model_data_for_each_sample",
        "write_fgong_for_each_model",
        "write_fgong_for_best_model",
        "write_gyre_for_each_model",
        "write_gyre_for_best_model",
        "write_profile_for_best_model",
        "save_model_for_best_model",
        "save_next_best_at_higher_frequency",
        "save_next_best_at_lower_frequency",
        "trace_limits",
    ] {
        assert!(line.contains(expected), "missing {expected} in: {line}");
    }
}

#[test]
fn read_parameter_table_honours_filename_and_file_columns() {
    let tmp = TempDir::new("from_file");
    tmp.write(
        "inlist_astero_search_controls",
        "&astero_search_controls\n\
         \x20 search_type = 'from_file'\n\
         \x20 filename_for_parameters = 'custom_params.txt'\n\
         \x20 param_name(1) = 'initial_mass'\n\
         \x20 vary_param(1) = .true.\n\
         \x20 file_column_for_param(1) = 4\n\
         \x20 param_name(2) = 'alpha'\n\
         \x20 vary_param(2) = .true.\n\
         \x20 file_column_for_param(2) = 5\n\
         /\n",
    );
    tmp.write(
        "custom_params.txt",
        "sample chi2 unused mass alpha\n\
         1 2 3 4 5\n\
         1 0.50 0.0 1.075 1.92\n",
    );
    let ctrl = parse_search_controls(&tmp.dir).expect("parse search controls");
    let rows =
        read_parameter_table(&ctrl, &tmp.dir).expect("read custom_params.txt");
    assert_eq!(rows.len(), 1);
    assert!(
        (rows[0].initial_mass - 1.075).abs() < 1.0e-15,
        "mass: {}",
        rows[0].initial_mass
    );
    assert!(
        (rows[0].alpha - 1.92).abs() < 1.0e-15,
        "alpha: {}",
        rows[0].alpha
    );
}
