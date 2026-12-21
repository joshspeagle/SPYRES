// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for MESA `26.4.1` `#860` astero extra history columns
//! (`astero/private/extras_support.f90:1012-1077`) and `report.f90` $\Delta\nu$
//! parity (`star/private/report.f90:329-354`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_astero::{
    parse_astero_search_controls, run_single_astero_track_with_case_hooks,
    run_star_astero_with_case_hooks, AsteroCaseHooks, AsteroSearchControls,
};
use spyres_star::controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, StarControls, StarError,
    StarJobControls,
};
use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
use spyres_star::inlist::runner::StarLogsOptions;
use spyres_star::io::report::{
    eval_astero_report_scalars, eval_photosphere_info,
};
use spyres_star::state::model::StarModel;
use spyres_star::state::star_lib::star_write_model;
use spyres_star::{load_zams_model, set_hydro_vars, star_get_history_output};

static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spyres_astero_860_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, rel: &str, text: &str) {
        let dst = self.path.join(rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).expect("create parent");
        }
        fs::write(&dst, text).expect("write fixture");
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct TeffHooks;

impl AsteroCaseHooks for TeffHooks {
    fn set_param(
        &mut self,
        _bundle: &mut InlistBundle,
        _ctrl: &AsteroSearchControls,
        name: &str,
        _val: f64,
    ) -> Result<(), StarError> {
        Err(StarError::InvalidInput(format!(
            "unexpected set_param '{name}'"
        )))
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        _ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        match name {
            "Teff" => Ok(model.teff),
            other => star_get_history_output(model, other),
        }
    }
}

fn setup_zams_case(
    tag: &str,
    just_call_my_extras: bool,
    calculate_brunt_n2: bool,
) -> (TempDirGuard, StarModel) {
    let dir = TempDirGuard::new(tag);
    let controls = StarControls {
        zbase: 0.02,
        calculate_brunt_n2: true,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    star_write_model(&model, &dir.path.join("start.mod"))
        .expect("write start.mod");
    let max_mod = model.model_number + 10;
    let inlist = format!(
        "&star_job
  load_saved_model = .true.
  load_model_filename = 'start.mod'
  pgstar_flag = .false.
  set_initial_age = .true.
  initial_age = 0.0d0
  set_initial_dt = .true.
  years_for_initial_dt = 1.0d3
  astero_just_call_my_extras_check_model = {just_flag}
/

&controls
  max_model_number = {max_mod}
  max_years_for_timestep = 1.0d4
  history_interval = 1
  calculate_brunt_n2 = {brunt_flag}
  atm_option = 'T_tau'
  atm_T_tau_relation = 'Eddington'
  atm_T_tau_opacity = 'fixed'
  write_profiles_flag = .false.
/

&kap
  Zbase = 0.02d0
/
",
        just_flag = if just_call_my_extras {
            ".true."
        } else {
            ".false."
        },
        brunt_flag = if calculate_brunt_n2 {
            ".true."
        } else {
            ".false."
        },
    );
    dir.write("inlist", &inlist);
    dir.write(
        "inlist_astero_search_controls",
        "&astero_search_controls
  search_type = 'use_first_values'
  chi2_seismo_fraction = 0.0d0
  min_age_limit = 1.5d3
  lnuc_div_l_limit = 0.0d0
  chi2_search_limit1 = 1.0d9
  chi2_search_limit2 = 0.0d0
  delta_nu = 56.28d0
  constraint_name(1) = 'Teff'
  include_constraint_in_chi2_spectro(1) = .true.
  constraint_target(1) = 5777.0d0
  constraint_sigma(1) = 65.0d0
  surf_coef1_name = 'a_div_r'
  surf_coef2_name = 'correction_r'
/
",
    );
    (dir, model)
}

#[test]
fn single_track_writes_five_astero_extra_history_columns() {
    let (dir, start_model) = setup_zams_case("five_cols", false, false);
    let bundle =
        InlistBundle::from_file_in_case_dir(&dir.path, "inlist").expect("in");
    let mut ctrl = parse_astero_search_controls(&dir.path).expect("astero");
    ctrl.mesa_dir = Some(PathBuf::from("."));
    let mut hooks = TeffHooks;
    let logs = StarLogsOptions {
        output_root: Some(&dir.path),
        history_interval_override: Some(1),
        write_profiles_override: Some(false),
        ..StarLogsOptions::default()
    };
    let (sample, stage, end_model) = run_single_astero_track_with_case_hooks(
        &bundle,
        &ctrl,
        ctrl.first_params(),
        1,
        Some(start_model.model_number + 5),
        &dir.path,
        logs,
        Some(&mut hooks),
    )
    .expect("run single track");
    assert!(!stage.has_termination_code);
    assert_eq!(sample.model_number, end_model.model_number);

    let mut hooks_rep = TeffHooks;
    let search_rep = run_star_astero_with_case_hooks(
        &dir.path,
        "inlist",
        Some(start_model.model_number + 5),
        &ctrl,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        Some(&mut hooks_rep),
    )
    .expect("run single track search report");
    assert_eq!(search_rep.last_termination, "chi2_search_limit2");
    assert!(!search_rep.track_stages[0].has_termination_code);

    // Verify `sample.delta_nu_uhz` and the 5 appended `LOGS/history.data`
    // columns against upstream `report.f90:329-354` &
    // `extras_support.f90:155-156,172,1012-1077`.
    let phot = eval_photosphere_info(&end_model);
    let expected_end_dnu = eval_astero_report_scalars(&end_model, &phot).1;
    assert_eq!(sample.delta_nu_uhz.to_bits(), expected_end_dnu.to_bits());

    let hist_txt = fs::read_to_string(dir.path.join("LOGS/history.data"))
        .expect("LOGS/history.data exists");
    let lines: Vec<&str> = hist_txt.lines().collect();
    let hdrs: Vec<&str> = lines[5].split_whitespace().collect();
    let n = hdrs.len();
    assert_eq!(
        &hdrs[n - 5..],
        &[
            "chi2",
            "delta_nu",
            "delta_nu_model",
            "a_div_r",
            "correction_r"
        ]
    );
    let mnum_idx = hdrs
        .iter()
        .position(|&h| h == "model_number")
        .expect("model_number column");

    // Step 1 (`age = 1e3 < min_age_limit = 1.5e3`) sets `delta_nu_model = s% delta_nu`
    // (`:155`) before early return at `:172`, leaving `chi2 = -1.0`.
    let step1_vals: Vec<&str> = lines[6].split_whitespace().collect();
    assert_eq!(
        step1_vals[mnum_idx].parse::<usize>().ok(),
        Some(start_model.model_number + 1)
    );
    let step1_chi2: f64 = step1_vals[n - 5].parse().expect("step1 chi2");
    let step1_dnu: f64 =
        step1_vals[n - 3].parse().expect("step1 delta_nu_model");
    assert_eq!(step1_chi2, -1.0);
    assert!(step1_dnu > 0.0);

    // Step 2 passes `min_age_limit` and terminates on `chi2_search_limit2`.
    let end_vals: Vec<&str> = lines
        .last()
        .expect("final row")
        .split_whitespace()
        .collect();
    assert_eq!(
        end_vals[mnum_idx].parse::<usize>().ok(),
        Some(end_model.model_number)
    );
    let end_chi2: f64 = end_vals[n - 5].parse().expect("end chi2");
    let end_target_dnu: f64 = end_vals[n - 4].parse().expect("end delta_nu");
    let end_model_dnu: f64 =
        end_vals[n - 3].parse().expect("end delta_nu_model");
    let end_coef1: f64 = end_vals[n - 2].parse().expect("end a_div_r");
    let end_coef2: f64 = end_vals[n - 1].parse().expect("end correction_r");
    // Self-consistency check verifying that `LOGS/history.data` records the same
    // scalars computed by Rust `sample` and `eval_astero_report_scalars`;
    // MESA 26.4.1 parity is verified by the `v4` strict history traces.
    assert!(
        (end_chi2 - sample.chi2).abs() <= 1.0e-12,
        "self-consistency mismatch: LOGS chi2={end_chi2} vs sample.chi2={}",
        sample.chi2
    );
    assert!((end_target_dnu - 56.28).abs() <= 1.0e-14);
    assert!(
        (end_model_dnu - expected_end_dnu).abs() <= 1.0e-12,
        "self-consistency mismatch: LOGS delta_nu_model={end_model_dnu} vs report={expected_end_dnu}"
    );
    assert_eq!(end_coef1, 0.0);
    assert_eq!(end_coef2, 0.0);
}

#[test]
fn just_call_my_extras_check_model_omits_astero_history_columns() {
    let (dir, start_model) = setup_zams_case("skip_cols", true, false);
    let bundle =
        InlistBundle::from_file_in_case_dir(&dir.path, "inlist").expect("in");
    let mut ctrl = parse_astero_search_controls(&dir.path).expect("astero");
    ctrl.mesa_dir = Some(PathBuf::from("."));
    let mut hooks = TeffHooks;
    let logs = StarLogsOptions {
        output_root: Some(&dir.path),
        history_interval_override: Some(1),
        write_profiles_override: Some(false),
        ..StarLogsOptions::default()
    };
    let (_sample, _stage, _end_model) =
        run_single_astero_track_with_case_hooks(
            &bundle,
            &ctrl,
            ctrl.first_params(),
            1,
            Some(start_model.model_number + 2),
            &dir.path,
            logs,
            Some(&mut hooks),
        )
        .expect("run single track");

    let hist_txt = fs::read_to_string(dir.path.join("LOGS/history.data"))
        .expect("LOGS/history.data exists");
    let hdrs: Vec<&str> = hist_txt
        .lines()
        .nth(5)
        .expect("header")
        .split_whitespace()
        .collect();
    assert!(!hdrs.contains(&"chi2"));
    assert!(!hdrs.contains(&"delta_nu_model"));
    assert!(!hdrs.contains(&"a_div_r"));
    assert!(!hdrs.contains(&"correction_r"));
}

const L0_GYRE_IN: &str = "\
&model
/
&mode
  l = 0
/
&osc
  outer_bound = 'VACUUM'
  variables_set = 'JCD'
/
&rot
/
&num
  diff_scheme = 'COLLOC_GL4'
/
&scan
  grid_type = 'LINEAR'
  freq_min = 1500
  freq_max = 3500
  freq_min_units = 'UHZ'
  freq_max_units = 'UHZ'
  n_freq = 40
/
&grid
/
";

#[test]
fn kjeldsen_correction_factor_zero_records_minus_one_sentinels_in_history() {
    let (dir, start_model) = setup_zams_case("cf_zero_sentinels", false, true);
    dir.write("gyre.in", L0_GYRE_IN);
    dir.write(
        "inlist_astero_search_controls",
        "&astero_search_controls
  search_type = 'use_first_values'
  oscillation_code = 'gyre'
  gyre_input_file = 'gyre.in'
  chi2_seismo_fraction = 1.0d0
  correction_scheme = 'kjeldsen'
  correction_factor = 0.0d0
  correction_b = 4.25d0
  min_age_limit = -1.0d0
  lnuc_div_l_limit = 0.0d0
  chi2_spectroscopic_limit = 1.0d9
  chi2_delta_nu_limit = 1.0d9
  chi2_radial_limit = 1.0d9
  chi2_search_limit1 = 1.0d9
  chi2_search_limit2 = 0.0d0
  delta_nu = 175.0d0
  nu_max = 3500.0d0
  constraint_name(1) = 'Teff'
  include_constraint_in_chi2_spectro(1) = .true.
  constraint_target(1) = 5777.0d0
  constraint_sigma(1) = 65.0d0
  write_best_model_data_for_each_sample = .false.
  nl(0) = 2
  freq_target(0,1) = 2000.0d0
  freq_target(0,2) = 2500.0d0
  freq_sigma(0,1) = 5.0d0
  freq_sigma(0,2) = 5.0d0
  surf_coef1_name = 'a_div_r'
  surf_coef2_name = 'correction_r'
/
",
    );
    let bundle =
        InlistBundle::from_file_in_case_dir(&dir.path, "inlist").expect("in");
    let mut ctrl = parse_astero_search_controls(&dir.path).expect("astero");
    ctrl.mesa_dir = Some(PathBuf::from("."));
    let mut hooks = TeffHooks;
    let logs = StarLogsOptions {
        output_root: Some(&dir.path),
        history_interval_override: Some(1),
        write_profiles_override: Some(false),
        ..StarLogsOptions::default()
    };
    let (sample, stage, _end_model) = run_single_astero_track_with_case_hooks(
        &bundle,
        &ctrl,
        ctrl.first_params(),
        1,
        Some(start_model.model_number + 5),
        &dir.path,
        logs,
        Some(&mut hooks),
    )
    .expect("run single track");
    assert!(!stage.has_termination_code);
    assert_eq!(sample.a_div_r, -1.0);
    assert_eq!(sample.correction_r, -1.0);
    assert_eq!(sample.surf_coef1, -1.0);
    assert_eq!(sample.surf_coef2, -1.0);

    let hist_txt = fs::read_to_string(dir.path.join("LOGS/history.data"))
        .expect("LOGS/history.data exists");
    let end_vals: Vec<&str> = hist_txt
        .lines()
        .last()
        .expect("final row")
        .split_whitespace()
        .collect();
    let n = end_vals.len();
    let end_coef1: f64 = end_vals[n - 2].parse().expect("end a_div_r");
    let end_coef2: f64 = end_vals[n - 1].parse().expect("end correction_r");
    assert_eq!(end_coef1, -1.0);
    assert_eq!(end_coef2, -1.0);
}
