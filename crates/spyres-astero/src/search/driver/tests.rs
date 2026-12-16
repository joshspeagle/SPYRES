// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `search::driver`.

use super::track::PersistentStarState;
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::inlist::runner::StageRunReport;
use spyres_star::io::history_cols_legacy::extract_history_row;
use spyres_star::state::aux_hooks::ResultReason;
use spyres_star::state::model::StarModel;

fn dummy_stage(code: &str, has_code: bool) -> StageRunReport {
    let model = StarModel::new(
        4,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    let hr = extract_history_row(&model).expect("history row");
    StageRunReport {
        inlist_name: String::from("inlist"),
        steps_taken: 10,
        total_newton_iterations: 20,
        total_retries: 0,
        termination_code: String::from(code),
        has_termination_code: has_code,
        runtime_sec: 0.1,
        final_history: hr,
        history_rows: vec![hr],
        counters: None,
    }
}

#[test]
fn persistent_star_state_carries_alloc_only_fields_and_term_saves() {
    let job = StarJobControls {
        save_photo_when_terminate: true,
        save_model_when_terminate: true,
        required_termination_code_string: vec![String::from("xtra1")],
        ..StarJobControls::default()
    };

    let mut state = PersistentStarState::from_job(&job);

    // Track 1 ends with unset termination code (`s% termination_code == 0`):
    // updates persistent save numbers and captures alloc-only counters.
    let mut m1 =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    m1.model_number = 298;
    m1.aux.step_hist.result_reason = ResultReason::Normal;
    m1.aux.step_hist.have_initial_energy_integrals = true;
    m1.aux.step_hist.total_energy_initial = -1.5e47;
    m1.aux.step_hist.total_step_attempts = 413;
    m1.aux.step_hist.total_relax_step_attempts = 115;
    m1.aux.step_hist.total_steps_finished = 413;
    m1.aux.step_hist.total_relax_steps_finished = 115;
    m1.aux.step_hist.dt_why_count[0] = 37;
    state.update_after_track(&m1, &dummy_stage("extras_check_model", false));
    assert_eq!(state.photo, 298);
    assert_eq!(state.model, 298);

    // Track 2 merges Track 1's alloc-only fields on top of its own init
    // relax counts and preserves Track 1's initial energy integral.
    let mut m2 =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    state.apply_to_job(&mut m2.job);
    assert_eq!(m2.job.save_photo_number, 298);
    assert_eq!(m2.job.save_model_number, 298);
    m2.aux.step_hist.total_step_attempts = 115;
    m2.aux.step_hist.total_relax_step_attempts = 115;
    m2.aux.step_hist.total_steps_finished = 115;
    m2.aux.step_hist.total_relax_steps_finished = 115;
    m2.aux.step_hist.dt_why_count[0] = 5;
    state.apply_after_init(&mut m2);
    assert!(m2.aux.step_hist.have_initial_energy_integrals);
    assert_eq!(m2.aux.step_hist.total_energy_initial, -1.5e47);
    assert_eq!(m2.aux.step_hist.total_step_attempts, 528);
    assert_eq!(m2.aux.step_hist.total_relax_step_attempts, 230);
    assert_eq!(m2.aux.step_hist.dt_why_count[0], 42);

    // Track 2 stops on `max_age` (does not match `'xtra1'`): counters
    // advance, while persistent save_photo_number / save_model_number stay 298.
    m2.model_number = 364;
    m2.aux.step_hist.result_reason = ResultReason::Normal;
    state.update_after_track(&m2, &dummy_stage("max_age", true));
    assert_eq!(state.photo, 298);
    assert_eq!(state.model, 298);
    assert_eq!(state.total_step_attempts, 528);
}

#[test]
fn persistent_star_state_resets_revised_max_yr_dt_and_carries_energy_err() {
    let job = StarJobControls {
        set_initial_cumulative_energy_error: false,
        ..StarJobControls::default()
    };
    let mut state = PersistentStarState::from_job(&job);

    let mut m1 =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    m1.aux.step_hist.astero_using_revised_max_yr_dt = true;
    m1.aux.step_hist.astero_revised_max_yr_dt = 0.25;
    m1.aux.cumulative_energy_error = 1.25e40;
    m1.aux.step_hist.result_reason = ResultReason::Normal;
    state.update_after_track(&m1, &dummy_stage("max_age", true));

    // Track 2 resets `astero_{using_,}revised_max_yr_dt` to `(false, 0.0)`
    // (`astero_run_support.f90:231-233`, `astero_def.f90:514`) and carries
    // `cumulative_energy_error` (`init.f90:358`) when not reset by job.
    let mut m2 =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    m2.aux.step_hist.astero_using_revised_max_yr_dt = true;
    m2.aux.step_hist.astero_revised_max_yr_dt = 9.5;
    state.apply_after_init(&mut m2);
    assert!(!m2.aux.step_hist.astero_using_revised_max_yr_dt);
    assert_eq!(m2.aux.step_hist.astero_revised_max_yr_dt, 0.0);
    assert_eq!(m2.aux.cumulative_energy_error, 1.25e40);
    assert_eq!(m2.aux.step_hist.cumulative_energy_error_old, 1.25e40);

    // When `&star_job` sets `set_initial_cumulative_energy_error`,
    // Track 2 preserves the job-configured value instead of overwriting it.
    let job_reset = StarJobControls {
        set_initial_cumulative_energy_error: true,
        new_cumulative_energy_error: 0.0,
        ..job
    };
    let mut m3 = StarModel::new(4, vec![1], job_reset, StarControls::default());
    m3.aux.cumulative_energy_error = 0.0;
    state.apply_after_init(&mut m3);
    assert_eq!(m3.aux.cumulative_energy_error, 0.0);
}

#[test]
fn persistent_star_state_carries_energy_conservation_across_unstepped_track() {
    let job = StarJobControls::default();
    let mut state = PersistentStarState::from_job(&job);

    let mut m1 =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    m1.aux.step_hist.total_energy_end = -1.5e48;
    m1.aux.step_hist.error_in_energy_conservation = 2.5e34;
    m1.aux.step_hist.result_reason = ResultReason::Normal;
    state.update_after_track(&m1, &dummy_stage("max_age", true));

    let mut m2 = StarModel::new(4, vec![1], job, StarControls::default());
    state.apply_after_init(&mut m2);
    assert_eq!(m2.aux.step_hist.total_energy_end, -1.5e48);
    assert_eq!(m2.aux.step_hist.error_in_energy_conservation, 2.5e34);
}

#[test]
fn persistent_star_state_preserves_init_relax_energy_conservation() {
    let job = StarJobControls::default();
    let mut state = PersistentStarState::from_job(&job);

    let mut m1 =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    m1.aux.step_hist.total_energy_end = -1.5e48;
    m1.aux.step_hist.error_in_energy_conservation = 2.5e34;
    m1.aux.step_hist.result_reason = ResultReason::Normal;
    state.update_after_track(&m1, &dummy_stage("max_age", true));

    let mut m2 = StarModel::new(4, vec![1], job, StarControls::default());
    m2.aux.step_hist.total_energy_end = -2.0e48;
    m2.aux.step_hist.error_in_energy_conservation = 1.0e33;
    state.apply_after_init(&mut m2);
    assert_eq!(m2.aux.step_hist.total_energy_end, -2.0e48);
    assert_eq!(m2.aux.step_hist.error_in_energy_conservation, 1.0e33);
}

#[test]
fn zero_step_tracks_match_mesa_history_and_avoid_tracks_gaps() {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{run_star_astero_with_case_hooks, AsteroCaseHooks};
    use crate::inlist::controls::AsteroSearchControls;
    use crate::inlist::parser::parse_astero_search_controls;
    use spyres_star::controls::{
        AtmOption, AtmTTauOpacity, AtmTTauRelation, StarError,
    };
    use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
    use spyres_star::inlist::runner::{ExtrasDirective, StarLogsOptions};
    use spyres_star::state::star_lib::star_write_model;
    use spyres_star::{load_zams_model, set_hydro_vars};

    struct ZeroStepTestHooks {
        track: usize,
    }
    impl AsteroCaseHooks for ZeroStepTestHooks {
        fn set_param(
            &mut self,
            bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            self.track += 1;
            match self.track {
                // Track 1: triggers `checking_age` -> `astero_using_revised_max_yr_dt = true`
                // and `astero_revised_max_yr_dt = 100.0`, and saves a `dt > 0`
                // photo at model 100 for Track 3's `stop_is_requested` check.
                1 => {
                    bundle.job.set_initial_age = true;
                    bundle.job.initial_age = 1200.0;
                    bundle.job.set_initial_dt = true;
                    bundle.job.years_for_initial_dt = 100.0;
                    bundle.job.save_photo_number = 100;
                    bundle.job.save_photo_filename =
                        String::from("track1.photo");
                }
                // Track 2: abnormal `min_timestep_limit` before step 1 ->
                // 0 steps and NO `LOGS/history.data` written.
                2 => {
                    bundle.job.set_initial_dt = true;
                    bundle.job.years_for_initial_dt = 100.0;
                    bundle.controls.min_timestep_limit = 1.0e30;
                }
                // Track 3: `stop_is_requested` on `track1.photo` (model 100, `dt > 0`) ->
                // 0 steps WITH initial model row written via `terminate_normal_evolve_loop`.
                3 => {
                    bundle.job.load_saved_model = false;
                    bundle.job.misc.load_saved_photo = true;
                    bundle.job.misc.saved_photo_name =
                        String::from("track1.photo");
                    bundle.job.stop_if_this_file_exists =
                        String::from("inlist");
                }
                // Track 4: age far from `age_target`, so `checking_age` stays off
                // and verifies Track 1's `astero_revised_max_yr_dt` was reset.
                4 => {
                    bundle.job.set_initial_age = true;
                    bundle.job.initial_age = 0.0;
                    bundle.job.set_initial_dt = true;
                    bundle.job.years_for_initial_dt = 10.0;
                }
                _ => {}
            }
            Ok(())
        }

        fn set_constraint_value(
            &mut self,
            model: &StarModel,
            _ctrl: &AsteroSearchControls,
            name: &str,
        ) -> Result<f64, StarError> {
            spyres_star::star_get_history_output(model, name)
        }

        fn extras_finish_step(
            &mut self,
            _model: &mut StarModel,
        ) -> ExtrasDirective {
            ExtrasDirective::KeepGoing
        }
    }

    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let dir = std::env::temp_dir().join(format!(
        "spyres_astero_zero_step_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");

    let controls = StarControls {
        zbase: 0.02,
        calculate_brunt_n2: true,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut zams = load_zams_model(controls, StarJobControls::default())
        .expect("load zams");
    set_hydro_vars(&mut zams, false, true).expect("set_hydro_vars");
    spyres_star::io::report::set_phot_info(&mut zams);
    zams.model_number = 99;
    star_write_model(&zams, &dir.join("start.mod")).expect("write start");

    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 100\n\
           max_years_for_timestep = 1.0d3\n\
           calculate_brunt_n2 = .false.\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'fixed'\n\
           write_profiles_flag = .false.\n\
           history_interval = 1\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist");
    fs::write(
        dir.join("parameters.txt"),
        "sample mass dummy\n\
         1 2 3\n\
         1 1.0d0 0.0d0\n\
         2 1.0d0 0.0d0\n\
         3 1.0d0 0.0d0\n\
         4 1.0d0 0.0d0\n",
    )
    .expect("write parameters.txt");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'from_file'\n\
           filename_for_parameters = 'parameters.txt'\n\
           from_file_output_filename = 'from_file.txt'\n\
           param_name(1) = 'mass'\n\
           first_param(1) = 1.0d0\n\
           vary_param(1) = .true.\n\
           file_column_for_param(1) = 2\n\
           chi2_seismo_fraction = 0.0d0\n\
           min_age_limit = 0.0d0\n\
           lnuc_div_l_limit = 0.0d0\n\
           eval_chi2_at_target_age_only = .false.\n\
           age_target = 1500.0d0\n\
           num_smaller_steps_before_age_target = 5\n\
           dt_for_smaller_steps_before_age_target = 100.0d0\n\
           constraint_name(1) = 'Teff'\n\
           include_constraint_in_chi2_spectro(1) = .true.\n\
           constraint_target(1) = 5777.0d0\n\
           constraint_sigma(1) = 65.0d0\n\
         /\n",
    )
    .expect("write astero controls");

    let ctrl = parse_astero_search_controls(&dir).expect("parse astero");
    let logs = StarLogsOptions {
        output_root: Some(dir.as_path()),
        history_interval_override: Some(1),
        write_profiles_override: Some(false),
        ..StarLogsOptions::default()
    };
    let mut hooks = ZeroStepTestHooks { track: 0 };
    let rep = run_star_astero_with_case_hooks(
        &dir,
        "inlist",
        None,
        &ctrl,
        logs,
        InlistLoadOptions::default(),
        Some(&mut hooks),
    )
    .expect("four-track zero-step search");

    assert_eq!(rep.track_stages.len(), 4);
    assert_eq!(rep.track_stages[0].steps_taken, 1);
    assert_eq!(rep.track_stages[1].steps_taken, 0);
    assert_eq!(rep.track_stages[2].steps_taken, 0);
    assert_eq!(rep.track_stages[3].steps_taken, 1);

    // Track 1's checking-age state does NOT leak into Track 4.
    let final_sh = &rep.last_model.as_ref().expect("last model").aux.step_hist;
    assert!(!final_sh.astero_using_revised_max_yr_dt);
    assert_eq!(final_sh.astero_revised_max_yr_dt, 0.0);

    // Track 2 wrote no history and left NO gap between 0001 and 0002;
    // Track 3 (`max_age` at step 0, 0 steps) wrote model 0 -> sample_0002;
    // Track 4 -> sample_0003.
    let tracks_dir = dir.join("tracks");
    assert!(tracks_dir.join("sample_0001_history.data").is_file());
    assert!(tracks_dir.join("sample_0002_history.data").is_file());
    assert!(tracks_dir.join("sample_0003_history.data").is_file());
    assert!(!tracks_dir.join("sample_0004_history.data").exists());

    let t2_hist =
        fs::read_to_string(tracks_dir.join("sample_0002_history.data"))
            .expect("read max_age 0-step history");
    let data_rows: Vec<&str> = t2_hist.lines().skip(6).collect();
    assert_eq!(data_rows.len(), 1, "model-0 row only:\n{t2_hist}");

    fs::remove_dir_all(&dir).expect("cleanup");
}
