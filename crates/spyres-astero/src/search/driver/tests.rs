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
    m2.override_job_with("test", "test setup", |ctl_mut| {
        state.apply_to_job(ctl_mut);
    })
    .unwrap();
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
        save_search_tracks: true,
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

    // Default (`save_search_tracks = false`) writes `LOGS/history.data`
    // without creating `tracks/` (`#2107`).
    let no_tracks_dir = dir.join("out_default");
    let default_logs = StarLogsOptions {
        output_root: Some(no_tracks_dir.as_path()),
        history_interval_override: Some(1),
        write_profiles_override: Some(false),
        ..StarLogsOptions::default()
    };
    assert!(!default_logs.save_search_tracks);
    let mut default_hooks = ZeroStepTestHooks { track: 0 };
    let default_rep = run_star_astero_with_case_hooks(
        &dir,
        "inlist",
        None,
        &ctrl,
        default_logs,
        InlistLoadOptions::default(),
        Some(&mut default_hooks),
    )
    .expect("default no-tracks search");
    assert_eq!(default_rep.track_stages.len(), 4);
    assert!(no_tracks_dir.join("LOGS").join("history.data").is_file());
    assert!(!no_tracks_dir.join("tracks").exists());

    fs::remove_dir_all(&dir).expect("cleanup");
}

struct ScopedTempTestDir(std::path::PathBuf);

impl ScopedTempTestDir {
    fn new(prefix: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(1);
        let dir = std::env::temp_dir().join(format!(
            "spyres_astero_{prefix}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for ScopedTempTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_zams_start_model(
    dir: &std::path::Path,
    model_number: usize,
) -> StarModel {
    use spyres_star::controls::{AtmOption, AtmTTauOpacity, AtmTTauRelation};
    use spyres_star::state::star_lib::star_write_model;
    use spyres_star::{load_zams_model, set_hydro_vars};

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
    zams.model_number = model_number;
    star_write_model(&zams, &dir.join("start.mod")).expect("write start.mod");
    zams
}

#[test]
fn persistent_star_state_preserves_photo_restored_revised_max_yr_dt() {
    use spyres_star::io::photo_mesa_build::MesaPhotoContext;

    let job = StarJobControls::default();
    let mut state = PersistentStarState::from_job(&job);

    let mut m1 =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    m1.aux.step_hist.astero_using_revised_max_yr_dt = true;
    m1.aux.step_hist.astero_revised_max_yr_dt = 0.25;
    m1.aux.step_hist.result_reason = ResultReason::Normal;
    state.update_after_track(&m1, &dummy_stage("max_age", true));

    // Photo/restart loads populate `model.aux.restart_photo`; `apply_after_init`
    // must keep the photo-restored revised timestep limit instead of resetting.
    let mut m_photo =
        StarModel::new(4, vec![1], job.clone(), StarControls::default());
    m_photo.aux.restart_photo = Some(MesaPhotoContext::default());
    m_photo.aux.step_hist.astero_using_revised_max_yr_dt = true;
    m_photo.aux.step_hist.astero_revised_max_yr_dt = 42.5;
    state.apply_after_init(&mut m_photo);
    assert!(m_photo.aux.step_hist.astero_using_revised_max_yr_dt);
    assert_eq!(m_photo.aux.step_hist.astero_revised_max_yr_dt, 42.5);

    // Non-photo Track 2+ (`restart_photo == None`) resets cleanly to (false, 0).
    let mut m_fresh = StarModel::new(4, vec![1], job, StarControls::default());
    m_fresh.aux.step_hist.astero_using_revised_max_yr_dt = true;
    m_fresh.aux.step_hist.astero_revised_max_yr_dt = 42.5;
    state.apply_after_init(&mut m_fresh);
    assert!(!m_fresh.aux.step_hist.astero_using_revised_max_yr_dt);
    assert_eq!(m_fresh.aux.step_hist.astero_revised_max_yr_dt, 0.0);
}

#[test]
fn init_obs_data_startup_fails_loudly_on_kjeldsen_without_delta_nu_or_orders() {
    use std::fs;

    use super::run_star_astero_with_case_hooks;
    use crate::inlist::parser::parse_astero_search_controls;
    use spyres_star::controls::StarError;
    use spyres_star::inlist::parser::InlistLoadOptions;
    use spyres_star::inlist::runner::StarLogsOptions;

    let tmp = ScopedTempTestDir::new("kjeldsen_fail");
    let dir = tmp.path();
    write_zams_start_model(dir, 99);
    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 100\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'use_first_values'\n\
           correction_scheme = 'kjeldsen'\n\
           delta_nu = -1.0d0\n\
           nl(0) = 3\n\
           freq_target(0,1) = 1900.0d0\n\
           freq_target(0,2) = 2035.0d0\n\
           freq_target(0,3) = 2170.0d0\n\
           freq_sigma(0,1:3) = 1.0d0\n\
         /\n",
    )
    .expect("write astero controls");

    let ctrl = parse_astero_search_controls(dir).expect("parse astero");
    if std::env::var("SPYRES_CHILD_INIT_OBS_STDOUT").as_deref() == Ok("1") {
        let _ = run_star_astero_with_case_hooks(
            dir,
            "inlist",
            None,
            &ctrl,
            StarLogsOptions::default(),
            InlistLoadOptions::default(),
            None,
        )
        .expect_err("child must fail");
        return;
    }

    let err = run_star_astero_with_case_hooks(
        dir,
        "inlist",
        None,
        &ctrl,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        None,
    )
    .expect_err("kjeldsen without l0_n_obs or delta_nu must fail loudly");
    assert!(
        matches!(
            err,
            StarError::InvalidInput(ref msg)
                if msg.contains("must supply value for delta_nu")
        ),
        "unexpected error: {err:?}"
    );

    let out = std::process::Command::new(
        std::env::current_exe().expect("current test exe"),
    )
    .env("SPYRES_CHILD_INIT_OBS_STDOUT", "1")
    .args([
        "--exact",
        "search::driver::tests::init_obs_data_startup_fails_loudly_on_kjeldsen_without_delta_nu_or_orders",
        "--nocapture",
    ])
    .output()
    .expect("spawn child stdout check");
    assert!(
        out.status.success(),
        "child test exited with {:?}",
        out.status
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let pos_msg = stdout
        .find("\n must supply value for delta_nu\n")
        .or_else(|| {
            stdout
                .starts_with(" must supply value for delta_nu\n")
                .then_some(0)
        })
        .expect("stdout must contain ' must supply value for delta_nu'");
    let pos_wrap = stdout
        .find("\n failed in init_obs_data\n")
        .expect("stdout must contain ' failed in init_obs_data'");
    assert!(
        pos_msg < pos_wrap,
        "expected helper message before wrapper:\n{stdout}"
    );
}

#[test]
fn init_obs_controls_unconditionally_copies_bundle_solar_constants() {
    use std::fs;

    use super::init_obs_controls_for_bundle;
    use crate::inlist::controls::AsteroSearchControls;
    use spyres_star::inlist::parser::InlistBundle;

    let tmp = ScopedTempTestDir::new("init_obs_solar_uncond");
    let dir = tmp.path();
    fs::write(
        dir.join("inlist"),
        "&star_job\n\
         /\n\
         &controls\n\
           nu_max_sun = 0.0d0\n\
           delta_nu_sun = -1.0d0\n\
         /\n",
    )
    .expect("write nonpos solar inlist");
    let bundle_nonpos = InlistBundle::from_file_in_case_dir(dir, "inlist")
        .expect("parse nonpos solar bundle");
    let mut ctrl = spyres_schema::provenance::FrozenControls::freeze_default(
        AsteroSearchControls {
            solar_nu_max: 3090.0,
            solar_delta_nu: 135.1,
            ..AsteroSearchControls::default()
        },
        "stage_1",
    );
    init_obs_controls_for_bundle(&bundle_nonpos, &mut ctrl)
        .expect("nl(0)=0 succeeds regardless of nonpositive solar constants");
    assert_eq!(ctrl.solar_nu_max, 0.0);
    assert_eq!(ctrl.solar_delta_nu, -1.0);

    fs::write(
        dir.join("inlist"),
        "&star_job\n\
         /\n\
         &controls\n\
           nu_max_sun = 2550.0d0\n\
           delta_nu_sun = 118.0d0\n\
         /\n",
    )
    .expect("write custom solar inlist");
    let bundle_custom = InlistBundle::from_file_in_case_dir(dir, "inlist")
        .expect("parse custom solar bundle");
    init_obs_controls_for_bundle(&bundle_custom, &mut ctrl)
        .expect("nl(0)=0 succeeds for custom solar constants");
    assert_eq!(ctrl.solar_nu_max, 2550.0);
    assert_eq!(ctrl.solar_delta_nu, 118.0);
}

#[test]
fn init_obs_data_startup_wiring_wls_history_chi2_kjeldsen_and_save_controls() {
    use std::fs;

    use super::run_star_astero_with_case_hooks;
    use crate::eval::surface_corr::{
        estimate_l0_n_obs_with_numax,
        eval_kjeldsen_corr_with_solar_and_all_obs, init_obs_data,
    };
    use crate::inlist::controls::AsteroSearchControls;
    use crate::inlist::parser::parse_astero_search_controls;
    use crate::pulse::adipls_support::AsteroAdipls;
    use spyres_star::inlist::parser::InlistLoadOptions;
    use spyres_star::inlist::runner::StarLogsOptions;
    use spyres_star::io::log_reader::read_mesa_log_file;

    // 1. WLS delta_nu & delta_nu_sigma + save_controls ordering + history/chi2.
    let tmp = ScopedTempTestDir::new("init_obs_wls");
    let dir = tmp.path();
    fs::write(
        dir.join("adipls.c.pruned.in"),
        "\
2  'amdl.mesa'
9  'ttt.adipls.prt'
11 'agsm.mesa'
15 'ttt.adipls.ssm'
16 'ttt.adipls.fsm'
-1 ''
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.99,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
",
    )
    .expect("write adipls.c.pruned.in");
    let zams = write_zams_start_model(dir, 99);
    let base_ctrl = AsteroSearchControls {
        oscillation_code: String::from("adipls"),
        add_atmosphere: false,
        add_center_point: true,
        keep_surface_point: false,
        do_redistribute_mesh: false,
        ..AsteroSearchControls::default()
    };
    AsteroAdipls::begin_run(dir);
    let mut adipls = AsteroAdipls::init(dir, &base_ctrl).expect("adipls init");
    let raw_l0 = adipls
        .get_one_el_info(&zams, 0, 1500.0, 4000.0, 120, 135.0, true)
        .expect("l=0 modes");
    assert!(raw_l0.len() >= 5, "expected at least 5 radial modes");
    let obs_modes = &raw_l0[1..5];

    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 101\n\
           max_years_for_timestep = 1.0d2\n\
           calculate_brunt_n2 = .true.\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'fixed'\n\
           write_profiles_flag = .false.\n\
           history_interval = 1\n\
           nu_max_sun = 2400.0d0\n\
           delta_nu_sun = 115.0d0\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist");
    let write_astero_nml = |extra_lines: &str| {
        format!(
            "&astero_search_controls\n\
               search_type = 'use_first_values'\n\
               oscillation_code = 'adipls'\n\
               eval_chi2_at_target_age_only = .false.\n\
               min_age_limit = 0.0d0\n\
               lnuc_div_l_limit = 0.0d0\n\
               chi2_spectroscopic_limit = 1.0d9\n\
               chi2_delta_nu_limit = 1.0d9\n\
               chi2_radial_limit = 1.0d9\n\
               chi2_seismo_fraction = 1.0d0\n\
               chi2_seismo_delta_nu_fraction = 1.0d0\n\
               chi2_seismo_r_010_fraction = 0.0d0\n\
               chi2_seismo_r_02_fraction = 0.0d0\n\
               include_age_in_chi2_spectro = .true.\n\
               age_target = 100.0d0\n\
               age_sigma = 1.0d6\n\
               num_smaller_steps_before_age_target = 1\n\
               dt_for_smaller_steps_before_age_target = 100.0d0\n\
               add_atmosphere = .false.\n\
               add_center_point = .true.\n\
               keep_surface_point = .false.\n\
               do_redistribute_mesh = .false.\n\
               iscan_factor(0) = 50.0d0\n\
               nl(0) = 4\n\
               freq_target(0,1) = {f0:.12e}\n\
               freq_target(0,2) = {f1:.12e}\n\
               freq_target(0,3) = {f2:.12e}\n\
               freq_target(0,4) = {f3:.12e}\n\
               freq_sigma(0,1) = 1.0d0\n\
               freq_sigma(0,2) = 2.0d0\n\
               freq_sigma(0,3) = 2.0d0\n\
               freq_sigma(0,4) = 1.0d0\n\
               {extra_lines}\n\
             /\n",
            f0 = obs_modes[0].cyclic_freq,
            f1 = obs_modes[1].cyclic_freq,
            f2 = obs_modes[2].cyclic_freq,
            f3 = obs_modes[3].cyclic_freq,
        )
    };
    let nml_wls = write_astero_nml(&format!(
        "delta_nu = -1.0d0\n\
         delta_nu_sigma = -1.0d0\n\
         l0_n_obs(1) = {n0}\n\
         l0_n_obs(2) = {n1}\n\
         l0_n_obs(3) = {n2}\n\
         l0_n_obs(4) = {n3}\n\
         correction_scheme = 'none'\n\
         save_controls = .true.\n\
         save_controls_filename = 'saved_astero.txt'",
        n0 = obs_modes[0].order,
        n1 = obs_modes[1].order,
        n2 = obs_modes[2].order,
        n3 = obs_modes[3].order,
    ));
    fs::write(dir.join("inlist_astero_search_controls"), &nml_wls)
        .expect("write astero controls wls");

    let ctrl_wls = parse_astero_search_controls(dir).expect("parse wls");
    let expected_wls = init_obs_data(&ctrl_wls).expect("expected wls");
    assert!(expected_wls.delta_nu > 0.0);
    assert!(expected_wls.delta_nu_sigma > 0.0);

    let logs = StarLogsOptions {
        output_root: Some(dir),
        history_interval_override: Some(1),
        write_profiles_override: Some(false),
        ..StarLogsOptions::default()
    };
    let rep_wls = run_star_astero_with_case_hooks(
        dir,
        "inlist",
        None,
        &ctrl_wls,
        logs,
        InlistLoadOptions::default(),
        None,
    )
    .expect("run wls search");
    // `save_controls` dumps input namelist BEFORE `init_obs_data` mutates `delta_nu`.
    let saved_txt = fs::read_to_string(dir.join("saved_astero.txt"))
        .expect("saved_astero.txt");
    assert!(saved_txt.contains("delta_nu = -1"));
    assert!(saved_txt.contains("delta_nu_sigma = -1"));

    let hist = read_mesa_log_file(&dir.join("LOGS/history.data"))
        .expect("read LOGS/history.data");
    let hist_dnu = hist
        .column("delta_nu")
        .and_then(|v| v.last().copied())
        .expect("delta_nu history col");
    assert!(
        (hist_dnu - expected_wls.delta_nu).abs() <= 1.0e-10,
        "history delta_nu={hist_dnu} vs init_obs_data={}",
        expected_wls.delta_nu
    );

    assert_eq!(
        rep_wls.samples.len(),
        1,
        "expected 1 accepted sample, last_termination={:?}, stages={:?}",
        rep_wls.last_termination,
        rep_wls.track_stages
    );
    let s_wls = &rep_wls.samples[0];
    let expected_chi2_dnu = spyres_math::pow2(
        (expected_wls.delta_nu - s_wls.delta_nu_uhz)
            / expected_wls.delta_nu_sigma,
    );
    assert!(
        (s_wls.chi2 - expected_chi2_dnu).abs() <= 1.0e-10,
        "sample chi2={} vs expected chi2_delta_nu={expected_chi2_dnu}",
        s_wls.chi2
    );

    // 2. Kjeldsen startup `l0_n_obs` estimation uses bundle `nu_max_sun` / `delta_nu_sun`.
    let raw_dnu = 135.0_f64;
    let nu_max_obs = 2600.0_f64;
    let nml_kj = write_astero_nml(&format!(
        "delta_nu = {raw_dnu:.12e}\n\
         delta_nu_sigma = 2.0d0\n\
         nu_max = {nu_max_obs:.12e}\n\
         correction_scheme = 'kjeldsen'\n\
         correction_factor = 1.0d0\n\
         correction_b = 4.25d0\n\
         surf_coef1_name = 'a_div_r'\n\
         surf_coef2_name = 'correction_r'",
    ));
    fs::write(dir.join("inlist_astero_search_controls"), &nml_kj)
        .expect("write astero controls kjeldsen");
    let ctrl_kj = parse_astero_search_controls(dir).expect("parse kjeldsen");
    assert!(ctrl_kj.l0_n_obs.first().copied().unwrap_or(-1.0) <= 0.0);

    let rep_kj = run_star_astero_with_case_hooks(
        dir,
        "inlist",
        None,
        &ctrl_kj,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        None,
    )
    .expect("run kjeldsen search");
    assert_eq!(rep_kj.samples.len(), 1, "expected 1 kjeldsen sample");
    let s_kj = &rep_kj.samples[0];
    let est_orders_bundle = estimate_l0_n_obs_with_numax(
        &ctrl_kj.freq_target[0],
        raw_dnu,
        nu_max_obs,
        115.0,
        2400.0,
    );
    let est_orders_default = estimate_l0_n_obs_with_numax(
        &ctrl_kj.freq_target[0],
        raw_dnu,
        nu_max_obs,
        ctrl_kj.solar_delta_nu,
        ctrl_kj.solar_nu_max,
    );
    assert_ne!(
        est_orders_bundle, est_orders_default,
        "fixture solar constants should yield distinct radial orders"
    );
    let (_, _, expected_adr, expected_cr) =
        eval_kjeldsen_corr_with_solar_and_all_obs(
            &ctrl_kj.freq_target[0],
            &s_kj.model_freqs[0],
            &s_kj.model_inertias[0],
            &est_orders_bundle,
            raw_dnu,
            &ctrl_kj.freq_target[0],
            &s_kj.model_freqs[0],
            &s_kj.model_inertias[0],
            nu_max_obs,
            4.25,
            1.0,
            115.0,
            2400.0,
        )
        .expect("expected kjeldsen");
    assert!((s_kj.a_div_r - expected_adr).abs() <= 1.0e-12);
    assert!((s_kj.correction_r - expected_cr).abs() <= 1.0e-12);

    // 3. Kjeldsen does not fall back to model `nu_max_uhz` when `ctrl.nu_max <= 0`.
    let mut ctrl_no_numax = ctrl_kj.clone();
    ctrl_no_numax.nu_max = -1.0;
    ctrl_no_numax.l0_n_obs = est_orders_bundle;
    let s_no_numax = crate::eval::sample::eval_model_astero_sample(
        rep_kj.last_model.as_ref().expect("last model"),
        &ctrl_no_numax,
        &[0.0; crate::inlist::controls::MAX_CONSTRAINTS],
        ctrl_no_numax.first_params(),
        1,
        dir,
    )
    .expect("eval sample with unset nu_max");
    assert_eq!(s_no_numax.a_div_r, -1.0);
    assert_eq!(s_no_numax.correction_r, -1.0);
    assert!(s_no_numax.model_freqs_corr[0].iter().all(|v| v.is_nan()));
}

#[test]
fn photo_and_restart_preserve_revised_max_yr_dt_and_only_track1_restarts() {
    use std::fs;

    use super::{run_star_astero_with_case_hooks, AsteroCaseHooks};
    use crate::inlist::controls::AsteroSearchControls;
    use crate::inlist::parser::parse_astero_search_controls;
    use spyres_star::controls::StarError;
    use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
    use spyres_star::inlist::runner::{ExtrasDirective, StarLogsOptions};

    struct Track2ResetHooks {
        track: usize,
        track1_checked: bool,
    }
    impl AsteroCaseHooks for Track2ResetHooks {
        fn set_param(
            &mut self,
            bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            self.track += 1;
            if self.track == 2 {
                bundle.job.set_initial_age = true;
                bundle.job.initial_age = 0.0;
                bundle.job.set_initial_dt = true;
                bundle.job.years_for_initial_dt = 10.0;
                bundle.controls.max_model_number = Some(100);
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
            model: &mut StarModel,
        ) -> ExtrasDirective {
            if self.track == 1 && model.model_number == 101 {
                // If `extras` lost `(true, 150.0)` at init, `checking_age`
                // (`age_target=1650`, remaining <= 5000) would overwrite
                // `astero_revised_max_yr_dt = remaining` instead of holding 150.
                assert!(model.star_age <= 1300.0 + 1.0e-12);
                assert!(model.aux.step_hist.astero_using_revised_max_yr_dt);
                assert!(
                    (model.aux.step_hist.astero_revised_max_yr_dt - 150.0)
                        .abs()
                        <= 1.0e-12
                );
                assert!(
                    (model.controls.max_years_for_timestep - 150.0).abs()
                        <= 1.0e-12
                );
                self.track1_checked = true;
            }
            ExtrasDirective::KeepGoing
        }
    }

    struct NoopPhotoHooks;
    impl AsteroCaseHooks for NoopPhotoHooks {
        fn set_param(
            &mut self,
            _bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            _val: f64,
        ) -> Result<(), StarError> {
            Ok(())
        }

        fn set_constraint_value(
            &mut self,
            _model: &StarModel,
            _ctrl: &AsteroSearchControls,
            _name: &str,
        ) -> Result<f64, StarError> {
            Ok(0.0)
        }
    }

    let tmp = ScopedTempTestDir::new("photo_restart_dt");
    let dir = tmp.path();
    write_zams_start_model(dir, 99);

    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
           set_initial_age = .true.\n\
           initial_age = 1050.0d0\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 100.0d0\n\
           save_photo_number = 100\n\
           save_photo_filename = 'saved_chk.photo'\n\
           save_photo_when_terminate = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 101\n\
           max_years_for_timestep = 1.0d3\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'fixed'\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write prep inlist");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'use_first_values'\n\
           chi2_seismo_fraction = 0.0d0\n\
           min_age_limit = 0.0d0\n\
           lnuc_div_l_limit = 0.0d0\n\
           eval_chi2_at_target_age_only = .false.\n\
           include_age_in_chi2_spectro = .true.\n\
           age_target = 1300.0d0\n\
           age_sigma = 100.0d0\n\
           num_smaller_steps_before_age_target = 5\n\
           dt_for_smaller_steps_before_age_target = 100.0d0\n\
         /\n",
    )
    .expect("write prep astero");

    let prep_ctrl = parse_astero_search_controls(dir).expect("parse prep");
    let prep_rep = run_star_astero_with_case_hooks(
        dir,
        "inlist",
        None,
        &prep_ctrl,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        None,
    )
    .expect("prep run saves checking-age photo");
    let prep_model = prep_rep.last_model.as_ref().expect("prep model");
    assert_eq!(prep_model.model_number, 101);
    assert!(prep_model.aux.step_hist.astero_using_revised_max_yr_dt);
    assert!(
        (prep_model.aux.step_hist.astero_revised_max_yr_dt - 150.0).abs()
            <= 1.0e-12
    );

    // Stage `restart_photo` alongside `start.mod` and test a 2-track `from_file`
    // search: Track 1 restarts from `restart_photo` preserving `(true, 150.0)`,
    // while Track 2 ignores `restart_photo` and starts fresh at age 10.
    fs::copy(dir.join("saved_chk.photo"), dir.join("restart_photo"))
        .expect("stage restart_photo");
    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 102\n\
           max_years_for_timestep = 5.0d3\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'fixed'\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write restart inlist");
    fs::write(
        dir.join("parameters.txt"),
        "sample mass dummy\n1 2 3\n1 1.0d0 0.0d0\n2 1.0d0 0.0d0\n",
    )
    .expect("write parameters.txt");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'from_file'\n\
           filename_for_parameters = 'parameters.txt'\n\
           param_name(1) = 'mass'\n\
           first_param(1) = 1.0d0\n\
           vary_param(1) = .true.\n\
           file_column_for_param(1) = 2\n\
           chi2_seismo_fraction = 0.0d0\n\
           min_age_limit = 0.0d0\n\
           lnuc_div_l_limit = 0.0d0\n\
           eval_chi2_at_target_age_only = .false.\n\
           include_age_in_chi2_spectro = .true.\n\
           age_target = 1650.0d0\n\
           age_sigma = 100.0d0\n\
           num_smaller_steps_before_age_target = 1\n\
           dt_for_smaller_steps_before_age_target = 25.0d0\n\
         /\n",
    )
    .expect("write restart astero");

    let restart_ctrl =
        parse_astero_search_controls(dir).expect("parse restart");
    let mut hooks = Track2ResetHooks {
        track: 0,
        track1_checked: false,
    };
    let rep_restart = run_star_astero_with_case_hooks(
        dir,
        "inlist",
        None,
        &restart_ctrl,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        Some(&mut hooks),
    )
    .expect("2-track restart search");
    assert!(hooks.track1_checked);
    assert_eq!(rep_restart.track_stages.len(), 2);
    assert_eq!(rep_restart.track_stages[0].steps_taken, 2);
    assert_eq!(rep_restart.track_stages[1].steps_taken, 1);
    let t2_model = rep_restart.last_model.as_ref().expect("track 2 model");
    assert_eq!(t2_model.model_number, 100);
    assert!((t2_model.star_age - 10.0).abs() <= 1.0e-12);
    assert!(!t2_model.aux.step_hist.astero_using_revised_max_yr_dt);
    assert_eq!(t2_model.aux.step_hist.astero_revised_max_yr_dt, 0.0);

    // Explicit `load_saved_photo` without `restart_photo` also preserves
    // `(true, 150.0)` and `max_years_for_timestep = 150.0` through step 101.
    fs::remove_file(dir.join("restart_photo")).expect("remove restart_photo");
    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .false.\n\
           load_saved_photo = .true.\n\
           saved_photo_name = 'saved_chk.photo'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 102\n\
           max_years_for_timestep = 5.0d3\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'fixed'\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write load_saved_photo inlist");
    let mut photo_ctrl = restart_ctrl.clone();
    photo_ctrl.search_type = String::from("use_first_values");
    let mut photo_hooks = NoopPhotoHooks;
    let rep_photo = run_star_astero_with_case_hooks(
        dir,
        "inlist",
        None,
        &photo_ctrl,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        Some(&mut photo_hooks),
    )
    .expect("load_saved_photo run");
    let photo_end = rep_photo.last_model.as_ref().expect("photo end model");
    assert_eq!(photo_end.model_number, 102);
    assert!(photo_end.star_age <= 1450.0 + 1.0e-12);
    assert!(photo_end.aux.step_hist.astero_using_revised_max_yr_dt);
    assert!(
        (photo_end.aux.step_hist.astero_revised_max_yr_dt - 150.0).abs()
            <= 1.0e-12
    );
    assert!(
        (photo_end.controls.max_years_for_timestep - 150.0).abs() <= 1.0e-12
    );
}

#[test]
fn bobyqa_search_evaluates_tracks_and_writes_results_table() {
    use std::fs;

    use super::{run_star_astero_with_case_hooks, AsteroCaseHooks};
    use crate::inlist::controls::AsteroSearchControls;
    use crate::inlist::parser::parse_astero_search_controls;
    use spyres_star::controls::StarError;
    use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
    use spyres_star::inlist::runner::StarLogsOptions;

    struct BobyqaAlphaHooks;
    impl AsteroCaseHooks for BobyqaAlphaHooks {
        fn set_param(
            &mut self,
            bundle: &mut InlistBundle,
            _ctrl: &AsteroSearchControls,
            _name: &str,
            val: f64,
        ) -> Result<(), StarError> {
            bundle.controls.mixing_length_alpha = val;
            Ok(())
        }

        fn set_constraint_value(
            &mut self,
            model: &StarModel,
            _ctrl: &AsteroSearchControls,
            _name: &str,
        ) -> Result<f64, StarError> {
            Ok(model.controls.mixing_length_alpha)
        }
    }

    let tmp = ScopedTempTestDir::new("bobyqa_search");
    let dir = tmp.path();
    write_zams_start_model(dir, 99);
    fs::write(
        dir.join("inlist"),
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'start.mod'\n\
           pgstar_flag = .false.\n\
         /\n\
         &controls\n\
           max_model_number = 101\n\
           max_years_for_timestep = 1.0d3\n\
           atm_option = 'T_tau'\n\
           atm_T_tau_relation = 'Eddington'\n\
           atm_T_tau_opacity = 'fixed'\n\
           write_profiles_flag = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n",
    )
    .expect("write inlist");
    fs::write(
        dir.join("inlist_astero_search_controls"),
        "&astero_search_controls\n\
           search_type = 'bobyqa'\n\
           param_name(1) = 'alpha'\n\
           vary_param(1) = .true.\n\
           first_param(1) = 1.92d0\n\
           min_param(1) = 1.80d0\n\
           max_param(1) = 2.10d0\n\
           constraint_name(1) = 'alpha_obs'\n\
           constraint_target(1) = 1.95d0\n\
           constraint_sigma(1) = 0.1d0\n\
           include_constraint_in_chi2_spectro(1) = .true.\n\
           chi2_seismo_fraction = 0.0d0\n\
           min_age_limit = -1.0d0\n\
           Lnuc_div_L_limit = -1.0d0\n\
         /\n",
    )
    .expect("write astero controls");

    let mut ctrl = parse_astero_search_controls(dir).expect("parse bobyqa");
    ctrl.bobyqa_max_fcn_calls = 3;
    let mut hooks = BobyqaAlphaHooks;
    let rep = run_star_astero_with_case_hooks(
        dir,
        "inlist",
        None,
        &ctrl,
        StarLogsOptions::default(),
        InlistLoadOptions::default(),
        Some(&mut hooks),
    )
    .expect("bobyqa search succeeds");
    assert_eq!(rep.search_type, "bobyqa");
    assert!(rep.samples.len() >= 3);
    assert!(rep.best_chi2.is_finite());
    assert!(dir
        .join(&ctrl.astero_results_directory)
        .join(&ctrl.bobyqa_output_filename)
        .is_file());
}
