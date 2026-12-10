// SPDX-License-Identifier: GPL-3.0-or-later
//! Core solver step, relax, cadence, and retry unit tests.

use crate::*;
use spyres_const::SECYER;

#[test]
#[ignore = "10-yr step on a coarse (d_log10_P = 0.15) pre-MS model ends singular with the upstream pre-MS builder; setup not run in MESA; tracked in #154"]
fn test_solve_henyey_step_converges_on_perturbed_model() {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        solver_max_tries_before_reject: 25,
        ..StarControls::default()
    };
    let job = StarJobControls {
        create_pre_ms_model: true,
        pre_ms_d_log10_p: 0.15,
        ..StarJobControls::default()
    };
    let mut model = build_pre_ms_model(controls, job).expect("build pre-MS");
    model.dt = 10.0 * SECYER;
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);

    let mut model_thomas = model.clone();
    let report_bcyclic =
        solve_henyey_step(&mut model, false, true).expect("solve bcyclic");
    assert!(
        report_bcyclic.converged,
        "expected bcyclic convergence, got {report_bcyclic:?}"
    );
    let (tol_rn, _, _, _) = crate::solver::henyey::active_solver_tolerances(
        &model,
        report_bcyclic.iterations,
    );
    assert!(report_bcyclic.residual_norm <= tol_rn);

    let report_thomas = solve_henyey_step(&mut model_thomas, false, false)
        .expect("solve thomas");
    assert!(
        report_thomas.converged,
        "expected thomas convergence, got {report_thomas:?}"
    );
    for k in 0..model.nz {
        let diff_d = (model.lnd[k] - model_thomas.lnd[k]).abs();
        assert!(
            diff_d <= 1.0e-6,
            "bcyclic vs thomas lnd mismatch at zone {k}: diff={diff_d}"
        );
        let diff_t = (model.ln_t[k] - model_thomas.ln_t[k]).abs();
        assert!(
            diff_t <= 1.0e-6,
            "bcyclic vs thomas ln_t mismatch at zone {k}: diff={diff_t}"
        );
    }

    model.save_start_values().expect("save_start_values");

    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);
    let report_chem =
        solve_henyey_step(&mut model, true, true).expect("solve coupled");
    assert!(
        report_chem.converged,
        "expected coupled hydro+chem convergence, got {report_chem:?}"
    );
}

#[test]
fn test_verify_photo_restart_parity_succeeds_after_max_age_termination() {
    use crate::inlist::runner::{
        verify_photo_restart_parity, DefaultStarExtras,
    };

    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        okay_to_remesh: false,
        ..StarControls::default()
    };
    let mut base = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut base, false, false).expect("init hydro");
    star_evolve_step(&mut base, false, false, true).expect("step 1");
    assert!(base.star_age > 0.0);

    // 1. Model sitting at `max_age` with `dt_next = 0.0` (clipped by
    // `pick_next_timestep`): direct `star_evolve_step` returns `Terminated`,
    // while `verify_photo_restart_parity` clears age caps on its clones.
    let mut at_max_age = base.clone();
    at_max_age.controls.max_age = at_max_age.star_age;
    at_max_age.dt_next = 0.0;
    let mut direct = at_max_age.clone();
    let direct_err = star_evolve_step(&mut direct, false, false, true)
        .expect_err("direct step at max_age must terminate");
    assert!(
        matches!(
            direct_err,
            StarError::Terminated { ref reason, .. } if reason == "max_age"
        ),
        "unexpected direct error at max_age: {direct_err:?}"
    );
    let (c1, c2) =
        verify_photo_restart_parity(&at_max_age, 1, &DefaultStarExtras)
            .expect("photo restart parity must succeed at max_age");
    assert_eq!(c1, c2);
    assert_eq!(at_max_age.controls.max_age, at_max_age.star_age);

    // 2. Model sitting at `max_age_in_days` with positive `dt_next` (clipped
    // in `prepare_for_new_step`).
    let mut at_max_days = base.clone();
    at_max_days.controls.ts_stop.max_age_in_days =
        at_max_days.time_sec / spyres_const::SECDAY;
    let (d1, d2) =
        verify_photo_restart_parity(&at_max_days, 1, &DefaultStarExtras)
            .expect("photo restart parity must succeed at max_age_in_days");
    assert_eq!(d1, d2);

    // 3. Model sitting at `max_age_in_seconds`.
    let mut at_max_secs = base;
    at_max_secs.controls.max_age_in_seconds = Some(at_max_secs.time_sec);
    let (s1, s2) =
        verify_photo_restart_parity(&at_max_secs, 1, &DefaultStarExtras)
            .expect("photo restart parity must succeed at max_age_in_seconds");
    assert_eq!(s1, s2);
}

/// `set_vars_if_needed` at the end of `prepare_for_new_step`
/// (`star/private/evolve.f90:1891`) recomputes `rho = exp(lnd)` after the
/// `use_xh_to_set_rho_to_dm_div_dV` reset has changed `lnd` only, so
/// `update_radius` reads the reset density; with `need_to_setvars = false`
/// it does nothing; `have_new_generation` is restored.
#[test]
fn test_set_vars_for_new_step_refreshes_rho_after_lnd_reset_and_respects_flag()
{
    let controls = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    let nz = model.nz;
    // Simulate the reset: change lnd without touching rho.
    for k in 0..nz {
        model.lnd[k] += 1.0e-6;
    }
    model.pack_xh();
    let stale = model.rho.clone();
    model.aux.mixing.have_new_generation = true;

    model.aux.need_to_setvars = false;
    crate::evolve::support::set_vars_for_new_step(&mut model).expect("skip");
    assert_eq!(model.rho, stale);

    model.aux.need_to_setvars = true;
    crate::evolve::support::set_vars_for_new_step(&mut model)
        .expect("set_vars");
    for k in 0..nz {
        assert_eq!(
            model.rho[k].to_bits(),
            spyres_math::exp(model.lnd[k]).to_bits(),
            "rho(k={}) must be exp(lnd)",
            k + 1
        );
    }
    assert!(model.aux.mixing.have_new_generation);
}

struct ExitAtRelaxHook {
    exit_in_check_at_step: Option<usize>,
    exit_in_finish_at_step: Option<usize>,
    steps_seen: usize,
}

impl crate::init::relax_driver::RelaxHooks for ExitAtRelaxHook {
    fn before_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        crate::init::relax_driver::setup_before_relax(model);
        model.controls.ts_stop.max_timestep = 10.0 * SECYER;
        model.controls.max_years_for_timestep = 10.0;
        model.dt_next = 10.0 * SECYER;
        Ok(())
    }

    fn check_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<crate::init::relax_driver::RelaxHookResult, StarError> {
        self.steps_seen += 1;
        if self.exit_in_check_at_step == Some(self.steps_seen) {
            Ok(crate::init::relax_driver::RelaxHookResult::Terminate(
                String::from(crate::init::relax_driver::RELAX_FINISHED_OKAY),
            ))
        } else {
            Ok(crate::init::relax_driver::RelaxHookResult::KeepGoing)
        }
    }

    fn finish_model(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<crate::init::relax_driver::RelaxHookResult, StarError> {
        if self.exit_in_finish_at_step == Some(self.steps_seen) {
            Ok(crate::init::relax_driver::RelaxHookResult::Terminate(
                String::from(crate::init::relax_driver::RELAX_FINISHED_OKAY),
            ))
        } else {
            Ok(crate::init::relax_driver::RelaxHookResult::KeepGoing)
        }
    }
}

#[test]
fn test_1011_do_internal_evolve_clears_first_model_only_at_finish_step() {
    let base_controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut base = load_zams_model(base_controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    crate::hydro::vars::set_hydro_vars(&mut base, false, false)
        .expect("set_hydro_vars");
    base.dt_next = 10.0 * SECYER;

    // `check_model` exit on step 1 exits `evolve_loop` before
    // `finish_step` (`star/private/relax.f90:4074, 4085, 4114`), leaving
    // `doing_first_model_of_run = true`.
    let mut m_check = base.clone();
    m_check.doing_first_model_of_run = true;
    m_check.aux.step_hist.need_to_update_history_now = true;
    let mut h_check = ExitAtRelaxHook {
        exit_in_check_at_step: Some(1),
        exit_in_finish_at_step: None,
        steps_seen: 0,
    };
    crate::init::relax_driver::do_internal_evolve(
        &mut m_check,
        &mut h_check,
        true,
        &mut DefaultStarExtras,
    )
    .expect("check_model exit");
    assert!(m_check.doing_first_model_of_run);
    assert!(m_check.aux.step_hist.need_to_update_history_now);

    // `finish_model` exit on step 1 also exits before `finish_step`
    // (`star/private/relax.f90:4101-4102, 4114`).
    let mut m_finish = base.clone();
    m_finish.doing_first_model_of_run = true;
    m_finish.aux.step_hist.need_to_update_history_now = true;
    let mut h_finish = ExitAtRelaxHook {
        exit_in_check_at_step: None,
        exit_in_finish_at_step: Some(1),
        steps_seen: 0,
    };
    crate::init::relax_driver::do_internal_evolve(
        &mut m_finish,
        &mut h_finish,
        true,
        &mut DefaultStarExtras,
    )
    .expect("finish_model exit");
    assert!(m_finish.doing_first_model_of_run);
    assert!(m_finish.aux.step_hist.need_to_update_history_now);

    // Step 1 reaches `finish_step` (`doing_first_model_of_run = false`),
    // then step 2's `prepare_for_new_step` clears `need_to_update_history_now`
    // (`evolve.f90:1942, 2366`) before exiting on step 2 `check_model`.
    let mut m_two = base;
    m_two.controls.output.history_interval = 10;
    m_two.doing_first_model_of_run = true;
    m_two.aux.step_hist.need_to_update_history_now = true;
    let mut h_two = ExitAtRelaxHook {
        exit_in_check_at_step: Some(2),
        exit_in_finish_at_step: None,
        steps_seen: 0,
    };
    crate::init::relax_driver::do_internal_evolve(
        &mut m_two,
        &mut h_two,
        true,
        &mut DefaultStarExtras,
    )
    .expect("two-step relax exit");
    assert!(!m_two.doing_first_model_of_run);
    assert!(!m_two.aux.step_hist.need_to_update_history_now);
}

struct FinishStepNumRelaxExtras {
    trigger_model: usize,
    num_relax_steps: isize,
    done: bool,
}

impl StarExtras for FinishStepNumRelaxExtras {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if !self.done && model.model_number == self.trigger_model {
            self.done = true;
            if let Err(e) = crate::init::relax_driver::do_relax_num_steps(
                model,
                self.num_relax_steps,
                10.0 * SECYER,
                &mut DefaultStarExtras,
            ) {
                return ExtrasDirective::Error(e.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }
}

fn run_post_relax_interval_case(
    label: &str,
    history_interval: usize,
    num_relax_steps: isize,
) -> Vec<f64> {
    let base = std::env::temp_dir().join(format!(
        "spyres_star_1011_cadence_{label}_{}",
        std::process::id()
    ));
    let case_dir = base.join("case");
    let out_dir = base.join("out");
    std::fs::create_dir_all(&case_dir).expect("mkdir case");
    std::fs::create_dir_all(&out_dir).expect("mkdir out");
    std::fs::write(
        case_dir.join("history_columns.list"),
        "model_number\nstar_age\nstar_mass\n",
    )
    .expect("write history_columns.list");
    std::fs::write(
        case_dir.join("inlist"),
        format!(
            "&star_job\n\
               set_initial_model_number = .true.\n\
               initial_model_number = 0\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               initial_z = 0.02d0\n\
               history_interval = {history_interval}\n\
               write_profiles_flag = .false.\n\
               max_model_number = 9\n\
             /\n"
        ),
    )
    .expect("write inlist");
    let bundle =
        InlistBundle::from_file(&case_dir.join("inlist")).expect("bundle");
    let mut extras = FinishStepNumRelaxExtras {
        trigger_model: 6,
        num_relax_steps,
        done: false,
    };
    let mut model = crate::init::job_init::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut extras,
    )
    .expect("init model");
    let mut lw = crate::StarLogsWriter::for_stage(
        &model,
        &case_dir,
        &out_dir,
        None,
        Some(false),
    )
    .expect("logs writer");
    let rep = crate::inlist::runner::run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        None,
        Some(&mut lw),
    )
    .expect("run stage");
    assert_eq!(rep.termination_code, "max_model_number");
    let tbl =
        crate::read_mesa_log_file(&out_dir.join("LOGS").join("history.data"))
            .expect("read history.data");
    let models = tbl.column("model_number").expect("model_number").to_vec();
    let _ = std::fs::remove_dir_all(&base);
    models
}

#[test]
fn test_1011_post_relax_cadence_overwrites_interval_row_per_evolve_1942() {
    // On model 6 (`history_interval = 3`), `do_one_check_model` arms
    // `need_to_update_history_now = true`. Running `do_relax_num_steps(2)`
    // in `extras_finish_step` runs relax steps 7 and 8; step 8's
    // `prepare_for_new_step` clears `need_to_update_history_now = false`
    // (`evolve.f90:1942`) and `8 % 3 != 0` (`do_one_utils.f90:514-534`),
    // so `star_finish_step` (`evolve.f90:2325`) skips main step 6.
    assert_eq!(
        run_post_relax_interval_case("skip6", 3, 2),
        vec![1.0, 3.0, 9.0]
    );

    // When the final relax step (`model 8`) satisfies `mod(8, 2) == 0`,
    // `do_bare_bones_check_model` re-arms `need_to_update_history_now = true`
    // while `do_history_file = false` (`relax.f90:3986`) keeps it armed
    // until main `star_finish_step`, which writes model 6.
    assert_eq!(
        run_post_relax_interval_case("keep6", 2, 2),
        vec![1.0, 2.0, 4.0, 6.0, 8.0, 9.0]
    );
}

#[test]
fn test_1011_abnormal_rel_e_err_writes_no_history_row_on_step_and_cap_zero() {
    for &(label, max_steps_cap, history_interval_override) in &[
        ("step_default", Some(5_usize), None),
        ("step_override", Some(5_usize), Some(1_usize)),
        ("cap0_default", Some(0_usize), None),
        ("cap0_override", Some(0_usize), Some(1_usize)),
    ] {
        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let base = std::env::temp_dir().join(format!(
            "spyres_star_1011_abnormal_{label}_{}",
            std::process::id()
        ));
        let _guard = DirGuard(base.clone());
        let case_dir = base.join("case");
        let out_dir = base.join("out");
        std::fs::create_dir_all(&case_dir).expect("mkdir case");
        std::fs::create_dir_all(&out_dir).expect("mkdir out");
        std::fs::write(
            case_dir.join("history_columns.list"),
            "model_number\nstar_age\n",
        )
        .expect("write history_columns.list");
        std::fs::write(
            case_dir.join("inlist"),
            "&star_job\n\
             /\n\
             &kap\n\
               Zbase = 0.02d0\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
               initial_z = 0.02d0\n\
               history_interval = 1\n\
               write_profiles_flag = .false.\n\
               max_abs_rel_run_E_err = 1.0d-30\n\
             /\n",
        )
        .expect("write inlist");
        let bundle =
            InlistBundle::from_file(&case_dir.join("inlist")).expect("bundle");
        let mut extras = DefaultStarExtras;
        let mut model =
            crate::init::job_init::init_or_update_model_from_bundle(
                &bundle,
                None,
                &mut extras,
            )
            .expect("init model");
        crate::hydro::vars::set_hydro_vars(&mut model, false, false)
            .expect("set_hydro_vars");
        model.aux.total_energy = -1.0e48;
        model.aux.cumulative_energy_error = 1.0e40;
        model.aux.step_hist.cumulative_energy_error_old = 1.0e40;
        model.aux.step_hist.need_to_update_history_now = true;
        let mut lw = crate::StarLogsWriter::for_stage(
            &model,
            &case_dir,
            &out_dir,
            history_interval_override,
            Some(false),
        )
        .expect("logs writer");
        let rep = crate::inlist::runner::run_inlist_stage_with_logs(
            &mut model,
            &bundle,
            &mut extras,
            max_steps_cap,
            Some(&mut lw),
        )
        .expect("run stage");
        assert_eq!(
            rep.termination_code, "exceeded max abs rel_run_E_err",
            "{label}"
        );
        assert!(
            !out_dir.join("LOGS").join("history.data").exists(),
            "{label}: abnormal termination must skip history write (`run_star_support.f90:254,740-744`)"
        );
    }
}

#[test]
fn test_1011_run_stage_redo_latches_report_flags_and_profile_cadence() {
    struct DirGuard(std::path::PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let base = std::env::temp_dir().join(format!(
        "spyres_star_1011_stage_latch_{}",
        std::process::id()
    ));
    let _guard = DirGuard(base.clone());
    let (case_dir, out_dir) = (base.join("case"), base.join("out"));
    std::fs::create_dir_all(&case_dir).expect("mkdir case");
    std::fs::create_dir_all(&out_dir).expect("mkdir out");
    std::fs::write(
        case_dir.join("history_columns.list"),
        "model_number\nstar_age\n",
    )
    .expect("history_columns.list");
    std::fs::write(case_dir.join("profile_columns.list"), "zone\nlogRho\n")
        .expect("profile_columns.list");
    std::fs::write(
        case_dir.join("inlist"),
        "&star_job\n\
           set_initial_model_number = .true.\n\
           initial_model_number = 0\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 2.0d0\n\
           initial_z = 0.02d0\n\
           history_interval = 50\n\
           profile_interval = 2\n\
           terminal_interval = 1\n\
           write_profiles_flag = .true.\n\
           num_trace_history_values = 1\n\
         /\n",
    )
    .expect("inlist");
    let bundle =
        InlistBundle::from_file(&case_dir.join("inlist")).expect("bundle");
    let mut extras = DefaultStarExtras;
    let mut probe = crate::init::job_init::init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut extras,
    )
    .expect("probe init");
    let mut model = probe.clone();
    probe.dt = 1.0 * SECYER;
    probe.dt_next = probe.dt;
    star_evolve_step(&mut probe, false, false, true).expect("probe warmup");
    probe.dt = 1.0e5 * SECYER;
    probe.dt_next = probe.dt;
    let h1_init = center_avg_x_by_name(&probe, "h1").expect("h1 init");
    star_evolve_step(&mut probe, false, false, true).expect("probe step");
    let drop = h1_init - center_avg_x_by_name(&probe, "h1").expect("h1 after");

    model.dt = 1.0 * SECYER;
    model.dt_next = model.dt;
    let mut lw =
        StarLogsWriter::for_stage(&model, &case_dir, &out_dir, None, None)
            .expect("logs writer");
    let mut stepper = crate::inlist::runner::StageStepper::begin(
        &mut model,
        &bundle,
        &mut extras,
        Some(10),
        Some(&mut lw),
    )
    .expect("begin");

    assert!(!stepper
        .step(&mut model, &mut extras, Some(&mut lw))
        .expect("step 1"));
    model.dt = 1.0 * SECYER;
    model.dt_next = model.dt;
    assert!(!stepper
        .step(&mut model, &mut extras, Some(&mut lw))
        .expect("step 2"));
    let hist_2 = read_mesa_log_file(&out_dir.join("LOGS").join("history.data"))
        .expect("hist 2");
    let idx_2 =
        read_profiles_index_file(&out_dir.join("LOGS").join("profiles.index"))
            .expect("idx 2");
    assert_eq!(hist_2.column("model_number"), Some(&[1.0][..]));
    assert_eq!(idx_2.entries.len(), 2);

    model.dt = 1.0e5 * SECYER;
    model.dt_next = model.dt;
    model.controls.output.need_to_set_history_names_etc = true;
    model.controls.xa_central_lower_limit_species = vec![String::from("h1")];
    model.controls.xa_central_lower_limit = vec![h1_init - 0.70 * drop];
    model.controls.ts_stop.when_to_stop_atol = 0.05 * drop;
    model.controls.ts_stop.when_to_stop_rtol = 0.0;
    assert!(!stepper
        .step(&mut model, &mut extras, Some(&mut lw))
        .expect("step 3"));
    assert!(
        model.num_redos >= 1
            && !model.controls.output.need_to_set_history_names_etc
    );
    let hist_3 = read_mesa_log_file(&out_dir.join("LOGS").join("history.data"))
        .expect("hist 3");
    let idx_3 =
        read_profiles_index_file(&out_dir.join("LOGS").join("profiles.index"))
            .expect("idx 3");
    assert_eq!(hist_3.column("model_number"), Some(&[1.0, 3.0][..]));
    assert_eq!(idx_3.entries.len(), 3);
    assert_eq!(idx_3.entries[2].priority, 2);
}

/// `fixed_gradr_for_rest_of_solver_iters` set during one solve survives into
/// a later solve when no clearing `set_vars` runs in between, as in a second
/// `implicit_mdot_loop` pass with `need_to_setvars` false or a second solve
/// in `struct_burn_mix`. Upstream's only clear is
/// `star/private/hydro_vars.f90:568-570`, under `.not. skip_mixing_info`, and
/// the solver's `set_vars` passes `skip_mixing_info = .true.`
/// (`star/private/solver_support.f90:835`), so `solve_henyey_step` must not
/// clear it (#1516). The flags are set by hand where a previous solve's
/// `star/private/turb_info.f90:58` would have set them; with the default
/// controls the solve neither reads nor sets them.
#[test]
fn fixed_gradr_sticky_set_in_one_solve_survives_the_next_solve() {
    let controls = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    assert!(!model.controls.mix_wind.make_gradr_sticky_in_solver_iters);
    model.dt = 1.0e3 * SECYER;
    set_hydro_vars(&mut model, false, false).expect("init hydro");
    model.save_start_values().expect("save_start_values");
    crate::evolve::support::record_start_of_step_energy_integrals(&mut model);
    let nz = model.nz;
    model.aux.fixed_gradr_sticky.resize(nz, false);
    let marked = [1, nz / 2, nz - 2];
    for k in marked {
        model.aux.fixed_gradr_sticky[k] = true;
    }
    // Converged or not, the solve must leave the flags as it found them.
    let _ = solve_henyey_step(&mut model, false, true);
    assert_eq!(model.aux.fixed_gradr_sticky.len(), nz);
    for (k, &flag) in model.aux.fixed_gradr_sticky.iter().enumerate() {
        assert_eq!(flag, marked.contains(&k), "cell {k}");
    }
}
