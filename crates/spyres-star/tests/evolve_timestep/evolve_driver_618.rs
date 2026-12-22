// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration invariants for `#618` single-star step-driver parity (`evolve.rs`):
//! - `force_timestep > 0` bypassing `max_years_for_timestep` and `rsp.max_timestep`
//!   before `dt_next_unclipped` capture (`timestep.f90:49-53`,
//!   `evolve.f90:2077-2143`).
//! - `ExtrasDirective::Terminate` and `LimitCheckOutcome::Terminate` ordering
//!   relative to `timestep_controller_with_extras`
//!   (`run_star_support.f90:210-265, 781`, `do_one_utils.f90:721`,
//!   `timestep.f90:132-138`).
//! - `star_evolve_step_part1` `!first_try` skipping `dt_next` checks and
//!   `max_timestep` clamping (`evolve.f90:282-469, 1811-1958, 1992-2034`).
//! - `implicit_mdot_loop` mass-loss redos not incrementing `num_redos`
//!   (`evolve.f90:605-690`).
//! - Loud errors for unported `#618` controls (`nonlocal_nico_decay_heat`,
//!   `solver_save_photo_call_number`).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use spyres_const::{M_SUN, SECYER};
use spyres_star::evolve::evolve::{
    set_age, star_evolve, star_evolve_step, star_evolve_step_part1,
    star_evolve_step_part2, star_evolve_step_with_extras,
    star_finalize_terminated_step, StarStepAttemptOutcome,
};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{
    run_inlist_stage, run_inlist_stage_with_logs, DefaultStarExtras,
    ExtrasDirective, StarExtras,
};
use spyres_star::state::aux_hooks::ResultReason;
use spyres_star::{
    apply_step_pre_physics, load_zams_model, read_mesa_log_file,
    set_hydro_vars, timestep_controller, StarControls, StarError,
    StarJobControls, StarLogsWriter, StarModel, TimestepAction, PHASE_STARTING,
    PHASE_ZAMS,
};

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_618_evolve_{label}_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn load_1m_zams_with(mut controls: StarControls) -> StarModel {
    controls.initial_mass = 1.0;
    controls.initial_z = 0.02;
    controls.zbase = 0.02;
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

struct TerminateTlimProbe {
    term_after_check_calls: Option<usize>,
    tlim_is_redo: bool,
    tlim_ratio: f64,
    check_calls: AtomicUsize,
    other_tlim_calls: AtomicUsize,
    pre_term_dt_next_bits: AtomicU64,
}

impl TerminateTlimProbe {
    fn new(
        term_after_check_calls: Option<usize>,
        tlim_is_redo: bool,
        tlim_ratio: f64,
    ) -> Self {
        Self {
            term_after_check_calls,
            tlim_is_redo,
            tlim_ratio,
            check_calls: AtomicUsize::new(0),
            other_tlim_calls: AtomicUsize::new(0),
            pre_term_dt_next_bits: AtomicU64::new(0),
        }
    }
}

impl StarExtras for TerminateTlimProbe {
    fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
        let idx = self.check_calls.fetch_add(1, Ordering::SeqCst);
        match self.term_after_check_calls {
            Some(n) if idx >= n => {
                self.pre_term_dt_next_bits
                    .store(m.dt_next.to_bits(), Ordering::SeqCst);
                ExtrasDirective::Terminate(String::from("custom_extras_term"))
            }
            _ => ExtrasDirective::KeepGoing,
        }
    }

    fn other_timestep_limit(
        &mut self,
        _m: &mut StarModel,
        _skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        self.other_tlim_calls.fetch_add(1, Ordering::SeqCst);
        let dir = if self.tlim_is_redo {
            ExtrasDirective::Redo
        } else {
            ExtrasDirective::KeepGoing
        };
        (dir, self.tlim_ratio)
    }
}

struct ImplicitMdotExtras {
    calls: AtomicUsize,
}

impl StarExtras for ImplicitMdotExtras {
    fn other_wind(
        &self,
        m: &StarModel,
        _l: f64,
        _ms: f64,
        _r: f64,
        _t: f64,
    ) -> Result<Option<f64>, StarError> {
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        match idx {
            0 => Ok(Some(1.0e-8)),
            1 => Ok(Some(2.0e-8)),
            _ => Ok(Some((-m.mstar_dot * SECYER / M_SUN).max(0.0))),
        }
    }
}

#[test]
fn test_618_force_timestep_bypasses_max_years_and_rsp_max_dt() {
    let mut controls = StarControls {
        max_years_for_timestep: 0.25,
        ..StarControls::default()
    };
    controls.rsp.max_timestep = 0.5 * SECYER;
    controls.ts_stop.force_timestep = 100.0 * SECYER;

    let mut model = load_1m_zams_with(controls);
    model.dt_next = 10.0 * SECYER;
    let max_age = model.star_age + 120.0;
    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.max_age = max_age;
    }).unwrap();

    let rep = star_evolve_step(&mut model, true, true, true)
        .expect("forced step must converge");
    assert!(rep.converged);
    assert!(
        (rep.dt - 100.0 * SECYER).abs() <= 1.0e-3,
        "expected dt = 100 yr, got {} s",
        rep.dt
    );
    assert!(
        (model.aux.step_hist.dt_next_unclipped - 100.0 * SECYER).abs()
            <= 1.0e-3 * SECYER,
        "force_timestep > 0 must bypass max_years_for_timestep and rsp.max_timestep before dt_next_unclipped (got {} yr)",
        model.aux.step_hist.dt_next_unclipped / SECYER
    );
    assert!(
        (model.dt_next - 20.0 * SECYER).abs() <= 1.0e-3 * SECYER,
        "apply_max_age_to_dt_next should still clip dt_next to 20 yr, got {} yr",
        model.dt_next / SECYER
    );
    assert!((rep.dt_next - model.dt_next).abs() <= 1.0e-6);

    // Contrast: when force_timestep == 0, both caps still clamp dt_next_unclipped.
    let mut cap_controls = StarControls {
        max_years_for_timestep: 0.25,
        ..StarControls::default()
    };
    cap_controls.rsp.max_timestep = 0.5 * SECYER;
    let mut cap_model = load_1m_zams_with(cap_controls);
    cap_model.dt_next = 10.0 * SECYER;
    let cap_rep = star_evolve_step(&mut cap_model, true, true, true)
        .expect("capped step must converge");
    assert!(cap_rep.converged);
    assert!(
        cap_model.aux.step_hist.dt_next_unclipped <= 0.25 * SECYER + 1.0e-3,
        "expected unclipped dt_next <= 0.25 yr when force_timestep == 0, got {} yr",
        cap_model.aux.step_hist.dt_next_unclipped / SECYER
    );
}

#[test]
fn test_618_extras_terminate_runs_other_timestep_limit_without_overriding_termination(
) {
    let dir = TempTestDir::new("extras_term");
    let inlist_path = dir.path().join("inlist");
    fs::write(
        &inlist_path,
        "&star_job\n\
           load_saved_model = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           use_other_timestep_limit = .true.\n\
           redo_limit = 1\n\
         /\n",
    )
    .expect("write temp inlist");

    // 1. 2-step run_inlist_stage: step 1 clears doing_first_model_of_run; step 2
    // terminates via ExtrasDirective::Terminate, invokes other_timestep_limit
    // (returning Redo), keeps step 1's dt_next untouched, and stops cleanly.
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut model = load_1m_zams_with(bundle.controls.clone());
    model.restore_controls_snapshot("stage_1", "test_setup", None, Some(bundle.job.clone()), None, None);
    let mut extras = TerminateTlimProbe::new(Some(1), true, 1.0);
    let report = run_inlist_stage(&mut model, &bundle, &mut extras, Some(3))
        .expect("ExtrasDirective::Terminate should stop cleanly");
    assert_eq!(report.steps_taken, 2);
    assert_eq!(report.termination_code, "custom_extras_term");
    assert_eq!(extras.other_tlim_calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.num_redos, 0);
    assert_eq!(model.num_retries, 0);
    let pre_bits = extras.pre_term_dt_next_bits.load(Ordering::SeqCst);
    assert_ne!(pre_bits, 0);
    assert_eq!(
        model.dt_next.to_bits(),
        pre_bits,
        "other_timestep_limit Redo during Terminate must not overwrite dt_next"
    );

    // 2. Direct step on !doing_first_model_of_run with KeepGoing
    // other_timestep_limit applies dt_next scaling while keeping custom reason.
    let sentinel_dt_next = 1.0e4 * SECYER;
    let mut kg_controls = StarControls::default();
    kg_controls.ts_stop.use_other_timestep_limit = true;
    kg_controls.ts_stop.redo_limit = 1;
    let mut kg_model = load_1m_zams_with(kg_controls);
    kg_model.doing_first_model_of_run = false;
    kg_model.dt = 1.0 * SECYER;
    kg_model.dt_next = sentinel_dt_next;
    let mut kg_extras = TerminateTlimProbe::new(Some(0), false, 10.0);
    let kg_rep = star_evolve_step_with_extras(
        &mut kg_model,
        false,
        true,
        true,
        &mut kg_extras,
    )
    .expect("Terminate with KeepGoing other_timestep_limit must stop cleanly");
    assert_eq!(kg_extras.other_tlim_calls.load(Ordering::SeqCst), 1);
    assert_eq!(kg_model.num_redos, 0);
    assert_eq!(kg_model.num_retries, 0);
    assert!(
        kg_model.dt_next < sentinel_dt_next
            && kg_rep.dt_next < sentinel_dt_next,
        "KeepGoing other_timestep_limit must update dt_next (got {})",
        kg_model.dt_next
    );

    // 3. Hard-limit Retry in pick_next_timestep must not retry or overwrite
    // dt_next on ExtrasDirective::Terminate.
    let mut retry_controls = StarControls::default();
    retry_controls.ts_stop.use_other_timestep_limit = true;
    retry_controls.ts_stop.redo_limit = 1;
    retry_controls.ts_stop.varcontrol_dt_limit_ratio_hard_max = 1.0e-20;
    let mut retry_model = load_1m_zams_with(retry_controls);
    retry_model.doing_first_model_of_run = false;
    retry_model.dt_next = sentinel_dt_next;
    let mut retry_extras = TerminateTlimProbe::new(Some(0), true, 1.0);
    let rep = star_evolve_step_with_extras(
        &mut retry_model,
        false,
        true,
        true,
        &mut retry_extras,
    )
    .expect("ExtrasDirective::Terminate must beat hard-limit Retry");
    assert_eq!(rep.retries, 0);
    assert_eq!(retry_model.num_retries, 0);
    assert_eq!(retry_extras.other_tlim_calls.load(Ordering::SeqCst), 0);
    assert!((rep.dt - sentinel_dt_next).abs() <= 1.0e-6);
    assert!(
        (retry_model.dt_next - sentinel_dt_next).abs() <= 1.0e-6,
        "hard-limit Retry must not overwrite dt_next on ExtrasDirective::Terminate"
    );
}

#[test]
fn test_618_limit_check_terminate_runs_other_timestep_limit() {
    let sentinel_dt_next = 1.0e4 * SECYER;
    for (tlim_is_redo, tlim_ratio) in [(false, 10.0), (true, 1.0)] {
        let mut controls = StarControls {
            max_model_number: Some(0),
            ..StarControls::default()
        };
        controls.ts_stop.use_other_timestep_limit = true;
        let mut model = load_1m_zams_with(controls);
        model.doing_first_model_of_run = false;
        model.dt = 1.0 * SECYER;
        model.dt_next = sentinel_dt_next;
        let max_mn = model.model_number + 1;
        model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
            __cfg.max_model_number = Some(max_mn);
        }).unwrap();
        let mut extras =
            TerminateTlimProbe::new(None, tlim_is_redo, tlim_ratio);
        let _ = star_evolve_step_with_extras(
            &mut model,
            false,
            true,
            true,
            &mut extras,
        )
        .expect("LimitCheckOutcome::Terminate must finish cleanly");
        assert_eq!(extras.other_tlim_calls.load(Ordering::SeqCst), 1);
        assert_eq!(model.num_redos, 0);
        assert_eq!(
            model.aux.step_hist.termination_code.as_deref(),
            Some("max_model_number")
        );
        if tlim_is_redo {
            assert!((model.dt_next - sentinel_dt_next).abs() <= 1.0e-6);
        } else {
            assert!(model.dt_next < sentinel_dt_next);
        }
    }
}

#[test]
fn test_618_limit_check_terminate_preserves_code_and_dt_next() {
    let sentinel_dt_next = 1.0e4 * SECYER;

    // 1. max_model_number with hard-limit Retry in timestep_controller:
    // preserves termination_code, skips retries, leaves dt_next intact.
    let mut retry_controls = StarControls::default();
    retry_controls.ts_stop.varcontrol_dt_limit_ratio_hard_max = 1.0e-20;
    let mut retry_model = load_1m_zams_with(retry_controls);
    retry_model.dt_next = sentinel_dt_next;
    let max_mn = retry_model.model_number + 1;
    retry_model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.max_model_number = Some(max_mn);
    }).unwrap();
    let rep_retry = star_evolve_step(&mut retry_model, true, true, true)
        .expect("LimitCheckOutcome::Terminate must not retry");
    assert_eq!(rep_retry.retries, 0);
    assert_eq!(retry_model.num_retries, 0);
    assert_eq!(
        retry_model.aux.step_hist.termination_code.as_deref(),
        Some("max_model_number")
    );
    assert!((retry_model.dt_next - sentinel_dt_next).abs() <= 1.0e-6);

    // 2. max_model_number with KeepGoing timestep_controller updates dt_next.
    let ok_controls = StarControls {
        max_years_for_timestep: 0.25,
        ..StarControls::default()
    };
    let mut ok_model = load_1m_zams_with(ok_controls);
    ok_model.dt_next = sentinel_dt_next;
    let max_mn = ok_model.model_number + 1;
    ok_model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.max_model_number = Some(max_mn);
    }).unwrap();
    let rep_ok = star_evolve_step(&mut ok_model, true, true, true)
        .expect("normal LimitCheckOutcome::Terminate");
    assert_eq!(
        ok_model.aux.step_hist.termination_code.as_deref(),
        Some("max_model_number")
    );
    assert!(ok_model.dt_next <= 0.25 * SECYER + 1.0e-3);
    assert!((rep_ok.dt_next - ok_model.dt_next).abs() <= 1.0e-6);

    // 3. exceeded max abs rel_run_E_err skips timestep_controller entirely
    // (`do_one_utils.f90:721`, `run_star_support.f90:254`).
    let mut e_controls = StarControls::default();
    e_controls.ts_stop.max_abs_rel_run_e_err = 1.0e-30;
    let mut e_model = load_1m_zams_with(e_controls);
    e_model.dt_next = sentinel_dt_next;
    e_model.aux.cumulative_energy_error = 1.0e40;
    e_model.aux.step_hist.cumulative_energy_error_old = 1.0e40;
    let rep_e = star_evolve_step(&mut e_model, true, true, true)
        .expect("max_abs_rel_run_e_err must terminate cleanly");
    assert_eq!(
        e_model.aux.step_hist.termination_code.as_deref(),
        Some("exceeded max abs rel_run_E_err")
    );
    assert_eq!(rep_e.varcontrol, 0.0);
    assert!((e_model.dt_next - sentinel_dt_next).abs() <= 1.0e-6);

    // 4. star_finalize_terminated_step also avoids overwriting dt_next when
    // timestep_controller returns Retry.
    let mut fin_controls = StarControls::default();
    fin_controls.ts_stop.varcontrol_dt_limit_ratio_hard_max = 1.0e-20;
    let mut fin_model = load_1m_zams_with(fin_controls);
    fin_model.dt_next = sentinel_dt_next;
    let mut extras = DefaultStarExtras;
    let p1 =
        star_evolve_step_part1(&mut fin_model, true, true, true, &mut extras)
            .expect("part1");
    let conv = match star_evolve_step_part2(
        &mut fin_model,
        p1,
        true,
        true,
        true,
        &mut extras,
    )
    .expect("part2")
    {
        StarStepAttemptOutcome::Converged(c) => c,
        StarStepAttemptOutcome::Retry { reason, .. } => {
            panic!("unexpected solver retry: {reason}")
        }
    };
    let fin_rep = star_finalize_terminated_step(&mut fin_model, &conv, 0);
    assert!((fin_model.dt_next - sentinel_dt_next).abs() <= 1.0e-6);
    assert!((fin_rep.dt_next - sentinel_dt_next).abs() <= 1.0e-6);
}

#[test]
fn test_618_part1_not_first_try_skips_dt_next_checks_and_clamps() {
    let mut controls = StarControls {
        max_years_for_timestep: 1.0e-5,
        min_timestep_limit: 100.0,
        ..StarControls::default()
    };
    controls.ts_stop.max_timestep = 500.0;
    controls.rsp.max_timestep = 400.0;
    controls.ts_stop.force_timestep = 200.0;

    // 1. !first_try ignores dt_next = 0 and all max_timestep / force_timestep overrides.
    let mut m_zero_next = load_1m_zams_with(controls.clone());
    m_zero_next.dt = 1.0e6;
    m_zero_next.dt_next = 0.0;
    let mut extras = DefaultStarExtras;
    let state = star_evolve_step_part1(
        &mut m_zero_next,
        false,
        true,
        false,
        &mut extras,
    )
    .expect("!first_try must ignore dt_next = 0");
    assert_eq!(m_zero_next.dt, 1.0e6);
    match star_evolve_step_part2(
        &mut m_zero_next,
        state,
        false,
        true,
        true,
        &mut extras,
    )
    .expect("part2")
    {
        StarStepAttemptOutcome::Converged(c) => assert_eq!(c.dt, 1.0e6),
        StarStepAttemptOutcome::Retry { reason, .. } => {
            panic!("unexpected retry: {reason}")
        }
    }

    // 2. !first_try ignores dt_next < min_timestep_limit and preserves model.dt.
    let mut m_small_next = load_1m_zams_with(controls.clone());
    m_small_next.dt = 1.0e6;
    m_small_next.dt_next = 5.0;
    let state_small = star_evolve_step_part1(
        &mut m_small_next,
        false,
        true,
        false,
        &mut extras,
    )
    .expect("!first_try must ignore dt_next < min_timestep_limit");
    assert_eq!(m_small_next.dt, 1.0e6);
    let _ = star_evolve_step_part2(
        &mut m_small_next,
        state_small,
        false,
        true,
        true,
        &mut extras,
    )
    .expect("part2 small dt_next");

    // 3. !first_try with model.dt <= 0 passes part1 and terminates in part2.
    let mut m_zero_dt = load_1m_zams_with(controls);
    let start_mod = m_zero_dt.model_number;
    m_zero_dt.dt = 0.0;
    m_zero_dt.dt_next = 1.0e5;
    let state_zero =
        star_evolve_step_part1(&mut m_zero_dt, false, true, false, &mut extras)
            .expect("!first_try part1 should not reject on dt_next");
    let err = star_evolve_step_part2(
        &mut m_zero_dt,
        state_zero,
        false,
        true,
        true,
        &mut extras,
    )
    .expect_err("part2 must terminate on dt_try <= 0");
    assert!(
        matches!(&err, StarError::Terminated { reason, .. } if reason == "dt_is_zero"),
        "expected dt_is_zero termination from part2, got {err:?}"
    );
    assert_eq!(m_zero_dt.model_number, start_mod);
}

#[test]
fn test_618_mdot_redo_does_not_increment_num_redos() {
    let mut controls = StarControls {
        use_other_wind: true,
        max_tries_for_implicit_wind: 5,
        iwind_tolerance: 0.01,
        iwind_lambda: 0.5,
        ..StarControls::default()
    };
    controls.mix_wind.max_mdot_redo_cnt = 5;

    // 1. Single-star full step driver.
    let mut model = load_1m_zams_with(controls.clone());
    model.dt_next = 1.0e4 * SECYER;
    let mut extras = ImplicitMdotExtras {
        calls: AtomicUsize::new(0),
    };
    let rep =
        star_evolve_step_with_extras(&mut model, true, true, true, &mut extras)
            .expect("mdot redo step must converge");
    assert!(rep.converged);
    assert!(
        extras.calls.load(Ordering::SeqCst) >= 3,
        "expected at least one implicit mdot redo"
    );
    assert_eq!(
        model.num_redos, 0,
        "implicit_mdot_loop must not increment model.num_redos"
    );

    // 2. Split part1/part2 path.
    let mut split_model = load_1m_zams_with(controls);
    split_model.dt_next = 1.0e4 * SECYER;
    let mut split_extras = ImplicitMdotExtras {
        calls: AtomicUsize::new(0),
    };
    let p1 = star_evolve_step_part1(
        &mut split_model,
        true,
        true,
        true,
        &mut split_extras,
    )
    .expect("part1");
    let out = star_evolve_step_part2(
        &mut split_model,
        p1,
        true,
        true,
        true,
        &mut split_extras,
    )
    .expect("part2");
    assert!(matches!(out, StarStepAttemptOutcome::Converged(_)));
    assert!(split_extras.calls.load(Ordering::SeqCst) >= 3);
    assert_eq!(split_model.num_redos, 0);
}

#[test]
fn test_618_unported_evolve_controls_fail_loudly() {
    // 1. Load-time rejection for unported &controls keys (`inlist_inventory.rs`).
    let dir = TempTestDir::new("unported_controls");
    // `fill_arrays_with_NaNs` is supported only at `.false.`.
    let key_name = "fill_arrays_with_nans";
    let path = dir.path().join(format!("inlist_{key_name}"));
    fs::write(
        &path,
        format!("&star_job\n/\n&controls\n  {key_name} = .true.\n/\n"),
    )
    .expect("write bad inlist");
    let err = InlistBundle::from_file(&path)
        .expect_err("unported control must fail at load");
    assert!(
        matches!(&err, StarError::InvalidInput(msg) if msg.contains(key_name)),
        "expected InvalidInput mentioning {key_name}, got {err:?}"
    );
}

/// `nonlocal_NiCo_decay_heat` moves `eps_nuc(k1)*dm(k1)/dm(k)` to the first
/// cell `k <= k1` where the summed gamma-ray depth reaches
/// `dtau_gamma_NiCo_decay_heat`, and sets `need_to_setvars`
/// (`star/private/evolve.f90:1675-1689`). With `kap_gamma = 0` and a positive
/// threshold nothing is deposited; with a zero threshold every cell keeps
/// its own `eps_nuc`.
#[test]
fn test_nonlocal_nico_decay_heat_deposits_at_threshold_depth() {
    let controls = StarControls {
        nonlocal_nico_decay_heat: true,
        nonlocal_nico_kap_gamma: 0.0,
        dtau_gamma_nico_decay_heat: 1.0,
        ..StarControls::default()
    };
    let mut model = load_1m_zams_with(controls);
    let dt = 1.0e4 * SECYER;
    apply_step_pre_physics(&mut model, dt).expect("pre-physics, no deposit");
    assert!(model.aux.extra_heat[..model.nz]
        .iter()
        .all(|h| h.to_bits() == 0.0_f64.to_bits()));

    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.dtau_gamma_nico_decay_heat = 0.0;
    }).unwrap();
    apply_step_pre_physics(&mut model, dt).expect("pre-physics, local");
    for k in 0..model.nz {
        let expected = 0.0 + model.eps_nuc[k] * model.dm[k] / model.dm[k];
        assert_eq!(
            model.aux.extra_heat[k].to_bits(),
            expected.to_bits(),
            "zone {k}"
        );
    }
}

#[test]
fn test_967_first_model_keeps_phase_starting_in_evolve_and_logs() {
    // Regression for #967 (`evolve.f90:723,2366`, `star_utils.f90:2920`):
    // `do_check_limits` runs while `doing_first_model_of_run` is still true,
    // leaving step 1 at `PHASE_STARTING` (`1`) before advancing on step 2.
    let mut m_evolve = load_1m_zams_with(StarControls::default());
    assert!(m_evolve.doing_first_model_of_run);
    m_evolve.dt_next = 1.0e4 * SECYER;

    let r1 = star_evolve(&mut m_evolve, 1, false, true, true)
        .expect("step 1 star_evolve");
    assert_eq!(r1.len(), 1);
    assert!(!m_evolve.doing_first_model_of_run);
    assert_eq!(m_evolve.aux.step_hist.phase_of_evolution, PHASE_STARTING);

    let r2 = star_evolve(&mut m_evolve, 1, false, true, true)
        .expect("step 2 star_evolve");
    assert_eq!(r2.len(), 1);
    assert_eq!(m_evolve.aux.step_hist.phase_of_evolution, PHASE_ZAMS);

    // Same sequence via `run_inlist_stage_with_logs`: step 1 writes
    // `phase_of_evolution = 1` and avoids `stop_at_phase_ZAMS`; step 2 writes
    // `phase_of_evolution = 3` and terminates on `phase_ZAMS`.
    let dir = TempTestDir::new("phase_first_model");
    fs::write(
        dir.path().join("history_columns.list"),
        "model_number\nphase_of_evolution\n",
    )
    .expect("write history_columns.list");
    let inlist_path = dir.path().join("inlist");
    fs::write(
        &inlist_path,
        "&star_job\n\
           load_saved_model = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           history_interval = 1\n\
           stop_at_phase_ZAMS = .true.\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut model = load_1m_zams_with(bundle.controls.clone());
    model.restore_controls_snapshot("stage_1", "test_setup", None, Some(bundle.job.clone()), None, None);
    assert!(model.doing_first_model_of_run);
    let mut extras = DefaultStarExtras;
    let mut logs =
        StarLogsWriter::for_stage(&model, dir.path(), dir.path(), None, None)
            .expect("logs writer");
    let rep = run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        Some(5),
        Some(&mut logs),
    )
    .expect("run 2 steps to phase_ZAMS");
    assert_eq!(rep.steps_taken, 2);
    assert_eq!(rep.termination_code, "phase_ZAMS");

    let tbl = read_mesa_log_file(&dir.path().join("LOGS/history.data"))
        .expect("read history.data");
    assert_eq!(
        tbl.column("phase_of_evolution"),
        Some(&[f64::from(PHASE_STARTING), f64::from(PHASE_ZAMS)][..])
    );
}

#[test]
fn test_967_post_relax_first_step_skips_off_interval_history_row() {
    // When a pre-evolve relax already cleared `doing_first_model_of_run`, the
    // first evolve step (`steps_taken == 1`) is not `first_model_of_run`, so
    // `history_interval = 5` writes models `[5, 6]` (via termination on step
    // 6) and omits model `1` (`history.f90:65-80`).
    let dir = TempTestDir::new("post_relax_cadence");
    fs::write(
        dir.path().join("history_columns.list"),
        "model_number\nstar_age\n",
    )
    .expect("write history_columns.list");
    let inlist_path = dir.path().join("inlist");
    fs::write(
        &inlist_path,
        "&star_job\n\
           load_saved_model = .false.\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
           initial_z = 0.02d0\n\
           history_interval = 5\n\
           max_model_number = 6\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");
    let mut model = load_1m_zams_with(bundle.controls.clone());
    model.restore_controls_snapshot("stage_1", "test_setup", None, Some(bundle.job.clone()), None, None);
    model.doing_first_model_of_run = false;
    model.dt_next = 1.0e4 * SECYER;
    let mut extras = DefaultStarExtras;
    let mut logs =
        StarLogsWriter::for_stage(&model, dir.path(), dir.path(), None, None)
            .expect("logs writer");
    let rep = run_inlist_stage_with_logs(
        &mut model,
        &bundle,
        &mut extras,
        None,
        Some(&mut logs),
    )
    .expect("run 6 steps post-relax");
    assert_eq!(rep.steps_taken, 6);
    assert_eq!(rep.termination_code, "max_model_number");

    let tbl = read_mesa_log_file(&dir.path().join("LOGS/history.data"))
        .expect("read history.data");
    assert_eq!(tbl.column("model_number"), Some(&[5.0, 6.0][..]));
}

fn pra_zams_ready() -> StarModel {
    let mut model = load_1m_zams_with(StarControls::default());
    model.dt = 1.0e4 * SECYER;
    model.dt_next = model.dt;
    spyres_star::io::report::set_phot_info(&mut model);
    model.save_start_values().expect("save_start_values");
    model.save_old_values();
    model.aux.step_hist.total_energy_end = -1.0e48;
    model.doing_first_model_of_run = false;
    model
}

#[test]
fn test_evolve_set_age_sets_time_and_star_age_exact() {
    let mut model = pra_zams_ready();
    let age_years = 4.567e9;
    set_age(&mut model, age_years);
    assert_eq!(model.star_age.to_bits(), age_years.to_bits());
    assert_eq!(model.time_sec.to_bits(), (age_years * SECYER).to_bits());
}

#[test]
fn test_841_star_evolve_step_part1_not_first_try_preserves_old_generation() {
    let mut model = pra_zams_ready();
    let sentinel_age_old = 123.456;
    let sentinel_time_old = sentinel_age_old * SECYER;
    let sentinel_dt_old = 7.77e8;
    let sentinel_mdot_old = -1.25e17;
    let sentinel_teff_old = 6123.0;
    let sentinel_power_h_old = 42.5;
    let sentinel_lnd0_old = -9.876;
    let sentinel_mlt_vc0_old = 5.43e4;
    let sentinel_gradt_alpha_old = 1.88;
    let sentinel_cryst_old = 0.35 * M_SUN;

    model.model_number_old = 17;
    model.star_age_old = sentinel_age_old;
    model.time_old_sec = sentinel_time_old;
    model.dt_old = sentinel_dt_old;
    model.aux.step_hist.mstar_dot_old = sentinel_mdot_old;
    model.aux.step_hist.teff_old = sentinel_teff_old;
    model.aux.step_hist.power_h_burn_old = sentinel_power_h_old;
    model.lnd_old[0] = sentinel_lnd0_old;
    model.aux.mlt_vc_old[0] = sentinel_mlt_vc0_old;
    model.aux.mixing.gradt_excess_alpha_old = sentinel_gradt_alpha_old;
    model.aux.mixing.crystal_core_boundary_mass_old = sentinel_cryst_old;
    model.generations = 2;

    model.model_number = 18;
    model.star_age = 999.0;
    model.time_sec = 999.0 * SECYER;
    model.dt = 1.0e5;
    model.mstar_dot = -9.99e18;
    model.teff = 9000.0;
    model.aux.step_hist.power_h_burn = 777.0;
    model.lnd[0] = -1.11;
    model.mlt_vc[0] = 1.23e5;
    model.aux.mixing.gradt_excess_alpha = 2.5;
    model.aux.crystal_core_boundary_mass = 0.5 * M_SUN;

    let mut extras = DefaultStarExtras;
    let _p1 =
        star_evolve_step_part1(&mut model, false, false, false, &mut extras)
            .expect("part1 !first_try");

    assert_eq!(model.model_number_old, 17);
    assert_eq!(model.star_age_old.to_bits(), sentinel_age_old.to_bits());
    assert_eq!(model.time_old_sec.to_bits(), sentinel_time_old.to_bits());
    assert_eq!(model.dt_old.to_bits(), sentinel_dt_old.to_bits());
    assert_eq!(
        model.aux.step_hist.mstar_dot_old.to_bits(),
        sentinel_mdot_old.to_bits()
    );
    assert_eq!(
        model.aux.step_hist.teff_old.to_bits(),
        sentinel_teff_old.to_bits()
    );
    assert_eq!(
        model.aux.step_hist.power_h_burn_old.to_bits(),
        sentinel_power_h_old.to_bits()
    );
    assert_eq!(model.lnd_old[0].to_bits(), sentinel_lnd0_old.to_bits());
    assert_eq!(
        model.aux.mlt_vc_old[0].to_bits(),
        sentinel_mlt_vc0_old.to_bits()
    );
    assert_eq!(
        model.aux.mixing.gradt_excess_alpha_old.to_bits(),
        sentinel_gradt_alpha_old.to_bits()
    );
    assert_eq!(
        model.aux.mixing.crystal_core_boundary_mass_old.to_bits(),
        sentinel_cryst_old.to_bits()
    );
    assert_eq!(model.generations, 2);
}

#[test]
fn test_l32_revert_extra_heat_unclamped_q() {
    // `apply_extra_heat_controls` does not clamp `qmin`/`qmax` to `[0, 1]`
    // or clamp `dq`/`xmstar` (`evolve.f90:1658-1670`).
    let mut heat_model = pra_zams_ready();
    heat_model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.mix_wind.inject_uniform_extra_heat = 2.5e3;
        __cfg.mix_wind.min_q_for_uniform_extra_heat = -0.5;
        __cfg.mix_wind.max_q_for_uniform_extra_heat = 1.5;
    }).unwrap();
    apply_step_pre_physics(&mut heat_model, 1.0e3)
        .expect("full-star uniform extra heat");
    assert!(heat_model
        .aux
        .extra_heat
        .iter()
        .all(|&h| (h - 2.5e3).abs() <= 1.0e-12));

    heat_model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.mix_wind.min_q_for_uniform_extra_heat = 1.2;
        __cfg.mix_wind.max_q_for_uniform_extra_heat = 1.5;
    }).unwrap();
    apply_step_pre_physics(&mut heat_model, 1.0e3)
        .expect("out-of-range uniform extra heat injects zero");
    assert!(heat_model.aux.extra_heat.iter().all(|&h| h == 0.0));
}

#[test]
fn test_l32_revert_other_timestep_limit_early_return_applies_force_timestep_and_tlim(
) {
    struct OtherTermExtras {
        calls: AtomicUsize,
    }
    impl StarExtras for OtherTermExtras {
        fn other_timestep_limit(
            &mut self,
            _m: &mut StarModel,
            _skip_hard_limit: bool,
            _dt: f64,
        ) -> (ExtrasDirective, f64) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            (
                ExtrasDirective::Terminate(String::from("custom_tlim_stop")),
                0.0,
            )
        }
    }

    let mut model = pra_zams_ready();
    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.ts_stop.use_other_timestep_limit = true;
        __cfg.ts_stop.force_timestep = 42.0 * SECYER;
    }).unwrap();
    let mut extras = OtherTermExtras {
        calls: AtomicUsize::new(0),
    };
    let res = star_evolve_step_with_extras(
        &mut model,
        false,
        false,
        true,
        &mut extras,
    );
    assert!(
        matches!(res, Err(StarError::Terminated { ref reason, .. }) if reason == "custom_tlim_stop"),
        "expected custom_tlim_stop termination, got {res:?}"
    );
    assert_eq!(extras.calls.load(Ordering::SeqCst), 1);
    assert_eq!(model.dt_next.to_bits(), (42.0 * SECYER).to_bits());
    assert_eq!(model.why_tlim, 31); // Tlim_force_timestep
}

#[test]
fn test_1012_star_evolve_stops_once_on_termination_without_recheck() {
    let mut model = pra_zams_ready();
    let target_mod = model.model_number + 2;
    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.max_model_number = Some(target_mod);
    }).unwrap();
    let reps =
        star_evolve(&mut model, 10, false, false, true).expect("star_evolve");
    assert_eq!(reps.len(), 2);
    assert_eq!(model.model_number, target_mod);
    assert_eq!(
        model.aux.step_hist.termination_code.as_deref(),
        Some("max_model_number")
    );

    // Main-path non-finite `dt_next` (`is_bad_num(dt_next)`) stores bad
    // `model.dt_next` and `model.why_tlim` before returning
    // `TimestepAction::Terminate("timestep_controller")` (`timestep.f90:71-76`).
    let mut nan_model = pra_zams_ready();
    nan_model.aux.doing_relax = true;
    nan_model.aux.step_hist.l_surf_old = 0.0;
    nan_model.dt = f64::from_bits(0x7FF8_0000_0000_0000);
    nan_model.dt_next = 123.0;
    nan_model.why_tlim = 1;
    nan_model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.ts_stop.force_timestep = -1.0;
        __cfg.ts_stop.use_dt_low_pass_controller = false;
        __cfg.ts_stop.max_timestep_factor = 0.0;
        __cfg.ts_stop.min_timestep_factor = 0.0;
    }).unwrap();
    nan_model.aux.step_hist.timestep_hold = 1000;
    let (act_nan_dt, rep_nan_dt) = timestep_controller(&mut nan_model);
    assert!(
        matches!(act_nan_dt, TimestepAction::Terminate(ref s) if s == "timestep_controller"),
        "expected canonical timestep_controller termination, got {act_nan_dt:?}"
    );
    assert_eq!(nan_model.dt_next.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(rep_nan_dt.dt_next.to_bits(), 0x7FF8_0000_0000_0000);
}

#[test]
fn test_review_1235_d2_other_timestep_limit_retry_applies_post_limit_caps() {
    struct RetryOnceTlim;
    impl StarExtras for RetryOnceTlim {
        fn other_timestep_limit(
            &mut self,
            _m: &mut StarModel,
            _skip_hard_limit: bool,
            _dt: f64,
        ) -> (ExtrasDirective, f64) {
            (ExtrasDirective::Retry, 0.0)
        }
    }

    let mut model = pra_zams_ready();
    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.ts_stop.use_other_timestep_limit = true;
        __cfg.ts_stop.max_timestep = 50.0;
    }).unwrap();
    model.dt_next = 1000.0;
    let conv = spyres_star::evolve::evolve::StarStepConverged {
        solver_report: spyres_star::solver::henyey::HenyeySolverReport {
            iterations: 1,
            residual_norm: 0.0,
            max_residual: 0.0,
            correction_norm: 0.0,
            max_correction: 0.0,
            converged: true,
        },
        dt: model.dt,
        rsp2_e_old: 0.0,
        num_splits: 0,
        num_merges: 0,
    };
    let mut extras = RetryOnceTlim;
    let out = spyres_star::evolve::evolve::star_pick_next_timestep_after_step(
        &mut model,
        &conv,
        0,
        &mut extras,
    )
    .expect("pick_next_timestep_after_step");
    assert!(matches!(
        out,
        spyres_star::evolve::evolve::StarPickTimestepOutcome::Retry { .. }
    ));
    assert_eq!(model.dt_next.to_bits(), 50.0_f64.to_bits());
    assert_eq!(model.why_tlim, 32); // Tlim_max_timestep
}

#[test]
fn test_review_1235_part1_first_try_sets_dt_old_and_mstar_dot_old_unconditionally(
) {
    struct CaptureOldScalars {
        seen_dt_old: f64,
        seen_mdot_old: f64,
    }
    impl StarExtras for CaptureOldScalars {
        fn other_adjust_mdot(
            &mut self,
            _m: &mut StarModel,
            _mdot: f64,
        ) -> Result<Option<f64>, StarError> {
            Ok(Some(-1.0e17))
        }

        fn extras_check_model(&mut self, m: &mut StarModel) -> ExtrasDirective {
            self.seen_dt_old = m.dt_old;
            self.seen_mdot_old = m.aux.step_hist.mstar_dot_old;
            ExtrasDirective::KeepGoing
        }
    }

    let mut model = pra_zams_ready();
    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.use_other_adjust_mdot = true;
        __cfg.max_years_for_timestep = 0.0;
    }).unwrap();
    model.dt = 1.23e7;
    model.dt_next = 4.56e7;
    model.dt_old = 9.99e8;
    model.mstar_dot = -2.5e17;
    model.aux.step_hist.mstar_dot_old = -9.99e18;

    let mut extras = DefaultStarExtras;
    let _p1 =
        star_evolve_step_part1(&mut model, true, false, false, &mut extras)
            .expect("part1 first_try");
    assert_eq!(model.dt_old.to_bits(), 1.23e7_f64.to_bits());
    assert_eq!(
        model.aux.step_hist.mstar_dot_old.to_bits(),
        (-2.5e17_f64).to_bits()
    );

    // Same contract in `star_evolve_step_with_extras` when entering `extras_check_model`.
    let mut m_full = pra_zams_ready();
    m_full.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.use_other_adjust_mdot = true;
    }).unwrap();
    m_full.dt = 1.0e4 * SECYER;
    m_full.dt_next = 2.0e4 * SECYER;
    m_full.dt_old = 0.0;
    m_full.mstar_dot = -3.0e17;
    m_full.aux.step_hist.mstar_dot_old = -8.0e18;
    let mut cap = CaptureOldScalars {
        seen_dt_old: -1.0,
        seen_mdot_old: 0.0,
    };
    let _ =
        star_evolve_step_with_extras(&mut m_full, false, false, true, &mut cap)
            .expect("step_with_extras");
    assert_eq!(cap.seen_dt_old.to_bits(), (1.0e4 * SECYER).to_bits());
    assert_eq!(cap.seen_mdot_old.to_bits(), (-3.0e17_f64).to_bits());
}

#[test]
fn test_review_1235_extra_heat_use_other_energy_and_no_energy_fallback() {
    struct CustomEnergyExtras {
        heat_val: f64,
        len_override: Option<usize>,
        calls: AtomicUsize,
    }
    impl StarExtras for CustomEnergyExtras {
        fn other_energy(&self, m: &StarModel) -> Option<Vec<f64>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let n = self.len_override.unwrap_or(m.nz);
            Some(vec![self.heat_val; n])
        }
    }

    // 1. `use_other_energy = true` skips `inject_uniform_extra_heat` and leaves
    //    `extra_power_source` intact under default no-op (`star/other/other_energy.f90:30-42`),
    //    while dispatching custom `StarExtras::other_energy` when `relax_entropy = None`.
    let mut m_other = pra_zams_ready();
    m_other.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.use_other_energy = true;
    }).unwrap();
    m_other.aux.relax_entropy = None;
    m_other.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.mix_wind.extra_power_source = 12.5;
        __cfg.mix_wind.inject_uniform_extra_heat = 2.5e3;
        __cfg.mix_wind.min_q_for_uniform_extra_heat = -0.5;
        __cfg.mix_wind.max_q_for_uniform_extra_heat = 1.5;
    }).unwrap();
    apply_step_pre_physics(&mut m_other, 1.0e3).expect(
        "default other_energy is a no-op suppressing uniform extra heat",
    );
    assert!(m_other
        .aux
        .extra_heat
        .iter()
        .all(|&h| h.to_bits() == 12.5_f64.to_bits()));

    let mut custom_extras = CustomEnergyExtras {
        heat_val: 777.25,
        len_override: None,
        calls: AtomicUsize::new(0),
    };
    spyres_star::apply_step_pre_physics_with_extras(
        &mut m_other,
        1.0e3,
        &mut custom_extras,
    )
    .expect("custom other_energy applies when relax_entropy is None");
    assert_eq!(custom_extras.calls.load(Ordering::SeqCst), 1);
    assert!(m_other
        .aux
        .extra_heat
        .iter()
        .all(|&h| h.to_bits() == 777.25_f64.to_bits()));

    let mut bad_len_extras = CustomEnergyExtras {
        heat_val: 1.0,
        len_override: Some(m_other.nz.saturating_sub(1)),
        calls: AtomicUsize::new(0),
    };
    assert!(
        spyres_star::apply_step_pre_physics_with_extras(
            &mut m_other,
            1.0e3,
            &mut bad_len_extras,
        )
        .is_err(),
        "mismatched other_energy vector length must error"
    );

    // 2. Without `have_initial_energy_integrals`, `inject_until_reach_model_with_total_energy`
    //    compares against `total_energy_initial` (`0.0`), not `total_energy` (`evolve.f90:1692`).
    let mut m_no_init = pra_zams_ready();
    m_no_init.aux.step_hist.have_initial_energy_integrals = false;
    m_no_init.aux.step_hist.total_energy_initial = 0.0;
    m_no_init.aux.total_energy = -1.0e50;
    m_no_init.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.mix_wind.inject_until_reach_model_with_total_energy = -0.5e50;
        __cfg.mix_wind.total_mass_for_inject_extra_ergs_sec = 0.25;
    }).unwrap();
    apply_step_pre_physics(&mut m_no_init, spyres_const::SECDAY)
        .expect("no initial energy fallback");
    assert!(m_no_init.aux.extra_heat.iter().all(|&h| h == 0.0));
}

#[test]
fn test_mesa_minmax_extra_heat_nonfinite_and_signed_zero() {
    // `evolve.o:0xa20a-0xa20e` (`qbot = maxsd qmin, qp1`, `qtop = minsd q00, qmax`):
    // `qmin = NaN` makes `f_max_mesa(qp1, qmin)` return `NaN`, so `q_top > q_bot`
    // is false and zero extra heat is injected (IEEE `f64::max` would silently
    // clamp `q_bot` to `0.0` and heat the model).
    let mut m_nan_qmin = pra_zams_ready();
    m_nan_qmin.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.mix_wind.inject_uniform_extra_heat = 2.5e3;
        __cfg.mix_wind.min_q_for_uniform_extra_heat = f64::NAN;
        __cfg.mix_wind.max_q_for_uniform_extra_heat = 1.0;
    }).unwrap();
    apply_step_pre_physics(&mut m_nan_qmin, 1.0e3)
        .expect("qmin=NaN injects zero heat cleanly");
    assert!(m_nan_qmin.aux.extra_heat.iter().all(|&h| h == 0.0));

    // `qmax = -0.0` with `qmin = -1.0`: `f_min_mesa(-0.0, q00)` preserves `-0.0`
    // for all interior cells (`q00 > 0`), so no cell receives heat.
    let mut m_neg0_qmax = pra_zams_ready();
    m_neg0_qmax.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.mix_wind.inject_uniform_extra_heat = 2.5e3;
        __cfg.mix_wind.min_q_for_uniform_extra_heat = -1.0;
        __cfg.mix_wind.max_q_for_uniform_extra_heat = -0.0;
    }).unwrap();
    apply_step_pre_physics(&mut m_neg0_qmax, 1.0e3)
        .expect("qmax=-0.0 runs cleanly");
    assert!(m_neg0_qmax.aux.extra_heat.iter().all(|&h| h == 0.0));

    // Loop 2 (`evolve.o:0x93a2` `maxsd time_old, start_time`): `time_old = NaN`
    // propagates `NaN` to `extra` (caught by `is_bad(extra)`), whereas IEEE
    // `f64::max(NaN, start_time)` would swallow `NaN`.
    let mut m_nan_told = pra_zams_ready();
    m_nan_told.time_old_sec = f64::NAN;
    m_nan_told.time_sec = 200.0;
    m_nan_told.aux.step_hist.have_initial_energy_integrals = true;
    m_nan_told.aux.step_hist.total_energy_initial = -2.0e50;
    m_nan_told.aux.step_hist.total_energy_old = -2.0e50;
    m_nan_told.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.mix_wind.inject_until_reach_model_with_total_energy = -1.0e50;
        __cfg.mix_wind.total_mass_for_inject_extra_ergs_sec = 0.25;
        __cfg.mix_wind.start_time_for_inject_extra_ergs_sec = 10.0;
        __cfg.mix_wind.duration_for_inject_extra_ergs_sec = 100.0;
    }).unwrap();
    assert!(
        apply_step_pre_physics(&mut m_nan_told, 50.0).is_err(),
        "time_old_sec=NaN must propagate into is_bad(extra) per evolve.o:0x93a2"
    );
}

#[test]
fn test_618_finalize_accepted_step_preserves_controller_dt_next_without_reclamp(
) {
    use spyres_star::star_pick_next_timestep_after_step;

    // `evolve.f90:2052-2077`: `finalize_accepted_step` does NOT re-clamp `dt_next`
    // against `max_years_for_timestep` or `rsp.max_timestep` after `timestep_controller`
    // (when `force_timestep > 0`, `timestep_controller` already bypassed `max_dt`).
    let mut controls = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        max_years_for_timestep: 1.0e-5,
        ..StarControls::default()
    };
    controls.ts_stop.force_timestep = 1.0e9;
    controls.rsp.max_timestep = 1.0e4;
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    // A loaded star has `dt = 0` (`star/private/init.f90:896`); this
    // standalone call takes the step `dt = dt_next` the driver would.
    model.dt = model.dt_next;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model.save_start_values().expect("save_start_values");
    model.save_old_values();

    let mut extras = DefaultStarExtras;
    let p1 =
        star_evolve_step_part1(&mut model, false, false, true, &mut extras)
            .expect("part1");
    let conv = match star_evolve_step_part2(
        &mut model,
        p1,
        false,
        false,
        true,
        &mut extras,
    )
    .expect("part2")
    {
        StarStepAttemptOutcome::Converged(c) => c,
        StarStepAttemptOutcome::Retry { reason, .. } => {
            panic!("unexpected retry: {reason}")
        }
    };
    let out =
        star_pick_next_timestep_after_step(&mut model, &conv, 0, &mut extras)
            .expect("pick_next_timestep");
    let rep = match out {
        spyres_star::evolve::evolve::StarPickTimestepOutcome::KeepGoing(r) => r,
        other @ spyres_star::evolve::evolve::StarPickTimestepOutcome::Retry {
            ..
        } => panic!("expected KeepGoing, got {other:?}"),
    };
    assert_eq!(rep.dt_next.to_bits(), 1.0e9_f64.to_bits());
    assert_eq!(model.dt_next.to_bits(), 1.0e9_f64.to_bits());
    assert_eq!(
        model.aux.step_hist.dt_next_unclipped.to_bits(),
        1.0e9_f64.to_bits()
    );
}

#[test]
fn test_1289_rsp2_step_does_not_cap_dt_next_by_period() {
    use spyres_star::{read_mod_str, rsp_total_energy_integrals};

    let mod_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden/rsp/rsp_BLAP_cycle0.mod");
    let text = fs::read_to_string(&mod_path).expect("rsp_BLAP_cycle0.mod");
    let mut controls = StarControls {
        v_flag: true,
        rsp2_flag: true,
        op_split_burn: true,
        do_burn: false,
        do_mix: false,
        dxdt_nuc_factor: 0.0,
        eps_nuc_factor: 0.0,
        non_nuc_neu_factor: 0.0,
        mix_factor: 0.0,
        mixing_length_alpha: 1.5,
        use_zero_pgas_outer_bc: true,
        use_pvsc_art_visc: true,
        pvsc_cq: 4.0,
        pvsc_zshock: 0.1,
        using_velocity_time_centering: true,
        include_p_in_velocity_time_centering: true,
        include_l_in_velocity_time_centering: true,
        use_p_d_1_div_rho_form_of_work_when_time_centering_velocity: true,
        zbase: 0.02,
        ..Default::default()
    };
    // `Hp_face_for_rsp2_eqn` stops with `alt_scale_height_flag`
    // (`star/private/hydro_rsp2.f90:268-269`).
    controls.mix_wind.alt_scale_height_flag = false;
    controls.rsp2.change_rsp_flag = true;
    controls.rsp2.new_rsp_flag = false;
    controls.rsp2.change_rsp2_flag = true;
    controls.rsp2.new_rsp2_flag = true;
    controls.rsp2.nz = 150;
    controls.rsp2.nz_outer = 40;
    controls.rsp2.t_anchor = 5.0e4;
    controls.rsp2.dq_1_factor = 1.0;
    controls.rsp2.target_steps_per_cycle = 100;

    let mut model =
        read_mod_str(&text, controls, StarJobControls::default()).expect("mod");
    // The reader takes `RSP_flag`/`RSP2_flag` from the file's type bits
    // (`star/private/read_model.f90:352-353`): this is an RSP model.
    // `do_star_job_controls_after` (`star/job/run_star_support.f90:2091-2103`):
    // `set_RSP2_flag(.true.)` on the RSP model (`w = sqrt(max(0, Et_RSP))`,
    // `RSP_flag` off, `set_vars`, and `remesh_for_RSP2` under
    // `RSP2_remesh_when_load`, `star/private/set_flags.f90:371-420`), then
    // `set_RSP_flag(.false.)`.
    spyres_star::state::star_lib_ext::star_set_rsp2_flag(&mut model, true).expect("set_RSP2_flag");
    spyres_star::state::star_lib_ext::star_set_rsp_flag(&mut model, false).expect("set_RSP_flag");
    model.dt = 2.0;
    model.dt_next = 2.0;
    model.aux.rsp.period = 50.0; // `period / 100 = 0.5 < dt_next` if capped
    set_hydro_vars(&mut model, false, false).expect("hydro_vars");
    let (e0, _) = rsp_total_energy_integrals(&mut model);
    model.aux.total_energy = e0;
    model.aux.rsp.total_energy_old = e0;
    model.aux.cumulative_energy_error = 0.0;
    model.save_start_values().expect("save_start_values");
    model.save_old_values();

    let rep =
        star_evolve_step(&mut model, false, true, true).expect("rsp2 step");
    assert!(rep.converged);
    assert!(
        rep.dt_next > 0.5,
        "RSP2 must not apply non-upstream cycle period cap: dt_next={}",
        rep.dt_next
    );
    assert_eq!(model.dt_next.to_bits(), rep.dt_next.to_bits());
}

#[test]
fn test_standalone_timestep_controller_terminate_sets_result_reason_timestep_limits(
) {
    let controls = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        varcontrol_target: 1.0e-12,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.ts_stop.min_allowed_varcontrol_target = 1.0e-4;
    }).unwrap();
    model.dt = 1.0e8;
    model.dt_next = 1.0e8;
    set_hydro_vars(&mut model, false, false).expect("hydro_vars");
    model.save_start_values().expect("save_start_values");
    model.save_old_values();

    let err = star_evolve_step(&mut model, false, false, true)
        .expect_err("standalone step must still error on early termination");
    assert!(matches!(
        err,
        StarError::Terminated { ref reason, .. }
            if reason == "varcontrol_target < min_allowed_varcontrol_target"
    ));
    assert_eq!(model.model_number, 0);
    assert_eq!(
        model.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );
}

/// `use_other_pressure` is a supported `&controls` key stored in
/// `StarControls` (`star/private/ctrls_io.f90:2442`), and
/// `apply_step_pre_physics_with_extras` calls `other_pressure` under it
/// (`star/private/evolve.f90:657-660`). The default hook is
/// `default_other_pressure`, which zeroes `extra_pressure`
/// (`star/private/init.f90:612`, `star/other/other_pressure.f90:30-45`); a
/// hook error fails the step (`evolve.f90:659`).
#[test]
fn test_use_other_pressure_is_read_and_calls_other_pressure_hook() {
    struct PressureHook {
        calls: usize,
        fail: bool,
    }
    impl StarExtras for PressureHook {
        fn other_pressure(
            &mut self,
            m: &mut StarModel,
        ) -> Result<(), StarError> {
            self.calls += 1;
            if self.fail {
                return Err(StarError::InvalidInput(String::from("hook")));
            }
            let mut val = 0.0;
            for e in &mut m.aux.extra_pressure {
                val += 1.0e3;
                e.val = val;
            }
            Ok(())
        }
    }

    let dir = TempTestDir::new("use_other_pressure");
    let path = dir.path().join("inlist_use_other_pressure");
    fs::write(
        &path,
        "&star_job\n/\n&controls\n  use_other_pressure = .true.\n/\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&path).expect("supported control");
    assert!(bundle.controls.use_other_pressure);
    assert_eq!(bundle.validation_report.unsupported_controls.len(), 0);
    assert!(!StarControls::default().use_other_pressure);

    let mut model = pra_zams_ready();
    let dt = 1.0e3;
    let mut hook = PressureHook {
        calls: 0,
        fail: false,
    };
    spyres_star::apply_step_pre_physics_with_extras(&mut model, dt, &mut hook)
        .expect("flag off");
    assert_eq!(hook.calls, 0);

    model.override_controls_with("test:evolve_driver_618", "test setup", |__cfg| {
        __cfg.use_other_pressure = true;
    }).unwrap();
    spyres_star::apply_step_pre_physics_with_extras(&mut model, dt, &mut hook)
        .expect("custom other_pressure");
    assert_eq!(hook.calls, 1);
    assert_eq!(model.aux.extra_pressure.len(), model.nz);
    let mut expected_last = 0.0;
    for _ in 0..model.nz {
        expected_last += 1.0e3;
    }
    assert_eq!(model.aux.extra_pressure[model.nz - 1].val, expected_last);

    let mut default_extras = DefaultStarExtras;
    spyres_star::apply_step_pre_physics_with_extras(
        &mut model,
        dt,
        &mut default_extras,
    )
    .expect("default other_pressure");
    assert!(
        model
            .aux
            .extra_pressure
            .iter()
            .all(|e| e.val.to_bits() == 0
                && e.d1.iter().all(|d| d.to_bits() == 0))
    );

    hook.fail = true;
    let err = spyres_star::apply_step_pre_physics_with_extras(
        &mut model, dt, &mut hook,
    )
    .expect_err("hook ierr fails the step");
    assert!(matches!(err, StarError::ConvergenceFailure(_)), "{err:?}");
}
