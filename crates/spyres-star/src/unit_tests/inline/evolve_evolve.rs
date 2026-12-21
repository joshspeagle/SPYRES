// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `evolve/evolve.rs` (`#[cfg(test)] #[path]`).

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::controls::{StarControls, StarError, StarJobControls};
use crate::init::job_init::init_or_update_model_from_bundle;
use crate::init::zams::load_zams_model;
use crate::inlist::parser::InlistBundle;
use crate::io::history::star_get_history_output;
use crate::io::report::eval_surf_avg_rotation_info;
use crate::state::aux_hooks::StepHistoryScalars;

struct TempDirGuard(std::path::PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn init_from_cached_mod(
    tag: &str,
    rel_mod: &str,
    inlist_body: &str,
    dt_next: f64,
) -> Option<StarModel> {
    let mod_path = spyres_utils::require_mesa_test_input_path(rel_mod)?;
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = TempDirGuard(
        std::env::temp_dir()
            .join(format!("spyres_w781_{tag}_{}_{seq}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).expect("create temp model dir");
    std::fs::copy(&mod_path, dir.0.join("saved.mod"))
        .expect("copy cached .mod");
    std::fs::write(dir.0.join("inlist"), inlist_body)
        .expect("write strict inlist");
    let bundle = InlistBundle::from_file_in_case_dir(&dir.0, "inlist")
        .expect("strict parse of test inlist");
    let mut extras = DefaultStarExtras;
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init rotating model from .mod");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.hot_wind_scheme = String::from("other");
        ctl_mut.cool_wind_rgb_scheme = String::from("other");
        ctl_mut.cool_wind_agb_scheme = String::from("other");
        ctl_mut.use_other_wind = true;
        ctl_mut.mix_wind.rotational_mdot_boost_fac = 1.0e10;
        ctl_mut.mix_wind.rotational_mdot_kh_fac = 1.0e10;
        ctl_mut.mix_wind.max_mdot_jump_for_rotation = 1.0e10;
        ctl_mut.mix_wind.max_rotational_mdot_boost = 1.0e4;
    }).unwrap();
    model.dt_next = dt_next;
    Some(model)
}

fn load_15m_dynamo_rotating() -> Option<StarModel> {
    init_from_cached_mod(
        "15m",
        "star/test_suite/15M_dynamo/standard_he_burn.mod",
        "&star_job\n\
           load_saved_model = .true.\n\
           load_model_filename = 'saved.mod'\n\
        /\n\
        &eos\n\
        /\n\
        &kap\n\
           use_type2_opacities = .true.\n\
           Zbase = 0.02d0\n\
        /\n\
        &controls\n\
           initial_mass = 15d0\n\
           initial_z = 0.02d0\n\
           hot_wind_full_on_T = 1d0\n\
           cool_wind_full_on_T = 0d0\n\
           mdot_omega_power = 0.43d0\n\
           am_nu_visc_factor = 0d0\n\
           am_D_mix_factor = 0.0333333333333333d0\n\
           D_DSI_factor = 0d0\n\
           D_SH_factor = 1d0\n\
           D_SSI_factor = 1d0\n\
           D_ES_factor = 1d0\n\
           D_GSF_factor = 1d0\n\
           D_ST_factor = 1d0\n\
           am_nu_ST_factor = 10d0\n\
           use_Ledoux_criterion = .true.\n\
           use_gold2_tolerances = .true.\n\
        /\n",
        1.0e2 * SECYER,
    )
}

struct FixedOtherWindExtras {
    wind_msun_yr: f64,
    wind_calls: AtomicUsize,
}

impl StarExtras for FixedOtherWindExtras {
    fn other_wind(
        &self,
        _m: &StarModel,
        _l: f64,
        _ms: f64,
        _r: f64,
        _t: f64,
    ) -> Result<Option<f64>, StarError> {
        self.wind_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Some(self.wind_msun_yr))
    }
}

struct FailFirstTryTorqueExtras {
    wind_msun_yr: f64,
    wind_calls: AtomicUsize,
    torque_calls: AtomicUsize,
}

impl StarExtras for FailFirstTryTorqueExtras {
    fn other_wind(
        &self,
        _m: &StarModel,
        _l: f64,
        _ms: f64,
        _r: f64,
        _t: f64,
    ) -> Result<Option<f64>, StarError> {
        self.wind_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Some(self.wind_msun_yr))
    }

    fn other_torque_implicit(
        &mut self,
        _m: &mut StarModel,
    ) -> Result<(), StarError> {
        if self.torque_calls.fetch_add(1, Ordering::SeqCst) == 0 {
            return Err(StarError::ConvergenceFailure(String::from(
                "synthetic first-try torque failure",
            )));
        }
        Ok(())
    }
}

struct ImplicitWindRotExtras {
    wind_calls: AtomicUsize,
}

impl StarExtras for ImplicitWindRotExtras {
    fn other_wind(
        &self,
        _m: &StarModel,
        _l: f64,
        _ms: f64,
        _r: f64,
        _t: f64,
    ) -> Result<Option<f64>, StarError> {
        let n = self.wind_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Some(if n == 0 { 1.0e-8 } else { 2.0e-8 }))
    }
}

#[test]
fn test_781_rotational_mdot_boost_defaults_and_routine_resets() {
    assert_eq!(
        StepHistoryScalars::default()
            .rotational_mdot_boost_old
            .to_bits(),
        0.0_f64.to_bits()
    );

    // Routine-level check (`evolve.f90:316, 1830-1852`): entry resets
    // stale boost even when `prepare_for_new_step` terminates early on
    // `dt_next <= 0` (`dt_is_zero`) before reaching `set_mdot` (`:427`).
    let mut z = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    z.dt = 0.0;
    z.dt_next = 0.0;
    z.aux.step_hist.rotational_mdot_boost_old = 7.5;
    let err_lim = star_evolve_step(&mut z, true, true, true)
        .expect_err("prepare_for_new_step dt_is_zero termination");
    assert!(
        matches!(
            err_lim,
            StarError::Terminated { ref reason, .. } if reason == "dt_is_zero"
        ),
        "expected dt_is_zero termination, got {err_lim:?}"
    );
    assert_eq!(
        z.aux.step_hist.rotational_mdot_boost_old.to_bits(),
        0.0_f64.to_bits()
    );

    // Non-rotating zero-wind step clears stale boost in `rotational_mdot_boost`
    // and `reset_state_for_mdot_redo` leaves the field untouched.
    z.dt = 1.0e11;
    z.dt_next = 1.0e11;
    z.aux.step_hist.rotational_mdot_boost_old = 4.25;
    let rep_z = star_evolve_step(&mut z, true, true, true)
        .expect("1 Msun zero-wind step");
    assert!(rep_z.converged);
    assert_eq!(
        star_get_history_output(&z, "rotational_mdot_boost")
            .expect("zero-wind boost")
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        star_get_history_output(&z, "log_rotational_mdot_boost")
            .expect("zero-wind log boost")
            .to_bits(),
        spyres_math::safe_log10(0.0).to_bits()
    );
    let dt_saved = z.dt;
    let dt_old_saved = z.dt_old;
    let ratio_saved = z.dt_limit_ratio_old;
    z.aux.step_hist.rotational_mdot_boost_old = 3.25;
    reset_state_for_mdot_redo(
        &mut z,
        dt_saved,
        dt_old_saved,
        ratio_saved,
        -1.0e20,
    )
    .expect("reset_state_for_mdot_redo");
    assert_eq!(
        z.aux.step_hist.rotational_mdot_boost_old.to_bits(),
        3.25_f64.to_bits()
    );
}

#[test]
fn test_781_rotational_mdot_boost_sets_and_clears_on_rotating_model() {
    // End-to-end rotating model (`15M_dynamo/standard_he_burn.mod`):
    // initial `rotational_mdot_boost == 0.0`, Step 1 wind -> boost > 1.0,
    // Step 2 no-wind -> boost resets to `0.0` (`-99` in log10).
    let Some(mut model) = load_15m_dynamo_rotating() else {
        return;
    };
    assert_eq!(
        star_get_history_output(&model, "rotational_mdot_boost")
            .expect("init boost")
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        star_get_history_output(&model, "log_rotational_mdot_boost")
            .expect("init log boost")
            .to_bits(),
        spyres_math::safe_log10(0.0).to_bits()
    );

    let v_vc_1 = eval_surf_avg_rotation_info(&model).v_div_v_crit;
    assert!(
        v_vc_1 > 0.0,
        "expected rotating 15M_dynamo v/vc > 0, got {v_vc_1}"
    );
    let expected_boost_1 = spyres_math::pow(
        (1.0 - v_vc_1).max(1.0e-22),
        -model.controls.mix_wind.mdot_omega_power,
    );
    let mut extras = FixedOtherWindExtras {
        wind_msun_yr: 1.0e-6,
        wind_calls: AtomicUsize::new(0),
    };
    let rep1 =
        star_evolve_step_with_extras(&mut model, true, true, true, &mut extras)
            .expect("15M_dynamo step 1 with wind");
    assert!(rep1.converged);
    let boost_1 = star_get_history_output(&model, "rotational_mdot_boost")
        .expect("step 1 boost");
    assert!(boost_1 > 1.0, "expected boost > 1.0, got {boost_1}");
    assert!(
        (boost_1 - expected_boost_1).abs() <= 1.0e-6 * expected_boost_1,
        "got {boost_1}, expected {expected_boost_1}"
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_wind = false;
        ctl_mut.mix_wind.hot_wind_scheme.clear();
        ctl_mut.cool_wind_rgb_scheme.clear();
        ctl_mut.cool_wind_agb_scheme.clear();
        ctl_mut.mass_change = 0.0;
        ctl_mut.mix_wind.min_wind = 0.0;
    }).unwrap();
    let mut def_ex = DefaultStarExtras;
    let rep2 =
        star_evolve_step_with_extras(&mut model, true, true, true, &mut def_ex)
            .expect("15M_dynamo step 2 without wind");
    assert!(rep2.converged);
    assert_eq!(
        star_get_history_output(&model, "rotational_mdot_boost")
            .expect("step 2 boost")
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        star_get_history_output(&model, "log_rotational_mdot_boost")
            .expect("step 2 log boost")
            .to_bits(),
        spyres_math::safe_log10(0.0).to_bits()
    );
}

#[test]
fn test_781_rotational_mdot_boost_resets_on_retry() {
    // 1. Try 1 has `dt = 2 yr > mass_change_full_off_dt = 1.5 yr` and applies
    //    `rotation_enhancement`; Try 1 fails on call 0 of `other_torque_implicit`
    //    (`solve_omega_mix.f90:201-208`). Try 2 resets `rotational_mdot_boost = 0`
    //    (`evolve.f90:316`), halves `dt` to `1 yr <= 1.5 yr` -> zero wind
    //    (`winds.f90:202`), and with zeroed `am_nu_{omega,j}` runs `min_steps = 4`
    //    substeps x 1 `solve_loop` iter (`solve_omega_mix.f90:63,172,241-258`)
    //    so `wind_calls == 2` and `torque_calls == 5`.
    let Some(mut retry_m) = load_15m_dynamo_rotating() else {
        return;
    };
    retry_m.dt_next = 2.0 * SECYER;
    retry_m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_torque_implicit = true;
        ctl_mut.mix_wind.premix_omega = false;
        ctl_mut.mix_wind.recalc_mixing_info_each_substep = false;
        ctl_mut.mix_wind.am_nu_omega_non_rot_factor = 0.0;
        ctl_mut.mix_wind.am_nu_omega_rot_factor = 0.0;
        ctl_mut.mix_wind.am_nu_j_non_rot_factor = 0.0;
        ctl_mut.mix_wind.am_nu_j_rot_factor = 0.0;
        ctl_mut.ts_stop.timestep_factor_for_retries = 0.5;
        ctl_mut.mix_wind.mass_change_full_on_dt = 2.0 * SECYER;
        ctl_mut.mix_wind.mass_change_full_off_dt = 1.5 * SECYER;
    }).unwrap();
    let mut retry_ex = FailFirstTryTorqueExtras {
        wind_msun_yr: 1.0e-6,
        wind_calls: AtomicUsize::new(0),
        torque_calls: AtomicUsize::new(0),
    };
    let rep = star_evolve_step_with_extras(
        &mut retry_m,
        true,
        true,
        true,
        &mut retry_ex,
    )
    .expect("retry succeeds on second try");
    assert_eq!(rep.retries, 1);
    assert_eq!(retry_ex.wind_calls.load(Ordering::SeqCst), 2);
    assert_eq!(retry_ex.torque_calls.load(Ordering::SeqCst), 5);
    assert_eq!(
        star_get_history_output(&retry_m, "rotational_mdot_boost")
            .expect("retry boost")
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        star_get_history_output(&retry_m, "log_rotational_mdot_boost")
            .expect("retry log boost")
            .to_bits(),
        spyres_math::safe_log10(0.0).to_bits()
    );
}

#[test]
fn test_781_rotational_mdot_boost_updates_on_iwind() {
    // Try 1 calls `other_wind = 1e-8` (`evolve.f90:427`, `mstar_dot < 0` so
    // `iwind` is active per `controls.defaults:5254`); `iwind` calls
    // `set_mdot` (`evolve.f90:801`) with `2e-8` on attempt 0
    // (`RedoWithMdot`) and converges on attempt 1 (`Accept`), giving
    // `wind_calls == 3` and keeping the updated end-of-step `boost`
    // instead of restoring `boost_before_iwind`.
    let Some(mut iw) = load_15m_dynamo_rotating() else {
        return;
    };
    iw.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_tries_for_implicit_wind = 3;
        ctl_mut.iwind_tolerance = 1.0e-3;
        ctl_mut.iwind_lambda = 1.0;
        ctl_mut.mix_wind.max_mdot_redo_cnt = 3;
    }).unwrap();
    let mut iw_ex = ImplicitWindRotExtras {
        wind_calls: AtomicUsize::new(0),
    };
    // Every `set_mdot` of the step reads the stored
    // `s% v_div_v_crit_avg_surf` (`winds.f90:438`). The load's `do_report`
    // stored it (`read_model.f90:198`, `report.f90:211`); the implicit-wind
    // `set_mdot` (`evolve.f90:801`) runs before that loop's
    // `set_surf_avg_rotation_info` (`evolve.f90:847`), so all three calls
    // read the value stored at the load.
    let v_div_v_crit_stored = iw.aux.surf_avg_rot.v_div_v_crit;
    let p1 = star_evolve_step_part1(&mut iw, true, true, true, &mut iw_ex)
        .expect("iwind part1");
    let boost_before_iwind = iw.aux.step_hist.rotational_mdot_boost_old;
    assert!(boost_before_iwind > 1.0);
    let out = star_evolve_step_part2(&mut iw, p1, true, true, true, &mut iw_ex)
        .expect("iwind part2");
    assert!(
        matches!(out, StarStepAttemptOutcome::Converged(_)),
        "expected Converged, got {out:?}"
    );
    assert_eq!(iw_ex.wind_calls.load(Ordering::SeqCst), 3);
    let expected_iw_boost = spyres_math::pow(
        (1.0 - v_div_v_crit_stored).max(1.0e-22),
        -iw.controls.mix_wind.mdot_omega_power,
    );
    let got_iw_boost = star_get_history_output(&iw, "rotational_mdot_boost")
        .expect("iwind boost");
    assert!(
        got_iw_boost > 1.0,
        "expected iwind boost > 1.0, got {got_iw_boost}"
    );
    assert_eq!(
        got_iw_boost.to_bits(),
        boost_before_iwind.to_bits(),
        "every set_mdot of the step reads the same stored v_div_v_crit"
    );
    assert!(
        (got_iw_boost - expected_iw_boost).abs() <= 1.0e-12 * expected_iw_boost,
        "got {got_iw_boost}, expected {expected_iw_boost}"
    );
}

#[test]
fn test_floor_to_i32_matches_cvttsd2si_floor_sequence() {
    // `evolve.o` `pick_next_timestep+0x89d6`: `cvttsd2si` then minus one
    // when below the truncation or unordered, in 32-bit wrapping arithmetic.
    assert_eq!(super::floor_to_i32(2.0), 2);
    assert_eq!(super::floor_to_i32(2.5), 2);
    assert_eq!(super::floor_to_i32(-0.5), -1);
    assert_eq!(super::floor_to_i32(-3.0), -3);
    // `remaining_years = 1d99` (no `max_age*` set): `INT_MIN`
    // (`star/private/evolve.f90:2098-2102`).
    assert_eq!(super::floor_to_i32(1.0e99), i32::MIN);
    // Below `INT_MIN` the subtraction wraps.
    assert_eq!(super::floor_to_i32(-1.0e99), i32::MAX);
    assert_eq!(super::floor_to_i32(f64::NAN), i32::MAX);
}

fn zams_1m() -> StarModel {
    load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams")
}

/// `do_evolve_step_part1` counts every try as an attempt and a `retry` as a
/// retry; `do_evolve_step_part2` counts `retry` as a retry and anything else
/// as finished, with the relax counters following while `doing_relax`
/// (`star/private/evolve.f90:72-83, 480-492`); `history.f90:1557-1559`
/// reports steps taken as attempts minus retries minus redos.
#[test]
fn test_step_counters_follow_part1_and_part2_outcomes_and_relax_flag() {
    let mut m = zams_1m();
    count_step_part1(&mut m, false);
    count_step_part2(&mut m, false);
    count_step_part1(&mut m, true);
    m.aux.doing_relax = true;
    count_step_part1(&mut m, false);
    count_step_part2(&mut m, true);
    let sh = &m.aux.step_hist;
    assert_eq!(sh.total_step_attempts, 3);
    assert_eq!(sh.total_step_retries, 2);
    assert_eq!(sh.total_step_redos, 0);
    assert_eq!(sh.total_steps_finished, 1);
    assert_eq!(sh.total_relax_step_attempts, 1);
    assert_eq!(sh.total_relax_step_retries, 1);
    assert_eq!(sh.total_relax_steps_finished, 0);
    let saved = StepCounters::take(&m);
    m.aux.step_hist = StepHistoryScalars::default();
    saved.put(&mut m);
    assert_eq!(m.aux.step_hist.total_step_attempts, 3);
    assert_eq!(m.aux.step_hist.total_relax_step_retries, 1);
}

/// `is_bad(s% dt)` and `timestep_hold > model_number + 10000` are
/// `mesa_error` stops, and `u_flag .and. v_flag` terminates the try
/// (`star/private/evolve.f90:57-60, 323-331`).
#[test]
fn test_step_entry_checks_stop_on_bad_dt_and_hold_and_terminate_on_u_and_v() {
    let mut m = zams_1m();
    m.dt = 1.0;
    assert!(do_step_part1_entry_checks(&m).is_ok());
    m.dt = f64::NAN;
    assert!(matches!(
        do_step_part1_entry_checks(&m),
        Err(StarError::InvalidInput(_))
    ));
    m.dt = 1.0;
    m.aux.step_hist.timestep_hold = m.model_number as i64 + 10001;
    assert!(matches!(
        do_step_part1_entry_checks(&m),
        Err(StarError::InvalidInput(_))
    ));
    m.aux.step_hist.timestep_hold = m.model_number as i64 + 10000;
    assert!(do_step_part1_entry_checks(&m).is_ok());
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = true;
        ctl_mut.v_flag = true;
    }).unwrap();
    assert!(matches!(
        do_step_part1_entry_checks(&m),
        Err(StarError::Terminated { .. })
    ));
}

/// On the first model of a run every try stores `initial_timestep`,
/// `initial_L_center`, `initial_R_center` and `initial_v_center` and sets
/// `timestep_hold = -111` (`star/private/evolve.f90:366-370`); the per-try
/// resets clear `retry_message` and `have_mixing_info`
/// (`star/private/evolve.f90:313-320`).
#[test]
fn test_first_model_info_and_try_resets_set_upstream_values() {
    let mut m = zams_1m();
    m.doing_first_model_of_run = true;
    m.dt_next = 123.0;
    m.r_center = 4.0;
    set_first_model_of_run_info(&mut m, false);
    assert_eq!(
        m.aux.step_hist.initial_timestep.to_bits(),
        123.0_f64.to_bits()
    );
    assert_eq!(
        m.aux.step_hist.initial_r_center.to_bits(),
        4.0_f64.to_bits()
    );
    assert_eq!(m.aux.step_hist.timestep_hold, -111);
    m.doing_first_model_of_run = false;
    m.dt_next = 5.0;
    set_first_model_of_run_info(&mut m, false);
    assert_eq!(
        m.aux.step_hist.initial_timestep.to_bits(),
        123.0_f64.to_bits()
    );
    m.retry_message = String::from("x");
    m.aux.mixing.have_mixing_info = true;
    m.aux.mixing.okay_to_set_mixing_info = false;
    do_step_part1_try_resets(&mut m);
    assert_eq!(m.retry_message, "");
    assert!(!m.aux.mixing.have_mixing_info);
    assert!(m.aux.mixing.okay_to_set_mixing_info);
}

/// `set_current_to_old` leaves `time` and `eps_mdot` alone, restores `Teff`
/// even when `Teff_old` is not positive, and ends with `need_to_setvars`
/// (`star/private/evolve_support.f90:147-238`).
#[test]
fn test_set_current_to_old_keeps_time_and_eps_mdot_and_needs_setvars() {
    let mut m = zams_1m();
    m.save_old_values();
    m.aux.step_hist.teff_old = 0.0;
    m.time_sec = 7.0;
    m.eps_mdot.fill(3.0);
    m.aux.need_to_setvars = false;
    restore_from_old(&mut m).expect("set_current_to_old");
    assert_eq!(m.time_sec.to_bits(), 7.0_f64.to_bits());
    assert!(m.eps_mdot.iter().all(|v| v.to_bits() == 3.0_f64.to_bits()));
    assert_eq!(m.teff.to_bits(), 0.0_f64.to_bits());
    assert!(m.aux.need_to_setvars);
}

fn latch_with(m: &mut StarModel) -> Result<(bool, i32), StarError> {
    let (mut hist, mut prof, mut prio) = (false, false, 0_i32);
    latch_report_flags_after_limit_outcome(
        m,
        &LimitCheckOutcome::KeepGoing,
        &mut hist,
        &mut prof,
        &mut prio,
        &DefaultStarExtras,
    )?;
    Ok((prof, prio))
}

/// `model_number == profile_model` or `doing_first_model_of_run`
/// short-circuits the `.or.` chain, so `mod(model_number,
/// priority_profile_interval)` is never evaluated and a zero interval sets
/// phase priority without error (`star/private/do_one_utils.f90:1526-1533`,
/// `do_one_utils.o` 0x981c-0x9843).
#[test]
fn test_profile_priority_short_circuits_before_zero_priority_interval_mod() {
    let mut m = zams_1m();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.history_interval = 1;
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.priority_profile_interval = 0;
        ctl_mut.output.profile_interval = 50;
    }).unwrap();
    m.doing_first_model_of_run = false;
    m.model_number = 7;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.profile_model = 7;
    }).unwrap();
    assert_eq!(latch_with(&mut m).expect("profile_model"), (true, 2));
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.profile_model = -1;
    }).unwrap();
    m.doing_first_model_of_run = true;
    assert_eq!(latch_with(&mut m).expect("first model"), (true, 2));
    // Not on a profile_interval model: no mod by the priority interval.
    m.doing_first_model_of_run = false;
    assert_eq!(latch_with(&mut m).expect("off interval"), (false, 0));
}

/// On a `profile_interval` model that is neither `profile_model` nor the
/// first model, upstream divides by `priority_profile_interval` with no
/// guard (`do_one_utils.o` 0x9904); zero is an explicit error (#169), and a
/// negative interval is a signed `mod` (`star/private/do_one_utils.f90:1530-1532`).
#[test]
fn test_zero_priority_profile_interval_on_mod_path_is_an_explicit_error() {
    let mut m = zams_1m();
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.history_interval = 1;
        ctl_mut.output.write_profiles_flag = true;
        ctl_mut.output.profile_interval = 50;
        ctl_mut.output.profile_model = -1;
    }).unwrap();
    m.doing_first_model_of_run = false;
    m.model_number = 100;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.priority_profile_interval = 0;
    }).unwrap();
    assert!(matches!(
        latch_with(&mut m),
        Err(StarError::InvalidInput(_))
    ));
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.priority_profile_interval = -100;
    }).unwrap();
    assert_eq!(latch_with(&mut m).expect("negative interval"), (true, 2));
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.priority_profile_interval = 30;
    }).unwrap();
    assert_eq!(latch_with(&mut m).expect("not a multiple"), (true, 1));
}

/// `star_evolve_step` is `star_evolve_step_part1` and then, on
/// `keep_going`, `star_evolve_step_part2` (`star/public/star_lib.f90:541-563`):
/// `star_evolve_step_once` leaves the model bit-identical to calling the two
/// parts with the same remesh and operator-split choices.
#[test]
fn test_star_evolve_step_once_equals_part1_then_part2_bit_for_bit() {
    let dt = 1.0e3 * 3.15576e7;
    let mut a = zams_1m();
    a.dt_next = dt;
    let mut b = zams_1m();
    b.dt_next = dt;
    let mut ex_a = DefaultStarExtras;
    let mut ex_b = DefaultStarExtras;
    let out = star_evolve_step_once(&mut a, true, &mut ex_a).expect("once");
    assert!(
        matches!(out, StarEvolveStepResult::KeepGoing(_)),
        "expected keep_going, got {out:?}"
    );
    let do_remesh = b.controls.okay_to_remesh;
    let op_split_burn = b.controls.op_split_burn;
    let p1 = star_evolve_step_part1(&mut b, true, true, do_remesh, &mut ex_b)
        .expect("part1");
    let p2 =
        star_evolve_step_part2(&mut b, p1, true, op_split_burn, true, &mut ex_b)
            .expect("part2");
    assert!(matches!(p2, StarStepAttemptOutcome::Converged(_)));
    assert_eq!(a.nz, b.nz);
    let bits = |m: &StarModel| -> Vec<u64> {
        m.ln_t[..m.nz]
            .iter()
            .chain(m.lnd[..m.nz].iter())
            .map(|x| x.to_bits())
            .collect()
    };
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(a.dt.to_bits(), b.dt.to_bits());
}

#[test]
fn test_xtra_arrays_copy_on_new_generation_and_rollback_on_restore_from_old() {
    let mut m = zams_1m();
    m.aux.step_hist.ixtra[1] = 4;
    m.aux.step_hist.xtra[7] = 12.5;
    m.aux.step_hist.lxtra[0] = true;
    m.save_old_values();
    assert_eq!(m.aux.step_hist.ixtra_old[1], 4);
    assert_eq!(m.aux.step_hist.xtra_old[7].to_bits(), 12.5_f64.to_bits());
    assert!(m.aux.step_hist.lxtra_old[0]);

    m.aux.step_hist.ixtra[1] = 99;
    m.aux.step_hist.xtra[7] = -3.0;
    m.aux.step_hist.lxtra[0] = false;
    restore_from_old(&mut m).expect("restore_from_old");
    assert_eq!(m.aux.step_hist.ixtra[1], 4);
    assert_eq!(m.aux.step_hist.xtra[7].to_bits(), 12.5_f64.to_bits());
    assert!(m.aux.step_hist.lxtra[0]);
}

#[test]
fn test_942_remesh_runs_when_okay_to_remesh_even_if_mesh_delta_coeff_is_zero()
{
    let mut m = zams_1m();
    m.doing_first_model_of_run = false;
    m.dt_next = 1.0e5 * spyres_const::SECYER;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.okay_to_remesh = true;
        ctl_mut.mesh_delta_coeff = 0.0;
    }).unwrap();
    let mut extras = DefaultStarExtras;
    let err = star_evolve_step_once(&mut m, true, &mut extras)
        .expect_err("non-positive mesh_delta_coeff still enters adjust_mesh");
    assert!(matches!(err, StarError::InvalidInput(_)), "got {err:?}");
    assert!(
        err.to_string().contains("max_dq")
            && err.to_string().contains("min_dq"),
        "expected mesh_plan max_dq < min_dq error, got {err}"
    );
    assert_eq!(
        m.aux.step_hist.result_reason,
        crate::state::aux_hooks::ResultReason::AdjustMeshFailed
    );
}

fn write_alt8_net(dir: &std::path::Path) {
    // 8 isotopes (`species == 8`, equal to `basic.net`, swapping `mg24` -> `ne22`).
    let body = "\
add_isos(
    h1
    he3
    he4
    c12
    n14
    o16
    ne20
    ne22
)
add_reactions(
    rpp_to_he3
    r_he3_he3_to_h1_h1_he4
)
";
    std::fs::write(dir.join("alt8.net"), body).expect("write alt8.net");
}

struct RetryMutateBeforeHook {
    calls: AtomicUsize,
    action: Box<
        dyn Fn(&mut StarModel, usize) -> Result<ExtrasDirective, StarError>
            + Send
            + Sync,
    >,
}

impl crate::state::aux_hooks::OtherBeforeStructBurnMix
    for RetryMutateBeforeHook
{
    fn call(
        &self,
        model: &mut StarModel,
        _dt: f64,
    ) -> Result<ExtrasDirective, StarError> {
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        (self.action)(model, idx)
    }
}

#[test]
fn test_1923_equal_species_change_net_sets_flag_and_blocks_retry_mesh_restore()
{
    let dir = TempDirGuard(
        std::env::temp_dir()
            .join(format!("spyres_1923_eq_net_{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).expect("create temp dir");
    write_alt8_net(&dir.0);

    // 1. `star_evolve_step_part1` clears `prev_mesh_species_or_nvar_hydro_changed`
    //    when capturing `prev_mesh_*` on a first try (`prepare_new_step = true`),
    //    and leaves it untouched on `!first_try`.
    let mut m_p1 = zams_1m();
    m_p1.dt_next = 1.0e2 * spyres_const::SECYER;
    m_p1.set_prev_mesh_species_or_nvar_hydro_changed(true);
    let mut ex_p1 = DefaultStarExtras;
    let _ = star_evolve_step_part1(&mut m_p1, true, true, false, &mut ex_p1)
        .expect("part1 first try");
    assert!(!m_p1.prev_mesh_species_or_nvar_hydro_changed());

    m_p1.set_prev_mesh_species_or_nvar_hydro_changed(true);
    let _ = star_evolve_step_part1(&mut m_p1, false, true, false, &mut ex_p1)
        .expect("part1 retry try");
    assert!(
        m_p1.prev_mesh_species_or_nvar_hydro_changed(),
        "retry attempt in part1 must preserve prev_mesh_species_or_nvar_hydro_changed"
    );

    // 2. Full-step retry after an equal-species `change_net` must block
    //    `restore_mesh_on_retry` from restoring `pre_remesh_model` / `prev_mesh_dq`.
    let mut m = zams_1m();
    m.doing_first_model_of_run = false;
    m.dt_next = 1.0e2 * spyres_const::SECYER;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.restore_mesh_on_retry = true;
        ctl_mut.okay_to_remesh = true;
        ctl_mut.mesh_delta_coeff = 0.2;
        ctl_mut.max_number_retries = 3;
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();

    let pre_remesh_nz = m.nz;
    let pre_species = m.species;
    let post_remesh_nz_seen = std::sync::Arc::new(AtomicUsize::new(0));
    let retry_nz_seen = std::sync::Arc::new(AtomicUsize::new(0));
    let net_dir = dir.0.clone();
    let post_seen_c = std::sync::Arc::clone(&post_remesh_nz_seen);
    let retry_seen_c = std::sync::Arc::clone(&retry_nz_seen);

    m.aux.other_before_struct_burn_mix = Some(
        crate::state::aux_hooks::OtherBeforeStructBurnMixHandle::new(
            RetryMutateBeforeHook {
                calls: AtomicUsize::new(0),
                action: Box::new(move |model, idx| {
                    if idx == 0 {
                        assert!(
                            !model.prev_mesh_species_or_nvar_hydro_changed()
                        );
                        assert_ne!(
                            model.nz, pre_remesh_nz,
                            "mesh_delta_coeff=0.2 must remesh ZAMS"
                        );
                        post_seen_c.store(model.nz, Ordering::SeqCst);
                        crate::micro::micro::change_model_network_with_adjust(
                            model,
                            "alt8.net",
                            Some(&net_dir),
                            false,
                        )?;
                        assert_eq!(model.species, pre_species);
                        assert_eq!(model.iso_names[7], "ne22");
                        assert!(model.prev_mesh_species_or_nvar_hydro_changed());
                        Ok(ExtrasDirective::Retry)
                    } else {
                        assert!(
                            model.prev_mesh_species_or_nvar_hydro_changed(),
                            "flag must persist across retry"
                        );
                        retry_seen_c.store(model.nz, Ordering::SeqCst);
                        assert_eq!(model.job.net_name, "alt8.net");
                        assert_eq!(model.iso_names[7], "ne22");
                        Ok(ExtrasDirective::KeepGoing)
                    }
                }),
            },
        ),
    );

    let op_split = m.controls.op_split_burn;
    let rep =
        star_evolve_step(&mut m, true, op_split, true).expect("step recovers");
    assert_eq!(rep.retries, 1);
    let post_nz = post_remesh_nz_seen.load(Ordering::SeqCst);
    let retry_nz = retry_nz_seen.load(Ordering::SeqCst);
    assert_eq!(
        retry_nz, post_nz,
        "equal-species change_net must block pre_remesh_model rollback on retry"
    );
    assert!(m.prev_mesh_species_or_nvar_hydro_changed());

    // Starting the next step clears the flag cleanly.
    let mut extras = DefaultStarExtras;
    let _ = star_evolve_step_part1(&mut m, true, true, false, &mut extras)
        .expect("next step start");
    assert!(!m.prev_mesh_species_or_nvar_hydro_changed());
}

#[test]
fn test_1923_non_net_retry_restores_prev_mesh_and_nvar_hydro_change_blocks_it()
{
    // A. Non-net retry with remesh restores `pre_remesh_model`.
    let mut m_ok = zams_1m();
    m_ok.doing_first_model_of_run = false;
    m_ok.dt_next = 1.0e2 * spyres_const::SECYER;
    m_ok.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.restore_mesh_on_retry = true;
        ctl_mut.okay_to_remesh = true;
        ctl_mut.mesh_delta_coeff = 0.2;
        ctl_mut.max_number_retries = 3;
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    let pre_remesh_nz = m_ok.nz;
    let retry_nz_ok = std::sync::Arc::new(AtomicUsize::new(0));
    let retry_nz_ok_c = std::sync::Arc::clone(&retry_nz_ok);
    m_ok.aux.other_before_struct_burn_mix = Some(
        crate::state::aux_hooks::OtherBeforeStructBurnMixHandle::new(
            RetryMutateBeforeHook {
                calls: AtomicUsize::new(0),
                action: Box::new(move |model, idx| {
                    if idx == 0 {
                        assert_ne!(model.nz, pre_remesh_nz);
                        Ok(ExtrasDirective::Retry)
                    } else {
                        assert!(
                            !model.prev_mesh_species_or_nvar_hydro_changed()
                        );
                        retry_nz_ok_c.store(model.nz, Ordering::SeqCst);
                        Ok(ExtrasDirective::KeepGoing)
                    }
                }),
            },
        ),
    );
    let op_split_ok = m_ok.controls.op_split_burn;
    let rep_ok =
        star_evolve_step(&mut m_ok, true, op_split_ok, true).expect("retry ok");
    assert_eq!(rep_ok.retries, 1);
    assert_eq!(retry_nz_ok.load(Ordering::SeqCst), pre_remesh_nz);

    // B. Un-remeshed non-net retry restores unperturbed `prev_mesh_dq` into `dq_old`.
    let mut m_dq = zams_1m();
    m_dq.doing_first_model_of_run = false;
    m_dq.dt_next = 1.0e2 * spyres_const::SECYER;
    m_dq.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.restore_mesh_on_retry = true;
        ctl_mut.okay_to_remesh = false;
        ctl_mut.max_number_retries = 3;
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    let expected_dq0 = m_dq.dq[0];
    let seen_dq0 = std::sync::Arc::new(std::sync::Mutex::new(0.0_f64));
    let seen_dq0_c = std::sync::Arc::clone(&seen_dq0);
    m_dq.aux.other_before_struct_burn_mix = Some(
        crate::state::aux_hooks::OtherBeforeStructBurnMixHandle::new(
            RetryMutateBeforeHook {
                calls: AtomicUsize::new(0),
                action: Box::new(move |model, idx| {
                    if idx == 0 {
                        model.dq_old[0] = 0.5;
                        Ok(ExtrasDirective::Retry)
                    } else {
                        *seen_dq0_c.lock().expect("lock") = model.dq_old[0];
                        Ok(ExtrasDirective::KeepGoing)
                    }
                }),
            },
        ),
    );
    let op_split_dq = m_dq.controls.op_split_burn;
    let rep_dq = star_evolve_step(&mut m_dq, false, op_split_dq, true)
        .expect("dq retry ok");
    assert_eq!(rep_dq.retries, 1);
    assert!(((*seen_dq0.lock().expect("lock")) - expected_dq0).abs() < 1.0e-12);

    // C. Mid-step `nvar_hydro` change (`set_v_flag(true)`) sets the flag and blocks
    //    `restore_mesh_on_retry` from rolling back to `pre_remesh_model`.
    let mut m_nv = zams_1m();
    m_nv.doing_first_model_of_run = false;
    m_nv.dt_next = 1.0e2 * spyres_const::SECYER;
    m_nv.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.restore_mesh_on_retry = true;
        ctl_mut.okay_to_remesh = true;
        ctl_mut.mesh_delta_coeff = 0.2;
        ctl_mut.max_number_retries = 3;
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    let pre_nv_nz = m_nv.nz;
    let post_nv_nz = std::sync::Arc::new(AtomicUsize::new(0));
    let retry_nv_nz = std::sync::Arc::new(AtomicUsize::new(0));
    let post_nv_c = std::sync::Arc::clone(&post_nv_nz);
    let retry_nv_c = std::sync::Arc::clone(&retry_nv_nz);
    m_nv.aux.other_before_struct_burn_mix = Some(
        crate::state::aux_hooks::OtherBeforeStructBurnMixHandle::new(
            RetryMutateBeforeHook {
                calls: AtomicUsize::new(0),
                action: Box::new(move |model, idx| {
                    if idx == 0 {
                        assert_ne!(model.nz, pre_nv_nz);
                        post_nv_c.store(model.nz, Ordering::SeqCst);
                        model.set_v_flag(true)?;
                        assert!(model.prev_mesh_species_or_nvar_hydro_changed());
                        Ok(ExtrasDirective::Retry)
                    } else {
                        assert!(model.prev_mesh_species_or_nvar_hydro_changed());
                        assert!(model.controls.v_flag);
                        retry_nv_c.store(model.nz, Ordering::SeqCst);
                        Ok(ExtrasDirective::KeepGoing)
                    }
                }),
            },
        ),
    );
    let op_split_nv = m_nv.controls.op_split_burn;
    let rep_nv = star_evolve_step(&mut m_nv, true, op_split_nv, true)
        .expect("nv retry ok");
    assert_eq!(rep_nv.retries, 1);
    assert_eq!(
        retry_nv_nz.load(Ordering::SeqCst),
        post_nv_nz.load(Ordering::SeqCst)
    );
}

#[test]
fn test_1923_nvar_and_species_setters_track_zero_species_transitions() {
    // 1. `set_net` from `old_species == 0` -> `new_species > 0` sets the flag
    //    per `alloc.f90:170, 214`, while reloading the same species count does not.
    let mut m = StarModel::new(
        0,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    assert_eq!(m.species, 0);
    assert!(!m.prev_mesh_species_or_nvar_hydro_changed());
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.net_name = String::from("basic.net");
    }).unwrap();
    crate::micro::micro::set_net(&mut m, "basic.net", None)
        .expect("set_net from species=0");
    assert_eq!(m.species, 8);
    assert!(m.prev_mesh_species_or_nvar_hydro_changed());

    m.set_prev_mesh_species_or_nvar_hydro_changed(false);
    crate::micro::micro::set_net(&mut m, "basic.net", None)
        .expect("reload same species count");
    assert!(!m.prev_mesh_species_or_nvar_hydro_changed());

    // 2. Hydro-var flag setters (`set_v_flag`, `set_u_flag`, `set_var_info`,
    //    `set_j_rot_flag`) track `nvar_hydro` changes even when `species == 0`.
    let mut m0 = StarModel::new(
        0,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    m0.layout = crate::controls::VarLayout::from_controls(0, &m0.controls);
    assert_eq!(m0.species, 0);

    m0.set_v_flag(true).expect("set_v_flag(true) with species=0");
    assert!(m0.prev_mesh_species_or_nvar_hydro_changed());

    m0.set_prev_mesh_species_or_nvar_hydro_changed(false);
    m0.set_u_flag(true).expect("set_u_flag(true) with species=0");
    assert!(m0.prev_mesh_species_or_nvar_hydro_changed());

    m0.set_prev_mesh_species_or_nvar_hydro_changed(false);
    crate::init::job_flags::set_rti_flag(&mut m0, true);
    assert!(m0.prev_mesh_species_or_nvar_hydro_changed());

    m0.set_prev_mesh_species_or_nvar_hydro_changed(false);
    let mut j_state = crate::state::star_lib_tdc::JRotFlagState::default();
    crate::state::star_lib_tdc::set_j_rot_flag(&mut m0, &mut j_state, true)
        .expect("set_j_rot_flag(true) with species=0");
    assert!(m0.prev_mesh_species_or_nvar_hydro_changed());
}
