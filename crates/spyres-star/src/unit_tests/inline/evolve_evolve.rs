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
    model.controls.mix_wind.hot_wind_scheme = String::from("other");
    model.controls.cool_wind_rgb_scheme = String::from("other");
    model.controls.cool_wind_agb_scheme = String::from("other");
    model.controls.use_other_wind = true;
    model.controls.mix_wind.rotational_mdot_boost_fac = 1.0e10;
    model.controls.mix_wind.rotational_mdot_kh_fac = 1.0e10;
    model.controls.mix_wind.max_mdot_jump_for_rotation = 1.0e10;
    model.controls.mix_wind.max_rotational_mdot_boost = 1.0e4;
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

    model.controls.use_other_wind = false;
    model.controls.mix_wind.hot_wind_scheme.clear();
    model.controls.cool_wind_rgb_scheme.clear();
    model.controls.cool_wind_agb_scheme.clear();
    model.controls.mass_change = 0.0;
    model.controls.mix_wind.min_wind = 0.0;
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
    retry_m.controls.use_other_torque_implicit = true;
    retry_m.controls.mix_wind.premix_omega = false;
    retry_m.controls.mix_wind.recalc_mixing_info_each_substep = false;
    retry_m.controls.mix_wind.am_nu_omega_non_rot_factor = 0.0;
    retry_m.controls.mix_wind.am_nu_omega_rot_factor = 0.0;
    retry_m.controls.mix_wind.am_nu_j_non_rot_factor = 0.0;
    retry_m.controls.mix_wind.am_nu_j_rot_factor = 0.0;
    retry_m.controls.ts_stop.timestep_factor_for_retries = 0.5;
    retry_m.controls.mix_wind.mass_change_full_on_dt = 2.0 * SECYER;
    retry_m.controls.mix_wind.mass_change_full_off_dt = 1.5 * SECYER;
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
    iw.controls.max_tries_for_implicit_wind = 3;
    iw.controls.iwind_tolerance = 1.0e-3;
    iw.controls.iwind_lambda = 1.0;
    iw.controls.mix_wind.max_mdot_redo_cnt = 3;
    let mut iw_ex = ImplicitWindRotExtras {
        wind_calls: AtomicUsize::new(0),
    };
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
        (1.0 - eval_surf_avg_rotation_info(&iw).v_div_v_crit).max(1.0e-22),
        -iw.controls.mix_wind.mdot_omega_power,
    );
    let got_iw_boost = star_get_history_output(&iw, "rotational_mdot_boost")
        .expect("iwind boost");
    assert!(
        got_iw_boost > 1.0,
        "expected iwind boost > 1.0, got {got_iw_boost}"
    );
    assert_ne!(
        got_iw_boost.to_bits(),
        boost_before_iwind.to_bits(),
        "expected iwind to keep updated boost rather than pre-iwind value"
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
