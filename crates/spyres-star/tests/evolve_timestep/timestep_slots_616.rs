// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariant tests for the `dt_limit_ratio(Tlim_*)` slots of
//! `do_timestep_limits` (`star/private/timestep.f90:128-332`, issue #616).
//!
//! The expected slot indices come from `star_data/public/star_data_def.inc`
//! (MESA `26.4.1`), including the index collisions recorded in issue #617.
//! These are checks of the slot and tie-break rules against closed-form
//! ratios, not comparisons with MESA output.

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]

use spyres_const::{MixingType, SECYER};
use spyres_star::{
    load_zams_model, pick_next_timestep, set_hydro_vars, timestep_controller,
    StarControls, StarJobControls, StarModel, TimestepAction,
    TimestepLimitReason,
};

// Upstream `Tlim_*` values (1-based).
const TLIM_STRUC: usize = 1;
const TLIM_MAX_TIMESTEP_FACTOR: usize = 2;
const TLIM_SOLVER: usize = 4;
const TLIM_LG_XH_CNTR: usize = 26;
const TLIM_LG_XNE_CNTR: usize = 37;
const TLIM_LG_XO_CNTR: usize = 38;
const TLIM_XHE_CNTR: usize = 39;
const TLIM_XC_CNTR: usize = 40;
const TLIM_DX_NUC_DROP: usize = 44;

/// ZAMS model with every center-abundance limit switched off and the
/// isotope `mg24` renamed `si28` so that all six `lg_X*_cntr` checks exist.
fn base_model() -> StarModel {
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    // `finish_load_model` -> `do_report` -> `set_phot_info` (`init.f90:1046`,
    // `read_model.f90:198`, `report.f90:327`).
    spyres_star::io::report::set_phot_info(&mut m);
    m.save_start_values().expect("save_start_values");
    m.save_old_values();
    // Synthetic `!doing_first_model_of_run` fixture needs non-zero
    // `total_energy_end` for `check_rel_error_in_energy` (`timestep.f90:2032`).
    m.aux.step_hist.total_energy_end = -1.0e48;
    m.doing_first_model_of_run = false;
    // A loaded star has `dt = 0` (`star/private/init.f90:896`); the step this
    // synthetic fixture stands for takes `dt = dt_next`.
    m.dt = m.dt_next;
    let last = m.iso_names.len() - 1;
    assert_eq!(m.iso_names[last], "mg24");
    m.iso_names[last] = String::from("si28");
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        let ts = &mut __cfg.ts_stop;
        ts.delta_dx_div_x_cntr_limit = -1.0;
        ts.delta_lg_xh_cntr_limit = -1.0;
        ts.delta_lg_xhe_cntr_limit = -1.0;
        ts.delta_lg_xc_cntr_limit = -1.0;
        ts.delta_lg_xne_cntr_limit = -1.0;
        ts.delta_lg_xo_cntr_limit = -1.0;
        ts.delta_lg_xsi_cntr_limit = -1.0;
        ts.delta_xh_cntr_limit = -1.0;
        ts.delta_xhe_cntr_limit = -1.0;
        ts.delta_xc_cntr_limit = -1.0;
        ts.delta_xne_cntr_limit = -1.0;
        ts.delta_xo_cntr_limit = -1.0;
        ts.delta_xsi_cntr_limit = -1.0;
    }).unwrap();
    m
}

/// Sets the center mass fraction of `name` (current and previous step).
fn set_center(m: &mut StarModel, name: &str, x: f64, x_old: f64) {
    let j = m
        .iso_names
        .iter()
        .position(|n| n == name)
        .expect("isotope present");
    let off = (m.nz - 1) * m.species + j;
    m.xa[off] = x;
    m.xa_old[off] = x_old;
}

/// Center with only `ne20` (and `si28`) above the tiny `h1`, `he4`, `c12`.
fn neon_silicon_center(m: &mut StarModel) {
    for iso in ["h1", "he4", "c12"] {
        set_center(m, iso, 1.0e-12, 1.0e-12);
    }
    set_center(m, "ne20", 0.3, 0.1);
    set_center(m, "si28", 0.2, 0.2);
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        let ts = &mut __cfg.ts_stop;
        for (min, max) in [
        (&mut ts.delta_lg_xne_cntr_min, &mut ts.delta_lg_xne_cntr_max),
        (&mut ts.delta_lg_xsi_cntr_min, &mut ts.delta_lg_xsi_cntr_max),
        ] {
        *min = -99.0;
        *max = 99.0;
        }
        ts.delta_lg_xne_cntr_limit = 0.125;
        ts.delta_lg_xne_cntr_hard_limit = -1.0;
        ts.delta_lg_xsi_cntr_hard_limit = -1.0;
    }).unwrap();
}

#[test]
fn test_silicon_check_assigns_neon_slot_so_zero_silicon_ratio_hides_neon_limit()
{
    // Upstream `Tlim_lg_XSi_cntr = Tlim_lg_XC_cntr + 1 == Tlim_lg_XNe_cntr`
    // (`star_data_def.inc`; issue #617), and `check_change` assigns the slot
    // whenever the soft limit is positive. A silicon change of zero therefore
    // overwrites the neon ratio with 0.
    let mut m = base_model();
    neon_silicon_center(&mut m);
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lg_xsi_cntr_limit = 0.5;
    }).unwrap();
    let (act, rep) = timestep_controller(&mut m);
    assert_eq!(act, TimestepAction::KeepGoing);
    assert_eq!(rep.dt_limit_ratio, 0.0);
    // All slots are 0, so `maxloc` picks `Tlim_struc` and the `max_timestep_factor`
    // clamp relabels it (`timestep.f90:337-347`).
    assert_eq!(rep.why_tlim, TLIM_MAX_TIMESTEP_FACTOR);
}

#[test]
fn test_neon_limit_controls_when_silicon_check_leaves_shared_slot_unassigned() {
    // With the silicon soft limit off, `check_change` returns before it
    // assigns the slot, so the neon ratio survives and wins the `maxloc`.
    let mut m = base_model();
    neon_silicon_center(&mut m);
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lg_xsi_cntr_limit = -1.0;
    }).unwrap();
    let (act, rep) = timestep_controller(&mut m);
    assert_eq!(act, TimestepAction::KeepGoing);
    let expected = spyres_math::log10(0.3 / 0.1) / 0.125;
    assert!(
        (rep.dt_limit_ratio - expected).abs() <= 1.0e-14 * expected,
        "expected {expected:.16e}, got {:.16e}",
        rep.dt_limit_ratio
    );
    assert_eq!(rep.why_tlim, TLIM_LG_XNE_CNTR);
}

/// Center with `o16` dominating and rising, `h1`, `he4`, `c12` tiny.
fn oxygen_center(m: &mut StarModel) {
    for iso in ["h1", "he4", "c12"] {
        set_center(m, iso, 1.0e-12, 1.0e-12);
    }
    set_center(m, "o16", 0.5, 0.1);
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        let ts = &mut __cfg.ts_stop;
        ts.delta_lg_xo_cntr_min = -99.0;
        ts.delta_lg_xo_cntr_max = 99.0;
        ts.delta_lg_xo_cntr_limit = 0.25;
        ts.delta_lg_xo_cntr_hard_limit = -1.0;
        ts.delta_xh_cntr_hard_limit = -1.0;
    }).unwrap();
}

#[test]
fn test_hydrogen_center_check_assigns_oxygen_slot_when_its_soft_limit_is_on() {
    // `Tlim_XH_cntr = Tlim_lg_XSi_cntr + 1 == Tlim_lg_XO_cntr`: an unchanged
    // central hydrogen with a positive soft limit writes 0 over the oxygen
    // ratio.
    let mut m = base_model();
    oxygen_center(&mut m);
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_xh_cntr_limit = 0.5;
    }).unwrap();
    let (_, rep) = timestep_controller(&mut m);
    assert_eq!(rep.dt_limit_ratio, 0.0);
    // All slots are 0, so `maxloc` picks `Tlim_struc` and the `max_timestep_factor`
    // clamp relabels it (`timestep.f90:337-347`).
    assert_eq!(rep.why_tlim, TLIM_MAX_TIMESTEP_FACTOR);

    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_xh_cntr_limit = -1.0;
    }).unwrap();
    let (_, rep) = timestep_controller(&mut m);
    let expected = spyres_math::log10(0.5 / 0.1) / 0.25;
    assert!((rep.dt_limit_ratio - expected).abs() <= 1.0e-14 * expected);
    assert_eq!(rep.why_tlim, TLIM_LG_XO_CNTR);
}

#[test]
fn test_equal_ratios_select_the_lowest_tlim_index() {
    // `maxloc` returns the first maximum. XHe (39) and XC (40) both give the
    // exact ratio 0.25 / 0.125 = 2; so do lg_XH (26) and XH (38) below.
    let mut m = base_model();
    set_center(&mut m, "he4", 0.25, 0.5);
    set_center(&mut m, "c12", 0.25, 0.5);
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        let ts = &mut __cfg.ts_stop;
        ts.delta_xhe_cntr_limit = 0.125;
        ts.delta_xc_cntr_limit = 0.125;
        ts.delta_xhe_cntr_hard_limit = -1.0;
        ts.delta_xc_cntr_hard_limit = -1.0;
    }).unwrap();
    let (_, rep) = timestep_controller(&mut m);
    assert_eq!(rep.dt_limit_ratio, 2.0);
    assert_eq!(rep.why_tlim, TLIM_XHE_CNTR);
    const { assert!(TLIM_XHE_CNTR < TLIM_XC_CNTR) };

    // Slot 26 (`lg_XH_cntr`) precedes slot 38 (`XH_cntr`): lg change
    // log10(1/2) per limit log10(2)/2 -> 2, and X change 0.25 per 0.125.
    let mut m = base_model();
    set_center(&mut m, "h1", 0.25, 0.5);
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        let ts = &mut __cfg.ts_stop;
        ts.delta_xh_cntr_limit = 0.125;
        ts.delta_xh_cntr_hard_limit = -1.0;
        ts.delta_lg_xh_cntr_min = -99.0;
        ts.delta_lg_xh_cntr_max = 99.0;
        ts.delta_lg_xh_cntr_limit = spyres_math::log10(2.0) / 2.0;
        ts.delta_lg_xh_cntr_hard_limit = -1.0;
    }).unwrap();
    let (_, rep) = timestep_controller(&mut m);
    assert!((rep.dt_limit_ratio - 2.0).abs() <= 1.0e-14);
    assert_eq!(rep.why_tlim, TLIM_LG_XH_CNTR);
}

#[test]
fn test_616_burn_steps_limit_uses_post_solve_t_mask_not_precomputed_max() {
    let mut model = base_model();
    model.dt = 1.0e4 * SECYER;
    model.dt_next = model.dt;
    let k_burn = model.nz - 1;
    let min_t_split = 1.0e8;
    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.op_split_burn = true;
        __cfg.op_split_burn_min_t = min_t_split;
        __cfg.burn_steps_hard_limit = 100;
        __cfg.ts_stop.never_skip_hard_limits = true;
    }).unwrap();

    model.aux.t_start[k_burn] = 2.0 * min_t_split;
    model.ln_t_start[k_burn] = spyres_math::log(2.0 * min_t_split);
    model.aux.burn_num_iters.fill(0);
    model.aux.burn_num_iters[k_burn] = 500;

    // 1. Even if `step_hist.burn_max_num_substeps` is large, cooling post-solve
    //    `T <= op_split_burn_min_T` excludes the zone (`timestep.f90:420`).
    model.aux.step_hist.burn_max_num_substeps = 500;
    model.t.fill(0.5 * min_t_split);
    let (act_cool, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_cool, TimestepAction::KeepGoing),
        "post-solve T <= op_split_burn_min_T must exclude burn_num_iters, got {act_cool:?}"
    );

    // 2. Conversely, if `T > op_split_burn_min_T` post-solve even with
    //    `burn_max_num_substeps == 0`, hard limit must fire.
    model.aux.step_hist.burn_max_num_substeps = 0;
    model.t[k_burn] = 1.5 * min_t_split;
    let (act_hot, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_hot, TimestepAction::Retry(ref msg) if msg == "num_burn_solver_steps hard limit"),
        "post-solve T > op_split_burn_min_T must trigger burn_steps hard limit, got {act_hot:?}"
    );
}

#[test]
fn test_616_dlog_eps_nuc_uses_stored_conv_bdy_loc_and_dx_is_case_sensitive() {
    let mut model = base_model();
    model.dt = 1.0e4 * SECYER;
    model.dt_next = model.dt;
    let nz = model.nz;
    let k_test = nz / 2;

    // 1. `check_dlog_eps_nuc_change` reads stored `conv_bdy_loc` (`timestep.f90:1458`).
    model.mixing_type.fill(MixingType::NoMixing);
    model.eps_nuc_start = vec![0.0; nz];
    model.eps_nuc = vec![0.0; nz];
    model.eps_nuc_start[k_test] = 10.0;
    model.eps_nuc[k_test] = 100.0;
    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_log_eps_nuc_limit = -1.0;
        __cfg.ts_stop.delta_log_eps_nuc_hard_limit = 0.5;
        __cfg.ts_stop.never_skip_hard_limits = true;
    }).unwrap();

    model.aux.mixing.conv_bdy_loc = vec![k_test];
    let (act_skip, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_skip, TimestepAction::KeepGoing),
        "stored conv_bdy_loc within scale_height must exclude zone, got {act_skip:?}"
    );

    model.aux.mixing.conv_bdy_loc.clear();
    let (act_hit, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_hit, TimestepAction::Retry(ref msg) if msg.contains("delta_log_eps_nuc")),
        "empty conv_bdy_loc must trigger delta_log_eps_nuc hard limit, got {act_hit:?}"
    );

    // 2. `check_dX` matches species names case-sensitively (`timestep.f90:571`).
    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_log_eps_nuc_hard_limit = -1.0;
    }).unwrap();
    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.dx_limit.fill(1.0e99);
        __cfg.ts_stop.dx_hard_limit.fill(1.0e99);
        __cfg.ts_stop.dx_div_x_limit.fill(1.0e99);
        __cfg.ts_stop.dx_div_x_hard_limit.fill(1.0e99);
        __cfg.ts_stop.dx_limit_min_x.fill(0.0);
    }).unwrap();
    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.dx_mix_dist_limit = 0.0;
    }).unwrap();
    model.d_mix.fill(0.0);
    let sp = model.species;
    let k_rad = 1;
    model.xa_old[k_rad * sp] = 0.7;
    model.xa[k_rad * sp] = 0.2;

    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.dx_limit_species[0] = String::from("H1");
        __cfg.ts_stop.dx_hard_limit[0] = 0.05;
    }).unwrap();
    let (act_upper, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_upper, TimestepAction::KeepGoing),
        "uppercase 'H1' must not match 'h1', got {act_upper:?}"
    );

    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.dx_limit_species[0] = String::from("h1");
    }).unwrap();
    let (act_lower, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_lower, TimestepAction::Retry(ref msg) if msg == "dX h1 hard limit"),
        "exact 'h1' must trigger dX hard limit, got {act_lower:?}"
    );
}

#[test]
fn test_l32_revert_rel_energy_zero_denom_fails_fatally_in_check_change() {
    // `check_rel_error_in_energy`: dividing by `total_energy_end == 0.0`
    // must fail fatally in `check_change` (`Inf` for nonzero error, `NaN`
    // for `0.0 / 0.0`, `timestep.f90:744-747`) rather than skipping (`> 1e-30`).
    let mut model = base_model();
    model.dt = 1.0e4 * SECYER;
    model.dt_next = model.dt;
    model.aux.doing_relax = false;
    model.aux.step_hist.total_energy_end = 0.0;
    model.aux.step_hist.error_in_energy_conservation = 1.0;
    model.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.hard_limit_for_rel_error_in_energy_conservation = 1.0e-3;
    }).unwrap();
    let (act_inf, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_inf, TimestepAction::Terminate(ref s) if s.contains("delta_value is not finite")),
        "nonzero / 0.0 in check_rel_error_in_energy must fail fatally in check_change, got {act_inf:?}"
    );
    model.aux.step_hist.error_in_energy_conservation = 0.0;
    let (act_nan_e, _) = timestep_controller(&mut model);
    assert!(
        matches!(act_nan_e, TimestepAction::Terminate(ref s) if s.contains("delta_value is not finite")),
        "0.0 / 0.0 in check_rel_error_in_energy must fail fatally in check_change, got {act_nan_e:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_review_1235_d1_d2_d3_timestep_controller_early_and_main_caps() {
    // D1: `force_timestep > 0` returns before `max_dt`, `timestep_hold`, and `is_bad_num`
    // (`timestep.f90:49-53`).
    let mut m_d1 = base_model();
    m_d1.dt = 1.0e4 * SECYER;
    m_d1.dt_next = m_d1.dt;
    m_d1.model_number = 5;
    m_d1.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.force_timestep = f64::INFINITY;
        __cfg.ts_stop.max_timestep = 100.0;
    }).unwrap();
    m_d1.aux.step_hist.timestep_hold = 1000;
    let (act_d1, rep_d1) = timestep_controller(&mut m_d1);
    assert_eq!(act_d1, TimestepAction::KeepGoing);
    assert!(rep_d1.dt_next.is_infinite());
    assert!(m_d1.dt_next.is_infinite());
    assert_eq!(m_d1.why_tlim, 31); // Tlim_force_timestep

    // D2 (a): `min_allowed_varcontrol_target` Terminate runs post-limit caps.
    let mut m_min_vc = base_model();
    m_min_vc.dt = 1.0e4 * SECYER;
    m_min_vc.dt_next = 10.0 * SECYER;
    m_min_vc.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 1.0e-8;
        __cfg.ts_stop.min_allowed_varcontrol_target = 1.0e-6;
        __cfg.ts_stop.force_timestep = 42.0 * SECYER;
    }).unwrap();
    let (act_min_vc, rep_min_vc) = timestep_controller(&mut m_min_vc);
    assert!(
        matches!(act_min_vc, TimestepAction::Terminate(ref s) if s == "varcontrol_target < min_allowed_varcontrol_target"),
        "got {act_min_vc:?}"
    );
    assert_eq!(m_min_vc.dt_next.to_bits(), (42.0 * SECYER).to_bits());
    assert_eq!(rep_min_vc.dt_next.to_bits(), (42.0 * SECYER).to_bits());
    assert_eq!(m_min_vc.why_tlim, 31);

    // D2 (b): `varcontrol_dt_limit_ratio_hard_max` Retry runs post-limit caps.
    let mut m_vc_hard = base_model();
    m_vc_hard.dt = 1.0e4 * SECYER;
    m_vc_hard.dt_next = 1000.0;
    m_vc_hard.lnd[1] += 0.1;
    m_vc_hard.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.varcontrol_dt_limit_ratio_hard_max = 1.0e-20;
    }).unwrap();
    m_vc_hard.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.max_timestep = 50.0;
    }).unwrap();
    let (act_vc_hard, rep_vc_hard) = timestep_controller(&mut m_vc_hard);
    assert!(
        matches!(act_vc_hard, TimestepAction::Retry(ref s) if s == "varcontrol_dt_limit_ratio_hard_max"),
        "got {act_vc_hard:?}"
    );
    assert_eq!(m_vc_hard.dt_next.to_bits(), 50.0_f64.to_bits());
    assert_eq!(rep_vc_hard.dt_next.to_bits(), 50.0_f64.to_bits());
    assert_eq!(m_vc_hard.why_tlim, 32); // Tlim_max_timestep

    // D2 (c): `run!` hard-limit Retry hitting `is_bad_num(dt_next)` converts
    // into `Terminate("timestep_controller")` (`timestep.f90:71-76`).
    let mut m_run_nan = base_model();
    m_run_nan.dt = 1.0e4 * SECYER;
    m_run_nan.dt_next = f64::from_bits(0x7FF8_0000_0000_0000);
    m_run_nan.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.never_skip_hard_limits = true;
    }).unwrap();
    m_run_nan.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lgt_cntr_limit_only_after_near_zams = false;
    }).unwrap();
    m_run_nan.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lgt_cntr_hard_limit = 0.001;
    }).unwrap();
    let kc = m_run_nan.nz - 1;
    m_run_nan.ln_t[kc] = m_run_nan.ln_t_start[kc] + 0.05;
    let (act_run_nan, rep_run_nan) = timestep_controller(&mut m_run_nan);
    assert!(
        matches!(act_run_nan, TimestepAction::Terminate(ref s) if s == "timestep_controller"),
        "got {act_run_nan:?}"
    );
    assert_eq!(m_run_nan.dt_next.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(rep_run_nan.dt_next.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(m_run_nan.why_tlim, 23); // Tlim_dlgT_cntr

    // D3: Main-path `is_bad_num(dt_next)` stores bad `model.dt_next` and
    // current `why_tlim` before returning `Terminate("timestep_controller")`.
    let mut m_d3 = base_model();
    m_d3.aux.doing_relax = true;
    m_d3.aux.step_hist.l_surf_old = 0.0;
    m_d3.dt = f64::from_bits(0x7FF8_0000_0000_0000);
    m_d3.dt_next = 999.0;
    m_d3.why_tlim = 1;
    set_center(&mut m_d3, "he4", 0.25, 0.5);
    m_d3.xa_start.clone_from(&m_d3.xa);
    m_d3.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_xhe_cntr_limit = 0.1;
        __cfg.ts_stop.delta_xhe_cntr_hard_limit = -1.0;
        __cfg.ts_stop.use_dt_low_pass_controller = false;
        __cfg.ts_stop.max_timestep_factor = 0.0;
        __cfg.ts_stop.min_timestep_factor = 0.0;
    }).unwrap();
    let (act_d3, rep_d3) = timestep_controller(&mut m_d3);
    assert!(
        matches!(act_d3, TimestepAction::Terminate(ref s) if s == "timestep_controller"),
        "got {act_d3:?}"
    );
    assert_eq!(m_d3.dt_next.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(rep_d3.dt_next.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(m_d3.why_tlim, TLIM_XHE_CNTR);
}

/// Verifies non-finite and signed-zero parity against MESA `26.4.1` `gfortran -O2`
/// lowering (`timestep.o:0x1f6,0x2177,0xd7b9-0xd7f8`, `evolve.o:0x8704-0x8738`).
#[test]
fn test_mesa_minmax_varcontrol_dt_ratio_and_max_dt_caps() {
    // `timestep.o:0x1f6` (`maxsd 1e-99, varcontrol_target`): `NaN`, `-Inf`,
    // and `-0.0` evaluate `vc_target = 1e-99` (NOT `NaN`); `+Inf` yields `r_vc = 0`.
    for bad_vc in [f64::NAN, f64::NEG_INFINITY, -0.0] {
        let mut m_vc = base_model();
        m_vc.dt = 1.0e3;
        m_vc.lnd[1] += 0.1;
        m_vc.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
            __cfg.varcontrol_target = bad_vc;
            __cfg.ts_stop.min_allowed_varcontrol_target = f64::NEG_INFINITY;
            __cfg.ts_stop.varcontrol_dt_limit_ratio_hard_max = 1.0e200;
            __cfg.ts_stop.max_timestep_factor = 0.0;
            __cfg.ts_stop.min_timestep_factor = 0.0;
        }).unwrap();
        let (act, rep) = timestep_controller(&mut m_vc);
        assert!(
            rep.varcontrol.is_finite() && rep.varcontrol > 0.0,
            "vc={bad_vc}: expected positive varcontrol, got act={act:?} rep={rep:?}"
        );
        let expected_ratio = rep.varcontrol / 1.0e-99;
        assert_eq!(
            rep.dt_limit_ratio.to_bits(),
            expected_ratio.to_bits(),
            "vc={bad_vc}: expected ratio {expected_ratio}, got {}",
            rep.dt_limit_ratio
        );
    }

    let mut m_inf_vc = base_model();
    m_inf_vc.dt = 1.0e3;
    m_inf_vc.lnd[1] += 0.1;
    m_inf_vc.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = f64::INFINITY;
        __cfg.ts_stop.max_timestep_factor = 0.0;
    }).unwrap();
    let (act_inf, rep_inf) = timestep_controller(&mut m_inf_vc);
    assert_eq!(act_inf, TimestepAction::KeepGoing);
    assert_eq!(rep_inf.dt_limit_ratio, 0.0);
    // `timestep.o:0x2177` (`maxsd 1e-10, dt_limit_ratio_in`): `0.0` and `-0.0`
    // floor `dt_limit_ratio` at `1e-10` without overwriting `dt_limit_ratio_old`.
    assert_eq!(m_inf_vc.dt_limit_ratio.to_bits(), 1.0e-10_f64.to_bits());
    assert_eq!(m_inf_vc.dt_limit_ratio_old.to_bits(), 0.0_f64.to_bits());

    // `evolve.o:0x8704-0x8738` + `timestep.o:0xd7b9-0xd7e3`:
    // 1. `max_timestep = NaN` with `max_years_for_timestep <= 0` leaves
    //    `max_dt = NaN` (no cap; `*dt_next > max_dt` is false).
    let mut m_nan_max = base_model();
    m_nan_max.dt = 1.0e4;
    m_nan_max.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 1.0;
        __cfg.ts_stop.max_timestep_factor = 2.0;
        __cfg.ts_stop.max_timestep = f64::NAN;
        __cfg.max_years_for_timestep = -1.0;
    }).unwrap();
    let (act_nan, _rep_nan) = timestep_controller(&mut m_nan_max);
    assert_eq!(act_nan, TimestepAction::KeepGoing);
    assert_ne!(m_nan_max.why_tlim, 32);

    // 2. `max_timestep = NaN` with `max_years_for_timestep = 1e-6` selects `SECYER * 1e-6`.
    let mut m_yr_cap = base_model();
    m_yr_cap.dt = 1.0e4;
    m_yr_cap.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 1.0;
        __cfg.ts_stop.max_timestep_factor = 2.0;
        __cfg.ts_stop.max_timestep = f64::NAN;
        __cfg.max_years_for_timestep = 1.0e-6;
    }).unwrap();
    let (act_yr, rep_yr) = timestep_controller(&mut m_yr_cap);
    assert_eq!(act_yr, TimestepAction::KeepGoing);
    assert_eq!(m_yr_cap.why_tlim, 32);
    assert_eq!(
        rep_yr.dt_next.to_bits(),
        (1.0e-6 * spyres_const::SECYER).to_bits()
    );

    // 3. `max_years_for_timestep = +Inf` leaves `max_dt = +Inf` (does not clamp at `1e99`).
    let mut m_inf_cap = base_model();
    m_inf_cap.dt = 1.0e100;
    m_inf_cap.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 1.0;
        __cfg.ts_stop.max_timestep_factor = 1.5;
        __cfg.ts_stop.use_dt_low_pass_controller = false;
        __cfg.ts_stop.max_timestep = -1.0;
        __cfg.max_years_for_timestep = f64::INFINITY;
        __cfg.max_age = -1.0;
        __cfg.ts_stop.max_age_in_days = -1.0;
        __cfg.max_age_in_seconds = None;
    }).unwrap();
    let (act_inf_cap, rep_inf_cap) = timestep_controller(&mut m_inf_cap);
    assert_eq!(act_inf_cap, TimestepAction::KeepGoing);
    assert_ne!(m_inf_cap.why_tlim, 32);
    assert!(rep_inf_cap.dt_next > 1.0e99 && rep_inf_cap.dt_next.is_finite());
}

#[test]
fn test_616_dt_limit_ratio_shift_counters_and_low_pass_off() {
    use spyres_star::evolve::evolve::restore_from_old;
    use spyres_star::pick_next_timestep;

    // 1. `timestep_controller` writes `dt_limit_ratio` and leaves `dt_limit_ratio_old`
    // unchanged until `save_old_values()` (`new_generation`); `restore_from_old`
    // copies `dt_limit_ratio_old` back to `dt_limit_ratio` (`evolve_support.f90:103, 176`).
    let mut m = base_model();
    m.doing_first_model_of_run = false;
    m.dt = 1.0e4;
    m.dt_old = 1.0e4;
    m.dt_limit_ratio_old = 0.0;
    m.lnd[1] += 0.05;
    m.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 1.0e-1;
        __cfg.ts_stop.max_timestep_factor = 1.5;
    }).unwrap();
    let (act, rep) = timestep_controller(&mut m);
    assert_eq!(act, TimestepAction::KeepGoing);
    assert!(m.dt_limit_ratio > 0.0);
    assert_eq!(m.dt_limit_ratio_old, 0.0);
    assert_eq!(m.aux.step_hist.dt_why_count[rep.why_tlim - 1], 1);

    let step1_ratio = m.dt_limit_ratio;
    m.save_old_values();
    assert_eq!(m.dt_limit_ratio_old.to_bits(), step1_ratio.to_bits());
    m.dt_limit_ratio = 9.0;
    restore_from_old(&mut m).expect("restore_from_old");
    assert_eq!(m.dt_limit_ratio.to_bits(), step1_ratio.to_bits());
    assert_eq!(m.dt_limit_ratio_old.to_bits(), step1_ratio.to_bits());

    // 2. `pick_next_timestep` honors `use_dt_low_pass_controller = false` even
    // when `dt_limit_ratio_old > 0` and `dt_old > 0`, and writes `dt_limit_ratio`.
    let mut m_first_order = base_model();
    m_first_order.dt = 1.0e4;
    m_first_order.dt_old = 1.0e4;
    m_first_order.dt_limit_ratio_old = 5.0;
    m_first_order.lnd[1] += 0.02;
    m_first_order.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 1.0e-3;
        __cfg.ts_stop.use_dt_low_pass_controller = false;
    }).unwrap();
    let rep_fo = pick_next_timestep(&mut m_first_order, 1.0e6, 0.01)
        .expect("pick_next_timestep first order");
    let expected_fo = m_first_order.dt / rep_fo.dt_limit_ratio.max(1.0e-10);
    assert_eq!(rep_fo.dt_next.to_bits(), expected_fo.to_bits());
    assert_eq!(
        m_first_order.dt_limit_ratio_old.to_bits(),
        5.0_f64.to_bits()
    );
    assert_eq!(
        m_first_order.dt_limit_ratio.to_bits(),
        rep_fo.dt_limit_ratio.max(1.0e-10).to_bits()
    );

    // 3. Hard-limit Retry increments `dt_why_retry_count` on `why`, and solver
    // non-convergence increments `dt_why_retry_count[Tlim_solver]`.
    let mut m_retry = base_model();
    m_retry.doing_first_model_of_run = false;
    m_retry.lnd[1] += 0.2;
    m_retry.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.varcontrol_dt_limit_ratio_hard_max = 1.0e-12;
    }).unwrap();
    let (act_retry, _) = timestep_controller(&mut m_retry);
    assert!(matches!(act_retry, TimestepAction::Retry(_)));
    assert_eq!(m_retry.aux.step_hist.dt_why_retry_count[TLIM_STRUC - 1], 1);

    let mut m_solver_fail = base_model();
    m_solver_fail.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.solver_iters_timestep_limit = 1;
        __cfg.ts_stop.retry_limit = 1;
    }).unwrap();
    // Drive a guaranteed non-convergent `star_evolve_step` with tight tolerances.
    m_solver_fail.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.use_gold_tolerances = false;
        __cfg.use_gold2_tolerances = false;
        __cfg.tol_residual_norm1 = 1.0e-30;
        __cfg.tol_max_residual1 = 1.0e-30;
        __cfg.iter_for_resid_tol2 = 1000;
        __cfg.iter_for_resid_tol3 = 1000;
    }).unwrap();
    let err = spyres_star::evolve::evolve::star_evolve_step(
        &mut m_solver_fail,
        false,
        false,
        true,
    )
    .expect_err("expected retry_limit exhaustion on tight solver tolerances");
    assert!(matches!(err, spyres_star::StarError::StepFailure(_)));
    assert_eq!(
        m_solver_fail.aux.step_hist.dt_why_retry_count[TLIM_SOLVER - 1],
        2
    );
    assert_eq!(TLIM_MAX_TIMESTEP_FACTOR, 2);
}

#[test]
fn test_616_objdump_minmax_nan_and_signed_zero_timestep() {
    use spyres_star::eval_varcontrol;

    // `check_varcontrol_limit` (`timestep.o:0x1f6` `maxsd 1e-99, varcontrol_target`):
    // `NaN` in `varcontrol_target` yields `vc_target = 1e-99`.
    let mut m_vc = base_model();
    m_vc.lnd[1] += 0.01;
    let vc = eval_varcontrol(&m_vc).expect("varcontrol");
    assert!(vc > 0.0);

    // `check_delta_mdot` (`timestep.o:0xc845` `maxsd |mdot_old|, |mdot|`):
    // when `mdot_old` is `NaN`, `f_max_mesa(|mdot|, |mdot_old|)` returns `NaN`,
    // which triggers no hard limit and leaves slot `0.0`.
    let mut m_mdot = base_model();
    m_mdot.doing_first_model_of_run = false;
    m_mdot.dt = 1.0e4;
    m_mdot.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 10.0;
        __cfg.mix_wind.delta_mdot_limit = 0.1;
        __cfg.mix_wind.delta_mdot_atol = 1.0e-12;
        __cfg.mix_wind.delta_mdot_rtol = 1.0;
    }).unwrap();
    m_mdot.mstar_dot = 1.0e18;
    m_mdot.aux.step_hist.mstar_dot_old = f64::NAN;
    let (act, rep) = timestep_controller(&mut m_mdot);
    assert_eq!(act, TimestepAction::KeepGoing);
    assert_ne!(rep.why_tlim, 47);

    // `check_lg_XNe_cntr` (`timestep.o:0x5695-0x56b4`): when `xh1 = -0.0`,
    // `f_max_mesa(xh1, 1e-10) = 1e-10` then `f_max_mesa(1e-10, f_max_mesa(xhe4, xc12))`
    // gates on `xne20 >= 0.01` cleanly.
    let mut m_x = base_model();
    m_x.doing_first_model_of_run = false;
    m_x.dt = 1.0e4;
    m_x.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 10.0;
    }).unwrap();
    let ih1 = m_x.iso_names.iter().position(|n| n == "h1").expect("h1");
    let ihe4 = m_x.iso_names.iter().position(|n| n == "he4").expect("he4");
    let ic12 = m_x.iso_names.iter().position(|n| n == "c12").expect("c12");
    let ine20 = m_x
        .iso_names
        .iter()
        .position(|n| n == "ne20")
        .expect("ne20");
    let nz = m_x.nz;
    let sp = m_x.species;
    m_x.xa[(nz - 1) * sp + ih1] = -0.0;
    m_x.xa[(nz - 1) * sp + ihe4] = 0.01;
    m_x.xa[(nz - 1) * sp + ic12] = 0.01;
    m_x.xa[(nz - 1) * sp + ine20] = 0.05;
    m_x.xa_old[(nz - 1) * sp + ine20] = 0.25;
    m_x.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lg_xne_cntr_limit = 0.05;
        __cfg.ts_stop.delta_lg_xne_cntr_max = 0.0;
        __cfg.ts_stop.delta_lg_xne_cntr_min = -10.0;
    }).unwrap();
    let (act_x, rep_x) = timestep_controller(&mut m_x);
    assert_eq!(act_x, TimestepAction::KeepGoing);
    assert_eq!(rep_x.why_tlim, TLIM_LG_XNE_CNTR);
}

#[test]
fn test_pick_next_timestep_allows_nonpositive_dt_and_relabels_only_struc() {
    // 1. `NuclearBurn` (`DX_NUC_DROP`) hitting `min_timestep_factor` must NOT
    //    be relabeled to `MinTimestepFactor` (`star/private/timestep.f90:362`).
    let mut m_burn = base_model();
    m_burn.doing_first_model_of_run = false;
    m_burn.dt = 10.0 * SECYER;
    m_burn.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 10.0;
        __cfg.dxdt_nuc_factor = 1.0;
        __cfg.ts_stop.use_dt_low_pass_controller = false;
        __cfg.ts_stop.dx_nuc_drop_limit = 0.05;
        __cfg.ts_stop.dx_nuc_drop_min_x_limit = 1.0e-4;
    }).unwrap();
    let ic12 = m_burn
        .iso_names
        .iter()
        .position(|n| n == "c12")
        .expect("c12");
    let sp = m_burn.species;
    m_burn.sig.fill(0.0);
    m_burn.dxdt_nuc.fill(0.0);
    m_burn.xa_old[ic12] = 0.30;
    m_burn.xa[ic12] = 0.20;
    m_burn.xa[sp + ic12] = 0.20;
    m_burn.dxdt_nuc[ic12] = -0.10 / m_burn.dt;
    let rep_burn = pick_next_timestep(&mut m_burn, 1.5, 0.8)
        .expect("pick_next_timestep NuclearBurn");
    assert_eq!(rep_burn.reason, TimestepLimitReason::NuclearBurn);
    assert_eq!(rep_burn.why_tlim, TLIM_DX_NUC_DROP);
    assert!(
        (rep_burn.dt_next - 0.8 * m_burn.dt).abs()
            <= 1.0e-12 * rep_burn.dt_next
    );

    // 2. When `Varcontrol` (`Tlim_struc`) wins and hits `max_timestep_factor`
    //    or `min_timestep_factor`, it IS relabeled (`timestep.f90:351, 362`).
    let mut m_vc = base_model();
    m_vc.doing_first_model_of_run = false;
    m_vc.dt = 10.0 * SECYER;
    m_vc.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 10.0;
        __cfg.dxdt_nuc_factor = 0.0;
        __cfg.mix_factor = 0.0;
        __cfg.ts_stop.use_dt_low_pass_controller = false;
    }).unwrap();
    let rep_vc = pick_next_timestep(&mut m_vc, 1.5, 0.5)
        .expect("pick_next_timestep Varcontrol");
    assert_eq!(rep_vc.reason, TimestepLimitReason::MaxTimestepFactor);
    assert_eq!(rep_vc.why_tlim, TLIM_MAX_TIMESTEP_FACTOR);

    let mut m_vc_min = base_model();
    m_vc_min.doing_first_model_of_run = false;
    m_vc_min.dt = 10.0 * SECYER;
    m_vc_min.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.varcontrol_target = 1.0e-8;
        __cfg.dxdt_nuc_factor = 0.0;
        __cfg.mix_factor = 0.0;
        __cfg.ts_stop.use_dt_low_pass_controller = false;
    }).unwrap();
    for v in &mut m_vc_min.ln_t {
        *v += 1.0;
    }
    let rep_vc_min = pick_next_timestep(&mut m_vc_min, 1.5, 0.8)
        .expect("pick_next_timestep Varcontrol min factor");
    assert_eq!(rep_vc_min.reason, TimestepLimitReason::MinTimestepFactor);
    assert_eq!(rep_vc_min.why_tlim, 3);

    // 3. `pick_next_timestep` does not require `model.dt > 0.0` (`timestep.f90:2382`).
    let mut m_neg = base_model();
    m_neg.doing_first_model_of_run = false;
    m_neg.dt = -10.0;
    m_neg.dt_old = 0.0;
    m_neg.dt_limit_ratio_old = 0.0;
    m_neg.override_controls_with("test:timestep_slots_616", "test setup", |__cfg| {
        __cfg.dxdt_nuc_factor = 0.0;
        __cfg.mix_factor = 0.0;
    }).unwrap();
    let rep_neg = pick_next_timestep(&mut m_neg, 0.0, 0.0)
        .expect("pick_next_timestep allows dt <= 0 without ad-hoc guard");
    assert!(rep_neg.dt_next < 0.0);
}
