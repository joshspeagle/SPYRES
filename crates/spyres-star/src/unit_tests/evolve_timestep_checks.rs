// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `evolve/timestep_checks.rs`.

use crate::controls::star_job::StarJobControls;
use crate::controls::StarControls;
use crate::controls::StarError;
use crate::evolve::timestep_checks::*;
use crate::state::aux_hooks::TlimDiagnostics;
use crate::state::model::StarModel;
use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, LN10 as LN_10, L_SUN, M_SUN, SECYER};

fn delta_mdot_model(
    mdot: f64,
    mdot_old: f64,
    atol: f64,
    rtol: f64,
    lim: f64,
    hard_lim: f64,
) -> StarModel {
    let mut controls = StarControls::default();
    controls.ts_stop.time_delta_coeff = 1.0;
    controls.mix_wind.delta_mdot_atol = atol;
    controls.mix_wind.delta_mdot_rtol = rtol;
    controls.mix_wind.delta_mdot_limit = lim;
    controls.mix_wind.delta_mdot_hard_limit = hard_lim;
    let mut model =
        StarModel::new(0, vec![1], StarJobControls::default(), controls);
    model.mstar_dot = mdot;
    model.aux.step_hist.mstar_dot_old = mdot_old;
    model
}

/// Eight-zone, h1-only model with one convective shell at `k = 5`
/// (0-based), whose mixing boundaries `locate_mixing_boundaries` stores
/// as `mix_bdy_q = [0.30, 0.42]`. Zone `k = 3` (`q = 0.45`, `D_mix = 0`)
/// carries the only abundance change, `dX/X = 0.4/0.3`.
fn mix_bdy_dx_model() -> StarModel {
    let nz = 8;
    let ih1 = NuclideCatalog::builtin_ref()
        .get_nuclide_index("h1")
        .expect("h1");
    let mut controls = StarControls::default();
    controls.ts_stop.time_delta_coeff = 1.0;
    controls.ts_stop.dx_mix_dist_limit = 0.05;
    let mut model =
        StarModel::new(nz, vec![ih1], StarJobControls::default(), controls);
    model.nz = nz;
    model.xmstar = M_SUN;
    model.q = vec![1.0, 0.9, 0.7, 0.45, 0.42, 0.3, 0.2, 0.1];
    model.ln_t = vec![15.0; nz];
    model.xh_mass = vec![0.7; nz];
    model.yhe_mass = vec![0.28; nz];
    model.ye = vec![0.85; nz];
    model.aux.mixing.cz_bdy_dq = vec![0.0; nz];
    model.mixing_type = vec![MixingType::NoMixing; nz];
    model.mixing_type[5] = MixingType::ConvectiveMixing;
    model.d_mix = vec![0.0; nz];
    model.d_mix[5] = 1.0e10;
    model.xa_old = vec![0.7; nz];
    model.xa = vec![0.7; nz];
    model.xa[3] = 0.3;
    model
}

#[test]
fn test_check_dx_uses_stored_pre_overshoot_mix_bdy_not_final_mixing_type() {
    let mut model = mix_bdy_dx_model();
    // `mix_info.f90:220-223`: boundaries are located, then a later step
    // (here a detached overshoot zone at `k = 1`) changes `mixing_type`
    // without touching `s% mix_bdy_q`.
    crate::mix::mix_info::locate_mixing_boundaries_in_place(&mut model);
    assert_eq!(model.aux.mixing.mix_bdy_q, vec![0.3, 0.42]);
    assert_eq!(model.aux.mixing.mix_bdy_loc, vec![6, 4]);
    model.mixing_type[1] = MixingType::OvershootMixing;
    model.d_mix[1] = 1.0e8;

    let ctx = LimitCtx::new(&model, false).expect("LimitCtx::new");
    assert_eq!(ctx.num_mix_boundaries, 2);
    assert_eq!(ctx.mix_bdy_q, [0.3, 0.42]);
    assert_eq!(ctx.mix_bdy_loc, [6, 4]);

    // Upstream loop (`timestep.f90:540-559`) with `n_mix_bdy = 2`:
    // `q = 0.45 >= mix_bdy_q(2)` gives `bdy = 2 = n_mix_bdy`, so zone 3 is
    // not tested against any boundary and is checked. Zones 0-2 and 6-7
    // have `delta_X = 0`; zones 1, 4, 5 are skipped by `D_mix`.
    // `dX_div_X_limit(1) = 0.9` (h1, `controls.defaults`), `dX_limit = 1d99`.
    let mut diag = TlimDiagnostics::default();
    let (dx, dx_div_x) = check_dx_limits(
        &model,
        false,
        ctx.num_mix_boundaries,
        ctx.mix_bdy_loc,
        ctx.mix_bdy_q,
        7.0,
        &mut diag,
    )
    .expect("check_dX");
    assert_eq!(dx, 0.0);
    assert_eq!(dx_div_x, ((0.7 - 0.3) / 0.3) / 0.9);
    // `star/private/timestep.f90:662-663`: the soft-limit culprit is stored
    // with 1-based species and cell indices (zone 3 is cell 4).
    assert_eq!(diag.tlim_dx_div_x_species, 1);
    assert_eq!(diag.tlim_dx_div_x_cell, 4);
    assert_eq!(diag.tlim_dx_species, 0);

    // The list rebuilt from the final `mixing_type` would add boundaries
    // `0.9` and `1.0`; then zone 3 has `bdy = 2 < 4` at distance
    // `0.03 Msun < dX_mix_dist_limit = 0.05 Msun` and is skipped, so the
    // fixture distinguishes the two lists.
    let rebuilt_q = [0.3, 0.42, 0.9, 1.0];
    let rebuilt_loc = [6, 4, 1, 0];
    let (_, dx_div_x_rebuilt) = check_dx_limits(
        &model,
        false,
        4,
        &rebuilt_loc,
        &rebuilt_q,
        7.0,
        &mut TlimDiagnostics::default(),
    )
    .expect("check_dX rebuilt list");
    assert_eq!(dx_div_x_rebuilt, 0.0);
}

#[test]
fn test_check_dx_reads_only_first_num_mix_boundaries_entries() {
    let model = mix_bdy_dx_model();
    // `binary_search(n_mix_bdy, mix_bdy_q, ...)` reads `mix_bdy_q(1:n)`
    // only; a trailing entry beyond `n_mix_bdy` must not move zone 3 off
    // the outermost boundary.
    let q = [0.3, 0.42, 0.9];
    let loc = [6, 4, 1];
    let (_, dx_div_x) = check_dx_limits(
        &model,
        false,
        2,
        &loc,
        &q,
        7.0,
        &mut TlimDiagnostics::default(),
    )
    .expect("check_dX");
    assert_eq!(dx_div_x, ((0.7 - 0.3) / 0.3) / 0.9);
    let err = check_dx_limits(
        &model,
        false,
        4,
        &loc,
        &q,
        7.0,
        &mut TlimDiagnostics::default(),
    )
    .expect_err("num_mix_boundaries beyond the stored entries");
    assert!(matches!(err, CheckFailure::Fatal(_)));
}

#[test]
fn test_check_change_non_finite_delta_is_fatal_not_retry() {
    let mut slot = 0.0;
    let mut rel = 0.0;
    let r =
        check_change(f64::NAN, 1.0, 2.0, 1.0, "x", false, &mut slot, &mut rel);
    assert!(matches!(r, Err(CheckFailure::Fatal(_))));
}

#[test]
fn test_check_change_overflowed_ratio_is_fatal() {
    let mut slot = 0.0;
    let mut rel = 0.0;
    let r = check_change(
        1.0e300, 1.0e-300, 0.0, 1.0, "x", false, &mut slot, &mut rel,
    );
    assert!(matches!(r, Err(CheckFailure::Fatal(_))));
}

#[test]
fn test_check_change_hard_limit_retries_and_soft_ratio_is_zeroed_below_one() {
    let mut slot = 7.0;
    let mut rel = 0.0;
    let r = check_change(3.0, 1.0, 2.0, 1.0, "x", false, &mut slot, &mut rel);
    assert!(matches!(r, Err(CheckFailure::Retry(_))));
    let r = check_change(0.5, 1.0, 2.0, 1.0, "x", false, &mut slot, &mut rel);
    assert!(r.is_ok());
    assert_eq!(slot, 0.0);
    let r = check_change(1.5, 1.0, 2.0, 1.0, "x", false, &mut slot, &mut rel);
    assert!(r.is_ok());
    assert_eq!(slot, 1.5);
    // `relative_excess = (abs_change - lim)/lim` (`timestep.f90:759`).
    assert_eq!(rel, 0.5);
}

#[test]
fn test_check_change_nonpositive_limit_leaves_ratio_and_relative_excess_unset()
{
    // `if (lim <= 0) return` before either is written (`timestep.f90:758`).
    let mut slot = 7.0;
    let mut rel = -3.0;
    let r = check_change(1.5, 0.0, 0.0, 1.0, "x", false, &mut slot, &mut rel);
    assert!(r.is_ok());
    assert_eq!((slot, rel), (7.0, -3.0));
}

#[test]
fn test_check_integer_limit_leaves_ratio_untouched_for_nonpositive_value_or_limit(
) {
    // `if (value <= 0 .or. limit <= 0) return` (`timestep.f90:404`).
    let mut r = 7.0;
    assert!(check_integer_limit(false, 1, 5, -1, 0, "x", false, &mut r).is_ok());
    assert!(check_integer_limit(false, 1, 0, -1, 9, "x", false, &mut r).is_ok());
    assert!(
        check_integer_limit(false, 1, 5, -1, -1, "x", false, &mut r).is_ok()
    );
    assert_eq!(r, 7.0);
    // `10/5 - 0.05 = 1.95` (`timestep.f90:405`), zeroed when `<= 1`.
    assert!(
        check_integer_limit(false, 1, 5, -1, 10, "x", false, &mut r).is_ok()
    );
    assert_eq!(r, 10.0_f64 / 5.0 - 0.05);
    assert!(check_integer_limit(false, 1, 5, -1, 5, "x", false, &mut r).is_ok());
    assert_eq!(r, 0.0);
    // Above a positive hard limit: retry, ratio untouched (`:392-401`).
    r = 7.0;
    let e = check_integer_limit(false, 1, 5, 8, 9, "x", false, &mut r);
    assert_eq!(e, Err(String::from("x hard limit")));
    assert_eq!(r, 7.0);
    assert!(check_integer_limit(false, 1, 5, 8, 9, "x", true, &mut r).is_ok());
}

#[test]
fn test_check_delta_mdot_zero_over_zero_leaves_nan_in_slot() {
    let model = delta_mdot_model(0.0, 0.0, 0.0, 0.0, 0.1, 0.2);
    let ctx = LimitCtx::new(&model, false).expect("LimitCtx::new");
    let mut slot = 0.0;
    assert!(check_delta_mdot(&ctx, &mut slot).is_ok());
    assert_eq!(slot.to_bits(), 0xFFF8_0000_0000_0000);
}

#[test]
fn test_check_delta_mdot_nonzero_over_zero_retries_or_writes_infinity() {
    let mdot = -1.0e-5 * M_SUN / SECYER;
    let m_retry = delta_mdot_model(mdot, 0.0, 0.0, 0.0, 0.1, 0.2);
    let ctx_retry = LimitCtx::new(&m_retry, false).expect("LimitCtx::new");
    let mut slot = 0.0;
    let err = check_delta_mdot(&ctx_retry, &mut slot).unwrap_err();
    assert!(matches!(
        err,
        CheckFailure::Retry(ref msg) if msg == "delta_mdot_hard_limit"
    ));

    let ctx_skip = LimitCtx::new(&m_retry, true).expect("LimitCtx::new");
    let mut slot_skip = 0.0;
    assert!(check_delta_mdot(&ctx_skip, &mut slot_skip).is_ok());
    assert_eq!(slot_skip, f64::INFINITY);

    let m_nohard = delta_mdot_model(mdot, 0.0, 0.0, 0.0, 0.1, -1.0);
    let ctx_nohard = LimitCtx::new(&m_nohard, false).expect("LimitCtx::new");
    let mut slot_nohard = 0.0;
    assert!(check_delta_mdot(&ctx_nohard, &mut slot_nohard).is_ok());
    assert_eq!(slot_nohard, f64::INFINITY);
}

#[test]
fn test_check_delta_mdot_negative_denom_clamps_ratio_to_zero() {
    let mdot = -2.0e-3 * M_SUN / SECYER;
    let model = delta_mdot_model(mdot, 0.0, -1.0e-3, 0.0, 0.5, 0.2);
    let ctx = LimitCtx::new(&model, false).expect("LimitCtx::new");
    let mut slot = 7.0;
    assert!(check_delta_mdot(&ctx, &mut slot).is_ok());
    assert_eq!(slot, 0.0);
}

#[test]
fn test_check_delta_mdot_equal_mdot_positive_denom_preserves_slot() {
    let mdot = -1.0e-5 * M_SUN / SECYER;
    let model = delta_mdot_model(mdot, mdot, 1.0e-3, 0.5, 0.1, 0.2);
    let ctx = LimitCtx::new(&model, false).expect("LimitCtx::new");
    let mut slot = 7.0;
    assert!(check_delta_mdot(&ctx, &mut slot).is_ok());
    assert_eq!(slot, 7.0);
}

#[test]
fn test_check_delta_mdot_positive_denom_soft_and_hard_limits() {
    let atol = 1.0e-3;
    let rtol = 0.5;
    let mdot_old = -1.0e-3 * M_SUN / SECYER;
    let mdot = -2.0e-3 * M_SUN / SECYER;
    let expected_denom =
        (atol * M_SUN) / SECYER + rtol * mdot.abs().max(mdot_old.abs());
    let expected_delta = (mdot - mdot_old).abs() / expected_denom;

    // Soft ratio <= 1.0 clamps to 0.0.
    let m_low = delta_mdot_model(mdot, mdot_old, atol, rtol, 1.0, -1.0);
    let ctx_low = LimitCtx::new(&m_low, false).expect("LimitCtx::new");
    let mut slot_low = 7.0;
    assert!(check_delta_mdot(&ctx_low, &mut slot_low).is_ok());
    assert_eq!(slot_low, 0.0);

    // Soft ratio > 1.0 reports `delta_mdot / lim`.
    let m_soft = delta_mdot_model(mdot, mdot_old, atol, rtol, 0.25, -1.0);
    let ctx_soft = LimitCtx::new(&m_soft, false).expect("LimitCtx::new");
    let mut slot_soft = 0.0;
    assert!(check_delta_mdot(&ctx_soft, &mut slot_soft).is_ok());
    assert_eq!(slot_soft, expected_delta / 0.25);

    // Hard limit exceeded triggers retry unless skipped.
    let m_hard = delta_mdot_model(mdot, mdot_old, atol, rtol, 0.25, 0.4);
    let ctx_hard = LimitCtx::new(&m_hard, false).expect("LimitCtx::new");
    let mut slot_hard = 0.0;
    let err = check_delta_mdot(&ctx_hard, &mut slot_hard).unwrap_err();
    assert!(matches!(
        err,
        CheckFailure::Retry(ref msg) if msg == "delta_mdot_hard_limit"
    ));

    let ctx_skip = LimitCtx::new(&m_hard, true).expect("LimitCtx::new");
    assert!(check_delta_mdot(&ctx_skip, &mut slot_hard).is_ok());
    assert_eq!(slot_hard, expected_delta / 0.25);
}

#[test]
fn test_before_near_zams_and_check_delta_hr_require_and_read_cached_photosphere(
) {
    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    model.save_start_values().expect("save_start_values");
    model.save_old_values();

    let nz = model.nz;
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.time_delta_coeff = 1.0;
            ctl_mut.ts_stop.delta_lgt_cntr_limit_only_after_near_zams = true;
            ctl_mut.ts_stop.delta_lgt_cntr_hard_limit = 0.05;
            ctl_mut.lnuc_div_l_zams_limit = 0.8;
        })
        .unwrap();
    model.ln_t[nz - 1] = model.ln_t_start[nz - 1] + 0.5 * LN_10;

    let mut slot = 0.0;
    let ctx_no_phot = LimitCtx::new(&model, false).expect("LimitCtx::new");
    assert!(matches!(
        check_dlg_t_cntr_change(&ctx_no_phot, &mut slot),
        Err(CheckFailure::Fatal(StarError::InvalidInput(_)))
    ));

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.delta_hr_hard_limit = 0.05;
    }).unwrap();
    model.aux.step_hist.l_phot_old = 1.0;
    model.aux.step_hist.teff_old = model.teff;
    // `timestep.f90:1997-1998`: `check_delta_HR` returns cleanly without failing
    // when `L_phot <= 0` (whereas `before_near_zams` requires `photosphere`).
    let ctx_no_phot_hr = LimitCtx::new(&model, false).expect("LimitCtx::new");
    assert!(check_delta_hr(&ctx_no_phot_hr, &mut slot).is_ok());

    // Populate `L_phot = 10 Lsun`, then shift live `eval_photosphere_info`
    // to `1e-3 Lsun` via `lum[0]` without updating `l_phot` (`timestep.f90:1324,1997`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 1.0;
    }).unwrap();
    model.lum[0] = 10.0 * L_SUN;
    crate::io::report::set_phot_info(&mut model);
    let cached = crate::io::report::cached_photosphere_info(&model)
        .expect("cached photosphere");
    assert_eq!(
        model.aux.step_hist.l_phot.to_bits(),
        cached.l_lsun.to_bits()
    );

    model.lum[0] = 1.0e-3 * L_SUN;
    let live = crate::io::report::eval_photosphere_info(&model);
    assert_ne!(live.l_lsun.to_bits(), cached.l_lsun.to_bits());

    // `before_near_zams` reads cached `L_phot = 10` -> skips hard limit.
    let ctx_cached = LimitCtx::new(&model, false).expect("LimitCtx::new");
    assert!(check_dlg_t_cntr_change(&ctx_cached, &mut slot).is_ok());
    // With `l_phot_old = l_phot` & `teff_old = model.teff`, `delta_HR = 0`
    // from cached `L_phot` (whereas mismatched `l_phot_old = 1e-3` triggers `Retry`).
    model.aux.step_hist.l_phot_old = cached.l_lsun;
    model.aux.step_hist.teff_old = model.teff;
    let ctx_cached_hr = LimitCtx::new(&model, false).expect("LimitCtx::new");
    assert!(check_delta_hr(&ctx_cached_hr, &mut slot).is_ok());
    model.aux.step_hist.l_phot_old = 1.0e-3;
    let ctx_shifted_hr = LimitCtx::new(&model, false).expect("LimitCtx::new");
    assert!(matches!(
        check_delta_hr(&ctx_shifted_hr, &mut slot),
        Err(CheckFailure::Retry(_))
    ));
}

#[test]
fn test_limit_ctx_and_timestep_controller_reject_short_power_arrays() {
    let mut model = crate::load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS");
    model.doing_first_model_of_run = false;
    model.save_old_values();
    assert!(LimitCtx::new(&model, false).is_ok());

    model.aux.eps_nuc_categories.truncate(model.nz - 1);
    let ctx_err = LimitCtx::new(&model, false)
        .err()
        .expect("short eps_nuc_categories must fail LimitCtx::new");
    assert!(ctx_err.to_string().contains("eps_nuc_categories"));
    let mut extras = crate::inlist::runner::DefaultStarExtras;
    let dt_err =
        crate::evolve::timestep_limits::timestep_controller_with_extras(
            &mut model,
            &mut extras,
        )
        .expect_err("short eps_nuc_categories must fail timestep_controller");
    assert!(matches!(
        dt_err,
        StarError::InvalidInput(ref msg) if msg.contains("eps_nuc_categories")
    ));
}

#[test]
fn test_616_l_phot_old_first_model_and_generation_lifecycle() {
    use crate::evolve::evolve::restore_from_old;
    use crate::evolve::struct_burn_mix::do_struct_burn_mix;

    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    model.save_start_values().expect("save_start_values");
    model.save_old_values();

    // When `doing_first_model_of_run = true`, `do_struct_burn_mix` initializes
    // `l_phot_old` from `xh[i_lum] / L_SUN` (`struct_burn_mix.f90:121-127`).
    model.doing_first_model_of_run = true;
    model.lum[0] = 7.5 * L_SUN;
    model.pack_xh();
    let expected_first = model.xh[model.layout.i_lum] / L_SUN;
    model.aux.need_to_setvars = false;
    let _ = do_struct_burn_mix(&mut model, 1.0e8, false, true, &[]);
    assert_eq!(
        model.aux.step_hist.l_phot_old.to_bits(),
        expected_first.to_bits()
    );

    // After `set_phot_info`, `save_old_values` shifts `l_phot -> l_phot_old`,
    // and `restore_from_old` restores `l_phot = l_phot_old`.
    crate::io::report::set_phot_info(&mut model);
    let phot_l = model.aux.step_hist.l_phot;
    assert!(phot_l > 0.0);
    model.save_old_values();
    assert_eq!(model.aux.step_hist.l_phot_old.to_bits(), phot_l.to_bits());
    model.aux.step_hist.l_phot = 123.0;
    restore_from_old(&mut model).expect("restore_from_old");
    assert_eq!(model.aux.step_hist.l_phot.to_bits(), phot_l.to_bits());

    // `check_lg_xne_cntr` (`timestep.o:0x5695-0x56b4`): when `xh1 = NaN`,
    // `f_max_mesa(xh1, 1e-10) = 1e-10` then `f_max_mesa(1e-10, f_max_mesa(xhe4, xc12))`
    // avoids NaN suppression on `xh1`.
    let ih1 = model.iso_names.iter().position(|n| n == "h1").expect("h1");
    let ihe4 = model
        .iso_names
        .iter()
        .position(|n| n == "he4")
        .expect("he4");
    let ic12 = model
        .iso_names
        .iter()
        .position(|n| n == "c12")
        .expect("c12");
    let ine20 = model
        .iso_names
        .iter()
        .position(|n| n == "ne20")
        .expect("ne20");
    let nz = model.nz;
    let sp = model.species;
    model.xa[(nz - 1) * sp + ih1] = f64::NAN;
    model.xa[(nz - 1) * sp + ihe4] = 0.01;
    model.xa[(nz - 1) * sp + ic12] = 0.01;
    model.xa[(nz - 1) * sp + ine20] = 0.05;
    model.xa_old[(nz - 1) * sp + ine20] = 0.25;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.delta_lg_xne_cntr_limit = 0.05;
        ctl_mut.ts_stop.delta_lg_xne_cntr_max = 0.0;
        ctl_mut.ts_stop.delta_lg_xne_cntr_min = -10.0;
    }).unwrap();
    let ctx_ne = LimitCtx::new(&model, false).expect("LimitCtx::new");
    let mut ne_slot = 0.0;
    assert!(check_lg_xne_cntr(&ctx_ne, &mut ne_slot).is_ok());
    assert!(ne_slot > 1.0);
}

#[test]
fn test_timestep_controller_non_keep_going_exits_increment_dt_why_retry_count()
{
    use crate::evolve::timestep::tlim;
    use crate::evolve::timestep_limits::timestep_controller_with_extras;
    use crate::inlist::runner::{
        DefaultStarExtras, ExtrasDirective, StarExtras,
    };
    use crate::state::aux_hooks::ResultReason;
    use crate::TimestepAction;

    struct CustomTsExtras {
        directive: ExtrasDirective,
    }
    impl StarExtras for CustomTsExtras {
        fn other_timestep_limit(
            &mut self,
            _m: &mut StarModel,
            _skip_hard_limit: bool,
            _dt: f64,
        ) -> (ExtrasDirective, f64) {
            (self.directive.clone(), 0.0)
        }
    }

    let make_model = || {
        let mut m = crate::load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        crate::hydro::vars::set_hydro_vars(&mut m, false, false)
            .expect("set_hydro_vars");
        m.save_start_values().expect("save_start_values");
        m.save_old_values();
        m.doing_first_model_of_run = false;
        m.dt = 1.0e5;
        m.dt_next = 1.0e5;
        m
    };

    // 1. `check_varcontrol_limit`: `varcontrol_target < min_allowed_varcontrol_target` -> Terminate.
    let mut m_vc = make_model();
    m_vc.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.varcontrol_target = 1.0e-12;
        ctl_mut.ts_stop.min_allowed_varcontrol_target = 1.0e-4;
    }).unwrap();
    let mut def_extras = DefaultStarExtras;
    let (act_vc, _, redo_vc) =
        timestep_controller_with_extras(&mut m_vc, &mut def_extras)
            .expect("varcontrol terminate");
    assert!(matches!(act_vc, TimestepAction::Terminate(_)));
    assert!(!redo_vc);
    assert_eq!(m_vc.aux.step_hist.dt_why_retry_count[tlim::STRUC - 1], 1);
    assert_eq!(
        m_vc.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );

    // 2. `other_timestep_limit` returning `Retry`.
    let mut m_retry = make_model();
    m_retry.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.use_other_timestep_limit = true;
    }).unwrap();
    let mut retry_extras = CustomTsExtras {
        directive: ExtrasDirective::Retry,
    };
    let (act_retry, _, redo_retry) =
        timestep_controller_with_extras(&mut m_retry, &mut retry_extras)
            .expect("other_timestep_limit retry");
    assert!(matches!(act_retry, TimestepAction::Retry(_)));
    assert!(!redo_retry);
    assert_eq!(
        m_retry.aux.step_hist.dt_why_retry_count
            [tlim::OTHER_TIMESTEP_LIMIT - 1],
        1
    );
    assert_eq!(
        m_retry.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );

    // 3. `other_timestep_limit` returning `Redo`.
    let mut m_redo = make_model();
    m_redo.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.use_other_timestep_limit = true;
    }).unwrap();
    let mut redo_extras = CustomTsExtras {
        directive: ExtrasDirective::Redo,
    };
    let (act_redo, _, redo_flag) =
        timestep_controller_with_extras(&mut m_redo, &mut redo_extras)
            .expect("other_timestep_limit redo");
    assert_eq!(act_redo, TimestepAction::KeepGoing);
    assert!(redo_flag);
    assert_eq!(
        m_redo.aux.step_hist.dt_why_retry_count[tlim::OTHER_TIMESTEP_LIMIT - 1],
        1
    );
    assert_eq!(
        m_redo.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );

    // 4. `other_timestep_limit` returning `Terminate`.
    let mut m_term = make_model();
    m_term.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.use_other_timestep_limit = true;
    }).unwrap();
    let mut term_extras = CustomTsExtras {
        directive: ExtrasDirective::Terminate(String::from("custom_ts_stop")),
    };
    let (act_term, _, redo_term) =
        timestep_controller_with_extras(&mut m_term, &mut term_extras)
            .expect("other_timestep_limit terminate");
    assert_eq!(
        act_term,
        TimestepAction::Terminate(String::from("custom_ts_stop"))
    );
    assert!(!redo_term);
    assert_eq!(
        m_term.aux.step_hist.dt_why_retry_count[tlim::OTHER_TIMESTEP_LIMIT - 1],
        1
    );
    assert_eq!(
        m_term.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );
}

#[test]
fn test_dt_why_skips_zero_rejects_above_num_tlim_and_unpacked_xh_errors() {
    use crate::evolve::struct_burn_mix::do_struct_burn_mix;
    use crate::evolve::timestep::tlim;

    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    // Index `0` matches upstream `if (i_limit > 0)` (`timestep.f90:366, 378`)
    // by returning `Ok(())` without changing counts; indices above `NUM_TLIM`
    // return `Err(StarError::InvalidInput)` (`#169`).
    assert!(model.aux.step_hist.record_dt_why(0).is_ok());
    assert!(model.aux.step_hist.dt_why_count.iter().all(|&c| c == 0));
    assert!(matches!(
        model.aux.step_hist.record_dt_why(tlim::NUM_TLIM + 1),
        Err(StarError::InvalidInput(_))
    ));
    assert!(model.aux.step_hist.record_dt_why_retry(0).is_ok());
    assert!(model
        .aux
        .step_hist
        .dt_why_retry_count
        .iter()
        .all(|&c| c == 0));
    assert!(matches!(
        model.aux.step_hist.record_dt_why_retry(tlim::NUM_TLIM + 1),
        Err(StarError::InvalidInput(_))
    ));

    // Unpacked `xh` when `doing_first_model_of_run = true` must error instead
    // of falling back to `l_phot_old = 0.0`.
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    model.save_start_values().expect("save_start_values");
    model.save_old_values();
    model.doing_first_model_of_run = true;
    model.aux.need_to_setvars = false;
    model.xh.clear();
    let err = do_struct_burn_mix(&mut model, 1.0e8, false, true, &[])
        .expect_err("unpacked xh must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
fn test_rsp2_terminate_dt_and_max_age_skip_cycle_period_cap() {
    use crate::evolve::evolve::pick_next_timestep_after_terminate;
    use crate::inlist::runner::DefaultStarExtras;

    let mut model = crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");

    // Item 1 (`#1289`): `pick_next_timestep_after_terminate` must not cap
    // `dt_next` by `rsp.period / rsp2.target_steps_per_cycle`.
    crate::hydro::vars::set_hydro_vars(&mut model, false, false)
        .expect("set_hydro_vars");
    crate::io::report::set_phot_info(&mut model);
    model.save_start_values().expect("save_start_values");
    // Upstream's `save_start_values` also sets `ye_start` and
    // `eps_nuc_start` (`star/private/struct_burn_mix.f90:309-311`), which
    // `check_dlog_eps_nuc_change` reads unguarded (`timestep.f90:1453`).
    crate::evolve::support::snapshot_step_start_extras(&mut model);
    model.save_old_values();
    model.doing_first_model_of_run = false;
    model.dt = 1.0e8;
    model.aux.step_hist.total_energy_end = -1.0e48;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2_flag = true;
        ctl_mut.rsp2.target_steps_per_cycle = 100;
    }).unwrap();
    model.aux.rsp.period = 1000.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.force_timestep = 500.0;
    }).unwrap();
    let mut extras = DefaultStarExtras;
    pick_next_timestep_after_terminate(&mut model, &mut extras)
        .expect("pick_next_timestep_after_terminate");
    assert_eq!(model.dt_next.to_bits(), 500.0_f64.to_bits());
}

#[test]
fn test_do_struct_burn_mix_distinguishes_hydro_failed_to_converge_vs_nonzero_ierr(
) {
    use crate::evolve::struct_burn_mix::do_struct_burn_mix;
    use crate::evolve::timestep::tlim;
    use crate::inlist::runner::ExtrasDirective;
    use crate::state::aux_hooks::{
        OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
        OtherSolverMonitor, OtherSolverMonitorHandle, ResultReason,
    };

    struct AbortMonitor;
    impl OtherSolverMonitor for AbortMonitor {
        fn call(
            &self,
            model: &mut StarModel,
            _iter: usize,
            _passed_tol_tests: bool,
            _correction_norm: f64,
            _max_correction: f64,
            _residual_norm: f64,
            _max_residual: f64,
        ) -> Result<(), StarError> {
            // The hook's `ierr` (`star/private/star_solver.f90:601-605`).
            model.aux.solver_ierr =
                Some(crate::state::hydro_state::SolverIerr::Known(-1));
            Err(StarError::MicrophysicsError(String::from(
                "monitor requested abort",
            )))
        }
    }

    struct FailBeforeHook;
    impl OtherBeforeStructBurnMix for FailBeforeHook {
        fn call(
            &self,
            _model: &mut StarModel,
            _dt: f64,
        ) -> Result<ExtrasDirective, StarError> {
            Err(StarError::MicrophysicsError(String::from(
                "pre-solve hook error",
            )))
        }
    }

    let load_prepared = |dt: f64| {
        let mut m = crate::init::zams::load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        m.dt = dt;
        m.dt_next = dt;
        m.doing_first_model_of_run = false;
        let _state = crate::evolve::evolve::star_evolve_step_part1(
            &mut m,
            true,
            true,
            false,
            &mut crate::inlist::runner::DefaultStarExtras,
        )
        .expect("star_evolve_step_part1");
        m
    };

    // 1. Solver `other_solver_monitor` abort maps to `NonzeroIerr` (`:587`)
    //    and increments `dt_why_retry_count[SOLVER - 1]`.
    let mut m_mon = load_prepared(1.0e8);
    m_mon.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_solver_monitor = true;
    }).unwrap();
    m_mon.aux.other_solver_monitor =
        Some(OtherSolverMonitorHandle::new(AbortMonitor));
    let err_mon = do_struct_burn_mix(&mut m_mon, 1.0e8, false, true, &[])
        .expect_err("monitor abort must fail");
    assert!(
        err_mon.is_retriable(),
        "expected retriable monitor abort, got {err_mon:?}"
    );
    assert_eq!(m_mon.aux.step_hist.result_reason, ResultReason::NonzeroIerr);
    assert_eq!(m_mon.aux.step_hist.dt_why_retry_count[tlim::SOLVER - 1], 1);

    // 2. Newton non-convergence maps to `HydroFailedToConverge` (`:601`) and
    //    increments `dt_why_retry_count[SOLVER - 1]`.
    let mut m_conv = load_prepared(1.0e14);
    m_conv.solver_first_try_of_step = false;
    m_conv.solver_skip_global_corr_coeff_limit = false;
    m_conv.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_gold_tolerances = false;
        ctl_mut.tol_residual_norm1 = -1.0;
        ctl_mut.tol_max_residual1 = -1.0;
        ctl_mut.corr_norm_jump_limit = 1.0e-12;
    }).unwrap();
    let err_conv = do_struct_burn_mix(&mut m_conv, 1.0e14, false, true, &[])
        .expect_err("large dt with impossible residual tol must fail");
    assert!(
        err_conv.is_retriable(),
        "expected retriable convergence fail, got {err_conv:?}"
    );
    assert_eq!(
        m_conv.aux.step_hist.result_reason,
        ResultReason::HydroFailedToConverge
    );
    assert_eq!(m_conv.aux.step_hist.dt_why_retry_count[tlim::SOLVER - 1], 1);

    // 3. Pre-solver retriable failure in `other_before_struct_burn_mix` maps to
    //    `NonzeroIerr` without counting as a solver retry.
    let mut m_pre = load_prepared(1.0e8);
    m_pre.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    m_pre.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FailBeforeHook));
    let err_pre = do_struct_burn_mix(&mut m_pre, 1.0e8, false, true, &[])
        .expect_err("pre hook error must fail");
    assert!(
        err_pre.is_retriable(),
        "expected retriable pre-hook err, got {err_pre:?}"
    );
    assert_eq!(m_pre.aux.step_hist.result_reason, ResultReason::NonzeroIerr);
    assert_eq!(m_pre.aux.step_hist.dt_why_retry_count[tlim::SOLVER - 1], 0);
}

#[test]
fn test_evolve_step_preserves_result_reason_across_remesh_abandon_and_resets_on_new_try(
) {
    use crate::evolve::evolve::star_evolve_step_outcome_with_extras;
    use crate::inlist::runner::{ExtrasDirective, StarExtras};
    use crate::state::aux_hooks::{
        OtherSolverMonitor, OtherSolverMonitorHandle, ResultReason,
    };

    struct DirectiveOnceOrAlways {
        directive: ExtrasDirective,
        max_calls: usize,
        calls: usize,
    }
    impl StarExtras for DirectiveOnceOrAlways {
        fn other_timestep_limit(
            &mut self,
            _m: &mut StarModel,
            _skip_hard_limit: bool,
            _dt: f64,
        ) -> (ExtrasDirective, f64) {
            self.calls += 1;
            if self.calls <= self.max_calls {
                (self.directive.clone(), 0.0)
            } else {
                (ExtrasDirective::KeepGoing, 0.0)
            }
        }
    }

    struct AbortMonitor;
    impl OtherSolverMonitor for AbortMonitor {
        fn call(
            &self,
            model: &mut StarModel,
            _iter: usize,
            _passed_tol_tests: bool,
            _correction_norm: f64,
            _max_correction: f64,
            _residual_norm: f64,
            _max_residual: f64,
        ) -> Result<(), StarError> {
            // The hook's `ierr` (`star/private/star_solver.f90:601-605`).
            model.aux.solver_ierr =
                Some(crate::state::hydro_state::SolverIerr::Known(-1));
            Err(StarError::MicrophysicsError(String::from("abort monitor")))
        }
    }

    let make_model = || {
        let mut m = crate::init::zams::load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                okay_to_remesh: true,
                mesh_delta_coeff: 0.5,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS");
        m.dt = 1.0e11;
        m.dt_next = 1.0e11;
        m.doing_first_model_of_run = false;
        m
    };

    // 1. `max_number_retries` preserves `TimestepLimits` across remesh `abandon_step`.
    let mut m_retry = make_model();
    m_retry.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_number_retries = 1;
        ctl_mut.ts_stop.use_other_timestep_limit = true;
    }).unwrap();
    let mut extras_retry = DirectiveOnceOrAlways {
        directive: ExtrasDirective::Retry,
        max_calls: 10,
        calls: 0,
    };
    let err_retry = star_evolve_step_outcome_with_extras(
        &mut m_retry,
        true,
        false,
        true,
        &mut extras_retry,
    )
    .expect_err("max_number_retries must terminate");
    assert!(matches!(
        err_retry,
        StarError::Terminated { ref reason, .. } if reason == "max_number_retries"
    ));
    assert_eq!(
        m_retry.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );

    // 2. `redo_limit` preserves `TimestepLimits` across remesh `abandon_step`.
    let mut m_redo = make_model();
    m_redo.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.redo_limit = 1;
        ctl_mut.ts_stop.use_other_timestep_limit = true;
    }).unwrap();
    let mut extras_redo = DirectiveOnceOrAlways {
        directive: ExtrasDirective::Redo,
        max_calls: 10,
        calls: 0,
    };
    let err_redo = star_evolve_step_outcome_with_extras(
        &mut m_redo,
        true,
        false,
        true,
        &mut extras_redo,
    )
    .expect_err("redo_limit must terminate");
    assert!(matches!(
        err_redo,
        StarError::Terminated { ref reason, .. } if reason == "redo_limit"
    ));
    assert_eq!(
        m_redo.aux.step_hist.result_reason,
        ResultReason::TimestepLimits
    );

    // 3. Solver `NonzeroIerr` is preserved when `max_number_retries = 0` aborts after remesh.
    let mut m_mon = make_model();
    m_mon.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_number_retries = 0;
        ctl_mut.use_other_solver_monitor = true;
    }).unwrap();
    m_mon.aux.other_solver_monitor =
        Some(OtherSolverMonitorHandle::new(AbortMonitor));
    let mut extras_def = crate::inlist::runner::DefaultStarExtras;
    let err_mon = star_evolve_step_outcome_with_extras(
        &mut m_mon,
        true,
        false,
        true,
        &mut extras_def,
    )
    .expect_err("solver abort must hit max_number_retries");
    assert!(matches!(
        err_mon,
        StarError::Terminated { ref reason, .. } if reason == "max_number_retries"
    ));
    assert_eq!(m_mon.aux.step_hist.result_reason, ResultReason::NonzeroIerr);

    // 4. `prepare_for_new_try` resets `result_reason` back to `Normal` on a retry that succeeds.
    let mut m_rec = make_model();
    m_rec.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.max_number_retries = 5;
        ctl_mut.ts_stop.use_other_timestep_limit = true;
    }).unwrap();
    let mut extras_once = DirectiveOnceOrAlways {
        directive: ExtrasDirective::Retry,
        max_calls: 1,
        calls: 0,
    };
    let (rep_rec, term_rec) = star_evolve_step_outcome_with_extras(
        &mut m_rec,
        true,
        false,
        true,
        &mut extras_once,
    )
    .expect("retry succeeds on second try");
    assert!(term_rec.is_none());
    assert_eq!(rep_rec.retries, 1);
    assert_eq!(m_rec.aux.step_hist.result_reason, ResultReason::Normal);
}

#[test]
fn test_mesa_maxval_minval_h211_and_slice_prefix_guards() {
    use crate::evolve::timestep::{eval_h211_factor, maxval_mesa, minval_mesa};
    use crate::evolve::timestep_checks::{
        check_delta_mstar, check_dl_div_l, check_dlg_t_max_at_high_t_change,
        check_dlg_t_max_change, LimitCtx,
    };
    use crate::evolve::timestep_limits::timestep_controller_with_extras;
    use crate::inlist::runner::DefaultStarExtras;
    use crate::TimestepAction;
    use spyres_const::{L_SUN, M_SUN};

    assert_eq!(maxval_mesa(&[]), -f64::MAX);
    assert_eq!(minval_mesa(&[]), f64::MAX);
    assert_eq!(maxval_mesa(&[f64::NAN, f64::NAN]), -f64::MAX);
    assert_eq!(minval_mesa(&[f64::NAN, f64::NAN]), f64::MAX);
    assert_eq!(maxval_mesa(&[f64::NAN, 2.0, 5.0]), 5.0);
    assert_eq!(minval_mesa(&[f64::NAN, 5.0, 2.0]), 2.0);
    // gfortran `maxsd acc, elem` / `minsd acc, elem` skips intermediate NaNs cleanly.
    assert_eq!(maxval_mesa(&[2.0, f64::NAN, 5.0]), 5.0);
    assert_eq!(minval_mesa(&[5.0, f64::NAN, 2.0]), 2.0);

    // `f_max_mesa(NaN, 1e-10)` yields `1e-10`, clamping `raw_factor = 1e10` to `max_tf = 1.5`.
    assert_eq!(
        eval_h211_factor(f64::NAN, 0.0, 1.0, 1.0, 1.5, 0.5),
        (1.5, true, false)
    );
    // And with `max_timestep_factor <= 0.0`, `min_timestep_factor` is checked cleanly.
    assert_eq!(
        eval_h211_factor(100.0, 0.0, 1.0, 1.0, -1.0, 0.5),
        (0.5, false, true)
    );

    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let ih1 = cat.get_nuclide_index("h1").expect("h1");
    let mut model = StarModel::new(
        3,
        vec![ih1],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dm = vec![M_SUN / 3.0; 3];
    model.dq = vec![1.0 / 3.0; 3];
    model.lum = vec![0.1 * L_SUN; 3];
    model.lum_start = vec![0.1 * L_SUN; 3];
    // Append oversize tail beyond `nz = 3` that must be ignored by `maxval_mesa(&..[..nz])`.
    model.ln_t = vec![10.0, 11.0, 12.0, 100.0, 200.0];
    model.ln_t_start = vec![10.0, 11.0, 12.0, 150.0, 250.0];
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.dl_div_l_limit_min_l = 1.0;
            ctl_mut.ts_stop.dl_div_l_limit = 0.5;
            ctl_mut.ts_stop.dl_div_l_hard_limit = -1.0;
            ctl_mut.ts_stop.delta_lgt_max_limit_lgt_min = 0.0;
            ctl_mut.ts_stop.delta_lgt_max_limit_only_after_near_zams = false;
            ctl_mut.ts_stop.delta_lgt_max_limit = 0.1;
            ctl_mut.ts_stop.delta_lgt_max_hard_limit = -1.0;
            ctl_mut.ts_stop.delta_lgt_max_at_high_t_limit_lgt_min = 0.0;
            ctl_mut.ts_stop.delta_lgt_max_at_high_t_limit = 0.1;
            ctl_mut.ts_stop.delta_lgt_max_at_high_t_hard_limit = -1.0;
        })
        .unwrap();

    let ctx = LimitCtx::new(&model, false).expect("LimitCtx");
    let mut dl_slot = 9.0;
    check_dl_div_l(&ctx, &mut dl_slot).expect("check_dl_div_l");
    // Upstream `check_dL_div_L` starts `max_dL_div_L = -1` and writes `-1 / lim`
    // unconditionally (`timestep.f90:697, 727`) when no cell reaches `min_L`.
    assert_eq!(dl_slot, -2.0);

    let mut max_t_slot = 4.0;
    check_dlg_t_max_change(&ctx, &mut max_t_slot).expect("dlg_t_max");
    assert_eq!(max_t_slot, 0.0);

    let mut hi_t_slot = 4.0;
    check_dlg_t_max_at_high_t_change(&ctx, &mut hi_t_slot)
        .expect("dlg_t_max_hi");
    assert_eq!(hi_t_slot, 0.0);

    // `check_delta_mstar` evaluates `log10(mstar / mstar_old)` unconditionally
    // (`timestep.f90:1922`) and has no finiteness stop: with the default
    // `delta_lg_star_mass_hard_limit = -1` and `delta_lg_star_mass_limit =
    // 5d-3`, an infinite change gives `dt_limit_ratio = +inf` (`:1936`).
    model.mstar = M_SUN;
    model.mstar_old = 0.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.delta_lg_star_mass_hard_limit = -1.0;
        ctl_mut.ts_stop.delta_lg_star_mass_limit = 5.0e-3;
    }).unwrap();
    let ctx_bad_m = LimitCtx::new(&model, false).expect("LimitCtx bad_m");
    let mut m_slot = 0.0;
    check_delta_mstar(&ctx_bad_m, &mut m_slot).expect("check_delta_mstar");
    assert_eq!(m_slot, f64::INFINITY);

    // `timestep_controller` honors `stop_for_bad_nums` when `dt_next` is non-finite.
    let mut m_dt = crate::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    crate::hydro::vars::set_hydro_vars(&mut m_dt, false, false)
        .expect("hydro_vars");
    m_dt.save_start_values().expect("save_start_values");
    m_dt.save_old_values();
    m_dt.doing_first_model_of_run = true;
    m_dt.dt = f64::NAN;
    let mut extras = DefaultStarExtras;
    let (act_bad, _, _) =
        timestep_controller_with_extras(&mut m_dt, &mut extras)
            .expect("stop_for_bad_nums = false");
    assert_eq!(
        act_bad,
        TimestepAction::Terminate(String::from("timestep_controller"))
    );

    m_dt.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    m_dt.dt = f64::NAN;
    m_dt.dt_next = 1.0;
    let err_bad = timestep_controller_with_extras(&mut m_dt, &mut extras)
        .expect_err("stop_for_bad_nums = true must fail");
    assert!(matches!(err_bad, StarError::InvalidInput(_)));

    // `restore_from_old` (`set_current_to_old`, `evolve_support.f90:211-216`)
    // stops on non-finite `omega = j_rot / i_rot` when `stop_for_bad_nums = true`.
    let mut m_rot = crate::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams rot");
    m_rot.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
        ctl_mut.stop_for_bad_nums = true;
    }).unwrap();
    crate::hydro::vars::set_hydro_vars(&mut m_rot, false, false)
        .expect("hydro_vars rot");
    m_rot.save_start_values().expect("save_start_values rot");
    m_rot.save_old_values();
    let nz_rot = m_rot.nz;
    m_rot.ln_r_old = vec![f64::NEG_INFINITY; nz_rot];
    m_rot.aux.j_rot_old = vec![1.0; nz_rot];
    m_rot.aux.omega_old = vec![0.0; nz_rot];
    let err_omega = crate::evolve::evolve::restore_from_old(&mut m_rot)
        .expect_err("stop_for_bad_nums = true must reject non-finite omega");
    assert!(matches!(err_omega, StarError::InvalidInput(_)));
}

#[test]
fn test_check_dx_hard_limit_retry_records_culprit_species_and_cell() {
    let mut model = mix_bdy_dx_model();
    // `dX_div_X_hard_limit(1)` below the zone-3 change `0.4/0.3`
    // (`star/private/timestep.f90:604-610`).
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.dx_div_x_hard_limit[0] = 1.0;
    }).unwrap();
    crate::mix::mix_info::locate_mixing_boundaries_in_place(&mut model);
    let (q, loc) = (
        model.aux.mixing.mix_bdy_q.clone(),
        model.aux.mixing.mix_bdy_loc.clone(),
    );
    let mut diag = TlimDiagnostics::default();
    let err = check_dx_limits(&model, false, q.len(), &loc, &q, 7.0, &mut diag)
        .expect_err("hard limit");
    assert!(matches!(err, CheckFailure::Retry(_)));
    assert_eq!(diag.tlim_dx_div_x_species, 1);
    assert_eq!(diag.tlim_dx_div_x_cell, 4);
}

#[test]
fn test_check_dx_rejects_missing_xa_old_snapshot() {
    let mut model = mix_bdy_dx_model();
    model.xa_old.clear();
    let err = check_dx_limits(
        &model,
        false,
        0,
        &[],
        &[],
        7.0,
        &mut TlimDiagnostics::default(),
    )
    .expect_err("missing xa_old");
    assert!(matches!(err, CheckFailure::Fatal(_)));
}

/// An `other_before_struct_burn_mix` returning a fixed result.
struct FixedBeforeHook(crate::inlist::runner::ExtrasDirective);

impl crate::state::aux_hooks::OtherBeforeStructBurnMix for FixedBeforeHook {
    fn call(
        &self,
        _model: &mut StarModel,
        _dt: f64,
    ) -> Result<crate::inlist::runner::ExtrasDirective, StarError> {
        Ok(self.0.clone())
    }
}

#[test]
fn test_before_struct_burn_mix_retry_redo_terminate_end_the_step() {
    use crate::evolve::struct_burn_mix::do_struct_burn_mix;
    use crate::inlist::runner::ExtrasDirective;
    use crate::state::aux_hooks::{
        OtherBeforeStructBurnMixHandle, ResultReason,
    };

    let mut base = crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    base.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_before_struct_burn_mix = true;
    }).unwrap();
    base.aux.need_to_setvars = false;
    base.aux.step_hist.result_reason = ResultReason::Normal;

    // `if (do_struct_burn_mix /= keep_going) return`
    // (`star/private/struct_burn_mix.f90:64-67`): `retry` is a retriable
    // failure that leaves `result_reason` alone.
    let mut m = base.clone();
    m.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FixedBeforeHook(
            ExtrasDirective::Retry,
        )));
    let err =
        do_struct_burn_mix(&mut m, 1.0e8, false, true, &[]).expect_err("retry");
    assert!(err.is_retriable());
    assert_eq!(m.aux.step_hist.result_reason, ResultReason::Normal);
    assert!(!m.aux.struct_burn_mix_redo);
    assert!(!m.aux.doing_struct_burn_mix);

    // `redo` flags the step driver.
    let mut m = base.clone();
    m.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FixedBeforeHook(
            ExtrasDirective::Redo,
        )));
    let err =
        do_struct_burn_mix(&mut m, 1.0e8, false, true, &[]).expect_err("redo");
    assert!(err.is_retriable());
    assert!(m.aux.struct_burn_mix_redo);

    // `terminate` ends the run with the hook's code.
    let mut m = base.clone();
    m.aux.other_before_struct_burn_mix =
        Some(OtherBeforeStructBurnMixHandle::new(FixedBeforeHook(
            ExtrasDirective::Terminate(String::from("hook_stop")),
        )));
    let err = do_struct_burn_mix(&mut m, 1.0e8, false, true, &[])
        .expect_err("terminate");
    assert!(matches!(
        err,
        StarError::Terminated { ref reason, .. } if reason == "hook_stop"
    ));
}

#[test]
fn test_use_other_split_burn_without_hook_is_an_error() {
    use crate::evolve::struct_burn_mix::op_split_burn_zones;

    let mut m = crate::init::zams::load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_other_split_burn = true;
        ctl_mut.op_split_burn_min_t = 1.0;
    }).unwrap();
    m.save_start_values().expect("save_start_values");
    let err = op_split_burn_zones(&mut m, 1.0e8).expect_err("no hook");
    assert!(matches!(
        err,
        StarError::InvalidInput(ref msg) if msg.contains("other_split_burn")
    ));
}

/// Records of `write(*,1)`, `write(*,2)` and `write(*,3)` with MESA's
/// `formats` include, measured with the SDK gfortran (`-fno-sign-zero`):
/// `write(*,1) 'lgTeff', 3.7d0`, `write(*,2) 'ye', 12, 0.5d0`,
/// `write(*,3) 'timestep_hold > model_number, so no timestep increase',
/// 105, 100`, `write(*,1) 'ne20    ' // ' X', 1d-3` and
/// `write(*,2) 'min_dr_div_cs', 17, 1.25d-3`.
#[test]
fn test_mesa_format_records_match_measured_gfortran_formats_1_2_3() {
    assert_eq!(
        mesa_format_records("lgTeff", &[], &[3.7]),
        vec![format!("{:>55}    3.7000000000000002D+00", "lgTeff")]
    );
    assert_eq!(
        mesa_format_records("ye", &[12], &[0.5]),
        vec![format!(
            "{:>55}          12    5.0000000000000000D-01",
            "ye"
        )]
    );
    assert_eq!(
        timestep_hold_records(105, 100),
        vec![String::from(
            "  timestep_hold > model_number, so no timestep increase         \
             105         100"
        )]
    );
    assert_eq!(
        mesa_format_records("ne20     X", &[], &[1.0e-3]),
        vec![format!("{:>55}    1.0000000000000000D-03", "ne20     X")]
    );
    assert_eq!(
        mesa_format_records("min_dr_div_cs", &[17], &[1.25e-3]),
        vec![format!(
            "{:>55}          17    1.2500000000000000D-03",
            "min_dr_div_cs"
        )]
    );
}

/// `write(*,2) 'hard limit delta xa', 3, dX_hard_limit` with a
/// 100-element array (`timestep.f90:591`): gfortran writes 99 reals on the
/// first record and, by format reversion, the 100th on a second one.
#[test]
fn test_mesa_format_records_reverts_to_the_real_group_after_99_items() {
    let recs = mesa_format_records("hard limit delta xa", &[3], &[0.1; 100]);
    assert_eq!(recs.len(), 2);
    let item = "    1.0000000000000001D-01";
    assert_eq!(
        recs[0],
        format!(
            "{:>55}           3{}",
            "hard limit delta xa",
            item.repeat(99)
        )
    );
    assert_eq!(recs[1], item);
}

/// `write(*, '(a30, i5, 99(/,a30,e20.10))')` at `timestep.f90:613-616`,
/// measured with the SDK gfortran for `name = 'ne20'`, `k = 1234`,
/// `delta_X_div_X = 0.75` and a 100-element hard-limit array of
/// `0.3d0*1.5d0`: 53 records, the later ones holding the eight raw bytes
/// of the REAL written under `a30`.
#[test]
fn test_dx_div_x_hard_limit_records_match_measured_gfortran_bytes() {
    let h = 0.3 * 1.5;
    let recs = dx_div_x_hard_limit_records("ne20", 1234, 0.75, h);
    assert_eq!(recs.len(), 53);
    assert_eq!(
        recs[0],
        format!("{:>30} 1234", "delta_X_div_X ne20").into_bytes()
    );
    assert_eq!(
        recs[1],
        format!("{:>30}    0.7500000000E+00", "delta_X_div_X").into_bytes()
    );
    assert_eq!(
        recs[2],
        format!("{:>30}    0.4500000000E+00", "dX_div_X_hard_limit")
            .into_bytes()
    );
    let mut raw = vec![b' '; 22];
    raw.extend_from_slice(&h.to_le_bytes());
    let mut pair = raw.clone();
    pair.extend_from_slice(b"    0.4500000000E+00");
    for r in &recs[3..52] {
        assert_eq!(r, &pair);
    }
    assert_eq!(recs[52], raw);
}

/// `write(*, '(a30, f20.10, 99e20.10)') 'delta_mdot_hard_limit', 2.5d0, 1d0`
/// as the SDK gfortran writes it (`timestep.f90:1902-1903`).
#[test]
fn test_a30_f20_e20_matches_measured_gfortran_record() {
    assert_eq!(
        a30_f20_e20("delta_mdot_hard_limit", 2.5, 1.0),
        "         delta_mdot_hard_limit        2.5000000000    0.1000000000E+01"
    );
}

/// Two-zone model whose outer zone changes `L` by a factor of two and
/// `lgP` by `1/ln10`, past the hard limits of `check_dL_div_L` and
/// `check_dlgP_change`.
fn hard_limit_report_model(report: bool) -> StarModel {
    let mut model = mix_bdy_dx_model();
    let nz = model.nz;
    model.lum = vec![L_SUN; nz];
    model.lum_start = vec![L_SUN; nz];
    model.lum[0] = 2.0 * L_SUN;
    model.ln_peos = vec![40.0; nz];
    model.ln_peos_start = vec![40.0; nz];
    model.ln_peos[0] = 41.0;
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            let ts = &mut ctl_mut.ts_stop;
            ts.dl_div_l_limit_min_l = 0.5;
            ts.dl_div_l_limit = 0.0;
            ts.dl_div_l_hard_limit = 0.1;
            ts.delta_lgp_limit_min_lgp = -100.0;
            ts.delta_lgp_limit = 0.0;
            ts.delta_lgp_hard_limit = 0.01;
            ctl_mut.output.report_dt_hard_limit_retries = report;
        })
        .unwrap();
    model
}

/// `write(*,2) 'L', L` (`timestep.f90:712`) and `write(*,3) 'lgP', i,
/// s% lnPeos(i)/ln10` (`timestep.f90:804`) pass a REAL to an `i12`, where
/// gfortran stops with a runtime format error: with the report on, the
/// hard-limit retry becomes an explicit error naming the line; with it off,
/// the retry is unchanged.
#[test]
fn test_report_writes_with_a_real_under_i12_are_explicit_errors() {
    let off = hard_limit_report_model(false);
    let ctx = LimitCtx::new(&off, false).expect("LimitCtx::new");
    let mut slot = 0.0;
    assert!(matches!(
        check_dl_div_l(&ctx, &mut slot),
        Err(CheckFailure::Retry(ref m)) if m == "dL_div_L hard limit"
    ));
    assert!(matches!(
        check_dlg_p_change(&ctx, &mut slot),
        Err(CheckFailure::Retry(ref m)) if m == "delta_lgP hard limit"
    ));

    let on = hard_limit_report_model(true);
    let ctx = LimitCtx::new(&on, false).expect("LimitCtx::new");
    for (result, line) in [
        (check_dl_div_l(&ctx, &mut slot), "timestep.f90:712"),
        (check_dlg_p_change(&ctx, &mut slot), "timestep.f90:804"),
    ] {
        match result {
            Err(CheckFailure::Fatal(StarError::InvalidInput(msg))) => {
                assert!(msg.contains(line), "{msg}");
                assert!(msg.contains("runtime format error"), "{msg}");
            }
            other => panic!("expected a fatal format error, got {other:?}"),
        }
    }
    // `skip_hard_limit` takes no retry, so nothing is written.
    let ctx_skip = LimitCtx::new(&on, true).expect("LimitCtx::new");
    assert!(check_dl_div_l(&ctx_skip, &mut slot).is_ok());
}
