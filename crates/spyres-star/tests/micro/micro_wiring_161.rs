// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#161`  star microphysics
//! call-site alignment tests (`do_eos`, `do_neu`, `do_kap`, `do_net`, and
//! profile diagnostic columns).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_const::{
    AVO, CRAD, FOUR_THIRDS_PI, KERG, LN10, ONE_THIRD, QE, SECYER,
};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::io::profile::{
    format_star_profile_text, parse_star_profile_columns,
};
use spyres_star::micro::micro::{
    change_model_network, do_eos, do_kap, do_net, do_neu, resolve_model_net,
    set_basic_vars,
};
use spyres_star::{
    do_struct_burn_mix, load_zams_model, op_split_burn_zones,
    record_start_of_step_energy_integrals, set_hydro_vars, StarControls,
    StarError, StarJobControls,
};

fn zams_controls() -> StarControls {
    StarControls {
        zbase: 0.02,
        ..StarControls::default()
    }
}

#[test]
fn test_do_eos_matches_upstream_prad_gam_and_rejects_extreme_states() {
    let mut model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    set_basic_vars(&mut model).expect("set_basic_vars");
    do_eos(&mut model).expect("do_eos");

    let k = model.nz - 1;
    let t_k = model.t[k];
    let rho_k = model.rho[k];
    let exp_prad = ((((CRAD * t_k) * t_k) * t_k) * t_k) / 3.0;
    let exp_gam = model.z53bar[k]
        * QE
        * QE
        * spyres_math::pow(
            FOUR_THIRDS_PI * AVO * rho_k * model.zbar[k] / model.abar[k],
            ONE_THIRD,
        )
        / (KERG * t_k);
    assert!((model.prad[k] - exp_prad).abs() <= 1.0e-15 * exp_prad);
    assert!((model.gam[k] - exp_gam).abs() <= 1.0e-15 * exp_gam);

    // `star/private/eos_support.f90:70`: reject `logRho < -25`.
    let mut low_rho = model.clone();
    low_rho.lnd[0] = -25.1 * LN10;
    low_rho.rho[0] = spyres_math::exp(low_rho.lnd[0]);
    let err = do_eos(&mut low_rho).expect_err("logRho < -25 must fail");
    assert!(err.to_string().contains("logRho"));
}

#[test]
fn test_do_neu_includes_reco_channel_stores_unscaled_sources_and_rejects_hook()
{
    let mut model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS");
    let k = model.nz - 1;
    // Set non-degenerate warm core state (`nu in [-20, 10]`) where recombination
    // neutrinos (`reco_neu`) are active (`T = 5e7 K`, `rho = 1e3 g/cm^3`).
    model.ln_t[k] = spyres_math::log(5.0e7);
    model.lnd[k] = spyres_math::log(1.0e3);
    set_basic_vars(&mut model).expect("set_basic_vars");

    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = 2.5;
    }).unwrap();
    do_neu(&mut model).expect("do_neu");
    let ch = model.aux.nonnucneu_channels[k];
    // Channels `[plas, brem, phot, pair, reco]` are stored unscaled (`star/private/neu.f90:106-115`),
    // while `non_nuc_neu` equals `2.5 * sum(channels)`.
    assert!(
        ch[4] > 0.0,
        "recombination neutrino channel must be active: {ch:?}"
    );
    let sum_unscaled: f64 = ch.iter().sum();
    assert!(
        (model.non_nuc_neu[k] - 2.5 * sum_unscaled).abs()
            <= 1.0e-12 * model.non_nuc_neu[k]
    );

    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = 0.0;
    }).unwrap();
    do_neu(&mut model).expect("do_neu factor=0");
    assert_eq!(model.non_nuc_neu[k], 0.0);
    assert_eq!(model.aux.nonnucneu_channels[k], [0.0; 5]);

    // `star/private/neu.f90:67-70`: `non_nuc_neu_factor <= 0` clears before
    // checking `use_other_neu`, whereas positive factor reaches `use_other_neu`.
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_other_neu = true;
    }).unwrap();
    do_neu(&mut model).expect("factor=0 clears even when use_other_neu=true");

    // With no hook installed, `use_other_neu` runs the default
    // `null_other_neu`, which calls `neu_get` with the same arguments
    // (`star/other/other_neu.f90:30-52`, `star/private/init.f90:627`).
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = 1.0;
        __cfg.use_other_neu = false;
    }).unwrap();
    do_neu(&mut model).expect("do_neu plain");
    let plain: Vec<u64> =
        model.non_nuc_neu.iter().map(|v| v.to_bits()).collect();
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_other_neu = true;
    }).unwrap();
    do_neu(&mut model).expect("use_other_neu with null_other_neu");
    let null_hook: Vec<u64> =
        model.non_nuc_neu.iter().map(|v| v.to_bits()).collect();
    assert_eq!(plain, null_hook);

    // An installed hook replaces `neu_get` (`star/private/neu.f90:78-83`);
    // its `loss` is then scaled and stored as for `neu_get` (`:106-109`).
    model.aux.other_neu = Some(
        spyres_star::micro::other_hooks::OtherNeuHandle::new(ConstNeu),
    );
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = 2.0;
    }).unwrap();
    do_neu(&mut model).expect("custom other_neu");
    assert_eq!(model.non_nuc_neu[k].to_bits(), 6.0f64.to_bits());
    assert_eq!(
        model.d_non_nuc_neu_dlnd[k].to_bits(),
        (10.0 * model.rho[k]).to_bits()
    );
    assert_eq!(
        model.d_non_nuc_neu_dlnt[k].to_bits(),
        (14.0 * model.t[k]).to_bits()
    );
    model.aux.other_neu = None;
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_other_neu = false;
    }).unwrap();
}

/// Constant `other_neu` hook (`star/private/neu.f90:78-83`).
struct ConstNeu;
impl spyres_star::micro::other_hooks::OtherNeuHook for ConstNeu {
    fn other_neu(
        &self,
        args: &spyres_star::micro::other_hooks::OtherNeuArgs,
    ) -> Result<spyres_neu::NeuResult, StarError> {
        assert_eq!(args.log10_tlim.to_bits(), 7.5f64.to_bits());
        let mut r = spyres_neu::NeuResult::default();
        r.total.val = 3.0;
        r.total.d_rho = 5.0;
        r.total.d_t = 7.0;
        Ok(r)
    }
}

#[test]
fn test_do_kap_simple_es_starting_comp_logt_ramp_and_clamps() {
    let mut model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS");
    set_basic_vars(&mut model).expect("set_basic_vars");
    do_eos(&mut model).expect("do_eos");
    do_kap(&mut model).expect("baseline do_kap");
    let base_kap: Vec<f64> = model.opacity.clone();

    // 1. `use_simple_es_for_kap` (`star/private/kap_support.f90:302-307`)
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_simple_es_for_kap = true;
    }).unwrap();
    do_kap(&mut model).expect("simple es do_kap");
    for k in 0..model.nz {
        let exp = 0.2 * (1.0 + model.xh_mass[k]);
        assert!((model.opacity[k] - exp).abs() <= 1.0e-15);
        assert_eq!(model.d_opacity_dlnd[k], 0.0);
        assert_eq!(model.d_opacity_dlnt[k], 0.0);
        // `get_kap` returns before setting `kap_fracs`, so `do_kap_for_cell`
        // copies its unset local, `7FF4000000000000` under
        // `-finit-real=snan` (`micro.f90:569, 605-608`, #1491).
        for f in model.aux.kap_frac[k] {
            assert_eq!(f.to_bits(), 0x7FF4_0000_0000_0000);
        }
        assert_eq!(model.aux.kap_frac_op_mono[k], 0.0);
    }

    // 2. `use_starting_composition_for_kap` (`micro.f90:589-595`)
    model.xa_start.clone_from(&model.xa);
    // Perturb current `xa` in zone 0 (`H1 -> He4`) while keeping `xa_start` intact.
    let x_h_orig = model.xh_mass[0];
    model.xa[0] = 0.0;
    model.xa[1] = 1.0 - model.z_mass[0];
    set_basic_vars(&mut model).expect("set_basic_vars perturbed");
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_starting_composition_for_kap = true;
    }).unwrap();
    do_kap(&mut model).expect("starting comp simple es");
    assert!((model.opacity[0] - 0.2 * (1.0 + x_h_orig)).abs() <= 1.0e-14);
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_starting_composition_for_kap = false;
        __cfg.use_simple_es_for_kap = false;
    }).unwrap();
    model.xa.clone_from(&model.xa_start);
    set_basic_vars(&mut model).expect("restore basic_vars");
    do_eos(&mut model).expect("restore do_eos");

    // 3. Temperature-ramped `opacity_factor` (`micro.f90:622-640`)
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.opacity_factor = 2.0;
        __cfg.rsp.min_logt_for_opacity_factor_off = 5.0;
        __cfg.rsp.min_logt_for_opacity_factor_on = 5.5;
        __cfg.rsp.max_logt_for_opacity_factor_on = 6.5;
        __cfg.rsp.max_logt_for_opacity_factor_off = 7.0;
    }).unwrap();
    do_kap(&mut model).expect("ramped do_kap");
    for k in 0..model.nz {
        let log_t = model.ln_t[k] / LN10;
        let ratio = model.opacity[k] / base_kap[k];
        if log_t <= 5.0 || log_t >= 7.0 {
            assert!((ratio - 1.0).abs() <= 1.0e-14, "zone {k} logT={log_t}");
        } else if (5.5..=6.5).contains(&log_t) {
            assert!((ratio - 2.0).abs() <= 1.0e-14, "zone {k} logT={log_t}");
        } else {
            assert!(ratio > 1.0 && ratio < 2.0, "zone {k} logT={log_t}");
        }
    }

    // 4. `opacity_max` and `opacity_min` clamps (`micro.f90:642-652`)
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.opacity_factor = 1.0;
        __cfg.rsp.min_logt_for_opacity_factor_off = -1.0;
        __cfg.opacity_max = 1.0;
        __cfg.opacity_min = 0.5;
    }).unwrap();
    do_kap(&mut model).expect("clamped do_kap");
    for k in 0..model.nz {
        assert!((0.5..=1.0).contains(&model.opacity[k]));
        if base_kap[k] > 1.0 || base_kap[k] < 0.5 {
            assert_eq!(model.d_opacity_dlnd[k], 0.0);
            assert_eq!(model.d_opacity_dlnt[k], 0.0);
        }
    }

    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_other_kap = true;
    }).unwrap();
    let err = do_kap(&mut model).expect_err("use_other_kap must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)));
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_do_net_special_rates_neuqs_logtcut_clamp_and_category_renorm() {
    let mut model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS");
    set_basic_vars(&mut model).expect("set_basic_vars");
    do_eos(&mut model).expect("do_eos");

    let net_base = resolve_model_net(&model).expect("resolve basic.net");
    do_net(&mut model, &net_base, false).expect("baseline do_net");
    let kc = model.nz - 1;
    let base_eps = model.eps_nuc[kc];
    let base_neu = model.eps_nuc_neu_total[kc];
    assert!(base_eps > 0.0 && base_neu > 0.0);
    let cat_sum_base: f64 = model.aux.eps_nuc_categories[kc].iter().sum();
    assert!((cat_sum_base - base_eps).abs() <= 1.0e-11 * base_eps);

    // 1. `reaction_neuQs_factor` scales nuclear neutrino losses (`star/private/net.f90:202-210`)
    // and `eps_nuc_factor` does NOT scale `eps_nuc_neu_total` (`star/private/net.f90:365-372`).
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.reaction_neuqs_factor = 0.5;
        __cfg.eps_nuc_factor = 3.0;
    }).unwrap();
    let net_half_neu = resolve_model_net(&model).expect("resolve half neu");
    do_net(&mut model, &net_half_neu, false).expect("do_net half neu");
    assert!(
        (model.eps_nuc_neu_total[kc] - 0.5 * base_neu).abs()
            <= 1.0e-12 * base_neu
    );
    // Reducing Q_neu increases net thermal `eps_nuc` before the 3x `eps_nuc_factor`.
    let expected_eps = 3.0 * (base_eps + 0.5 * base_neu);
    assert!(
        (model.eps_nuc[kc] - expected_eps).abs() <= 1.0e-11 * expected_eps,
        "got {}, expected {expected_eps}",
        model.eps_nuc[kc]
    );
    let cat_sum_scaled: f64 = model.aux.eps_nuc_categories[kc].iter().sum();
    assert!(
        (cat_sum_scaled - model.eps_nuc[kc]).abs() <= 1.0e-11 * expected_eps
    );

    // Reset factors
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.reaction_neuqs_factor = 1.0;
        __cfg.eps_nuc_factor = 1.0;
    }).unwrap();

    // 2. `max_abs_eps_nuc` clamps `eps_nuc`, zeroes partials, and renormalizes categories (`star/private/net.f90:311-331`).
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.max_abs_eps_nuc = 0.25 * base_eps;
    }).unwrap();
    let net_std = resolve_model_net(&model).expect("resolve std");
    do_net(&mut model, &net_std, false).expect("do_net clamped");
    assert!((model.eps_nuc[kc] - 0.25 * base_eps).abs() <= 1.0e-14 * base_eps);
    assert_eq!(model.d_epsnuc_dlnd[kc], 0.0);
    assert_eq!(model.d_epsnuc_dlnt[kc], 0.0);
    let sp = model.species;
    assert!(model.d_epsnuc_dx[kc * sp..(kc + 1) * sp]
        .iter()
        .all(|&v| v == 0.0));
    let cat_sum_clamped: f64 = model.aux.eps_nuc_categories[kc].iter().sum();
    assert!(
        (cat_sum_clamped - model.eps_nuc[kc]).abs()
            <= 1.0e-12 * model.eps_nuc[kc]
    );
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.max_abs_eps_nuc = 1.0e99;
    }).unwrap();

    // 3. `num_special_rate_factors` scales `rpp_to_he3` linearly and fails on unknown reaction.
    model.override_job_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.num_special_rate_factors = 1;
        __cfg.reaction_for_special_factor = vec![String::from("rpp_to_he3")];
        __cfg.special_rate_factor = vec![0.0];
    }).unwrap();
    do_net(&mut model, &net_std, false).expect("do_net rpp=0");
    let eps_rpp_0 = model.eps_nuc[kc];
    let rpp_contrib = base_eps - eps_rpp_0;
    assert!(
        rpp_contrib > 0.25 * base_eps,
        "rpp_to_he3 contribution ({rpp_contrib}) must exceed 25% of ZAMS core eps_nuc ({base_eps})"
    );
    model.override_job_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.special_rate_factor = vec![2.0];
    }).unwrap();
    do_net(&mut model, &net_std, false).expect("do_net rpp=2");
    assert!(
        ((model.eps_nuc[kc] - base_eps) - rpp_contrib).abs()
            <= 1.0e-11 * base_eps
    );

    model.override_job_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.reaction_for_special_factor = vec![String::from("not_a_reaction")];
    }).unwrap();
    let err = do_net(&mut model, &net_std, false)
        .expect_err("unknown reaction_for_special_factor must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));
    model.override_job_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.num_special_rate_factors = 0;
    }).unwrap();
    model.override_job_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.reaction_for_special_factor.clear();
        __cfg.special_rate_factor.clear();
    }).unwrap();

    // 4. `net_logtcut_lo` / `net_logtcut_lim` cutoff (`net_screen.f90:131-152`).
    let log_tc = model.ln_t[kc] / LN10;
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.net_logtcut_lo = log_tc + 0.1;
        __cfg.net_logtcut_lim = log_tc + 0.2;
    }).unwrap();
    let net_cut = resolve_model_net(&model).expect("resolve cut");
    do_net(&mut model, &net_cut, false).expect("do_net cut");
    assert_eq!(model.eps_nuc[kc], 0.0);

    // 5. `approx21.net` also honours `reaction_neuQs_factor`.
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.net_logtcut_lo = -1.0;
        __cfg.net_logtcut_lim = -1.0;
    }).unwrap();
    change_model_network(&mut model, "approx21.net", None)
        .expect("switch to approx21.net");
    set_basic_vars(&mut model).expect("basic_vars approx21");
    do_eos(&mut model).expect("do_eos approx21");
    let net_a21_1 = resolve_model_net(&model).expect("approx21 1.0");
    do_net(&mut model, &net_a21_1, false).expect("do_net approx21 1.0");
    let a21_neu_1 = model.eps_nuc_neu_total[kc];
    assert!(a21_neu_1 > 0.0);
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.reaction_neuqs_factor = 0.25;
    }).unwrap();
    let net_a21_q = resolve_model_net(&model).expect("approx21 0.25");
    do_net(&mut model, &net_a21_q, false).expect("do_net approx21 0.25");
    assert!(
        (model.eps_nuc_neu_total[kc] - 0.25 * a21_neu_1).abs()
            <= 1.0e-12 * a21_neu_1
    );
}

#[test]
fn test_op_split_burn_zones_threads_rate_factors_weak_fl87_and_unscaled_neu() {
    let base_model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS");
    let kc = base_model.nz - 1;
    let sp = base_model.species;
    let setup = |eps_fac: f64,
                 weak_fac: f64,
                 fl87: bool,
                 r3a_fac: Option<f64>|
     -> (f64, f64, f64) {
        let mut m = base_model.clone();
        // Hot, dense H+He core zone (`T = 1.2e8 K`, `rho = 1e5 g/cm^3`)
        // activating both pp weak reactions and strongly screened 3-alpha.
        m.ln_t[kc] = spyres_math::log(1.2e8);
        m.ln_t_start = m.ln_t.clone();
        m.lnd[kc] = spyres_math::log(1.0e5);
        m.xa[kc * sp..kc * sp + sp]
            .copy_from_slice(&[0.20, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]);
        set_basic_vars(&mut m).expect("set_basic_vars");
        do_eos(&mut m).expect("do_eos");
        m.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
            __cfg.op_split_burn = true;
            __cfg.op_split_burn_min_t = 1.0e8;
            __cfg.eps_nuc_factor = eps_fac;
            __cfg.weak_rate_factor = weak_fac;
        }).unwrap();
        m.override_job_with("test:micro_wiring_161", "test setup", |__cfg| {
            __cfg.use_3a_fl87 = fl87;
        }).unwrap();
        if let Some(fac) = r3a_fac {
            m.override_job_with("test:micro_wiring_161", "test setup", |__cfg| {
                __cfg.num_special_rate_factors = 1;
                __cfg.reaction_for_special_factor = vec![String::from("r_he4_he4_he4_to_c12")];
                __cfg.special_rate_factor = vec![fac];
            }).unwrap();
        }
        op_split_burn_zones(&mut m, 1.0).expect("op_split_burn_zones");
        assert_eq!(m.eps_nuc[kc].to_bits(), 0.0_f64.to_bits());
        (
            m.aux.burn_avg_epsnuc[kc],
            m.eps_nuc_neu_total[kc],
            m.xa[kc * sp + 3],
        )
    };

    let (eps_base, neu_base, xc12_base) = setup(1.0, 1.0, false, None);
    assert!(eps_base > 0.0 && neu_base > 0.0 && xc12_base > 0.0);

    // 1. `burn_avg_epsnuc` is stored unscaled by `eps_nuc_factor`
    //    (`struct_burn_mix.f90:910`; `eps_nuc` stays `0` until
    //    `apply_burn_avg_epsnuc`) and `eps_nuc_neu_total` stays unscaled.
    let (eps_3x, neu_3x, _) = setup(3.0, 1.0, false, None);
    assert!((eps_3x - eps_base).abs() <= 1.0e-12 * eps_3x);
    assert!((neu_3x - neu_base).abs() <= 1.0e-13 * neu_base);

    // 2. `special_rate_factor` suppresses 3-alpha `c12` synthesis when set to `0`.
    let (_, _, xc12_no_3a) = setup(1.0, 1.0, false, Some(0.0));
    assert!(xc12_no_3a < 1.0e-12 * xc12_base);

    // 3. `weak_rate_factor = 0` suppresses weak electron-capture burning (`irn56ec`)
    //    and neutrino emission on `approx21.net`.
    let eval_a21_weak = |weak_fac: f64| -> (f64, f64) {
        let mut m = base_model.clone();
        change_model_network(&mut m, "approx21.net", None)
            .expect("switch to approx21.net");
        let sp_a21 = m.species;
        let i_ni56 = m
            .iso_names
            .iter()
            .position(|s| s == "ni56")
            .expect("ni56 in approx21");
        let i_fe56 = m
            .iso_names
            .iter()
            .position(|s| s == "fe56")
            .expect("fe56 in approx21");
        m.ln_t[kc] = spyres_math::log(5.0e8);
        m.ln_t_start = m.ln_t.clone();
        m.lnd[kc] = spyres_math::log(1.0e8);
        m.xa[kc * sp_a21..(kc + 1) * sp_a21].fill(0.0);
        m.xa[kc * sp_a21 + i_ni56] = 1.0;
        set_basic_vars(&mut m).expect("set_basic_vars a21");
        do_eos(&mut m).expect("do_eos a21");
        m.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
            __cfg.op_split_burn = true;
            __cfg.op_split_burn_min_t = 1.0e8;
            __cfg.weak_rate_factor = weak_fac;
        }).unwrap();
        op_split_burn_zones(&mut m, 10.0).expect("op_split_burn_zones a21");
        (m.eps_nuc_neu_total[kc], m.xa[kc * sp_a21 + i_fe56])
    };
    let (neu_wk_1, xfe_wk_1) = eval_a21_weak(1.0);
    let (neu_wk_0, xfe_wk_0) = eval_a21_weak(0.0);
    assert!(neu_wk_1 > 0.0 && xfe_wk_1 > 0.0);
    assert!(neu_wk_0 < 1.0e-12 * neu_wk_1);
    assert!(xfe_wk_0 < 1.0e-12 * xfe_wk_1);

    // 4. `use_3a_fl87 = true` modifies screened 3-alpha `c12` yield.
    let (_, _, xc12_fl87) = setup(1.0, 1.0, true, None);
    assert!((xc12_fl87 - xc12_base).abs() > 1.0e-3 * xc12_base);
}

#[test]
fn test_profile_columns_and_star_micro_inlist_population() {
    let dir: PathBuf = std::env::temp_dir()
        .join(format!("spyres_star_161_wiring_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let inlist_path = dir.join("inlist");
    fs::write(
        &inlist_path,
        "&star_job\n\
           num_special_rate_factors = 1\n\
           reaction_for_special_factor(1) = 'r_c12_ag_o16'\n\
           special_rate_factor(1) = 1.25d0\n\
           use_3a_fl87 = .true.\n\
           use_suzuki_weak_rates = .true.\n\
         /\n\
         &controls\n\
           use_simple_es_for_kap = .true.\n\
           use_starting_composition_for_kap = .true.\n\
           opacity_max = 12.0d0\n\
           opacity_min = 0.15d0\n\
           net_logTcut_lo = 5.4d0\n\
           net_logTcut_lim = 5.6d0\n\
           weak_rate_factor = 0.5d0\n\
           reaction_neuQs_factor = 0.75d0\n\
           max_abs_eps_nuc = 1.0d14\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse bundle");
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(bundle.job.num_special_rate_factors, 1);
    assert_eq!(bundle.job.reaction_for_special_factor[0], "r_c12_ag_o16");
    assert_eq!(bundle.job.special_rate_factor[0], 1.25);
    assert!(bundle.job.use_3a_fl87);
    assert!(bundle.job.use_suzuki_weak_rates);
    assert!(bundle.controls.use_simple_es_for_kap);
    assert!(bundle.controls.use_starting_composition_for_kap);
    assert_eq!(bundle.controls.opacity_max, 12.0);
    assert_eq!(bundle.controls.opacity_min, 0.15);
    assert_eq!(bundle.controls.net_logtcut_lo, 5.4);
    assert_eq!(bundle.controls.net_logtcut_lim, 5.6);
    assert_eq!(bundle.controls.weak_rate_factor, 0.5);
    assert_eq!(bundle.controls.reaction_neuqs_factor, 0.75);
    assert_eq!(bundle.controls.max_abs_eps_nuc, 1.0e14);

    let mut model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS");
    set_basic_vars(&mut model).expect("set_basic_vars");
    do_eos(&mut model).expect("do_eos");
    do_kap(&mut model).expect("do_kap");
    do_neu(&mut model).expect("do_neu");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    let specs = parse_star_profile_columns(
        "zone\nnonnucneu_plas\nnonnucneu_brem\nnonnucneu_phot\nnonnucneu_pair\n\
         nonnucneu_reco\nkap_frac_lowT\nkap_frac_highT\nkap_frac_Type2\n\
         kap_frac_Compton\neos_frac_HELM\neos_frac_OPAL_SCVH\neos_frac_FreeEOS\n\
         eos_frac_PC\neos_frac_Skye\neos_frac_CMS\neos_frac_ideal\n",
        None,
    )
    .expect("parse profile columns");
    let txt = format_star_profile_text(&model, &specs);
    assert!(txt.contains("nonnucneu_reco"));
    assert!(txt.contains("kap_frac_Compton"));
    assert!(txt.contains("eos_frac_FreeEOS"));
    assert!(txt.lines().count() > 10);
}

/// Verifies that `do_eos` leaves `csound_start` untouched, `set_hydro_vars`
/// latches negative `csound_start` entries without overwriting non-negative
/// ones (`star/private/micro.f90:84-88`), and `op_split_burn` post-burn
/// `set_vars` resets and re-latches `csound_start`.
#[test]
fn test_op_split_burn_csound_start_reset_and_latch() {
    let mut eos_model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS");
    let nz = eos_model.nz;
    assert!(nz >= 2);
    set_basic_vars(&mut eos_model).expect("set_basic_vars");
    eos_model.aux.csound_start = vec![1.2345e8; nz];
    eos_model.aux.csound_start[0] = -1.0e99;
    do_eos(&mut eos_model).expect("do_eos leaves csound_start untouched");
    assert_eq!(
        eos_model.aux.csound_start[0].to_bits(),
        (-1.0e99_f64).to_bits()
    );
    assert_eq!(
        eos_model.aux.csound_start[1].to_bits(),
        1.2345e8_f64.to_bits()
    );
    set_hydro_vars(&mut eos_model, true, true)
        .expect("set_hydro_vars latches negative csound_start");
    assert_eq!(
        eos_model.aux.csound_start[0].to_bits(),
        eos_model.csound[0].to_bits()
    );
    assert_eq!(
        eos_model.aux.csound_start[1].to_bits(),
        1.2345e8_f64.to_bits()
    );

    let mut model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS for split-burn");
    change_model_network(&mut model, "approx21.net", None)
        .expect("switch to approx21.net");
    model.aux.need_to_setvars = true;
    set_hydro_vars(&mut model, false, false).expect("init set_hydro_vars");
    model.aux.need_to_setvars = false;
    model.save_start_values().expect("save_start_values");
    record_start_of_step_energy_integrals(&mut model);
    model.save_old_values();

    let kc = model.nz - 1;
    model.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.do_mix = false;
        __cfg.op_split_burn = true;
        __cfg.op_split_burn_min_t = 1.0e7;
        __cfg.op_split_burn_min_t_for_variable_t_solver = 1.2e7;
    }).unwrap();

    let mut post_burn_ref = model.clone();
    // Stale positive sentinel must be cleared by `set_vars` ->
    // `reset_starting_vectors` (`csound_start = -1e99`) and re-latched to
    // post-burn `csound` without being reverted by `pre_burn_start`.
    model.aux.csound_start.fill(9.9999e7);

    let dt = 10.0 * SECYER;
    let rep = do_struct_burn_mix(&mut model, dt, true, true, &[])
        .expect("op_split_burn do_struct_burn_mix");
    assert!(rep.converged);

    op_split_burn_zones(&mut post_burn_ref, dt).expect("op_split_burn_zones");
    set_basic_vars(&mut post_burn_ref).expect("post_burn set_basic_vars");
    do_eos(&mut post_burn_ref).expect("post_burn do_eos");
    assert_ne!(model.aux.csound_start[kc].to_bits(), 9.9999e7_f64.to_bits());
    assert_eq!(
        model.aux.csound_start[kc].to_bits(),
        post_burn_ref.csound[kc].to_bits()
    );
}

#[test]
fn test_m4_b3_neu_net_stop_for_bad_nums_and_get_xyz_nan_parity() {
    let mut model =
        load_zams_model(zams_controls(), StarJobControls::default())
            .expect("load ZAMS");
    set_basic_vars(&mut model).expect("set_basic_vars");
    do_eos(&mut model).expect("do_eos");

    // 1. `do_neu_for_cell` aborts fatally when `stop_for_bad_nums = true`
    //    and `non_nuc_neu` overflows (`star/private/neu.f90:120-123`).
    let mut m_neu_fatal = model.clone();
    m_neu_fatal.t[0] = 5.0e8;
    m_neu_fatal.ln_t[0] = spyres_math::log(5.0e8);
    m_neu_fatal.rho[0] = 1.0e5;
    m_neu_fatal.lnd[0] = spyres_math::log(1.0e5);
    m_neu_fatal.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = f64::MAX;
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let err_neu_fatal =
        do_neu(&mut m_neu_fatal).expect_err("overflow neu must abort");
    assert!(!err_neu_fatal.is_retriable());
    assert!(matches!(err_neu_fatal, StarError::InvalidInput(_)));

    let mut m_neu_retry = model.clone();
    m_neu_retry.t[0] = 5.0e8;
    m_neu_retry.ln_t[0] = spyres_math::log(5.0e8);
    m_neu_retry.rho[0] = 1.0e5;
    m_neu_retry.lnd[0] = spyres_math::log(1.0e5);
    m_neu_retry.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.non_nuc_neu_factor = f64::MAX;
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    let err_neu_retry = do_neu(&mut m_neu_retry)
        .expect_err("overflow neu without stop retries");
    assert!(err_neu_retry.is_retriable());

    // 2. A scaled `eps_nuc` that overflows ends `do1_net` whatever
    //    `stop_for_bad_nums` is (`star/private/net.f90:381-390`): the
    //    `show_stuff` dump it calls first reads `rate_raw`, which is never
    //    associated (`:437, 466`), so the path stops there (#169).
    let mut burn_fatal = model.clone();
    let net_info = resolve_model_net(&burn_fatal).expect("resolve_model_net");
    burn_fatal.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.eps_nuc_factor = f64::MAX;
        __cfg.stop_for_bad_nums = true;
    }).unwrap();
    let burn_fatal_err = do_net(&mut burn_fatal, &net_info, false)
        .expect_err("overflow eps_nuc must abort fatally");
    assert!(!burn_fatal_err.is_retriable());
    assert!(matches!(burn_fatal_err, StarError::InvalidInput(_)));

    let mut burn_retry = model.clone();
    burn_retry.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.eps_nuc_factor = f64::MAX;
        __cfg.stop_for_bad_nums = false;
    }).unwrap();
    let burn_retry_err = do_net(&mut burn_retry, &net_info, false)
        .expect_err("overflow eps_nuc without stop_for_bad_nums stops too");
    assert!(!burn_retry_err.is_retriable());
    assert!(matches!(burn_retry_err, StarError::InvalidInput(_)));

    // 3. `get_kap` (`get_XYZ` via `star_utils.o:b5bb..b638`) turns `NaN` in
    //    `xh` into `0.0` rather than preserving `NaN` from `.clamp(0.0, 1.0)`.
    let mut m_kap = model;
    let i_h1 = m_kap
        .iso_names
        .iter()
        .position(|n| n == "h1")
        .expect("h1 index");
    m_kap.override_controls_with("test:micro_wiring_161", "test setup", |__cfg| {
        __cfg.use_simple_es_for_kap = true;
    }).unwrap();
    m_kap.xa[i_h1] = f64::NAN;
    do_kap(&mut m_kap)
        .expect("get_XYZ clamps NaN xh to 0 matching star_utils.o");
    assert_eq!(m_kap.opacity[0], 0.2);
}
