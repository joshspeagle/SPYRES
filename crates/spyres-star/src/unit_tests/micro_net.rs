// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `micro/net.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::micro::micro::{do_eos, resolve_model_net, set_basic_vars};
use crate::micro::net::*;
use crate::state::model::StarModel;
use spyres_chem::{NuclideCatalog, NUM_CATEGORIES};
use spyres_const::LN10;
use spyres_eos::EosConfig;
use spyres_eos::I_ETA;
use spyres_net::NetGeneralInfo;

fn assert_eval_zone_eps_nuc_categories_matches_do_net(
    net_name: &str,
    log10_rho: f64,
    log10_t: f64,
    abundances: &[(&str, f64)],
) -> [f64; NUM_CATEGORIES] {
    let g = NetGeneralInfo::from_name(net_name).expect("load network");
    let cat = NuclideCatalog::builtin_ref();
    let job = StarJobControls {
        net_name: String::from(net_name),
        ..Default::default()
    };
    let ctrls = StarControls {
        initial_z: 0.02,
        zbase: 0.02,
        ..Default::default()
    };
    let mut model = StarModel::new(1, g.chem_id.clone(), job, ctrls);
    model.eos_config = EosConfig::default();
    model.lnd[0] = log10_rho * LN10;
    model.ln_t[0] = log10_t * LN10;
    model.ln_r[0] = 20.0;
    model.dq[0] = 1.0;
    model.mstar = 1.988_409_870_698_051e33;
    model.xmstar = model.mstar;
    model.dm[0] = model.mstar;
    model.xa.fill(1.0e-20);
    for &(iso, val) in abundances {
        let p = g
            .chem_id
            .iter()
            .position(|&c| cat.get_by_id(c).is_some_and(|n| n.name == iso))
            .unwrap_or_else(|| panic!("{iso} in {net_name}"));
        model.xa[p] = val;
    }
    let s: f64 = model.xa.iter().sum();
    for v in &mut model.xa {
        *v /= s;
    }
    set_basic_vars(&mut model).expect("set_basic_vars");
    do_eos(&mut model).expect("do_eos");
    let net_info = resolve_model_net(&model).expect("resolve_model_net");
    do_net(&mut model, &net_info, false).expect("do_net");
    let rf = build_rate_factors(&model.job, &net_info).expect("rf");
    let zone_cats = eval_zone_eps_nuc_categories(
        &net_info,
        0,
        &model.xa,
        model.t[0],
        model.ln_t[0] / LN10,
        model.rho[0],
        model.lnd[0] / LN10,
        model.abar[0],
        model.zbar[0],
        model.z2bar[0],
        model.ye[0],
        model.eta[0],
        model.eos_d_dlnt[0][I_ETA],
        model.eos_d_dlnd[0][I_ETA],
        &rf,
        model.controls.weak_rate_factor,
        model.controls.screening_mode.into(),
        model.job.use_3a_fl87,
        model.job.use_suzuki_weak_rates,
        model.controls.max_logt_for_net,
        model.controls.max_abar_for_burning,
        model.controls.eps_nuc_factor,
        model.controls.dxdt_nuc_factor,
        model.controls.max_abs_eps_nuc,
    )
    .expect("eval_zone_eps_nuc_categories");
    for c in 0..NUM_CATEGORIES {
        assert_eq!(
            zone_cats[c].to_bits(),
            model.aux.eps_nuc_categories[0][c].to_bits(),
            "{net_name} cat {c} mismatch between do_net and eval_zone"
        );
    }
    zone_cats
}

#[test]
fn test_eval_zone_eps_nuc_categories_matches_do_net_approx21() {
    let cats = assert_eval_zone_eps_nuc_categories_matches_do_net(
        "approx21.net",
        7.6,
        8.95,
        &[("he4", 0.08), ("c12", 0.42), ("o16", 0.45), ("ni56", 0.05)],
    );
    assert!(cats.iter().any(|&v| v != 0.0));
}

/// Paired REACLIB networks (`mesa_80.net`, `star/split_burn_big_net`)
/// populate `eps_nuc_categories` only when `eval_net_with_work` runs with
/// `just_dxdt = false`, matching `star/private/net.f90:245-246` (Refs #626).
#[test]
fn test_eval_zone_eps_nuc_categories_matches_do_net_mesa_80() {
    let cats = assert_eval_zone_eps_nuc_categories_matches_do_net(
        "mesa_80.net",
        6.5,
        9.05,
        &[
            ("h1", 0.02),
            ("he4", 0.18),
            ("c12", 0.35),
            ("o16", 0.35),
            ("ne20", 0.10),
        ],
    );
    assert!(
        cats.iter().any(|&v| v != 0.0),
        "mesa_80.net must produce non-zero nuclear energy categories"
    );
}

fn rate_factor_model(net_name: &str) -> (StarModel, std::sync::Arc<NetGeneralInfo>) {
    let net_info = crate::micro::micro::get_or_load_net(net_name, None)
        .expect("load network");
    let job = StarJobControls {
        net_name: String::from(net_name),
        ..Default::default()
    };
    let model = StarModel::new(
        1,
        net_info.chem_id.clone(),
        job,
        StarControls::default(),
    );
    (model, net_info)
}

#[test]
fn set_rate_factors_stores_the_special_factor_at_its_net_reaction() {
    // `s% rate_factors(j) = s% job% special_rate_factor(i)` with
    // `j = net_reaction_ptr(rates_reaction_id(name))`
    // (`star/job/run_star_support.f90:1509-1519`).
    let (mut model, net_info) = rate_factor_model("basic.net");
    let name = "r_c12_ag_o16";
    let j = net_info.reaction_index_by_name(name).expect("reaction in net");
    model.job.num_special_rate_factors = 1;
    model.job.reaction_for_special_factor = vec![String::from(name)];
    model.job.special_rate_factor = vec![0.5];
    set_rate_factors(&mut model, &net_info).expect("set_rate_factors");
    let stored = current_rate_factors(&model, &net_info).expect("stored");
    assert_eq!(stored.len(), net_info.num_reactions);
    for (i, &f) in stored.iter().enumerate() {
        assert_eq!(f, if i + 1 == j { 0.5 } else { 1.0 });
    }
}

#[test]
fn set_rate_factors_fails_after_the_loop_for_a_reaction_not_in_the_net() {
    // A reaction the net lacks sets `error = .true.`, the loop goes on, and
    // `mesa_error` follows it (`star/job/run_star_support.f90:1512-1525`).
    let (mut model, net_info) = rate_factor_model("basic.net");
    model.job.num_special_rate_factors = 2;
    model.job.reaction_for_special_factor =
        vec![String::from("r_no_such_rate"), String::from("r_c12_ag_o16")];
    model.job.special_rate_factor = vec![2.0, 0.5];
    let err = set_rate_factors(&mut model, &net_info).expect_err("missing");
    assert!(err.to_string().contains("r_no_such_rate"));
    let j = net_info.reaction_index_by_name("r_c12_ag_o16").expect("in net");
    let stored = current_rate_factors(&model, &net_info).expect("stored");
    assert_eq!(stored[j - 1], 0.5);
}
