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
/// match `do1_net_eval_eps_nuc_categories` regardless of `skip_jacobian`
/// (`star/private/net.f90:245-246`, `#626`, `#1020`).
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

#[test]
fn do_net_skip_jacobian_preserves_general_net_eps_nuc_and_categories() {
    // `#1020`: on general (paired REACLIB) nets, `do_net(..., true)` must match
    // `do_net(..., false)` bit-for-bit on `eps_nuc`, `eps_nuc_categories`, and
    // `dxdt_nuc` (`star/private/net.f90:246`), while leaving Jacobians zeroed.
    for net_name in ["basic.net", "mesa_80.net"] {
        let mut model_full = {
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
            let mut m = StarModel::new(1, g.chem_id.clone(), job, ctrls);
            m.eos_config = EosConfig::default();
            m.lnd[0] = 6.5 * LN10;
            m.ln_t[0] = 9.05 * LN10;
            m.ln_r[0] = 20.0;
            m.dq[0] = 1.0;
            m.mstar = 1.988_409_870_698_051e33;
            m.xmstar = m.mstar;
            m.dm[0] = m.mstar;
            m.xa.fill(1.0e-20);
            for (iso, val) in [("h1", 0.02), ("he4", 0.18), ("c12", 0.40), ("o16", 0.40)] {
                if let Some(p) = g.chem_id.iter().position(|&c| {
                    cat.get_by_id(c).is_some_and(|n| n.name == iso)
                }) {
                    m.xa[p] = val;
                }
            }
            let s: f64 = m.xa.iter().sum();
            for v in &mut m.xa {
                *v /= s;
            }
            set_basic_vars(&mut m).expect("set_basic_vars");
            do_eos(&mut m).expect("do_eos");
            m
        };
        let mut model_skip = model_full.clone();
        let net_info = resolve_model_net(&model_full).expect("resolve_model_net");
        do_net(&mut model_full, &net_info, false).expect("do_net false");
        do_net(&mut model_skip, &net_info, true).expect("do_net true");

        assert!(model_full.eps_nuc[0] != 0.0, "{net_name} non-zero eps_nuc");
        assert_eq!(
            model_skip.eps_nuc[0].to_bits(),
            model_full.eps_nuc[0].to_bits(),
            "{net_name} eps_nuc skip_jacobian mismatch"
        );
        assert_eq!(
            model_skip.eps_nuc_neu_total[0].to_bits(),
            model_full.eps_nuc_neu_total[0].to_bits(),
            "{net_name} eps_neu skip_jacobian mismatch"
        );
        assert_eq!(
            model_skip.d_epsnuc_dlnd[0].to_bits(),
            model_full.d_epsnuc_dlnd[0].to_bits(),
        );
        assert_eq!(
            model_skip.d_epsnuc_dlnt[0].to_bits(),
            model_full.d_epsnuc_dlnt[0].to_bits(),
        );
        for c in 0..NUM_CATEGORIES {
            assert_eq!(
                model_skip.aux.eps_nuc_categories[0][c].to_bits(),
                model_full.aux.eps_nuc_categories[0][c].to_bits(),
                "{net_name} cat {c} skip_jacobian mismatch"
            );
        }
        for i in 0..model_full.species {
            assert_eq!(
                model_skip.dxdt_nuc[i].to_bits(),
                model_full.dxdt_nuc[i].to_bits(),
                "{net_name} dxdt_nuc[{i}]"
            );
        }
        assert!(model_skip.d_epsnuc_dx.iter().all(|v| v.to_bits() == 0));
        assert!(model_skip.d_dxdt_nuc_dx.iter().all(|v| v.to_bits() == 0));
    }
}

#[test]
fn nonlocal_nico_kap_gamma_attenuates_eps_nuc_and_categories_as_upstream() {
    let net_name = "basic.net";
    let g = NetGeneralInfo::from_name(net_name).expect("load basic.net");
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
    let mut base = StarModel::new(2, g.chem_id.clone(), job, ctrls);
    base.eos_config = EosConfig::default();
    for k in 0..2 {
        base.lnd[k] = 6.5 * LN10;
        base.ln_t[k] = 9.05 * LN10;
        base.ln_r[k] = 20.0;
        base.dq[k] = 0.5;
    }
    base.mstar = 2.0e33;
    base.xmstar = base.mstar;
    base.dm[0] = 0.6e33;
    base.dm[1] = 1.4e33;
    let species = base.species;
    base.xa.fill(1.0e-20);
    for (iso, val) in
        [("h1", 0.02), ("he4", 0.18), ("c12", 0.40), ("o16", 0.40)]
    {
        if let Some(p) = g
            .chem_id
            .iter()
            .position(|&c| cat.get_by_id(c).is_some_and(|n| n.name == iso))
        {
            for k in 0..2 {
                base.xa[k * species + p] = val;
            }
        }
    }
    for k in 0..2 {
        let row = &mut base.xa[k * species..(k + 1) * species];
        let s: f64 = row.iter().sum();
        for v in row {
            *v /= s;
        }
    }
    set_basic_vars(&mut base).expect("set_basic_vars");
    do_eos(&mut base).expect("do_eos");
    base.rmid[0] = 1.0e10;
    base.rmid[1] = 5.0e9;

    let net_info = resolve_model_net(&base).expect("resolve_model_net");
    let mut unattenuated = base.clone();
    do_net(&mut unattenuated, &net_info, true).expect("unattenuated");

    let kap_gamma = 0.025_f64;
    let mut attenuated = base.clone();
    attenuated.controls.nonlocal_nico_kap_gamma = kap_gamma;
    do_net(&mut attenuated, &net_info, true).expect("attenuated");

    let pi4 = spyres_const::PI4;
    let mut tau = 0.0_f64;
    for k in 0..2 {
        tau += base.dm[k] / (pi4 * base.rmid[k] * base.rmid[k]);
        let factor = 1.0 - spyres_math::exp(-(tau * kap_gamma));
        let expected_eps = unattenuated.eps_nuc[k] * factor;
        assert_eq!(attenuated.eps_nuc[k].to_bits(), expected_eps.to_bits());
        let cat_sum: f64 = attenuated.aux.eps_nuc_categories[k].iter().sum();
        let rel = (cat_sum - expected_eps).abs() / expected_eps.abs();
        assert!(rel < 1.0e-14, "zone {k} category sum mismatch: {rel}");
    }

    // `nonlocal_NiCo_decay_heat = true` disables `nonlocal_NiCo_kap_gamma`
    // attenuation (`star/private/net.f90:301-302`).
    let mut bypassed = base;
    bypassed.controls.nonlocal_nico_kap_gamma = kap_gamma;
    bypassed.controls.nonlocal_nico_decay_heat = true;
    do_net(&mut bypassed, &net_info, true).expect("bypassed");
    for k in 0..2 {
        assert_eq!(
            bypassed.eps_nuc[k].to_bits(),
            unattenuated.eps_nuc[k].to_bits()
        );
    }
}

#[test]
fn star_extras_set_rate_factors_runs_twice_and_default_matches_stock() {
    use crate::controls::StarError;
    use crate::inlist::runner::{DefaultStarExtras, StarExtras};
    use crate::micro::micro::{
        change_model_network_with_adjust_and_extras,
        do_micro_change_net_with_extras, set_net, set_net_with_extras,
    };

    struct RateFactorProbe {
        calls: usize,
        fail_on_call: Option<usize>,
        target_rxn: &'static str,
        scale: f64,
    }
    impl StarExtras for RateFactorProbe {
        fn set_rate_factors(
            &mut self,
            model: &mut StarModel,
            net_info: &NetGeneralInfo,
        ) -> Result<(), StarError> {
            self.calls += 1;
            if self.fail_on_call == Some(self.calls) {
                return Err(StarError::InvalidInput(format!(
                    "simulated set_rate_factors error on call {}",
                    self.calls
                )));
            }
            let mut factors = vec![1.0_f64; net_info.num_reactions];
            if let Some(idx1) = net_info.reaction_index_by_name(self.target_rxn)
            {
                factors[idx1 - 1] = self.scale;
            }
            model.aux.rate_factors = Some((model.net_definition, factors));
            Ok(())
        }
    }

    // 1. Default `StarExtras::set_rate_factors` matches stock `set_net` bit-for-bit.
    let (mut stock_m, net_info) = rate_factor_model("basic.net");
    stock_m.job.num_special_rate_factors = 1;
    stock_m.job.reaction_for_special_factor =
        vec![String::from("r_c12_ag_o16")];
    stock_m.job.special_rate_factor = vec![0.35];
    let mut def_m = stock_m.clone();
    set_net(&mut stock_m, "basic.net", None).expect("stock set_net");
    set_net_with_extras(&mut def_m, "basic.net", None, &mut DefaultStarExtras)
        .expect("default extras set_net");
    let rf_stock = current_rate_factors(&stock_m, &net_info).expect("stock rf");
    let rf_def = current_rate_factors(&def_m, &net_info).expect("def rf");
    assert_eq!(rf_stock.len(), rf_def.len());
    for (a, b) in rf_stock.iter().zip(rf_def.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // 2. Custom `set_rate_factors` runs twice per `set_net_with_extras`
    //    (`star/private/net.f90:729`, `:670`) and populates `model.aux.rate_factors`.
    let (mut custom_m, _) = rate_factor_model("basic.net");
    let mut probe = RateFactorProbe {
        calls: 0,
        fail_on_call: None,
        target_rxn: "r_c12_ag_o16",
        scale: 2.5,
    };
    set_net_with_extras(&mut custom_m, "basic.net", None, &mut probe)
        .expect("custom set_net_with_extras");
    assert_eq!(probe.calls, 2);
    let custom_info = resolve_model_net(&custom_m).expect("resolve custom");
    let idx = custom_info
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("c12+a");
    let rf_custom =
        current_rate_factors(&custom_m, &custom_info).expect("custom rf");
    assert_eq!(rf_custom[idx - 1].to_bits(), 2.5_f64.to_bits());

    // 3. `do_micro_change_net_with_extras` and
    //    `change_model_network_with_adjust_and_extras` thread the hook cleanly.
    probe.calls = 0;
    do_micro_change_net_with_extras(
        &mut custom_m,
        "cno_extras.net",
        None,
        &mut probe,
    )
    .expect("do_micro_change_net_with_extras");
    assert_eq!(probe.calls, 2);
    let cno_info = resolve_model_net(&custom_m).expect("resolve cno_extras");
    let cno_idx = cno_info
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("c12+a in cno_extras");
    assert_eq!(
        current_rate_factors(&custom_m, &cno_info).expect("cno rf")
            [cno_idx - 1]
            .to_bits(),
        2.5_f64.to_bits()
    );

    probe.calls = 0;
    let mut zams_m = crate::init::zams::load_zams_model(
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("load zams");
    change_model_network_with_adjust_and_extras(
        &mut zams_m,
        "cno_extras.net",
        None,
        true,
        &mut probe,
    )
    .expect("change_model_network_with_adjust_and_extras");
    assert_eq!(probe.calls, 2);
    let zams_info = resolve_model_net(&zams_m).expect("resolve zams cno");
    let zams_idx = zams_info
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("c12+a in zams cno");
    assert_eq!(
        current_rate_factors(&zams_m, &zams_info).expect("zams rf")
            [zams_idx - 1]
            .to_bits(),
        2.5_f64.to_bits()
    );

    // 4. Error from either call site (`net_tables` call 1 or `set_net` call 2)
    //    stops immediately and propagates.
    for fail_call in [1_usize, 2_usize] {
        let (mut m_err, _) = rate_factor_model("basic.net");
        let mut fail_probe = RateFactorProbe {
            calls: 0,
            fail_on_call: Some(fail_call),
            target_rxn: "r_c12_ag_o16",
            scale: 1.0,
        };
        let err =
            set_net_with_extras(&mut m_err, "basic.net", None, &mut fail_probe)
                .expect_err("set_rate_factors failure must propagate");
        assert!(err.to_string().contains(&format!("call {fail_call}")));
        assert_eq!(fail_probe.calls, fail_call);
    }
}
