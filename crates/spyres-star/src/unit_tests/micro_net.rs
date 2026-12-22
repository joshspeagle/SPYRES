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
    model.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(EosConfig::default()), None);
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

fn rate_factor_model(
    net_name: &str,
) -> (StarModel, std::sync::Arc<NetGeneralInfo>) {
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
    let j = net_info
        .reaction_index_by_name(name)
        .expect("reaction in net");
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.num_special_rate_factors = 1;
        ctl_mut.reaction_for_special_factor = vec![String::from(name)];
        ctl_mut.special_rate_factor = vec![0.5];
    }).unwrap();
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
    model.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.num_special_rate_factors = 2;
        ctl_mut.reaction_for_special_factor =
            vec![String::from("r_no_such_rate"), String::from("r_c12_ag_o16")];
        ctl_mut.special_rate_factor = vec![2.0, 0.5];
    }).unwrap();
    let err = set_rate_factors(&mut model, &net_info).expect_err("missing");
    assert!(err.to_string().contains("r_no_such_rate"));
    let j = net_info
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("in net");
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
            m.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(EosConfig::default()), None);
            m.lnd[0] = 6.5 * LN10;
            m.ln_t[0] = 9.05 * LN10;
            m.ln_r[0] = 20.0;
            m.dq[0] = 1.0;
            m.mstar = 1.988_409_870_698_051e33;
            m.xmstar = m.mstar;
            m.dm[0] = m.mstar;
            m.xa.fill(1.0e-20);
            for (iso, val) in
                [("h1", 0.02), ("he4", 0.18), ("c12", 0.40), ("o16", 0.40)]
            {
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
        let net_info =
            resolve_model_net(&model_full).expect("resolve_model_net");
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
    base.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(EosConfig::default()), None);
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
    attenuated
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.nonlocal_nico_kap_gamma = kap_gamma;
        })
        .unwrap();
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
    bypassed
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.nonlocal_nico_kap_gamma = kap_gamma;
            ctl_mut.nonlocal_nico_decay_heat = true;
        })
        .unwrap();
    do_net(&mut bypassed, &net_info, true).expect("bypassed");
    for k in 0..2 {
        assert_eq!(
            bypassed.eps_nuc[k].to_bits(),
            unattenuated.eps_nuc[k].to_bits()
        );
    }
}

#[test]
fn set_net_with_extras_calls_set_rate_factors_before_updating_species_and_h1_he4_check(
) {
    use crate::controls::StarError;
    use crate::inlist::runner::StarExtras;
    use crate::micro::micro::set_net_with_extras;

    struct CallSiteProbe {
        snapshots: Vec<(usize, Option<String>, usize)>,
    }
    impl StarExtras for CallSiteProbe {
        fn set_rate_factors(
            &mut self,
            model: &mut StarModel,
            net_info: &NetGeneralInfo,
        ) -> Result<(), StarError> {
            self.snapshots.push((
                model.species,
                model.iso_names.first().cloned(),
                net_info.num_reactions,
            ));
            Ok(())
        }
    }

    // Start on `basic.net` (8 species) and switch to `cno_extras.net`:
    // Call 1 inside `net_tables` (`star/private/net.f90:729`) MUST still see
    // old-net `model.species == 8` while `net_info` has the new net's reactions;
    // Call 2 after `set_chem_names` (`net.f90:670`) sees the new species count.
    let (mut m, _) = rate_factor_model("basic.net");
    let cno_info = resolve_model_net(&rate_factor_model("cno_extras.net").0)
        .expect("cno_extras info");
    let old_species = m.species;
    assert_eq!(old_species, 8);
    assert!(cno_info.num_isos > old_species);

    let mut probe = CallSiteProbe {
        snapshots: Vec::new(),
    };
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.net_name = String::from("cno_extras.net");
    }).unwrap();
    set_net_with_extras(&mut m, "cno_extras.net", None, &mut probe)
        .expect("cno_extras set_net");
    assert_eq!(
        probe.snapshots,
        vec![
            (
                old_species,
                Some(String::from("h1")),
                cno_info.num_reactions
            ),
            (
                cno_info.num_isos,
                Some(String::from("h1")),
                cno_info.num_reactions,
            ),
        ]
    );
}

#[test]
fn set_net_with_extras_missing_h1_runs_net_tables_call_once_before_failing() {
    use crate::controls::StarError;
    use crate::inlist::runner::StarExtras;
    use crate::micro::micro::set_net_with_extras;

    struct CountProbe {
        calls: usize,
        saw_old_species: Vec<usize>,
    }
    impl StarExtras for CountProbe {
        fn set_rate_factors(
            &mut self,
            model: &mut StarModel,
            _net_info: &NetGeneralInfo,
        ) -> Result<(), StarError> {
            self.calls += 1;
            self.saw_old_species.push(model.species);
            Ok(())
        }
    }

    let tmp_dir = std::env::temp_dir()
        .join(format!("spyres_net_missing_h1_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");
    std::fs::write(tmp_dir.join("no_h1.net"), "add_iso(he4)\n")
        .expect("write temp net");

    let (mut m, _) = rate_factor_model("basic.net");
    let old_species = m.species;
    let mut probe = CountProbe {
        calls: 0,
        saw_old_species: Vec::new(),
    };
    m.override_job_with("test", "test setup", |ctl_mut| {
        ctl_mut.net_name = String::from("no_h1.net");
    }).unwrap();
    let err =
        set_net_with_extras(&mut m, "no_h1.net", Some(&tmp_dir), &mut probe)
            .expect_err("missing h1 must fail after net_tables");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(err.to_string().contains("both h1 and he4"));
    assert_eq!(probe.calls, 1);
    assert_eq!(probe.saw_old_species, vec![old_species]);
}

#[test]
fn do_micro_change_net_with_extras_applies_custom_rate_factors() {
    use crate::controls::StarError;
    use crate::inlist::runner::StarExtras;
    use crate::micro::micro::do_micro_change_net_with_extras;

    struct ScaleC12ag {
        calls: usize,
    }
    impl StarExtras for ScaleC12ag {
        fn set_rate_factors(
            &mut self,
            model: &mut StarModel,
            net_info: &NetGeneralInfo,
        ) -> Result<(), StarError> {
            self.calls += 1;
            let mut factors = vec![1.0_f64; net_info.num_reactions];
            if let Some(idx1) = net_info.reaction_index_by_name("r_c12_ag_o16")
            {
                factors[idx1 - 1] = 2.5;
            }
            model.aux.rate_factors = Some((model.net_definition, factors));
            Ok(())
        }
    }

    let (mut m, _) = rate_factor_model("basic.net");
    let mut probe = ScaleC12ag { calls: 0 };
    do_micro_change_net_with_extras(&mut m, "cno_extras.net", None, &mut probe)
        .expect("do_micro_change_net_with_extras");
    assert_eq!(probe.calls, 2);
    let info = resolve_model_net(&m).expect("resolve");
    let idx = info.reaction_index_by_name("r_c12_ag_o16").expect("c12+a");
    assert_eq!(
        current_rate_factors(&m, &info).expect("rf")[idx - 1].to_bits(),
        2.5_f64.to_bits()
    );
}

#[test]
fn change_model_network_with_adjust_and_extras_applies_custom_rate_factors() {
    use crate::controls::StarError;
    use crate::inlist::runner::StarExtras;
    use crate::micro::micro::change_model_network_with_adjust_and_extras;

    struct ScaleC12ag {
        calls: usize,
    }
    impl StarExtras for ScaleC12ag {
        fn set_rate_factors(
            &mut self,
            model: &mut StarModel,
            net_info: &NetGeneralInfo,
        ) -> Result<(), StarError> {
            self.calls += 1;
            let mut factors = vec![1.0_f64; net_info.num_reactions];
            if let Some(idx1) = net_info.reaction_index_by_name("r_c12_ag_o16")
            {
                factors[idx1 - 1] = 2.5;
            }
            model.aux.rate_factors = Some((model.net_definition, factors));
            Ok(())
        }
    }

    let mut m = crate::init::zams::load_zams_model(
        StarControls::default(),
        StarJobControls::default(),
    )
    .expect("load zams");
    let mut probe = ScaleC12ag { calls: 0 };
    change_model_network_with_adjust_and_extras(
        &mut m,
        "cno_extras.net",
        None,
        true,
        &mut probe,
    )
    .expect("change_model_network_with_adjust_and_extras");
    assert_eq!(probe.calls, 2);
    let info = resolve_model_net(&m).expect("resolve zams");
    let idx = info.reaction_index_by_name("r_c12_ag_o16").expect("c12+a");
    assert_eq!(
        current_rate_factors(&m, &info).expect("rf")[idx - 1].to_bits(),
        2.5_f64.to_bits()
    );
}

#[test]
fn set_net_with_extras_propagates_call1_error_before_call2() {
    use crate::controls::StarError;
    use crate::inlist::runner::StarExtras;
    use crate::micro::micro::set_net_with_extras;

    struct FailCall1(usize);
    impl StarExtras for FailCall1 {
        fn set_rate_factors(
            &mut self,
            _model: &mut StarModel,
            _net_info: &NetGeneralInfo,
        ) -> Result<(), StarError> {
            self.0 += 1;
            Err(StarError::InvalidInput(String::from("call 1 error")))
        }
    }

    let (mut m, _) = rate_factor_model("basic.net");
    let mut probe = FailCall1(0);
    let err = set_net_with_extras(&mut m, "basic.net", None, &mut probe)
        .expect_err("call 1 failure must stop");
    assert!(err.to_string().contains("call 1 error"));
    assert_eq!(probe.0, 1);
}

#[test]
fn set_net_with_extras_propagates_call2_error() {
    use crate::controls::StarError;
    use crate::inlist::runner::StarExtras;
    use crate::micro::micro::set_net_with_extras;

    struct FailCall2(usize);
    impl StarExtras for FailCall2 {
        fn set_rate_factors(
            &mut self,
            _model: &mut StarModel,
            _net_info: &NetGeneralInfo,
        ) -> Result<(), StarError> {
            self.0 += 1;
            if self.0 == 2 {
                Err(StarError::InvalidInput(String::from("call 2 error")))
            } else {
                Ok(())
            }
        }
    }

    let (mut m, _) = rate_factor_model("basic.net");
    let mut probe = FailCall2(0);
    let err = set_net_with_extras(&mut m, "basic.net", None, &mut probe)
        .expect_err("call 2 failure must propagate");
    assert!(err.to_string().contains("call 2 error"));
    assert_eq!(probe.0, 2);
}

#[test]
fn use_other_net_derivs_and_net_get_reproduce_upstream_defaults() {
    use crate::controls::StarError;

    let build_zone = |net_name: &str| {
        let g = NetGeneralInfo::from_name(net_name).expect("load network");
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
        model.restore_controls_snapshot("stage_1", "test_setup", None, None, Some(EosConfig::default()), None);
        model.lnd[0] = 2.0 * LN10;
        model.ln_t[0] = 7.2 * LN10;
        model.ln_r[0] = 20.0;
        model.dq[0] = 1.0;
        model.mstar = 1.988_409_870_698_051e33;
        model.xmstar = model.mstar;
        model.dm[0] = model.mstar;
        let sp = model.species;
        model.xa.fill(1.0 / (sp as f64));
        set_basic_vars(&mut model).expect("set_basic_vars");
        do_eos(&mut model).expect("do_eos");
        let net_info = resolve_model_net(&model).expect("resolve_model_net");
        (model, net_info)
    };

    let (mut base, base_info) = build_zone("basic.net");
    do_net(&mut base, &base_info, true).expect("baseline net");

    // Non-approx `use_other_net_derivs`: `net_other_net_derivs => null()`
    // (`net/private/net_derivs.f90:204`), matching `use_other_net_derivs = F`.
    let (mut nonapprox_derivs, nonapprox_info) = build_zone("basic.net");
    nonapprox_derivs
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.misc.use_other_net_derivs = true;
        })
        .unwrap();
    do_net(&mut nonapprox_derivs, &nonapprox_info, true)
        .expect("non-approx use_other_net_derivs is a no-op");
    assert_eq!(
        nonapprox_derivs.eps_nuc[0].to_bits(),
        base.eps_nuc[0].to_bits()
    );
    assert_eq!(
        nonapprox_derivs
            .dxdt_nuc
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        base.dxdt_nuc
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );

    // Approx `use_other_net_derivs` still errors (`star/private/net.f90:86-90`).
    let (mut approx_derivs, approx_info) = build_zone("approx21_plus_co56.net");
    approx_derivs
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.misc.use_other_net_derivs = true;
        })
        .unwrap();
    let err_approx_derivs = do_net(&mut approx_derivs, &approx_info, true)
        .expect_err("use_other_net_derivs on approx net must fail");
    assert!(
        matches!(err_approx_derivs, StarError::InvalidInput(_))
            && err_approx_derivs.to_string().contains("approx"),
        "{err_approx_derivs}"
    );

    // `use_other_net_get` defaults to `null_other_net_get`, calling `net_get`
    // with the same arguments (`star/other/other_net_get.f90:30-86`).
    let (mut basic_get, basic_get_info) = build_zone("basic.net");
    basic_get
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.misc.use_other_net_get = true;
        })
        .unwrap();
    do_net(&mut basic_get, &basic_get_info, true)
        .expect("null_other_net_get reproduces net_get");
    assert_eq!(basic_get.eps_nuc[0].to_bits(), base.eps_nuc[0].to_bits());
    assert_eq!(
        basic_get
            .dxdt_nuc
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        base.dxdt_nuc
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
}

#[test]
fn test_other_net_get_and_other_net_derivs_custom_hooks() {
    use crate::controls::StarError;
    use crate::inlist::runner::{install_star_aux_hooks, StarExtras};
    use crate::micro::micro::{do_eos, set_basic_vars};
    use crate::micro::other_hooks::{
        OtherNetDerivsHandle, OtherNetGetArgs, OtherNetGetHandle,
        OtherNetGetHook,
    };
    use spyres_eos::EosConfig;
    use spyres_math::Quad;
    use spyres_net::types::NUM_RVS;
    use spyres_net::{NetError, NetWorkState, OtherNetDerivsArgs, OtherNetDerivsHook};

    struct ShiftNetGet;
    impl OtherNetGetHook for ShiftNetGet {
        fn call(
            &self,
            args: &OtherNetGetArgs<'_, '_>,
            w: &mut NetWorkState,
            dydt: &mut [[Quad; NUM_RVS]],
        ) -> Result<(f64, Option<f64>, Option<f64>, f64), StarError> {
            let (eps, dt, dr, neu) = spyres_net::eval_net_with_work(
                args.g,
                w,
                dydt,
                args.just_dxdt,
                args.xa,
                args.temp,
                args.log10_temp,
                args.rho,
                args.log10_rho,
                args.abar,
                args.zbar,
                args.z2bar,
                args.ye,
                args.eta,
                args.d_eta_dlnt,
                args.d_eta_dlnrho,
                args.rate_factors,
                args.weak_rate_factor,
                args.screening,
                args.use_3a_fl87,
                args.use_suzuki,
            )
            .map_err(|e| StarError::MicrophysicsError(e.to_string()))?;
            Ok((eps + 100.0, dt, dr, neu))
        }
    }
    struct ShiftNetDerivs;
    impl OtherNetDerivsHook for ShiftNetDerivs {
        fn call(
            &self,
            _args: &OtherNetDerivsArgs<'_>,
            _dydt: &mut [[Quad; NUM_RVS]],
            eps_nuc_mev: &mut [Quad; NUM_RVS],
        ) -> Result<(), NetError> {
            eps_nuc_mev[0] += Quad::from(1.0e-12);
            Ok(())
        }
    }
    struct NetHookExtras;
    impl StarExtras for NetHookExtras {
        fn other_net_get_handle(&self) -> Option<OtherNetGetHandle> {
            Some(OtherNetGetHandle::new(ShiftNetGet))
        }
        fn other_net_derivs_handle(&self) -> Option<OtherNetDerivsHandle> {
            Some(OtherNetDerivsHandle::new(ShiftNetDerivs))
        }
    }

    let build_zone = || {
        let g = NetGeneralInfo::from_name("basic.net").expect("load basic.net");
        let job = StarJobControls {
            net_name: String::from("basic.net"),
            ..StarJobControls::default()
        };
        let ctrls = StarControls {
            initial_z: 0.02,
            zbase: 0.02,
            max_logt_for_net: 10.0,
            max_abar_for_burning: 100.0,
            eps_nuc_factor: 1.0,
            dxdt_nuc_factor: 1.0,
            ..StarControls::default()
        };
        let mut model = StarModel::new(1, g.chem_id.clone(), job, ctrls);
        model.restore_controls_snapshot(
            "stage_1",
            "test_setup",
            None,
            None,
            Some(EosConfig::default()),
            None,
        );
        model.lnd[0] = 2.0 * LN10;
        model.ln_t[0] = 7.2 * LN10;
        model.ln_r[0] = 20.0;
        model.dq[0] = 1.0;
        model.mstar = 1.988_409_870_698_051e33;
        model.xmstar = model.mstar;
        model.dm[0] = model.mstar;
        let sp = model.species;
        model.xa.fill(1.0 / (sp as f64));
        set_basic_vars(&mut model).expect("set_basic_vars");
        do_eos(&mut model).expect("do_eos");
        let net_info = resolve_model_net(&model).expect("resolve_model_net");
        (model, net_info)
    };

    let (mut base, base_info) = build_zone();
    do_net(&mut base, &base_info, true).expect("baseline net");

    let (mut off, off_info) = build_zone();
    install_star_aux_hooks(&NetHookExtras, &mut off);
    do_net(&mut off, &off_info, true).expect("flags false keep baseline");
    assert_eq!(off.eps_nuc[0].to_bits(), base.eps_nuc[0].to_bits());

    let (mut m_get, get_info) = build_zone();
    install_star_aux_hooks(&NetHookExtras, &mut m_get);
    m_get
        .override_controls_with("test", "test setup", |c| {
            c.misc.use_other_net_get = true;
        })
        .unwrap();
    do_net(&mut m_get, &get_info, true).expect("custom other_net_get");
    assert!((m_get.eps_nuc[0] - (base.eps_nuc[0] + 100.0)).abs() < 1e-12);

    let (mut m_der, der_info) = build_zone();
    install_star_aux_hooks(&NetHookExtras, &mut m_der);
    m_der
        .override_controls_with("test", "test setup", |c| {
            c.misc.use_other_net_derivs = true;
        })
        .unwrap();
    do_net(&mut m_der, &der_info, true).expect("custom other_net_derivs");
    assert!(m_der.eps_nuc[0] > base.eps_nuc[0]);
}
