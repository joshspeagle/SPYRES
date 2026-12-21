// SPDX-License-Identifier: GPL-3.0-or-later
//! Star-level integration checks for run-scoped rates state, `rate_cache_suffix`,
//! `other_rate_get`, `set_net` / `change_net`, photo restart, and
//! `star_new_model_for_build` (#1656 / #1675).

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spyres_net::{RateTableCache, RatesRun};
use spyres_rates::{OtherRateGet, RatesError, TFactors};
use spyres_star::controls::{StarControls, StarError, StarJobControls};
use spyres_star::init::job_init::init_or_update_model_from_bundle;
use spyres_star::init::zams::load_zams_model;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{
    verify_photo_restart_parity, DefaultStarExtras, StarExtras,
};
use spyres_star::io::model_io::{load_photo_bytes, write_photo_bytes};
use spyres_star::io::photo_mesa_build::{
    mesa_star_photo_bytes, MesaPhotoContext,
};
use spyres_star::micro::micro::{
    do_micro_change_net, resolve_model_net, set_net,
};
use spyres_star::micro::net::current_rate_factors;
use spyres_star::micro::other_hooks::OtherRateGetHandle;
use spyres_star::micro::rates_run::RatesRunScope;
use spyres_star::state::star_lib::star_new_model_for_build;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir()
            .join(format!("spyres_1656_star_{tag}_{}", std::process::id()));
        if p.exists() {
            let _ = std::fs::remove_dir_all(&p);
        }
        std::fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct CountingRateHook {
    hits: Arc<AtomicUsize>,
}

impl OtherRateGet for CountingRateHook {
    fn other_rate_get(
        &self,
        _ir: usize,
        _name: &str,
        _temp: f64,
        _tf: &TFactors,
        _raw_rate: &mut f64,
    ) -> Result<(), RatesError> {
        self.hits.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct RateHookExtras {
    hits: Arc<AtomicUsize>,
}

impl StarExtras for RateHookExtras {
    fn other_rate_get_handle(&self) -> Option<OtherRateGetHandle> {
        Some(OtherRateGetHandle::new(CountingRateHook {
            hits: Arc::clone(&self.hits),
        }))
    }
}

#[test]
fn test_set_net_and_change_net_update_rates_run_suffix_and_rate_factors_order()
{
    let dir = TempDir::new("set_net");
    let cache_dir = dir.0.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("cache dir");
    let _scope = RatesRunScope::enter(RatesRun::new(RateTableCache::Dir(
        cache_dir.clone(),
    )));

    let mut job = StarJobControls {
        net_name: String::from("basic.net"),
        rate_cache_suffix: String::from("star_sfx"),
        num_special_rate_factors: 1,
        ..StarJobControls::default()
    };
    job.reaction_for_special_factor[0] = String::from("r_c12_ag_o16");
    job.special_rate_factor[0] = 2.5;

    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        job,
    )
    .expect("load_zams_model");
    let initial_summary = model.rates_run.cache_summary().expect("summary");
    assert_eq!(initial_summary.definitions, 0);

    // 1. First net change defines `approx21_cr60_plus_co56.net` inside `model.rates_run`,
    //    writes tables on cold cache, honors `rate_cache_suffix`, and stores
    //    `rate_factors` in Order A (`star/private/net.f90:589-691, 708-766`).
    do_micro_change_net(&mut model, "approx21_cr60_plus_co56.net", None)
        .expect("do_micro_change_net");
    let after_a = model.rates_run.cache_summary().expect("summary A");
    assert_eq!(after_a.definitions, 1);
    assert!(after_a.created_cacheable() > 0);
    assert!(cache_dir.join("r_c12_pg_n13_1.bin").is_file());
    let net_a = resolve_model_net(&model).expect("resolve net A");
    let idx_a = net_a
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("r_c12_ag_o16 in A")
        - 1;
    let rf_a = current_rate_factors(&model, &net_a).expect("rf A");
    assert_eq!(rf_a[idx_a], 2.5);
    assert_eq!(
        model.aux.rate_factors.as_ref().map(|(d, _)| *d),
        Some(model.net_definition)
    );

    // 2. Redefining `approx21_cr60_plus_co56.net` on the same cold `RatesRun`
    //    fills lazy caches, reorders reactions (Order B), and `set_net` updates
    //    `rate_factors` to the new reaction index.
    set_net(&mut model, "approx21_cr60_plus_co56.net", None)
        .expect("second set_net");
    let after_b = model.rates_run.cache_summary().expect("summary B");
    assert_eq!(after_b.definitions, 2);
    assert_ne!(
        model.rates_run.lazy_rows().expect("lazy").len(),
        0,
        "cold second definition must populate lazy rows"
    );
    let net_b = resolve_model_net(&model).expect("resolve net B");
    let idx_b = net_b
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("r_c12_ag_o16 in B")
        - 1;
    assert_ne!(idx_a, idx_b, "cold lazy fills must reorder r_c12_ag_o16");
    let rf_b = current_rate_factors(&model, &net_b).expect("rf B");
    assert_eq!(rf_b[idx_b], 2.5);
    assert_eq!(rf_b[idx_a], 1.0);

    // 3. `which = 0` table-rate files written during `set_net` honor
    //    `rate_cache_suffix` latched on the run.
    let net_dir = dir.0.join("nets");
    std::fs::create_dir_all(&net_dir).expect("net dir");
    std::fs::write(
        net_dir.join("al26_star.net"),
        "add_isos_and_reactions(\n  h1\n  he4\n  c12\n  o16\n  mg25\n  al26-1\n  al26-2\n)\n",
    )
    .expect("write al26_star.net");
    do_micro_change_net(&mut model, "al26_star.net", Some(&net_dir))
        .expect("set_net al26_star");
    let after_al26 = model.rates_run.cache_summary().expect("summary al26");
    let which_zero: Vec<_> =
        after_al26.created.iter().filter(|c| c.which == 0).collect();
    assert_ne!(which_zero.len(), 0, "expected which=0 tables for al26");
    for c in which_zero {
        assert!(cache_dir.join(format!("{}_star_sfx.bin", c.name)).is_file());
    }
}

#[test]
fn test_job_init_carries_other_rate_get_and_cache_suffix_before_init_change_net_and_restart(
) {
    let dir = TempDir::new("job_init");
    let case_dir = dir.0.join("case");
    let cache_dir1 = dir.0.join("cache1");
    let cache_dir2 = dir.0.join("cache2");
    std::fs::create_dir_all(&case_dir).expect("case dir");
    std::fs::create_dir_all(&cache_dir1).expect("cache1");
    std::fs::create_dir_all(&cache_dir2).expect("cache2");

    let inlist_path = case_dir.join("inlist");
    std::fs::write(
        &inlist_path,
        "&star_job\n\
           rate_cache_suffix = 'job_sfx'\n\
           change_net = .true.\n\
           new_net_name = 'pp_and_cno_extras.net'\n\
           num_special_rate_factors = 1\n\
           reaction_for_special_factor(1) = 'r_c12_ag_o16'\n\
           special_rate_factor(1) = 1.75\n\
         /\n\
         &eos\n\
         /\n\
         &kap\n\
           zbase = 0.02\n\
         /\n\
         &controls\n\
           initial_mass = 1.0\n\
           initial_z = 0.02\n\
           use_other_rate_get = .true.\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");

    let hits = Arc::new(AtomicUsize::new(0));
    let mut extras = RateHookExtras {
        hits: Arc::clone(&hits),
    };

    // 1. Fresh load (`!builder_restart`): `rate_cache_suffix` is fixed before
    //    building tables (`star/job/run_star_support.f90:371`), and
    //    `carry_extras_hooks` installs `other_rate_get` before initial `set_net`
    //    and `change_net`.
    let model = {
        let _scope = RatesRunScope::enter(RatesRun::new(RateTableCache::Dir(
            cache_dir1,
        )));
        let m = init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("init_or_update_model_from_bundle");
        assert!(
            hits.load(Ordering::SeqCst) > 0,
            "other_rate_get must run during init/change_net"
        );
        // `set_cache_suffix_once` already latched `'job_sfx'`; a later call
        // leaves the suffix unchanged (`star_lib.f90:154-171`).
        m.rates_run
            .set_cache_suffix_once("ignored_late")
            .expect("suffix latched");
        assert_eq!(m.job.net_name.trim(), "pp_and_cno_extras.net");
        let net = resolve_model_net(&m).expect("resolve net");
        let idx = net
            .reaction_index_by_name("r_c12_ag_o16")
            .expect("r_c12_ag_o16")
            - 1;
        assert_eq!(current_rate_factors(&m, &net).expect("rf")[idx], 1.75);
        m
    };

    // 2. Restart from `restart_photo` on a fresh cold cache: `load_restart_photo`
    //    must carry `other_rate_get` before calling `set_net`
    //    (`star/private/init.f90:905`, `star/private/net.f90:754-760`).
    let photo_bytes = mesa_star_photo_bytes(
        &model,
        &MesaPhotoContext::default(),
        "restart_photo",
    )
    .expect("encode photo");
    std::fs::write(case_dir.join("restart_photo"), &photo_bytes)
        .expect("write restart_photo");

    hits.store(0, Ordering::SeqCst);
    let _scope2 =
        RatesRunScope::enter(RatesRun::new(RateTableCache::Dir(cache_dir2)));
    let restarted =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("restart from photo");
    assert!(
        hits.load(Ordering::SeqCst) > 0,
        "other_rate_get must run during restart load_restart_photo -> set_net"
    );
    assert_eq!(restarted.job.net_name.trim(), "pp_and_cno_extras.net");
}

#[test]
fn test_star_new_model_for_build_uses_active_rates_run_and_sets_rate_factors() {
    let dir = TempDir::new("star_lib_build");
    let cache_dir = dir.0.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("cache dir");
    let scope =
        RatesRunScope::enter(RatesRun::new(RateTableCache::Dir(cache_dir)));

    let mut job = StarJobControls {
        rate_cache_suffix: String::from("build_sfx"),
        num_special_rate_factors: 1,
        ..StarJobControls::default()
    };
    job.reaction_for_special_factor[0] = String::from("r_c12_ag_o16");
    job.special_rate_factor[0] = 3.25;

    let model = star_new_model_for_build(
        "approx21_cr60_plus_co56.net",
        4,
        StarControls::default(),
        job,
        None,
    )
    .expect("star_new_model_for_build");
    assert_eq!(model.rates_run.id(), scope.run().id());
    let summary = scope.run().cache_summary().expect("summary");
    assert_eq!(summary.definitions, 1);
    assert!(summary.created_cacheable() > 0);
    let net = resolve_model_net(&model).expect("resolve built net");
    let idx = net
        .reaction_index_by_name("r_c12_ag_o16")
        .expect("r_c12_ag_o16")
        - 1;
    let (rf_def, ref_rf) = model
        .aux
        .rate_factors
        .as_ref()
        .expect("rate_factors populated");
    assert_eq!(*rf_def, model.net_definition);
    assert_eq!(ref_rf[idx], 3.25);
}

#[test]
fn test_resolve_net_for_star_empty_net_errors() {
    let model = load_zams_model(
        StarControls {
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load zams");
    let mut bad = model;
    bad.override_job_with("test:rates_cache_1656_star", "test setup", |__cfg| {
        __cfg.net_name.clear();
    }).unwrap();
    let err: StarError =
        set_net(&mut bad, "", None).expect_err("empty net_name fails");
    assert!(err.to_string().contains("missing net_name"));
}

#[test]
fn test_photo_restart_preserves_and_deserialization_clears_net_search_dir() {
    let dir = TempDir::new("photo_net_dir");
    let cache_dir = dir.0.join("cache");
    let case_dir = dir.0.join("case");
    std::fs::create_dir_all(&cache_dir).expect("cache dir");
    std::fs::create_dir_all(&case_dir).expect("case dir");
    std::fs::write(
        case_dir.join("al26_photo.net"),
        "add_isos_and_reactions(\n  h1\n  he4\n  c12\n  o16\n  mg25\n  al26-1\n  al26-2\n)\n",
    )
    .expect("write al26_photo.net");
    let inlist_path = case_dir.join("inlist");
    std::fs::write(
        &inlist_path,
        "&star_job\n\
           change_net = .true.\n\
           new_net_name = 'al26_photo.net'\n\
         /\n\
         &kap\n\
           zbase = 0.02\n\
         /\n\
         &controls\n\
           initial_mass = 1.0\n\
           initial_z = 0.02\n\
         /\n",
    )
    .expect("write inlist");
    let bundle = InlistBundle::from_file(&inlist_path).expect("parse inlist");

    let _scope = RatesRunScope::enter(RatesRun::new(RateTableCache::Dir(
        cache_dir,
    )));
    let mut extras = DefaultStarExtras;
    let model = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("init model with local net");
    assert!(model.aux.net_search_dir.is_some());
    assert!(resolve_model_net(&model).is_ok());

    // Raw deserialization skips host paths (`#[serde(skip)]`), clearing
    // `net_search_dir`, so case-local nets cannot resolve without a guard or
    // explicit `set_net(..., Some(dir))`.
    let decoded = load_photo_bytes(&write_photo_bytes(&model))
        .expect("decode portable photo bytes");
    assert!(decoded.aux.net_search_dir.is_none());
    assert!(resolve_model_net(&decoded).is_err());

    // `verify_photo_restart_parity` clones `net_search_dir` so bit-identical
    // evolution with a case-local `.net` succeeds outside `NetSearchDirGuard`.
    let (c1, c2) = verify_photo_restart_parity(&model, 1, &DefaultStarExtras)
        .expect("photo restart parity preserves local net search dir");
    assert_eq!(c1, c2);
}
