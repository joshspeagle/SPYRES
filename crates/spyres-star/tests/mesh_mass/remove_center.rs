// SPDX-License-Identifier: GPL-3.0-or-later
//! Package D4 (`#574`) tests for `remove_initial_center_by_entropy`,
//! `remove_center_by_entropy`, `remove_center_set_zero_v_center`,
//! `remove_center_adjust_L_center`, and `do_remove_center`
//! (`star/private/remove_shells.f90:452-470` and
//! `star/private/remove_shells.f90:609-698`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use spyres_const::{AVO, KERG, M_SUN, SECYER};
use spyres_math::exp;
use spyres_star::inlist::inventory::{STAR_JOB_SUPPORTED, STAR_JOB_UNUSED};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{DefaultStarExtras, StarExtras};
use spyres_star::state::aux_hooks::{StarModelHook, StarModelHookHandle};
use spyres_star::{
    do_remove_center, do_remove_center_by_entropy,
    do_remove_center_by_temperature, do_remove_inner_fraction_q,
    init_or_update_model_from_bundle, load_zams_model, star_evolve_step,
    write_mod_string, StarControls, StarError, StarJobControls, StarModel,
};

struct CcsnIipAlphaMltHook;

impl StarModelHook for CcsnIipAlphaMltHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        // Mirrors `star/test_suite/ccsn_IIp/src/run_star_extras.f90:138-161`:
        // `X_MLT_ALPHA = 21`, `X_MLT_OTHER = 22`, `X_MLT_H_LIM = 23` (1-based).
        let alpha_h = model.controls.x_ctrl[20];
        let alpha_other = model.controls.x_ctrl[21];
        let h_limit = model.controls.x_ctrl[22];
        let Some(h1_idx) = model.iso_names.iter().position(|n| n == "h1")
        else {
            return Ok(());
        };
        if alpha_h <= 0.0 || alpha_other <= 0.0 {
            return Ok(());
        }
        let species = model.species;
        for (k, slot) in model
            .aux
            .mixing
            .alpha_mlt
            .iter_mut()
            .take(model.nz)
            .enumerate()
        {
            let x_h1 = model.xa[k * species + h1_idx];
            *slot = if x_h1 >= h_limit {
                alpha_h
            } else {
                alpha_other
            };
        }
        Ok(())
    }
}

struct CcsnIipAlphaMltExtras;

impl StarExtras for CcsnIipAlphaMltExtras {
    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(CcsnIipAlphaMltHook))
    }
}

struct TempCaseGuard {
    root: PathBuf,
}

impl TempCaseGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir()
            .join(format!("spyres_star_574_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp dir");
        Self { root }
    }
}

impl Drop for TempCaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn star_suite_dir() -> PathBuf {
    let base = std::env::var("MESA_DIR").map_or_else(
        |_| {
            let home =
                std::env::var("HOME").unwrap_or_else(|_| String::from("."));
            PathBuf::from(home)
                .join(".cache")
                .join("spyres")
                .join("mesa_test_inputs")
        },
        PathBuf::from,
    );
    base.join("star").join("test_suite")
}

fn ccsn_iip_inlist_path() -> PathBuf {
    let path = star_suite_dir()
        .join("ccsn_IIp")
        .join("inlist_infall_header");
    assert!(
        path.is_file(),
        "missing MESA test input {}; run `spyres data fetch --include-test-inputs` or set MESA_DIR",
        path.display()
    );
    path
}

fn default_zams() -> spyres_star::StarModel {
    load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("load 1 Msun ZAMS model")
}

#[test]
fn test_remove_center_controls_inventory_defaults_and_strict_parse() {
    let expected_keys = [
        "remove_center_adjust_l_center",
        "remove_center_by_entropy",
        "remove_center_set_zero_v_center",
        "remove_initial_center_by_entropy",
        "remove_initial_center_by_temperature",
    ];
    for key in expected_keys {
        assert!(
            STAR_JOB_SUPPORTED.contains(&key),
            "missing `{key}` from STAR_JOB_SUPPORTED"
        );
        assert!(
            !STAR_JOB_UNUSED.contains(&key),
            "`{key}` must not appear in STAR_JOB_UNUSED"
        );
    }
    assert!(
        STAR_JOB_SUPPORTED.windows(2).all(|w| w[0] < w[1]),
        "STAR_JOB_SUPPORTED must stay strictly sorted"
    );

    let defaults = StarJobControls::default();
    assert_eq!(
        defaults.remove_initial_center_by_entropy.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        defaults.remove_center_by_entropy.to_bits(),
        0.0_f64.to_bits()
    );
    assert!(!defaults.remove_center_set_zero_v_center);
    assert!(defaults.remove_center_adjust_l_center);

    let tmp = TempCaseGuard::new("parse_4_controls");
    let inlist = tmp.root.join("inlist");
    fs::write(
        &inlist,
        "&star_job\n\
           remove_initial_center_by_entropy = 4.25d0\n\
           remove_center_by_entropy = 3.5d0\n\
           remove_center_set_zero_v_center = .true.\n\
           remove_center_adjust_L_center = .false.\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
         /\n",
    )
    .expect("write test inlist");
    let bundle = InlistBundle::from_file(&inlist)
        .expect("strict parse of center-removal &star_job controls");
    assert_eq!(
        bundle.validation_report.unsupported_controls.len(),
        0,
        "unexpected unsupported controls: {:?}",
        bundle.validation_report.unsupported_controls
    );
    assert_eq!(
        bundle.job.remove_initial_center_by_entropy.to_bits(),
        4.25_f64.to_bits()
    );
    assert_eq!(
        bundle.job.remove_center_by_entropy.to_bits(),
        3.5_f64.to_bits()
    );
    assert!(bundle.job.remove_center_set_zero_v_center);
    assert!(!bundle.job.remove_center_adjust_l_center);
}

#[test]
fn test_ccsn_iip_infall_init_excises_to_850_zones_and_evolves_strictly() {
    let inlist_path = ccsn_iip_inlist_path();
    let bundle = InlistBundle::from_file(&inlist_path).unwrap_or_else(|e| {
        panic!("strict parse of {} failed: {e}", inlist_path.display())
    });
    assert_eq!(
        bundle.validation_report.unsupported_controls.len(),
        0,
        "ccsn_IIp/inlist_infall_header had unsupported controls: {:?}",
        bundle.validation_report.unsupported_controls
    );
    assert_eq!(
        bundle.job.remove_initial_center_by_entropy.to_bits(),
        4.0_f64.to_bits()
    );
    assert!(!bundle.job.remove_center_set_zero_v_center);
    assert!(bundle.job.remove_center_adjust_l_center);

    let mut extras = CcsnIipAlphaMltExtras;
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("initialize ccsn_IIp/inlist_infall_header");

    assert_eq!(
        model.nz, 850,
        "ccsn_IIp/inlist_infall_header after remove_initial_center_by_entropy = 4 must match MESA 26.4.1 nz = 850"
    );
    assert_eq!(model.star_age.to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.model_number, 0);
    assert!(
        (model.dt_next - 1.0e-4).abs() <= 1.0e-18,
        "expected dt_next = 1e-4, got {}",
        model.dt_next
    );
    assert_eq!(model.generations, 1);

    assert!(model.m_center.is_finite() && model.m_center > 0.0);
    assert!(model.r_center.is_finite() && model.r_center > 0.0);
    assert!(model.l_center.is_finite());
    assert!(model.v_center.is_finite());
    assert!(model.xmstar.is_finite() && model.xmstar > 0.0);
    assert!(
        (model.xmstar - (model.m[0] - model.m_center)).abs() / model.m[0]
            <= 1.0e-14
    );

    assert_eq!(model.m_center_old.to_bits(), model.m_center.to_bits());
    assert_eq!(model.xmstar_old.to_bits(), model.xmstar.to_bits());
    assert_eq!(model.r_center_old.to_bits(), model.r_center.to_bits());
    assert_eq!(model.l_center_old.to_bits(), model.l_center.to_bits());
    assert_eq!(model.v_center_old.to_bits(), model.v_center.to_bits());

    assert_eq!(model.dq.len(), 850);
    assert_eq!(model.dm.len(), 850);
    assert_eq!(model.q.len(), 850);
    let dq_sum: f64 = model.dq.iter().sum();
    assert!((dq_sum - 1.0).abs() <= 1.0e-12, "dq sum = {dq_sum}");
    assert!((model.q[0] - 1.0).abs() <= 1.0e-14, "q[0] = {}", model.q[0]);
    assert!(model.q[849] > 0.0);
    assert!(model.dm.iter().all(|&dm_k| dm_k.is_finite() && dm_k > 0.0));
    let mass_sum: f64 = model.dm.iter().sum();
    assert!(
        (mass_sum - model.xmstar).abs() / model.xmstar <= 1.0e-12,
        "sum(dm) = {mass_sum}, xmstar = {}",
        model.xmstar
    );

    // Also verify `remove_center_by_entropy` path produces the identical state
    // when substituted for `remove_initial_center_by_entropy`.
    let mut bundle_always = bundle;
    bundle_always.job.remove_initial_center_by_entropy = 0.0;
    bundle_always.job.remove_center_by_entropy = 4.0;
    let model_always =
        init_or_update_model_from_bundle(&bundle_always, None, &mut extras)
            .expect("init via remove_center_by_entropy = 4");
    assert_eq!(model_always.nz, 850);
    assert_eq!(model_always.m_center.to_bits(), model.m_center.to_bits());
    assert_eq!(model_always.r_center.to_bits(), model.r_center.to_bits());
    assert_eq!(model_always.l_center.to_bits(), model.l_center.to_bits());
    assert_eq!(model_always.v_center.to_bits(), model.v_center.to_bits());

    // Evolve >= 3 steps strictly without overriding unsupported controls.
    let do_remesh = model.controls.okay_to_remesh;
    let op_split = model.controls.op_split_burn;
    for step in 1..=3 {
        let rep = star_evolve_step(&mut model, do_remesh, op_split, true)
            .unwrap_or_else(|e| {
                panic!("strict ccsn_IIp infall step {step} failed: {e}")
            });
        assert_eq!(model.model_number, step);
        assert!(model.nz > 0);
        assert!(model.star_age.is_finite() && model.star_age > 0.0);
        assert!(rep.dt.is_finite() && rep.dt > 0.0);
        assert!(model.m_center.is_finite() && model.r_center.is_finite());
        assert!(model.l_center.is_finite() && model.v_center.is_finite());
    }
}

#[test]
fn test_do_remove_center_boundary_toggles_noops_and_errors() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let nz0 = base.nz;
    assert!(nz0 > 20, "expected ZAMS model with > 20 zones");

    // 1. k_cut == 0 and k_cut >= nz are exact no-ops.
    for k_cut in [0, nz0, nz0 + 5] {
        let mut m = base.clone();
        do_remove_center(&mut m, k_cut, &mut extras)
            .expect("no-op k_cut succeeds");
        assert_eq!(m.nz, nz0);
        assert_eq!(m.m_center.to_bits(), base.m_center.to_bits());
        assert_eq!(m.r_center.to_bits(), base.r_center.to_bits());
        assert_eq!(m.l_center.to_bits(), base.l_center.to_bits());
        assert_eq!(m.v_center.to_bits(), base.v_center.to_bits());
    }

    // 2. Preserve the clock, model_number, dt_next, cumulative_energy_error;
    //    check remove_center_adjust_l_center = false vs true. `time` is the
    //    clock: `finish_load_model` derives `star_age = time/secyer` from it
    //    (`do_report`, `star/private/report.f90:215-223`).
    let k_cut = nz0 / 2;
    let mut m_keep_l = base.clone();
    m_keep_l.time_sec = 1.25e6 * SECYER;
    m_keep_l.star_age = 1.25e6;
    m_keep_l.model_number = 42;
    m_keep_l.dt_next = 3.5e4;
    m_keep_l.aux.cumulative_energy_error = -9.5e38;
    m_keep_l.l_center = 1.23e31;
    m_keep_l.ye_start = m_keep_l.ye.clone();
    m_keep_l.eps_nuc_start = m_keep_l.eps_nuc.clone();
    m_keep_l.lum_by_category_start =
        vec![[0.0; spyres_chem::NUM_CATEGORIES]; nz0];
    m_keep_l.override_job_with("test:remove_center", "test setup", |__cfg| {
        __cfg.remove_center_adjust_l_center = false;
    }).unwrap();
    let want_mass_center = m_keep_l.m[k_cut];
    let want_radius_center = m_keep_l.r[k_cut];

    do_remove_center(&mut m_keep_l, k_cut, &mut extras)
        .expect("cut with adjust_l_center = false");
    assert_eq!(m_keep_l.nz, k_cut);
    assert_eq!(m_keep_l.generations, 1);
    assert_eq!(m_keep_l.time_sec.to_bits(), (1.25e6 * SECYER).to_bits());
    assert_eq!(
        m_keep_l.star_age.to_bits(),
        (1.25e6 * SECYER / SECYER).to_bits()
    );
    assert_eq!(m_keep_l.model_number, 42);
    assert_eq!(m_keep_l.dt_next.to_bits(), 3.5e4_f64.to_bits());
    assert_eq!(
        m_keep_l.aux.cumulative_energy_error.to_bits(),
        (-9.5e38_f64).to_bits()
    );
    assert_eq!(m_keep_l.m_center.to_bits(), want_mass_center.to_bits());
    assert_eq!(m_keep_l.r_center.to_bits(), want_radius_center.to_bits());
    assert_eq!(m_keep_l.l_center.to_bits(), 1.23e31_f64.to_bits());
    assert_eq!(m_keep_l.v_center.to_bits(), 0.0_f64.to_bits());
    assert_eq!(m_keep_l.ye_start.len(), k_cut);
    assert_eq!(m_keep_l.eps_nuc_start.len(), k_cut);
    assert_eq!(m_keep_l.lum_by_category_start.len(), k_cut);
    assert_eq!(m_keep_l.lnd_start.len(), k_cut);
    assert_eq!(
        m_keep_l.lnd_start[k_cut - 1].to_bits(),
        m_keep_l.lnd[k_cut - 1].to_bits()
    );

    let mut m_adj_l = base;
    m_adj_l.l_center = 1.23e31;
    m_adj_l.override_job_with("test:remove_center", "test setup", |__cfg| {
        __cfg.remove_center_adjust_l_center = true;
    }).unwrap();
    let want_lum_center = m_adj_l.lum[k_cut];
    do_remove_center(&mut m_adj_l, k_cut, &mut extras)
        .expect("cut with adjust_l_center = true");
    assert_eq!(m_adj_l.l_center.to_bits(), want_lum_center.to_bits());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_do_remove_center_velocity_bcs_entropy_units_and_errors() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let nz0 = base.nz;
    let k_cut = nz0 / 2;

    // Velocity BC toggles for u_flag and v_flag + non-finite guard.
    let mut m_u = base.clone();
    m_u.override_controls_with("test:remove_center", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m_u.u = vec![0.0; nz0];
    m_u.u[k_cut] = -4.2e7;
    m_u.override_job_with("test:remove_center", "test setup", |__cfg| {
        __cfg.remove_center_set_zero_v_center = false;
    }).unwrap();
    do_remove_center(&mut m_u, k_cut, &mut extras)
        .expect("u_flag boundary copy");
    assert_eq!(m_u.v_center.to_bits(), (-4.2e7_f64).to_bits());

    let mut m_u_zero = base.clone();
    m_u_zero.override_controls_with("test:remove_center", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m_u_zero.u = vec![0.0; nz0];
    m_u_zero.u[k_cut] = -4.2e7;
    m_u_zero.override_job_with("test:remove_center", "test setup", |__cfg| {
        __cfg.remove_center_set_zero_v_center = true;
    }).unwrap();
    do_remove_center(&mut m_u_zero, k_cut, &mut extras)
        .expect("u_flag set_zero_v_center override");
    assert_eq!(m_u_zero.v_center.to_bits(), 0.0_f64.to_bits());

    let mut m_v = base.clone();
    m_v.override_controls_with("test:remove_center", "test setup", |__cfg| {
        __cfg.v_flag = true;
    }).unwrap();
    m_v.v = vec![0.0; nz0];
    m_v.v[k_cut] = 1.5e6;
    m_v.override_job_with("test:remove_center", "test setup", |__cfg| {
        __cfg.remove_center_set_zero_v_center = false;
    }).unwrap();
    do_remove_center(&mut m_v, k_cut, &mut extras)
        .expect("v_flag boundary copy");
    assert_eq!(m_v.v_center.to_bits(), 1.5e6_f64.to_bits());

    let mut m_bad_u = base.clone();
    m_bad_u.override_controls_with("test:remove_center", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m_bad_u.u = vec![0.0; nz0];
    m_bad_u.u[k_cut] = f64::NAN;
    m_bad_u.override_job_with("test:remove_center", "test setup", |__cfg| {
        __cfg.remove_center_set_zero_v_center = true;
    }).unwrap();
    let err = do_remove_center(&mut m_bad_u, k_cut, &mut extras)
        .expect_err("non-finite u(k) must fail before set_zero_v_center");
    assert!(matches!(err, StarError::InvalidInput(_)));

    // 4. Entropy cut uses exp(ln_s) / (AVO * KERG) in k_B/baryon, ignoring
    //    raw CGS model.entropy, and errors when no zone matches.
    let mut m_ent = base.clone();
    m_ent.entropy.fill(9.99e99);
    let target_k = k_cut;
    let s_kb_target = exp(m_ent.ln_s[target_k]) / (AVO * KERG);
    let s_kb_prev = exp(m_ent.ln_s[target_k - 1]) / (AVO * KERG);
    assert!(
        s_kb_prev > s_kb_target,
        "expected outward entropy to exceed cut point: {s_kb_prev} vs {s_kb_target}"
    );
    do_remove_center_by_entropy(&mut m_ent, s_kb_target, &mut extras)
        .expect("entropy cut finds first zone <= s_kb_target");
    assert_eq!(m_ent.nz, target_k);

    let mut m_nomatch = base.clone();
    let err = do_remove_center_by_entropy(&mut m_nomatch, -1.0, &mut extras)
        .expect_err("no zone matches negative entropy cut");
    assert!(matches!(err, StarError::InvalidInput(_)));

    // Upstream rejects only `q < 0d0 .or. q > 1d0` and records the retry
    // message (`star/private/remove_shells.f90:625-630`).
    let mut m_bad_q = base.clone();
    for bad_q in [-0.1, 1.1] {
        m_bad_q.retry_message.clear();
        let err = do_remove_inner_fraction_q(&mut m_bad_q, bad_q, &mut extras)
            .expect_err("out-of-range q must fail");
        assert!(matches!(err, StarError::InvalidInput(_)));
        assert_eq!(
            m_bad_q.retry_message,
            "error in remove center: invalid location q"
        );
        assert_eq!(m_bad_q.nz, nz0);
    }

    // A `NaN` q passes that test, matches no cell, and reaches
    // `do_remove_center` with `k = nz + 1`, a no-op
    // (`star/private/remove_shells.f90:631-634, 654`).
    let mut m_nan_q = base;
    do_remove_inner_fraction_q(&mut m_nan_q, f64::NAN, &mut extras)
        .expect("NaN q is a no-op upstream");
    assert_eq!(m_nan_q.nz, nz0);
    assert_eq!(m_nan_q.retry_message, "");
}

#[test]
fn test_do_remove_center_by_temperature_cuts_and_errors() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let nz0 = base.nz;
    let target_k = nz0 / 2;
    let t_cut = base.t[target_k];
    assert!(
        base.t[target_k - 1] < t_cut,
        "expected outward T to be below interior T(target_k)"
    );

    // Direct `do_remove_center_by_temperature` matches upstream
    // `remove_shells.f90:75-93`: cuts at first `t[k] >= temperature`, sets
    // `dq = dm / new_xmstar`, does not clamp `l_center` to 1.0, and refreshes
    // variables via `finish_load_model`.
    let mut m = base.clone();
    m.lum[target_k] = 0.25;
    m.override_job_with("test:remove_center", "test setup", |__cfg| {
        __cfg.remove_center_adjust_l_center = true;
    }).unwrap();
    do_remove_center_by_temperature(&mut m, t_cut, &mut extras)
        .expect("temperature cut succeeds");
    assert_eq!(m.nz, target_k);
    assert_eq!(m.m_center.to_bits(), base.m[target_k].to_bits());
    assert_eq!(m.r_center.to_bits(), base.r[target_k].to_bits());
    assert_eq!(m.l_center.to_bits(), 0.25_f64.to_bits());
    let expected_xmstar = base.m[0] - base.m[target_k];
    assert_eq!(m.xmstar.to_bits(), expected_xmstar.to_bits());
    assert!(
        m.teff.is_finite() && m.teff > 0.0,
        "finish_load_model must refresh Teff"
    );

    // `NaN` in scanned outer zone temperatures evaluates `T(k) >= temperature`
    // as false and continues (`star/private/remove_shells.f90:86-91`).
    let mut m_nan_outer = base.clone();
    m_nan_outer.t[0] = f64::NAN;
    m_nan_outer.t[target_k - 1] = f64::NAN;
    do_remove_center_by_temperature(&mut m_nan_outer, t_cut, &mut extras)
        .expect("NaN outer zones must be skipped until target_k");
    assert_eq!(m_nan_outer.nz, target_k);
    assert_eq!(m_nan_outer.m_center.to_bits(), base.m[target_k].to_bits());

    // If every remaining hot zone is `NaN`, no zone qualifies (`ierr = -1`).
    let mut m_all_nan_hot = base.clone();
    for t_val in &mut m_all_nan_hot.t[target_k..] {
        *t_val = f64::NAN;
    }
    let err_nan_hot =
        do_remove_center_by_temperature(&mut m_all_nan_hot, t_cut, &mut extras)
            .expect_err("all-NaN hot interior must error with ierr = -1");
    assert!(matches!(err_nan_hot, StarError::InvalidInput(_)));

    // No zone reaching `temperature` returns an explicit error (`ierr = -1`).
    let mut m_hot = base;
    let too_hot = m_hot.t[nz0 - 1] * 2.0;
    let err = do_remove_center_by_temperature(&mut m_hot, too_hot, &mut extras)
        .expect_err("no zone >= too_hot must error");
    assert!(matches!(err, StarError::InvalidInput(_)));

    // The cut value is not checked upstream: `NaN` matches no zone
    // (`ierr = -1`), and `-inf` matches the surface cell, whose `q = 1`
    // reaches `do_remove_center` with `k = 1`, a no-op
    // (`star/private/remove_shells.f90:86-92, 654`).
    let err_nan =
        do_remove_center_by_temperature(&mut m_hot, f64::NAN, &mut extras)
            .expect_err("NaN temperature matches no zone");
    assert!(matches!(err_nan, StarError::InvalidInput(_)));
    do_remove_center_by_temperature(&mut m_hot, f64::NEG_INFINITY, &mut extras)
        .expect("-inf temperature cuts at the surface cell, a no-op");
    assert_eq!(m_hot.nz, nz0);
}

#[test]
fn test_init_applies_and_zero_skips_remove_initial_center_by_temperature() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let nz0 = base.nz;
    let target_k = nz0 / 2;
    let t_cut = base.t[target_k];
    let mut direct = base.clone();
    do_remove_center_by_temperature(&mut direct, t_cut, &mut extras)
        .expect("direct cut succeeds");

    let tmp = TempCaseGuard::new("temp_cut_init");
    let inlist = tmp.root.join("inlist");
    fs::write(
        &inlist,
        format!(
            "&star_job\n\
               create_pre_main_sequence_model = .false.\n\
               remove_initial_center_by_temperature = {t_cut:.16e}\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
             /\n\
             &kap\n\
               zbase = 0.02d0\n\
             /\n"
        ),
    )
    .expect("write test inlist");
    let bundle = InlistBundle::from_file(&inlist).expect("strict parse");

    let mut extras_init = DefaultStarExtras;
    let m_init =
        init_or_update_model_from_bundle(&bundle, None, &mut extras_init)
            .expect("init excises core by temperature");
    assert_eq!(m_init.nz, target_k);
    assert_eq!(m_init.m_center.to_bits(), direct.m_center.to_bits());
    assert_eq!(m_init.r_center.to_bits(), direct.r_center.to_bits());
    assert_eq!(m_init.xmstar.to_bits(), direct.xmstar.to_bits());
    assert_eq!(m_init.dq.len(), target_k);
    for (k, (&got, &want)) in m_init.dq.iter().zip(&direct.dq).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "init dq[{k}] must match direct do_remove_center_by_temperature"
        );
    }
    let dq_sum: f64 = m_init.dq.iter().sum();
    let max_sum_err =
        f64::from(u32::try_from(target_k).expect("target_k fits u32"))
            * f64::EPSILON;
    assert!(
        (dq_sum - 1.0).abs() <= max_sum_err,
        "normalized dq_sum={dq_sum}"
    );

    // Zero threshold leaves `nz` untouched on an existing model.
    let inlist_zero = tmp.root.join("inlist_zero");
    fs::write(
        &inlist_zero,
        "&star_job\n\
           create_pre_main_sequence_model = .false.\n\
           remove_initial_center_by_temperature = 0.0d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0d0\n\
         /\n\
         &kap\n\
           zbase = 0.02d0\n\
         /\n",
    )
    .expect("write zero test inlist");
    let bundle_zero =
        InlistBundle::from_file(&inlist_zero).expect("strict parse zero");
    let mut m_keep_in = base;
    m_keep_in.restore_controls_snapshot("stage_1", "test_setup", None, Some(bundle_zero.job.clone()), None, None);
    m_keep_in.restore_controls_snapshot("stage_1", "test_setup", Some(bundle_zero.controls.clone()), None, None, None);
    let m_kept = init_or_update_model_from_bundle(
        &bundle_zero,
        Some(m_keep_in),
        &mut extras_init,
    )
    .expect("zero remove_initial_center_by_temperature is a no-op");
    assert_eq!(m_kept.nz, nz0);
}

#[test]
fn test_remove_center_init_allows_load_saved_model_and_relax_core() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let nz0 = base.nz;
    let target_k = nz0 / 2;
    let t_cut = base.t[target_k];

    // 1. `load_saved_model` -> `finish_load_model` populates mesh and T/lnS and
    //    succeeds with `remove_initial_center_by_temperature` without needing a
    //    re-sync fallback.
    let tmp = TempCaseGuard::new("load_and_relax_core");
    let mod_path = tmp.root.join("saved.mod");
    let mod_txt = write_mod_string(&base).expect("write saved.mod");
    fs::write(&mod_path, mod_txt).expect("save mod file");
    let inlist_load = tmp.root.join("inlist_load");
    fs::write(
        &inlist_load,
        format!(
            "&star_job\n\
               load_saved_model = .true.\n\
               load_model_filename = 'saved.mod'\n\
               remove_initial_center_by_temperature = {t_cut:.16e}\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
             /\n\
             &kap\n\
               zbase = 0.02d0\n\
             /\n"
        ),
    )
    .expect("write load inlist");
    let bundle_load =
        InlistBundle::from_file(&inlist_load).expect("parse load inlist");
    let m_loaded =
        init_or_update_model_from_bundle(&bundle_load, None, &mut extras)
            .expect("load_saved_model + remove_initial_center_by_temperature");
    assert_eq!(m_loaded.nz, target_k);
    assert_eq!(m_loaded.m_center.to_bits(), base.m[target_k].to_bits());

    // 2. `relax_core` sets `need_to_setvars = true` (`relax.f90:4141`) yet leaves
    //    `m`/`dm`/`q`/`t` valid, so `remove_initial_center_by_temperature`
    //    immediately after `relax_core` succeeds cleanly.
    let mut seed_core = base;
    do_remove_inner_fraction_q(&mut seed_core, 0.9, &mut extras)
        .expect("seed inner core boundary");
    let core_nz = seed_core.nz;
    let new_core_msun = (seed_core.m_center / M_SUN) * 1.001;
    let core_rho = seed_core.rho[core_nz - 1];
    let core_eps = seed_core.eps_nuc[core_nz - 1].max(1.0);
    let t_cut_core = seed_core.t[core_nz / 2];
    let core_mod_path = tmp.root.join("core_seed.mod");
    fs::write(
        &core_mod_path,
        write_mod_string(&seed_core).expect("write core seed mod"),
    )
    .expect("save core_seed.mod");
    let inlist_relax = tmp.root.join("inlist_relax");
    fs::write(
        &inlist_relax,
        format!(
            "&star_job\n\
               load_saved_model = .true.\n\
               load_model_filename = 'core_seed.mod'\n\
               relax_core = .true.\n\
               new_core_mass = {new_core_msun:.16e}\n\
               dlg_core_mass_per_step = 0.05d0\n\
               relax_core_years_for_dt = 1.0d-4\n\
               core_avg_rho = {core_rho:.16e}\n\
               core_avg_eps = {core_eps:.16e}\n\
               remove_initial_center_by_temperature = {t_cut_core:.16e}\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
             /\n\
             &kap\n\
               zbase = 0.02d0\n\
             /\n"
        ),
    )
    .expect("write relax_core inlist");
    let bundle_relax =
        InlistBundle::from_file(&inlist_relax).expect("parse relax inlist");
    let m_relaxed =
        init_or_update_model_from_bundle(&bundle_relax, None, &mut extras)
            .expect("relax_core + remove_initial_center_by_temperature");
    assert_eq!(m_relaxed.nz, core_nz / 2);
}

/// `do_remove_center` (`star/job/run_star_support.f90:3014-3244`) reads the
/// `remove_*center*` controls in upstream order: a `load_saved_model` run
/// with `remove_initial_center_by_mass_fraction_q` (`:3208-3216`) and then
/// `remove_initial_center_at_cell_k` (`:3310-3316`) cuts at the first cell
/// with `q <= 0.5`, then at cell `k` of the cut model, as two
/// `do_remove_inner_fraction_q` calls would.
#[test]
fn remove_initial_center_by_q_then_at_cell_k_cut_in_upstream_order() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let tmp = TempCaseGuard::new("q_then_cell_k");
    let mod_path = tmp.root.join("saved.mod");
    fs::write(&mod_path, write_mod_string(&base).expect("write saved.mod"))
        .expect("save mod file");

    // Expected model: the same two cuts applied directly.
    let mut expect = {
        let inlist = tmp.root.join("inlist_plain");
        fs::write(
            &inlist,
            "&star_job\n\
               load_saved_model = .true.\n\
               load_model_filename = 'saved.mod'\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
             /\n\
             &kap\n\
               zbase = 0.02d0\n\
             /\n",
        )
        .expect("write plain inlist");
        let bundle = InlistBundle::from_file(&inlist).expect("parse plain");
        init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect("plain load")
    };
    do_remove_inner_fraction_q(&mut expect, 0.5, &mut extras).expect("q cut");
    let k_cell = expect.nz / 2;
    let q_cell = expect.q[k_cell - 1];
    do_remove_inner_fraction_q(&mut expect, q_cell, &mut extras)
        .expect("cell cut");

    let inlist = tmp.root.join("inlist_cut");
    fs::write(
        &inlist,
        format!(
            "&star_job\n\
               load_saved_model = .true.\n\
               load_model_filename = 'saved.mod'\n\
               remove_initial_center_by_mass_fraction_q = 0.5d0\n\
               remove_initial_center_at_cell_k = {k_cell}\n\
             /\n\
             &controls\n\
               initial_mass = 1.0d0\n\
             /\n\
             &kap\n\
               zbase = 0.02d0\n\
             /\n"
        ),
    )
    .expect("write cut inlist");
    let bundle = InlistBundle::from_file(&inlist).expect("parse cut inlist");
    assert_eq!(bundle.validation_report.unsupported_controls.len(), 0);
    let got = init_or_update_model_from_bundle(&bundle, None, &mut extras)
        .expect("remove_initial_center_by_mass_fraction_q + at_cell_k");
    assert_eq!(got.nz, expect.nz);
    assert_eq!(got.m_center.to_bits(), expect.m_center.to_bits());
    assert_eq!(got.r_center.to_bits(), expect.r_center.to_bits());
}

/// `do_remove_initial_surface` (`star/job/run_star_support.f90:3384-3392`)
/// reads `remove_initial_surface_by_mass_fraction_q`: a `load_saved_model`
/// run with it set to `0.9` matches `do_remove_surface_by_q(0.9)` applied to
/// the loaded model (nz and outer mass bit-equal).
#[test]
fn remove_initial_surface_by_mass_fraction_q_matches_direct_cut() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let tmp = TempCaseGuard::new("surface_q");
    fs::write(
        tmp.root.join("saved.mod"),
        write_mod_string(&base).expect("write saved.mod"),
    )
    .expect("save mod file");
    let load = |extra: &str, name: &str| {
        let inlist = tmp.root.join(name);
        fs::write(
            &inlist,
            format!(
                "&star_job\n\
                   load_saved_model = .true.\n\
                   load_model_filename = 'saved.mod'\n\
                   {extra}\n\
                 /\n\
                 &controls\n\
                   initial_mass = 1.0d0\n\
                 /\n\
                 &kap\n\
                   zbase = 0.02d0\n\
                 /\n"
            ),
        )
        .expect("write inlist");
        InlistBundle::from_file(&inlist).expect("parse inlist")
    };
    let plain = load("", "inlist_plain");
    let mut expect =
        init_or_update_model_from_bundle(&plain, None, &mut extras)
            .expect("plain load");
    spyres_star::init::remove_shells_extra::do_remove_surface_by_q(
        &mut expect,
        0.9,
        Some(&plain.case_dir),
        &mut extras,
    )
    .expect("direct surface cut");

    let cut = load(
        "remove_initial_surface_by_mass_fraction_q = 0.9d0",
        "inlist_cut",
    );
    assert_eq!(cut.validation_report.unsupported_controls.len(), 0);
    let got = init_or_update_model_from_bundle(&cut, None, &mut extras)
        .expect("remove_initial_surface_by_mass_fraction_q");
    assert_eq!(got.nz, expect.nz);
    assert_eq!(got.m[0].to_bits(), expect.m[0].to_bits());
}

/// A positive `remove_initial_surface_by_v_surf_*` is read, then errors at
/// its `write(*, 2)` line (`star/job/run_star_support.f90:3423-3446`), where
/// upstream hands a real to the `i12` edit descriptor (#1697).
#[test]
fn remove_initial_surface_by_v_surf_controls_error_at_upstream_write() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let tmp = TempCaseGuard::new("surface_v_surf");
    fs::write(
        tmp.root.join("saved.mod"),
        write_mod_string(&base).expect("write saved.mod"),
    )
    .expect("save mod file");
    for key in [
        "remove_initial_surface_by_v_surf_km_s",
        "remove_initial_surface_by_v_surf_div_cs",
        "remove_initial_surface_by_v_surf_div_v_escape",
    ] {
        let inlist = tmp.root.join(format!("inlist_{key}"));
        fs::write(
            &inlist,
            format!(
                "&star_job\n\
                   load_saved_model = .true.\n\
                   load_model_filename = 'saved.mod'\n\
                   {key} = 1d0\n\
                 /\n\
                 &controls\n\
                   initial_mass = 1.0d0\n\
                 /\n\
                 &kap\n\
                   zbase = 0.02d0\n\
                 /\n"
            ),
        )
        .expect("write inlist");
        let bundle = InlistBundle::from_file(&inlist).expect("parse inlist");
        assert_eq!(bundle.validation_report.unsupported_controls.len(), 0);
        let err = init_or_update_model_from_bundle(&bundle, None, &mut extras)
            .expect_err("format 2 with a real item");
        let msg = err.to_string();
        assert!(msg.contains(key) && msg.contains("#1697"), "{msg}");
    }
}

/// `mix_section`, `set_abundance` and `replace_element` run in upstream
/// order (`star/job/run_star_support.f90:2261-2355`) on the loaded model,
/// matching the `adjust_xyz` routines called directly; an unknown
/// `chem_name` is an error (`nuclide_not_found`, #169).
#[test]
fn job_composition_edits_match_direct_adjust_xyz_calls() {
    use spyres_star::init::adjust_xyz_extra::{
        do_replace, do_set_abundance, do_uniform_mix_section,
    };
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let tmp = TempCaseGuard::new("job_xyz");
    fs::write(
        tmp.root.join("saved.mod"),
        write_mod_string(&base).expect("write saved.mod"),
    )
    .expect("save mod file");
    let load = |extra: &str, name: &str| {
        let inlist = tmp.root.join(name);
        fs::write(
            &inlist,
            format!(
                "&star_job\n\
                   load_saved_model = .true.\n\
                   load_model_filename = 'saved.mod'\n\
                   {extra}\n\
                 /\n\
                 &controls\n\
                   initial_mass = 1.0d0\n\
                 /\n\
                 &kap\n\
                   zbase = 0.02d0\n\
                 /\n"
            ),
        )
        .expect("write inlist");
        InlistBundle::from_file(&inlist).expect("parse inlist")
    };
    let plain = load("", "inlist_plain");
    let mut expect =
        init_or_update_model_from_bundle(&plain, None, &mut extras)
            .expect("plain load");
    let he3 = expect.chem_id[expect.iso_names.iter().position(|n| n == "he3").expect("he3")];
    let he4 = expect.chem_id[expect.iso_names.iter().position(|n| n == "he4").expect("he4")];
    do_uniform_mix_section(&mut expect, 1, 10).expect("mix");
    do_set_abundance(&mut expect, he4, 0.5, 2, 5).expect("set");
    let nz = expect.nz;
    do_replace(&mut expect, he3, he4, 1, nz).expect("replace");

    let edits = "mix_initial_section = .true.\n\
                 mix_section_nzlo = -3\n\
                 mix_section_nzhi = 10\n\
                 set_initial_abundance = .true.\n\
                 chem_name = 'he4'\n\
                 new_frac = 0.5d0\n\
                 set_abundance_nzlo = 2\n\
                 set_abundance_nzhi = 5\n\
                 replace_initial_element = .true.\n\
                 chem_name1 = 'he3'\n\
                 chem_name2 = 'he4'";
    let job = load(edits, "inlist_edits");
    assert_eq!(job.validation_report.unsupported_controls.len(), 0);
    let got = init_or_update_model_from_bundle(&job, None, &mut extras)
        .expect("job composition edits");
    assert_eq!(got.xa.len(), expect.xa.len());
    for (a, b) in got.xa.iter().zip(&expect.xa) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let bad = load(
        "set_initial_abundance = .true.\n chem_name = 'xx99'",
        "inlist_bad",
    );
    let err = init_or_update_model_from_bundle(&bad, None, &mut extras)
        .expect_err("unknown chem_name");
    assert!(err.to_string().contains("#169"), "{err}");
}

/// The relax actions of `do_star_job_controls_after`
/// (`star/job/run_star_support.f90:2435-2584`) are read and reach their
/// drivers: a relax already at its target returns at once, and an invalid
/// multiplier is the driver's error (`star/private/relax.f90:2906-2915`).
#[test]
fn job_relax_actions_reach_their_drivers() {
    let mut extras = DefaultStarExtras;
    let base = default_zams();
    let tmp = TempCaseGuard::new("job_relax");
    fs::write(
        tmp.root.join("saved.mod"),
        write_mod_string(&base).expect("write saved.mod"),
    )
    .expect("save mod file");
    let load = |extra: &str, name: &str| {
        let inlist = tmp.root.join(name);
        fs::write(
            &inlist,
            format!(
                "&star_job\n\
                   load_saved_model = .true.\n\
                   load_model_filename = 'saved.mod'\n\
                   {extra}\n\
                 /\n\
                 &controls\n\
                   initial_mass = 1.0d0\n\
                 /\n\
                 &kap\n\
                   zbase = 0.02d0\n\
                 /\n"
            ),
        )
        .expect("write inlist");
        InlistBundle::from_file(&inlist).expect("parse inlist")
    };
    let at_target = load(
        "relax_initial_dxdt_nuc_factor = .true.\n\
         new_dxdt_nuc_factor = 1d0\n\
         dxdt_nuc_factor_multiplier = 2d0\n\
         relax_initial_mass_change = .true.\n\
         relax_mass_change_init_mdot = 1d-7\n\
         relax_mass_change_final_mdot = 1d-7\n\
         relax_initial_opacity_factor = .true.\n\
         relax_to_this_opacity_factor = 1d0",
        "inlist_at_target",
    );
    assert_eq!(at_target.validation_report.unsupported_controls.len(), 0);
    let m = init_or_update_model_from_bundle(&at_target, None, &mut extras)
        .expect("relaxes at their targets");
    assert_eq!(m.controls.dxdt_nuc_factor, 1.0);
    // Already at the target: no evolve, `force_opacity_factor` stays 0
    // (`star/private/relax.f90:1526-1530`).
    assert_eq!(m.controls.opacity_factor, 1.0);
    assert_eq!(m.aux.step_hist.force_opacity_factor, 0.0);

    let bad = load(
        "relax_initial_eps_nuc_factor = .true.\n\
         new_eps_nuc_factor = 2d0\n\
         eps_nuc_factor_multiplier = 1d0",
        "inlist_bad_multiplier",
    );
    let err = init_or_update_model_from_bundle(&bad, None, &mut extras)
        .expect_err("multiplier 1");
    assert!(err.to_string().contains("per_step_multiplier"), "{err}");
}
