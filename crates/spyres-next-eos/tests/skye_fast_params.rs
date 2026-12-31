// SPDX-License-Identifier: GPL-3.0-or-later
//! Fast-path support for non-default `Skye` blend/selection thresholds and
//! `log_rho1_pc_limit` without falling back to the frozen unsmoothed
//! `min(dF_liq, dF_sol)` path (`crates/spyres-next-eos/src/fast.rs`).

#![allow(clippy::float_cmp)]

use spyres_chem::composition::get_composition_info_from_props;
use spyres_chem::{NuclideCatalog, SpeciesProps};
use spyres_eos::{
    eos_dt_get_from_weights_with_tables, try_get_skye_alfa_simple, CmsTableSet,
    EosConfig, EosDtTableSet, HelmTable, I_CHI_RHO, I_CHI_T, I_CP, I_FRAC_PC,
    I_FRAC_SKYE, I_GAMMA1, I_GRAD_AD, I_LN_E, I_LN_PGAS, I_LN_S, I_PHASE,
};
use spyres_next_eos::skye::skye_mean_coupling;
use spyres_next_eos::{FastEos, Route, SkyePhaseMode};

const LN10: f64 = spyres_const::LN10;

fn ids(names: &[&str]) -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    names
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect()
}

fn frozen_eval(
    chem_id: &[usize],
    xa: &[f64],
    log_rho: f64,
    log_t: f64,
    cfg: &EosConfig,
) -> spyres_eos::EosEvalOutput {
    let cat = NuclideCatalog::builtin_ref();
    let props = SpeciesProps::from_catalog(cat, chem_id).expect("props");
    let comp = get_composition_info_from_props(&props, xa, true);
    let ht = HelmTable::builtin().expect("helm");
    let dt = EosDtTableSet::builtin();
    let cms = CmsTableSet::builtin();
    let ln_rho = log_rho * LN10;
    let ln_t = log_t * LN10;
    // Apply the engine's linear ion offset only outside this helper when
    // testing Standard mode; disable ion offsets here to compare directly.
    let mut cfg_no_off = *cfg;
    cfg_no_off.skye.skye_use_ion_offsets = false;
    eos_dt_get_from_weights_with_tables(
        ht,
        dt,
        cms,
        comp.xh,
        comp.xz,
        ln_rho.exp(),
        ln_rho / LN10,
        ln_t.exp(),
        ln_t / LN10,
        comp.abar,
        comp.zbar,
        xa,
        &props.z_int,
        &props.z,
        &props.w,
        &props.a,
        &cfg_no_off,
    )
    .expect("frozen eos")
}

#[test]
fn hydrogen_envelope_shell_200pt_scan_is_smooth_and_monotonic() {
    let chem_id = ids(&["h1", "he4", "c12"]);
    let xa = [0.7187, 0.2608, 0.0205];
    let rho = 5.445_375e4_f64;
    let ln_rho = rho.ln();
    let mut cfg = EosConfig::default();
    cfg.skye.use_simple_skye_blends = true;
    cfg.skye.log_rho_min_for_any_skye = 4.9;
    cfg.skye.log_rho_min_for_all_skye = 5.0;

    let eos = FastEos::with_config(chem_id, cfg).expect("fast EOS");
    assert!(eos.shortcuts_active());
    assert!(!eos.smooth_blur_bypassed());
    assert_eq!(eos.fast_eos_off_reason(), None);

    let n = 200_usize;
    let lt_lo = 7.70_f64;
    let lt_hi = 7.85_f64;
    let e_target = 2.317_899e16_f64;
    let mut prev_e = f64::NEG_INFINITY;
    let mut max_rel_step = 0.0_f64;
    let mut bracket = None;

    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let log_t = lt_lo + (lt_hi - lt_lo) * (i as f64 / (n - 1) as f64);
        let ln_t = log_t * LN10;
        let z = eos.eval_zone(ln_rho, ln_t, &xa, i).expect("eval_zone");
        assert_eq!(z.route, Route::Skye, "i={i} logT={log_t:.5}");
        assert_eq!(z.res[I_PHASE], 0.0, "i={i} logT={log_t:.5} must be liquid");
        let e = z.res[I_LN_E].exp();
        assert!(z.d_dln_t[I_LN_E] > 0.0, "i={i} de/dlnT <= 0");
        if i > 0 {
            assert!(
                e > prev_e,
                "non-monotonic e(T) at i={i} logT={log_t:.5}: {prev_e} -> {e}"
            );
            let rel_step = (e - prev_e) / prev_e;
            if rel_step > max_rel_step {
                max_rel_step = rel_step;
            }
            if prev_e <= e_target && e_target <= e {
                bracket = Some((i, log_t, prev_e, e));
            }
        }
        prev_e = e;
    }

    assert!(
        max_rel_step < 5.0e-3,
        "unexpected discontinuity in 200-pt scan: max_rel_step={max_rel_step:.4e}"
    );
    assert!(
        bracket.is_some(),
        "e_target={e_target:.6e} was not smoothly bracketed in [{lt_lo}, {lt_hi}]"
    );
}

#[test]
fn simple_skye_blend_and_rho_thresholds_are_honoured() {
    let chem_id = ids(&["h1", "he4", "c12", "o16"]);
    let xa = [0.70, 0.25, 0.02, 0.03];
    let mut cfg = EosConfig::default();
    cfg.skye.use_simple_skye_blends = true;
    cfg.skye.log_rho_min_for_any_skye = 4.9;
    cfg.skye.log_rho_min_for_all_skye = 5.0;

    let eos_simple =
        FastEos::with_config(chem_id.clone(), cfg).expect("simple");
    let eos_poly = FastEos::new(chem_id).expect("polygon");
    assert!(eos_simple.shortcuts_active());
    assert!(!eos_simple.smooth_blur_bypassed());

    // Inside rectangular ramp (logRho = 4.95 -> alfa = 0.5), where the
    // default 8-vertex polygon gives pure Skye (alfa = 0.0).
    let (log_rho, log_t) = (4.95, 7.0);
    let (want_alfa, _, _) =
        try_get_skye_alfa_simple(&cfg.skye, log_rho, log_t).expect("alfa");
    assert!((want_alfa - 0.5).abs() < 1.0e-12);

    let zs = eos_simple
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("simple eval");
    let zp = eos_poly
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("poly eval");
    assert_eq!(zs.route, Route::SkyeBlend);
    assert!((zs.res[I_FRAC_SKYE] - (1.0 - want_alfa)).abs() < 1.0e-12);
    assert!((zp.res[I_FRAC_SKYE] - 1.0).abs() < 1.0e-12);
    assert!((zs.res[I_LN_E] - zp.res[I_LN_E]).abs() > 1.0e-4);

    // Below logRho_min_for_any_skye and logT_min_for_any_skye: zero Skye.
    let zlo = eos_simple
        .eval_zone(4.5 * LN10, 7.0 * LN10, &xa, 0)
        .expect("below both");
    assert_eq!(zlo.route, Route::Table);
    assert_eq!(zlo.res[I_FRAC_SKYE], 0.0);
    assert!(eos_simple
        .eval_dt_exact(4.5, 7.0, 0.70, 0.05)
        .expect("dt_exact")
        .is_some());

    // Above logT_min_for_all_skye even when logRho < 4.9: pure Skye.
    let zhi = eos_simple
        .eval_zone(4.5 * LN10, 7.5 * LN10, &xa, 0)
        .expect("above logT");
    assert_eq!(zhi.route, Route::Skye);
    assert_eq!(zhi.res[I_FRAC_SKYE], 1.0);
    assert!(eos_simple
        .eval_dt_exact(4.5, 7.5, 0.70, 0.05)
        .expect("dt_exact")
        .is_none());
}

#[test]
fn mass_fraction_limit_for_skye_is_honoured() {
    let chem_id = ids(&["he4", "fe56"]);
    let xa = [1.0 - 1.0e-8, 1.0e-8];
    let (log_rho, log_t) = (6.0, 7.0);

    let mut cfg_trace = EosConfig::default();
    cfg_trace.skye.skye_use_ion_offsets = false;
    cfg_trace.skye.mass_fraction_limit_for_skye = 1.0e-16;
    let mut cfg_def = cfg_trace;
    cfg_def.skye.mass_fraction_limit_for_skye = 1.0e-4;

    let fast_trace = FastEos::with_config(chem_id.clone(), cfg_trace)
        .expect("fast 1e-16")
        .with_phase_mode(SkyePhaseMode::Standard);
    let fast_def = FastEos::with_config(chem_id.clone(), cfg_def)
        .expect("fast 1e-4")
        .with_phase_mode(SkyePhaseMode::Standard);
    assert!(fast_trace.shortcuts_active());
    assert!(fast_def.shortcuts_active());

    let z_trace = fast_trace
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("trace");
    let z_def = fast_def
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("def");
    assert_eq!(z_trace.route, Route::Skye);
    assert_ne!(
        z_trace.res[I_LN_E].to_bits(),
        z_def.res[I_LN_E].to_bits(),
        "trace fe56=1e-8 must enter Skye when limit=1e-16"
    );

    let frozen_trace = frozen_eval(&chem_id, &xa, log_rho, log_t, &cfg_trace);
    for ch in [I_LN_PGAS, I_LN_E, I_LN_S, I_GRAD_AD, I_CP, I_GAMMA1] {
        let tol = 1.0e-12 * frozen_trace.res[ch].abs().max(1.0);
        assert!(
            (z_trace.res[ch] - frozen_trace.res[ch]).abs() <= tol,
            "ch {ch}: {} vs {}",
            z_trace.res[ch],
            frozen_trace.res[ch]
        );
    }
}

#[test]
fn log_rho1_pc_limit_is_honoured() {
    let chem_id = ids(&["h1", "he4", "c12", "o16"]);
    let xa = [0.70, 0.25, 0.02, 0.03];
    let (log_rho, log_t) = (2.95, 6.5);

    let mut cfg_31 = EosConfig {
        use_pc: true,
        use_skye: false,
        ..EosConfig::default()
    };
    cfg_31.pc.log_rho1_pc_limit = 3.1;
    let cfg_def = EosConfig {
        use_pc: true,
        use_skye: false,
        ..EosConfig::default()
    };

    let eos_31 = FastEos::with_config(chem_id.clone(), cfg_31).expect("3.1");
    let eos_def = FastEos::with_config(chem_id.clone(), cfg_def).expect("def");
    assert!(eos_31.shortcuts_active());
    assert!(!eos_31.smooth_blur_bypassed());

    let z_31 = eos_31
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("3.1 eval");
    let z_def = eos_def
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("def eval");
    assert_eq!(z_31.route, Route::Frozen);
    assert!(
        (z_31.res[I_FRAC_PC] - z_def.res[I_FRAC_PC]).abs() > 0.05,
        "I_FRAC_PC should change when log_rho1_pc_limit 2.999 -> 3.1: {} vs {}",
        z_31.res[I_FRAC_PC],
        z_def.res[I_FRAC_PC]
    );
    let frozen_31 = frozen_eval(&chem_id, &xa, log_rho, log_t, &cfg_31);
    assert_eq!(
        z_31.res[I_FRAC_PC].to_bits(),
        frozen_31.res[I_FRAC_PC].to_bits()
    );
    assert_eq!(z_31.res[I_LN_E].to_bits(), frozen_31.res[I_LN_E].to_bits());
}

#[test]
fn gamma_above_200_matches_frozen_within_1e_10() {
    let chem_id = ids(&["c12", "o16"]);
    let xa = [0.5, 0.5];
    let (log_rho, log_t) = (7.5, 6.0);
    let cat = NuclideCatalog::builtin_ref();
    let props = SpeciesProps::from_catalog(cat, &chem_id).expect("props");
    let comp = get_composition_info_from_props(&props, &xa, true);

    let mut cfg = EosConfig::default();
    cfg.skye.skye_use_ion_offsets = false;
    cfg.skye.use_simple_skye_blends = true;
    cfg.skye.log_rho_min_for_any_skye = 4.9;
    cfg.skye.log_rho_min_for_all_skye = 5.0;

    let gm = skye_mean_coupling(
        &cfg.skye,
        10.0_f64.powf(log_t),
        10.0_f64.powf(log_rho),
        comp.abar,
        comp.zbar,
        &xa,
        &props.z_int,
        &props.w,
        &props.a,
    )
    .expect("gamma_mix");
    assert!(gm > 200.0, "expected Gamma_mix > 200, got {gm}");

    let fast = FastEos::with_config(chem_id.clone(), cfg).expect("fast");
    assert!(fast.shortcuts_active());
    let z = fast
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("fast eval");
    let f = frozen_eval(&chem_id, &xa, log_rho, log_t, &cfg);
    assert_eq!(z.route, Route::Skye);
    for ch in [I_LN_PGAS, I_LN_E, I_LN_S] {
        let vz = z.res[ch].exp();
        let vf = f.res[ch].exp();
        let rel = (vz - vf).abs() / vf.abs();
        assert!(rel <= 1.0e-10, "ch {ch}: rel={rel:.3e} ({vz} vs {vf})");
    }
    for ch in [I_GRAD_AD, I_CP, I_GAMMA1, I_CHI_RHO, I_CHI_T] {
        let rel = (z.res[ch] - f.res[ch]).abs() / f.res[ch].abs().max(1.0e-30);
        assert!(
            rel <= 1.0e-10,
            "gm={gm:.3} phase_z={} phase_f={} ch {ch}: rel={rel:.3e} ({} vs {})",
            z.res[I_PHASE],
            f.res[I_PHASE],
            z.res[ch],
            f.res[ch]
        );
    }
}

#[test]
fn carbon_kh_all_tables_off_is_not_smooth_blur_bypassed_and_matches_frozen() {
    let chem_id = ids(&["c12", "o16"]);
    let xa = [0.5, 0.5];
    let cfg = EosConfig {
        use_free_eos: false,
        use_opal_scvh: false,
        use_skye: false,
        ..EosConfig::default()
    };
    let fast = FastEos::with_config(chem_id.clone(), cfg).expect("fast");
    assert!(!fast.shortcuts_active());
    assert!(!fast.smooth_blur_bypassed());
    assert!(fast.fast_eos_off_reason().is_some());

    let (log_rho, log_t) = (5.0, 8.0);
    let z = fast
        .eval_zone(log_rho * LN10, log_t * LN10, &xa, 0)
        .expect("eval");
    let f = frozen_eval(&chem_id, &xa, log_rho, log_t, &cfg);
    assert_eq!(z.route, Route::Frozen);
    assert_eq!(z.res[I_LN_E].to_bits(), f.res[I_LN_E].to_bits());
    assert_eq!(z.res[I_LN_PGAS].to_bits(), f.res[I_LN_PGAS].to_bits());
}
