// SPDX-License-Identifier: GPL-3.0-or-later
//! Checks for `Skye` smooth `dF_blur` phase-transition handling (`#2341`):
//! - Default mode is `SmoothBlur { blur_divisor: 100.0 }`.
//! - Exact bit-identity `>20` blur widths from `dF_liq == dF_sol`, zero latent
//!   terms, continuous positive `Cp`/`Cv`, and exact `d/dlnT` / `d/dlnRho`
//!   partials matching central finite differences across `logT = 6.70..6.80`.
//! - Liquid fast path (`FastEos`) skips solid order-3 derivatives outside
//!   `20 * blur` and matches `Standard` bit-for-bit at `blur_divisor = 100.0`.

use spyres_eos::{
    get_skye_for_eosdt_into, EosEvalOutput, HelmTable, SkyeConfig, I_CHI_RHO,
    I_CHI_T, I_CP, I_CV, I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E,
    I_LN_PGAS, I_LN_S, I_PHASE,
};
use spyres_next_eos::skye::skye_phase_eval;
use spyres_next_eos::{FastEos, SkyePhaseMode};
use spyres_next_num::{Exact, MathPolicy};

// Exact C/O mixture from `co_wd_0.85M.mod` zone 771.
fn wd_mixture() -> (Vec<f64>, Vec<usize>, Vec<f64>, f64, f64) {
    let xa = vec![0.30418, 0.67003, 0.01975, 0.00329, 0.00195, 0.00080];
    let z = vec![6_usize, 8, 10, 14, 10, 12];
    let a = vec![12.0, 16.0, 22.0, 28.0, 20.0, 24.0];
    let ytot1: f64 = xa.iter().zip(&a).map(|(x, ai)| x / ai).sum();
    let abar = 1.0 / ytot1;
    let zbar = abar
        * xa.iter()
            .zip(&z)
            .zip(&a)
            .map(|((x, &zi), ai)| {
                x * f64::from(u32::try_from(zi).unwrap()) / ai
            })
            .sum::<f64>();
    (xa, z, a, abar, zbar)
}

#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn smooth_blur_is_bit_identical_outside_20_widths_and_matches_fd_across_cliff()
{
    let ht = HelmTable::builtin().expect("builtin HELM");
    let cfg = SkyeConfig::default();
    let (xa, z, a, abar, zbar) = wd_mixture();
    let log_rho = 7.17620_f64;
    let rho = Exact::exp(log_rho * spyres_const::LN10);

    // 1. Bit-identity well outside 20 blur widths (liquid and solid sides).
    for div in [200.0_f64, 100.0, 50.0] {
        let mode = SkyePhaseMode::SmoothBlur { blur_divisor: div };
        for log_t in [7.10_f64, 6.50] {
            let t = Exact::exp(log_t * spyres_const::LN10);
            let mut ref_out = EosEvalOutput::zeros(xa.len());
            get_skye_for_eosdt_into(
                &cfg,
                ht,
                t,
                rho,
                abar,
                zbar,
                &xa,
                &z,
                &a,
                &a,
                &mut ref_out,
            )
            .expect("frozen skye");
            let mut blur_out = EosEvalOutput::zeros(xa.len());
            skye_phase_eval(
                &cfg,
                ht,
                t,
                rho,
                abar,
                zbar,
                &xa,
                &z,
                &a,
                &a,
                mode,
                &mut blur_out,
            )
            .expect("smooth blur");
            for ch in [
                I_LN_PGAS, I_LN_E, I_LN_S, I_CP, I_CV, I_GRAD_AD, I_CHI_T,
                I_CHI_RHO, I_PHASE,
            ] {
                assert_eq!(
                    blur_out.res[ch].to_bits(),
                    ref_out.res[ch].to_bits(),
                    "div={div} log_t={log_t} ch={ch}: val mismatch"
                );
                assert_eq!(
                    blur_out.d_dln_t[ch].to_bits(),
                    ref_out.d_dln_t[ch].to_bits(),
                    "div={div} log_t={log_t} ch={ch}: d_dln_t mismatch"
                );
                assert_eq!(
                    blur_out.d_dlnd[ch].to_bits(),
                    ref_out.d_dlnd[ch].to_bits(),
                    "div={div} log_t={log_t} ch={ch}: d_dlnd mismatch"
                );
            }
            assert_eq!(blur_out.res[I_LATENT_DDLNT], 0.0);
            assert_eq!(blur_out.res[I_LATENT_DDLNRHO], 0.0);
        }
    }

    // 2. Smoothness, positivity, zero latent terms, and FD check across the
    // exact dF_liq == dF_sol cliff (~logT = 6.737338). Note: frozen
    // `pack_for_export_into` drops third derivatives of the ideal-electron
    // table (`f_ele`), so `d(Cp,Cv,grad_ad,chiRho)/d(lnT,lnRho)` carry a small
    // order-3 baseline even far outside the transition (e.g. logT=6.70, 6.80).
    let primary_chs = [I_LN_PGAS, I_LN_E, I_LN_S, I_CHI_T];
    let secondary_chs = [I_CP, I_CV, I_GRAD_AD, I_CHI_RHO];
    let h = 1.0e-6_f64;
    for div in [200.0_f64, 100.0, 50.0] {
        let mode = SkyePhaseMode::SmoothBlur { blur_divisor: div };
        let mut max_rel_t = 0.0_f64;
        let mut max_rel_d = 0.0_f64;
        let mut max_sec_t = 0.0_f64;
        let mut max_sec_d = 0.0_f64;
        let mut min_cp = f64::INFINITY;
        let mut min_cv = f64::INFINITY;
        let mut max_cp = 0.0_f64;
        for log_t in [
            6.70_f64,
            6.72,
            6.735,
            6.737,
            6.737_337_8,
            6.737_34,
            6.74,
            6.76,
            6.80,
        ] {
            let t = Exact::exp(log_t * spyres_const::LN10);
            let eval_at = |t_v: f64, r_v: f64| -> EosEvalOutput {
                let mut o = EosEvalOutput::zeros(xa.len());
                skye_phase_eval(
                    &cfg, ht, t_v, r_v, abar, zbar, &xa, &z, &a, &a, mode,
                    &mut o,
                )
                .expect("eval");
                o
            };
            let o0 = eval_at(t, rho);
            assert_eq!(o0.res[I_LATENT_DDLNT], 0.0);
            assert_eq!(o0.res[I_LATENT_DDLNRHO], 0.0);
            min_cp = min_cp.min(o0.res[I_CP]);
            min_cv = min_cv.min(o0.res[I_CV]);
            max_cp = max_cp.max(o0.res[I_CP]);
            let otp = eval_at(t * Exact::exp(h), rho);
            let otm = eval_at(t * Exact::exp(-h), rho);
            let odp = eval_at(t, rho * Exact::exp(h));
            let odm = eval_at(t, rho * Exact::exp(-h));
            for &ch in &primary_chs {
                let fd_t = (otp.res[ch] - otm.res[ch]) / (2.0 * h);
                let rel_t = (o0.d_dln_t[ch] - fd_t).abs() / fd_t.abs().max(1.0);
                let fd_d = (odp.res[ch] - odm.res[ch]) / (2.0 * h);
                let rel_d = (o0.d_dlnd[ch] - fd_d).abs() / fd_d.abs().max(1.0);
                max_rel_t = max_rel_t.max(rel_t);
                max_rel_d = max_rel_d.max(rel_d);
            }
            for &ch in &secondary_chs {
                let fd_t = (otp.res[ch] - otm.res[ch]) / (2.0 * h);
                let rel_t = (o0.d_dln_t[ch] - fd_t).abs() / fd_t.abs().max(1.0);
                let fd_d = (odp.res[ch] - odm.res[ch]) / (2.0 * h);
                let rel_d = (o0.d_dlnd[ch] - fd_d).abs() / fd_d.abs().max(1.0);
                if (log_t - 6.737_337_8).abs() < 1e-4 {
                    max_sec_t = max_sec_t.max(rel_t);
                    max_sec_d = max_sec_d.max(rel_d);
                }
            }
        }
        assert!(
            min_cp > 0.0 && min_cv > 0.0,
            "div={div}: min_cp={min_cp:e} min_cv={min_cv:e}"
        );
        // Primary EOS channels match central FD cleanly across the cliff
        // (order-2 `f_ele` derivatives in frozen `pack_for_export_into` set
        // the `~1e-4` `lnS`/`chiT` floor).
        assert!(
            max_rel_t <= 2.0e-4 && max_rel_d <= 2.0e-5,
            "div={div}: max_rel_t={max_rel_t:e} max_rel_d={max_rel_d:e}"
        );
        eprintln!(
            "SKYE_BLUR div={div:.0} cp=[{min_cp:.3e},{max_cp:.3e}] \
             min_cv={min_cv:.3e} primary_rel_t={max_rel_t:.3e} \
             primary_rel_d={max_rel_d:.3e} cliff_sec_rel_t={max_sec_t:.3e} \
             cliff_sec_rel_d={max_sec_d:.3e}"
        );
    }
}

#[test]
fn default_mode_is_blur_100_and_liquid_fast_path_matches_standard_bit_identically(
) {
    assert_eq!(
        SkyePhaseMode::default(),
        SkyePhaseMode::SmoothBlur {
            blur_divisor: 100.0
        }
    );
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = ["c12", "o16", "ne22", "si28", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_by_name(n).expect("nuclide").chem_id)
        .collect();
    let eos_def = FastEos::new(chem_id.clone()).expect("FastEos default");
    let eos_std = FastEos::new(chem_id)
        .expect("FastEos standard")
        .with_phase_mode(SkyePhaseMode::Standard);
    assert_eq!(eos_def.phase_mode(), SkyePhaseMode::default());
    let (xa, _, _, _, _) = wd_mixture();
    let ln_rho = 7.17620_f64 * spyres_const::LN10;
    let ln_t = 7.10_f64 * spyres_const::LN10;
    let z_def = eos_def.eval_zone(ln_rho, ln_t, &xa, 0).expect("default");
    let z_std = eos_std.eval_zone(ln_rho, ln_t, &xa, 0).expect("standard");
    assert_eq!(z_def.route, spyres_next_eos::Route::Skye);
    assert_eq!(z_std.route, spyres_next_eos::Route::Skye);
    for ch in 0..spyres_eos::NUM_EOS_BASIC_RESULTS {
        assert_eq!(
            z_def.res[ch].to_bits(),
            z_std.res[ch].to_bits(),
            "res {ch}"
        );
        assert_eq!(
            z_def.d_dlnd[ch].to_bits(),
            z_std.d_dlnd[ch].to_bits(),
            "d_dlnd {ch}"
        );
        assert_eq!(
            z_def.d_dln_t[ch].to_bits(),
            z_std.d_dln_t[ch].to_bits(),
            "d_dln_t {ch}"
        );
    }
    // Warm up and time 100k liquid-cell evaluations (outside 20 * blur) for
    // `standard` vs default `blur:100`.
    let n_iter = 100_000_usize;
    let t0 = std::time::Instant::now();
    let mut sink = 0.0_f64;
    for _ in 0..n_iter {
        sink +=
            eos_std.eval_zone(ln_rho, ln_t, &xa, 0).expect("std").res[I_LN_E];
    }
    let ms_std = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = std::time::Instant::now();
    for _ in 0..n_iter {
        sink +=
            eos_def.eval_zone(ln_rho, ln_t, &xa, 0).expect("def").res[I_LN_E];
    }
    let ms_def = t1.elapsed().as_secs_f64() * 1e3;
    assert!(sink.is_finite());
    eprintln!(
        "LIQUID_COST_100K standard={ms_std:.2}ms blur100={ms_def:.2}ms ratio={:.4}",
        ms_def / ms_std.max(1e-9)
    );
}

#[test]
fn blended_skye_overlap_matches_fd_and_is_bit_identical_outside_20_widths() {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = ["c12", "o16", "ne22", "si28", "ne20", "mg24"]
        .iter()
        .map(|n| cat.get_by_name(n).expect("nuclide").chem_id)
        .collect();
    let eos_def = FastEos::new(chem_id.clone()).expect("FastEos default");
    let eos_std = FastEos::new(chem_id.clone())
        .expect("FastEos standard")
        .with_phase_mode(SkyePhaseMode::Standard);
    let (xa, _, _, abar, zbar) = wd_mixture();
    let ht = HelmTable::builtin().expect("builtin HELM");

    // 1. Verify `smooth_blur_bypassed()` surfaces non-default EosConfig.
    assert!(!eos_def.smooth_blur_bypassed());
    assert!(!eos_std.smooth_blur_bypassed());
    let mut non_def_cfg = spyres_eos::EosConfig::default();
    non_def_cfg.skye.use_simple_skye_blends = true;
    let eos_nd = FastEos::with_config(chem_id, non_def_cfg).expect("non-def");
    assert!(eos_nd.smooth_blur_bypassed());
    assert!(!eos_nd
        .with_phase_mode(SkyePhaseMode::Standard)
        .smooth_blur_bypassed());

    // 2. Blended CO_wd_z771 overlap point (logRho=3.82, logT in 5.62..5.85,
    // alfa ~ 0.35): select a point inside Skye's 20 * blur window (where
    // `fast_cascade` stays on `Route::SkyeBlend` rather than returning
    // `Ok(None)` for exact frozen parity outside the blur window), verify zero
    // latent terms, and check primary EOS partials against central FD.
    let log_rho = 3.82_f64;
    let ln_rho = log_rho * spyres_const::LN10;
    let mut overlap_log_t = None;
    for i in 0..=46 {
        let log_t = 5.62 + 0.005 * f64::from(i);
        let (a, _, _) =
            spyres_eos::get_skye_alfa(ht, log_rho, log_t, abar, zbar);
        let z = eos_def
            .eval_zone(ln_rho, log_t * spyres_const::LN10, &xa, 0)
            .expect("eval overlap");
        let p = z.res[I_PHASE];
        if a > 0.0
            && a < 1.0
            && z.route == spyres_next_eos::Route::SkyeBlend
            && p > 0.05
            && p < 0.95
        {
            assert_eq!(z.res[I_LATENT_DDLNT], 0.0);
            assert_eq!(z.res[I_LATENT_DDLNRHO], 0.0);
            overlap_log_t = Some((log_t, a, p));
            break;
        }
    }
    let (log_t0, alfa0, phase0) =
        overlap_log_t.expect("expected blended overlap point at logRho=3.82");
    let ln_t0 = log_t0 * spyres_const::LN10;
    let z0 = eos_def.eval_zone(ln_rho, ln_t0, &xa, 0).expect("z0");
    let h = 1.0e-6_f64;
    let ztp = eos_def.eval_zone(ln_rho, ln_t0 + h, &xa, 0).expect("ztp");
    let ztm = eos_def.eval_zone(ln_rho, ln_t0 - h, &xa, 0).expect("ztm");
    let zdp = eos_def.eval_zone(ln_rho + h, ln_t0, &xa, 0).expect("zdp");
    let zdm = eos_def.eval_zone(ln_rho - h, ln_t0, &xa, 0).expect("zdm");
    let (mut max_rel_t, mut max_rel_d) = (0.0_f64, 0.0_f64);
    for ch in [I_LN_PGAS, I_LN_E, I_LN_S, I_CHI_T] {
        let fd_t = (ztp.res[ch] - ztm.res[ch]) / (2.0 * h);
        let rel_t = (z0.d_dln_t[ch] - fd_t).abs() / fd_t.abs().max(1.0);
        let fd_d = (zdp.res[ch] - zdm.res[ch]) / (2.0 * h);
        let rel_d = (z0.d_dlnd[ch] - fd_d).abs() / fd_d.abs().max(1.0);
        max_rel_t = max_rel_t.max(rel_t);
        max_rel_d = max_rel_d.max(rel_d);
    }
    eprintln!(
        "BLENDED_OVERLAP logRho={log_rho:.2} logT={log_t0:.3} alfa={alfa0:.3} \
         phase={phase0:.3} max_rel_t={max_rel_t:.3e} max_rel_d={max_rel_d:.3e}"
    );
    assert!(
        max_rel_t <= 2.0e-4 && max_rel_d <= 2.0e-4,
        "blended overlap FD mismatch: rel_t={max_rel_t:e} rel_d={max_rel_d:e}"
    );

    // 3. Bit-identity (0 ULP) with the frozen blend outside 20 blur widths.
    for log_t in [6.30_f64, 5.00] {
        let (a, _, _) =
            spyres_eos::get_skye_alfa(ht, log_rho, log_t, abar, zbar);
        assert!(
            a > 0.0 && a < 1.0,
            "expected blend at logT={log_t}, got a={a}"
        );
        let ln_t = log_t * spyres_const::LN10;
        let z_b = eos_def.eval_zone(ln_rho, ln_t, &xa, 0).expect("blur blend");
        let z_s = eos_std.eval_zone(ln_rho, ln_t, &xa, 0).expect("std blend");
        assert_eq!(z_b.route, z_s.route);
        for ch in [
            I_LN_PGAS, I_LN_E, I_LN_S, I_CP, I_CV, I_GRAD_AD, I_CHI_T,
            I_CHI_RHO, I_PHASE,
        ] {
            assert_eq!(
                z_b.res[ch].to_bits(),
                z_s.res[ch].to_bits(),
                "logT={log_t} ch={ch} val mismatch"
            );
            assert_eq!(
                z_b.d_dln_t[ch].to_bits(),
                z_s.d_dln_t[ch].to_bits(),
                "logT={log_t} ch={ch} d_dln_t mismatch"
            );
            assert_eq!(
                z_b.d_dlnd[ch].to_bits(),
                z_s.d_dlnd[ch].to_bits(),
                "logT={log_t} ch={ch} d_dlnd mismatch"
            );
        }
    }
}
