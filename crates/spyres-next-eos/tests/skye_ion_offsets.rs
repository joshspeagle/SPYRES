// SPDX-License-Identifier: GPL-3.0-or-later
//! `Skye`'s mass-additive ion offsets (`#192`, `Skye_use_ion_offsets`,
//! `skye.f90:372-374`) on the engine's fast paths and frozen fallback.
//!
//! With `skye_use_ion_offsets = false`, the fast paths match frozen
//! `spyres-eos` (off) within `1e-12` on every channel including `I_LN_E`.
//! With `skye_use_ion_offsets = true`, the offset is mass-additive (without
//! MESA's `1 / sum(X_k / A_k)` normalization), changes only `I_LN_E`, and
//! keeps exact `ln rho`, `ln T`, and `X_k` derivatives on both pure `Skye`
//! and `SkyeBlend` zones.

#![allow(clippy::float_cmp, clippy::many_single_char_names)]

use spyres_chem::NuclideCatalog;
use spyres_const::{AMU, EV2ERG};
use spyres_eos::{
    eos_dt_get_component, get_helm_for_eosdt_into, EosComponent, EosConfig,
    EosEvalOutput, I_CHI_RHO, I_CHI_T, I_CP, I_FRAC_SKYE, I_GAMMA1, I_GRAD_AD,
    I_LN_E, I_LN_PGAS, I_LN_S, I_PHASE, NIST_IONIZATION_TABLE_EV,
};
use spyres_next_eos::fast::{heavy_helm_weight, heavy_helm_weight_d_dx};
use spyres_next_eos::skye::{
    linear_ion_offset_d_dx, linear_ion_offset_from_za,
};
use spyres_next_eos::{FastEos, Route, SkyePhaseMode};

fn ids(names: &[&str]) -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    names
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect()
}

#[test]
fn skye_use_ion_offsets_false_gives_zero_offset_matching_frozen() {
    let ids = ids(&["c12", "o16", "ne22"]);
    let xa = [0.30, 0.68, 0.02];
    let z_arr = [6, 8, 10];
    let a_arr = [12.0, 16.0, 22.0];
    let lin_off = linear_ion_offset_from_za(&xa, &z_arr, &a_arr);
    let on = FastEos::new(ids.clone())
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let off = on.with_ion_offsets(false).expect("EOS");
    assert!(!off.cfg().skye.skye_use_ion_offsets);
    assert!(on.cfg().skye.skye_use_ion_offsets);
    assert!(!off.smooth_blur_bypassed());
    let mut cfg = *off.cfg();
    cfg.skye.mass_fraction_limit_for_skye *= 1.0 + 1e-12;
    let frozen_off = FastEos::with_config(ids.clone(), cfg)
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let mut d = EosConfig::default();
    d.skye.mass_fraction_limit_for_skye = cfg.skye.mass_fraction_limit_for_skye;
    let frozen_on = FastEos::with_config(ids, d)
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let (mut n, mut energy_moved, mut solid, mut blend) = (0, 0, 0, 0);
    for i in 0..=28 {
        for j in 0..=20 {
            let ln_rho = (2.0 + 0.25 * f64::from(i)) * std::f64::consts::LN_10;
            let ln_t = (5.5 + 0.125 * f64::from(j)) * std::f64::consts::LN_10;
            let a = off.eval_zone(ln_rho, ln_t, &xa, 0).expect("off");
            if a.route == Route::Table {
                continue;
            }
            let b = frozen_off.eval_zone(ln_rho, ln_t, &xa, 0).expect("frozen");
            let c = on.eval_zone(ln_rho, ln_t, &xa, 0).expect("on");
            let e = frozen_on.eval_zone(ln_rho, ln_t, &xa, 0).expect("frozen");
            // `off` matches frozen-off on every channel including `I_LN_E`.
            for ch in [0, 1, 2, 4, 5, 6, 7, 8, 9] {
                assert!(
                    (a.res[ch] - b.res[ch]).abs()
                        <= 1e-12 * b.res[ch].abs().max(1.0),
                    "{i} {j} off ch {ch}: {} vs {}",
                    a.res[ch],
                    b.res[ch]
                );
            }
            // `on` matches frozen-on on all non-energy channels.
            for ch in [
                I_LN_PGAS, I_LN_S, I_GRAD_AD, I_CHI_RHO, I_CHI_T, I_CP,
                I_GAMMA1, I_PHASE,
            ] {
                assert!(
                    (c.res[ch] - e.res[ch]).abs()
                        <= 1e-12 * e.res[ch].abs().max(1.0),
                    "{i} {j} on ch {ch}: {} vs {}",
                    c.res[ch],
                    e.res[ch]
                );
                assert_eq!(c.res[ch], a.res[ch], "{i} {j} ch {ch}");
            }
            let want_e = a.res[I_LN_E].exp() + a.res[I_FRAC_SKYE] * lin_off;
            let got_e = c.res[I_LN_E].exp();
            assert!(
                (got_e - want_e).abs() <= 1e-12 * want_e.abs().max(1.0),
                "{i} {j} e: {got_e:e} vs {want_e:e}"
            );
            blend += usize::from(a.route == Route::SkyeBlend);
            energy_moved += usize::from(c.res[I_LN_E] != a.res[I_LN_E]);
            solid += usize::from(a.res[I_PHASE] > 0.5);
            n += 1;
        }
    }
    eprintln!(
        "{n} Skye states ({blend} blended), energy moved in {energy_moved}, \
         {solid} solid"
    );
    assert!(energy_moved > n / 4, "{energy_moved} of {n}");
    assert!(solid > 20, "solid states: {solid}");
}

#[test]
fn linear_in_x_and_pure_fe56_offset() {
    let ids = ids(&["he4", "fe56"]);
    let z_arr = [2_usize, 26_usize];
    let a_arr = [4.0_f64, 56.0_f64];
    let on = FastEos::new(ids.clone())
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let off = on.with_ion_offsets(false).expect("EOS");

    // Pure Fe56 offset = (1/56) * NIST[25] * EV2ERG / AMU (~5.9647e14 erg/g).
    let want_fe56 = NIST_IONIZATION_TABLE_EV[25] * EV2ERG / (56.0 * AMU);
    let got_fe56 = linear_ion_offset_from_za(&[0.0, 1.0], &z_arr, &a_arr);
    assert!(
        (got_fe56 - want_fe56).abs() <= 1e-12 * want_fe56,
        "fe56 offset {got_fe56:e} vs {want_fe56:e}"
    );
    assert!(
        (got_fe56 / 5.964_7e14 - 1.0).abs() < 1e-3,
        "unexpected fe56 offset {got_fe56:e}"
    );

    // Exact linearity of `e_on - e_off` in `X_Fe` across `[0, 0.25, 0.5, 0.75, 1]`.
    // Deep inside pure `Skye` for both `He4` and `Fe56`
    // (`Fe56`: `rho_ion = 6.093`, `t_ion = 7.930`).
    let ln_rho = 7.0 * std::f64::consts::LN_10;
    let ln_t = 8.2 * std::f64::consts::LN_10;
    let e0_off = off.eval_zone(ln_rho, ln_t, &[1.0, 0.0], 0).expect("he4");
    let e0_on = on.eval_zone(ln_rho, ln_t, &[1.0, 0.0], 0).expect("he4");
    let e1_off = off.eval_zone(ln_rho, ln_t, &[0.0, 1.0], 0).expect("fe56");
    let e1_on = on.eval_zone(ln_rho, ln_t, &[0.0, 1.0], 0).expect("fe56");
    let off0 = e0_on.res[I_LN_E].exp() - e0_off.res[I_LN_E].exp();
    let off1 = e1_on.res[I_LN_E].exp() - e1_off.res[I_LN_E].exp();
    assert_eq!(e0_on.res[I_FRAC_SKYE], 1.0);
    assert_eq!(e1_on.res[I_FRAC_SKYE], 1.0);
    for w in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
        let xa = [1.0 - w, w];
        let a = off.eval_zone(ln_rho, ln_t, &xa, 0).expect("off");
        let c = on.eval_zone(ln_rho, ln_t, &xa, 0).expect("on");
        let got_off = c.res[I_LN_E].exp() - a.res[I_LN_E].exp();
        let want_off = (1.0 - w) * off0 + w * off1;
        assert!(
            (got_off - want_off).abs() <= 1e-12 * c.res[I_LN_E].exp(),
            "w={w}: {got_off:e} vs {want_off:e}"
        );
        // Non-energy channels bit-identical between on and off.
        for ch in [
            I_LN_PGAS, I_LN_S, I_GRAD_AD, I_CHI_RHO, I_CHI_T, I_CP, I_GAMMA1,
            I_PHASE,
        ] {
            assert_eq!(c.res[ch].to_bits(), a.res[ch].to_bits());
        }
    }

    // `d e_off / d X_k` matches central FD of `linear_ion_offset_from_za`.
    let d_dx = linear_ion_offset_d_dx(&z_arr, &a_arr);
    // Exact linear function: `h = 1e-3` avoids `1e-7` cancellation in
    // `~3e14` sums while adding zero truncation error.
    let h = 1.0e-3_f64;
    let fd0 = (linear_ion_offset_from_za(&[0.5 + h, 0.5], &z_arr, &a_arr)
        - linear_ion_offset_from_za(&[0.5 - h, 0.5], &z_arr, &a_arr))
        / (2.0 * h);
    let fd1 = (linear_ion_offset_from_za(&[0.5, 0.5 + h], &z_arr, &a_arr)
        - linear_ion_offset_from_za(&[0.5, 0.5 - h], &z_arr, &a_arr))
        / (2.0 * h);
    assert!(
        (d_dx[0] - fd0).abs() <= 1e-8 * d_dx[0].abs(),
        "d_dx[0]={} vs fd0={fd0}",
        d_dx[0]
    );
    assert!(
        (d_dx[1] - fd1).abs() <= 1e-8 * d_dx[1].abs(),
        "d_dx[1]={} vs fd1={fd1}",
        d_dx[1]
    );

    // Central-FD `d(ln E)/d(ln rho)` and `d(ln E)/d(ln T)` at both
    // `f_skye = 1` and a `0 < f_skye < 1` blend.
    let xa = [0.5, 0.5];
    let mut blend_pt = None;
    'search: for i in 0..=40 {
        for j in 0..=40 {
            let lr = (1.5 + 0.08 * f64::from(i)) * std::f64::consts::LN_10;
            let lt = (6.8 + 0.04 * f64::from(j)) * std::f64::consts::LN_10;
            let z = on.eval_zone(lr, lt, &xa, 0).expect("probe");
            let w = z.res[I_FRAC_SKYE];
            if w > 0.2 && w < 0.8 {
                blend_pt = Some((lr, lt));
                break 'search;
            }
        }
    }
    let (lr_b, lt_b) = blend_pt.expect("found 0 < f_skye < 1 blend point");
    let step = 1.0e-6_f64;
    for (label, lr, lt) in [("pure_skye", ln_rho, ln_t), ("blend", lr_b, lt_b)]
    {
        let z = on.eval_zone(lr, lt, &xa, 0).expect("center");
        let zp_r = on.eval_zone(lr + step, lt, &xa, 0).expect("+r");
        let zm_r = on.eval_zone(lr - step, lt, &xa, 0).expect("-r");
        let fd_r = (zp_r.res[I_LN_E] - zm_r.res[I_LN_E]) / (2.0 * step);
        let zp_t = on.eval_zone(lr, lt + step, &xa, 0).expect("+t");
        let zm_t = on.eval_zone(lr, lt - step, &xa, 0).expect("-t");
        let fd_t = (zp_t.res[I_LN_E] - zm_t.res[I_LN_E]) / (2.0 * step);
        assert!(
            (z.d_dlnd[I_LN_E] - fd_r).abs() <= 1e-6 * fd_r.abs().max(1.0),
            "{label} d_dlnd: {} vs fd {fd_r}",
            z.d_dlnd[I_LN_E]
        );
        assert!(
            (z.d_dln_t[I_LN_E] - fd_t).abs() <= 1e-6 * fd_t.abs().max(1.0),
            "{label} d_dln_t: {} vs fd {fd_t}",
            z.d_dln_t[I_LN_E]
        );
    }
}

#[test]
fn heavy_helm_192b_dg_dx_and_blended_d_ln_e_d_dx_match_fd() {
    let sp = ids(&["he4", "fe56"]);
    let z_int = [2_usize, 26];
    let a_bar = [4.0_f64, 56.0];
    let xa = [0.3_f64, 0.7];
    let (x_heavy, g) = heavy_helm_weight(&xa, &a_bar);
    assert!((x_heavy - 0.7).abs() <= 1e-15);
    assert!((g - 0.5).abs() <= 1e-15);

    let mut dg_dx = [0.0_f64; 2];
    heavy_helm_weight_d_dx(&xa, &a_bar, &mut dg_dx);
    assert_eq!(dg_dx[0], 0.0);
    let h = 1.0e-6_f64;
    let (_, gp) = heavy_helm_weight(&[0.3, 0.7 + h], &a_bar);
    let (_, gm) = heavy_helm_weight(&[0.3, 0.7 - h], &a_bar);
    let dg_fd = (gp - gm) / (2.0 * h);
    assert!(
        (dg_dx[1] - dg_fd).abs() <= 1e-10 * dg_fd.abs(),
        "dg_dx[1]={} vs fd={dg_fd}",
        dg_dx[1]
    );

    // Pure FreeEOS <-> HELM regime for 0.3/0.7 He/Fe (`a_skye == 1`, `a_free == 0`).
    let eos = FastEos::new(sp.clone())
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let log_rho = 2.0_f64;
    let log_t = 7.3_f64;
    let ln_rho = log_rho * std::f64::consts::LN_10;
    let ln_t = log_t * std::f64::consts::LN_10;
    let rho = 10.0_f64.powf(log_rho);
    let t = 10.0_f64.powf(log_t);
    let (z, dxa) = eos.eval_zone_with_dxa(ln_rho, ln_t, &xa, 0).expect("192b");
    assert_eq!(z.res[I_FRAC_SKYE], 0.0);

    let ht = FastEos::ht().expect("ht");
    let mut cfg = *eos.cfg();
    cfg.skye.skye_use_ion_offsets = false;
    let free = eos_dt_get_component(
        ht,
        EosComponent::FreeEos,
        &sp,
        &xa,
        Some(rho),
        Some(log_rho),
        Some(t),
        Some(log_t),
        &cfg,
    )
    .expect("free");
    let mut helm = EosEvalOutput::zeros(2);
    let abar = 1.0 / (0.3 / 4.0 + 0.7 / 56.0);
    let zbar = abar * (0.3 * 2.0 / 4.0 + 0.7 * 26.0 / 56.0);
    let skip = get_helm_for_eosdt_into(
        ht, 0.7, abar, zbar, rho, log_rho, t, log_t, &xa, &z_int, &a_bar,
        &cfg.helm, &mut helm,
    )
    .expect("helm");
    assert!(!skip);

    // Exact analytic blend term `dg_dx * (helm - free)` added to `d_dxa`.
    let ch_e = 1_usize; // `NUM_EOS_D_DXA_RESULTS`: 0 = ln Pgas, 1 = ln E.
    let expected = (1.0 - g) * free.d_dxa[1][ch_e]
        + g * helm.d_dxa[1][ch_e]
        + dg_dx[1] * (helm.res[I_LN_E] - free.res[I_LN_E]);
    assert!(
        (dxa[1][ch_e] - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "dxa[1][I_LN_E]={} vs expected={expected}",
        dxa[1][ch_e]
    );
    // Component-FD chain rule check (same `1e-6` step; FreeEOS own `d_dxa`
    // is omitted because MESA's FreeEOS `d_dxa` differs from FD).
    let (zp, _) = eos
        .eval_zone_with_dxa(ln_rho, ln_t, &[0.3 - h, 0.7 + h], 0)
        .expect("+h");
    let (zm, _) = eos
        .eval_zone_with_dxa(ln_rho, ln_t, &[0.3 + h, 0.7 - h], 0)
        .expect("-h");
    let fd_total = (zp.res[I_LN_E] - zm.res[I_LN_E]) / (2.0 * h);
    let free_p = eos_dt_get_component(
        ht,
        EosComponent::FreeEos,
        &sp,
        &[0.3 - h, 0.7 + h],
        Some(rho),
        Some(log_rho),
        Some(t),
        Some(log_t),
        &cfg,
    )
    .expect("free+");
    let free_m = eos_dt_get_component(
        ht,
        EosComponent::FreeEos,
        &sp,
        &[0.3 + h, 0.7 - h],
        Some(rho),
        Some(log_rho),
        Some(t),
        Some(log_t),
        &cfg,
    )
    .expect("free-");
    let fd_free = (free_p.res[I_LN_E] - free_m.res[I_LN_E]) / (2.0 * h);
    let (mut hp, mut hm) = (EosEvalOutput::zeros(2), EosEvalOutput::zeros(2));
    for (out, x_he, x_fe) in
        [(&mut hp, 0.3 - h, 0.7 + h), (&mut hm, 0.3 + h, 0.7 - h)]
    {
        let ab = 1.0 / (x_he / 4.0 + x_fe / 56.0);
        let zb = ab * (x_he * 2.0 / 4.0 + x_fe * 26.0 / 56.0);
        get_helm_for_eosdt_into(
            ht,
            x_fe,
            ab,
            zb,
            rho,
            log_rho,
            t,
            log_t,
            &[x_he, x_fe],
            &z_int,
            &a_bar,
            &cfg.helm,
            out,
        )
        .expect("helm fd");
    }
    let fd_helm = (hp.res[I_LN_E] - hm.res[I_LN_E]) / (2.0 * h);
    let chain_fd = (1.0 - g) * fd_free
        + g * fd_helm
        + dg_dx[1] * (helm.res[I_LN_E] - free.res[I_LN_E]);
    assert!(
        (fd_total - chain_fd).abs() <= 1e-6 * chain_fd.abs().max(1.0),
        "blended FD {fd_total} vs chain FD {chain_fd}"
    );
}

#[test]
fn heavy_helm_192b_leaves_light_and_solar_bit_identical() {
    let sp = ids(&["h1", "he4", "c12", "o16", "fe56"]);
    let on = FastEos::new(sp.clone())
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let off = on.with_ion_offsets(false).expect("EOS off");
    let cases: [(&str, [f64; 5]); 3] = [
        ("he4", [0.0, 1.0, 0.0, 0.0, 0.0]),
        ("co", [0.0, 0.0, 0.5, 0.5, 0.0]),
        ("solar", [0.70, 0.28, 0.0, 0.0, 0.02]),
    ];
    let a_bar = [1.0, 4.0, 12.0, 16.0, 56.0];
    for (name, xa) in cases {
        let (_, g) = heavy_helm_weight(&xa, &a_bar);
        assert_eq!(g, 0.0, "{name} must have g == 0");
        let mut dg = [0.0_f64; 5];
        heavy_helm_weight_d_dx(&xa, &a_bar, &mut dg);
        assert!(dg.iter().all(|&v| v == 0.0), "{name} must have dg/dX == 0");
        for (lg_r, lg_t) in [(2.5, 6.8), (3.5, 7.2), (4.5, 7.5)] {
            let lr = lg_r * std::f64::consts::LN_10;
            let lt = lg_t * std::f64::consts::LN_10;
            let a = on.eval_zone(lr, lt, &xa, 0).expect("on");
            let b = off.eval_zone(lr, lt, &xa, 0).expect("off");
            if a.res[I_FRAC_SKYE] == 0.0 {
                for ch in 0..a.res.len() {
                    assert_eq!(
                        a.res[ch].to_bits(),
                        b.res[ch].to_bits(),
                        "{name} ({lg_r},{lg_t}) ch {ch}"
                    );
                }
            }
        }
    }
}

#[test]
fn heavy_helm_192b_ns_env_pure_fe56_blend_has_positive_cv() {
    let sp = ids(&["fe56"]);
    let eos = FastEos::new(sp)
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let xa = [1.0_f64];
    // Sample across the `ns_env.mod` `Skye` blend seam (`k=595..670`),
    // including the worst baseline negative-`Cv` point `(5.1453, 7.8771)`.
    for &(lg_r, lg_t) in &[
        (4.9937, 7.8317),
        (5.0000, 7.8300),
        (5.0800, 7.8550),
        (5.1453, 7.8771),
        (5.2300, 7.9020),
        (5.3243, 7.9295),
        (5.3500, 7.9400),
    ] {
        let lr = lg_r * std::f64::consts::LN_10;
        let lt = lg_t * std::f64::consts::LN_10;
        let z = eos.eval_zone(lr, lt, &xa, 7).expect("fe56 blend");
        assert!(
            z.d_dln_t[I_LN_E] > 0.0,
            "Fe56 ({lg_r},{lg_t}): d(ln E)/d(ln T) = {} <= 0 (f_skye={})",
            z.d_dln_t[I_LN_E],
            z.res[I_FRAC_SKYE]
        );
        assert!(
            z.res[I_CHI_RHO] > 0.0,
            "Fe56 ({lg_r},{lg_t}): chi_rho = {} <= 0",
            z.res[I_CHI_RHO]
        );
    }
}

#[test]
fn heavy_helm_192b_cold_low_rho_fe56_errors_without_fallback() {
    let sp = ids(&["fe56"]);
    let eos = FastEos::new(sp)
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    // `(2.0, 6.0)` has `a_free == 1.0` (ideal gas, outside `#192b`'s FreeEOS
    // share); `(2.0, 6.5)` has `a_free == 0.0` (100% FreeEOS) and HELM `ierr=1`.
    let lr = 2.0_f64 * std::f64::consts::LN_10;
    let lt = 6.5_f64 * std::f64::consts::LN_10;
    let err = eos
        .eval_zone(lr, lt, &[1.0], 42)
        .expect_err("cold low-rho Fe56 must fail without FreeEOS fallback");
    let msg = err.to_string();
    assert!(msg.contains("HELM failed at zone 42"), "msg={msg}");
    assert!(msg.contains("rho="), "msg={msg}");
    assert!(msg.contains("T="), "msg={msg}");
    assert!(msg.contains("X_heavy=1.0000"), "msg={msg}");
}
