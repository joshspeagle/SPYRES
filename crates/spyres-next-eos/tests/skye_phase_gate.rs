// SPDX-License-Identifier: GPL-3.0-or-later
//! The smooth `Skye` phase form acts only in the coupling band of a real
//! melting line, and outside it the default takes the branch fitted there,
//! the liquid below and the solid above (`#2341`,
//! [`spyres_next_eos::skye::blur_gate`]):
//! - outside the band the default is the frozen `Skye` bit for bit wherever
//!   MESA's `min` already takes the fitted branch, and elsewhere it is that
//!   branch, with no phase change and no latent heat;
//! - across a false crossing of the extrapolated solid (pure helium near
//!   `Gamma` 8) the energy is smooth: its finite difference in `T` matches
//!   its derivative, where the frozen form jumps;
//! - the gate is `0` and `1` on either side of each edge and `C^2` across
//!   it;
//! - inside the band and below it, outside the two ramps of the gate, the
//!   output comes from one free energy: `de = T ds` at fixed density and
//!   `de = T ds + P / rho^2 drho` at fixed temperature. Inside a ramp the
//!   finished results of the fitted branch and of the smooth form are
//!   blended (`#2395`), and the identity does not hold there.

// Test-side state selection only (the grid and a textbook coupling), not
// engine arithmetic.
#![allow(clippy::many_single_char_names, clippy::disallowed_methods)]
// The gate returns exact 0 and 1 outside its ramps; the tests compare them
// exactly.
#![allow(clippy::float_cmp)]

use spyres_autodiff::AutoDiffReal2VarOrder3 as D3;
use spyres_eos::{
    get_skye_for_eosdt_into, EosEvalOutput, HelmTable, SkyeConfig, I_CHI_T,
    I_CP, I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E, I_LN_PGAS,
    I_LN_S, I_PHASE, NUM_EOS_BASIC_RESULTS,
};
use spyres_next_eos::skye::{
    blur_gate, skye_mean_coupling, skye_phase_eval, BLUR_GAMMA_HI,
    BLUR_GAMMA_LO,
};
use spyres_next_eos::SkyePhaseMode;

/// A mixture: mass fractions, charges and mass numbers.
struct Mix {
    xa: Vec<f64>,
    z: Vec<usize>,
    a: Vec<f64>,
    abar: f64,
    zbar: f64,
}

fn mix(xa: &[f64], z: &[usize], a: &[f64]) -> Mix {
    let ytot: f64 = xa.iter().zip(a).map(|(x, ai)| x / ai).sum();
    let abar = 1.0 / ytot;
    #[allow(clippy::cast_precision_loss)]
    let zbar = abar
        * xa.iter()
            .zip(z)
            .zip(a)
            .map(|((x, &zi), ai)| x * zi as f64 / ai)
            .sum::<f64>();
    Mix {
        xa: xa.to_vec(),
        z: z.to_vec(),
        a: a.to_vec(),
        abar,
        zbar,
    }
}

/// He/C/O/Ne/Mg at the burning interface of an accreting white dwarf.
fn he_co() -> Mix {
    mix(
        &[0.70155, 0.20897, 0.06662, 0.01918, 0.00366],
        &[2, 6, 8, 10, 12],
        &[4.0, 12.0, 16.0, 20.0, 24.0],
    )
}

/// The mixtures the band was mapped on.
fn mixtures() -> Vec<Mix> {
    vec![
        he_co(),
        mix(&[1.0], &[2], &[4.0]),
        mix(&[1.0], &[6], &[12.0]),
        mix(&[0.5, 0.5], &[6, 8], &[12.0, 16.0]),
        mix(&[0.95, 0.05], &[2, 6], &[4.0, 12.0]),
    ]
}

/// Mean ion coupling `Gamma_e <Z^{5/3}>` from the textbook constant, to
/// pick states clearly inside or outside the band (not the gate's own).
#[allow(clippy::cast_precision_loss)]
fn gamma_mix(m: &Mix, rho: f64, t: f64) -> f64 {
    let ytot: f64 = m.xa.iter().zip(&m.a).map(|(x, ai)| x / ai).sum();
    let ne = (rho * m.zbar / m.abar).cbrt();
    m.xa.iter()
        .zip(&m.z)
        .zip(&m.a)
        .map(|((x, &zi), ai)| {
            (x / ai / ytot) * 2.2747e5 * (zi as f64).powf(5.0 / 3.0) * ne / t
        })
        .sum()
}

/// The default or a named mode of the new `Skye`, or the frozen one
/// (`None`); `None` where `Skye` refuses the state (outside its range).
fn eval(
    m: &Mix,
    t: f64,
    rho: f64,
    mode: Option<SkyePhaseMode>,
) -> Option<EosEvalOutput> {
    let ht = HelmTable::builtin().expect("builtin HELM");
    // Ion offsets are tested in `skye_ion_offsets.rs`; compare phase-gate
    // parity against frozen Skye with ion offsets off.
    let cfg = SkyeConfig {
        skye_use_ion_offsets: false,
        ..SkyeConfig::default()
    };
    let mut o = EosEvalOutput::zeros(m.xa.len());
    let ok = match mode {
        Some(mode) => skye_phase_eval(
            &cfg, ht, t, rho, m.abar, m.zbar, &m.xa, &m.z, &m.a, &m.a, mode,
            &mut o,
        )
        .is_ok(),
        None => get_skye_for_eosdt_into(
            &cfg, ht, t, rho, m.abar, m.zbar, &m.xa, &m.z, &m.a, &m.a, &mut o,
        )
        .is_ok(),
    };
    ok.then_some(o)
}

fn assert_bits(a: &EosEvalOutput, b: &EosEvalOutput, at: &str) {
    for ch in 0..NUM_EOS_BASIC_RESULTS {
        assert_eq!(a.res[ch].to_bits(), b.res[ch].to_bits(), "{at} ch {ch}");
        assert_eq!(
            a.d_dln_t[ch].to_bits(),
            b.d_dln_t[ch].to_bits(),
            "{at} ch {ch} d_dlnT"
        );
        assert_eq!(
            a.d_dlnd[ch].to_bits(),
            b.d_dlnd[ch].to_bits(),
            "{at} ch {ch} d_dlnRho"
        );
    }
}

#[test]
fn outside_the_band_the_default_is_frozen_where_it_takes_the_fitted_branch_and_that_branch_elsewhere(
) {
    let mut n_same = 0;
    let mut n_changed = 0;
    let mut n_refused = 0;
    for m in mixtures() {
        for i in 0..=40 {
            for j in 0..=27 {
                let rho = 10f64.powf(3.0 + 0.18 * f64::from(i));
                let t = 10f64.powf(5.0 + 0.15 * f64::from(j));
                let g = gamma_mix(&m, rho, t);
                let fitted = if g < 0.95 * BLUR_GAMMA_LO.0 {
                    0.0
                } else if g > 1.05 * BLUR_GAMMA_HI.1 {
                    1.0
                } else {
                    continue;
                };
                let at = format!(
                    "log rho {:.2} log T {:.2} Gamma {g:.1}",
                    rho.log10(),
                    t.log10()
                );
                match (
                    eval(&m, t, rho, Some(SkyePhaseMode::default())),
                    eval(&m, t, rho, None),
                ) {
                    (Some(d), Some(f)) => {
                        if f.res[I_PHASE] == fitted {
                            assert_bits(&d, &f, &at);
                            n_same += 1;
                        } else {
                            assert_eq!(d.res[I_PHASE], fitted, "{at}");
                            for q in [I_LATENT_DDLNT, I_LATENT_DDLNRHO] {
                                assert_eq!(d.res[q], 0.0, "{at} latent");
                            }
                            n_changed += 1;
                        }
                    }
                    // The frozen form refuses some states where it takes
                    // the extrapolated branch; the fitted one is accepted.
                    (Some(d), None) => {
                        assert_eq!(d.res[I_PHASE], fitted, "{at}");
                        n_refused += 1;
                    }
                    (None, None) => {}
                    (d, f) => panic!(
                        "{at}: default refuses {}, frozen refuses {}",
                        d.is_none(),
                        f.is_none()
                    ),
                }
            }
        }
    }
    eprintln!(
        "{n_same} equal, {n_changed} changed, {n_refused} refused by frozen"
    );
    assert!(n_same > 3000, "{n_same} states equal to frozen");
    assert!(
        n_changed > 100,
        "{n_changed} states where frozen takes the other branch"
    );
}

#[test]
fn across_a_false_crossing_in_helium_the_energy_is_smooth_where_frozen_jumps() {
    // Pure helium at log rho 8: the frozen form changes between the
    // extrapolated solid and the liquid at log T 6.837 and 7.736 (Gamma 39
    // and 5).
    let m = mix(&[1.0], &[2], &[4.0]);
    let rho = 1e8;
    let lt: Vec<f64> = (0..=1150).map(|k| 6.7 + 0.001 * f64::from(k)).collect();
    let mut frozen_phase = Vec::new();
    let mut ln_e = Vec::new();
    let mut d_ln_e = Vec::new();
    for &x in &lt {
        let t = 10f64.powf(x);
        let f = eval(&m, t, rho, None).expect("frozen");
        let d =
            eval(&m, t, rho, Some(SkyePhaseMode::default())).expect("default");
        assert!(gamma_mix(&m, rho, t) < BLUR_GAMMA_LO.0, "log T {x}");
        assert_eq!(d.res[I_PHASE], 0.0, "log T {x}");
        frozen_phase.push(f.res[I_PHASE]);
        ln_e.push(d.res[I_LN_E]);
        d_ln_e.push(d.d_dln_t[I_LN_E]);
    }
    let crossings = frozen_phase
        .windows(2)
        .filter(|w| (w[0] - 0.5) * (w[1] - 0.5) < 0.0)
        .count();
    assert!(crossings >= 2, "{crossings} frozen crossings on the path");
    // Central difference in ln T against the analytic derivative.
    let h = 0.001 * std::f64::consts::LN_10;
    for k in 1..lt.len() - 1 {
        let fd = (ln_e[k + 1] - ln_e[k - 1]) / (2.0 * h);
        let an = d_ln_e[k];
        assert!(
            (fd - an).abs() <= 1e-4 * an.abs(),
            "log T {}: fd {fd:e} analytic {an:e}",
            lt[k]
        );
    }
}

#[test]
fn the_gate_is_zero_and_one_beside_each_edge_and_c2_across_it() {
    let g = |x: f64| blur_gate(D3::var1(x));
    let (lo, hi) = (BLUR_GAMMA_LO, BLUR_GAMMA_HI);
    for x in [
        1.0,
        0.5 * lo.0,
        lo.0 * (1.0 - 1e-6),
        hi.1 * (1.0 + 1e-6),
        1e4,
    ] {
        assert_eq!(g(x).val, 0.0, "Gamma {x}");
    }
    for x in [lo.1, (lo.1 * hi.0).sqrt(), hi.0] {
        assert_eq!(g(x).val, 1.0, "Gamma {x}");
    }
    // At each edge the value and its first two derivatives in Gamma meet
    // the constant beside it.
    for (edge, outer) in [
        (BLUR_GAMMA_LO.0, 0.0),
        (BLUR_GAMMA_LO.1, 1.0),
        (BLUR_GAMMA_HI.0, 1.0),
        (BLUR_GAMMA_HI.1, 0.0),
    ] {
        for side in [-1.0, 1.0] {
            let w = g(edge * (1.0 + side * 1e-8));
            if w.val == outer {
                continue;
            }
            assert!((w.val - outer).abs() < 1e-12, "edge {edge} value");
            assert!(w.d1val1.abs() * edge < 1e-7, "edge {edge} slope");
            assert!(
                w.d2val1.abs() * edge * edge < 1e-3,
                "edge {edge} curvature"
            );
        }
    }
    // Monotone in each ramp.
    let mut prev = 0.0;
    for k in 0..=100 {
        let x = BLUR_GAMMA_LO.0
            * (BLUR_GAMMA_LO.1 / BLUR_GAMMA_LO.0).powf(f64::from(k) / 100.0);
        let w = g(x).val;
        assert!(w >= prev, "ramp at {x}");
        prev = w;
    }
}

#[test]
fn outside_the_ramps_energy_and_entropy_come_from_one_free_energy() {
    // de/dlnT = T ds/dlnT and de/dlnRho = T ds/dlnRho + P/rho at the
    // states where the smooth form differs from the frozen one, in the band
    // and below it; the ramps blend two results and are skipped.
    // Ion offsets are tested in `skye_ion_offsets.rs`; compare phase-gate
    // parity against frozen Skye with ion offsets off.
    let cfg = SkyeConfig {
        skye_use_ion_offsets: false,
        ..SkyeConfig::default()
    };
    let mut n_ramp = 0;
    let mut n_below = 0;
    let mut n_band = 0;
    for m in mixtures() {
        for i in 0..=120 {
            for j in 0..=80 {
                let rho = 10f64.powf(3.0 + 0.06 * f64::from(i));
                let t = 10f64.powf(5.0 + 0.05 * f64::from(j));
                let (Some(d), Some(s)) = (
                    eval(&m, t, rho, Some(SkyePhaseMode::default())),
                    eval(&m, t, rho, Some(SkyePhaseMode::Standard)),
                ) else {
                    continue;
                };
                let differs = [I_GRAD_AD, I_CP, I_CHI_T]
                    .iter()
                    .any(|&q| ((d.res[q] - s.res[q]) / s.res[q]).abs() > 1e-3);
                if !differs {
                    continue;
                }
                let g = skye_mean_coupling(
                    &cfg, t, rho, m.abar, m.zbar, &m.xa, &m.z, &m.a, &m.a,
                )
                .expect("Skye accepted the state");
                let w = blur_gate(D3::constant(g)).val;
                if w > 0.0 && w < 1.0 {
                    n_ramp += 1;
                    continue;
                }
                if g < BLUR_GAMMA_LO.1 {
                    n_below += 1;
                } else {
                    n_band += 1;
                }
                let e = d.res[I_LN_E].exp();
                let en = d.res[I_LN_S].exp();
                let p = d.res[I_LN_PGAS].exp();
                let de_t = e * d.d_dln_t[I_LN_E];
                let tds_t = t * en * d.d_dln_t[I_LN_S];
                let de_r = e * d.d_dlnd[I_LN_E];
                let tds_r = t * en * d.d_dlnd[I_LN_S];
                let at = format!(
                    "log rho {:.2} log T {:.2} Gamma {g:.1} phase {:.3e}",
                    rho.log10(),
                    t.log10(),
                    d.res[I_PHASE]
                );
                let scale_t = de_t.abs().max(tds_t.abs());
                assert!(
                    (de_t - tds_t).abs() <= 1e-8 * scale_t,
                    "{at}: dT {de_t:e} {tds_t:e}"
                );
                // Total pressure: Skye's free energy holds radiation.
                let p_tot = p + 7.565_733_250_331_1e-15 * t.powi(4) / 3.0;
                let lhs = de_r - tds_r - p_tot / rho;
                let scale_r = de_r.abs().max(tds_r.abs()).max(p_tot / rho);
                assert!(
                    lhs.abs() <= 1e-8 * scale_r,
                    "{at}: dRho {lhs:e} of {scale_r:e}"
                );
            }
        }
    }
    assert!(n_band > 300, "{n_band} band states");
    assert!(n_below > 300, "{n_below} states below the band");
    assert!(n_ramp > 10, "{n_ramp} ramp states skipped");
}
