// SPDX-License-Identifier: GPL-3.0-or-later
//! The smooth `Skye` phase form acts only in the coupling band of a real
//! melting line (`#2341`, [`spyres_next_eos::skye::blur_gate`]):
//! - outside it the default mode is the frozen `Skye` bit for bit, including
//!   the He/C/O state of an accreting white dwarf where the unrestricted
//!   blur gave `grad_ad` 0.77 against 0.43;
//! - the gate is `0` and `1` on either side of each edge and `C^2` across
//!   it;
//! - inside the band and across its edge the output comes from one free
//!   energy: `de = T ds` at fixed density and `de = T ds + P / rho^2 drho`
//!   at fixed temperature.

// Test-side state selection only (the grid and a textbook coupling), not
// engine arithmetic.
#![allow(clippy::many_single_char_names, clippy::disallowed_methods)]
// The gate returns exact 0 and 1 outside its ramps; the tests compare them
// exactly.
#![allow(clippy::float_cmp)]

use spyres_autodiff::AutoDiffReal2VarOrder3 as D3;
use spyres_eos::{
    get_skye_for_eosdt_into, EosEvalOutput, HelmTable, SkyeConfig, I_CHI_T,
    I_CP, I_GRAD_AD, I_LN_E, I_LN_PGAS, I_LN_S, I_PHASE, NUM_EOS_BASIC_RESULTS,
};
use spyres_next_eos::skye::{
    blur_gate, skye_phase_eval, BLUR_GAMMA_HI, BLUR_GAMMA_LO,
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
    let cfg = SkyeConfig::default();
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
fn outside_the_melting_band_the_default_is_the_frozen_skye_bit_for_bit() {
    // The accreting white dwarf's interface state (Gamma about 8).
    let m = he_co();
    let (t, rho) = (10f64.powf(7.833), 10f64.powf(8.190));
    let d = eval(&m, t, rho, Some(SkyePhaseMode::default())).expect("default");
    let f = eval(&m, t, rho, None).expect("frozen");
    assert_bits(&d, &f, "He/C/O interface");
    assert!(
        (d.res[I_GRAD_AD] - 0.426).abs() < 1e-3,
        "grad_ad {}",
        d.res[I_GRAD_AD]
    );
    // A grid over every mixture, at couplings clearly outside the band.
    let mut n = 0;
    for m in mixtures() {
        for i in 0..=40 {
            for j in 0..=27 {
                let rho = 10f64.powf(3.0 + 0.18 * f64::from(i));
                let t = 10f64.powf(5.0 + 0.15 * f64::from(j));
                let g = gamma_mix(&m, rho, t);
                if g > 0.95 * BLUR_GAMMA_LO.0 && g < 1.05 * BLUR_GAMMA_HI.1 {
                    continue;
                }
                let at = format!(
                    "log rho {:.2} log T {:.2} Gamma {g:.1}",
                    rho.log10(),
                    t.log10()
                );
                match (
                    eval(&m, t, rho, Some(SkyePhaseMode::default())),
                    eval(&m, t, rho, None),
                ) {
                    (Some(d), Some(f)) => assert_bits(&d, &f, &at),
                    (None, None) => {}
                    _ => panic!("{at}: only one of the two refuses the state"),
                }
                n += 1;
            }
        }
    }
    assert!(n > 4000, "{n} states compared");
}

#[test]
fn the_gate_is_zero_and_one_beside_each_edge_and_c2_across_it() {
    let g = |x: f64| blur_gate(D3::var1(x));
    for x in [1.0, 50.0, 99.9, 2000.1, 1e4] {
        assert_eq!(g(x).val, 0.0, "Gamma {x}");
    }
    for x in [115.0, 175.0, 500.0, 1000.0] {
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
fn across_the_band_and_its_edge_energy_and_entropy_come_from_one_free_energy() {
    // de/dlnT = T ds/dlnT and de/dlnRho = T ds/dlnRho + P/rho at the
    // states where the smooth form differs from the frozen one.
    let mut n_ramp = 0;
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
                let g = gamma_mix(&m, rho, t);
                if g < BLUR_GAMMA_LO.1 {
                    n_ramp += 1;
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
    assert!(n_ramp > 0, "{n_ramp} ramp states");
}
