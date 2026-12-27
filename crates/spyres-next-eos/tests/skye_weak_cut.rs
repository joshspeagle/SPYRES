// SPDX-License-Identifier: GPL-3.0-or-later
//! The weak-coupling cut of the `Skye` liquid (#2225) leaves every output
//! bit unchanged: with and without it, on a grid of log T 6.5-9.5 and
//! log rho -4 to 11, for pure compositions of every charge 1-28 (and two
//! isotopes), stellar mixtures with trace heavy species, mixtures around
//! the hydrogen limit and random mixtures from an explicit seed. A check on
//! these points, not a proof.

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use spyres_eos::{EosConfig, EosEvalOutput, HelmTable};
use spyres_next_eos::skye::{skye_liquid_cut, SkyeResult, SolidConst, WeakCut};

/// `(Z, A)`: charges 1-28 with a common isotope, then 3He, 22Ne and the
/// free neutron.
const SPECIES: [(usize, f64); 31] = [
    (1, 1.0),
    (2, 4.0),
    (3, 7.0),
    (4, 9.0),
    (5, 11.0),
    (6, 12.0),
    (7, 14.0),
    (8, 16.0),
    (9, 19.0),
    (10, 20.0),
    (11, 23.0),
    (12, 24.0),
    (13, 27.0),
    (14, 28.0),
    (15, 31.0),
    (16, 32.0),
    (17, 35.0),
    (18, 36.0),
    (19, 39.0),
    (20, 40.0),
    (21, 45.0),
    (22, 48.0),
    (23, 51.0),
    (24, 52.0),
    (25, 55.0),
    (26, 56.0),
    (27, 59.0),
    (28, 58.0),
    (2, 3.0),
    (10, 22.0),
    (0, 1.0),
];
const N: usize = SPECIES.len();

/// Mass fractions by `(species index, X)`, normalised.
fn mix(parts: &[(usize, f64)]) -> [f64; N] {
    let mut x = [0.0; N];
    for &(k, v) in parts {
        x[k] += v;
    }
    let s: f64 = x.iter().sum();
    x.map(|v| v / s)
}

fn compositions() -> Vec<[f64; N]> {
    let mut c: Vec<[f64; N]> = (0..N - 1).map(|k| mix(&[(k, 1.0)])).collect();
    // Solar-like, helium-rich, CO, ONe, Si-Fe, an approx21-like late core
    // with free neutrons and protons.
    c.push(mix(&[
        (0, 0.70),
        (1, 0.28),
        (5, 0.003),
        (6, 0.001),
        (7, 0.01),
        (9, 0.002),
        (11, 0.001),
        (13, 0.001),
        (25, 0.002),
    ]));
    c.push(mix(&[
        (1, 0.98),
        (5, 0.003),
        (6, 0.012),
        (7, 0.002),
        (25, 0.003),
    ]));
    c.push(mix(&[(5, 0.5), (7, 0.48), (9, 0.015), (11, 0.005)]));
    c.push(mix(&[(7, 0.6), (9, 0.35), (11, 0.05)]));
    c.push(mix(&[(13, 0.5), (15, 0.2), (25, 0.3)]));
    c.push(mix(&[
        (1, 0.01),
        (5, 0.01),
        (7, 0.05),
        (9, 0.05),
        (11, 0.05),
        (13, 0.3),
        (15, 0.2),
        (17, 0.05),
        (19, 0.05),
        (21, 0.02),
        (23, 0.02),
        (25, 0.17),
        (27, 0.01),
        (30, 1e-4),
        (0, 1e-4),
    ]));
    // Trace heavy species in helium, hydrogen and CO.
    for t in [1e-6, 1e-4, 1e-2] {
        c.push(mix(&[(1, 1.0 - t), (25, t)]));
        c.push(mix(&[(0, 1.0 - t), (25, t)]));
        c.push(mix(&[(5, 0.5 - t), (7, 0.5 - t), (11, t), (25, t)]));
    }
    // Hydrogen number fractions on both sides of the 0.1 limit.
    for xh in [0.01, 0.02, 0.025, 0.03, 0.05, 0.1] {
        c.push(mix(&[(0, xh), (1, 1.0 - xh)]));
    }
    let mut s: u64 = 0x2225_5EED;
    let mut r = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..100 {
        let mut x = [0.0; N];
        for v in &mut x {
            *v = if r() < 0.6 {
                0.0
            } else {
                spyres_math::exp10(-6.0 * r())
            };
        }
        if x.iter().sum::<f64>() > 0.0 {
            let s: f64 = x.iter().sum();
            c.push(x.map(|v| v / s));
        }
    }
    c
}

fn bits(o: &EosEvalOutput) -> Vec<u64> {
    o.res
        .iter()
        .chain(&o.d_dlnd)
        .chain(&o.d_dln_t)
        .chain(o.d_dxa.iter().flatten())
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn weak_coupling_cut_leaves_every_output_bit_unchanged_on_the_grid() {
    let ht = HelmTable::builtin().expect("HELM table");
    let cfg = EosConfig::default().skye;
    let z: Vec<usize> = SPECIES.iter().map(|s| s.0).collect();
    let w: Vec<f64> = SPECIES.iter().map(|s| s.1).collect();
    let sc: Vec<SolidConst> = SPECIES
        .iter()
        .map(|&(z, a)| SolidConst::new(z as f64, a))
        .collect();
    let (mut a, mut b) = (EosEvalOutput::zeros(0), EosEvalOutput::zeros(0));
    let (mut points, mut liquid, mut taken) = (0usize, 0usize, 0usize);
    for x in &compositions() {
        let inv: f64 = x.iter().zip(&w).map(|(x, a)| x / a).sum();
        let abar = 1.0 / inv;
        let zbar = abar
            * x.iter()
                .zip(&w)
                .zip(&z)
                .map(|((x, a), &z)| x * z as f64 / a)
                .sum::<f64>();
        for it in 0..=60 {
            let t = spyres_math::exp10(6.5 + 0.05 * f64::from(it));
            for ir in 0..=150 {
                let rho = spyres_math::exp10(-4.0 + 0.1 * f64::from(ir));
                let run = |cut, out: &mut EosEvalOutput| {
                    skye_liquid_cut(
                        &cfg, ht, t, rho, abar, zbar, x, &z, &w, &w, &sc, true,
                        100.0, cut, out,
                    )
                    .map_err(|e| e.to_string())
                };
                let on = run(WeakCut::On, &mut a);
                let off = run(WeakCut::Off, &mut b);
                assert_eq!(on, off, "outcome at T {t:e}, rho {rho:e}, x {x:?}");
                if on == Ok(SkyeResult::Liquid) {
                    assert_eq!(
                        bits(&a),
                        bits(&b),
                        "bits at T {t:e}, rho {rho:e}"
                    );
                    liquid += 1;
                }
                if run(WeakCut::Only, &mut a) == Ok(SkyeResult::Liquid) {
                    taken += 1;
                }
                points += 1;
            }
        }
    }
    eprintln!("points {points}, liquid {liquid}, cut taken {taken}");
    assert!(
        taken > points / 10,
        "cut taken at {taken} of {points} points"
    );
}
