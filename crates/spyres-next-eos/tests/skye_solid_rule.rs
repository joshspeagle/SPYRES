// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's two `Skye` solid mixing rules (`Skye_solid_mixing_rule`, `'PC'`
//! or `'Ogata'`, `skye_coulomb_solid.f90:332-339`) on the engine's smooth
//! phase form ([`spyres_next_eos::SkyePhaseMode::SmoothBlur`]):
//! - outside the melting band, under `'Ogata'`, the default is the frozen
//!   `Skye` bit for bit wherever MESA's `min` takes the fitted branch, and
//!   that branch elsewhere, as under `'PC'`; the rule changes the solid;
//! - the controls with `'Ogata'` keep the fast paths and the smooth form
//!   ([`FastEos::smooth_blur_bypassed`] is `false`), and give `'PC'`'s
//!   bits in the liquid below the band;
//! - at the centre of a cooling `0.6 Msun` carbon-oxygen white dwarf
//!   reaching the `'Ogata'` melting line (`Gamma` near 209), the energy
//!   is smooth in `T`, where the frozen cascade's `min(dF_liq, dF_sol)`
//!   jumps.

// Test-side state selection only (a grid and a textbook coupling), not
// engine arithmetic.
#![allow(clippy::many_single_char_names, clippy::disallowed_methods)]
#![allow(clippy::float_cmp)]

use spyres_chem::NuclideCatalog;
use spyres_eos::{
    get_skye_for_eosdt_into, EosConfig, EosEvalOutput, HelmTable, SkyeConfig,
    SkyeSolidMixingRule, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E, I_PHASE,
    NUM_EOS_BASIC_RESULTS,
};
use spyres_next_eos::skye::{skye_phase_eval, BLUR_GAMMA_HI, BLUR_GAMMA_LO};
use spyres_next_eos::{FastEos, SkyePhaseMode};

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

/// Mixtures of more than one charge, where the rule acts.
fn mixtures() -> Vec<Mix> {
    vec![
        mix(&[0.5, 0.5], &[6, 8], &[12.0, 16.0]),
        mix(&[0.30, 0.68, 0.02], &[6, 8, 10], &[12.0, 16.0, 22.0]),
        mix(
            &[0.70155, 0.20897, 0.06662, 0.01918, 0.00366],
            &[2, 6, 8, 10, 12],
            &[4.0, 12.0, 16.0, 20.0, 24.0],
        ),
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

fn skye(rule: SkyeSolidMixingRule) -> SkyeConfig {
    // Ion offsets are tested in `skye_ion_offsets.rs`; compare solid-rule
    // parity against frozen Skye with ion offsets off.
    SkyeConfig {
        skye_solid_mixing_rule: rule,
        skye_use_ion_offsets: false,
        ..SkyeConfig::default()
    }
}

/// The default smooth form (`Some`) or the frozen `Skye` (`None`) under
/// `cfg`; `None` where `Skye` refuses the state.
fn eval(
    cfg: &SkyeConfig,
    m: &Mix,
    t: f64,
    rho: f64,
    smooth: bool,
) -> Option<EosEvalOutput> {
    let ht = HelmTable::builtin().expect("builtin HELM");
    let mut o = EosEvalOutput::zeros(m.xa.len());
    let ok = if smooth {
        skye_phase_eval(
            cfg,
            ht,
            t,
            rho,
            m.abar,
            m.zbar,
            &m.xa,
            &m.z,
            &m.a,
            &m.a,
            SkyePhaseMode::default(),
            &mut o,
        )
        .is_ok()
    } else {
        get_skye_for_eosdt_into(
            cfg, ht, t, rho, m.abar, m.zbar, &m.xa, &m.z, &m.a, &m.a, &mut o,
        )
        .is_ok()
    };
    ok.then_some(o)
}

fn same_bits(a: &EosEvalOutput, b: &EosEvalOutput) -> bool {
    (0..NUM_EOS_BASIC_RESULTS).all(|ch| {
        a.res[ch].to_bits() == b.res[ch].to_bits()
            && a.d_dln_t[ch].to_bits() == b.d_dln_t[ch].to_bits()
            && a.d_dlnd[ch].to_bits() == b.d_dlnd[ch].to_bits()
    })
}

#[test]
fn under_ogata_outside_the_band_the_default_is_frozen_where_it_takes_the_fitted_branch(
) {
    let (ogata, pc) = (
        skye(SkyeSolidMixingRule::Ogata),
        skye(SkyeSolidMixingRule::Pc),
    );
    let (mut n_same, mut n_changed, mut n_rule) = (0, 0, 0);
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
                let (Some(d), Some(f)) = (
                    eval(&ogata, &m, t, rho, true),
                    eval(&ogata, &m, t, rho, false),
                ) else {
                    continue;
                };
                if f.res[I_PHASE] == fitted {
                    assert!(same_bits(&d, &f), "{at}");
                    n_same += 1;
                } else {
                    assert_eq!(d.res[I_PHASE], fitted, "{at}");
                    for q in [I_LATENT_DDLNT, I_LATENT_DDLNRHO] {
                        assert_eq!(d.res[q], 0.0, "{at} latent");
                    }
                    n_changed += 1;
                }
                if fitted == 1.0 {
                    let p = eval(&pc, &m, t, rho, true).expect("PC");
                    if p.res[I_LN_E] != d.res[I_LN_E] {
                        n_rule += 1;
                    }
                }
            }
        }
    }
    eprintln!(
        "{n_same} equal to frozen, {n_changed} on the fitted branch, \
         {n_rule} solid states where the rule changes the energy"
    );
    assert!(n_same > 1000, "{n_same} states equal to frozen");
    assert!(n_rule > 100, "{n_rule} solid states changed by the rule");
}

/// Frozen chemical ids of `names`.
fn ids(names: &[&str]) -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    names
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect()
}

fn fast(rule: SkyeSolidMixingRule, ids: &[usize]) -> FastEos {
    let mut cfg = EosConfig::default();
    cfg.skye.skye_solid_mixing_rule = rule;
    FastEos::with_config(ids.to_vec(), cfg).expect("EOS")
}

#[test]
fn the_ogata_controls_keep_the_fast_paths_and_pcs_bits_in_the_liquid() {
    let ids = ids(&["c12", "o16", "ne22"]);
    let xa = [0.30, 0.68, 0.02];
    let m = mix(&xa, &[6, 8, 10], &[12.0, 16.0, 22.0]);
    let ogata = fast(SkyeSolidMixingRule::Ogata, &ids);
    let pc = fast(SkyeSolidMixingRule::Pc, &ids);
    assert!(!ogata.smooth_blur_bypassed());
    let mut liquid = 0;
    for i in 0..=30 {
        for j in 0..=20 {
            let ln_rho = (2.0 + 0.25 * f64::from(i)) * std::f64::consts::LN_10;
            let ln_t = (5.5 + 0.15 * f64::from(j)) * std::f64::consts::LN_10;
            if gamma_mix(&m, ln_rho.exp(), ln_t.exp()) >= 0.95 * BLUR_GAMMA_LO.0
            {
                continue;
            }
            let o = ogata.eval_zone(ln_rho, ln_t, &xa, 0).expect("Ogata");
            let p = pc.eval_zone(ln_rho, ln_t, &xa, 0).expect("PC");
            assert_eq!(o.route, p.route, "{i} {j}");
            // By bits: results a table zone does not hold are NaN in both.
            let bits = |v: &[f64]| -> Vec<u64> {
                v.iter().map(|x| x.to_bits()).collect()
            };
            assert_eq!(bits(&o.res), bits(&p.res), "{i} {j}");
            assert_eq!(bits(&o.d_dln_t), bits(&p.d_dln_t), "{i} {j}");
            assert_eq!(bits(&o.d_dlnd), bits(&p.d_dlnd), "{i} {j}");
            liquid += 1;
        }
    }
    assert!(liquid > 300, "{liquid} liquid states");
}

#[test]
fn at_a_white_dwarf_centre_on_the_ogata_melting_line_the_energy_is_smooth_where_frozen_jumps(
) {
    // The centre of wd_cool_0.6M near log Teff 3.816 (log rho 6.6035,
    // log T 6.5828, Gamma 209): C 0.30, O 0.67, Ne22 0.021 and traces.
    let ids = ids(&[
        "h1", "he3", "he4", "c12", "n14", "o16", "o18", "ne20", "ne22", "mg24",
        "si28",
    ]);
    let xa = [
        2.0e-40, 1.6e-22, 2.8e-17, 0.300_887, 1.5e-15, 0.672_357, 3.4e-12,
        1.932_5e-3, 2.074_9e-2, 7.904e-4, 3.283_7e-3,
    ];
    let ln_rho = 6.6035 * std::f64::consts::LN_10;
    let ln_t0 = 6.5828 * std::f64::consts::LN_10;
    let smooth = fast(SkyeSolidMixingRule::Ogata, &ids);
    let mut cfg = EosConfig::default();
    cfg.skye.skye_solid_mixing_rule = SkyeSolidMixingRule::Ogata;
    // Any other non-default control sends every zone to the frozen
    // cascade.
    cfg.skye.mass_fraction_limit_for_skye *= 1.0 + 1e-12;
    let frozen = FastEos::with_config(ids.clone(), cfg).expect("EOS");
    let h = 1e-4;
    let (mut worst_smooth, mut worst_frozen, mut phases) =
        (0.0_f64, 0.0_f64, Vec::new());
    for k in -200..=200 {
        let ln_t = ln_t0 + h * f64::from(k);
        for (eos, worst) in
            [(&smooth, &mut worst_smooth), (&frozen, &mut worst_frozen)]
        {
            let at = |x: f64| eos.eval_zone(ln_rho, x, &xa, 0).expect("EOS");
            let (lo, mid, hi) = (at(ln_t - h), at(ln_t), at(ln_t + h));
            let fd = (hi.res[I_LN_E] - lo.res[I_LN_E]) / (2.0 * h);
            let an = mid.d_dln_t[I_LN_E];
            *worst = worst.max((fd - an).abs() / an.abs());
        }
        phases.push(
            smooth.eval_zone(ln_rho, ln_t, &xa, 0).expect("EOS").res[I_PHASE],
        );
    }
    let (lo, hi) = phases
        .iter()
        .fold((1.0_f64, 0.0_f64), |(a, b), &p| (a.min(p), b.max(p)));
    eprintln!(
        "phase {lo:.3} to {hi:.3}; worst |fd - d|/|d| smooth {worst_smooth:e} \
         frozen {worst_frozen:e}"
    );
    assert!(lo < 0.2 && hi > 0.8, "the path crosses the melting line");
    assert!(worst_frozen > 1.0, "the frozen energy jumps");
    assert!(worst_smooth <= 1e-4, "smooth energy: {worst_smooth:e}");
}

/// Entropy per ion in units of `k_B` from `ln S` (erg g^-1 K^-1) at mean
/// mass number `abar`.
fn s_per_ion(o: &EosEvalOutput, abar: f64) -> f64 {
    const AMU: f64 = 1.660_539_066_6e-24;
    const K_B: f64 = 1.380_649e-16;
    o.res[spyres_eos::I_LN_S].exp() * abar * AMU / K_B
}

#[test]
fn freezing_releases_the_same_latent_heat_on_the_smooth_form_as_frozen_under_both_rules(
) {
    // Cooling at fixed density and composition from the last state the
    // frozen form calls wholly liquid to the first it calls wholly solid:
    // the frozen entropy jumps at the crossing of `dF_liq` and `dF_sol`,
    // the smooth one spreads the drop over the blur. The drop between the
    // two ends, and the energy (`de = T ds` at fixed density), must agree.
    let m = mix(&[0.30, 0.68, 0.02], &[6, 8, 10], &[12.0, 16.0, 22.0]);
    for rule in [SkyeSolidMixingRule::Pc, SkyeSolidMixingRule::Ogata] {
        let cfg = skye(rule);
        for log_rho in [6.0, 6.6] {
            let rho = 10f64.powf(log_rho);
            let path: Vec<f64> =
                (0..=12000).map(|k| 7.0 - 1e-4 * f64::from(k)).collect();
            let frozen: Vec<EosEvalOutput> = path
                .iter()
                .map(|&lt| {
                    eval(&cfg, &m, 10f64.powf(lt), rho, false).expect("frozen")
                })
                .collect();
            let first_solid = frozen
                .iter()
                .position(|o| o.res[I_PHASE] == 1.0)
                .expect("the path freezes");
            let last_liquid = frozen[..first_solid]
                .iter()
                .rposition(|o| o.res[I_PHASE] == 0.0)
                .expect("liquid before");
            let (lo, hi) = (path[first_solid], path[last_liquid]);
            let smooth = |lt: f64| {
                eval(&cfg, &m, 10f64.powf(lt), rho, true).expect("smooth")
            };
            let (s_hi, s_lo) = (smooth(hi), smooth(lo));
            let ds_smooth = s_per_ion(&s_hi, m.abar) - s_per_ion(&s_lo, m.abar);
            let ds_frozen = s_per_ion(&frozen[last_liquid], m.abar)
                - s_per_ion(&frozen[first_solid], m.abar);
            let de = |a: &EosEvalOutput, b: &EosEvalOutput| {
                a.res[I_LN_E].exp() - b.res[I_LN_E].exp()
            };
            let (de_smooth, de_frozen) = (
                de(&s_hi, &s_lo),
                de(&frozen[last_liquid], &frozen[first_solid]),
            );
            // The frozen jump: the largest drop between neighbours.
            let jump = frozen[last_liquid..=first_solid]
                .windows(2)
                .map(|w| s_per_ion(&w[0], m.abar) - s_per_ion(&w[1], m.abar))
                .fold(0.0_f64, f64::max);
            eprintln!(
                "{rule:?} log rho {log_rho}: log T {hi:.4} to {lo:.4}, dS \
                 smooth {ds_smooth:.6} frozen {ds_frozen:.6} kB/ion \
                 (difference {:e}), frozen jump {jump:.4} kB/ion, dE \
                 relative difference {:e}",
                ds_smooth - ds_frozen,
                (de_smooth - de_frozen) / de_frozen
            );
            assert!(jump > 0.1, "a latent heat on the path");
            assert!(
                (ds_smooth - ds_frozen).abs() <= 1e-6,
                "{rule:?} {log_rho}"
            );
            assert!(
                ((de_smooth - de_frozen) / de_frozen).abs() <= 1e-9,
                "{rule:?} {log_rho}"
            );
        }
    }
}
