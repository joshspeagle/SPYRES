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
                    let max_rz =
                        m.z.iter()
                            .flat_map(|&zi| m.z.iter().map(move |&zj| (zi, zj)))
                            .filter(|&(zi, zj)| zi > 0 && zj >= zi)
                            .map(|(zi, zj)| zj as f64 / zi as f64)
                            .fold(1.0_f64, f64::max);
                    if max_rz <= 4.0 {
                        assert!(same_bits(&d, &f), "{at}");
                        n_same += 1;
                    } else if fitted == 0.0 {
                        // In `mixtures()[2]` (max R_Z = 6 > 4), `df_sol` uses PC
                        // fallback while frozen `spyres-eos` keeps Ogata; when
                        // `f` is barely inside `decide_phase`'s blur margin,
                        // channels `17..=18` (`latent_ddln_{T,rho}`) can differ
                        // while all thermodynamic channels match bit-for-bit.
                        assert_eq!(d.res[I_PHASE], fitted, "{at}");
                        for ch in 0..I_LATENT_DDLNT {
                            assert_eq!(
                                d.res[ch].to_bits(),
                                f.res[ch].to_bits(),
                                "{at} ch {ch}"
                            );
                            assert_eq!(
                                d.d_dln_t[ch].to_bits(),
                                f.d_dln_t[ch].to_bits(),
                                "{at} dlnT ch {ch}"
                            );
                            assert_eq!(
                                d.d_dlnd[ch].to_bits(),
                                f.d_dlnd[ch].to_bits(),
                                "{at} dlnd ch {ch}"
                            );
                        }
                    } else {
                        // Solid with pair charge ratio R_Z > 4 falls back to
                        // PC in `spyres-next-eos` while frozen `spyres-eos`
                        // keeps Ogata (#2465).
                        assert_eq!(d.res[I_PHASE], fitted, "{at}");
                        assert!(d.res[I_LN_E].is_finite(), "{at}");
                    }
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
    let cat = NuclideCatalog::builtin_ref();
    let props = spyres_chem::composition::SpeciesProps::from_catalog(cat, &ids)
        .expect("props");
    let comp = spyres_chem::composition::get_composition_info_from_props(
        &props, &xa, true,
    );
    let ht = HelmTable::builtin().expect("builtin HELM");
    let frozen_cfg = skye(SkyeSolidMixingRule::Ogata);
    let h = 1e-4;
    let (mut worst_smooth, mut worst_frozen, mut phases) =
        (0.0_f64, 0.0_f64, Vec::new());
    for k in -200..=200 {
        let ln_t = ln_t0 + h * f64::from(k);
        let at_s = |x: f64| smooth.eval_zone(ln_rho, x, &xa, 0).expect("EOS");
        let (lo, mid, hi) = (at_s(ln_t - h), at_s(ln_t), at_s(ln_t + h));
        let fd = (hi.res[I_LN_E] - lo.res[I_LN_E]) / (2.0 * h);
        let an = mid.d_dln_t[I_LN_E];
        worst_smooth = worst_smooth.max((fd - an).abs() / an.abs());
        phases.push(mid.res[I_PHASE]);

        let at_f = |x: f64| {
            let mut o = EosEvalOutput::zeros(xa.len());
            get_skye_for_eosdt_into(
                &frozen_cfg,
                ht,
                x.exp(),
                ln_rho.exp(),
                comp.abar,
                comp.zbar,
                &xa,
                &props.z_int,
                &props.w,
                &props.a,
                &mut o,
            )
            .expect("frozen Skye");
            o
        };
        let (flo, fmid, fhi) = (at_f(ln_t - h), at_f(ln_t), at_f(ln_t + h));
        let ffd = (fhi.res[I_LN_E] - flo.res[I_LN_E]) / (2.0 * h);
        let fan = fmid.d_dln_t[I_LN_E];
        worst_frozen = worst_frozen.max((ffd - fan).abs() / fan.abs());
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

#[test]
fn ogata_r7_matches_pc_bits_and_r_le_4_matches_frozen_on_full_eos_paths() {
    let ht = HelmTable::builtin().expect("builtin HELM");
    let (ogata, pc) = (
        skye(SkyeSolidMixingRule::Ogata),
        skye(SkyeSolidMixingRule::Pc),
    );
    let rho = 10f64.powf(7.5);
    let t = 10f64.powf(6.0);

    // 1. R = 7 (He-Si, Z=2,14), aj = 0.776: exact PC bits on skye_phase_eval
    //    (D3 solid path) and FastEos (Standard + SmoothBlur).
    let xa_he_si = {
        let m_he = (1.0 - 0.776) * 4.0;
        let m_si = 0.776 * 28.0;
        [m_he / (m_he + m_si), m_si / (m_he + m_si)]
    };
    let m7 = mix(&xa_he_si, &[2, 14], &[4.0, 28.0]);
    for mode in [SkyePhaseMode::Standard, SkyePhaseMode::default()] {
        let (mut oo, mut op) =
            (EosEvalOutput::zeros(2), EosEvalOutput::zeros(2));
        skye_phase_eval(
            &ogata, ht, t, rho, m7.abar, m7.zbar, &m7.xa, &m7.z, &m7.a, &m7.a,
            mode, &mut oo,
        )
        .expect("ogata");
        skye_phase_eval(
            &pc, ht, t, rho, m7.abar, m7.zbar, &m7.xa, &m7.z, &m7.a, &m7.a,
            mode, &mut op,
        )
        .expect("pc");
        assert_eq!(oo.res[I_PHASE], 1.0, "solid at log rho 7.5, log T 6.0");
        assert!(oo.res[I_LN_E].is_finite());
        assert!(same_bits(&oo, &op), "{mode:?} R=7 must match PC bits");
    }
    let ids7 = ids(&["he4", "si28"]);
    let ln_rho = 7.5 * std::f64::consts::LN_10;
    let ln_t = 6.0 * std::f64::consts::LN_10;
    for mode in [SkyePhaseMode::Standard, SkyePhaseMode::default()] {
        let fo = fast(SkyeSolidMixingRule::Ogata, &ids7).with_phase_mode(mode);
        let fp = fast(SkyeSolidMixingRule::Pc, &ids7).with_phase_mode(mode);
        let o = fo
            .eval_zone(ln_rho, ln_t, &xa_he_si, 0)
            .expect("FastEos ogata");
        let p = fp
            .eval_zone(ln_rho, ln_t, &xa_he_si, 0)
            .expect("FastEos pc");
        assert_eq!(o.res[I_PHASE], 1.0, "{mode:?} solid");
        let bits =
            |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };
        assert_eq!(bits(&o.res), bits(&p.res), "{mode:?} FastEos res");
        assert_eq!(bits(&o.d_dln_t), bits(&p.d_dln_t), "{mode:?} FastEos dlnT");
        assert_eq!(bits(&o.d_dlnd), bits(&p.d_dlnd), "{mode:?} FastEos dlnd");
    }

    // 2. R = 4/3 (C-O, Z=6,8) and R = 4 (He-O, Z=2,8): exact frozen Ogata bits
    //    outside the blur band (log rho 8.5, log T 5.8 -> Gamma_mix > 2000)
    //    and on Standard mode at (7.5, 6.0).
    for (zs, aa) in [([6, 8], [12.0, 16.0]), ([2, 8], [4.0, 16.0])] {
        let m = mix(&[0.4, 0.6], &zs, &aa);
        let d_hi = eval(&ogata, &m, 10f64.powf(5.8), 10f64.powf(8.5), true)
            .expect("smooth ogata");
        let f_hi = eval(&ogata, &m, 10f64.powf(5.8), 10f64.powf(8.5), false)
            .expect("frozen ogata");
        assert_eq!(f_hi.res[I_PHASE], 1.0, "{zs:?} solid");
        assert!(
            same_bits(&d_hi, &f_hi),
            "{zs:?} must keep frozen Ogata bits above blur band"
        );
        let mut d_std = EosEvalOutput::zeros(m.xa.len());
        skye_phase_eval(
            &ogata,
            ht,
            t,
            rho,
            m.abar,
            m.zbar,
            &m.xa,
            &m.z,
            &m.a,
            &m.a,
            SkyePhaseMode::Standard,
            &mut d_std,
        )
        .expect("std ogata");
        let f = eval(&ogata, &m, t, rho, false).expect("frozen ogata");
        assert_eq!(f.res[I_PHASE], 1.0, "{zs:?} solid");
        assert!(
            same_bits(&d_std, &f),
            "{zs:?} must keep frozen Ogata bits in Standard mode"
        );
    }

    // 3. Finite-difference derivative check for R = 7 (He-Si, aj = 0.776) and
    //    a mixed R <= 4 + R > 4 composition (He-C-O-Si, Z=2,6,8,14).
    let mixed = mix(
        &[0.10, 0.30, 0.30, 0.30],
        &[2, 6, 8, 14],
        &[4.0, 12.0, 16.0, 28.0],
    );
    let h = 1.0e-5_f64;
    for (label, m) in [("He-Si R=7", &m7), ("He-C-O-Si mixed", &mixed)] {
        let eval_at = |t_v: f64, r_v: f64| {
            let mut o = EosEvalOutput::zeros(m.xa.len());
            skye_phase_eval(
                &ogata,
                ht,
                t_v,
                r_v,
                m.abar,
                m.zbar,
                &m.xa,
                &m.z,
                &m.a,
                &m.a,
                SkyePhaseMode::default(),
                &mut o,
            )
            .expect("eval");
            o
        };
        let eval_pc = |t_v: f64, r_v: f64| {
            let mut o = EosEvalOutput::zeros(m.xa.len());
            skye_phase_eval(
                &pc,
                ht,
                t_v,
                r_v,
                m.abar,
                m.zbar,
                &m.xa,
                &m.z,
                &m.a,
                &m.a,
                SkyePhaseMode::default(),
                &mut o,
            )
            .expect("eval pc");
            o
        };
        let mid = eval_at(t, rho);
        let mid_pc = eval_pc(t, rho);
        assert_eq!(mid.res[I_PHASE], 1.0, "{label} solid");
        let t_lo = eval_at(t * (-h).exp(), rho);
        let t_hi = eval_at(t * h.exp(), rho);
        let r_lo = eval_at(t, rho * (-h).exp());
        let r_hi = eval_at(t, rho * h.exp());
        for (cname, ch) in [
            ("lnP", spyres_eos::I_LN_PGAS),
            ("lnE", I_LN_E),
            ("lnS", spyres_eos::I_LN_S),
        ] {
            let fd_t = (t_hi.res[ch] - t_lo.res[ch]) / (2.0 * h);
            let an_t = mid.d_dln_t[ch];
            let err_t = (fd_t - an_t).abs() / an_t.abs().max(1.0);

            let fd_r = (r_hi.res[ch] - r_lo.res[ch]) / (2.0 * h);
            let an_r = mid.d_dlnd[ch];
            let err_r = (fd_r - an_r).abs() / an_r.abs().max(1.0);

            let t_lo_p = eval_pc(t * (-h).exp(), rho);
            let t_hi_p = eval_pc(t * h.exp(), rho);
            let fd_t_p = (t_hi_p.res[ch] - t_lo_p.res[ch]) / (2.0 * h);
            let err_t_p = (fd_t_p - mid_pc.d_dln_t[ch]).abs()
                / mid_pc.d_dln_t[ch].abs().max(1.0);
            let r_lo_p = eval_pc(t, rho * (-h).exp());
            let r_hi_p = eval_pc(t, rho * h.exp());
            let fd_r_p = (r_hi_p.res[ch] - r_lo_p.res[ch]) / (2.0 * h);
            let err_r_p = (fd_r_p - mid_pc.d_dlnd[ch]).abs()
                / mid_pc.d_dlnd[ch].abs().max(1.0);
            eprintln!(
                "{label} {cname}: err_t={err_t:.3e} (pc={err_t_p:.3e}, an_t={an_t:.4e}, fd_t={fd_t:.4e}) err_r={err_r:.3e} (pc={err_r_p:.3e}, an_r={an_r:.4e})"
            );
            if ch == spyres_eos::I_LN_S {
                // Degenerate-electron HELM table `ln S` FD offset is identical
                // under both rules; assert exact bit parity with PC for R=7
                // and tight agreement on mixed.
                assert!(err_t < 1.0e-3, "{label} {cname} d/dlnT {err_t:e}");
                assert!(err_r < 1.0e-6, "{label} {cname} d/dlnRho {err_r:e}");
                if label == "He-Si R=7" {
                    assert_eq!(err_t.to_bits(), err_t_p.to_bits());
                    assert_eq!(err_r.to_bits(), err_r_p.to_bits());
                }
            } else {
                assert!(err_t < 1.0e-7, "{label} {cname} d/dlnT {err_t:e}");
                assert!(err_r < 1.0e-7, "{label} {cname} d/dlnRho {err_r:e}");
            }
        }
    }

    // 4. Zero-abundance species alongside an R > 4 pair stays finite on
    //    `skye_phase_eval` (D3 path).
    for xa_z in [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.224, 0.776, 0.0]] {
        let mz = mix(&xa_z, &[2, 14, 16], &[4.0, 28.0, 32.0]);
        let mut oz = EosEvalOutput::zeros(mz.xa.len());
        skye_phase_eval(
            &ogata,
            ht,
            t,
            rho,
            mz.abar,
            mz.zbar,
            &mz.xa,
            &mz.z,
            &mz.a,
            &mz.a,
            SkyePhaseMode::default(),
            &mut oz,
        )
        .expect("zero-abundance eval");
        assert!(oz.res[I_LN_E].is_finite(), "{xa_z:?}");
        assert!(oz.d_dln_t[I_LN_E].is_finite(), "{xa_z:?}");
        assert!(oz.d_dlnd[I_LN_E].is_finite(), "{xa_z:?}");
    }
}

#[test]
fn ogata_refuses_non_default_eos_config_and_eval_zone_with_dxa() {
    let ids = ids(&["he4", "si28"]);
    let mut cfg = EosConfig::default();
    cfg.skye.skye_solid_mixing_rule = SkyeSolidMixingRule::Ogata;
    cfg.pc.log_rho2_pc_limit *= 1.0 + 1e-12;
    let err = FastEos::with_config(ids.clone(), cfg)
        .expect_err("Ogata + !shortcuts must refuse")
        .to_string();
    assert!(
        err.contains("logRho2_PC_limit"),
        "expected offending control name in error: {err}"
    );

    let eos = fast(SkyeSolidMixingRule::Ogata, &ids);
    let err_dxa = eos
        .eval_zone_with_dxa(
            7.5 * std::f64::consts::LN_10,
            6.0 * std::f64::consts::LN_10,
            &[0.1, 0.9],
            0,
        )
        .expect_err("Ogata eval_zone_with_dxa must refuse")
        .to_string();
    assert!(
        err_dxa.contains("eval_zone_with_dxa"),
        "expected eval_zone_with_dxa in error: {err_dxa}"
    );
}

#[test]
fn pc_standard_solid_pins_species_set_across_skye_cutoff() {
    let ids = ids(&["c12", "o16", "fe56"]);
    let eos = fast(SkyeSolidMixingRule::Pc, &ids)
        .with_phase_mode(SkyePhaseMode::Standard);
    let ln_rho = 7.5 * std::f64::consts::LN_10;
    let ln_t = 6.0 * std::f64::consts::LN_10;
    let rho = ln_rho.exp();
    let h_of = |z: &spyres_next_eos::ZoneEos| {
        z.res[I_LN_E].exp() + z.res[spyres_eos::I_LN_PGAS].exp() / rho
    };
    let c_pos = [0.0, 1.0, 0.0];
    let c_neg = [0.0, 0.0, 1.0];
    let blend = |xf: &[f64; 3], c: &[f64; 3], e: f64| -> [f64; 3] {
        [
            (1.0 - e) * xf[0] + e * c[0],
            (1.0 - e) * xf[1] + e * c[1],
            (1.0 - e) * xf[2] + e * c[2],
        ]
    };

    for (label, x_o) in [("upward", 9.9e-5_f64), ("downward", 1.0001e-4_f64)] {
        let xf = [0.5 - x_o, x_o, 0.5];
        let mut d_pin = [0.0_f64; 3];
        for (idx, e) in [5.0e-5_f64, 1.0e-4, 2.0e-4].into_iter().enumerate() {
            let xp = blend(&xf, &c_pos, e);
            let xm = blend(&xf, &c_neg, e);
            let zp = eos
                .eval_zone_with_skye_select(ln_rho, ln_t, &xp, &xf, 0)
                .expect("pinned +");
            let zm = eos
                .eval_zone_with_skye_select(ln_rho, ln_t, &xm, &xf, 0)
                .expect("pinned -");
            assert_eq!(zp.res[I_PHASE], 1.0, "{label} solid +");
            assert_eq!(zm.res[I_PHASE], 1.0, "{label} solid -");
            d_pin[idx] = (h_of(&zp) - h_of(&zm)) / e;
        }
        let rel_half = (d_pin[0] - d_pin[1]).abs() / d_pin[1].abs();
        let rel_double = (d_pin[2] - d_pin[1]).abs() / d_pin[1].abs();

        let xp_u = blend(&xf, &c_pos, 1.0e-4);
        let xm_u = blend(&xf, &c_neg, 1.0e-4);
        let zp_u = eos.eval_zone(ln_rho, ln_t, &xp_u, 0).expect("unpinned +");
        let zm_u = eos.eval_zone(ln_rho, ln_t, &xm_u, 0).expect("unpinned -");
        assert_eq!(zp_u.res[I_PHASE], 1.0, "{label} unpinned solid +");
        assert_eq!(zm_u.res[I_PHASE], 1.0, "{label} unpinned solid -");
        let d_unpin = (h_of(&zp_u) - h_of(&zm_u)) / 1.0e-4;
        let rel_jump = (d_unpin - d_pin[1]).abs() / d_pin[1].abs();
        eprintln!(
            "PC_STD_SOLID {label}: d_pin={:.6e} rel_half={rel_half:.3e} rel_double={rel_double:.3e} d_unpin={d_unpin:.6e} rel_jump={rel_jump:.3e}",
            d_pin[1]
        );
        // Smooth O(e) truncation (rel_double / rel_half ~ 2, ~10^4x smaller
        // than the unpinned cutoff jump of 41.9% upward / 17.4% downward).
        assert!(
            rel_half < 1.0e-5,
            "{label}: pinned half-step drift {rel_half:e}"
        );
        assert!(
            rel_double < 2.5e-5,
            "{label}: pinned double-step drift {rel_double:e}"
        );
        let ratio = rel_double / rel_half;
        assert!(
            (1.5..=2.5).contains(&ratio),
            "{label}: expected smooth O(e) scaling (ratio ~ 2), got {ratio:.3}"
        );
        assert!(
            rel_jump > 0.05,
            "{label}: expected unpinned cutoff jump (>5%), got {rel_jump:e}"
        );
    }
}
