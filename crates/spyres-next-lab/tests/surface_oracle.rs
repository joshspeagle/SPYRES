// SPDX-License-Identifier: GPL-3.0-or-later
//! The `T_tau` surface kernel (`spyres_next_star::surface::t_tau_fixed`,
//! `#2225`) against the frozen atmosphere (`spyres_atm::eval_t_tau_atm`,
//! the port of MESA's `get_T_tau` with `'fixed'` opacity) at captured
//! surface states: the outer face's `L` and `r`, the star's mass and the
//! outer cell's opacity from this crate's microphysics, at `tau_base` of
//! each relation, with `Pextra_factor` 1, 2 and 120, and at `tau_factor`
//! 30, 100, 300 and 1.5e7 times `tau_base`. Values and the partials
//! in `L`, `ln R` and `ln kap` agree to round-off (the two use the same
//! formulas in a different order).
//!
//! The capture is a `1.3M_ms_high_Z` window (`SPYRES_TDC_CAPTURE`, as the
//! TDC oracle). Unset, the test fails, as the project's rule on missing
//! test inputs asks, unless `SPYRES_REQUIRE_ZERO_SKIPS=0`.

use std::path::{Path, PathBuf};

use spyres_next_num::{Exact, Plain, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::run::{load_start, Micro};
use spyres_next_star::surface::{t_tau_fixed, TTau, TTauOpacity, TTauRelation};
use spyres_next_star::StarConfig;

const CAPTURE_VAR: &str = "SPYRES_TDC_CAPTURE";

fn capture_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var(CAPTURE_VAR) {
        return Some(PathBuf::from(dir));
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "{CAPTURE_VAR} unset: the surface oracle cannot run; set it to a \
         captured 1.3M_ms_high_Z window, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: {CAPTURE_VAR} unset, the surface oracle not run");
    None
}

/// `(model, L, ln r, M, kap)` of up to `n` captured models.
fn surface_states(dir: &Path, n: usize) -> Vec<(u64, f64, f64, f64, f64)> {
    let cfg = StarConfig::new("basic.net", 0.02, 2.0);
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut out = Vec::new();
    for model in 1..=2000 {
        let Ok(s) = load_start(dir, model) else {
            continue;
        };
        let (d, _) = micro.evaluate(&s).expect("microphysics");
        let m: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
        out.push((model, s.lum[0], s.ln_r[0], m, d.kap.kap.val[0]));
        if out.len() == n {
            break;
        }
    }
    out
}

type D3 = Dual<Exact, 3>;

#[test]
fn the_t_tau_kernel_matches_the_frozen_atmosphere_at_captured_surface_states() {
    let Some(dir) = capture_dir() else { return };
    let states = surface_states(&dir, 12);
    assert!(states.len() >= 5, "only {} captured states", states.len());
    let cgrav = spyres_next_star::consts::G;
    let mut n = 0;
    for &(model, l, ln_r, m, kap) in &states {
        let r = Plain::<Exact>::new(ln_r).exp().val();
        let ln_kap = Plain::<Exact>::new(kap).ln().val();
        for rel in [
            TTauRelation::Eddington,
            TTauRelation::SolarHopf,
            TTauRelation::KrishnaSwamy,
            TTauRelation::TrampedachSolar,
        ] {
            // Pextra_factor at tau_factor 1, then the tau_factor values
            // the test suite's inlists set.
            for (pf, tf) in [
                (1.0, 1.0),
                (2.0, 1.0),
                (120.0, 1.0),
                (1.0, 30.0),
                (1.0, 100.0),
                (1.0, 300.0),
                (1.0, 1.5e7),
            ] {
                let s = TTau {
                    relation: rel,
                    opacity: TTauOpacity::Fixed,
                    pextra_factor: pf,
                    tau_factor: tf,
                    surface_no_mixing: false,
                };
                let tau = s.tau_surf();
                let lv = D3::var(l, 0);
                let rv = D3::var(ln_r, 1).exp();
                let kv = D3::var(ln_kap, 2).exp();
                let ours = t_tau_fixed(&s, tau, lv, rv, m, kv).expect("kernel");
                let teff = spyres_atm::atm_black_body_t(l, r);
                let frozen = spyres_atm::eval_t_tau_atm(
                    tau,
                    l,
                    r,
                    m,
                    cgrav,
                    kap,
                    pf,
                    rel.mesa_name(),
                    "fixed",
                    |_, _| unreachable!("'fixed' calls no EOS"),
                    |_, _, _| unreachable!("'fixed' calls no opacity"),
                    1e-7,
                    0,
                    500,
                    false,
                    teff,
                )
                .expect("frozen atmosphere");
                let what = format!(
                    "model {model} {rel:?} Pextra_factor {pf} tau_factor {tf}"
                );
                let close = |a: f64, b: f64, tol: f64, name: &str| {
                    assert!(
                        (a - b).abs() <= tol * b.abs().max(1e-300),
                        "{what}: {name} ours {a:e} frozen {b:e}"
                    );
                };
                close(ours.teff.v, teff, 1e-14, "Teff");
                close(ours.ln_t.v, frozen.ln_t, 1e-14, "ln T");
                close(ours.ln_p.v, frozen.ln_p, 1e-14, "ln P");
                close(ours.ln_p.d[0], frozen.dln_p_dl, 1e-12, "dlnP/dL");
                close(ours.ln_p.d[1], frozen.dln_p_dln_r, 1e-12, "dlnP/dlnR");
                close(
                    ours.ln_p.d[2],
                    frozen.dln_p_dln_kap,
                    1e-12,
                    "dlnP/dlnkap",
                );
                close(ours.ln_t.d[0], frozen.dln_t_dl, 1e-12, "dlnT/dL");
                close(ours.ln_t.d[1], frozen.dln_t_dln_r, 1e-12, "dlnT/dlnR");
                assert_eq!(ours.ln_t.d[2], 0.0, "{what}: dlnT/dlnkap");
                assert_eq!(
                    frozen.dln_t_dln_kap, 0.0,
                    "{what}: frozen dlnT/dlnkap"
                );
                n += 1;
            }
        }
    }
    println!("{n} comparisons over {} captured states", states.len());
}

/// The outer cell of up to `n` captured models: model, `L`, `ln r`, `M`,
/// opacity, `ln rho`, `ln T` and mass fractions.
type Outer = (u64, f64, f64, f64, f64, f64, f64, Vec<f64>);

fn outer_cells(dir: &Path, micro: &Micro, n: usize) -> Vec<Outer> {
    let mut out = Vec::new();
    for model in (1..=2000).step_by(17) {
        let Ok(s) = load_start(dir, model) else {
            continue;
        };
        let (d, _) = micro.evaluate(&s).expect("microphysics");
        let m: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
        let xa = (0..s.x.n_species()).map(|i| s.x.get(i, 0)).collect();
        out.push((
            model,
            s.lum[0],
            s.ln_r[0],
            m,
            d.kap.kap.val[0],
            s.ln_rho[0],
            s.ln_t[0],
            xa,
        ));
        if out.len() == n {
            break;
        }
    }
    out
}

/// `'iterated'` and `'varying'` (`spyres_next_star::surface_solve`)
/// against the frozen atmosphere with the same microphysics: the frozen
/// routines call back into this crate's EOS (the density at the point's
/// gas pressure, by the same Newton iteration from the same first guess)
/// and opacity, so the comparison is of the two algorithms. `'iterated'`
/// agrees to round-off; `'varying'`, whose integrator differs (MESA's
/// `dopri5` there, an embedded Dormand-Prince pair here, both at
/// `errtol`), to the integration tolerance, at MESA's default `1e-7` and at
/// `1e-10` ([`bound_for`]). The `'varying'` partials are compared in
/// MESA's form, the `ln Teff` term only.
#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn the_iterated_and_varying_atmospheres_match_the_frozen_atmosphere_with_the_same_microphysics(
) {
    use spyres_atm::{AtmEosCallbackResult, AtmKapCallbackResult};
    use spyres_next_star::consts::A_RAD;
    use spyres_next_star::predictive_trial::solve_pgas_t;
    use spyres_next_star::surface_solve::{
        iterated, varying_parts, AtmMicro, OuterCell,
    };
    let Some(dir) = capture_dir() else { return };
    let cfg = StarConfig::new("basic.net", 0.02, 2.0);
    let micro = Micro::new(&cfg).expect("microphysics");
    let fast = micro.eos.fast().cloned().expect("fast EOS");
    let am = AtmMicro::new(fast.clone(), micro.kap.clone());
    let cells = outer_cells(&dir, &micro, 6);
    assert!(cells.len() >= 4, "only {} captured states", cells.len());
    let p = |v: f64| Plain::<Exact>::new(v);
    let i_pgas = 0; // `spyres_eos::I_LN_PGAS`
    let mut n = 0;
    let mut worst = std::collections::BTreeMap::new();
    for (model, l, ln_r, m, kap, ln_rho, ln_t, xa) in &cells {
        let r = p(*ln_r).exp().val();
        let teff = spyres_atm::atm_black_body_t(l.max(1.0), r);
        // The cell as the first density guess's reference.
        let ref_pgas =
            fast.eval_zone(*ln_rho, *ln_t, xa, 0).unwrap().res[i_pgas];
        let cell = OuterCell {
            xa,
            ln_rho: *ln_rho,
            ln_t: *ln_t,
            kap_start: *kap,
        };
        for (opacity, what, errtol) in [
            ("iterated", 0, 1e-7),
            ("varying", 1, 1e-7),
            ("varying", 1, 1e-10),
        ] {
            for rel in [TTauRelation::Eddington, TTauRelation::SolarHopf] {
                let (iters, steps) = (50, 5000);
                let s = TTau {
                    relation: rel,
                    opacity: if what == 0 {
                        TTauOpacity::Iterated {
                            errtol,
                            max_iters: iters,
                        }
                    } else {
                        TTauOpacity::Varying {
                            errtol,
                            max_steps: steps,
                        }
                    },
                    pextra_factor: 1.0,
                    tau_factor: 1.0,
                    surface_no_mixing: false,
                };
                // MESA's form of the partials: under 'varying' the Teff
                // term only (`varying` adds the gravity term).
                let ours = if what == 0 {
                    let a = iterated(
                        &am,
                        &s,
                        (errtol, iters),
                        *l,
                        *ln_r,
                        *m,
                        &cell,
                    )
                    .expect("ours");
                    (a.ln_t, a.ln_p)
                } else {
                    let v = varying_parts(
                        &am,
                        &s,
                        (errtol, steps),
                        *l,
                        *ln_r,
                        *m,
                        &cell,
                    )
                    .expect("ours");
                    let (a, b) = (0.25 / l, -0.5);
                    (
                        [v.ln_t, v.dlnt_dlnteff * a, v.dlnt_dlnteff * b],
                        [v.ln_p, v.dlnp_dlnteff * a, v.dlnp_dlnteff * b],
                    )
                };
                let last = std::cell::Cell::new(None::<f64>);
                let eos = |ln_p: f64, lnt: f64| {
                    let t = p(lnt).exp().val();
                    let pgas = (p(ln_p).exp().val()
                        - A_RAD * t * t * t * t / 3.0)
                        .max(1e-99);
                    let target = p(pgas).ln().val();
                    let guess = last
                        .get()
                        .unwrap_or(ln_rho + (target - ref_pgas) - (lnt - ln_t));
                    let (lr, z, _) =
                        solve_pgas_t(&fast, target, lnt, xa, guess, 0)
                            .map_err(|e| {
                                spyres_atm::AtmError::CallbackError {
                                    context: "eos",
                                    detail: e,
                                }
                            })?;
                    last.set(Some(lr));
                    Ok(AtmEosCallbackResult {
                        ln_rho: lr,
                        res: z.res,
                        dres_dln_rho: z.d_dlnd,
                        dres_dln_t: z.d_dln_t,
                    })
                };
                let kapf = |lr: f64, lnt: f64, e: &AtmEosCallbackResult| {
                    let ix = |i: usize| {
                        [e.res[i], e.dres_dln_rho[i], e.dres_dln_t[i]]
                    };
                    let k = micro
                        .kap
                        .zone(
                            xa,
                            lr,
                            lnt,
                            ix(spyres_atm_idx::LN_FREE_E),
                            ix(spyres_atm_idx::ETA),
                            0,
                        )
                        .map_err(|e| spyres_atm::AtmError::CallbackError {
                            context: "kap",
                            detail: e.to_string(),
                        })?;
                    Ok(AtmKapCallbackResult {
                        kap: k[0],
                        dlnkap_dln_rho: k[1],
                        dlnkap_dln_t: k[2],
                    })
                };
                let frozen = spyres_atm::eval_t_tau_atm(
                    rel.tau_base(),
                    *l,
                    r,
                    *m,
                    spyres_next_star::consts::G,
                    *kap,
                    1.0,
                    rel.mesa_name(),
                    opacity,
                    eos,
                    kapf,
                    errtol,
                    iters as usize,
                    steps as usize,
                    false,
                    teff,
                )
                .expect("frozen atmosphere");
                let (ot, op) = ours;
                let pairs = [
                    (ot[0], frozen.ln_t, "ln T", 0),
                    (op[0], frozen.ln_p, "ln P", 0),
                    (ot[1], frozen.dln_t_dl, "dlnT/dL", 1),
                    (ot[2], frozen.dln_t_dln_r, "dlnT/dlnR", 1),
                    (op[1], frozen.dln_p_dl, "dlnP/dL", 1),
                    (op[2], frozen.dln_p_dln_r, "dlnP/dlnR", 1),
                ];
                for (a, b, name, kind) in pairs {
                    let rel_d = (a - b).abs() / b.abs().max(1e-300);
                    let key = (opacity, errtol.to_bits(), kind);
                    let e = worst.entry(key).or_insert((0.0, String::new()));
                    if rel_d > e.0 {
                        *e = (rel_d, format!("model {model} {rel:?} {name}: ours {a:e} frozen {b:e}"));
                    }
                }
                assert_eq!(frozen.dln_p_dln_kap, 0.0);
                n += 1;
            }
        }
    }
    println!("{n} comparisons over {} captured states", cells.len());
    for ((opacity, tol, kind), (d, at)) in &worst {
        let tol = f64::from_bits(*tol);
        let what = if *kind == 0 { "values" } else { "partials" };
        println!("{opacity} errtol {tol:e} {what}: largest relative difference {d:.3e} ({at})");
    }
    for ((opacity, tol, kind), (d, at)) in &worst {
        let tol = f64::from_bits(*tol);
        let bound = bound_for(opacity, tol, *kind);
        assert!(
            *d <= bound,
            "{opacity} errtol {tol:e}: {d:e} > {bound:e} at {at}"
        );
    }
}

/// The relative agreement each comparison is held to.
///
/// - `'iterated'`: the same algorithm on the same microphysics from the
///   same first guess, so round-off only: `1e-12` (measured on this
///   capture: values 1.1e-15, partials 6.6e-14).
/// - `'varying'` values: each integrator holds its local error to
///   `errtol (1 + |ln P|)` per step, and its global error stays within a
///   few times that, so `ln P` (about 11) differs by up to about
///   `10 errtol` relative; held to `30 errtol` (measured 2.2 errtol at
///   1e-7, 8.9 errtol at 1e-10).
/// - `'varying'` partials: differences of three integrations over a span
///   of `2e-4` in `ln Teff`, each `ln P` uncertain by about
///   `100 errtol`, so `d ln P / d ln Teff` (of order one) is uncertain by
///   about `5e5 errtol`; held to `1e6 errtol` (measured 8.2e4 errtol at
///   1e-7, 2.3e5 errtol at 1e-10).
fn bound_for(opacity: &str, errtol: f64, kind: u8) -> f64 {
    match (opacity, kind) {
        ("iterated", _) => 1e-12,
        (_, 0) => 30.0 * errtol,
        _ => 1e6 * errtol,
    }
}

/// Indices of the frozen EOS results the opacity reads
/// (`spyres_eos::{I_LN_FREE_E, I_ETA}`).
mod spyres_atm_idx {
    pub const LN_FREE_E: usize = 4;
    pub const ETA: usize = 5;
}
