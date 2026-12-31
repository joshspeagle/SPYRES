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

use spyres_next_num::{Exact, MathPolicy, Plain, Real};
use spyres_next_star::dual::Dual;
use spyres_next_star::run::{load_start, Micro};
use spyres_next_star::surface::{
    t_tau_fixed, SurfaceError, TTau, TTauOpacity, TTauRelation,
};
use spyres_next_star::surface_table::{
    table_eval, table_eval_at, table_surface, AtmTableName, AtmTableSource,
    FrozenAtmTables, TableAtm, TableGrid,
};
use spyres_next_star::StarConfig;

const CAPTURE_VAR: &str = "SPYRES_TDC_CAPTURE";

/// The start capture of `c13_pocket` (part 1, `agb.net`), whose surface
/// lies in the photosphere table's low-gravity margin.
const TABLE_CAPTURE_VAR: &str = "SPYRES_TABLE_CAPTURE";

fn capture_dir() -> Option<PathBuf> {
    named_capture_dir(CAPTURE_VAR, "a captured 1.3M_ms_high_Z window")
}

/// The capture directory in `var`, or `None` (skipped) when it is unset
/// and `SPYRES_REQUIRE_ZERO_SKIPS=0`; unset otherwise fails.
fn named_capture_dir(var: &str, what: &str) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var(var) {
        return Some(PathBuf::from(dir));
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "{var} unset: the surface oracle cannot run; set it to {what}, or \
         SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: {var} unset, the surface oracle not run");
    None
}

/// `(model, L, ln r, M, kap)` of up to `n` captured models.
fn surface_states(dir: &Path, n: usize) -> Vec<(u64, f64, f64, f64, f64)> {
    surface_states_of(dir, "basic.net", n)
}

/// [`surface_states`] of a capture whose network is `net`.
fn surface_states_of(
    dir: &Path,
    net: &str,
    n: usize,
) -> Vec<(u64, f64, f64, f64, f64)> {
    let cfg = StarConfig::new(net, 0.02, 2.0);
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
type P1 = Plain<Exact>;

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
                    tau_base: rel.tau_base(),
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
                    tau_base: rel.tau_base(),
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
                        s.tau_surf(),
                        (errtol, iters),
                        *l,
                        (*ln_r, 1.0),
                        (*m, spyres_next_star::consts::G),
                        &cell,
                    )
                    .expect("ours");
                    (a.ln_t, a.ln_p)
                } else {
                    let v = varying_parts(
                        &am,
                        &s,
                        s.tau_surf(),
                        (errtol, steps),
                        *l,
                        (*ln_r, 1.0),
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

/// `(ln T, ln P)` of a table boundary with 'fixed' off-table opacity at
/// one surface state, with partials in `(L, ln R, ln kap)`: from the
/// state's own `Teff` and logarithms ([`table_eval`]), or from the given
/// `(Teff, log Teff, log g)` ([`table_eval_at`]).
#[allow(clippy::many_single_char_names)]
fn table_boundary(
    src: &FrozenAtmTables,
    s: &TableAtm,
    z: f64,
    (l, ln_r, m, kap): (f64, f64, f64, f64),
    logs: Option<(f64, f64, f64)>,
) -> Result<(D3, D3), SurfaceError> {
    let eval = match logs {
        None => table_eval(src, s, z, l, ln_r, m)?,
        Some(x) => table_eval_at(src, s, z, l, ln_r, x)?,
    };
    let lv = D3::var(l, 0);
    let lrv = D3::var(ln_r, 1);
    let kv = D3::var(Plain::<Exact>::new(kap).ln().val(), 2).exp();
    table_surface(s, &eval, None, kv, lv, (lrv, lrv.exp()), m)
}

/// Surface states placed in every region of a table's blend map: inside,
/// the hot, high-gravity and low-gravity margins, two corners and off the
/// table, as `(label, log Teff, log g)`, away from the table's knots
/// (where its derivatives jump).
fn blend_targets(g: &TableGrid) -> Vec<(&'static str, f64, f64)> {
    let ng = g.logg.len();
    let (lo, hi) = (g.logg[0], g.logg[ng - 1]);
    let mid = f64::midpoint(lo, hi);
    let j = (0..ng).rev().find(|&j| g.logg[j] <= mid).unwrap_or(0);
    let lt_hot = Exact::log10(g.teff_bound[j]);
    let lt_cold = Exact::log10(g.teff_min);
    let jh = ng - 1;
    let lt_hot_hi = Exact::log10(g.teff_bound[jh]);
    vec![
        (
            "inside",
            f64::midpoint(lt_hot, lt_cold) + 0.0123,
            mid + 0.0123,
        ),
        ("hot margin", lt_hot - 0.004, mid + 0.0123),
        (
            "high-g margin",
            f64::midpoint(lt_hot_hi, lt_cold) + 0.0123,
            hi - 0.004,
        ),
        (
            "low-g margin",
            f64::midpoint(lt_hot, lt_cold) + 0.0123,
            lo + 0.2123,
        ),
        ("hot high-g corner", lt_hot_hi - 0.006, hi - 0.006),
        ("off, hot", lt_hot + 0.05, mid + 0.0123),
        (
            "off, low g",
            f64::midpoint(lt_hot, lt_cold) + 0.0123,
            lo - 0.2,
        ),
    ]
}

#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn the_table_boundary_and_its_partials_match_the_frozen_get_table_in_every_blend_region(
) {
    let Some(dir) = capture_dir() else { return };
    let Some(c13) = named_capture_dir(
        TABLE_CAPTURE_VAR,
        "the c13_pocket start capture (part 1)",
    ) else {
        return;
    };
    let mut states = surface_states(&dir, 3);
    assert!(states.len() >= 3, "only {} captured states", states.len());
    // The capture holds models 1 and 2.
    let agb = surface_states_of(&c13, "agb.net", 2);
    assert!(agb.len() >= 2, "only {} c13_pocket states", agb.len());
    states.extend(&agb);
    let src = FrozenAtmTables::load(&AtmTableName::ALL).expect("tables");
    let cgrav = spyres_next_star::consts::G;
    let sigma = spyres_next_star::consts::SIGMA_SB;
    let four_pi = spyres_next_star::consts::FOUR_PI;
    let (mut n, mut worst_v, mut worst_d) = (0, 0.0_f64, 0.0_f64);
    let mut moved = 0;
    for table in [AtmTableName::Photosphere, AtmTableName::WdTau25] {
        for rel in [TTauRelation::Eddington, TTauRelation::KrishnaSwamy] {
            let s = TableAtm {
                table,
                off_table: TTau {
                    relation: rel,
                    tau_base: rel.tau_base(),
                    opacity: TTauOpacity::Fixed,
                    pextra_factor: 1.0,
                    tau_factor: 1.0,
                    surface_no_mixing: false,
                },
                off_table_t_tau: true,
            };
            let grid = src.grid(table).expect("grid").clone();
            for &(model, l0, ln_r0, m0, kap) in &states {
                // The star's mass at log g, as a radius, and L at Teff.
                let m = if table == AtmTableName::WdTau25 {
                    1.2e33
                } else {
                    m0
                };
                let mut points: Vec<(&str, f64, f64)> = blend_targets(&grid)
                    .into_iter()
                    .map(|(label, lt, lg)| {
                        let r = Exact::sqrt(cgrav * m / Exact::pow(10.0, lg));
                        let l = four_pi
                            * r
                            * r
                            * sigma
                            * Exact::pow(10.0, 4.0 * lt);
                        (label, l, Exact::ln(r))
                    })
                    .collect();
                // The captured surface itself (c13_pocket's lies in the
                // photosphere table's low-gravity margin).
                if table == AtmTableName::Photosphere {
                    points.push(("captured surface", l0, ln_r0));
                }
                for (label, l, ln_r) in points {
                    for z in [1e-3, 0.02, 0.04] {
                        let what = format!(
                            "model {model} {} {rel:?} {label} Z {z}",
                            table.mesa_name()
                        );
                        let state = (l, ln_r, m, kap);
                        let r_exact = Plain::<Exact>::new(ln_r).exp().val();
                        // The frozen routine's own Teff, log Teff and log g
                        // (`get_table_alfa_beta`: its log10 rounds toward
                        // zero, ours to nearest), fed to both sides for the
                        // blend and the partials.
                        let teff = spyres_atm::atm_black_body_t(l, r_exact);
                        let logs = (
                            teff,
                            spyres_math::log10(teff),
                            spyres_math::log10(cgrav * m / (r_exact * r_exact)),
                        );
                        // Wholly off a table whose tau_base is not the
                        // relation's, MESA moves s% tau_base to the
                        // relation's (atm_support.f90:530-566), as the
                        // frozen routine and the engine do.
                        #[allow(clippy::float_cmp)]
                        let base_moves = table.tau_base() != rel.tau_base();
                        if label.starts_with("off") && base_moves {
                            moved += 1;
                        }
                        let (t, p) =
                            table_boundary(&src, &s, z, state, Some(logs))
                                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                        // The values along our own Teff and log10.
                        let (t_own, p_own) =
                            table_boundary(&src, &s, z, state, None)
                                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                        let (frozen, frozen_tau_base) =
                            spyres_atm::eval_table_atm(
                                l,
                                r_exact,
                                m,
                                cgrav,
                                table.mesa_name(),
                                z,
                                1.0,
                                "T_tau",
                                rel.mesa_name(),
                                "fixed",
                                kap,
                                1.0,
                                |_, _| unreachable!("'fixed' calls no EOS"),
                                |_, _, _| {
                                    unreachable!("'fixed' calls no opacity")
                                },
                                1e-7,
                                0,
                                500,
                                false,
                                teff,
                            )
                            .unwrap_or_else(|e| panic!("{what}: frozen {e:?}"));
                        for (ours, theirs, name) in [
                            (t.v, frozen.ln_t, "ln T"),
                            (p.v, frozen.ln_p, "ln P"),
                            (t_own.v, frozen.ln_t, "ln T (own log10)"),
                            (p_own.v, frozen.ln_p, "ln P (own log10)"),
                        ] {
                            let d = (ours - theirs).abs() / theirs.abs();
                            worst_v = worst_v.max(d);
                            assert!(
                                d <= 1e-13,
                                "{what}: {name} ours {ours:e} frozen {theirs:e}"
                            );
                        }
                        // Partials against the frozen ones, less the two
                        // terms MESA's chain leaves out: the blend
                        // weight's own partials, d alfa (T_tau - table),
                        // and the radiation pressure's dependence on log g
                        // through the table's T.
                        let eval = table_eval_at(&src, &s, z, l, ln_r, logs)
                            .expect("eval");
                        assert_eq!(
                            eval.tau_base.to_bits(),
                            frozen_tau_base.to_bits(),
                            "{what}: tau_base"
                        );
                        let off = t_tau_fixed(
                            &s.off_table,
                            eval.tau_base,
                            D3::var(l, 0),
                            D3::var(ln_r, 1).exp(),
                            m,
                            D3::var(P1::new(kap).ln().val(), 2).exp(),
                        )
                        .expect("T_tau part");
                        let (tab_t, tab_p, prad_logg) = match &eval.table {
                            Some(tb) => {
                                let v = src
                                    .values(table, z, logs.2, teff)
                                    .expect("table values");
                                let prad = spyres_next_star::consts::A_RAD
                                    * v.t
                                    * v.t
                                    * v.t
                                    * v.t
                                    / 3.0;
                                let dprad_dlnr = 4.0 * prad / v.t
                                    * v.dt_dlogg
                                    * (-2.0 / std::f64::consts::LN_10);
                                (
                                    tb.ln_t[0],
                                    tb.ln_p[0],
                                    dprad_dlnr / (v.pgas + prad),
                                )
                            }
                            None => (0.0, 0.0, 0.0),
                        };
                        let beta = 1.0 - eval.alfa[0];
                        let has_off = eval.alfa[0] != 0.0;
                        let (off_t, off_p) = if has_off {
                            (off.ln_t.v, off.ln_p.v)
                        } else {
                            (0.0, 0.0)
                        };
                        let mesa_form = |q: usize, ours: f64, row: usize| {
                            let (o, tb) = if row == 0 {
                                (off_t, tab_t)
                            } else {
                                (off_p, tab_p)
                            };
                            let blend_term = match q {
                                0 | 1 => eval.alfa[q + 1] * (o - tb),
                                _ => 0.0,
                            };
                            let prad_term = if row == 1 && q == 1 {
                                beta * prad_logg
                            } else {
                                0.0
                            };
                            ours - blend_term - prad_term
                        };
                        let theirs = [
                            [
                                frozen.dln_t_dl,
                                frozen.dln_t_dln_r,
                                frozen.dln_t_dln_kap,
                            ],
                            [
                                frozen.dln_p_dl,
                                frozen.dln_p_dln_r,
                                frozen.dln_p_dln_kap,
                            ],
                        ];
                        for q in 0..3 {
                            for (row, ours) in [(0, t.d[q]), (1, p.d[q])] {
                                let a = mesa_form(q, ours, row);
                                let b = theirs[row][q];
                                // Relative to the frozen partial (the L
                                // partial times L); a zero frozen partial
                                // asks for zero.
                                let scale = if q == 0 { l } else { 1.0 };
                                let d = if b == 0.0 {
                                    (a * scale).abs()
                                } else {
                                    (a - b).abs() / b.abs()
                                };
                                worst_d = worst_d.max(d);
                                assert!(
                                    d <= 1e-11,
                                    "{what}: row {row} partial {q}: ours (MESA form) {a:e} frozen {b:e}"
                                );
                            }
                        }
                        n += 1;
                    }
                }
            }
        }
    }
    println!(
        "{n} table states: worst relative difference from the frozen values {worst_v:e}, of the partials in MESA's form from the frozen ones {worst_d:e}; {moved} of them wholly off a table whose tau_base moves there"
    );
}

/// The built atmosphere of the pulsation data
/// (`spyres_next_star::pulse_atm::build_t_tau`, `tau_factor` 0.1) against
/// the frozen `build_T_tau_uniform` and `build_T_tau_varying` with the
/// same microphysics, under `'fixed'` and `'varying'` opacity for two
/// relations at captured outer cells. The `'varying'` build starts from
/// this crate's surface pressure in both, so the comparison is of the
/// builds alone. Both integrators take MESA's first step (half the
/// largest) and are held to the largest step `atm_build_dlogtau` at
/// `atm_build_errtol = 1e-8`, so they lay the layers at the same optical
/// depths and agree on the uniform layers to round-off and on the
/// integrated `delta_r` and `ln P` to the integration tolerance
/// ([`build_bound`]).
#[test]
#[allow(clippy::too_many_lines)]
fn the_built_atmosphere_matches_the_frozen_build_at_captured_outer_cells() {
    use spyres_atm::{AtmEosCallbackResult, AtmKapCallbackResult};
    use spyres_next_star::consts::A_RAD;
    use spyres_next_star::predictive_trial::solve_pgas_t;
    use spyres_next_star::pulse_atm::{build_t_tau, AtmBuild};
    use spyres_next_star::surface_solve::{AtmMicro, OuterCell};
    let Some(dir) = capture_dir() else { return };
    let cfg = StarConfig::new("basic.net", 0.02, 2.0);
    let micro = Micro::new(&cfg).expect("microphysics");
    let fast = micro.eos.fast().cloned().expect("fast EOS");
    let am = AtmMicro::new(fast.clone(), micro.kap.clone());
    let cells = outer_cells(&dir, &micro, 4);
    assert!(cells.len() >= 4, "only {} captured states", cells.len());
    let p = |v: f64| Plain::<Exact>::new(v);
    let i_pgas = 0; // `spyres_eos::I_LN_PGAS`
    let build = AtmBuild::default();
    let mut worst = std::collections::BTreeMap::new();
    let mut n = 0;
    for (model, l, ln_r, m, kap, ln_rho, ln_t, xa) in &cells {
        let r = p(*ln_r).exp().val();
        let teff = spyres_atm::atm_black_body_t(l.max(1.0), r);
        let ref_pgas =
            fast.eval_zone(*ln_rho, *ln_t, xa, 0).unwrap().res[i_pgas];
        let cell = OuterCell {
            xa,
            ln_rho: *ln_rho,
            ln_t: *ln_t,
            kap_start: *kap,
        };
        for (rel, id) in [
            (TTauRelation::Eddington, spyres_atm::ATM_T_TAU_EDDINGTON),
            (
                TTauRelation::KrishnaSwamy,
                spyres_atm::ATM_T_TAU_KRISHNA_SWAMY,
            ),
        ] {
            for varying in [false, true] {
                let s = TTau {
                    relation: rel,
                    tau_base: rel.tau_base(),
                    opacity: if varying {
                        TTauOpacity::Varying {
                            errtol: 1e-7,
                            max_steps: 500,
                        }
                    } else {
                        TTauOpacity::Fixed
                    },
                    pextra_factor: 1.0,
                    tau_factor: 0.1,
                    surface_no_mixing: false,
                };
                let ours =
                    build_t_tau(&am, &s, (*l, r, teff, *m), &cell, &build)
                        .expect("ours");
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
                let g = spyres_next_star::consts::G;
                let frozen = if varying {
                    let ln_p_surf = ours.last().expect("layers").ln_p;
                    spyres_atm::build_t_tau_varying(
                        s.tau_surf(),
                        *l,
                        r,
                        teff,
                        *m,
                        g,
                        ln_p_surf,
                        build.tau_outer,
                        id,
                        eos,
                        kapf,
                        build.errtol,
                        build.dlogtau,
                    )
                } else {
                    spyres_atm::build_t_tau_uniform(
                        s.tau_surf(),
                        *l,
                        r,
                        teff,
                        *m,
                        g,
                        *kap,
                        1.0,
                        build.tau_outer,
                        id,
                        eos,
                        build.errtol,
                        build.dlogtau,
                    )
                }
                .expect("frozen build");
                assert_eq!(
                    ours.len(),
                    frozen.points.len(),
                    "model {model} {rel:?} varying {varying}: layer count"
                );
                let span = frozen
                    .points
                    .iter()
                    .map(|q| q[spyres_atm::ATM_DELTA_R].abs())
                    .fold(0.0, f64::max);
                for (a, b) in ours.iter().zip(&frozen.points) {
                    let rel_d = |x: f64, y: f64| (x - y).abs() / y.abs();
                    for (name, d) in [
                        ("tau", rel_d(a.tau, b[spyres_atm::ATM_TAU])),
                        ("ln T", (a.ln_t - b[spyres_atm::ATM_LNT]).abs()),
                        ("ln P", (a.ln_p - b[spyres_atm::ATM_LNP]).abs()),
                        ("ln rho", (a.ln_rho - b[spyres_atm::ATM_LND]).abs()),
                        ("kap", rel_d(a.kap, b[spyres_atm::ATM_KAP])),
                        (
                            "delta_r",
                            (a.delta_r - b[spyres_atm::ATM_DELTA_R]).abs()
                                / span,
                        ),
                    ] {
                        let e = worst
                            .entry((varying, name))
                            .or_insert((0.0_f64, String::new()));
                        if d > e.0 {
                            *e = (
                                d,
                                format!(
                                    "model {model} {rel:?} tau {:e}",
                                    a.tau
                                ),
                            );
                        }
                    }
                }
                n += 1;
            }
        }
    }
    println!("{n} builds over {} captured states", cells.len());
    for ((varying, name), (d, at)) in &worst {
        println!("varying {varying} {name}: largest difference {d:.3e} ({at})");
    }
    for ((varying, name), (d, at)) in &worst {
        let bound = build_bound(*varying, name);
        assert!(
            *d <= bound,
            "varying {varying} {name}: {d:e} > {bound:e} at {at}"
        );
    }
}

/// The agreement each built layer is held to (`ln` values absolute,
/// `tau` and `kap` relative, `delta_r` over the largest `|delta_r|`).
///
/// - The optical depths are the same steps from the same start: the
///   last bits of the step sums, `1e-12`.
/// - Uniform (`'fixed'`) layers: `ln T`, `ln P`, `ln rho` and `kap` are
///   closed-form or the same EOS call at the same point, round-off:
///   `1e-12`; `delta_r` is integrated by both to `errtol = 1e-8` per step
///   over about 170 steps, held to `1e-6`.
/// - `'varying'` layers: `ln P` is integrated from the same surface value
///   by both to `errtol (1 + |ln P|)` per step, so it and the quantities
///   that follow from it (`ln rho`, `kap`, `delta_r`) agree to the
///   integration tolerance: `1e-6`.
fn build_bound(varying: bool, name: &str) -> f64 {
    match (varying, name) {
        (_, "tau") => 1e-12,
        (false, "delta_r") | (true, _) => 1e-6,
        _ => 1e-12,
    }
}
