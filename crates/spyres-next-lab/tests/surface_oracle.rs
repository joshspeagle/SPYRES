// SPDX-License-Identifier: GPL-3.0-or-later
//! The `T_tau` surface kernel (`spyres_next_star::surface::t_tau_fixed`,
//! `#2225`) against the frozen atmosphere (`spyres_atm::eval_t_tau_atm`,
//! the port of MESA's `get_T_tau` with `'fixed'` opacity) at captured
//! surface states: the outer face's `L` and `r`, the star's mass and the
//! outer cell's opacity from this crate's microphysics, at `tau_base` of
//! each relation, with `Pextra_factor` 1, 2 and 120. Values and the partials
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
            for pf in [1.0, 2.0, 120.0] {
                let s = TTau {
                    relation: rel,
                    opacity: TTauOpacity::Fixed,
                    pextra_factor: pf,
                    surface_no_mixing: false,
                };
                let tau = rel.tau_base();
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
                let what = format!("model {model} {rel:?} Pextra_factor {pf}");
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
