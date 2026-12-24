// SPDX-License-Identifier: GPL-3.0-or-later
//! Zone states for the prototype, loaded from frozen-engine captures.

use std::path::Path;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::LN10;
use spyres_net::NetGeneralInfo;
use spyres_next_capture::Capture;
use spyres_next_num::{Exact, MathPolicy};

/// One zone's network inputs.
#[derive(Debug, Clone)]
pub struct Zone {
    /// Temperature (K).
    pub t: f64,
    /// log10 T.
    pub log_t: f64,
    /// Density (g cm^-3).
    pub rho: f64,
    /// log10 rho.
    pub log_rho: f64,
    /// Mass fractions in network order.
    pub x: Vec<f64>,
    /// Mean mass number.
    pub abar: f64,
    /// Mean charge.
    pub zbar: f64,
    /// Mean squared charge.
    pub z2bar: f64,
    /// Electron fraction.
    pub ye: f64,
    /// Captured frozen `eps_nuc` (erg g^-1 s^-1), when known.
    pub eps_aux: f64,
    /// Captured specific heat Cp (erg g^-1 K^-1).
    pub cp: f64,
    /// Time step of the captured call (s).
    pub dt: f64,
    /// Model number and zone index (0-based, surface first).
    pub model: u64,
    /// Zone index.
    pub k: usize,
}

/// Loads every `every`-th snapshot of a capture directory as zones for `g`,
/// keeping zones with `ln T >= ln_t_min`.
///
/// # Panics
/// On any capture or composition error (prototype harness).
#[must_use]
pub fn load(
    dir: &Path,
    g: &NetGeneralInfo,
    every: usize,
    ln_t_min: f64,
) -> Vec<Zone> {
    let cap = Capture::open(dir).expect("capture");
    let cat = NuclideCatalog::builtin_ref();
    let mut out = Vec::new();
    for (n, s) in cap.manifest.snapshots.iter().enumerate() {
        if n % every != 0 {
            continue;
        }
        let snap = cap.snapshot(s.star, s.model, s.call).expect("snapshot");
        let (Ok(state), Ok(aux)) = (snap.state_with_age(0.0), snap.aux())
        else {
            continue; // calls without per-zone records (retries)
        };
        let names = &cap.manifest.species_names;
        // Map capture species to network order by name.
        let map: Vec<usize> =
            g.chem_id
                .iter()
                .map(|&cid| {
                    let nm = &cat.get_by_id(cid).expect("cid").name;
                    names.iter().position(|s| s == nm.trim()).unwrap_or_else(
                        || panic!("species {nm} not in capture"),
                    )
                })
                .collect();
        for k in 0..state.n_zones() {
            if state.ln_t[k] < ln_t_min {
                continue;
            }
            let x: Vec<f64> = map.iter().map(|&s| state.x.get(s, k)).collect();
            let comp =
                get_composition_info(cat, &g.chem_id, &x, true).expect("comp");
            out.push(Zone {
                t: Exact::exp(state.ln_t[k]),
                log_t: state.ln_t[k] / LN10,
                rho: Exact::exp(state.ln_rho[k]),
                log_rho: state.ln_rho[k] / LN10,
                x,
                abar: comp.abar,
                zbar: comp.zbar,
                z2bar: comp.z2bar,
                ye: comp.ye,
                eps_aux: aux.eps_nuc[k],
                cp: aux.cp[k],
                dt: state.dt,
                model: s.model,
                k,
            });
        }
    }
    out
}
