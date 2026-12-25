// SPDX-License-Identifier: GPL-3.0-or-later
//! Zone states from frozen-engine captures.

use std::path::Path;

use spyres_chem::NuclideCatalog;
use spyres_next_capture::Capture;
use spyres_next_num::{Exact, MathPolicy};

/// One zone's EOS inputs.
#[derive(Debug, Clone)]
pub struct Zone {
    pub ln_rho: f64,
    pub ln_t: f64,
    pub rho: f64,
    pub t: f64,
    pub log_rho: f64,
    pub log_t: f64,
    /// Mass fractions in capture species order.
    pub x: Vec<f64>,
    /// Captured frozen `chi_rho`, `chi_T`, `Cp`, `P_eos`, `grad_ad`.
    pub aux: [f64; 5],
    /// MESA's opacity at the solver call (`AUX`), cm^2 g^-1.
    pub aux_opacity: f64,
    pub model: u64,
    pub k: usize,
}

/// Loads every `every`-th snapshot of `dir`; returns the chemical ids (in
/// capture species order) and the zones.
///
/// # Panics
/// On any capture error (prototype harness).
#[must_use]
pub fn load(dir: &Path, every: usize) -> (Vec<usize>, Vec<Zone>) {
    let cap = Capture::open(dir).expect("capture");
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = cap
        .manifest
        .species_names
        .iter()
        .map(|n| {
            cat.get_nuclide_index(n.trim())
                .unwrap_or_else(|| panic!("species {n}"))
        })
        .collect();
    let ln10 = core::f64::consts::LN_10;
    let mut out = Vec::new();
    for (i, s) in cap.manifest.snapshots.iter().enumerate() {
        if i % every != 0 {
            continue;
        }
        let snap = cap.snapshot(s.star, s.model, s.call).expect("snapshot");
        let (Ok(st), Ok(aux)) = (snap.state_with_age(0.0), snap.aux()) else {
            continue;
        };
        for k in 0..st.n_zones() {
            out.push(Zone {
                ln_rho: st.ln_rho[k],
                ln_t: st.ln_t[k],
                rho: Exact::exp(st.ln_rho[k]),
                t: Exact::exp(st.ln_t[k]),
                log_rho: st.ln_rho[k] / ln10,
                log_t: st.ln_t[k] / ln10,
                x: (0..st.x.n_species()).map(|j| st.x.get(j, k)).collect(),
                aux: [
                    aux.chi_rho[k],
                    aux.chi_t[k],
                    aux.cp[k],
                    aux.p_eos[k],
                    aux.grad_a[k],
                ],
                aux_opacity: aux.opacity[k],
                model: s.model,
                k,
            });
        }
    }
    (chem_id, out)
}
