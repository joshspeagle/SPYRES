// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen arm: the first real star's adapter path (#2222), reproduced
//! for comparisons and timing. Borrowed from the frozen engine (labelled):
//! `spyres-eos::eos_dt_get_zones_with_logs`.

use spyres_eos::{eos_dt_get_zones_with_logs, EosConfig, HelmTable};
use spyres_next_engine::micro::{BatchOutput, EosOut, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_num::{Exact, MathPolicy};

use crate::fast::{write_eos_out, ZoneEos};
use crate::zones::Zone;

const LN10: f64 = spyres_const::LN10;

/// The adapter path: frozen zone results (rayon over zones, as the adapter
/// calls it) converted to `EosOut` the adapter's way.
///
/// # Panics
///
/// On a frozen error (harness use).
#[must_use]
pub fn frozen_zones(
    chem_id: &[usize],
    cfg: &EosConfig,
    input: &ThermoBatch,
) -> Vec<ZoneEos> {
    let ht = HelmTable::builtin().expect("HELM table");
    let n = input.len();
    let ns = chem_id.len();
    let rho: Vec<f64> = input.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
    let lrho: Vec<f64> = input.ln_rho.iter().map(|&v| v / LN10).collect();
    let t: Vec<f64> = input.ln_t.iter().map(|&v| Exact::exp(v)).collect();
    let lt: Vec<f64> = input.ln_t.iter().map(|&v| v / LN10).collect();
    let mut xa = Vec::with_capacity(n * ns);
    for k in 0..n {
        for s in 0..ns {
            xa.push(input.x.get(s, k));
        }
    }
    eos_dt_get_zones_with_logs(ht, &rho, &lrho, &t, &lt, chem_id, &xa, cfg)
        .expect("frozen eosDT")
        .iter()
        .map(ZoneEos::from_frozen)
        .collect()
}

/// [`frozen_zones`] written into an `EosOut`.
#[must_use]
pub fn frozen_eos_out(
    chem_id: &[usize],
    cfg: &EosConfig,
    input: &ThermoBatch,
) -> EosOut {
    let r = frozen_zones(chem_id, cfg, input);
    let mut out = EosOut::default();
    out.resize(input.len());
    for (k, z) in r.iter().enumerate() {
        write_eos_out(&mut out, k, input.ln_t[k], z);
    }
    out
}

/// A batch of captured zones.
#[must_use]
pub fn batch(zones: &[Zone]) -> ThermoBatch {
    let n = zones.len();
    let ns = zones.first().map_or(0, |z| z.x.len());
    let mut x = SpeciesMajor::zeros(ns, n);
    for (k, z) in zones.iter().enumerate() {
        for (s, &v) in z.x.iter().enumerate().take(ns) {
            x.set(s, k, v);
        }
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho: zones.iter().map(|z| z.ln_rho).collect(),
        ln_t: zones.iter().map(|z| z.ln_t).collect(),
        abar: vec![1.0; n],
        zbar: vec![1.0; n],
        x,
    }
}
