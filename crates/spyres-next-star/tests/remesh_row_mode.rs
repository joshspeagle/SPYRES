// SPDX-License-Identifier: GPL-3.0-or-later
//! The remesh plan does not depend on how the history row was formed
//! (`#2225`).
//!
//! The driver hands the row's microphysics to the next remesh plan, which
//! takes them in place of its own evaluation. Only zones whose row values
//! are exact evaluations are taken; shifted zones are evaluated by the
//! plan. A run with remeshing therefore follows the same trajectory, bit
//! for bit, whether the row is a fresh evaluation or the shifted held data
//! (with and without the rotating sample).

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::rowmicro::{RowMicro, DEFAULT_SHIFT_LIMIT};
use spyres_next_star::run::{evolve, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run: long enough for remeshes of cache-kept cells.
const STEPS: u64 = 300;

fn run(row: RowMicro) -> RunOutput {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.row_micro = row;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let out = evolve::<Exact>(&cfg, s, 0.0, STEPS, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    out
}

/// The final state's unknowns and composition, and every step's size, as
/// bits.
fn fingerprint(o: &RunOutput) -> Vec<u64> {
    let s = &o.final_state;
    let mut v: Vec<u64> = [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum]
        .iter()
        .flat_map(|f| f.iter().map(|x| x.to_bits()))
        .collect();
    for i in 0..s.x.n_species() {
        v.extend(s.x.species(i).iter().map(|x| x.to_bits()));
    }
    v.extend(o.steps.iter().map(|r| r.dt.to_bits()));
    v
}

#[test]
fn a_run_with_remeshing_is_the_same_bits_with_a_fresh_or_a_shifted_row() {
    let fresh = run(RowMicro::Fresh);
    let remeshes = fresh.steps.iter().filter(|r| r.remap.is_some()).count();
    assert!(remeshes > 10, "only {remeshes} remeshes: the check is weak");
    for stride in [10, 0] {
        let shifted = run(RowMicro::Shifted {
            limit: DEFAULT_SHIFT_LIMIT,
            stride,
        });
        assert_eq!(
            fingerprint(&fresh),
            fingerprint(&shifted),
            "stride {stride}"
        );
    }
}
