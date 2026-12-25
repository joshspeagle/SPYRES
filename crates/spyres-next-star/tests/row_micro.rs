// SPDX-License-Identifier: GPL-3.0-or-later
//! The history row and the energy check from the engine's held values
//! shifted to the accepted state (`#2225`), against a fresh evaluation.
//!
//! - The shift leaves only its second-order error in the row, also on a run
//!   whose last Newton corrections are large, and the guard engages there.
//! - A sample of every zone is the fresh evaluation bit for bit (the subset
//!   path evaluates each zone on its own).
//! - A fault planted in one stage (the structure's nuclear heating off by
//!   `1e-4`) shows at full size in the rotating sample, and in the full
//!   energy check of a fresh row.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::rowmicro::{RowMicro, ShiftStats, DEFAULT_SHIFT_LIMIT};
use spyres_next_star::run::{evolve, HistoryRow, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run.
const STEPS: u64 = 12;
/// The planted fault: relative error of the structure's nuclear heating.
const FAULT: f64 = 1e-4;

fn run(cfg: &StarConfig) -> RunOutput {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e6 * YEAR;
    let out = evolve::<Exact>(cfg, start, 0.0, STEPS, |_, _, _| {})
        .expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    out
}

fn config(row: RowMicro) -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.row_micro = row;
    cfg
}

fn shifted(stride: usize) -> RowMicro {
    RowMicro::Shifted {
        limit: DEFAULT_SHIFT_LIMIT,
        stride,
    }
}

fn stats(out: &RunOutput) -> Vec<ShiftStats> {
    out.steps.iter().map(|r| r.row.1.expect("shifted")).collect()
}

/// Every column but the three from microphysics, as bits.
fn state_columns(r: &HistoryRow) -> Vec<u64> {
    [
        r.star_age,
        r.log_dt,
        r.star_mass,
        r.log_l,
        r.log_teff,
        r.log_r,
        r.center_h1,
        r.center_he4,
        r.log_center_t,
        r.log_center_rho,
    ]
    .iter()
    .map(|v| v.to_bits())
    .collect()
}

/// Largest `|log_Lnuc_a - log_Lnuc_b| / |log_Lnuc_b|` over the rows.
fn lnuc_diff(a: &RunOutput, b: &RunOutput) -> f64 {
    a.history
        .iter()
        .zip(&b.history)
        .map(|(x, y)| (x.log_lnuc - y.log_lnuc).abs() / y.log_lnuc.abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_shifted_row_agrees_with_a_fresh_one_on_a_run_with_large_corrections() {
    // A loose Newton target leaves last corrections of up to 1e-2 in
    // ln rho and ln T, so the shift and the guard both do work.
    let loose = |row| {
        let mut c = config(row);
        c.newton_target = 1e-2;
        c
    };
    let fresh = run(&loose(RowMicro::Fresh));
    let shift = run(&loose(shifted(10)));
    for (a, b) in fresh.history.iter().zip(&shift.history) {
        assert_eq!(state_columns(a), state_columns(b), "model {}", a.model_number);
        assert_eq!(a.num_zones, b.num_zones);
        assert_eq!(a.mass_conv_core.to_bits(), b.mass_conv_core.to_bits());
        assert_eq!(a.mass_conv_env.to_bits(), b.mass_conv_env.to_bits());
    }
    let d = lnuc_diff(&shift, &fresh);
    let guarded: usize = stats(&shift).iter().map(|s| s.guarded).sum();
    eprintln!("log_Lnuc rel diff {d:.3e}, guarded zones {guarded}");
    assert!(guarded > 0, "the guard never engaged");
    assert!(d < 1e-7, "log_Lnuc differs by {d:e}");
}

#[test]
fn a_sample_of_every_zone_gives_the_fresh_row_bit_for_bit() {
    let fresh = run(&config(RowMicro::Fresh));
    let all = run(&config(shifted(1)));
    for (a, b) in fresh.history.iter().zip(&all.history) {
        assert_eq!(a.log_lnuc.to_bits(), b.log_lnuc.to_bits());
        assert_eq!(a.mass_conv_core.to_bits(), b.mass_conv_core.to_bits());
        assert_eq!(a.mass_conv_env.to_bits(), b.mass_conv_env.to_bits());
    }
}

#[test]
fn a_fault_in_the_structure_heating_shows_at_full_size_in_the_sample() {
    let faulty = |row| {
        let mut c = config(row);
        c.structure_eps_nuc_factor = 1.0 + FAULT;
        c
    };
    let worst = |o: &RunOutput| {
        stats(o).iter().map(|s| s.sample_eps).fold(0.0, f64::max)
    };
    let clean = worst(&run(&config(shifted(10))));
    let fault = worst(&run(&faulty(shifted(10))));
    eprintln!("sample disagreement: clean {clean:.3e}, fault {fault:.3e}");
    assert!(clean < 0.1 * FAULT, "clean run disagrees by {clean:e}");
    assert!(
        (fault / FAULT - 1.0).abs() < 0.1,
        "the fault shows as {fault:e}"
    );
}

#[test]
fn a_fault_in_the_structure_heating_shows_in_the_full_energy_check() {
    let mut faulty = config(RowMicro::Fresh);
    faulty.structure_eps_nuc_factor = 1.0 + FAULT;
    // Conservative balance per step against the surface luminosity.
    let worst = |o: &RunOutput| {
        o.steps
            .iter()
            .filter_map(|r| r.energy)
            .filter(|e| e.1.is_finite())
            .map(|e| (e.1 / e.2).abs())
            .fold(0.0, f64::max)
    };
    let clean = worst(&run(&config(RowMicro::Fresh)));
    let fault = worst(&run(&faulty));
    eprintln!("energy check: clean {clean:.3e}, fault {fault:.3e}");
    assert!(fault > 10.0 * clean, "clean {clean:e}, fault {fault:e}");
}
