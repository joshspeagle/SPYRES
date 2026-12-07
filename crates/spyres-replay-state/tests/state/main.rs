// SPDX-License-Identifier: GPL-3.0-or-later
//! State replay of a committed sample of real MESA 26.4.1 records.
//!
//! `tests/data/1p3m_ms_high_z_state_sample.replay` holds 30 calls each of
//! `do_eos_for_cell`, `store_eos_for_cell` and `do_neu_for_cell` (entry and
//! exit records, with the run's `CONFIG EOS` line and `SST_` records), cut
//! by `benchmarks/fortran_mesa/replay/make_state_sample.py` from a capture
//! of `star/1.3M_ms_high_Z`, first two models (MESA r26.4.1, gfortran
//! 15.2.0, SDK x86_64-linux-26.6.1, 2 OpenMP threads). The expected
//! results are MESA's own exit records; the negative controls check that a
//! flipped input bit, a flipped output bit and an unhydrated mapped field
//! are each reported.

#![forbid(unsafe_code)]

use std::io::Cursor;

use spyres_replay_state::{replay, Controls, FamilyReport, Report};

const SAMPLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/1p3m_ms_high_z_state_sample.replay"
));

fn run(ctl: &Controls) -> Report {
    replay(Cursor::new(SAMPLE), ctl).expect("sample replays")
}

fn differing(f: &FamilyReport) -> Vec<&str> {
    f.fields
        .iter()
        .filter(|(_, t)| t.differ > 0)
        .map(|(n, _)| n.as_str())
        .collect()
}

#[test]
fn sample_store_eos_and_neu_calls_replay_bit_identically() {
    let r = run(&Controls::default());
    for fam in ["STORE_EOS_FOR_CELL", "DO_NEU_FOR_CELL"] {
        let f = &r.families[fam];
        assert_eq!(f.calls, 30, "{fam}");
        assert_eq!(f.identical, 30, "{fam}: {:?}", differing(f));
        assert_eq!(f.unpaired, 0, "{fam}");
    }
}

#[test]
fn sample_do_eos_differs_only_in_unwritten_mass_correction() {
    // star_do_eos_for_cell does not store basic_composition_info's
    // mass_correction (star/private/micro.f90:316-319); every other mapped
    // field written by do_eos_for_cell is bit-identical.
    let r = run(&Controls::default());
    let f = &r.families["DO_EOS_FOR_CELL"];
    assert_eq!(f.calls, 30);
    assert_eq!(f.rust_errors, 0);
    assert_eq!(differing(f), vec!["mass_correction"]);
    let t = &f.fields["mass_correction"];
    assert_eq!((t.differ, t.unwritten), (30, 30));
    assert!(f.fields.len() > 40, "{} fields compared", f.fields.len());
}

#[test]
fn flipped_input_bit_is_reported() {
    let r = run(&Controls {
        flip_input: Some("lnT".into()),
        ..Controls::default()
    });
    let f = &r.families["DO_NEU_FOR_CELL"];
    assert!(f.identical < f.calls, "{:?}", differing(f));
}

#[test]
fn flipped_output_bit_is_reported_on_that_field() {
    let r = run(&Controls {
        flip_output: Some("gamma1".into()),
        ..Controls::default()
    });
    let f = &r.families["STORE_EOS_FOR_CELL"];
    assert_eq!(differing(f), vec!["gamma1"]);
    assert_eq!(f.fields["gamma1"].differ, 30);
}

#[test]
fn dropped_mapped_field_reads_poison() {
    // `zbar` is read by store_eos_for_cell for `gam` (micro.f90:480-481);
    // left unhydrated it holds the poison NaN, which reaches `gam`.
    let r = run(&Controls {
        drop: Some("zbar".into()),
        ..Controls::default()
    });
    let f = &r.families["STORE_EOS_FOR_CELL"];
    assert_eq!(differing(f), vec!["gam"]);
    assert_eq!(f.fields["gam"].poisoned, 30);
}
