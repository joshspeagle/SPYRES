// SPDX-License-Identifier: GPL-3.0-or-later
//! `setup_weaklib_table` and the bicubic evaluation helpers
//! (`rates/private/weaklib_tables.f90`) against MESA 26.4.1's own
//! `weaklib_rate_table%setup`
//! (`benchmarks/fortran_mesa/rates_oracles/gen_weaklib_setup_oracle.f90`).

#![allow(clippy::similar_names)]

use std::path::PathBuf;

use spyres_const::LN10;
use spyres_math::exp10;

use spyres_rates::weaklib_setup::{
    do_bicubic_interpolations, interpolate_weaklib_table,
    setup_for_bicubic_interpolations, setup_weaklib_table, WeaklibRateTable,
    I_LCAPTURE, I_LDECAY, I_LNEUTRINO,
};

const T9S: [f64; 6] = [0.01, 0.1, 0.2, 0.5, 1.0, 3.0];
const LYR: [f64; 5] = [1.0, 2.0, 3.0, 4.5, 6.0];

fn oracle_text() -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/rates_oracles/\
         mesa_26_4_1_weaklib_setup_oracle.tsv",
    );
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()))
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

struct Row<'a> {
    kind: &'a str,
    mode: usize,
    ii: usize,
    k: usize,
    m: usize,
    comp: usize,
    bits: u64,
}

fn rows(text: &str) -> Vec<Row<'_>> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .skip(1)
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            assert_eq!(c.len(), 7, "columns of {l}");
            Row {
                kind: c[0],
                mode: c[1].parse().unwrap(),
                ii: c[2].parse().unwrap(),
                k: c[3].parse().unwrap(),
                m: c[4].parse().unwrap(),
                comp: c[5].parse().unwrap(),
                bits: hex(c[6]),
            }
        })
        .collect()
}

#[test]
fn setup_matches_mesa_for_pm_and_bicubic_and_bicubic_evaluation_inputs() {
    let text = oracle_text();
    let all = rows(&text);
    let mut consumed = 0usize;
    let consumed_ev = std::cell::Cell::new(0usize);
    for mode in 0..2usize {
        let bicubic = mode == 1;
        let mut t = WeaklibRateTable::new(&T9S, &LYR);
        for r in all.iter().filter(|r| r.mode == mode && r.kind == "in") {
            let at = t.index(0, r.k - 1, r.m - 1, r.ii - 1);
            t.data[at] = f64::from_bits(r.bits);
            consumed += 1;
        }
        setup_weaklib_table(&mut t, bicubic).expect("setup succeeds");
        for r in all.iter().filter(|r| r.mode == mode && r.kind == "out") {
            let at = t.index(r.comp - 1, r.k - 1, r.m - 1, r.ii - 1);
            assert_eq!(
                t.data[at].to_bits(),
                r.bits,
                "mode {mode} ii {} k {} m {} comp {}",
                r.ii,
                r.k,
                r.m,
                r.comp
            );
            consumed += 1;
        }
        // Evaluation points of the oracle: `interpolate_weaklib_table`
        // (`weaklib_tables.f90:185-495`) with `weak_bicubic` true (bicubic)
        // and false (linear).
        for k in 1..=4usize {
            let pick = |kind: &str| {
                all.iter()
                    .find(|r| r.mode == mode && r.kind == kind && r.k == k)
                    .map(|r| {
                        consumed_ev.set(consumed_ev.get() + 1);
                        f64::from_bits(r.bits)
                    })
                    .unwrap()
            };
            let (t9, ly) = (pick("ev_t9"), pick("ev_ly"));
            let ev = interpolate_weaklib_table(&t, t9, ly, bicubic).unwrap();
            assert_eq!(ev.ierr, 0);
            if bicubic {
                // The building blocks agree with the composed routine.
                let s = setup_for_bicubic_interpolations(&t, t9, ly).unwrap();
                let (ld, _, _) =
                    do_bicubic_interpolations(&t, I_LDECAY - 1, &s);
                let (lc, _, _) =
                    do_bicubic_interpolations(&t, I_LCAPTURE - 1, &s);
                assert_eq!(
                    (exp10(ld) + exp10(lc)).to_bits(),
                    ev.lambda.to_bits()
                );
                let _ = (I_LNEUTRINO, LN10);
            }
            for (name, got) in [
                ("lambda", ev.lambda),
                ("dlambda_dlnT", ev.dlambda_dln_t),
                ("dlambda_dlnRho", ev.dlambda_dln_rho),
                ("Qneu", ev.qneu),
                ("dQneu_dlnT", ev.dqneu_dln_t),
                ("dQneu_dlnRho", ev.dqneu_dln_rho),
            ] {
                assert_eq!(
                    got.to_bits(),
                    pick(name).to_bits(),
                    "mode {mode} {name} at point {k}"
                );
            }
        }
    }
    assert_eq!(
        consumed + consumed_ev.get(),
        all.len(),
        "every oracle row is read or named"
    );
}
