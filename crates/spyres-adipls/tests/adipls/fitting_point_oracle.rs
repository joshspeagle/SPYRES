// SPDX-License-Identifier: GPL-3.0-or-later
//! Fitting point after truncation against MESA `26.4.1` `libadipls.a`
//! (`adipls.c.d.f:1669-1696`, `#1489`).
//!
//! `adipls_oracle_driver` ran one radial scan on a 497-point model with the
//! four control sets in `benchmarks/fortran_mesa/adipls_oracles/data/
//! fitting_point_reset/` and wrote every mode and, after the call, the
//! fitting-point entries `csummm(10:14)` (the `CFIT` row). With
//! `xtrnct = 0.1` the model is truncated at `nw1 = 28`, and
//! `nfit = nw1-1+frfit*(nn+1-nw1)` follows when `nfit <= nibc`:
//!
//! | row | `xtrnct` | `xfit` | `nfit` before | MESA `nfit` after |
//! | :-- | --: | --: | --: | --: |
//! | A | 0.1 | 0 | -1 | 26 (the call ends in `shtint`, `detnrm = 0`) |
//! | B | 0.1 | 0.02 | 15 | 41 |
//! | D | 0.1 | 0.5 | 140 | 140 (no reset) |
//! | E | 0 | 0.02 | 15 | 15 (no truncation) |
//!
//! Row A is the case in which the truncation of the whole sum matters: with
//! `frfit = -1/nn` the product is `-0.9457`, and `27 - 0.9457` truncates to
//! 26 while truncating the product alone would give 27.

use std::fs;
use std::path::PathBuf;

use spyres_adipls::{
    parse_adipls_pruned_in, set_adipls_controls, AdiplsCallResult,
    AdiplsControlState, AdiplsSolver, AdiplsTapEvent, AmdlAa, FrqRecord,
    FrqStream, TapRecorder,
};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/adipls_oracles/data/fitting_point_reset",
    )
}

fn hex(word: &str) -> u64 {
    u64::from_str_radix(word.trim(), 16)
        .unwrap_or_else(|err| panic!("bad hex `{word}`: {err}"))
}

fn read(name: &str) -> String {
    fs::read_to_string(dir().join(name))
        .unwrap_or_else(|err| panic!("read {name}: {err}"))
}

/// `(data, x, aa)` of `model.tsv`; rows 6 to 9 of `aa` stay unset.
fn model() -> ([f64; 8], Vec<f64>, AmdlAa) {
    let text = read("model.tsv");
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
    assert_eq!(head[0], "DATA");
    let mut data = [0.0_f64; 8];
    for (slot, w) in data.iter_mut().zip(&head[1..]) {
        *slot = f64::from_bits(hex(w));
    }
    let mut x = Vec::new();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); 6];
    for line in lines {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 7);
        x.push(f64::from_bits(hex(f[0])));
        for (c, w) in cols.iter_mut().zip(&f[1..]) {
            c.push(f64::from_bits(hex(w)));
        }
    }
    let nn = x.len();
    let mut aa = AmdlAa::new_unset(nn);
    for (k, row) in [1_usize, 2, 3, 4, 5, 10].into_iter().enumerate() {
        aa.set_row(row, cols[k].clone()).expect("set row");
    }
    (data, x, aa)
}

/// Controls of the single call in `calls.list`.
fn controls(base: &AdiplsControlState) -> AdiplsControlState {
    controls_at(base, "calls.list", 0)
}

/// Controls of line `idx` of a call list (the 24 fields after the model,
/// redistribution and id columns that `adipls_oracle_driver` reads).
#[allow(clippy::cast_possible_truncation)]
fn controls_at(
    base: &AdiplsControlState,
    file: &str,
    idx: usize,
) -> AdiplsControlState {
    let text = read(file);
    let line = text.lines().nth(idx).expect("call list line");
    let f: Vec<&str> = line.split('\t').collect();
    assert_eq!(f.len(), 28);
    let r = |i: usize| f64::from_bits(hex(f[4 + i]));
    let n = |i: usize| -> i32 { f[16 + i].parse().expect("integer control") };
    let mut c = *base;
    let el = r(0);
    assert_eq!(f64::from(el as i32).to_bits(), el.to_bits());
    set_adipls_controls(
        &mut c,
        el as i32,
        n(0),
        r(1),
        r(2),
        n(3),
        n(7),
        r(5),
        r(6),
        r(7),
        n(4),
        n(8),
        n(9),
        n(10),
        n(11),
    );
    c
}

/// One mode as the driver writes it: the `MODE`, `OBS` and `CSUM` records.
struct OracleMode {
    el: i32,
    order: i32,
    em: i32,
    freq: u64,
    inertia: u64,
    obs: [u64; 10],
    csum: [u64; 50],
}

struct Oracle {
    ierr: i32,
    /// `CALL` row: control mismatches the driver counts (it sets only some
    /// controls, so rows A to E report 5) and the model size.
    nmis: i32,
    nn: usize,
    modes: Vec<OracleMode>,
    cfit: [u64; 5],
}

fn oracle(row: &str) -> Oracle {
    let mut calls = oracle_calls(&format!("oracle_{row}.tsv"));
    assert_eq!(calls.len(), 1, "row {row}: one call");
    calls.pop().unwrap()
}

fn empty_oracle() -> Oracle {
    Oracle {
        ierr: i32::MIN,
        nmis: i32::MIN,
        nn: 0,
        modes: Vec::new(),
        cfit: [0; 5],
    }
}

/// Every call of one driver output: the modes of a call come first, then its
/// `CALL` and `CFIT` records.
fn oracle_calls(file: &str) -> Vec<Oracle> {
    let text = read(file);
    let mut calls = Vec::new();
    let mut o = empty_oracle();
    let mut pending: Option<OracleMode> = None;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "CALL" => {
                assert_eq!(f.len(), 5, "CALL row");
                assert_eq!(f[1], (calls.len() + 1).to_string(), "call id");
                assert!(o.ierr == i32::MIN, "two CALL rows for one call");
                o.ierr = f[2].parse().unwrap();
                o.nmis = f[3].parse().unwrap();
                o.nn = f[4].parse().unwrap();
            }
            "MODE" => {
                assert!(pending.is_none(), "MODE without CSUM");
                assert_eq!(f.len(), 8);
                assert_eq!(f[1], (calls.len() + 1).to_string(), "call id");
                assert_eq!(f[2], (o.modes.len() + 1).to_string(), "mode");
                pending = Some(OracleMode {
                    el: f[3].parse().unwrap(),
                    order: f[4].parse().unwrap(),
                    em: f[5].parse().unwrap(),
                    freq: hex(f[6]),
                    inertia: hex(f[7]),
                    obs: [0; 10],
                    csum: [0; 50],
                });
            }
            "OBS" => {
                assert_eq!(f.len(), 13);
                assert_eq!(f[1], (calls.len() + 1).to_string(), "call id");
                assert_eq!(f[2], (o.modes.len() + 1).to_string(), "mode");
                let m = pending.as_mut().expect("OBS after MODE");
                for (slot, s) in m.obs.iter_mut().zip(&f[3..]) {
                    *slot = hex(s);
                }
            }
            "CSUM" => {
                assert_eq!(f.len(), 53);
                assert_eq!(f[1], (calls.len() + 1).to_string(), "call id");
                assert_eq!(f[2], (o.modes.len() + 1).to_string(), "mode");
                let mut m = pending.take().expect("CSUM after MODE");
                for (slot, s) in m.csum.iter_mut().zip(&f[3..]) {
                    *slot = hex(s);
                }
                o.modes.push(m);
            }
            "CFIT" => {
                assert_eq!(f.len(), 7, "CFIT row");
                assert_eq!(f[1], (calls.len() + 1).to_string(), "call id");
                for (slot, s) in o.cfit.iter_mut().zip(&f[2..]) {
                    *slot = hex(s);
                }
                assert!(pending.is_none(), "MODE without CSUM");
                assert!(o.ierr != i32::MIN, "CFIT without a CALL row");
                calls.push(std::mem::replace(&mut o, empty_oracle()));
            }
            other => panic!("unexpected record {other} in {file}"),
        }
    }
    assert!(
        pending.is_none() && o.modes.is_empty() && o.ierr == i32::MIN,
        "records after the last CFIT"
    );
    assert!(!calls.is_empty(), "CALL and CFIT rows");
    calls
}

/// One row: modes, the `csummm(10:14)` entries and the fitting point.
fn check(row: &str, nfit_expected: usize) {
    let o = oracle(row);
    let (data, x, aa) = model();
    let input = parse_adipls_pruned_in(&read(&format!("pruned_{row}.in")))
        .expect("parse pruned input");
    let base = AdiplsControlState::from_input(&input);
    assert_eq!(o.nn, x.len(), "row {row}: CALL row nn");
    let ctl = controls(&base);
    let mut rec = TapRecorder::new();
    let result = AdiplsSolver::new(input)
        .with_io_dir(crate::io_dir())
        .run_call_with_observer(&ctl, &x, &aa, data, &mut rec);

    // x(nfit) is the CFIT value; the matching point of the first
    // integration is the Rust fitting point.
    let nfit = rec
        .events
        .iter()
        .find_map(|e| match e {
            AdiplsTapEvent::Det { nfit, .. } => Some(*nfit),
            _ => None,
        })
        .expect("a sigint tap");
    assert_eq!(nfit, nfit_expected, "row {row}: nfit");
    assert_eq!(
        x[nfit - 1].to_bits(),
        o.cfit[4],
        "row {row}: csummm(14) = x(nfit)"
    );
    if o.ierr != 0 {
        // MESA's `ierr_param = -1` after `shtint` finds `detnrm = 0`
        // (`shtint.c.d.f:217-221`) is an explicit error here; no mode is
        // returned on either side.
        let err = result.expect_err("row ends in sigscn with icry = -1");
        // The stop is the `detnrm = 0` one: the scan found no sign change
        // and `sigscn` ends with `icry = -1` (`sigscn.c.d.f:177`).
        assert!(
            format!("{err}").contains("sigscn")
                && format!("{err}").contains("icry=-1"),
            "row {row}: {err}"
        );
        // The stop is the one `sigint` reports: its exit tap carries
        // `icry = -1` from `shtint` (`solve.rs` `detnrm == 0`), not a
        // `signew` failure (which returns its own error before a `DET`).
        let det_icry = rec.events.iter().find_map(|e| match e {
            AdiplsTapEvent::Det { icry, .. } => Some(*icry),
            _ => None,
        });
        assert_eq!(det_icry, Some(-1), "row {row}: DET icry");
        assert!(o.modes.is_empty(), "row {row}: modes");
        return;
    }
    let res = result.unwrap_or_else(|err| panic!("row {row}: {err}"));
    assert_eq!(res.ierr_param, o.ierr, "row {row}: ierr_param");
    {
        for (k, w) in res.csummm.as_bits()[9..14].iter().enumerate() {
            assert_eq!(*w, o.cfit[k], "row {row}: csummm({})", 10 + k);
        }
    }
    assert_modes(&res, &o, row);
}

/// Every mode of a call against the driver's `MODE`, `OBS` and `CSUM` rows.
fn assert_modes(res: &AdiplsCallResult, o: &Oracle, row: &str) {
    assert_eq!(res.modes.records.len(), o.modes.len(), "row {row}: modes");
    assert_eq!(res.obs_st.len(), o.modes.len(), "row {row}: obs_st");
    for (k, (got, want)) in res.modes.records.iter().zip(&o.modes).enumerate() {
        let t = format!("row {row} mode {k}");
        assert_eq!(got.el, want.el, "{t}: el");
        assert_eq!(got.order, want.order, "{t}: order");
        assert_eq!(got.em, want.em, "{t}: em");
        assert_eq!(got.cyclic_freq_uhz.to_bits(), want.freq, "{t}: frequency");
        assert_eq!(got.inertia.to_bits(), want.inertia, "{t}: inertia");
        let obs: Vec<u64> = got.obs_st.0.iter().map(|v| v.to_bits()).collect();
        assert_eq!(obs, want.obs, "{t}: obs_st of the mode record");
        let obs: Vec<u64> =
            res.obs_st[k].0.iter().map(|v| v.to_bits()).collect();
        assert_eq!(obs, want.obs, "{t}: obs_st of the call result");
        assert_eq!(got.csummm.as_bits(), &want.csum, "{t}: csummm");
    }
}

#[test]
fn fitting_point_of_truncated_model_below_first_point_truncates_the_whole_sum()
{
    check("A", 26);
}

#[test]
fn fitting_point_of_truncated_model_is_rescaled_into_the_retained_mesh() {
    check("B", 41);
}

#[test]
fn fitting_point_above_the_inner_boundary_is_not_rescaled() {
    check("D", 140);
}

#[test]
fn fitting_point_without_truncation_is_not_rescaled() {
    check("E", 15);
}

/// The 4-record trial grand summary (`trial.gsm`, gfortran unformatted
/// sequential: a 4-byte length before and after each record).
fn trial_stream(path: &str) -> FrqStream {
    let raw = fs::read(dir().join(path)).expect("read trial dataset");
    let mut stream = FrqStream::default();
    let mut at = 0_usize;
    let marker = |at: usize| -> usize {
        let b: [u8; 4] = raw[at..at + 4].try_into().expect("record marker");
        usize::try_from(u32::from_le_bytes(b)).unwrap()
    };
    while at < raw.len() {
        let n = marker(at);
        assert_eq!(n, 400, "50 float64 per record");
        assert_eq!(marker(at + 4 + n), n, "record end marker");
        let (words, rest) = raw[at + 4..at + 4 + n].as_chunks::<8>();
        assert_eq!(rest.len(), 0);
        let rec: Vec<f64> =
            words.iter().map(|w| f64::from_le_bytes(*w)).collect();
        stream.records.push(FrqRecord::Doubles(rec));
        at += n + 8;
    }
    assert_eq!(stream.records.len(), 4);
    stream
}

/// `sigscn` saves the `sign` of its last `signew` step (`sigscn.c.d.f:177`),
/// and a later trial-dataset call at `inomde == ninit` returns it
/// (`signew.n.d.f:243-265`) in place of the dataset's own value. Call 1 reads
/// the trial dataset (first sigma 561, the mode of order 16), call 2 scans
/// sigma from 540 to 700 (orders 16 to 18), and call 3 asks for the same trial
/// mode again: it starts at the sigma the scan ended on and returns the order
/// 18 mode, not order 16. The expected modes are the three calls of one MESA
/// 26.4.1 `libadipls.a` process (`oracle_T.tsv`, `calls_trial.list`).
#[test]
fn trial_scan_trial_calls_return_the_modes_of_the_mesa_process() {
    let (data, x, aa) = model();
    let input = parse_adipls_pruned_in(&read("pruned_T.in")).unwrap();
    let ids = i64::from(input.osc.itrds);
    let trial_path = input
        .files
        .iter()
        .find(|f| f.unit == input.osc.itrds)
        .expect("unit itrds in the file list")
        .path
        .clone();
    let base = AdiplsControlState::from_input(&input);
    let want = oracle_calls("oracle_T.tsv");
    assert_eq!(want.len(), 3);
    let solver = AdiplsSolver::new(input)
        .with_io_dir(crate::io_dir())
        .with_trial_stream(ids, trial_stream(&trial_path));
    for (k, expect) in want.iter().enumerate() {
        let c = controls_at(&base, "calls_trial.list", k);
        let mut rec = TapRecorder::new();
        let res = solver
            .run_call_with_observer(&c, &x, &aa, data, &mut rec)
            .unwrap_or_else(|err| panic!("call {}: {err}", k + 1));
        let row = format!("T{}", k + 1);
        assert_eq!(res.ierr_param, expect.ierr, "{row}: ierr_param");
        assert_eq!(expect.nmis, 0, "{row}: control mismatches");
        assert_eq!(expect.nn, x.len(), "{row}: nn");
        assert_modes(&res, expect, &row);
        for (i, w) in res.csummm.as_bits()[9..14].iter().enumerate() {
            assert_eq!(*w, expect.cfit[i], "{row}: csummm({})", 10 + i);
        }
    }
}
