// SPDX-License-Identifier: GPL-3.0-or-later
//! Values one `adipls` call leaves for the next, against MESA `26.4.1`
//! `libadipls.a` (`#1504`).
//!
//! `adipls` has a blanket `save` (`adipls.c.d.f:104`) and a second call skips
//! the parameter read (`:489`), so values a call changes persist. Each row
//! below is a sequence of calls on one model in one MESA process
//! (`benchmarks/fortran_mesa/adipls_oracles/data/state_carry/`, inputs from
//! `state_carry_inputs.py`), and each call is compared bit for bit with the
//! driver's `MODE`, `OBS`, `CSUM`, `CALL` and `CFIT` records.
//!
//! | row | model and input | sequence | carried value the row pins |
//! | :-- | :-- | :-- | :-- |
//! | X | truncated (`xtrnct` 0.1), `ibotbc` 0 | `l` = 1, 0, 1, 0 | `icow = 2` (`adipls.c.d.f:1731-1736`) and `ibotbc = 1` (`setbcs.n.d.f:155-157`) set by an earlier call |
//! | V | row X with `ivarf = 3` | `l` = 1, 0, 1, 0 | `ivarf` reset to 1 by `varfrq` for a nonradial mode (`varfrq.n.d.f:72`) |
//! | S | row X | `l` = 0, 2 | `ibotbc = 1` set by `setbcs` for a radial call (`setbcs.n.d.f:155-157`) |
//! | T | row X input, `l` = 1 scans on model A (`data(8) = 20`), then on the model of the other rows | `iturpr = 8` set by `res_adimod` when `mod(data(8) / 10, 10) = 2` (`res_adimod.c.d.f:42-45`) and kept for a model without that code |
//! | I | `itsord = 1`, trial dataset | scan, trial, trial | `itsord = 0` set by a scan call (`adipls.c.d.f:1305-1308`) |
//! | N | untruncated (`xtrnct` 0), `itmax` 0, `nfmode` 11 | `l` = 1, 1 (MESA data only; the Rust replay stops at the unported `sigout` output) | `nfmode = mod(nfmode, 10) = 1` (`adipls.c.d.f:1342-1343`): the first call writes the `MODE` and `OBS` records of a scan point that brackets no mode (`sigscn.c.d.f:390-397`), the second does not |
//!
//! Carried values that no row here pins (`nfmode` is pinned by MESA data in
//! row N only):
//!
//! - `eps` and `iriche`: every call applies the same test again
//!   (`adipls.c.d.f:1315-1316`, `:1322-1325`).
//! - the `mdintg` 2/4 toggle: it ends at the same value from either start
//!   (`:1731-1760`).
//! - `em`: with `nsem /= 0` it is set again before use at each degree
//!   (`:1789-1793`), and with `nsem = 0` it never changes.
//! - the `lir` cursor: `kiner` calls `lir` with `l = 1`, which resets it.
//!
//! Resetting `eps`, `iriche`, the `mdintg` toggle or `em` at the
//! start of a call leaves every row passing (measured).

use std::fs;
use std::path::PathBuf;

use spyres_adipls::{
    parse_adipls_pruned_in, set_adipls_controls, AdiplsControlState,
    AdiplsError, AdiplsSolver, AmdlAa, FrqRecord, FrqStream, TapRecorder,
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/adipls_oracles/data")
}

fn hex(word: &str) -> u64 {
    u64::from_str_radix(word.trim(), 16)
        .unwrap_or_else(|err| panic!("bad hex `{word}`: {err}"))
}

fn read(rel: &str) -> String {
    fs::read_to_string(root().join(rel))
        .unwrap_or_else(|err| panic!("read {rel}: {err}"))
}

/// `(data, x, aa)` of the 497-point model; rows 6 to 9 of `aa` stay unset.
///
/// `modelA.bin` is the same model with `data(8) = 20` and `aa(6, n) = 1`
/// (`state_carry_inputs.py model-a`).
fn model(file: &str) -> ([f64; 8], Vec<f64>, AmdlAa) {
    let text = read("fitting_point_reset/model.tsv");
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
    let mut aa = AmdlAa::new_unset(x.len());
    for (k, row) in [1_usize, 2, 3, 4, 5, 10].into_iter().enumerate() {
        aa.set_row(row, cols[k].clone()).expect("set row");
    }
    match file {
        "model.bin" => {}
        "modelA.bin" => {
            data[7] = 20.0;
            aa.set_row(6, vec![1.0; x.len()]).expect("set row 6");
        }
        other => panic!("unknown model file {other}"),
    }
    (data, x, aa)
}

/// The 4-record trial grand summary (gfortran unformatted sequential).
fn trial_stream() -> FrqStream {
    let path = root().join("state_carry/trial.gsm");
    let raw = fs::read(&path).expect("read trial.gsm");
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

struct OracleMode {
    el: i32,
    order: i32,
    em: i32,
    freq: u64,
    inertia: u64,
    obs: [u64; 10],
    csum: [u64; 50],
}

#[derive(Default)]
struct OracleCall {
    ierr: i32,
    /// `CALL` row: control mismatches the driver counts (it sets every
    /// control of these rows, so 0) and the model size.
    nmis: i32,
    nn: usize,
    modes: Vec<OracleMode>,
    cfit: [u64; 5],
}

/// Every call of one driver output: modes first, then `CALL` and `CFIT`.
fn oracle(name: &str) -> Vec<OracleCall> {
    let text = read(&format!("state_carry/{name}"));
    let mut calls = Vec::new();
    let mut cur = OracleCall::default();
    let mut pending: Option<OracleMode> = None;
    let mut seen_call = false;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let id = || (calls.len() + 1).to_string();
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "CALL" => {
                assert_eq!(f.len(), 5, "CALL row");
                assert_eq!(f[1], id(), "call id");
                assert!(!seen_call, "two CALL rows for one call");
                seen_call = true;
                cur.ierr = f[2].parse().unwrap();
                cur.nmis = f[3].parse().unwrap();
                cur.nn = f[4].parse().unwrap();
            }
            "MODE" => {
                assert!(pending.is_none() && f.len() == 8, "MODE row");
                assert_eq!(f[1], id(), "call id");
                assert_eq!(f[2], (cur.modes.len() + 1).to_string(), "mode");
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
                assert_eq!(f[1], id(), "call id");
                assert_eq!(f[2], (cur.modes.len() + 1).to_string(), "mode");
                let m = pending.as_mut().expect("OBS after MODE");
                for (slot, s) in m.obs.iter_mut().zip(&f[3..]) {
                    *slot = hex(s);
                }
            }
            "CSUM" => {
                assert_eq!(f.len(), 53);
                assert_eq!(f[1], id(), "call id");
                assert_eq!(f[2], (cur.modes.len() + 1).to_string(), "mode");
                let mut m = pending.take().expect("CSUM after MODE");
                for (slot, s) in m.csum.iter_mut().zip(&f[3..]) {
                    *slot = hex(s);
                }
                cur.modes.push(m);
            }
            "CFIT" => {
                assert_eq!(f.len(), 7, "CFIT row");
                assert_eq!(f[1], id(), "call id");
                assert!(seen_call, "CFIT without a CALL row");
                seen_call = false;
                for (slot, s) in cur.cfit.iter_mut().zip(&f[2..]) {
                    *slot = hex(s);
                }
                assert!(pending.is_none());
                calls.push(std::mem::take(&mut cur));
            }
            other => panic!("unexpected record {other} in {name}"),
        }
    }
    assert!(
        pending.is_none() && cur.modes.is_empty() && !seen_call,
        "records after the last CFIT"
    );
    calls
}

/// One row: every call of `calls` on one solver built from `pruned`.
#[allow(clippy::many_single_char_names)]
fn check(row: &str, pruned: &str, calls: &str, trial: bool) {
    let want = oracle(&format!("oracle_{row}.tsv"));
    let input = parse_adipls_pruned_in(&read(&format!("state_carry/{pruned}")))
        .expect("parse pruned input");
    let base = AdiplsControlState::from_input(&input);
    let ids = i64::from(input.osc.itrds);
    let mut solver = AdiplsSolver::new(input);
    if trial {
        solver = solver.with_trial_stream(ids, trial_stream());
    }
    let text = read(&format!("state_carry/{calls}"));
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), want.len(), "row {row}: calls");
    for (k, line) in lines.iter().enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 28);
        let r = |i: usize| f64::from_bits(hex(f[4 + i]));
        let n = |i: usize| -> i32 { f[16 + i].parse().expect("integer") };
        let (data, x, aa) = model(f[2]);
        let el = r(0);
        #[allow(clippy::cast_possible_truncation)]
        let el_i32 = el as i32;
        assert_eq!(f64::from(el_i32).to_bits(), el.to_bits());
        let mut c = base;
        set_adipls_controls(
            &mut c,
            el_i32,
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
        let mut rec = TapRecorder::new();
        let res = solver
            .run_call_with_observer(&c, &x, &aa, data, &mut rec)
            .unwrap_or_else(|err| panic!("row {row} call {}: {err}", k + 1));
        let o = &want[k];
        let tag = format!("row {row} call {}", k + 1);
        assert_eq!(o.nmis, 0, "{tag}: CALL row control mismatches");
        assert_eq!(o.nn, x.len(), "{tag}: CALL row nn");
        assert_eq!(res.ierr_param, o.ierr, "{tag}: ierr_param");
        for (i, w) in res.csummm.as_bits()[9..14].iter().enumerate() {
            assert_eq!(*w, o.cfit[i], "{tag}: csummm({})", 10 + i);
        }
        assert_eq!(res.modes.records.len(), o.modes.len(), "{tag}: modes");
        assert_eq!(res.obs_st.len(), o.modes.len(), "{tag}: obs_st");
        for (m, (got, w)) in res.modes.records.iter().zip(&o.modes).enumerate()
        {
            let t = format!("{tag} mode {m}");
            assert_eq!(got.el, w.el, "{t}: el");
            assert_eq!(got.order, w.order, "{t}: order");
            assert_eq!(got.em, w.em, "{t}: em");
            assert_eq!(got.cyclic_freq_uhz.to_bits(), w.freq, "{t}: frequency");
            assert_eq!(got.inertia.to_bits(), w.inertia, "{t}: inertia");
            let obs: Vec<u64> =
                res.obs_st[m].0.iter().map(|v| v.to_bits()).collect();
            assert_eq!(obs, w.obs, "{t}: obs_st");
            assert_eq!(got.csummm.as_bits(), &w.csum, "{t}: csummm");
        }
    }
}

#[test]
fn truncated_model_radial_call_after_a_nonradial_one_keeps_cowling_icow() {
    check("X", "pruned_X.in", "calls_X.list", false);
}

#[test]
fn ivarf_three_is_reset_to_one_by_a_nonradial_mode_for_later_calls() {
    check("V", "pruned_V.in", "calls_X.list", false);
}

#[test]
fn itsord_is_cleared_by_a_scan_call_for_the_trial_call_after_it() {
    check("I", "pruned_I.in", "calls_I.list", true);
}

#[test]
fn ibotbc_set_by_a_radial_call_applies_to_the_nonradial_call_after_it() {
    check("S", "pruned_X.in", "calls_S.list", false);
}

#[test]
fn iturpr_eight_from_a_ggt_model_stays_for_the_model_after_it() {
    check("T", "pruned_X.in", "calls_T.list", false);
}

/// Row N is MESA's evidence that `nfmode` carries (call 1 writes the `MODE`
/// and `OBS` records of a scan point that brackets no mode, call 2 does not,
/// so the modes per call are 3 and 2). The replay needs the `sigout`
/// eigenfunction output that Package A2b has not ported
/// (`postproc.rs`, `nfmode`/`nfmscn` `UnsupportedControl`, #171), so until
/// then the solver must stop with that explicit error on call 1 rather than
/// return modes without the gated record.
#[test]
#[allow(clippy::many_single_char_names)]
fn nfmode_eleven_row_is_an_explicit_unported_error_until_sigout_is_ported() {
    let want = oracle("oracle_N.tsv");
    let modes: Vec<usize> = want.iter().map(|c| c.modes.len()).collect();
    assert_eq!(modes, [3, 2], "MESA rows of the nfmode carry");
    assert_eq!(want[0].modes[0].order, 0, "scan-point MODE of call 1");
    let input = parse_adipls_pruned_in(&read("state_carry/pruned_N.in"))
        .expect("parse pruned input");
    assert_eq!(input.out.nfmode, 11);
    let text = read("state_carry/calls_N.list");
    let f: Vec<&str> = text.lines().next().unwrap().split('\t').collect();
    let n = |i: usize| -> i32 { f[16 + i].parse().expect("integer") };
    let r = |i: usize| f64::from_bits(hex(f[4 + i]));
    let (data, x, aa) = model(f[2]);
    let mut c = AdiplsControlState::from_input(&input);
    set_adipls_controls(
        &mut c,
        1,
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
    let err = AdiplsSolver::new(input)
        .run_call_with_observer(&c, &x, &aa, data, &mut TapRecorder::new())
        .map(|_| ())
        .unwrap_err();
    assert!(
        matches!(
            err,
            AdiplsError::UnsupportedControl {
                control: "nfmode",
                ..
            }
        ),
        "{err}"
    );
}
