// SPDX-License-Identifier: GPL-3.0-or-later
//! Behavioural tests of the `srdist` mesh redistribution driver
//! (`adipls/adipack.c/adiajobs/sr/srdist.c.d.f:1-1407`, `#171`) and of the
//! list-directed reads of `redistrb.c.pruned.in` (`srdist.c.d.f:217-233`).
//!
//! These are structural checks on a synthetic model, not MESA oracles: no
//! MESA 26.4.1 test case redistributes the mesh, and an exact `srdist`
//! oracle needs a driver mode that feeds it a stored model (not built yet).

use spyres_adipls::{
    parse_redistrb_pruned_in, srdist, SrdistArrays, SrdistState, COMGRP_NNMAX,
};

const IAA: usize = 10;
const IVAR: usize = 6;

/// A smooth, convectively stable synthetic AMDL model of `nh` points with
/// a regular centre and a non-singular surface (`data(7) = -1`).
#[allow(clippy::cast_precision_loss)]
fn synthetic_model(nh: usize) -> (Vec<f64>, Vec<f64>, [f64; 8]) {
    let mut x = vec![0.0_f64; nh];
    let mut aa = vec![f64::NAN; IAA * nh];
    for n in 0..nh {
        let xv = n as f64 / (nh - 1) as f64;
        x[n] = xv;
        let x2 = xv * xv;
        aa[IAA * n] = 1.0 - 0.5 * x2;
        aa[IAA * n + 1] = 2.0 * x2 / (1.05 - xv);
        aa[IAA * n + 2] = 5.0 / 3.0;
        aa[IAA * n + 3] = 0.1 * x2;
        aa[IAA * n + 4] = 3.0 * (1.0 - 0.9 * x2);
    }
    let data = [2.0e33, 7.0e10, 1.0e17, 100.0, 1.0, 1.1, -1.0, 0.0];
    (x, aa, data)
}

fn input(lines: &str) -> SrdistState {
    SrdistState::new(parse_redistrb_pruned_in(lines).expect("parse"))
}

fn run(
    st: &mut SrdistState,
    nh0: usize,
    nn_new: usize,
) -> (
    Result<i32, spyres_adipls::AdiplsError>,
    Vec<f64>,
    Vec<f64>,
    usize,
) {
    let (mut x, mut aa, mut data) = synthetic_model(nh0);
    let mut xn = vec![f64::NAN; nn_new];
    let mut an = vec![f64::NAN; IAA * nn_new];
    let mut omgrtp = vec![0.0_f64; COMGRP_NNMAX];
    let mut nh = nh0;
    let mut nn = nn_new;
    let r = {
        let mut a = SrdistArrays {
            x: &mut x,
            aa: &mut aa,
            data: &mut data,
            xn: &mut xn,
            an: &mut an,
            nh: &mut nh,
            nn: &mut nn,
            ivar: IVAR,
            iaa: IAA,
            ian: IAA,
            isprtp: 0,
            omgrtp: &mut omgrtp,
            istdpr: 1,
            i_inout: 0,
        };
        srdist(st, &mut a)
    };
    (r, xn, an, nn)
}

/// A list-directed read continues onto later records until every item has
/// a value and ignores the rest of its last record (`srdist.c.d.f:217-233`).
#[test]
fn redistrb_reads_continue_across_records_and_skip_extra_values() {
    let cfg = parse_redistrb_pruned_in(
        "401 0 99 99\n21 0\n0 0.5 1e-3 10 0\n1 1 1 0 0 0 0 0 0\n50 2 0 3 0\n0 0 0 0 2 3\n",
    )
    .expect("parse");
    assert_eq!(cfg.nn, 401);
    assert_eq!(cfg.icase, 21);
    // `icase >= 20`: `nsmth = 9`, `ndisc = -abs(xdisc)*nn` truncated, then
    // `-60` for `icase < 100` (`srdist.c.d.f:274-281`).
    assert_eq!(cfg.nsmth, 9);
    assert_eq!(cfg.ndisc, -60);
    assert_eq!(cfg.ndisca, 60);
    assert_eq!(cfg.nout, 50);
    assert_eq!(cfg.idsout, 3);
}

/// With `icase < 20` the parameter input reads `ndisc` (`srdist.c.d.f:336`),
/// which only `icase >= 20` sets (`:274-281`): an explicit error (#169).
#[test]
fn redistrb_icase_below_20_errors_on_never_set_ndisc() {
    for icase in [0, 1, 11, 12] {
        let err = parse_redistrb_pruned_in(&format!(
            "401 0\n{icase} 0 0 0 0.001 10 0\n1 40 0.01 0 0 0 0 0 0\n100 2 0 3 0\n0 0 0 0 2 3\n"
        ))
        .expect_err("ndisc never set");
        assert!(err.to_string().contains("ndisc"), "{err}");
    }
}

/// `icase = 20` (smoothing and the new discontinuity test, with the input
/// `cg`, `cx` and `ca`): the new mesh has `nn` points, starts at the centre
/// and increases strictly (`srdist.c.d.f:880-1181`).
#[test]
fn srdist_icase_20_gives_monotonic_mesh_of_nn_points() {
    let mut st = input("401 0\n20 0 0 0 0.001 10 0\n1 40 0.01 0 0 0 0 0 0\n100 2 0 3 0\n0 0 0 0 2 3\n");
    let (r, xn, an, nn) = run(&mut st, 301, 401);
    assert_eq!(r.expect("srdist"), 0);
    assert_eq!(nn, 401);
    assert_eq!(xn[0].to_bits(), 0.0_f64.to_bits());
    for n in 1..nn {
        assert!(xn[n] > xn[n - 1], "xn not increasing at {n}");
        for i in 0..5 {
            assert!(
                an[IAA * n + i].is_finite(),
                "an({}, {}) not finite",
                i + 1,
                n + 1
            );
        }
    }
    assert!((xn[nn - 1] - 1.0).abs() < 1.0e-12);
}

/// The revised p-mode preset (`icase = 21`, smoothing and the new
/// discontinuity test) on a model without discontinuities.
#[test]
fn srdist_icase_21_runs_with_smoothing_and_no_discontinuity() {
    let mut st = input("401 0\n21 0 0 0 0.001 10 0\n1 40 0.01 0 0 0 0 0 0\n100 2 0 3 0\n0 0 0 0 2 3\n");
    let (r, xn, _an, nn) = run(&mut st, 301, 401);
    assert_eq!(r.expect("srdist"), 0);
    assert!(xn[..nn].windows(2).all(|w| w[1] > w[0]));
    // `rnmean` keeps `nsmth = 9` odd (`srdist.c.d.f:849`).
    assert_eq!(st.cfg.nsmth, 9);
}

/// A first call with a congruent mesh skips the setting of `kinter`,
/// `ninter` and `nnew` and interpolates on those never-set `save`d integers
/// (`srdist.c.d.f:518-529, 889-972`, #169).
#[test]
fn srdist_congruent_first_call_errors_on_never_set_intervals() {
    let mut st = input("401 1\n20 0 0 0 0.001 10 0\n1 40 0.01 0 0 0 0 0 0\n100 2 0 3 0\n0 0 0 0 2 3\n");
    let (r, ..) = run(&mut st, 301, 401);
    let err = r.expect_err("never-set intervals");
    assert!(err.to_string().contains("icnmsh"), "{err}");
}

/// More old points than allocated new points: upstream writes `xn(n)` and
/// `an(1,n)` for `n` up to `nh` (`srdist.c.d.f:839, 911`), past `nn_new`.
#[test]
fn srdist_errors_when_old_mesh_exceeds_new_allocation() {
    let mut st = input("201 0\n20 0 0 0 0.001 10 0\n1 40 0.01 0 0 0 0 0 0\n100 2 0 3 0\n0 0 0 0 2 3\n");
    let (r, ..) = run(&mut st, 301, 201);
    assert!(r.is_err());
}

/// `i_inout = 1` reads and writes the model through files
/// (`srdist.c.d.f:405-460`); MESA 26.4.1's standalone `redistrb.c.d.x`
/// never reaches it with `common/cstdio` set, so it is an explicit error
/// (#1693).
#[test]
fn srdist_with_i_inout_1_is_an_explicit_error() {
    let mut st = SrdistState::new(
        parse_redistrb_pruned_in(
            "401 0\n21 0\n0 0.5 1e-3 10 0\n1 1 1 0 0 0 0 0 0\n50 2 0 3 0\n0 0 0 0 2 3\n",
        )
        .expect("parse"),
    );
    let (mut x, mut aa, mut data) = synthetic_model(200);
    let mut xn = vec![f64::NAN; 401];
    let mut an = vec![f64::NAN; IAA * 401];
    let mut omgrtp = vec![0.0_f64; COMGRP_NNMAX];
    let (mut nh, mut nn) = (200, 401);
    let mut a = SrdistArrays {
        x: &mut x,
        aa: &mut aa,
        data: &mut data,
        xn: &mut xn,
        an: &mut an,
        nh: &mut nh,
        nn: &mut nn,
        ivar: IVAR,
        iaa: IAA,
        ian: IAA,
        isprtp: 0,
        omgrtp: &mut omgrtp,
        istdpr: 1,
        i_inout: 1,
    };
    let err = srdist(&mut st, &mut a).expect_err("i_inout = 1");
    assert!(err.to_string().contains("#1693"), "{err}");
}
