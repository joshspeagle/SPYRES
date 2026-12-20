// SPDX-License-Identifier: GPL-3.0-only
//! Bit-for-bit check of the Fortran `MAX`/`MIN` operand order and NaN,
//! signed-zero and infinity behaviour of `grid_t(gr_base, x_i, x_o)`,
//! `ext_rt` `max`/`min`, `deriv(..., 'MONO')` and the row scaling of
//! `block_sysmtx_rt`/`block_sysmtx_ct` (`scale_rows_`, reached through
//! `factor` with one block) and `expand_bracket_c_` against the MESA 26.4.1 GYRE build (`tests/data/mesa_26_4_1_gyre_minmax_rows.tsv`, produced by
//! `benchmarks/fortran_mesa/gyre_minmax_oracle/gen_gyre_minmax_oracle.f90`).
//! Every row the driver wrote is compared; unknown sections fail.

#![allow(clippy::float_cmp, clippy::too_many_lines)]

use std::path::PathBuf;

use spyres_gyre::ext_complex::ExtC;
use spyres_gyre::ext_real::ExtR;
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::grid::Grid;
use spyres_gyre::interp::deriv_mono_r_;
use spyres_gyre::math_m::MathConstants;
use spyres_gyre::root_m::expand_bracket_complex;
use spyres_gyre::scalar::Scalar;
use spyres_gyre::search::Stat;
use spyres_gyre::sysmtx::BlockSysmtx;

/// Recipe that produced the rows file.
const DRIVER_DIR: &str = "benchmarks/fortran_mesa/gyre_minmax_oracle/";

fn hexf(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn bits(x: f64) -> u64 {
    x.to_bits()
}

/// Parses `n` hex words into reals.
fn reals(s: &str) -> Vec<f64> {
    s.split(' ').filter(|w| !w.is_empty()).map(hexf).collect()
}

/// Parses hex words into complex numbers (real part, imaginary part).
fn cplxs(s: &str) -> Vec<Cplx> {
    let w = reals(s);
    w.chunks(2).map(|c| Cplx::new(c[0], c[1])).collect()
}

/// `block_sysmtx_rt` / `block_sysmtx_ct` with `n = 1`: `factor` runs only
/// `scale_rows_`, so the blocks and scales after `factor` are its output.
/// Inputs: `B_i(1,3) B_o(2,3) E_l(3,3) E_r(3,3) scl_i(1) scl_o(2)`; outputs:
/// the same arrays, then `scl` fraction, then the `scl` exponent.
fn check_scale<T: Scalar + std::fmt::Debug>(
    id: &str,
    inp: &[T],
    out: &[T],
    scl_f: T,
    scl_e: i32,
    same: impl Fn(T, T) -> bool,
    ext: impl Fn(&T::Ext) -> (T, i32),
) {
    let mut sm = BlockSysmtx::<T>::new(1, 3, 1, 2);
    sm.set_b_i(&inp[0..3], &inp[27..28]);
    sm.set_b_o(&inp[3..9], &inp[28..30]);
    sm.set_e(0, &inp[9..18], &inp[18..27], T::ext_r(1.0));
    sm.factor().unwrap();
    let got: Vec<T> = sm
        .b_i
        .iter()
        .chain(&sm.b_o)
        .chain(&sm.e_l[0])
        .chain(&sm.e_r[0])
        .chain(&sm.scl_i)
        .chain(&sm.scl_o)
        .copied()
        .collect();
    assert_eq!(got.len(), out.len(), "{id}");
    for (k, (g, w)) in got.iter().zip(out).enumerate() {
        assert!(same(*g, *w), "{id} [{k}]: got {g:?}, want {w:?}");
    }
    let (f, e) = ext(&sm.scl[0]);
    assert!(
        same(f, scl_f),
        "{id} scl fraction: got {f:?}, want {scl_f:?}"
    );
    assert_eq!(e, scl_e, "{id} scl exponent");
}

#[test]
fn minmax_rows_match_reference_bits() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_minmax_rows.tsv");
    let text = std::fs::read_to_string(&path).expect(
        "rows file (regenerate with the recipe in the driver directory)",
    );
    let base = Grid::from_x(&[0.0, 0.5, 1.0]).unwrap();
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let c: Vec<&str> = line.split('\t').collect();
        let (sec, id) = (c[0], c[1]);
        // GRID_NEST rows carry the point count and the end points in two
        // tab-separated fields; the other sections carry one outputs field.
        let want = if sec == "GRID_NEST" { 5 } else { 4 };
        assert_eq!(c.len(), want, "row {line}");
        let inp: Vec<&str> = c[2].split(' ').collect();
        let out: Vec<&str> = c[3..].iter().flat_map(|f| f.split(' ')).collect();
        match sec {
            "GRID_NEST" => {
                let g = Grid::nest(&base, hexf(inp[0]), hexf(inp[1]));
                let n: usize = out[0].parse().unwrap();
                assert_eq!(g.pt.len(), n, "{sec} {id}");
                assert_eq!(bits(g.pt[0].x), bits(hexf(out[1])), "{sec} {id}");
                assert_eq!(g.pt[0].s, out[2].parse::<i32>().unwrap());
                assert_eq!(
                    bits(g.pt[n - 1].x),
                    bits(hexf(out[3])),
                    "{sec} {id}"
                );
                assert_eq!(g.pt[n - 1].s, out[4].parse::<i32>().unwrap());
            }
            "EXT_MAX" | "EXT_MIN" => {
                let a = ExtR::from_real(hexf(inp[0]));
                let b = ExtR::from_real(hexf(inp[1]));
                let r = if sec == "EXT_MAX" {
                    ExtR::max(a, b)
                } else {
                    ExtR::min(a, b)
                };
                assert_eq!(bits(r.f), bits(hexf(out[0])), "{sec} {id}");
                assert_eq!(r.e, out[1].parse::<i32>().unwrap(), "{sec} {id}");
            }
            "DERIV_MONO" => {
                let f: Vec<f64> = inp.iter().map(|s| hexf(s)).collect();
                let x = [0.0, 1.0, 2.0, 3.0, 4.0];
                let df = deriv_mono_r_(&x, &f, None, None);
                assert_eq!(out.len(), 5, "{sec} {id}");
                for (k, o) in out.iter().enumerate() {
                    assert_eq!(bits(df[k]), bits(hexf(o)), "{sec} {id} [{k}]");
                }
            }
            "SCALE_RT" | "SCALE_CT" => {
                let words: Vec<&str> =
                    c[3].split(' ').filter(|w| !w.is_empty()).collect();
                let (e_word, f_words) = words.split_last().unwrap();
                let scl_e: i32 = e_word.parse().unwrap();
                let out_s = f_words.join(" ");
                if sec == "SCALE_RT" {
                    let mut out = reals(&out_s);
                    let scl_f = out.pop().unwrap();
                    check_scale::<f64>(
                        &format!("{sec} {id}"),
                        &reals(c[2]),
                        &out,
                        scl_f,
                        scl_e,
                        |a, b| a.to_bits() == b.to_bits(),
                        |x: &ExtR| (x.f, x.e),
                    );
                } else {
                    let mut out = cplxs(&out_s);
                    let scl_f = out.pop().unwrap();
                    check_scale::<Cplx>(
                        &format!("{sec} {id}"),
                        &cplxs(c[2]),
                        &out,
                        scl_f,
                        scl_e,
                        |a, b| {
                            a.re.to_bits() == b.re.to_bits()
                                && a.im.to_bits() == b.im.to_bits()
                        },
                        |x: &ExtC| (x.f, x.e),
                    );
                }
            }
            "EXPAND_C" | "EXPAND_CT" => {
                // expand_bracket_c_ with tabulated f values (exact bits on
                // the bracket, the final f values, the status and the call
                // count). EXPAND_CT rows put NaN, infinite and signed-zero
                // parts in f_a and f_b with negative and zero tolerances:
                // the operand order of max(abs(f_a), abs(f_b)) matters
                // only for a NaN abs, when abs(f_a - f_b) (CRMATH hypot)
                // is NaN too, so both orders give these rows (#1455).
                let w: Vec<&str> =
                    c[2].split(' ').filter(|w| !w.is_empty()).collect();
                let mut za = Cplx::new(hexf(w[0]), hexf(w[1]));
                let mut zb = Cplx::new(hexf(w[2]), hexf(w[3]));
                let tol = hexf(w[4]);
                let clamp: i32 = w[5].parse().unwrap();
                let rel: i32 = w[6].parse().unwrap();
                let nseq: usize = w[7].parse().unwrap();
                let seq: Vec<Cplx> = w[9..]
                    .chunks(2)
                    .map(|p| Cplx::new(hexf(p[0]), hexf(p[1])))
                    .collect();
                assert_eq!(seq.len(), nseq, "{sec} {id}");
                let mut ncall = 0_usize;
                let mut eval = |_z: Cplx| {
                    ncall += 1;
                    Ok(if ncall <= nseq {
                        (seq[ncall - 1], Stat::Ok)
                    } else {
                        (Cplx::new(0.0, 0.0), Stat::IterMax)
                    })
                };
                let g = MathConstants::init().golden_r;
                let (stat, fab) = expand_bracket_complex(
                    &mut eval,
                    &mut za,
                    &mut zb,
                    tol,
                    g,
                    Some(clamp == 1),
                    Some(clamp == 2),
                    Some(rel == 1),
                )
                .unwrap();
                let want_stat: i32 = out[0].parse().unwrap();
                let want_calls: usize = out[1].parse().unwrap();
                let got_stat = if stat == Stat::Ok { 0 } else { 3 };
                assert_eq!(got_stat, want_stat, "{sec} {id} stat");
                assert_eq!(ncall, want_calls, "{sec} {id} calls");
                let (fa, fb) = fab.expect("both initial evaluations succeed");
                let word = |k: usize| hexf(out[2 + k]);
                for (k, (g, wnt)) in [
                    (za.re, word(0)),
                    (za.im, word(1)),
                    (zb.re, word(2)),
                    (zb.im, word(3)),
                ]
                .iter()
                .enumerate()
                {
                    assert_eq!(
                        g.to_bits(),
                        wnt.to_bits(),
                        "{sec} {id} z[{k}]: {g} ({:#018x}) vs {wnt} ({:#018x})",
                        g.to_bits(),
                        wnt.to_bits()
                    );
                }
                for (k, (g, wnt)) in [
                    (fa.re, word(4)),
                    (fa.im, word(5)),
                    (fb.re, word(6)),
                    (fb.im, word(7)),
                ]
                .iter()
                .enumerate()
                {
                    assert_eq!(g.to_bits(), wnt.to_bits(), "{sec} {id} f[{k}]");
                }
            }
            other => panic!("unknown section {other}"),
        }
        *counts.entry(sec.to_string()).or_default() += 1;
    }
    assert_eq!(counts["GRID_NEST"], 100, "{DRIVER_DIR}");
    assert_eq!(counts["EXT_MAX"], 64);
    assert_eq!(counts["EXT_MIN"], 64);
    assert_eq!(counts["DERIV_MONO"], 200);
    assert_eq!(counts["SCALE_RT"], 324);
    assert_eq!(counts["SCALE_CT"], 648);
    assert_eq!(counts["EXPAND_C"], 600);
    assert_eq!(counts["EXPAND_CT"], 648);
}
