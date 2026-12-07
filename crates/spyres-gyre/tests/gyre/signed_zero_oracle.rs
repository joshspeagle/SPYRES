// SPDX-License-Identifier: GPL-3.0-only
//! Bit-for-bit check of the signed-zero behaviour of the unary minus
//! regroupings in GYRE (#1301) against the MESA 26.4.1 GYRE build
//! (`tests/data/mesa_26_4_1_gyre_signed_zero_rows.tsv`, produced by
//! `benchmarks/fortran_mesa/gyre_signed_zero_oracle/gen_gyre_signed_zero_oracle.f90`):
//!
//! * `EIG2_R`, `EIG2_C`: `eigen_decompose` for 2 x 2 matrices
//!   (`linalg_m.fypp:371,374`, `q = -0.5_RD*(b + SIGN(1,b)*s)`);
//! * `MAGNUS_R`, `MAGNUS_C`: `magnus_diff_rt/_ct%build` with `MAGNUS_GL2` on
//!   a constant equations type (`magnus_diff_m.fypp:199`,
//!   `exp(-lambda(i)*this%dx)`), whose `scl` also carries the
//!   `nad_diff_m.fypp:184` form.
//!
//! * `EXT_EXP`, `EXT_ARITH`: `exp(ext_rt)` (`FLOOR` at `ext_real_m.fypp:633`)
//!   and `ext_rt` arithmetic with exponents that overflow the default
//!   integer.
//!
//! Every row the driver wrote is compared; unknown sections fail. Where the
//! Fortran result is a NaN the Rust result must be a NaN (arithmetic NaN
//! payloads are unspecified in Rust); every other word is compared by
//! `to_bits()`.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::path::PathBuf;

use spyres_gyre::ext_real::ExtR;
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::magnus::{
    eigen_decompose_c, eigen_decompose_r, magnus_build_c, magnus_build_r,
};

/// Recipe that produced the rows file.
const DRIVER_DIR: &str = "benchmarks/fortran_mesa/gyre_signed_zero_oracle/";

fn hexf(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn reals(s: &str) -> Vec<f64> {
    s.split(' ').filter(|w| !w.is_empty()).map(hexf).collect()
}

fn cplxs(s: &str) -> Vec<Cplx> {
    reals(s).chunks(2).map(|c| Cplx::new(c[0], c[1])).collect()
}

/// Exact bits, or both NaN.
fn same(a: f64, b: f64, nan: &mut usize) -> bool {
    if a.is_nan() && b.is_nan() {
        *nan += 1;
        return true;
    }
    a.to_bits() == b.to_bits()
}

fn tally(
    m: &mut std::collections::BTreeMap<(String, usize), usize>,
    sec: &str,
    r: &[bool],
) {
    for (i, ok) in r.iter().enumerate() {
        if !ok {
            *m.entry((sec.to_string(), i)).or_default() += 1;
        }
    }
}

fn same_c(a: &[Cplx], want: &[Cplx], nan: &mut usize) -> bool {
    a.len() == want.len()
        && a.iter()
            .zip(want)
            .all(|(x, y)| same(x.re, y.re, nan) && same(x.im, y.im, nan))
}

#[test]
fn signed_zero_rows_match_mesa_bits() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_signed_zero_rows.tsv");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("rows file (recipe {DRIVER_DIR}): {e}"));
    let mut counts = [0usize; 6];
    let mut nan = 0usize;
    let mut blocks: std::collections::BTreeMap<(String, usize), usize> =
        std::collections::BTreeMap::new();
    let mut bad: Vec<String> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 4, "row {line}");
        let (sec, id, inp, out) = (f[0], f[1], f[2], f[3]);
        let ok = match sec {
            "EIG2_R" => {
                counts[0] += 1;
                let mut a = reals(inp);
                let w = cplxs(out);
                let e = eigen_decompose_r(2, &mut a, false).unwrap();
                let r = [
                    same_c(&e.lambda, &w[0..2], &mut nan),
                    same_c(&e.vl, &w[2..6], &mut nan),
                    same_c(&e.vr, &w[6..10], &mut nan),
                ];
                tally(&mut blocks, sec, &r);
                r.iter().all(|&b| b)
            }
            "EIG2_C" => {
                counts[1] += 1;
                let mut a = cplxs(inp);
                let w = cplxs(out);
                let e = eigen_decompose_c(2, &mut a, false).unwrap();
                let r = [
                    same_c(&e.lambda, &w[0..2], &mut nan),
                    same_c(&e.vl, &w[2..6], &mut nan),
                    same_c(&e.vr, &w[6..10], &mut nan),
                ];
                tally(&mut blocks, sec, &r);
                r.iter().all(|&b| b)
            }
            "MAGNUS_R" => {
                counts[2] += 1;
                let mut a = reals(inp);
                let o: Vec<&str> = out.rsplitn(2, ' ').collect();
                let exp_e: i32 = o[0].parse().unwrap();
                let w = reals(o[1]);
                let (el, er, scl) = magnus_build_r(2, 1.0, &mut a).unwrap();
                let ok_el = el
                    .iter()
                    .zip(&w[0..4])
                    .all(|(x, y)| same(*x, *y, &mut nan));
                let ok_er = er
                    .iter()
                    .zip(&w[4..8])
                    .all(|(x, y)| same(*x, *y, &mut nan));
                let r =
                    [ok_el, ok_er, same(scl.f, w[8], &mut nan), scl.e == exp_e];
                tally(&mut blocks, sec, &r);
                r.iter().all(|&b| b)
            }
            "MAGNUS_C" => {
                counts[3] += 1;
                let mut a = cplxs(inp);
                let o: Vec<&str> = out.rsplitn(2, ' ').collect();
                let exp_e: i32 = o[0].parse().unwrap();
                let w = cplxs(o[1]);
                let (el, er, scl) = magnus_build_c(2, 1.0, &mut a).unwrap();
                let r = [
                    same_c(&el, &w[0..4], &mut nan),
                    same_c(&er, &w[4..8], &mut nan),
                    same_c(&[scl.f], &w[8..9], &mut nan),
                    scl.e == exp_e,
                ];
                tally(&mut blocks, sec, &r);
                r.iter().all(|&b| b)
            }
            "EXT_EXP" => {
                counts[4] += 1;
                let w: Vec<&str> = inp.split(' ').collect();
                let x = ExtR {
                    f: hexf(w[0]),
                    e: w[1].parse().unwrap(),
                };
                let o: Vec<&str> = out.split(' ').collect();
                let r = x.exp();
                same(r.f, hexf(o[0]), &mut nan)
                    && r.e == o[1].parse::<i32>().unwrap()
            }
            "EXT_ARITH" => {
                counts[5] += 1;
                let op: i32 = id.split(' ').nth(1).unwrap().parse().unwrap();
                let w: Vec<&str> = inp.split(' ').collect();
                let a = ExtR {
                    f: hexf(w[0]),
                    e: w[1].parse().unwrap(),
                };
                let b = ExtR {
                    f: hexf(w[2]),
                    e: w[3].parse().unwrap(),
                };
                let o: Vec<&str> = out.split(' ').collect();
                let r = match op {
                    1 => a.plus(b),
                    2 => a.minus(b),
                    3 => a.times(b),
                    4 => a.divide(b),
                    _ => panic!("unknown op {op}"),
                };
                same(r.f, hexf(o[0]), &mut nan)
                    && r.e == o[1].parse::<i32>().unwrap()
            }
            other => panic!("unknown section {other}"),
        };
        if !ok {
            bad.push(format!("{sec} {id}"));
        }
    }
    assert_eq!(
        counts,
        [2401, 9363, 2401, 9363, 12, 784],
        "every row consumed"
    );
    assert!(
        bad.is_empty(),
        "{} rows differ from MESA, first {:?}; differing blocks {blocks:?}",
        bad.len(),
        &bad[..bad.len().min(8)]
    );
    eprintln!("signed_zero rows ok, NaN-accepted words: {nan}");
}
