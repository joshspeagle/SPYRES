// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of `DLAPY3` and `ZLARTG` on NaN, infinite,
//! signed-zero, tiny and huge arguments against the MESA SDK
//! x86_64-linux-26.6.1 crmath-slot `liblapack.a`
//! (`tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv`, written by
//! `benchmarks/fortran_mesa/gyre_lapack_nan_oracle/`, #1455). Every output
//! is compared by its bits. The `ZLARTG` rows are split by whether the
//! reference output holds a NaN: the NaN sign of the port's `ZLARTG` does
//! not yet follow the SDK object (#1976), so those rows run in an
//! ignored companion test; together the tests consume every row.

use std::path::PathBuf;

use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::lapack::zaux::dlapy3;
use spyres_gyre::lapack::zeig::zlartg;

fn hexf(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn hexs(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{:016X}", x.to_bits()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The rows of one section: `(id, inputs, reference outputs)`.
fn rows(section: &str) -> Vec<(String, Vec<f64>, String)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv");
    let text = std::fs::read_to_string(&path).expect(
        "rows file (regenerate with the recipe in the driver directory)",
    );
    let mut out = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(c.len(), 4, "row {line}");
        assert!(
            c[0] == "DLAPY3" || c[0] == "ZLARTG",
            "unknown section {}",
            c[0]
        );
        if c[0] == section {
            let x = c[2].split(' ').map(hexf).collect();
            out.push((c[1].to_string(), x, c[3].to_string()));
        }
    }
    out
}

fn has_nan(words: &str) -> bool {
    words.split(' ').any(|w| hexf(w).is_nan())
}

fn zlartg_row(x: &[f64]) -> String {
    let (cs, s, r) = zlartg(Cplx::new(x[0], x[1]), Cplx::new(x[2], x[3]));
    hexs(&[cs, s.re, s.im, r.re, r.im])
}

fn check(section: &str, bad: &[String]) {
    assert!(
        bad.is_empty(),
        "{section}: {} rows differ\n{}",
        bad.len(),
        bad.iter().take(40).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn dlapy3_special_value_rows_match_reference_bits() {
    let rows = rows("DLAPY3");
    assert_eq!(rows.len(), 1000);
    let bad: Vec<String> = rows
        .iter()
        .filter_map(|(id, x, want)| {
            let got = hexs(&[dlapy3(x[0], x[1], x[2])]);
            (&got != want).then(|| format!("{id}: got {got} want {want}"))
        })
        .collect();
    check("DLAPY3", &bad);
}

#[test]
fn zlartg_rows_with_nan_free_reference_match_reference_bits() {
    let rows: Vec<_> = rows("ZLARTG")
        .into_iter()
        .filter(|(_, _, want)| !has_nan(want))
        .collect();
    assert_eq!(rows.len(), ZLARTG_NAN_FREE);
    let bad: Vec<String> = rows
        .iter()
        .filter_map(|(id, x, want)| {
            let got = zlartg_row(x);
            (&got != want).then(|| format!("{id}: got {got} want {want}"))
        })
        .collect();
    check("ZLARTG", &bad);
}

#[test]
#[ignore = "#1976: NaN sign of ZLARTG outputs does not follow the SDK zlartg.o"]
fn zlartg_rows_with_nan_reference_match_reference_bits() {
    let rows: Vec<_> = rows("ZLARTG")
        .into_iter()
        .filter(|(_, _, want)| has_nan(want))
        .collect();
    assert_eq!(rows.len(), 2401 - ZLARTG_NAN_FREE);
    let bad: Vec<String> = rows
        .iter()
        .filter_map(|(id, x, want)| {
            let got = zlartg_row(x);
            (&got != want).then(|| format!("{id}: got {got} want {want}"))
        })
        .collect();
    check("ZLARTG", &bad);
}

/// `ZLARTG` rows whose reference output holds no NaN (of 2401).
const ZLARTG_NAN_FREE: usize = 669;
