// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of `DLAPY3` and `ZLARTG` on NaN, infinite,
//! signed-zero, tiny and huge arguments against the MESA SDK
//! x86_64-linux-26.6.1 crmath-slot `liblapack.a`
//! (`tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv`, written by
//! `benchmarks/fortran_mesa/gyre_lapack_nan_oracle/`, #1455, #1976). Every
//! output word is compared by its exact bits.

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

/// Driver directory that writes the rows file.
const RECIPE: &str = "benchmarks/fortran_mesa/gyre_lapack_nan_oracle/";

/// The rows of one section: `(id, inputs, reference outputs)`.
fn rows(section: &str) -> Vec<(String, Vec<f64>, String)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("rows file (regenerate with the recipe in {RECIPE}): {e}")
    });
    assert!(
        text.lines()
            .any(|l| l.starts_with("# generator: ") && l.contains(RECIPE)),
        "rows file does not name its generator in {RECIPE}"
    );
    let mut out = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(c.len(), 4, "row {line}");
        assert!(
            matches!(c[0], "DLAPY3" | "DLAPY3P" | "ZLARTG" | "ZLARTGP"),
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

fn dlapy3_rows(section: &str, n: usize) {
    let rows = rows(section);
    assert_eq!(rows.len(), n);
    let bad: Vec<String> = rows
        .iter()
        .filter_map(|(id, x, want)| {
            let got = hexs(&[dlapy3(x[0], x[1], x[2])]);
            (&got != want).then(|| format!("{id}: got {got} want {want}"))
        })
        .collect();
    check(section, &bad);
}

fn zlartg_rows(section: &str, n: usize) {
    let rows = rows(section);
    assert_eq!(rows.len(), n);
    let bad: Vec<String> = rows
        .iter()
        .filter_map(|(id, x, want)| {
            let got = zlartg_row(x);
            (&got != want).then(|| format!("{id}: got {got} want {want}"))
        })
        .collect();
    check(section, &bad);
}

#[test]
fn dlapy3_special_value_rows_match_reference_bits() {
    dlapy3_rows("DLAPY3", 1000);
}

/// NaNs with different payloads: the nesting of `MAX(XABS, YABS, ZABS)`
/// decides which NaN becomes `W` (dlapy3.o +0x51, +0x55).
#[test]
fn dlapy3_nan_payload_rows_match_reference_bits() {
    dlapy3_rows("DLAPY3P", 125);
}

#[test]
fn zlartg_special_value_rows_match_reference_bits() {
    zlartg_rows("ZLARTG", 2401);
}

/// NaNs with different payloads: every branch of `zlartg` follows the
/// operand order of `zlartg.o` (#1976).
#[test]
fn zlartg_nan_payload_rows_match_reference_bits() {
    zlartg_rows("ZLARTGP", 2401);
}
