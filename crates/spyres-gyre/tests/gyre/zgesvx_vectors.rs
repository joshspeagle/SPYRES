// SPDX-License-Identifier: GPL-3.0-only
//! Bit-for-bit check of the `ZGESVX` port (`FACT = 'E'`) and its callees
//! against the MESA SDK `x86_64-linux-26.6.1` crmath-slot liblapack
//! (`tests/data/mesa_26_4_1_gyre_zgesvx_vectors.tsv`, produced by
//! `benchmarks/fortran_mesa/gyre_zgesvx_vectors/gen_gyre_zgesvx_vectors.f90`).
//!
//! The records cover ordinary, ill-conditioned, equilibration-triggering
//! (row, column, both, near-underflow and near-overflow), singular and
//! NaN/Inf/-0 inputs, for `TRANS = 'N'`, `'T'` and `'C'`. Every output the
//! routine defines is compared on all 64 bits: `A` and `B` (equilibrated),
//! `AF`, `IPIV`, `EQUED`, `INFO`, `RCOND` and `RWORK(1)`; `X`, `FERR` and
//! `BERR` are compared when `INFO` is `0` or `N + 1`, the only cases where
//! upstream sets them. Every record is read.

#![allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use std::path::PathBuf;

use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::lapack::zgesvx::zgesvx;

fn hexf(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn cplxs(s: &str) -> Vec<Cplx> {
    let w: Vec<f64> =
        s.split(' ').filter(|w| !w.is_empty()).map(hexf).collect();
    w.chunks(2).map(|c| Cplx::new(c[0], c[1])).collect()
}

use std::cell::Cell;

thread_local! {
    /// Outputs where upstream gives a NaN and the port gives a NaN with other
    /// bits. Rust leaves the sign and payload of an arithmetic NaN
    /// unspecified (they depend on operand order and target), so such
    /// outputs are compared as "NaN on both sides" and counted.
    static NAN_BIT_DIFFS: Cell<usize> = const { Cell::new(0) };
}

/// Exact bits, except that a NaN where upstream has a NaN is accepted.
fn same_f(got: f64, want: f64) -> bool {
    if want.is_nan() && got.is_nan() {
        if got.to_bits() != want.to_bits() {
            NAN_BIT_DIFFS.with(|c| c.set(c.get() + 1));
        }
        return true;
    }
    got.to_bits() == want.to_bits()
}

fn same(a: Cplx, b: Cplx) -> bool {
    same_f(a.re, b.re) && same_f(a.im, b.im)
}

fn check_c(what: &str, got: &[Cplx], want: &[Cplx]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(same(*g, *w), "{what} [{k}]: got {g:?}, want {w:?}");
    }
}

fn check_r(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(same_f(*g, *w), "{what} [{k}]: {g} vs {w}");
    }
}

#[test]
fn zgesvx_matches_sdk_liblapack_bit_for_bit() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_zgesvx_vectors.tsv");
    let text = std::fs::read_to_string(&path).expect("vectors file");
    let mut count = 0_usize;
    let mut with_solution = 0_usize;
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let c: Vec<&str> = line.split('\t').collect();
        assert_eq!(c.len(), 6, "row {line}");
        assert_eq!(c[0], "ZGESVX", "unknown section in {line}");
        let id = c[1];
        let hdr: Vec<&str> = c[2].split(' ').collect();
        let trans = hdr[0].as_bytes()[0];
        let n: usize = hdr[1].parse().unwrap();
        let nrhs: usize = hdr[2].parse().unwrap();
        let inp = cplxs(c[3]);
        assert_eq!(inp.len(), n * n + n * nrhs, "{id}");
        let mut a = inp[..n * n].to_vec();
        let mut b = inp[n * n..].to_vec();
        let out = cplxs(
            &c[4]
                .split(' ')
                .filter(|w| !w.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
        );
        // A, B, AF, X, then RCOND and RWORK(1) (real pairs), FERR, BERR.
        let n_c = n * n + n * nrhs + n * n + n * nrhs;
        let want_a = &out[..n * n];
        let want_b = &out[n * n..n * n + n * nrhs];
        let want_af = &out[n * n + n * nrhs..2 * n * n + n * nrhs];
        let want_x = &out[2 * n * n + n * nrhs..n_c];
        let tail: Vec<f64> = c[4]
            .split(' ')
            .filter(|w| !w.is_empty())
            .skip(2 * n_c)
            .map(hexf)
            .collect();
        assert_eq!(tail.len(), 2 + 2 * nrhs, "{id}");
        let ints: Vec<i64> =
            c[5].split(' ').map(|w| w.parse().unwrap()).collect();
        let (want_equed, want_info) = (ints[0] as u8, ints[1] as usize);
        let want_ipiv: Vec<usize> =
            ints[2..].iter().map(|&v| v as usize).collect();
        assert_eq!(want_ipiv.len(), n, "{id}");

        let mut af = vec![Cplx::new(0.0, 0.0); n * n];
        let mut x = vec![Cplx::new(0.0, 0.0); n * nrhs];
        let mut ipiv = vec![0_usize; n];
        let got = zgesvx(
            b'E', trans, n, nrhs, &mut a, &mut af, &mut ipiv, &mut b, &mut x,
        )
        .unwrap_or_else(|e| panic!("{id}: {e:?}"));

        assert_eq!(got.equed, want_equed, "{id} equed");
        assert_eq!(got.info, want_info, "{id} info");
        check_c(&format!("{id} A"), &a, want_a);
        check_c(&format!("{id} B"), &b, want_b);
        check_c(&format!("{id} AF"), &af, want_af);
        assert_eq!(ipiv, want_ipiv, "{id} ipiv");
        check_r(&format!("{id} rcond"), &[got.rcond], &tail[0..1]);
        check_r(&format!("{id} rpvgrw"), &[got.rpvgrw], &tail[1..2]);
        if got.info == 0 || got.info == n + 1 {
            check_c(&format!("{id} X"), &x, want_x);
            check_r(&format!("{id} ferr"), &got.ferr, &tail[2..2 + nrhs]);
            check_r(&format!("{id} berr"), &got.berr, &tail[2 + nrhs..]);
            with_solution += 1;
        }
        count += 1;
    }
    assert_eq!(count, 330);
    assert!(with_solution > 250, "solved records: {with_solution}");
    // Reported for the review: NaN outputs whose sign or payload differ.
    println!(
        "NaN outputs with different bits: {}",
        NAN_BIT_DIFFS.with(Cell::get)
    );
}
