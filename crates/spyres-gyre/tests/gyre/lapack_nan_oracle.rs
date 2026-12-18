// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of GYRE's NaN/special-value LAPACK/BLAS operand-order
//! routines (`DLAPY3`, `ZLARTG`, `DZNRM2`, `ZLASSQ`, `ZLARFG`, `ZSCAL`,
//! `ZROT`, `ZLAQR1`, `ZLAQR0`, `ZBDSQR`, `ZDROT`, `ZLASR`) against MESA SDK
//! x86_64-linux-26.6.1 crmath-slot `liblapack.a` / `libblas.a`
//! (`tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv`, written by
//! `benchmarks/fortran_mesa/gyre_lapack_nan_oracle/`, #1455, #1976, #1981,
//! #1984). Every output word is compared by its exact bits.

use std::path::PathBuf;

use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::lapack::ix;
use spyres_gyre::lapack::zaux::{dlapy3, zlarfg, zlasr, zlassq};
use spyres_gyre::lapack::zblas::{dznrm2, zdrot_in, zscal};
use spyres_gyre::lapack::zeig::{zlaqr0, zlaqr1, zlartg, zrot_in};
use spyres_gyre::lapack::zsvd::zbdsqr;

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
            matches!(
                c[0],
                "DLAPY3"
                    | "DLAPY3P"
                    | "ZLARTG"
                    | "ZLARTGP"
                    | "DZNRM2"
                    | "ZLASSQ"
                    | "ZLARFG"
                    | "ZSCAL"
                    | "ZROT"
                    | "ZLAQR1"
                    | "ZLAQR0"
                    | "ZBDSQR"
                    | "ZDROT"
                    | "ZLASR"
            ),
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

fn cplx_pairs(xs: &[f64]) -> Vec<Cplx> {
    assert_eq!(
        xs.len() % 2,
        0,
        "expected even float count, got {}",
        xs.len()
    );
    let (chunks, rem) = xs.as_chunks::<2>();
    assert_eq!(rem, []);
    chunks.iter().map(|c| Cplx::new(c[0], c[1])).collect()
}

fn dznrm2_row(x: &[f64]) -> String {
    let vx = cplx_pairs(x);
    hexs(&[dznrm2(vx.len(), &vx, 1)])
}

fn zlassq_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 6, "ZLASSQ input length {}", x.len());
    let mut scl = x[0];
    let mut ssq = x[1];
    let vx = [Cplx::new(x[2], x[3]), Cplx::new(x[4], x[5])];
    zlassq(2, &vx, 1, &mut scl, &mut ssq);
    hexs(&[scl, ssq])
}

fn zlarfg_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 4, "ZLARFG input length {}", x.len());
    let init_a = Cplx::new(x[0], x[1]);
    let x0 = Cplx::new(x[2], x[3]);
    let mut unit_a = init_a;
    let mut unit_x = [x0];
    let tau = zlarfg(2, &mut unit_a, &mut unit_x, 1);

    let mut stride_a = init_a;
    let mut stride_x = [x0, Cplx::new(0.0, 0.0)];
    let _taug = zlarfg(2, &mut stride_a, &mut stride_x, 2);

    hexs(&[
        unit_a.re,
        unit_a.im,
        unit_x[0].re,
        unit_x[0].im,
        tau.re,
        tau.im,
        stride_x[0].re,
        stride_x[0].im,
    ])
}

fn zscal_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 4, "ZSCAL input length {}", x.len());
    let za = Cplx::new(x[0], x[1]);
    let x0 = Cplx::new(x[2], x[3]);
    let mut unit_x = [x0];
    zscal(1, za, &mut unit_x, 1);

    let mut stride_x = [x0, Cplx::new(0.0, 0.0)];
    zscal(1, za, &mut stride_x, 2);

    hexs(&[unit_x[0].re, unit_x[0].im, stride_x[0].re, stride_x[0].im])
}

fn zrot_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 7, "ZROT input length {}", x.len());
    let c = x[0];
    let s = Cplx::new(x[1], x[2]);
    let cx0 = Cplx::new(x[3], x[4]);
    let cy0 = Cplx::new(x[5], x[6]);
    let mut unit = [cx0, cy0];
    zrot_in(1, &mut unit, 0, 1, 1, 1, c, s);
    let mut strided = [cx0, Cplx::new(0.0, 0.0), cy0];
    zrot_in(1, &mut strided, 0, 2, 2, 1, c, s);
    hexs(&[
        unit[0].re,
        unit[0].im,
        unit[1].re,
        unit[1].im,
        strided[0].re,
        strided[0].im,
        strided[2].re,
        strided[2].im,
    ])
}

fn zlaqr1_row(x: &[f64]) -> String {
    match x.len() {
        12 => {
            let h = cplx_pairs(&x[..8]);
            let mut v = [Cplx::new(0.0, 0.0); 2];
            zlaqr1(
                2,
                &h,
                2,
                Cplx::new(x[8], x[9]),
                Cplx::new(x[10], x[11]),
                &mut v,
            );
            hexs(&[v[0].re, v[0].im, v[1].re, v[1].im])
        }
        22 => {
            let h = cplx_pairs(&x[..18]);
            let mut v = [Cplx::new(0.0, 0.0); 3];
            zlaqr1(
                3,
                &h,
                3,
                Cplx::new(x[18], x[19]),
                Cplx::new(x[20], x[21]),
                &mut v,
            );
            hexs(&[v[0].re, v[0].im, v[1].re, v[1].im, v[2].re, v[2].im])
        }
        n => panic!("ZLAQR1 unexpected input length {n}"),
    }
}

fn zlaqr0_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 9, "ZLAQR0 input length {}", x.len());
    let zero = Cplx::new(0.0, 0.0);
    let one = Cplx::new(1.0, 0.0);
    let mut h = vec![zero; 16 * 16];
    for k in 1..=15 {
        h[ix(k + 1, k, 16)] = one;
    }
    h[ix(1, 16, 16)] = one;
    let h00 = Cplx::new(x[1], x[2]);
    let h10 = Cplx::new(x[3], x[4]);
    let h01 = Cplx::new(x[5], x[6]);
    let h11 = Cplx::new(x[7], x[8]);
    if x[0] == 0.0 {
        h[ix(15, 15, 16)] = h00;
        h[ix(16, 15, 16)] = h10;
        h[ix(15, 16, 16)] = h01;
        h[ix(16, 16, 16)] = h11;
    } else {
        h[ix(16, 15, 16)] = zero;
        h[ix(1, 16, 16)] = zero;
        h[ix(1, 15, 16)] = one;
        h[ix(16, 16, 16)] = zero;
        h[ix(14, 14, 16)] = h00;
        h[ix(15, 14, 16)] = h10;
        h[ix(14, 15, 16)] = h01;
        h[ix(15, 15, 16)] = h11;
    }
    let mut w = [zero; 16];
    let mut zdum = [zero; 1];
    let (_lwk, info) = zlaqr0(
        true, false, false, 16, 1, 16, &mut h, 16, &mut w, 1, 1, &mut zdum, 1,
        256,
    )
    .unwrap();
    let mut out = Vec::with_capacity(33);
    out.push(f64::from(u32::try_from(info).unwrap()));
    for wk in &w {
        out.push(wk.re);
        out.push(wk.im);
    }
    hexs(&out)
}

fn zbdsqr_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 8, "ZBDSQR input length {}", x.len());
    let uplo = if x[0] == 0.0 { b'U' } else { b'L' };
    let mut d = [x[1], x[2], x[3], x[4]];
    let mut e = [x[5], x[6], x[7]];
    let one = Cplx::new(1.0, 0.0);
    let mut vt = [one; 4];
    let mut u = [one; 4];
    let info =
        zbdsqr(uplo, 4, 1, 1, &mut d, &mut e, &mut vt, 4, &mut u, 1).unwrap();
    let mut out = Vec::with_capacity(24);
    out.push(f64::from(u32::try_from(info).unwrap()));
    out.extend_from_slice(&d);
    out.extend_from_slice(&e);
    for z in &vt {
        out.push(z.re);
        out.push(z.im);
    }
    for z in &u {
        out.push(z.re);
        out.push(z.im);
    }
    hexs(&out)
}

fn zdrot_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 6, "ZDROT input length {}", x.len());
    let c = x[0];
    let s = x[1];
    let cx0 = Cplx::new(x[2], x[3]);
    let cy0 = Cplx::new(x[4], x[5]);
    let mut unit = [cx0, cy0];
    zdrot_in(1, &mut unit, 0, 1, 1, 1, c, s);
    let mut strided = [cx0, Cplx::new(0.0, 0.0), cy0];
    zdrot_in(1, &mut strided, 0, 2, 2, 1, c, s);
    hexs(&[
        unit[0].re,
        unit[0].im,
        unit[1].re,
        unit[1].im,
        strided[0].re,
        strided[0].im,
        strided[2].re,
        strided[2].im,
    ])
}

fn zlasr_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 11, "ZLASR input length {}", x.len());
    let combos = [
        (b'L', b'V', b'F'),
        (b'L', b'V', b'B'),
        (b'R', b'V', b'F'),
        (b'R', b'V', b'B'),
        (b'L', b'T', b'F'),
        (b'L', b'T', b'B'),
        (b'R', b'T', b'F'),
        (b'R', b'T', b'B'),
        (b'L', b'B', b'F'),
        (b'L', b'B', b'B'),
        (b'R', b'B', b'F'),
        (b'R', b'B', b'B'),
    ];
    let code = (0..combos.len())
        .find(|&k| {
            f64::from(u8::try_from(k).unwrap()).to_bits() == x[0].to_bits()
        })
        .unwrap_or_else(|| panic!("ZLASR invalid code {}", x[0]));
    let (side, pivot, direct) = combos[code];
    let cs = [x[1], x[2]];
    let ss = [x[3], x[4]];
    let mut mat = [
        Cplx::new(x[5], x[6]),
        Cplx::new(x[7], x[8]),
        Cplx::new(x[9], x[10]),
    ];
    let (rows, cols, lda) = if side == b'L' { (3, 1, 3) } else { (1, 3, 1) };
    zlasr(side, pivot, direct, rows, cols, &cs, &ss, &mut mat, lda).unwrap();
    hexs(&[
        mat[0].re, mat[0].im, mat[1].re, mat[1].im, mat[2].re, mat[2].im,
    ])
}

fn check_section(section: &str, n: usize, eval: fn(&[f64]) -> String) {
    let rows = rows(section);
    assert_eq!(rows.len(), n);
    let bad: Vec<String> = rows
        .iter()
        .filter_map(|(id, x, want)| {
            let got = eval(x);
            (&got != want).then(|| format!("{id}: got {got} want {want}"))
        })
        .collect();
    check(section, &bad);
}

fn dlapy3_row(x: &[f64]) -> String {
    hexs(&[dlapy3(x[0], x[1], x[2])])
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
    check_section("DLAPY3", 1000, dlapy3_row);
}

/// NaNs with different payloads: the nesting of `MAX(XABS, YABS, ZABS)`
/// decides which NaN becomes `W` (dlapy3.o +0x51, +0x55).
#[test]
fn dlapy3_nan_payload_rows_match_reference_bits() {
    check_section("DLAPY3P", 125, dlapy3_row);
}

#[test]
fn zlartg_special_value_rows_match_reference_bits() {
    check_section("ZLARTG", 2401, zlartg_row);
}

/// NaNs with different payloads: every branch of `zlartg` follows the
/// operand order of `zlartg.o` (#1976).
#[test]
fn zlartg_nan_payload_rows_match_reference_bits() {
    check_section("ZLARTGP", 2401, zlartg_row);
}

/// NaN payloads, huge/tiny scaling, and `dznrm2.o` `amed + raw*raw` operand order (#1981).
#[test]
fn dznrm2_nan_payload_rows_match_reference_bits() {
    check_section("DZNRM2", 72, dznrm2_row);
}

/// NaN payloads and huge/tiny accumulator operand order for `zlassq.o` (#1981).
#[test]
fn zlassq_nan_payload_rows_match_reference_bits() {
    check_section("ZLASSQ", 150, zlassq_row);
}

/// NaN payloads for `zlarfg.o` norm, real-by-complex `xscal`, and `(1 - tau)` (#1981).
#[test]
fn zlarfg_nan_payload_rows_match_reference_bits() {
    check_section("ZLARFG", 290, zlarfg_row);
}

/// NaN payloads and mixed halves for unit/strided `zscal.o` (#1981).
#[test]
fn zscal_nan_payload_rows_match_reference_bits() {
    check_section("ZSCAL", 285, zscal_row);
}

/// NaN payloads and unit/general-stride `(c, 0)` widening for `zrot.o` (#1981).
#[test]
fn zrot_nan_payload_rows_match_reference_bits() {
    check_section("ZROT", 389, zrot_row);
}

/// NaN payloads for 2x2 and 3x3 `zlaqr1.o` shift traces/products (#1981).
#[test]
fn zlaqr1_nan_payload_rows_match_reference_bits() {
    check_section("ZLAQR1", 541, zlaqr1_row);
}

/// NaN payloads across `zlaqr0.o` exceptional `WILK1` shifts and 2x2 fallback (#1981).
#[test]
fn zlaqr0_nan_payload_rows_match_reference_bits() {
    check_section("ZLAQR0", 16, zlaqr0_row);
}

/// NaN payloads across upper/lower `zbdsqr.o` shift, reduction, and `U`/`VT` paths (#1981, #1984).
#[test]
fn zbdsqr_nan_payload_rows_match_reference_bits() {
    check_section("ZBDSQR", 216, zbdsqr_row);
}

/// NaN payloads and unit/general-stride widened-real order for `zdrot.o` (#1984).
#[test]
fn zdrot_nan_payload_rows_match_reference_bits() {
    check_section("ZDROT", 140, zdrot_row);
}

/// NaN payloads, widened-zero products, and early skip for all 12 `zlasr.o` loops (#1984).
#[test]
fn zlasr_nan_payload_rows_match_reference_bits() {
    check_section("ZLASR", 216, zlasr_row);
}
