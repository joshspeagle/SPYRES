// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of GYRE's NaN/special-value LAPACK/BLAS operand-order
//! routines (`DLAPY3`, `ZLARTG`, `DZNRM2`, `ZLASSQ`, `ZLARFG`, `ZSCAL`,
//! `ZROT`, `ZLAQR1`, `ZLAQR0`, `ZBDSQR`, `DLADIV`, `ZGEMM`, `ZGEMV`,
//! `ZGERC`, `ZLAHQR`, `ZLAQR3`, `ZLAQR5`, `ZLAQR0G`, `ZDROT`, `ZLASR`,
//! `ZDSCAL`, `ZDOTC`, `ZDOTU`, `ZAXPY`, `ZTRSV`, `ZLATRS`, `ZGEBAK`,
//! `ZTREVC3`, `ZGEEV`) against MESA SDK x86_64-linux-26.6.1 crmath-slot
//! `liblapack.a` / `libblas.a`
//! (`tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv`, written by
//! `benchmarks/fortran_mesa/gyre_lapack_nan_oracle/`, #1455, #1976, #1981,
//! #1983, #1984, #1988). Every output word is compared by its exact bits.

use std::path::PathBuf;

use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::lapack::ix;
use spyres_gyre::lapack::zaux::{dladiv, dlapy3, zlarfg, zlasr, zlassq};
use spyres_gyre::lapack::zblas::{
    dznrm2, zaxpy, zdotc, zdotu, zdrot_in, zdscal, zgemm, zgemv, zgerc, zscal,
    ztrsv,
};
use spyres_gyre::lapack::zeig::{
    zgebak, zgeev, zlahqr, zlaqr0, zlaqr1, zlaqr3, zlaqr5, zlartg, zlatrs,
    zrot_in, ztrevc3,
};
use spyres_gyre::lapack::zsvd::zbdsqr;
use spyres_gyre::lapack::LapackError;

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
                    | "ZDSCAL"
                    | "ZDOTC"
                    | "ZDOTU"
                    | "ZAXPY"
                    | "ZTRSV"
                    | "ZLATRS"
                    | "ZGEBAK"
                    | "ZTREVC3"
                    | "ZGEEV"
                    | "ZBDSQR"
                    | "DLADIV"
                    | "ZGEMM"
                    | "ZGEMV"
                    | "ZGERC"
                    | "ZLAHQR"
                    | "ZLAQR3"
                    | "ZLAQR5"
                    | "ZLAQR0G"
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

fn push_cplx_slice(out: &mut Vec<f64>, slice: &[Cplx]) {
    for z in slice {
        out.push(z.re);
        out.push(z.im);
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_index(val: f64) -> usize {
    assert!(val >= 0.0 && val.is_finite(), "invalid index {val}");
    val as usize
}

fn dladiv_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 4, "DLADIV input length {}", x.len());
    let (re_out, im_out) = dladiv(x[0], x[1], x[2], x[3]);
    hexs(&[re_out, im_out])
}

fn zgemm_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 85, "ZGEMM input length {}", x.len());
    let trs = *b"NTC";
    let trans_a = trs[f64_index(x[0])];
    let trans_b = trs[f64_index(x[1])];
    let rows_m = f64_index(x[2]);
    let cols_n = f64_index(x[3]);
    let inner_k = f64_index(x[4]);
    let alpha = Cplx::new(x[5], x[6]);
    let beta = Cplx::new(x[7], x[8]);
    let mat_a = cplx_pairs(&x[9..41]);
    let mat_b = cplx_pairs(&x[41..73]);
    let mut mat_c = cplx_pairs(&x[73..85]);
    zgemm(
        trans_a, trans_b, rows_m, cols_n, inner_k, alpha, &mat_a, 4, &mat_b, 4,
        beta, &mut mat_c, 3,
    )
    .unwrap();
    let mut out = Vec::with_capacity(12);
    push_cplx_slice(&mut out, &mat_c);
    hexs(&out)
}

fn zgemv_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 65, "ZGEMV input length {}", x.len());
    let trans = b"NTC"[f64_index(x[0])];
    let rows_m = f64_index(x[1]);
    let cols_n = f64_index(x[2]);
    let step_x = f64_index(x[3]);
    let step_y = f64_index(x[4]);
    let alpha = Cplx::new(x[5], x[6]);
    let beta = Cplx::new(x[7], x[8]);
    let mat_a = cplx_pairs(&x[9..33]);
    let vec_x = cplx_pairs(&x[33..49]);
    let mut vec_y = cplx_pairs(&x[49..65]);
    zgemv(
        trans, rows_m, cols_n, alpha, &mat_a, 4, &vec_x, step_x, beta,
        &mut vec_y, step_y,
    )
    .unwrap();
    let mut out = Vec::with_capacity(16);
    push_cplx_slice(&mut out, &vec_y);
    hexs(&out)
}

fn zgerc_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 62, "ZGERC input length {}", x.len());
    let rows_m = f64_index(x[0]);
    let cols_n = f64_index(x[1]);
    let step_x = f64_index(x[2]);
    let step_y = f64_index(x[3]);
    let alpha = Cplx::new(x[4], x[5]);
    let mut mat_a = cplx_pairs(&x[6..30]);
    let vec_x = cplx_pairs(&x[30..46]);
    let vec_y = cplx_pairs(&x[46..62]);
    zgerc(
        rows_m, cols_n, alpha, &vec_x, step_x, &vec_y, step_y, &mut mat_a, 4,
    )
    .unwrap();
    let mut out = Vec::with_capacity(24);
    push_cplx_slice(&mut out, &mat_a);
    hexs(&out)
}

fn zlahqr_row(x: &[f64]) -> String {
    let dim_n = f64_index(x[0]);
    let h_end = 5 + 2 * dim_n * dim_n;
    let z_end = h_end + 2 * dim_n * dim_n;
    assert_eq!(x.len(), z_end, "ZLAHQR input length {}", x.len());
    let want_schur = x[1] != 0.0;
    let want_vecs = x[2] != 0.0;
    let ilo = f64_index(x[3]);
    let ihi = f64_index(x[4]);
    let mut mat_h = cplx_pairs(&x[5..h_end]);
    let mut mat_z = cplx_pairs(&x[h_end..z_end]);
    let mut eig_w = vec![Cplx::new(0.0, 0.0); dim_n];
    let info = zlahqr(
        want_schur, want_vecs, dim_n, ilo, ihi, &mut mat_h, dim_n, &mut eig_w,
        1, dim_n, &mut mat_z, dim_n,
    );
    let mut out = Vec::with_capacity(1 + 2 * dim_n + 4 * dim_n * dim_n);
    out.push(f64::from(u32::try_from(info).unwrap()));
    push_cplx_slice(&mut out, &eig_w);
    push_cplx_slice(&mut out, &mat_h);
    push_cplx_slice(&mut out, &mat_z);
    hexs(&out)
}

fn zlaqr0g_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 303, "ZLAQR0G input length {}", x.len());
    let want_schur = x[0] != 0.0;
    let zero = Cplx::new(0.0, 0.0);
    let mut mat_h = vec![zero; 16 * 16];
    let mut pos = 1usize;
    for col in 0..16 {
        for row in 0..16.min(col + 2) {
            mat_h[row + 16 * col] = Cplx::new(x[pos], x[pos + 1]);
            pos += 2;
        }
    }
    let mut eig_w = [zero; 16];
    let mut zdum = [zero; 1];
    let (_lwk, info) = zlaqr0(
        true, want_schur, false, 16, 1, 16, &mut mat_h, 16, &mut eig_w, 1, 1,
        &mut zdum, 1, 256,
    )
    .unwrap();
    let mut out = Vec::with_capacity(545);
    out.push(f64::from(u32::try_from(info).unwrap()));
    push_cplx_slice(&mut out, &eig_w);
    push_cplx_slice(&mut out, &mat_h);
    hexs(&out)
}

fn zlaqr3_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 149, "ZLAQR3 input length {}", x.len());
    let want_schur = x[0] != 0.0;
    let want_vecs = x[1] != 0.0;
    let ktop = f64_index(x[2]);
    let kbot = f64_index(x[3]);
    let nw = f64_index(x[4]);
    let mut mat_h = cplx_pairs(&x[5..77]);
    let mut mat_z = cplx_pairs(&x[77..149]);
    let zero = Cplx::new(0.0, 0.0);
    let mut shifts = [zero; 6];
    let mut work_v = [zero; 36];
    let mut work_t = [zero; 36];
    let mut vert_buf = [zero; 36];
    let (ns, nd) = zlaqr3(
        true,
        want_schur,
        want_vecs,
        6,
        ktop,
        kbot,
        nw,
        &mut mat_h,
        6,
        1,
        6,
        &mut mat_z,
        6,
        &mut shifts,
        &mut work_v,
        6,
        6,
        &mut work_t,
        6,
        6,
        &mut vert_buf,
        6,
        256,
    )
    .unwrap();
    let mut out = Vec::with_capacity(158);
    out.push(f64::from(u32::try_from(ns).unwrap()));
    out.push(f64::from(u32::try_from(nd).unwrap()));
    push_cplx_slice(&mut out, &shifts);
    push_cplx_slice(&mut out, &mat_h);
    push_cplx_slice(&mut out, &mat_z);
    hexs(&out)
}

fn zlaqr5_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 274, "ZLAQR5 input length {}", x.len());
    let want_schur = x[0] != 0.0;
    let want_vecs = x[1] != 0.0;
    let kacc22 = f64_index(x[2]);
    let ktop = f64_index(x[3]);
    let kbot = f64_index(x[4]);
    let nshfts = f64_index(x[5]);
    let shifts = cplx_pairs(&x[6..18]);
    let mut mat_h = cplx_pairs(&x[18..146]);
    let mut mat_z = cplx_pairs(&x[146..274]);
    let zero = Cplx::new(0.0, 0.0);
    let mut work_v = [zero; 9];
    let mut work_u = [zero; 144];
    let mut vert_buf = [zero; 96];
    let mut horiz_buf = [zero; 96];
    zlaqr5(
        want_schur,
        want_vecs,
        kacc22,
        8,
        ktop,
        kbot,
        nshfts,
        &shifts,
        &mut mat_h,
        8,
        1,
        8,
        &mut mat_z,
        8,
        &mut work_v,
        3,
        &mut work_u,
        12,
        8,
        &mut vert_buf,
        8,
        8,
        &mut horiz_buf,
        12,
    )
    .unwrap();
    let mut out = Vec::with_capacity(256);
    push_cplx_slice(&mut out, &mat_h);
    push_cplx_slice(&mut out, &mat_z);
    hexs(&out)
}

/// NaN payloads across `zlaqr0.o` exceptional `WILK1` shifts, 2x2 fallback,
/// and routed `zlahqr`/`zlaqr3`/`zlaqr5` (#1981, #1983).
#[test]
fn zlaqr0_nan_payload_rows_match_reference_bits() {
    check_section("ZLAQR0", 32, zlaqr0_row);
    let r = rows("ZLAQR0");
    assert_eq!(r[16].0, "17");
    let got = zlaqr0_row(&r[16].1);
    let words: Vec<&str> = got.split(' ').collect();
    assert_eq!(words[0], "0000000000000000");
    assert!(hexf(words[29]).is_finite());
}

/// NaN payloads across upper/lower `zbdsqr.o` shift, reduction, and `U`/`VT` paths (#1981, #1984).
#[test]
fn zbdsqr_nan_payload_rows_match_reference_bits() {
    check_section("ZBDSQR", 216, zbdsqr_row);
}

/// NaN payloads, signed zeros, and overflow scaling for `dladiv.o` (#1983).
#[test]
fn dladiv_nan_payload_rows_match_reference_bits() {
    check_section("DLADIV", 36, dladiv_row);
}

/// NaN payloads across all 9 transpose pairs and empty/zero paths of `zgemm.o` (#1983).
#[test]
fn zgemm_nan_payload_rows_match_reference_bits() {
    check_section("ZGEMM", 75, zgemm_row);
}

/// NaN payloads across all 3 modes and unit/general strides of `zgemv.o` (#1983).
#[test]
fn zgemv_nan_payload_rows_match_reference_bits() {
    check_section("ZGEMV", 31, zgemv_row);
}

/// NaN payloads across unit/general strides and alpha paths of `zgerc.o` (#1983).
#[test]
fn zgerc_nan_payload_rows_match_reference_bits() {
    check_section("ZGERC", 16, zgerc_row);
}

/// NaN payloads, zero diagonals, and exceptional shifts for `zlahqr.o` (#1983).
#[test]
fn zlahqr_nan_payload_rows_match_reference_bits() {
    check_section("ZLAHQR", 35, zlahqr_row);
}

/// NaN payloads across 1x1 and multi-shift early deflation in `zlaqr3.o` (#1983).
#[test]
fn zlaqr3_nan_payload_rows_match_reference_bits() {
    check_section("ZLAQR3", 18, zlaqr3_row);
}

/// NaN payloads across `kacc22` and vigilant reflections in `zlaqr5.o` (#1983).
#[test]
fn zlaqr5_nan_payload_rows_match_reference_bits() {
    check_section("ZLAQR5", 26, zlaqr5_row);
}

/// Converged dense 16x16 `wantt = true` `zlaqr0.o` rows checking `(info, w, H)` (#1983).
#[test]
fn zlaqr0g_nan_payload_rows_match_reference_bits() {
    check_section("ZLAQR0G", 4, zlaqr0g_row);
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

fn zdscal_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 3, "ZDSCAL input length {}", x.len());
    let mut unit = [Cplx::new(x[1], x[2])];
    zdscal(1, x[0], &mut unit, 1);
    let mut strided = [Cplx::new(x[1], x[2]), Cplx::new(0.0, 0.0)];
    zdscal(1, x[0], &mut strided, 2);
    hexs(&[unit[0].re, unit[0].im, strided[0].re, strided[0].im])
}

fn zdot_row(x: &[f64], conj: bool) -> String {
    assert_eq!(x.len(), 8, "ZDOTC/ZDOTU input length {}", x.len());
    let xs = cplx_pairs(&x[0..4]);
    let ys = cplx_pairs(&x[4..8]);
    let strided = [xs[0], Cplx::new(0.0, 0.0), xs[1]];
    let dot = if conj { zdotc } else { zdotu };
    let u = dot(2, &xs, 1, &ys, 1);
    let g = dot(2, &strided, 2, &ys, 1);
    hexs(&[u.re, u.im, g.re, g.im])
}

fn zdotc_row(x: &[f64]) -> String {
    zdot_row(x, true)
}

fn zdotu_row(x: &[f64]) -> String {
    zdot_row(x, false)
}

fn zaxpy_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 10, "ZAXPY input length {}", x.len());
    let za = Cplx::new(x[0], x[1]);
    let xs = cplx_pairs(&x[2..6]);
    let y0 = cplx_pairs(&x[6..10]);
    let mut yu = y0.clone();
    zaxpy(2, za, &xs, 1, &mut yu, 1);
    let strided = [xs[0], Cplx::new(0.0, 0.0), xs[1]];
    let mut yg = y0;
    zaxpy(2, za, &strided, 2, &mut yg, 1);
    let mut out = Vec::with_capacity(8);
    push_cplx_slice(&mut out, &yu);
    push_cplx_slice(&mut out, &yg);
    hexs(&out)
}

/// `(uplo, trans, diag)` of a `ZTRSV` / `ZLATRS` row code `0..12`.
fn tri_code(code: f64) -> (u8, u8, u8) {
    let k = f64_index(code);
    assert!(k < 12, "triangular code {code}");
    (b"UL"[k / 6], b"NTC"[(k / 2) % 3], b"NU"[k % 2])
}

fn ztrsv_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 25, "ZTRSV input length {}", x.len());
    let (uplo, trans, diag) = tri_code(x[0]);
    let a = cplx_pairs(&x[1..19]);
    let b = cplx_pairs(&x[19..25]);
    let mut xu = b.clone();
    ztrsv(uplo, trans, diag, 3, &a, 3, &mut xu, 1).unwrap();
    let z = Cplx::new(0.0, 0.0);
    let mut xg = vec![b[0], z, b[1], z, b[2], z];
    ztrsv(uplo, trans, diag, 3, &a, 3, &mut xg, 2).unwrap();
    let mut out = Vec::with_capacity(12);
    push_cplx_slice(&mut out, &xu);
    push_cplx_slice(&mut out, &[xg[0], xg[2], xg[4]]);
    hexs(&out)
}

fn zlatrs_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 25, "ZLATRS input length {}", x.len());
    let (uplo, trans, diag) = tri_code(x[0]);
    let a = cplx_pairs(&x[1..19]);
    let mut xv = cplx_pairs(&x[19..25]);
    let mut cnorm = [0.0_f64; 3];
    let scale =
        zlatrs(uplo, trans, diag, b'N', 3, &a, 3, &mut xv, &mut cnorm).unwrap();
    let mut out = vec![scale];
    push_cplx_slice(&mut out, &xv);
    out.extend_from_slice(&cnorm);
    hexs(&out)
}

fn zgebak_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 24, "ZGEBAK input length {}", x.len());
    let side = b"LR"[f64_index(x[0])];
    let ilo = f64_index(x[1]);
    let ihi = f64_index(x[2]);
    let mut v = cplx_pairs(&x[6..24]);
    zgebak(b'B', side, 3, ilo, ihi, &x[3..6], 3, &mut v, 3).unwrap();
    let mut out = Vec::with_capacity(18);
    push_cplx_slice(&mut out, &v);
    hexs(&out)
}

fn ztrevc3_row(x: &[f64]) -> String {
    assert_eq!(x.len(), 39, "ZTREVC3 input length {}", x.len());
    let side = b"LRB"[f64_index(x[0])];
    let howmny = b"AB"[f64_index(x[1])];
    let lwork = [6, 51][f64_index(x[2])];
    let mut t = cplx_pairs(&x[3..21]);
    let q = cplx_pairs(&x[21..39]);
    let mut vl = q.clone();
    let mut vr = q;
    ztrevc3(
        side,
        howmny,
        &[false; 3],
        3,
        &mut t,
        3,
        &mut vl,
        3,
        &mut vr,
        3,
        3,
        lwork,
    )
    .unwrap();
    let mut out = Vec::with_capacity(36);
    if side != b'R' {
        push_cplx_slice(&mut out, &vl);
    }
    if side != b'L' {
        push_cplx_slice(&mut out, &vr);
    }
    hexs(&out)
}

/// `(info, w, VL, VR)`, or the argument number alone for a row whose `ZGEBAL`
/// argument check fails (the generator replays the `ZGEEV` prefix for these).
fn zgeev_row(x: &[f64]) -> String {
    let n = f64_index(x[0]);
    assert_eq!(x.len(), 1 + 2 * n * n, "ZGEEV input length {}", x.len());
    let mut a = cplx_pairs(&x[1..]);
    let mut vl = vec![Cplx::new(0.0, 0.0); n * n];
    let mut vr = vec![Cplx::new(0.0, 0.0); n * n];
    match zgeev(b'V', b'V', n, &mut a, n, &mut vl, n, &mut vr, n, 2 * n) {
        Ok(r) => {
            let mut out = vec![f64::from(u32::try_from(r.info).unwrap())];
            push_cplx_slice(&mut out, &r.w);
            push_cplx_slice(&mut out, &vl);
            push_cplx_slice(&mut out, &vr);
            hexs(&out)
        }
        Err(LapackError::IllegalArgument { info, .. }) => {
            hexs(&[f64::from(-info)])
        }
        Err(e) => panic!("ZGEEV row: {e:?}"),
    }
}

/// NaN payloads in `zdscal.o`, unit and strided (#1988).
#[test]
fn zdscal_nan_payload_rows_match_reference_bits() {
    check_section("ZDSCAL", 90, zdscal_row);
}

/// NaN payloads and Inf in `zdotc.o`, unit and general stride (#1988).
#[test]
fn zdotc_nan_payload_rows_match_reference_bits() {
    check_section("ZDOTC", 154, zdotc_row);
}

/// NaN payloads and Inf in `zdotu.o`, unit and general stride (#1988).
#[test]
fn zdotu_nan_payload_rows_match_reference_bits() {
    check_section("ZDOTU", 154, zdotu_row);
}

/// NaN payloads and Inf in `zaxpy.o`, unit and general stride (#1988).
#[test]
fn zaxpy_nan_payload_rows_match_reference_bits() {
    check_section("ZAXPY", 180, zaxpy_row);
}

/// All 12 `(uplo, trans, diag)` paths of `ztrsv.o`, unit and strided (#1988).
#[test]
fn ztrsv_nan_payload_rows_match_reference_bits() {
    check_section("ZTRSV", 384, ztrsv_row);
}

/// All 12 `(uplo, trans, diag)` paths of `zlatrs.o` with scaling (#1988).
#[test]
fn zlatrs_nan_payload_rows_match_reference_bits() {
    check_section("ZLATRS", 288, zlatrs_row);
}

/// `JOB = 'B'` left and right back-transformation in `zgebak.o` (#1988).
#[test]
fn zgebak_nan_payload_rows_match_reference_bits() {
    check_section("ZGEBAK", 120, zgebak_row);
}

/// Left, right and both eigenvector paths of `ztrevc3.o`, unblocked and
/// blocked, plus a NaN `T(KI,KI)` beside a zero diagonal for the `SMIN`
/// fix-up (#1988).
#[test]
fn ztrevc3_nan_payload_rows_match_reference_bits() {
    check_section("ZTREVC3", 132, ztrevc3_row);
}

/// `zgeev.o` with infinite entries, including the #1987 review row 7001 as
/// row 1 (#1988).
#[test]
fn zgeev_inf_rows_match_reference_bits() {
    check_section("ZGEEV", 161, zgeev_row);
}
