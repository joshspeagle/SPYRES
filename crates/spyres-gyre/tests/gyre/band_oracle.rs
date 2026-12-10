// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of the MESA `26.4.1` GYRE `band_sysmtx_m` oracle
//! (`benchmarks/fortran_mesa/gyre_band_oracles/`): `band_sysmtx_rt` and
//! `band_sysmtx_ct` from `libgyre.a`, filled with the driver's
//! formula-generated blocks.
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

use spyres_gyre::band_sysmtx::BandSysmtx;
use spyres_gyre::ext_complex::ExtC;
use spyres_gyre::ext_real::ExtR;
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::scalar::Scalar;

const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/gyre_band_oracles/mesa_26_4_1_gyre_band.hex"
));

fn r(t: &str) -> u64 {
    u64::from_str_radix(t, 16).expect("hex")
}

/// `val(a, b, c, s)` of the driver (exact in binary64).
fn val(a: i64, b: i64, c: i64, s: i64) -> f64 {
    ((37 * a + 11 * b + 7 * c + s).rem_euclid(19) - 9) as f64 / 8.0
        + (a + b) as f64 / 16.0
}

/// Element builder for one case: real part from `s = ic`, imaginary part
/// from `s = ic + 5` (complex cases only).
trait Build: Scalar {
    fn v(a: i64, b: i64, c: i64, ic: i64) -> Self;
    fn c(re: f64, im: f64) -> Self;
    fn ext_of(k: usize) -> Self::Ext;
    fn bits(self) -> Vec<u64>;
    fn det_bits(d: Self::Ext) -> (Vec<u64>, i32);
}

impl Build for f64 {
    fn v(a: i64, b: i64, c: i64, ic: i64) -> Self {
        val(a, b, c, ic)
    }
    fn c(re: f64, _im: f64) -> Self {
        re
    }
    fn ext_of(k: usize) -> ExtR {
        ExtR::from_real(0.75 * k as f64)
    }
    fn bits(self) -> Vec<u64> {
        vec![self.to_bits()]
    }
    fn det_bits(d: ExtR) -> (Vec<u64>, i32) {
        (vec![d.f.to_bits()], d.e)
    }
}

impl Build for Cplx {
    fn v(a: i64, b: i64, c: i64, ic: i64) -> Self {
        Cplx::new(val(a, b, c, ic), val(a, b, c, ic + 5))
    }
    fn c(re: f64, im: f64) -> Self {
        Cplx::new(re, im)
    }
    fn ext_of(k: usize) -> ExtC {
        ExtC::from_cplx(Cplx::new(0.75 * k as f64, 0.125))
    }
    fn bits(self) -> Vec<u64> {
        vec![self.re.to_bits(), self.im.to_bits()]
    }
    fn det_bits(d: ExtC) -> (Vec<u64>, i32) {
        (vec![d.f.re.to_bits(), d.f.im.to_bits()], d.e)
    }
}

type Rows = Vec<(char, Vec<u64>, i32)>;

fn run<T: Build>(
    ic: i64,
    n: usize,
    n_e: usize,
    n_i: usize,
    n_o: usize,
) -> Rows {
    let mut sm: BandSysmtx<T> = BandSysmtx::new(n, n_e, n_i, n_o);
    let mut b_i = vec![T::zero(); n_i * n_e];
    let mut b_o = vec![T::zero(); n_o * n_e];
    for j in 1..=n_e {
        for i in 1..=n_i {
            b_i[(i - 1) + (j - 1) * n_i] = T::v(i as i64, j as i64, 0, ic);
        }
        for i in 1..=n_o {
            b_o[(i - 1) + (j - 1) * n_o] = T::v(i as i64, j as i64, 99, ic);
        }
    }
    let scl_i: Vec<T> =
        (1..=n_i).map(|i| T::c(1.0 + i as f64 / 4.0, 0.5)).collect();
    let v_i: Vec<T> = (1..=n_i).map(|i| T::v(i as i64, 0, 50, ic)).collect();
    let scl_o: Vec<T> = (1..=n_o)
        .map(|i| T::c(2.0 - i as f64 / 8.0, -0.25))
        .collect();
    let v_o: Vec<T> = (1..=n_o).map(|i| T::v(i as i64, 0, 60, ic)).collect();
    sm.set_b_i(&b_i, &scl_i);
    for k in 1..=n {
        let mut e_l = vec![T::zero(); n_e * n_e];
        let mut e_r = vec![T::zero(); n_e * n_e];
        for j in 1..=n_e {
            for i in 1..=n_e {
                let (a, b, kk) = (i as i64, j as i64, k as i64);
                e_l[(i - 1) + (j - 1) * n_e] = T::v(a, b, kk, ic);
                e_r[(i - 1) + (j - 1) * n_e] = T::v(a, b, kk + 40, ic);
            }
        }
        sm.set_e(k - 1, &e_l, &e_r, T::ext_of(k));
    }
    sm.set_b_o(&b_o, &scl_o);
    let u0: Vec<T> = (1..=n_e * (n + 1))
        .map(|i| T::v(i as i64, 3, 70, ic))
        .collect();
    let mut rows: Rows = Vec::new();
    for v in sm.resd_vec_hom(&u0) {
        rows.push(('H', v.bits(), 0));
    }
    for v in sm.resd_vec_inhom(&u0, &v_i, &v_o) {
        rows.push(('I', v.bits(), 0));
    }
    sm.factor().expect("factor");
    let (f, e) = T::det_bits(sm.det().expect("det"));
    rows.push(('D', f, e));
    for v in sm.soln_vec_hom().expect("soln_vec_hom") {
        rows.push(('U', v.bits(), 0));
    }
    for v in sm.soln_vec_inhom(&v_i, &v_o).expect("soln_vec_inhom") {
        rows.push(('S', v.bits(), 0));
    }
    rows
}

#[test]
fn band_sysmtx_rt_and_ct_match_libgyre_bit_for_bit() {
    // Group oracle rows by case.
    let mut cases: Vec<(Vec<&str>, Rows)> = Vec::new();
    for line in ORACLE.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let kind = t[0].chars().next().unwrap();
        if kind == 'C' {
            cases.push((t, Vec::new()));
            continue;
        }
        let rows = &mut cases.last_mut().expect("case header").1;
        match kind {
            'H' | 'I' | 'U' | 'S' => {
                rows.push((kind, t[2..].iter().map(|s| r(s)).collect(), 0));
            }
            'D' => {
                let e: i32 = t[t.len() - 1].parse().unwrap();
                let f = t[1..t.len() - 1].iter().map(|s| r(s)).collect();
                rows.push(('D', f, e));
            }
            k => panic!("unknown row kind {k}"),
        }
    }
    assert_eq!(cases.len(), 5, "cases");
    let mut fails = Vec::new();
    for (hdr, want) in &cases {
        let p = |i: usize| hdr[i].parse::<usize>().unwrap();
        let ic: i64 = hdr[1].parse().unwrap();
        let got = match hdr[2] {
            "r" => run::<f64>(ic, p(3), p(4), p(5), p(6)),
            "c" => run::<Cplx>(ic, p(3), p(4), p(5), p(6)),
            t => panic!("unknown type {t}"),
        };
        assert_eq!(got.len(), want.len(), "case {ic} row count");
        for (q, (g, w)) in got.iter().zip(want).enumerate() {
            if g != w {
                fails.push(format!(
                    "case {ic} row {q} {}: got {g:X?} want {w:X?}",
                    w.0
                ));
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
