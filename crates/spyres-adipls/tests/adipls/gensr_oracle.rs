// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` ADIPLS `gensr` oracle runs
//! (`benchmarks/fortran_mesa/adipls_gensr_oracles/`, driver linked against
//! MESA's compiled `libadipls.a`; `#1301`, `#171`) for `derive`, `deriv2`,
//! `leq`, `aramax`, `vinta`, `danorm`, `lir`, `derivk`, `vintk` and
//! `lininh4`.

#![allow(
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use std::collections::HashMap;

use spyres_adipls::gensr_derive::derive_faithful;
use spyres_adipls::{
    aramax, danorm, deriv2, derive, derivk, leq, lininh4, lir, vinta, vintk,
    DerivkCache, LirState, VintkCache,
};

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/adipls_gensr_oracles/mesa_26_4_1_adipls_gensr.hex"
));

/// Records `REC <name> <n> <hex>...` in file order; a name may repeat.
fn records() -> HashMap<String, Vec<Vec<u64>>> {
    let mut map: HashMap<String, Vec<Vec<u64>>> = HashMap::new();
    for line in ORACLE_HEX.lines().filter(|l| l.starts_with("REC ")) {
        let mut it = line.split_whitespace().skip(1);
        let name = it.next().expect("name").to_string();
        let n: usize = it.next().expect("count").parse().expect("count");
        let vals: Vec<u64> = it
            .map(|w| u64::from_str_radix(w, 16).expect("hex bits"))
            .collect();
        assert_eq!(vals.len(), n, "{name}");
        map.entry(name).or_default().push(vals);
    }
    map
}

fn bits(rec: &HashMap<String, Vec<Vec<u64>>>, name: &str) -> Vec<u64> {
    rec[name][0].clone()
}

fn fv(rec: &HashMap<String, Vec<Vec<u64>>>, name: &str) -> Vec<f64> {
    bits(rec, name).iter().map(|b| f64::from_bits(*b)).collect()
}

fn same(label: &str, got: &[f64], want: &[u64]) {
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), *w, "{label}[{n}]");
    }
}

fn int_of(rec: &HashMap<String, Vec<Vec<u64>>>, name: &str, k: usize) -> i64 {
    f64::from_bits(rec[name][k][0]) as i64
}

#[test]
fn derive_and_deriv2_match_mesa_libadipls_bit_for_bit() {
    let rec = records();
    let x = fv(&rec, "DV_X");
    let y = fv(&rec, "DV_Y");
    let mut d = vec![0.0_f64; 12];
    let mut e = vec![0.0_f64; 12];
    derive(&x, &y, &mut d, 12, 1, 1, 1, 1);
    deriv2(&x, &y, &mut e, 12, 1, 1, 1, 1);
    same("derive", &d, &rec["DV_D1"][0]);
    same("deriv2", &e, &rec["DV_D2"][0]);
    let mut d1 = vec![0.0_f64; 12];
    let mut d2 = vec![0.0_f64; 12];
    derive_faithful(&x, &y, &mut d1, 12, 1, 1, 1, 1, false).unwrap();
    derive_faithful(&x, &y, &mut d2, 12, 1, 1, 1, 1, true).unwrap();
    same("derive_faithful", &d1, &rec["DV_D1"][0]);
    same("deriv2 faithful", &d2, &rec["DV_D2"][0]);
}

#[test]
fn leq_aramax_vinta_danorm_lir_match_mesa_libadipls_bit_for_bit() {
    let rec = records();
    let mut a = fv(&rec, "LEQ_A");
    let mut b = fv(&rec, "LEQ_B");
    let det = leq(&mut a, &mut b, 5, 2, 6, 5);
    same("leq a", &a, &rec["LEQ_A_OUT"][0]);
    same("leq b", &b, &rec["LEQ_B_OUT"][0]);
    same("leq det", &[det], &rec["LEQ_DET"][0]);
    let (xe, ae, d2) = aramax(&fv(&rec, "AR_X"), &fv(&rec, "AR_A"), 1, 12);
    same("aramax xe", &[xe], &rec["AR_XE"][0]);
    same("aramax ae", &[ae], &rec["AR_AE"][0]);
    same("aramax d2", &[d2], &rec["AR_D2"][0]);
    let x = fv(&rec, "VA_X");
    let f = fv(&rec, "VA_F");
    let mut y = vec![0.0_f64; 40];
    vinta(&x, &f, &mut y, 9, 1, 1);
    same("vinta 9", &y, &rec["VA_Y9"][0]);
    let mut y = vec![0.0_f64; 40];
    vinta(&x, &f, &mut y, 10, 2, 2);
    same("vinta 10", &y, &rec["VA_Y10"][0]);
    same("danorm", &[danorm(&f, 7, 1.0e-30)], &rec["DN_R"][0]);
    let zi = fv(&rec, "LI_Z");
    let yi = fv(&rec, "LI_Y");
    let mut st = LirState::default();
    for ic in 0..6 {
        let z = 0.05_f64 + 0.27_f64 * f64::from(u8::try_from(ic).unwrap());
        let mut yo = [0.0_f64; 2];
        let inter = lir(z, &zi, &mut yo, &yi, 2, 2, 8, 1, &mut st);
        same(&format!("lir {ic}"), &yo, &rec["LI_O"][ic]);
        assert_eq!(
            i64::from(inter),
            int_of(&rec, "LI_I", ic),
            "lir inter {ic}"
        );
    }
}

#[test]
fn derivk_and_vintk_match_mesa_libadipls_bit_for_bit() {
    let rec = records();
    let x = fv(&rec, "DK_X");
    let mut y = fv(&rec, "DK_Y");
    let mut dy = vec![0.0_f64; 24];
    let mut dc = DerivkCache::default();
    let ii = derivk(&x, &y, &mut dy, 2, 10, 2, 2, 2, &mut dc).unwrap();
    assert_eq!(i64::try_from(ii).unwrap(), int_of(&rec, "DK_II", 0));
    same("derivk", &dy[..20], &rec["DK_D"][0]);
    for v in &mut y {
        *v = *v * 1.5_f64 + 0.2_f64;
    }
    derivk(&x, &y, &mut dy, 2, 10, 2, 2, 0, &mut dc).unwrap();
    same("derivk reuse", &dy[..20], &rec["DK_D2"][0]);
    let mut yv = vec![0.0_f64; 24];
    yv[0] = 0.25_f64;
    yv[1] = -0.5_f64;
    let mut vc = VintkCache::default();
    let ii = vintk(&x, &y, &mut yv, 2, 10, 2, 2, 3, &mut vc);
    assert_eq!(i64::try_from(ii).unwrap(), int_of(&rec, "VK_II", 0));
    same("vintk", &yv[..20], &rec["VK_Y"][0]);
    vintk(&x, &y, &mut yv, 2, 10, 2, 2, 0, &mut vc);
    same("vintk reuse", &yv[..20], &rec["VK_Y2"][0]);
}

#[test]
fn lininh4_matches_mesa_libadipls_bit_for_bit() {
    let rec = records();
    let x = fv(&rec, "LH_X");
    let mut y = vec![0.0_f64; 32];
    y[0] = 1.0;
    y[1] = 0.5;
    y[2] = -0.25;
    y[3] = 0.75;
    lininh4(
        &x,
        &mut y,
        4,
        2,
        2,
        1,
        1,
        8,
        0,
        0,
        |xx: f64, fd: &mut [[f64; 4]; 4], _finh: &mut [f64; 8], nd: usize| {
            fd[0][0] = 2.0_f64 + xx * (0.9_f64 - xx * 0.35_f64);
            fd[0][1] = 0.3_f64 * (1.0_f64 - 0.5_f64 * xx * xx);
            fd[1][0] = -0.4_f64 * xx;
            fd[1][1] = -1.5_f64 + 0.2_f64 * xx + 0.01_f64 * nd as f64;
            Ok(())
        },
    )
    .unwrap();
    same("lininh4", &y, &rec["LH_Y"][0]);
}
