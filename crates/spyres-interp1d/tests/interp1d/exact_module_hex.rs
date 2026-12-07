// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact check of the line-for-line `interp_1d` transcriptions
//! (`spyres_interp1d::exact`) against MESA `26.4.1`
//! `interp_1d/test/test_output` (`exact_tested_values.tsv`): rows 0..117 from
//! `interp_1d_support.f90` (`real(dp)`) and rows 117..234 from
//! `interp_1d_support_sg.f90` (default `real`). The `sin` and `cos` of the
//! drivers come from `spyres_math`; every other value is computed by the
//! routine under test. The `f32` test data are the `f64` literals rounded to
//! `f32`, which can differ from a direct decimal-to-`f32` parse only when a
//! literal lies within one `f64` ULP of an `f32` midpoint.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::excessive_precision,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::f64::consts::PI;

use spyres_interp1d::exact::lib_api::{
    integrate_values, interp_3_to_2, interp_4pt_pm, interp_m3q, interp_pm,
    interp_values,
};
use spyres_interp1d::exact::misc::{do_integrate_values, do_interp_values};
use spyres_interp1d::exact::{Real, MP_WORK_SIZE, PM_WORK_SIZE};
use spyres_math::{sin, with_numerics_mode, NumericsMode};

use super::interp1d_module_hex::{
    load_module_hex_rows, resolve_module_hex_tsv, HexRow, TEST_U,
};

/// `Real` plus the conversions the drivers need.
trait Fp: Real + std::fmt::Debug {
    fn to64(self) -> f64;
    fn bits(self) -> u64;
}
impl Fp for f64 {
    fn to64(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}
impl Fp for f32 {
    fn to64(self) -> f64 {
        f64::from(self)
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

fn eq_bits<T: Fp>(idx: usize, actual: T, row: &HexRow, tag: &str) {
    let expected = row.raw_bits;
    assert_eq!(
        actual.bits(),
        expected,
        "row {idx} ({tag}, {} `{}`): got {actual:?} (0x{:x}), expected 0x{expected:x}",
        row.src_loc,
        row.label,
        actual.bits()
    );
}

fn work<T: Fp>(n: usize) -> Vec<T> {
    let nwork = MP_WORK_SIZE.max(PM_WORK_SIZE);
    vec![T::int(0); n * usize::try_from(nwork).unwrap()]
}

fn grid<T: Fp>(n: usize, increasing: bool) -> Vec<T> {
    let dx = T::c(0.594_059_405_940_594);
    (0..n)
        .map(|i| {
            let v = dx * T::int(i32::try_from(i).unwrap());
            if increasing {
                v
            } else {
                -v
            }
        })
        .collect()
}

fn u_data<T: Fp>() -> Vec<T> {
    TEST_U.iter().map(|&v| T::c(v)).collect()
}

fn signed<T: Fp>(inc: bool, v: f64) -> T {
    T::c(if inc { v } else { -v })
}

fn coeffs_of<T: Fp>(u: &[T]) -> Vec<T> {
    let mut f1 = vec![T::int(0); 4 * u.len()];
    for (k, &v) in u.iter().enumerate() {
        f1[4 * k] = v;
    }
    f1
}

fn pm_case<T: Fp>(
    inc: bool,
    xs_eval: &[f64],
    f2_3: bool,
    rows: &[HexRow],
    start: usize,
    tag: &str,
) -> usize {
    let n = 100;
    let xs = grid::<T>(n, inc);
    let mut f1 = coeffs_of(&u_data::<T>());
    let mut w = work::<T>(n);
    let nwork = MP_WORK_SIZE.max(PM_WORK_SIZE);
    assert_eq!(interp_pm(&xs, n, &mut f1, nwork, &mut w, tag), 0);
    let q: Vec<T> = xs_eval.iter().map(|&v| signed(inc, v)).collect();
    let mut vals = vec![T::int(0); q.len()];
    assert_eq!(interp_values(&xs, n, &f1, q.len(), &q, &mut vals), 0);
    let mut actual = vec![f1[1], f1[5]];
    if f2_3 {
        actual.push(f1[9]);
    }
    actual.extend(vals);
    for (k, &a) in actual.iter().enumerate() {
        eq_bits(start + k, a, &rows[start + k], tag);
    }
    start + actual.len()
}

fn m3q_case<T: Fp>(
    inc: bool,
    rows: &[HexRow],
    start: usize,
    tag: &str,
) -> usize {
    let n = 100;
    let xs = grid::<T>(n, inc);
    let mut f1 = coeffs_of(&u_data::<T>());
    let mut w = work::<T>(n);
    let nwork = MP_WORK_SIZE.max(PM_WORK_SIZE);
    assert_eq!(interp_m3q(&xs, n, &mut f1, nwork, &mut w, tag), 0);
    let q: Vec<T> = [10.0, 10.4, 10.8, 11.0]
        .iter()
        .map(|&v| signed(inc, v))
        .collect();
    let mut vals = vec![T::int(0); 4];
    assert_eq!(interp_values(&xs, n, &f1, 4, &q, &mut vals), 0);
    let actual = [f1[1], f1[5], f1[9], vals[0], vals[1], vals[2], vals[3]];
    for (k, &a) in actual.iter().enumerate() {
        eq_bits(start + k, a, &rows[start + k], tag);
    }
    start + actual.len()
}

fn sin_t<T: Fp>(x: T) -> T {
    T::c(sin(x.to64()))
}

fn cos_t<T: Fp>(x: T) -> T {
    T::c(spyres_math::cos(x.to64()))
}

fn test2_case<T: Fp>(
    inc: bool,
    rows: &[HexRow],
    start: usize,
    tag: &str,
) -> usize {
    let n = 43;
    let dx = T::c(1.0 / 42.0);
    let xs: Vec<T> = (0..n)
        .map(|i| {
            let v = T::int(4) * dx * T::int(i32::try_from(i).unwrap());
            if inc {
                v
            } else {
                -v
            }
        })
        .collect();
    let u: Vec<T> = xs.iter().map(|&x| sin_t(x)).collect();
    let mut f1 = coeffs_of(&u);
    let mut w = work::<T>(n);
    let nwork = MP_WORK_SIZE.max(PM_WORK_SIZE);
    assert_eq!(interp_m3q(&xs, n, &mut f1, nwork, &mut w, tag), 0);
    let base = [
        0.0,
        PI / 4.0,
        PI / 3.0,
        PI / 2.0,
        2.0 * PI / 3.0,
        3.0 * PI / 4.0,
        19.0 * PI / 20.0,
    ];
    let q: Vec<T> = base.iter().map(|&v| signed(inc, v)).collect();
    let mut vals = vec![T::int(0); 7];
    assert_eq!(interp_values(&xs, n, &f1, 7, &q, &mut vals), 0);
    // The public entry points forward to the private routines; call them
    // directly as well and require identical bits.
    let mut direct = vec![T::int(0); 7];
    assert_eq!(do_interp_values(&xs, n, &f1, 7, &q, &mut direct), 0);
    assert!(direct.iter().zip(&vals).all(|(a, b)| a.bits() == b.bits()));
    let mut idx = start;
    for i in 0..7 {
        eq_bits(idx, q[i], &rows[idx], tag);
        eq_bits(idx + 1, vals[i], &rows[idx + 1], tag);
        eq_bits(idx + 2, sin_t(q[i]), &rows[idx + 2], tag);
        idx += 3;
    }
    let mut ints = vec![T::int(0); 7];
    assert_eq!(integrate_values(&xs, n, &f1, 7, &q, &mut ints), 0);
    let mut direct_ints = vec![T::int(0); 7];
    assert_eq!(do_integrate_values(&xs, n, &f1, 7, &q, &mut direct_ints), 0);
    assert!(direct_ints
        .iter()
        .zip(&ints)
        .all(|(a, b)| a.bits() == b.bits()));
    for i in 1..7 {
        eq_bits(idx, q[i], &rows[idx], tag);
        eq_bits(idx + 1, ints[i], &rows[idx + 1], tag);
        eq_bits(idx + 2, cos_t(q[i - 1]) - cos_t(q[i]), &rows[idx + 2], tag);
        idx += 3;
    }
    idx
}

fn block<T: Fp>(rows: &[HexRow]) {
    let mut idx = 0;
    idx = pm_case::<T>(true, &[10.0, 10.8], false, rows, idx, "test_min_asc");
    idx = pm_case::<T>(false, &[10.0, 10.8], false, rows, idx, "test_min_desc");
    assert_eq!(idx, 8);
    idx = m3q_case::<T>(true, rows, idx, "test1_asc");
    idx = m3q_case::<T>(false, rows, idx, "test1_desc");
    assert_eq!(idx, 22);
    idx = test2_case::<T>(true, rows, idx, "test2_asc");
    idx = test2_case::<T>(false, rows, idx, "test2_desc");
    assert_eq!(idx, 100);
    idx = pm_case::<T>(true, &[10.0, 10.4, 10.8], true, rows, idx, "test3_asc");
    idx =
        pm_case::<T>(false, &[10.0, 10.4, 10.8], true, rows, idx, "test3_desc");
    assert_eq!(idx, 112);
    // test_4pt
    let x6: Vec<T> = [
        PI / 4.0,
        PI / 3.0,
        PI / 2.0,
        2.0 * PI / 3.0,
        3.0 * PI / 4.0,
        19.0 * PI / 20.0,
    ]
    .iter()
    .map(|&v| T::c(v))
    .collect();
    let y6: Vec<T> = x6.iter().map(|&x| sin_t(x)).collect();
    let mut a = [T::int(0); 3];
    interp_4pt_pm(
        &[x6[1], x6[2], x6[3], x6[4]],
        &[y6[1], y6[2], y6[3], y6[4]],
        &mut a,
    );
    let dx4 = (x6[3] - x6[2]) / T::int(2);
    let res4 = y6[2] + dx4 * (a[0] + dx4 * (a[1] + dx4 * a[2]));
    let exact4 = sin_t(x6[2] + dx4);
    let err4 = ((res4 - exact4) / exact4).abs();
    eq_bits(idx, res4, &rows[idx], "test_4pt res");
    eq_bits(idx + 1, exact4, &rows[idx + 1], "test_4pt exact");
    eq_bits(idx + 2, err4, &rows[idx + 2], "test_4pt rel_err");
    idx += 3;
    assert_eq!(idx, 115);
    let (nf00, nfp1, ierr) = interp_3_to_2(
        T::c(2.0114947208182310e-3),
        T::c(2.0097307373083619e-3),
        T::c(1.5784933404892154e-3),
        T::c(1.3270582904786616e-3),
        T::c(1.8984458478374221e30),
        T::c(1.4579738233866260e30),
        T::c(1.1136297079131214e30),
        "test_interp_3_to_2",
    );
    assert_eq!(ierr, 0);
    eq_bits(idx, nf00, &rows[idx], "test_interp_3_to_2 nf00");
    eq_bits(idx + 1, nfp1, &rows[idx + 1], "test_interp_3_to_2 nfp1");
}

#[test]
fn exact_interp_1d_matches_mesa_test_output_bits() {
    let Some(path) = resolve_module_hex_tsv() else {
        return;
    };
    let rows = load_module_hex_rows(&path);
    assert_eq!(rows.len(), 234);
    with_numerics_mode(NumericsMode::Strict, || {
        block::<f64>(&rows[..117]);
        block::<f32>(&rows[117..]);
    });
}
