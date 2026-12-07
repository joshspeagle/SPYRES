// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact check of the line-for-line `bicub` transcriptions
//! (`spyres_interp2d::exact::{bicub_db, bicub_sg, lib_api}`) against MESA
//! `26.4.1` `interp_2d/test/test_output` (`exact_tested_values.tsv`): the
//! `bicub_flag = .true.` rows of `test2D_db` (`f64`, rows 0..34, four
//! mid-point coefficients and 30 evaluation rows) and `test2D_sg` (`f32`,
//! rows 56..86, no mid-point rows). The test function's `exp`, `sin`, `cos`
//! come from `spyres_math`.

#![allow(
    clippy::approx_constant,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::f64::consts::PI;

use spyres_interp2d::exact::lib_api::{
    interp_evbicub_db, interp_evbicub_sg, interp_mkbicub_db, interp_mkbicub_sg,
};
use spyres_interp2d::exact::Real;
use spyres_math::{cos, exp, sin, with_numerics_mode, NumericsMode};

use super::interp2d_module_hex::{
    load_module_hex_rows, resolve_module_hex_tsv, HexRow,
};

const NX: usize = 31;
const NY: usize = 35;

trait Fp: Real + std::fmt::Debug {
    fn bits(self) -> u64;
    fn mk(x: &[Self], y: &[Self], f1: &mut [Self]) -> (i32, i32, i32);
    fn ev(
        xget: Self,
        yget: Self,
        x: &[Self],
        y: &[Self],
        ilinx: i32,
        iliny: i32,
        f1: &[Self],
        fval: &mut [Self],
    ) -> i32;
}

impl Fp for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
    fn mk(x: &[f64], y: &[f64], f1: &mut [f64]) -> (i32, i32, i32) {
        let bcx = vec![0.0_f64; NY];
        let bcy = vec![0.0_f64; NX];
        interp_mkbicub_db(
            x, NX as i32, y, NY as i32, f1, NX as i32, 0, &bcx, 0, &bcx, 0,
            &bcy, 0, &bcy,
        )
    }
    fn ev(
        xget: f64,
        yget: f64,
        x: &[f64],
        y: &[f64],
        ilinx: i32,
        iliny: i32,
        f1: &[f64],
        fval: &mut [f64],
    ) -> i32 {
        let ict = [1, 1, 1, 0, 0, 0];
        interp_evbicub_db(
            xget, yget, x, NX as i32, y, NY as i32, ilinx, iliny, f1,
            NX as i32, &ict, fval,
        )
        .unwrap()
    }
}

impl Fp for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
    fn mk(x: &[f32], y: &[f32], f1: &mut [f32]) -> (i32, i32, i32) {
        let bcx = vec![0.0_f32; NY];
        let bcy = vec![0.0_f32; NX];
        interp_mkbicub_sg(
            x, NX as i32, y, NY as i32, f1, NX as i32, 0, &bcx, 0, &bcx, 0,
            &bcy, 0, &bcy,
        )
    }
    fn ev(
        xget: f32,
        yget: f32,
        x: &[f32],
        y: &[f32],
        ilinx: i32,
        iliny: i32,
        f1: &[f32],
        fval: &mut [f32],
    ) -> i32 {
        let ict = [1, 1, 1, 0, 0, 0];
        interp_evbicub_sg(
            xget, yget, x, NX as i32, y, NY as i32, ilinx, iliny, f1,
            NX as i32, &ict, fval,
        )
        .unwrap()
    }
}

fn eq_bits<T: Fp>(idx: usize, actual: T, row: &HexRow) {
    assert_eq!(
        actual.bits(),
        row.raw_bits,
        "row {idx} ({} `{}`): got {actual:?} (0x{:x}), expected 0x{:x}",
        row.src_loc,
        row.label,
        actual.bits(),
        row.raw_bits
    );
}

fn test_fcn_db(x: f64, y: f64) -> f64 {
    let r = (x * x + y * y).sqrt();
    let r0 = PI / 2.0;
    exp(-r / r0) * sin(x) * cos(y)
}

/// `get_2D_test_values_{db,sg}` and `setup_to_interp_2D_*` (bicub branch,
/// "not a knot" boundary conditions), then the `test2D_*` evaluation loop.
/// `mid` rows are only printed by the `_db` driver.
fn bicub_block<T: Fp>(rows: &[HexRow], with_mid: bool) {
    let pi = if T::IS_SINGLE {
        T::c(3.14159)
    } else {
        T::c(PI)
    };
    let xmin = -pi;
    let xmax = pi;
    let dx = (xmax - xmin) / T::int(30);
    let ymin = -pi;
    let ymax = pi;
    let dy = (ymax - ymin) / T::int(34);
    let mut x = vec![T::zero(); NX];
    let mut y = vec![T::zero(); NY];
    let mut f1 = vec![T::zero(); 4 * NX * NY];
    for i in 0..NX {
        let xi = xmin + T::int(i as i32) * dx;
        x[i] = xi;
        for j in 0..NY {
            let yj = ymin + T::int(j as i32) * dy;
            if i == 0 {
                y[j] = yj;
            }
            f1[4 * (i + NX * j)] = T::c(test_fcn_db(xi.to_f64(), yj.to_f64()));
        }
    }
    let (ilinx, iliny, ier) = T::mk(&x, &y, &mut f1);
    assert_eq!(ier, 0);
    let mut idx = 0;
    if with_mid {
        let base = 4 * (14 + NX * 16);
        for k in 0..4 {
            eq_bits(idx, f1[base + k], &rows[idx]);
            idx += 1;
        }
    }
    let x_max = T::c(0.8) * pi;
    let x_min = T::c(0.1);
    let y_max = T::c(0.6) * pi;
    let y_min = T::c(0.2);
    let ddx = (x_max - x_min) / T::int(1);
    let ddy = (y_max - y_min) / T::int(2);
    for j in 0..3 {
        let yy = y_min + T::int(j) * ddy;
        for i in 0..2 {
            let xx = x_min + T::int(i) * ddx;
            let mut fval = [T::zero(); 6];
            assert_eq!(T::ev(xx, yy, &x, &y, ilinx, iliny, &f1, &mut fval), 0);
            eq_bits(idx, xx, &rows[idx]);
            eq_bits(idx + 1, yy, &rows[idx + 1]);
            eq_bits(idx + 2, fval[0], &rows[idx + 2]);
            eq_bits(idx + 3, fval[1], &rows[idx + 3]);
            eq_bits(idx + 4, fval[2], &rows[idx + 4]);
            idx += 5;
        }
    }
    assert_eq!(idx, rows.len());
}

#[test]
fn exact_bicub_matches_mesa_test_output_bits() {
    let Some(path) = resolve_module_hex_tsv() else {
        return;
    };
    let rows = load_module_hex_rows(&path);
    assert_eq!(rows.len(), 104);
    with_numerics_mode(NumericsMode::Strict, || {
        bicub_block::<f64>(&rows[0..34], true);
        bicub_block::<f32>(&rows[56..86], false);
    });
}
