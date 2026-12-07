// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariant checks of the `auto_diff_real_2var_order1` instantiation of the
//! `exact` `interp_1d` routines (`interp_1d_mp_autodiff.f90`,
//! `interp_1d_pm_autodiff.f90`). Not oracles: no MESA autodiff rows exist for
//! these routines. Values must equal the `f64` routines to rounding on data
//! away from exact zeros (where `sign(x)` and `sign(1d0, x)` agree), and,
//! with every input seeded as `dy = y`, the coefficients, which are
//! homogeneous of degree one in `y`, must carry derivative equal to value.

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use spyres_autodiff::DualOrder1;
use spyres_interp1d::exact::ad::{Ad, Dual};
use spyres_interp1d::exact::lib_api::{
    interp_m3a, interp_m3b, interp_m3q, interp_pm, interp_values,
};
use spyres_interp1d::exact::misc::{median, minmod, minmod4};
use spyres_interp1d::exact::{MP_WORK_SIZE, PM_WORK_SIZE};

fn grid(n: usize) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n)
        .map(|i| 0.1 * (i as f64) + 0.01 * ((i * i) % 7) as f64)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&x| spyres_math::sin(3.0 * x) + 0.2 * x + 2.0)
        .collect();
    (x, y)
}

fn seeded(v: f64) -> Ad {
    let mut d = Dual::from(v);
    d.d1[0] = v;
    Ad::new(d)
}

type Builder = fn(&[Ad], usize, &mut [Ad], i32, &mut [Ad], &str) -> i32;
type BuilderF = fn(&[f64], usize, &mut [f64], i32, &mut [f64], &str) -> i32;

#[test]
fn autodiff_coefficients_match_f64_values_and_are_homogeneous() {
    let n = 30;
    let (x, y) = grid(n);
    let nwork = MP_WORK_SIZE.max(PM_WORK_SIZE);
    let w = usize::try_from(nwork).unwrap() * n;
    let cases: [(Builder, BuilderF); 4] = [
        (interp_pm::<Ad>, interp_pm::<f64>),
        (interp_m3a::<Ad>, interp_m3a::<f64>),
        (interp_m3q::<Ad>, interp_m3q::<f64>),
        (interp_m3b::<Ad>, interp_m3b::<f64>),
    ];
    for (k, (bad, bf)) in cases.into_iter().enumerate() {
        let xa: Vec<Ad> = x.iter().map(|&v| Ad::new(Dual::from(v))).collect();
        let mut fa = vec![Ad::new(Dual::from(0.0)); 4 * n];
        let mut ff = vec![0.0; 4 * n];
        for i in 0..n {
            fa[4 * i] = seeded(y[i]);
            ff[4 * i] = y[i];
        }
        let mut wa = vec![Ad::new(Dual::from(0.0)); w];
        let mut wf = vec![0.0; w];
        assert_eq!(bad(&xa, n, &mut fa, nwork, &mut wa, "ad"), 0);
        assert_eq!(bf(&x, n, &mut ff, nwork, &mut wf, "f"), 0);
        for i in 0..4 * n {
            // The dual quotient is `x*powm1(y)`, not one IEEE division, so
            // values agree to rounding, not bit for bit.
            assert!(
                (fa[i].d.val - ff[i]).abs() <= 1e-9 * (1.0 + ff[i].abs()),
                "case {k} i {i}"
            );
            let (v, dv) = (fa[i].d.val, fa[i].d.d1[0]);
            assert!(
                (dv - v).abs() <= 1e-9 * (1.0 + v.abs()),
                "case {k} i {i}: {dv} vs {v}"
            );
        }
        // Evaluation of the autodiff interpolant on an increasing table.
        let q = [0.37, 1.21, 2.05];
        let qa: Vec<Ad> = q.iter().map(|&v| Ad::new(Dual::from(v))).collect();
        let mut va = vec![Ad::new(Dual::from(0.0)); 3];
        assert_eq!(interp_values(&xa, n, &fa, 3, &qa, &mut va), 0);
        let mut vf = vec![0.0; 3];
        assert_eq!(interp_values(&x, n, &ff, 3, &q, &mut vf), 0);
        for j in 0..3 {
            assert!((va[j].d.val - vf[j]).abs() <= 1e-12 * vf[j].abs());
        }
    }
}

#[test]
fn autodiff_decreasing_table_is_an_explicit_error() {
    let xa = [Ad::new(Dual::from(2.0)), Ad::new(Dual::from(1.0))];
    let f = vec![Ad::new(Dual::from(0.0)); 8];
    let q = [Ad::new(Dual::from(1.5))];
    let mut v = [Ad::new(Dual::from(0.0))];
    assert_eq!(interp_values(&xa, 2, &f, 1, &q, &mut v), -1);
}

#[test]
fn autodiff_limiters_use_zero_derivative_sign() {
    let a = [seeded(1.0), seeded(-2.0)];
    let b = [seeded(2.0), seeded(1.0)];
    let mut z = [Ad::new(Dual::from(0.0)); 2];
    minmod(&mut z, 2, &a, &b);
    // sgn parts carry no derivative: z = 0.5*(sgn+sgn)*min(|a|,|b|).
    assert_eq!(z[0].d.val, 1.0);
    assert_eq!(z[0].d.d1[0], 1.0);
    assert_eq!(z[1].d.val, 0.0);
    let mut z4 = z;
    minmod4(&mut z4, 2, &a, &b, &a, &b);
    assert_eq!(z4[0].d.val, 1.0);
    let mut m = z;
    median(&mut m, 2, &a, &b, &a);
    assert_eq!(m[0].d.val, 1.0);
    let _: DualOrder1<2> = m[0].d;
}
