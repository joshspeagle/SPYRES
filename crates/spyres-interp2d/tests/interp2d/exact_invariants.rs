// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariant checks of the `exact` Akima (algorithm 760) and Renka
//! (algorithm 790) transcriptions. They are not oracles: MESA's
//! `test_output` for `interp_2d` does not reach either (`test_akima` and
//! `test_renka790` are commented out in `test_interp_2d.f90`).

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

use spyres_interp2d::exact::akima::{do_rgbi3p, do_rgsf3p};
use spyres_interp2d::exact::renka::{
    cs2hes, do_cs2grd, do_cs2val, do_cshep2, getnp2, givens, store2,
};
use spyres_interp2d::exact::Real;

fn grid<T: Real>(n: usize, step: f64, off: f64) -> Vec<T> {
    (0..n)
        .map(|i| T::c(off + step * (i as f64) + 0.01 * ((i * i) % 5) as f64))
        .collect()
}

/// Akima's partial-derivative estimates reproduce a linear surface, so the
/// interpolant of `z = 1 + 2x + 3y` is exact to rounding at any point.
fn linear_surface<T: Real>(tol: f64) {
    let (nxd, nyd) = (7, 6);
    let xd = grid::<T>(nxd, 0.5, -1.0);
    let yd = grid::<T>(nyd, 0.7, 0.0);
    let f = |x: T, y: T| T::c(1.0) + T::c(2.0) * x + T::c(3.0) * y;
    let mut zd = vec![T::zero(); nxd * nyd];
    for j in 0..nyd {
        for i in 0..nxd {
            zd[i + nxd * j] = f(xd[i], yd[j]);
        }
    }
    let mut wk = vec![T::zero(); 3 * nxd * nyd];
    let nip = 60;
    let xi: Vec<T> = (0..nip).map(|k| T::c(-1.2 + 0.05 * k as f64)).collect();
    let yi: Vec<T> = (0..nip).map(|k| T::c(-0.2 + 0.07 * k as f64)).collect();
    let mut zi = vec![T::zero(); nip];
    assert_eq!(
        do_rgbi3p(1, nxd, nyd, &xd, &yd, &zd, nip, &xi, &yi, &mut zi, &mut wk),
        0
    );
    for k in 0..nip {
        let want = f(xi[k], yi[k]).to_f64();
        assert!(
            (zi[k].to_f64() - want).abs() <= tol * (1.0 + want.abs()),
            "k {k}"
        );
    }
    // Same data on a rectangular output grid (RGSF3P) with the derivatives
    // already in `wk` (md = 2).
    let (nxi, nyi) = (9, 7);
    let xo: Vec<T> = (0..nxi).map(|k| T::c(-0.9 + 0.3 * k as f64)).collect();
    let yo: Vec<T> = (0..nyi).map(|k| T::c(0.1 + 0.55 * k as f64)).collect();
    let mut zo = vec![T::zero(); nxi * nyi];
    assert_eq!(
        do_rgsf3p(
            2, nxd, nyd, &xd, &yd, &zd, nxi, &xo, nyi, &yo, &mut zo, &mut wk
        ),
        0
    );
    for j in 0..nyi {
        for i in 0..nxi {
            let want = f(xo[i], yo[j]).to_f64();
            assert!(
                (zo[i + nxi * j].to_f64() - want).abs()
                    <= tol * (1.0 + want.abs()),
                "i {i} j {j}"
            );
        }
    }
}

#[test]
fn akima_reproduces_a_linear_surface_in_both_kinds() {
    linear_surface::<f64>(1e-12);
    linear_surface::<f32>(1e-4);
}

#[test]
fn akima_reports_unordered_grids_with_upstream_codes() {
    let xd = [1.0_f64, 0.5, 2.0];
    let yd = [0.0_f64, 1.0, 2.0];
    let zd = [0.0_f64; 9];
    let mut wk = [0.0_f64; 27];
    let mut zi = [0.0_f64];
    assert_eq!(
        do_rgbi3p(1, 3, 3, &xd, &yd, &zd, 1, &[0.7], &[0.7], &mut zi, &mut wk),
        3
    );
    assert_eq!(
        do_rgbi3p(1, 1, 3, &xd, &yd, &zd, 1, &[0.7], &[0.7], &mut zi, &mut wk),
        1
    );
}

/// Pseudo-random scattered nodes on `[0,1]^2` from a fixed linear
/// congruential generator.
fn scattered<T: Real>(n: usize) -> (Vec<T>, Vec<T>) {
    let mut s: u64 = 12345;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 33) as f64) / f64::from(1_u32 << 31)
    };
    let x: Vec<T> = (0..n).map(|_| T::c(next())).collect();
    let y: Vec<T> = (0..n).map(|_| T::c(next())).collect();
    (x, y)
}

/// The modified-Shepard nodal functions are quadratics, so a quadratic
/// surface is reproduced (value, gradient and Hessian) to rounding.
fn shepard_quadratic<T: Real>(tol: f64) {
    let n = 80;
    let (x, y) = scattered::<T>(n);
    let q = |x: T, y: T| {
        T::c(1.0) + T::c(0.5) * x - T::c(0.25) * y + x * y + T::c(2.0) * x * x
    };
    let f: Vec<T> = (0..n).map(|k| q(x[k], y[k])).collect();
    let nr = 5;
    let mut lcell = vec![0_i32; nr * nr];
    let mut lnext = vec![0_i32; n];
    let (mut xmin, mut ymin, mut dx, mut dy, mut rmax) =
        (T::zero(), T::zero(), T::zero(), T::zero(), T::zero());
    let mut rw = vec![T::zero(); n];
    let mut a = vec![T::zero(); 9 * n];
    let ier = do_cshep2(
        n, &x, &y, &f, 17, 32, nr, &mut lcell, &mut lnext, &mut xmin,
        &mut ymin, &mut dx, &mut dy, &mut rmax, &mut rw, &mut a,
    );
    assert_eq!(ier, 0);
    for (px, py) in [(0.31, 0.62), (0.5, 0.5), (0.77, 0.21)] {
        let (px, py) = (T::c(px), T::c(py));
        let want = q(px, py).to_f64();
        let (v, ier) = do_cs2val(
            px, py, n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin, dx, dy,
            rmax, &rw, &a,
        );
        assert_eq!(ier, 0);
        assert!(
            (v.to_f64() - want).abs() <= tol,
            "value {} vs {want}",
            v.to_f64()
        );
        let (mut c, mut cx, mut cy) = (T::zero(), T::zero(), T::zero());
        assert_eq!(
            do_cs2grd(
                px, py, n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin, dx, dy,
                rmax, &rw, &a, &mut c, &mut cx, &mut cy
            ),
            0
        );
        let wx = 0.5 + py.to_f64() + 4.0 * px.to_f64();
        let wy = -0.25 + px.to_f64();
        assert!((c.to_f64() - want).abs() <= tol);
        assert!(
            (cx.to_f64() - wx).abs() <= 20.0 * tol,
            "cx {} vs {wx}",
            cx.to_f64()
        );
        assert!(
            (cy.to_f64() - wy).abs() <= 20.0 * tol,
            "cy {} vs {wy}",
            cy.to_f64()
        );
        let mut h = [T::zero(); 6];
        assert_eq!(
            cs2hes(
                px, py, n, &x, &y, &f, nr, &lcell, &lnext, xmin, ymin, dx, dy,
                rmax, &rw, &a, &mut h
            ),
            0
        );
        assert!(
            (h[3].to_f64() - 4.0).abs() <= 400.0 * tol,
            "cxx {}",
            h[3].to_f64()
        );
        assert!(
            (h[4].to_f64() - 1.0).abs() <= 400.0 * tol,
            "cxy {}",
            h[4].to_f64()
        );
        assert!(h[5].to_f64().abs() <= 400.0 * tol, "cyy {}", h[5].to_f64());
    }
}

#[test]
fn shepard_reproduces_a_quadratic_in_both_kinds() {
    shepard_quadratic::<f64>(1e-7);
    shepard_quadratic::<f32>(5e-2);
}

#[test]
fn renka_support_routines_have_their_defining_properties() {
    // GIVENS: the rotation zeroes the second component.
    let (mut a, mut b, mut c, mut s) = (3.0_f64, 4.0, 0.0, 0.0);
    givens(&mut a, &mut b, &mut c, &mut s);
    assert!((a - 5.0).abs() < 1e-14 && (c * c + s * s - 1.0).abs() < 1e-14);
    // STORE2 + GETNP2: nearest-point order matches a brute-force sort.
    let n = 30;
    let (x, y) = scattered::<f64>(n);
    let nr = 3;
    let mut lcell = vec![0_i32; nr * nr];
    let mut lnext = vec![0_i32; n];
    let (mut xmin, mut ymin, mut dx, mut dy) = (0.0, 0.0, 0.0, 0.0);
    assert_eq!(
        store2(
            n, &x, &y, nr, &mut lcell, &mut lnext, &mut xmin, &mut ymin,
            &mut dx, &mut dy
        ),
        0
    );
    let (px, py) = (0.4_f64, 0.6_f64);
    let mut want: Vec<(f64, usize)> = (0..n)
        .map(|k| ((x[k] - px) * (x[k] - px) + (y[k] - py) * (y[k] - py), k + 1))
        .collect();
    want.sort_by(|a, b| a.0.total_cmp(&b.0));
    for expect in want.iter().take(5) {
        let (mut np, mut dsq) = (0, 0.0);
        getnp2(
            px, py, &x, &y, nr, &lcell, &mut lnext, xmin, ymin, dx, dy,
            &mut np, &mut dsq,
        );
        assert_eq!(np as usize, expect.1);
    }
}
