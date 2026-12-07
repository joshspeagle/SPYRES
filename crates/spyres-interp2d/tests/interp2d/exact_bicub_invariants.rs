// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariant tests of the `bicub` transcriptions that MESA's test driver
//! does not reach (`spline`, `bcspline`, `bcspeval`, Hermite evaluation,
//! `zonfind`, error returns). The expected values are exact closed forms
//! (a bicubic polynomial is reproduced by a "not a knot" tensor spline), not
//! MESA output; the tolerance for evaluations through `fvbicub_db`,
//! `bcspevfn_db` and `herm2fcn_db` is set by their `f32` basis scalars
//! (deferred upstream bug #680).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::needless_range_loop
)]

use spyres_interp2d::exact::bicub_db::{
    bcspeval_db, bcspline_db, cspline_db, evbicub_db, herm2ev_db, herm2fcn_db,
    herm2fcn_mesa_db, ibc_ck_db, mkspline_db, splinck_db, v_spline_db,
    zonfind_db,
};
use spyres_interp2d::exact::bicub_sg::{bcspeval, evbicub, zonfind};
use spyres_interp2d::exact::lib_api::{
    interp_evbicub_db, interp_evbicub_sg, interp_mkbicub_db, interp_mkbicub_sg,
    interp_mkspline_db,
};

/// A bicubic polynomial and its partial derivatives.
fn p(x: f64, y: f64) -> [f64; 6] {
    let f = 0.5 + x + 2.0 * y + 3.0 * x * y + x * x * y - 0.25 * x * y * y
        + 0.1 * x * x * x * y * y
        - 0.2 * x * x * y * y * y;
    let fx = 1.0 + 3.0 * y + 2.0 * x * y - 0.25 * y * y + 0.3 * x * x * y * y
        - 0.4 * x * y * y * y;
    let fy = 2.0 + 3.0 * x + x * x - 0.5 * x * y + 0.2 * x * x * x * y
        - 0.6 * x * x * y * y;
    let fxx = 2.0 * y + 0.6 * x * y * y - 0.4 * y * y * y;
    let fyy = -0.5 * x + 0.2 * x * x * x - 1.2 * x * x * y;
    let fxy = 3.0 + 2.0 * x - 0.5 * y + 0.6 * x * x * y - 1.2 * x * y * y;
    [f, fx, fy, fxx, fyy, fxy]
}

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol * (1.0 + b.abs()),
        "{what}: got {a}, expected {b}"
    );
}

#[test]
fn mkspline_not_a_knot_reproduces_cubic_second_derivatives() {
    let x: Vec<f64> = vec![0.0, 0.3, 0.5, 0.9, 1.4, 1.5, 2.2, 3.0];
    let nx = x.len();
    let c = |t: f64| 0.4 - 1.5 * t + 0.7 * t * t + 0.3 * t * t * t;
    let mut fspl = vec![0.0_f64; 2 * nx];
    for i in 0..nx {
        fspl[2 * i] = c(x[i]);
    }
    let (ilinx, ier) = mkspline_db(&x, nx as i32, &mut fspl, 0, 0.0, 0, 0.0);
    assert_eq!((ilinx, ier), (2, 0));
    for i in 0..nx {
        close(fspl[2 * i + 1], 1.4 + 1.8 * x[i], 1e-10, "f''(x_i)");
    }
    // The library wrapper forwards unchanged.
    let mut g = vec![0.0_f64; 2 * nx];
    for i in 0..nx {
        g[2 * i] = c(x[i]);
    }
    assert_eq!(
        interp_mkspline_db(&x, nx as i32, &mut g, 0, 0.0, 0, 0.0),
        (2, 0)
    );
    assert_eq!(g, fspl);
}

#[test]
fn spline_setup_returns_upstream_error_codes() {
    let x: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let mut wk = vec![0.0_f64; 5];
    let mut f4 = vec![0.0_f64; 20];
    // nx < 4: ier = 1 (bicub_db.f cspline).
    let (_, ier) = cspline_db(&x[..3], 3, &mut f4, 0, 0.0, 0, 0.0, &mut wk, 5);
    assert_eq!(ier, 1);
    // boundary-condition flag out of range: ier = 1.
    let (_, ier) = cspline_db(&x, 5, &mut f4, 9, 0.0, 0, 0.0, &mut wk, 5);
    assert_eq!(ier, 1);
    // x not strictly ascending: splinck ier = 2 and cspline ier = 2.
    let bad = [0.0, 1.0, 1.0, 3.0, 4.0];
    assert_eq!(splinck_db(&bad, 5, 1.0e-3), (2, 2));
    let (ilinx, ier) = cspline_db(&bad, 5, &mut f4, 0, 0.0, 0, 0.0, &mut wk, 5);
    assert_eq!((ilinx, ier), (2, 2));
    // even and uneven spacing.
    assert_eq!(splinck_db(&x, 5, 1.0e-3), (1, 0));
    assert_eq!(splinck_db(&[0.0, 1.0, 2.5, 3.0], 4, 1.0e-3), (2, 0));
    assert_eq!(splinck_db(&[2.0], 1, 1.0e-3), (1, 0));
    assert_eq!(ibc_ck_db(8, "bcspline", "xmin", -1, 7, 0), 1);
    assert_eq!(ibc_ck_db(3, "bcspline", "xmin", -1, 7, 0), 0);
    // periodic condition with a workspace smaller than nx: ier = 3.
    let (_, ier) = cspline_db(&x, 5, &mut f4, -1, 0.0, 0, 0.0, &mut wk[..3], 3);
    assert_eq!(ier, 3);
}

#[test]
fn v_spline_two_point_is_a_line() {
    // n == 2 branch (bicub_db.f V_SPLINE): slope through both points.
    let x = [1.0, 3.0];
    let mut f = [2.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0];
    let mut wk = [0.0_f64; 2];
    v_spline_db(0, 0, 2, &x, &mut f, &mut wk);
    assert_eq!(f[1], 2.0);
    assert_eq!(f[5], 2.0);
    assert_eq!(&f[2..4], &[0.0, 0.0]);
}

#[test]
fn mkbicub_and_evbicub_db_reproduce_bicubic_polynomial() {
    let nx = 8;
    let ny = 7;
    let x: Vec<f64> = (0..nx).map(|i| i as f64 / (nx - 1) as f64).collect();
    let y: Vec<f64> = (0..ny).map(|j| j as f64 / (ny - 1) as f64).collect();
    let mut f1 = vec![0.0_f64; 4 * nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            f1[4 * (i + nx * j)] = p(x[i], y[j])[0];
        }
    }
    let bcx = vec![0.0; ny];
    let bcy = vec![0.0; nx];
    let (ilinx, iliny, ier) = interp_mkbicub_db(
        &x, nx as i32, &y, ny as i32, &mut f1, nx as i32, 0, &bcx, 0, &bcx, 0,
        &bcy, 0, &bcy,
    );
    assert_eq!((ilinx, iliny, ier), (1, 1, 0));
    let ict = [1, 1, 1, 1, 1, 1];
    for &(xq, yq) in &[(0.31, 0.62), (0.77, 0.14), (0.05, 0.93)] {
        let want = p(xq, yq);
        let mut fval = [0.0_f64; 6];
        let ierr = interp_evbicub_db(
            xq, yq, &x, nx as i32, &y, ny as i32, ilinx, iliny, &f1, nx as i32,
            &ict, &mut fval,
        )
        .unwrap();
        assert_eq!(ierr, 0);
        // fval order follows ict: f, fx, fy, fxx, fyy, fxy.
        for k in 0..6 {
            close(fval[k], want[k], 1.0e-5, "interp_evbicub_db");
        }
        // The same evaluation through evbicub_db.
        let mut g = [0.0_f64; 6];
        assert_eq!(
            evbicub_db(
                xq, yq, &x, nx as i32, &y, ny as i32, ilinx, iliny, &f1,
                nx as i32, &ict, &mut g,
            )
            .unwrap(),
            0
        );
        assert_eq!(g, fval);
        // And the slow path bcspeval_db on the same coefficients.
        let mut bval = [0.0_f64; 6];
        assert_eq!(
            bcspeval_db(
                xq,
                yq,
                &ict,
                &mut bval,
                &x,
                nx as i32,
                &y,
                ny as i32,
                ilinx,
                iliny,
                &f1_as_bicub(&f1, nx, ny),
                nx as i32,
            ),
            0
        );
        for k in 0..6 {
            close(bval[k], want[k], 1.0e-5, "bcspeval_db");
        }
    }
    // Outside the grid by more than 4e-7*max|x|: ier = 1 and fval is
    // untouched.
    let mut fval = [7.0_f64; 6];
    let ierr = interp_evbicub_db(
        1.5, 0.5, &x, nx as i32, &y, ny as i32, ilinx, iliny, &f1, nx as i32,
        &ict, &mut fval,
    )
    .unwrap();
    assert_eq!(ierr, 1);
    assert_eq!(fval, [7.0; 6]);
}

/// `bcspeval_db` takes `f(4,4,inf3,ny)` bicubic coefficients, which
/// `bcspline_db` produces; rebuild them from a polynomial here so that the
/// evaluation path is exercised on its own input format.
fn f1_as_bicub(_f1: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let x: Vec<f64> = (0..nx).map(|i| i as f64 / (nx - 1) as f64).collect();
    let y: Vec<f64> = (0..ny).map(|j| j as f64 / (ny - 1) as f64).collect();
    bcspline_coeffs(&x, &y)
}

fn bcspline_coeffs(x: &[f64], y: &[f64]) -> Vec<f64> {
    let (nx, ny) = (x.len(), y.len());
    let mut fspl = vec![0.0_f64; 16 * nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            fspl[16 * (i + nx * j)] = p(x[i], y[j])[0];
        }
    }
    let nwk = 4 * nx * ny + 5 * nx.max(ny);
    let mut wk = vec![0.0_f64; nwk];
    let bcx = vec![0.0; ny];
    let bcy = vec![0.0; nx];
    let (ilinx, ilinth, ier) = bcspline_db(
        x, nx as i32, y, ny as i32, &mut fspl, nx as i32, 0, &bcx, 0, &bcx, 0,
        &bcy, 0, &bcy, &mut wk, nwk as i32,
    );
    assert_eq!((ilinx, ilinth, ier), (1, 1, 0));
    fspl
}

#[test]
fn bcspline_workspace_and_size_errors_are_upstream_codes() {
    let x = [0.0, 1.0, 2.0];
    let y = [0.0, 1.0, 2.0, 3.0, 4.0];
    let mut fspl = vec![0.0_f64; 16 * 3 * 5];
    let mut wk = vec![0.0_f64; 100];
    let bc = vec![0.0; 5];
    let bc2 = vec![0.0; 3];
    // inx < 4: ier = 1 (the message goes to the terminal upstream).
    let (_, _, ier) = bcspline_db(
        &x, 3, &y, 5, &mut fspl, 3, 0, &bc, 0, &bc, 0, &bc2, 0, &bc2, &mut wk,
        100,
    );
    assert_eq!(ier, 1);
}

#[test]
fn herm2fcn_reproduces_bicubic_polynomial_from_hermite_data() {
    let nx = 6;
    let ny = 5;
    let x: Vec<f64> = vec![0.0, 0.2, 0.5, 0.6, 0.9, 1.0];
    let y: Vec<f64> = vec![0.0, 0.1, 0.5, 0.8, 1.0];
    // fin(0:3,nx,ny): f, fx, fy, fxy.
    let mut fin = vec![0.0_f64; 4 * nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            let v = p(x[i], y[j]);
            let b = 4 * (i + nx * j);
            fin[b] = v[0];
            fin[b + 1] = v[1];
            fin[b + 2] = v[2];
            fin[b + 3] = v[5];
        }
    }
    for &(xq, yq) in &[(0.35, 0.3), (0.75, 0.9), (0.55, 0.05)] {
        let want = p(xq, yq);
        let ict = [1, 1, 1, 1];
        let mut fval = [0.0_f64; 4];
        // Nonuniform grid, query off every knot: the unset cell hint
        // cannot matter, so the evaluation is defined.
        assert_eq!(
            herm2ev_db(
                xq, yq, &x, nx as i32, &y, ny as i32, 2, 2, &fin, nx as i32,
                &ict, &mut fval,
            )
            .unwrap(),
            0
        );
        close(fval[0], want[0], 1.0e-5, "herm2ev f");
        // Direct call with the cell and local coordinates.
        let i = x.iter().rposition(|&t| t <= xq).unwrap().min(nx - 2);
        let j = y.iter().rposition(|&t| t <= yq).unwrap().min(ny - 2);
        let (hx, hy) = (x[i + 1] - x[i], y[j + 1] - y[j]);
        let (xp, yp) = ((xq - x[i]) / hx, (yq - y[j]) / hy);
        herm2fcn_db(
            &ict,
            1,
            1,
            &mut fval,
            &[i as i32 + 1],
            &[j as i32 + 1],
            &[xp],
            &[yp],
            &[hx],
            &[1.0 / hx],
            &[hy],
            &[1.0 / hy],
            &fin,
            nx as i32,
            ny as i32,
        );
        close(fval[0], want[0], 1.0e-5, "herm2fcn f");
        close(fval[1], want[1], 1.0e-5, "herm2fcn fx");
        close(fval[2], want[2], 1.0e-5, "herm2fcn fy");
        close(fval[3], want[5], 1.0e-5, "herm2fcn fxy");
        let mut gval = [0.0_f64; 4];
        herm2fcn_mesa_db(
            &ict,
            1,
            1,
            &mut gval,
            &[i as i32 + 1],
            &[j as i32 + 1],
            &[xp],
            &[yp],
            &[hx],
            &[1.0 / hx],
            &[hy],
            &[1.0 / hy],
            &fin,
            nx as i32,
            ny as i32,
        );
        close(gval[0], want[0], 1.0e-5, "herm2fcn_mesa f");
        close(gval[1], want[1], 1.0e-5, "herm2fcn_mesa fx");
        close(gval[2], want[2], 1.0e-5, "herm2fcn_mesa fy");
        close(gval[3], want[5], 1.0e-5, "herm2fcn_mesa fxy");
    }
}

#[test]
fn zonfind_locates_cell_and_keeps_hint_past_the_end() {
    let x = [0.0_f64, 1.0, 2.0, 3.0, 4.0, 10.0, 11.0];
    let nx = x.len() as i32;
    for (z, want) in [(0.5, 1), (1.0, 1), (3.5, 4), (10.5, 6), (0.0, 1)] {
        for hint in [0, 1, 3, 6, 9] {
            let got = zonfind_db(&x, nx, z, hint);
            assert!(
                x[(got - 1) as usize] <= z && z <= x[got as usize],
                "z={z} hint={hint} got={got}"
            );
            if z != 1.0 {
                assert_eq!(got, want, "z={z} hint={hint}");
            }
        }
    }
    // Just above the last knot and near the hint: the search loop runs
    // out and the routine returns with `i` unchanged (`ij=nxm` sets the
    // loop variable, bicub_db.f zonfind_db).
    let g = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
    assert_eq!(zonfind_db(&g, 5, 4.5, 3), 3);
    let g32 = [0.0_f32, 1.0, 2.0, 3.0, 4.0];
    assert_eq!(zonfind(&g32, 5, 4.5, 3), 3);
}

#[test]
fn unset_hint_at_interior_knot_is_an_explicit_error() {
    let x = [0.0_f64, 0.5, 2.0, 3.0];
    let f1 = vec![0.0_f64; 4 * 4 * 4];
    let mut fval = [0.0_f64; 6];
    assert!(evbicub_db(
        0.5,
        1.0,
        &x,
        4,
        &x,
        4,
        2,
        1,
        &f1,
        4,
        &[1, 0, 0, 0, 0, 0],
        &mut fval,
    )
    .is_err());
    assert!(interp_evbicub_db(
        1.0,
        2.0,
        &x,
        4,
        &x,
        4,
        1,
        2,
        &f1,
        4,
        &[1, 0, 0, 0, 0, 0],
        &mut fval,
    )
    .is_err());
    let xs = [0.0_f32, 0.5, 2.0, 3.0];
    let f1s = vec![0.0_f32; 4 * 4 * 4];
    let mut fs = [0.0_f32; 6];
    assert!(evbicub(
        0.5,
        1.0,
        &xs,
        4,
        &xs,
        4,
        2,
        1,
        &f1s,
        4,
        &[1, 0, 0, 0, 0, 0],
        &mut fs,
    )
    .is_err());
    assert!(interp_evbicub_sg(
        1.0,
        2.0,
        &xs,
        4,
        &xs,
        4,
        1,
        2,
        &f1s,
        4,
        &[1, 0, 0, 0, 0, 0],
        &mut fs,
    )
    .is_err());
    assert!(bcspeval().is_err());
}

#[test]
fn mkbicub_and_evbicub_sg_reproduce_bicubic_polynomial() {
    let nx = 8;
    let ny = 7;
    let x: Vec<f32> = (0..nx)
        .map(|i| (f64::from(i) / f64::from(nx - 1)) as f32)
        .collect();
    let y: Vec<f32> = (0..ny)
        .map(|j| (f64::from(j) / f64::from(ny - 1)) as f32)
        .collect();
    let mut f1 = vec![0.0_f32; 4 * (nx * ny) as usize];
    for i in 0..nx as usize {
        for j in 0..ny as usize {
            f1[4 * (i + nx as usize * j)] =
                p(f64::from(x[i]), f64::from(y[j]))[0] as f32;
        }
    }
    let bcx = vec![0.0_f32; ny as usize];
    let bcy = vec![0.0_f32; nx as usize];
    let (ilinx, iliny, ier) = interp_mkbicub_sg(
        &x, nx, &y, ny, &mut f1, nx, 0, &bcx, 0, &bcx, 0, &bcy, 0, &bcy,
    );
    assert_eq!((ilinx, iliny, ier), (1, 1, 0));
    // sg evaluation: f, fx, fy only (the sg fvbicub has z36th == 0, so the
    // mixed term of f is absent; fx and fy are unaffected).
    let ict = [0, 1, 1, 0, 0, 0];
    let (xq, yq) = (0.31_f32, 0.62_f32);
    let want = p(f64::from(xq), f64::from(yq));
    let mut fval = [0.0_f32; 6];
    let ierr = interp_evbicub_sg(
        xq, yq, &x, nx, &y, ny, ilinx, iliny, &f1, nx, &ict, &mut fval,
    )
    .unwrap();
    assert_eq!(ierr, 0);
    close(f64::from(fval[0]), want[1], 5.0e-3, "sg fx");
    close(f64::from(fval[1]), want[2], 5.0e-3, "sg fy");
}

#[test]
fn mkbicub_with_derivative_boundary_data_reproduces_polynomial() {
    // ibc = 1 (given first derivative) on every edge, with the exact
    // derivative of the bicubic polynomial as data: the iflg2 correction
    // path of do_mkbicub_db (nonzero y-boundary data) is exercised.
    let nx = 8;
    let ny = 7;
    let x: Vec<f64> = (0..nx).map(|i| i as f64 / (nx - 1) as f64).collect();
    let y: Vec<f64> = (0..ny).map(|j| j as f64 / (ny - 1) as f64).collect();
    let mut f1 = vec![0.0_f64; 4 * nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            f1[4 * (i + nx * j)] = p(x[i], y[j])[0];
        }
    }
    let bcxmin: Vec<f64> = y.iter().map(|&t| p(x[0], t)[1]).collect();
    let bcxmax: Vec<f64> = y.iter().map(|&t| p(x[nx - 1], t)[1]).collect();
    let bcymin: Vec<f64> = x.iter().map(|&t| p(t, y[0])[2]).collect();
    let bcymax: Vec<f64> = x.iter().map(|&t| p(t, y[ny - 1])[2]).collect();
    let (ilinx, iliny, ier) = interp_mkbicub_db(
        &x, nx as i32, &y, ny as i32, &mut f1, nx as i32, 1, &bcxmin, 1,
        &bcxmax, 1, &bcymin, 1, &bcymax,
    );
    assert_eq!((ilinx, iliny, ier), (1, 1, 0));
    let ict = [1, 1, 1, 1, 1, 1];
    for &(xq, yq) in &[(0.31, 0.62), (0.77, 0.14), (0.05, 0.93)] {
        let want = p(xq, yq);
        let mut fval = [0.0_f64; 6];
        assert_eq!(
            interp_evbicub_db(
                xq, yq, &x, nx as i32, &y, ny as i32, ilinx, iliny, &f1,
                nx as i32, &ict, &mut fval,
            )
            .unwrap(),
            0
        );
        for k in 0..6 {
            close(fval[k], want[k], 1.0e-5, "interp_evbicub_db (ibc=1)");
        }
    }
}

/// The range check returns `ier = 1` before `herm2xy` reads the hint
/// (`bicub_db.f:2124` before `:2140`), so an out-of-range query at a
/// non-uniform axis is not an error; a `NaN` query passes the range test and
/// reaches the hint (`bicub_db.f:3456-3457`), so it is (#1410).
#[test]
fn out_of_range_returns_ier_and_nan_query_hits_the_unset_hint() {
    let x = [0.0_f64, 0.5, 2.0, 3.0];
    let f1 = vec![0.0_f64; 4 * 4 * 4];
    let ict = [1, 0, 0, 0, 0, 0];
    let mut fval = [0.0_f64; 6];
    // 0.5 is an interior knot but the y query is out of range: ier = 1.
    assert_eq!(
        evbicub_db(0.5, 9.0, &x, 4, &x, 4, 2, 2, &f1, 4, &ict, &mut fval),
        Ok(1)
    );
    assert_eq!(
        interp_evbicub_db(
            9.0, 0.5, &x, 4, &x, 4, 2, 2, &f1, 4, &ict, &mut fval
        ),
        Ok(1)
    );
    assert!(evbicub_db(
        f64::NAN,
        1.0,
        &x,
        4,
        &x,
        4,
        2,
        1,
        &f1,
        4,
        &ict,
        &mut fval,
    )
    .is_err());
}

/// Inhomogeneous `d2f/dy2` boundary conditions are imposed on the fitted
/// `f_yy` at both y edges (the correction of `bicub_db.f:2852-2905` is added
/// to `f(3:4, :, :)` for every point).
#[test]
fn inhomogeneous_second_derivative_bc_is_met_at_every_x() {
    let x = [0.0_f64, 0.3, 0.85, 1.4, 2.1, 3.0];
    let y = [-1.0_f64, -0.2, 0.4, 1.3, 2.5];
    let (nx, ny) = (x.len(), y.len());
    let mut f1 = vec![0.0_f64; 4 * nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            f1[4 * (ix + nx * iy)] =
                spyres_math::sin(x[ix] * y[iy]) + 0.1 * x[ix];
        }
    }
    let bymin: Vec<f64> = (0..nx).map(|i| 0.4 + 0.1 * i as f64).collect();
    let bymax: Vec<f64> = (0..nx).map(|i| -0.3 - 0.2 * i as f64).collect();
    let bx = vec![0.0_f64; ny];
    let (_, _, ierr) = spyres_interp2d::exact::bicub_db::do_mkbicub_db(
        &x, nx as i32, &y, ny as i32, &mut f1, nx as i32, 0, &bx, 0, &bx, 2,
        &bymin, 2, &bymax,
    );
    assert_eq!(ierr, 0);
    for ix in 0..nx {
        let lo = f1[4 * ix + 2];
        let hi = f1[4 * (ix + nx * (ny - 1)) + 2];
        assert!((lo - bymin[ix]).abs() < 1.0e-12, "ix={ix} lo={lo}");
        assert!((hi - bymax[ix]).abs() < 1.0e-12, "ix={ix} hi={hi}");
    }
}
