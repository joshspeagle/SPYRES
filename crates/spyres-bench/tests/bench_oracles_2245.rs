// SPDX-License-Identifier: GPL-3.0-or-later
//! Closed-form and direct-residual oracle tests for `spyres-bench` helpers
//! (`#2245`).

#![forbid(unsafe_code)]

use spyres_bench::bicub_fast::eval_bicub_prevalidated;
use spyres_bench::tridiag_fast::{
    fast_block_thomas_solve, make_block_tridiag_fixture,
};
use spyres_bench::{max_err3, max_rel_diff, nan_max};
use spyres_interp2d::{interp_mkbicub_db, BicubicBc};

#[test]
fn bicub_prevalidated_reproduces_bilinear_quadratic_and_clamps_domain() {
    // f(x, y) = x^2 + 3 x y - 2 y^2 + 1 (exact for natural/not-a-knot? Use
    // linear-in-each-axis f(x, y) = 2 + 3 x - 5 y + 7 x y, which any cubic
    // spline with exact Value/First-deriv BCs reproduces to machine precision).
    let nx = 5_usize;
    let ny = 6_usize;
    let x_grid: Vec<f64> = (0_u32..5).map(|i| -2.0 + 0.5 * f64::from(i)).collect();
    let y_grid: Vec<f64> = (0_u32..6).map(|j| 1.0 + 0.25 * f64::from(j)).collect();
    let mut f_vals = vec![0.0_f64; nx * ny];
    for (i, &x) in x_grid.iter().enumerate() {
        for (j, &y) in y_grid.iter().enumerate() {
            f_vals[i * ny + j] = 2.0 + 3.0 * x - 5.0 * y + 7.0 * x * y;
        }
    }
    let bc = BicubicBc::NotAKnot;
    let (coeffs, ilinx, iliny) = interp_mkbicub_db(
        &x_grid,
        &y_grid,
        &f_vals,
        bc,
        &[],
        bc,
        &[],
        bc,
        &[],
        bc,
        &[],
    )
    .expect("valid bilinear bicubic table");
    assert!(ilinx && iliny, "expected uniform x and y grids");

    let (xq, yq) = (-1.15_f64, 1.63_f64);
    let got = eval_bicub_prevalidated(xq, yq, &x_grid, &y_grid, &coeffs);
    let exact_f = 2.0 + 3.0 * xq - 5.0 * yq + 7.0 * xq * yq;
    let exact_fx = 3.0 + 7.0 * yq;
    let exact_fy = -5.0 + 7.0 * xq;
    let exact_fxy = 7.0;
    for (label, g, e) in [
        ("f", got[0], exact_f),
        ("df_dx", got[1], exact_fx),
        ("df_dy", got[2], exact_fy),
        ("d2f_dx2", got[3], 0.0),
        ("d2f_dy2", got[4], 0.0),
        ("d2f_dxdy", got[5], exact_fxy),
    ] {
        assert!(
            (g - e).abs() < 1.0e-11,
            "{label}: got {g:.17e}, expected {e:.17e}"
        );
    }

    // Out-of-domain queries clamp onto the table corners.
    let clamped =
        eval_bicub_prevalidated(-100.0, 100.0, &x_grid, &y_grid, &coeffs);
    let corner = eval_bicub_prevalidated(
        x_grid[0],
        y_grid[ny - 1],
        &x_grid,
        &y_grid,
        &coeffs,
    );
    for idx in 0..6 {
        assert_eq!(clamped[idx].to_bits(), corner[idx].to_bits());
    }
}

#[test]
fn fast_block_thomas_solve_satisfies_original_linear_system_residual() {
    let nvar = 5_usize;
    let nz = 12_usize;
    let blk = nvar * nvar;
    let (lblk, dblk0, ublk0, rhs0) = make_block_tridiag_fixture(nz);
    let mut dblk = dblk0.clone();
    let mut ublk = ublk0.clone();
    let mut ipiv = vec![0_usize; nz * nvar];
    let mut x = rhs0.clone();

    fast_block_thomas_solve(
        nvar,
        nz,
        &lblk,
        &mut dblk,
        &mut ublk,
        &mut ipiv,
        &mut x,
    );

    let mut max_res = 0.0_f64;
    let mut rhs_norm = 0.0_f64;
    for k in 0..nz {
        for i in 0..nvar {
            let mut ax = 0.0_f64;
            for j in 0..nvar {
                ax += dblk0[k * blk + i * nvar + j] * x[k * nvar + j];
                if k > 0 {
                    ax += lblk[k * blk + i * nvar + j] * x[(k - 1) * nvar + j];
                }
                if k + 1 < nz {
                    ax += ublk0[k * blk + i * nvar + j] * x[(k + 1) * nvar + j];
                }
            }
            let b = rhs0[k * nvar + i];
            rhs_norm = rhs_norm.max(b.abs());
            max_res = max_res.max((ax - b).abs());
        }
    }
    let rel_res = max_res / rhs_norm;
    assert!(
        rel_res < 1.0e-13,
        "block Thomas relative residual {rel_res:.3e} >= 1e-13"
    );
}

#[test]
fn bench_error_helpers_compute_exact_relative_diff_and_propagate_nan() {
    assert_eq!(max_rel_diff(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    let diff = max_rel_diff(&[10.0, -4.0], &[10.5, -4.0]);
    let expected = 0.5 / 10.5;
    assert!((diff - expected).abs() < 1.0e-15);
    assert!(max_rel_diff(&[1.0, f64::NAN], &[1.0, 1.0]).is_nan());
    assert!(max_rel_diff(&[1.0, 1.0], &[1.0, f64::INFINITY]).is_nan());

    assert_eq!(nan_max(2.0, 5.0), 5.0);
    assert!(nan_max(f64::NAN, 5.0).is_nan());
    assert!(nan_max(2.0, f64::NAN).is_nan());
    assert_eq!(max_err3(1.0e-4, 3.0e-4, 2.0e-4), 3.0e-4);
    assert!(max_err3(1.0e-4, f64::NAN, 2.0e-4).is_nan());
}
