// SPDX-License-Identifier: GPL-3.0-or-later
//! Closed-form and direct-residual oracle tests for `spyres-bench` helpers
//! (`#2245`).

#![forbid(unsafe_code)]

use spyres_bench::bicub_fast::eval_bicub_prevalidated;
use spyres_bench::tridiag_fast::{
    fast_block_thomas_solve, make_block_tridiag_fixture,
};
use spyres_bench::{max_err3, max_rel_diff, nan_max};
use spyres_interp2d::{interp_evbicub_db, interp_mkbicub_db, BicubicBc};

#[test]
fn bicub_prevalidated_matches_interp_evbicub_db_bits_and_clamps_domain() {
    let x_grid: Vec<f64> = (0_u32..5).map(|i| -2.0 + 0.5 * f64::from(i)).collect();
    let y_grid: Vec<f64> = (0_u32..6).map(|j| 1.0 + 0.25 * f64::from(j)).collect();
    let ny = y_grid.len();
    let mut f_vals = vec![0.0_f64; x_grid.len() * ny];
    for (i, &x) in x_grid.iter().enumerate() {
        for (j, &y) in y_grid.iter().enumerate() {
            f_vals[i * ny + j] = 2.0 + 3.0 * x - 5.0 * y + 7.0 * x * y;
        }
    }
    let bc = BicubicBc::NotAKnot;
    let (coeffs, uniform_x, uniform_y) = interp_mkbicub_db(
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
    assert!(uniform_x && uniform_y, "expected uniform x and y grids");

    // `interp_evbicub_db` intentionally reproduces MESA 26.4.1 `fvbicub_db`'s
    // implicit-REAL (`f32`) basis scalars (~2.4e-8 offset vs exact f64), so
    // verify exact bit equality against the underlying crate call it times.
    let (xq, yq) = (-1.15_f64, 1.63_f64);
    let got = eval_bicub_prevalidated(xq, yq, &x_grid, &y_grid, &coeffs);
    let ev = interp_evbicub_db(xq, yq, &x_grid, &y_grid, true, true, &coeffs)
        .expect("valid interior query");
    let expected = [ev.f, ev.df_dx, ev.df_dy, ev.d2f_dx2, ev.d2f_dy2, ev.d2f_dxdy];
    for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "component {idx}: got {g:.17e}, expected {e:.17e}"
        );
    }

    // Out-of-domain queries clamp onto the table corners.
    let clamped =
        eval_bicub_prevalidated(-100.0, 100.0, &x_grid, &y_grid, &coeffs);
    let corner_ev = interp_evbicub_db(
        x_grid[0],
        y_grid[ny - 1],
        &x_grid,
        &y_grid,
        true,
        true,
        &coeffs,
    )
    .expect("valid corner query");
    let corner = [
        corner_ev.f,
        corner_ev.df_dx,
        corner_ev.df_dy,
        corner_ev.d2f_dx2,
        corner_ev.d2f_dy2,
        corner_ev.d2f_dxdy,
    ];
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
