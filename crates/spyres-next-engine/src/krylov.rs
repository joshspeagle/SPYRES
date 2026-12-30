// SPDX-License-Identifier: GPL-3.0-or-later
//! GMRES for a Newton correction whose Jacobian is the block tridiagonal
//! matrix `T` plus a part `E` known only as a product with a vector
//! ([`crate::newton::NonlinearSystem::jacobian_rest`]).

use crate::error::SolveError;

/// Target for the residual of the scaled, preconditioned system, relative
/// to its right-hand side.
pub const REST_TOL: f64 = 1e-8;

/// Most products with `E` in one linear solve.
pub const REST_MAX_PRODUCTS: usize = 40;

/// Solves `(I + K) x = b` by GMRES without restarts, in the norm of the
/// unknowns times `scale`. On entry `x` holds `b`. `product(v)` replaces
/// `v` by `K v`. Returns the number of products.
///
/// # Errors
///
/// What `product` returns; [`SolveError::NotConverged`] of Newton iteration
/// `iteration` when [`REST_MAX_PRODUCTS`] products do not reach
/// [`REST_TOL`], or on a non-finite value. The unfinished correction is
/// never handed on: `x` then holds `b`.
pub fn gmres(
    x: &mut [f64],
    scale: &[f64],
    iteration: u32,
    mut product: impl FnMut(&mut [f64]) -> Result<(), SolveError>,
) -> Result<usize, SolveError> {
    let dot =
        |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
    let rhs: Vec<f64> = x.iter().zip(scale).map(|(val, s)| val * s).collect();
    let beta = dot(&rhs, &rhs).sqrt();
    if beta == 0.0 {
        return Ok(0);
    }
    let mut basis =
        vec![rhs.iter().map(|val| val / beta).collect::<Vec<f64>>()];
    // Columns of the Hessenberg matrix after the rotations `turns`.
    let mut upper: Vec<Vec<f64>> = Vec::new();
    let mut turns: Vec<(f64, f64)> = Vec::new();
    let mut g_rot = vec![beta];
    let mut rel = f64::NAN;
    while upper.len() < REST_MAX_PRODUCTS {
        let col = upper.len();
        let mut arnoldi: Vec<f64> =
            basis[col].iter().zip(scale).map(|(a, s)| a / s).collect();
        product(&mut arnoldi)?;
        for ((entry, s), q) in arnoldi.iter_mut().zip(scale).zip(&basis[col]) {
            *entry = q + *entry * s;
        }
        let mut hess = Vec::with_capacity(col + 1);
        for q in &basis {
            let proj = dot(q, &arnoldi);
            for (entry, q_val) in arnoldi.iter_mut().zip(q) {
                *entry -= proj * q_val;
            }
            hess.push(proj);
        }
        let norm = dot(&arnoldi, &arnoldi).sqrt();
        let mut below = norm;
        for (i, (cos, sin)) in turns.iter().enumerate() {
            let next = hess[i + 1];
            (hess[i], hess[i + 1]) =
                (cos * hess[i] + sin * next, cos * next - sin * hess[i]);
        }
        let hyp = (hess[col] * hess[col] + below * below).sqrt();
        let (cos, sin) = (hess[col] / hyp, below / hyp);
        hess[col] = hyp;
        below = -sin * g_rot[col];
        g_rot[col] *= cos;
        g_rot.push(below);
        turns.push((cos, sin));
        upper.push(hess);
        rel = below.abs() / beta;
        if !rel.is_finite() || rel <= REST_TOL {
            break;
        }
        basis.push(arnoldi.iter().map(|val| val / norm).collect());
    }
    let used = upper.len();
    if rel.is_nan() || rel > REST_TOL {
        return Err(SolveError::NotConverged {
            iterations: iteration,
            detail: Some(format!(
                "GMRES residual {rel:.2e} above {REST_TOL:.0e} after {used} \
                 products"
            )),
        });
    }
    let mut coeff = vec![0.0; used];
    for i in (0..used).rev() {
        let sum: f64 = (i + 1..used).map(|j| upper[j][i] * coeff[j]).sum();
        coeff[i] = (g_rot[i] - sum) / upper[i][i];
    }
    for (row, val) in x.iter_mut().enumerate() {
        let sum: f64 = coeff.iter().zip(&basis).map(|(c, q)| c * q[row]).sum();
        *val = sum / scale[row];
    }
    Ok(used)
}

#[cfg(test)]
mod tests {
    use super::{gmres, REST_MAX_PRODUCTS};
    use crate::error::SolveError;

    #[test]
    fn a_rank_one_rest_gives_the_exact_solution_in_two_products() {
        // (I + u v^T) x = b has x = b - u (v.b) / (1 + v.u).
        let n = 50;
        let u: Vec<f64> = (0..n).map(|i| 1.0 + f64::from(i)).collect();
        let v: Vec<f64> = (0..n).map(|i| 0.3 / (1.0 + f64::from(i))).collect();
        let b: Vec<f64> = (0..n).map(|i| (f64::from(i)).sin()).collect();
        let scale: Vec<f64> = (0..n).map(|i| 10f64.powi(i % 5)).collect();
        let dot = |a: &[f64], b: &[f64]| {
            a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>()
        };
        let f = dot(&v, &b) / (1.0 + dot(&v, &u));
        let mut x = b.clone();
        let used = gmres(&mut x, &scale, 1, |w| {
            let c = dot(&v, w);
            for (w, u) in w.iter_mut().zip(&u) {
                *w = c * u;
            }
            Ok(())
        })
        .expect("converges");
        assert!(used <= 2, "{used}");
        for i in 0..x.len() {
            assert!((x[i] - (b[i] - u[i] * f)).abs() < 1e-10, "{i}");
        }
    }

    #[test]
    fn a_solve_that_does_not_reach_the_tolerance_is_an_error() {
        // I + K is a cyclic shift: the residual stays 1 for n - 1 products.
        let n = REST_MAX_PRODUCTS + 5;
        let mut x = vec![0.0; n];
        x[0] = 1.0;
        let b = x.clone();
        let e = gmres(&mut x, &vec![1.0; n], 7, |w| {
            let old = w.to_vec();
            for i in 0..n {
                w[i] = old[(i + n - 1) % n] - old[i];
            }
            Ok(())
        })
        .expect_err("stagnates");
        assert!(e.is_recoverable());
        assert!(matches!(
            e,
            SolveError::NotConverged {
                iterations: 7,
                detail: Some(_)
            }
        ));
        assert_eq!(x, b);
    }

    #[test]
    fn a_non_finite_product_is_an_error() {
        let mut x = vec![1.0; 4];
        let e = gmres(&mut x, &[1.0; 4], 1, |w| {
            w.fill(f64::NAN);
            Ok(())
        });
        assert!(e.is_err());
    }
}
