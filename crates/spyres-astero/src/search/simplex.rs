// SPDX-License-Identifier: GPL-3.0-or-later
//! Nelder-Mead simplex optimization driver (`spyres_num::nm_simplex`,
//! `num/private/mod_simplex.f90:30-384`,
//! `astero/private/astero_run_support.f90:710-980`).

use spyres_num::{
    nm_simplex_with_op, r8_uniform_01, NumError, SimplexConfig, SimplexOp,
};
use spyres_star::StarError;

/// Minimizes a scalar objective `eval_fn(x)` over bounded parameter space
/// `x_lower <= x <= x_upper` using `spyres_num::nm_simplex`
/// (`mod_simplex.f90:30-384`, `astero_run_support.f90:710-808`).
///
/// Returns `(x_best, f_best, num_evaluations)`.
#[allow(clippy::too_many_arguments)]
pub fn nelder_mead_minimize<F>(
    x_first: &[f64],
    x_lower: &[f64],
    x_upper: &[f64],
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
    eval_fn: F,
) -> (Vec<f64>, f64, usize)
where
    F: FnMut(&[f64]) -> f64,
{
    simplex_minimize_with_options(
        x_first,
        x_lower,
        x_upper,
        max_evals,
        x_atol,
        x_rtol,
        chi2_tol,
        centroid_weight_power,
        true,
        false,
        107_461_921,
        eval_fn,
    )
}

/// Full-featured Nelder-Mead wrapper around `spyres_num::nm_simplex`
/// supporting `simplex_enforce_bounds`, `simplex_adaptive_random_search`, and `simplex_seed`.
#[allow(clippy::too_many_arguments)]
pub fn simplex_minimize_with_options<F>(
    x_first: &[f64],
    x_lower: &[f64],
    x_upper: &[f64],
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    seed: i32,
    mut eval_fn: F,
) -> (Vec<f64>, f64, usize)
where
    F: FnMut(&[f64]) -> f64,
{
    try_simplex_minimize_with_options(
        x_first,
        x_lower,
        x_upper,
        max_evals,
        x_atol,
        x_rtol,
        chi2_tol,
        centroid_weight_power,
        enforce_bounds,
        adaptive_random_search,
        seed,
        |x| Ok(eval_fn(x)),
    )
    .unwrap_or_else(|e| panic!("simplex_minimize_with_options failed: {e}"))
}

/// Fallible Nelder-Mead minimization propagating objective or optimizer errors.
#[allow(clippy::too_many_arguments)]
pub fn try_simplex_minimize_with_options<F>(
    x_first: &[f64],
    x_lower: &[f64],
    x_upper: &[f64],
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    seed: i32,
    eval_fn: F,
) -> Result<(Vec<f64>, f64, usize), StarError>
where
    F: FnMut(&[f64]) -> Result<f64, StarError>,
{
    try_simplex_minimize_with_budget(
        x_first,
        x_lower,
        x_upper,
        max_evals,
        max_evals,
        x_atol,
        x_rtol,
        chi2_tol,
        centroid_weight_power,
        enforce_bounds,
        adaptive_random_search,
        seed,
        eval_fn,
    )
}

/// Fallible Nelder-Mead minimization with explicit `max_iters` and `max_evals`
/// matching `NM_simplex` (`num/private/mod_simplex.f90:30-257`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_simplex_minimize_with_budget<F>(
    x_first: &[f64],
    x_lower: &[f64],
    x_upper: &[f64],
    max_iters: usize,
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    seed: i32,
    eval_fn: F,
) -> Result<(Vec<f64>, f64, usize), StarError>
where
    F: FnMut(&[f64]) -> Result<f64, StarError>,
{
    try_simplex_minimize_with_config(
        x_first,
        x_lower,
        x_upper,
        max_iters,
        max_evals,
        x_atol,
        x_rtol,
        chi2_tol,
        centroid_weight_power,
        enforce_bounds,
        adaptive_random_search,
        seed,
        1.0,
        2.0,
        0.5,
        0.5,
        None,
        eval_fn,
    )
}

/// Full Nelder-Mead minimization supporting upstream `simplex_alpha/beta/gamma/delta`
/// and warm-starting from an existing `(simplex, f)` (`restart_simplex_from_file`,
/// `astero/private/astero_run_support.f90:858-980`, `num/private/mod_simplex.f90:30-384`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_simplex_minimize_with_config<F>(
    x_first: &[f64],
    x_lower: &[f64],
    x_upper: &[f64],
    max_iters: usize,
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    seed: i32,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    initial_simplex: Option<(Vec<Vec<f64>>, Vec<f64>)>,
    mut eval_fn: F,
) -> Result<(Vec<f64>, f64, usize), StarError>
where
    F: FnMut(&[f64]) -> Result<f64, StarError>,
{
    try_simplex_minimize_with_config_and_op(
        x_first,
        x_lower,
        x_upper,
        max_iters,
        max_evals,
        x_atol,
        x_rtol,
        chi2_tol,
        centroid_weight_power,
        enforce_bounds,
        adaptive_random_search,
        seed,
        alpha,
        beta,
        gamma,
        delta,
        initial_simplex,
        |x, _| eval_fn(x),
    )
}

/// Full Nelder-Mead minimization forwarding the upstream `SimplexOp`
/// operation code (`num/public/num_def.f90:38-44`, `mod_simplex.f90:221-378`)
/// and supporting warm-starts (`astero_run_support.f90:710-980`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_simplex_minimize_with_config_and_op<F>(
    x_first: &[f64],
    x_lower: &[f64],
    x_upper: &[f64],
    max_iters: usize,
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    seed: i32,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    initial_simplex: Option<(Vec<Vec<f64>>, Vec<f64>)>,
    mut eval_fn: F,
) -> Result<(Vec<f64>, f64, usize), StarError>
where
    F: FnMut(&[f64], SimplexOp) -> Result<f64, StarError>,
{
    let n = x_first.len().min(x_lower.len()).min(x_upper.len());
    if n == 0 || max_evals == 0 {
        return Ok((Vec::new(), 0.0, 0));
    }
    if let Some((simplex_in, f_in)) = initial_simplex {
        return run_simplex_from_initial_with_op(
            n,
            &x_lower[..n],
            &x_upper[..n],
            simplex_in,
            f_in,
            max_iters,
            max_evals,
            x_atol,
            x_rtol,
            chi2_tol,
            centroid_weight_power,
            enforce_bounds,
            adaptive_random_search,
            seed,
            alpha,
            beta,
            gamma,
            delta,
            eval_fn,
        );
    }
    let cfg = SimplexConfig {
        max_iters,
        max_evals,
        x_tol: x_rtol.max(x_atol),
        f_tol: chi2_tol,
        alpha,
        beta,
        gamma,
        delta,
        enforce_bounds,
        adaptive_random_search,
        seed,
        centroid_weight_power,
    };
    // Upstream `num/private/mod_simplex.f90:218-236` sets `simplex(:, n+1) = x_first`
    // directly without clamping; `nm_simplex_with_op` enforces `[x_lower, x_upper]`
    // via `1e99` penalty when `enforce_bounds == true`.
    let x_init = x_first[..n].to_vec();
    let mut best_x = x_init.clone();
    let mut best_f = f64::INFINITY;
    let mut evals = 0usize;
    let mut cb_err: Option<StarError> = None;
    let res = nm_simplex_with_op(
        n,
        &x_lower[..n],
        &x_upper[..n],
        &x_init,
        &cfg,
        |x_try, op| {
            let x_eval = &x_try[..n];
            let f = match eval_fn(x_eval, op) {
                Ok(v) => v,
                Err(e) => {
                    cb_err = Some(e);
                    return Err(NumError::ConvergenceFailed(
                        "simplex callback error",
                    ));
                }
            };
            evals += 1;
            if f < best_f {
                best_f = f;
                best_x = x_eval.to_vec();
            }
            if f < chi2_tol {
                return Err(NumError::ConvergenceFailed(
                    "chi2 < simplex_chi2_tol",
                ));
            }
            Ok(f)
        },
    );
    if let Some(err) = cb_err {
        return Err(err);
    }
    match res {
        Ok(r) => {
            if r.f_min < best_f {
                best_f = r.f_min;
                best_x = r.x_min;
            }
        }
        Err(NumError::ConvergenceFailed(_)) => {}
        Err(other) => {
            return Err(StarError::ConvergenceFailure(format!(
                "nm_simplex failed: {other}"
            )));
        }
    }
    Ok((best_x, best_f, evals))
}

#[allow(clippy::too_many_arguments)]
fn run_simplex_from_initial_with_op<F>(
    n: usize,
    x_lower: &[f64],
    x_upper: &[f64],
    mut simplex: Vec<Vec<f64>>,
    mut f: Vec<f64>,
    max_iters: usize,
    max_evals: usize,
    x_atol: f64,
    x_rtol: f64,
    chi2_tol: f64,
    centroid_weight_power: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    mut seed: i32,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    mut eval_fn: F,
) -> Result<(Vec<f64>, f64, usize), StarError>
where
    F: FnMut(&[f64], SimplexOp) -> Result<f64, StarError>,
{
    if simplex.len() != n + 1 || f.len() != n + 1 {
        return Err(StarError::InvalidInput(format!(
            "simplex restart requires n+1={} vertices, got {} and {}",
            n + 1,
            simplex.len(),
            f.len()
        )));
    }
    let mut num_evals = 0usize;
    let mut num_iters = 0usize;
    let mut l_best = 0usize;
    for j in 1..=n {
        if f[j] < f[l_best] {
            l_best = j;
        }
    }
    let mut best_x = simplex[l_best][..n].to_vec();
    let mut best_f = f[l_best];

    let mut eval_pt = |pt: &[f64],
                       op: SimplexOp,
                       evals: &mut usize|
     -> Result<f64, StarError> {
        let probe = if enforce_bounds {
            for j in 0..n {
                if pt[j] < x_lower[j] || pt[j] > x_upper[j] {
                    return Ok(1.0e99);
                }
            }
            &pt[..n]
        } else {
            &pt[..n]
        };
        *evals += 1;
        let val = eval_fn(probe, op)?;
        if val < best_f {
            best_f = val;
            best_x = probe.to_vec();
        }
        Ok(val)
    };

    loop {
        num_iters += 1;
        let (mut h, mut l) = (0usize, 0usize);
        for j in 1..=n {
            if f[j] > f[h] {
                h = j;
            }
            if f[j] < f[l] {
                l = j;
            }
        }
        let mut s = None;
        for j in 0..=n {
            if j == h {
                continue;
            }
            if s.is_none_or(|si| f[j] > f[si]) {
                s = Some(j);
            }
        }
        let s = s.unwrap_or(l);
        if f[l] < chi2_tol {
            best_f = f[l];
            best_x = simplex[l][..n].to_vec();
            break;
        }
        let mut term_val_x = 0.0_f64;
        for j in 0..=n {
            if j == l {
                continue;
            }
            for i in 0..n {
                let denom = x_atol
                    + x_rtol * simplex[j][i].abs().max(simplex[l][i].abs());
                if denom > 0.0 {
                    let t = (simplex[j][i] - simplex[l][i]).abs() / denom;
                    if t > term_val_x {
                        term_val_x = t;
                    }
                }
            }
        }
        if term_val_x <= 1.0 || num_iters > max_iters || num_evals >= max_evals
        {
            best_f = f[l];
            best_x = simplex[l][..n].to_vec();
            break;
        }
        let mut c = vec![0.0_f64; n];
        let mut sum_weight = 0.0_f64;
        for j in 0..=n {
            if j == h {
                continue;
            }
            let w = if centroid_weight_power == 0.0 {
                1.0
            } else {
                let inv = 1.0 / f[j].max(1.0e-30);
                if (centroid_weight_power - 1.0).abs() <= 1.0e-15 {
                    inv
                } else {
                    spyres_math::pow(inv, centroid_weight_power)
                }
            };
            for i in 0..n {
                c[i] += simplex[j][i] * w;
            }
            sum_weight += w;
        }
        for ci in &mut c {
            *ci /= sum_weight;
        }
        let x_reflect: Vec<f64> = (0..n)
            .map(|i| c[i] + alpha * (c[i] - simplex[h][i]))
            .collect();
        let f_reflect =
            eval_pt(&x_reflect, SimplexOp::Reflect, &mut num_evals)?;
        if f_reflect < f[s] {
            simplex[h].clone_from(&x_reflect);
            f[h] = f_reflect;
            if f_reflect < f[l] && num_evals < max_evals {
                let x_expand: Vec<f64> = (0..n)
                    .map(|i| c[i] + beta * (x_reflect[i] - c[i]))
                    .collect();
                let f_expand =
                    eval_pt(&x_expand, SimplexOp::Expand, &mut num_evals)?;
                if f_expand < f[l] {
                    simplex[h] = x_expand;
                    f[h] = f_expand;
                }
            }
        } else {
            let outside = f_reflect < f[h];
            let x_contract: Vec<f64> = if outside {
                (0..n)
                    .map(|i| c[i] + gamma * (x_reflect[i] - c[i]))
                    .collect()
            } else {
                (0..n)
                    .map(|i| c[i] + gamma * (simplex[h][i] - c[i]))
                    .collect()
            };
            let con_op = if outside {
                SimplexOp::Outside
            } else {
                SimplexOp::Inside
            };
            let f_contract = eval_pt(&x_contract, con_op, &mut num_evals)?;
            if f_contract < f[h].min(f_reflect) {
                simplex[h] = x_contract;
                f[h] = f_contract;
            } else if adaptive_random_search {
                let mut x_ars = vec![0.0_f64; n];
                for i in 0..n {
                    // Zero seed: upstream `r8_uniform_01` stops (#660).
                    let u = r8_uniform_01(&mut seed).map_err(|e| {
                        StarError::InvalidInput(format!("simplex_seed: {e}"))
                    })?;
                    x_ars[i] = x_lower[i] + u * (x_upper[i] - x_lower[i]);
                }
                let f_ars = eval_pt(&x_ars, SimplexOp::Random, &mut num_evals)?;
                if f_ars <= f[h] {
                    simplex[h] = x_ars;
                    f[h] = f_ars;
                }
            } else {
                for j in 0..=n {
                    if j == l || num_evals >= max_evals {
                        continue;
                    }
                    for i in 0..n {
                        simplex[j][i] = simplex[l][i]
                            + delta * (simplex[j][i] - simplex[l][i]);
                    }
                    f[j] = eval_pt(
                        &simplex[j],
                        SimplexOp::Shrink,
                        &mut num_evals,
                    )?;
                }
            }
        }
    }
    Ok((best_x, best_f, num_evals))
}
