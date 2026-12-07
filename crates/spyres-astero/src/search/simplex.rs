// SPDX-License-Identifier: GPL-3.0-or-later
//! Nelder-Mead simplex optimization driver (`spyres_num::do_simplex`,
//! `num/private/mod_simplex.f90:30-384`,
//! `astero/private/astero_run_support.f90:710-980`).

use spyres_num::{do_simplex, SimplexOp, SimplexSetup};
use spyres_star::StarError;

/// Minimizes a scalar objective `eval_fn(x)` over bounded parameter space
/// `x_lower <= x <= x_upper` using `spyres_num::do_simplex`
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

/// Full-featured Nelder-Mead wrapper around `spyres_num::do_simplex`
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

/// Converts a count control to upstream's default `integer`.
fn control_i32(value: usize, name: &str) -> Result<i32, StarError> {
    i32::try_from(value).map_err(|_| {
        StarError::InvalidInput(format!(
            "{name} = {value} does not fit upstream's default integer"
        ))
    })
}

/// Full Nelder-Mead minimization over `spyres_num::do_simplex` (upstream
/// `num/private/mod_simplex.f90`), driven as `do_simplex` of
/// `astero/private/astero_run_support.f90:810-905` drives it, with
/// `eval_fn` playing the part of `simplex_f` (`:710-766`).
///
/// `eval_fn` returns the objective for a trial point and the upstream
/// operation code (`num/public/num_def.f90:38-44`). A value below
/// `chi2_tol` sets `ierr = -1`, which stops the search
/// (`astero_run_support.f90:760-764`). An error from `eval_fn` that stands
/// for a failed star run (`eval1` returning `ierr /= 0` from `run1_star`:
/// microphysics, solver-convergence and step failures) is handled as
/// `simplex_f` handles it (`:741-747`): `ierr` stays `0`, the value `1d99` is
/// returned and the search continues. Any other error (invalid input, I/O,
/// termination) has no upstream counterpart (upstream stops with
/// `mesa_error` on its save failures): the search is wound down without
/// further evaluations and the error is returned.
///
/// Returns `(x, f, num_fcn_calls)`. On a normal exit these are upstream's
/// `x_final` and `f_final`. Upstream leaves both unset when `ierr /= 0`
/// (a `chi2_tol` stop or a failed initial simplex); then the best point
/// seen by `eval_fn` is returned instead, which only serves the callers
/// that read a result and does not touch the search.
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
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
    let n = x_first.len();
    if x_lower.len() < n || x_upper.len() < n {
        return Err(StarError::InvalidInput(format!(
            "simplex bounds must have {n} entries, got {} and {}",
            x_lower.len(),
            x_upper.len()
        )));
    }
    let mut simplex = vec![0.0_f64; n * (n + 1)];
    let mut f = vec![0.0_f64; n + 1];
    if let Some((vertices, f_in)) = &initial_simplex {
        if vertices.len() != n + 1
            || f_in.len() != n + 1
            || vertices.iter().any(|v| v.len() < n)
        {
            return Err(StarError::InvalidInput(format!(
                "simplex restart requires n+1={} vertices of {n} values, \
                 got {} and {}",
                n + 1,
                vertices.len(),
                f_in.len()
            )));
        }
        for (j, v) in vertices.iter().enumerate() {
            simplex[j * n..(j + 1) * n].copy_from_slice(&v[..n]);
        }
        f.copy_from_slice(f_in);
    }
    let setup = SimplexSetup {
        n,
        x_lower: &x_lower[..n],
        x_upper: &x_upper[..n],
        x_first,
        start_from_given_simplex_and_f: initial_simplex.is_some(),
        x_atol,
        x_rtol,
        iter_max: control_i32(max_iters, "simplex_itermax")?,
        fcn_calls_max: control_i32(max_evals, "simplex_fcn_calls_max")?,
        centroid_weight_power,
        enforce_bounds,
        adaptive_random_search,
        alpha,
        beta,
        gamma,
        delta,
    };
    let mut cb_err: Option<StarError> = None;
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut seed = seed;
    let mut x_final = vec![0.0_f64; n];
    let res = {
        let mut fcn = |_n: usize, x: &[f64], op: i32, ierr: &mut i32| -> f64 {
            *ierr = 0;
            if cb_err.is_some() {
                *ierr = -1;
                return 1.0e99;
            }
            let Some(op) = SimplexOp::from_code(op) else {
                cb_err = Some(StarError::InvalidInput(format!(
                    "unknown simplex operation code {op}"
                )));
                *ierr = -1;
                return 1.0e99;
            };
            match eval_fn(&x[..n], op) {
                Err(
                    StarError::MicrophysicsError(_)
                    | StarError::ConvergenceFailure(_)
                    | StarError::StepFailure(_),
                ) => {
                    // `simplex_f`, `astero_run_support.f90:741-747`:
                    // 'got ierr from eval1 in astero -- try again'.
                    1.0e99
                }
                Err(e) => {
                    cb_err = Some(e);
                    *ierr = -1;
                    1.0e99
                }
                Ok(val) => {
                    if best.as_ref().is_none_or(|(_, bf)| val < *bf) {
                        best = Some((x[..n].to_vec(), val));
                    }
                    // `simplex_f` (`astero_run_support.f90:760-764`).
                    if val < chi2_tol {
                        *ierr = -1;
                    }
                    val
                }
            }
        };
        do_simplex(
            &setup,
            &mut x_final,
            &mut simplex,
            &mut f,
            &mut seed,
            &mut fcn,
        )
    };
    if let Some(e) = cb_err {
        return Err(e);
    }
    let res = res.map_err(|e| {
        StarError::InvalidInput(format!("do_simplex (mod_simplex.f90): {e}"))
    })?;
    let evals = usize::try_from(res.num_fcn_calls).unwrap_or(0);
    if res.ierr == 0 {
        if let Ok(f_final) = res.f_final() {
            return Ok((x_final, f_final, evals));
        }
    }
    let (bx, bf) = best.unwrap_or_else(|| (x_first.to_vec(), f64::INFINITY));
    Ok((bx, bf, evals))
}
