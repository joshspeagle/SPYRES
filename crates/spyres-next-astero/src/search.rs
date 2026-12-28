// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate search wrappers (`scan_grid`, `simplex`, `newuoa`) delegating
//! optimization directly to `spyres-astero::search::{simplex, powell_grid}`
//! with zero edits to frozen crates (`#1489`).

use spyres_astero::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, AsteroSearchParam,
};
use spyres_astero::search::powell_grid::newuoa_minimize;
use spyres_num::{do_simplex, SimplexSetup};

/// Assigns `value` to the [`AsteroParamSet`] field selected by `name`,
/// returning an error on any unmapped name (matching `set_param`).
///
/// # Errors
/// Returns an error string when `name` is not a recognized parameter.
pub fn try_set_param_by_name(
    p: &mut AsteroParamSet,
    name: &str,
    value: f64,
) -> Result<(), String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "initial_mass" | "mass" => p.initial_mass = value,
        "initial_y" | "y" => p.initial_y = value,
        "initial_feh" | "feh" => p.initial_feh = value,
        "alpha" => p.alpha = value,
        "f_ov" => p.f_ov = value,
        "my_param1" | "semiconv" => p.my_param1 = value,
        "my_param2" | "thermohal" => p.my_param2 = value,
        "my_param3" | "diffusion" => p.my_param3 = value,
        other => {
            return Err(format!("invalid name in set_param '{other}'"));
        }
    }
    Ok(())
}

/// Assigns `value` to the [`AsteroParamSet`] field selected by `name`
/// (matching `spyres_astero::search::methods::set_param_slot`).
pub fn set_param_by_name(p: &mut AsteroParamSet, name: &str, value: f64) {
    let _ = try_set_param_by_name(p, name, value);
}

/// Returns varied named parameters `(name, spec)` in `param_names` order.
///
/// # Errors
/// Returns an error string when a varied parameter has `min >= max`.
pub fn active_search_params(
    ctrl: &AsteroSearchControls,
) -> Result<Vec<(String, AsteroSearchParam)>, String> {
    let (param_names, indexed_params) =
        crate::controls_ext::extract_params(ctrl);
    let mut out = Vec::new();
    for (i, raw) in param_names.iter().enumerate() {
        let name = raw.trim();
        let p = indexed_params[i];
        if !name.is_empty() && p.vary {
            if p.min >= p.max {
                return Err(format!(
                    "min_param >= max_param for '{name}' slot {}: min={}, max={}",
                    i + 1,
                    p.min,
                    p.max
                ));
            }
            out.push((name.to_owned(), p));
        }
    }
    Ok(out)
}

/// Generates Cartesian grid points in MESA `do_scan_grid` visiting order
/// (`astero/private/astero_run_support.f90:366-531`: lowest `param_name`
/// index varies fastest, `max + 1e-6` inclusive tolerance).
#[must_use]
pub fn build_scan_grid_params(
    ctrl: &AsteroSearchControls,
) -> Vec<AsteroParamSet> {
    const EPS: f64 = 1.0e-6;
    let (param_names, indexed_params) =
        crate::controls_ext::extract_params(ctrl);
    let n = param_names.len();
    if n == 0 {
        return vec![ctrl.first_params()];
    }
    let named: Vec<bool> =
        param_names.iter().map(|s| !s.trim().is_empty()).collect();
    let mut cur: Vec<f64> = (0..n)
        .map(|i| {
            let ps = indexed_params[i];
            if !named[i] {
                0.0
            } else if ps.vary {
                ps.min
            } else {
                ps.first
            }
        })
        .collect();
    let mut out = Vec::new();
    scan_grid_recurse(
        ctrl,
        &param_names,
        &indexed_params,
        &named,
        n - 1,
        &mut cur,
        &mut out,
        EPS,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn scan_grid_recurse(
    ctrl: &AsteroSearchControls,
    param_names: &[String],
    indexed_params: &[AsteroSearchParam],
    named: &[bool],
    k: usize,
    cur: &mut [f64],
    out: &mut Vec<AsteroParamSet>,
    eps: f64,
) {
    let ps = indexed_params[k];
    loop {
        if ps.vary && named[k] && cur[k] > ps.max + eps {
            break;
        }
        if k == 0 {
            let mut p = ctrl.first_params();
            for (i, name) in param_names.iter().enumerate() {
                if named[i] {
                    set_param_by_name(&mut p, name, cur[i]);
                }
            }
            out.push(p);
        } else {
            scan_grid_recurse(
                ctrl,
                param_names,
                indexed_params,
                named,
                k - 1,
                cur,
                out,
                eps,
            );
        }
        if ps.delta <= 0.0 || !ps.vary || !named[k] {
            break;
        }
        cur[k] += ps.delta;
    }
    if ps.vary {
        cur[k] = ps.min;
    }
}

fn overlay_active(
    base: AsteroParamSet,
    active: &[(String, AsteroSearchParam)],
    x: &[f64],
) -> AsteroParamSet {
    let mut p = base;
    for ((name, _), &val) in active.iter().zip(x.iter()) {
        set_param_by_name(&mut p, name, val);
    }
    p
}

/// Converts a non-negative count control to upstream's default `i32`.
fn control_i32(value: usize, name: &str) -> Result<i32, String> {
    i32::try_from(value)
        .map_err(|_| format!("{name} = {value} does not fit i32"))
}

/// Runs Nelder-Mead simplex minimization over varied parameters by delegating
/// directly to `spyres_num::do_simplex` (`mod_simplex.f90`), preserving exact
/// `simplex_itermax` and `simplex_fcn_calls_max` budgets and coefficients.
///
/// # Errors
/// Returns an error string when no parameters are varied, `simplex_itermax` is
/// zero or does not fit `i32`, `simplex_fcn_calls_max` does not fit `i32`, or
/// `do_simplex` reports an error (e.g., invalid zero ARS seed).
pub fn run_simplex_search<F>(
    ctrl: &AsteroSearchControls,
    mut eval_param: F,
) -> Result<(AsteroParamSet, f64, usize), String>
where
    F: FnMut(&AsteroParamSet) -> f64,
{
    let active = active_search_params(ctrl)?;
    if active.is_empty() {
        return Err(
            "simplex search requires at least one varied parameter".to_owned()
        );
    }
    if ctrl.simplex_itermax == 0 {
        return Err("simplex_itermax must be >= 1".to_owned());
    }
    let iter_max = control_i32(ctrl.simplex_itermax, "simplex_itermax")?;
    let fcn_calls_max =
        control_i32(ctrl.simplex_fcn_calls_max, "simplex_fcn_calls_max")?;
    let base = ctrl.first_params();
    let x0: Vec<f64> = active.iter().map(|(_, p)| p.first).collect();
    let xlo: Vec<f64> = active.iter().map(|(_, p)| p.min).collect();
    let xhi: Vec<f64> = active.iter().map(|(_, p)| p.max).collect();
    let n = x0.len();
    let setup = SimplexSetup {
        n,
        x_lower: &xlo,
        x_upper: &xhi,
        x_first: &x0,
        start_from_given_simplex_and_f: false,
        x_atol: ctrl.simplex_x_atol,
        x_rtol: ctrl.simplex_x_rtol,
        iter_max,
        fcn_calls_max,
        centroid_weight_power: ctrl.simplex_centroid_weight_power,
        enforce_bounds: ctrl.simplex_enforce_bounds,
        adaptive_random_search: ctrl.simplex_adaptive_random_search,
        alpha: ctrl.simplex_alpha,
        beta: ctrl.simplex_beta,
        gamma: ctrl.simplex_gamma,
        delta: ctrl.simplex_delta,
    };
    let mut simplex = vec![0.0_f64; n * (n + 1)];
    let mut f = vec![0.0_f64; n + 1];
    let mut x_final = vec![0.0_f64; n];
    let mut seed = ctrl.simplex_seed;
    let mut best: Option<(Vec<f64>, f64)> = None;
    let res = {
        let mut fcn = |_n: usize, x: &[f64], _op: i32, ierr: &mut i32| -> f64 {
            *ierr = 0;
            let p = overlay_active(base, &active, &x[..n]);
            let val = eval_param(&p);
            if best.as_ref().is_none_or(|(_, bf)| val < *bf) {
                best = Some((x[..n].to_vec(), val));
            }
            if val < ctrl.simplex_chi2_tol {
                *ierr = -1;
            }
            val
        };
        do_simplex(
            &setup,
            &mut x_final,
            &mut simplex,
            &mut f,
            &mut seed,
            &mut fcn,
        )
    }
    .map_err(|e| format!("do_simplex (mod_simplex.f90): {e}"))?;
    let evals = usize::try_from(res.num_fcn_calls).unwrap_or(0);
    if res.ierr == 0 {
        if let Ok(f_final) = res.f_final() {
            return Ok((
                overlay_active(base, &active, &x_final),
                f_final,
                evals,
            ));
        }
    }
    let (best_x, best_f) = best.unwrap_or((x0, f64::INFINITY));
    Ok((overlay_active(base, &active, &best_x), best_f, evals))
}

/// Runs Powell NEWUOA minimization over varied parameters by delegating to
/// `spyres_astero::search::powell_grid::newuoa_minimize`.
///
/// # Errors
/// Returns an error string when no parameters are varied or bounds are invalid.
pub fn run_newuoa_search<F>(
    ctrl: &AsteroSearchControls,
    mut eval_param: F,
) -> Result<(AsteroParamSet, f64, usize), String>
where
    F: FnMut(&AsteroParamSet) -> f64,
{
    let active = active_search_params(ctrl)?;
    if active.is_empty() {
        return Err(
            "newuoa search requires at least one varied parameter".to_owned()
        );
    }
    let base = ctrl.first_params();
    let x0: Vec<f64> = active.iter().map(|(_, p)| p.first).collect();
    let xlo: Vec<f64> = active.iter().map(|(_, p)| p.min).collect();
    let xhi: Vec<f64> = active.iter().map(|(_, p)| p.max).collect();
    let (best_x, best_f, evals) = newuoa_minimize(
        &x0,
        &xlo,
        &xhi,
        ctrl.newuoa_max_fcn_calls,
        ctrl.newuoa_rho_beg,
        ctrl.newuoa_rho_end,
        |x| {
            let p = overlay_active(base, &active, x);
            eval_param(&p)
        },
    );
    Ok((overlay_active(base, &active, &best_x), best_f, evals))
}
