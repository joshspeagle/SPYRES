// SPDX-License-Identifier: GPL-3.0-or-later
//! Optimization drivers (`scan_grid`, `simplex`, `newuoa`, `bobyqa`)
//! (`astero/private/astero_run_support.f90:366-982`).

use spyres_num::SimplexOp;
use spyres_star::StarError;

use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, AsteroSearchParam,
};
use crate::search::best_report::param_slot_value;
use crate::search::powell_grid::{
    try_bobyqa_mesa_unit_bounds, try_newuoa_minimize,
};
use crate::search::run_support_unwired::simplex_inverse;
use crate::search::simplex::try_simplex_minimize_with_config_and_op;

/// Grid points of `do_scan_grid` in upstream's visiting order
/// (`astero/private/astero_run_support.f90:366-531`).
///
/// `do_param(max_parameters)` recurses down to parameter 1, so the parameter
/// with the lowest `param_name` index varies fastest. A varied parameter
/// starts at `min_param` and steps by repeated addition of `delta_param`
/// while it is not above `max_param + 1d-6`; a fixed or unnamed one stays at
/// `first_param` for a single pass (`set_starting_values`, `do_param`).
pub(crate) fn build_scan_grid_params(
    ctrl: &AsteroSearchControls,
) -> Vec<AsteroParamSet> {
    const EPS: f64 = 1.0e-6; // `astero_run_support.f90:374`
    let n = ctrl.param_names.len();
    let named: Vec<bool> = ctrl
        .param_names
        .iter()
        .map(|s| !s.trim().is_empty())
        .collect();
    let mut param: Vec<f64> = (0..n)
        .map(|i| {
            let ps = ctrl.indexed_params[i];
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
    scan_grid_do_param(ctrl, &named, n - 1, &mut param, &mut out, EPS);
    out
}

/// `recursive subroutine do_param(k, ierr)` with a 0-based `k`.
fn scan_grid_do_param(
    ctrl: &AsteroSearchControls,
    named: &[bool],
    k: usize,
    param: &mut [f64],
    out: &mut Vec<AsteroParamSet>,
    eps: f64,
) {
    let ps = ctrl.indexed_params[k];
    loop {
        if ps.vary && named[k] && param[k] > ps.max + eps {
            break;
        }
        if k == 0 {
            // `do1_grid`: evaluate this grid point.
            let mut p = ctrl.first_params();
            for (i, name) in ctrl.param_names.iter().enumerate() {
                if named[i] {
                    set_param_slot(&mut p, name.trim(), param[i]);
                }
            }
            out.push(p);
        } else {
            scan_grid_do_param(ctrl, named, k - 1, param, out, eps);
        }
        if ps.delta <= 0.0 || !ps.vary || !named[k] {
            break;
        }
        param[k] += ps.delta;
    }
    if ps.vary {
        param[k] = ps.min;
    }
}

/// Stores `value` in the [`AsteroParamSet`] slot that `param_name` selects
/// (the names accepted by the `&astero_search_controls` parser).
pub(crate) fn set_param_slot(p: &mut AsteroParamSet, name: &str, value: f64) {
    match name.to_ascii_lowercase().as_str() {
        "initial_mass" | "mass" => p.initial_mass = value,
        "initial_y" | "y" => p.initial_y = value,
        "initial_feh" | "feh" => p.initial_feh = value,
        "alpha" => p.alpha = value,
        "f_ov" => p.f_ov = value,
        "my_param1" | "semiconv" => p.my_param1 = value,
        "my_param2" | "thermohal" => p.my_param2 = value,
        "my_param3" | "diffusion" => p.my_param3 = value,
        // The parser rejects every other name.
        _ => {}
    }
}

pub(crate) fn checked_active_search_params(
    ctrl: &AsteroSearchControls,
) -> Result<Vec<(usize, String, AsteroSearchParam)>, StarError> {
    let mut out = Vec::new();
    for (i, raw) in ctrl.param_names.iter().enumerate() {
        let name = raw.trim();
        let p = ctrl.indexed_params[i];
        if !name.is_empty() && p.vary {
            if p.min >= p.max {
                return Err(StarError::InvalidInput(format!(
                    "min_param >= max_param for '{}' slot {}: min={}, max={} \
                     (astero/private/astero_run_support.f90:658-662,834-838)",
                    name,
                    i + 1,
                    p.min,
                    p.max
                )));
            }
            out.push((i, String::from(name), p));
        }
    }
    Ok(out)
}

fn apply_varied_slice(
    ctrl: &AsteroSearchControls,
    active: &[(usize, String, AsteroSearchParam)],
    vals: &[f64],
) -> AsteroParamSet {
    let mut p = ctrl.first_params();
    for ((_, name, _), &v) in active.iter().zip(vals.iter()) {
        set_param_slot(&mut p, name, v);
    }
    p
}

pub(crate) fn extract_simplex_restart(
    ctrl: &AsteroSearchControls,
    samples: &[AsteroSampleResult],
) -> Result<(Vec<AsteroSampleResult>, Vec<Vec<f64>>, Vec<f64>), StarError> {
    let active = checked_active_search_params(ctrl)?;
    let nvar = active.len();
    if nvar == 0 {
        return Err(StarError::InvalidInput(String::from(
            "restart_simplex_from_file requires at least one varied parameter",
        )));
    }
    if samples.len() < nvar + 1 {
        return Err(StarError::InvalidInput(format!(
            "restart_simplex_from_file requires at least {} samples, found {}",
            nvar + 1,
            samples.len()
        )));
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|&a, &b| samples[a].chi2.total_cmp(&samples[b].chi2));
    let mut max_sample_num = 0usize;
    let mut vertices = Vec::with_capacity(nvar + 1);
    let mut f_vals = Vec::with_capacity(nvar + 1);
    for &idx in &order[..=nvar] {
        let s = &samples[idx];
        max_sample_num = max_sample_num.max(s.sample_number);
        f_vals.push(s.chi2);
        let row: Vec<f64> = active
            .iter()
            .map(|(_, name, p)| {
                let phys = param_slot_value(&s.params, name).unwrap_or(0.0);
                simplex_inverse(phys, p.first, p.min, p.max)
            })
            .collect();
        vertices.push(row);
    }
    let kept: Vec<AsteroSampleResult> = samples
        .iter()
        .filter(|s| s.sample_number <= max_sample_num)
        .cloned()
        .collect();
    Ok((kept, vertices, f_vals))
}

pub(crate) fn run_simplex_driver(
    ctrl: &AsteroSearchControls,
    initial_simplex: Option<(Vec<Vec<f64>>, Vec<f64>)>,
    eval_fn: &mut impl FnMut(
        AsteroParamSet,
        Option<SimplexOp>,
    ) -> Result<f64, StarError>,
) -> Result<(), StarError> {
    let active = checked_active_search_params(ctrl)?;
    if active.is_empty() {
        let _ = eval_fn(ctrl.first_params(), None)?;
        return Ok(());
    }
    let x_first: Vec<f64> = active.iter().map(|(_, _, p)| p.first).collect();
    let x_lower: Vec<f64> = active.iter().map(|(_, _, p)| p.min).collect();
    let x_upper: Vec<f64> = active.iter().map(|(_, _, p)| p.max).collect();
    let max_iters = ctrl.simplex_itermax;
    let max_evals = ctrl.simplex_fcn_calls_max;
    let _ = try_simplex_minimize_with_config_and_op(
        &x_first,
        &x_lower,
        &x_upper,
        max_iters,
        max_evals,
        ctrl.simplex_x_atol,
        ctrl.simplex_x_rtol,
        ctrl.simplex_chi2_tol,
        ctrl.simplex_centroid_weight_power,
        ctrl.simplex_enforce_bounds,
        ctrl.simplex_adaptive_random_search,
        ctrl.simplex_seed,
        ctrl.simplex_alpha,
        ctrl.simplex_beta,
        ctrl.simplex_gamma,
        ctrl.simplex_delta,
        initial_simplex,
        |x, op| eval_fn(apply_varied_slice(ctrl, &active, x), Some(op)),
    )?;
    Ok(())
}

pub(crate) fn run_powell_driver(
    ctrl: &AsteroSearchControls,
    bounded: bool,
    eval_fn: &mut impl FnMut(AsteroParamSet) -> Result<f64, StarError>,
) -> Result<(), StarError> {
    let active = checked_active_search_params(ctrl)?;
    if active.is_empty() {
        let _ = eval_fn(ctrl.first_params())?;
        return Ok(());
    }
    let x_first: Vec<f64> = active.iter().map(|(_, _, p)| p.first).collect();
    let x_lower: Vec<f64> = active.iter().map(|(_, _, p)| p.min).collect();
    let x_upper: Vec<f64> = active.iter().map(|(_, _, p)| p.max).collect();
    // `do_bobyqa_or_newuoa` (`astero/private/astero_run_support.f90:684`):
    // `rhobeg = 0.45d0`, `maxfun = 1000` (smoke runs may cap `max_calls`).
    let rhobeg = 0.45_f64;
    if bounded {
        let _ = try_bobyqa_mesa_unit_bounds(
            &x_first,
            &x_lower,
            &x_upper,
            ctrl.bobyqa_max_fcn_calls,
            rhobeg,
            ctrl.bobyqa_rho_end,
            |x| eval_fn(apply_varied_slice(ctrl, &active, x)),
        )?;
    } else {
        let _ = try_newuoa_minimize(
            &x_first,
            &x_lower,
            &x_upper,
            ctrl.newuoa_max_fcn_calls,
            rhobeg,
            ctrl.newuoa_rho_end,
            |x| eval_fn(apply_varied_slice(ctrl, &active, x)),
        )?;
    }
    Ok(())
}
