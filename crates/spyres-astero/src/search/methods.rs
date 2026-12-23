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
use crate::search::run_support::simplex_inverse;
use crate::search::sample_io::AsteroSampleFileRow;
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
    samples: &[AsteroSampleFileRow],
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
    // Upstream `read1_sample_from_file` omits `sample_chi2(i)`
    // (`astero/public/astero_def.f90:750,1596-1606`), leaving the pointer
    // allocated by `realloc_double` uninitialized (`utils/public/utils_lib.f90:142-158`).
    // `setup_simplex_and_f` immediately reads `sample_chi2` in `qsort`
    // (`astero/private/astero_run_support.f90:858-874,932`), which has no
    // defined value to reproduce (`#1389`, `#169`).
    let mut chi2_vals = Vec::with_capacity(samples.len());
    for s in samples {
        let chi2 = s.chi2.ok_or_else(|| {
            StarError::InvalidInput(format!(
                "restart_simplex_from_file: sample {} has uninitialized \
                 sample_chi2 after read_samples_from_file because upstream \
                 read1_sample_from_file omits sample_chi2(i) \
                 (astero/public/astero_def.f90:750,1596-1606; \
                 astero/private/astero_run_support.f90:858-874,932; #1389, #169)",
                s.sample_number
            ))
        })?;
        chi2_vals.push(chi2);
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|&a, &b| chi2_vals[a].total_cmp(&chi2_vals[b]));
    let mut max_sample_num = 0usize;
    let mut vertices = Vec::with_capacity(nvar + 1);
    let mut f_vals = Vec::with_capacity(nvar + 1);
    for &idx in &order[..=nvar] {
        let s = &samples[idx];
        max_sample_num = max_sample_num.max(s.sample_number);
        f_vals.push(chi2_vals[idx]);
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
        .zip(chi2_vals)
        .filter(|(s, _)| s.sample_number <= max_sample_num)
        .map(|(s, chi2)| AsteroSampleResult {
            sample_number: s.sample_number,
            params: s.params,
            model_number: s.model_number,
            age_yr: s.age_yr,
            teff: 0.0,
            logg: 0.0,
            log_l: 0.0,
            log_r: 0.0,
            constraint_values: s.constraint_values,
            delta_nu_uhz: s.delta_nu_uhz,
            nu_max_uhz: s.nu_max_uhz,
            a_div_r: s.a_div_r,
            correction_r: s.correction_r,
            chi2,
            chi2_seismo: s.chi2_seismo,
            chi2_spectro: s.chi2_spectro,
            chi2_radial: 0.0,
            chi2_r010: 0.0,
            chi2_r02: 0.0,
            model_freqs: s.model_freqs.clone(),
            model_freqs_corr: s.model_freqs_corr.clone(),
            model_inertias: s.model_inertias.clone(),
            model_orders: s.model_orders.clone(),
            surf_coef1: s.surf_coef1,
            surf_coef2: s.surf_coef2,
            ratios_n: s.ratios_n,
            ratios_l0_first: s.ratios_l0_first,
            ratios_l1_first: s.ratios_l1_first,
            obs_r01: s.obs_r01.clone(),
            obs_r01_sigmas: s.obs_r01_sigmas.clone(),
            model_r01: s.model_r01.clone(),
            obs_r10: s.obs_r10.clone(),
            obs_r10_sigmas: s.obs_r10_sigmas.clone(),
            model_r10: s.model_r10.clone(),
            obs_r02: s.obs_r02.clone(),
            obs_r02_sigmas: s.obs_r02_sigmas.clone(),
            model_r02: s.model_r02.clone(),
            model_freqs_alt_up: Default::default(),
            model_freqs_corr_alt_up: Default::default(),
            model_inertias_alt_up: Default::default(),
            model_orders_alt_up: Default::default(),
            model_freqs_alt_down: Default::default(),
            model_freqs_corr_alt_down: Default::default(),
            model_inertias_alt_down: Default::default(),
            model_orders_alt_down: Default::default(),
            op_code: s.op_code,
            freq_corr_applied: false,
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inlist::controls::MAX_CONSTRAINTS;

    fn sample_row(
        sample_number: usize,
        chi2: f64,
        initial_mass: f64,
    ) -> AsteroSampleFileRow {
        let params = AsteroParamSet {
            initial_mass,
            initial_y: 0.27,
            initial_feh: 0.0,
            alpha: 1.8,
            f_ov: 0.0,
            my_param1: 0.0,
            my_param2: 0.0,
            my_param3: 0.0,
        };
        AsteroSampleFileRow {
            sample_number,
            chi2: Some(chi2),
            params,
            model_number: sample_number,
            age_yr: 1.0e6,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            delta_nu_uhz: 0.0,
            nu_max_uhz: 0.0,
            a_div_r: -1.0,
            correction_r: -1.0,
            chi2_seismo: 0.0,
            chi2_spectro: chi2,
            model_freqs: Default::default(),
            model_freqs_corr: Default::default(),
            model_inertias: Default::default(),
            model_orders: Default::default(),
            surf_coef1: 0.0,
            surf_coef2: 0.0,
            ratios_n: 0,
            ratios_l0_first: 0,
            ratios_l1_first: 0,
            obs_r01: Vec::new(),
            obs_r01_sigmas: Vec::new(),
            model_r01: Vec::new(),
            obs_r10: Vec::new(),
            obs_r10_sigmas: Vec::new(),
            model_r10: Vec::new(),
            obs_r02: Vec::new(),
            obs_r02_sigmas: Vec::new(),
            model_r02: Vec::new(),
            op_code: None,
        }
    }

    #[test]
    fn extract_simplex_restart_sorts_inverts_and_filters_by_max_sample_num() {
        let mut ctrl = AsteroSearchControls::default();
        ctrl.param_names[0] = String::from("mass");
        ctrl.indexed_params[0] = AsteroSearchParam {
            first: 1.0,
            min: 0.8,
            max: 1.2,
            delta: 0.1,
            vary: true,
        };
        // Upstream `read1_sample_from_file` omits `sample_chi2` (#1389);
        // pass `Some(chi2)` directly to test `setup_simplex_and_f` logic.
        let rows = vec![
            sample_row(1, 9.0, 0.9),
            sample_row(2, 1.5, 1.0),
            sample_row(3, 4.0, 1.1),
            sample_row(4, 20.0, 1.15),
        ];
        let (kept, vertices, f_vals) =
            extract_simplex_restart(&ctrl, &rows).expect("extract restart");
        assert_eq!(f_vals, vec![1.5, 4.0]);
        assert_eq!(
            vertices,
            vec![
                vec![simplex_inverse(1.0, 1.0, 0.8, 1.2)],
                vec![simplex_inverse(1.1, 1.0, 0.8, 1.2)],
            ]
        );
        let kept_nums: Vec<usize> =
            kept.iter().map(|s| s.sample_number).collect();
        assert_eq!(kept_nums, vec![1, 2, 3]);
    }
}
