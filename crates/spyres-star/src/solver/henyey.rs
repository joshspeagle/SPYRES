// SPDX-License-Identifier: GPL-3.0-or-later
//! Block-tridiagonal damped Newton-Raphson Henyey solver (`star_solver.f90`
//! and `solver_support.f90`).
//!
//! Solves the coupled 1D stellar structure (and optional nuclear composition)
//! equations across all `nz` Lagrangian zones simultaneously at each
//! evolutionary timestep $\Delta t$ using [`bcyclic_factor_with_options`] and
//! [`bcyclic_solve`] (Hirshman et al. 2010 odd-even cyclic reduction, with optional
//! `DGESVX`), the only linear solver MESA's star solver uses
//! (`star/private/star_solver.f90:1015-1066`), reproducing MESA `26.4.1`'s
//! `do_solver_work`, `adjust_correction` quadratic/cubic backtracking line
//! search, `Bdomain`, `sizequ`/`sizeB` norms, `max_tries` retry schedule,
//! `solver_itermin`, and post-convergence checks.

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_mtx::bcyclic::{
    bcyclic_factor_with_options, bcyclic_solve, BcyclicDgesvxOptions,
};
use spyres_mtx::block_multiply_xa;

use crate::controls::{StarError, StepFailureInfo};
use crate::hydro::eqns::{eval_henyey_equations_into, HenyeySystem};
pub use crate::solver::norms::{
    active_correction_tolerances, active_gold_level, active_max_tries,
    active_solver_tolerances, compute_model_correction_norms,
    compute_residual_norms, FlailingTracker,
};
use crate::solver::norms::{
    active_residual_tolerances_with_gold, residual_tolerance_schedule, size_b,
    sizequ,
};
use crate::solver::progress::{
    fmt1, fmt2, give_up_lines, list_text_int, list_text_nonfinite,
    SolverProgress,
};
use crate::solver::support::{
    apply_bdomain, check_after_converge, fatal_bad_num_error,
    force_another_iteration, rti_check_after_converge, set_solver_vars,
};
use crate::state::hydro_state::SolverIerr;
use crate::state::model::StarModel;

const TOL_MSG: [&str; 15] = [
    "avg corr",
    "max corr ",
    "avg+max corr",
    "avg resid",
    "avg corr+resid",
    "max corr, avg resid",
    "avg+max corr, avg resid",
    "max resid",
    "avg corr, max resid",
    "max corr+resid",
    "avg+max corr, max resid",
    "avg+max resid",
    "avg corr, avg+max resid",
    "max corr, avg+max resid",
    "avg+max corr+resid",
];

/// Builds the active failure description matching `get_message`
/// (`star/private/star_solver.f90:173-187, 678-690`).
#[allow(clippy::too_many_arguments)]
pub fn get_message(
    correction_norm: f64,
    tol_cn: f64,
    max_abs_correction: f64,
    tol_mc: f64,
    residual_norm: f64,
    tol_rn: f64,
    max_residual: f64,
    tol_mr: f64,
    coeff: f64,
) -> &'static str {
    let mut i = 0_usize;
    if correction_norm > tol_cn * coeff {
        i += 1;
    }
    if max_abs_correction > tol_mc * coeff {
        i += 2;
    }
    if residual_norm > tol_rn * coeff {
        i += 4;
    }
    if max_residual > tol_mr * coeff {
        i += 8;
    }
    if i == 0 {
        "out of tries"
    } else {
        TOL_MSG[i - 1]
    }
}

/// Records `model.retry_message` when unset and returns the `oops` diagnostic
/// (`star/private/star_solver.f90:701-709`).
pub fn oops(model: &mut StarModel, msg: &str) -> String {
    // Fortran `trim` removes trailing blanks only.
    let full_msg = format!("{} -- give up", msg.trim_end());
    if model.retry_message.trim().is_empty() {
        model.retry_message = format!("{full_msg} in solver");
    }
    full_msg
}

/// Evaluates equations, checks `stop_for_bad_nums` on `equ`, and runs
/// `other_after_solver_setmatrix` (`do_equations` in
/// `star/private/star_solver.f90:712-719`, `eval_equations` in
/// `star/private/solver_support.f90:141-163`).
pub fn do_solver_equations(
    model: &mut StarModel,
    include_chem: bool,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    // `eval_equations` starts with `ierr = 0` (`solver_support.f90:101`).
    model.aux.solver_ierr = None;
    // `star/private/solver_support.f90:133-137`.
    let res = crate::controls::output::report_result_ierr(
        model.controls.output.report_ierr,
        eval_henyey_equations_into(model, include_chem, sys),
    );
    if let Err(e) = res {
        // Upstream sets `ierr = -1` literally in `set_vars_for_solver`
        // (`star/private/solver_support.f90:953-1451`) and passes `op_err` up
        // from the micro, EOS and equation routines
        // (`star/private/micro.f90:167`, `star/private/hydro_eqns.f90:135-273`).
        // Every eval failure in the stored MESA 26.4.1 terminal logs reports
        // -1 (766 'hydro_solver_step returned ierr -1' blocks over 41
        // cases), so a failed evaluation carries -1.
        if e.is_retriable() {
            model.aux.solver_ierr = Some(SolverIerr::Known(-1));
        }
        return Err(e);
    }
    if model.controls.stop_for_bad_nums {
        for (idx, &val) in sys.equ.iter().enumerate() {
            if !val.is_finite() {
                model.retry_message =
                    String::from("eval_equations: equ has a bad num");
                let nvar = sys.nvar.max(1);
                let k = idx / nvar;
                let j = idx % nvar;
                // `star/private/solver_support.f90:149-155`: formats `4`
                // and `2` (`include/formats`), then `mesa_error`.
                if model.controls.output.report_ierr {
                    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
                    let name =
                        crate::state::star_utils_ext::model_var_and_equ_names(
                            model,
                        )
                        .1
                        .get(j)
                        .cloned()
                        .unwrap_or_default();
                    println!(
                        "{}{:>12}{:>12}{:>12}{}",
                        a55(&format!(
                            "eval_equations: equ has a bad num {}",
                            name.trim()
                        )),
                        j + 1,
                        k + 1,
                        sys.nvar,
                        d26_16(val)
                    );
                    println!("{}{:>12}", a55("cell"), k + 1);
                    println!("{}{:>12}", a55("nz"), model.nz);
                }
                // `ierr = -1` (`star/private/solver_support.f90:160-162`).
                model.aux.solver_ierr = Some(SolverIerr::Known(-1));
                return Err(fatal_bad_num_error(
                    "eval_equations",
                    format!("equ({j}, {k}) = {val}"),
                ));
            }
        }
    }
    if let Some(hook) = model.aux.other_after_solver_setmatrix.clone() {
        hook.call(model, sys)?;
    }
    Ok(())
}

/// Convergence and diagnostic summary returned by [`solve_henyey_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HenyeySolverReport {
    /// Whether both residual and scaled-correction tolerances were satisfied.
    pub converged: bool,
    /// Number of Newton-Raphson iterations executed.
    pub iterations: usize,
    /// Mean absolute equation residual $\langle |\mathrm{equ}| \rangle$.
    pub residual_norm: f64,
    /// Maximum absolute equation residual $\max |\mathrm{equ}|$.
    pub max_residual: f64,
    /// Mean absolute dimensionless correction $\langle |\delta\tilde{x}| \rangle$.
    pub correction_norm: f64,
    /// Maximum absolute dimensionless correction $\max |\delta\tilde{x}|$.
    pub max_correction: f64,
}

/// Computes the initial Newton step damping factor `correction_factor` $\in (0, 1]$
/// from `scale_correction_norm`, `scale_max_correction`, and [`apply_bdomain`]
/// (`star_solver.f90:391-416` and `solver_support.f90:623-730`).
///
/// # Errors
/// As [`compute_model_correction_norms`]: upstream stops the iteration when
/// `sizeB` sets `ierr` (`star/private/star_solver.f90:359-374`).
pub fn compute_corr_coeff(
    model: &StarModel,
    nz: usize,
    nvar: usize,
    dx_scaled: &[f64],
    x_scale: &[f64],
) -> Result<f64, StarError> {
    if nz == 0 || nvar == 0 || dx_scaled.len() < nz * nvar {
        return Ok(1.0);
    }
    let (correction_norm, max_correction) =
        compute_model_correction_norms(model, nz, nvar, dx_scaled, x_scale)?;
    let c = &model.controls;
    let scale_max_corr = if c.scale_max_correction == 0.0 {
        1.0e99
    } else {
        c.scale_max_correction
    };
    let min_corr_coeff = if model.solver_skip_global_corr_coeff_limit {
        1.0
    } else {
        c.corr_coeff_limit
    };
    let mut correction_factor = 1.0_f64;
    let mut temp_correction_factor = 1.0_f64;
    // `star_solver.o:74ff, 7586, 758f, 7599` (`star/private/star_solver.f90:394-413`).
    if correction_norm * correction_factor > c.scale_correction_norm {
        correction_factor = f_min_mesa(
            c.scale_correction_norm / correction_norm,
            correction_factor,
        );
    }
    if max_correction * correction_factor > scale_max_corr {
        temp_correction_factor = scale_max_corr / max_correction;
    }
    correction_factor = f_max_mesa(correction_factor, min_corr_coeff);
    if !c.ignore_min_corr_coeff_for_scale_max_correction {
        temp_correction_factor =
            f_max_mesa(temp_correction_factor, min_corr_coeff);
    }
    correction_factor = f_min_mesa(correction_factor, temp_correction_factor);

    let nvar_hydro = model.layout.nvar_hydro;
    let xh_ref = xh_start_slice(model).to_vec();
    let solver_dx = vec![0.0_f64; nz * nvar];
    let mut soln_copy = dx_scaled[..nz * nvar].to_vec();
    let _ = nvar_hydro;
    apply_bdomain(
        model,
        nvar,
        &xh_ref,
        &solver_dx,
        x_scale,
        &mut soln_copy,
        &mut correction_factor,
    );
    Ok(correction_factor)
}

/// `s% xh_start`, the copy of `xh` that `save_start_values` takes
/// (`star/private/struct_burn_mix.f90:336-340`), read directly as the
/// solver's start (`solver_dx = xh - xh_start`,
/// `star/private/struct_burn_mix.f90:555-559`; `x_scale`,
/// `star/private/solver_support.f90:58-64`). `check_start_of_step_arrays`
/// has checked that it covers every zone.
fn xh_start_slice(model: &StarModel) -> &[f64] {
    &model.xh_start[..model.nz * model.layout.nvar_hydro]
}

/// Computes `0.5 * sum(equ^2)` matching `eval_f` (`star/private/star_solver.f90:1901-1909`).
#[must_use]
#[inline]
pub fn eval_f(nvar: usize, nz: usize, equ: &[f64]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for k in 0..nz {
        let base = k * nvar;
        for i in 0..nvar {
            let q = equ[base + i];
            sum_sq += q * q;
        }
    }
    0.5 * sum_sq
}

/// Evaluates the line-search directional derivative $\nabla f \cdot B$ using
/// per-variable radial dot products matching `eval_slope`
/// (`star/private/star_solver.f90:1911-1919`).
#[inline]
pub fn eval_slope(nvar: usize, nz: usize, grad_f: &[f64], soln: &[f64]) -> f64 {
    let mut slope = 0.0_f64;
    for i in 0..nvar {
        let mut dot_i = 0.0_f64;
        for k in 0..nz {
            let idx = k * nvar + i;
            dot_i += grad_f[idx] * soln[idx];
        }
        slope += dot_i;
    }
    slope
}

/// Picks the next line-search coefficient `alam` after a trial correction
/// failed the sufficient-decrease test, following
/// `star/private/star_solver.f90:869-931` (inside `adjust_correction`)
/// verbatim.
///
/// The first backtrack minimises the quadratic model through `fold`, `slope`
/// and `f`; later backtracks minimise the cubic through the two most recent
/// trials and are capped at `alam_factor * alam`. Upstream has no guard on a
/// non-finite `tmplam`: a `+inf` from the quadratic branch propagates into
/// `alam`, while `star_solver.o:80f9, 80fd` lowers `max(tmplam, alam_factor * alam,
/// min_corr_coeff)` to `maxsd` preserving `tmplam` as the outer `src`.
///
/// Args:
///     first_time: Whether this is the first backtrack of the line search.
///     slope: Directional derivative of `f` along the correction at
///         `alam = 0`.
///     f: Merit function `0.5 * |equ|^2` at the current trial `alam`.
///     fold: Merit function at `alam = 0`.
///     f2: Merit function at the previous trial `alam2` (cubic branch only).
///     alam: Current trial coefficient.
///     alam2: Previous trial coefficient (cubic branch only).
///     min_corr_coeff: Lower bound on the coefficient.
///
/// Returns:
///     The next trial coefficient,
///     `max(tmplam, alam_factor * alam, min_corr_coeff)`.
#[allow(clippy::too_many_arguments)]
pub fn next_line_search_alam(
    first_time: bool,
    slope: f64,
    f: f64,
    fold: f64,
    f2: f64,
    alam: f64,
    alam2: f64,
    min_corr_coeff: f64,
) -> f64 {
    // `star_solver.f90:763`: `alam_factor = 0.2d0`.
    let alam_factor = 0.2_f64;
    let tmplam = if first_time {
        // `star_solver.f90:871`.
        -slope / (2.0 * (f - fold - slope))
    } else {
        // `star_solver.f90:884-925`.
        let rhs1 = f - fold - alam * slope;
        let rhs2 = f2 - fold - alam2 * slope;
        let a1 =
            (rhs1 / (alam * alam) - rhs2 / (alam2 * alam2)) / (alam - alam2);
        let a2 = (-alam2 * rhs1 / (alam * alam)
            + alam * rhs2 / (alam2 * alam2))
            / (alam - alam2);
        let mut tmplam = if a1 == 0.0 {
            -slope / (2.0 * a2)
        } else {
            let disc = a2 * a2 - 3.0 * a1 * slope;
            if disc < 0.0 {
                alam * alam_factor
            } else if a2 <= 0.0 {
                (-a2 + disc.sqrt()) / (3.0 * a1)
            } else {
                -slope / (a2 + disc.sqrt())
            }
        };
        // `star_solver.f90:926`: the cap applies only in the cubic branch.
        if tmplam > alam * alam_factor {
            tmplam = alam * alam_factor;
        }
        tmplam
    };
    // `star/private/star_solver.f90:931` (`star_solver.o:80f9, 80fd`).
    f_max_mesa(f_max_mesa(alam * alam_factor, min_corr_coeff), tmplam)
}

/// Applies damped step `coeff * x_scale * soln` to `solver_dx` (`apply_coeff` in
/// `star/private/star_solver.f90:944-969`).
#[inline]
pub fn apply_coeff(
    nvar: usize,
    nz: usize,
    dxsave: &[f64],
    soln: &[f64],
    x_scale: &[f64],
    coeff: f64,
    just_use_dx: bool,
    solver_dx: &mut [f64],
) {
    let len = nz * nvar;
    if just_use_dx {
        if coeff == 1.0 {
            for idx in 0..len {
                solver_dx[idx] += x_scale[idx] * soln[idx];
            }
        } else {
            for idx in 0..len {
                solver_dx[idx] += coeff * x_scale[idx] * soln[idx];
            }
        }
    } else if coeff == 1.0 {
        for idx in 0..len {
            solver_dx[idx] = dxsave[idx] + x_scale[idx] * soln[idx];
        }
    } else {
        for idx in 0..len {
            solver_dx[idx] = dxsave[idx] + coeff * x_scale[idx] * soln[idx];
        }
    }
}

enum LinearSolveFail {
    Fatal(StarError),
    BadMatrix { info: isize, detail: String },
}

/// Solves $J\,\delta\tilde{x} = -\mathrm{equ}$ via separated `bcyclic_factor`
/// and `bcyclic_solve`, optionally with `DGESVX` (`factor_mtx` + `solve_mtx`
/// in `star/private/star_solver.f90:1015-1066`).
fn solve_linear_henyey_system(
    model: &StarModel,
    sys: &HenyeySystem,
    rhs_buf: &mut Vec<f64>,
) -> Result<Vec<f64>, LinearSolveFail> {
    rhs_buf.clear();
    rhs_buf.extend(sys.equ.iter().map(|&r| -r));
    // Upstream factors and solves with `bcyclic_factor` / `bcyclic_solve`
    // for every `nz`, including `nz == 1`, where the cyclic reduction loop is
    // skipped and only the dense factorization of row 1 runs
    // (`star_bcyclic.f90:96-171`, `star_solver.f90:1043-1066`). Because
    // `bcyclic_factor_with_options` operates on private copies of `lblk`/`dblk`/`ublk`,
    // the caller's matrix blocks remain intact across `DGESVX` equilibration as
    // `save_*blk1` achieves upstream (`star_solver.f90:1015-1036`).
    let opts = BcyclicDgesvxOptions {
        use_dgesvx: model.controls.use_dgesvx_in_bcyclic,
        use_equilibration: model.controls.use_equilibration_in_dgesvx,
        report_min_rcond: model.controls.report_min_rcond_from_dgesxv,
    };
    // `star_bcyclic.f90:613-619, 849-855, 893-899`: without DGESVX,
    // `bcyclic_factor_with_options` uses `my_getf2` / `my_getrs1` of
    // `mtx_solve_routines.inc` (#1453, #1616).
    let factor = bcyclic_factor_with_options(
        sys.nvar, sys.nz, &sys.lblk, &sys.dblk, &sys.ublk, true, opts,
    )
    .map_err(|e| match e {
        // `star_bcyclic.f90:654-657`: singular DGESVX factor calls
        // `mesa_error` (fatal non-retriable abort).
        spyres_mtx::MtxError::SingularMatrix(row) if opts.use_dgesvx => {
            LinearSolveFail::Fatal(StarError::InvalidInput(format!(
                "factor_with_DGESVX: singular matrix at shell {row}"
            )))
        }
        spyres_mtx::MtxError::InvalidParameter(msg) => {
            LinearSolveFail::Fatal(StarError::InvalidInput(format!(
                "block-tridiagonal linear factor parameter error: {msg}"
            )))
        }
        // Without DGESVX, `row + 1` is `my_getf2`'s `info`, the
        // `ierr` that `bcyclic_factor` returns (`star_bcyclic.f90:160-169`).
        spyres_mtx::MtxError::SingularMatrix(row) => {
            LinearSolveFail::BadMatrix {
                info: (row + 1) as isize,
                detail: format!("block-tridiagonal linear factor failed: {e}"),
            }
        }
        other => LinearSolveFail::BadMatrix {
            info: -1,
            detail: format!("block-tridiagonal linear factor failed: {other}"),
        },
    })?;
    // `write(*,4) 'DGESVX: k_min, iter, model, min rcond, rpgfac', ...`
    // after a successful factorization (`star/private/star_bcyclic.f90:186-189`);
    // `iter` is `do_solver_work`'s iteration, `s% solver_iter`.
    if opts.use_dgesvx && opts.report_min_rcond {
        if let Some(d) = factor.dgesvx_diagnostics() {
            println!(
                "{}{:>12}{:>12}{:>12}{}{}",
                spyres_kap::op_mono::fortran_write::a55(
                    "DGESVX: k_min, iter, model, min rcond, rpgfac"
                ),
                d.min_rcond_row + 1,
                model.aux.solver_iter,
                model.model_number,
                spyres_kap::op_mono::fortran_write::d26_16(d.min_rcond),
                spyres_kap::op_mono::fortran_write::d26_16(d.rpvgrw),
            );
        }
    }
    let mut soln = rhs_buf.clone();
    bcyclic_solve(&factor, &mut soln, true)
        .map(|()| soln)
        .map_err(|e| match e {
            spyres_mtx::MtxError::InvalidParameter(msg) => {
                LinearSolveFail::Fatal(StarError::InvalidInput(format!(
                    "block-tridiagonal linear solve parameter error: {msg}"
                )))
            }
            spyres_mtx::MtxError::SingularMatrix(row) => {
                let info = if opts.use_dgesvx {
                    (sys.nvar + 1) as isize
                } else {
                    (row + 1) as isize
                };
                LinearSolveFail::BadMatrix {
                    info,
                    detail: format!(
                        "block-tridiagonal linear solve failed: {e}"
                    ),
                }
            }
            other => LinearSolveFail::BadMatrix {
                info: -1,
                detail: format!(
                    "block-tridiagonal linear solve failed: {other}"
                ),
            },
        })
}

fn worst_residual_site(
    model: &StarModel,
    sys: &HenyeySystem,
) -> Option<(usize, usize, String, String, f64)> {
    if sys.equ.is_empty() || sys.nvar == 0 {
        return None;
    }
    let (zone, eq, val) = crate::io::step_trace::argmax_abs(&sys.equ, sys.nvar);
    Some((
        zone,
        eq,
        model.layout.equation_name(eq, &model.iso_names),
        model.layout.paired_variable_name(eq, &model.iso_names),
        val,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_step_failure_info(
    model: &StarModel,
    sys: &HenyeySystem,
    iterations: usize,
    residual_norm: f64,
    max_residual: f64,
    correction_norm: f64,
    max_correction: f64,
    corr_site: Option<(usize, usize, f64)>,
    detail: String,
) -> StepFailureInfo {
    let res_site = worst_residual_site(model, sys);
    let equation = res_site.as_ref().map(|s| s.2.clone());
    let (zone, variable, value) = if let Some((k, v_idx, v_val)) = corr_site {
        (
            Some(k),
            Some(model.layout.variable_name(v_idx, &model.iso_names)),
            Some(v_val),
        )
    } else if let Some((k, _, _, var, v_val)) = res_site {
        (Some(k), Some(var), Some(v_val))
    } else {
        (None, None, None)
    };
    StepFailureInfo {
        model_number: model.model_number,
        zone,
        equation,
        variable,
        value,
        residual_norm,
        max_residual,
        correction_norm,
        max_correction,
        dt: model.dt,
        iterations,
        retries: model.step_retry_cnt,
        retry_reason: String::new(),
        detail,
        retry_limit_exhausted: false,
    }
}

/// Layout of `model` for the step dump's `NAMES` and `EQNAMES` records.
fn stepdump_names(
    model: &StarModel,
    nvar: usize,
) -> (Vec<String>, Vec<String>, usize, usize, usize) {
    let l = &model.layout;
    (
        (0..nvar)
            .map(|i| l.variable_name(i, &model.iso_names))
            .collect(),
        (0..nvar)
            .map(|i| l.equation_name(i, &model.iso_names))
            .collect(),
        l.nvar_hydro,
        model.species,
        model.nz,
    )
}

/// 1-based `(zone, index)` of an argmax as upstream prints it, `-1` if none.
/// `(k_max, j_max)` of `sizequ` as 0-based `(zone, equation)`, `None` when
/// both are 0.
fn sizequ_loc(sq: &crate::solver::norms::SizequOut) -> Option<(usize, usize)> {
    (sq.k_max > 0 && sq.j_max > 0).then(|| (sq.k_max - 1, sq.j_max - 1))
}

fn stepdump_loc(loc: Option<(usize, usize)>) -> [i64; 2] {
    loc.map_or([-1, -1], |(k, j)| [k as i64 + 1, j as i64 + 1])
}

/// Writes the `CALL` record and, at the first call of a model (every call
/// with `SPYRES_STEPDUMP_EVERY_CALL`), the `STATE`, `DM`, `AUX` and `EQU`
/// records (`star_solver.f90:274-282`, `#372`, `#342`).
fn stepdump_call(
    model: &StarModel,
    sys: &HenyeySystem,
    residual_norm: f64,
    max_residual: f64,
    loc: Option<(usize, usize)>,
) {
    let dump_model = model.model_number;
    crate::io::stepdump::record(
        dump_model,
        || stepdump_names(model, sys.nvar),
        |buf, id, new_model| {
            crate::io::stepdump::push_line(
                buf,
                "CALL",
                id,
                dump_model,
                &[],
                &[model.dt, residual_norm, max_residual],
                &stepdump_loc(loc),
            );
            if !new_model && !crate::io::stepdump::every_call() {
                return;
            }
            let nvh = model.layout.nvar_hydro;
            let sp = model.species;
            for k in 0..model.nz {
                let mut row: Vec<f64> =
                    model.xh[k * nvh..(k + 1) * nvh].to_vec();
                row.extend_from_slice(&model.xa[k * sp..(k + 1) * sp]);
                crate::io::stepdump::push_line(
                    buf,
                    "STATE",
                    id,
                    dump_model,
                    &[k as i64 + 1],
                    &row,
                    &[],
                );
                crate::io::stepdump::push_line(
                    buf,
                    "DM",
                    id,
                    dump_model,
                    &[k as i64 + 1],
                    &[model.dm[k]],
                    &[],
                );
                // Same order as the MESA overlay's AUX record.
                let aux = [
                    model.peos[k],
                    model.opacity[k],
                    model.gradt[k],
                    model.gradr[k],
                    model.grada[k],
                    model.eps_nuc[k],
                    model.mlt_vc[k],
                    model.chi_rho[k],
                    model.chi_t[k],
                    model.cp[k],
                ];
                crate::io::stepdump::push_line(
                    buf,
                    "AUX",
                    id,
                    dump_model,
                    &[k as i64 + 1],
                    &aux,
                    &[],
                );
                crate::io::stepdump::push_line(
                    buf,
                    "EQU",
                    id,
                    dump_model,
                    &[k as i64 + 1],
                    &sys.equ[k * sys.nvar..(k + 1) * sys.nvar],
                    &[],
                );
            }
        },
    );
}

/// Writes one step-dump record of the Newton loop (`#372`).
fn stepdump_line(
    model: &StarModel,
    nvar: usize,
    tag: &str,
    ints: &[i64],
    vals: &[f64],
    tail: &[i64],
) {
    let dump_model = model.model_number;
    crate::io::stepdump::record(
        dump_model,
        || stepdump_names(model, nvar),
        |buf, id, _| {
            crate::io::stepdump::push_line(
                buf, tag, id, dump_model, ints, vals, tail,
            );
        },
    );
}

/// Writes the MESA overlay's `XTRA JAC_L`/`JAC_D`/`JAC_U` records
/// (`benchmarks/fortran_mesa/stepdumps/xtra_patch.py`): the Jacobian blocks
/// as they go to the linear solve, at the 1-based zones listed in
/// `SPYRES_STEPDUMP_XTRA_JAC_ZONES` (for example `1:3,262`), with `i` the
/// equation and `j` the variable (partials times `x_scale`), in the overlay's
/// order and line format. Output only; nothing is written without the
/// variable.
fn stepdump_xtra_jacobian(model: &StarModel, sys: &HenyeySystem) {
    let Ok(spec) = std::env::var("SPYRES_STEPDUMP_XTRA_JAC_ZONES") else {
        return;
    };
    let mut zones: Vec<usize> = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once(':') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>())
                {
                    zones.extend(a..=b);
                }
            }
            None => {
                if let Ok(z) = part.parse::<usize>() {
                    zones.push(z);
                }
            }
        }
    }
    let (nvar, nz) = (sys.nvar, sys.nz);
    let m = model.model_number;
    let iter = model.aux.solver_iter;
    crate::io::stepdump::record(
        m,
        || stepdump_names(model, nvar),
        |buf, _, _| {
            use std::fmt::Write as _;
            fn rec(
                buf: &mut String,
                tag: &str,
                m: usize,
                iter: usize,
                ints: &[usize],
                v: f64,
            ) {
                let _ = write!(buf, "XTRA {tag} {m} {iter}");
                for i in ints {
                    let _ = write!(buf, " {i}");
                }
                let _ = writeln!(buf, " {:016X} {v:.16E}", v.to_bits());
            }
            rec(
                buf,
                "SCALAR_gradT_excess_alpha",
                m,
                iter,
                &[0, 0],
                model.aux.mixing.gradt_excess_alpha,
            );
            for &z in &zones {
                if z == 0 || z > nz {
                    continue;
                }
                let base = (z - 1) * nvar * nvar;
                for j in 0..nvar {
                    for i in 0..nvar {
                        let idx = base + i * nvar + j;
                        if z > 1 {
                            rec(
                                buf,
                                "JAC_L",
                                m,
                                iter,
                                &[i + 1, j + 1, z],
                                sys.lblk[idx],
                            );
                        }
                        rec(
                            buf,
                            "JAC_D",
                            m,
                            iter,
                            &[i + 1, j + 1, z],
                            sys.dblk[idx],
                        );
                        if z < nz {
                            rec(
                                buf,
                                "JAC_U",
                                m,
                                iter,
                                &[i + 1, j + 1, z],
                                sys.ublk[idx],
                            );
                        }
                    }
                }
                // `MLT_<field>`: the face values the temperature equation
                // reads, `p = 0` the value and `p = 1..` the partials.
                let k = z - 1;
                let fields: [(&str, Option<&crate::StarAdOrder1>); 6] = [
                    ("MLT_gradT", model.gradt_ad.get(k)),
                    ("MLT_gradr", model.gradr_ad.get(k)),
                    ("MLT_grada_face", model.aux.mixing.grada_face_ad.get(k)),
                    ("MLT_scale_height", model.scale_height_ad.get(k)),
                    ("MLT_gradL", model.gradl_ad.get(k)),
                    ("MLT_mlt_vc", model.mlt_vc_ad.get(k)),
                ];
                for (tag, ad) in fields {
                    let Some(ad) = ad else { continue };
                    rec(buf, tag, m, iter, &[0, z], ad.val);
                    for (p, &d) in ad.d1.iter().enumerate() {
                        rec(buf, tag, m, iter, &[p + 1, z], d);
                    }
                }
            }
        },
    );
}

/// Executes a single implicit damped Newton-Raphson Henyey solve
/// (`do_solver_converge` and `do_solver_work` in
/// `star/private/struct_burn_mix.f90:359-799` and
/// `star/private/star_solver.f90:164-992`).
///
/// # Arguments
/// * `model` - Mutable [`StarModel`] state with `*_start` arrays already
///   populated for the current step.
/// * `include_chem` - When `true`, solves the fully coupled `(nvar_hydro + species)`
///   system; when `false`, solves the `nvar_hydro` hydrostatic/hydrodynamic
///   equations at fixed composition `xa`.
///
/// The linear systems are always solved by `bcyclic_factor` /
/// `bcyclic_solve` (`star/private/star_solver.f90:1015-1066`): MESA has no
/// other solver path.
///
/// # Errors
/// Returns [`StarError`] if initial microphysics fails or [`StarError::StepFailure`]
/// if linear solve, line search, tolerance convergence, or post-convergence
/// checks fail.
pub fn solve_henyey_step(
    model: &mut StarModel,
    include_chem: bool,
) -> Result<HenyeySolverReport, StarError> {
    // `newt` sets `doing_solver_iterations` and turns the rates module's
    // `warn_rates_for_high_temp` off around the call to `solver`, restoring
    // both afterwards (`star/private/struct_burn_mix.f90:783-797`). The parts
    // of this routine outside the Newton loop evaluate no rates, so the flag
    // spans the whole call.
    let saved = model.aux.doing_solver_iterations;
    model.aux.doing_solver_iterations = true;
    model.aux.solver_ierr = None;
    let res = solve_henyey_step_body(model, include_chem);
    model.aux.doing_solver_iterations = saved;
    res
}

fn solve_henyey_step_body(
    model: &mut StarModel,
    include_chem: bool,
) -> Result<HenyeySolverReport, StarError> {
    if model.dt <= 0.0 || model.nz == 0 {
        return Ok(HenyeySolverReport {
            converged: true,
            iterations: 0,
            residual_norm: 0.0,
            max_residual: 0.0,
            correction_norm: 0.0,
            max_correction: 0.0,
        });
    }

    // `set_xh` (`star/private/struct_burn_mix.f90:409-464, 539`) copies the
    // current structure into `xh` before `solver_dx = xh - xh_start`. The
    // other rows already hold those values here; `alpha_RTI` is the
    // clamped `max(0, xh)` that `unpack_xh` stored
    // (`star/private/hydro_vars.f90:341-344`), so a negative stored row is
    // replaced by zero, while `xh_start` keeps the unclamped value.
    if let Some(ia) = model.layout.i_alpha_rti {
        let nvh = model.layout.nvar_hydro;
        for k in 0..model.nz {
            let a = model.aux.alpha_rti[k];
            model.xh[k * nvh + ia] = a;
            model.aux.alpha_rti_xh[k] = a;
        }
    }

    crate::hydro::eqns::check_start_of_step_arrays(model)?;
    let nz = model.nz;
    let nvar_hydro = model.layout.nvar_hydro;
    let nvar = model.layout.nvar(include_chem);

    // `total_num_solver_calls_made` is counted by the caller after the solve,
    // including a `dt <= 0` call (`star/private/struct_burn_mix.f90:178`).
    model.solver_call_number += 1;
    model.solver_adjust_iter = 0;
    model.used_extra_iter_in_solver_for_accretion = false;
    let gold_level = active_gold_level(model);
    model.using_gold_tolerances = gold_level > 0;
    let (tol_cn, tol_mc) = active_correction_tolerances(model);

    model.pack_xh();
    // The variables were set from `xh` before the solve (`unpack_xh`), which
    // zeroes `dxh_lnd`, `dxh_lnT`, `dxh_lnR`, `dxh_v`, `dxh_u`, and
    // `dxh_alpha_RTI` (`star/private/hydro_vars.f90:296-344`).
    model.aux.dxh_lnr.clear();
    model.aux.dxh_lnr.resize(nz, 0.0);
    model.aux.dxh_lnd.clear();
    model.aux.dxh_lnd.resize(nz, 0.0);
    model.aux.dxh_lnt.clear();
    model.aux.dxh_lnt.resize(nz, 0.0);
    model.aux.dxh_v.clear();
    model.aux.dxh_v.resize(nz, 0.0);
    model.aux.dxh_u.clear();
    model.aux.dxh_u.resize(nz, 0.0);
    model.aux.dxh_alpha_rti.clear();
    model.aux.dxh_alpha_rti.resize(nz, 0.0);
    let xh_start_buf = xh_start_slice(model).to_vec();
    let mut solver_dx = vec![0.0_f64; nz * nvar];
    for k in 0..nz {
        let h_base = k * nvar_hydro;
        let s_base = k * nvar;
        for j in 0..nvar_hydro {
            solver_dx[s_base + j] =
                model.xh[h_base + j] - xh_start_buf[h_base + j];
        }
    }
    if include_chem && model.species > 0 {
        let species = model.species;
        model.xa_sub_xa_start.resize(nz * species, 0.0);
        for k in 0..nz {
            let c_base = k * species;
            let s_base = k * nvar + nvar_hydro;
            for j in 0..species {
                let xs = model
                    .xa_start
                    .get(c_base + j)
                    .copied()
                    .unwrap_or(model.xa[c_base + j]);
                let dx_kj = model.xa[c_base + j] - xs;
                model.xa_sub_xa_start[c_base + j] = dx_kj;
                solver_dx[s_base + j] = dx_kj;
            }
        }
    } else {
        model.xa_sub_xa_start.clear();
    }

    let saved_doing_sbm = model.aux.doing_struct_burn_mix;
    // `iter = 0; s% solver_iter = iter` (`star/private/star_solver.f90:190-191`).
    model.aux.solver_iter = 0;
    // Upstream never clears `fixed_gradr_for_rest_of_solver_iters` here; the
    // only clear is `hydro_vars.f90:568-570` (#1516).
    model.aux.fixed_gradr_sticky.resize(nz, false);
    model.aux.doing_struct_burn_mix = true;

    let mut sys = HenyeySystem::new(0, 0, Vec::new());
    if let Err(e) = do_solver_equations(model, include_chem, &mut sys) {
        // `if (dbg_msg) write(*, *) 'solver failure: eval_equations returned
        // ierr', ierr` (`star/private/star_solver.f90:266-271`).
        if model.controls.report_solver_progress {
            if let Some(SolverIerr::Known(code)) = model.aux.solver_ierr {
                println!(
                    "{}",
                    list_text_int(
                        "solver failure: eval_equations returned ierr",
                        i64::from(code)
                    )
                );
            }
        }
        model.aux.doing_struct_burn_mix = saved_doing_sbm;
        model.xa_sub_xa_start.clear();
        return Err(e);
    }

    // `call sizequ(...)`; `if (ierr /= 0)` the solve fails with
    // `convergence_failure` (`star/private/star_solver.f90:274-280`).
    let sq = match sizequ(model, sys.nvar, &sys.equ) {
        Ok(sq) => sq,
        Err(e) => {
            model.aux.doing_struct_burn_mix = saved_doing_sbm;
            model.xa_sub_xa_start.clear();
            return Err(e);
        }
    };
    let (mut residual_norm, mut max_residual) = (sq.equ_norm, sq.equ_max);
    let init_resid_loc = sizequ_loc(&sq);
    let mut prog = SolverProgress::new(model);
    prog.set_resid(sq.equ_norm, sq.equ_max, sq.k_max, sq.j_max);
    if sq.ierr != 0 {
        model.aux.solver_ierr = Some(SolverIerr::Known(sq.ierr));
        // `star/private/star_solver.f90:276-277`.
        if prog.dbg_msg {
            println!(
                "{}",
                list_text_int(
                    "solver failure: sizequ returned ierr",
                    i64::from(sq.ierr)
                )
            );
        }
        model.aux.doing_struct_burn_mix = saved_doing_sbm;
        model.xa_sub_xa_start.clear();
        return Err(StarError::StepFailure(Box::new(build_step_failure_info(
            model,
            &sys,
            0,
            residual_norm,
            max_residual,
            0.0,
            0.0,
            None,
            format!("solver failure: sizequ returned ierr {}", sq.ierr),
        ))));
    }

    if crate::io::stepdump::active() {
        stepdump_call(model, &sys, residual_norm, max_residual, init_resid_loc);
    }

    // `set_param_defaults` writes the defaults into the controls
    // (`star/private/star_solver.f90:693-698`).
    model.with_internal_controls_diff(
        "star_solver:set_param_defaults:l693",
        "star/private/star_solver.f90:693-698",
        |c| {
            if c.corr_param_factor == 0.0 {
                c.corr_param_factor = 10.0;
            }
            if c.scale_max_correction == 0.0 {
                c.scale_max_correction = 1.0e99;
            }
            if c.corr_norm_jump_limit == 0.0 {
                c.corr_norm_jump_limit = 1.0e99;
            }
            if c.max_corr_jump_limit == 0.0 {
                c.max_corr_jump_limit = 1.0e99;
            }
        },
    );
    let corr_param_factor = model.controls.corr_param_factor;
    let scale_max_correction = model.controls.scale_max_correction;
    let corr_norm_jump_limit = model.controls.corr_norm_jump_limit;
    let max_corr_jump_limit = model.controls.max_corr_jump_limit;

    let mut min_corr_coeff = if model.solver_skip_global_corr_coeff_limit {
        1.0
    } else {
        model.controls.corr_coeff_limit
    };
    let max_tries = active_max_tries(model);
    let mut first_iter = true;
    let mut iter = 1_usize;
    // `iter = 1; s% solver_iter = iter` (`star/private/star_solver.f90:283-284`).
    model.aux.solver_iter = iter;
    let mut iter_used = 0_usize;
    let mut tiny_corr_cnt = 0_usize;
    let mut passed_tol_tests = false;
    let mut failure_detail = String::new();

    let mut correction_norm = 0.0_f64;
    let mut max_correction = 0.0_f64;
    let mut corr_norm_min = 1.0e99_f64;
    let mut max_corr_min = 1.0e99_f64;
    let mut resid_norm_min = 1.0e99_f64;
    let mut max_resid_min = 1.0e99_f64;
    let mut flailing = FlailingTracker::default();
    let mut last_corr_site: Option<(usize, usize, f64)> = None;

    let mut rhs_buf = Vec::with_capacity(nz * nvar);
    let mut grad_f = Vec::new();
    let mut dxsave = Vec::new();
    let mut trial_sys = HenyeySystem::new(0, 0, Vec::new());

    // `call write_msg(msg)` after an `oops` or a failed test
    // (`star/private/star_solver.f90:701-709, 1714-1788`); `$equ` is the
    // `equ` upstream holds at that point (`None` for a failed evaluation).
    macro_rules! write_msg {
        ($equ:expr, $msg:expr) => {
            if prog.dbg_msg {
                if let Err(e) = prog.write_msg(
                    model,
                    sys.nvar,
                    $equ,
                    &sys.x_scale,
                    tol_mc,
                    &mut flailing,
                    iter,
                    $msg,
                ) {
                    model.aux.doing_struct_burn_mix = saved_doing_sbm;
                    model.xa_sub_xa_start.clear();
                    return Err(e);
                }
            }
        };
    }

    // The iteration limit is tested only after an iteration has run
    // (`star_solver.f90:511`), so `max_tries == 0` still runs iteration 1.
    while !passed_tol_tests {
        iter_used = iter;
        model.total_num_solver_iterations += 1;

        // `star/private/star_solver.f90:304-329`.
        if prog.dbg_msg && first_iter {
            println!();
        }
        prog.max_resid_j = -1;
        prog.max_corr_j = -1;

        let (tol_rn, tol_mr) = active_residual_tolerances_with_gold(
            &model.controls,
            model.aux.doing_relax,
            gold_level,
            iter,
        );
        if prog.dbg_msg {
            let (it2, it3, ..) = residual_tolerance_schedule(
                &model.controls,
                model.aux.doing_relax,
                gold_level,
            );
            if iter >= it2 {
                if iter < it3 {
                    if iter == it2 {
                        println!(
                            "{}",
                            fmt1(
                                "tol2 residual tolerances: norm, max",
                                &[tol_rn, tol_mr]
                            )
                        );
                    }
                } else if iter == it3 {
                    println!(
                        "{}",
                        fmt1(
                            "tol3 residual tolerances: norm, max",
                            &[tol_rn, tol_mr]
                        )
                    );
                }
            } else if iter == 1 {
                println!(
                    "{}",
                    fmt2(
                        "solver_call_number",
                        model.solver_call_number as i64,
                        &[]
                    )
                );
                println!(
                    "{}",
                    fmt2("gold tolerances level", i64::from(gold_level), &[])
                );
                println!(
                    "{}",
                    fmt1("correction tolerances: norm, max", &[tol_cn, tol_mc])
                );
                println!(
                    "{}",
                    fmt1(
                        "tol1 residual tolerances: norm, max",
                        &[tol_rn, tol_mr]
                    )
                );
            }
        }

        // `call solver_test_partials(nvar, xder, ierr)` at the top of each
        // iteration (`star/private/star_solver.f90:332-337`).
        if crate::solver::test_partials::solver_test_partials_active(
            model, iter,
        ) {
            match crate::solver::test_partials::run_solver_test_partials(
                model,
                include_chem,
                &mut sys,
                &xh_start_buf,
                &mut solver_dx,
            ) {
                Ok(msg) => {
                    // `call write_msg(...)` (`star_solver.f90:334`): `equ`
                    // holds the failed evaluation.
                    if let Err(e) = prog.write_msg(
                        model,
                        sys.nvar,
                        None,
                        &sys.x_scale,
                        tol_mc,
                        &mut flailing,
                        iter,
                        &msg,
                    ) {
                        model.aux.doing_struct_burn_mix = saved_doing_sbm;
                        model.xa_sub_xa_start.clear();
                        return Err(e);
                    }
                    // `solver_test_partials` leaves its nonzero `ierr` in `ierr`
                    // (`star/private/star_solver.f90:332-337`); its value is not carried.
                    model.aux.solver_ierr = Some(SolverIerr::Unknown);
                    failure_detail = msg;
                    break;
                }
                Err(e) => {
                    model.aux.doing_struct_burn_mix = saved_doing_sbm;
                    model.xa_sub_xa_start.clear();
                    return Err(e);
                }
            }
        }

        // `s% num_solver_iterations` counts the iterations of this call
        // (`star/private/star_solver.f90:300, 339-344`).
        if model.model_number == 1 && iter > 60 && iter.is_multiple_of(10) {
            println!(
                "{}",
                list_text_int(
                    "first model is slow to converge: num tries",
                    iter as i64
                )
            );
        }

        if crate::io::stepdump::active() {
            stepdump_xtra_jacobian(model, &sys);
        }
        // `b1(i) = -equ1(i)` (`star/private/star_solver.f90:1010-1013`).
        if prog.dbg_msg {
            prog.b = Some(sys.equ.iter().map(|&r| -r).collect());
        }
        // `start_time` / `update_time(..., s% time_solver_matrix)` around
        // `factor_mtx` and `solve_mtx` (`star/private/star_solver.f90:
        // 1005-1041`).
        let timing_start = model.aux.timing.start_time();
        let solved = solve_linear_henyey_system(model, &sys, &mut rhs_buf);
        model.aux.timing.update_time(
            timing_start,
            crate::state::timing::TimeBucket::SolverMatrix,
        );
        let mut soln = match solved {
            Ok(v) => v,
            Err(LinearSolveFail::Fatal(e)) => {
                model.aux.doing_struct_burn_mix = saved_doing_sbm;
                model.xa_sub_xa_start.clear();
                return Err(e);
            }
            Err(LinearSolveFail::BadMatrix { info, detail }) => {
                // `star_solver.f90:347`: `write(err_msg, '(a, i5, 3x, a)') 'info', ierr, 'bad_matrix'`
                let oops_msg =
                    oops(model, &format!("info{info:>5}   bad_matrix"));
                // `solve_equ` leaves the factor's `info` in `ierr`
                // (`star/private/star_solver.f90:346-350, 1037-1066`).
                model.aux.solver_ierr = Some(
                    i32::try_from(info)
                        .map_or(SolverIerr::Unknown, SolverIerr::Known),
                );
                // `b(1:nvar,1:nz) = 0d0` after a failed solve
                // (`star/private/star_solver.f90:1040-1043`).
                if prog.dbg_msg {
                    prog.b = Some(vec![0.0; sys.equ.len()]);
                }
                write_msg!(Some(&sys.equ), &oops_msg);
                failure_detail = format!("{oops_msg} ({detail})");
                break;
            }
        };

        // `star/private/star_solver.f90:359-364`.
        let sb = match size_b(
            model,
            sys.nvar,
            &soln,
            &sys.x_scale,
            tol_mc,
            &mut flailing,
        ) {
            Ok(sb) => sb,
            Err(e) => {
                model.aux.doing_struct_burn_mix = saved_doing_sbm;
                model.xa_sub_xa_start.clear();
                return Err(e);
            }
        };
        // `sizeB` sets `max_zone`, `max_var` and `max_correction` first, and
        // leaves `correction_norm` unassigned on `ierr /= 0`
        // (`star/private/solver_support.f90:385-440`).
        if sb.ierr == 0 {
            prog.set_corr(
                sb.correction_norm,
                sb.max_correction,
                sb.max_zone,
                sb.max_var,
            );
        } else {
            let cn = prog.correction_norm;
            prog.set_corr(cn, sb.max_correction, sb.max_zone, sb.max_var);
        }
        if sb.ierr != 0 {
            // `sizeB` returns its `ierr` (`star/private/star_solver.f90:359-364`).
            model.aux.solver_ierr = Some(SolverIerr::Known(sb.ierr));
            failure_detail = oops(model, "correction rejected by sizeB");
            write_msg!(Some(&sys.equ), &failure_detail);
            break;
        }
        let (cn_raw, mc_raw) = (sb.correction_norm, sb.max_correction);
        let corr_argmax = (sb.max_zone > 0 && sb.max_var > 0)
            .then(|| (sb.max_zone - 1, sb.max_var - 1));
        correction_norm = cn_raw.abs();
        max_correction = mc_raw.abs();
        prog.correction_norm = correction_norm;
        // `star_solver.o:745d`: `minpd %xmm0, %xmm1` (`dst = *_min`, `src = curr`).
        corr_norm_min = f_min_mesa(corr_norm_min, correction_norm);
        max_corr_min = f_min_mesa(max_corr_min, max_correction);

        if !correction_norm.is_finite() || !max_correction.is_finite() {
            let oops_msg = oops(
                model,
                "bad result from sizeB -- correction info either NaN or Inf",
            );
            write_msg!(Some(&sys.equ), &oops_msg);
            if model.controls.stop_for_bad_nums {
                // `star/private/star_solver.f90:375-376`.
                println!("{}", fmt1("correction_norm", &[correction_norm]));
                println!("{}", fmt1("max_correction", &[mc_raw]));
                model.aux.doing_struct_burn_mix = saved_doing_sbm;
                model.xa_sub_xa_start.clear();
                return Err(fatal_bad_num_error(
                    "solver sizeB",
                    format!(
                        "correction_norm={correction_norm}, \
                         max_correction={max_correction}"
                    ),
                ));
            }
            failure_detail = String::from(
                "bad result from sizeB: correction info either NaN or Inf",
            );
            break;
        }
        // Written once sizeB has succeeded, as the MESA overlay does.
        // `mc_raw` is the signed `max_correction`
        // (`star/private/solver_support.f90:447, 492`); the solver uses its
        // magnitude (`star/private/star_solver.f90:367`).
        if crate::io::stepdump::active() {
            let signed_max = mc_raw;
            stepdump_line(
                model,
                sys.nvar,
                "CORR",
                &[iter as i64],
                &[cn_raw, signed_max],
                &stepdump_loc(corr_argmax),
            );
        }

        if !model.controls.ignore_too_large_correction
            && correction_norm
                > corr_param_factor * model.controls.scale_correction_norm
            && !model.doing_first_model_of_run
        {
            failure_detail = oops(model, "avg corr too large");
            write_msg!(Some(&sys.equ), &failure_detail);
            break;
        }

        let mut correction_factor = 1.0_f64;
        let mut temp_correction_factor = 1.0_f64;
        // `star_solver.o:74ff` (`star/private/star_solver.f90:394-413`).
        if correction_norm * correction_factor
            > model.controls.scale_correction_norm
        {
            correction_factor = f_min_mesa(
                model.controls.scale_correction_norm / correction_norm,
                correction_factor,
            );
        }
        if max_correction * correction_factor > scale_max_correction {
            temp_correction_factor = scale_max_correction / max_correction;
        }
        if iter > model.controls.solver_itermin_until_reduce_min_corr_coeff
            && min_corr_coeff == 1.0
            && model.controls.solver_reduced_min_corr_coeff < 1.0
        {
            min_corr_coeff = model.controls.solver_reduced_min_corr_coeff;
        }
        // `star_solver.o:7586, 758f, 7599`.
        correction_factor = f_max_mesa(correction_factor, min_corr_coeff);
        if !model
            .controls
            .ignore_min_corr_coeff_for_scale_max_correction
        {
            temp_correction_factor =
                f_max_mesa(temp_correction_factor, min_corr_coeff);
        }
        correction_factor =
            f_min_mesa(correction_factor, temp_correction_factor);

        apply_bdomain(
            model,
            sys.nvar,
            &xh_start_buf,
            &solver_dx,
            &sys.x_scale,
            &mut soln,
            &mut correction_factor,
        );

        let mut slope = 0.0_f64;
        if min_corr_coeff < 1.0 {
            grad_f.resize(sys.nz * sys.nvar, 0.0);
            if let Err(e) = block_multiply_xa(
                sys.nvar,
                sys.nz,
                &sys.lblk,
                &sys.dblk,
                &sys.ublk,
                &sys.equ,
                &mut grad_f,
            ) {
                failure_detail = format!("block_multiply_xa failed: {e}");
                break;
            }
            slope = eval_slope(sys.nvar, sys.nz, &grad_f, &soln);
            if !slope.is_finite() && model.controls.stop_for_bad_nums {
                // `star/private/star_solver.f90:430`.
                println!("{}", fmt1("slope", &[slope]));
                model.aux.doing_struct_burn_mix = saved_doing_sbm;
                model.xa_sub_xa_start.clear();
                return Err(fatal_bad_num_error(
                    "solver",
                    format!("slope = {slope}"),
                ));
            }
            if !slope.is_finite() || slope > 0.0 {
                slope = 0.0;
                min_corr_coeff = 1.0;
            }
        }
        prog.slope = slope;

        if crate::io::stepdump::active() {
            stepdump_line(
                model,
                sys.nvar,
                "NEWTON",
                &[iter as i64],
                &[min_corr_coeff, correction_factor, slope],
                &[],
            );
        }

        // `adjust_correction` (`star/private/star_solver.f90:737-951`).
        let skip_eval_f = min_corr_coeff == 1.0;
        // `adjust_correction` saves `dxsave` only when it evaluates `f`
        // and calls `apply_coeff(..., just_use_dx = skip_eval_f)`
        // (`star/private/star_solver.f90:771-779, 815`): with the line
        // search skipped, each try (including the model-1 rescue retries)
        // adds to the current `solver_dx`.
        let need_dxsave = !skip_eval_f;
        if need_dxsave {
            dxsave.clone_from(&solver_dx);
        }
        let fold = if skip_eval_f {
            0.0
        } else {
            let f0 = eval_f(sys.nvar, sys.nz, &sys.equ);
            if !f0.is_finite() {
                // `star/private/star_solver.f90:786-790`.
                if prog.dbg_msg {
                    println!(
                        "{}",
                        list_text_nonfinite(
                            "adjust_correction: eval_f(nvar,nz,equ)",
                            eval_f(sys.nvar, sys.nz, &sys.equ)
                        )
                    );
                }
                if model.controls.stop_for_bad_nums {
                    println!("{}", fmt1("f", &[f0]));
                    model.aux.doing_struct_burn_mix = saved_doing_sbm;
                    model.xa_sub_xa_start.clear();
                    return Err(fatal_bad_num_error(
                        "solver adjust_correction",
                        format!("f = {f0}"),
                    ));
                }
                // `write(err_msg,*)` is list-directed: a leading blank
                // (`star/private/star_solver.f90:785`).
                // `ierr = -1` (`star/private/star_solver.f90:784`).
                model.aux.solver_ierr = Some(SolverIerr::Known(-1));
                failure_detail =
                    oops(model, " adjust_correction failed in eval_f");
                write_msg!(Some(&sys.equ), &failure_detail);
                break;
            }
            f0
        };
        if crate::io::stepdump::active() {
            stepdump_line(
                model,
                sys.nvar,
                "FOLD",
                &[iter as i64],
                &[fold],
                &[],
            );
        }

        // `star_solver.o:76eb`: `minsd %xmm2, %xmm1` (`dst = min_corr_coeff`).
        let eff_min_coeff = f_min_mesa(min_corr_coeff, correction_factor);
        let mut alam = correction_factor;
        let mut first_time = true;
        let mut f2 = 0.0_f64;
        let mut alam2 = 0.0_f64;
        let mut accepted_coeff: Option<f64> = None;
        let mut adjust_err = String::new();
        let mut adjust_err_detail = String::new();
        // State of the last search iteration, for the exhausted-search exit
        // (`star_solver.f90:944-951`).
        let mut last_coeff_try = 0.0_f64;
        let mut last_eval_ok = false;
        let mut adjust_equ_failed = false;

        for adj_iter in 1..=1000_usize {
            // `star_solver.o:7727`: `maxsd %xmm2, %xmm1` (`dst = eff_min_coeff`, `src = alam`).
            let coeff_try = f_max_mesa(eff_min_coeff, alam);
            prog.coeff = coeff_try;
            model.solver_adjust_iter = adj_iter;
            last_coeff_try = coeff_try;
            last_eval_ok = false;
            apply_coeff(
                sys.nvar,
                sys.nz,
                &dxsave,
                &soln,
                &sys.x_scale,
                coeff_try,
                !need_dxsave,
                &mut solver_dx,
            );

            // `star/private/solver_support.f90:111-117`.
            let eq_res = crate::controls::output::report_result_ierr(
                model.controls.output.report_ierr,
                set_solver_vars(
                    model,
                    include_chem,
                    &xh_start_buf,
                    &mut solver_dx,
                ),
            )
            .and_then(|()| {
                do_solver_equations(model, include_chem, &mut trial_sys)
            });

            if let Err(e) = eq_res {
                if !e.is_retriable() {
                    model.aux.doing_struct_burn_mix = saved_doing_sbm;
                    model.xa_sub_xa_start.clear();
                    return Err(e);
                }
                // `set_solver_vars` runs inside `eval_equations` upstream
                // (`star/private/solver_support.f90:109-118`), so its failure
                // is an `eval_equations` ierr too (-1, as above).
                model.aux.solver_ierr = Some(SolverIerr::Known(-1));
                // `star/private/star_solver.f90:819`: rescue only the
                // first step of a newly created model. `model_number`
                // is already `model_number_old + 1` during the solve
                // (`star/private/evolve.f90:2012`).
                if alam > eff_min_coeff && model.model_number == 1 {
                    // `star_solver.o:792b`: `maxsd %xmm1, %xmm2` (`dst = alam/10`).
                    alam = f_max_mesa(alam / 10.0, eff_min_coeff);
                    continue;
                }
                // `write(err_msg,*)`: list-directed, so a leading blank
                // (`star/private/star_solver.f90:826`).
                adjust_err =
                    String::from(" adjust_correction failed in eval_equations");
                // `if (dbg_msg .or. dbg_adjust) write(*,2) 'adjust_correction:
                // eval_equations returned ierr', ierr, min_corr_coeff,
                // max_corr_coeff` (`star/private/star_solver.f90:827-829`).
                if prog.dbg_msg {
                    if let Some(SolverIerr::Known(code)) = model.aux.solver_ierr
                    {
                        println!(
                            "{}{:>12}{}{}",
                            spyres_kap::op_mono::fortran_write::a55(
                                "adjust_correction: eval_equations returned ierr"
                            ),
                            code,
                            spyres_kap::op_mono::fortran_write::d26_16(
                                eff_min_coeff
                            ),
                            spyres_kap::op_mono::fortran_write::d26_16(
                                correction_factor
                            ),
                        );
                    } else {
                        model.aux.doing_struct_burn_mix = saved_doing_sbm;
                        model.xa_sub_xa_start.clear();
                        return Err(StarError::InvalidInput(String::from(
                            "adjust_correction: the eval_equations ierr that \
                             report_solver_progress prints is not known on \
                             this path (star/private/star_solver.f90:827-829)",
                        )));
                    }
                }
                adjust_err_detail =
                    format!("adjust_correction failed in eval_equations: {e}");
                adjust_equ_failed = true;
                break;
            }

            last_eval_ok = true;

            if eff_min_coeff == 1.0 {
                std::mem::swap(&mut sys, &mut trial_sys);
                accepted_coeff = Some(coeff_try);
                break;
            }

            let f = eval_f(trial_sys.nvar, trial_sys.nz, &trial_sys.equ);
            if !f.is_finite() {
                if model.controls.stop_for_bad_nums {
                    // `star/private/star_solver.f90:847`.
                    println!("{}", fmt1("f", &[f]));
                    model.aux.doing_struct_burn_mix = saved_doing_sbm;
                    model.xa_sub_xa_start.clear();
                    return Err(fatal_bad_num_error(
                        "solver adjust_correction eval_f",
                        format!("f = {f}"),
                    ));
                }
                if alam > eff_min_coeff {
                    // `star_solver.o:792b`: `maxsd %xmm1, %xmm2` (`dst = alam/10`).
                    alam = f_max_mesa(alam / 10.0, eff_min_coeff);
                    continue;
                }
                adjust_err = String::from("equ norm is NaN or other bad num");
                break;
            }

            // `star_solver.o:808a`: `maxsd %xmm3, %xmm1` (`dst = fold + alf*coeff*slope`).
            let f_target =
                f_max_mesa(fold + 1.0e-2 * coeff_try * slope, 0.5 * fold);
            if crate::io::stepdump::active() {
                stepdump_line(
                    model,
                    trial_sys.nvar,
                    "TRY",
                    &[iter as i64, adj_iter as i64],
                    &[alam, coeff_try, f, f_target],
                    &[],
                );
            }
            if f <= f_target || alam <= eff_min_coeff {
                std::mem::swap(&mut sys, &mut trial_sys);
                accepted_coeff = Some(coeff_try);
                break;
            }

            let next_alam = next_line_search_alam(
                first_time,
                slope,
                f,
                fold,
                f2,
                alam,
                alam2,
                eff_min_coeff,
            );
            first_time = false;
            alam2 = alam;
            f2 = f;
            alam = next_alam;
        }

        // Exhausting all 1000 search iterations is not an error upstream:
        // the loop ends with `ierr = 0` after the last trial, `solver_dx` is
        // restored from `dxsave` and the solve continues with the last
        // `coeff` and the residuals of the last trial
        // (`star_solver.f90:944-951`).
        if accepted_coeff.is_none() && adjust_err.is_empty() {
            if last_eval_ok {
                if need_dxsave {
                    solver_dx.clone_from(&dxsave);
                }
                std::mem::swap(&mut sys, &mut trial_sys);
                accepted_coeff = Some(last_coeff_try);
            } else {
                // The last trial was a model-1 rescue retry whose equations
                // were not evaluated; upstream continues with whatever the
                // failed evaluation left in `equ` (undefined behaviour).
                adjust_err =
                    String::from(" adjust_correction failed in eval_equations");
                adjust_err_detail = String::from(
                    "adjust_correction exhausted after a failed evaluation",
                );
                adjust_equ_failed = true;
            }
        }

        let Some(coeff) = accepted_coeff else {
            if !skip_eval_f {
                solver_dx.clone_from(&dxsave);
            }
            let trace_model = model.model_number;
            if crate::io::step_trace::enabled(trace_model) {
                if let Some((k_max, _, eq_name, var_name, v_max)) =
                    worst_residual_site(model, &sys)
                {
                    let mut jl = crate::io::step_trace::JsonLine::new(
                        "solver_line_search_failed",
                    );
                    jl.field_usize("model", trace_model);
                    jl.field_f64("dt", model.dt);
                    jl.field_usize("iter", iter);
                    jl.field_f64("rnorm", residual_norm);
                    jl.field_f64("rmax", max_residual);
                    jl.field_usize("zone", k_max);
                    jl.field_str("eq", &eq_name);
                    jl.field_str("var", &var_name);
                    jl.field_f64("val", v_max);
                    jl.emit();
                }
            }
            // `adjust_correction` returns `ierr /= 0` on every failure: the
            // `eval_equations` ierr (already in `solver_ierr`) or `ierr = -1`
            // for a bad `equ` norm (`star/private/star_solver.f90:817-860`).
            if model.aux.solver_ierr.is_none() {
                model.aux.solver_ierr = Some(SolverIerr::Known(-1));
            }
            let oops_msg = if adjust_err.is_empty() {
                oops(
                    model,
                    &format!("adjust_correction exhausted at iteration {iter}"),
                )
            } else {
                oops(model, &adjust_err)
            };
            // `equ` holds the last trial: a failed evaluation, or the trial
            // whose norm was bad (`star/private/star_solver.f90:817-860`).
            if adjust_equ_failed {
                write_msg!(None, &oops_msg);
            } else {
                write_msg!(Some(&trial_sys.equ), &oops_msg);
            }
            failure_detail = if adjust_err_detail.is_empty() {
                oops_msg
            } else {
                adjust_err_detail
            };
            break;
        };
        // `s% solver_adjust_iter = 0` (`star/private/star_solver.f90:450`).
        model.solver_adjust_iter = 0;

        if coeff > model.controls.tiny_corr_factor * min_corr_coeff
            || min_corr_coeff >= 1.0
        {
            tiny_corr_cnt = 0;
        } else {
            tiny_corr_cnt += 1;
        }

        // `star/private/star_solver.f90:461-465`.
        let sq = match sizequ(model, sys.nvar, &sys.equ) {
            Ok(sq) => sq,
            Err(e) => {
                model.aux.doing_struct_burn_mix = saved_doing_sbm;
                model.xa_sub_xa_start.clear();
                return Err(e);
            }
        };
        prog.set_resid(sq.equ_norm, sq.equ_max, sq.k_max, sq.j_max);
        if sq.ierr != 0 {
            model.aux.solver_ierr = Some(SolverIerr::Known(sq.ierr));
            failure_detail = oops(model, "sizequ returned ierr");
            write_msg!(Some(&sys.equ), &failure_detail);
            break;
        }
        let (rn_raw, mr_raw, resid_loc) =
            (sq.equ_norm, sq.equ_max, sizequ_loc(&sq));
        if !rn_raw.is_finite() {
            failure_detail =
                oops(model, "residual_norm is a bad number (NaN or Infinity)");
            write_msg!(Some(&sys.equ), &failure_detail);
            if model.controls.stop_for_bad_nums {
                // `star/private/star_solver.f90:470`.
                println!("{}", fmt1("residual_norm", &[rn_raw]));
                model.aux.doing_struct_burn_mix = saved_doing_sbm;
                model.xa_sub_xa_start.clear();
                return Err(fatal_bad_num_error(
                    "solver",
                    format!("residual_norm={rn_raw}"),
                ));
            }
            break;
        }
        if !mr_raw.is_finite() {
            failure_detail =
                oops(model, "max_residual is a bad number (NaN or Infinity)");
            write_msg!(Some(&sys.equ), &failure_detail);
            if model.controls.stop_for_bad_nums {
                // `star/private/star_solver.f90:479`.
                println!("{}", fmt1("max_residual", &[mr_raw]));
                model.aux.doing_struct_burn_mix = saved_doing_sbm;
                model.xa_sub_xa_start.clear();
                return Err(fatal_bad_num_error(
                    "solver",
                    format!("max_residual={mr_raw}"),
                ));
            }
            break;
        }
        // Written once sizequ has succeeded, as the MESA overlay does.
        if crate::io::stepdump::active() {
            stepdump_line(
                model,
                sys.nvar,
                "RESID",
                &[iter as i64],
                &[coeff, rn_raw, mr_raw],
                &stepdump_loc(resid_loc),
            );
        }
        residual_norm = rn_raw.abs();
        max_residual = mr_raw.abs();
        prog.residual_norm = residual_norm;
        prog.max_residual = max_residual;
        model.residual_norm = residual_norm;
        model.max_residual = max_residual;
        // `star_solver.o:7c36, 7c3a`: `minsd curr, *_min`.
        resid_norm_min = f_min_mesa(resid_norm_min, residual_norm);
        max_resid_min = f_min_mesa(max_resid_min, max_residual);

        let trace_model = model.model_number;
        if crate::io::step_trace::enabled(trace_model) {
            let (kz, eqi, eq_n, var_n, vmax) = worst_residual_site(model, &sys)
                .unwrap_or((0, 0, String::new(), String::new(), 0.0));
            let (ckz, cvi) = corr_argmax.unwrap_or((0, 0));
            let cvar_n = model.layout.variable_name(cvi, &model.iso_names);
            let mut jl = crate::io::step_trace::JsonLine::new("solver_iter");
            jl.field_usize("model", trace_model);
            jl.field_usize("iter", iter);
            jl.field_f64("coeff", coeff);
            jl.field_f64("rnorm", residual_norm);
            jl.field_f64("rmax", vmax);
            jl.field_usize("rzone", kz);
            jl.field_usize("req_idx", eqi);
            jl.field_str("req", &eq_n);
            jl.field_str("rvar", &var_n);
            jl.field_f64("cnorm", correction_norm);
            jl.field_f64("cmax", max_correction);
            jl.field_usize("czone", ckz);
            jl.field_str("cvar", &cvar_n);
            jl.emit();
        }

        let disabled_resid_tests = tol_mr > 1.0e2 && tol_rn > 1.0e2;
        let pass_resid_tests = !disabled_resid_tests
            && max_residual <= tol_mr
            && residual_norm <= tol_rn;
        let pass_corr_without_coeff =
            max_correction <= tol_mc && correction_norm <= tol_cn;
        let pass_corr_with_coeff = max_correction <= tol_mc * coeff
            && correction_norm <= tol_cn * coeff;
        passed_tol_tests = (pass_resid_tests && pass_corr_with_coeff)
            || (disabled_resid_tests && pass_corr_without_coeff);

        last_corr_site = if pass_resid_tests || disabled_resid_tests {
            corr_argmax.map(|(z, v)| {
                (z, v, soln.get(z * sys.nvar + v).copied().unwrap_or(0.0))
            })
        } else {
            None
        };

        if !passed_tol_tests {
            if iter >= max_tries {
                let msg = get_message(
                    correction_norm,
                    tol_cn,
                    max_correction,
                    tol_mc,
                    residual_norm,
                    tol_rn,
                    max_residual,
                    tol_mr,
                    coeff,
                );
                let full_msg = format!("{} -- give up", msg.trim_end());
                if model.retry_message.trim().is_empty() {
                    model.retry_message = format!("{full_msg} in solver");
                }
                write_msg!(Some(&sys.equ), &full_msg);
                // `star/private/star_solver.f90:517-536`.
                for line in give_up_lines(
                    model.model_number as i64,
                    pass_resid_tests,
                    disabled_resid_tests,
                    residual_norm,
                    tol_rn,
                    max_residual,
                    tol_mr,
                    correction_norm,
                    tol_cn,
                    max_correction,
                    tol_mc,
                    coeff,
                ) {
                    println!("{line}");
                }
                failure_detail = format!(
                    "solver did not converge within {iter} iterations ({full_msg})"
                );
                break;
            } else if !first_iter && !model.doing_first_model_of_run {
                if correction_norm > corr_norm_jump_limit * corr_norm_min {
                    failure_detail = oops(model, "avg correction jumped");
                    write_msg!(Some(&sys.equ), &failure_detail);
                    break;
                } else if residual_norm
                    > model.controls.resid_norm_jump_limit * resid_norm_min
                {
                    failure_detail = oops(model, "avg residual jumped");
                    write_msg!(Some(&sys.equ), &failure_detail);
                    break;
                } else if max_correction > max_corr_jump_limit * max_corr_min {
                    failure_detail = oops(model, "max correction jumped");
                    write_msg!(Some(&sys.equ), &failure_detail);
                    break;
                } else if max_residual
                    > model.controls.max_resid_jump_limit * max_resid_min
                {
                    failure_detail = oops(model, "max residual jumped");
                    write_msg!(Some(&sys.equ), &failure_detail);
                    break;
                } else if tiny_corr_cnt >= model.controls.tiny_corr_coeff_limit
                    && min_corr_coeff < 1.0
                {
                    failure_detail = oops(model, "tiny corrections");
                    write_msg!(Some(&sys.equ), &failure_detail);
                    break;
                }
            // `star_solver.o:9059`: `minsd min_corr_coeff, correction_factor`.
            } else if !model.doing_first_model_of_run
                && coeff < f_min_mesa(correction_factor, min_corr_coeff)
            {
                failure_detail = oops(model, "coeff too small");
                write_msg!(Some(&sys.equ), &failure_detail);
                break;
            }
        }

        // `star/private/star_solver.f90:568-579`.
        if prog.dbg_msg {
            let msg = if !passed_tol_tests {
                get_message(
                    correction_norm,
                    tol_cn,
                    max_correction,
                    tol_mc,
                    residual_norm,
                    tol_rn,
                    max_residual,
                    tol_mr,
                    coeff,
                )
            } else if iter < model.controls.solver_itermin {
                "iter < itermin"
            } else {
                "okay!"
            };
            write_msg!(Some(&sys.equ), msg);
        }

        if passed_tol_tests && iter + 1 < max_tries {
            let itermin = model.controls.solver_itermin;
            if force_another_iteration(model, iter, itermin) {
                passed_tol_tests = false;
                tiny_corr_cnt = 0;
                corr_norm_min = 1.0e99;
                resid_norm_min = 1.0e99;
                max_corr_min = 1.0e99;
                max_resid_min = 1.0e99;
            }
        }

        if model.controls.use_other_solver_monitor {
            if let Some(monitor) = model.aux.other_solver_monitor.clone() {
                if let Err(e) = monitor.call(
                    model,
                    iter,
                    passed_tol_tests,
                    correction_norm,
                    mc_raw,
                    residual_norm,
                    max_residual,
                ) {
                    if !e.is_retriable() {
                        model.aux.doing_struct_burn_mix = saved_doing_sbm;
                        model.xa_sub_xa_start.clear();
                        return Err(e);
                    }
                    // The hook's `ierr` (`star/private/star_solver.f90:601-605`)
                    // is the code it stored in `aux.solver_ierr`, if any.
                    if !matches!(
                        model.aux.solver_ierr,
                        Some(SolverIerr::Known(_))
                    ) {
                        model.aux.solver_ierr = Some(SolverIerr::Unknown);
                    }
                    failure_detail = oops(model, "other_solver_monitor");
                    write_msg!(Some(&sys.equ), &failure_detail);
                    passed_tol_tests = false;
                    break;
                }
            }
        }

        iter += 1;
        // `s% solver_iter = iter` (`star/private/star_solver.f90:609-610`).
        model.aux.solver_iter = iter;
        first_iter = false;
    }

    model.aux.doing_struct_burn_mix = saved_doing_sbm;
    model.xa_sub_xa_start.clear();

    // `star/private/star_solver.f90:614-616`.
    if passed_tol_tests
        && max_residual > model.controls.warning_limit_for_max_residual
    {
        println!(
            "{}",
            fmt2(
                "WARNING: max_residual > warning_limit_for_max_residual",
                model.model_number as i64,
                &[max_residual, model.controls.warning_limit_for_max_residual]
            )
        );
    }

    if passed_tol_tests {
        if let Err(msg) = check_after_converge(model) {
            passed_tol_tests = false;
            failure_detail = msg;
        } else if model.controls.rti_flag {
            if let Err(e) = rti_check_after_converge(model) {
                passed_tol_tests = false;
                failure_detail =
                    format!("RTI_check_after_converge failed: {e}");
            }
        }
    }

    let trace_model = model.model_number;
    if crate::io::step_trace::enabled(trace_model) {
        if let Some((k_max, i_max, eq_name, var_name, v_max)) =
            worst_residual_site(model, &sys)
        {
            let (tol_rn, tol_mr) = active_residual_tolerances_with_gold(
                &model.controls,
                model.aux.doing_relax,
                gold_level,
                iter_used.max(1),
            );
            let mut jl = crate::io::step_trace::JsonLine::new("solver");
            jl.field_usize("model", trace_model);
            jl.field_f64("dt", model.dt);
            jl.field_usize("nz", sys.nz);
            jl.field_bool("converged", passed_tol_tests);
            jl.field_usize("iters", iter_used);
            jl.field_f64("rnorm", residual_norm);
            jl.field_f64("tol_rn", tol_rn);
            jl.field_f64("rmax", v_max);
            jl.field_f64("tol_mr", tol_mr);
            jl.field_usize("zone", k_max);
            jl.field_usize("equ_idx", i_max);
            jl.field_str("eq", &eq_name);
            jl.field_str("var", &var_name);
            jl.field_f64("val", v_max);
            jl.field_usize("nvar_hydro", model.layout.nvar_hydro);
            jl.field_f64("cnorm", correction_norm);
            jl.field_f64("tol_cn", tol_cn);
            jl.field_f64("cmax", max_correction);
            jl.field_f64("tol_mc", tol_mc);
            jl.emit();
        }
    }

    if !passed_tol_tests {
        return Err(StarError::StepFailure(Box::new(build_step_failure_info(
            model,
            &sys,
            iter_used,
            residual_norm,
            max_residual,
            correction_norm,
            max_correction,
            last_corr_site,
            failure_detail,
        ))));
    }

    // The last action of a converged solve evaluated the accepted state, and
    // upstream's `set_hydro_vars` ends with `s% need_to_setvars = .false.`
    // (`star/private/hydro_vars.f90:653`), so `set_final_vars` skips the
    // basic, micro and MLT variables (`hydro_vars.f90:129-135`).
    model.aux.need_to_setvars = false;
    Ok(HenyeySolverReport {
        converged: true,
        iterations: iter_used,
        residual_norm,
        max_residual,
        correction_norm,
        max_correction,
    })
}
