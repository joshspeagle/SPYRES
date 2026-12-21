// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled and thresholded operator-split structure-burn-mix driver
//! (`do_struct_burn_mix`), implicit tridiagonal species diffusion
//! (`solve_composition_diffusion`), and substepped rotational angular momentum
//! diffusion (`solve_omega_mix`) corresponding to
//! `star/private/struct_burn_mix.f90` and `star/private/solve_omega_mix.f90`.
//!
//! # Thresholded Operator-Split vs. Coupled Burn + Mix
//! Following upstream `struct_burn_mix.f90:33-224`:
//! 1. **Optional High-$T$ 1-Zone Burn (`op_split_burn_zones`)**: When
//!    `op_split_burn && do_burn`, zones with $T_{\mathrm{start},k} \ge
//!    \mathrm{op\_split\_burn\_min\_T}$ (`2e9` K default) integrate the reaction
//!    network over $[0, \Delta t]$ in parallel (`burn_1_zone` or variable-$T$
//!    `burn_1_zone_const_density`), updating `xa` and `burn_avg_epsnuc` and
//!    refreshing EOS/opacity (`non_epsnuc_energy_change_from_split_burn`), while
//!    cooler zones ($T_{\mathrm{start},k} < \mathrm{op\_split\_burn\_min\_T}$)
//!    remain coupled in the Henyey system.
//! 2. **Fixed Start-of-Step Convective Coupling (`sig`)**: Evaluates glitch
//!    cleanup, sub-cell convective boundaries, overshooting, and Lagrangian face
//!    coupling $\sigma_k$ once before `save_start_values`.
//! 3. **Coupled Henyey Solve**: Solves the `(nvar_hydro + species)` block-tridiagonal
//!    system when `(do_burn || do_mix) && species > 0`, or `nvar_hydro` when
//!    neither burning nor mixing is active.

use rayon::prelude::*;
use spyres_chem::NUM_CATEGORIES;
use spyres_const::LN10;
use spyres_eos::I_ETA;
use spyres_net::{
    burn_1_zone_const_density_with_screening, burn_1_zone_with_screening,
    Burn1ZoneInput, BurnConstDensityInput,
};

use crate::controls::StarError;
use crate::micro::micro::resolve_model_net;
use crate::micro::net::eval_zone_eps_nuc_categories;
use crate::mix::mix_info::{
    apply_min_d_mix_floor, compute_convection_sigmas,
    locate_convection_boundaries,
};
use crate::mix::overshoot::{apply_overshoot_configs, OvershootConfig};
use crate::solver::henyey::{solve_henyey_step, HenyeySolverReport};
use crate::state::aux_hooks::ResultReason;
use crate::state::hydro_state::SolverIerr;
use crate::state::model::StarModel;

#[inline]
fn set_nonzero_ierr_if_retriable(model: &mut StarModel, err: &StarError) {
    if err.is_retriable() {
        model.aux.step_hist.result_reason = ResultReason::NonzeroIerr;
    }
}

/// The error that carries a non-`keep_going` result of
/// `other_before_struct_burn_mix` or `other_after_struct_burn_mix` out of the
/// step (`do_step_part2 = do_struct_burn_mix(...)`,
/// `star/private/evolve.f90:678-680`): `retry` is a retriable failure that
/// leaves `result_reason` alone, `redo` sets `aux.struct_burn_mix_redo` for
/// the step driver, and `terminate` ends the run with the hook's
/// termination code. `keep_going` is not an error and must not be passed.
pub(crate) fn struct_burn_mix_directive_error(
    model: &mut StarModel,
    directive: crate::inlist::runner::ExtrasDirective,
    hook: &str,
) -> StarError {
    use crate::inlist::runner::ExtrasDirective;
    match directive {
        ExtrasDirective::KeepGoing => StarError::InvalidInput(format!(
            "{hook}: keep_going is not a step failure"
        )),
        ExtrasDirective::Retry => {
            StarError::ConvergenceFailure(format!("{hook} returned retry"))
        }
        ExtrasDirective::Redo => {
            model.aux.struct_burn_mix_redo = true;
            StarError::ConvergenceFailure(format!("{hook} returned redo"))
        }
        ExtrasDirective::Terminate(reason) => StarError::Terminated {
            model_number: model.model_number_old + 1,
            reason,
        },
        ExtrasDirective::TerminateBlank => {
            model.aux.step_hist.termination_code = Some(String::new());
            StarError::Terminated {
                model_number: model.model_number_old + 1,
                reason: String::new(),
            }
        }
        ExtrasDirective::Error(msg) => StarError::ConvergenceFailure(msg),
    }
}

/// Maps a `solve_henyey_step` outcome onto upstream `do_solver`
/// `result_reason` codes (`star/private/struct_burn_mix.f90:571-611`).
///
/// - `hydro_solver_step` returning `ierr /= 0` gives `nonzero_ierr`
///   (`:571-583`): the solver left a nonzero `ierr` in `aux.solver_ierr`
///   (a failed evaluation, a bad matrix, `sizequ`/`sizeB`, a failed
///   `adjust_correction`, `solver_test_partials` or `other_solver_monitor`).
/// - Otherwise a solve that did not converge, or failed
///   `check_after_converge` or `RTI_check_after_converge`, gives
///   `hydro_failed_to_converge` (`:592-600`).
/// - Non-retriable `StarError` variants (`InvalidInput`, `IoError`,
///   `Terminated`) return `None` without touching `result_reason` or
///   `dt_why_retry_count`.
fn classify_henyey_retry_reason(
    res: &Result<HenyeySolverReport, StarError>,
    solver_ierr: Option<SolverIerr>,
) -> Option<ResultReason> {
    match res {
        Ok(rep) if rep.converged => None,
        Err(e) if !e.is_retriable() => None,
        _ if solver_ierr.is_some() => Some(ResultReason::NonzeroIerr),
        _ => Some(ResultReason::HydroFailedToConverge),
    }
}

/// The `if (report)` writes of `do_solver` after `hydro_solver_step`
/// (`star/private/struct_burn_mix.f90:571-611`). `report` is an unset
/// logical of `do_solver_converge` (`:374`) that the stored MESA 26.4.1
/// terminal logs show reading as true (#1695), so both blocks print.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when upstream would print a nonzero
/// `ierr` whose value SPYRES does not carry.
fn write_do_solver_report(
    model: &StarModel,
    reason: ResultReason,
) -> Result<(), StarError> {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let nz = model.nz;
    if reason == ResultReason::NonzeroIerr {
        let Some(SolverIerr::Known(code)) = model.aux.solver_ierr else {
            return Err(StarError::InvalidInput(String::from(
                "do_solver: the hydro_solver_step ierr that the report lines \
                 print is not known on this path \
                 (star/private/struct_burn_mix.f90:571-578, #1695)",
            )));
        };
        // List-directed writes (`:572-576`).
        let lt = crate::solver::progress::list_text_int;
        println!("{}", lt("hydro_solver_step returned ierr", i64::from(code)));
        println!("{}", lt("s% model_number", model.model_number as i64));
        println!("{}", lt("nz", nz as i64));
        println!("{}", lt("s% num_retries", model.num_retries as i64));
        println!();
    } else {
        // Formats `2` and `1` (`:602-611`).
        println!("{}", a55("solver rejected trial model"));
        println!("{}{:>12}", a55("s% model_number"), model.model_number);
        println!(
            "{}{:>12}",
            a55("s% solver_call_number"),
            model.solver_call_number
        );
        println!("{}{:>12}", a55("nz"), nz);
        println!("{}{:>12}", a55("s% num_retries"), model.num_retries);
        println!("{}{}", a55("dt"), d26_16(model.dt));
        println!(
            "{}{}",
            a55("log dt/secyer"),
            d26_16(spyres_math::log10(model.dt / spyres_const::SECYER))
        );
        println!();
    }
    Ok(())
}

struct SplitZoneOutcome {
    k: usize,
    xa_after: Vec<f64>,
    dxdt_split: Vec<f64>,
    avg_epsnuc: f64,
    eps_neu_total: f64,
    eps_cats: [f64; NUM_CATEGORIES],
    naccpt: usize,
    /// `Some(lnT)` after the constant-density burn: `store_lnT_in_xh` and
    /// `get_T_and_lnT_from_xh` restore `lnT` and `T`
    /// (`struct_burn_mix.f90:1075-1076`).
    restore_ln_t: Option<f64>,
}

/// Integrates the 1-zone nuclear reaction network over $[0, \Delta t]$ in
/// parallel across all zones with $T_{\mathrm{start},k} \ge
/// \mathrm{op\_split\_burn\_min\_T}$ (`do_burn` and `burn1_zone` in
/// `star/private/struct_burn_mix.f90:819-1151`).
///
/// Cooler zones ($T_{\mathrm{start},k} < \mathrm{op\_split\_burn\_min\_T}$) set
/// `burn_avg_epsnuc[k] = 0` and retain their coupled `do_net` rates and
/// Jacobians for the subsequent Henyey solve.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if 1-zone integration fails.
pub fn op_split_burn_zones(
    model: &mut StarModel,
    dt: f64,
) -> Result<(), StarError> {
    // `start_time` / `update_time(..., s% time_solve_burn)` (`star/private/struct_burn_mix.f90:877, 921`).
    let timing_start = model.aux.timing.start_time();
    let timed = op_split_burn_zones_timed_body(model, dt);
    model.aux.timing.update_time(
        timing_start,
        crate::state::timing::TimeBucket::SolveBurn,
    );
    timed
}

/// The body of [`op_split_burn_zones`], between its timers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn op_split_burn_zones_timed_body(
    model: &mut StarModel,
    dt: f64,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if nz == 0 || species == 0 {
        return Ok(());
    }
    if model.aux.burn_avg_epsnuc.len() != nz {
        model.aux.burn_avg_epsnuc.resize(nz, 0.0);
    }
    if model.aux.burn_num_iters.len() != nz {
        model.aux.burn_num_iters.resize(nz, 0);
    }
    if model.aux.eps_nuc_categories.len() != nz {
        model
            .aux
            .eps_nuc_categories
            .resize(nz, [0.0; NUM_CATEGORIES]);
    }
    let eps_nuc_factor = model.controls.eps_nuc_factor;
    let dxdt_nuc_factor = model.controls.dxdt_nuc_factor;
    if eps_nuc_factor == 0.0 && dxdt_nuc_factor == 0.0 {
        // `star/private/struct_burn_mix.f90:832-838`: zero `eps_nuc`,
        // `burn_num_iters`, and `burn_avg_epsnuc` (`max_burn_correction` at
        // `:837` is not stored on `HydroAuxState`).
        model.eps_nuc[..nz].fill(0.0);
        model.aux.burn_num_iters[..nz].fill(0);
        model.aux.burn_avg_epsnuc[..nz].fill(0.0);
        return Ok(());
    }
    if dt <= 0.0 {
        return Ok(());
    }
    // `get_screening_mode` fails: `report_ierr` write and `ierr`
    // (`star/private/struct_burn_mix.f90:848-853`).
    if let Some(name) = crate::micro::net::unknown_screening_mode(model) {
        if model.controls.output.report_ierr {
            println!(" unknown string for screening_mode: {name}");
        }
        return Err(StarError::MicrophysicsError(format!(
            "do_burn: unknown string for screening_mode: {name} \
             (star/private/struct_burn_mix.f90:848-853)"
        )));
    }
    let net_info = resolve_model_net(model)?;
    // The split burn's rate evaluations write the high-T rates warning when
    // it is on (`rates/private/rates_support.f90:90-93`).
    crate::micro::net::sync_rates_warning(model);

    let min_t_split = model.controls.op_split_burn_min_t;
    let min_t_var = model.controls.op_split_burn_min_t_for_variable_t_solver;
    let max_logt = model.controls.max_logt_for_net;
    let max_abar = model.controls.max_abar_for_burning;
    let max_abs_eps_nuc = model.controls.max_abs_eps_nuc;
    let screening_mode = model.controls.screening_mode;
    // `get_screening_mode` (`star/private/struct_burn_mix.f90:848`,
    // `net.f90:562-575`) and the `rates_other_screening` routine the latest
    // `do_net` installed (`net.f90:79-82`): the hook screens every rate of
    // the split burn and of its trailing `do1_net` when it is installed.
    let other_screening = crate::micro::other_hooks::other_screening_for(model);
    let other_dyn: Option<&dyn spyres_rates::OtherScreening> =
        other_screening.as_ref().map(|h| h.0.as_ref());
    let screening = spyres_rates::Screening::new(screening_mode, other_dyn);
    let use_3a_fl87 = model.job.use_3a_fl87;
    let use_suzuki = model.job.use_suzuki_weak_rates;
    let burn_eps = model.controls.op_split_burn_eps;
    let burn_odescal = model.controls.op_split_burn_odescal;
    let max_steps = model.controls.burn_steps_hard_limit.max(1);

    // `star/private/struct_burn_mix.f90:875`: `minval(s% v_start(1:s% nz))`
    let min_v_start = super::timestep::minval_mesa(&model.v_start[..nz]);
    let skip_burn =
        min_v_start < -model.controls.op_split_burn_eps_nuc_infall_limit;

    let mut split_indices = Vec::new();
    for k in 0..nz {
        let t_start_k = spyres_math::exp(
            model.ln_t_start.get(k).copied().unwrap_or(model.ln_t[k]),
        );
        if t_start_k < min_t_split {
            model.aux.burn_num_iters[k] = 0;
            model.aux.burn_avg_epsnuc[k] = 0.0;
        } else {
            split_indices.push(k);
        }
    }
    if split_indices.is_empty() {
        return Ok(());
    }

    let ht = crate::micro::micro::builtin_helm_table()?;
    let rate_factors =
        crate::micro::net::current_rate_factors(model, &net_info)?;
    let weak_rate_factor = model.controls.weak_rate_factor;
    let eos_cfg = &model.eos_config;

    // `other_split_burn` replaces the one-zone burners when
    // `use_other_split_burn` is set (`star/private/struct_burn_mix.f90:1027`).
    // Without an installed routine upstream calls a null procedure pointer
    // (`star_data/public/star_data_procedures.inc:111`), and the null
    // routine leaves `avg_eps_nuc`, `eps_neu_total` and `naccpt` unset
    // (`star/other/other_split_burn.f90`) before `burn1_zone` reads them
    // (`star/private/struct_burn_mix.f90:1107, 1130`): undefined, so an
    // explicit error (#1679).
    let split_hook = if model.controls.use_other_split_burn {
        Some(model.aux.other_split_burn.clone().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "use_other_split_burn = .true. requires an other_split_burn \
                 hook (star/private/struct_burn_mix.f90:1027-1052)",
            ))
        })?)
    } else {
        None
    };
    let burn_steps_hard_limit = model.controls.burn_steps_hard_limit;
    let burn_zone = |k: usize| -> Result<SplitZoneOutcome, StarError> {
        let start_x = &model.xa[k * species..(k + 1) * species];
        let log_t = model.ln_t[k] / LN10;
        let log_rho = model.lnd[k] / LN10;
        // `burn1_zone` (`struct_burn_mix.f90:957-972`) skips only on
        // `skip_burn`; a zone with `abar > max_abar_for_burning` is still
        // integrated and only the trailing `do1_net` returns early
        // (`net.f90:181`), which
        // `eval_zone_eps_nuc_categories` reproduces.
        if skip_burn || (eps_nuc_factor == 0.0 && dxdt_nuc_factor == 0.0) {
            return Ok(SplitZoneOutcome {
                k,
                xa_after: start_x.to_vec(),
                dxdt_split: vec![0.0; species],
                avg_epsnuc: 0.0,
                eps_neu_total: 0.0,
                eps_cats: [0.0; NUM_CATEGORIES],
                naccpt: 0,
                restore_ln_t: None,
            });
        }

        let (ending_x, avg_raw, eps_neu, _burn_cats, _nstep_zone, naccpt_zone) =
            if let Some(hook) = split_hook.as_ref() {
                // `star/private/struct_burn_mix.f90:1027-1052`: constant
                // `log10T`, `log10Rho` and `eta`, `stptry = 0`, `ending_x`
                // and `eps_nuc_categories` passed `intent(inout)`.
                let args = crate::state::aux_hooks::OtherSplitBurnArgs {
                    model,
                    k,
                    dt,
                    starting_x: start_x,
                    log10_t: log_t,
                    log10_rho: log_rho,
                    eta: model.eta[k],
                    screening_mode,
                    stptry: 0.0,
                    max_steps: burn_steps_hard_limit,
                    eps: burn_eps,
                    odescal: burn_odescal,
                    eps_nuc_categories: model.aux.eps_nuc_categories[k],
                };
                let out = hook.0.call(&args).map_err(|e| {
                    StarError::MicrophysicsError(format!(
                        "other_split_burn failed at zone {k}: {e}"
                    ))
                })?;
                if out.ending_x.len() != species {
                    return Err(StarError::InvalidInput(format!(
                        "other_split_burn at zone {k} returned {} mass \
                         fractions for {species} species",
                        out.ending_x.len()
                    )));
                }
                (
                    out.ending_x,
                    out.avg_eps_nuc,
                    out.eps_neu_total,
                    out.eps_nuc_categories,
                    0,
                    out.naccpt,
                )
            } else if model.t[k] >= min_t_var {
                let input = BurnConstDensityInput {
                    t_start: 0.0,
                    t_end: dt,
                    starting_x: start_x,
                    starting_log10_t: log_t,
                    log10_rho: log_rho,
                    rate_factors: &rate_factors,
                    weak_rate_factor,
                    screening_mode,
                    stptry_in: 0.0,
                    max_steps,
                    eps: burn_eps,
                    odescal: burn_odescal,
                };
                let out = burn_1_zone_const_density_with_screening(
                    &net_info,
                    ht,
                    eos_cfg,
                    &input,
                    &[],
                    &[],
                    other_dyn,
                )
                .map_err(|e| {
                    StarError::MicrophysicsError(format!(
                        "burn_1_zone_const_density failed at zone {k}: {e}"
                    ))
                })?;
                (
                    out.ending_x,
                    out.avg_eps_nuc,
                    out.eps_neu_total,
                    out.eps_nuc_categories,
                    out.nstep,
                    out.naccpt,
                )
            } else {
                // `num_times = 1`, `times => null()`
                // (`struct_burn_mix.f90:978, 1078-1087`): constant (T, rho)
                // with no interpolation.
                let times = [0.0];
                let log10_ts = [log_t];
                let log10_rhos = [log_rho];
                let etas = [model.eta[k]];
                let input = Burn1ZoneInput {
                    t_start: 0.0,
                    t_end: dt,
                    starting_x: start_x,
                    times: &times,
                    log10_ts: &log10_ts,
                    log10_rhos: &log10_rhos,
                    etas: &etas,
                    dxdt_source_term: None,
                    rate_factors: &rate_factors,
                    weak_rate_factor,
                    reaction_qs: &[],
                    reaction_neu_qs: &[],
                    screening_mode,
                    stptry_in: 0.0,
                    max_steps,
                    eps: burn_eps,
                    odescal: burn_odescal,
                };
                let out = burn_1_zone_with_screening(
                    &net_info, ht, eos_cfg, &input, other_dyn,
                )
                .map_err(|e| {
                    StarError::MicrophysicsError(format!(
                        "op_split_burn failed at zone {k}: {e}"
                    ))
                })?;
                (
                    out.ending_x,
                    out.avg_eps_nuc,
                    out.eps_neu_total,
                    out.eps_nuc_categories,
                    out.nstep,
                    out.naccpt,
                )
            };

        // `burn1_zone` copies the integrator's `ending_x` straight into
        // `s% xa(:,k)` (`struct_burn_mix.f90:1068, 1096`) with no clamp or
        // renormalization.
        let xa_after = ending_x;
        let dxdt_split: Vec<f64> = (0..species)
            .map(|j| (xa_after[j] - start_x[j]) / dt)
            .collect();

        // `star/private/struct_burn_mix.f90:1112`: the final `do1_net`
        // reads `s% xa(:,k)` after the burn but the pre-burn
        // `abar`, `zbar`, `z2bar`, `ye`, and `eta` (`net.f90:260-266`),
        // which `set_vars` has not yet refreshed.
        // `eps_neu` is restored from the burn (`:1130`).
        // After the constant-density burn, `lnT` is restored to
        // `starting_log10T*ln10` and `T = exp(lnT)` (`:1075-1076`,
        // `star_utils.f90:497-498`) before `do1_net` reads
        // `log10_T = lnT/ln10` and `T` (`net.f90:185-187`).
        let const_density = split_hook.is_none() && model.t[k] >= min_t_var;
        let (net_t, net_log_t) = if const_density {
            let ln_t_restored = log_t * LN10;
            (spyres_math::exp(ln_t_restored), ln_t_restored / LN10)
        } else {
            (model.t[k], log_t)
        };
        let eta_k = model.eta.get(k).copied().unwrap_or(0.0);
        let d_eta_dlnt_k =
            model.eos_d_dlnt.get(k).map_or(0.0, |row| row[I_ETA]);
        let d_eta_dlnd_k =
            model.eos_d_dlnd.get(k).map_or(0.0, |row| row[I_ETA]);
        let cats = eval_zone_eps_nuc_categories(
            &net_info,
            k,
            &xa_after,
            net_t,
            net_log_t,
            model.rho[k],
            log_rho,
            model.abar[k],
            model.zbar[k],
            model.z2bar[k],
            model.ye[k],
            eta_k,
            d_eta_dlnt_k,
            d_eta_dlnd_k,
            &rate_factors,
            weak_rate_factor,
            screening,
            use_3a_fl87,
            use_suzuki,
            max_logt,
            max_abar,
            eps_nuc_factor,
            dxdt_nuc_factor,
            max_abs_eps_nuc,
        )?;

        Ok(SplitZoneOutcome {
            k,
            xa_after,
            dxdt_split,
            // `struct_burn_mix.f90:910`: the unscaled average is stored.
            avg_epsnuc: avg_raw,
            eps_neu_total: eps_neu,
            eps_cats: cats,
            naccpt: naccpt_zone,
            restore_ln_t: const_density.then_some(log_t * LN10),
        })
    };
    // A screening hook that must not be called concurrently
    // (`parallel_safe`) burns the zones one at a time on this thread; zones
    // are independent, so the results are the same.
    let outcomes: Result<Vec<SplitZoneOutcome>, StarError> = if other_screening
        .as_ref()
        .is_some_and(|h| !h.0.parallel_safe())
    {
        split_indices.into_iter().map(burn_zone).collect()
    } else {
        split_indices.into_par_iter().map(burn_zone).collect()
    };

    let mut max_burn_iters = 0_usize;
    // Upstream calls `do_eos_for_cell` for each zone right after `burn1_zone`
    // returns (`star/private/struct_burn_mix.f90:901-907`). SPYRES does not
    // repeat that call, because nothing reads what it stores: its failure
    // path is the `k_bad` path above (#1668), the
    // trailing `do1_net` in `burn1_zone` (`:1111`) runs before it and reads
    // only `xa(:,k)`, `T`, `lnT`, `rho`, `lnd`, `abar`, `zbar`, `z2bar`, `ye`,
    // `eta`, `d_eos_dlnT(i_eta)`, `d_eos_dlnd(i_eta)` and the rate factors
    // (`net.f90:104-262`), all taken before the refresh. Later zones' burns
    // are independent of earlier zones, and the next reader is
    // `set_vars_if_needed` (`:112`), which reruns basic, micro, net and
    // MLT variables for every zone (`hydro_vars.f90:62-95`) because
    // `need_to_setvars` is set below.
    // `star/private/struct_burn_mix.f90:918`: set after the zone loop, before
    // the error return.
    model.aux.need_to_setvars = true;
    // A failed zone is an error here. Upstream sets `ierr = -1` and
    // `k_bad`, skips the remaining zones of its OpenMP loop with
    // `if (k_bad /= 0) cycle` (`star/private/struct_burn_mix.f90:881`), and
    // returns `keep_going` with the zones burned so far
    // (`star/private/struct_burn_mix.f90:923-926`); which zones burned
    // depends on the thread schedule, so no defined result exists to
    // reproduce (#1668).
    for out in outcomes? {
        let k = out.k;
        let base_s = k * species;
        let base_ss = k * species * species;
        // `star/private/struct_burn_mix.f90:909,1068,1096,1107-1135`
        // (`:1120` inside `burn1_zone`): update `xa` without mutating
        // `xa_start` (`save_start_values` snapshots it afterwards), keep
        // `eps_nuc` zeroed until `apply_burn_avg_epsnuc`
        // (`hydro_vars.f90:160`), record `burn_avg_epsnuc`, and store
        // accepted 1-zone burn substeps (`num_iters_out = naccpt`).
        model.xa[base_s..base_s + species].copy_from_slice(&out.xa_after);
        model.eps_nuc[k] = 0.0;
        model.aux.burn_avg_epsnuc[k] = out.avg_epsnuc;
        model.aux.burn_num_iters[k] = out.naccpt;
        if let Some(ln_t) = out.restore_ln_t {
            // `struct_burn_mix.f90:1075-1076`: also restore `xh(i_lnT, k)`
            // so a subsequent `set_vars` -> `unpack_xh` keeps post-burn `lnT`.
            model.ln_t[k] = ln_t;
            model.t[k] = spyres_math::exp(ln_t);
            model.store_cell_lnt_in_xh(k)?;
        }
        model.aux.eps_nuc_categories[k] = out.eps_cats;
        model.eps_nuc_neu_total[k] = out.eps_neu_total;
        model.d_epsnuc_dlnd[k] = 0.0;
        model.d_epsnuc_dlnt[k] = 0.0;
        model.d_epsnuc_dx[base_s..base_s + species].fill(0.0);
        model.dxdt_nuc[base_s..base_s + species]
            .copy_from_slice(&out.dxdt_split);
        model.d_dxdt_nuc_dlnd[base_s..base_s + species].fill(0.0);
        model.d_dxdt_nuc_dlnt[base_s..base_s + species].fill(0.0);
        model.d_dxdt_nuc_dx[base_ss..base_ss + species * species].fill(0.0);
    }
    // `history.f90:2838-2840`: `maxval(burn_num_iters(1:nz))` across all
    // zones (`check_burn_steps_limit` in `timestep.f90:420` applies the
    // post-solve `T > op_split_burn_min_T` mask at timestep-limit time).
    for k in 0..nz {
        max_burn_iters = max_burn_iters.max(model.aux.burn_num_iters[k]);
    }
    model.aux.step_hist.burn_max_num_substeps = max_burn_iters;
    Ok(())
}

/// Solves the backward-Euler tridiagonal species diffusion system
/// $$\frac{X_{j,k}^{(n+1)} - X_{j,k}^{(n)}}{\Delta t} = \frac{\sigma_k (X_{j,k-1}^{(n+1)} - X_{j,k}^{(n+1)}) - \sigma_{k+1} (X_{j,k}^{(n+1)} - X_{j,k+1}^{(n+1)})}{\Delta m_k}$$
/// across all species $j \in \{0, \dots, \mathrm{species}-1\}$ via the Thomas
/// algorithm, conserving $\sum_{k=0}^{\mathrm{nz}-1} \Delta m_k X_{j,k}$ to
/// machine precision.
pub fn solve_composition_diffusion(model: &mut StarModel, dt: f64) {
    let nz = model.nz;
    let species = model.species;
    if nz < 2 || species == 0 || dt <= 0.0 {
        return;
    }

    let mut dl = vec![0.0; nz];
    let mut d = vec![1.0; nz];
    let mut du = vec![0.0; nz];
    for k in 0..nz {
        let dm_k = spyres_autodiff::f_max_mesa(model.dm[k], 1.0e-99);
        let a_m1 = if k > 0 { dt * model.sig[k] / dm_k } else { 0.0 };
        let a_p1 = if k + 1 < nz {
            dt * model.sig[k + 1] / dm_k
        } else {
            0.0
        };
        dl[k] = -a_m1;
        d[k] = 1.0 + a_m1 + a_p1;
        du[k] = -a_p1;
    }

    let factor = ScalarTridiagFactor::factor(&dl, &d, &du);
    let mut rhs = vec![0.0; nz];
    let mut sol = vec![0.0; nz];
    let mut d_prime = vec![0.0; nz];
    for j in 0..species {
        for (k, r_k) in rhs.iter_mut().enumerate() {
            *r_k = model.xa[k * species + j];
        }
        factor.solve_into(&dl, &rhs, &mut sol, &mut d_prime);
        for (k, &val) in sol.iter().enumerate() {
            model.xa[k * species + j] = spyres_autodiff::f_max_mesa(
                spyres_autodiff::f_min_mesa(val, 1.0),
                0.0,
            );
        }
    }

    for k in 0..nz {
        let sum_x: f64 = model.cell_xa(k).iter().sum();
        if sum_x > 0.0 {
            for x in model.cell_xa_mut(k) {
                *x /= sum_x;
            }
        }
    }
}

pub(crate) struct ScalarTridiagFactor {
    denom: Vec<f64>,
    c_prime: Vec<f64>,
}

impl ScalarTridiagFactor {
    pub(crate) fn factor(dl: &[f64], d: &[f64], du: &[f64]) -> Self {
        let n = d.len();
        if n == 0 {
            return Self {
                denom: Vec::new(),
                c_prime: Vec::new(),
            };
        }
        let mut denom = vec![0.0; n];
        let mut c_prime = vec![0.0; n];
        denom[0] = d[0];
        c_prime[0] = if n > 1 { du[0] / denom[0] } else { 0.0 };
        for i in 1..n {
            denom[i] = d[i] - dl[i] * c_prime[i - 1];
            c_prime[i] = if i + 1 < n { du[i] / denom[i] } else { 0.0 };
        }
        Self { denom, c_prime }
    }

    pub(crate) fn solve_into(
        &self,
        dl: &[f64],
        rhs: &[f64],
        x: &mut [f64],
        d_prime: &mut [f64],
    ) {
        let n = self.denom.len();
        if n == 0 {
            return;
        }
        d_prime[0] = rhs[0] / self.denom[0];
        for i in 1..n {
            d_prime[i] = (rhs[i] - dl[i] * d_prime[i - 1]) / self.denom[i];
        }
        x[n - 1] = d_prime[n - 1];
        for i in (0..(n - 1)).rev() {
            x[i] = d_prime[i] - self.c_prime[i] * x[i + 1];
        }
    }
}

/// Restores time-averaged split-burn `eps_nuc` for zones above
/// `op_split_burn_min_t` after synchronous EOS/network evaluation.
pub(crate) fn apply_burn_avg_epsnuc(model: &mut StarModel) {
    let min_t_split = model.controls.op_split_burn_min_t;
    for k in 0..model.nz {
        let t_start_k = spyres_math::exp(
            model.ln_t_start.get(k).copied().unwrap_or(model.ln_t[k]),
        );
        if t_start_k >= min_t_split {
            if let Some(&avg_eps) = model.aux.burn_avg_epsnuc.get(k) {
                model.eps_nuc[k] = avg_eps;
            }
        }
    }
}

/// Applies explicit `overshoot_configs` (if supplied), computes Lagrangian
/// coupling factors (`sig`), and augments with RTI if enabled.
///
/// # Errors
/// Returns [`StarError`] if explicit `overshoot_configs` fail boundary or
/// profile evaluation.
pub(crate) fn refresh_mixing_state(
    model: &mut StarModel,
    dt: f64,
    overshoot_configs: &[OvershootConfig],
) -> Result<(), StarError> {
    if !overshoot_configs.is_empty() {
        let _ = locate_convection_boundaries(model)?;
        apply_overshoot_configs(model, overshoot_configs)?;
        apply_min_d_mix_floor(model);
    }
    let eff_mix_factor = if model.controls.do_mix {
        model.controls.mix_factor
    } else {
        0.0
    };
    compute_convection_sigmas(
        model,
        dt,
        eff_mix_factor,
        model.controls.sig_term_limit,
    )?;
    // `set_RTI_mixing_info` runs only from `set_mixing_info`
    // (`star/private/mix_info.f90:82-87`), with the `s% dt` of that call.
    Ok(())
}

fn run_struct_burn_mix_core(
    model: &mut StarModel,
    dt: f64,
    op_split_burn: bool,
    do_burn: bool,
    do_mix: bool,
    overshoot_configs: &[OvershootConfig],
) -> Result<HenyeySolverReport, StarError> {
    if model.controls.rsp2_flag {
        crate::rsp::rsp2_eqns::rsp2_adjust_vars_before_call_solver(model)?;
        model.pack_xh();
    }
    // Save pre-burn thermodynamic start values (`lnd`, `lnT`, `lnR`, `v`); do
    // NOT restore `csound_start` back to pre-burn `csound`: after
    // `op_split_burn` alters composition, `set_vars` resets
    // `csound_start = -1e99` (`star/private/star_utils.f90:1575`),
    // `set_hydro_vars_with_skips` latches post-burn `csound`
    // (`star/private/micro.f90:84-88`), and `save_start_values` copies that
    // post-burn `csound` forward (`struct_burn_mix.f90:112, 297`).
    // `rho_start` and `r_start` are latched with `lnd_start` and `lnR_start`
    // (`star/private/hydro_vars.f90:720-723, 744`).
    let pre_burn_start = (
        model.lnd.clone(),
        model.ln_t.clone(),
        model.ln_r.clone(),
        model.v.clone(),
        model.rho.clone(),
        model.r.clone(),
    );
    model.lnd_start.clone_from(&pre_burn_start.0);
    model.ln_t_start.clone_from(&pre_burn_start.1);
    model.ln_r_start.clone_from(&pre_burn_start.2);
    model.v_start.clone_from(&pre_burn_start.3);
    if !model.controls.v_flag {
        // `v_start` stays `-1d99` without `v_flag`
        // (`star/private/hydro_vars.f90:728-730`).
        model.v_start.fill(-1.0e99);
    }
    model.aux.rho_start.clone_from(&pre_burn_start.4);
    model.aux.r_start.clone_from(&pre_burn_start.5);

    // `star/private/struct_burn_mix.f90:82-84`: only clear `burn_num_iters`
    // (and `burn_avg_epsnuc`) when `op_split_burn` is active so non-split runs
    // preserve prior values (`timestep.f90:420`, `history.f90:2839`).
    if op_split_burn {
        let nz = model.nz;
        let sp = model.species;
        // `burn_avg_epsnuc` is not cleared here upstream
        // (`struct_burn_mix.f90:81-97`); `do_burn` sets it per zone.
        if model.aux.burn_avg_epsnuc.len() != nz {
            model.aux.burn_avg_epsnuc.resize(nz, 0.0);
        }
        if model.aux.burn_num_iters.len() != nz {
            model.aux.burn_num_iters.resize(nz, 0);
        }
        model.aux.burn_num_iters.fill(0);
        let min_t_split = model.controls.op_split_burn_min_t;
        for k in 0..nz {
            if model.t[k] >= min_t_split {
                model.eps_nuc[k] = 0.0;
                model.d_epsnuc_dlnd[k] = 0.0;
                model.d_epsnuc_dlnt[k] = 0.0;
                model.eps_nuc_neu_total[k] = 0.0;
                if let Some(cats) = model.aux.eps_nuc_categories.get_mut(k) {
                    cats.fill(0.0);
                }
                let base_s = k * sp;
                let end_s = base_s + sp;
                if end_s <= model.d_epsnuc_dx.len() {
                    model.d_epsnuc_dx[base_s..end_s].fill(0.0);
                }
                if end_s <= model.dxdt_nuc.len() {
                    model.dxdt_nuc[base_s..end_s].fill(0.0);
                }
                if end_s <= model.d_dxdt_nuc_dlnd.len() {
                    model.d_dxdt_nuc_dlnd[base_s..end_s].fill(0.0);
                }
                if end_s <= model.d_dxdt_nuc_dlnt.len() {
                    model.d_dxdt_nuc_dlnt[base_s..end_s].fill(0.0);
                }
                let base_ss = k * sp * sp;
                let end_ss = base_ss + sp * sp;
                if end_ss <= model.d_dxdt_nuc_dx.len() {
                    model.d_dxdt_nuc_dx[base_ss..end_ss].fill(0.0);
                }
            }
        }
    }

    if op_split_burn && do_burn {
        // `struct_burn_mix.f90:101-117`: one accumulator, subtracting the
        // pre-burn terms and then adding the post-burn terms.
        let mut total = 0.0_f64;
        for k in 0..model.nz {
            total -= model.energy[k] * model.dm[k];
        }
        if let Err(e) = op_split_burn_zones(model, dt) {
            set_nonzero_ierr_if_retriable(model, &e);
            return Err(e);
        }
        // `star/private/struct_burn_mix.f90:112`: `set_vars_if_needed` after
        // `do_burn` while `doing_struct_burn_mix == true` refreshes EOS, neu,
        // kap, non-split net, and MLT/grads while preserving split-burn zones.
        // When it runs it is a full `set_vars`, including
        // `reset_starting_vectors` (`hydro_vars.f90:80`).
        // `set_vars_if_needed` (`hydro_vars.f90:47-59`) skips `set_vars`
        // when `need_to_setvars` is false. `do_burn` returns early without
        // setting it when `dt <= 0` or no zone has `T_start >=
        // op_split_burn_min_T` (`:845, :872`), so no zone burned means no
        // refresh unless the flag was already set.
        if model.aux.need_to_setvars {
            if let Err(e) = crate::hydro::vars::set_vars(model) {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
            // `star/private/hydro_vars.f90:653`.
            model.aux.need_to_setvars = false;
        } else {
            // `star/private/hydro_vars.f90:54`.
            model.run_counters.num_skipped_setvars += 1;
        }
        for k in 0..model.nz {
            total += model.energy[k] * model.dm[k];
        }
        model.aux.non_epsnuc_energy_change_from_split_burn = total;
    }

    // `star/private/struct_burn_mix.f90:121-127`: on the first model of a
    // run, initialize `L_phot_old = xh(i_lum, 1) / Lsun` after `do_burn` and
    // its post-burn `set_vars_if_needed` (fail explicitly if `xh` is unpacked
    // or the mesh is empty).
    if model.doing_first_model_of_run {
        if model.nz == 0 || model.layout.i_lum >= model.xh.len() {
            return Err(StarError::InvalidInput(String::from(
                "run_struct_burn_mix_core: cannot read xh(i_lum, 1) on empty \
                 mesh or unpacked xh (struct_burn_mix.f90:123)",
            )));
        }
        model.aux.step_hist.l_phot_old =
            model.xh[model.layout.i_lum] / spyres_const::L_SUN;
    }

    if do_mix {
        if let Err(e) = refresh_mixing_state(model, dt, overshoot_configs) {
            set_nonzero_ierr_if_retriable(model, &e);
            return Err(e);
        }
    } else {
        model.sig.fill(0.0);
    }

    model.surf_lns = model.ln_s.first().copied().unwrap_or(0.0);
    model.num_surf_revisions = 0;

    // `star/private/struct_burn_mix.f90:154-160` (`xh(i_j_rot,:)` is packed
    // from `j_rot` in `save_start_values`).
    if model.controls.j_rot_flag {
        let nz = model.nz;
        model.aux.j_rot_start = model.j_rot[..nz].to_vec();
        model.aux.i_rot_start = model.aux.i_rot[..nz].to_vec();
        // `dot_product(abs(s% j_rot(:s% nz)),s% dm_bar(:s% nz))`.
        let mut total = 0.0_f64;
        for k in 0..nz {
            total += model.j_rot[k].abs() * model.dm_bar[k];
        }
        model.aux.total_abs_angular_momentum = total;
    }

    if let Err(e) = model.save_start_values() {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    (
        model.lnd_start,
        model.ln_t_start,
        model.ln_r_start,
        model.v_start,
        model.aux.rho_start,
        model.aux.r_start,
    ) = pre_burn_start;
    if !model.controls.v_flag {
        model.v_start.fill(-1.0e99);
    }

    // `do_chem = (s% do_burn .or. s% do_mix)` with `s% do_burn =
    // (dxdt_nuc_factor > 0)` and `s% do_mix = (mix_factor > 0)`
    // (`star/private/struct_burn_mix.f90:79-80, 139-144`): with both off the
    // solve is structure-only.
    let do_chem = (do_burn || do_mix) && model.species > 0;
    let iters0 = model.total_num_solver_iterations;
    let solver_res = solve_henyey_step(model, do_chem);
    // `s% total_num_solver_calls_made` after every solve, a `dt <= 0`
    // call included (`star/private/struct_burn_mix.f90:178`).
    model.total_num_solver_calls += 1;
    // `star/private/struct_burn_mix.f90:175-187`.
    model.run_counters.count_solver_call(
        model.aux.doing_relax,
        (model.total_num_solver_iterations - iters0) as i64,
        matches!(&solver_res, Ok(r) if r.converged),
    );
    if let Some(reason) =
        classify_henyey_retry_reason(&solver_res, model.aux.solver_ierr)
    {
        // `if (ierr /= 0 .and. s% report_ierr) write(*,*) 'solver failed
        // for hydro'` after `newt` (`star/private/struct_burn_mix.f90:762-765`).
        if reason == ResultReason::NonzeroIerr
            && model.controls.output.report_ierr
        {
            println!(" solver failed for hydro");
        }
        write_do_solver_report(model, reason)?;
        model.aux.step_hist.result_reason = reason;
        model
            .aux
            .step_hist
            .record_dt_why_retry(crate::evolve::timestep::tlim::SOLVER)?;
    }
    solver_res
}

/// Executes a full structure + nuclear burn + convective mixing step
/// (`do_struct_burn_mix` in `star/private/struct_burn_mix.f90:33-224`).
///
/// The `rsp_flag` branch (`:52-62`) is the RSP step driver's, which calls
/// `rsp_one_step` and counts the solver call itself. The `j_rot_flag`
/// branches (`:154-161, 201-202`) are unreachable: `j_rot_flag` is switched on
/// only by `use_j_rot_flag_with_rotation` (`star/private/set_flags.f90:648-715`),
/// an unsupported `&star_job` control that stops the run when an inlist sets
/// it (#147), and a saved model only records `have_j_rot`
/// (`star/private/read_model.f90:347`). The `w_div_wc_flag` row of `xh`
/// (`:150-152`) is written by `pack_xh` inside `save_start_values`, and
/// `do_mix_omega` (`:227-249`) runs in the step driver after this routine.
/// `doing_timing` (`:69, 209`) only accumulates timers.
///
/// `use_bcyclic` must be `true`: MESA has only the `bcyclic` linear solver
/// (`star/private/star_solver.f90:1015-1066`); the argument stays so the
/// step drivers and Python bindings keep their signatures.
///
/// # Errors
/// Returns [`StarError`] if microphysics or Newton-Raphson convergence
/// fails, or [`StarError::InvalidInput`] when `use_bcyclic` is `false`.
pub fn do_struct_burn_mix(
    model: &mut StarModel,
    dt: f64,
    op_split_burn: bool,
    use_bcyclic: bool,
    overshoot_configs: &[OvershootConfig],
) -> Result<HenyeySolverReport, StarError> {
    // `start_time` / `update_time(..., s% time_struct_burn_mix)` (`star/private/struct_burn_mix.f90:69, 209`).
    let timing_start = model.aux.timing.start_time();
    let timed = do_struct_burn_mix_timed_body(model, dt, op_split_burn, use_bcyclic, overshoot_configs);
    model.aux.timing.update_time(
        timing_start,
        crate::state::timing::TimeBucket::StructBurnMix,
    );
    timed
}

/// The body of [`do_struct_burn_mix`], between its timers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn do_struct_burn_mix_timed_body(
    model: &mut StarModel,
    dt: f64,
    op_split_burn: bool,
    use_bcyclic: bool,
    overshoot_configs: &[OvershootConfig],
) -> Result<HenyeySolverReport, StarError> {
    // MESA's star solver always factors with `bcyclic_factor`
    // (`star/private/star_solver.f90:1015-1066`); there is no other linear
    // solver to select, so `use_bcyclic = false` is refused.
    if !use_bcyclic {
        return Err(StarError::InvalidInput(String::from(
            "use_bcyclic = false: MESA 26.4.1 has no block-Thomas solver \
             path; the star solver always uses bcyclic \
             (star/private/star_solver.f90:1015-1066)",
        )));
    }
    model.dt = dt;
    let mut saved_op_split = model.controls.op_split_burn;
    model.with_internal_controls_diff(
        "struct_burn_mix:op_split_burn",
        "star/private/struct_burn_mix.f90",
        |c| c.op_split_burn = op_split_burn,
    );
    model.aux.doing_struct_burn_mix = false;

    // The last `set_vars_if_needed` of the set-up
    // (`star/private/evolve.f90:666`) has already run, so the flag is clear
    // here. Upstream makes no call at this point, so a skip is not counted.
    if model.aux.need_to_setvars {
        if let Err(e) = crate::hydro::vars::set_vars(model) {
            model.with_internal_controls_diff(
        "struct_burn_mix:op_split_burn:restore",
        "star/private/struct_burn_mix.f90",
        |c| c.op_split_burn = saved_op_split,
    );
            set_nonzero_ierr_if_retriable(model, &e);
            return Err(e);
        }
        model.aux.need_to_setvars = false;
    }
    model.ln_t_start.clone_from(&model.ln_t);
    crate::hydro::vars::latch_v_start(model);
    model.aux.doing_struct_burn_mix = true;
    model.aux.non_epsnuc_energy_change_from_split_burn = 0.0;

    // `if (s% use_other_before_struct_burn_mix) call
    // s% other_before_struct_burn_mix(s% id, dt, do_struct_burn_mix)`, before
    // `do_burn` and `do_mix` are set (`star/private/struct_burn_mix.f90:64-67`).
    if model.controls.use_other_before_struct_burn_mix {
        let res = match model.aux.other_before_struct_burn_mix.clone() {
            Some(hook) => hook.call(model, dt),
            None => Err(StarError::InvalidInput(String::from(
                "use_other_before_struct_burn_mix = .true. requires an \
                 other_before_struct_burn_mix hook",
            ))),
        };
        match res {
            Ok(crate::inlist::runner::ExtrasDirective::KeepGoing) => {}
            Ok(other) => {
                // `if (do_struct_burn_mix /= keep_going) return`
                // (`star/private/struct_burn_mix.f90:66`): the hook's result
                // is the step's, with whatever controls it read.
                model.aux.doing_struct_burn_mix = false;
                return Err(struct_burn_mix_directive_error(
                    model,
                    other,
                    "other_before_struct_burn_mix",
                ));
            }
            Err(e) => {
                model.with_internal_controls_diff(
        "struct_burn_mix:op_split_burn:restore",
        "star/private/struct_burn_mix.f90",
        |c| c.op_split_burn = saved_op_split,
    );
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
        }
        // A `star_read_controls` in the hook sets `op_split_burn` for the
        // rest of the run: keep the value it left.
        saved_op_split = model.controls.op_split_burn;
    }
    // Upstream reads `s% op_split_burn` here, after the hook
    // (`star/private/struct_burn_mix.f90:82, 100`).
    let op_split_burn = model.controls.op_split_burn;
    model.aux.step_hist.burn_max_num_substeps = 0;

    // `struct_burn_mix.f90:79-80`: `s% do_burn` and `s% do_mix` are assigned,
    // not combined with their previous values, and persist after the step.
    let do_burn = model.controls.dxdt_nuc_factor > 0.0;
    let do_mix = model.controls.mix_factor > 0.0;
    model.with_internal_controls_diff(
        "struct_burn_mix:do_burn_do_mix:l79",
        "star/private/struct_burn_mix.f90:79-80",
        |c| {
            c.do_burn = do_burn;
            c.do_mix = do_mix;
        },
    );

    let step_res = run_struct_burn_mix_core(
        model,
        dt,
        op_split_burn,
        do_burn,
        do_mix,
        overshoot_configs,
    );

    // `s% solver_iter = 0  ! to indicate that no longer doing solver
    // iterations` (`star/private/struct_burn_mix.f90:207`).
    model.aux.solver_iter = 0;
    model.aux.doing_struct_burn_mix = false;
    let report = match step_res {
        Ok(rep) => rep,
        Err(e) => {
            model.with_internal_controls_diff(
        "struct_burn_mix:op_split_burn:restore",
        "star/private/struct_burn_mix.f90",
        |c| c.op_split_burn = saved_op_split,
    );
            return Err(e);
        }
    };
    model.aux.step_hist.last_solver_iterations = report.iterations;
    // Store ST mixing info for time smoothing once the solve has converged
    // (`star/private/struct_burn_mix.f90:183-198`).
    if report.converged {
        crate::rotation::mix_info::store_st_start_info(model);
    }

    // `set_final_vars` runs in `do_step_part2` after the
    // `implicit_mdot_loop` exits (`star/private/evolve.f90:694-696`), not
    // here: see [`crate::hydro::vars::set_final_vars`].
    model.aux.step_hist.used_op_split_burn = op_split_burn;
    model.with_internal_controls_diff(
        "struct_burn_mix:op_split_burn:restore",
        "star/private/struct_burn_mix.f90",
        |c| c.op_split_burn = saved_op_split,
    );
    Ok(report)
}
