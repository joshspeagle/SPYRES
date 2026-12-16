// SPDX-License-Identifier: GPL-3.0-or-later
//! Stellar evolution step driver (`star_evolve_step`), automatic retry/redo
//! cascade on solver or timestep-limit rejection, and multi-step evolutionary
//! loop (`star_evolve`) corresponding to `star/private/evolve.f90` and
//! `star/job/run_star_support.f90:176-275`.

use spyres_const::{CLIGHT, R_SUN, SECDAY, SECYER};
use spyres_utils::is_bad;

use crate::controls::{StarError, StepFailureInfo};
use crate::evolve::struct_burn_mix::{
    do_struct_burn_mix, refresh_mixing_state,
};
pub use crate::evolve::support::snapshot_step_old_extras;
use crate::evolve::support::{
    apply_step_pre_physics_with_extras, prepare_for_new_step_failed,
    record_start_of_step_energy_integrals, remesh_star_before_step,
    set_start_of_step_info, set_vars_for_new_step, set_vars_for_new_try,
    snapshot_step_start_extras, update_rsp_step_energy_conservation,
    update_step_energy_conservation, StartOfStepCall,
};
use crate::evolve::termination::{do_check_limits, LimitCheckOutcome};
use crate::evolve::timestep::TimestepAction;
use crate::evolve::timestep_limits::{
    timestep_controller, timestep_controller_with_extras,
};
use crate::init::relax_driver::{RelaxHookResult, RelaxHooks};
use crate::inlist::runner::{DefaultStarExtras, ExtrasDirective, StarExtras};
use crate::mesh::adjust_mass::do_adjust_mass_step;
use crate::solver::henyey::HenyeySolverReport;
use crate::state::aux_hooks::ResultReason;
use crate::state::model::StarModel;
use crate::state::star_utils::set_rho_to_dm_div_dv_for_new_step;
use crate::winds::winds::do_set_mdot_with_extras;

/// Diagnostic report returned by a single evolutionary step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvolveStepReport {
    /// Evolutionary step number after completion (`model_number`).
    pub model_number: usize,
    /// Stellar age in years after completion (`star_age`).
    pub star_age: f64,
    /// Timestep $\Delta t$ actually taken in seconds (`s`).
    pub dt: f64,
    /// Proposed next timestep $\Delta t_{\mathrm{next}}$ in seconds (`s`).
    pub dt_next: f64,
    /// Number of Henyey Newton-Raphson iterations on the successful attempt.
    pub iterations: usize,
    /// Number of step retries (`dt` reductions) required during this step.
    pub retries: usize,
    /// Number of zone splits performed during remeshing.
    pub num_splits: usize,
    /// Number of zone merges performed during remeshing.
    pub num_merges: usize,
    /// Measured normalized structural variation `varcontrol`.
    pub varcontrol: f64,
    /// Whether the step converged within tolerances.
    pub converged: bool,
    /// `true` when `extras_check_model` kept returning `retry` until
    /// `retry_limit` ran out (`star/private/evolve.f90:2214-2217`): the
    /// step is kept and the loop ends with no termination code, which is
    /// not a termination by `extras_check_model`.
    pub retry_limit_exhausted: bool,
}

/// Prepared single-attempt state returned by [`star_evolve_step_part1`] and
/// consumed by [`star_evolve_step_part2`] (`star/private/evolve.f90:282-730`).
pub struct StarStepPart1State {
    dt_try: f64,
    dt_prev: f64,
    rsp2_e_old: f64,
    num_splits: usize,
    num_merges: usize,
    pre_remesh_model: Option<crate::PrimaryStateBuffer>,
    saved: PreAttemptScalars,
    target_mod: usize,
}

/// Converged single-attempt solver payload returned inside
/// [`StarStepAttemptOutcome::Converged`] and passed into
/// [`star_pick_next_timestep_after_step`] or [`star_finalize_terminated_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StarStepConverged {
    /// Converged Henyey solver report.
    pub solver_report: HenyeySolverReport,
    /// Timestep $\Delta t$ taken in this attempt in seconds (`s`).
    pub dt: f64,
    /// RSP2 start-of-step total energy (`0.0` when `rsp2_flag` is `false`).
    pub rsp2_e_old: f64,
    /// Number of zone splits performed in `part1`.
    pub num_splits: usize,
    /// Number of zone merges performed in `part1`.
    pub num_merges: usize,
}

/// Outcome of a single non-looping solver attempt from
/// [`star_evolve_step_part2`] (`star/private/evolve.f90:472-730`).
#[derive(Debug)]
pub enum StarStepAttemptOutcome {
    /// Single attempt converged; `model` is advanced to `target_mod` and ready
    /// for coupled binary evolution, limit checks, and
    /// [`star_pick_next_timestep_after_step`].
    Converged(StarStepConverged),
    /// Single attempt failed to converge or requested a retry
    /// (`do_step_part2 = retry` in `star/private/evolve.f90:678-680`); `model`
    /// is restored to its pre-attempt state and `model.num_retries` is left
    /// untouched for the outer driver's retry preparation.
    Retry {
        /// Diagnostic retry cause string.
        reason: String,
        /// Whether `why_Tlim == Tlim_neg_X` was set during the attempt.
        why_tlim_neg_x: bool,
        /// Underlying retriable [`StarError`], if any.
        cause: Option<Box<StarError>>,
    },
}

/// Outcome of [`star_pick_next_timestep_after_step`]
/// (`star/private/evolve.f90:2037-2145`).
#[derive(Debug)]
pub enum StarPickTimestepOutcome {
    /// Step accepted and finalized (`dt_next`, `dt_old`, `mstar_dot_old`,
    /// `doing_first_model_of_run = false`).
    KeepGoing(EvolveStepReport),
    /// A stellar hard timestep limit requested a retry (`TimestepAction::Retry`).
    Retry {
        /// Diagnostic retry reason string.
        reason: String,
        /// Whether `why_Tlim == Tlim_neg_X` was set during timestep checks.
        why_tlim_neg_x: bool,
    },
}

/// Restores `model` to its pre-step `*_old` snapshot after a failed solver
/// attempt or step redo (`set_current_to_old` in `star/private/evolve_support.f90:147-240`).
///
/// # Errors
/// Returns [`StarError`] if mesh synchronization or microphysics fails.
pub fn restore_from_old(model: &mut StarModel) -> Result<(), StarError> {
    // `s% nz = s% nz_old` (`star/private/evolve_support.f90:155`).
    let nz_old = model.dq_old.len();
    if nz_old != model.nz {
        let nz_cur = model.nz;
        model.resize_zones(nz_old);
        // Upstream keeps the arrays at their allocated size and sets
        // `s% nz = s% nz_old` (`star/private/evolve_support.f90:155`). The
        // remesh's `resize_star_info_arrays` sized them for
        // `max(prev_mesh_nz, nz)` and set `alpha_mlt` to
        // `mixing_length_alpha` over that whole range
        // (`star/private/alloc.f90:488, 980-984`), so the zones regained
        // here hold `mixing_length_alpha`, not 0.
        if nz_old > nz_cur {
            model.aux.mixing.alpha_mlt[nz_cur..nz_old]
                .fill(model.controls.mixing_length_alpha);
        }
    }
    // `set_current_to_old` leaves `time` and `star_age` alone: `do_step_part2`
    // sets `time = time_old + dt` (`star/private/evolve.f90:567`).
    model.mstar = model.mstar_old;
    model.m_center = model.m_center_old;
    model.r_center = model.r_center_old;
    model.l_center = model.l_center_old;
    model.v_center = model.v_center_old;
    // `s% xmstar = s% xmstar_old` (`star/private/evolve_support.f90:158`).
    model.xmstar = model.xmstar_old;
    model.lnd.clone_from(&model.lnd_old);
    model.ln_t.clone_from(&model.ln_t_old);
    model.ln_r.clone_from(&model.ln_r_old);
    model.lum.clone_from(&model.lum_old);
    model.v.clone_from(&model.v_old);
    model.u.clone_from(&model.u_old);
    model.xa.clone_from(&model.xa_old);
    model.dq.clone_from(&model.dq_old);
    model.aux.rsp.w.clone_from(&model.aux.et_rsp_old);
    model.aux.rsp.hp_face.clone_from(&model.aux.hp_face_old);
    // `s% xh(j,k) = s% xh_old(j,k)` restores the unclamped `alpha_RTI` row
    // (`star/private/evolve_support.f90:186-188`), and the variables follow
    // from it: `alpha_RTI(k) = max(0d0, xh(i_alpha_RTI,k))`
    // (`hydro_vars.f90:343`).
    model
        .aux
        .alpha_rti_xh
        .clone_from(&model.aux.alpha_rti_xh_old);
    model.aux.alpha_rti.clear();
    model.aux.alpha_rti.extend(
        model
            .aux
            .alpha_rti_xh
            .iter()
            .map(|&x| spyres_autodiff::f_max_mesa(x, 0.0)),
    );
    model.mlt_vc.clone_from(&model.aux.mlt_vc_old);
    model.conv_vel.clone_from(&model.aux.mlt_vc_old);
    model.aux.okay_to_set_mlt_vc = false;
    // `set_current_to_old` (`star/private/evolve_support.f90:177-178`).
    model.aux.mixing.gradt_excess_alpha =
        model.aux.mixing.gradt_excess_alpha_old;
    model.aux.crystal_core_boundary_mass =
        model.aux.mixing.crystal_core_boundary_mass_old;
    if model.aux.omega_old.len() == model.nz {
        model.omega.clone_from(&model.aux.omega_old);
        model.j_rot.clone_from(&model.aux.j_rot_old);
    }
    // `s% Teff = s% Teff_old` (`star/private/evolve_support.f90:167`);
    // `eps_mdot` is not restored: `calculate_eps_mdot` sets it on every pass
    // of the `implicit_mdot_loop` (`star/private/evolve.f90:596`).
    model.teff = model.aux.step_hist.teff_old;
    model.dt_limit_ratio = model.dt_limit_ratio_old;
    model.mstar_dot = model.aux.step_hist.mstar_dot_old;
    let sh = &mut model.aux.step_hist;
    sh.l_phot = sh.l_phot_old;
    sh.power_h_burn = sh.power_h_burn_old;
    sh.power_he_burn = sh.power_he_burn_old;
    sh.power_z_burn = sh.power_z_burn_old;
    sh.power_photo = sh.power_photo_old;
    sh.power_nuc_burn = sh.power_nuc_burn_old;
    // `star/private/evolve_support.f90:166`.
    sh.total_angular_momentum = sh.total_angular_momentum_old;
    // `star/private/evolve_support.f90:232-234`.
    sh.ixtra = sh.ixtra_old;
    sh.xtra = sh.xtra_old;
    sh.lxtra = sh.lxtra_old;
    model.aux.total_energy = model.aux.step_hist.total_energy_old;
    model.aux.cumulative_energy_error =
        model.aux.step_hist.cumulative_energy_error_old;
    model.set_qs()?;
    model.set_xqs()?;
    model.set_m_and_dm();
    model.pack_xh();
    model.try_unpack_xh()?;
    model.set_m_grav_and_grav()?;
    // `set_current_to_old` (`star/private/evolve_support.f90:205-219`):
    // `j_rot = j_rot_old`, `use_xh_to_update_i_rot`, then
    // `omega = j_rot/i_rot`. `fp_rot` and `ft_rot` are left alone.
    if model.controls.rotation_flag {
        crate::hydro::rotation::use_xh_to_update_i_rot(model);
        for k in 0..model.nz {
            // `star/private/evolve_support.f90:211-216`: stop on a bad or
            // huge (`|omega| > 1e50`) omega when `stop_for_bad_nums` is on.
            let omega_k = model.j_rot[k] / model.aux.i_rot[k];
            if model.controls.stop_for_bad_nums
                && (!omega_k.is_finite() || omega_k.abs() > 1.0e50)
            {
                return Err(StarError::InvalidInput(format!(
                    "set_current_to_old: bad omega[{k}] = {omega_k}"
                )));
            }
            model.omega[k] = omega_k;
        }
        // `star/private/evolve_support.f90:219`.
        model.aux.step_hist.total_angular_momentum =
            Some(crate::hydro::rotation::total_angular_momentum(model));
    }
    // `s% okay_to_set_mlt_vc = .true.` (`star/private/evolve_support.f90:195`)
    // and `s% need_to_setvars = .true.` (`:238`): the variables are set by
    // the next `set_vars_if_needed`, at `set_start_of_step_info` on a retry
    // or redo (`star/private/evolve.f90:409, 1768`) and at the top of the
    // `implicit_mdot_loop` on an implicit-wind redo (`:580`).
    model.aux.okay_to_set_mlt_vc = true;
    model.aux.need_to_setvars = true;
    Ok(())
}

fn non_finite_energy_error_reason(model: &StarModel) -> Option<&'static str> {
    let sh = &model.aux.step_hist;
    if !sh.total_energy_sources_and_sinks.is_finite() {
        Some(
            "okay_energy_conservation: non-finite total_energy_sources_and_sinks",
        )
    } else if !sh.error_in_energy_conservation.is_finite() {
        Some(
            "okay_energy_conservation: non-finite error_in_energy_conservation",
        )
    } else if !model.aux.cumulative_energy_error.is_finite() {
        Some("okay_energy_conservation: non-finite cumulative_energy_error")
    } else {
        None
    }
}

/// Executes a single evolutionary step (`star_evolve_step` in `evolve.f90`):
/// remeshing $\to$ stellar wind mass adjustment $\to$ pre-physics hooks $\to$
/// structure/burn/mix solve with automatic $\Delta t$ retry cascade $\to$
/// energy conservation and `timestep_controller`.
///
/// # Errors
/// Returns [`StarError`] if a termination limit is reached or all retry
/// attempts fail.
pub fn star_evolve_step(
    model: &mut StarModel,
    do_remesh: bool,
    op_split_burn: bool,
    use_bcyclic: bool,
) -> Result<EvolveStepReport, StarError> {
    let mut extras = DefaultStarExtras;
    star_evolve_step_with_extras(
        model,
        do_remesh,
        op_split_burn,
        use_bcyclic,
        &mut extras,
    )
}

/// Executes a single evolutionary step with explicit [`StarExtras`] hooks
/// (`star_evolve_step` in `evolve.f90`).
///
/// # Errors
/// Returns [`StarError`] if a required `other_*` hook is missing, a termination
/// limit is triggered, or all retry attempts fail.
pub fn star_evolve_step_with_extras(
    model: &mut StarModel,
    do_remesh: bool,
    op_split_burn: bool,
    use_bcyclic: bool,
    extras: &mut dyn StarExtras,
) -> Result<EvolveStepReport, StarError> {
    let (rep, _) = star_evolve_step_outcome_with_extras(
        model,
        do_remesh,
        op_split_burn,
        use_bcyclic,
        extras,
    )?;
    Ok(rep)
}

/// Executes upstream `star_evolve_step_part1` (`star/private/evolve.f90:282-469`)
/// for a single non-looping step attempt, as invoked by coupled binary
/// evolution (`binary/private/run_binary_support.f90:455-456`).
///
/// Unlike [`star_evolve_step`], when `first_try` is `false` this preserves
/// `model.step_retry_cnt` and `model.num_retries` across outer binary retries
/// so the solver's `active_max_tries` schedule and retry line search match
/// MESA `26.4.1`.
///
/// `prepare_new_step` runs `prepare_for_new_step`'s `rho = dm/dV` reset
/// (`star/private/evolve.f90:1854-1857`) on the first try. Pass `false`
/// only when the caller has already run
/// [`crate::state::star_utils::set_rho_to_dm_div_dv_for_new_step`] for this step,
/// before any remesh, as the binary step loop does (`#363`). The
/// reset does not depend on `do_remesh`.
///
/// # Errors
/// Returns [`StarError`] if timestep controls are invalid, `dt <= 0` or below
/// `min_timestep_limit`, remeshing fails, or `set_mdot` fails.
pub fn star_evolve_step_part1(
    model: &mut StarModel,
    first_try: bool,
    prepare_new_step: bool,
    do_remesh: bool,
    extras: &mut dyn StarExtras,
) -> Result<StarStepPart1State, StarError> {
    let res = star_evolve_step_part1_inner(
        model,
        first_try,
        prepare_new_step,
        do_remesh,
        extras,
    );
    // `star/private/evolve.f90:72-83`.
    count_step_part1(model, matches!(&res, Err(e) if e.is_retriable()));
    res
}

#[allow(clippy::too_many_lines)]
fn star_evolve_step_part1_inner(
    model: &mut StarModel,
    first_try: bool,
    prepare_new_step: bool,
    do_remesh: bool,
    extras: &mut dyn StarExtras,
) -> Result<StarStepPart1State, StarError> {
    if model.controls.rsp_flag {
        return Err(StarError::InvalidInput(String::from(
            "star_evolve_step_part1 does not support rsp_flag",
        )));
    }
    model.aux.step_hist.termination_code = None;
    model.aux.step_hist.result_reason = ResultReason::Normal;
    // `s% rotational_mdot_boost = 0d0` at the start of every try of
    // `do_step_part1`, before `prepare_for_new_step` (`star/private/evolve.f90:316`);
    // `set_mdot` sets it again only when `rotation_enhancement` runs (`winds.f90:426-474`).
    model.aux.step_hist.rotational_mdot_boost_old = 0.0;
    if first_try {
        model.aux.step_hist.need_to_update_history_now =
            model.doing_first_model_of_run;
        // `prepare_for_new_step` clears the request but leaves
        // `save_profiles_model_priority` alone (`star/private/evolve.f90:
        // 1941-1942`); only `set_save_profiles_info` and a saved profile
        // change it (`do_one_utils.f90:50-55`, `profile.f90:997`).
        model.aux.step_hist.need_to_save_profiles_now = false;
    }
    // `do_evolve_step_part1` checks `is_bad(s% dt)` and `do_step_part1`
    // the hold and the `u_flag`/`v_flag` pair before anything else
    // (`star/private/evolve.f90:57-60, 323-331`).
    do_step_part1_entry_checks(model)?;

    do_step_part1_try_resets(model);
    // `star/private/evolve.f90:355-370`.
    set_first_model_of_run_info(model, first_try);
    if first_try {
        // `s% have_new_generation = .false.` before `prepare_for_new_step`
        // (`star/private/evolve.f90:377`).
        model.aux.mixing.have_new_generation = false;
    }

    let dt_prev = model.dt;
    let mut dt_try = if first_try {
        // `prepare_for_new_step` reads `s% dt_next` only
        // (`star/private/evolve.f90:1830`).
        let dt_next_in = model.dt_next;

        // `prepare_for_new_step` (`star/private/evolve.f90:1830-1852`)
        if dt_next_in <= 0.0 {
            let reason = zero_dt_termination_reason(model);
            return Err(StarError::Terminated {
                model_number: model.model_number,
                reason,
            });
        }
        if dt_next_in < model.controls.min_timestep_limit {
            model.aux.step_hist.result_reason = ResultReason::TimestepLimits;
            return Err(StarError::Terminated {
                model_number: model.model_number,
                reason: String::from("min_timestep_limit"),
            });
        }
        dt_next_in
    } else {
        // `prepare_for_new_try` (`star/private/evolve.f90:1992-2034`) uses
        // `s% dt` directly without validating `s% dt_next` or clamping `dt`.
        model.dt
    };
    // `need_to_setvars = .true.  ! always start fresh` at the start of
    // `do_step_part1`, before `prepare_for_new_step` (`evolve.f90:319, 378`).
    model.aux.need_to_setvars = true;
    // `reset_starting_vectors` at the start of every try
    // (`star/private/evolve.f90:333`, `star/private/star_utils.f90:1563-1580`).
    crate::state::star_utils_start::reset_starting_vectors(model);
    // `set_qs`, `set_m_and_dm`, `set_dm_bar`, then the rotation block of
    // `do_step_part1`, on every try (`star/private/evolve.f90:335-353`). On a
    // first try the binary step loop has run them already, before it resets
    // and remeshes both stars.
    if !first_try || prepare_new_step {
        if let Err(e) = do_step_part1_set_qs_m_and_dm(model)
            .and_then(|()| do_step_part1_rotation(model))
        {
            set_nonzero_ierr_if_retriable(model, &e);
            return Err(e);
        }
    }
    // `prepare_for_new_step` (`star/private/evolve.f90:1854-1857`), unless
    // the caller has prepared the step itself (the binary step loop resets
    // both stars before remeshing them, `#363`).
    if first_try && prepare_new_step {
        if let Err(e) = set_rho_to_dm_div_dv_for_new_step(model) {
            return Err(prepare_for_new_step_failed(
                model,
                "use_xh_to_set_rho_to_dm_div_dV ierr",
                e,
            ));
        }
        // Store mesh info for the ST time smoothing (`evolve.f90:1859-1879`).
        crate::rotation::mix_info::store_prev_mesh_st_info(model);
    }

    let pre_step_dt_old = model.dt_old;
    let pre_step_dt_limit_ratio = model.dt_limit_ratio;
    let pre_step_dt_limit_ratio_old = model.dt_limit_ratio_old;
    let pre_step_mstar_dot_old = model.aux.step_hist.mstar_dot_old;

    model.aux.okay_to_set_mlt_vc = false;
    let (num_splits, num_merges, mut pre_remesh_model) =
        if first_try && do_remesh {
            match remesh_star_before_step(model, dt_prev) {
                Ok(res) => res,
                Err(e) => {
                    // `result_reason` is set by `remesh_star_before_step`.
                    model.aux.okay_to_set_mlt_vc = true;
                    return Err(e);
                }
            }
        } else {
            (0, 0, None)
        };

    // `set_vars_if_needed(s, s% dt_next, 'prepare_for_new_step')` and
    // `new_generation` (`star/private/evolve.f90:376, 1891-1897`), on the
    // first try only (`#841`: retries/redos must not rewrite `*_old`).
    if first_try {
        if let Err(e) = set_vars_for_new_step(model) {
            model.aux.okay_to_set_mlt_vc = true;
            return Err(prepare_for_new_step_failed(
                model,
                "set_vars_if_needed ierr",
                e,
            ));
        }
        // `call set_phot_info(s)  ! this sets Teff and other stuff`
        // (`star/private/evolve.f90:1893`), before `new_generation` copies
        // `Teff` to `Teff_old` (`evolve_support.f90:94`).
        crate::io::report::set_phot_info(model);
        snapshot_step_old_extras(model);
        // `new_generation`, once per step: `gradT_excess_alpha_old =
        // gradT_excess_alpha` and `crystal_core_boundary_mass_old =
        // crystal_core_boundary_mass` (`star/private/evolve_support.f90:104-105`;
        // #777: not on every try, so retries keep the step's `alpha_old`).
        model.aux.mixing.gradt_excess_alpha_old =
            model.aux.mixing.gradt_excess_alpha;
        model.aux.mixing.crystal_core_boundary_mass_old =
            model.aux.crystal_core_boundary_mass;
        // `new_generation` stores `model_number_old = model_number`,
        // `dt_old = dt`, `mstar_dot_old = mstar_dot`, and `power_*_old = power_*`
        // (`star/private/evolve_support.f90:80-100`).
        model.save_old_values();
        // `other_new_generation` (`star/private/evolve_support.f90:107-119`).
        extras.other_new_generation(model).map_err(|e| {
            prepare_for_new_step_failed(model, "new_generation ierr", e)
        })?;
        // `prepare_for_new_step` (`star/private/evolve.f90:1897`).
        model.generations = 2;
        model.time_old_sec = model.time_sec;
    }
    // `new_generation` ends with `need_to_setvars = .true.`
    // (`star/private/evolve_support.f90:121`).
    model.aux.need_to_setvars = true;
    // The energy integrals are evaluated per try, after `set_start_of_step_info`
    // and `set_mdot` (`evolve.f90:409, 427-436`); RSP2 reads `total_energy_old`
    // before the try loop.
    if model.controls.rsp2_flag {
        record_start_of_step_energy_integrals(model);
    }
    snapshot_step_start_extras(model);
    model.aux.okay_to_set_mlt_vc = true;
    let rsp2_e_old = if model.controls.rsp2_flag {
        model.aux.step_hist.total_energy_old
    } else {
        0.0
    };

    let pre_step_time_sec = model.time_sec;
    let prev_dt_limit_ratio_old = model.dt_limit_ratio_old;
    let prev_was_in_limit = model.aux.step_hist.was_in_implicit_wind_limit;
    let saved = PreAttemptScalars {
        dt_old: pre_step_dt_old,
        mstar_dot_old: pre_step_mstar_dot_old,
        dt_limit_ratio: pre_step_dt_limit_ratio,
        dt_limit_ratio_old: prev_dt_limit_ratio_old,
        pre_step_dt_limit_ratio_old,
        was_in_limit: prev_was_in_limit,
        time_sec: pre_step_time_sec,
        time_old_sec: model.time_old_sec,
        phase_of_evolution: model.aux.step_hist.phase_of_evolution,
        using_revised_max_yr_dt: model.aux.step_hist.using_revised_max_yr_dt,
        revised_max_yr_dt: model.aux.step_hist.revised_max_yr_dt,
        max_years_for_timestep: model.controls.max_years_for_timestep,
        max_timestep: model.controls.ts_stop.max_timestep,
        accreted_material_j: model.controls.mix_wind.accreted_material_j,
        time_step_yr: model.aux.time_step_yr,
    };

    if first_try {
        if let Some((reason, rr)) =
            clip_dt_for_new_step(model, pre_step_time_sec, &mut dt_try)
        {
            let _ =
                abandon_step(model, pre_remesh_model.take(), saved, dt_prev);
            model.aux.step_hist.result_reason = rr;
            return Err(StarError::Terminated {
                model_number: model.model_number,
                reason,
            });
        }
    }

    if first_try {
        // `prepare_for_new_step` resets `retry_cnt` once per step (`evolve.f90:1938`);
        // report flags (`need_to_update_history_now`, `need_to_save_profiles_now`)
        // were already initialized at the top of `first_try`.
        model.step_retry_cnt = 0;
        // `star/private/evolve.f90:384-385`.
        model.aux.mixing.have_new_generation = true;
        model.aux.mixing.have_new_cz_bdy_info = false;
        // After `prepare_for_new_step` on the first try
        // (`star/private/evolve.f90:386-396`).
        set_step_switches_for_new_step(model);
        // `s% time_step = s% dt/secyer` (`star/private/evolve.f90:1931`).
        model.aux.time_step_yr = dt_try / SECYER;
    }
    model.dt = dt_try;
    model.solver_first_try_of_step = first_try;
    model.why_tlim_neg_x = false;
    model.aux.step_hist.num_rotation_solver_steps = 0;
    // `prepare_for_new_try` (`star/private/evolve.f90:2012, 2017`): every
    // check inside the step sees the number of the model being computed.
    let target_mod = model.model_number_old + 1;
    model.model_number = target_mod;
    // `s% solver_iter = 0` and `s% solver_adjust_iter = 0`
    // (`star/private/evolve.f90:2009-2010, 2019-2020`).
    model.aux.solver_iter = 0;
    model.solver_adjust_iter = 0;
    check_screening_mode_for_new_try(model)?;
    // `need_to_setvars = .true.  ! always start fresh` and
    // `set_current_to_old` (`star/private/evolve.f90:319, 401`), then
    // `set_start_of_step_info` (`evolve.f90:409`).
    model.aux.need_to_setvars = true;
    // `reset_starting_vectors` at the start of every try
    // (`star/private/evolve.f90:333`, `star/private/star_utils.f90:1563-1580`).
    crate::state::star_utils_start::reset_starting_vectors(model);
    // `star/private/evolve.f90:397`.
    crate::state::star_utils_ext::reset_epsnuc_vectors(model)?;
    set_current_to_old_rotation(model);
    if let Err(e) =
        set_start_of_step_info(model, StartOfStepCall::AfterPrepareForNewTry)
    {
        model.model_number = model.model_number_old;
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    // `star/private/evolve.f90:412-415`.
    if !model.aux.mixing.have_new_cz_bdy_info {
        crate::mix::mix_info::set_cz_bdy_mass(model);
    }
    if let Err(e) = set_step_mdot(model, extras) {
        model.controls.mix_wind.accreted_material_j = saved.accreted_material_j;
        model.model_number = model.model_number_old;
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    // Energy integrals for the new mesh after `set_mdot`, on every try
    // (`star/private/evolve.f90:427-453`).
    if !model.controls.rsp_flag {
        record_start_of_step_energy_integrals(model);
    }

    Ok(StarStepPart1State {
        dt_try,
        dt_prev,
        rsp2_e_old,
        num_splits,
        num_merges,
        pre_remesh_model,
        saved,
        target_mod,
    })
}

/// Evaluates the step's `mstar_dot` (`set_mdot` in
/// `star/private/winds.f90:35-51`, called from `star/private/evolve.f90:427`):
/// `do_set_mdot` then, when `use_other_adjust_mdot`, the `other_adjust_mdot`
/// hook. An unregistered hook is upstream's `null_other_adjust_mdot`, which
/// leaves `mstar_dot` unchanged (`star/other/other_adjust_mdot.f90:31-36`).
fn set_step_mdot(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_set_mdot_with_extras(model, extras)?;
    if model.controls.use_other_adjust_mdot {
        let pre_hook_mdot = model.mstar_dot;
        if let Some(adj_mdot) =
            extras.other_adjust_mdot(model, pre_hook_mdot)?
        {
            model.mstar_dot = adj_mdot;
        }
    }
    Ok(())
}

fn run_post_henyey_omega_mix(
    model: &mut StarModel,
    dt_try: f64,
    target_mod: usize,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if !model.controls.rotation_flag {
        return Ok(());
    }
    crate::hydro::rotation::set_i_rot(model, false);
    crate::hydro::rotation::set_omega(model);
    let dt_omega = if model.controls.mix_wind.premix_omega {
        0.5 * dt_try
    } else {
        dt_try
    };
    match crate::rotation::omega_mix::do_solve_omega_mix_with_extras(
        model, dt_omega, extras,
    )? {
        // `do_mix_omega` does not call `set_rotation_info` after the solve
        // (`star/private/struct_burn_mix.f90:227-249`); the next calls are
        // `set_final_vars`'s and `do_report`'s, after the `implicit_mdot_loop`
        // (`star/private/evolve.f90:695, 720`), both with
        // `skip_w_div_w_crit_roche = .true.`.
        crate::rotation::omega_mix::OmegaMixOutcome::KeepGoing => Ok(()),
        crate::rotation::omega_mix::OmegaMixOutcome::Retry(msg) => {
            Err(StarError::ConvergenceFailure(msg))
        }
        crate::rotation::omega_mix::OmegaMixOutcome::Terminate(msg) => {
            Err(StarError::Terminated {
                model_number: target_mod,
                reason: msg,
            })
        }
    }
}

/// Executes upstream `star_evolve_step_part2` (`star/private/evolve.f90:472-730`)
/// for a single non-looping solver attempt (with only the single-star
/// rotational `implicit_mdot_loop`, never an internal retry cascade).
///
/// # Errors
/// Returns [`StarError`] only for non-retriable input, I/O, or termination
/// errors; retriable solver failures return [`StarStepAttemptOutcome::Retry`].
pub fn star_evolve_step_part2(
    model: &mut StarModel,
    state: StarStepPart1State,
    first_try: bool,
    op_split_burn: bool,
    use_bcyclic: bool,
    extras: &mut dyn StarExtras,
) -> Result<StarStepAttemptOutcome, StarError> {
    let res = star_evolve_step_part2_inner(
        model,
        state,
        first_try,
        op_split_burn,
        use_bcyclic,
        extras,
    );
    // `star/private/evolve.f90:480-492`.
    let retry = match &res {
        Ok(StarStepAttemptOutcome::Retry { .. }) => true,
        Ok(_) => false,
        Err(e) => e.is_retriable(),
    };
    count_step_part2(model, retry);
    res
}

/// Result of [`star_evolve_step_once`]: upstream's `keep_going`, `redo` and
/// `retry` (`star/public/star_lib.f90:541-563`); `terminate` is an `Err`.
#[derive(Debug)]
pub enum StarEvolveStepResult {
    /// `keep_going`: both parts converged.
    KeepGoing(StarStepConverged),
    /// `redo`, from `other_before_struct_burn_mix` or
    /// `other_after_struct_burn_mix` (`star/private/evolve.f90:678-680`).
    Redo,
    /// `retry` from either part, with its reason and cause.
    Retry {
        /// Diagnostic retry cause string.
        reason: String,
        /// Underlying retriable [`StarError`], if any.
        cause: Option<Box<StarError>>,
    },
}

/// `star_evolve_step` (`star/public/star_lib.f90:541-563`): one try of the
/// step, `star_evolve_step_part1` and then, on `keep_going`,
/// `star_evolve_step_part2`, with no retry or redo loop (that loop is the
/// caller's, as in `run_star_support`'s `step_loop`). The remesh and
/// operator-split arguments are read from the controls as the stage path
/// reads them; `use_bcyclic` is the default solver path.
///
/// # Errors
/// `terminate`: a non-retriable error of either part.
pub fn star_evolve_step_once(
    model: &mut StarModel,
    first_try: bool,
    extras: &mut dyn StarExtras,
) -> Result<StarEvolveStepResult, StarError> {
    // Upstream `prepare_for_new_step` / `do_mesh` gates remeshing on
    // `okay_to_remesh` alone (`star/private/evolve.f90:1882, 1970`, #942).
    let do_remesh = model.controls.okay_to_remesh;
    let part1 = match star_evolve_step_part1(model, first_try, true, do_remesh, extras) {
        Ok(state) => state,
        Err(e) if e.is_retriable() => {
            return Ok(StarEvolveStepResult::Retry {
                reason: e.to_string(),
                cause: Some(Box::new(e)),
            })
        }
        Err(e) => return Err(e),
    };
    let op_split_burn = model.controls.op_split_burn;
    let out =
        star_evolve_step_part2(model, part1, first_try, op_split_burn, true, extras)?;
    if std::mem::take(&mut model.aux.struct_burn_mix_redo) {
        return Ok(StarEvolveStepResult::Redo);
    }
    Ok(match out {
        StarStepAttemptOutcome::Converged(c) => StarEvolveStepResult::KeepGoing(c),
        StarStepAttemptOutcome::Retry { reason, cause, .. } => {
            StarEvolveStepResult::Retry { reason, cause }
        }
    })
}

#[allow(clippy::too_many_lines)]
fn star_evolve_step_part2_inner(
    model: &mut StarModel,
    mut state: StarStepPart1State,
    first_try: bool,
    op_split_burn: bool,
    use_bcyclic: bool,
    extras: &mut dyn StarExtras,
) -> Result<StarStepAttemptOutcome, StarError> {
    let dt_try = state.dt_try;
    let target_mod = state.target_mod;
    let saved = state.saved;
    // `do_step_part2` (`star/private/evolve.f90:547-555`) checks `s% dt <= 0`
    // and terminates unconditionally with `t_dt_is_zero`.
    if dt_try <= 0.0 {
        abandon_step(
            model,
            state.pre_remesh_model.take(),
            saved,
            state.dt_prev,
        )?;
        model.aux.step_hist.result_reason = ResultReason::DtIsZero;
        return Err(StarError::Terminated {
            model_number: target_mod,
            reason: String::from("dt_is_zero"),
        });
    }
    let mut mdot_redo = crate::winds::mdot_redo::MdotRedoState::setup(model);
    let mut force_outer_retry = false;
    let mut attempt_first_try = first_try;
    let reset_for_mdot_redo =
        |m: &mut StarModel, next_mdot: f64| -> Result<(), StarError> {
            reset_state_for_mdot_redo(
                m,
                dt_try,
                saved.dt_old,
                saved.dt_limit_ratio_old,
                next_mdot,
            )
        };

    let attempt = loop {
        model.time_sec = model.time_old_sec + dt_try;
        model.star_age = model.time_sec / SECYER;
        if model.v_center != 0.0 {
            model.r_center = model.r_center_old + dt_try * model.v_center;
            if model.r_center < 0.0 {
                break Err(StarError::ConvergenceFailure(format!(
                    "R_center < 0 ({:.3e}) at model {target_mod}",
                    model.r_center
                )));
            }
        }
        // `star/private/evolve.f90:674-675`:
        // `skip_global_corr_coeff_limit = first_try || model_number_for_last_retry != model_number`.
        model.solver_first_try_of_step = attempt_first_try;
        model.solver_skip_global_corr_coeff_limit = attempt_first_try
            || model.aux.step_hist.model_number_for_last_retry
                != target_mod as i64;

        let step_try = run_step_pre_solve_and_burn_mix(
            model,
            dt_try,
            op_split_burn,
            use_bcyclic,
            extras,
        );

        match step_try {
            Ok(rep) if rep.converged => {
                match finish_mdot_attempt(
                    model,
                    &mut mdot_redo,
                    dt_try,
                    target_mod,
                    extras,
                ) {
                    Ok(MdotPostSolveOutcome::Accept) => break Ok(rep),
                    Ok(MdotPostSolveOutcome::Redo(new_mdot)) => {
                        reset_for_mdot_redo(model, new_mdot)?;
                        extras.other_set_current_to_old(model);
                        attempt_first_try = false;
                    }
                    Ok(MdotPostSolveOutcome::ForceRetry) => {
                        force_outer_retry = true;
                        break Ok(rep);
                    }
                    Err(e) => break Err(e),
                }
            }
            other => {
                // `star/private/evolve.f90:678-680`: return `retry` directly to
                // the outer driver without swallowing retries internally.
                break other;
            }
        }
    };

    if matches!(&attempt, Err(e) if !e.is_retriable()) {
        let err = attempt.expect_err("matched non-retriable StarError above");
        crate::controls::output::maybe_report_ierr(
            model.controls.output.report_ierr,
            &err,
        );
        abandon_step(
            model,
            state.pre_remesh_model.take(),
            saved,
            state.dt_prev,
        )?;
        return Err(err);
    }

    // `set_final_vars` after the `implicit_mdot_loop`, unless `RSP_flag`
    // (`star/private/evolve.f90:692-701`); an `ierr` is `failed`, a retry
    // with `nonzero_ierr` (`:736-744`).
    let attempt = match attempt {
        Ok(rep)
            if rep.converged
                && !force_outer_retry
                && !model.controls.rsp_flag =>
        {
            match crate::hydro::vars::set_final_vars(model, dt_try) {
                Ok(()) => {
                    finish_set_final_vars_mlt_vc(model);
                    Ok(rep)
                }
                Err(e) => {
                    set_nonzero_ierr_if_retriable(model, &e);
                    Err(e)
                }
            }
        }
        other => other,
    };
    if let Ok(rep) = attempt {
        if rep.converged && !force_outer_retry {
            // `s% time = s% time_old + dt; s% star_age = s% time/secyer`
            // (`star/private/evolve.f90:567-568`).
            model.time_old_sec = saved.time_sec;
            model.time_sec = saved.time_sec + dt_try;
            model.star_age = model.time_sec / SECYER;
            model.dt = dt_try;
            // Global energy accounting (`star/private/evolve.f90:1079-1590`)
            // runs at the in-step `model_number`; velocity time-centering is
            // keyed on `model_number_old` there and in `setup_dL_dm`.
            update_step_energy_conservation(model, dt_try)?;
            if let Some(reason) = non_finite_energy_error_reason(model) {
                abandon_step(
                    model,
                    state.pre_remesh_model.take(),
                    saved,
                    state.dt_prev,
                )?;
                // `mesa_error` (`star/private/evolve.f90:1337, 1548, 1575`).
                return Err(StarError::InvalidInput(String::from(reason)));
            }

            apply_max_timestep_hi_t_limit(model);
            // `star/private/evolve.f90:715`: update persisted end-of-step
            // burning powers after convergence (`set_power_info`).
            crate::state::core_boundaries::set_power_info(model)?;
            // `star/private/evolve.f90:717`.
            model.aux.step_hist.total_angular_momentum =
                Some(crate::hydro::rotation::total_angular_momentum(model));
            // `do_report` (`star/private/evolve.f90:720-721`,
            // `star/private/report.f90:177, 260, 276-327, 906`).
            crate::evolve::support::do_report_rotation_info(model);
            if let Err(e) = crate::io::report::do_report_summaries(model) {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
            crate::io::report::set_phot_info(model);
            crate::state::core_boundaries::store_report_core_info(model);
            // `star/private/evolve.f90:725-728, 490-493`.
            model.run_counters.set_total_elapsed_time();
            return Ok(StarStepAttemptOutcome::Converged(StarStepConverged {
                solver_report: rep,
                dt: dt_try,
                rsp2_e_old: state.rsp2_e_old,
                num_splits: state.num_splits,
                num_merges: state.num_merges,
            }));
        }
        let why_tlim_neg_x = model.why_tlim_neg_x;
        let why = describe_retry_cause(&Ok(rep), force_outer_retry, None);
        if crate::io::step_trace::enabled(target_mod) {
            let mut jl = crate::io::step_trace::JsonLine::new("star_retry");
            jl.field_usize("model", target_mod);
            jl.field_f64("dt", dt_try);
            jl.field_usize("retries", model.step_retry_cnt);
            jl.field_str("why", &why);
            jl.emit();
        }
        abandon_step(model, None, saved, state.dt_prev)?;
        extras.other_set_current_to_old(model);
        model.why_tlim_neg_x = why_tlim_neg_x;
        return Ok(StarStepAttemptOutcome::Retry {
            reason: why,
            why_tlim_neg_x,
            cause: None,
        });
    }

    let why_tlim_neg_x = model.why_tlim_neg_x;
    let why = describe_retry_cause(&attempt, force_outer_retry, None);
    let err = attempt.expect_err("handled Ok branch above");
    crate::controls::output::maybe_report_ierr(
        model.controls.output.report_ierr,
        &err,
    );
    if crate::io::step_trace::enabled(target_mod) {
        let mut jl = crate::io::step_trace::JsonLine::new("star_retry");
        jl.field_usize("model", target_mod);
        jl.field_f64("dt", dt_try);
        jl.field_usize("retries", model.step_retry_cnt);
        jl.field_str("why", &why);
        jl.emit();
    }
    abandon_step(model, None, saved, state.dt_prev)?;
    extras.other_set_current_to_old(model);
    model.why_tlim_neg_x = why_tlim_neg_x;
    Ok(StarStepAttemptOutcome::Retry {
        reason: why,
        why_tlim_neg_x,
        cause: Some(Box::new(err)),
    })
}

/// Evaluates upstream `star_pick_next_timestep`
/// (`star/private/evolve.f90:2037-2145`) after a converged
/// [`star_evolve_step_part2`] attempt (`binary/private/run_binary_support.f90:546-558`).
///
/// # Errors
/// Returns [`StarError`] if a termination limit or hook error occurs.
pub fn star_pick_next_timestep_after_step(
    model: &mut StarModel,
    conv: &StarStepConverged,
    retries: usize,
    extras: &mut dyn StarExtras,
) -> Result<StarPickTimestepOutcome, StarError> {
    let (ts_action, ts_rep, ts_extra_redo) =
        timestep_controller_with_extras(model, extras)?;
    if ts_extra_redo {
        return Ok(StarPickTimestepOutcome::Retry {
            reason: String::from("other_timestep_limit requested redo"),
            why_tlim_neg_x: model.why_tlim_neg_x,
        });
    }
    if crate::io::step_trace::enabled(model.model_number) {
        let mut jl = crate::io::step_trace::JsonLine::new("star_step");
        jl.field_usize("model", model.model_number);
        jl.field_f64("dt", conv.dt);
        jl.field_usize("retries", retries);
        jl.field_str("action", &format!("{ts_action:?}"));
        jl.field_f64("dt_next", ts_rep.dt_next);
        jl.field_str("reason", &format!("{:?}", ts_rep.reason));
        jl.field_f64("varcontrol", ts_rep.varcontrol);
        jl.field_f64("mdot", model.mstar_dot);
        jl.emit();
    }
    match ts_action {
        TimestepAction::KeepGoing => {
            Ok(StarPickTimestepOutcome::KeepGoing(finalize_accepted_step(
                model,
                conv.solver_report.iterations,
                ts_rep.varcontrol,
                Some(ts_rep.dt_next),
                conv.dt,
                conv.rsp2_e_old,
                retries,
                conv.num_splits,
                conv.num_merges,
                true,
            )))
        }
        TimestepAction::Retry(reason) => Ok(StarPickTimestepOutcome::Retry {
            reason,
            why_tlim_neg_x: model.why_tlim_neg_x,
        }),
        TimestepAction::Terminate(reason) => Err(StarError::Terminated {
            model_number: model.model_number,
            reason,
        }),
        TimestepAction::TerminateBlank => Err(StarError::Terminated {
            model_number: model.model_number,
            reason: String::new(),
        }),
    }
}

/// Finalizes an accepted terminating step after [`star_evolve_step_part2`]
/// without triggering timestep-controller retries
/// (`binary/private/run_binary_support.f90:546-561`).
///
/// Upstream skips `star_finish_step` on `terminate`
/// (`star/job/run_star_support.f90:740-744`), leaving
/// `doing_first_model_of_run` intact until `terminate_normal_evolve_loop`
/// (`star/private/timestep.f90:132`, `star/private/history.f90:313`,
/// `star/private/evolve.f90:2366`).
pub fn star_finalize_terminated_step(
    model: &mut StarModel,
    conv: &StarStepConverged,
    retries: usize,
) -> EvolveStepReport {
    let (ts_action, ts_rep) = timestep_controller(model);
    let picked_dt_next = matches!(ts_action, TimestepAction::KeepGoing)
        .then_some(ts_rep.dt_next);
    finalize_accepted_step(
        model,
        conv.solver_report.iterations,
        ts_rep.varcontrol,
        picked_dt_next,
        conv.dt,
        conv.rsp2_e_old,
        retries,
        conv.num_splits,
        conv.num_merges,
        false,
    )
}

fn check_max_age_reached_reason(model: &StarModel) -> Option<String> {
    let c = &model.controls;
    let time_sec = model.time_sec;
    if c.max_age > 0.0 && time_sec >= c.max_age * SECYER {
        return Some(String::from("max_age"));
    }
    if c.ts_stop.max_age_in_days > 0.0
        && time_sec >= c.ts_stop.max_age_in_days * SECDAY
    {
        return Some(String::from("max_age_in_days"));
    }
    if c.max_age_in_seconds
        .is_some_and(|s| s > 0.0 && time_sec >= s)
    {
        return Some(String::from("max_age_in_seconds"));
    }
    None
}

fn exceeds_clight_velocity(model: &StarModel) -> bool {
    if !model.controls.ts_stop.retry_for_v_above_clight {
        return false;
    }
    (model.controls.v_flag && model.v.iter().any(|v| v.abs() > CLIGHT))
        || (model.controls.u_flag && model.u.iter().any(|u| u.abs() > CLIGHT))
}

#[inline]
fn set_nonzero_ierr_if_retriable(model: &mut StarModel, err: &StarError) {
    if err.is_retriable() {
        model.aux.step_hist.result_reason = ResultReason::NonzeroIerr;
    }
}

enum MdotPostSolveOutcome {
    Accept,
    Redo(f64),
    ForceRetry,
}

fn run_step_pre_solve_and_burn_mix(
    model: &mut StarModel,
    dt_try: f64,
    op_split_burn: bool,
    use_bcyclic: bool,
    extras: &mut dyn StarExtras,
) -> Result<crate::solver::henyey::HenyeySolverReport, StarError> {
    // `s% okay_to_set_mixing_info = .true.` and `set_vars_if_needed(s, dt,
    // 'start of implicit_mdot_loop')` (`star/private/evolve.f90:569, 580`).
    if let Err(e) = crate::evolve::support::set_vars_for_new_try(model) {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    if let Err(e) = do_adjust_mass_step(model, dt_try) {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    if model.mstar_dot != 0.0 && !model.controls.rsp_flag {
        if let Err(e) = refresh_mixing_state(model, dt_try, &[]) {
            set_nonzero_ierr_if_retriable(model, &e);
            return Err(e);
        }
    }
    if let Err(e) = apply_step_pre_physics_with_extras(model, dt_try, extras) {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    do_struct_burn_mix(model, dt_try, op_split_burn, use_bcyclic, &[])
}

fn finish_mdot_attempt(
    model: &mut StarModel,
    mdot_redo: &mut crate::winds::mdot_redo::MdotRedoState,
    dt_try: f64,
    target_mod: usize,
    extras: &mut dyn StarExtras,
) -> Result<MdotPostSolveOutcome, StarError> {
    if exceeds_clight_velocity(model) {
        return Err(StarError::ConvergenceFailure(format!(
            "velocity exceeded clight at model {target_mod}"
        )));
    }
    // `if (.not. s% j_rot_flag) do_struct_burn_mix = do_mix_omega(s,dt)`
    // (`star/private/struct_burn_mix.f90:201-202`).
    let omega_res = if model.controls.j_rot_flag {
        Ok(())
    } else {
        run_post_henyey_omega_mix(model, dt_try, target_mod, extras)
    };
    if model.controls.use_other_after_struct_burn_mix {
        // `call s% other_after_struct_burn_mix(s% id, dt, do_struct_burn_mix)`
        // (`star/private/struct_burn_mix.f90:204-205`): its `res` is
        // `intent(out)` (`star/other/other_after_struct_burn_mix.f90`) and
        // replaces the result of `do_mix_omega`.
        if let Err(e) = omega_res {
            if !e.is_retriable() {
                return Err(e);
            }
        }
        let hook =
            model
                .aux
                .other_after_struct_burn_mix
                .clone()
                .ok_or_else(|| {
                    StarError::InvalidInput(String::from(
                        "use_other_after_struct_burn_mix = .true. requires an \
                     other_after_struct_burn_mix hook",
                    ))
                })?;
        match hook.call(model, dt_try) {
            Ok(ExtrasDirective::KeepGoing) => {}
            Ok(other) => {
                return Err(
                    crate::evolve::struct_burn_mix::struct_burn_mix_directive_error(
                        model,
                        other,
                        "other_after_struct_burn_mix",
                    ),
                );
            }
            Err(e) => {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
        }
    } else if let Err(e) = omega_res {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    match mdot_redo.select_action_with_extras(model, dt_try, extras) {
        Ok(crate::winds::mdot_redo::SelectMdotAction::Accept) => {
            Ok(MdotPostSolveOutcome::Accept)
        }
        Ok(crate::winds::mdot_redo::SelectMdotAction::RedoWithMdot(
            new_mdot,
        )) => Ok(MdotPostSolveOutcome::Redo(new_mdot)),
        Ok(crate::winds::mdot_redo::SelectMdotAction::ForceRetry) => {
            // `star/private/evolve.f90:972`: forced retry sets `nonzero_ierr`.
            model.aux.step_hist.result_reason = ResultReason::NonzeroIerr;
            Ok(MdotPostSolveOutcome::ForceRetry)
        }
        Err(e) => {
            set_nonzero_ierr_if_retriable(model, &e);
            Err(e)
        }
    }
}

pub(crate) fn star_evolve_step_outcome_with_extras(
    model: &mut StarModel,
    do_remesh: bool,
    op_split_burn: bool,
    use_bcyclic: bool,
    extras: &mut dyn StarExtras,
) -> Result<(EvolveStepReport, Option<String>), StarError> {
    star_evolve_step_outcome_checked(
        model,
        do_remesh,
        op_split_burn,
        use_bcyclic,
        extras,
        StepChecks::Run,
    )
}

/// Which model checks a step runs between the solve and
/// `pick_next_timestep`.
pub(crate) enum StepChecks<'a> {
    /// Standalone evolve step: `star_check_model`, `extras_check_model`, and
    /// `finalize_accepted_step` clearing `doing_first_model_of_run`.
    Run,
    /// Multi-step stage evolve loop (`star/job/run_star_support.f90:207-244, 732-744`):
    /// defers `star_finish_step` (`doing_first_model_of_run = .false.`,
    /// `evolve.f90:2366`) until after `extras_finish_step` and history logging.
    /// Holds the run directory, where `stop_is_requested` looks for its
    /// file on each pass of `step_loop`
    /// (`star/job/run_star_support.f90:204-208`).
    RunStage(&'a std::path::Path),
    /// The `do_internal_evolve` step loop (`star/private/relax.f90:4068-4126`):
    /// the relax's `adjust_model` between `do_evolve_step_part1` and
    /// `do_evolve_step_part2`, and its `check_model` (`do_bare_bones_check_model`
    /// and hook) in place of `star_check_model` and `extras_check_model`, leaving
    /// `doing_first_model_of_run` until `finish_step` (`relax.f90:4114`).
    Relax(&'a mut dyn RelaxHooks),
}

/// Upstream `get_history_info` (`star/private/do_one_utils.f90:507-536`).
///
/// Every `write_header_frequency*terminal_interval` models after the first
/// model of the run, writes the terminal header (`:526-532`). When
/// `terminal_interval > 0` matches or `do_write` is true, writes the
/// terminal summary (`do_terminal_summary`, `:533`); with
/// `num_trace_history_values > 0` its `show_trace_history_values` ->
/// `do_get_data_for_history_columns` (`do_one_utils.f90:448, 468-469`)
/// evaluates history columns and clears `need_to_set_history_names_etc`
/// (`history.f90:499`). When `history_interval > 0` matches or `do_write` is
/// true, arms `*need_update_history = true` (`do_one_utils.f90:534`).
/// Returns `logged`.
///
/// # Errors
/// As [`crate::io::terminal::do_terminal_summary`].
fn eval_get_history_info(
    model: &mut StarModel,
    do_write: bool,
    need_update_history: &mut bool,
    extras: &dyn StarExtras,
) -> Result<bool, StarError> {
    let o = &model.controls.output;
    let mnum = model.model_number;
    let hist_int = crate::io::logs_writer::effective_history_interval(
        o,
        model.aux.step_hist.history_interval_override,
    );
    let write_history =
        hist_int > 0 && (do_write || mnum.is_multiple_of(hist_int));
    let write_terminal = usize::try_from(o.terminal_interval)
        .ok()
        .filter(|&term_int| term_int > 0)
        .is_some_and(|term_int| do_write || mnum.is_multiple_of(term_int));
    let logged = write_history || write_terminal;
    if !logged {
        return Ok(false);
    }
    if write_terminal && o.num_trace_history_values > 0 {
        if model.controls.output.need_to_set_history_names_etc {
            // `do_name` (`star/private/history.f90:591-592`).
            model.history_names.define_on_next_row = true;
        }
        model.controls.output.need_to_set_history_names_etc = false;
    }
    let first = model.doing_first_model_of_run;
    crate::io::terminal::get_history_info_terminal(
        model,
        write_terminal,
        first,
        &crate::io::terminal::HistoryValueSources::single(extras),
    )?;
    if write_history {
        *need_update_history = true;
    }
    Ok(true)
}

/// Evaluates `get_history_info` directly against
/// `model.aux.step_hist.need_to_update_history_now`.
///
/// # Errors
/// As [`eval_get_history_info`].
pub(crate) fn apply_get_history_info(
    model: &mut StarModel,
    do_write: bool,
    extras: &dyn StarExtras,
) -> Result<(), StarError> {
    let mut need_update = model.aux.step_hist.need_to_update_history_now;
    eval_get_history_info(model, do_write, &mut need_update, extras)?;
    model.aux.step_hist.need_to_update_history_now = need_update;
    Ok(())
}

/// Executes one step with its retry and redo cascade, running the model
/// checks selected by `checks` ([`star_evolve_step_outcome_with_extras`] runs
/// [`StepChecks::Run`]).
#[allow(clippy::too_many_lines)]
pub(crate) fn star_evolve_step_outcome_checked(
    model: &mut StarModel,
    do_remesh: bool,
    op_split_burn: bool,
    use_bcyclic: bool,
    extras: &mut dyn StarExtras,
    mut checks: StepChecks<'_>,
) -> Result<(EvolveStepReport, Option<String>), StarError> {
    if model.controls.rsp_flag && matches!(checks, StepChecks::Relax(_)) {
        return Err(StarError::InvalidInput(String::from(
            "do_internal_evolve with RSP_flag (star/private/relax.f90:4068) \
             is not ported",
        )));
    }
    model.aux.step_hist.termination_code = None;
    model.aux.step_hist.result_reason = ResultReason::Normal;
    let clear_first_model = matches!(checks, StepChecks::Run);
    // `s% rotational_mdot_boost = 0d0` at the start of every try of
    // `do_step_part1`, before `prepare_for_new_step` (`star/private/evolve.f90:316`);
    // `set_mdot` sets it again only when `rotation_enhancement` runs (`winds.f90:426-474`).
    model.aux.step_hist.rotational_mdot_boost_old = 0.0;
    model.aux.step_hist.need_to_update_history_now =
        model.doing_first_model_of_run;
    // `prepare_for_new_step` clears the request and keeps the priority
    // (`star/private/evolve.f90:1941-1942`).
    model.aux.step_hist.need_to_save_profiles_now = false;
    let retry_fac = model.controls.ts_stop.timestep_factor_for_retries;
    do_step_part1_entry_checks(model)?;
    // `s% have_new_generation = .false.` before `prepare_for_new_step`
    // (`star/private/evolve.f90:377`).
    model.aux.mixing.have_new_generation = false;
    if model.controls.rsp_flag {
        return do_evolve_one_step_rsp(model, extras, clear_first_model);
    }

    let dt_prev = model.dt;
    // `star/private/evolve.f90:1830`.
    let mut dt_next_in = model.dt_next;

    // `prepare_for_new_step` (`star/private/evolve.f90:1830-1852`)
    if dt_next_in <= 0.0 {
        let reason = zero_dt_termination_reason(model);
        return Err(StarError::Terminated {
            model_number: model.model_number,
            reason,
        });
    }
    if dt_next_in < model.controls.min_timestep_limit {
        model.aux.step_hist.result_reason = ResultReason::TimestepLimits;
        return Err(StarError::Terminated {
            model_number: model.model_number,
            reason: String::from("min_timestep_limit"),
        });
    }
    // `need_to_setvars = .true.  ! always start fresh` at the start of
    // `do_step_part1`, before `prepare_for_new_step` (`evolve.f90:319, 378`).
    model.aux.need_to_setvars = true;
    // `reset_starting_vectors` at the start of every try
    // (`star/private/evolve.f90:333`, `star/private/star_utils.f90:1563-1580`).
    crate::state::star_utils_start::reset_starting_vectors(model);
    // `set_qs`, `set_m_and_dm`, `set_dm_bar` and the rotation block of
    // `do_step_part1` (`star/private/evolve.f90:335-353`) for the first try;
    // a redo or retry runs them at the top of the try loop.
    if let Err(e) = do_step_part1_set_qs_m_and_dm(model)
        .and_then(|()| do_step_part1_rotation(model))
    {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    // `prepare_for_new_step` (`star/private/evolve.f90:1854-1857`).
    if let Err(e) = set_rho_to_dm_div_dv_for_new_step(model) {
        return Err(prepare_for_new_step_failed(
            model,
            "use_xh_to_set_rho_to_dm_div_dV ierr",
            e,
        ));
    }
    // Store mesh info for the ST time smoothing (`evolve.f90:1859-1879`).
    crate::rotation::mix_info::store_prev_mesh_st_info(model);
    // The same block stores `prev_mesh_xh`, `prev_mesh_xa`, `prev_mesh_dq`
    // and the rest on every non-RSP step and clears
    // `prev_mesh_species_or_nvar_hydro_changed` (`evolve.f90:1859-1869`);
    // `update_nvar_allocs` and `adjust_xyz` set it again when `species` or
    // `nvar_hydro` change (`alloc.f90:214`, `adjust_xyz.f90:160`). The
    // `species` and layout at this point stand in for that flag on a retry.
    // `prev_mesh_dq` is kept unnormalized: every retry copies it into
    // `dq_old` before `normalize_dqs` (`evolve.f90:2196, 2202`).
    let prev_mesh = (!model.controls.rsp_flag).then(|| {
        (
            model.species,
            model.layout.clone(),
            model.dq[..model.nz].to_vec(),
        )
    });

    let pre_step_dt_old = model.dt_old;
    let pre_step_dt_limit_ratio = model.dt_limit_ratio;
    let pre_step_dt_limit_ratio_old = model.dt_limit_ratio_old;
    let pre_step_mstar_dot_old = model.aux.step_hist.mstar_dot_old;

    // Keep `okay_to_set_mlt_vc = false` across `remesh_star_before_step` until
    // `save_old_values()` copies `mlt_vc` into `mlt_vc_old` (`evolve.f90:321`,
    // `evolve_support.f90:58, 193-195`).
    model.aux.okay_to_set_mlt_vc = false;
    let (mut num_splits, mut num_merges, mut pre_remesh_model) = if do_remesh {
        match remesh_star_before_step(model, dt_prev) {
            Ok(res) => res,
            Err(e) => {
                // `result_reason` is set by `remesh_star_before_step`.
                model.aux.okay_to_set_mlt_vc = true;
                return Err(e);
            }
        }
    } else {
        (0, 0, None)
    };

    // `set_vars_if_needed(s, s% dt_next, 'prepare_for_new_step')`
    // (`star/private/evolve.f90:1891`).
    if let Err(e) = set_vars_for_new_step(model) {
        model.aux.okay_to_set_mlt_vc = true;
        return Err(prepare_for_new_step_failed(
            model,
            "set_vars_if_needed ierr",
            e,
        ));
    }
    // `call set_phot_info(s)  ! this sets Teff and other stuff`
    // (`star/private/evolve.f90:1893`), before `new_generation` copies
    // `Teff` to `Teff_old` (`evolve_support.f90:94`).
    crate::io::report::set_phot_info(model);
    snapshot_step_old_extras(model);
    // `new_generation`: `gradT_excess_alpha_old = gradT_excess_alpha` and
    // `crystal_core_boundary_mass_old = crystal_core_boundary_mass`
    // (`star/private/evolve_support.f90:104-105`).
    model.aux.mixing.gradt_excess_alpha_old =
        model.aux.mixing.gradt_excess_alpha;
    model.aux.mixing.crystal_core_boundary_mass_old =
        model.aux.crystal_core_boundary_mass;
    // `new_generation` stores `model_number_old = model_number`,
    // `dt_old = dt`, `mstar_dot_old = mstar_dot`, and `power_*_old = power_*`
    // (`star/private/evolve_support.f90:80-100`).
    model.save_old_values();
    // `other_new_generation` (`star/private/evolve_support.f90:107-119`).
    extras.other_new_generation(model).map_err(|e| {
        prepare_for_new_step_failed(model, "new_generation ierr", e)
    })?;
    // `new_generation` ends with `need_to_setvars = .true.`
    // (`star/private/evolve_support.f90:121`).
    model.aux.need_to_setvars = true;
    // `prepare_for_new_step` (`star/private/evolve.f90:1897`).
    model.generations = 2;
    // The energy integrals are evaluated per try, after `set_start_of_step_info`
    // and `set_mdot` (`evolve.f90:409, 427-436`); RSP2 reads `total_energy_old`
    // before the try loop.
    if model.controls.rsp2_flag {
        record_start_of_step_energy_integrals(model);
    }
    snapshot_step_start_extras(model);
    model.aux.okay_to_set_mlt_vc = true;
    model.time_old_sec = model.time_sec;
    let rsp2_e_old = if model.controls.rsp2_flag {
        model.aux.step_hist.total_energy_old
    } else {
        0.0
    };

    let pre_step_time_sec = model.time_sec;
    let prev_dt_limit_ratio_old = model.dt_limit_ratio_old;
    let prev_was_in_limit = model.aux.step_hist.was_in_implicit_wind_limit;
    let saved = PreAttemptScalars {
        dt_old: pre_step_dt_old,
        mstar_dot_old: pre_step_mstar_dot_old,
        dt_limit_ratio: pre_step_dt_limit_ratio,
        dt_limit_ratio_old: prev_dt_limit_ratio_old,
        pre_step_dt_limit_ratio_old,
        was_in_limit: prev_was_in_limit,
        time_sec: pre_step_time_sec,
        time_old_sec: model.time_old_sec,
        phase_of_evolution: model.aux.step_hist.phase_of_evolution,
        using_revised_max_yr_dt: model.aux.step_hist.using_revised_max_yr_dt,
        revised_max_yr_dt: model.aux.step_hist.revised_max_yr_dt,
        max_years_for_timestep: model.controls.max_years_for_timestep,
        max_timestep: model.controls.ts_stop.max_timestep,
        accreted_material_j: model.controls.mix_wind.accreted_material_j,
        time_step_yr: model.aux.time_step_yr,
    };

    if let Some((reason, rr)) =
        clip_dt_for_new_step(model, pre_step_time_sec, &mut dt_next_in)
    {
        let _ = abandon_step(model, pre_remesh_model.take(), saved, dt_prev);
        model.aux.step_hist.result_reason = rr;
        return Err(StarError::Terminated {
            model_number: model.model_number,
            reason,
        });
    }
    let mut dt_try = dt_next_in;
    // `s% time_step = s% dt/secyer` (`star/private/evolve.f90:1931`).
    model.aux.time_step_yr = dt_try / SECYER;

    // `prepare_for_new_step` (`star/private/evolve.f90:1942`) followed by
    // `set_step_switches_for_new_step` (`star/private/evolve.f90:386-396`).
    model.aux.step_hist.need_to_update_history_now =
        model.doing_first_model_of_run;
    // `s% have_new_generation = .true.` and `s% have_new_cz_bdy_info =
    // .false.` once per step, after `prepare_for_new_step`
    // (`star/private/evolve.f90:384-385`).
    model.aux.mixing.have_new_generation = true;
    model.aux.mixing.have_new_cz_bdy_info = false;
    set_step_switches_for_new_step(model);

    let dt_floor =
        spyres_autodiff::f_max_mesa(model.controls.min_timestep_limit, 0.0);
    let max_retries = model.controls.ts_stop.retry_limit;
    let target_mod = model.model_number_old + 1;
    let mut retries = 0_usize;
    let mut redo_cnt = 0_usize;
    let mut first_try = true;
    let mut need_update_history = model.doing_first_model_of_run;
    // `do_one_check_model` only ever sets the request and its priority
    // (`set_save_profiles_info`, `star/private/do_one_utils.f90:50-55`), so
    // the latch starts from the star's current values.
    let mut need_save_profiles = model.aux.step_hist.need_to_save_profiles_now;
    let mut save_profiles_priority =
        model.aux.step_hist.save_profiles_model_priority;

    loop {
        // `stop_is_requested(s)` at the top of every pass of `step_loop`
        // (`star/job/run_star_support.f90:204-208`). On a redo or retry pass
        // `s% model_number` is still the failed try's, `model_number_old + 1`
        // (`star/private/evolve.f90:2017`; `prepare_to_retry` and
        // `prepare_to_redo` leave it), and `result_reason` is the failed
        // try's. The first pass is checked by the stage stepper.
        if !first_try {
            if let StepChecks::RunStage(dir) = &checks {
                let mn = model.model_number_old + 1;
                if crate::init::run_star_support_extra::stop_is_requested(
                    mn,
                    &model.job.stop_if_this_file_exists,
                    dir,
                ) {
                    return Err(StarError::Terminated {
                        model_number: mn,
                        reason: String::new(),
                    });
                }
            }
        }
        // `prepare_for_new_try` (`star/private/evolve.f90:2007, 2016`): reset
        // `result_reason` at the start of every try so retries/redos start clean
        // and only retain the cause of the terminating retry/redo.
        model.aux.step_hist.result_reason = ResultReason::Normal;
        model.dt = dt_try;
        model.step_retry_cnt = retries;
        // `need_to_setvars = .true.  ! always start fresh`
        // (`star/private/evolve.f90:319`).
        model.aux.need_to_setvars = true;
        // `reset_starting_vectors` at the start of every try
        // (`star/private/evolve.f90:333`, `star/private/star_utils.f90:1563-1580`).
        crate::state::star_utils_start::reset_starting_vectors(model);
        // `s% rotational_mdot_boost = 0d0` at the start of every try of
        // `do_step_part1` (`star/private/evolve.f90:316`); `set_mdot` sets it
        // again only when `rotation_enhancement` runs (`winds.f90:426-474`).
        model.aux.step_hist.rotational_mdot_boost_old = 0.0;
        // `do_step_part1` runs `set_qs`, `set_m_and_dm`, `set_dm_bar` and its
        // rotation block on every try (`star/private/evolve.f90:335-353`); the
        // first try ran them before `prepare_for_new_step`.
        if !first_try {
            // `do_evolve_step_part1` and `do_step_part1` entry checks on a
            // redo or retry (`star/private/evolve.f90:57-60, 323-331`).
            do_step_part1_entry_checks(model)?;
            if let Err(e) = do_step_part1_set_qs_m_and_dm(model)
                .and_then(|()| do_step_part1_rotation(model))
            {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
        }
        do_step_part1_try_resets(model);
        // `do_step_part1` writes the terminal header on the first try and
        // sets the `initial_*` values and the hold on every try of the first
        // model, retries included (`star/private/evolve.f90:355-370`).
        set_first_model_of_run_info(model, first_try);
        model.solver_first_try_of_step = first_try;
        model.why_tlim_neg_x = false;
        model.aux.step_hist.num_rotation_solver_steps = 0;
        // `prepare_for_new_try` (`star/private/evolve.f90:2012, 2017`): every
        // try, including retries and redos, computes model
        // `model_number_old + 1`, and every check inside the step sees it.
        model.model_number = target_mod;
        // `s% solver_iter = 0` and `s% solver_adjust_iter = 0`
        // (`star/private/evolve.f90:2009-2010, 2019-2020`).
        model.aux.solver_iter = 0;
        model.solver_adjust_iter = 0;
        check_screening_mode_for_new_try(model)?;
        // `do_step_part1` from `reset_epsnuc_vectors` to the energy
        // integrals (`star/private/evolve.f90:397-453`). A failure there is
        // `failed(...)`: `do_step_part1 = retry` with `nonzero_ierr`
        // (`:457-467`), which `do_evolve_step_part1` counts (`:72-83`).
        let part1: Result<(), StarError> = 'part1: {
            // `star/private/evolve.f90:397`.
            if let Err(e) =
                crate::state::star_utils_ext::reset_epsnuc_vectors(model)
            {
                break 'part1 Err(e);
            }
            // `set_current_to_old` (`star/private/evolve.f90:401`).
            set_current_to_old_rotation(model);
            // `set_start_of_step_info` (`star/private/evolve.f90:409`),
            // before `set_mdot` (`evolve.f90:427`).
            if let Err(e) = set_start_of_step_info(
                model,
                StartOfStepCall::AfterPrepareForNewTry,
            ) {
                break 'part1 Err(e);
            }
            // `star/private/evolve.f90:412-415`.
            if !model.aux.mixing.have_new_cz_bdy_info {
                crate::mix::mix_info::set_cz_bdy_mass(model);
            }
            if let Err(e) = set_step_mdot(model, extras) {
                break 'part1 Err(e);
            }
            // Energy integrals for the new mesh after `set_mdot`, on every
            // try (`star/private/evolve.f90:427-453`).
            if !model.controls.rsp_flag {
                record_start_of_step_energy_integrals(model);
            }
            Ok(())
        };
        let part1_retry = matches!(&part1, Err(e) if e.is_retriable());
        count_step_part1(model, part1_retry);
        let mut part1_err = None;
        if let Err(e) = part1 {
            if !part1_retry {
                model.controls.mix_wind.accreted_material_j =
                    saved.accreted_material_j;
                model.model_number = model.model_number_old;
                return Err(e);
            }
            set_nonzero_ierr_if_retriable(model, &e);
            part1_err = Some(e);
        }
        let mut force_outer_retry = false;
        let mut adjust_redo = false;
        let mut part2_called = false;
        let mut attempt = 'try_part2: {
            if let Some(e) = part1_err {
                // `do_step_part1` returned `retry`: `do_step_part2` is not called
                // (`star/job/run_star_support.f90`, `step_loop`).
                break 'try_part2 Err(e);
            }
            // `result = adjust_model(...)` between `do_evolve_step_part1` and
            // `do_evolve_step_part2` (`star/private/relax.f90:4070-4071`).
            let adjusted = match &mut checks {
                StepChecks::Relax(hooks) => hooks.adjust_model(model),
                StepChecks::Run | StepChecks::RunStage(_) => {
                    Ok(RelaxHookResult::KeepGoing)
                }
            };
            match adjusted {
                Ok(RelaxHookResult::KeepGoing) => {}
                // `redo` and `retry` go to `prepare_to_redo` and
                // `prepare_to_retry` without `do_evolve_step_part2`
                // (`star/private/relax.f90:4069-4084`).
                Ok(RelaxHookResult::Redo { .. }) => {
                    adjust_redo = true;
                    break 'try_part2 Err(StarError::ConvergenceFailure(
                        String::from("relax adjust_model redo"),
                    ));
                }
                Ok(RelaxHookResult::Retry(reason)) => {
                    break 'try_part2 Err(StarError::ConvergenceFailure(
                        reason,
                    ));
                }
                Ok(RelaxHookResult::Terminate(code)) => {
                    abandon_step(
                        model,
                        pre_remesh_model.take(),
                        saved,
                        dt_prev,
                    )?;
                    model.aux.step_hist.termination_code = Some(code.clone());
                    return Err(StarError::Terminated {
                        model_number: target_mod,
                        reason: code,
                    });
                }
                Err(e) => {
                    abandon_step(
                        model,
                        pre_remesh_model.take(),
                        saved,
                        dt_prev,
                    )?;
                    return Err(e);
                }
            }
            part2_called = true;

            let dt_old_for_step = model.dt_old;
            let mut mdot_redo =
                crate::winds::mdot_redo::MdotRedoState::setup(model);
            let reset_for_mdot_redo =
                |m: &mut StarModel, next_mdot: f64| -> Result<(), StarError> {
                    reset_state_for_mdot_redo(
                        m,
                        dt_try,
                        dt_old_for_step,
                        prev_dt_limit_ratio_old,
                        next_mdot,
                    )
                };

            loop {
                model.time_sec = model.time_old_sec + dt_try;
                model.star_age = model.time_sec / SECYER;
                if model.v_center != 0.0 {
                    model.r_center =
                        model.r_center_old + dt_try * model.v_center;
                    if model.r_center < 0.0 {
                        break Err(StarError::ConvergenceFailure(format!(
                            "R_center < 0 ({:.3e}) at model {target_mod}",
                            model.r_center
                        )));
                    }
                }
                model.solver_first_try_of_step = first_try;
                model.solver_skip_global_corr_coeff_limit = first_try
                    || model.aux.step_hist.model_number_for_last_retry
                        != target_mod as i64;

                let step_try = run_step_pre_solve_and_burn_mix(
                    model,
                    dt_try,
                    op_split_burn,
                    use_bcyclic,
                    extras,
                );

                match step_try {
                    Ok(rep) if rep.converged => {
                        match finish_mdot_attempt(
                            model,
                            &mut mdot_redo,
                            dt_try,
                            target_mod,
                            extras,
                        ) {
                            Ok(MdotPostSolveOutcome::Accept) => break Ok(rep),
                            Ok(MdotPostSolveOutcome::Redo(new_mdot)) => {
                                reset_for_mdot_redo(model, new_mdot)?;
                                extras.other_set_current_to_old(model);
                                first_try = false;
                            }
                            Ok(MdotPostSolveOutcome::ForceRetry) => {
                                force_outer_retry = true;
                                break Ok(rep);
                            }
                            Err(e) => break Err(e),
                        }
                    }
                    other => {
                        // Upstream `evolve.f90:678-680`: any non-converged solve inside
                        // `implicit_mdot_loop` immediately exits `do_step_part2` with
                        // `retry` (`#139`, `#152`).
                        break other;
                    }
                }
            }
        };

        // `set_final_vars` after the `implicit_mdot_loop`, unless `RSP_flag`
        // (`star/private/evolve.f90:692-701`); an `ierr` is `failed`, a
        // retry with `nonzero_ierr` (`:736-744`).
        if matches!(&attempt, Ok(rep) if rep.converged && !force_outer_retry)
            && !model.controls.rsp_flag
        {
            if let Err(e) = crate::hydro::vars::set_final_vars(model, dt_try) {
                set_nonzero_ierr_if_retriable(model, &e);
                attempt = Err(e);
            } else {
                finish_set_final_vars_mlt_vc(model);
            }
        }
        if matches!(&attempt, Ok(rep) if rep.converged && !force_outer_retry) {
            // `star/private/evolve.f90:567-568`.
            model.time_old_sec = pre_step_time_sec;
            model.time_sec = pre_step_time_sec + dt_try;
            model.star_age = model.time_sec / SECYER;
            model.dt = dt_try;
            // Global energy accounting (`evolve.f90:1079-1590`) runs at
            // the in-step `model_number`; velocity time-centering is
            // keyed on `model_number_old` there and in `setup_dL_dm`.
            update_step_energy_conservation(model, dt_try)?;
            if let Some(reason) = non_finite_energy_error_reason(model) {
                count_step_part2(model, false);
                abandon_step(model, pre_remesh_model.take(), saved, dt_prev)?;
                // `mesa_error` (`star/private/evolve.f90:1337, 1548, 1575`).
                return Err(StarError::InvalidInput(String::from(reason)));
            }
            if model.controls.ts_stop.max_timestep_hi_t_limit > 0.0
                && model.controls.max_years_for_timestep
                    != model.controls.ts_stop.hi_t_max_years_for_timestep
                && super::timestep::maxval_mesa(&model.t[..model.nz])
                    >= model.controls.ts_stop.max_timestep_hi_t_limit
            {
                model.controls.max_years_for_timestep =
                    model.controls.ts_stop.hi_t_max_years_for_timestep;
                model.controls.ts_stop.max_timestep =
                    SECYER * model.controls.max_years_for_timestep;
            }
            // `star/private/evolve.f90:715`: update persisted end-of-step
            // burning powers after convergence (`set_power_info`).
            if let Err(e) = crate::state::core_boundaries::set_power_info(model)
            {
                count_step_part2(model, false);
                abandon_step(model, pre_remesh_model.take(), saved, dt_prev)?;
                return Err(e);
            }
            // `star/private/evolve.f90:717`.
            model.aux.step_hist.total_angular_momentum =
                Some(crate::hydro::rotation::total_angular_momentum(model));
            // `do_report` (`star/private/evolve.f90:720-721`,
            // `star/private/report.f90:177, 260, 276-327, 906`).
            crate::evolve::support::do_report_rotation_info(model);
            if let Err(e) = crate::io::report::do_report_summaries(model) {
                if !e.is_retriable() {
                    count_step_part2(model, false);
                    abandon_step(
                        model,
                        pre_remesh_model.take(),
                        saved,
                        dt_prev,
                    )?;
                    return Err(e);
                }
                model.aux.step_hist.result_reason = ResultReason::NonzeroIerr;
                attempt = Err(e);
            } else {
                crate::io::report::set_phot_info(model);
                crate::state::core_boundaries::store_report_core_info(model);
            }
        }
        // `do_evolve_step_part2` counts `retry` as a retry and `keep_going`
        // or `terminate` as a finished step (`star/private/evolve.f90:480-492`).
        if part2_called {
            let part2_retry = match &attempt {
                Ok(rep) => !rep.converged || force_outer_retry,
                Err(e) => e.is_retriable(),
            };
            count_step_part2(model, part2_retry);
        }

        // `star/private/evolve.f90:482-494`.
        if matches!(&attempt, Ok(rep) if rep.converged && !force_outer_retry) {
            model.run_counters.set_total_elapsed_time();
        }
        let mut ts_retry_reason: Option<String> = None;
        // `other_before_struct_burn_mix` or `other_after_struct_burn_mix`
        // returned `redo` (`do_step_part2 = redo`,
        // `star/private/evolve.f90:678-680`).
        let struct_burn_mix_redo =
            std::mem::take(&mut model.aux.struct_burn_mix_redo);
        let mut requested_redo = adjust_redo || struct_burn_mix_redo;

        if let Ok(ref rep) = attempt {
            if rep.converged && !force_outer_retry {
                // Upstream runs `do_check_limits` before `extras_check_model`
                // and `pick_next_timestep` (`run_star_support.f90:211-213`);
                // a relax runs its own `check_model` instead
                // (`star/private/relax.f90:4073`).
                let checked = match &mut checks {
                    // Preserve `model.doing_first_model_of_run` for
                    // `set_phase_of_evolution` before `finalize_accepted_step`
                    // / `star_finish_step` clears it (`evolve.f90:723,2366`,
                    // `star_utils.f90:2920`), and run `do_one_check_model`
                    // (`do_one_utils.f90:1501-1540`) after matching below.
                    StepChecks::Run | StepChecks::RunStage(_) => do_check_limits(
                        model,
                        None,
                        model.doing_first_model_of_run,
                    ),
                    // Every relax `check_model` starts with
                    // `do_bare_bones_check_model` -> `get_history_info`
                    // (`star/private/relax.f90:117, 243`,
                    // `star/private/do_one_utils.f90:540-551`).
                    StepChecks::Relax(hooks) => eval_get_history_info(
                        model,
                        false,
                        &mut need_update_history,
                        &*extras,
                    )
                    .and_then(|_| hooks.check_model(model))
                    .map(|r| match r {
                        RelaxHookResult::KeepGoing => {
                            LimitCheckOutcome::KeepGoing
                        }
                        RelaxHookResult::Terminate(code) => {
                            LimitCheckOutcome::Terminate {
                                reason: code.clone(),
                                code,
                            }
                        }
                        RelaxHookResult::Redo { dt_new, reason } => {
                            LimitCheckOutcome::Redo { dt_new, reason }
                        }
                        RelaxHookResult::Retry(reason) => {
                            LimitCheckOutcome::Retry { reason }
                        }
                    }),
                };
                let limit_outcome = match checked {
                    Ok(out) => out,
                    Err(e) => {
                        abandon_step(
                            model,
                            pre_remesh_model.take(),
                            saved,
                            dt_prev,
                        )?;
                        return Err(e);
                    }
                };
                if matches!(checks, StepChecks::Run | StepChecks::RunStage(_)) {
                    if let Err(e) = latch_report_flags_after_limit_outcome(
                        model,
                        &limit_outcome,
                        &mut need_update_history,
                        &mut need_save_profiles,
                        &mut save_profiles_priority,
                        &*extras,
                    ) {
                        abandon_step(
                            model,
                            pre_remesh_model.take(),
                            saved,
                            dt_prev,
                        )?;
                        return Err(e);
                    }
                }
                model.aux.step_hist.need_to_update_history_now =
                    need_update_history;
                model.aux.step_hist.need_to_save_profiles_now =
                    need_save_profiles;
                model.aux.step_hist.save_profiles_model_priority =
                    save_profiles_priority;
                match limit_outcome {
                    LimitCheckOutcome::Redo { dt_new, .. } => {
                        let max_redos = model.controls.ts_stop.redo_limit;
                        redo_cnt += 1;
                        if max_redos > 0 && redo_cnt > max_redos {
                            report_redo_limit(model, redo_cnt);
                            // `prepare_to_redo` returns `terminate` with `t_redo_limit` and no
                            // restore (`star/private/evolve.f90:2161-2167`). A redo leaves
                            // `result_reason` normal, so `do_evolve_one_step` runs
                            // `terminate_normal_evolve_loop` on the state the redone try left
                            // (`run_star_support.f90:254-258`), as for an exhausted retry.
                            if model.aux.step_hist.result_reason == ResultReason::Normal
                                && matches!(checks, StepChecks::RunStage(_))
                            {
                                let iterations = match &attempt {
                                    Ok(rep) => rep.iterations,
                                    Err(_) => 0,
                                };
                                let mut step_rep = finalize_accepted_step(
                                    model,
                                    iterations,
                                    0.0,
                                    None,
                                    dt_try,
                                    rsp2_e_old,
                                    retries,
                                    num_splits,
                                    num_merges,
                                    clear_first_model,
                                );
                                step_rep.retry_limit_exhausted = true;
                                return Ok((step_rep, Some(String::from("redo_limit"))));
                            }
                            abandon_step(
                                model,
                                pre_remesh_model.take(),
                                saved,
                                dt_prev,
                            )?;
                            return Err(StarError::Terminated {
                                model_number: target_mod,
                                reason: String::from("redo_limit"),
                            });
                        }
                        // `prepare_to_redo` has no `dt` check
                        // (`star/private/evolve.f90:2148-2173`).
                        model.num_redos += 1;
                        restore_attempt_state(model, None, saved, false)?;
                        extras.other_set_current_to_old(model);
                        dt_try = dt_new;
                        first_try = false;
                        continue;
                    }
                    LimitCheckOutcome::Retry { reason } => {
                        ts_retry_reason = Some(reason);
                    }
                    LimitCheckOutcome::Terminate { code, .. } => {
                        model.aux.step_hist.termination_code =
                            Some(code.clone());
                        model.aux.step_hist.result_reason =
                            if code == "exceeded max abs rel_run_E_err" {
                                ResultReason::AbsRelRunEErr
                            } else {
                                ResultReason::Normal
                            };
                        // In `StageStepper` (`StepChecks::RunStage(_)`), upstream
                        // defers `star_pick_next_timestep` and `star_finish_step`
                        // until `after_step_loop` runs `extras_finish_step`
                        // and `terminate_normal_evolve_loop`
                        // (`star/job/run_star_support.f90:211-260, 732-788`).
                        // Abnormal termination (`exceeded max abs rel_run_E_err`)
                        // and relax loops (`star/private/relax.f90:4073-4084`)
                        // skip `pick_next_timestep` (`do_one_utils.f90:721`,
                        // `run_star_support.f90:254`).
                        let normal_term = model.aux.step_hist.result_reason
                            == ResultReason::Normal;
                        let (varcontrol, picked_dt_next) = match checks {
                            StepChecks::Run if normal_term => {
                                pick_dt_next_for_terminate(model, extras)?
                            }
                            _ => (0.0, None),
                        };
                        return Ok((
                            finalize_accepted_step(
                                model,
                                rep.iterations,
                                varcontrol,
                                picked_dt_next,
                                dt_try,
                                rsp2_e_old,
                                retries,
                                num_splits,
                                num_merges,
                                clear_first_model && normal_term,
                            ),
                            Some(code),
                        ));
                    }
                    LimitCheckOutcome::KeepGoing => {
                        let directive = match checks {
                            StepChecks::Run | StepChecks::RunStage(_) => {
                                extras.extras_check_model(model)
                            }
                            StepChecks::Relax(_) => ExtrasDirective::KeepGoing,
                        };
                        match directive {
                            ExtrasDirective::KeepGoing => {}
                            ExtrasDirective::Terminate(reason) => {
                                model.aux.step_hist.result_reason =
                                    ResultReason::Normal;
                                // `extras_check_model == terminate` exits
                                // `step_loop` without controller retry/redo
                                // (`star/job/run_star_support.f90:212-233`).
                                // `StageStepper` (`RunStage`) defers
                                // `star_pick_next_timestep` until after
                                // `extras_finish_step` (`:732-788`), while
                                // standalone `star_evolve_step` (`Run`) picks
                                // `dt_next` directly here (`:781`,
                                // `timestep.f90:132-138`).
                                let (varcontrol, picked_dt_next) = match checks
                                {
                                    StepChecks::Run => {
                                        pick_dt_next_for_terminate(
                                            model, extras,
                                        )?
                                    }
                                    StepChecks::RunStage(_)
                                    | StepChecks::Relax(_) => (0.0, None),
                                };
                                return Ok((
                                    finalize_accepted_step(
                                        model,
                                        rep.iterations,
                                        varcontrol,
                                        picked_dt_next,
                                        dt_try,
                                        rsp2_e_old,
                                        retries,
                                        num_splits,
                                        num_merges,
                                        clear_first_model,
                                    ),
                                    Some(reason),
                                ));
                            }
                            ExtrasDirective::TerminateBlank => {
                                model.aux.step_hist.termination_code =
                                    Some(String::new());
                                let (varcontrol, picked_dt_next) =
                                    pick_dt_next_for_terminate(model, extras)?;
                                return Ok((
                                    finalize_accepted_step(
                                        model,
                                        rep.iterations,
                                        varcontrol,
                                        picked_dt_next,
                                        dt_try,
                                        rsp2_e_old,
                                        retries,
                                        num_splits,
                                        num_merges,
                                        clear_first_model,
                                    ),
                                    Some(String::new()),
                                ));
                            }
                            ExtrasDirective::Error(msg) => {
                                abandon_step(
                                    model,
                                    pre_remesh_model.take(),
                                    saved,
                                    dt_prev,
                                )?;
                                return Err(StarError::ConvergenceFailure(msg));
                            }
                            ExtrasDirective::Redo => {
                                requested_redo = true;
                            }
                            ExtrasDirective::Retry => {
                                ts_retry_reason = Some(String::from(
                                    "extras_check_model retry",
                                ));
                            }
                        }

                        if !requested_redo && ts_retry_reason.is_none() {
                            let (ts_action, ts_rep, ts_extra_redo) =
                                timestep_controller_with_extras(model, extras)?;
                            if ts_extra_redo {
                                requested_redo = true;
                            } else {
                                if crate::io::step_trace::enabled(
                                    model.model_number,
                                ) {
                                    let mut jl =
                                        crate::io::step_trace::JsonLine::new(
                                            "star_step",
                                        );
                                    jl.field_usize("model", model.model_number);
                                    jl.field_f64("dt", dt_try);
                                    jl.field_usize("retries", retries);
                                    jl.field_str(
                                        "action",
                                        &format!("{ts_action:?}"),
                                    );
                                    jl.field_f64("dt_next", ts_rep.dt_next);
                                    jl.field_str(
                                        "reason",
                                        &format!("{:?}", ts_rep.reason),
                                    );
                                    jl.field_f64(
                                        "varcontrol",
                                        ts_rep.varcontrol,
                                    );
                                    jl.field_f64("mdot", model.mstar_dot);
                                    jl.emit();
                                }
                                match ts_action {
                                    TimestepAction::KeepGoing => {
                                        model.aux.step_hist.result_reason =
                                            ResultReason::Normal;
                                        return Ok((
                                            finalize_accepted_step(
                                                model,
                                                rep.iterations,
                                                ts_rep.varcontrol,
                                                Some(ts_rep.dt_next),
                                                dt_try,
                                                rsp2_e_old,
                                                retries,
                                                num_splits,
                                                num_merges,
                                                clear_first_model,
                                            ),
                                            None,
                                        ));
                                    }
                                    TimestepAction::Retry(reason) => {
                                        ts_retry_reason = Some(reason);
                                    }
                                    TimestepAction::Terminate(reason) => {
                                        // Under `StageStepper` (`StepChecks::RunStage(_)`),
                                        // `star_pick_next_timestep` termination keeps
                                        // the converged step (`run_star_support.f90:211-260`);
                                        // `timestep_controller` sets `ResultReason::TimestepLimits`
                                        // for early `do_timestep_limits` exits while leaving
                                        // `ResultReason::Normal` for `bad_dt_next` (`:47, 71-76`).
                                        if matches!(
                                            checks,
                                            StepChecks::RunStage(_)
                                        ) {
                                            model
                                                .aux
                                                .step_hist
                                                .termination_code =
                                                Some(reason.clone());
                                            return Ok((
                                                finalize_accepted_step(
                                                    model,
                                                    rep.iterations,
                                                    ts_rep.varcontrol,
                                                    None,
                                                    dt_try,
                                                    rsp2_e_old,
                                                    retries,
                                                    num_splits,
                                                    num_merges,
                                                    false,
                                                ),
                                                Some(reason),
                                            ));
                                        }
                                        let saved_rr =
                                            model.aux.step_hist.result_reason;
                                        abandon_step(
                                            model,
                                            pre_remesh_model.take(),
                                            saved,
                                            dt_prev,
                                        )?;
                                        model.aux.step_hist.result_reason =
                                            saved_rr;
                                        return Err(StarError::Terminated {
                                            model_number: target_mod,
                                            reason,
                                        });
                                    }
                                    TimestepAction::TerminateBlank => {
                                        abandon_step(
                                            model,
                                            pre_remesh_model.take(),
                                            saved,
                                            dt_prev,
                                        )?;
                                        model.aux.step_hist.termination_code =
                                            Some(String::new());
                                        return Err(StarError::Terminated {
                                            model_number: target_mod,
                                            reason: String::new(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Handle outer `prepare_to_redo` (`star/private/evolve.f90:2148-2173`).
        if requested_redo {
            redo_cnt += 1;
            if model.controls.ts_stop.redo_limit > 0
                && redo_cnt > model.controls.ts_stop.redo_limit
            {
                report_redo_limit(model, redo_cnt);
                // `prepare_to_redo` returns `terminate` with `t_redo_limit` and no
                // restore (`star/private/evolve.f90:2161-2167`). A redo leaves
                // `result_reason` normal, so `do_evolve_one_step` runs
                // `terminate_normal_evolve_loop` on the state the redone try left
                // (`run_star_support.f90:254-258`), as for an exhausted retry.
                if model.aux.step_hist.result_reason == ResultReason::Normal
                    && matches!(checks, StepChecks::RunStage(_))
                {
                    let iterations = match &attempt {
                        Ok(rep) => rep.iterations,
                        Err(_) => 0,
                    };
                    let mut step_rep = finalize_accepted_step(
                        model,
                        iterations,
                        0.0,
                        None,
                        dt_try,
                        rsp2_e_old,
                        retries,
                        num_splits,
                        num_merges,
                        clear_first_model,
                    );
                    step_rep.retry_limit_exhausted = true;
                    return Ok((step_rep, Some(String::from("redo_limit"))));
                }
                abandon_step(model, pre_remesh_model.take(), saved, dt_prev)?;
                return Err(StarError::Terminated {
                    model_number: target_mod,
                    reason: String::from("redo_limit"),
                });
            }
            // Increment `num_redos` only after checking `redo_limit` (matching
            // `LimitCheckOutcome::Redo` and `retry_limit`; `prepare_to_redo` at
            // `evolve.f90:2160-2167` increments only per-step `redo_cnt`).
            model.num_redos += 1;
            // `prepare_to_redo` (`star/private/evolve.f90:2148-2172`) and
            // `set_current_to_old` (`star/private/evolve_support.f90:147-240`)
            // leave `s% dt` as it is, so every redo retakes the step with the
            // current `dt`, including one a hook set before asking for the
            // redo (for example the astero "warm" and "hot" limits,
            // `astero/private/extras_support.f90:299-322`).
            let dt_redo = model.dt;
            restore_attempt_state(model, None, saved, false)?;
            extras.other_set_current_to_old(model);
            dt_try = dt_redo;
            first_try = false;
            continue;
        }

        // Fail immediately on non-retriable configuration, I/O, or termination
        // errors without burning retry budget or shrinking `dt`.
        if matches!(&attempt, Err(e) if !e.is_retriable()) {
            let err =
                attempt.expect_err("matched non-retriable StarError above");
            crate::controls::output::maybe_report_ierr(
                model.controls.output.report_ierr,
                &err,
            );
            abandon_step(model, pre_remesh_model.take(), saved, dt_prev)?;
            return Err(err);
        }

        // `report_retries` (`star/job/run_star_support.f90:219-222`).
        crate::io::terminal::write_retry_reason(model)?;
        // `prepare_to_retry` (`star/private/evolve.f90:2176-2277`):
        // `s% dt = s% dt*retry_factor` from the current `dt` (`:2223`).
        let next_retries = retries + 1;
        let hit_retry_limit = max_retries > 0 && next_retries > max_retries;
        let mut next_dt = model.dt * retry_fac;
        // `s% time_step = s% dt/secyer` (`star/private/evolve.f90:2224`).
        model.aux.time_step_yr = next_dt / SECYER;
        // `if (s% dt <= max(s% min_timestep_limit,0d0))`
        // (`star/private/evolve.f90:2238`): a NaN `dt` goes on.
        let hit_min_dt = next_dt <= dt_floor;
        let tracing = crate::io::step_trace::enabled(target_mod);
        let why = if tracing || hit_retry_limit || hit_min_dt {
            describe_retry_cause(
                &attempt,
                force_outer_retry,
                ts_retry_reason.as_deref(),
            )
        } else {
            String::new()
        };
        if tracing {
            let mut jl = crate::io::step_trace::JsonLine::new("star_retry");
            jl.field_usize("model", target_mod);
            jl.field_f64("dt", dt_try);
            jl.field_usize("retries", retries);
            jl.field_str("why", &why);
            jl.emit();
        }

        retries = next_retries;
        if hit_retry_limit {
            if let Err(ref err) = attempt {
                crate::controls::output::maybe_report_ierr(
                    model.controls.output.report_ierr,
                    err,
                );
            }
            // `prepare_to_retry` returns `terminate` without a termination
            // code (`evolve.f90:2214-2217`) and leaves `result_reason` as the
            // failed try set it. Solver, timestep, mesh and ierr retries set
            // a non-normal reason, so the stage ends at once. A normal
            // reason (`prepare_for_new_try` reset it, `:2007, :2016`) makes
            // `do_evolve_one_step` run `terminate_normal_evolve_loop`
            // (`run_star_support.f90:254-258, 768-845`) on the state the
            // failed try left, with no restore. Three retries leave it
            // normal:
            // - `extras_check_model` returning `retry`
            //   (`run_star_support.f90:212`), after a finished step;
            // - the implicit-wind loop forcing a retry after a converged
            //   solve (`evolve.f90:589-664`), before any of the end-of-step
            //   work at `:567-721`;
            // - `R_center < 0` (`evolve.f90:571-576`), before the solve.
            // The writes then come from that state; the solver iteration
            // count is the last solve's, or 0 when the try made none.
            if model.aux.step_hist.result_reason == ResultReason::Normal
                && matches!(checks, StepChecks::RunStage(_))
            {
                // `prepare_to_retry` first rewrites the `*_old` arrays from
                // `prev_mesh_*` under `restore_mesh_on_retry` and normalizes
                // `dq_old` (`evolve.f90:2190-2209`), before the
                // `retry_limit` test sends it to the final writes.
                let prev_mesh_rewrite =
                    model.controls.mix_wind.restore_mesh_on_retry
                        && !model.controls.rsp_flag
                        && prev_mesh.as_ref().is_some_and(
                            |(species, layout, _)| {
                                *species == model.species
                                    && *layout == model.layout
                            },
                        );
                if prev_mesh_rewrite {
                    let prev_mesh_dq =
                        prev_mesh.as_ref().map(|(_, _, dq)| dq.as_slice());
                    rewrite_old_from_prev_mesh(
                        model,
                        pre_remesh_model.as_ref(),
                        prev_mesh_dq,
                    )?;
                }
                let iterations = match &attempt {
                    Ok(rep) => rep.iterations,
                    Err(_) => 0,
                };
                let mut step_rep = finalize_accepted_step(
                    model,
                    iterations,
                    0.0,
                    None,
                    dt_try,
                    rsp2_e_old,
                    retries,
                    num_splits,
                    num_merges,
                    clear_first_model,
                );
                step_rep.retry_limit_exhausted = true;
                return Ok((step_rep, Some(String::new())));
            }
            abandon_step(model, pre_remesh_model.take(), saved, dt_prev)?;
            return Err(StarError::StepFailure(Box::new(
                build_exhausted_step_failure(
                    attempt,
                    target_mod,
                    dt_try,
                    next_dt,
                    dt_floor,
                    retries,
                    max_retries,
                    why,
                ),
            )));
        }

        if hit_min_dt {
            abandon_step(model, pre_remesh_model.take(), saved, dt_prev)?;
            model.aux.step_hist.result_reason = ResultReason::TimestepLimits;
            return Err(StarError::Terminated {
                model_number: target_mod,
                reason: String::from("min_timestep_limit"),
            });
        }

        // `prepare_to_retry` restores the `prev_mesh_*` model on every retry
        // of the step unless `nvar_hydro` or `species` changed since it was
        // stored (`evolve.f90:2191-2208`), and `set_current_to_old` follows
        // (`evolve.f90:2257`). Without a remesh this step the stored model
        // is the old model.
        let prev_mesh_retry = model.controls.mix_wind.restore_mesh_on_retry
            && !model.controls.rsp_flag
            && prev_mesh.as_ref().is_some_and(|(species, layout, _)| {
                *species == model.species && *layout == model.layout
            });
        let restore_snap = if prev_mesh_retry {
            pre_remesh_model.clone()
        } else {
            None
        };
        if prev_mesh_retry && restore_snap.is_none() {
            // No remesh this step: the stored model is the old model, and
            // `dq_old(k) = prev_mesh_dq(k)` (`evolve.f90:2194-2201`) undoes
            // the previous retry's `normalize_dqs` before this one.
            if let Some((_, _, prev_mesh_dq)) = prev_mesh.as_ref() {
                // A remesh without a kept snapshot (the control switched on
                // during the step) leaves the old model on another mesh;
                // only the `prev_mesh_*` arrays could restore it.
                if prev_mesh_dq.len() != model.dq_old.len() {
                    return Err(StarError::InvalidInput(String::from(
                        "restore_mesh_on_retry: the step remeshed without \
                         keeping the prev_mesh model \
                         (star/private/evolve.f90:1859-1869, 2191-2208)",
                    )));
                }
                model.dq_old.clone_from(prev_mesh_dq);
            }
        }
        if restore_attempt_state(model, restore_snap, saved, prev_mesh_retry)? {
            num_splits = 0;
            num_merges = 0;
        }
        // `set_current_to_old` ends with `other_set_current_to_old`
        // (`star/private/evolve_support.f90:224-236`).
        extras.other_set_current_to_old(model);

        // `:2250-2255`: the cap uses `max_years_for_timestep` as the failed
        // try left it (for example the `max_timestep_hi_T_limit` switch,
        // `:705-711`); `set_current_to_old` does not restore it.
        if model.controls.max_years_for_timestep > 0.0 {
            model.controls.ts_stop.max_timestep =
                SECYER * model.controls.max_years_for_timestep;
        }
        if model.controls.ts_stop.max_timestep > 0.0
            && next_dt > model.controls.ts_stop.max_timestep
        {
            next_dt = model.controls.ts_stop.max_timestep;
            // `s% time_step = s% dt/secyer` (`star/private/evolve.f90:2254`).
            model.aux.time_step_yr = next_dt / SECYER;
        }

        model.num_retries += 1;
        let max_num_retries = if model.aux.doing_relax {
            model.controls.relax_max_number_retries
        } else {
            model.controls.max_number_retries
        };
        if max_num_retries >= 0
            && (model.num_retries as isize) > max_num_retries
        {
            abandon_step(model, pre_remesh_model.take(), saved, dt_prev)?;
            return Err(StarError::Terminated {
                model_number: target_mod,
                reason: String::from("max_number_retries"),
            });
        }

        dt_try = next_dt;
        first_try = false;
        model.aux.step_hist.model_number_for_last_retry = target_mod as i64;
        let hold_span = if model.why_tlim_neg_x {
            model
                .controls
                .ts_stop
                .retry_hold
                .max(model.controls.ts_stop.neg_mass_fraction_hold)
        } else {
            model.controls.ts_stop.retry_hold
        };
        model.aux.step_hist.timestep_hold = (target_mod + hold_span) as i64;
        // `s% why_Tlim = Tlim_retry` (`star/private/evolve.f90:2275`).
        model.why_tlim = crate::evolve::timestep::tlim::RETRY;
    }
}

fn describe_retry_cause(
    attempt: &Result<crate::solver::henyey::HenyeySolverReport, StarError>,
    force_outer_retry: bool,
    ts_retry_reason: Option<&str>,
) -> String {
    match attempt {
        Ok(rep) if rep.converged && force_outer_retry => {
            String::from("implicit wind redo requested outer retry")
        }
        Ok(rep) if rep.converged => ts_retry_reason
            .unwrap_or("timestep controller requested retry")
            .to_owned(),
        Ok(rep) => format!(
            "solver did not converge (iters={}, rmax={:.3e}, cmax={:.3e})",
            rep.iterations, rep.max_residual, rep.max_correction
        ),
        Err(StarError::StepFailure(info)) => info.detail.clone(),
        Err(e) => format!("error: {e}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_exhausted_step_failure(
    attempt: Result<crate::solver::henyey::HenyeySolverReport, StarError>,
    target_mod: usize,
    dt_try: f64,
    next_dt: f64,
    dt_floor: f64,
    retries: usize,
    max_retries: usize,
    why: String,
) -> StepFailureInfo {
    let limit_str = if max_retries == 0 {
        String::from("unlimited")
    } else {
        max_retries.to_string()
    };
    let detail = format!(
        "star_evolve_step failed after {retries}/{limit_str} retries \
         (dt={next_dt:.3e} s, dt_floor={dt_floor:.3e} s)"
    );
    match attempt {
        Ok(rep) => StepFailureInfo {
            model_number: target_mod,
            zone: None,
            equation: None,
            variable: None,
            value: None,
            residual_norm: rep.residual_norm,
            max_residual: rep.max_residual,
            correction_norm: rep.correction_norm,
            max_correction: rep.max_correction,
            dt: next_dt,
            iterations: rep.iterations,
            retries,
            retry_reason: why,
            detail,
            retry_limit_exhausted: true,
        },
        Err(StarError::StepFailure(mut info)) => {
            info.model_number = target_mod;
            info.retries = retries;
            info.dt = next_dt;
            info.retry_reason = why;
            info.detail = detail;
            info.retry_limit_exhausted = true;
            *info
        }
        Err(_) => StepFailureInfo {
            model_number: target_mod,
            zone: None,
            equation: None,
            variable: None,
            value: None,
            residual_norm: 0.0,
            max_residual: 0.0,
            correction_norm: 0.0,
            max_correction: 0.0,
            dt: spyres_autodiff::f_min_mesa(dt_try, next_dt),
            iterations: 0,
            retries,
            retry_reason: why,
            detail,
            retry_limit_exhausted: true,
        },
    }
}

#[derive(Clone, Copy)]
struct PreAttemptScalars {
    dt_old: f64,
    mstar_dot_old: f64,
    dt_limit_ratio: f64,
    dt_limit_ratio_old: f64,
    pre_step_dt_limit_ratio_old: f64,
    was_in_limit: bool,
    time_sec: f64,
    time_old_sec: f64,
    phase_of_evolution: i32,
    using_revised_max_yr_dt: bool,
    revised_max_yr_dt: f64,
    max_years_for_timestep: f64,
    max_timestep: f64,
    accreted_material_j: f64,
    time_step_yr: f64,
}

/// Resets model state between iterations of `implicit_mdot_loop`
/// (`star/private/evolve.f90:564-690, 811-815, 910-911`): calls
/// [`restore_from_old`] (`set_current_to_old`) without incrementing redo counts
/// and leaves `s% rotational_mdot_boost` untouched so it preserves the boost
/// computed by `do_step_part1`'s `set_mdot` (or `iwind`'s end-of-step
/// `set_mdot`).
fn reset_state_for_mdot_redo(
    model: &mut StarModel,
    dt_try: f64,
    dt_old: f64,
    dt_limit_ratio_old: f64,
    next_mdot: f64,
) -> Result<(), StarError> {
    restore_from_old(model)?;
    model.dt = dt_try;
    model.dt_old = dt_old;
    model.dt_limit_ratio_old = dt_limit_ratio_old;
    model.mstar_dot = next_mdot;
    // `prepare_for_new_try` after `set_current_to_old` in
    // `select_mdot_action` (`star/private/evolve.f90:2007-2020`).
    model.aux.step_hist.result_reason = ResultReason::Normal;
    model.aux.step_hist.termination_code = None;
    model.aux.solver_iter = 0;
    model.solver_adjust_iter = 0;
    model.model_number = model.model_number_old + 1;
    Ok(())
}

fn zero_dt_termination_reason(model: &mut StarModel) -> String {
    if let Some(reason) = check_max_age_reached_reason(model) {
        model.aux.step_hist.result_reason = ResultReason::Normal;
        reason
    } else {
        model.aux.step_hist.result_reason = ResultReason::DtIsZero;
        String::from("dt_is_zero")
    }
}

fn clip_dt_for_new_step(
    model: &StarModel,
    pre_step_time_sec: f64,
    dt_try: &mut f64,
) -> Option<(String, ResultReason)> {
    if model.controls.max_age > 0.0
        && (pre_step_time_sec + *dt_try) > model.controls.max_age * SECYER
    {
        // `evolve.o:0xd8e9` (`maxsd 0d0, max_age*secyer - time`).
        *dt_try = spyres_autodiff::f_max_mesa(
            model.controls.max_age * SECYER - pre_step_time_sec,
            0.0,
        );
    } else if let Some(max_sec) = model
        .controls
        .max_age_in_seconds
        .filter(|&s| s > 0.0 && (pre_step_time_sec + *dt_try) > s)
    {
        // `evolve.o:0xe55f` (`maxsd 0d0, max_age_in_seconds - time`).
        *dt_try = spyres_autodiff::f_max_mesa(max_sec - pre_step_time_sec, 0.0);
    } else if model.controls.ts_stop.max_age_in_days > 0.0
        && (pre_step_time_sec + *dt_try)
            > model.controls.ts_stop.max_age_in_days * SECDAY
    {
        // `evolve.o:0xe6e3` (`maxsd 0d0, max_age_in_days*secday - time`).
        *dt_try = spyres_autodiff::f_max_mesa(
            model.controls.ts_stop.max_age_in_days * SECDAY - pre_step_time_sec,
            0.0,
        );
    }
    // A clip to zero only prints a warning; the step goes ahead
    // (`star/private/evolve.f90:1899-1913`).

    let ts = &model.controls.ts_stop;
    let force_min = if ts.force_timestep_min == 0.0 {
        SECYER * ts.force_timestep_min_years
    } else {
        ts.force_timestep_min
    };
    if force_min > 0.0 && *dt_try < force_min {
        // `evolve.o:0xe746` (`minsd force_min, dt * factor`).
        *dt_try = spyres_autodiff::f_min_mesa(
            *dt_try * ts.force_timestep_min_factor,
            force_min,
        );
    }
    let force_dt = if ts.force_timestep == 0.0 {
        SECYER * ts.force_timestep_years
    } else {
        ts.force_timestep
    };
    // `prepare_for_new_step` (`star/private/evolve.f90:1915-1928`)
    // applies no `max_timestep` limit to `dt_next`.
    if force_dt > 0.0 {
        *dt_try = force_dt;
    }
    None
}

fn apply_max_timestep_hi_t_limit(model: &mut StarModel) {
    if model.controls.ts_stop.max_timestep_hi_t_limit > 0.0
        && model.controls.max_years_for_timestep
            != model.controls.ts_stop.hi_t_max_years_for_timestep
        && super::timestep::maxval_mesa(&model.t[..model.nz])
            >= model.controls.ts_stop.max_timestep_hi_t_limit
    {
        model.controls.max_years_for_timestep =
            model.controls.ts_stop.hi_t_max_years_for_timestep;
        model.controls.ts_stop.max_timestep =
            SECYER * model.controls.max_years_for_timestep;
    }
}

/// Runs one nonlinear `RSP` evolutionary step following upstream's
/// `do_step_part1` -> `prepare_for_new_step` -> `prepare_for_new_try` ->
/// `do_step_part2` cadence (`star/private/evolve.f90:360-725, 1811-2035`).
fn do_evolve_one_step_rsp(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
    clear_first_model: bool,
) -> Result<(EvolveStepReport, Option<String>), StarError> {
    model.aux.step_hist.termination_code = None;
    model.aux.step_hist.result_reason = ResultReason::Normal;
    // `s% rotational_mdot_boost = 0d0` at entry to `do_step_part1`, before
    // `prepare_for_new_step` (`star/private/evolve.f90:316`).
    model.aux.step_hist.rotational_mdot_boost_old = 0.0;
    // `star/private/evolve.f90:1830`.
    let mut dt_try = model.dt_next;
    if dt_try <= 0.0 {
        let reason = zero_dt_termination_reason(model);
        return Err(StarError::Terminated {
            model_number: model.model_number,
            reason,
        });
    }
    if dt_try < model.controls.min_timestep_limit {
        model.aux.step_hist.result_reason = ResultReason::TimestepLimits;
        return Err(StarError::Terminated {
            model_number: model.model_number,
            reason: String::from("min_timestep_limit"),
        });
    }

    // The `doing_first_model_of_run` block (`star/private/evolve.f90:355-370`)
    // runs for RSP as well: the terminal header, the clock, the `initial_*`
    // values and `timestep_hold = -111`. This is the first try; the RSP
    // retry loop below does not come back through it.
    set_first_model_of_run_info(model, true);
    // `do_step_part1` -> `prepare_for_new_step` (`evolve.f90:376-385, 1882-1897`).
    model.aux.need_to_setvars = true;
    // `reset_starting_vectors` (`star/private/evolve.f90:333`).
    crate::state::star_utils_start::reset_starting_vectors(model);
    if let Err(e) = do_step_part1_set_qs_m_and_dm(model)
        .and_then(|()| do_step_part1_rotation(model))
    {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }

    model.aux.okay_to_set_mlt_vc = false;
    if model.controls.okay_to_remesh {
        if let Err(e) =
            set_start_of_step_info(model, StartOfStepCall::BeforeDoMesh)
        {
            model.aux.okay_to_set_mlt_vc = true;
            return Err(prepare_for_new_step_failed(
                model,
                "set_start_of_step_info ierr",
                e,
            ));
        }
        let mw = &model.controls.mix_wind;
        let hold_after_retry = mw.restore_mesh_on_retry
            && mw.num_steps_to_hold_mesh_after_retry > 0
            // `model_number_for_last_retry > model_number -
            // num_steps_to_hold_mesh_after_retry` (`evolve.f90:1971-1972`).
            && model.aux.step_hist.model_number_for_last_retry
                > model.model_number as i64
                    - mw.num_steps_to_hold_mesh_after_retry as i64;
        if !hold_after_retry {
            model.aux.need_to_setvars = true;
        }
    }
    if let Err(e) = set_vars_for_new_step(model) {
        model.aux.okay_to_set_mlt_vc = true;
        return Err(prepare_for_new_step_failed(
            model,
            "set_vars_if_needed ierr",
            e,
        ));
    }
    // `call set_phot_info(s)  ! this sets Teff and other stuff`
    // (`star/private/evolve.f90:1893`), before `new_generation` copies
    // `Teff` to `Teff_old` (`evolve_support.f90:94`).
    crate::io::report::set_phot_info(model);
    snapshot_step_old_extras(model);
    model.aux.mixing.gradt_excess_alpha_old =
        model.aux.mixing.gradt_excess_alpha;
    model.aux.mixing.crystal_core_boundary_mass_old =
        model.aux.crystal_core_boundary_mass;
    model.save_old_values();
    model.aux.need_to_setvars = true;
    model.generations = 2;

    if let Some((reason, rr)) =
        clip_dt_for_new_step(model, model.time_sec, &mut dt_try)
    {
        model.aux.okay_to_set_mlt_vc = true;
        model.aux.step_hist.result_reason = rr;
        return Err(StarError::Terminated {
            model_number: model.model_number,
            reason,
        });
    }
    model.dt = dt_try;
    // `s% time_step = s% dt/secyer` (`star/private/evolve.f90:1931`).
    model.aux.time_step_yr = dt_try / SECYER;
    model.step_retry_cnt = 0;
    // `star/private/evolve.f90:384-385`.
    model.aux.mixing.have_new_generation = true;
    model.aux.mixing.have_new_cz_bdy_info = false;

    set_step_switches_for_new_step(model);
    model.time_old_sec = model.time_sec;
    snapshot_step_start_extras(model);
    model.aux.okay_to_set_mlt_vc = true;
    model.aux.step_hist.need_to_update_history_now =
        model.doing_first_model_of_run;
    model.model_number += 1;

    if let Err(e) =
        set_start_of_step_info(model, StartOfStepCall::AfterPrepareForNewTry)
    {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    crate::mix::mix_info::set_cz_bdy_mass(model);
    model.mstar_dot = 0.0;
    let (e_old, _) = crate::rsp::driver::rsp_total_energy_integrals(model);
    let (e_int, e_grav, e_kin, e_turb) = (
        model.aux.rsp.ethe,
        model.aux.rsp.egrv,
        model.aux.rsp.ekin,
        model.aux.rsp.econ,
    );
    model.aux.rsp.total_energy_old = e_old;
    model.aux.step_hist.total_energy_old = e_old;
    // After the RSP branch, every step sets the surface cell's energy and,
    // once per run, the initial energy integrals (`evolve.f90:419-425, 439-452`;
    // `rsp_total_energy_integrals` leaves rotational energy at `0`, `rsp.f90:957`).
    let surf_e = if model.nz > 0 {
        crate::hydro::cell_energy::cell_specific_total_energy(model, 0)
    } else {
        0.0
    };
    let sh = &mut model.aux.step_hist;
    sh.surface_cell_specific_total_energy_old = surf_e;
    sh.record_initial_energy_integrals(
        e_int, e_grav, e_kin, 0.0, e_turb, e_old,
    );
    model.aux.rsp.time_old_sec = model.aux.rsp.time_sec;
    // `star/private/evolve.f90:72-74`.
    count_step_part1(model, false);

    // The `step_loop` of `do_evolve_one_step`
    // (`star/job/run_star_support.f90:202-238`): a retry or redo goes back
    // through `prepare_to_retry` / `prepare_to_redo` and `do_step_part1`
    // with `first_try = .false.`.
    let mut redo_cnt = 0_usize;
    let mut retry_cnt = 0_usize;
    let mut retry_limit_exhausted = false;
    let (check_term, iterations, retries) = loop {
        let outcome = 'attempt: {
            // `do_step_part2` (`evolve.f90:580-723`): `set_vars_if_needed`
            // at the start of `implicit_mdot_loop` (`:580`).
            if let Err(e) = set_vars_for_new_try(model) {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
            // `if (s% RSP_flag) call set_cgrav(s, ierr)` at the start of
            // `implicit_mdot_loop` (`star/private/evolve.f90:583-586`).
            if let Err(e) = crate::hydro::vars::set_cgrav(model) {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
            // `other_pressure`, `check_for_extra_heat`, their
            // `set_vars_if_needed` calls and `set_cz_bdy_mass` run for RSP
            // too (`star/private/evolve.f90:657-672`).
            if let Err(e) =
                crate::evolve::support::other_pressure_and_extra_heat(
                    model, model.dt, extras,
                )
            {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
            // `do_struct_burn_mix` with `rsp_flag`
            // (`star/private/struct_burn_mix.f90:50-62`) zeroes
            // `non_epsnuc_energy_change_from_split_burn` and calls
            // `do_rsp_step` (`:252-264`): an ierr from `rsp_one_step` is a
            // `retry`, and the solver call is counted either way (`:57`).
            // `mesa_error` stops inside it come back as errors that are not
            // retriable.
            model.aux.non_epsnuc_energy_change_from_split_burn = 0.0;
            let log_dir = model.aux.rsp.log_dir.clone();
            let (iterations, retries) =
                match crate::rsp::driver::rsp_one_step_with_extras(
                    model,
                    log_dir.as_deref(),
                    extras,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        if !e.is_retriable() {
                            return Err(e);
                        }
                        if model.controls.output.report_ierr {
                            println!(" ierr from rsp_one_step");
                        }
                        model.total_num_solver_calls += 1;
                        model.run_counters.count_solver_call(false, 0, false);
                        break 'attempt RspTry::Retry(Some(e));
                    }
                };
            // `add_to_map` closes `rsp_one_step` (`star/private/rsp.f90:493-495`),
            // before this step's `do_report` (`star/private/evolve.f90:721`).
            if let Some(case_dir) = model.aux.rsp.case_dir.clone() {
                crate::rsp::driver::rsp_after_step_map(
                    model,
                    &case_dir,
                    log_dir.as_deref(),
                    &*extras,
                )?;
            } else if model.controls.rsp.write_map {
                return Err(StarError::InvalidInput(String::from(
                    "RSP_write_map needs the run's case directory to open \
                 RSP_map_columns_filename (star/private/rsp.f90:585-590)",
                )));
            }
            model.aux.step_hist.last_solver_iterations = iterations;
            model.total_num_solver_iterations += iterations;
            // `star/private/struct_burn_mix.f90:55-60` (no relax counters on RSP).
            model.total_num_solver_calls += 1;
            model.run_counters.count_solver_call(false, 0, true);
            model.num_retries += retries;
            model.time_sec = model.aux.rsp.time_sec;
            model.star_age = model.aux.rsp.time_sec / SECYER;
            model.time_old_sec = model.aux.rsp.time_old_sec;
            model.dt_next = model.aux.rsp.rsp_dt;
            model.aux.step_hist.dt_next_unclipped = model.dt_next;
            // Upstream only updates `dt_old = dt` at step start in `new_generation`
            // (`star/private/evolve_support.f90:83`, `#1253`).

            let (etot, mut total_radiation) =
                crate::rsp::driver::rsp_total_energy_integrals(model);
            if model.aux.rsp.just_set_velocities {
                model.aux.rsp.total_energy_old = etot;
                model.aux.step_hist.total_energy_old = etot;
                total_radiation = 0.0;
            }
            update_rsp_step_energy_conservation(
                model,
                model.dt,
                etot,
                total_radiation,
            )?;
            apply_max_timestep_hi_t_limit(model);
            crate::state::core_boundaries::set_power_info(model)?;
            // `star/private/evolve.f90:717-723, 2366`, ending in `do_report`
            // (`evolve.f90:721`) -> `set_phot_info` (`star/private/report.f90:327`).
            model.aux.step_hist.total_angular_momentum =
                Some(crate::hydro::rotation::total_angular_momentum(model));
            crate::evolve::support::do_report_rotation_info(model);
            crate::evolve::support::do_report_age(model);
            if let Err(e) = crate::io::report::do_report_summaries(model) {
                set_nonzero_ierr_if_retriable(model, &e);
                return Err(e);
            }
            crate::io::report::set_phot_info(model);
            // `get_core_info` (`star/private/report.f90:906`).
            crate::state::core_boundaries::store_report_core_info(model);
            // `star/private/evolve.f90:725-728, 490-493`.
            model.run_counters.set_total_elapsed_time();
            count_step_part2(model, false);
            crate::evolve::core_masses::set_phase_of_evolution_checked(
                model,
                model.doing_first_model_of_run,
            )?;
            // `run_star_support.f90:211-212`: run `do_one_check_model` (`do_check_limits`
            // once per step, `#1012`) before `extras_check_model` while `doing_first_model_of_run`
            // retains its step-entry value (`do_one_utils.f90:1501-1540`).
            let limit_outcome =
                do_check_limits(model, None, model.doing_first_model_of_run)?;
            let mut need_update_history =
                model.aux.step_hist.need_to_update_history_now;
            // `rsp_one_step` may already have set `need_to_save_profiles_now`
            // (`star/private/rsp.f90:432, 477`); `do_one_check_model` only ever sets
            // it (`star/private/do_one_utils.f90:50-54`), and it is cleared only in
            // `prepare_for_new_step` (`star/private/evolve.f90:1941`).
            let mut need_save_profiles =
                model.aux.step_hist.need_to_save_profiles_now;
            let mut save_profiles_priority =
                model.aux.step_hist.save_profiles_model_priority;
            latch_report_flags_after_limit_outcome(
                model,
                &limit_outcome,
                &mut need_update_history,
                &mut need_save_profiles,
                &mut save_profiles_priority,
                &*extras,
            )?;
            model.aux.step_hist.need_to_update_history_now =
                need_update_history;
            model.aux.step_hist.need_to_save_profiles_now = need_save_profiles;
            model.aux.step_hist.save_profiles_model_priority =
                save_profiles_priority;

            let check_term = match limit_outcome {
                LimitCheckOutcome::KeepGoing => {
                    match extras.extras_check_model(model) {
                        ExtrasDirective::KeepGoing => None,
                        ExtrasDirective::Terminate(reason) => Some(reason),
                        ExtrasDirective::TerminateBlank => {
                            model.aux.step_hist.termination_code =
                                Some(String::new());
                            Some(String::new())
                        }
                        ExtrasDirective::Error(msg) => {
                            return Err(StarError::ConvergenceFailure(msg));
                        }
                        ExtrasDirective::Retry => {
                            break 'attempt RspTry::Retry(None);
                        }
                        ExtrasDirective::Redo => {
                            break 'attempt RspTry::Redo;
                        }
                    }
                }
                LimitCheckOutcome::Terminate { code, .. } => {
                    model.aux.step_hist.termination_code = Some(code.clone());
                    model.aux.step_hist.result_reason =
                        if code == "exceeded max abs rel_run_E_err" {
                            ResultReason::AbsRelRunEErr
                        } else {
                            ResultReason::Normal
                        };
                    Some(code)
                }
                LimitCheckOutcome::Retry { .. } => {
                    break 'attempt RspTry::Retry(None);
                }
                LimitCheckOutcome::Redo { .. } => {
                    break 'attempt RspTry::Redo;
                }
            };
            RspTry::Done(check_term, iterations, retries)
        };
        match outcome {
            RspTry::Done(check_term, iterations, retries) => {
                break (check_term, iterations, retries);
            }
            RspTry::Redo => {
                // `prepare_to_redo` (`star/private/evolve.f90:2148-2173`).
                redo_cnt += 1;
                let redo_limit = model.controls.ts_stop.redo_limit;
                if redo_limit > 0 && redo_cnt > redo_limit {
                    return Err(StarError::Terminated {
                        model_number: model.model_number,
                        reason: String::from("redo_limit"),
                    });
                }
                model.num_redos += 1;
                set_current_to_old_rsp(model);
                extras.other_set_current_to_old(model);
                model.aux.need_to_setvars = true;
            }
            RspTry::Retry(err) => {
                // `report_retries` (`star/job/run_star_support.f90:219-222`).
                crate::io::terminal::write_retry_reason(model)?;
                if !prepare_to_retry_rsp(model, &mut retry_cnt, err)? {
                    // `retry_limit` reached with `result_reason` normal:
                    // `prepare_to_retry` returns `terminate`
                    // (`star/private/evolve.f90:2214-2217`) and
                    // `terminate_normal_evolve_loop` runs from the state the
                    // failed try left (`run_star_support.f90:254-258`).
                    retry_limit_exhausted = true;
                    break (Some(String::new()), 0, retry_cnt);
                }
                extras.other_set_current_to_old(model);
            }
        }
        rsp_step_part1_new_try(model)?;
    };
    let normal_end = model.aux.step_hist.result_reason == ResultReason::Normal;
    if normal_end {
        // `pick_next_timestep` (`star/private/evolve.f90:2052-2058`).
        model.why_tlim = crate::evolve::timestep::tlim::MAX_TIMESTEP;
        if clear_first_model {
            model.doing_first_model_of_run = false;
        }
    }

    Ok((
        EvolveStepReport {
            model_number: model.model_number,
            star_age: model.star_age,
            dt: model.dt,
            dt_next: model.dt_next,
            iterations,
            retries,
            num_splits: 0,
            num_merges: 0,
            varcontrol: 0.0,
            converged: true,
            retry_limit_exhausted,
        },
        check_term,
    ))
}

/// The outcome of one try of an RSP step.
enum RspTry {
    /// The try finished: the termination request, solver iterations and
    /// RSP inner retries.
    Done(Option<String>, usize, usize),
    /// `retry`, with the `rsp_one_step` error when that was the cause.
    Retry(Option<StarError>),
    /// `redo`.
    Redo,
}

/// `set_current_to_old` for an RSP star (`star/private/evolve_support.f90:
/// 147-240`): the scalars only. The `xh`, `xa`, `dq`, `mlt_vc` and rotation
/// block is skipped under `RSP_flag` (`:180`), so the RSP variables keep
/// the failed try's values and `rsp_one_step` starts again from its start
/// values. `extra_work`, `xtra` and the hook are the caller's.
fn set_current_to_old_rsp(model: &mut StarModel) {
    model.mstar = model.mstar_old;
    model.xmstar = model.xmstar_old;
    model.m_center = model.m_center_old;
    model.r_center = model.r_center_old;
    model.l_center = model.l_center_old;
    model.v_center = model.v_center_old;
    model.aux.cumulative_energy_error =
        model.aux.step_hist.cumulative_energy_error_old;
    model.aux.total_energy = model.aux.step_hist.total_energy_old;
    model.teff = model.aux.step_hist.teff_old;
    model.mstar_dot = model.aux.step_hist.mstar_dot_old;
    model.dt_limit_ratio = model.dt_limit_ratio_old;
    model.aux.mixing.gradt_excess_alpha =
        model.aux.mixing.gradt_excess_alpha_old;
    model.aux.crystal_core_boundary_mass =
        model.aux.mixing.crystal_core_boundary_mass_old;
    let sh = &mut model.aux.step_hist;
    sh.total_angular_momentum = sh.total_angular_momentum_old;
    sh.l_phot = sh.l_phot_old;
    sh.power_h_burn = sh.power_h_burn_old;
    sh.power_he_burn = sh.power_he_burn_old;
    sh.power_z_burn = sh.power_z_burn_old;
    sh.power_photo = sh.power_photo_old;
    sh.power_nuc_burn = sh.power_nuc_burn_old;
    model.aux.need_to_setvars = true;
}

/// `prepare_to_retry` for an RSP star (`star/private/evolve.f90:2176-2277`):
/// no `prev_mesh` rewrite (`:2192`), `retry_cnt` against `retry_limit`,
/// `dt*timestep_factor_for_retries`, the `min_timestep_limit` stop, the
/// `max_timestep` cap, `set_current_to_old`, `num_retries` against
/// `max_number_retries`, and the retry hold.
///
/// Returns `false` when `retry_limit` is reached with `result_reason`
/// normal, where upstream goes on to the normal terminate.
///
/// # Errors
/// [`StarError::StepFailure`] when `retry_limit` is reached with another
/// `result_reason`, and [`StarError::Terminated`] for the
/// `min_timestep_limit` and `max_number_retries` stops.
fn prepare_to_retry_rsp(
    model: &mut StarModel,
    retry_cnt: &mut usize,
    err: Option<StarError>,
) -> Result<bool, StarError> {
    model.aux.need_to_setvars = true;
    *retry_cnt += 1;
    let retry_limit = model.controls.ts_stop.retry_limit;
    let dt_floor =
        spyres_autodiff::f_max_mesa(model.controls.min_timestep_limit, 0.0);
    let target_mod = model.model_number;
    if retry_limit > 0 && *retry_cnt > retry_limit {
        if model.aux.step_hist.result_reason == ResultReason::Normal {
            return Ok(false);
        }
        let attempt = match err {
            Some(e) => Err(e),
            None => Err(StarError::ConvergenceFailure(String::from(
                "RSP step retry requested",
            ))),
        };
        return Err(StarError::StepFailure(Box::new(
            build_exhausted_step_failure(
                attempt,
                target_mod,
                model.dt,
                model.dt,
                dt_floor,
                *retry_cnt,
                retry_limit,
                String::from("RSP retry"),
            ),
        )));
    }
    // `:2223-2224`.
    model.dt *= model.controls.ts_stop.timestep_factor_for_retries;
    model.aux.time_step_yr = model.dt / SECYER;
    // `:2238-2247`.
    if model.dt <= dt_floor {
        model.aux.step_hist.result_reason = ResultReason::TimestepLimits;
        return Err(StarError::Terminated {
            model_number: target_mod,
            reason: String::from("min_timestep_limit"),
        });
    }
    // `:2250-2255`.
    if model.controls.max_years_for_timestep > 0.0 {
        model.controls.ts_stop.max_timestep =
            SECYER * model.controls.max_years_for_timestep;
    }
    if model.controls.ts_stop.max_timestep > 0.0
        && model.dt > model.controls.ts_stop.max_timestep
    {
        model.dt = model.controls.ts_stop.max_timestep;
        model.aux.time_step_yr = model.dt / SECYER;
    }
    // `:2257`.
    set_current_to_old_rsp(model);
    // `:2259-2266`.
    model.num_retries += 1;
    let max_num_retries = model.controls.max_number_retries;
    if max_num_retries >= 0 && (model.num_retries as isize) > max_num_retries {
        return Err(StarError::Terminated {
            model_number: target_mod,
            reason: String::from("max_number_retries"),
        });
    }
    // `:2268-2275`.
    model.aux.step_hist.model_number_for_last_retry = target_mod as i64;
    let hold_span = if model.why_tlim_neg_x {
        model
            .controls
            .ts_stop
            .retry_hold
            .max(model.controls.ts_stop.neg_mass_fraction_hold)
    } else {
        model.controls.ts_stop.retry_hold
    };
    model.aux.step_hist.timestep_hold = (target_mod + hold_span) as i64;
    model.why_tlim = crate::evolve::timestep::tlim::RETRY;
    Ok(true)
}

/// `do_step_part1` with `first_try = .false.` for an RSP star
/// (`star/private/evolve.f90:57-60, 316-453`): the entry checks, the per-try
/// resets, `reset_epsnuc_vectors`, `prepare_for_new_try` (`:1992-2034`),
/// `set_start_of_step_info`, `set_cz_bdy_mass` when there is no new
/// boundary information, and the RSP start-of-step energy integrals;
/// `do_evolve_step_part1` then counts the try (`:72-83`).
///
/// # Errors
/// As the routines it calls.
fn rsp_step_part1_new_try(model: &mut StarModel) -> Result<(), StarError> {
    do_step_part1_entry_checks(model)?;
    model.aux.step_hist.rotational_mdot_boost_old = 0.0;
    model.aux.need_to_setvars = true;
    crate::state::star_utils_start::reset_starting_vectors(model);
    do_step_part1_set_qs_m_and_dm(model)?;
    if let Err(e) = do_step_part1_rotation(model) {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    do_step_part1_try_resets(model);
    set_first_model_of_run_info(model, false);
    crate::state::star_utils_ext::reset_epsnuc_vectors(model)?;
    // `prepare_for_new_try` (`:2007-2020`).
    model.aux.step_hist.result_reason = ResultReason::Normal;
    model.aux.step_hist.termination_code = None;
    model.aux.solver_iter = 0;
    model.solver_adjust_iter = 0;
    model.model_number = model.model_number_old + 1;
    if let Err(e) =
        set_start_of_step_info(model, StartOfStepCall::AfterPrepareForNewTry)
    {
        set_nonzero_ierr_if_retriable(model, &e);
        return Err(e);
    }
    if !model.aux.mixing.have_new_cz_bdy_info {
        crate::mix::mix_info::set_cz_bdy_mass(model);
    }
    model.mstar_dot = 0.0;
    let (e_old, _) = crate::rsp::driver::rsp_total_energy_integrals(model);
    let (e_int, e_grav, e_kin, e_turb) = (
        model.aux.rsp.ethe,
        model.aux.rsp.egrv,
        model.aux.rsp.ekin,
        model.aux.rsp.econ,
    );
    model.aux.rsp.total_energy_old = e_old;
    model.aux.step_hist.total_energy_old = e_old;
    model.aux.step_hist.record_initial_energy_integrals(
        e_int, e_grav, e_kin, 0.0, e_turb, e_old,
    );
    count_step_part1(model, true);
    Ok(())
}

/// The per-step switches `do_step_part1` applies on a step's first try,
/// after `prepare_for_new_step`, while `model_number` is still the previous
/// model's: `using_velocity_time_centering`, then `MLT_option`
/// (`star/private/evolve.f90:386-396`).
fn set_step_switches_for_new_step(model: &mut StarModel) {
    model
        .controls
        .set_velocity_time_centering_for_new_step(model.model_number);
    crate::hydro::tdc_hydro::set_mlt_option_for_new_step(model);
}

fn is_at_or_past_max_age(model: &StarModel) -> bool {
    let time_sec = model.time_sec;
    let ts = &model.controls.ts_stop;
    (model.controls.max_age > 0.0
        && time_sec >= model.controls.max_age * SECYER)
        || (ts.max_age_in_days > 0.0 && time_sec >= ts.max_age_in_days * SECDAY)
        || model
            .controls
            .max_age_in_seconds
            .is_some_and(|lim| lim > 0.0 && time_sec >= lim)
}

/// The lines `prepare_to_redo` writes when `redo_cnt` passes `redo_limit`
/// (`star/private/evolve.f90:2161-2165`, `report_problems` at `:2280-2284`).
fn report_redo_limit(model: &StarModel, redo_cnt: usize) {
    use crate::solver::progress::fmt2;
    let as_i64 = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
    println!("{}", fmt2("redo_cnt", as_i64(redo_cnt), &[]));
    println!(
        "{}",
        fmt2("redo_limit", as_i64(model.controls.ts_stop.redo_limit), &[])
    );
    println!(" stopping because of problems -- too many redos");
}

/// Abandons the step: restores the pre-step state, the previous `dt` and the
/// pre-step `model_number` (`model_number_old`). Upstream leaves
/// `model_number_old + 1` in place when it terminates inside a step
/// (`star/private/evolve.f90:2012`); here a failed or terminated step returns
/// the model as it was before the step, so its counter is restored with it.
fn abandon_step(
    model: &mut StarModel,
    snap: Option<crate::PrimaryStateBuffer>,
    saved: PreAttemptScalars,
    dt_prev: f64,
) -> Result<bool, StarError> {
    let saved_dt_old = saved.dt_old;
    let saved_mdot_old = saved.mstar_dot_old;
    let restored_remesh = restore_attempt_state(model, snap, saved, false)?;
    // The pre-step `star_age` and `eps_mdot`, which `set_current_to_old`
    // leaves alone (`star/private/evolve_support.f90:147-240`), are part of
    // the state an abandoned step hands back.
    model.star_age = model.star_age_old;
    if model.aux.eps_mdot_old.len() == model.nz {
        model.eps_mdot.clone_from(&model.aux.eps_mdot_old);
    }
    model.controls.max_years_for_timestep = saved.max_years_for_timestep;
    model.controls.ts_stop.max_timestep = saved.max_timestep;
    model.aux.step_hist.using_revised_max_yr_dt = saved.using_revised_max_yr_dt;
    model.aux.step_hist.revised_max_yr_dt = saved.revised_max_yr_dt;
    model.dt = dt_prev;
    model.aux.time_step_yr = saved.time_step_yr;
    model.dt_old = saved_dt_old;
    model.dt_limit_ratio = saved.dt_limit_ratio;
    model.dt_limit_ratio_old = saved.pre_step_dt_limit_ratio_old;
    model.aux.step_hist.mstar_dot_old = saved_mdot_old;
    model.model_number = model.model_number_old;
    Ok(restored_remesh)
}

/// Restores the model for a retry, redo or abandoned step: the pre-remesh
/// `snap` when given, otherwise the old model (`set_current_to_old`).
///
/// `prev_mesh_retry` marks a retry that runs `prepare_to_retry`'s
/// `prev_mesh_*` restore (`star/private/evolve.f90:2191-2208`): `dq_old`
/// is the stored `prev_mesh_dq` normalized by `normalize_dqs`, and
/// `set_current_to_old` copies it to `dq` and runs `set_qs`, `set_m_and_dm`
/// and `set_dm_bar` on it (`evolve_support.f90:185-201`). Without `snap`
/// the stored model is the old model and the caller has copied the stored
/// `prev_mesh_dq` into `dq_old`, which is normalized here.
///
/// # Errors
/// Returns [`StarError`] if `normalize_dqs` finds a `dq <= 0` (upstream
/// terminates, `evolve.f90:2202-2205`), or if restoring the model fails.
fn restore_attempt_state(
    model: &mut StarModel,
    snap: Option<crate::PrimaryStateBuffer>,
    saved: PreAttemptScalars,
    prev_mesh_retry: bool,
) -> Result<bool, StarError> {
    let restored_remesh = if let Some(buf) = snap {
        let saved_why = std::mem::take(&mut model.aux.step_hist.dt_why_count);
        let saved_why_retry =
            std::mem::take(&mut model.aux.step_hist.dt_why_retry_count);
        let saved_result_reason = model.aux.step_hist.result_reason;
        let saved_counters = StepCounters::take(model);
        // `prepare_to_retry` and `set_current_to_old` leave
        // `have_new_generation` and `have_new_cz_bdy_info` as the step set
        // them (`star/private/evolve.f90:376-385, 2176-2277`,
        // `evolve_support.f90:147-240`). The snapshot was taken inside
        // `prepare_for_new_step`, while `have_new_generation` was still
        // false (`:377`); restoring it would skip `set_cz_bdy_mass` in the
        // retry's mixing info (`mix_info.f90:237`) and report the previous
        // model's convective boundaries (#1714).
        let have_new_generation = model.aux.mixing.have_new_generation;
        let have_new_cz_bdy_info = model.aux.mixing.have_new_cz_bdy_info;
        buf.restore_into(model)?;
        model.aux.mixing.have_new_generation = have_new_generation;
        model.aux.mixing.have_new_cz_bdy_info = have_new_cz_bdy_info;
        saved_counters.put(model);
        model.aux.step_hist.dt_why_count = saved_why;
        model.aux.step_hist.dt_why_retry_count = saved_why_retry;
        model.aux.step_hist.result_reason = saved_result_reason;
        if prev_mesh_retry {
            restore_prev_mesh_dq_on_retry(model)?;
        }
        snapshot_step_old_extras(model);
        model.save_old_values();
        record_start_of_step_energy_integrals(model);
        snapshot_step_start_extras(model);
        model.aux.okay_to_set_mlt_vc = true;
        true
    } else {
        if prev_mesh_retry {
            crate::mesh::mesh::normalize_dqs_slice(&mut model.dq_old)?;
        }
        restore_from_old(model)?;
        false
    };
    model.dt_limit_ratio = saved.dt_limit_ratio_old;
    model.dt_limit_ratio_old = saved.dt_limit_ratio_old;
    // `rotational_mdot_boost` is not restored: upstream resets it to zero at
    // the start of every try (`star/private/evolve.f90:316`), which the next
    // retry or redo does here too, and `set_current_to_old`
    // (`star/private/evolve_support.f90:147-240`) never touches it, so an
    // abandoned step keeps the value of its last try.
    model.aux.step_hist.was_in_implicit_wind_limit = saved.was_in_limit;
    model.time_sec = saved.time_sec;
    model.time_old_sec = saved.time_old_sec;
    model.aux.step_hist.phase_of_evolution = saved.phase_of_evolution;
    // `set_current_to_old` (`star/private/evolve_support.f90:147-240`) does
    // not restore `max_years_for_timestep`, `max_timestep`,
    // `using_revised_max_yr_dt` or `revised_max_yr_dt`: a value a try set
    // (the `max_timestep_hi_T_limit` switch, `evolve.f90:705-711`, or an
    // `extras_check_model` limit) stays for the retry or redo (#510).
    model.controls.mix_wind.accreted_material_j = saved.accreted_material_j;
    Ok(restored_remesh)
}

/// Evaluates `timestep_controller_with_extras` when leaving on a normal
/// termination (`star/job/run_star_support.f90:781`, `timestep.f90:132-138`),
/// keeping `KeepGoing` `dt_next` updates while ignoring `Redo`/`Retry`/`Terminate`.
fn pick_dt_next_for_terminate(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(f64, Option<f64>), StarError> {
    let (ts_action, ts_rep, ts_extra_redo) =
        timestep_controller_with_extras(model, extras)?;
    let picked = (!ts_extra_redo
        && matches!(ts_action, TimestepAction::KeepGoing))
    .then_some(ts_rep.dt_next);
    Ok((ts_rep.varcontrol, picked))
}

/// Runs `star_pick_next_timestep` inside `terminate_normal_evolve_loop` after
/// `extras_finish_step` (`star/job/run_star_support.f90:254-258, 781`,
/// `star/private/evolve.f90:2052-2143`, `#618`), capturing `dt_next_unclipped`
/// and applying `max_age*` clipping on accepted normal-termination controller
/// updates without re-advancing `rsp2` step counters.
pub(crate) fn pick_next_timestep_after_terminate(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.controls.rsp_flag {
        model.dt_next = model.aux.rsp.rsp_dt;
        model.aux.step_hist.dt_next_unclipped = model.dt_next;
        model.why_tlim = crate::evolve::timestep::tlim::MAX_TIMESTEP;
        return Ok(());
    }
    let (_, picked) = pick_dt_next_for_terminate(model, extras)?;
    if let Some(mut dt_next) = picked {
        model.aux.step_hist.dt_next_unclipped = dt_next;
        apply_max_age_to_dt_next(model, &mut dt_next);
        model.dt_next = dt_next;
    }
    Ok(())
}

/// The checks at the top of every try: `is_bad(s% dt)` in
/// `do_evolve_step_part1` (`star/private/evolve.f90:57-60`, `mesa_error`),
/// then in `do_step_part1` the `timestep_hold > model_number + 10000` stop
/// (`:323-326`, `mesa_error`) and the `u_flag .and. v_flag` terminate
/// (`:328-331`, with `termination_code` still `0`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for the two `mesa_error` stops and
/// [`StarError::Terminated`] when both `u_flag` and `v_flag` are set.
fn do_step_part1_entry_checks(model: &StarModel) -> Result<(), StarError> {
    if is_bad(model.dt) {
        return Err(StarError::InvalidInput(format!(
            "do_evolve_step_part1: bad s% dt {} \
             (star/private/evolve.f90:57-60)",
            model.dt
        )));
    }
    let hold = model.aux.step_hist.timestep_hold;
    if hold > model.model_number as i64 + 10000 {
        return Err(StarError::InvalidInput(format!(
            "do_step_part1: timestep_hold {hold} > model_number {} + 10000 \
             (star/private/evolve.f90:323-326)",
            model.model_number
        )));
    }
    if model.controls.u_flag && model.controls.v_flag {
        return Err(StarError::Terminated {
            model_number: model.model_number,
            reason: String::from(
                "must not have both u_flag and v_flag at the same time",
            ),
        });
    }
    Ok(())
}

/// The per-try resets of `do_step_part1` before `reset_starting_vectors`
/// (`star/private/evolve.f90:313-321`) that the step driver does not set
/// elsewhere: `retry_message`, `have_mixing_info` and
/// `okay_to_set_mixing_info`. `L_for_BB_outer_BC = -1` (`:318`) has no
/// reader in MESA `26.4.1` and no counterpart field here.
fn do_step_part1_try_resets(model: &mut StarModel) {
    model.retry_message.clear();
    model.aux.mixing.have_mixing_info = false;
    model.aux.mixing.okay_to_set_mixing_info = true;
}

/// The `doing_first_model_of_run` block of `do_step_part1`
/// (`star/private/evolve.f90:355-370`), on every try of the first model: the
/// terminal header on the first try when the run keeps a history file
/// (`:356-361`), then the `initial_*` values and the hold (`:366-370`).
fn set_first_model_of_run_info(model: &mut StarModel, first_try: bool) {
    if model.doing_first_model_of_run {
        if first_try && model.controls.output.do_history_file {
            crate::io::terminal::write_terminal_header(model);
        }
        // `star/private/evolve.f90:363-365`.
        model.run_counters.start_system_clock();
        let sh = &mut model.aux.step_hist;
        sh.initial_timestep = model.dt_next;
        sh.initial_l_center = model.l_center;
        sh.initial_r_center = model.r_center;
        sh.initial_v_center = model.v_center;
        // `s% timestep_hold = -111` (`star/private/evolve.f90:370`).
        sh.timestep_hold = -111;
    }
}

/// The run-wide step counters of `star_info` (`star/private/evolve.f90:72-91`),
/// kept across a restore of the pre-remesh model or of a binary trial: MESA
/// never rolls them back.
#[derive(Clone, Copy, Debug)]
pub struct StepCounters([i64; 8]);

impl StepCounters {
    /// Reads the eight counters from `model.aux.step_hist`.
    #[must_use]
    pub fn take(model: &StarModel) -> Self {
        let sh = &model.aux.step_hist;
        Self([
            sh.total_step_attempts,
            sh.total_step_retries,
            sh.total_step_redos,
            sh.total_steps_finished,
            sh.total_relax_step_attempts,
            sh.total_relax_step_retries,
            sh.total_relax_step_redos,
            sh.total_relax_steps_finished,
        ])
    }

    /// Writes the eight counters back into `model.aux.step_hist`.
    pub fn put(self, model: &mut StarModel) {
        let sh = &mut model.aux.step_hist;
        [
            sh.total_step_attempts,
            sh.total_step_retries,
            sh.total_step_redos,
            sh.total_steps_finished,
            sh.total_relax_step_attempts,
            sh.total_relax_step_retries,
            sh.total_relax_step_redos,
            sh.total_relax_steps_finished,
        ] = self.0;
    }
}

/// The counters `do_evolve_step_part1` updates after `do_step_part1`
/// returns (`star/private/evolve.f90:72-83`): every try is an attempt, and a
/// `retry` from `do_step_part1` is counted as a retry. `do_step_part1` never
/// returns `redo`.
pub(crate) fn count_step_part1(model: &mut StarModel, retry: bool) {
    let relax = model.aux.doing_relax;
    let sh = &mut model.aux.step_hist;
    sh.total_step_attempts += 1;
    if relax {
        sh.total_relax_step_attempts += 1;
    }
    if retry {
        sh.total_step_retries += 1;
        if relax {
            sh.total_relax_step_retries += 1;
        }
    }
}

/// The counters `do_evolve_step_part2` updates after `do_step_part2`
/// returns (`star/private/evolve.f90:480-492`): a `retry` is counted as a
/// retry, and `keep_going` or `terminate` as a finished step.
/// `do_step_part2` never returns `redo`.
pub(crate) fn count_step_part2(model: &mut StarModel, retry: bool) {
    let relax = model.aux.doing_relax;
    let sh = &mut model.aux.step_hist;
    if retry {
        sh.total_step_retries += 1;
        if relax {
            sh.total_relax_step_retries += 1;
        }
    } else {
        sh.total_steps_finished += 1;
        if relax {
            sh.total_relax_steps_finished += 1;
        }
    }
}

/// `set_qs`, `set_m_and_dm` and `set_dm_bar` at the start of every try of
/// `do_step_part1` (`star/private/evolve.f90:335-338`), from the current `dq`,
/// `M_center` and `xmstar`, before the rotation block and before
/// `prepare_for_new_step`'s `rho = dm/dV` reset (`evolve.f90:1854-1857`).
/// `extras_start_step` may have changed `M_center` and `xmstar` since the
/// last step (for example `star/test_suite/tzo/src/run_star_extras.f90:121-122`).
///
/// Upstream's `set_m_and_dm` (`star/private/star_utils.f90:635-648`) sets
/// `m(k) = M_center + q(k)*xmstar` and `dm(k) = dq(k)*xmstar` and leaves
/// `m_grav` alone, so this does not call [`StarModel::set_m_and_dm`], which
/// also sets `m_grav`. Its bad-`dm` check stops only with
/// `stop_for_bad_nums`, whereas this helper is kept infallible (`()`) to match
/// callers that invoke it unconditionally.
/// `set_qs` does not renormalize `dq`
/// (`do_normalize_dqs_as_part_of_set_qs = .false.`, `star_utils.f90:725`).
/// On a retry or redo, `set_current_to_old` has already recomputed these
/// from `dq_old`, `M_center_old` and `xmstar_old`
/// (`star/private/evolve_support.f90:158-159, 192-203`), so the call gives
/// the same values.
pub fn do_step_part1_set_qs_m_and_dm(
    model: &mut StarModel,
) -> Result<(), StarError> {
    model.set_qs()?;
    for k in 0..model.nz {
        model.m[k] = model.m_center + model.q[k] * model.xmstar;
        model.dm[k] = model.dq[k] * model.xmstar;
    }
    model.set_dm_bar();
    Ok(())
}

/// The `restore_mesh_on_retry` rewrite of `prepare_to_retry`
/// (`star/private/evolve.f90:2190-2209`) on its own: `xh_old`, `xa_old`,
/// `dq_old`, `omega_old`, `j_rot_old` and `mlt_vc_old` take the
/// `prev_mesh_*` model stored before `do_mesh` (`:1859-1869`), `nz_old`
/// its `nz`, and `dq_old` is normalized. The current model is left alone.
/// `pre_remesh` is that model when the step remeshed; without a remesh the
/// old arrays already hold it, except `dq_old`, which takes `prev_mesh_dq`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if a stored `dq <= 0`, where
/// upstream's `normalize_dqs` fails and `prepare_to_retry` terminates
/// (`evolve.f90:2202-2205`), or if the step remeshed without keeping the
/// stored model.
fn rewrite_old_from_prev_mesh(
    model: &mut StarModel,
    pre_remesh: Option<&crate::PrimaryStateBuffer>,
    prev_mesh_dq: Option<&[f64]>,
) -> Result<(), StarError> {
    if let Some(buf) = pre_remesh {
        model.lnd_old.clone_from(&buf.lnd_old);
        model.ln_t_old.clone_from(&buf.ln_t_old);
        model.ln_r_old.clone_from(&buf.ln_r_old);
        model.lum_old.clone_from(&buf.lum_old);
        model.v_old.clone_from(&buf.v_old);
        model.u_old.clone_from(&buf.u_old);
        model.aux.alpha_rti_xh_old.clone_from(&buf.alpha_rti_xh_old);
        model.aux.et_rsp_old.clone_from(&buf.et_rsp_old);
        model.aux.hp_face_old.clone_from(&buf.hp_face_old);
        model.xa_old.clone_from(&buf.xa_old);
        model.dq_old.clone_from(&buf.dq_old);
        model.aux.omega_old.clone_from(&buf.omega_old);
        model.aux.j_rot_old.clone_from(&buf.j_rot_old);
        model.aux.mlt_vc_old.clone_from(&buf.mlt_vc_old);
    } else if let Some(dq) = prev_mesh_dq {
        if dq.len() != model.dq_old.len() {
            return Err(StarError::InvalidInput(String::from(
                "restore_mesh_on_retry: the step remeshed without keeping \
                 the prev_mesh model (star/private/evolve.f90:1859-1869, \
                 2191-2208)",
            )));
        }
        model.dq_old.copy_from_slice(dq);
    }
    crate::mesh::mesh::normalize_dqs_slice(&mut model.dq_old)
}

/// The `dq` part of a `restore_mesh_on_retry` retry, for a model whose
/// `dq` already holds the stored `prev_mesh_dq`: `prepare_to_retry` runs
/// `normalize_dqs` on it (`star/private/evolve.f90:2196-2205`), then
/// `set_current_to_old` runs `set_qs`, `set_m_and_dm` and `set_dm_bar` on
/// it (`star/private/evolve_support.f90:192-201`), as
/// [`do_step_part1_set_qs_m_and_dm`] does.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if some `dq <= 0`, where upstream's
/// `normalize_dqs` fails and `prepare_to_retry` terminates
/// (`evolve.f90:2202-2205`).
pub fn restore_prev_mesh_dq_on_retry(
    model: &mut StarModel,
) -> Result<(), StarError> {
    model.normalize_dqs()?;
    do_step_part1_set_qs_m_and_dm(model)
}

/// Syncs Step `N`'s `new_generation` (`*_old` generation fields, `generations`,
/// and `time_old_sec`) from `model` into a pre-trial [`crate::PrimaryStateBuffer`]
/// after `star_evolve_step_part1(..., first_try = true)` has committed them.
///
/// When `copy_mesh_old` is `true` (`post_mesh_snap` / `trial_snap`), the `*_old`
/// mesh arrays are cloned from `model`'s post-remesh `*_old` state. When
/// `copy_mesh_old` is `false` (`pre_mesh_snap` for `restore_mesh_on_retry`),
/// the buffer's pre-remesh current mesh arrays populate its own `*_old` vectors
/// while scalar generation metadata comes from `model` (`evolve.f90:2191-2209`).
pub fn sync_snapshot_step_generation(
    buf: &mut crate::PrimaryStateBuffer,
    model: &StarModel,
    copy_mesh_old: bool,
) {
    buf.model_number_old = model.model_number_old;
    buf.generations = model.generations;
    buf.star_age_old = model.star_age_old;
    buf.time_old_sec = model.time_old_sec;
    buf.dt_old = model.dt_old;
    buf.dt_limit_ratio = model.dt_limit_ratio;
    buf.dt_limit_ratio_old = model.dt_limit_ratio_old;
    buf.mstar_old = model.mstar_old;
    buf.xmstar_old = model.xmstar_old;
    buf.m_center_old = model.m_center_old;
    buf.r_center_old = model.r_center_old;
    buf.l_center_old = model.l_center_old;
    buf.v_center_old = model.v_center_old;

    let sh_src = &model.aux.step_hist;
    let sh_dst = &mut buf.step_hist;
    sh_dst.total_angular_momentum_old = sh_src.total_angular_momentum_old;
    sh_dst.teff_old = sh_src.teff_old;
    sh_dst.l_surf_old = sh_src.l_surf_old;
    sh_dst.l_phot = sh_src.l_phot;
    sh_dst.l_phot_old = sh_src.l_phot_old;
    sh_dst.mstar_dot_old = sh_src.mstar_dot_old;
    sh_dst.power_h_burn_old = sh_src.power_h_burn_old;
    sh_dst.power_he_burn_old = sh_src.power_he_burn_old;
    sh_dst.power_z_burn_old = sh_src.power_z_burn_old;
    sh_dst.power_photo_old = sh_src.power_photo_old;
    sh_dst.power_nuc_burn_old = sh_src.power_nuc_burn_old;
    sh_dst.total_energy_old = sh_src.total_energy_old;
    sh_dst.cumulative_energy_error_old = sh_src.cumulative_energy_error_old;

    buf.mixing.gradt_excess_alpha_old = model.aux.mixing.gradt_excess_alpha_old;
    buf.mixing.crystal_core_boundary_mass_old =
        model.aux.mixing.crystal_core_boundary_mass_old;
    buf.mixing.have_new_generation = model.aux.mixing.have_new_generation;

    if copy_mesh_old {
        buf.teff = sh_src.teff_old;
        buf.lnd_old.clone_from(&model.lnd_old);
        buf.ln_t_old.clone_from(&model.ln_t_old);
        buf.ln_r_old.clone_from(&model.ln_r_old);
        buf.lum_old.clone_from(&model.lum_old);
        buf.v_old.clone_from(&model.v_old);
        buf.u_old.clone_from(&model.u_old);
        buf.xa_old.clone_from(&model.xa_old);
        buf.dq_old.clone_from(&model.dq_old);
        buf.et_rsp_old.clone_from(&model.aux.et_rsp_old);
        buf.hp_face_old.clone_from(&model.aux.hp_face_old);
        buf.alpha_rti_old.clone_from(&model.aux.alpha_rti_old);
        buf.alpha_rti_xh_old.clone_from(&model.aux.alpha_rti_xh_old);
        buf.mlt_vc_old.clone_from(&model.aux.mlt_vc_old);
        buf.omega_old.clone_from(&model.aux.omega_old);
        buf.j_rot_old.clone_from(&model.aux.j_rot_old);
        buf.eps_mdot_old.clone_from(&model.aux.eps_mdot_old);
    } else {
        buf.lnd_old.clone_from(&buf.lnd);
        buf.ln_t_old.clone_from(&buf.ln_t);
        buf.ln_r_old.clone_from(&buf.ln_r);
        buf.lum_old.clone_from(&buf.lum);
        buf.v_old.clone_from(&buf.v);
        buf.u_old.clone_from(&buf.u);
        buf.xa_old.clone_from(&buf.xa);
        buf.dq_old.clone_from(&buf.dq);
        buf.et_rsp_old.clone_from(&buf.rsp.w);
        buf.hp_face_old.clone_from(&buf.rsp.hp_face);
        buf.alpha_rti_old.clone_from(&buf.alpha_rti);
        buf.alpha_rti_xh_old.clone_from(&buf.alpha_rti_xh);
        buf.mlt_vc_old.clone_from(&buf.mlt_vc);
        buf.omega_old.clone_from(&buf.omega);
        buf.j_rot_old.clone_from(&buf.j_rot);
        buf.eps_mdot_old.clone_from(&buf.eps_mdot);
    }
}

/// The rotation block at the start of every try of `do_step_part1`
/// (`star/private/evolve.f90:340-353`), with `rotation_flag`: `set_cgrav`
/// (`:341`), `use_xh_to_update_i_rot`, then `set_rotation_info(s, .true.)`.
///
/// The rest of the block has no effect to port: `r` and `rmid`
/// (`:345-349`) are set from `lnR` already; and `s% total_angular_momentum`
/// (`:344`) is set again by `set_start_of_step_info` (`evolve.f90:1773`)
/// before anything reads it, except `new_generation` on a step without the
/// `'before do_mesh'` call, where the value
/// [`crate::state::core_boundaries::snapshot_step_history_old`] copies is the same
/// `dm_bar . j_rot` (`star/private/star_utils.f90:1838-1846`), since neither
/// changes in between. Storing it here would also reach
/// `total_angular_momentum_old` on a retry, where `save_old_values` runs
/// again but upstream's `new_generation` does not.
///
/// # Errors
/// Returns [`StarError`] if the `other_cgrav` hook fails (`:342`,
/// `if (failed('set_cgrav')) return`).
pub fn do_step_part1_rotation(model: &mut StarModel) -> Result<(), StarError> {
    if model.controls.rotation_flag {
        crate::hydro::vars::set_cgrav(model)?;
        crate::hydro::rotation::use_xh_to_update_i_rot(model);
        crate::hydro::rotation::set_rotation_info(model, true);
    }
    Ok(())
}

/// The rotation part of `set_current_to_old`
/// (`star/private/evolve_support.f90:205-219`), which `do_step_part1` calls
/// on every try (`star/private/evolve.f90:401`): `use_xh_to_update_i_rot`,
/// then `omega = j_rot / i_rot`. Here it follows `new_generation` or
/// [`restore_from_old`], so `j_rot = j_rot_old` already holds, and
/// `total_angular_momentum` (`evolve_support.f90:166, 219`) is set again by
/// `set_start_of_step_info` (`evolve.f90:1773`) before it is read.
pub(crate) fn set_current_to_old_rotation(model: &mut StarModel) {
    if model.controls.rotation_flag {
        crate::hydro::rotation::use_xh_to_update_i_rot(model);
        for k in 0..model.nz {
            model.omega[k] = model.j_rot[k] / model.aux.i_rot[k];
        }
    }
}

/// `have_mlt_vc` and `okay_to_set_mlt_vc` after `set_final_vars`
/// (`star/private/evolve.f90:694-701`, skipped when `RSP_flag`): `mlt_vc`
/// keeps its `set_final_vars` value until the next step starts
/// (`evolve.f90:321` keeps the flag false until `new_generation` has saved
/// `mlt_vc_old`), or until a redo or retry restores `mlt_vc_old` in
/// `set_current_to_old` (`star/private/evolve_support.f90:193-195`).
///
fn finish_set_final_vars_mlt_vc(model: &mut StarModel) {
    if model.aux.okay_to_set_mlt_vc && !model.aux.have_mlt_vc {
        model.aux.have_mlt_vc = true;
    }
    model.aux.okay_to_set_mlt_vc = false;
}

/// Upstream `delta_priority` and `phase_priority` for saved profiles
/// (`star/private/do_one_utils.f90:38-39`).
const DELTA_PROFILE_PRIORITY: i32 = 1;
const PHASE_PROFILE_PRIORITY: i32 = 2;

/// Latches `need_to_update_history_now`, `need_to_save_profiles_now`, and
/// `save_profiles_model_priority` across step-loop `Redo`/`Retry` tries per
/// `do_one_check_model` + `get_history_info` (`star/private/do_one_utils.f90:38-55, 507-536, 1495-1542`).
fn latch_report_flags_after_limit_outcome(
    model: &mut StarModel,
    outcome: &LimitCheckOutcome,
    need_update_history: &mut bool,
    need_save_profiles: &mut bool,
    save_profiles_priority: &mut i32,
    extras: &dyn StarExtras,
) -> Result<(), StarError> {
    let mnum = model.model_number;
    let mut must_do_profile = !matches!(outcome, LimitCheckOutcome::KeepGoing);
    let mut profile_priority = if must_do_profile {
        PHASE_PROFILE_PRIORITY
    } else {
        DELTA_PROFILE_PRIORITY
    };

    // `get_history_info(s, must_do_profile)` (`do_one_utils.f90:507-536`).
    if !eval_get_history_info(
        model,
        must_do_profile,
        need_update_history,
        extras,
    )? {
        return Ok(());
    }

    let o = &model.controls.output;
    if o.write_profiles_flag {
        // Both `.or.` chains short-circuit in the reference object
        // (`do_one_utils.o` 0x981c-0x990a): when `model_number ==
        // profile_model` or `doing_first_model_of_run` holds, neither `mod`
        // is evaluated (`star/private/do_one_utils.f90:1526-1533`).
        let match_prof_model =
            isize::try_from(mnum).is_ok_and(|m| m == o.profile_model);
        let periodic_prof = match_prof_model
            || (o.profile_interval > 0
                && (model.doing_first_model_of_run
                    || mnum.is_multiple_of(o.profile_interval)));
        if periodic_prof {
            must_do_profile = true;
            let phase_match = match_prof_model
                || model.doing_first_model_of_run
                || priority_profile_mod_is_zero(
                    mnum,
                    o.priority_profile_interval,
                )?;
            if phase_match {
                profile_priority = PHASE_PROFILE_PRIORITY;
            }
        }
        if must_do_profile {
            *need_save_profiles = true;
            *save_profiles_priority = profile_priority;
        }
    }
    Ok(())
}

/// `mod(s% model_number, s% priority_profile_interval) == 0`
/// (`star/private/do_one_utils.f90:1530-1532`), a signed integer `mod`
/// taking the sign of the dividend (as Rust `%`). The reference object
/// divides with no guard (`do_one_utils.o` 0x9904 `idivl`), so a zero
/// interval raises SIGFPE upstream; SPYRES returns an explicit error on
/// exactly that path (#1671).
pub(crate) fn priority_profile_mod_is_zero(
    model_number: usize,
    priority_profile_interval: isize,
) -> Result<bool, StarError> {
    if priority_profile_interval == 0 {
        return Err(StarError::InvalidInput(String::from(
            "do_one_check_model: mod(model_number, priority_profile_interval) \
             with priority_profile_interval = 0 is undefined upstream \
             (star/private/do_one_utils.f90:1530-1532, #1671)",
        )));
    }
    let m = i64::try_from(model_number).map_err(|_| {
        StarError::InvalidInput(String::from(
            "do_one_check_model: model_number exceeds the integer range",
        ))
    })?;
    let p = i64::try_from(priority_profile_interval).map_err(|_| {
        StarError::InvalidInput(String::from(
            "do_one_check_model: priority_profile_interval exceeds the integer range",
        ))
    })?;
    Ok(m % p == 0)
}

#[allow(clippy::too_many_arguments)]
fn finalize_accepted_step(
    model: &mut StarModel,
    iterations: usize,
    varcontrol: f64,
    picked_dt_next: Option<f64>,
    dt_try: f64,
    rsp2_e_old: f64,
    retries: usize,
    num_splits: usize,
    num_merges: usize,
    clear_first_model: bool,
) -> EvolveStepReport {
    let dt_next = if let Some(mut dt_next) = picked_dt_next {
        // Upstream `pick_next_timestep` (`star/private/evolve.f90:2052-2077`)
        // performs no post-controller `max_years_for_timestep` or `rsp.max_timestep`
        // clamp (`timestep_controller` already enforces `max_timestep` and
        // `max_years_for_timestep` while honoring `force_timestep > 0`).
        if model.controls.rsp2_flag {
            model.aux.rsp.time_old_sec = model.aux.rsp.time_sec;
            model.aux.rsp.time_sec += dt_try;
            model.aux.rsp.total_energy_old = rsp2_e_old;
            update_rsp2_cycle_stats(model, dt_try);
        }
        // `pick_next_timestep` (`star/private/evolve.f90:2103-2143`) stores
        // `dt_next_unclipped` after controller selection and before
        // `max_age*` clipping.
        model.aux.step_hist.dt_next_unclipped = dt_next;
        apply_max_age_to_dt_next(model, &mut dt_next);
        model.dt_next = dt_next;
        dt_next
    } else {
        if model.controls.rsp2_flag {
            model.aux.rsp.time_old_sec = model.aux.rsp.time_sec;
            model.aux.rsp.time_sec += dt_try;
            model.aux.rsp.total_energy_old = rsp2_e_old;
            update_rsp2_cycle_stats(model, dt_try);
        }
        model.dt_next
    };

    // Upstream sets `dt_old = dt` and `mstar_dot_old = mstar_dot` only at step
    // start in `new_generation` (`star/private/evolve_support.f90:83,100`), not
    // in `finish_step`.
    if clear_first_model {
        model.doing_first_model_of_run = false;
    }
    model.aux.burn_zone_mass_non_rsp_computed = true;

    EvolveStepReport {
        model_number: model.model_number,
        star_age: model.star_age,
        dt: dt_try,
        dt_next,
        iterations,
        retries,
        num_splits,
        num_merges,
        varcontrol,
        converged: true,
        retry_limit_exhausted: false,
    }
}

/// Applies `pick_next_timestep` `max_age` clipping and graded timestep approach
/// (`star/private/evolve.f90:2079-2143`).
fn apply_max_age_to_dt_next(model: &mut StarModel, dt_next: &mut f64) {
    let time_sec = model.time_sec;
    let max_age = model.controls.max_age;
    let max_days = model.controls.ts_stop.max_age_in_days;
    let max_sec = model.controls.max_age_in_seconds;
    if time_sec < 0.0 && time_sec + *dt_next > 0.0 {
        *dt_next = -time_sec;
    } else if max_age > 0.0 && time_sec + *dt_next > max_age * SECYER {
        // `evolve.o:0x8898 -> 0x87cd` (`maxsd 0d0, max_age*secyer - time`).
        *dt_next =
            spyres_autodiff::f_max_mesa(max_age * SECYER - time_sec, 0.0);
    } else if max_days > 0.0 && time_sec + *dt_next > max_days * SECDAY {
        // `evolve.o:0x87cd` (`maxsd 0d0, max_age_in_days*secday - time`).
        *dt_next =
            spyres_autodiff::f_max_mesa(max_days * SECDAY - time_sec, 0.0);
    } else if max_sec.is_some_and(|lim| lim > 0.0 && time_sec + *dt_next > lim)
    {
        if let Some(lim) = max_sec {
            // `evolve.o:0x8954` (`maxsd 0d0, max_age_in_seconds - time`).
            *dt_next = spyres_autodiff::f_max_mesa(lim - time_sec, 0.0);
        }
    } else if model.controls.ts_stop.num_adjusted_dt_steps_before_max_age > 0
        && model.controls.max_years_for_timestep > 0.0
    {
        let remaining_years = if max_age > 0.0 {
            max_age - model.star_age
        } else if max_days > 0.0 {
            (max_days * SECDAY - time_sec) / SECYER
        } else if let Some(lim) = max_sec.filter(|&v| v > 0.0) {
            (lim - time_sec) / SECYER
        } else {
            1.0e99
        };
        if model.aux.step_hist.using_revised_max_yr_dt {
            model.controls.max_years_for_timestep =
                model.aux.step_hist.revised_max_yr_dt;
        }
        let cur_max_yr = model.controls.max_years_for_timestep;
        // `n` and `i` are default integers (`star/private/evolve.f90:2102,
        // 2112`).
        let n = floor_to_i32(remaining_years / cur_max_yr + 1.0e-6);
        let j =
            model.controls.ts_stop.num_adjusted_dt_steps_before_max_age as i64;
        if remaining_years <= cur_max_yr {
            model.controls.max_years_for_timestep = remaining_years;
            model.aux.step_hist.using_revised_max_yr_dt = true;
            model.aux.step_hist.revised_max_yr_dt = remaining_years;
            *dt_next = remaining_years * SECYER;
        } else if i64::from(n) <= j {
            let prev_max_yr = cur_max_yr;
            let dt_y = model.controls.ts_stop.dt_years_for_steps_before_max_age;
            // No guards on `dt_years_for_steps_before_max_age` or `i`
            // (`star/private/evolve.f90:2112-2117`).
            let i = floor_to_i32(remaining_years / dt_y + 1.0e-6);
            let mut new_max_yr =
                if (f64::from(i) + 1.0e-9) * dt_y < remaining_years {
                    remaining_years / f64::from(i.wrapping_add(1))
                } else {
                    remaining_years / f64::from(i)
                };
            let min_max = prev_max_yr
                * model.controls.ts_stop.reduction_factor_for_max_timestep;
            if new_max_yr < min_max {
                new_max_yr = min_max;
            }
            model.controls.max_years_for_timestep = new_max_yr;
            model.aux.step_hist.using_revised_max_yr_dt = true;
            model.aux.step_hist.revised_max_yr_dt = new_max_yr;
            if *dt_next / SECYER > new_max_yr {
                *dt_next = new_max_yr * SECYER;
            }
        }
    }
}

/// Fortran `floor(x)` into a default integer as `evolve.o` computes it
/// (`pick_next_timestep+0x89d6`/`+0x8a0f`): `cvttsd2si` (which gives
/// `INT_MIN` for NaN and out-of-range values), then one less when `x` is
/// below the truncation or unordered, in 32-bit wrapping arithmetic. With
/// `num_adjusted_dt_steps_before_max_age > 0` and no `max_age*` set,
/// `remaining_years = 1d99` gives `n = INT_MIN`, so `n <= j` holds and the
/// reduction branch runs (`star/private/evolve.f90:2098-2111`).
fn floor_to_i32(x: f64) -> i32 {
    let t = if x.is_nan() || x >= 2_147_483_648.0 || x <= -2_147_483_649.0 {
        i32::MIN
    } else {
        x.trunc() as i32
    };
    if x.is_nan() || x < f64::from(t) {
        t.wrapping_sub(1)
    } else {
        t
    }
}

fn update_rsp2_cycle_stats(model: &mut StarModel, dt_try: f64) {
    if model.nz == 0 {
        return;
    }
    let r_surf = model.r[0];
    if model.aux.rsp.rmax <= 0.0 {
        model.aux.rsp.rmax = r_surf;
        model.aux.rsp.rmin = r_surf;
    } else {
        model.aux.rsp.rmax =
            spyres_autodiff::f_max_mesa(model.aux.rsp.rmax, r_surf);
        model.aux.rsp.rmin =
            spyres_autodiff::f_min_mesa(model.aux.rsp.rmin, r_surf);
    }
    if model.controls.v_flag {
        let v_beg = model.v_start[0];
        let v_end = model.v[0];
        if v_end <= 0.0 && v_beg >= 0.0 && (v_beg - v_end).abs() > 0.0 {
            let frac = spyres_autodiff::f_max_mesa(
                spyres_autodiff::f_min_mesa(v_beg / (v_beg - v_end), 1.0),
                0.0,
            );
            let t_cross = model.aux.rsp.time_old_sec + frac * dt_try;
            if model.aux.rsp.tt1 > 0.0 {
                let p_new = t_cross - model.aux.rsp.tt1;
                if p_new > 0.0 {
                    model.aux.rsp.period = p_new;
                    model.aux.rsp.num_periods += 1;
                    model.aux.rsp.delta_r =
                        (model.aux.rsp.rmax - model.aux.rsp.rmin) / R_SUN;
                }
            }
            model.aux.rsp.tt1 = t_cross;
            model.aux.rsp.rmax = r_surf;
            model.aux.rsp.rmin = r_surf;
        }
    }
}

/// Evolves `model` across up to `max_steps` steps (`star_evolve` in
/// `evolve.f90`), stopping early if `model.controls.max_model_number` or
/// `model.controls.max_age` is reached.
///
/// # Errors
/// Returns [`StarError`] if any step fails to converge after retries.
pub fn star_evolve(
    model: &mut StarModel,
    max_steps: usize,
    do_remesh: bool,
    op_split_burn: bool,
    use_bcyclic: bool,
) -> Result<Vec<EvolveStepReport>, StarError> {
    let mut reports = Vec::with_capacity(max_steps);
    for _ in 0..max_steps {
        if let Some(max_mod) = model.controls.max_model_number {
            if model.model_number >= max_mod {
                break;
            }
        }
        if is_at_or_past_max_age(model) {
            break;
        }
        let rep = match star_evolve_step(
            model,
            do_remesh,
            op_split_burn,
            use_bcyclic,
        ) {
            Ok(rep) => rep,
            Err(StarError::Terminated { .. }) => break,
            Err(e) => return Err(e),
        };
        reports.push(rep);
        if model.aux.step_hist.termination_code.is_some() {
            break;
        }
    }
    Ok(reports)
}

/// Sets the stellar clock (`s% time` in seconds and `s% star_age` in years)
/// from an age in years (`set_age` in `star/private/evolve.f90:2390-2401`).
pub fn set_age(model: &mut StarModel, age_years: f64) {
    model.time_sec = age_years * SECYER;
    model.star_age = age_years;
}

/// The `get_screening_mode` check of `prepare_for_new_try`
/// (`star/private/evolve.f90:2024-2032`): unless `RSP_flag`, a
/// `screening_mode` that names no mode writes `'bad value for
/// screening_mode '` and terminates with `t_failed_prepare_for_new_try`.
///
/// # Errors
/// [`StarError::Terminated`] with reason `failed_prepare_for_new_try`.
fn check_screening_mode_for_new_try(
    model: &mut StarModel,
) -> Result<(), StarError> {
    if model.controls.rsp_flag {
        return Ok(());
    }
    let Some(name) = crate::micro::net::unknown_screening_mode(model) else {
        return Ok(());
    };
    println!(" bad value for screening_mode {name}");
    let code = String::from("failed_prepare_for_new_try");
    model.aux.step_hist.termination_code = Some(code.clone());
    Err(StarError::Terminated {
        model_number: model.model_number,
        reason: code,
    })
}

#[cfg(test)]
#[path = "../unit_tests/inline/evolve_evolve.rs"]
mod tests;
