// SPDX-License-Identifier: GPL-3.0-or-later
//! Split single-star Henyey step attempt wrappers and `set_vars_if_needed`
//! sync (`binary/private/run_binary_support.f90:456-503`, `star/private/evolve.f90`).

use std::cell::RefCell;

use spyres_star::inlist::runner::StarExtras;
use spyres_star::{
    star_evolve_step_part1, star_evolve_step_part2, StarError, StarModel,
    StarStepAttemptOutcome, StarStepConverged, StarStepPart1State,
};

use crate::step::extras::BinaryExtras;
use crate::system::wind::StarWindExtrasAdapter;

/// Refreshes derived thermodynamic, radiative, and convective variables when
/// `need_to_setvars` is flagged after pre-step density reset or remeshing
/// (`set_vars_if_needed` at `star/private/evolve.f90:1891`).
pub(crate) fn sync_vars_for_new_step_star(
    star: &mut StarModel,
    set_phot: bool,
) -> Result<(), StarError> {
    if !star.aux.need_to_setvars {
        return Ok(());
    }
    star.aux.okay_to_set_mlt_vc = false;
    star.aux.mixing.okay_to_set_mixing_info = true;
    let prev_have_new_gen = star.aux.mixing.have_new_generation;
    star.aux.mixing.have_new_generation = false;
    // `need_to_setvars` stays set, so `star_evolve_step_part1` sets the
    // variables again (`set_vars_for_new_step`); that call is upstream's one
    // `set_vars_if_needed` at this point (`star/private/evolve.f90:1891`), and
    // it makes the `set_rotation_info(s, .true.)` (`hydro_vars.f90:539-543`).
    // This one leaves the rotation information alone, since with a tidal
    // deformation hook a second refresh moves `i_rot` and `omega`.
    let res = spyres_star::hydro::vars::set_hydro_vars_keep_rotation_info(star);
    star.aux.mixing.have_new_generation = prev_have_new_gen;
    res?;
    if set_phot {
        // `call set_phot_info(s)` after `set_vars_if_needed`
        // (`star/private/evolve.f90:1893`): post-remesh `post_mesh_snap` holds
        // the remeshed `Teff`, as `Teff_old` does (`evolve_support.f90:94`).
        // Retries pass `set_phot = false` because `prepare_to_retry`
        // (`evolve.f90:2176-2209`) leaves `set_phot_info` to
        // `set_start_of_step_info` (`evolve.f90:1774`, `report.f90:327`).
        spyres_star::io::report::set_phot_info(star);
    }
    Ok(())
}

/// Prepared part-1 stellar step state and clamped controls for a coupled binary
/// trial (`run_binary_support.f90:456-503`).
pub(crate) struct StarAttemptPart1 {
    part1: StarStepPart1State,
    saved_age_limits: (f64, Option<f64>, f64),
    saved_other_wind: Option<bool>,
    op_split: bool,
}

impl StarAttemptPart1 {
    /// Restores the caller's saved age limits and optional masked
    /// `use_other_wind` flag if an intermediate binary hook fails before
    /// [`finish_single_star_attempt_with_extras`].
    pub(crate) fn restore_guards(self, star: &mut StarModel) {
        let saved_other_wind = self.saved_other_wind;
        let saved_age_limits = self.saved_age_limits;
        star.with_internal_controls_diff(
            "binary_star_attempt:restore_guards",
            "binary/private/run_binary_support.f90:456-503",
            |c| {
                if let Some(prev) = saved_other_wind {
                    c.use_other_wind = prev;
                }
                (c.max_age, c.max_age_in_seconds, c.ts_stop.max_age_in_days) =
                    saved_age_limits;
            },
        );
    }
}

fn begin_single_star_attempt_core(
    star: &mut StarModel,
    dt_try: f64,
    first_try: bool,
    allow_remesh: bool,
    extras: &mut dyn StarExtras,
    mask_other_wind: bool,
) -> Result<StarAttemptPart1, StarError> {
    // `run_binary_support.f90:456-503` & `star/private/evolve_support.f90:100`:
    // run `star_evolve_step_part1` while deferring `max_age*` checks to the
    // binary loop, without overriding `use_other_adjust_mdot` or freezing
    // `mstar_dot_old` so `part1` snapshots each previous step's `mstar_dot`.
    let (saved_age_limits, saved_other_wind, saved_min_dt) = star
        .with_internal_controls_diff(
            "binary_star_attempt:begin_single_star_attempt:enter",
            "binary/private/run_binary_support.f90:456-503",
            |c| {
                let saved_age_limits = (
                    std::mem::replace(&mut c.max_age, 1.0e36),
                    c.max_age_in_seconds.take(),
                    std::mem::replace(&mut c.ts_stop.max_age_in_days, -1.0),
                );
                let saved_other_wind = mask_other_wind
                    .then(|| std::mem::replace(&mut c.use_other_wind, false));
                // `star/private/evolve.f90:376, 1845`: `prepare_for_new_step`
                // (and its `min_timestep_limit` check) runs only on `first_try`;
                // binary outer retries already enforce `min_timestep_limit`
                // before `dt_reduction_factor_for_j`
                // (`binary_timestep.f90:86-95`).
                let saved_min_dt = (!first_try)
                    .then(|| std::mem::replace(&mut c.min_timestep_limit, 0.0));
                (saved_age_limits, saved_other_wind, saved_min_dt)
            },
        );
    // `binary_timestep.f90:80-83` caps `dt_next` before `star_evolve_step_part1`;
    // `star.dt` must remain the prior step's `dt` on `first_try` so
    // `new_generation` records `dt_old = dt` (`evolve_support.f90:83`).
    // On `!first_try`, `prepare_for_new_try` reads `dt_try` from `star.dt`.
    if first_try {
        star.dt_next = dt_try;
    } else {
        star.dt = dt_try;
        star.dt_next = dt_try;
    }
    let do_remesh = allow_remesh
        && star.controls.okay_to_remesh
        && star.controls.mesh_delta_coeff > 0.0
        && dt_try >= star.controls.mix_wind.remesh_dt_limit;
    let op_split = star.controls.op_split_burn;
    let part1_res = star_evolve_step_part1(
        star,
        first_try,
        allow_remesh,
        do_remesh,
        extras,
    );
    star.with_internal_controls_diff(
        "binary_star_attempt:begin_single_star_attempt:exit",
        "binary/private/run_binary_support.f90:456-503",
        |c| {
            if let Some(prev) = saved_min_dt {
                c.min_timestep_limit = prev;
            }
            if let Some(prev) = saved_other_wind {
                c.use_other_wind = prev;
            }
        },
    );
    match part1_res {
        Ok(part1) => Ok(StarAttemptPart1 {
            part1,
            saved_age_limits,
            saved_other_wind,
            op_split,
        }),
        Err(e) => {
            star.with_internal_controls_diff(
                "binary_star_attempt:begin_single_star_attempt:err_restore",
                "binary/private/run_binary_support.f90:456-503",
                |c| {
                    (
                        c.max_age,
                        c.max_age_in_seconds,
                        c.ts_stop.max_age_in_days,
                    ) = saved_age_limits;
                },
            );
            Err(e)
        }
    }
}

/// Runs `star_evolve_step_part1` with binary-coupled [`StarWindExtrasAdapter`]
/// (`run_binary_support.f90:456-500`) so `extras.other_wind_msun_yr` applies during
/// `part1` whenever `star.controls.use_other_wind` is enabled.
pub(crate) fn begin_single_star_attempt_with_extras(
    star: &mut StarModel,
    dt_try: f64,
    first_try: bool,
    allow_remesh: bool,
    star_idx: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<StarAttemptPart1, StarError> {
    let mut adapter = StarWindExtrasAdapter {
        extras: RefCell::new(extras),
        star_idx,
        ignore_rlof,
    };
    begin_single_star_attempt_core(
        star,
        dt_try,
        first_try,
        allow_remesh,
        &mut adapter,
        false,
    )
}

/// Outcome of [`finish_single_star_attempt_with_extras`]
/// (`binary/private/run_binary_support.f90:502-503`,
/// `star/private/evolve.f90:678-680`).
#[derive(Debug)]
pub(crate) enum StarAttemptFinishOutcome {
    Converged(Box<StarStepConverged>),
    Redo,
    Retry { cause: Option<Box<StarError>> },
}

fn finish_single_star_attempt_core(
    star: &mut StarModel,
    state: StarAttemptPart1,
    first_try: bool,
    extras: &mut dyn StarExtras,
) -> Result<StarAttemptFinishOutcome, StarError> {
    let masked_wind = if state.saved_other_wind.is_some() {
        Some(star.with_internal_controls_diff(
            "binary_star_attempt:finish_single_star_attempt:mask_wind",
            "binary/private/run_binary_support.f90:502-503",
            |c| std::mem::replace(&mut c.use_other_wind, false),
        ))
    } else {
        None
    };
    let res = star_evolve_step_part2(
        star,
        state.part1,
        first_try,
        state.op_split,
        true,
        extras,
    );
    let saved_age_limits = state.saved_age_limits;
    star.with_internal_controls_diff(
        "binary_star_attempt:finish_single_star_attempt:restore",
        "binary/private/run_binary_support.f90:502-503",
        |c| {
            if let Some(prev) = masked_wind {
                c.use_other_wind = prev;
            }
            (c.max_age, c.max_age_in_seconds, c.ts_stop.max_age_in_days) =
                saved_age_limits;
        },
    );
    // `star/private/evolve.f90:678-680`: `other_before_struct_burn_mix` or
    // `other_after_struct_burn_mix` returning `redo` sets
    // `star.aux.struct_burn_mix_redo` inside `do_struct_burn_mix` /
    // `finish_mdot_attempt`; carry it as `Redo` into the binary `step_loop`
    // (`binary/private/run_binary_support.f90:502-603`).
    let is_redo = std::mem::take(&mut star.aux.struct_burn_mix_redo);
    let out = res?;
    if is_redo {
        return Ok(StarAttemptFinishOutcome::Redo);
    }
    Ok(match out {
        StarStepAttemptOutcome::Converged(conv) => {
            StarAttemptFinishOutcome::Converged(Box::new(conv))
        }
        StarStepAttemptOutcome::Retry { cause, .. } => {
            StarAttemptFinishOutcome::Retry { cause }
        }
    })
}

/// Runs `star_evolve_step_part2` with binary-coupled [`StarWindExtrasAdapter`]
/// and restores deferred star limits (`run_binary_support.f90:503`).
pub(crate) fn finish_single_star_attempt_with_extras(
    star: &mut StarModel,
    state: StarAttemptPart1,
    first_try: bool,
    star_idx: usize,
    ignore_rlof: bool,
    extras: &mut dyn BinaryExtras,
) -> Result<StarAttemptFinishOutcome, StarError> {
    let mut adapter = StarWindExtrasAdapter {
        extras: RefCell::new(extras),
        star_idx,
        ignore_rlof,
    };
    finish_single_star_attempt_core(star, state, first_try, &mut adapter)
}
