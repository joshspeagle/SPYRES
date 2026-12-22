// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled `BinarySystem::step` / `BinarySystem::try_step` explicit and
//! implicit RLOF trial loop (`binary/private/run_binary_support.f90:385-660`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_star::state::star_utils::set_rho_to_dm_div_dv_for_new_step;
use spyres_star::{remesh_star_before_step, StarError};

use crate::physics::mdot_implicit::{
    ImplicitMdotSolver, ImplicitObjective, ImplicitStepAction,
    RloIterReportContext,
};
use crate::step::extras::{
    BinaryExtras, BinaryExtrasAction, DefaultBinaryExtras,
};
use crate::step::retry_timestep::StarTimestepsResult;
use crate::step::timestep::B_TLIM_COMP;
use crate::step::trial::{
    combine_worst_result, SavedAccretorTrial, SingleTrialOutcome, StepGenSnaps,
    TrialDecision,
};
use crate::system::rlof::blend_explicit_mdot;
use crate::system::star_attempt::sync_vars_for_new_step_star;
use crate::system::system::{BinaryCompanion, BinarySystem};

fn is_binary_trial_retriable(err: &StarError) -> bool {
    err.is_retriable()
}

fn emit_outer_retry_trace(
    sys: &BinarySystem,
    outer_retry: usize,
    dt_try: f64,
    implicit_mode: bool,
) {
    let mut jl =
        spyres_star::io::step_trace::JsonLine::new("binary_outer_retry");
    jl.field_usize("model", sys.model_number + 1);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_f64("dt_try", dt_try);
    jl.field_bool("implicit", implicit_mode);
    jl.field_usize("donor_i", sys.donor_i);
    jl.field_f64("mtransfer", sys.mtransfer_rate);
    jl.field_f64("gap_d", sys.rl_relative_gap[0]);
    jl.field_f64("gap_a", sys.rl_relative_gap[1]);
    jl.emit();
}

fn emit_dt_cut_trace(
    model: usize,
    outer_retry: usize,
    try_idx: usize,
    dt_try: f64,
    next_dt: f64,
) {
    let mut jl = spyres_star::io::step_trace::JsonLine::new("binary_dt_cut");
    jl.field_usize("model", model);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_usize("try_idx", try_idx);
    jl.field_f64("dt_try", dt_try);
    jl.field_f64("dt_next", next_dt);
    jl.emit();
}

#[allow(clippy::too_many_arguments)]
fn emit_implicit_trial_trace(
    model: usize,
    outer_retry: usize,
    try_idx: usize,
    trial_mdot: f64,
    dt_used: Option<f64>,
    m_exp: Option<f64>,
    outcome: &str,
    detail: Option<&str>,
) {
    let mut jl =
        spyres_star::io::step_trace::JsonLine::new("binary_implicit_trial");
    jl.field_usize("model", model);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_usize("try_idx", try_idx);
    jl.field_f64("trial_mdot", trial_mdot);
    if let Some(dt) = dt_used {
        jl.field_f64("dt_used", dt);
    }
    if let Some(me) = m_exp {
        jl.field_f64("m_exp", me);
    }
    jl.field_str("outcome", outcome);
    if let Some(det) = detail {
        jl.field_str("detail", det);
    }
    jl.emit();
}

fn emit_hard_limit_retry_trace(
    model: usize,
    outer_retry: usize,
    dt_used: f64,
    next_dt: f64,
    dmdot_hard: bool,
) {
    let mut jl =
        spyres_star::io::step_trace::JsonLine::new("binary_hard_limit_retry");
    jl.field_usize("model", model);
    jl.field_usize("outer_retry", outer_retry);
    jl.field_f64("dt_used", dt_used);
    jl.field_f64("dt_next", next_dt);
    jl.field_bool("dmdot_hard", dmdot_hard);
    jl.emit();
}

/// Outcome of one [`BinarySystem::try_step_with_extras_outcome`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinaryStepOutcome {
    /// Step completed through the step solver and `finish_accepted_step`.
    Completed {
        /// Suggested next timestep (s).
        next_dt: f64,
        /// Timestep limit code (`B_TLIM_*`).
        limit_reason: i32,
    },
    /// `extras_binary_start_step` returned a non-`KeepGoing` result, exiting
    /// `evolve_loop` directly (`binary/private/run_binary_support.f90:401`).
    StartStepExit {
        /// Current step trial timestep (s).
        next_dt: f64,
        /// Current timestep limit code (`B_TLIM_*`).
        limit_reason: i32,
    },
}

impl BinaryStepOutcome {
    /// Extracts `(next_dt, limit_reason)`.
    #[must_use]
    pub const fn next_dt_and_reason(self) -> (f64, i32) {
        match self {
            Self::Completed {
                next_dt,
                limit_reason,
            }
            | Self::StartStepExit {
                next_dt,
                limit_reason,
            } => (next_dt, limit_reason),
        }
    }
}

impl BinarySystem {
    /// Advances the coupled binary system by one timestep `dt` (s) using [`DefaultBinaryExtras`].
    pub fn step(&mut self, dt: f64) -> (f64, i32) {
        self.step_with_extras(dt, &mut DefaultBinaryExtras)
    }

    /// Advances the coupled binary system by one timestep `dt` (s) with custom [`BinaryExtras`].
    pub fn step_with_extras(
        &mut self,
        dt: f64,
        extras: &mut dyn BinaryExtras,
    ) -> (f64, i32) {
        self.try_step_with_extras(dt, extras)
            .unwrap_or((0.5 * f_max_mesa(dt, 1.0), B_TLIM_COMP))
    }

    /// Advances the coupled binary system by one timestep `dt` (s) using [`DefaultBinaryExtras`],
    /// returning `(next_dt_sec, limit_reason)` or [`StarError`] on unrecoverable solver failure.
    pub fn try_step(&mut self, dt: f64) -> Result<(f64, i32), StarError> {
        self.try_step_with_extras(dt, &mut DefaultBinaryExtras)
    }

    fn run_binary_start_step(
        &mut self,
        extras: &mut dyn BinaryExtras,
        dt_try: f64,
    ) -> Result<Option<BinaryStepOutcome>, StarError> {
        // `binary/private/run_binary_support.f90:396-401`: run at the top of
        // `step_loop` before `set_donor_star` and `set_star_timesteps`.
        match extras.start_step(self) {
            Ok(BinaryExtrasAction::KeepGoing) => Ok(None),
            Ok(BinaryExtrasAction::Terminate(reason)) => {
                self.last_termination_reason = Some(reason);
                Ok(Some(BinaryStepOutcome::StartStepExit {
                    next_dt: dt_try,
                    limit_reason: self.dt_why_reason,
                }))
            }
            Ok(BinaryExtrasAction::Redo | BinaryExtrasAction::Retry) => {
                // `run_binary_support.f90:401`: `if (result /= keep_going) exit evolve_loop`
                // exits without setting a termination code.
                Ok(Some(BinaryStepOutcome::StartStepExit {
                    next_dt: dt_try,
                    limit_reason: self.dt_why_reason,
                }))
            }
            Ok(BinaryExtrasAction::Error(msg)) => {
                // `run_binary_support.f90:397-400`: prints and returns with
                // no snapshot restore.
                println!(" error in extras_binary_start_step");
                Err(StarError::ConvergenceFailure(msg))
            }
            Err(err) => {
                println!(" error in extras_binary_start_step");
                Err(err)
            }
        }
    }

    /// Advances the coupled binary system by one timestep `dt` (s) with custom [`BinaryExtras`],
    /// returning `(next_dt_sec, limit_reason)` or [`StarError`] on unrecoverable solver failure.
    pub fn try_step_with_extras(
        &mut self,
        dt: f64,
        extras: &mut dyn BinaryExtras,
    ) -> Result<(f64, i32), StarError> {
        self.try_step_with_extras_outcome(dt, extras)
            .map(BinaryStepOutcome::next_dt_and_reason)
    }

    /// Advances the coupled binary system by one timestep `dt` (s) with custom
    /// [`BinaryExtras`], distinguishing normal step completion from an early
    /// `evolve_loop` exit triggered by `extras_binary_start_step`.
    pub fn try_step_with_extras_outcome(
        &mut self,
        dt: f64,
        extras: &mut dyn BinaryExtras,
    ) -> Result<BinaryStepOutcome, StarError> {
        if let Some(handle) = extras.other_tides_handle() {
            self.other_tides = handle;
        }
        let mt_alpha = self.mass_transfer_alpha;
        self.sync_internal_binary_control_f64(
            "binary_driver:mass_transfer_alpha:sync",
            "binary/private/binary_evolve.f90",
            "mass_transfer_alpha",
            mt_alpha,
            |c| c.mass_transfer_alpha,
            |c, v| c.mass_transfer_alpha = v,
        );
        let mt_beta = self.mass_transfer_beta;
        self.sync_internal_binary_control_f64(
            "binary_driver:mass_transfer_beta:sync",
            "binary/private/binary_evolve.f90",
            "mass_transfer_beta",
            mt_beta,
            |c| c.mass_transfer_beta,
            |c, v| c.mass_transfer_beta = v,
        );
        let mt_delta = self.mass_transfer_delta;
        self.sync_internal_binary_control_f64(
            "binary_driver:mass_transfer_delta:sync",
            "binary/private/binary_evolve.f90",
            "mass_transfer_delta",
            mt_delta,
            |c| c.mass_transfer_delta,
            |c, v| c.mass_transfer_delta = v,
        );
        let mt_gamma = self.mass_transfer_gamma;
        self.sync_internal_binary_control_f64(
            "binary_driver:mass_transfer_gamma:sync",
            "binary/private/binary_evolve.f90",
            "mass_transfer_gamma",
            mt_gamma,
            |c| c.mass_transfer_gamma,
            |c, v| c.mass_transfer_gamma = v,
        );
        if !self.use_implicit_rlof && self.controls.max_tries_to_achieve > 0 {
            self.sync_internal_binary_control_i64(
                "binary_driver:max_tries_to_achieve:sync",
                "binary/private/binary_evolve.f90",
                "max_tries_to_achieve",
                0,
                |c| c.max_tries_to_achieve,
                |c, v| c.max_tries_to_achieve = v,
            );
        }
        self.last_termination_reason = None;
        self.donor_started_implicit_wind = false;
        // `run_binary_support.f90:389-392`.
        if self.ce_flag && !self.ce.ce_init {
            self.run_ce_init(false, extras)?;
            println!(" CE flag is on!!");
        }
        self.have_to_reduce_timestep_due_to_j = false;
        self.maybe_switch_donor_at_step_start()?;

        self.donor.step_retry_cnt = 0;
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            s2.step_retry_cnt = 0;
        }
        let mut star_target_mods = [0_usize; 2];
        let d_idx_init = (self.donor_i - 1).min(1);
        star_target_mods[d_idx_init] = self.donor.model_number + 1;
        if let BinaryCompanion::Star(ref s2) = self.companion {
            star_target_mods[1 - d_idx_init] = s2.model_number + 1;
        }
        let pre_step_snap = self.capture_snapshot();
        // `i64::MIN` is the identity of the `max` merge below.
        let mut retry_holds = [(i64::MIN, i64::MIN); 2];
        let s2_min = match &self.companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => s2.controls.min_timestep_limit,
        };
        let dt_floor = f_max_mesa(
            f_max_mesa(self.donor.controls.min_timestep_limit, s2_min),
            0.0,
        );
        let retry_factor_base =
            self.donor.controls.ts_stop.timestep_factor_for_retries;
        if !(retry_factor_base.is_finite()
            && retry_factor_base > 0.0
            && retry_factor_base < 1.0)
        {
            return Err(StarError::InvalidInput(format!(
                "timestep_factor_for_retries must be in (0, 1), got {retry_factor_base}"
            )));
        }

        let check_cut_dt =
            |dt_cut: f64, cur_dt: f64| -> Result<f64, StarError> {
                if !dt_cut.is_finite() || dt_cut <= 0.0 {
                    return Err(StarError::ConvergenceFailure(format!(
                        "CutDt produced non-positive dt ({dt_cut:.3e} s)"
                    )));
                }
                if dt_floor > 0.0 && dt_cut < dt_floor {
                    return Err(StarError::ConvergenceFailure(format!(
                    "CutDt hit dt_floor ({dt_cut:.3e} s < {dt_floor:.3e} s)"
                )));
                }
                let next_dt = f_max_mesa(dt_cut, dt_floor);
                if next_dt >= 0.999_999 * cur_dt {
                    return Err(StarError::ConvergenceFailure(format!(
                    "CutDt stalled at dt ({next_dt:.3e} s >= {cur_dt:.3e} s)"
                )));
                }
                Ok(next_dt)
            };

        let mut dt_try = f_min_mesa(dt, self.max_timestep_sec);
        if dt_try <= 0.0 || (dt_floor > 0.0 && dt_try < dt_floor) {
            return Err(StarError::ConvergenceFailure(format!(
                "initial binary dt ({dt_try:.3e} s) is non-positive or below min_timestep_limit ({dt_floor:.3e} s)"
            )));
        }

        let implicit_mode = !self.ignore_rlof_flag
            && self.controls.max_tries_to_achieve > 0
            && self.controls.implicit_scheme_tolerance > 0.0;
        let max_tries =
            usize::try_from(self.controls.max_tries_to_achieve).unwrap_or(0);
        let target_model = pre_step_snap.model_number + 1;
        // Capture per-star pre-step `doing_first_model_of_run` in `[star_1, star_2]`
        // order before `finish_single_star_attempt` clears each star's flag
        // (`star/private/evolve.f90:2366`, `run_binary_support.f90:523-535`).
        let star_was_first_model = [
            self.star_ref(1).is_some_and(|s| s.doing_first_model_of_run),
            self.star_ref(2).is_some_and(|s| s.doing_first_model_of_run),
        ];
        let tracing = spyres_star::io::step_trace::enabled(target_model);
        let mut outer_retry = 0_usize;
        let mut first_try = true;
        let mut redo_cnts = [0_usize; 2];
        let mut latched_reports = self.latched_report_flags_for_new_step();
        // Upstream star (1 or 2) that the driver's local `s` pointer
        // designates (#842). The implicit-wind accretor skip reads
        // `s% was_in_implicit_wind_limit` through it
        // (`run_binary_support.f90:444, 598`), and only `star_ptr` moves it:
        // the `before_step_loop` loop leaves it on the last star (`:365-373`),
        // the check-model loop moves it while `result == keep_going`
        // (`:522-535`), and the timestep loop leaves it on the last star
        // (`:546-558`). Redos and retries stay inside `step_loop`, so it
        // carries over between tries.
        let mut stale_s_star = self.star_loop_last_star();
        // Upstream remeshes once per step in `prepare_for_new_step`
        // (`star/private/evolve.f90:1882-1889`) before `new_generation`
        // stores the old model (`evolve.f90:1895`), and a retry or redo
        // restores that stored model with `set_current_to_old`
        // (`evolve.f90:401`). A retry therefore starts from the remeshed
        // model, never from the mesh of the previous step, unless
        // `restore_mesh_on_retry` is enabled (`evolve.f90:2192-2209`).
        let mut post_mesh_snap: Option<
            crate::system::snapshot::BinaryStepSnapshot,
        > = None;
        // `prepare_for_new_step` stores `prev_mesh_xh` right after the
        // `rho = dm/dV` reset and before the remesh (`evolve.f90:1854-1872`),
        // and `restore_mesh_on_retry` restores that model
        // (`evolve.f90:2192-2209`), so it carries the reset density.
        let mut pre_mesh_snap: Option<
            crate::system::snapshot::BinaryStepSnapshot,
        > = None;
        let restore_pre_mesh =
            (self.donor.controls.mix_wind.restore_mesh_on_retry
                && !self.donor.controls.rsp_flag)
                || matches!(
                    &self.companion,
                    BinaryCompanion::Star(s2)
                        if s2.controls.mix_wind.restore_mesh_on_retry
                            && !s2.controls.rsp_flag
                );
        loop {
            if outer_retry > 0 {
                // The restore of `restore_snapshot`: the run tallies,
                // `why_Tlim` and `have_mlt_vc` survive (#342).
                use crate::system::snapshot::restore_keeping_run_tallies;

                let post_snap =
                    post_mesh_snap.as_ref().unwrap_or(&pre_step_snap);
                let has_comp_star =
                    matches!(self.companion, BinaryCompanion::Star(_));
                let swapped =
                    self.donor_i != post_snap.donor_i && has_comp_star;
                let (donor_slot_star, comp_slot_star): (
                    &spyres_star::StarModel,
                    Option<&spyres_star::StarModel>,
                ) = match (&self.donor, &self.companion) {
                    (d, BinaryCompanion::Star(s2)) if swapped => (s2, Some(d)),
                    (d, BinaryCompanion::Star(s2)) => (d, Some(s2)),
                    (d, BinaryCompanion::PointMass { .. }) => (d, None),
                };
                let donor_restore_mesh =
                    donor_slot_star.controls.mix_wind.restore_mesh_on_retry
                        && !donor_slot_star.controls.rsp_flag;
                let comp_restore_mesh = comp_slot_star.is_some_and(|s2| {
                    s2.controls.mix_wind.restore_mesh_on_retry
                        && !s2.controls.rsp_flag
                });
                let donor_changed = donor_restore_mesh
                    && donor_slot_star.prev_mesh_species_or_nvar_hydro_changed();
                let comp_changed = comp_restore_mesh
                    && comp_slot_star.is_some_and(|s2| {
                        s2.prev_mesh_species_or_nvar_hydro_changed()
                    });
                let donor_wants_pre = donor_restore_mesh && !donor_changed;
                let comp_wants_pre = comp_restore_mesh && !comp_changed;
                let saved_donor_changed = donor_changed.then(|| {
                    spyres_star::PrimaryStateBuffer::from_model(donor_slot_star)
                });
                let saved_comp_changed = if comp_changed {
                    comp_slot_star
                        .map(spyres_star::PrimaryStateBuffer::from_model)
                } else {
                    None
                };

                let uniform_pre = !donor_changed
                    && !comp_changed
                    && donor_wants_pre
                    && (!has_comp_star || comp_wants_pre);
                let snap = if uniform_pre {
                    pre_mesh_snap.as_ref().unwrap_or(post_snap)
                } else {
                    post_snap
                };
                self.restore_snapshot(snap)?;
                // `binary/private/run_binary_support.f90:614`,
                // `binary/private/binary_evolve.f90:585, 638-640`:
                // `binary_prepare_to_retry` restores `ixtra`/`xtra`/`lxtra`
                // from `*_old`.
                extras.set_binary_xtra(&self.xtra_old);

                let restore_pre_star =
                    |star: &mut spyres_star::StarModel,
                     pre_buf: Option<&spyres_star::PrimaryStateBuffer>|
                     -> Result<(), StarError> {
                        if let Some(buf) = pre_buf {
                            restore_keeping_run_tallies(buf, star)?;
                        }
                        // Each star's `prepare_to_retry` runs `normalize_dqs`
                        // on the restored `prev_mesh_dq`, and
                        // `set_current_to_old` sets `q`, `m`, `dm` and
                        // `dm_bar` from it (`evolve.f90:2191-2208`,
                        // `evolve_support.f90:192-201`;
                        // `binary/private/run_binary_support.f90:612`).
                        spyres_star::evolve::evolve::restore_prev_mesh_dq_on_retry(
                            star,
                        )?;
                        star.aux.need_to_setvars = true;
                        sync_vars_for_new_step_star(star, false)
                    };
                let restore_changed_star =
                    |star: &mut spyres_star::StarModel,
                     changed_buf: &spyres_star::PrimaryStateBuffer|
                     -> Result<(), StarError> {
                        let snap_scalars = (
                            star.model_number,
                            star.star_age,
                            star.time_sec,
                            star.aux.step_hist.was_in_implicit_wind_limit,
                            star.aux.step_hist.phase_of_evolution,
                        );
                        restore_keeping_run_tallies(changed_buf, star)?;
                        spyres_star::evolve::evolve::restore_from_old(star)?;
                        (
                            star.model_number,
                            star.star_age,
                            star.time_sec,
                            star.aux.step_hist.was_in_implicit_wind_limit,
                            star.aux.step_hist.phase_of_evolution,
                        ) = snap_scalars;
                        star.aux.need_to_setvars = true;
                        sync_vars_for_new_step_star(star, false)
                    };

                if let Some(buf) = saved_donor_changed.as_ref() {
                    restore_changed_star(&mut self.donor, buf)?;
                } else if donor_wants_pre {
                    let pre_buf = if uniform_pre {
                        None
                    } else {
                        pre_mesh_snap.as_ref().map(|s| &s.donor_state)
                    };
                    restore_pre_star(&mut self.donor, pre_buf)?;
                }
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    if let Some(buf) = saved_comp_changed.as_ref() {
                        restore_changed_star(s2, buf)?;
                    } else if comp_wants_pre {
                        let pre_buf = if uniform_pre {
                            None
                        } else {
                            pre_mesh_snap
                                .as_ref()
                                .and_then(|s| s.companion_state.as_ref())
                        };
                        restore_pre_star(s2, pre_buf)?;
                    }
                }
                if saved_donor_changed.is_some()
                    || saved_comp_changed.is_some()
                    || (!uniform_pre && (donor_wants_pre || comp_wants_pre))
                {
                    self.refresh_tidal_deformation_hooks(false)?;
                }
                self.apply_retry_holds(&retry_holds);
                self.apply_latched_report_flags(&latched_reports);
                // `evolve.f90:1939, 2176-2277`: `redo_cnt` persists across
                // retries in a step.
                self.donor.dt = dt_try;
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    s2.dt = dt_try;
                }
                if let Some(out) = self.run_binary_start_step(extras, dt_try)? {
                    return Ok(out);
                }
                // `run_binary_support.f90:409-410`.
                let _ = self.set_donor_star(None)?;
                self.set_star_timesteps();
                dt_try = self.donor.dt;
                if !(dt_try.is_finite() && dt_try > 0.0) {
                    self.restore_snapshot(&pre_step_snap)?;
                    self.apply_retry_holds(&retry_holds);
                    return Err(StarError::Terminated {
                        model_number: target_model,
                        reason: String::from("dt_is_zero"),
                    });
                }
            } else {
                if let Some(out) = self.run_binary_start_step(extras, dt_try)? {
                    return Ok(out);
                }
                // `run_binary_support.f90:410`: call at top of initial try.
                self.set_star_timesteps();
            }
            if tracing {
                emit_outer_retry_trace(
                    self,
                    outer_retry,
                    dt_try,
                    implicit_mode,
                );
            }

            // Remesh once per step, before either branch (see `post_mesh_snap`).
            if outer_retry == 0 && redo_cnts[0] == 0 {
                // `evolve.f90:319, 1854-1857`: mark `need_to_setvars` at step
                // start and reset `rho = dm/dV` before the remesh.
                self.donor.aux.need_to_setvars = true;
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    s2.aux.need_to_setvars = true;
                }
                // `set_qs`, `set_m_and_dm`, `set_dm_bar` and the rotation
                // block of `do_step_part1` (`star/private/evolve.f90:335-353`)
                // precede `prepare_for_new_step` in each star's
                // `star_evolve_step_part1` call
                // (`binary/private/run_binary_support.f90:455-456`);
                // `star_evolve_step_part1` skips them on this first try and
                // runs them on every later one.
                let rotation =
                    spyres_star::evolve::evolve::do_step_part1_set_qs_m_and_dm(
                        &mut self.donor,
                    )
                    .and_then(|()| {
                        spyres_star::evolve::evolve::do_step_part1_rotation(
                            &mut self.donor,
                        )
                    })
                .and_then(|()| match self.companion {
                    BinaryCompanion::Star(ref mut s2) => {
                        spyres_star::evolve::evolve::do_step_part1_set_qs_m_and_dm(
                            s2,
                        )
                        .and_then(|()| {
                            spyres_star::evolve::evolve::do_step_part1_rotation(
                                s2,
                            )
                        })
                    }
                    BinaryCompanion::PointMass { .. } => Ok(()),
                });
                if let Err(e) = rotation {
                    self.restore_snapshot(&pre_step_snap)?;
                    return Err(e);
                }
                let reset = set_rho_to_dm_div_dv_for_new_step(&mut self.donor)
                    .and_then(|()| match self.companion {
                        BinaryCompanion::Star(ref mut s2) => {
                            set_rho_to_dm_div_dv_for_new_step(s2)
                        }
                        BinaryCompanion::PointMass { .. } => Ok(()),
                    });
                if let Err(e) = reset {
                    self.restore_snapshot(&pre_step_snap)?;
                    return Err(e);
                }
                // Store mesh info for the ST time smoothing
                // (`star/private/evolve.f90:1859-1879`).
                if !self.donor.controls.rsp_flag {
                    spyres_star::rotation::mix_info::store_prev_mesh_st_info(
                        &mut self.donor,
                    );
                    self.donor
                        .set_prev_mesh_species_or_nvar_hydro_changed(false);
                }
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    if !s2.controls.rsp_flag {
                        spyres_star::rotation::mix_info::store_prev_mesh_st_info(
                            s2,
                        );
                        s2.set_prev_mesh_species_or_nvar_hydro_changed(false);
                    }
                }
                if restore_pre_mesh {
                    pre_mesh_snap = Some(self.capture_snapshot());
                }
                self.refresh_tidal_deformation_hooks(false)?;
                let donor_dt_prev = self.donor.dt;
                if self.donor.controls.mesh_delta_coeff > 0.0 {
                    self.donor.aux.okay_to_set_mlt_vc = false;
                    let remesh_res =
                        remesh_star_before_step(&mut self.donor, donor_dt_prev);
                    if let Err(e) = remesh_res {
                        self.donor.aux.okay_to_set_mlt_vc = true;
                        return Err(e);
                    }
                }
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    let s2_dt_prev = s2.dt;
                    if s2.controls.mesh_delta_coeff > 0.0 {
                        s2.aux.okay_to_set_mlt_vc = false;
                        let remesh_res =
                            remesh_star_before_step(s2, s2_dt_prev);
                        if let Err(e) = remesh_res {
                            s2.aux.okay_to_set_mlt_vc = true;
                            return Err(e);
                        }
                    }
                }
                self.refresh_tidal_deformation_hooks(false)?;
                // `star/private/evolve.f90:1891`: set derived variables once
                // post-remesh before capturing `post_mesh_snap`, so
                // `prepare_coupled_mdots`, `try_idx >= 2`, and retries match
                // upstream's post-`set_vars` state (`#140`, `#160`).
                sync_vars_for_new_step_star(&mut self.donor, true)?;
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    sync_vars_for_new_step_star(s2, true)?;
                }
                post_mesh_snap = Some(self.capture_snapshot());
            }
            if !implicit_mode {
                let mut redo_idx = 0_usize;
                let mut explicit_trial_mdot = if self.ignore_rlof_flag {
                    0.0
                } else {
                    self.mtransfer_rate
                };
                loop {
                    if redo_idx > 0 {
                        // `run_binary_support.f90:396-410`.
                        self.donor.dt = dt_try;
                        if let BinaryCompanion::Star(ref mut s2) =
                            self.companion
                        {
                            s2.dt = dt_try;
                        }
                        if let Some(out) =
                            self.run_binary_start_step(extras, dt_try)?
                        {
                            return Ok(out);
                        }
                        let _ = self.set_donor_star(None)?;
                        self.set_star_timesteps();
                        dt_try = self.donor.dt;
                        explicit_trial_mdot = if self.ignore_rlof_flag {
                            0.0
                        } else {
                            self.mtransfer_rate
                        };
                    }
                    let attempt_first_try = first_try && redo_idx == 0;
                    let empty_saved_acc = [None, None];
                    let gen_snaps = if attempt_first_try {
                        Some(StepGenSnaps {
                            pre_mesh: pre_mesh_snap.as_mut(),
                            post_mesh: post_mesh_snap.as_mut(),
                            trial: None,
                        })
                    } else {
                        None
                    };
                    let (
                        mut decision,
                        dt_used,
                        ts_ctrl,
                        donor_conv,
                        acc_conv,
                        star_redo_req,
                    ) = match self.run_single_trial(
                        explicit_trial_mdot,
                        dt_try,
                        attempt_first_try,
                        false,
                        stale_s_star,
                        false,
                        extras,
                        &empty_saved_acc,
                        gen_snaps,
                    ) {
                        Ok(SingleTrialOutcome::Completed {
                            dt_used,
                            ts_ctrl,
                            donor_conv,
                            acc_conv,
                            ..
                        }) => {
                            let mut rlo_failed = false;
                            self.mtransfer_rate = if self.ignore_rlof_flag {
                                0.0
                            } else if let Some(m_exp) =
                                self.explicit_rlo_mdot_for_check(extras)?
                            {
                                blend_explicit_mdot(
                                    explicit_trial_mdot,
                                    m_exp,
                                    self.controls.cur_mdot_frac,
                                    self.controls.max_explicit_abs_mdot,
                                )
                            } else {
                                // `binary/private/binary_evolve.f90:424-436`:
                                // a failed rate returns `retry` before
                                // `b% mtransfer_rate` is written.
                                rlo_failed = true;
                                self.mtransfer_rate
                            };
                            if !rlo_failed {
                                self.adjust_irradiation()?;
                            }

                            let mut star_redo_req: Option<(f64, usize)> = None;
                            let check_model = if rlo_failed {
                                TrialDecision::Retry
                            } else {
                                let mut d = self
                                    .eval_binary_overflow_termination()
                                    .map_or(
                                        TrialDecision::KeepGoing,
                                        TrialDecision::Terminate,
                                    );
                                if self.begin_ce_at_max_implicit_abs_mdot() {
                                    d = TrialDecision::KeepGoing;
                                }
                                d
                            };
                            let decision = if check_model
                                == TrialDecision::KeepGoing
                            {
                                let (star_dec, star_dt, star_lim) = match self
                                    .eval_star_stopping_limits(
                                        star_was_first_model,
                                        &mut stale_s_star,
                                        &mut latched_reports,
                                    ) {
                                    Ok(v) => v,
                                    Err(e) => {
                                        self.restore_snapshot(&pre_step_snap)?;
                                        return Err(e);
                                    }
                                };
                                if let (Some(dt_new), Some(lim)) =
                                    (star_dt, star_lim)
                                {
                                    star_redo_req = Some((dt_new, lim));
                                }
                                star_dec
                            } else {
                                check_model
                            };
                            (
                                decision,
                                dt_used,
                                ts_ctrl,
                                Some(donor_conv),
                                acc_conv,
                                star_redo_req,
                            )
                        }
                        Ok(SingleTrialOutcome::StarPart2Redo {
                            dt_used,
                            ts_ctrl,
                            donor_conv,
                            acc_conv,
                            ..
                        }) => {
                            // `run_binary_support.f90:510-544`: on `redo` from
                            // `part2`, skip `binary_evolve_step`,
                            // `binary_check_model`, and `star_check_model`,
                            // while still running `extras_binary_check_model`
                            // and `binary_pick_next_timestep`.
                            (
                                TrialDecision::Redo,
                                dt_used,
                                ts_ctrl,
                                donor_conv.map(|b| *b),
                                acc_conv.map(|b| *b),
                                None,
                            )
                        }
                        Ok(SingleTrialOutcome::TerminateEarly {
                            reason,
                            donor_conv,
                            acc_conv,
                        }) => {
                            // `run_binary_support.f90:584, 654, 731-748`,
                            // `star/job/run_star_support.f90:781`.
                            self.generations = self.donor.generations;
                            self.last_termination_reason = Some(reason);
                            let out = self.finish_accepted_step(
                                pre_step_snap.mtransfer_rate,
                                extras,
                            )?;
                            self.finalize_terminated_star_steps(
                                donor_conv.as_deref(),
                                acc_conv.as_deref(),
                                outer_retry,
                            );
                            return Ok(BinaryStepOutcome::Completed {
                                next_dt: out.0,
                                limit_reason: out.1,
                            });
                        }
                        Ok(SingleTrialOutcome::CutDt(dt_cut)) => {
                            self.counters.num_dt_cuts += 1;
                            self.have_to_reduce_timestep_due_to_j = false;
                            let cut_dt = match check_cut_dt(dt_cut, dt_try) {
                                Ok(d) => d,
                                Err(e) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(e);
                                }
                            };
                            dt_try = self.prepare_outer_retry(
                                dt_try,
                                Some(cut_dt),
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            break;
                        }
                        Ok(SingleTrialOutcome::StarSolverRetry {
                            dt_used,
                            cause,
                        }) => {
                            dt_try = self.prepare_outer_retry(
                                dt_used,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                cause.map(|b| *b),
                            )?;
                            break;
                        }
                        Ok(SingleTrialOutcome::RetryStep(dt_used)) => {
                            self.counters.num_dt_cuts += 1;
                            dt_try = self.prepare_outer_retry(
                                dt_used,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            break;
                        }
                        Err(e) if is_binary_trial_retriable(&e) => {
                            dt_try = self.prepare_outer_retry(
                                dt_try,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                Some(e),
                            )?;
                            break;
                        }
                        Err(e) => {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                    };

                    let extras_decision = match extras.check_model(self) {
                        BinaryExtrasAction::KeepGoing => {
                            TrialDecision::KeepGoing
                        }
                        BinaryExtrasAction::Redo => TrialDecision::Redo,
                        BinaryExtrasAction::Retry => TrialDecision::Retry,
                        BinaryExtrasAction::Terminate(r) => {
                            TrialDecision::Terminate(r)
                        }
                        BinaryExtrasAction::Error(msg) => {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(StarError::ConvergenceFailure(msg));
                        }
                    };
                    decision = combine_worst_result(decision, extras_decision);

                    // `run_binary_support.f90:540-544`: the binary timestep
                    // runs first, on `keep_going` or `redo`, because
                    // `star_pick_next_timestep` needs it.
                    if matches!(
                        decision,
                        TrialDecision::KeepGoing | TrialDecision::Redo
                    ) {
                        match self.pick_binary_timestep(&ts_ctrl) {
                            Ok(d) => {
                                decision = combine_worst_result(decision, d);
                            }
                            Err(e) => {
                                self.restore_snapshot(&pre_step_snap)?;
                                return Err(e);
                            }
                        }
                    }
                    let mut dmdot_hard = false;
                    if decision == TrialDecision::KeepGoing {
                        if let Some(ref d_conv) = donor_conv {
                            // `run_binary_support.f90:546-558`.
                            stale_s_star = self.star_loop_last_star();
                            match self.pick_star_next_timesteps(
                                d_conv,
                                acc_conv.as_ref(),
                                outer_retry,
                            ) {
                                Ok(StarTimestepsResult::KeepGoing) => {}
                                Ok(StarTimestepsResult::Retry {
                                    is_dmdot_hard,
                                }) => {
                                    if is_dmdot_hard {
                                        dmdot_hard = true;
                                        self.counters.num_hard_limit_retries +=
                                            1;
                                    }
                                    decision = TrialDecision::Retry;
                                }
                                Err(e) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(e);
                                }
                            }
                        }
                    }

                    // `run_binary_support.f90:584`, reached only when the
                    // result is not `keep_going` (`:559-561` exits first).
                    if decision != TrialDecision::KeepGoing {
                        self.generations = self.donor.generations;
                    }
                    match decision {
                        TrialDecision::KeepGoing => {
                            let out = self.finish_accepted_step(
                                pre_step_snap.mtransfer_rate,
                                extras,
                            )?;
                            if self.last_termination_reason.is_some() {
                                // `binary/private/run_binary_support.f90:731-748`,
                                // `star/job/run_star_support.f90:781`:
                                // termination in `extras_binary_finish_step`
                                // or `CE_binary_finish_step` runs
                                // `terminate_normal_evolve_loop` ->
                                // `star_pick_next_timestep`.
                                self.finalize_terminated_star_steps(
                                    donor_conv.as_ref(),
                                    acc_conv.as_ref(),
                                    outer_retry,
                                );
                            }
                            return Ok(BinaryStepOutcome::Completed {
                                next_dt: out.0,
                                limit_reason: out.1,
                            });
                        }
                        TrialDecision::Terminate(reason) => {
                            self.finalize_terminated_star_steps(
                                donor_conv.as_ref(),
                                acc_conv.as_ref(),
                                outer_retry,
                            );
                            self.last_termination_reason = Some(reason);
                            let out = self.finish_accepted_step(
                                pre_step_snap.mtransfer_rate,
                                extras,
                            )?;
                            return Ok(BinaryStepOutcome::Completed {
                                next_dt: out.0,
                                limit_reason: out.1,
                            });
                        }
                        TrialDecision::Redo => {
                            if let Err(e) = self
                                .advance_redo_counters_and_check_limit(
                                    &mut redo_cnts,
                                    false,
                                    target_model,
                                )
                            {
                                self.restore_snapshot(&pre_step_snap)?;
                                return Err(e);
                            }
                            if let Some((dt_new, _)) = star_redo_req {
                                if !(dt_new.is_finite() && dt_new > 0.0) {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(StarError::Terminated {
                                        model_number: target_model,
                                        reason: String::from("dt_is_zero"),
                                    });
                                }
                                dt_try = dt_new;
                            }
                            first_try = false;
                            // `binary/private/run_binary_support.f90:585-603`,
                            // `binary/private/binary_evolve.f90:572-625`:
                            // explicit and implicit redo modes share
                            // `star_prepare_to_redo` (`:600` ->
                            // `star/private/evolve.f90:2171`,
                            // `evolve_support.f90:205-219`) followed by
                            // `binary_prepare_to_redo` (`:602`).
                            let redo_end = self.capture_redo_rotation_end();
                            self.restore_snapshot(
                                post_mesh_snap
                                    .as_ref()
                                    .unwrap_or(&pre_step_snap),
                            )?;
                            extras.set_binary_xtra(&self.xtra_old);
                            self.apply_redo_rotation(&redo_end, false)?;
                            self.apply_retry_holds(&retry_holds);
                            self.apply_latched_report_flags(&latched_reports);
                            redo_idx += 1;
                        }
                        TrialDecision::Retry => {
                            let prev_outer = outer_retry;
                            let next_dt = self.prepare_outer_retry(
                                dt_used,
                                None,
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            if tracing {
                                emit_hard_limit_retry_trace(
                                    target_model,
                                    prev_outer,
                                    dt_used,
                                    next_dt,
                                    dmdot_hard,
                                );
                            }
                            dt_try = next_dt;
                            break;
                        }
                    }
                }
                continue;
            }

            // Implicit RLOF branch (`run_binary_support.f90:417-652`).
            let mut trial_snap = self.capture_snapshot();
            let mut solver = ImplicitMdotSolver::from_controls(
                &self.controls,
                self.change_factor,
            )?;
            // `binary_mdot.f90:75, 237-241`: try 1 uses raw `mtransfer_rate`
            // without pre-clamping to `-max_implicit_abs_mdot`.
            let mut trial_mdot = self.mtransfer_rate;
            let mut last_star_trials: [Option<SavedAccretorTrial>; 2] =
                [None, None];
            let mut prev_redo_skipped_acc = false;

            // `binary_mdot.f90:76, 205`: `num_tries` increments on each call to
            // `check_implicit_rlo` and triggers `retry` only when
            // `num_tries > max_tries_to_achieve`, so convergence is evaluated
            // through try `max_tries + 1`. `part2` `struct_burn_mix_redo` skips
            // `check_implicit_rlo` and therefore re-enters `step_loop` without
            // advancing `rlo_num_tries`.
            let mut rlo_num_tries = 0_usize;
            let mut loop_pass = 0_usize;
            loop {
                if loop_pass > 0 {
                    if let Some(out) =
                        self.run_binary_start_step(extras, dt_try)?
                    {
                        return Ok(out);
                    }
                    // `run_binary_support.f90:409`: `set_donor_star` runs at
                    // the top of every try (handling `keep_donor_fixed`,
                    // `"roche_lobe"`, `mtransfer_rate > 0`, and `"contact"` in
                    // exact upstream order, `#839`).
                    if self.set_donor_star(Some(&mut solver))? {
                        self.capture_snapshot_into(&mut trial_snap);
                        trial_mdot = self.mtransfer_rate;
                    }
                    self.donor.dt = dt_try;
                    if !std::mem::take(&mut prev_redo_skipped_acc) {
                        if let BinaryCompanion::Star(ref mut s2) =
                            self.companion
                        {
                            s2.dt = dt_try;
                        }
                    }
                    // `run_binary_support.f90:410`: call at top of every try.
                    self.set_star_timesteps();
                    dt_try = self.donor.dt;
                }
                // `run_binary_support.f90:421-424`: preserve rotational implicit
                // wind state and double `change_factor` before `:444` reads it
                // (`#850` item 2).
                // Skipped during a common envelope (`:417`).
                if !self.ce_flag && self.donor_started_implicit_wind {
                    self.donor.aux.step_hist.was_in_implicit_wind_limit = true;
                    self.change_factor = 2.0 * self.controls.max_change_factor;
                }
                // `run_binary_support.f90:444`: read skip flag after `:421-424`
                // without exempting star-check redos (`#850` items 2 & 3).
                let skip_acc_part1 = self.point_mass_i == 0
                    && rlo_num_tries > 0
                    && last_star_trials[2 - self.donor_i].is_some()
                    && self.star_was_in_implicit_wind_limit(stale_s_star);
                self.counters.num_implicit_trials += 1;
                let attempt_first_try = first_try && loop_pass == 0;
                let gen_snaps = if attempt_first_try {
                    Some(StepGenSnaps {
                        pre_mesh: pre_mesh_snap.as_mut(),
                        post_mesh: post_mesh_snap.as_mut(),
                        trial: Some(&mut trial_snap),
                    })
                } else {
                    None
                };
                let (
                    mut decision,
                    dt_used,
                    ts_ctrl,
                    donor_conv,
                    acc_conv,
                    star_redo_req,
                ) = match self.run_single_trial(
                    trial_mdot,
                    dt_try,
                    attempt_first_try,
                    rlo_num_tries > 0,
                    stale_s_star,
                    skip_acc_part1,
                    extras,
                    &last_star_trials,
                    gen_snaps,
                ) {
                    Ok(SingleTrialOutcome::Completed {
                        dt_used,
                        ts_ctrl,
                        donor_conv,
                        acc_conv,
                        saved_acc,
                    }) => {
                        if loop_pass > 0 && dt_used < 0.999_999 * dt_try {
                            self.counters.num_dt_cuts += 1;
                            let cut_dt = match check_cut_dt(dt_used, dt_try) {
                                Ok(d) => d,
                                Err(e) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(e);
                                }
                            };
                            dt_try = self.prepare_outer_retry(
                                dt_try,
                                Some(cut_dt),
                                retry_factor_base,
                                dt_floor,
                                &mut outer_retry,
                                &mut first_try,
                                &mut retry_holds,
                                star_target_mods,
                                target_model,
                                &pre_step_snap,
                                None,
                            )?;
                            break;
                        }
                        if let Some(saved) = saved_acc {
                            last_star_trials[2 - self.donor_i] = Some(saved);
                        }
                        if loop_pass == 0 && dt_used != dt_try {
                            dt_try = dt_used;
                        }
                        rlo_num_tries += 1;

                        let (m_d, m_a) =
                            (self.donor.mstar, self.accretor_mass_g());
                        let mut m_exp = 0.0;
                        let mut hook_decision: Option<TrialDecision> = None;
                        let act = if self.controls.use_other_check_implicit_rlo
                        {
                            // `binary/private/binary_evolve.f90:413-417, 448`: the
                            // hook's `new_mdot` becomes `b% mtransfer_rate` whatever
                            // the result.
                            let (res, new_mdot) =
                                extras.other_check_implicit_rlo(self)?;
                            match res {
                                BinaryExtrasAction::KeepGoing => {
                                    ImplicitStepAction::Converged(new_mdot)
                                }
                                BinaryExtrasAction::Redo => {
                                    ImplicitStepAction::TryNextMdot(new_mdot)
                                }
                                BinaryExtrasAction::Retry => {
                                    self.mtransfer_rate = new_mdot;
                                    ImplicitStepAction::ExceededMaxTries
                                }
                                BinaryExtrasAction::Terminate(r) => {
                                    self.mtransfer_rate = new_mdot;
                                    hook_decision =
                                        Some(TrialDecision::Terminate(r));
                                    ImplicitStepAction::ExceededMaxTries
                                }
                                BinaryExtrasAction::Error(msg) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(StarError::ConvergenceFailure(
                                        msg,
                                    ));
                                }
                            }
                        } else if let Some(objective) =
                            self.implicit_objective(extras)?
                        {
                            if let ImplicitObjective::Explicit(v) = objective {
                                m_exp = v;
                            }
                            solver.change_factor = self.change_factor;
                            solver.set_implicit_functions(
                                self.implicit_function_lo_hi,
                            );
                            let act_res = solver.evaluate_trial_with_context(
                                &self.controls.mdot_scheme,
                                objective,
                                rlo_num_tries,
                                max_tries,
                                trial_mdot,
                                self.rl_relative_gap[0],
                                self.rl_relative_gap[1],
                                m_a / m_d,
                                RloIterReportContext {
                                    model_number: self.model_number,
                                    donor_i: self.donor_i,
                                    rl_gaps_by_star: self
                                        .rl_relative_gap_by_star(),
                                    point_mass_i: self.point_mass_i,
                                },
                            );
                            if solver.take_reset_solver_type_to_both() {
                                self.sync_internal_binary_control_string(
                                    "binary_mdot:solver_type:l347",
                                    "binary/private/binary_mdot.f90:347",
                                    "solver_type",
                                    String::from("both"),
                                    |c| &c.solver_type,
                                    |c, v| c.solver_type = v,
                                );
                            }
                            let act = act_res?;
                            self.change_factor = solver.change_factor;
                            self.implicit_function_lo_hi =
                                solver.implicit_functions();
                            act
                        } else {
                            // A failed hook returns `retry`
                            // (`binary/private/binary_mdot.f90:91-95, 150-168`).
                            ImplicitStepAction::ExceededMaxTries
                        };
                        let outcome_name = match &act {
                            ImplicitStepAction::Converged(_) => "converged",
                            ImplicitStepAction::Detached => "detached",
                            ImplicitStepAction::TryNextMdot(_) => {
                                "try_next_mdot"
                            }
                            ImplicitStepAction::ExceededMaxTries => {
                                "exceeded_max_tries"
                            }
                        };
                        if tracing {
                            emit_implicit_trial_trace(
                                target_model,
                                outer_retry,
                                rlo_num_tries,
                                trial_mdot,
                                Some(dt_used),
                                Some(m_exp),
                                outcome_name,
                                None,
                            );
                        }

                        let mut decision = match act {
                            _ if hook_decision.is_some() => hook_decision
                                .take()
                                .unwrap_or(TrialDecision::Retry),
                            ImplicitStepAction::Converged(m_conv) => {
                                self.mtransfer_rate = m_conv;
                                self.donor_started_implicit_wind = false;
                                TrialDecision::KeepGoing
                            }
                            ImplicitStepAction::Detached => {
                                self.mtransfer_rate = 0.0;
                                self.donor_started_implicit_wind = false;
                                TrialDecision::KeepGoing
                            }
                            ImplicitStepAction::TryNextMdot(next_m) => {
                                self.mtransfer_rate = next_m;
                                TrialDecision::Redo
                            }
                            ImplicitStepAction::ExceededMaxTries => {
                                TrialDecision::Retry
                            }
                        };
                        self.donor_started_implicit_wind |=
                            self.donor.aux.step_hist.was_in_implicit_wind_limit;
                        self.adjust_irradiation()?;

                        if let Some(reason) =
                            self.eval_binary_overflow_termination()
                        {
                            decision = combine_worst_result(
                                decision,
                                TrialDecision::Terminate(reason),
                            );
                        }
                        if self.begin_ce_at_max_implicit_abs_mdot() {
                            decision = TrialDecision::KeepGoing;
                        }
                        let mut star_redo_req: Option<(f64, usize)> = None;
                        if decision == TrialDecision::KeepGoing {
                            let (star_dec, star_dt, star_lim) = match self
                                .eval_star_stopping_limits(
                                    star_was_first_model,
                                    &mut stale_s_star,
                                    &mut latched_reports,
                                ) {
                                Ok(v) => v,
                                Err(e) => {
                                    self.restore_snapshot(&pre_step_snap)?;
                                    return Err(e);
                                }
                            };
                            if let (Some(dt_new), Some(lim)) =
                                (star_dt, star_lim)
                            {
                                star_redo_req = Some((dt_new, lim));
                            }
                            decision = combine_worst_result(decision, star_dec);
                        }
                        (
                            decision,
                            dt_used,
                            ts_ctrl,
                            Some(donor_conv),
                            acc_conv,
                            star_redo_req,
                        )
                    }
                    Ok(SingleTrialOutcome::StarPart2Redo {
                        dt_used,
                        ts_ctrl,
                        donor_conv,
                        acc_conv,
                        saved_acc,
                    }) => {
                        if let Some(saved) = saved_acc {
                            last_star_trials[2 - self.donor_i] = Some(saved);
                        }
                        if tracing {
                            emit_implicit_trial_trace(
                                target_model,
                                outer_retry,
                                loop_pass + 1,
                                trial_mdot,
                                Some(dt_used),
                                None,
                                "part2_redo",
                                None,
                            );
                        }
                        // `run_binary_support.f90:510-544`: on `redo` from
                        // `part2`, skip `binary_evolve_step`,
                        // `binary_check_model` (leaving `rlo_num_tries`
                        // unchanged), and `star_check_model`, while still
                        // running `extras_binary_check_model` and
                        // `binary_pick_next_timestep`.
                        (
                            TrialDecision::Redo,
                            dt_used,
                            ts_ctrl,
                            donor_conv.map(|b| *b),
                            acc_conv.map(|b| *b),
                            None,
                        )
                    }
                    Ok(SingleTrialOutcome::TerminateEarly {
                        reason,
                        donor_conv,
                        acc_conv,
                    }) => {
                        // `run_binary_support.f90:584, 654, 731-748`,
                        // `star/job/run_star_support.f90:781`.
                        self.generations = self.donor.generations;
                        self.last_termination_reason = Some(reason);
                        let out = self.finish_accepted_step(
                            pre_step_snap.mtransfer_rate,
                            extras,
                        )?;
                        self.finalize_terminated_star_steps(
                            donor_conv.as_deref(),
                            acc_conv.as_deref(),
                            outer_retry,
                        );
                        return Ok(BinaryStepOutcome::Completed {
                            next_dt: out.0,
                            limit_reason: out.1,
                        });
                    }
                    Ok(SingleTrialOutcome::StarSolverRetry {
                        dt_used,
                        cause,
                    }) => {
                        if tracing {
                            emit_implicit_trial_trace(
                                target_model,
                                outer_retry,
                                loop_pass + 1,
                                trial_mdot,
                                Some(dt_used),
                                None,
                                "star_retry",
                                cause
                                    .as_deref()
                                    .map(ToString::to_string)
                                    .as_deref(),
                            );
                        }
                        dt_try = self.prepare_outer_retry(
                            dt_used,
                            None,
                            retry_factor_base,
                            dt_floor,
                            &mut outer_retry,
                            &mut first_try,
                            &mut retry_holds,
                            star_target_mods,
                            target_model,
                            &pre_step_snap,
                            cause.map(|b| *b),
                        )?;
                        break;
                    }
                    Ok(SingleTrialOutcome::RetryStep(dt_used)) => {
                        self.counters.num_dt_cuts += 1;
                        let prev_outer = outer_retry;
                        let next_dt = self.prepare_outer_retry(
                            dt_used,
                            None,
                            retry_factor_base,
                            dt_floor,
                            &mut outer_retry,
                            &mut first_try,
                            &mut retry_holds,
                            star_target_mods,
                            target_model,
                            &pre_step_snap,
                            None,
                        )?;
                        if tracing {
                            emit_dt_cut_trace(
                                target_model,
                                prev_outer,
                                loop_pass + 1,
                                dt_try,
                                next_dt,
                            );
                        }
                        dt_try = next_dt;
                        break;
                    }
                    Ok(SingleTrialOutcome::CutDt(dt_cut)) => {
                        self.counters.num_dt_cuts += 1;
                        self.have_to_reduce_timestep_due_to_j = false;
                        let prev_outer = outer_retry;
                        let cut_dt = match check_cut_dt(dt_cut, dt_try) {
                            Ok(d) => d,
                            Err(e) => {
                                self.restore_snapshot(&pre_step_snap)?;
                                return Err(e);
                            }
                        };
                        let next_dt = self.prepare_outer_retry(
                            dt_try,
                            Some(cut_dt),
                            retry_factor_base,
                            dt_floor,
                            &mut outer_retry,
                            &mut first_try,
                            &mut retry_holds,
                            star_target_mods,
                            target_model,
                            &pre_step_snap,
                            None,
                        )?;
                        if tracing {
                            emit_dt_cut_trace(
                                target_model,
                                prev_outer,
                                loop_pass + 1,
                                dt_try,
                                next_dt,
                            );
                        }
                        dt_try = next_dt;
                        break;
                    }
                    Err(e) => {
                        if tracing {
                            emit_implicit_trial_trace(
                                target_model,
                                outer_retry,
                                loop_pass + 1,
                                trial_mdot,
                                None,
                                None,
                                "error",
                                Some(&e.to_string()),
                            );
                        }
                        if !is_binary_trial_retriable(&e) {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                        dt_try = self.prepare_outer_retry(
                            dt_try,
                            None,
                            retry_factor_base,
                            dt_floor,
                            &mut outer_retry,
                            &mut first_try,
                            &mut retry_holds,
                            star_target_mods,
                            target_model,
                            &pre_step_snap,
                            Some(e),
                        )?;
                        break;
                    }
                };

                // `run_binary_support.f90:537-538`: `extras_binary_check_model`
                // runs on every trial inside `step_loop`.
                let extras_decision = match extras.check_model(self) {
                    BinaryExtrasAction::KeepGoing => TrialDecision::KeepGoing,
                    BinaryExtrasAction::Redo => TrialDecision::Redo,
                    BinaryExtrasAction::Retry => TrialDecision::Retry,
                    BinaryExtrasAction::Terminate(r) => {
                        TrialDecision::Terminate(r)
                    }
                    BinaryExtrasAction::Error(msg) => {
                        self.restore_snapshot(&pre_step_snap)?;
                        return Err(StarError::ConvergenceFailure(msg));
                    }
                };
                decision = combine_worst_result(decision, extras_decision);

                // `run_binary_support.f90:540-544`: the binary timestep runs
                // first, on `keep_going` or `redo` (so a hard limit stops the
                // implicit solver), because `star_pick_next_timestep` needs it.
                if matches!(
                    decision,
                    TrialDecision::KeepGoing | TrialDecision::Redo
                ) {
                    match self.pick_binary_timestep(&ts_ctrl) {
                        Ok(d) => decision = combine_worst_result(decision, d),
                        Err(e) => {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                    }
                }
                let mut dmdot_hard = false;
                if decision == TrialDecision::KeepGoing {
                    if let Some(ref d_conv) = donor_conv {
                        // `run_binary_support.f90:546-558`.
                        stale_s_star = self.star_loop_last_star();
                        match self.pick_star_next_timesteps(
                            d_conv,
                            acc_conv.as_ref(),
                            outer_retry,
                        ) {
                            Ok(StarTimestepsResult::KeepGoing) => {}
                            Ok(StarTimestepsResult::Retry {
                                is_dmdot_hard,
                            }) => {
                                if is_dmdot_hard {
                                    dmdot_hard = true;
                                    self.counters.num_hard_limit_retries += 1;
                                }
                                decision = TrialDecision::Retry;
                            }
                            Err(e) => {
                                self.restore_snapshot(&pre_step_snap)?;
                                return Err(e);
                            }
                        }
                    }
                }

                // `run_binary_support.f90:584`, reached only when the result is
                // not `keep_going` (`:559-561` exits the step loop first).
                if decision != TrialDecision::KeepGoing {
                    self.generations = self.donor.generations;
                }
                match decision {
                    TrialDecision::KeepGoing => {
                        let out = self.finish_accepted_step(
                            pre_step_snap.mtransfer_rate,
                            extras,
                        )?;
                        if self.last_termination_reason.is_some() {
                            // `binary/private/run_binary_support.f90:731-748`,
                            // `star/job/run_star_support.f90:781`: termination
                            // in `extras_binary_finish_step` or
                            // `CE_binary_finish_step` runs
                            // `terminate_normal_evolve_loop` ->
                            // `star_pick_next_timestep`.
                            self.finalize_terminated_star_steps(
                                donor_conv.as_ref(),
                                acc_conv.as_ref(),
                                outer_retry,
                            );
                        }
                        return Ok(BinaryStepOutcome::Completed {
                            next_dt: out.0,
                            limit_reason: out.1,
                        });
                    }
                    TrialDecision::Terminate(reason) => {
                        if self.mtransfer_rate > 0.0 {
                            self.mtransfer_rate = 0.0;
                        }
                        self.finalize_terminated_star_steps(
                            donor_conv.as_ref(),
                            acc_conv.as_ref(),
                            outer_retry,
                        );
                        self.last_termination_reason = Some(reason);
                        let out = self.finish_accepted_step(
                            pre_step_snap.mtransfer_rate,
                            extras,
                        )?;
                        return Ok(BinaryStepOutcome::Completed {
                            next_dt: out.0,
                            limit_reason: out.1,
                        });
                    }
                    TrialDecision::Redo => {
                        // `run_binary_support.f90:598` reads the flag
                        // through stale `s` without exempting star-check redos
                        // (`#842`, `#850` item 3).
                        let will_skip_acc = self.point_mass_i == 0
                            && rlo_num_tries > 0
                            && last_star_trials[2 - self.donor_i].is_some()
                            && self
                                .star_was_in_implicit_wind_limit(stale_s_star);
                        if let Err(e) = self
                            .advance_redo_counters_and_check_limit(
                                &mut redo_cnts,
                                will_skip_acc,
                                target_model,
                            )
                        {
                            self.restore_snapshot(&pre_step_snap)?;
                            return Err(e);
                        }
                        if let Some((dt_new, _)) = star_redo_req {
                            if !(dt_new.is_finite() && dt_new > 0.0) {
                                self.restore_snapshot(&pre_step_snap)?;
                                return Err(StarError::Terminated {
                                    model_number: target_model,
                                    reason: String::from("dt_is_zero"),
                                });
                            }
                            dt_try = dt_new;
                        }
                        first_try = false;
                        // `run_binary_support.f90:585-603`,
                        // `binary_evolve.f90:572-625`: restore step-start
                        // state except `change_factor` and `mtransfer_rate`
                        // when `num_tries > 0`, `was_in_implicit_wind_limit`,
                        // and latched report flags (`#1048`); `set_donor_star`
                        // runs at the top of the next try (`#839`).
                        let live_cf = self.change_factor;
                        let live_mtransfer = self.mtransfer_rate;
                        let wind_flags = [
                            self.star_was_in_implicit_wind_limit(1),
                            self.star_was_in_implicit_wind_limit(2),
                        ];
                        let redo_end = self.capture_redo_rotation_end();
                        if will_skip_acc {
                            self.restore_snapshot_skip_companion(&trial_snap)?;
                        } else {
                            self.restore_snapshot(&trial_snap)?;
                        }
                        // `binary/private/run_binary_support.f90:602`,
                        // `binary/private/binary_evolve.f90:576, 638-640`:
                        // `binary_prepare_to_redo` restores `ixtra`/`xtra`/`lxtra`
                        // from `*_old`.
                        extras.set_binary_xtra(&self.xtra_old);
                        self.apply_redo_rotation(&redo_end, will_skip_acc)?;
                        for (idx, flag) in wind_flags.into_iter().enumerate() {
                            if let Some(s) = self.star_mut(idx + 1) {
                                s.aux.step_hist.was_in_implicit_wind_limit =
                                    flag;
                            }
                        }
                        self.apply_latched_report_flags(&latched_reports);
                        if rlo_num_tries > 0 {
                            self.change_factor = live_cf;
                            self.mtransfer_rate = live_mtransfer;
                        }
                        trial_mdot = self.mtransfer_rate;
                        prev_redo_skipped_acc = will_skip_acc;
                        loop_pass += 1;
                    }
                    TrialDecision::Retry => {
                        let prev_outer = outer_retry;
                        let next_dt = self.prepare_outer_retry(
                            dt_used,
                            None,
                            retry_factor_base,
                            dt_floor,
                            &mut outer_retry,
                            &mut first_try,
                            &mut retry_holds,
                            star_target_mods,
                            target_model,
                            &pre_step_snap,
                            None,
                        )?;
                        if tracing && dmdot_hard {
                            emit_hard_limit_retry_trace(
                                target_model,
                                prev_outer,
                                dt_used,
                                next_dt,
                                dmdot_hard,
                            );
                        }
                        dt_try = next_dt;
                        break;
                    }
                }
            }
        }
    }
}
