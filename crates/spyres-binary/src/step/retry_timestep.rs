// SPDX-License-Identifier: GPL-3.0-or-later
//! Outer retry preparation, stopping limits, and coupled binary timestep
//! selection (`binary/private/binary_timestep.f90:33-322`,
//! `run_binary_support.f90:523-625`).

use spyres_const::{MSUN, SECYER};
use spyres_star::inlist::runner::DefaultStarExtras;
use spyres_star::{
    compute_core_masses_msun, do_check_limits, star_finalize_terminated_step,
    star_pick_next_timestep_after_step, LimitCheckOutcome, StarError,
    StarModel, StarPickTimestepOutcome, StarStepConverged,
};

use crate::step::timestep::{
    binary_dt_why_str, binary_pick_next_timestep, check_binary_hard_limits,
    BinaryTimestepControls, B_TLIM_COMP,
};
use crate::step::trial::TrialDecision;
use crate::system::snapshot::BinaryStepSnapshot;
use crate::system::system::{BinaryCompanion, BinarySystem};

/// Upstream `delta_priority` and `phase_priority` (`star/private/do_one_utils.f90:38-39`).
const DELTA_PROFILE_PRIORITY: i32 = 1;
const PHASE_PROFILE_PRIORITY: i32 = 2;

/// Per-star history/profile report flags latched across `Redo`/`Retry` tries
/// inside `step_loop` (`star/private/do_one_utils.f90:1495-1542`, `#1048`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StarLatchedReportFlags {
    pub(crate) need_to_update_history_now: bool,
    pub(crate) need_to_save_profiles_now: bool,
    pub(crate) save_profiles_model_priority: i32,
}

impl StarLatchedReportFlags {
    /// Initializes step-entry report flags matching `prepare_for_new_step`
    /// (`star/private/evolve.f90:1941-1942`,
    /// `crates/spyres-star/src/evolve/evolve.rs:352-358`).
    pub(crate) fn for_new_step(star: &StarModel) -> Self {
        Self {
            need_to_update_history_now: star.doing_first_model_of_run,
            need_to_save_profiles_now: false,
            save_profiles_model_priority: DELTA_PROFILE_PRIORITY,
        }
    }

    /// OR-merges any report flags already set on `star` during step tries
    /// into `self`, preserving `#1048` latching across `Redo`/`Retry` tries.
    pub(crate) fn merge_from_star(&mut self, star: &StarModel) {
        self.need_to_update_history_now |=
            star.aux.step_hist.need_to_update_history_now;
        if star.aux.step_hist.need_to_save_profiles_now {
            self.need_to_save_profiles_now = true;
            self.save_profiles_model_priority = self
                .save_profiles_model_priority
                .max(star.aux.step_hist.save_profiles_model_priority);
        }
    }

    pub(crate) fn apply_to(self, star: &mut StarModel) {
        star.aux.step_hist.need_to_update_history_now =
            self.need_to_update_history_now;
        star.aux.step_hist.need_to_save_profiles_now =
            self.need_to_save_profiles_now;
        star.aux.step_hist.save_profiles_model_priority =
            self.save_profiles_model_priority;
    }
}

/// Evaluates `get_history_info` + `do_one_check_model` profile latching after
/// `do_check_limits` (`star/private/do_one_utils.f90:507-536, 1501-1540`,
/// replicated from `spyres-star/src/evolve/evolve.rs` for `#1048`).
fn latch_report_flags_after_limit_outcome(
    model: &mut StarModel,
    outcome: &LimitCheckOutcome,
    was_first_model: bool,
    flags: &mut StarLatchedReportFlags,
    sources: &spyres_star::io::terminal::HistoryValueSources<'_>,
) -> Result<(), StarError> {
    let mnum = model.model_number;
    let mut must_do_profile = !matches!(outcome, LimitCheckOutcome::KeepGoing);
    let mut profile_priority = if must_do_profile {
        PHASE_PROFILE_PRIORITY
    } else {
        DELTA_PROFILE_PRIORITY
    };
    let hist_int = model
        .aux
        .step_hist
        .history_interval_override
        .unwrap_or(model.controls.output.history_interval);
    let write_history =
        hist_int > 0 && (must_do_profile || mnum.is_multiple_of(hist_int));
    let write_terminal =
        usize::try_from(model.controls.output.terminal_interval)
            .ok()
            .filter(|&term_int| term_int > 0)
            .is_some_and(|term_int| {
                must_do_profile || mnum.is_multiple_of(term_int)
            });
    let logged = write_history || write_terminal;
    if !logged {
        return Ok(());
    }
    if write_terminal && model.controls.output.num_trace_history_values > 0 {
        if model.controls.output.need_to_set_history_names_etc {
            // `do_name` (`star/private/history.f90:591-592`), as the star
            // driver does.
            model.history_names.define_on_next_row = true;
        }
        model.with_internal_controls_diff(
            "binary_session:clear_need_to_set_history_names_etc",
            "star/private/history.f90:495-499",
            |c| {
                c.output.need_to_set_history_names_etc = false;
            },
        );
    }
    spyres_star::io::terminal::get_history_info_terminal(
        model,
        write_terminal,
        was_first_model,
        sources,
    )?;
    if write_history {
        flags.need_to_update_history_now = true;
    }

    let o = &model.controls.output;

    if o.write_profiles_flag {
        let match_prof_model = o.profile_model >= 0
            && isize::try_from(mnum).is_ok_and(|m| m == o.profile_model);
        let periodic_prof = match_prof_model
            || (o.profile_interval > 0
                && (was_first_model
                    || mnum.is_multiple_of(o.profile_interval)));
        if periodic_prof {
            must_do_profile = true;
            let phase_match = match_prof_model
                || was_first_model
                || usize::try_from(o.priority_profile_interval)
                    .is_ok_and(|p| p > 0 && mnum.is_multiple_of(p));
            if phase_match {
                profile_priority = PHASE_PROFILE_PRIORITY;
            }
        }
        if must_do_profile {
            flags.need_to_save_profiles_now = true;
            flags.save_profiles_model_priority = profile_priority;
        }
    }
    Ok(())
}

pub(crate) enum StarTimestepsResult {
    KeepGoing,
    Retry { is_dmdot_hard: bool },
}

fn fallback_terminated_conv(star: &StarModel) -> StarStepConverged {
    StarStepConverged {
        solver_report: spyres_star::HenyeySolverReport {
            converged: true,
            iterations: 0,
            residual_norm: 0.0,
            max_residual: 0.0,
            correction_norm: 0.0,
            max_correction: 0.0,
        },
        dt: star.dt,
        rsp2_e_old: star.aux.rsp.total_energy_old,
        num_splits: 0,
        num_merges: 0,
    }
}

fn finalize_one_terminated_star(
    star: &mut StarModel,
    conv: Option<&StarStepConverged>,
    outer_retry: usize,
) {
    if star.aux.step_hist.result_reason
        != spyres_star::state::aux_hooks::ResultReason::Normal
    {
        return;
    }
    let fallback;
    let conv_ref = if let Some(c) = conv {
        c
    } else {
        fallback = fallback_terminated_conv(star);
        &fallback
    };
    let _ = star_finalize_terminated_step(star, conv_ref, outer_retry);
}

impl BinarySystem {
    pub(crate) fn advance_redo_counters_and_check_limit(
        &self,
        redo_cnts: &mut [usize; 2],
        skip_accretor: bool,
        target_model: usize,
    ) -> Result<(), StarError> {
        // `star/private/evolve.f90:2160-2168`: enforce per-step `redo_limit`
        // across active stars unless `skip_accretor` bypasses `s_accretor`.
        redo_cnts[0] += 1;
        let d_lim = self.donor.controls.ts_stop.redo_limit;
        if d_lim > 0 && redo_cnts[0] > d_lim {
            return Err(StarError::Terminated {
                model_number: target_model,
                reason: String::from("redo_limit"),
            });
        }
        if !skip_accretor {
            if let BinaryCompanion::Star(ref s2) = self.companion {
                redo_cnts[1] += 1;
                let a_lim = s2.controls.ts_stop.redo_limit;
                if a_lim > 0 && redo_cnts[1] > a_lim {
                    return Err(StarError::Terminated {
                        model_number: target_model,
                        reason: String::from("redo_limit"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Executes upstream `star_prepare_to_retry` + `binary_prepare_to_retry`
    /// (`binary/private/run_binary_support.f90:604-615`,
    /// `star/private/evolve.f90:2176-2277`), advancing `step_retry_cnt` and
    /// `num_retries`, enforcing `retry_limit`, `min_timestep_limit` (before
    /// `set_star_timesteps` applies `dt_reduction_factor_for_j`), and
    /// `max_number_retries`, updating `model_number_for_last_retry` and
    /// `timestep_hold`, and clearing `first_try`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_outer_retry(
        &mut self,
        cur_dt: f64,
        explicit_next_dt: Option<f64>,
        retry_factor_base: f64,
        dt_floor: f64,
        outer_retry: &mut usize,
        first_try: &mut bool,
        retry_holds: &mut [(i64, i64); 2],
        star_target_mods: [usize; 2],
        target_model: usize,
        pre_step_snap: &BinaryStepSnapshot,
        cause: Option<StarError>,
    ) -> Result<f64, StarError> {
        // `run_binary_support.f90:584`: every result other than keep_going
        // reaches this copy before the stars prepare to redo or retry.
        self.generations = self.donor.generations;
        let next_retries = *outer_retry + 1;
        self.donor.step_retry_cnt = next_retries;
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            s2.step_retry_cnt = next_retries;
        }

        // `star/private/evolve.f90:2213-2218`: check per-step `retry_limit`.
        let donor_retry_limit = self.donor.controls.ts_stop.retry_limit;
        let acc_retry_limit = match &self.companion {
            BinaryCompanion::PointMass { .. } => 0,
            BinaryCompanion::Star(s2) => s2.controls.ts_stop.retry_limit,
        };
        let hit_retry_limit = (donor_retry_limit > 0
            && next_retries > donor_retry_limit)
            || (acc_retry_limit > 0 && next_retries > acc_retry_limit);
        if hit_retry_limit {
            self.restore_snapshot(pre_step_snap)?;
            self.apply_retry_holds(retry_holds);
            if let Some(err) = cause {
                return Err(err);
            }
            let lim =
                if donor_retry_limit > 0 && next_retries > donor_retry_limit {
                    donor_retry_limit
                } else {
                    acc_retry_limit
                };
            return Err(StarError::ConvergenceFailure(format!(
                "BinarySystem::try_step exceeded retry_limit ({lim})"
            )));
        }

        // `evolve.f90:2222-2248`: check `min_timestep_limit` on `retry_factor`
        // BEFORE `set_star_timesteps` applies `dt_reduction_factor_for_j`
        // (`binary_timestep.f90:86-95`).
        let mut next_dt = if let Some(dt_cut) = explicit_next_dt {
            self.have_to_reduce_timestep_due_to_j = false;
            dt_cut
        } else {
            cur_dt * retry_factor_base
        };

        // `star/private/evolve.f90:2240-2248`: check `min_timestep_limit`.
        if !next_dt.is_finite()
            || next_dt <= 0.0
            || (dt_floor > 0.0 && next_dt <= dt_floor)
        {
            self.restore_snapshot(pre_step_snap)?;
            self.apply_retry_holds(retry_holds);
            return Err(StarError::ConvergenceFailure(format!(
                "BinarySystem::try_step exhausted outer timestep retries (retry {next_retries}, next_dt={next_dt:.3e} s, min_timestep_limit={dt_floor:.3e} s)"
            )));
        }

        // `star/private/evolve.f90:2250-2255`: cap `next_dt` by `max_timestep`.
        let cap_star_max_dt = |s: &mut StarModel, dt_val: &mut f64| {
            if s.controls.max_years_for_timestep > 0.0 {
                let max_ts = SECYER * s.controls.max_years_for_timestep;
                s.with_internal_controls_diff(
                    "binary_retry_timestep:cap_star_max_dt",
                    "star/private/evolve.f90:2250-2255",
                    |c| {
                        c.ts_stop.max_timestep = max_ts;
                    },
                );
            }
            if s.controls.ts_stop.max_timestep > 0.0
                && *dt_val > s.controls.ts_stop.max_timestep
            {
                *dt_val = s.controls.ts_stop.max_timestep;
            }
        };
        cap_star_max_dt(&mut self.donor, &mut next_dt);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            cap_star_max_dt(s2, &mut next_dt);
        }

        // `star/private/evolve.f90:2259-2266`: increment `num_retries` and
        // enforce `max_number_retries` (`relax_max_number_retries` if relaxing).
        self.counters.num_retries += 1;
        let bump_and_check_max_retries = |s: &mut StarModel| -> bool {
            s.num_retries += 1;
            let max_num = if s.aux.doing_relax {
                s.controls.relax_max_number_retries
            } else {
                s.controls.max_number_retries
            };
            usize::try_from(max_num).is_ok_and(|lim| s.num_retries > lim)
        };
        let mut exceeded_max_retries =
            bump_and_check_max_retries(&mut self.donor);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            exceeded_max_retries |= bump_and_check_max_retries(s2);
        }
        if exceeded_max_retries {
            self.restore_snapshot(pre_step_snap)?;
            self.apply_retry_holds(retry_holds);
            return Err(StarError::Terminated {
                model_number: target_model,
                reason: String::from("max_number_retries"),
            });
        }

        // `star/private/evolve.f90:2268-2275`: update retry hold metadata on
        // each evolved star so subsequent attempts on `target_mod` engage retry
        // line search (`min_corr_coeff = 0.01`) and `timestep_hold`.
        let d_idx = (self.donor_i - 1).min(1);
        let update_hold = |s: &mut StarModel, star_target: usize| {
            s.aux.step_hist.model_number_for_last_retry =
                i64::try_from(star_target).unwrap_or(i64::MAX);
            let hold_span = if s.why_tlim_neg_x {
                s.controls
                    .ts_stop
                    .retry_hold
                    .max(s.controls.ts_stop.neg_mass_fraction_hold)
            } else {
                s.controls.ts_stop.retry_hold
            };
            s.aux.step_hist.timestep_hold =
                i64::try_from(star_target + hold_span).unwrap_or(i64::MAX);
            // `s% why_Tlim = Tlim_retry` (`star/private/evolve.f90:2269, 2275`),
            // which the terminal summary of the finished step prints
            // (`star/private/do_one_utils.f90:389`).
            s.why_tlim = spyres_star::TLIM_RETRY;
            s.why_tlim_neg_x = false;
        };
        update_hold(&mut self.donor, star_target_mods[d_idx]);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            update_hold(s2, star_target_mods[1 - d_idx]);
        }
        self.record_retry_holds(retry_holds);

        *outer_retry = next_retries;
        *first_try = false;
        Ok(next_dt)
    }

    pub(crate) fn pick_star_next_timesteps(
        &mut self,
        donor_conv: &StarStepConverged,
        acc_conv: Option<&StarStepConverged>,
        outer_retry: usize,
    ) -> Result<StarTimestepsResult, StarError> {
        let mut star_extras = DefaultStarExtras;
        match star_pick_next_timestep_after_step(
            &mut self.donor,
            donor_conv,
            outer_retry,
            &mut star_extras,
        )? {
            StarPickTimestepOutcome::KeepGoing(_) => {}
            StarPickTimestepOutcome::Retry { reason, .. } => {
                return Ok(StarTimestepsResult::Retry {
                    is_dmdot_hard: reason == "delta_mdot_hard_limit",
                });
            }
        }
        if let (BinaryCompanion::Star(ref mut s2), Some(conv_a)) =
            (&mut self.companion, acc_conv)
        {
            match star_pick_next_timestep_after_step(
                s2,
                conv_a,
                outer_retry,
                &mut star_extras,
            )? {
                StarPickTimestepOutcome::KeepGoing(_) => {}
                StarPickTimestepOutcome::Retry { reason, .. } => {
                    return Ok(StarTimestepsResult::Retry {
                        is_dmdot_hard: reason == "delta_mdot_hard_limit",
                    });
                }
            }
        }
        Ok(StarTimestepsResult::KeepGoing)
    }

    pub(crate) fn finalize_terminated_star_steps(
        &mut self,
        donor_conv: Option<&StarStepConverged>,
        acc_conv: Option<&StarStepConverged>,
        outer_retry: usize,
    ) {
        // `binary/private/run_binary_support.f90:731-748`,
        // `star/job/run_star_support.f90:781`: `terminate_normal_evolve_loop`
        // calls `star_pick_next_timestep` for each active star whose
        // `result_reason == result_reason_normal`.
        finalize_one_terminated_star(&mut self.donor, donor_conv, outer_retry);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            finalize_one_terminated_star(s2, acc_conv, outer_retry);
        }
    }

    /// Runs `binary_pick_next_timestep` (`binary/private/binary_timestep.f90:99-322`)
    /// at its place in the step loop: after `extras_binary_check_model` and
    /// before `star_pick_next_timestep`, on `keep_going` or `redo`
    /// (`run_binary_support.f90:540-544`).
    ///
    /// A violated hard limit returns `retry` before anything else changes
    /// (`binary_timestep.f90:166-262`; `fj_hard` also sets
    /// `have_to_reduce_timestep_due_to_j`). Otherwise the function stores
    /// the softened `max_timestep` and `dt_why_reason`, which a later redo or
    /// retry restores (`binary_set_current_to_old`, `binary_evolve.f90:613,
    /// 635`), and sets the stars' `varcontrol_target` and clears
    /// `ignore_hard_limits_this_step`, which neither restores
    /// (`binary_timestep.f90:287-319`).
    pub(crate) fn pick_binary_timestep(
        &mut self,
        ts_ctrl: &BinaryTimestepControls,
    ) -> Result<TrialDecision, StarError> {
        // `b% ignore_hard_limits_this_step` and `b% max_timestep` are read
        // when the function runs, so a `set_*` call made by
        // `extras_binary_check_model` in this trial counts.
        // `binary/private/binary_timestep.f90:123-126`: `b% env` is set on
        // entry, before the hard-limit checks, so the photo of a terminating
        // step keeps the previous step's values.
        self.env_by_star[self.donor_i - 1] = ts_ctrl.env_donor;
        if let BinaryCompanion::Star(ref s2) = self.companion {
            self.env_by_star[2 - self.donor_i] =
                s2.mstar / MSUN - compute_core_masses_msun(s2).0;
        }
        let ctrl = BinaryTimestepControls {
            ignore_hard_limits_this_step: self.ignore_hard_limits_this_step,
            max_timestep_sec: self.max_timestep_sec,
            ..ts_ctrl.clone()
        };
        if let Some(viol) = check_binary_hard_limits(
            &ctrl,
            self.controls.fm_hard,
            self.controls.fr_hard,
            self.controls.fj_hard,
            self.controls.fa_hard,
            self.controls.fe_hard,
            self.controls.fdm_hard,
        ) {
            self.counters.num_hard_limit_retries += 1;
            if viol.reduces_timestep_due_to_j() {
                self.have_to_reduce_timestep_due_to_j = true;
            }
            return Ok(TrialDecision::Retry);
        }
        let (max_dt, reason) = binary_pick_next_timestep(&ctrl)?;
        self.dt_why_reason = reason;
        self.max_timestep_sec = max_dt;
        self.update_stage_varcontrol()?;
        self.ignore_hard_limits_this_step = false;
        Ok(TrialDecision::KeepGoing)
    }

    /// `set_star_timesteps` (`binary/private/binary_timestep.f90:33-97`) at the
    /// start of every `step_loop` try (`run_binary_support.f90:410`): caps
    /// evolved stars' `dt_next` at the binary limit, records
    /// `dt_why_str_binary` (`dt_why_str(Tlim_binary)`), sets `why_tlim` /
    /// `why_tlim_neg_x`, and applies `dt_reduction_factor_for_j` when flagged.
    #[doc(hidden)]
    pub fn set_star_timesteps(&mut self) {
        let mut dt_min = 1.0e99_f64;
        if self.donor.dt_next < dt_min {
            dt_min = self.donor.dt_next;
        }
        if let BinaryCompanion::Star(ref s2) = self.companion {
            if s2.dt_next < dt_min {
                dt_min = s2.dt_next;
            }
        }
        if self.max_timestep_sec <= dt_min {
            dt_min = self.max_timestep_sec;
        } else {
            self.dt_why_reason = B_TLIM_COMP;
        }
        self.dt_why_str_binary =
            String::from(binary_dt_why_str(self.dt_why_reason));
        // `dt_why_str` is shared by every star (`star/private/
        // star_private_def.f90:297`), so the stars' terminal summaries show
        // the binary reason (`star/private/do_one_utils.f90:381`).
        let label = self.dt_why_str_binary.clone();
        let cap = |s: &mut StarModel| {
            s.aux.step_hist.dt_why_str_binary = Some(label.clone());
            if s.dt_next > dt_min {
                s.dt_next = dt_min;
                s.why_tlim = spyres_star::TLIM_BINARY;
                s.why_tlim_neg_x = false;
            }
        };
        cap(&mut self.donor);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            cap(s2);
        }
        // `binary_timestep.f90:86-95`: apply J-reduction after retry setup.
        if self.have_to_reduce_timestep_due_to_j {
            let fac = self.controls.dt_reduction_factor_for_j;
            self.donor.dt *= fac;
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.dt *= fac;
            }
            self.have_to_reduce_timestep_due_to_j = false;
        }
    }

    /// Evaluates `star_check_model` (`do_one_check_model` -> `do_check_limits`)
    /// on active stars in upstream `[1, 2]` order (`run_binary_support.f90:522-535`,
    /// `#850`), updating `stale_s_star` only while `result == KeepGoing` and
    /// latching `need_to_update_history_now` / `need_to_save_profiles_now` across
    /// binary `Redo`/`Retry` tries (`#1048`).
    pub(crate) fn eval_star_stopping_limits(
        &mut self,
        star_was_first_model: [bool; 2],
        stale_s_star: &mut usize,
        latched_reports: &mut [StarLatchedReportFlags; 2],
    ) -> Result<(TrialDecision, Option<f64>, Option<usize>), StarError> {
        let mut decision = TrialDecision::KeepGoing;
        let mut dt_req = None;
        let mut lim_req = None;

        for idx in 1..=2_usize {
            if self.point_mass_i == idx {
                continue;
            }
            if decision != TrialDecision::KeepGoing {
                break;
            }
            let was_first = star_was_first_model[idx - 1];
            *stale_s_star = idx;
            // Binary stars run with the null `run_star_extras` hooks.
            let sources = spyres_star::io::terminal::HistoryValueSources {
                extras: &DefaultStarExtras,
                binary: self.binary_history_values_for_get1(idx)?,
            };
            let Some(star) = self.star_mut(idx) else {
                continue;
            };
            let outcome = do_check_limits(star, None, was_first)?;
            latched_reports[idx - 1].merge_from_star(star);
            latch_report_flags_after_limit_outcome(
                star,
                &outcome,
                was_first,
                &mut latched_reports[idx - 1],
                &sources,
            )?;
            latched_reports[idx - 1].apply_to(star);
            match outcome {
                LimitCheckOutcome::KeepGoing => {}
                LimitCheckOutcome::Terminate { code, .. } => {
                    star.aux.step_hist.termination_code = Some(code.clone());
                    decision = TrialDecision::Terminate(code);
                }
                LimitCheckOutcome::Retry { .. } => {
                    decision = TrialDecision::Retry;
                }
                LimitCheckOutcome::Redo { dt_new, .. } => {
                    let lim = star.controls.ts_stop.redo_limit;
                    dt_req = Some(dt_new);
                    lim_req = Some(lim);
                    decision = TrialDecision::Redo;
                }
            }
        }
        Ok((decision, dt_req, lim_req))
    }

    pub(crate) fn apply_latched_report_flags(
        &mut self,
        latched_reports: &[StarLatchedReportFlags; 2],
    ) {
        for idx in 1..=2_usize {
            if let Some(star) = self.star_mut(idx) {
                latched_reports[idx - 1].apply_to(star);
            }
        }
    }

    pub(crate) fn latched_report_flags_for_new_step(
        &self,
    ) -> [StarLatchedReportFlags; 2] {
        [
            self.star_ref(1).map_or_else(
                StarLatchedReportFlags::default,
                StarLatchedReportFlags::for_new_step,
            ),
            self.star_ref(2).map_or_else(
                StarLatchedReportFlags::default,
                StarLatchedReportFlags::for_new_step,
            ),
        ]
    }

    /// Upstream star (1 or 2) that the driver's per-star loops leave `s` on:
    /// star 1 when star 2 is the point mass, else star 2
    /// (`run_binary_support.f90:365-373, 546-558`).
    pub(crate) fn star_loop_last_star(&self) -> usize {
        if self.point_mass_i == 2 {
            1
        } else {
            2
        }
    }

    /// `was_in_implicit_wind_limit` of upstream star `idx` (1 or 2); `false`
    /// for a point mass.
    pub(crate) fn star_was_in_implicit_wind_limit(&self, idx: usize) -> bool {
        self.star_ref(idx)
            .is_some_and(|s| s.aux.step_hist.was_in_implicit_wind_limit)
    }
}
