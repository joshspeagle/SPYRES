// SPDX-License-Identifier: GPL-3.0-or-later
//! Single coupled binary evolution trial, overflow termination, and redo
//! rotation handling (`binary/private/binary_evolve.f90:257-620`).

use spyres_const::{MSUN, SECYER};
use spyres_star::{
    compute_core_masses_msun, StarError, StarModel, StarStepConverged,
};

use crate::physics::mdot_implicit::update_change_factor_after_step;
use crate::physics::orbit::{
    eval_l2_overflow_limit, period_from_separation, separation_from_j_orb,
};
use crate::step::extras::{BinaryExtras, BinaryExtrasAction};
use crate::step::irradiation::refresh_star_irradiation_heat;
use crate::step::timestep::{BinaryTimestepControls, B_TLIM_COMP};
use crate::system::edot::EdotBreakdown;
use crate::system::jdot::{
    eval_star_spin_j, star_photosphere_radius_cm, total_angular_momentum_old,
};
use crate::system::rlof::set_accretion_composition;
use crate::system::snapshot::BinaryStepSnapshot;
use crate::system::star_attempt::{
    begin_single_star_attempt_with_extras,
    finish_single_star_attempt_with_extras, StarAttemptFinishOutcome,
};
use crate::system::system::{
    compute_rl_and_gaps, BinaryCompanion, BinarySystem,
};
use crate::system::tides::eval_star_am_removed_post_step;

#[allow(clippy::large_enum_variant)]
pub(crate) enum SingleTrialOutcome {
    Completed {
        dt_used: f64,
        ts_ctrl: BinaryTimestepControls,
        donor_conv: StarStepConverged,
        acc_conv: Option<StarStepConverged>,
        saved_acc: Option<SavedAccretorTrial>,
    },
    CutDt(f64),
    /// Upstream `run_binary_support.f90:467-476, 514`: both stars accreting,
    /// point-mass donor accreting, or `CE_binary_evolve_step` returning
    /// `terminate` exits `step_loop`.
    TerminateEarly {
        reason: String,
        donor_conv: Option<Box<StarStepConverged>>,
        acc_conv: Option<Box<StarStepConverged>>,
    },
    /// Single-attempt stellar solver failure (`star_evolve_step_part2 = retry`).
    StarSolverRetry {
        dt_used: f64,
        cause: Option<Box<StarError>>,
    },
    /// `star_evolve_step_part2` returned `redo` via `struct_burn_mix_redo`
    /// (`run_binary_support.f90:502-503`, `star/private/evolve.f90:678-680`):
    /// `binary_evolve_step`, `binary_check_model`, and `star_check_model`
    /// are skipped while `extras_binary_check_model` and
    /// `binary_pick_next_timestep` still run (`run_binary_support.f90:537-544`).
    StarPart2Redo {
        dt_used: f64,
        ts_ctrl: BinaryTimestepControls,
        donor_conv: Option<Box<StarStepConverged>>,
        acc_conv: Option<Box<StarStepConverged>>,
        saved_acc: Option<SavedAccretorTrial>,
    },
    /// Upstream `retry` raised inside `binary_evolve_step`: the next `dt` is
    /// the carried value times `timestep_factor_for_retries`, and also times
    /// `dt_reduction_factor_for_j` in `set_star_timesteps` when
    /// `have_to_reduce_timestep_due_to_j` is set.
    RetryStep(f64),
}

pub(crate) struct SavedAccretorTrial {
    pub(crate) conv: StarStepConverged,
    m_a_old: f64,
    s_pre_a: f64,
    am_rem_a: f64,
    mdot_wind_intrinsic_a: f64,
    accreted_material_j: f64,
    accretion_mode: i64,
    acc_am_div_kep_am: f64,
    component_mdot_a: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)]
pub enum TrialDecision {
    KeepGoing,
    Redo,
    Retry,
    Terminate(String),
}

/// Precedence combiner matching `worst_result` in `run_binary_support.f90:836-857`
/// (`Terminate > Retry > Redo > KeepGoing`).
#[doc(hidden)]
pub fn combine_worst_result(
    a: TrialDecision,
    b: TrialDecision,
) -> TrialDecision {
    match (a, b) {
        (TrialDecision::Terminate(r), _) | (_, TrialDecision::Terminate(r)) => {
            TrialDecision::Terminate(r)
        }
        (TrialDecision::Retry, _) | (_, TrialDecision::Retry) => {
            TrialDecision::Retry
        }
        (TrialDecision::Redo, _) | (_, TrialDecision::Redo) => {
            TrialDecision::Redo
        }
        (TrialDecision::KeepGoing, TrialDecision::KeepGoing) => {
            TrialDecision::KeepGoing
        }
    }
}

pub(crate) enum Part2Result {
    Converged(Box<StarStepConverged>, Option<Box<StarStepConverged>>),
    Redo {
        donor_conv: Option<Box<StarStepConverged>>,
        acc_conv: Option<Box<StarStepConverged>>,
    },
}

pub(crate) struct StepGenSnaps<'a> {
    pub(crate) pre_mesh: Option<&'a mut BinaryStepSnapshot>,
    pub(crate) post_mesh: Option<&'a mut BinaryStepSnapshot>,
    pub(crate) trial: Option<&'a mut BinaryStepSnapshot>,
}

impl StepGenSnaps<'_> {
    fn sync_from(self, donor: &StarModel, companion_star: Option<&StarModel>) {
        if let Some(pre) = self.pre_mesh {
            pre.sync_step_generation_from(donor, companion_star, false);
        }
        if let Some(post) = self.post_mesh {
            post.sync_step_generation_from(donor, companion_star, true);
        }
        if let Some(trial) = self.trial {
            trial.sync_step_generation_from(donor, companion_star, true);
        }
    }
}

impl BinarySystem {
    /// Checks `accretor_overflow_terminate`, `terminate_if_initial_overflow`,
    /// and `terminate_if_L2_overflow` (`binary/private/binary_evolve.f90:455-489`).
    #[doc(hidden)]
    pub fn eval_binary_overflow_termination(&self) -> Option<String> {
        // `binary/private/binary_evolve.f90:454`: no overflow terminations
        // during a common envelope.
        if self.ce_flag {
            return None;
        }
        let two_like = self.point_mass_i == 0 || self.model_twins_flag;
        if two_like
            && self.rl_relative_gap[1] >= 0.0
            && self.rl_relative_gap[1]
                >= self.controls.accretor_overflow_terminate
        {
            return Some(String::from("accretor_overflow_terminate"));
        }
        if self.doing_first_model_of_run
            && self.controls.terminate_if_initial_overflow
            && (!self.ignore_rlof_flag || self.model_twins_flag)
            && (self.rl_relative_gap[0] >= 0.0
                || (self.point_mass_i == 0 && self.rl_relative_gap[1] >= 0.0))
        {
            return Some(String::from("terminate_if_initial_overflow"));
        }
        if two_like && self.controls.terminate_if_l2_overflow {
            let m_all = self.star_masses_g();
            let gaps = self.rl_relative_gap_by_star();
            let (l2_lim, gap_sec) = if m_all[0] > m_all[1] {
                (eval_l2_overflow_limit(m_all[0], m_all[1]), gaps[1])
            } else {
                (eval_l2_overflow_limit(m_all[1], m_all[0]), gaps[0])
            };
            if gap_sec > l2_lim {
                return Some(String::from("terminate_if_L2_overflow"));
            }
        }
        None
    }

    /// Starts a common envelope when the transfer rate sits at
    /// `-max_implicit_abs_mdot` and `CE_begin_at_max_implicit_abs_mdot` is
    /// set (`binary/private/binary_evolve.f90:491-496`); returns `true` when
    /// it did, in which case `binary_check_model` returns `keep_going`.
    pub(crate) fn begin_ce_at_max_implicit_abs_mdot(&mut self) -> bool {
        if !self.ce_flag
            && self.mtransfer_rate
                == -self.controls.max_implicit_abs_mdot * MSUN / SECYER
            && self.controls.ce_begin_at_max_implicit_abs_mdot
        {
            self.ce_flag = true;
            self.ce.ce_init = false;
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_single_trial(
        &mut self,
        trial_mdot: f64,
        dt_try: f64,
        first_try: bool,
        rlo_tries_gt_0: bool,
        stale_s_star: usize,
        skip_acc_part1: bool,
        extras: &mut dyn BinaryExtras,
        last_star_trials: &[Option<SavedAccretorTrial>; 2],
        mut gen_snaps: Option<StepGenSnaps<'_>>,
    ) -> Result<SingleTrialOutcome, StarError> {
        let doing_first_model_of_run = self.doing_first_model_of_run;
        let acc_slot = 2 - self.donor_i;
        let saved_acc_part1 = if skip_acc_part1 {
            last_star_trials[acc_slot].as_ref()
        } else {
            None
        };
        self.t_sync = [0.0; 2];
        self.tide_sync_scratch.reset();
        self.refresh_tidal_deformation_hooks(false)?;
        let m_d_old = self.donor.mstar;
        let m_a_old = saved_acc_part1
            .map_or_else(|| self.accretor_mass_g(), |s| s.m_a_old);
        let (j_old, a_old, p_old, e_old) = (
            self.angular_momentum_j,
            self.separation,
            self.period,
            self.eccentricity,
        );
        // `b% env_old(b% d_i)`: the donor's `env` as the last accepted step's
        // `binary_pick_next_timestep` set it (`binary_timestep.f90:123-126`)
        // and `binary_finish_step` stored it (`binary_evolve.f90:530-531`),
        // also when that star was the accretor then. Zero before the first
        // step: `binarydata_init` stores `env_old` before `env` is ever set
        // (`binary_evolve.f90:185, 529-534`).
        let env_d_old = self.env_old_by_star[self.donor_i - 1];
        let gap_old = self.rl_relative_gap_old_at_step_start();

        let donor_id = self.donor_i;
        let ignore_rlof = self.ignore_rlof_flag;
        let donor_part1 =
            spyres_star::io::stepdump::with_star_id(donor_id, || {
                begin_single_star_attempt_with_extras(
                    &mut self.donor,
                    dt_try,
                    first_try,
                    false,
                    donor_id,
                    ignore_rlof,
                    extras,
                )
            })?;
        let dt_star_try = self.donor.dt;
        let mut acc_part1 = if skip_acc_part1 {
            None
        } else {
            match &mut self.companion {
                BinaryCompanion::PointMass { .. } => None,
                BinaryCompanion::Star(s2) => {
                    match spyres_star::io::stepdump::with_star_id(
                        3 - donor_id,
                        || {
                            begin_single_star_attempt_with_extras(
                                s2,
                                dt_star_try,
                                first_try,
                                false,
                                3 - donor_id,
                                ignore_rlof,
                                extras,
                            )
                        },
                    ) {
                        Ok(p1) => Some(p1),
                        Err(e) => {
                            if first_try {
                                if let Some(snaps) = gen_snaps.take() {
                                    snaps.sync_from(&self.donor, None);
                                }
                            }
                            donor_part1.restore_guards(&mut self.donor);
                            return Err(e);
                        }
                    }
                }
            }
        };
        if first_try {
            if let Some(snaps) = gen_snaps.take() {
                let acc_ref = match &self.companion {
                    BinaryCompanion::Star(s2) if !skip_acc_part1 => Some(&**s2),
                    _ => None,
                };
                snaps.sync_from(&self.donor, acc_ref);
            }
        }

        // `default_jdot_ls` takes the change in spin angular momentum from
        // `total_angular_momentum_old` (`binary/private/binary_jdot.f90:152-163`),
        // which `new_generation` stores (`star/private/evolve_support.f90:93`)
        // from the `set_start_of_step_info(s, 'before do_mesh')` value, on the
        // mesh before `do_mesh` (`star/private/evolve.f90:1773, 1884`). Part 1
        // has run for both stars here, so it is the value of this step.
        let s_pre = total_angular_momentum_old(&self.donor).and_then(|s_d| {
            let s_a = match (saved_acc_part1, &self.companion) {
                (Some(saved), _) => saved.s_pre_a,
                (None, BinaryCompanion::PointMass { .. }) => 0.0,
                (None, BinaryCompanion::Star(s2)) => {
                    total_angular_momentum_old(s2)?
                }
            };
            Ok((s_d, s_a))
        });
        let (s_pre_d, s_pre_a) = match s_pre {
            Ok(pair) => pair,
            Err(e) => {
                donor_part1.restore_guards(&mut self.donor);
                if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                    (acc_part1.take(), &mut self.companion)
                {
                    p1_a.restore_guards(s2);
                }
                return Err(e);
            }
        };

        let pm_state = match &self.companion {
            BinaryCompanion::PointMass {
                mass_g,
                m_bh_zero_eq_g,
                ..
            } => {
                let eq_m = if self.eq_initial_bh_mass == 0.0 {
                    *m_bh_zero_eq_g
                } else {
                    self.eq_initial_bh_mass
                };
                Some((*mass_g, eq_m))
            }
            BinaryCompanion::Star(_) => None,
        };
        // `binary/private/binary_mdot.f90:504-511`: `other_adjust_mdots`
        // replaces the whole routine; a hook that stops upstream
        // (`:506-509`) is an error here.
        let adjust_result = if self.controls.use_other_adjust_mdots {
            extras.other_adjust_mdots(self).map(|()| self.last_mdot)
        } else {
            self.adjust_mdots_for_trial(
                extras,
                pm_state,
                trial_mdot,
                skip_acc_part1,
            )
        };
        let mut acct = match adjust_result {
            Ok(acct) => acct,
            Err(e) => {
                donor_part1.restore_guards(&mut self.donor);
                if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                    (acc_part1.take(), &mut self.companion)
                {
                    p1_a.restore_guards(s2);
                }
                return Err(e);
            }
        };
        if self.point_mass_i != 0 && self.model_twins_flag {
            acct.component_mdot[1] = acct.component_mdot[0];
            acct.mdot_system_wind[1] = acct.mdot_system_wind[0];
        }

        // `binary/private/binary_evolve.f90:305-316`: raw `mtransfer_rate` when RLOF active.
        let mtr = if ignore_rlof { 0.0 } else { trial_mdot };
        if let Some(saved) = saved_acc_part1 {
            acct.mdot_wind_intrinsic[1] = saved.mdot_wind_intrinsic_a;
            acct.accreted_material_j = saved.accreted_material_j;
            acct.accretion_mode = saved.accretion_mode;
            acct.acc_am_div_kep_am = saved.acc_am_div_kep_am;
            acct.component_mdot[1] = saved.component_mdot_a;
            if let BinaryCompanion::Star(ref s2) = self.companion {
                acct.mdot_system_wind[1] = s2.mstar_dot
                    + mtr * acct.fixed_xfer_fraction
                    + acct.mdot_wind_transfer[0]
                    - acct.mdot_wind_transfer[1];
            }
        }

        // `run_binary_support.f90:494`: evaluate `skip_accretor` for part 2
        // separately from `:444` (`#850` item 2).
        let skip_acc_part2 = self.point_mass_i == 0
            && rlo_tries_gt_0
            && last_star_trials[acc_slot].is_some()
            && self.star_was_in_implicit_wind_limit(stale_s_star);
        let skip_acc = if skip_acc_part2 {
            last_star_trials[acc_slot].as_ref()
        } else {
            None
        };
        if !skip_acc_part2 && acc_part1.is_none() {
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                acc_part1 = Some(spyres_star::io::stepdump::with_star_id(
                    3 - donor_id,
                    || {
                        begin_single_star_attempt_with_extras(
                            s2,
                            dt_star_try,
                            first_try,
                            false,
                            3 - donor_id,
                            ignore_rlof,
                            extras,
                        )
                    },
                )?);
            }
        } else if skip_acc_part2 {
            if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                (acc_part1.take(), &mut self.companion)
            {
                p1_a.restore_guards(s2);
            }
        }

        // `run_binary_support.f90:465-477`: terminate if donor gains mass in a
        // point-mass binary or if both stars gain mass; swap evolution order
        // when donor gains mass from companion wind while companion loses mass.
        let mut evolve_accretor_first = false;
        if self.point_mass_i == 0 && self.donor.mstar_dot > 0.0 {
            let acc_gaining = matches!(
                &self.companion,
                BinaryCompanion::Star(s2) if s2.mstar_dot > 0.0
            );
            if acc_gaining {
                donor_part1.restore_guards(&mut self.donor);
                if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                    (acc_part1.take(), &mut self.companion)
                {
                    p1_a.restore_guards(s2);
                }
                return Ok(SingleTrialOutcome::TerminateEarly {
                    reason: String::from("both_stars_accreting"),
                    donor_conv: None,
                    acc_conv: None,
                });
            }
            evolve_accretor_first = true;
        } else if self.point_mass_i != 0 && self.donor.mstar_dot > 0.0 {
            donor_part1.restore_guards(&mut self.donor);
            return Ok(SingleTrialOutcome::TerminateEarly {
                reason: String::from("donor_accreting"),
                donor_conv: None,
                acc_conv: None,
            });
        }

        refresh_star_irradiation_heat(&mut self.donor);
        // Step dumps label each star with MESA's `s% id`: the donor is star
        // `donor_i` and the accretor `3 - donor_i` (#372).
        // `binary/private/run_binary_support.f90:480-505, 836-857`: the `part2`
        // loop runs both stars and combines results via `worst_result`
        // (`Retry > Redo > KeepGoing`), never short-circuiting pass 2 when
        // pass 1 returns `retry` or `redo`.
        let part2_res = if evolve_accretor_first {
            let acc_out = if let Some(saved) = skip_acc {
                StarAttemptFinishOutcome::Converged(Box::new(saved.conv))
            } else if let (Some(p1_a), BinaryCompanion::Star(ref mut s2)) =
                (acc_part1.take(), &mut self.companion)
            {
                let res_a = spyres_star::io::stepdump::with_star_id(
                    3 - donor_id,
                    || {
                        finish_single_star_attempt_with_extras(
                            s2,
                            p1_a,
                            first_try,
                            3 - donor_id,
                            ignore_rlof,
                            extras,
                        )
                    },
                );
                match res_a {
                    Ok(out) => out,
                    Err(e) => {
                        donor_part1.restore_guards(&mut self.donor);
                        return Err(e);
                    }
                }
            } else {
                donor_part1.restore_guards(&mut self.donor);
                return Err(StarError::InvalidInput(String::from(
                    "missing companion star during accretor-first step",
                )));
            };
            // `run_binary_support.f90:497-500`: not during a common envelope.
            if let (false, BinaryCompanion::Star(ref mut s2)) =
                (self.ce_flag, &mut self.companion)
            {
                if let Err(e) =
                    set_accretion_composition(&mut self.donor, s2, false)
                {
                    donor_part1.restore_guards(&mut self.donor);
                    return Err(e);
                }
            }
            let donor_out =
                spyres_star::io::stepdump::with_star_id(donor_id, || {
                    finish_single_star_attempt_with_extras(
                        &mut self.donor,
                        donor_part1,
                        first_try,
                        donor_id,
                        ignore_rlof,
                        extras,
                    )
                })?;
            match (acc_out, donor_out) {
                (StarAttemptFinishOutcome::Retry { cause }, _)
                | (
                    StarAttemptFinishOutcome::Redo,
                    StarAttemptFinishOutcome::Retry { cause },
                ) => {
                    return Ok(SingleTrialOutcome::StarSolverRetry {
                        dt_used: dt_star_try,
                        cause,
                    });
                }
                (
                    StarAttemptFinishOutcome::Converged(conv_a),
                    StarAttemptFinishOutcome::Retry { cause },
                ) => {
                    return Ok(SingleTrialOutcome::StarSolverRetry {
                        dt_used: conv_a.dt,
                        cause,
                    });
                }
                (
                    StarAttemptFinishOutcome::Converged(conv_a),
                    StarAttemptFinishOutcome::Converged(conv_d),
                ) => {
                    if conv_a.dt < 0.999_999 * dt_star_try {
                        return Ok(SingleTrialOutcome::CutDt(conv_a.dt));
                    }
                    if conv_d.dt < 0.999_999 * conv_a.dt {
                        return Ok(SingleTrialOutcome::CutDt(conv_d.dt));
                    }
                    Part2Result::Converged(conv_d, Some(conv_a))
                }
                (acc_o, donor_o) => Part2Result::Redo {
                    donor_conv: match donor_o {
                        StarAttemptFinishOutcome::Converged(c) => Some(c),
                        _ => None,
                    },
                    acc_conv: match acc_o {
                        StarAttemptFinishOutcome::Converged(c) => Some(c),
                        _ => None,
                    },
                },
            }
        } else {
            let donor_out =
                match spyres_star::io::stepdump::with_star_id(donor_id, || {
                    finish_single_star_attempt_with_extras(
                        &mut self.donor,
                        donor_part1,
                        first_try,
                        donor_id,
                        ignore_rlof,
                        extras,
                    )
                }) {
                    Ok(out) => out,
                    Err(e) => {
                        if let (Some(p1_a), BinaryCompanion::Star(s2)) =
                            (acc_part1.take(), &mut self.companion)
                        {
                            p1_a.restore_guards(s2);
                        }
                        return Err(e);
                    }
                };
            let acc_out = if let Some(saved) = skip_acc {
                Some(StarAttemptFinishOutcome::Converged(Box::new(saved.conv)))
            } else if let (Some(p1_a), BinaryCompanion::Star(ref mut s2)) =
                (acc_part1.take(), &mut self.companion)
            {
                // `run_binary_support.f90:497-500`: not during a common
                // envelope.
                if let Err(e) = if self.ce_flag {
                    Ok(())
                } else {
                    set_accretion_composition(&mut self.donor, s2, true)
                } {
                    p1_a.restore_guards(s2);
                    return Err(e);
                }
                Some(spyres_star::io::stepdump::with_star_id(
                    3 - donor_id,
                    || {
                        finish_single_star_attempt_with_extras(
                            s2,
                            p1_a,
                            first_try,
                            3 - donor_id,
                            ignore_rlof,
                            extras,
                        )
                    },
                )?)
            } else {
                None
            };
            match (donor_out, acc_out) {
                (StarAttemptFinishOutcome::Retry { cause }, _)
                | (
                    StarAttemptFinishOutcome::Redo,
                    Some(StarAttemptFinishOutcome::Retry { cause }),
                ) => {
                    return Ok(SingleTrialOutcome::StarSolverRetry {
                        dt_used: dt_star_try,
                        cause,
                    });
                }
                (
                    StarAttemptFinishOutcome::Converged(conv_d),
                    Some(StarAttemptFinishOutcome::Retry { cause }),
                ) => {
                    return Ok(SingleTrialOutcome::StarSolverRetry {
                        dt_used: conv_d.dt,
                        cause,
                    });
                }
                (
                    StarAttemptFinishOutcome::Converged(conv_d),
                    Some(StarAttemptFinishOutcome::Converged(conv_a)),
                ) => {
                    if conv_a.dt < 0.999_999 * conv_d.dt {
                        return Ok(SingleTrialOutcome::CutDt(conv_a.dt));
                    }
                    Part2Result::Converged(conv_d, Some(conv_a))
                }
                (StarAttemptFinishOutcome::Converged(conv_d), None) => {
                    Part2Result::Converged(conv_d, None)
                }
                (donor_o, acc_o) => Part2Result::Redo {
                    donor_conv: match donor_o {
                        StarAttemptFinishOutcome::Converged(c) => Some(c),
                        _ => None,
                    },
                    acc_conv: match acc_o {
                        Some(StarAttemptFinishOutcome::Converged(c)) => Some(c),
                        _ => None,
                    },
                },
            }
        };
        let (donor_conv, acc_conv): (
            StarStepConverged,
            Option<StarStepConverged>,
        ) = match part2_res {
            Part2Result::Converged(conv_d, opt_acc) => {
                (*conv_d, opt_acc.map(|b| *b))
            }
            Part2Result::Redo {
                donor_conv,
                acc_conv,
            } => {
                // `binary/private/run_binary_support.f90:508-516`: skip
                // `binary_evolve_step` / `CE_binary_evolve_step` when
                // `part2` returned `redo`.
                let dt_used = donor_conv.as_ref().map_or(dt_star_try, |c| c.dt);
                let (ts_m_old, ts_j_old, ts_a_old, ts_e_old, ts_gap_old) =
                    self.timestep_old_values(
                        [m_d_old, m_a_old],
                        j_old,
                        a_old,
                        e_old,
                        gap_old,
                    );
                let ts_ctrl = self.build_ts_ctrl(
                    dt_used,
                    [m_d_old, m_a_old],
                    ts_m_old,
                    ts_j_old,
                    ts_a_old,
                    ts_e_old,
                    ts_gap_old,
                    env_d_old,
                    doing_first_model_of_run,
                );
                let saved_acc = if skip_acc_part2 {
                    None
                } else {
                    acc_conv.as_ref().map(|conv_a| {
                        let (am_rem_a, wind_int_a, comp_mdot_a) = match &self
                            .companion
                        {
                            BinaryCompanion::Star(s2) => {
                                let am = eval_star_am_removed_post_step(s2);
                                if !self.ce_flag
                                    && s2.mstar_dot.to_bits()
                                        != acct.component_mdot[1].to_bits()
                                {
                                    let delta_a =
                                        s2.mstar_dot - acct.component_mdot[1];
                                    (
                                        am,
                                        acct.mdot_wind_intrinsic[1] + delta_a,
                                        s2.mstar_dot,
                                    )
                                } else {
                                    (
                                        am,
                                        acct.mdot_wind_intrinsic[1],
                                        acct.component_mdot[1],
                                    )
                                }
                            }
                            BinaryCompanion::PointMass { .. } => (
                                0.0,
                                acct.mdot_wind_intrinsic[1],
                                acct.component_mdot[1],
                            ),
                        };
                        SavedAccretorTrial {
                            conv: **conv_a,
                            m_a_old,
                            s_pre_a,
                            am_rem_a,
                            mdot_wind_intrinsic_a: wind_int_a,
                            accreted_material_j: acct.accreted_material_j,
                            accretion_mode: acct.accretion_mode,
                            acc_am_div_kep_am: acct.acc_am_div_kep_am,
                            component_mdot_a: comp_mdot_a,
                        }
                    })
                };
                return Ok(SingleTrialOutcome::StarPart2Redo {
                    dt_used,
                    ts_ctrl,
                    donor_conv,
                    acc_conv,
                    saved_acc,
                });
            }
        };
        let dt_used = donor_conv.dt;
        // `run_binary_support.f90:507-512`: `CE_binary_evolve_step` replaces
        // `binary_evolve_step` during a common envelope.
        let (m_d_new, m_a_new, am_rem_a) = if self.ce_flag {
            let mtr_eff = if self.ignore_rlof_flag {
                0.0
            } else {
                trial_mdot
            };
            self.fixed_xfer_fraction = acct.fixed_xfer_fraction;
            self.last_mdot = acct;
            self.mtransfer_rate = mtr_eff;
            match self.ce_evolve_step(extras)? {
                BinaryExtrasAction::KeepGoing => {}
                BinaryExtrasAction::Retry | BinaryExtrasAction::Redo => {
                    return Ok(SingleTrialOutcome::RetryStep(dt_used));
                }
                BinaryExtrasAction::Terminate(r) => {
                    return Ok(SingleTrialOutcome::TerminateEarly {
                        reason: r,
                        donor_conv: Some(Box::new(donor_conv)),
                        acc_conv: acc_conv.map(Box::new),
                    });
                }
                BinaryExtrasAction::Error(msg) => {
                    return Err(StarError::ConvergenceFailure(msg));
                }
            }
            self.step_mtransfer_rate = mtr_eff;
            self.last_edot = EdotBreakdown::default();
            self.refresh_tidal_deformation_hooks(false)?;
            let am_rem_a = if let Some(saved) = skip_acc {
                saved.am_rem_a
            } else {
                match &self.companion {
                    BinaryCompanion::Star(s2) => {
                        eval_star_am_removed_post_step(s2)
                    }
                    BinaryCompanion::PointMass { .. } => 0.0,
                }
            };
            (self.donor.mstar, self.accretor_mass_g(), am_rem_a)
        } else {
            // `binary/private/binary_evolve.f90:266-270`: sync each star's
            // `component_mdot` and intrinsic wind when `part2` (`iwind` /
            // `mdot_redo`) revised `mstar_dot`, leaving point-mass accretor
            // accounting from `adjust_mdots` untouched.
            if self.donor.mstar_dot.to_bits()
                != acct.component_mdot[0].to_bits()
            {
                let delta_d = self.donor.mstar_dot - acct.component_mdot[0];
                acct.mdot_wind_intrinsic[0] += delta_d;
                acct.component_mdot[0] = self.donor.mstar_dot;
            }
            if !skip_acc_part2 {
                if let BinaryCompanion::Star(ref s2) = self.companion {
                    if s2.mstar_dot.to_bits()
                        != acct.component_mdot[1].to_bits()
                    {
                        let delta_a = s2.mstar_dot - acct.component_mdot[1];
                        acct.mdot_wind_intrinsic[1] += delta_a;
                        acct.component_mdot[1] = s2.mstar_dot;
                    }
                }
            } else if self.point_mass_i != 0 && self.model_twins_flag {
                acct.component_mdot[1] = acct.component_mdot[0];
            }
            // `binary/private/binary_evolve.f90:305-317` recovers the system
            // winds from the stars' net `mstar_dot` on every step, reading stored
            // `b% fixed_xfer_fraction`.
            acct.mdot_system_wind[0] = self.donor.mstar_dot - mtr
                + acct.mdot_wind_transfer[1]
                - acct.mdot_wind_transfer[0];
            if !skip_acc_part2 {
                if let BinaryCompanion::Star(ref s2) = self.companion {
                    acct.mdot_system_wind[1] = s2.mstar_dot
                        + mtr * acct.fixed_xfer_fraction
                        + acct.mdot_wind_transfer[0]
                        - acct.mdot_wind_transfer[1];
                } else if self.model_twins_flag {
                    acct.mdot_system_wind[1] = acct.mdot_system_wind[0];
                }
            }

            let am_rem_d = eval_star_am_removed_post_step(&self.donor);
            let am_rem_a = if let Some(saved) = skip_acc {
                saved.am_rem_a
            } else {
                match &self.companion {
                    BinaryCompanion::Star(s2) => {
                        eval_star_am_removed_post_step(s2)
                    }
                    BinaryCompanion::PointMass { .. } => 0.0,
                }
            };

            if self.controls.do_tidal_sync {
                self.t_sync = self.tide_sync_scratch.load();
            }

            if let BinaryCompanion::PointMass { ref mut mass_g, .. } =
                self.companion
            {
                *mass_g = if self.model_twins_flag {
                    self.donor.mstar
                } else {
                    m_a_old + acct.retained_accretion_rate * dt_used
                };
            }

            let (m_d_new, m_a_new) = (self.donor.mstar, self.accretor_mass_g());
            let s_post_d = eval_star_spin_j(&self.donor);
            let s_post_a = match &self.companion {
                BinaryCompanion::PointMass { .. } => 0.0,
                BinaryCompanion::Star(s2) => eval_star_spin_j(s2),
            };

            let mtr_eff = if self.ignore_rlof_flag {
                0.0
            } else {
                trial_mdot
            };
            let old_mb = self.using_jdot_mb;
            self.fixed_xfer_fraction = acct.fixed_xfer_fraction;
            self.last_mdot = acct;
            self.mtransfer_rate = mtr_eff;
            self.refresh_binary_star_baselines()?;
            let last_jb = self.get_jdot_for_step(
                extras, m_d_new, m_a_new, s_pre_d, s_post_d, am_rem_d, s_pre_a,
                s_post_a, am_rem_a, dt_used, old_mb,
            )?;

            // `#175` (`binary/private/binary_evolve.f90:320-328`): upstream uses a
            // single explicit first-order Euler orbital update (`#160`) and
            // sets `have_to_reduce_timestep_due_to_j = .true.` + returns `retry`
            // only when `J_orb <= 0` (`NaN` propagates into `rl_relative_gap` `#619`).
            let time_step_yr = dt_used / SECYER;
            let j_cur = j_old + last_jb.jdot_total * time_step_yr * SECYER;
            if j_cur <= 0.0 {
                self.have_to_reduce_timestep_due_to_j = true;
                return Ok(SingleTrialOutcome::RetryStep(dt_used));
            }

            // `binary/private/binary_evolve.f90:330-340`: eccentricity is held
            // fixed during `doing_first_model_of_run` with zeroed `edot` terms.
            let (e_cur, last_eb) = if doing_first_model_of_run {
                (e_old, EdotBreakdown::default())
            } else {
                let eb = self.get_edot_for_step(
                    extras, m_d_new, m_a_new, a_old, p_old, e_old,
                )?;
                // `binary_evolve.f90:332-334`: same `time_step*secyer` product,
                // then two separate limit tests (not a clamp).
                let mut e_next = e_old + eb.edot_total * time_step_yr * SECYER;
                if e_next < self.controls.min_eccentricity {
                    e_next = self.controls.min_eccentricity;
                }
                if e_next > self.controls.max_eccentricity {
                    e_next = self.controls.max_eccentricity;
                }
                (e_next, eb)
            };
            let dj_non_ls_accum =
                (last_jb.jdot_total - last_jb.jdot_ls) * dt_used;

            self.angular_momentum_j = j_cur;
            self.eccentricity = e_cur;
            self.jdot = last_jb.jdot_total;
            let [m1_new, m2_new] = self.star_masses_g();
            self.separation =
                separation_from_j_orb(m1_new, m2_new, j_cur, e_cur);
            // `binary_evolve.f90:356-357`.
            if self.separation < self.min_binary_separation {
                self.min_binary_separation = self.separation;
            }
            self.period =
                period_from_separation(m1_new, m2_new, self.separation);
            let r_a_cm = if self.point_mass_i == 2 && self.model_twins_flag {
                star_photosphere_radius_cm(&self.donor)?
            } else {
                self.accretor_radius_cm()?
            };
            let (rl_new, gap_new) = compute_rl_and_gaps(
                m_d_new,
                m_a_new,
                star_photosphere_radius_cm(&self.donor)?,
                r_a_cm,
                self.separation,
                self.eccentricity,
            );
            if !gap_new[0].is_finite() || !gap_new[1].is_finite() {
                // `binary_evolve.f90:372-381` returns `retry`, so the star's
                // `timestep_factor_for_retries` applies (no J reduction flag).
                return Ok(SingleTrialOutcome::RetryStep(dt_used));
            }
            self.rl = rl_new;
            self.rl_relative_gap = gap_new;
            self.step_mtransfer_rate = mtr_eff;
            self.last_mdot = acct;
            self.last_jdot = last_jb;
            self.last_edot = last_eb;

            // `binary_evolve.f90:385-386`: increment `model_number` and `binary_age`
            // inside `binary_evolve_step` before `binary_check_model` and
            // `extras_binary_check_model` run (`restore_snapshot` rewinds on redo/retry).
            self.model_number += 1;
            self.binary_age_yr += dt_used / SECYER;
            self.refresh_binary_star_baselines()?;
            self.refresh_tidal_deformation_hooks(false)?;

            let am_wind_d = if self.donor.mstar_dot < 0.0 {
                am_rem_d
                    * (acct.mdot_system_wind[0] / self.donor.mstar_dot).abs()
            } else {
                0.0
            };
            let am_wind_a = match &self.companion {
                BinaryCompanion::Star(s2) if s2.mstar_dot < 0.0 => am_rem_a,
                _ => 0.0,
            };
            let ext_spin_delta =
                if self.controls.do_jdot_ls && !doing_first_model_of_run {
                    -(am_wind_d + am_wind_a)
                } else {
                    (s_post_d - s_pre_d) + (s_post_a - s_pre_a)
                };
            self.cumulative_j_ext += dj_non_ls_accum + ext_spin_delta;
            (m_d_new, m_a_new, am_rem_a)
        };

        let (ts_m_old, ts_j_old, ts_a_old, ts_e_old, ts_gap_old) = self
            .timestep_old_values([m_d_old, m_a_old], j_old, a_old, e_old, gap_old);
        let ts_ctrl = self.build_ts_ctrl(
            dt_used,
            [m_d_new, m_a_new],
            ts_m_old,
            ts_j_old,
            ts_a_old,
            ts_e_old,
            ts_gap_old,
            env_d_old,
            doing_first_model_of_run,
        );
        let saved_acc = if skip_acc_part2 {
            None
        } else {
            acc_conv.as_ref().map(|conv_a| SavedAccretorTrial {
                conv: *conv_a,
                m_a_old,
                s_pre_a,
                am_rem_a,
                mdot_wind_intrinsic_a: self.last_mdot.mdot_wind_intrinsic[1],
                accreted_material_j: self.last_mdot.accreted_material_j,
                accretion_mode: self.last_mdot.accretion_mode,
                acc_am_div_kep_am: self.last_mdot.acc_am_div_kep_am,
                component_mdot_a: self.last_mdot.component_mdot[1],
            })
        };
        Ok(SingleTrialOutcome::Completed {
            dt_used,
            ts_ctrl,
            donor_conv,
            acc_conv,
            saved_acc,
        })
    }

    pub(crate) fn timestep_old_values(
        &self,
        m_old: [f64; 2],
        j_old: f64,
        a_old: f64,
        e_old: f64,
        gap_old: [f64; 2],
    ) -> ([f64; 2], f64, f64, f64, [f64; 2]) {
        if let Some(po) = self.photo_restart_old_ts {
            let d_idx = self.donor_i - 1;
            let a_idx = 1 - d_idx;
            (
                [po.m_old_by_star[d_idx], po.m_old_by_star[a_idx]],
                po.angular_momentum_j_old,
                po.separation_old,
                po.eccentricity_old,
                [
                    po.rl_relative_gap_old_by_star[d_idx],
                    po.rl_relative_gap_old_by_star[a_idx],
                ],
            )
        } else {
            (m_old, j_old, a_old, e_old, gap_old)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_ts_ctrl(
        &self,
        dt_used: f64,
        m: [f64; 2],
        m_old: [f64; 2],
        j_old: f64,
        a_old: f64,
        e_old: f64,
        gap_old: [f64; 2],
        env_d_old: f64,
        doing_first_model_of_run: bool,
    ) -> BinaryTimestepControls {
        // `binary/private/binary_timestep.f90:123`, with no clamp. `b% env`
        // itself is stored only when `binary_pick_next_timestep` runs
        // (`pick_binary_timestep`), which a terminating trial skips
        // (`run_binary_support.f90:542-544`).
        let env_d_new =
            self.donor.mstar / MSUN - compute_core_masses_msun(&self.donor).0;
        let c = &self.controls;
        BinaryTimestepControls {
            donor_time_step_yr: dt_used / SECYER,
            donor_dt_sec: dt_used,
            max_timestep_sec: self.max_timestep_sec,
            time_delta_coeff: c.time_delta_coeff,
            dt_softening_factor: c.dt_softening_factor,
            rl_relative_gap: self.rl_relative_gap,
            rl_relative_gap_old: gap_old,
            angular_momentum_j: self.angular_momentum_j,
            angular_momentum_j_old: j_old,
            separation: self.separation,
            separation_old: a_old,
            eccentricity: self.eccentricity,
            eccentricity_old: e_old,
            env_donor: env_d_new,
            env_donor_old: env_d_old,
            m,
            m_old,
            is_point_mass_companion: self.point_mass_i != 0,
            doing_first_model_of_run,
            ignore_hard_limits_this_step: self.ignore_hard_limits_this_step,
            fm: c.fm,
            fm_limit: c.fm_limit,
            fr: c.fr,
            fr_limit: c.fr_limit,
            fr_dt_limit: c.fr_dt_limit,
            fj: c.fj,
            fa: c.fa,
            fe: c.fe,
            fe_limit: c.fe_limit,
            fdm: c.fdm,
        }
    }

    #[doc(hidden)]
    pub fn finish_accepted_step(
        &mut self,
        mtransfer_rate_old: f64,
        extras: &mut dyn BinaryExtras,
    ) -> Result<(f64, i32), StarError> {
        // `run_binary_support.f90:654-657`: `extras_binary_finish_step` runs
        // before `binary_finish_step` (so any `set_period_eccentricity` or
        // `set_point_mass_i` called by `finish_step` sets
        // `ignore_hard_limits_this_step = true` for the next step).
        match extras.finish_step(self) {
            BinaryExtrasAction::KeepGoing
            | BinaryExtrasAction::Redo
            | BinaryExtrasAction::Retry => {}
            BinaryExtrasAction::Terminate(reason_str) => {
                self.last_termination_reason = Some(reason_str);
            }
            BinaryExtrasAction::Error(msg) => {
                return Err(StarError::ConvergenceFailure(msg));
            }
        }

        if self.last_termination_reason.is_none() {
            // `binary_finish_step` (`binary/private/binary_evolve.f90:506,
            // 530-531, 566-568`) runs only when the step result is keep_going
            // (`run_binary_support.f90:657`).
            self.env_old_by_star = self.env_by_star;
            self.photo_restart_old_ts = None;
            self.xtra_old = extras.binary_xtra();
            self.change_factor = update_change_factor_after_step(
                self.doing_first_model_of_run,
                self.change_factor,
                mtransfer_rate_old,
                self.mtransfer_rate,
                &self.controls,
            );
            // `run_binary_support.f90:658-660`.
            if self.ce_flag && self.ce.ce_init {
                match self.ce_finish_step(extras)? {
                    BinaryExtrasAction::KeepGoing
                    | BinaryExtrasAction::Redo
                    | BinaryExtrasAction::Retry => {}
                    BinaryExtrasAction::Terminate(reason_str) => {
                        self.last_termination_reason = Some(reason_str);
                    }
                    BinaryExtrasAction::Error(msg) => {
                        return Err(StarError::ConvergenceFailure(msg));
                    }
                }
            }
        }
        // `binary/private/run_binary_support.f90:781`: cleared at the end of
        // the first accepted binary evolutionary step.
        self.doing_first_model_of_run = false;

        // Next suggested timestep matches the next step's `set_star_timesteps`
        // (`binary/private/binary_timestep.f90:54-62`) after `extras.finish_step` may have
        // updated `max_timestep_sec` or a star's `dt_next`.
        let star_next = match &self.companion {
            BinaryCompanion::PointMass { .. } => self.donor.dt_next,
            // `binary/private/binary_timestep.f90:54-62` (`binary_timestep.o:0xe6e`):
            // `minsd %xmm1(s1% dt_next), %xmm2(s2% dt_next)`.
            BinaryCompanion::Star(s2) => {
                spyres_autodiff::f_min_mesa(s2.dt_next, self.donor.dt_next)
            }
        };
        let (next_dt, reason) = if self.max_timestep_sec <= star_next {
            (self.max_timestep_sec, self.dt_why_reason)
        } else {
            (star_next, B_TLIM_COMP)
        };
        Ok((next_dt, reason))
    }

    pub(crate) fn record_retry_holds(&self, holds: &mut [(i64, i64); 2]) {
        let upd = |slot: &mut (i64, i64), s: &StarModel| {
            let sh = &s.aux.step_hist;
            slot.0 = slot.0.max(sh.model_number_for_last_retry);
            slot.1 = slot.1.max(sh.timestep_hold);
        };
        let d_idx = (self.donor_i - 1).min(1);
        upd(&mut holds[d_idx], &self.donor);
        if let BinaryCompanion::Star(ref s2) = self.companion {
            upd(&mut holds[1 - d_idx], s2);
        }
    }

    pub(crate) fn apply_retry_holds(&mut self, holds: &[(i64, i64); 2]) {
        let app = |s: &mut StarModel, slot: (i64, i64)| {
            let sh = &mut s.aux.step_hist;
            sh.model_number_for_last_retry =
                sh.model_number_for_last_retry.max(slot.0);
            sh.timestep_hold = sh.timestep_hold.max(slot.1);
        };
        let d_idx = (self.donor_i - 1).min(1);
        app(&mut self.donor, holds[d_idx]);
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            app(s2, holds[1 - d_idx]);
        }
    }
}

/// The state a try leaves for the rotation part of upstream's redo: each star's
/// `omega` and the binary quantities the Roche hooks read.
pub(crate) struct RedoRotationEnd {
    omega_donor: Vec<f64>,
    omega_accretor: Option<Vec<f64>>,
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    rl: [f64; 2],
    period: f64,
}

impl BinarySystem {
    pub(crate) fn capture_redo_rotation_end(&self) -> RedoRotationEnd {
        RedoRotationEnd {
            omega_donor: self.donor.omega.clone(),
            omega_accretor: match &self.companion {
                BinaryCompanion::Star(s2) => Some(s2.omega.clone()),
                BinaryCompanion::PointMass { .. } => None,
            },
            m_donor: self.donor.mstar,
            m_accretor: self.accretor_mass_g(),
            separation: self.separation,
            rl: self.rl,
            period: self.period,
        }
    }

    /// The rotation part of upstream's implicit-loop redo. `star_prepare_to_redo`
    /// runs before `binary_prepare_to_redo` (`binary/private/run_binary_support.f90:584-597`),
    /// so in its `set_current_to_old` (`star/private/evolve.f90:2171`,
    /// `star/private/evolve_support.f90:205-219`) the Roche hooks still see the
    /// binary as the try left it and `use_xh_to_update_i_rot` blends with the
    /// try's final `omega`, then `omega = j_rot/i_rot`. The restored snapshot
    /// supplies `xh` and `j_rot = j_rot_old`.
    pub(crate) fn apply_redo_rotation(
        &mut self,
        end: &RedoRotationEnd,
        skip_accretor: bool,
    ) -> Result<(), StarError> {
        let c = &self.controls;
        if c.use_tidal_deformation {
            self.donor.aux.tidal_deformation =
                Some(crate::physics::roche_deformation::BinaryTidalDeformationHook::new_handle(
                    end.m_donor,
                    end.m_accretor,
                    end.separation,
                    end.rl[0],
                    end.period,
                    c.f_sync_switch_from_rot_defor,
                    c.f_sync_switch_width,
                    c.f_sync_switch_lim,
                )?);
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.aux.tidal_deformation =
                    Some(crate::physics::roche_deformation::BinaryTidalDeformationHook::new_handle(
                        end.m_accretor,
                        end.m_donor,
                        end.separation,
                        end.rl[1],
                        end.period,
                        c.f_sync_switch_from_rot_defor,
                        c.f_sync_switch_width,
                        c.f_sync_switch_lim,
                    )?);
            }
        }
        let redo = |s: &mut spyres_star::StarModel, om_end: &[f64]| {
            if s.controls.rotation_flag && om_end.len() >= s.nz {
                s.omega[..s.nz].copy_from_slice(&om_end[..s.nz]);
                spyres_star::hydro::rotation::use_xh_to_update_i_rot(s);
                for k in 0..s.nz {
                    s.omega[k] = s.j_rot[k] / s.aux.i_rot[k];
                }
                // `total_angular_momentum` (`evolve_support.f90:219`) is not
                // stored here: `set_start_of_step_info` sets it again before
                // it is read (`star/private/evolve.f90:1773`), and storing it
                // would reach `total_angular_momentum_old` on a retry (see
                // `spyres_star::evolve::evolve::do_step_part1_rotation`).
            }
        };
        redo(&mut self.donor, &end.omega_donor);
        if !skip_accretor {
            if let (BinaryCompanion::Star(ref mut s2), Some(om)) =
                (&mut self.companion, end.omega_accretor.as_deref())
            {
                redo(s2, om);
            }
        }
        self.refresh_tidal_deformation_hooks(false)
    }
}
