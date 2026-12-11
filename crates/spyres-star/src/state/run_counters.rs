// SPDX-License-Identifier: GPL-3.0-or-later
//! Run-level step, solver and `set_vars` counters read by `history_getval`
//! (`star/private/history.f90:1512-1579, 2288, 2741, 2817-2830`).
//!
//! The fields are components of `star_info` declared in
//! `star_data/public/star_data_step_input.inc:111-122, 177-179` and
//! `star_data/public/star_data_step_work.inc:877, 912, 1152-1155`. They live in
//! the static `star_handles` array (`star_data/public/star_data_def.f90:110`),
//! so the ones upstream never assigns before they are first read hold zero.
//! `num_solver_setvars` is `aux.num_solver_setvars`.
//! Every increment site keeps upstream's file and line in its comment.

use std::sync::OnceLock;
use std::time::Instant;

/// `system_clock` rate for an `integer(i8)` count under gfortran: ticks are
/// nanoseconds (`evolve.f90:299, 363`).
const SYSTEM_CLOCK_RATE_I8: i64 = 1_000_000_000;

/// Outcome of `do_step_part1` or `do_step_part2` as counted by
/// `do_evolve_step_part1` / `do_evolve_step_part2`
/// (`star/private/evolve.f90:71-82, 482-494`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepPartResult {
    /// `keep_going` or `terminate`.
    Finished,
    /// `redo`.
    Redo,
    /// `retry`.
    Retry,
}

/// Run counters kept on [`crate::state::model::StarModel`] for the history
/// columns of `history_getval`.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RunCounters {
    /// `s% total_num_solver_relax_iterations`.
    pub total_num_solver_relax_iterations: i64,
    /// `s% total_num_solver_calls_converged`.
    pub total_num_solver_calls_converged: i64,
    /// `s% total_num_solver_relax_calls_made`.
    pub total_num_solver_relax_calls_made: i64,
    /// `s% total_num_solver_relax_calls_converged`.
    pub total_num_solver_relax_calls_converged: i64,
    /// `s% num_skipped_setvars`.
    pub num_skipped_setvars: i64,
    /// `s% num_setvars`.
    pub num_setvars: i64,
    /// `s% total_step_attempts`.
    pub total_step_attempts: i64,
    /// `s% total_relax_step_attempts`.
    pub total_relax_step_attempts: i64,
    /// `s% total_step_retries`.
    pub total_step_retries: i64,
    /// `s% total_relax_step_retries`.
    pub total_relax_step_retries: i64,
    /// `s% total_step_redos`.
    pub total_step_redos: i64,
    /// `s% total_relax_step_redos`.
    pub total_relax_step_redos: i64,
    /// `s% total_steps_finished`.
    pub total_steps_finished: i64,
    /// `s% total_relax_steps_finished`.
    pub total_relax_steps_finished: i64,
    /// `s% k_for_test_CpT_absMdot_div_L` (1-based; `0` until `do_adjust_mass`
    /// first sets it, `star/private/adjust_mass.f90:214, 350-358`). An
    /// integer as upstream: `test_set_undefined` stores `-999`
    /// (`star/private/evolve.f90:112`). Not written to photos
    /// (`photo_out.f90:100-120`).
    #[serde(skip)]
    pub k_for_test_cpt_absmdot_div_l: i64,
    /// `s% max_QHSE_time_scale`: declared but never assigned in
    /// `star/private/`, so it stays `0` (`star_data_step_work.inc:912`).
    pub max_qhse_time_scale: f64,
    /// `s% starting_system_clock_time` in nanoseconds of this process's
    /// monotonic clock (`evolve.f90:363-365`). Wall-clock state is not
    /// written to photos (`star/private/photo_out.f90:100-120`).
    #[serde(skip)]
    pub starting_system_clock_time: i64,
    /// `s% total_elapsed_time` in seconds (`evolve.f90:725-728`).
    #[serde(skip)]
    pub total_elapsed_time: f64,
}

/// `call system_clock(time0)` for an `integer(i8)` count: nanoseconds since a
/// process-wide monotonic origin.
fn system_clock_i8() -> i64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let ns = ORIGIN.get_or_init(Instant::now).elapsed().as_nanos();
    i64::try_from(ns).unwrap_or(i64::MAX)
}

impl RunCounters {
    /// `do_evolve_step_part1` after `do_step_part1` returns
    /// (`star/private/evolve.f90:72-82`).
    pub fn count_step_part1(&mut self, doing_relax: bool, r: StepPartResult) {
        self.total_step_attempts += 1;
        if doing_relax {
            self.total_relax_step_attempts += 1;
        }
        match r {
            StepPartResult::Redo => self.count_redo(doing_relax),
            StepPartResult::Retry => self.count_retry(doing_relax),
            StepPartResult::Finished => {}
        }
    }

    /// `do_evolve_step_part2` after `do_step_part2` returns
    /// (`star/private/evolve.f90:482-494`).
    pub fn count_step_part2(&mut self, doing_relax: bool, r: StepPartResult) {
        match r {
            StepPartResult::Redo => self.count_redo(doing_relax),
            StepPartResult::Retry => self.count_retry(doing_relax),
            StepPartResult::Finished => {
                self.total_steps_finished += 1;
                if doing_relax {
                    self.total_relax_steps_finished += 1;
                }
            }
        }
    }

    const fn count_redo(&mut self, doing_relax: bool) {
        self.total_step_redos += 1;
        if doing_relax {
            self.total_relax_step_redos += 1;
        }
    }

    const fn count_retry(&mut self, doing_relax: bool) {
        self.total_step_retries += 1;
        if doing_relax {
            self.total_relax_step_retries += 1;
        }
    }

    /// The counters after `do_solver_converge` or `do_rsp_step` in
    /// `do_struct_burn_mix` (`star/private/struct_burn_mix.f90:55-60, 175-187`);
    /// `total_num_solver_iterations` and `total_num_solver_calls_made` are
    /// counted on [`crate::state::model::StarModel`]. The `RSP` branch passes
    /// `doing_relax = false`: it skips the relax counters (`:53-61`).
    pub const fn count_solver_call(
        &mut self,
        doing_relax: bool,
        num_solver_iterations: i64,
        converged: bool,
    ) {
        if converged {
            self.total_num_solver_calls_converged += 1;
        }
        if doing_relax {
            self.total_num_solver_relax_iterations += num_solver_iterations;
            self.total_num_solver_relax_calls_made += 1;
            if converged {
                self.total_num_solver_relax_calls_converged += 1;
            }
        }
    }

    /// `call system_clock(time0, clock_rate)` and
    /// `s% starting_system_clock_time = time0` on the first model of a run
    /// (`star/private/evolve.f90:363-365`).
    pub fn start_system_clock(&mut self) {
        self.starting_system_clock_time = system_clock_i8();
    }

    /// `s% total_elapsed_time = dble(time0 - s% starting_system_clock_time)/
    /// dble(clock_rate)` after `do_report` (`star/private/evolve.f90:725-728`).
    pub fn set_total_elapsed_time(&mut self) {
        let time0 = system_clock_i8();
        self.total_elapsed_time = (time0 - self.starting_system_clock_time)
            as f64
            / SYSTEM_CLOCK_RATE_I8 as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::{RunCounters, StepPartResult};

    #[test]
    fn step_counts_follow_do_evolve_step_part1_and_part2() {
        let mut c = RunCounters::default();
        c.count_step_part1(false, StepPartResult::Finished);
        c.count_step_part2(false, StepPartResult::Retry);
        c.count_step_part1(true, StepPartResult::Redo);
        c.count_step_part1(true, StepPartResult::Finished);
        c.count_step_part2(true, StepPartResult::Finished);
        assert_eq!(c.total_step_attempts, 3);
        assert_eq!(c.total_relax_step_attempts, 2);
        assert_eq!(c.total_step_retries, 1);
        assert_eq!(c.total_relax_step_retries, 0);
        assert_eq!(c.total_step_redos, 1);
        assert_eq!(c.total_relax_step_redos, 1);
        assert_eq!(c.total_steps_finished, 1);
        assert_eq!(c.total_relax_steps_finished, 1);
    }

    #[test]
    fn solver_counts_follow_struct_burn_mix() {
        let mut c = RunCounters::default();
        c.count_solver_call(false, 4, true);
        c.count_solver_call(true, 7, false);
        c.count_solver_call(true, 3, true);
        assert_eq!(c.total_num_solver_calls_converged, 2);
        assert_eq!(c.total_num_solver_relax_iterations, 10);
        assert_eq!(c.total_num_solver_relax_calls_made, 2);
        assert_eq!(c.total_num_solver_relax_calls_converged, 1);
    }
}
