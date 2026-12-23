// SPDX-License-Identifier: GPL-3.0-or-later
//! Run timing: the `s% time_*` accumulators of `star_info`, the
//! `timing_num_*` call counters, and the `s% job%` step-loop clocks that
//! `first_model_for_timing` starts (`star_data/public/star_data_step_work.inc`,
//! `star/job/star_job_ctrls_io.f90`), with `start_time`, `update_time` and
//! `total_times` (`star/private/star_utils.f90:1869-1914`) and `show_times`
//! (`star/job/run_star_support.f90:1159-1257`).
//!
//! The values are wall-clock times, written to the terminal only: no history,
//! profile or model column reads them, so they never change a result.

use std::sync::OnceLock;
use std::time::Instant;

/// One `s% time_*` accumulator of `total_times`
/// (`star/private/star_utils.f90:1896-1914`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeBucket {
    /// `time_remesh`.
    Remesh,
    /// `time_adjust_mass`.
    AdjustMass,
    /// `time_conv_premix`.
    ConvPremix,
    /// `time_element_diffusion`.
    ElementDiffusion,
    /// `time_struct_burn_mix`.
    StructBurnMix,
    /// `time_solver_matrix`.
    SolverMatrix,
    /// `time_solve_burn`.
    SolveBurn,
    /// `time_solve_omega_mix`.
    SolveOmegaMix,
    /// `time_eos`.
    Eos,
    /// `time_neu_kap`.
    NeuKap,
    /// `time_nonburn_net`.
    NonburnNet,
    /// `time_mlt`.
    Mlt,
    /// `time_set_hydro_vars`.
    SetHydroVars,
    /// `time_set_mixing_info`.
    SetMixingInfo,
}

/// The timing state of one star (`s% doing_timing`, `s% time_*`,
/// `s% timing_num_*` and the `s% job%` clocks).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StarTiming {
    /// `s% doing_timing`.
    pub doing_timing: bool,
    /// `s% time_evolve_step` (zeroed and summed upstream, never added to).
    pub time_evolve_step: f64,
    /// `s% time_remesh`.
    pub time_remesh: f64,
    /// `s% time_adjust_mass`.
    pub time_adjust_mass: f64,
    /// `s% time_conv_premix`.
    pub time_conv_premix: f64,
    /// `s% time_element_diffusion`.
    pub time_element_diffusion: f64,
    /// `s% time_struct_burn_mix`.
    pub time_struct_burn_mix: f64,
    /// `s% time_solver_matrix`.
    pub time_solver_matrix: f64,
    /// `s% time_solve_mix` (summed upstream, never added to).
    pub time_solve_mix: f64,
    /// `s% time_solve_burn`.
    pub time_solve_burn: f64,
    /// `s% time_solve_omega_mix`.
    pub time_solve_omega_mix: f64,
    /// `s% time_eos`.
    pub time_eos: f64,
    /// `s% time_neu_kap`.
    pub time_neu_kap: f64,
    /// `s% time_nonburn_net`.
    pub time_nonburn_net: f64,
    /// `s% time_mlt`.
    pub time_mlt: f64,
    /// `s% time_set_hydro_vars`.
    pub time_set_hydro_vars: f64,
    /// `s% time_set_mixing_info`.
    pub time_set_mixing_info: f64,
    /// `s% time_total`.
    pub time_total: f64,
    /// `s% timing_num_get_eos_calls`.
    pub timing_num_get_eos_calls: i64,
    /// `s% timing_num_solve_eos_calls`.
    pub timing_num_solve_eos_calls: i64,
    /// `s% timing_num_get_kap_calls`.
    pub timing_num_get_kap_calls: i64,
    /// `s% job% time0_initial`.
    pub time0_initial: i64,
    /// `s% job% time0_extra`.
    pub time0_extra: i64,
    /// `s% job% before_step_timing`.
    pub before_step_timing: f64,
    /// `s% job% step_loop_timing`.
    pub step_loop_timing: f64,
    /// `s% job% after_step_timing`.
    pub after_step_timing: f64,
    /// `s% job% check_before_step_timing`.
    pub check_before_step_timing: f64,
    /// `s% job% check_step_loop_timing`.
    pub check_step_loop_timing: f64,
    /// `s% job% check_after_step_timing`.
    pub check_after_step_timing: f64,
    /// `s% job% check_time_start`.
    pub check_time_start: f64,
    /// `s% job% elapsed_time`.
    pub elapsed_time: f64,
}

/// `count_rate` of `system_clock` for an `integer(i8)` count in gfortran:
/// nanoseconds.
pub const CLOCK_RATE: i64 = 1_000_000_000;

/// `call system_clock(count)` with an `integer(i8)` count: nanoseconds
/// since the first call in the process.
#[must_use]
pub fn system_clock() -> i64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let ns = ORIGIN.get_or_init(Instant::now).elapsed().as_nanos();
    i64::try_from(ns).unwrap_or(i64::MAX)
}

/// `dble(time1 - time0)/clock_rate` in seconds.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn seconds_between(time0: i64, time1: i64) -> f64 {
    (time1 - time0) as f64 / CLOCK_RATE as f64
}

impl StarTiming {
    /// `total_times` (`star/private/star_utils.f90:1896-1914`).
    #[must_use]
    pub fn total_times(&self) -> f64 {
        self.time_evolve_step
            + self.time_remesh
            + self.time_adjust_mass
            + self.time_conv_premix
            + self.time_element_diffusion
            + self.time_struct_burn_mix
            + self.time_solver_matrix
            + self.time_solve_mix
            + self.time_solve_burn
            + self.time_solve_omega_mix
            + self.time_eos
            + self.time_neu_kap
            + self.time_nonburn_net
            + self.time_mlt
            + self.time_set_hydro_vars
            + self.time_set_mixing_info
    }

    /// `start_time(s, time0, total_all_before)`
    /// (`star/private/star_utils.f90:1869-1877`): `None` unless
    /// `doing_timing`.
    #[must_use]
    pub fn start_time(&self) -> Option<(i64, f64)> {
        if !self.doing_timing {
            return None;
        }
        let total_all_before = self.total_times();
        Some((system_clock(), total_all_before))
    }

    /// `update_time(s, time0, total_all_before, total)`
    /// (`star/private/star_utils.f90:1880-1893`): adds the time since
    /// `start` to `bucket`, less the time the nested timers recorded.
    pub fn update_time(
        &mut self,
        start: Option<(i64, f64)>,
        bucket: TimeBucket,
    ) {
        if !self.doing_timing {
            return;
        }
        let Some((time0, total_all_before)) = start else {
            return;
        };
        let time1 = system_clock();
        let other_stuff = self.total_times() - total_all_before;
        let dt = seconds_between(time0, time1) - other_stuff;
        *self.bucket_mut(bucket) += dt;
    }

    fn bucket_mut(&mut self, bucket: TimeBucket) -> &mut f64 {
        match bucket {
            TimeBucket::Remesh => &mut self.time_remesh,
            TimeBucket::AdjustMass => &mut self.time_adjust_mass,
            TimeBucket::ConvPremix => &mut self.time_conv_premix,
            TimeBucket::ElementDiffusion => &mut self.time_element_diffusion,
            TimeBucket::StructBurnMix => &mut self.time_struct_burn_mix,
            TimeBucket::SolverMatrix => &mut self.time_solver_matrix,
            TimeBucket::SolveBurn => &mut self.time_solve_burn,
            TimeBucket::SolveOmegaMix => &mut self.time_solve_omega_mix,
            TimeBucket::Eos => &mut self.time_eos,
            TimeBucket::NeuKap => &mut self.time_neu_kap,
            TimeBucket::NonburnNet => &mut self.time_nonburn_net,
            TimeBucket::Mlt => &mut self.time_mlt,
            TimeBucket::SetHydroVars => &mut self.time_set_hydro_vars,
            TimeBucket::SetMixingInfo => &mut self.time_set_mixing_info,
        }
    }

    /// `if (s% doing_timing) s% timing_num_get_eos_calls += 1`
    /// (`star/private/eos_support.f90:68`).
    pub fn count_get_eos(&mut self) {
        if self.doing_timing {
            self.timing_num_get_eos_calls += 1;
        }
    }

    /// `if (s% doing_timing) s% timing_num_solve_eos_calls += 1`
    /// (`star/private/eos_support.f90:174, 215, 299`).
    pub fn count_solve_eos(&mut self) {
        if self.doing_timing {
            self.timing_num_solve_eos_calls += 1;
        }
    }

    /// `if (s% doing_timing) s% timing_num_get_kap_calls += 1`
    /// (`star/private/kap_support.f90:255`).
    pub fn count_get_kap(&mut self) {
        if self.doing_timing {
            self.timing_num_get_kap_calls += 1;
        }
    }

    /// The `doing_timing` start of `before_step_loop`
    /// (`star/job/run_star_support.f90:527-543`), with
    /// `s% job% first_model_for_timing`.
    pub fn before_step_loop_start(
        &mut self,
        model_number: i64,
        first_model_for_timing: i64,
    ) {
        if first_model_for_timing >= 0
            && model_number >= first_model_for_timing
            && !self.doing_timing
        {
            self.doing_timing = true;
            println!(" start timing {model_number:>11}");
            println!();
            let time0 = system_clock();
            self.time0_initial = time0;
            self.step_loop_timing = 0.0;
            self.after_step_timing = 0.0;
            self.before_step_timing = 0.0;
        }
        if self.doing_timing {
            self.time0_extra = system_clock();
            self.check_time_start = self.total_times();
        }
    }

    /// The `doing_timing` end of `before_step_loop`
    /// (`star/job/run_star_support.f90:642-655`).
    pub fn before_step_loop_end(&mut self) {
        if !self.doing_timing {
            return;
        }
        let time1_extra = system_clock();
        self.before_step_timing +=
            seconds_between(self.time0_extra, time1_extra);
        let check_time_end = self.total_times();
        self.check_before_step_timing += check_time_end - self.check_time_start;
        self.time0_extra = time1_extra;
        self.check_time_start = check_time_end;
    }

    /// The `doing_timing` start of `after_step_loop`
    /// (`star/job/run_star_support.f90:678-687`).
    pub fn after_step_loop_start(&mut self) {
        if !self.doing_timing {
            return;
        }
        let time1_extra = system_clock();
        self.step_loop_timing += seconds_between(self.time0_extra, time1_extra);
        let check_time_end = self.total_times();
        self.check_step_loop_timing += check_time_end - self.check_time_start;
        self.time0_extra = time1_extra;
        self.check_time_start = check_time_end;
    }

    /// The `doing_timing` end of `do_evolve_one_step`
    /// (`star/job/run_star_support.f90:266-273`).
    pub fn evolve_one_step_end(&mut self) {
        if !self.doing_timing {
            return;
        }
        let time1_extra = system_clock();
        self.after_step_timing +=
            seconds_between(self.time0_extra, time1_extra);
        let check_time_end = self.total_times();
        self.check_after_step_timing += check_time_end - self.check_time_start;
    }

    /// `after_evolve_loop`'s `elapsed_time`
    /// (`star/job/run_star_support.f90:856-861`); `true` when `show_times`
    /// is to be written.
    pub fn after_evolve_loop(&mut self) -> bool {
        if !self.doing_timing {
            return false;
        }
        self.elapsed_time = seconds_between(self.time0_initial, system_clock());
        true
    }
}

/// The counts `show_times` writes before the timers
/// (`star/job/run_star_support.f90:1177-1190`).
#[derive(Debug, Clone)]
pub struct ShowTimesCounts<'a> {
    /// `s% nz`.
    pub nz: usize,
    /// `s% nvar_total`.
    pub nvar_total: usize,
    /// `trim(s% net_name)`.
    pub net_name: &'a str,
    /// `s% species`.
    pub species: usize,
    /// `s% total_num_solver_iterations`.
    pub total_num_solver_iterations: usize,
}

/// `show_times` (`star/job/run_star_support.f90:1159-1257`), returning its
/// lines. Sets `time_total`.
#[must_use]
pub fn show_times(t: &mut StarTiming, c: &ShowTimesCounts<'_>) -> Vec<String> {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let a50i18 = |name: &str, v: i64| format!("{name:>50}{v:>18}");
    let omp_num_threads = spyres_utils::utils_extra::utils_omp_get_max_threads();
    t.time_total = t.check_before_step_timing
        + t.check_step_loop_timing
        + t.check_after_step_timing;
    let mut out = vec![String::new()];
    let to_i = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
    out.push(a50i18("nz", to_i(c.nz)));
    out.push(a50i18("nvar_total", to_i(c.nvar_total)));
    out.push(a50i18(
        &format!("{} species", c.net_name.trim_end()),
        to_i(c.species),
    ));
    out.push(a50i18(
        "total_num_solver_iterations",
        to_i(c.total_num_solver_iterations),
    ));
    out.push(a50i18(
        "timing_num_get_eos_calls",
        t.timing_num_get_eos_calls,
    ));
    out.push(a50i18(
        "timing_num_solve_eos_calls",
        t.timing_num_solve_eos_calls,
    ));
    out.push(a50i18(
        "timing_num_get_kap_calls",
        t.timing_num_get_kap_calls,
    ));
    out.push(String::new());
    out.push(a50i18("threads", i64::from(omp_num_threads)));

    // `save1` (`:1258-1268` is the contained subroutine): append the item
    // and add it to the running total.
    let mut names: Vec<&str> = Vec::new();
    let mut values: Vec<f64> = Vec::new();
    let mut total = 0.0_f64;
    let items = [
        ("remesh", t.time_remesh),
        ("adjust_mass", t.time_adjust_mass),
        ("conv_premix", t.time_conv_premix),
        ("element_diffusion", t.time_element_diffusion),
        ("burn", t.time_solve_burn),
        ("mix", t.time_solve_mix),
        ("solve", t.time_struct_burn_mix),
        ("matrix", t.time_solver_matrix),
        ("omega_mix", t.time_solve_omega_mix),
        ("eos", t.time_eos),
        ("neu_and_kap", t.time_neu_kap),
        ("net", t.time_nonburn_net),
        ("mlt", t.time_mlt),
        ("hydro_vars", t.time_set_hydro_vars),
        ("mixing_info", t.time_set_mixing_info),
        ("evolve_step", t.time_evolve_step),
    ];
    for (name, v) in items {
        names.push(name);
        values.push(v);
        total += v;
    }
    let run1 = t.elapsed_time - total;
    names.push("run1_star");
    values.push(run1);
    total += run1;
    names.push("total");
    values.push(total);

    let num_items = values.len();
    let index = spyres_num::search::qsort_index(&values);
    out.push(String::new());
    out.push(String::new());
    for i in 1..=num_items {
        let j = index[num_items - i];
        if values[j] == 0.0 {
            continue;
        }
        out.push(format!(
            "{:>50}{}{}",
            names[j],
            f9_3(values[j]),
            f9_3(values[j] / total)
        ));
        if j + 1 == num_items {
            out.push(String::new());
        }
    }

    if t.step_loop_timing / t.elapsed_time < 0.9 {
        out.push(String::new());
        out.push(String::new());
        for (name, v) in [
            ("before_step", t.before_step_timing),
            ("step_loop", t.step_loop_timing),
            ("after_step", t.after_step_timing),
        ] {
            out.push(format!("{}{}", a55(name), d26_16(v / t.elapsed_time)));
        }
        out.push(String::new());
    }
    out.push(String::new());
    out.push(String::new());
    out
}

/// Fortran `f9.3` (asterisks on overflow).
fn f9_3(x: f64) -> String {
    let s = format!("{x:9.3}");
    if s.len() > 9 {
        "*".repeat(9)
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `update_time` adds nothing unless `doing_timing`, and a nested timer's
    /// time is not counted twice (`star/private/star_utils.f90:1880-1893`).
    #[test]
    fn update_time_counts_only_while_timing_and_excludes_nested_time() {
        let mut t = StarTiming::default();
        let s = t.start_time();
        t.update_time(s, TimeBucket::Eos);
        assert!(s.is_none());
        assert_eq!(t.time_eos.to_bits(), 0.0_f64.to_bits());

        t.doing_timing = true;
        let outer = t.start_time();
        // A nested timer records 1000 s while the outer one runs; the outer
        // bucket gets its elapsed time less those 1000 s.
        t.time_eos += 1.0e3;
        t.update_time(outer, TimeBucket::StructBurnMix);
        assert!(t.time_struct_burn_mix < -999.0, "outer excludes nested time");
        assert!(t.time_struct_burn_mix >= -1000.0);
    }

    /// `before_step_loop` starts timing at `first_model_for_timing` with
    /// its zeroed step-loop clocks (`star/job/run_star_support.f90:527-543`).
    #[test]
    fn timing_starts_at_first_model_for_timing() {
        let mut t = StarTiming::default();
        t.before_step_loop_start(4, 5);
        assert!(!t.doing_timing);
        t.before_step_loop_start(5, 5);
        assert!(t.doing_timing);
        t.before_step_loop_end();
        t.after_step_loop_start();
        t.evolve_one_step_end();
        assert!(t.after_evolve_loop());
        let lines = show_times(
            &mut t,
            &ShowTimesCounts {
                nz: 10,
                nvar_total: 3,
                net_name: "basic.net",
                species: 8,
                total_num_solver_iterations: 2,
            },
        );
        assert_eq!(lines[1], format!("{:>50}{:>18}", "nz", 10));
        assert_eq!(lines[3], format!("{:>50}{:>18}", "basic.net species", 8));
    }
}
