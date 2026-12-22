// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-track [`StarExtras`] implementation and adaptive age/chi-squared
//! evaluation controller (`astero/private/extras_support.f90:56-669,1012-1115`,
//! `astero/private/astero_run_support.f90:745-753`).

use std::path::Path;

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::SECYER;
use spyres_star::controls::StarError;
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::io::report::{
    cached_photosphere_info, eval_astero_report_scalars,
};
use spyres_star::solver::progress::{fmt1, fmt2, fmt_ints};
use spyres_star::state::core_boundaries::compute_power_categories;
use spyres_star::state::model::StarModel;

use crate::eval::mode_scan::scan_and_save_mode_at_number;
use crate::eval::sample::{
    eval_spectro_and_delta_nu_chi2, AsteroSampleResult,
};
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use crate::search::best_report::write_best_model_artifacts;
use crate::search::driver::AsteroCaseHooks;

/// Sentinel $\chi^2$ returned to optimization drivers when an evolutionary
/// track finishes without accepting any model (`simplex_f = 1d99` in
/// `astero/private/astero_run_support.f90:745,751`).
pub(crate) const FAILED_TRACK_CHI2: f64 = 1.0e99;

#[doc(hidden)]
pub struct AsteroTrackExtras<'a, 'h> {
    pub(crate) ctrl: &'a AsteroSearchControls,
    /// The case's own `set_constraint_value` (and `set_param`).
    pub(crate) hooks: Option<&'h mut dyn AsteroCaseHooks>,
    pub(crate) after_evolve_termination: Option<String>,
    pub(crate) params: AsteroParamSet,
    pub(crate) sample_number: usize,
    pub(crate) case_dir: &'a Path,
    pub(crate) output_root: &'a Path,
    /// Whether `save_best_info` (`astero/private/extras_support.f90:840`)
    /// writes priority-3 profiles into `<output_root>/<log_directory>/`.
    pub(crate) write_profiles_enabled: bool,
    pub(crate) best_sample: Option<AsteroSampleResult>,
    /// Diagnostic label for a termination returned by
    /// `do_astero_extras_check_model` (`astero/private/extras_support.f90:56-669`),
    /// which returns `terminate` with `s% termination_code == 0` so
    /// `termination_code_string_okay` (`star/job/run_star_support.f90:828-843`)
    /// still saves `final.mod` and termination photos.
    pub(crate) astero_termination_reason: Option<String>,
    /// Averages over the best samples of earlier tracks
    /// (`set_sample_averages`).
    pub(crate) averages: SampleAverages,
    /// `num_chi2_too_big`.
    pub(crate) bad_count: usize,
    pub(crate) astero_using_revised_max_yr_dt: bool,
    pub(crate) astero_revised_max_yr_dt: f64,
    pub(crate) astero_max_dt_next: f64,
    /// Current `constraint_value(i)` buffer initialized to `0.0` matching
    /// `astero/private/astero_run_support.f90:165`.
    pub(crate) constraint_values: [f64; MAX_CONSTRAINTS],
    /// Model number already checked by `extras_check_model` (`None` if not yet
    /// checked or after `Redo`), so `extras_after_evolve` only evaluates the
    /// final model when termination preempted `extras_check_model`.
    pub(crate) checked_model_number: Option<usize>,
    pub(crate) eval_error: Option<StarError>,
    pub(crate) just_call_my_extras: bool,
    pub(crate) current_chi2: f64,
    pub(crate) current_delta_nu_model: f64,
    pub(crate) current_surf_coef1: f64,
    pub(crate) current_surf_coef2: f64,
    /// Last evaluated module `model_order` and `model_ratios_*` state for
    /// `show_best` (`astero_def.f90:1371-1420`, never reset by
    /// `set_current_from_best` before `show_best` at `astero_run_support.f90:250-253`).
    pub(crate) module_ratios: Option<AsteroSampleResult>,
}

/// Averages of age and model number over the best-$\chi^2$ samples of the
/// tracks evaluated so far (`set_sample_averages`,
/// `astero/private/astero_run_support.f90:1045-1102`).
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct SampleAverages {
    /// `avg_age_top_samples` (yr).
    pub age: f64,
    /// `avg_age_sigma` (yr).
    pub age_sigma: f64,
    /// `avg_model_number_top_samples`.
    pub model_number: f64,
    /// `avg_model_number_sigma`.
    pub model_number_sigma: f64,
}

impl SampleAverages {
    /// Too few samples for averages: every limit is `1d99` (`:1053-1058`).
    pub const NONE: Self = Self {
        age: 1.0e99,
        age_sigma: 1.0e99,
        model_number: 1.0e99,
        model_number_sigma: 1.0e99,
    };

    /// `set_sample_averages` over `samples` in evaluation order.
    #[doc(hidden)]
    pub fn from_samples(
        samples: &[AsteroSampleResult],
        ctrl: &AsteroSearchControls,
    ) -> Self {
        let n = samples.len().min(ctrl.max_num_samples_for_avg);
        if n < ctrl.min_num_samples_for_avg.max(2) {
            return Self::NONE;
        }
        // `set_sample_index_by_chi2`: samples in increasing chi^2.
        let mut order: Vec<usize> = (0..samples.len()).collect();
        order.sort_by(|&a, &b| samples[a].chi2.total_cmp(&samples[b].chi2));
        let (mut age, mut age2, mut mn, mut mn2) = (0.0, 0.0, 0.0, 0.0);
        for &j in &order[..n] {
            let a = samples[j].age_yr;
            let m = samples[j].model_number as f64;
            age += a;
            age2 += a * a;
            mn += m;
            mn2 += m * m;
        }
        let nf = n as f64;
        let age_sigma =
            f_max_mesa((age2 - age * age / nf) / (nf - 1.0), 0.0).sqrt();
        let model_number_sigma =
            f_max_mesa((mn2 - mn * mn / nf) / (nf - 1.0), 0.0).sqrt();
        Self {
            age: age / nf,
            age_sigma,
            model_number: mn / nf,
            model_number_sigma,
        }
    }
}

/// Formats `x` with gfortran's `F20.10` edit descriptor under `-fno-sign-zero`
/// (`extras_support.f90:97, 104, 136`).
fn format_f20_10(x: f64) -> String {
    if x.is_nan() {
        return format!("{:>20}", "NaN");
    }
    if x.is_infinite() {
        let s = if x > 0.0 { "Infinity" } else { "-Infinity" };
        return format!("{s:>20}");
    }
    let mut s = format!("{:.10}", x.abs());
    let rounds_to_zero = s.chars().all(|c| c == '0' || c == '.');
    if x.is_sign_negative() && !rounds_to_zero {
        s.insert(0, '-');
    }
    if s.len() > 20 {
        "*".repeat(20)
    } else {
        format!("{s:>20}")
    }
}

/// Prints `write(*,'(a40,i6,f20.10)') '(age_target - star_age)/age_sigma', ...`
/// (`astero/private/extras_support.f90:97-98, 104-105, 136-137`).
fn print_age_sigma_ratio(model: &StarModel, age_target: f64, age_sigma: f64) {
    let mn = if model.model_number > 999_999 {
        String::from("******")
    } else {
        format!("{:>6}", model.model_number)
    };
    let ratio = (age_target - model.star_age) / age_sigma;
    println!(
        "{:>40}{mn}{}",
        "(age_target - star_age)/age_sigma",
        format_f20_10(ratio),
    );
}

impl<'a, 'h> AsteroTrackExtras<'a, 'h> {
    /// Creates a default-initialized track extras adapter for integration and
    /// oracle testing (`astero/private/extras_support.f90:995-1009`).
    #[doc(hidden)]
    #[must_use]
    pub fn new_default(
        ctrl: &'a AsteroSearchControls,
        case_dir: &'a Path,
        output_root: &'a Path,
        hooks: Option<&'h mut dyn AsteroCaseHooks>,
    ) -> Self {
        Self {
            ctrl,
            hooks,
            after_evolve_termination: None,
            params: ctrl.first_params(),
            sample_number: 1,
            case_dir,
            output_root,
            write_profiles_enabled: false,
            best_sample: None,
            astero_termination_reason: None,
            averages: SampleAverages::NONE,
            bad_count: 0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 1.0e8,
            astero_max_dt_next: 1.0e99,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            checked_model_number: None,
            eval_error: None,
            just_call_my_extras: false,
            current_chi2: 0.0,
            current_delta_nu_model: 0.0,
            current_surf_coef1: 0.0,
            current_surf_coef2: 0.0,
            module_ratios: None,
        }
    }
}

impl AsteroTrackExtras<'_, '_> {
    fn constraint_slot_is_read(&self, idx: usize) -> bool {
        let c = self.ctrl.indexed_constraints[idx];
        c.include || (c.sigmas_coeff != 0.0 && c.sigma > 0.0)
    }

    fn is_unset_constraint_err(err: &StarError) -> bool {
        match err {
            StarError::InvalidInput(msg) => {
                msg.contains("set_constraint_value('Rcz')")
                    && msg.contains("unset")
            }
            _ => false,
        }
    }

    /// Records a `do_astero_extras_check_model` termination while leaving
    /// `s% termination_code == 0` (`ExtrasDirective::Terminate(String::new())`,
    /// `astero/private/extras_support.f90:56-669`), so `termination_code_string_okay`
    /// (`star/job/run_star_support.f90:828-843`) permits `final.mod` and
    /// termination photo saves.
    fn astero_terminate(
        &mut self,
        reason: impl Into<String>,
    ) -> ExtrasDirective {
        self.astero_termination_reason = Some(reason.into());
        ExtrasDirective::Terminate(String::new())
    }

    /// `do_astero_extras_check_model` checking-age timestep logic
    /// (`astero/private/extras_support.f90:83-146`).
    fn apply_checking_age_dt_limit(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), ExtrasDirective> {
        if self.ctrl.num_smaller_steps_before_age_target == 0
            || self.ctrl.dt_for_smaller_steps_before_age_target <= 0.0
        {
            println!(" ERROR: must set num_smaller_steps_before_age_target");
            println!(" and dt_for_smaller_steps_before_age_target");
            self.eval_error = Some(StarError::InvalidInput(String::from(
                "must set positive num_smaller_steps_before_age_target and \
                 dt_for_smaller_steps_before_age_target when checking age \
                 (astero/private/extras_support.f90:84-89)",
            )));
            return Err(self.astero_terminate("AsteroAgeControlsError"));
        }
        if self.ctrl.age_target > model.star_age {
            let remaining_years = self.ctrl.age_target - model.star_age;
            if self.astero_using_revised_max_yr_dt {
                let revised = self.astero_revised_max_yr_dt;
                model.with_internal_controls_diff(
                    "astero:check_age:restore_revised_max_yr_dt",
                    "astero/private/extras_support.f90:90-95",
                    |c| {
                        c.max_years_for_timestep = revised;
                    },
                );
            }
            let n = (remaining_years / model.controls.max_years_for_timestep
                + 1.0e-6)
                .floor();
            let j = self.ctrl.num_smaller_steps_before_age_target as f64;
            if remaining_years <= model.controls.max_years_for_timestep {
                print_age_sigma_ratio(
                    model,
                    self.ctrl.age_target,
                    self.ctrl.age_sigma,
                );
                model.with_internal_controls_diff(
                    "astero:check_age:clamp_remaining_years",
                    "astero/private/extras_support.f90:96-102",
                    |c| {
                        c.max_years_for_timestep = remaining_years;
                    },
                );
                self.astero_using_revised_max_yr_dt = true;
                self.astero_revised_max_yr_dt =
                    model.controls.max_years_for_timestep;
                // `extras_support.f90:100-101`: stored on `star_info` and
                // serialized into restart photos (`photo_out.f90:67`).
                model.aux.step_hist.astero_using_revised_max_yr_dt = true;
                model.aux.step_hist.astero_revised_max_yr_dt =
                    model.controls.max_years_for_timestep;
                self.astero_max_dt_next =
                    model.controls.max_years_for_timestep * SECYER;
            } else if n <= j {
                print_age_sigma_ratio(
                    model,
                    self.ctrl.age_target,
                    self.ctrl.age_sigma,
                );
                let prev_max_years = model.controls.max_years_for_timestep;
                let dt_sm = self.ctrl.dt_for_smaller_steps_before_age_target;
                let i = (remaining_years / dt_sm + 1.0e-6).floor();
                let next_max_years = if (i + 1.0e-9) * dt_sm < remaining_years {
                    remaining_years / (i + 1.0)
                } else {
                    remaining_years / i
                };
                let min_max = prev_max_years
                    * model.controls.ts_stop.reduction_factor_for_max_timestep;
                model.with_internal_controls_diff(
                    "astero:check_age:reduce_max_yr_dt",
                    "astero/private/extras_support.f90:103-118",
                    |c| {
                        c.max_years_for_timestep = next_max_years;
                        if c.max_years_for_timestep < min_max {
                            c.max_years_for_timestep = min_max;
                        }
                    },
                );
                let model_num =
                    i64::try_from(model.model_number).unwrap_or(i64::MAX);
                if !self.astero_using_revised_max_yr_dt {
                    self.astero_using_revised_max_yr_dt = true;
                    println!(
                        "{}",
                        fmt2(
                            "begin reducing max timestep prior to age target",
                            model_num,
                            &[remaining_years],
                        )
                    );
                } else if self.astero_revised_max_yr_dt
                    > model.controls.max_years_for_timestep
                {
                    println!(
                        "{}",
                        fmt2(
                            "reducing max timestep prior to age target",
                            model_num,
                            &[remaining_years],
                        )
                    );
                } else if model.controls.max_years_for_timestep <= dt_sm {
                    let i_rem = (remaining_years
                        / model.controls.max_years_for_timestep
                        + 1.0e-6)
                        .floor() as i64;
                    println!(
                        "{}",
                        fmt_ints(
                            "remaining steps and years until age target",
                            &[model_num, i_rem],
                            &[remaining_years],
                        )
                    );
                } else {
                    println!(
                        "{}",
                        fmt2(
                            "remaining_years until age target",
                            model_num,
                            &[remaining_years],
                        )
                    );
                }
                self.astero_revised_max_yr_dt =
                    model.controls.max_years_for_timestep;
                // `extras_support.f90:117, 131`: mirror onto `star_info` for
                // restart photo serialization (`photo_out.f90:67`).
                model.aux.step_hist.astero_using_revised_max_yr_dt = true;
                model.aux.step_hist.astero_revised_max_yr_dt =
                    model.controls.max_years_for_timestep;
                if model.dt_next / SECYER
                    > model.controls.max_years_for_timestep
                {
                    self.astero_max_dt_next =
                        model.controls.max_years_for_timestep * SECYER;
                }
            }
        } else if self.ctrl.include_age_in_chi2_spectro {
            print_age_sigma_ratio(
                model,
                self.ctrl.age_target,
                self.ctrl.age_sigma,
            );
            let dt_sm = self.ctrl.dt_for_smaller_steps_before_age_target;
            if (model.controls.max_years_for_timestep - dt_sm).abs()
                > dt_sm * 1.0e-2
            {
                println!(
                    "{}",
                    fmt1("dt_for_smaller_steps_before_age_target", &[dt_sm])
                );
                println!(
                    "{}",
                    fmt1(
                        "max_years_for_timestep",
                        &[model.controls.max_years_for_timestep],
                    )
                );
                self.eval_error = Some(StarError::InvalidInput(format!(
                    "bad max_years_for_timestep ({}) vs \
                     dt_for_smaller_steps_before_age_target ({dt_sm}) \
                     (astero/private/extras_support.f90:138-145)",
                    model.controls.max_years_for_timestep
                )));
                return Err(self.astero_terminate("AsteroBadMaxYearsTimestep"));
            }
        }
        Ok(())
    }

    /// Redo the step with `dt = max_yrs` and hold the timestep for 10
    /// models (`s% dt = max_yrs*secyer; s% timestep_hold = model_number +
    /// 10`, `astero/private/extras_support.f90:301-308`).
    fn redo_with_max_years(
        model: &mut StarModel,
        max_yrs: f64,
    ) -> ExtrasDirective {
        model.dt = max_yrs * SECYER;
        model.aux.step_hist.timestep_hold =
            i64::try_from(model.model_number + 10).unwrap_or(i64::MAX);
        ExtrasDirective::Redo
    }

    /// Frequencies, ratios and chi^2 of `model`; an evaluation error
    /// terminates the track and is reported by the caller.
    fn eval_sample(
        &mut self,
        model: &StarModel,
        values: &[f64; MAX_CONSTRAINTS],
    ) -> Result<AsteroSampleResult, ExtrasDirective> {
        let mode_info = self
            .hooks
            .as_deref()
            .and_then(|h| h.other_adipls_mode_info());
        crate::eval::sample::eval_model_astero_sample_with_output_root_and_mode_info(
            model,
            self.ctrl,
            values,
            self.params,
            self.sample_number,
            self.case_dir,
            self.output_root,
            mode_info,
        )
        .map_err(|e| {
            self.eval_error = Some(e);
            self.astero_terminate("AsteroSampleEvalError")
        })
    }

    /// `constraint_value(i)` for every named constraint, from the case's
    /// `set_constraint_value` (`astero/private/extras_support.f90:204-209`);
    /// unnamed slots keep the `0.0` initial `constraint_value` buffer
    /// (`astero_run_support.f90:165`).
    ///
    /// Upstream `astero/work/src/run_star_extras.f90:96-105` leaves `val`
    /// unset (with `ierr = 0`) when `'Rcz'` finds no convective-zone base in
    /// `0.25..0.9 Rsun`. Case hooks raise an unset error on that branch so any
    /// slot actually read (`include_constraint_in_chi2_spectro` or active
    /// `sigmas_coeff`) aborts loudly, whereas unused slots leave
    /// `constraint_values[i]` unchanged. Unknown column errors from
    /// `star_get_history_output`
    /// (`astero/work/src/run_star_extras.f90:108-109`) always abort.
    pub(crate) fn eval_constraint_values(
        &mut self,
        model: &StarModel,
    ) -> Result<[f64; MAX_CONSTRAINTS], StarError> {
        for (i, raw) in self.ctrl.constraint_names.iter().enumerate() {
            let name = raw.trim();
            if name.is_empty() {
                continue;
            }
            let slot_used = self.constraint_slot_is_read(i);
            let res = {
                let hook = self.hooks.as_deref_mut().ok_or_else(|| {
                    StarError::InvalidInput(format!(
                        "astero constraint '{name}' needs the case's \
                         set_constraint_value from its run_star_extras.f90 \
                         (astero/private/extras_support.f90:204-209), but no \
                         case hook was supplied"
                    ))
                })?;
                hook.set_constraint_value(model, self.ctrl, name)
            };
            match res {
                Ok(val) => self.constraint_values[i] = val,
                Err(err)
                    if !slot_used && Self::is_unset_constraint_err(&err) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(self.constraint_values)
    }

    /// `check_too_many_bad` (`astero/private/extras_support.f90:492-502`).
    fn check_too_many_bad(&mut self) -> ExtrasDirective {
        if self.best_sample.as_ref().is_some_and(|b| b.chi2 > 0.0) {
            self.bad_count += 1;
            if self.bad_count > self.ctrl.limit_num_chi2_too_big {
                return self.astero_terminate("limit_num_chi2_too_big");
            }
            return ExtrasDirective::KeepGoing;
        }
        self.bad_count = 0;
        ExtrasDirective::KeepGoing
    }

    /// `final_checks` age stops (`astero/private/extras_support.f90:506-513`),
    /// tested after the model's chi^2 has been evaluated and the best sample
    /// saved (`:491-495`).
    fn final_age_stop(&self, model: &StarModel) -> Option<&'static str> {
        if self.ctrl.include_age_in_chi2_spectro
            && self
                .ctrl
                .max_age_for_chi2
                .is_some_and(|m| model.star_age >= m)
        {
            return Some("max_age_for_chi2");
        }
        if self.ctrl.eval_chi2_at_target_age_only
            && model.star_age >= self.ctrl.age_target
        {
            return Some("age_target");
        }
        None
    }

    /// `save_best_info` followed by `final_checks`
    /// (`astero/private/extras_support.f90:275, 481-486, 505-531, 780-858`).
    fn save_best_and_final_checks(
        &mut self,
        model: &mut StarModel,
        sample: &AsteroSampleResult,
    ) -> ExtrasDirective {
        // `if (best_chi2 <= 0 .or. chi2 < best_chi2) call save_best_info(s)`.
        if self
            .best_sample
            .as_ref()
            .is_none_or(|b| b.chi2 <= 0.0 || sample.chi2 < b.chi2)
        {
            self.best_sample = Some(sample.clone());
            let results_dir =
                self.output_root.join(&self.ctrl.astero_results_directory);
            if let Err(e) = write_best_model_artifacts(
                &results_dir,
                self.output_root,
                self.ctrl,
                model,
                self.case_dir,
                self.write_profiles_enabled,
                self,
            ) {
                self.eval_error = Some(e);
                return self.astero_terminate("AsteroBestSaveError");
            }
        }
        // `final_checks`: the age stops set `terminate` and the chi^2 checks
        // below still run.
        let mut directive = match self.final_age_stop(model) {
            Some(reason) => self.astero_terminate(reason),
            None => ExtrasDirective::KeepGoing,
        };
        let Some(best_chi2) = self
            .best_sample
            .as_ref()
            .map(|b| b.chi2)
            .filter(|&c| c > 0.0)
        else {
            return directive;
        };
        if best_chi2 <= self.ctrl.chi2_search_limit1
            && sample.chi2 >= self.ctrl.chi2_search_limit2
        {
            return self.astero_terminate("chi2_search_limit2");
        }
        if sample.chi2 >= self.ctrl.chi2_relative_increase_limit * best_chi2 {
            self.bad_count += 1;
            if self.bad_count > self.ctrl.limit_num_chi2_too_big {
                directive = self.astero_terminate("limit_num_chi2_too_big");
            }
            return directive;
        }
        self.bad_count = 0;
        directive
    }

    fn check_limits(
        &self,
        dnu_uhz: f64,
        values: &[f64; MAX_CONSTRAINTS],
    ) -> Option<String> {
        // Upstream `check_limits` tests only the `delta_nu` and constraint
        // limits (`astero/private/extras_support.f90:621-667`). The age stops
        // are in `final_checks`, after the model's chi^2 has been saved; see
        // `final_age_stop`.
        let check1 =
            |val: f64, tgt: f64, sig: f64, coeff: f64| -> (bool, f64) {
                if coeff == 0.0 || sig <= 0.0 {
                    return (false, 0.0);
                }
                let lim = tgt + sig * coeff;
                (
                    (coeff > 0.0 && val > lim) || (coeff < 0.0 && val < lim),
                    lim,
                )
            };
        if self.ctrl.delta_nu > 0.0 {
            let (hit, lim) = check1(
                dnu_uhz,
                self.ctrl.delta_nu,
                self.ctrl.delta_nu_sigma,
                self.ctrl.sigmas_coeff_for_delta_nu_limit,
            );
            if hit {
                return Some(String::from("delta_nu_limit"));
            }
            if self.ctrl.trace_limits
                && self.ctrl.sigmas_coeff_for_delta_nu_limit != 0.0
                && self.ctrl.delta_nu_sigma > 0.0
            {
                println!("delta_nu_model={dnu_uhz:.6} delta_nu_limit={lim:.6}");
            }
        }
        // `do i = 1, max_constraints` (`extras_support.f90:645-665`).
        for (i, c) in self.ctrl.indexed_constraints.iter().enumerate() {
            let (hit, lim) =
                check1(values[i], c.target, c.sigma, c.sigmas_coeff);
            let raw_name = self.ctrl.constraint_names[i].trim();
            let label = if raw_name.is_empty() {
                format!("constraint_{}", i + 1)
            } else {
                String::from(raw_name)
            };
            if hit {
                return Some(format!("{label}_limit"));
            }
            if self.ctrl.trace_limits && c.sigmas_coeff != 0.0 && c.sigma > 0.0
            {
                println!(
                    "constraint_value({i})={:.6} constraint_limit={lim:.6}",
                    values[i]
                );
            }
        }
        None
    }

    fn record_eval_error(&mut self, err: StarError) -> ExtrasDirective {
        let msg = err.to_string();
        self.eval_error = Some(err);
        ExtrasDirective::Error(msg)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn run_check_model_core(
        &mut self,
        model: &mut StarModel,
    ) -> ExtrasDirective {
        self.run_check_model_core_tracked(model).0
    }

    fn run_check_model_core_tracked(
        &mut self,
        model: &mut StarModel,
    ) -> (ExtrasDirective, bool) {
        // `do_astero_extras_check_model`
        // (`astero/private/extras_support.f90:56-669`), in upstream's order.
        // `:73-76`: reset chi2 and delta_nu_model each step; `surf_coef1/2`
        // stay untouched until `get_freq_corr` overwrites them.
        self.current_chi2 = -1.0;
        self.current_delta_nu_model = -1.0;
        self.astero_max_dt_next = 1.0e99;
        let checking_age = self.ctrl.eval_chi2_at_target_age_only
            || self.ctrl.include_age_in_chi2_spectro;
        if checking_age {
            if let Err(dir) = self.apply_checking_age_dt_limit(model) {
                return (dir, false);
            }
        } else {
            // `:147-150`: every model starts "cold"; the limits below raise
            // the timestep class again when the model passes them.
            if self
                .ctrl
                .min_age_for_chi2
                .is_some_and(|m| model.star_age < m)
            {
                return (ExtrasDirective::KeepGoing, false);
            }
            let max_yrs_cold = self.ctrl.max_yrs_dt_when_cold;
            model.with_internal_controls_diff(
                "astero:check_model:max_yrs_dt_when_cold",
                "astero/private/extras_support.f90:147-151",
                |c| {
                    c.max_years_for_timestep = max_yrs_cold;
                },
            );
        }
        if self.ctrl.include_age_in_chi2_spectro
            && self
                .ctrl
                .min_age_for_chi2
                .is_some_and(|m| model.star_age < m)
        {
            // `:152`.
            return (ExtrasDirective::KeepGoing, false);
        }
        if self.ctrl.eval_chi2_at_target_age_only
            && model.star_age < self.ctrl.age_target
        {
            // `:153`.
            return (ExtrasDirective::KeepGoing, false);
        }

        // `:155-156,172-175`: `delta_nu_model = s% delta_nu` and
        // `L_nuc_burn_total < L_phot * Lnuc_div_L_limit`, reading cached
        // `s% L_phot` (`star/private/report.f90:327` before
        // `extras_check_model` at `star/job/run_star_support.f90:211-212`).
        let phot = match cached_photosphere_info(model) {
            Ok(p) => p,
            Err(e) => return (self.record_eval_error(e), false),
        };
        let (_, report_delta_nu, _, _) =
            eval_astero_report_scalars(model, &phot);
        self.current_delta_nu_model = report_delta_nu;

        let powers = match compute_power_categories(model) {
            Ok(p) => p,
            Err(e) => {
                self.eval_error = Some(e);
                return (
                    self.astero_terminate("AsteroPowerCategoriesError"),
                    false,
                );
            }
        };
        if powers.power_nuc_burn < phot.l_lsun * self.ctrl.lnuc_div_l_limit
            || model.star_age < self.ctrl.min_age_limit
        {
            return (ExtrasDirective::KeepGoing, false);
        }

        if !checking_age {
            // `:177-200`: stop a track that is older, or has more models,
            // than the best samples so far by the configured margins.
            let age_limit = self.averages.age
                + self.ctrl.avg_age_sigma_limit * self.averages.age_sigma;
            if model.star_age > age_limit {
                return (
                    self.astero_terminate("star age > limit from top samples"),
                    false,
                );
            }
            let model_limit = self.averages.model_number
                + self.ctrl.avg_model_number_sigma_limit
                    * self.averages.model_number_sigma;
            if (model.model_number as f64) > model_limit {
                return (
                    self.astero_terminate(
                        "model number > limit from top samples",
                    ),
                    false,
                );
            }
        }

        // Constraint values are set before `check_limits` (`:204-212`).
        let values = match self.eval_constraint_values(model) {
            Ok(v) => v,
            Err(e) => {
                self.eval_error = Some(e);
                return (self.astero_terminate("AsteroConstraintError"), false);
            }
        };
        let (chi2_sp, chi2_dnu, dnu_uhz) =
            match eval_spectro_and_delta_nu_chi2(model, self.ctrl, &values) {
                Ok(res) => res,
                Err(e) => return (self.record_eval_error(e), false),
            };
        if let Some(reason) = self.check_limits(dnu_uhz, &values) {
            return (self.astero_terminate(reason), false);
        }
        // `:214-225`: a bad `chi2_spectro` terminates the track.
        if !chi2_sp.is_finite() {
            return (self.astero_terminate("bad chi2_spectro"), false);
        }

        // `:245-259`: missing `nu_max` or `nu_max_sigma` when
        // `chi2_seismo_nu_max_fraction > 0` terminates the track.
        if self.ctrl.weights.chi2_seismo_nu_max_fraction > 0.0 {
            if self.ctrl.nu_max <= 0.0 {
                return (self.astero_terminate("must supply nu_max"), false);
            }
            if self.ctrl.nu_max_sigma <= 0.0 {
                return (
                    self.astero_terminate("must supply nu_max_sigma"),
                    false,
                );
            }
        }

        // `chi2_seismo_fraction <= 0` (`:266-280`): no frequencies are
        // needed, and the model is scored and saved before, and without, the
        // spectroscopic and `delta_nu` limits below.
        if self.ctrl.weights.chi2_seismo_fraction <= 0.0 {
            let sample = match self.eval_sample(model, &values) {
                Ok(s) => s,
                Err(dir) => return (dir, false),
            };
            self.current_delta_nu_model = sample.delta_nu_uhz;
            if sample.chi2 < FAILED_TRACK_CHI2 {
                self.current_chi2 = sample.chi2;
            }
            if let Err(e) = scan_and_save_mode_at_number(
                model,
                self.ctrl,
                self.case_dir,
                self.output_root,
            ) {
                self.eval_error = Some(e);
                return (self.astero_terminate("AsteroModeSaveError"), true);
            }
            let directive = self.save_best_and_final_checks(model, &sample);
            if sample.chi2 < self.ctrl.chi2_radial_limit && !checking_age {
                let max_yrs_warm = self.ctrl.max_yrs_dt_when_warm;
                model.with_internal_controls_diff(
                    "astero:check_model:max_yrs_dt_when_warm_no_seismo",
                    "astero/private/extras_support.f90:275-280",
                    |c| {
                        c.max_years_for_timestep = max_yrs_warm;
                    },
                );
            }
            return (directive, true);
        }

        // `:282-296`: a bad model counts towards `limit_num_chi2_too_big`.
        if chi2_sp > self.ctrl.chi2_spectroscopic_limit
            || chi2_dnu > self.ctrl.chi2_delta_nu_limit
        {
            return (self.check_too_many_bad(), false);
        }

        // `:299-322`: passing the spectroscopic and `delta_nu` limits makes
        // the model "warm" and then "hot"; a step longer than either limit
        // is redone with that limit.
        if !checking_age {
            for max_yrs in [
                self.ctrl.max_yrs_dt_when_warm,
                self.ctrl.max_yrs_dt_when_hot,
            ] {
                model.with_internal_controls_diff(
                    "astero:check_model:max_yrs_dt_warm_or_hot",
                    "astero/private/extras_support.f90:299-322",
                    |c| {
                        c.max_years_for_timestep = max_yrs;
                    },
                );
                if model.dt > max_yrs * SECYER {
                    return (Self::redo_with_max_years(model, max_yrs), false);
                }
            }
        }

        // `:324-444`: frequencies, ratios and chi^2. A model whose
        // required modes cannot all be found (or whose radial chi^2 exceeds
        // `chi2_radial_limit` while non-radial modes are required,
        // `get_radial`, `:590-594`) counts as a bad model. Note that
        // `get_one_el_info(0)` + `get_freq_corr` (`:357,377,558`) still
        // update `delta_nu_model` and `surf_coef1/2` even if `chi2_radial`
        // exceeds the radial limit or `l=1..3` matching fails.
        let scanned_modes = self.ctrl.nl.iter().sum::<usize>() > 0;
        let sample = match self.eval_sample(model, &values) {
            Ok(s) => s,
            Err(dir) => return (dir, scanned_modes),
        };
        self.current_delta_nu_model = sample.delta_nu_uhz;
        if sample.freq_corr_applied {
            self.current_surf_coef1 = sample.surf_coef1;
            self.current_surf_coef2 = sample.surf_coef2;
        }
        if !sample.model_r01.is_empty() || !sample.model_r02.is_empty() {
            self.module_ratios = Some(sample.clone());
        } else if let Some(prev) = self.module_ratios.as_mut() {
            for (dst, src) in
                prev.model_orders.iter_mut().zip(&sample.model_orders)
            {
                if !src.is_empty() {
                    dst.clone_from(src);
                }
            }
        }
        if sample.chi2 >= FAILED_TRACK_CHI2 {
            return (self.check_too_many_bad(), scanned_modes);
        }
        self.current_chi2 = sample.chi2;

        // `:436-443`: invoke optional `other_after_get_chi2` hook after
        // `get_chi2`.
        if let Some(hook) = self.hooks.as_deref_mut() {
            if hook.use_other_after_get_chi2() {
                if let Err(e) = hook.other_after_get_chi2(model, sample.chi2) {
                    self.eval_error = Some(e);
                    return (
                        self.astero_terminate("other_after_get_chi2"),
                        scanned_modes,
                    );
                }
            }
        }

        // `:445-479`: smaller timesteps as chi^2 falls.
        if !checking_age {
            for (chi2_limit, max_yrs) in [
                (
                    self.ctrl.chi2_limit_for_smallest_timesteps,
                    self.ctrl.max_yrs_dt_chi2_smallest_limit,
                ),
                (
                    self.ctrl.chi2_limit_for_smaller_timesteps,
                    self.ctrl.max_yrs_dt_chi2_smaller_limit,
                ),
                (
                    self.ctrl.chi2_limit_for_small_timesteps,
                    self.ctrl.max_yrs_dt_chi2_small_limit,
                ),
            ] {
                if sample.chi2 <= chi2_limit {
                    model.with_internal_controls_diff(
                        "astero:check_model:max_yrs_dt_chi2_limit",
                        "astero/private/extras_support.f90:445-479",
                        |c| {
                            c.max_years_for_timestep = max_yrs;
                        },
                    );
                    if model.dt > max_yrs * SECYER {
                        return (
                            Self::redo_with_max_years(model, max_yrs),
                            scanned_modes,
                        );
                    }
                    break;
                }
            }
        }

        (
            self.save_best_and_final_checks(model, &sample),
            scanned_modes,
        )
    }
}

impl StarExtras for AsteroTrackExtras<'_, '_> {
    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        // `astero_extras_startup`
        // (`astero/private/extras_support.f90:960, 995-1009`).
        self.hooks
            .as_deref_mut()
            .map_or(Ok(()), |h| h.extras_startup(model, restart))
    }

    fn set_rate_factors(
        &mut self,
        model: &mut StarModel,
        net_info: &spyres_star::NetGeneralInfo,
    ) -> Result<(), StarError> {
        match self.hooks.as_deref_mut() {
            Some(h) => h.set_rate_factors(model, net_info),
            None => spyres_star::micro::net::set_rate_factors(model, net_info),
        }
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        // `astero_extras_check_model` (`astero/private/extras_support.f90:898-913`).
        let (mut dir, already_scanned) = if self.just_call_my_extras {
            let other = self
                .hooks
                .as_deref_mut()
                .map_or(ExtrasDirective::KeepGoing, |h| {
                    h.extras_check_model(model)
                });
            (other, false)
        } else {
            let other = self
                .hooks
                .as_deref_mut()
                .map_or(ExtrasDirective::KeepGoing, |h| {
                    h.extras_check_model(model)
                });
            let (base_dir, scanned) = self.run_check_model_core_tracked(model);
            let rank = |d: &ExtrasDirective| -> u8 {
                match d {
                    ExtrasDirective::KeepGoing => 0,
                    ExtrasDirective::Redo => 1,
                    ExtrasDirective::Retry => 2,
                    ExtrasDirective::Terminate(_)
                    | ExtrasDirective::TerminateBlank
                    | ExtrasDirective::Error(_) => 3,
                }
            };
            let merged = if rank(&other) > rank(&base_dir) {
                other
            } else {
                base_dir
            };
            (merged, scanned)
        };
        if !already_scanned
            && model.model_number.cast_signed()
                == self.ctrl.save_mode_model_number
        {
            if let Err(e) = scan_and_save_mode_at_number(
                model,
                self.ctrl,
                self.case_dir,
                self.output_root,
            ) {
                self.eval_error = Some(e);
                dir = self.astero_terminate("AsteroModeSaveError");
            }
        }
        self.checked_model_number = if matches!(dir, ExtrasDirective::Redo) {
            None
        } else {
            Some(model.model_number)
        };
        dir
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        // `astero_extras_finish_step` (`astero/private/extras_support.f90:917-936`,
        // `extras_support.o:6ce-6db`: `minsd 0x0(%rip), %xmm0`).
        let dir = self
            .hooks
            .as_deref_mut()
            .map_or(ExtrasDirective::KeepGoing, |h| {
                h.extras_finish_step(model)
            });
        model.dt_next = f_min_mesa(model.dt_next, self.astero_max_dt_next);
        dir
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        // `astero_how_many_extra_history_columns` and
        // `astero_data_for_extra_history_columns`
        // (`astero/private/extras_support.f90:964-965, 1012-1077`): user
        // columns come first (even when `astero_just_call_my_extras_check_model`
        // is true), followed by the five standard astero columns in exact
        // upstream order when `!astero_just_call_my_extras_check_model`.
        let mut cols = match self.hooks.as_deref() {
            Some(h) => h.extra_history_columns(model)?,
            None => Vec::new(),
        };
        if self.just_call_my_extras {
            return Ok(cols);
        }
        cols.extend([
            (String::from("chi2"), self.current_chi2),
            (String::from("delta_nu"), self.ctrl.delta_nu),
            (String::from("delta_nu_model"), self.current_delta_nu_model),
            (
                self.ctrl.surf_coef1_name.trim().to_string(),
                self.current_surf_coef1,
            ),
            (
                self.ctrl.surf_coef2_name.trim().to_string(),
                self.current_surf_coef2,
            ),
        ]);
        Ok(cols)
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        self.hooks
            .as_deref()
            .map_or_else(|| Ok(Vec::new()), |h| h.extra_profile_columns(model))
    }

    fn extra_profile_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        self.hooks.as_deref().map_or_else(
            || Ok(Vec::new()),
            |h| h.extra_profile_header_items(model),
        )
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        // `astero_extras_after_evolve` (`astero/private/extras_support.f90:1109-1115`)
        // evaluates `do_astero_extras_check_model` when evolution stopped on an
        // early limit (`max_age`, `max_model_number`) before `extras_check_model`
        // ran on the final model.
        let needs_final_check = (self.ctrl.eval_chi2_at_target_age_only
            && model.star_age >= self.ctrl.age_target)
            || (self.ctrl.include_age_in_chi2_spectro
                && self
                    .ctrl
                    .max_age_for_chi2
                    .is_some_and(|m| model.star_age >= m))
            || self.ctrl.save_info_for_last_model;
        if needs_final_check
            && self.checked_model_number != Some(model.model_number)
        {
            let _ = self.run_check_model_core(model);
            self.checked_model_number = Some(model.model_number);
            if let Some(err) = self.eval_error.take() {
                return Err(err);
            }
        }
        // `save_best_info` writes `best_model_*` files during the track
        // (`extras_support.f90:780-858,1116`), before `extras_after_evolve`
        // runs (where cases such as `fast_scan_grid` move them to
        // `sample_<N>.*`).
        let results_dir =
            self.output_root.join(&self.ctrl.astero_results_directory);
        let best_chi2 = self.best_sample.as_ref().map_or(-1.0, |b| b.chi2);
        if let Some(hook) = self.hooks.as_deref_mut() {
            if let Some(code) = hook.extras_after_evolve_for_sample(
                model,
                best_chi2,
                self.ctrl,
                &results_dir,
                self.sample_number,
            )? {
                let trimmed = code.trim_end();
                self.after_evolve_termination = Some(trimmed.to_string());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../unit_tests/inline/search_track_extras/mod.rs"]
mod tests;
