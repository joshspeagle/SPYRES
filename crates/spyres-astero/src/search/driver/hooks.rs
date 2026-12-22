// SPDX-License-Identifier: GPL-3.0-or-later
//! Case parameter/constraint hook interface (`AsteroCaseHooks`) and
//! `astero_extras_controls` wiring (`astero/private/extras_support.f90`).

use std::path::Path;

use spyres_star::controls::StarError;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::state::model::StarModel;

use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};

/// A case's own `set_param` and `set_constraint_value` from its
/// `run_star_extras.f90` (for example
/// `astero/test_suite/fast_newuoa/src/run_star_extras.f90:58-184`).
///
/// Upstream `astero_extras_controls` calls `set_param` for every named search
/// parameter, in index order, before the model is loaded or built
/// (`astero/private/extras_support.f90:974-988`). Both routines are case
/// code, so they are supplied by the caller (test-side extras) and never by
/// this crate.
pub trait AsteroCaseHooks {
    /// Applies parameter `name` (as written in `param_name(i)`) with value
    /// `val` to the run's `&star_job` and `&controls` in `bundle`.
    ///
    /// # Errors
    /// Returns [`StarError`] when the case's `set_param` reports `ierr /= 0`
    /// (for example an unknown `name`).
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError>;

    /// The case's `set_constraint_value` (for example
    /// `astero/test_suite/fast_newuoa/src/run_star_extras.f90:58-112`):
    /// the current value of constraint `name` (as written in
    /// `constraint_name(i)`) for `model`. Upstream calls it for every named
    /// constraint before `check_limits` (`extras_support.f90:204-209`).
    ///
    /// # Errors
    /// Returns [`StarError`] when the case's routine fails (`ierr /= 0`).
    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError>;

    /// Optional `extras_after_evolve` hook invoked at the end of a track
    /// (`astero/private/extras_support.f90:1116`), receiving the final model
    /// and the running `best_chi2` (`-1.0` when no accepted sample exists yet;
    /// `astero/private/astero_run_support.f90:220`).
    ///
    /// Returning `Ok(Some(code))` records a custom post-evolve termination code
    /// such as `"xtra1"`
    /// (`astero/test_suite/example_astero/src/run_star_extras.f90:214`),
    /// overriding the track's
    /// [`StageRunReport`](spyres_star::inlist::runner::StageRunReport)
    /// termination code and updating
    /// [`AsteroSearchReport::last_termination`](super::AsteroSearchReport::last_termination)
    /// and
    /// [`AsteroSearchReport::best_termination`](super::AsteroSearchReport::best_termination).
    fn extras_after_evolve(
        &mut self,
        _model: &StarModel,
        _best_chi2: f64,
    ) -> Result<Option<String>, StarError> {
        Ok(None)
    }

    /// [`Self::extras_after_evolve`] with the search state that
    /// `astero_def` module variables give a case's routine: the controls
    /// (`num_digits`, `sample_results_prefix`, `best_model_*_filename`), the
    /// resolved `astero_results_directory` and the number of the sample the
    /// track will become, `sample_number + 1` (`sample_number` is not
    /// incremented until `eval1` returns,
    /// `astero/private/astero_run_support.f90:241-254`). The default calls
    /// [`Self::extras_after_evolve`].
    ///
    /// The `best_model_*` files of the track have already been written to
    /// `results_dir` when this runs (`extras_support.f90:780-858`).
    ///
    /// # Errors
    /// Same as [`Self::extras_after_evolve`].
    fn extras_after_evolve_for_sample(
        &mut self,
        model: &StarModel,
        best_chi2: f64,
        ctrl: &AsteroSearchControls,
        results_dir: &Path,
        next_sample_number: usize,
    ) -> Result<Option<String>, StarError> {
        let _ = (ctrl, results_dir, next_sample_number);
        self.extras_after_evolve(model, best_chi2)
    }

    /// Whether `other_after_get_chi2` is enabled for this run
    /// (`use_other_after_get_chi2`, `astero/private/extras_support.f90:436`).
    fn use_other_after_get_chi2(&self) -> bool {
        false
    }

    /// Optional `other_after_get_chi2` hook called immediately after
    /// `get_chi2` returns (`astero/private/extras_support.f90:436-443`).
    ///
    /// Returning `Err(_)` mirrors `ierr /= 0` and terminates the track.
    ///
    /// # Errors
    /// Returns [`StarError`] when the user hook fails (`ierr /= 0`).
    fn other_after_get_chi2(
        &mut self,
        _model: &StarModel,
        _chi2: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }

    /// Optional per-run `extras_controls` hook invoked inside
    /// `astero_extras_controls` before
    /// `astero_just_call_my_extras_check_model` and `set_param`
    /// (`astero/private/extras_support.f90:956-957, 969`).
    ///
    /// # Errors
    /// Returns [`StarError`] when custom control setup fails (`ierr /= 0`).
    fn extras_controls(
        &mut self,
        _bundle: &mut InlistBundle,
        _ctrl: &AsteroSearchControls,
    ) -> Result<(), StarError> {
        Ok(())
    }

    /// Optional per-track `extras_startup` hook invoked inside
    /// `astero_extras_startup`
    /// (`astero/private/extras_support.f90:960, 995-1009`).
    ///
    /// # Errors
    /// Returns [`StarError`] when custom startup initialization fails
    /// (`ierr /= 0`).
    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        Ok(())
    }

    /// Optional `set_rate_factors` hook forwarded through `AsteroTrackExtras`
    /// (`star/job/run_star_support.f90:1544`, `star/private/net.f90:670, 729`).
    /// Default runs MESA's stock `run_star_support::set_rate_factors`.
    ///
    /// # Errors
    /// Returns [`StarError`] when rate factor assignment fails.
    fn set_rate_factors(
        &mut self,
        model: &mut StarModel,
        net_info: &spyres_star::NetGeneralInfo,
    ) -> Result<(), StarError> {
        spyres_star::micro::net::set_rate_factors(model, net_info)
    }

    /// Optional per-step `extras_check_model` hook called alongside
    /// `do_astero_extras_check_model` (`astero/private/extras_support.f90:898-908`).
    fn extras_check_model(
        &mut self,
        _model: &mut StarModel,
    ) -> spyres_star::inlist::runner::ExtrasDirective {
        spyres_star::inlist::runner::ExtrasDirective::KeepGoing
    }

    /// Optional per-step `extras_finish_step` hook invoked inside
    /// `astero_extras_finish_step` (`astero/private/extras_support.f90:932`).
    fn extras_finish_step(
        &mut self,
        _model: &mut StarModel,
    ) -> spyres_star::inlist::runner::ExtrasDirective {
        spyres_star::inlist::runner::ExtrasDirective::KeepGoing
    }

    /// Optional extra history columns forwarded via
    /// `astero_how_many_extra_history_columns` and
    /// `astero_data_for_extra_history_columns`
    /// (`astero/private/extras_support.f90:964-965, 1012-1077`).
    ///
    /// # Errors
    /// Returns [`StarError`] when column generation fails.
    fn extra_history_columns(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(Vec::new())
    }

    /// Optional extra profile columns forwarded via
    /// `astero_how_many_extra_profile_columns` and
    /// `astero_data_for_extra_profile_columns`
    /// (`astero/private/extras_support.f90:966-967, 1080-1096`).
    ///
    /// # Errors
    /// Returns [`StarError`] when column generation fails.
    fn extra_profile_columns(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        Ok(Vec::new())
    }

    /// Optional extra profile header items matching
    /// [`spyres_star::inlist::runner::StarExtras`].
    ///
    /// # Errors
    /// Returns [`StarError`] when header generation fails.
    fn extra_profile_header_items(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(Vec::new())
    }

    /// Optional `other_adipls_mode_info` callback installed onto
    /// [`crate::pulse::adipls_support::AsteroAdipls`] when `Some` is returned
    /// (`astero/private/adipls_support.f90:176-177`).
    fn other_adipls_mode_info(
        &self,
    ) -> Option<crate::pulse::adipls_support::AdiplsModeInfoFn> {
        None
    }
}

/// Value of the search parameter named `name` in `params`, by the slot the
/// inlist parser assigned to that name (`inlist_parser.rs`).
pub(super) fn param_value(params: &AsteroParamSet, name: &str) -> Option<f64> {
    Some(match name.to_ascii_lowercase().as_str() {
        "initial_mass" | "mass" => params.initial_mass,
        "initial_y" | "y" => params.initial_y,
        "initial_feh" | "feh" => params.initial_feh,
        "alpha" => params.alpha,
        "f_ov" => params.f_ov,
        "my_param1" | "semiconv" => params.my_param1,
        "my_param2" | "thermohal" => params.my_param2,
        "my_param3" | "diffusion" => params.my_param3,
        _ => return None,
    })
}

pub(crate) fn apply_params_to_bundle(
    bundle: &mut InlistBundle,
    ctrl: &AsteroSearchControls,
    params: &AsteroParamSet,
    mut set_param: Option<&mut dyn AsteroCaseHooks>,
) -> Result<(), StarError> {
    // `astero_extras_controls` runs `star_astero_procs% extras_controls` first,
    // before checking `astero_just_call_my_extras_check_model` and before
    // `set_param` (`astero/private/extras_support.f90:956-957, 969, 974-988`).
    if let Some(hook) = set_param.as_deref_mut() {
        hook.extras_controls(bundle, ctrl)?;
    }
    // `astero_extras_controls` returns immediately after hook registration when
    // `astero_just_call_my_extras_check_model` is true
    // (`astero/private/extras_support.f90:969`).
    if bundle.job.astero_just_call_my_extras_check_model {
        return Ok(());
    }
    // `astero_extras_controls` calls the case's `set_param` for every named
    // parameter in index order (`astero/private/extras_support.f90:974-988`).
    for raw in &ctrl.param_names {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let val = param_value(params, name).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "astero param_name '{name}' has no parameter slot"
            ))
        })?;
        let hook = set_param.as_deref_mut().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "astero search parameter '{name}' needs the case's set_param \
                 from its run_star_extras.f90 \
                 (astero/private/extras_support.f90:974-988), but no \
                 set_param hook was supplied"
            ))
        })?;
        hook.set_param(bundle, ctrl, name, val)?;
    }
    Ok(())
}

/// Clears best-sample accumulators (`zero_best_info`,
/// `astero/private/astero_run_support.f90:1105-1124`).
#[doc(hidden)]
pub fn zero_best_info(sample: &mut AsteroSampleResult) {
    sample.chi2 = 0.0;
    sample.chi2_seismo = 0.0;
    sample.chi2_spectro = 0.0;
    sample.chi2_radial = 0.0;
    sample.chi2_r010 = 0.0;
    sample.chi2_r02 = 0.0;
    sample.age_yr = 0.0;
    sample.constraint_values = [0.0; MAX_CONSTRAINTS];
    sample.delta_nu_uhz = 0.0;
    sample.nu_max_uhz = 0.0;
    sample.surf_coef1 = 0.0;
    sample.surf_coef2 = 0.0;
    sample.model_number = 0;
    for l in 0..4 {
        sample.model_orders[l].clear();
        sample.model_freqs[l].clear();
        sample.model_freqs_corr[l].clear();
        sample.model_inertias[l].clear();
    }
    sample.model_r01.clear();
    sample.model_r10.clear();
    sample.model_r02.clear();
}
