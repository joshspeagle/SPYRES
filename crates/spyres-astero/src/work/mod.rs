// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired ports of `astero/work/src/run.f90` and
//! `astero/work/src/run_star_extras.f90`.

pub mod run;
pub mod run_star_extras;

use std::path::Path;

use spyres_star::controls::StarError;
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::state::model::StarModel;

use crate::inlist::controls::AsteroSearchControls;
use crate::search::driver::AsteroCaseHooks;
use crate::work::run_star_extras::{
    data_for_extra_history_columns, data_for_extra_history_header_items,
    data_for_extra_profile_columns, data_for_extra_profile_header_items,
    extras_after_evolve, extras_check_model, extras_finish_step,
    extras_startup, how_many_extra_history_columns,
    how_many_extra_history_header_items, how_many_extra_profile_columns,
    how_many_extra_profile_header_items, set_constraint_value, set_param,
};

/// Default template extras hooks matching `astero/work/src/run_star_extras.f90`.
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkRunStarExtras {
    /// Target `AsteroSearchControls` copy when invoked via [`StarExtras`].
    pub dummy: (),
}

impl StarExtras for WorkRunStarExtras {
    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        extras_startup(model, restart)
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        extras_check_model(model)
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        extras_finish_step(model)
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        extras_after_evolve(model)
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let _ = how_many_extra_history_columns(model);
        data_for_extra_history_columns(model)
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let _ = how_many_extra_profile_columns(model);
        data_for_extra_profile_columns(model)
    }

    fn extra_history_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let _ = how_many_extra_history_header_items(model);
        data_for_extra_history_header_items(model)
    }

    fn extra_profile_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let _ = how_many_extra_profile_header_items(model);
        data_for_extra_profile_header_items(model)
    }
}

impl AsteroCaseHooks for WorkRunStarExtras {
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError> {
        set_param(&mut bundle.job, &mut bundle.controls, ctrl, name, val)
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        set_constraint_value(model, ctrl, name)
    }

    fn extras_after_evolve_for_sample(
        &mut self,
        model: &StarModel,
        _best_chi2: f64,
        _ctrl: &AsteroSearchControls,
        _results_dir: &Path,
        _next_sample_number: usize,
    ) -> Result<Option<String>, StarError> {
        let mut copy = model.clone();
        extras_after_evolve(&mut copy)?;
        Ok(None)
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        <Self as StarExtras>::extras_startup(self, model, restart)
    }

    fn set_rate_factors(
        &mut self,
        model: &mut StarModel,
        net_info: &spyres_star::NetGeneralInfo,
    ) -> Result<(), StarError> {
        <Self as StarExtras>::set_rate_factors(self, model, net_info)
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        <Self as StarExtras>::extra_history_columns(self, model)
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        <Self as StarExtras>::extra_profile_columns(self, model)
    }

    fn extra_profile_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        <Self as StarExtras>::extra_profile_header_items(self, model)
    }
}
