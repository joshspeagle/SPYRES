// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of massive-star `alpha_mlt_routine`, iron-core infall,
//! split-burn solver iteration count, and pre-CCSN envelope-stripping
//! `StarExtras` handlers (`#1834`):
//! - `star/12M_pre_ms_to_core_collapse`
//! - `star/20M_pre_ms_to_core_collapse`
//! - `star/zams_to_cc_80`
//! - `star/split_burn_big_net`
//! - `star/make_pre_ccsn_13bvn`

use std::sync::Arc;

use spyres_math::log10;
use spyres_star::evolve::core_masses::eval_core_infall_and_rebound_cms;
use spyres_star::state::aux_hooks::{StarModelHook, StarModelHookHandle};
use spyres_star::state::core_boundaries::compute_core_masses;
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

/// IEEE-754 division matching Fortran `real(dp)` semantics without trapping.
#[inline]
#[must_use]
pub(crate) fn fdiv(num: f64, den: f64) -> f64 {
    num / den
}

/// Strictly left-to-right IEEE-754 summation matching gfortran `sum` and
/// `dot_product` under MESA flags.
#[inline]
#[must_use]
pub(crate) fn fortran_sum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    values.into_iter().fold(0.0_f64, |acc, v| acc + v)
}

/// Looks up the 1-based species slot of `name` in `model.iso_names`
/// (`0` if absent).
#[must_use]
pub(crate) fn iso_slot_1based(model: &StarModel, name: &str) -> usize {
    model
        .iso_names
        .iter()
        .position(|iso| iso.eq_ignore_ascii_case(name))
        .map_or(0, |idx| idx + 1)
}

/// Returns the `(zbar_div_abar, vals)` profile column `(nz,)` matching
/// `tests/case_extras/_helpers.py:zbar_div_abar_profile_column`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `zbar` or `abar` is shorter than
/// `model.nz`.
pub(crate) fn zbar_div_abar_profile_column(
    model: &StarModel,
) -> Result<Vec<(String, Vec<f64>)>, StarError> {
    let nz = model.nz;
    if model.zbar.len() < nz || model.abar.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "zbar_div_abar: zbar/abar shorter than nz ({nz})"
        )));
    }
    let vals = (0..nz)
        .map(|k| fdiv(model.zbar[k], model.abar[k]))
        .collect::<Vec<_>>();
    Ok(vec![(String::from("zbar_div_abar"), vals)])
}

/// Evaluates per-cell `s% alpha_mlt(1:nz)` from `x_ctrl(21:23)` and `xa(h1,:)`
/// (`star/test_suite/12M_pre_ms_to_core_collapse/src/run_star_extras.f90:63-93`).
///
/// Returns `None` when `alpha_H <= 0`, `alpha_other <= 0`, or `h1` is absent.
#[must_use]
pub fn compute_alpha_mlt_vector(model: &StarModel) -> Option<Vec<f64>> {
    let alpha_h = model.controls.x_ctrl.get(20).copied()?;
    let alpha_other = model.controls.x_ctrl.get(21).copied()?;
    let h_limit = model.controls.x_ctrl.get(22).copied()?;
    let h1_slot = iso_slot_1based(model, "h1");
    if alpha_h <= 0.0 || alpha_other <= 0.0 || h1_slot == 0 {
        return None;
    }
    let j = h1_slot - 1;
    let nz = model.nz;
    let species = model.species;
    let mut out = Vec::with_capacity(nz);
    for k in 0..nz {
        let xa_h1 = model.xa[k * species + j];
        out.push(if xa_h1 >= h_limit {
            alpha_h
        } else {
            alpha_other
        });
    }
    Some(out)
}

#[derive(Debug, Default)]
struct AlphaMltByH1Hook;

impl StarModelHook for AlphaMltByH1Hook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        if let Some(vals) = compute_alpha_mlt_vector(model) {
            model.aux.mixing.alpha_mlt = vals;
        }
        Ok(())
    }
}

pub(crate) fn alpha_mlt_handle() -> StarModelHookHandle {
    StarModelHookHandle(Arc::new(AlphaMltByH1Hook))
}

/// Shared iron-core infall check and `alpha_mlt_routine` handler for the
/// core-collapse test-suite cases (`12M_pre_ms_to_core_collapse`,
/// `20M_pre_ms_to_core_collapse`, `zams_to_cc_80`).
#[derive(Debug, Clone)]
pub struct CoreCollapseFeInfallExtras {
    cc_part: i64,
    /// Recorded `testhub_extras` payload (contains `fe_core_mass` in `M_sun`).
    pub testhub_extras: Vec<(String, f64)>,
    /// Final iron-core infall check outcome (`None` before `cc_part`).
    pub within_tolerance: Option<bool>,
}

impl CoreCollapseFeInfallExtras {
    /// Constructs a handler checking iron-core infall during stage `cc_part`.
    #[must_use]
    pub const fn new(cc_part: i64) -> Self {
        Self {
            cc_part,
            testhub_extras: Vec::new(),
            within_tolerance: None,
        }
    }

    /// Returns the `12M_pre_ms_to_core_collapse` handler (`cc_part = 6`).
    #[must_use]
    pub const fn pre_ms_12m() -> Self {
        Self::new(6)
    }

    /// Returns the `20M_pre_ms_to_core_collapse` / `zams_to_cc_80` handler
    /// (`cc_part = 7`).
    #[must_use]
    pub const fn pre_ms_20m() -> Self {
        Self::new(7)
    }
}

impl StarExtras for CoreCollapseFeInfallExtras {
    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        Some(alpha_mlt_handle())
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        let _ = model
            .controls
            .x_logical_ctrl
            .get(36)
            .copied()
            .unwrap_or(false);
        Ok(())
    }

    fn extras_check_model(
        &mut self,
        _model: &mut StarModel,
    ) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        zbar_div_abar_profile_column(model)
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let _ = model
            .controls
            .x_logical_ctrl
            .get(36)
            .copied()
            .unwrap_or(false);
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let part = model.controls.x_integer_ctrl.get(4).copied().unwrap_or(0);
        if part == self.cc_part {
            let cores = compute_core_masses(model);
            let fe_core_mass = cores.fe_core_mass;
            self.testhub_extras =
                vec![(String::from("fe_core_mass"), fe_core_mass)];
            if fe_core_mass < 1.0 {
                self.within_tolerance = Some(false);
            } else {
                let (fe_core_infall, _, _) =
                    eval_core_infall_and_rebound_cms(model, &cores);
                self.within_tolerance =
                    Some(fe_core_infall > model.controls.fe_core_infall_limit);
            }
        }
        let _ = model
            .controls
            .x_logical_ctrl
            .get(36)
            .copied()
            .unwrap_or(false);
        Ok(())
    }
}

/// Handler for `star/split_burn_big_net` recording `total_burn_solver_steps`.
#[derive(Debug, Default, Clone)]
pub struct SplitBurnBigNetExtras {
    /// Recorded `testhub_extras` payload (`total_burn_solver_steps`).
    pub testhub_extras: Vec<(String, f64)>,
}

impl SplitBurnBigNetExtras {
    /// Constructs a new [`SplitBurnBigNetExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            testhub_extras: Vec::new(),
        }
    }
}

impl StarExtras for SplitBurnBigNetExtras {
    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        Some(alpha_mlt_handle())
    }

    fn extras_check_model(
        &mut self,
        _model: &mut StarModel,
    ) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(
        &mut self,
        _model: &mut StarModel,
    ) -> ExtrasDirective {
        ExtrasDirective::KeepGoing
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        zbar_div_abar_profile_column(model)
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 1 {
            #[allow(clippy::cast_precision_loss)]
            let total = fortran_sum(
                model
                    .aux
                    .burn_num_iters
                    .iter()
                    .take(model.nz)
                    .map(|&n| n as f64),
            );
            self.testhub_extras =
                vec![(String::from("total_burn_solver_steps"), total)];
        }
        Ok(())
    }
}

/// Handler for `star/make_pre_ccsn_13bvn` providing drag-energy history and
/// profile columns, `alpha_mlt_routine`, and the envelope-removal
/// `mass_change` schedule.
#[derive(Debug, Default, Clone)]
pub struct MakePreCcsn13bvnExtras;

impl MakePreCcsn13bvnExtras {
    /// Constructs a new [`MakePreCcsn13bvnExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Evaluates the target `s% mass_change` in `M_sun yr^-1`
    /// (`make_pre_ccsn_13bvn/src/run_star_extras.f90:237-246`), returning
    /// `None` when upstream leaves `mass_change` unchanged.
    #[must_use]
    pub fn compute_target_mass_change(model: &StarModel) -> Option<f64> {
        let star_mass = model.mstar / spyres_const::M_SUN;
        let he_core_mass = compute_core_masses(model).he_core_mass;
        let env_mass_check = star_mass - he_core_mass;
        let active = model
            .controls
            .x_logical_ctrl
            .first()
            .copied()
            .unwrap_or(false);
        if active {
            if env_mass_check >= 1.0e-1 {
                Some(-1.0e-3)
            } else if env_mass_check <= 1.0e-1
                && env_mass_check >= model.controls.star_species_mass_min_limit
            {
                Some(-1.0e-4)
            } else {
                None
            }
        } else {
            Some(0.0)
        }
    }
}

impl StarExtras for MakePreCcsn13bvnExtras {
    fn other_alpha_mlt_handle(&self) -> Option<StarModelHookHandle> {
        Some(alpha_mlt_handle())
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let mut val = 0.0_f64;
        if model.controls.v_flag && model.controls.drag_coefficient > 0.0 {
            let nz = model.nz;
            let min_q = model.controls.min_q_for_drag;
            for k in 0..nz {
                if model.q[k] >= min_q {
                    let fdotv = model
                        .aux
                        .fdotv_drag_energy
                        .get(k)
                        .copied()
                        .unwrap_or(0.0);
                    val += fdotv * model.dm[k];
                }
            }
            val = log10(val.abs().max(1.0e-40));
        }
        Ok(vec![(String::from("log_total_drag_energy"), val)])
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let nz = model.nz;
        let mut z_div_a = Vec::with_capacity(nz);
        for k in 0..nz {
            z_div_a.push(fdiv(model.zbar[k], model.abar[k]));
        }
        let (dvdt, fdotv) = if model.controls.v_flag
            && model.controls.drag_coefficient > 0.0
        {
            (
                (0..nz)
                    .map(|k| model.aux.dvdt_drag.get(k).copied().unwrap_or(0.0))
                    .collect::<Vec<_>>(),
                (0..nz)
                    .map(|k| {
                        model
                            .aux
                            .fdotv_drag_energy
                            .get(k)
                            .copied()
                            .unwrap_or(0.0)
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            (vec![0.0; nz], vec![0.0; nz])
        };
        Ok(vec![
            (String::from("zbar_div_abar"), z_div_a),
            (String::from("dvdt_drag"), dvdt),
            (String::from("FdotV_drag_energy"), fdotv),
        ])
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if let Some(target) = Self::compute_target_mass_change(model) {
            model.apply_extras_controls_diff(
                "extras:make_pre_ccsn_13bvn",
                |c| {
                    c.mass_change = target;
                },
            );
        }
        ExtrasDirective::KeepGoing
    }
}
