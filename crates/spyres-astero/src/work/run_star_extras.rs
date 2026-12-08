// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `astero/work/src/run_star_extras.f90` (all 15
//! `run_star_extras` routines).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{MixingType, RSUN};
use spyres_math::{exp10, log10};
use spyres_star::controls::{StarControls, StarError, StarJobControls};
use spyres_star::inlist::runner::{ExtrasDirective, StarExtras};
use spyres_star::io::history::eval::star_get_history_output;
use spyres_star::io::report::surface_avg_x_by_name;
use spyres_star::state::model::StarModel;

use crate::inlist::controls::AsteroSearchControls;

/// Initializes `star_info` extras hooks for the work template
/// (`astero/work/src/run_star_extras.f90:32-56`).
///
/// # Errors
/// Propagates any [`StarError`] returned by `StarExtras::extras_controls`.
pub fn extras_controls<E: StarExtras>(
    extras: &mut E,
    model: &mut StarModel,
) -> Result<(), StarError> {
    extras.extras_controls(model)
}

/// Evaluates spectroscopic or structural constraint `name` for `model`
/// (`astero/work/src/run_star_extras.f90:58-111`).
///
/// Handles `'M_H'`, `'surface_Z_div_X'`, `'surface_He'`, and `'Rcz'` verbatim,
/// falling back to [`star_get_history_output`] otherwise.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `'Rcz'` finds no convective-zone
/// bottom in `(0.25 Rsun, 0.9 Rsun)` (where upstream leaves `intent(out) :: val`
/// uninitialized, `#169`) or propagates `star_get_history_output` failures.
pub fn set_constraint_value(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    name: &str,
) -> Result<f64, StarError> {
    let x = f_max_mesa(surface_avg_x_by_name(model, "h1"), 1.0e-10);
    let y = surface_avg_x_by_name(model, "he3")
        + surface_avg_x_by_name(model, "he4");
    let z = f_max_mesa(1.0e-99, f_min_mesa(1.0, 1.0 - x - y));

    match name {
        "M_H" => Ok(log10(z / x / ctrl.z_div_x_solar)),
        "surface_Z_div_X" => Ok(z / x),
        "surface_He" => Ok(y),
        "Rcz" => {
            if model.nz >= 2 {
                for i in 0..(model.nz - 1) {
                    if model.mixing_type[i + 1] != MixingType::ConvectiveMixing
                        && model.mixing_type[i] == MixingType::ConvectiveMixing
                        && model.r[i + 1] > 0.25 * RSUN
                        && model.r[i] < 0.9 * RSUN
                    {
                        return Ok(model.r[i] / RSUN);
                    }
                }
            }
            Err(StarError::InvalidInput(String::from(
                "set_constraint_value('Rcz'): no convection-zone bottom found \
                 with r(i+1) > 0.25 Rsun and r(i) < 0.9 Rsun",
            )))
        }
        other => star_get_history_output(model, other),
    }
}

/// Applies search parameter `name` with value `val` to `&star_job` and
/// `&controls` (`astero/work/src/run_star_extras.f90:113-182`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `name` is unrecognized (`ierr = -1`
/// at `:178`).
pub fn set_param(
    job: &mut StarJobControls,
    controls: &mut StarControls,
    ctrl: &AsteroSearchControls,
    name: &str,
    val: f64,
) -> Result<(), StarError> {
    match name {
        "initial_mass" => {
            job.new_mass = val;
            job.relax_initial_mass = true;
            controls.initial_mass = val;
        }
        "initial_Y" => {
            job.initial_he3 = ctrl.y_frac_he3 * val;
            job.initial_he4 = val - job.initial_he3;
            job.set_uniform_initial_composition = true;
        }
        "initial_FeH" => {
            let z_div_x = ctrl.z_div_x_solar * exp10(val);
            let (x, y);
            if ctrl.y_depends_on_z {
                let c = 1.0 + z_div_x * (1.0 + ctrl.dydz);
                x = (1.0 - ctrl.y0) / c;
                y = (ctrl.y0 + z_div_x * (ctrl.dydz + ctrl.y0)) / c;
                job.initial_he3 = ctrl.y_frac_he3 * y;
                job.initial_he4 = y - job.initial_he3;
            } else {
                y = job.initial_he3 / ctrl.y_frac_he3;
                x = (1.0 - y) / (1.0 + z_div_x);
            }
            job.initial_h1 = x;
            job.initial_h2 = 0.0;
            job.set_uniform_initial_composition = true;
        }
        "alpha" => {
            controls.mixing_length_alpha = val;
        }
        "f_ov" => {
            let ov = &mut controls.mix_wind.overshoot_sets[0];
            if val > 0.0 {
                ov.scheme = String::from("exponential");
                ov.zone_type = String::from("any");
                ov.zone_loc = String::from("any");
                ov.bdy_loc = String::from("any");
                ov.f = val;
                ov.f0 = ctrl.f0_ov_div_f_ov * val;
            } else {
                ov.scheme.clear();
                ov.zone_type.clear();
                ov.zone_loc.clear();
                ov.bdy_loc.clear();
                ov.f = 0.0;
                ov.f0 = 0.0;
            }
        }
        _ => {
            return Err(StarError::InvalidInput(format!(
                "invalid name in set_param: {name}"
            )));
        }
    }
    Ok(())
}

/// Template `extras_startup` no-op (`astero/work/src/run_star_extras.f90:184-192`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn extras_startup(
    _model: &mut StarModel,
    _restart: bool,
) -> Result<(), StarError> {
    Ok(())
}

/// Template `extras_after_evolve` no-op
/// (`astero/work/src/run_star_extras.f90:194-201`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn extras_after_evolve(_model: &mut StarModel) -> Result<(), StarError> {
    Ok(())
}

/// Template `extras_check_model` returning `KeepGoing`
/// (`astero/work/src/run_star_extras.f90:203-224`).
#[must_use]
pub fn extras_check_model(_model: &StarModel) -> ExtrasDirective {
    ExtrasDirective::KeepGoing
}

/// Template `how_many_extra_history_columns` returning `0`
/// (`astero/work/src/run_star_extras.f90:226-234`).
#[must_use]
pub fn how_many_extra_history_columns(_model: &StarModel) -> usize {
    0
}

/// Template `data_for_extra_history_columns` returning empty
/// (`astero/work/src/run_star_extras.f90:236-245`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn data_for_extra_history_columns(
    _model: &StarModel,
) -> Result<Vec<(String, f64)>, StarError> {
    Ok(Vec::new())
}

/// Template `how_many_extra_profile_columns` returning `0`
/// (`astero/work/src/run_star_extras.f90:247-256`).
#[must_use]
pub fn how_many_extra_profile_columns(_model: &StarModel) -> usize {
    0
}

/// Template `data_for_extra_profile_columns` returning empty
/// (`astero/work/src/run_star_extras.f90:258-270`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn data_for_extra_profile_columns(
    _model: &StarModel,
) -> Result<Vec<(String, Vec<f64>)>, StarError> {
    Ok(Vec::new())
}

/// Template `how_many_extra_history_header_items` returning `0`
/// (`astero/work/src/run_star_extras.f90:272-280`).
#[must_use]
pub fn how_many_extra_history_header_items(_model: &StarModel) -> usize {
    0
}

/// Template `data_for_extra_history_header_items` returning empty
/// (`astero/work/src/run_star_extras.f90:282-297`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn data_for_extra_history_header_items(
    _model: &StarModel,
) -> Result<Vec<(String, f64)>, StarError> {
    Ok(Vec::new())
}

/// Template `how_many_extra_profile_header_items` returning `0`
/// (`astero/work/src/run_star_extras.f90:299-307`).
#[must_use]
pub fn how_many_extra_profile_header_items(_model: &StarModel) -> usize {
    0
}

/// Template `data_for_extra_profile_header_items` returning empty
/// (`astero/work/src/run_star_extras.f90:309-324`).
///
/// # Errors
/// Never returns an error in the default template.
pub fn data_for_extra_profile_header_items(
    _model: &StarModel,
) -> Result<Vec<(String, f64)>, StarError> {
    Ok(Vec::new())
}

/// Template `extras_finish_step` returning `KeepGoing`
/// (`astero/work/src/run_star_extras.f90:327-335`).
#[must_use]
pub fn extras_finish_step(_model: &StarModel) -> ExtrasDirective {
    ExtrasDirective::KeepGoing
}

#[cfg(test)]
mod tests {
    use spyres_const::{MixingType, RSUN};
    use spyres_star::controls::{StarControls, StarJobControls};
    use spyres_star::load_zams_model;

    use super::{
        data_for_extra_history_columns, data_for_extra_history_header_items,
        data_for_extra_profile_columns, data_for_extra_profile_header_items,
        extras_after_evolve, extras_check_model, extras_controls,
        extras_finish_step, extras_startup, how_many_extra_history_columns,
        how_many_extra_history_header_items, how_many_extra_profile_columns,
        how_many_extra_profile_header_items, set_constraint_value, set_param,
    };
    use crate::inlist::controls::AsteroSearchControls;
    use crate::work::WorkRunStarExtras;

    #[test]
    fn smoke_work_run_star_extras_params_and_constraints() {
        let ctrl = AsteroSearchControls::default();
        let mut job = StarJobControls::default();
        let mut controls = StarControls::default();

        set_param(&mut job, &mut controls, &ctrl, "initial_mass", 1.1).unwrap();
        assert_eq!(controls.initial_mass, 1.1);
        set_param(&mut job, &mut controls, &ctrl, "initial_Y", 0.27).unwrap();
        set_param(&mut job, &mut controls, &ctrl, "initial_FeH", 0.0).unwrap();
        set_param(&mut job, &mut controls, &ctrl, "alpha", 1.9).unwrap();
        set_param(&mut job, &mut controls, &ctrl, "f_ov", 0.015).unwrap();
        assert_eq!(controls.mix_wind.overshoot_sets[0].scheme, "exponential");
        set_param(&mut job, &mut controls, &ctrl, "f_ov", 0.0).unwrap();
        assert_eq!(controls.mix_wind.overshoot_sets[0].scheme, "");
        assert!(
            set_param(&mut job, &mut controls, &ctrl, "bogus", 1.0).is_err()
        );

        let mut model = load_zams_model(
            StarControls::default(),
            StarJobControls::default(),
        )
        .unwrap();
        model.mixing_type = vec![MixingType::NoMixing; model.nz];
        model.mixing_type[0] = MixingType::ConvectiveMixing;
        model.r[0] = 0.72 * RSUN;
        model.r[1] = 0.71 * RSUN;

        let mh = set_constraint_value(&model, &ctrl, "M_H").unwrap();
        assert!(mh.is_finite());
        let rcz = set_constraint_value(&model, &ctrl, "Rcz").unwrap();
        assert!((rcz - 0.72).abs() < 1.0e-12);

        let mut w = WorkRunStarExtras::default();
        extras_controls(&mut w, &mut model).unwrap();
        extras_startup(&mut model, false).unwrap();
        extras_after_evolve(&mut model).unwrap();
        let _ = extras_check_model(&model);
        let _ = extras_finish_step(&model);
        assert_eq!(how_many_extra_history_columns(&model), 0);
        assert_eq!(data_for_extra_history_columns(&model).unwrap(), Vec::new());
        assert_eq!(how_many_extra_profile_columns(&model), 0);
        assert_eq!(data_for_extra_profile_columns(&model).unwrap(), Vec::new());
        assert_eq!(how_many_extra_history_header_items(&model), 0);
        assert_eq!(
            data_for_extra_history_header_items(&model).unwrap(),
            Vec::new()
        );
        assert_eq!(how_many_extra_profile_header_items(&model), 0);
        assert_eq!(
            data_for_extra_profile_header_items(&model).unwrap(),
            Vec::new()
        );
    }
}
