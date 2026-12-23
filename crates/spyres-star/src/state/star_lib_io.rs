// SPDX-License-Identifier: GPL-3.0-or-later
//! The history, profile, photo and model wrappers of
//! `star/public/star_lib.f90`. Each forwards to the port of the routine
//! upstream calls, with the wrapper's own work (the `ierr` and `-huge`
//! conventions, `save_profiles_model_priority`, the blank-name test of
//! `star_write_photo`).
//!
//! `star_ptr(id, s, ierr)` has no counterpart: the caller passes the model.
//! An upstream `ierr = 1` with a `-huge` result is a
//! [`StarError::InvalidInput`].

use std::path::{Path, PathBuf};

use crate::controls::StarError;
use crate::io::history::{
    get_history_specs, get_history_values,
    star_get_history_output_with_columns, HistoryColumnSpec, MesaCellValue,
};
use crate::io::photo_mesa_build::MesaPhotoContext;
use crate::io::profile::eval::ProfileEvalExtras;
use crate::io::profile::writer::{write_profile_info, ProfilesIndex};
use crate::io::profile::ProfileColumnSpec;
use crate::io::profile_getval_extra::{
    get_profile_id, get_profile_val, MAX_PROFILE_OFFSET,
};
use crate::io::report::StepReportContext;
use crate::state::model::StarModel;

/// `star_history_specs` (`star/public/star_lib.f90:2934-2942`):
/// `get_history_specs(s, num, names, specs, report)`. `None` is a spec of
/// `-1`.
#[must_use]
pub fn star_history_specs(
    model: &StarModel,
    names: &[&str],
    report: bool,
) -> Vec<Option<HistoryColumnSpec>> {
    get_history_specs(model, names, report)
}

/// `star_history_values` (`star/public/star_lib.f90:2945-2958`):
/// `get_history_values`. `None` is `failed_to_find_value`; a `Some` value
/// carries `is_int_value` as its variant.
///
/// # Errors
/// As [`get_history_values`].
pub fn star_history_values(
    model: &StarModel,
    specs: &[Option<HistoryColumnSpec>],
) -> Result<Vec<Option<MesaCellValue>>, StarError> {
    get_history_values(model, specs)
}

/// `star_get1_history_value` (`star/public/star_lib.f90:3010-3016`):
/// `get1_hist_value`, with the current extra and binary history columns.
#[must_use]
pub fn star_get1_history_value(
    model: &StarModel,
    name: &str,
    extra_cols: &[(String, f64)],
    binary_cols: &[(String, f64)],
) -> Option<f64> {
    crate::io::history::names::get1_hist_value(
        model,
        name,
        extra_cols,
        binary_cols,
    )
}

/// `star_get_history_output` (`star/public/star_lib.f90:3019-3047`).
///
/// # Errors
/// As [`star_get_history_output_with_columns`]: `ierr = 1` when `name` is
/// found nowhere.
pub fn star_get_history_output(
    model: &StarModel,
    name: &str,
    extra_cols: &[(String, f64)],
    binary_cols: &[(String, f64)],
) -> Result<f64, StarError> {
    star_get_history_output_with_columns(model, name, extra_cols, binary_cols)
}

/// `star_get_history_output_by_id` (`star/public/star_lib.f90:3049-3061`):
/// `star_ptr` and then [`star_get_history_output`].
///
/// # Errors
/// As [`star_get_history_output`].
pub fn star_get_history_output_by_id(
    model: &StarModel,
    name: &str,
    extra_cols: &[(String, f64)],
    binary_cols: &[(String, f64)],
) -> Result<f64, StarError> {
    star_get_history_output(model, name, extra_cols, binary_cols)
}

/// `get_data_for_history_columns` (`star/public/star_lib.f90:712-720`):
/// `do_get_data_for_history_columns`, the history row without writing it.
///
/// # Errors
/// As [`crate::io::history::evaluate_star_history_row`].
pub fn get_data_for_history_columns(
    model: &StarModel,
    specs: &[HistoryColumnSpec],
) -> Result<Vec<(String, MesaCellValue)>, StarError> {
    crate::io::history::evaluate_star_history_row(model, specs)
}

/// `star_get_profile_id` (`star/public/star_lib.f90:2957-2966`): returns the
/// 1-based profile column ID for `name`, using `model`'s stored
/// `extra_profile_col_names` when `extra_col_names` is empty.
///
/// # Errors
/// Returns [`StarError`] if the model's nuclear network cannot be resolved.
pub fn star_get_profile_id(
    model: &StarModel,
    name: &str,
    extra_col_names: &[&str],
) -> Result<Option<usize>, StarError> {
    let net = crate::micro::micro::resolve_model_net(model)?;
    if extra_col_names.is_empty() {
        let (stored_names, _) = model.stored_extra_profile_columns();
        Ok(get_profile_id(name, &net, &stored_names))
    } else {
        Ok(get_profile_id(name, &net, extra_col_names))
    }
}

/// Returns whether `species`, `nvar_hydro`, or `change_net` changed since
/// `prev_mesh_*` was captured at the start of the current step
/// (`s% prev_mesh_species_or_nvar_hydro_changed`).
#[must_use]
pub fn star_prev_mesh_species_or_nvar_hydro_changed(model: &StarModel) -> bool {
    model.prev_mesh_species_or_nvar_hydro_changed()
}

/// `star_get_profile_val` (`star/public/star_lib.f90:2969-2974`):
/// `get_profile_val(s, id, k)` at 1-based zone `k`; `extra_col_vals` are
/// the `extra_profile_col_vals` columns (falling back to `model`'s stored
/// columns when empty).
///
/// # Errors
/// As [`get_profile_val`].
pub fn star_get_profile_val(
    model: &StarModel,
    id: usize,
    k: usize,
    extras: &ProfileEvalExtras<'_>,
    extra_col_vals: &[&[f64]],
) -> Result<f64, StarError> {
    if extra_col_vals.is_empty() {
        let (_, stored_vals) = model.stored_extra_profile_columns();
        get_profile_val(model, id, k, extras, &stored_vals)
    } else {
        get_profile_val(model, id, k, extras, extra_col_vals)
    }
}

/// `star_get_profile_output` (`star/public/star_lib.f90:2977-2991`):
/// `get_profile_id` and then `get_profile_val` at 1-based zone `k`.
///
/// # Errors
/// [`StarError::InvalidInput`] when `name` is not a profile column
/// (upstream's `ierr = 1` with `-huge`), and as [`get_profile_val`].
pub fn star_get_profile_output(
    model: &StarModel,
    name: &str,
    k: usize,
    extras: &ProfileEvalExtras<'_>,
    extra_col_names: &[&str],
    extra_col_vals: &[&[f64]],
) -> Result<f64, StarError> {
    let net = crate::micro::micro::resolve_model_net(model)?;
    let (stored_names, stored_vals) = model.stored_extra_profile_columns();
    let names = if extra_col_names.is_empty() {
        stored_names.as_slice()
    } else {
        extra_col_names
    };
    let vals = if extra_col_vals.is_empty() {
        stored_vals.as_slice()
    } else {
        extra_col_vals
    };
    let Some(id) = get_profile_id(name, &net, names) else {
        return Err(StarError::InvalidInput(format!(
            "star_get_profile_output: '{name}' is not a profile column \
             (ierr = 1, star/public/star_lib.f90:2984-2988)"
        )));
    };
    get_profile_val(model, id, k, extras, vals)
}

/// `star_get_profile_output_by_id` (`star/public/star_lib.f90:2994-3007`):
/// `star_ptr` and then [`star_get_profile_output`].
///
/// # Errors
/// As [`star_get_profile_output`].
pub fn star_get_profile_output_by_id(
    model: &StarModel,
    name: &str,
    k: usize,
    extras: &ProfileEvalExtras<'_>,
    extra_col_names: &[&str],
    extra_col_vals: &[&[f64]],
) -> Result<f64, StarError> {
    star_get_profile_output(
        model,
        name,
        k,
        extras,
        extra_col_names,
        extra_col_vals,
    )
}

/// `val_for_profile` (`star/public/star_lib.f90:1786-1795`):
/// `getval_for_profile(s, c, k, ...)` with an integer result converted to
/// `f64`.
///
/// # Errors
/// As [`get_profile_val`]. A `c` above `max_profile_offset` is an error:
/// `getval_for_profile` reads `s% profile_extra(k, c - extra_offset)` past
/// its columns there (`star/private/profile_getval.f90:306-308`; #169).
pub fn val_for_profile(
    model: &StarModel,
    c: usize,
    k: usize,
    extras: &ProfileEvalExtras<'_>,
) -> Result<f64, StarError> {
    if c > MAX_PROFILE_OFFSET {
        return Err(StarError::InvalidInput(format!(
            "val_for_profile: column {c} is past max_profile_offset; \
             upstream reads profile_extra out of bounds \
             (star/private/profile_getval.f90:306-308, #169)"
        )));
    }
    get_profile_val(model, c, k, extras, &[])
}

/// `star_set_profile_columns` (`star/public/star_lib.f90:264-271`):
/// `set_profile_columns(id, profile_columns_file, report, ierr)`, reading
/// `profile_columns_file` from the run directory `case_dir`.
///
/// # Errors
/// As [`crate::io::profile::columns::resolve_profile_columns_file`].
pub fn star_set_profile_columns(
    model: &StarModel,
    case_dir: Option<&Path>,
    profile_columns_file: &str,
) -> Result<Vec<ProfileColumnSpec>, StarError> {
    crate::io::profile::columns::resolve_profile_columns_file(
        model,
        case_dir,
        profile_columns_file,
    )
}

/// `save_profile` (`star/public/star_lib.f90:1731-1745`): sets
/// `s% save_profiles_model_priority = priority` and calls
/// `do_save_profiles`.
///
/// # Errors
/// As [`ProfilesIndex::do_save_profiles`].
#[allow(clippy::too_many_arguments)]
pub fn save_profile(
    index: &mut ProfilesIndex,
    model: &mut StarModel,
    priority: i32,
    specs: &[ProfileColumnSpec],
    ctx: &StepReportContext,
    log_dir: &Path,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
    eval_extras: &ProfileEvalExtras<'_>,
) -> Result<Option<PathBuf>, StarError> {
    model.aux.step_hist.save_profiles_model_priority = priority;
    let saved = index.do_save_profiles(
        model,
        specs,
        ctx,
        log_dir,
        extra_header_items,
        extra_cols,
        eval_extras,
    )?;
    if saved.is_some() {
        model.aux.step_hist.last_direct_saved_profile_number =
            index.entries.last().map(|e| e.profile_number);
    }
    Ok(saved)
}

/// `star_write_profile_info` (`star/public/star_lib.f90:1748-1758`):
/// `write_profile_info(s, fname, ierr)`.
///
/// # Errors
/// As [`write_profile_info`].
#[allow(clippy::too_many_arguments)]
pub fn star_write_profile_info(
    model: &StarModel,
    fname: &Path,
    specs: &[ProfileColumnSpec],
    ctx: &StepReportContext,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
    eval_extras: &ProfileEvalExtras<'_>,
) -> Result<(), StarError> {
    write_profile_info(
        model,
        specs,
        ctx,
        fname,
        extra_header_items,
        extra_cols,
        eval_extras,
    )
}

/// `star_write_photo` (`star/public/star_lib.f90:492-502`): a blank
/// `fname` writes the periodic photo (`output`), any other name that file
/// (`output_to_file`), in the run directory `case_dir`.
///
/// # Errors
/// As `write_photo_to_case_dir` (`inlist/runner/helpers.rs`).
pub fn star_write_photo(
    model: &StarModel,
    case_dir: &Path,
    fname: &str,
    ctx: &MesaPhotoContext,
) -> Result<Option<PathBuf>, StarError> {
    // `len_trim(fname) == 0` selects `output` (`:497-501`); the helper
    // takes an empty name for it.
    crate::inlist::runner::helpers::write_photo_to_case_dir(
        model,
        case_dir,
        fname.trim_end(),
        ctx,
    )
}

/// `star_save_for_restart` (`star/public/star_lib.f90:696-702`):
/// `output_to_file(filename, id, ierr)`.
///
/// # Errors
/// As `write_photo_to_case_dir` (`inlist/runner/helpers.rs`); an empty
/// `filename` is an error, as `output_to_file` cannot open a blank name.
pub fn star_save_for_restart(
    model: &StarModel,
    case_dir: &Path,
    filename: &str,
    ctx: &MesaPhotoContext,
) -> Result<Option<PathBuf>, StarError> {
    if filename.trim().is_empty() {
        return Err(StarError::IoError(String::from(
            "star_save_for_restart: output_to_file with a blank file name \
             (star/private/evolve_support.f90:293-299)",
        )));
    }
    crate::inlist::runner::helpers::write_photo_to_case_dir(
        model, case_dir, filename, ctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::io::history::HistoryColumnSpec;

    #[test]
    fn history_and_profile_output_wrappers_return_values() {
        let mut m = StarModel::new(
            2,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.model_number = 7;
        m.star_age = 123.5;
        m.r = vec![2.0e10, 1.0e10];
        let extras = [(String::from("my_extra"), 42.0)];

        m.override_controls_with("test", "define history names", |c| {
            c.output.need_to_set_history_names_etc = true;
        })
        .unwrap();
        crate::io::history::names::define_history_names(
            &mut m,
            ["star_age", "my_extra"],
        );
        m.aux.step_hist.pgstar_hist_vals = vec![123.5];

        let v1 = star_get1_history_value(&m, "star_age", &extras, &[]);
        assert_eq!(v1, Some(123.5));
        let v_ext = star_get_history_output_by_id(&m, "my_extra", &extras, &[])
            .expect("extra history col");
        assert_eq!(v_ext, 42.0);

        let specs = [HistoryColumnSpec::Scalar("model_number")];
        let row = get_data_for_history_columns(&m, &specs).expect("hist row");
        assert_eq!(row.len(), 1);
        assert_eq!(row[0].0, "model_number");
        assert!(matches!(row[0].1, MesaCellValue::Int(7)));

        let p_extras = ProfileEvalExtras::default();
        let pv = star_get_profile_output_by_id(
            &m,
            "extra_test",
            1,
            &p_extras,
            &["extra_test"],
            &[&[9.5, 4.5]],
        )
        .expect("extra profile col");
        assert_eq!(pv, 9.5);
    }
}
