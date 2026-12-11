// SPDX-License-Identifier: GPL-3.0-or-later
//! Remaining public routines of `star/public/star_lib.f90` (unwired T0 batch):
//! namelist I/O, model queries, history/profile column queries, abundance
//! adjustment and smoothing, TDC pulsation remeshing, `j_rot_flag` toggling,
//! relaxation drivers, center/surface shell removal, and `create_RSP2_model`.

use std::fs;
use std::path::Path;

use spyres_math::safe_log10;

use crate::controls::StarError;
use crate::evolve::evolve::set_age;
use crate::init::adjust_xyz_extra::{
    do_replace, do_set_abundance, do_uniform_mix_envelope_down_to_t,
    do_uniform_mix_section, set_uniform_xa_from_file,
};
use crate::init::remove_shells_extra::{
    do_limit_center_log_p, do_remove_center_at_cell_k,
    do_remove_center_at_inner_max_abs_v, do_remove_center_by_c12_o16,
    do_remove_center_by_he4, do_remove_center_by_infall_kms,
    do_remove_center_by_log_rho, do_remove_center_by_mass_gm,
    do_remove_center_by_radius_cm, do_remove_center_by_si28,
    do_remove_center_by_ye, do_remove_center_to_reduce_co56_ni56,
    do_remove_fe_core, do_remove_surface_at_he_core_boundary,
    do_remove_surface_by_density, do_remove_surface_by_mass_gm,
    do_remove_surface_by_optical_depth, do_remove_surface_by_pressure,
    do_remove_surface_by_q, do_remove_surface_by_radius_cm,
    do_remove_surface_by_v_surf_div_cs,
    do_remove_surface_by_v_surf_div_v_escape, do_remove_surface_by_v_surf_km_s,
    do_zero_inner_v_by_mass_gm,
};
use crate::inlist::runner::StarExtras;
use crate::io::history::{HistoryColumnSpec, MesaCellValue};
use crate::io::profile::eval::{
    eval_profile_scalar, ProfileEvalExtras, ProfilePrefixCache,
};
use crate::io::profile::ProfileColumnSpec;
use crate::io::profile_getval_extra::eval_nuclide_prop;
use crate::io::report::{
    iso_slot_for_chem_id, resolve_iso_slot, StepReportContext,
};
use crate::state::aux_hooks::ResultReason;
use crate::state::model::StarModel;
use crate::state::star_lib_history_ids::do_get_history_id;
use crate::state::star_lib_namelist::{
    do_write_star_job, get_control, get_star_job, set_control, set_star_job,
    write_controls,
};
use crate::state::star_lib_relax::{
    do_relax_dxdt_nuc_factor, do_relax_eps_nuc_factor, do_relax_l_center,
    do_relax_mass_change, do_relax_max_surf_dq, do_relax_opacity_factor,
    do_relax_opacity_max, do_relax_r_center, do_relax_to_limit,
    do_relax_to_xaccrete, do_relax_tsurf_factor, do_relax_v_center,
    OpacityFactorState, TsurfFactorState,
};
use crate::state::star_lib_tdc::{
    set_j_rot_flag, set_tdc_to_rsp2_mesh, JRotFlagState, TdcHydroRemeshConfig,
};
use crate::state::star_utils_ext::{
    do_boxcar_mixing, get_tau_at_r, interp_xa_to_pt, set_zero_alpha_rti,
    smooth_abundances,
};

/// Evaluated column data returned by [`get_data_for_profile_columns`]
/// (`star/public/star_lib.f90:730-744`).
#[derive(Debug, Clone)]
pub struct ProfileColumnsData {
    /// Column names (`num_columns`).
    pub names: Vec<String>,
    /// Column-major values `vals[col][zone]` (`num_columns` x `nz`).
    pub vals: Vec<Vec<f64>>,
    /// Whether each column holds integer values (`is_int[col]`).
    pub is_int: Vec<bool>,
}

/// Writes the `&star_job` namelist of `model` to `filename`
/// (`write_star_job` in `star/public/star_lib.f90:130-137`).
///
/// # Errors
/// Propagates [`do_write_star_job`] serialization or I/O errors.
pub fn write_star_job(
    model: &StarModel,
    filename: &str,
) -> Result<(), StarError> {
    do_write_star_job(model, filename)
}

/// Writes the `&star_job` namelist of `model` identified by `id` to `filename`
/// (`write_star_job_id` in `star/public/star_lib.f90:139-149`).
///
/// # Errors
/// Propagates [`write_star_job`] errors.
pub fn write_star_job_id(
    model: &StarModel,
    filename: &str,
) -> Result<(), StarError> {
    write_star_job(model, filename)
}

/// Sets `model.controls.output.log_directory` (`set_dir_for_logs_and_profiles`
/// in `star/public/star_lib.f90:234-242`).
pub fn set_dir_for_logs_and_profiles(model: &mut StarModel, dir_name: &str) {
    dir_name.clone_into(&mut model.controls.output.log_directory);
}

/// Returns the 1-based standard history column ID for `cname` (or `0` if not
/// found) (`star_get_history_column_id` in `star/public/star_lib.f90:255-261`).
#[must_use]
pub fn star_get_history_column_id(cname: &str) -> usize {
    do_get_history_id(cname)
}

/// Returns `true` if `restart_filename` exists on disk
/// (`doing_a_restart` in `star/public/star_lib.f90:467-471` and
/// `doing_restart` in `star/private/init.f90:1163-1166`).
#[must_use]
pub fn doing_a_restart(restart_filename: &str) -> bool {
    let trimmed = restart_filename.trim_end();
    !trimmed.is_empty() && Path::new(trimmed).exists()
}

fn read_saved_model_header_props(
    fname: &str,
) -> Result<(Option<usize>, Option<f64>), StarError> {
    let text = fs::read_to_string(fname.trim()).map_err(|e| {
        StarError::IoError(format!(
            "failed to open saved model '{}': {e} \
             (star/private/read_model.f90:718-722)",
            fname.trim()
        ))
    })?;
    let mut lines = text.lines().peekable();
    // Skip optional leading comment lines (`write_model` emits `!` preamble)
    // and consume the `file_type` header line (`read_model.f90:723-732`).
    let mut found_file_type = false;
    while let Some(line) = lines.peek() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('!') {
            lines.next();
            continue;
        }
        lines.next();
        found_file_type = true;
        break;
    }
    if !found_file_type {
        return Err(StarError::IoError(format!(
            "saved model '{}' missing header line \
             (star/private/read_model.f90:723-732)",
            fname.trim()
        )));
    }
    // Skip blank separator lines between file_type and property lines.
    while let Some(line) = lines.peek() {
        if line.trim().is_empty() {
            lines.next();
        } else {
            break;
        }
    }

    let mut model_number: Option<usize> = None;
    let mut star_age: Option<f64> = None;
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("model_number") {
            let tok = rest.split_whitespace().next().unwrap_or("");
            if let Ok(v) = tok.parse::<f64>() {
                model_number = Some(v as usize);
            } else if let Ok(v) = tok.parse::<usize>() {
                model_number = Some(v);
            }
        } else if let Some(rest) = trimmed.strip_prefix("star_age") {
            let tok = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .replace(['d', 'D'], "e");
            if let Ok(v) = tok.parse::<f64>() {
                star_age = Some(v);
            }
        }
    }
    Ok((model_number, star_age))
}

/// Reads `model_number` from a saved `.mod` file header, leaving
/// `model_number` unchanged if absent (`star_number_from_saved_model` in
/// `star/public/star_lib.f90:514-521`).
///
/// # Errors
/// Returns [`StarError::IoError`] if `fname` cannot be read or lacks a header.
pub fn star_number_from_saved_model(
    fname: &str,
    model_number: &mut usize,
) -> Result<(), StarError> {
    let (mn, _) = read_saved_model_header_props(fname)?;
    if let Some(v) = mn {
        *model_number = v;
    }
    Ok(())
}

/// Reads `star_age` from a saved `.mod` file header, leaving `star_age`
/// unchanged if absent (`star_age_from_saved_model` in
/// `star/public/star_lib.f90:524-531`).
///
/// # Errors
/// Returns [`StarError::IoError`] if `fname` cannot be read or lacks a header.
pub fn star_age_from_saved_model(
    fname: &str,
    star_age: &mut f64,
) -> Result<(), StarError> {
    let (_, age) = read_saved_model_header_props(fname)?;
    if let Some(v) = age {
        *star_age = v;
    }
    Ok(())
}

/// Writes `model.controls` as a `&controls` namelist file to `filename`
/// (`star_write_controls` in `star/public/star_lib.f90:672-681`).
///
/// # Errors
/// Propagates [`write_controls`] serialization or I/O errors.
pub fn star_write_controls(
    model: &StarModel,
    filename: &str,
) -> Result<(), StarError> {
    write_controls(model, filename)
}

/// Returns the number of standard history columns in `history_column_spec`
/// (`num_standard_history_columns` in `star/public/star_lib.f90:705-708`).
#[must_use]
pub fn num_standard_history_columns(
    history_column_spec: &[HistoryColumnSpec],
) -> usize {
    history_column_spec.len()
}

/// Returns the expanded count of standard profile columns across `specs`
/// (`num_standard_profile_columns` in `star/public/star_lib.f90:723-727` and
/// `do_get_num_standard_profile_columns` in `star/private/profile.f90:297-321`).
#[must_use]
pub fn num_standard_profile_columns(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
) -> usize {
    let mut numcols = 0_usize;
    for sp in specs {
        match sp {
            ProfileColumnSpec::AddAbundances
            | ProfileColumnSpec::AddLogAbundances => {
                numcols += model.species;
            }
            ProfileColumnSpec::Scalar(_)
            | ProfileColumnSpec::Nuclide(_, _)
            | ProfileColumnSpec::LogNuclide(_, _)
            | ProfileColumnSpec::CategoryEps(_)
            | ProfileColumnSpec::NuclideProp(_, _, _)
            | ProfileColumnSpec::RateProp(_, _)
            | ProfileColumnSpec::Extra(_) => {
                numcols += 1;
            }
            ProfileColumnSpec::AddRates(_) => {}
        }
    }
    numcols
}

/// Evaluates all standard profile column names, values, and integer flags across
/// zones `0..model.nz` (`get_data_for_profile_columns` in
/// `star/public/star_lib.f90:730-744` and `do_get_data_for_profile_columns` in
/// `star/private/profile.f90:324-336`).
///
/// # Errors
/// Returns [`StarError`] if report-context computation or scalar evaluation fails.
pub fn get_data_for_profile_columns(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
) -> Result<ProfileColumnsData, StarError> {
    let nz = model.nz;
    let ctx = StepReportContext::compute_checked(model)?;
    let prefixes = ProfilePrefixCache::build(model, &ctx, specs);
    let extras = ProfileEvalExtras::default();
    let mut names = Vec::new();
    let mut vals = Vec::new();
    let mut is_int = Vec::new();

    for sp in specs {
        match sp {
            ProfileColumnSpec::Scalar(name) => {
                names.push((*name).to_owned());
                let mut col = Vec::with_capacity(nz);
                let mut col_is_int = false;
                for k in 0..nz {
                    match eval_profile_scalar(name, model, &ctx, &prefixes, k) {
                        MesaCellValue::Int(v) => {
                            if k == 0 {
                                col_is_int = true;
                            }
                            col.push(v as f64);
                        }
                        MesaCellValue::Float(v) => col.push(v),
                    }
                }
                vals.push(col);
                is_int.push(col_is_int);
            }
            ProfileColumnSpec::AddAbundances => {
                for (j, iso) in model.iso_names.iter().enumerate() {
                    names.push(iso.clone());
                    vals.push((0..nz).map(|k| model.cell_xa(k)[j]).collect());
                    is_int.push(false);
                }
            }
            ProfileColumnSpec::AddLogAbundances => {
                for (j, iso) in model.iso_names.iter().enumerate() {
                    names.push(format!("log_{iso}"));
                    vals.push(
                        (0..nz)
                            .map(|k| safe_log10(model.cell_xa(k)[j]))
                            .collect(),
                    );
                    is_int.push(false);
                }
            }
            ProfileColumnSpec::Nuclide(_, iso) => {
                let slot =
                    resolve_iso_slot(model, iso).ok().and_then(|(_, s)| s);
                names.push(iso.clone());
                vals.push(
                    (0..nz)
                        .map(|k| slot.map_or(0.0, |j| model.cell_xa(k)[j]))
                        .collect(),
                );
                is_int.push(false);
            }
            ProfileColumnSpec::LogNuclide(_, iso) => {
                let slot =
                    resolve_iso_slot(model, iso).ok().and_then(|(_, s)| s);
                names.push(format!("log_{iso}"));
                vals.push(
                    (0..nz)
                        .map(|k| {
                            slot.map_or(-99.0, |j| {
                                safe_log10(model.cell_xa(k)[j])
                            })
                        })
                        .collect(),
                );
                is_int.push(false);
            }
            ProfileColumnSpec::CategoryEps(cid) => {
                let cname =
                    spyres_chem::category_name(*cid).unwrap_or("unknown");
                names.push(cname.to_owned());
                vals.push(
                    (0..nz)
                        .map(|k| {
                            model
                                .aux
                                .eps_nuc_categories
                                .get(k)
                                .map_or(0.0, |c| c[cid - 1])
                        })
                        .collect(),
                );
                is_int.push(false);
            }
            ProfileColumnSpec::NuclideProp(prop, cid, iso) => {
                let slot = iso_slot_for_chem_id(model, *cid);
                names.push(format!("{}{iso}", prop.header_prefix()));
                let mut col = Vec::with_capacity(nz);
                for k in 0..nz {
                    col.push(eval_nuclide_prop(
                        model, *prop, *cid, slot, k, &extras,
                    )?);
                }
                vals.push(col);
                is_int.push(false);
            }
            ProfileColumnSpec::RateProp(kind, rname) => {
                names.push(format!("{}{rname}", kind.header_prefix()));
                vals.push(vec![0.0; nz]);
                is_int.push(false);
            }
            ProfileColumnSpec::AddRates(_) => {}
            ProfileColumnSpec::Extra(slot_1based) => {
                names.push(format!("extra_{slot_1based}"));
                vals.push(vec![0.0; nz]);
                is_int.push(false);
            }
        }
    }
    Ok(ProfileColumnsData {
        names,
        vals,
        is_int,
    })
}

/// Sets `star_age` (years) and `time_sec` (seconds) on `model`
/// (`star_set_age` in `star/public/star_lib.f90:784-790`).
pub fn star_set_age(model: &mut StarModel, age_years: f64) {
    set_age(model, age_years);
}

/// Enables or disables the coupled `j_rot` solver variable on `model`
/// (`star_set_j_rot_flag` in `star/public/star_lib.f90:812-819`).
///
/// # Errors
/// Propagates [`set_j_rot_flag`] errors.
pub fn star_set_j_rot_flag(
    model: &mut StarModel,
    state: &mut JRotFlagState,
    j_rot_flag: bool,
) -> Result<(), StarError> {
    set_j_rot_flag(model, state, j_rot_flag)
}

/// Remeshes `model` for TDC pulsation modeling
/// (`remesh_for_TDC_pulsation` in `star/public/star_lib.f90:821-829`).
///
/// # Errors
/// Propagates [`set_tdc_to_rsp2_mesh`] errors.
pub fn remesh_for_tdc_pulsation(
    model: &mut StarModel,
    cfg: &TdcHydroRemeshConfig,
) -> Result<(), StarError> {
    set_tdc_to_rsp2_mesh(model, cfg)
}

/// Returns `true` when catalog nuclide `species_chem_id` is in `model`'s
/// reaction network (`is_included_in_net` in
/// `star/public/star_lib.f90:961-972`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `species_chem_id == 0` or exceeds
/// `model.net_iso.len()` (`#169`, `#1324` upstream unguarded 1-based `net_iso` index).
pub fn is_included_in_net(
    model: &StarModel,
    species_chem_id: usize,
) -> Result<bool, StarError> {
    if species_chem_id == 0 || species_chem_id >= model.net_iso.len() {
        return Err(StarError::InvalidInput(format!(
            "is_included_in_net: chem_id {species_chem_id} out of bounds \
             (star/public/star_lib.f90:971; #169, #1324)"
        )));
    }
    Ok(model.net_iso[species_chem_id].is_some())
}

/// Reads a uniform abundance profile from `file_for_uniform_xa` and applies it
/// to every zone of `model` (`star_uniform_xa_from_file` in
/// `star/public/star_lib.f90:995-1001`).
///
/// # Errors
/// Propagates [`set_uniform_xa_from_file`] errors.
pub fn star_uniform_xa_from_file(
    model: &mut StarModel,
    file_for_uniform_xa: &str,
) -> Result<(), StarError> {
    set_uniform_xa_from_file(model, Path::new(file_for_uniform_xa))
}

/// Zeroes `alpha_RTI` across all cells when `u_flag` is set
/// (`star_zero_alpha_RTI` in `star/public/star_lib.f90:1071-1076`).
///
/// # Errors
/// Propagates [`set_zero_alpha_rti`] errors.
pub fn star_zero_alpha_rti(model: &mut StarModel) -> Result<(), StarError> {
    set_zero_alpha_rti(model)
}

/// Replaces `chem1` by `chem2` across all zones, 1-based `1..=nz`
/// (`star_replace_element` in `star/public/star_lib.f90:1139-1149`).
///
/// # Errors
/// Propagates [`replace_element_in_section`] errors.
pub fn star_replace_element(
    model: &mut StarModel,
    chem1: usize,
    chem2: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    replace_element_in_section(model, chem1, chem2, 1, nz)
}

/// Replaces `chem1` by `chem2` in 1-based inclusive zones `nzlo..=nzhi`
/// (`replace_element_in_section` in `star/public/star_lib.f90:1152-1164`).
///
/// # Errors
/// Propagates [`do_replace`] errors.
pub fn replace_element_in_section(
    model: &mut StarModel,
    chem1: usize,
    chem2: usize,
    nzlo: usize,
    nzhi: usize,
) -> Result<(), StarError> {
    do_replace(model, chem1, chem2, nzlo, nzhi)
}

/// Sets `chem_id` mass fraction to `new_frac` uniformly across all zones,
/// rescaling remaining species (`star_set_abundance` in
/// `star/public/star_lib.f90:1167-1179`).
///
/// # Errors
/// Propagates [`set_abundance_in_section`] errors.
pub fn star_set_abundance(
    model: &mut StarModel,
    chem_id: usize,
    new_frac: f64,
) -> Result<(), StarError> {
    let nz = model.nz;
    set_abundance_in_section(model, chem_id, new_frac, 1, nz)
}

/// Sets `chem_id` mass fraction to `new_frac` across 1-based inclusive zones
/// `nzlo..=nzhi`, rescaling remaining species (`set_abundance_in_section` in
/// `star/public/star_lib.f90:1182-1195`).
///
/// # Errors
/// Propagates [`do_set_abundance`] errors.
pub fn set_abundance_in_section(
    model: &mut StarModel,
    chem_id: usize,
    new_frac: f64,
    nzlo: usize,
    nzhi: usize,
) -> Result<(), StarError> {
    do_set_abundance(model, chem_id, new_frac, nzlo, nzhi)
}

/// Uniformly mixes `model.xa` across 1-based inclusive cells `nzlo..=nzhi`
/// (`uniform_mix_section` in `star/public/star_lib.f90:1198-1210`).
///
/// # Errors
/// Propagates [`do_uniform_mix_section`] errors.
pub fn uniform_mix_section(
    model: &mut StarModel,
    nzlo: usize,
    nzhi: usize,
) -> Result<(), StarError> {
    do_uniform_mix_section(model, nzlo, nzhi)
}

/// Uniformly mixes envelope abundances from the surface down to `T <= temp_k`
/// (`uniform_mix_envelope_down_to_T` in
/// `star/public/star_lib.f90:1213-1225`).
///
/// # Errors
/// Propagates [`do_uniform_mix_envelope_down_to_t`] errors.
pub fn uniform_mix_envelope_down_to_t(
    model: &mut StarModel,
    temp_k: f64,
) -> Result<(), StarError> {
    do_uniform_mix_envelope_down_to_t(model, temp_k)
}

/// Returns `model.dt_next` (`s`) (`get_dt_next` in
/// `star/public/star_lib.f90:1230-1242`).
#[must_use]
pub const fn get_dt_next(model: &StarModel) -> f64 {
    model.dt_next
}

/// Sets `model.dt_next` (`s`) (`set_dt_next` in
/// `star/public/star_lib.f90:1245-1254`).
pub fn set_dt_next(model: &mut StarModel, dt: f64) {
    model.dt_next = dt;
}

/// Relaxes `model.r_center` toward `new_r_center` (`cm`)
/// (`star_relax_R_center` in `star/public/star_lib.f90:1332-1341`).
///
/// # Errors
/// Propagates [`do_relax_r_center`] errors.
pub fn star_relax_r_center(
    model: &mut StarModel,
    new_r_center: f64,
    dlgr_per_step: f64,
    relax_r_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_r_center(
        model,
        new_r_center,
        dlgr_per_step,
        relax_r_center_dt,
        extras,
    )
}

/// Relaxes `model.v_center` toward `new_v_center` ($\mathrm{cm\,s^{-1}}$)
/// (`star_relax_v_center` in `star/public/star_lib.f90:1344-1353`).
///
/// # Errors
/// Propagates [`do_relax_v_center`] errors.
pub fn star_relax_v_center(
    model: &mut StarModel,
    new_v_center: f64,
    dv_per_step: f64,
    relax_v_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_v_center(
        model,
        new_v_center,
        dv_per_step,
        relax_v_center_dt,
        extras,
    )
}

/// Relaxes `model.l_center` toward `new_l_center` ($\mathrm{erg\,s^{-1}}$)
/// (`star_relax_L_center` in `star/public/star_lib.f90:1356-1365`).
///
/// # Errors
/// Propagates [`do_relax_l_center`] errors.
pub fn star_relax_l_center(
    model: &mut StarModel,
    new_l_center: f64,
    dlgl_per_step: f64,
    relax_l_center_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_l_center(
        model,
        new_l_center,
        dlgl_per_step,
        relax_l_center_dt,
        extras,
    )
}

/// Relaxes `dxdt_nuc_factor` geometrically toward `new_value`
/// (`star_relax_dxdt_nuc_factor` in `star/public/star_lib.f90:1368-1375`).
///
/// # Errors
/// Propagates [`do_relax_dxdt_nuc_factor`] errors.
pub fn star_relax_dxdt_nuc_factor(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_dxdt_nuc_factor(model, new_value, per_step_multiplier, extras)
}

/// Relaxes `eps_nuc_factor` geometrically toward `new_value`
/// (`star_relax_eps_nuc_factor` in `star/public/star_lib.f90:1378-1385`).
///
/// # Errors
/// Propagates [`do_relax_eps_nuc_factor`] errors.
pub fn star_relax_eps_nuc_factor(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_eps_nuc_factor(model, new_value, per_step_multiplier, extras)
}

/// Relaxes `opacity_max` geometrically toward `new_value`
/// (`star_relax_opacity_max` in `star/public/star_lib.f90:1388-1395`).
///
/// # Errors
/// Propagates [`do_relax_opacity_max`] errors.
pub fn star_relax_opacity_max(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_opacity_max(model, new_value, per_step_multiplier, extras)
}

/// Relaxes `max_surface_cell_dq` geometrically toward `new_value`
/// (`star_relax_max_surf_dq` in `star/public/star_lib.f90:1398-1405`).
///
/// # Errors
/// Propagates [`do_relax_max_surf_dq`] errors.
pub fn star_relax_max_surf_dq(
    model: &mut StarModel,
    new_value: f64,
    per_step_multiplier: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_max_surf_dq(model, new_value, per_step_multiplier, extras)
}

/// Smoothly converts model abundances to accretion composition over
/// `num_steps_to_use` steps
/// (`star_relax_to_xaccrete` in `star/public/star_lib.f90:1461-1469`).
///
/// # Errors
/// Propagates [`do_relax_to_xaccrete`] errors.
pub fn star_relax_to_xaccrete(
    model: &mut StarModel,
    num_steps_to_use: isize,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_to_xaccrete(model, num_steps_to_use, extras)
}

/// Relaxes `opacity_factor` linearly toward `new_opacity_factor`, updating
/// `opacity_state.force_opacity_factor` after evolution
/// (`star_relax_opacity_factor` in `star/public/star_lib.f90:1511-1519`).
///
/// # Errors
/// Propagates [`do_relax_opacity_factor`] errors.
pub fn star_relax_opacity_factor(
    model: &mut StarModel,
    opacity_state: &mut OpacityFactorState,
    new_opacity_factor: f64,
    dopacity_factor: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_opacity_factor(
        model,
        opacity_state,
        new_opacity_factor,
        dopacity_factor,
        extras,
    )
}

/// Relaxes `tsurf_factor` logarithmically toward `new_tsurf_factor`
/// (`star_relax_Tsurf_factor` in `star/public/star_lib.f90:1522-1530`).
///
/// # Errors
/// Propagates [`do_relax_tsurf_factor`] errors.
pub fn star_relax_tsurf_factor(
    model: &mut StarModel,
    tsurf_state: &mut TsurfFactorState,
    new_tsurf_factor: f64,
    dlog_tsurf_factor: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_tsurf_factor(
        model,
        tsurf_state,
        new_tsurf_factor,
        dlog_tsurf_factor,
        extras,
    )
}

/// Relaxes `mass_change` linearly from `initial_mass_change` to
/// `final_mass_change` (`star_relax_mass_change` in
/// `star/public/star_lib.f90:1562-1570`).
///
/// # Errors
/// Propagates [`do_relax_mass_change`] errors.
pub fn star_relax_mass_change(
    model: &mut StarModel,
    min_steps: usize,
    initial_mass_change: f64,
    final_mass_change: f64,
    relax_mass_change_max_yrs_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_mass_change(
        model,
        min_steps,
        initial_mass_change,
        final_mass_change,
        relax_mass_change_max_yrs_dt,
        extras,
    )
}

/// Evolves `model` until stopping limits return termination
/// (`star_evolve_to_limit` in `star/public/star_lib.f90:1583-1589`).
///
/// # Errors
/// Propagates [`do_relax_to_limit`] errors.
pub fn star_evolve_to_limit(
    model: &mut StarModel,
    restore_at_end: bool,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_relax_to_limit(model, restore_at_end, extras)
}

/// Returns active grid zone count `model.nz`
/// (`star_zones` in `star/public/star_lib.f90:1799-1809`).
#[must_use]
pub const fn star_zones(model: &StarModel) -> usize {
    model.nz
}

/// Returns current model number `model.model_number`
/// (`get_model_number` in `star/public/star_lib.f90:1997-2007`).
#[must_use]
pub const fn get_model_number(model: &StarModel) -> usize {
    model.model_number
}

/// Interpolates species `j_1based` abundance to cell outer face `k`
/// (`star_interp_xa_to_pt` in `star/public/star_lib.f90:2038-2044`).
///
/// # Errors
/// Propagates [`interp_xa_to_pt`] errors.
pub fn star_interp_xa_to_pt(
    xa: &[f64],
    species: usize,
    j_1based: usize,
    k: usize,
    sz: usize,
    dq: &[f64],
    debug_str: &str,
) -> Result<f64, StarError> {
    interp_xa_to_pt(xa, species, j_1based, k, sz, dq, debug_str)
}

/// Maps `ResultReason` to its 1-based upstream MESA integer code and returns it
/// along with `model.aux.step_hist.result_reason`
/// (`get_result_reason` in `star/public/star_lib.f90:2273-2283` and
/// `star_data/public/star_data_def.inc:312-329`).
#[must_use]
pub const fn get_result_reason(model: &StarModel) -> i32 {
    match model.aux.step_hist.result_reason {
        ResultReason::Normal => 1,
        ResultReason::DtIsZero => 2,
        ResultReason::NonzeroIerr => 3,
        ResultReason::HydroFailedToConverge => 4,
        ResultReason::AdjustMeshFailed => 10,
        ResultReason::TimestepLimits => 13,
        ResultReason::AbsRelRunEErr => 16,
        ResultReason::ForcedStop => 17,
    }
}

/// Integrates optical depth inward from the surface to radius `r` (`cm`)
/// (`eval_tau_at_r` in `star/public/star_lib.f90:2285-2300`).
///
/// # Errors
/// Propagates [`get_tau_at_r`] errors.
pub fn eval_tau_at_r(model: &StarModel, r: f64) -> Result<f64, StarError> {
    get_tau_at_r(model, r)
}

/// Removes inner core cells down to 1-based cell `k_1based`
/// (`star_remove_center_at_cell_k` in `star/public/star_lib.f90:2408-2413`).
///
/// # Errors
/// Propagates [`do_remove_center_at_cell_k`] errors.
pub fn star_remove_center_at_cell_k(
    model: &mut StarModel,
    k_1based: usize,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_at_cell_k(model, k_1based, extras)
}

/// Removes inner shells enclosed within radius `r_cm` (`cm`)
/// (`star_remove_center_by_radius_cm` in `star/public/star_lib.f90:2425-2431`).
///
/// # Errors
/// Propagates [`do_remove_center_by_radius_cm`] errors.
pub fn star_remove_center_by_radius_cm(
    model: &mut StarModel,
    r_cm: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_radius_cm(model, r_cm, extras)
}

/// Removes inner cells down to first zone with `xa(he4) >= x`
/// (`star_remove_center_by_he4` in `star/public/star_lib.f90:2443-2449`).
///
/// # Errors
/// Propagates [`do_remove_center_by_he4`] errors.
pub fn star_remove_center_by_he4(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_he4(model, x, extras)
}

/// Removes inner cells down to first zone with `xa(c12) + xa(o16) >= x`
/// (`star_remove_center_by_c12_o16` in `star/public/star_lib.f90:2452-2458`).
///
/// # Errors
/// Propagates [`do_remove_center_by_c12_o16`] errors.
pub fn star_remove_center_by_c12_o16(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_c12_o16(model, x, extras)
}

/// Removes inner cells down to first zone with `xa(si28) >= x`
/// (`star_remove_center_by_si28` in `star/public/star_lib.f90:2461-2467`).
///
/// # Errors
/// Propagates [`do_remove_center_by_si28`] errors.
pub fn star_remove_center_by_si28(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_si28(model, x, extras)
}

/// Removes inner cells to reduce total `co56 + ni56` mass to `x` ($M_\odot$)
/// (`star_remove_center_to_reduce_co56_ni56` in
/// `star/public/star_lib.f90:2470-2476`).
///
/// # Errors
/// Propagates [`do_remove_center_to_reduce_co56_ni56`] errors.
pub fn star_remove_center_to_reduce_co56_ni56(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_to_reduce_co56_ni56(model, x, extras)
}

/// Removes inner cells down to first zone with `ye <= ye_cut`
/// (`star_remove_center_by_ye` in `star/public/star_lib.f90:2479-2485`).
///
/// # Errors
/// Propagates [`do_remove_center_by_ye`] errors.
pub fn star_remove_center_by_ye(
    model: &mut StarModel,
    ye: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_ye(model, ye, extras)
}

/// Removes inner cells exceeding infall threshold `|infall_kms|` ($\mathrm{km\,s^{-1}}$)
/// (`star_remove_center_by_infall_kms` in
/// `star/public/star_lib.f90:2497-2503`).
///
/// # Errors
/// Propagates [`do_remove_center_by_infall_kms`] errors.
pub fn star_remove_center_by_infall_kms(
    model: &mut StarModel,
    infall_kms: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_infall_kms(model, infall_kms, extras)
}

/// Removes inner cells down to minimum algebraic velocity (`minloc(v)`)
/// (`star_remove_center_at_inner_max_abs_v` in
/// `star/public/star_lib.f90:2506-2511`).
///
/// # Errors
/// Propagates [`do_remove_center_at_inner_max_abs_v`] errors.
pub fn star_remove_center_at_inner_max_abs_v(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_at_inner_max_abs_v(model, extras)
}

/// Removes the iron core at `fe_core_k`
/// (`star_remove_fe_core` in `star/public/star_lib.f90:2514-2519`).
///
/// # Errors
/// Propagates [`do_remove_fe_core`] errors.
pub fn star_remove_fe_core(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_fe_core(model, extras)
}

/// Removes inner shells enclosed below mass `m` (`g`)
/// (`star_remove_center_by_mass_gm` in `star/public/star_lib.f90:2522-2528`).
///
/// # Errors
/// Propagates [`do_remove_center_by_mass_gm`] errors.
pub fn star_remove_center_by_mass_gm(
    model: &mut StarModel,
    m: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_mass_gm(model, m, extras)
}

/// Zeroes velocities for innermost zones with `m(k) <= m` (`g`)
/// (`star_zero_inner_v_by_mass_gm` in `star/public/star_lib.f90:2531-2537`).
pub fn star_zero_inner_v_by_mass_gm(model: &mut StarModel, m: f64) {
    do_zero_inner_v_by_mass_gm(model, m);
}

/// Removes outer cells exceeding `v_surf_km_s` ($\mathrm{km\,s^{-1}}$)
/// (`star_remove_surface_by_v_surf_km_s` in
/// `star/public/star_lib.f90:2553-2559`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_v_surf_km_s`] errors.
pub fn star_remove_surface_by_v_surf_km_s(
    model: &mut StarModel,
    v_surf_km_s: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_v_surf_km_s(model, v_surf_km_s, search_dir, extras)
}

/// Removes outer cells exceeding `v_surf_div_cs * csound`
/// (`star_remove_surface_by_v_surf_div_cs` in
/// `star/public/star_lib.f90:2562-2568`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_v_surf_div_cs`] errors.
pub fn star_remove_surface_by_v_surf_div_cs(
    model: &mut StarModel,
    v_surf_div_cs: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_v_surf_div_cs(model, v_surf_div_cs, search_dir, extras)
}

/// Mass-fraction window `[min_q, max_q]` read upstream from the `&star_job`
/// controls `min_q_for_remove_surface_by_v_surf_div_v_escape` and
/// `max_q_for_remove_surface_by_v_surf_div_v_escape`
/// (`star/private/remove_shells.f90:876-877`), which `StarModel` does not
/// carry, so the caller passes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoveSurfaceEscBounds {
    /// Minimum mass coordinate `q` scanned (`0.0` default).
    pub min_q: f64,
    /// Maximum mass coordinate `q` scanned (`1.0` default).
    pub max_q: f64,
}

impl Default for RemoveSurfaceEscBounds {
    fn default() -> Self {
        Self {
            min_q: 0.0,
            max_q: 1.0,
        }
    }
}

/// Removes outer cells exceeding `v_surf_div_v_escape * v_esc`
/// (`star_remove_surface_by_v_surf_div_v_escape` in
/// `star/public/star_lib.f90:2571-2577`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_v_surf_div_v_escape`] errors.
pub fn star_remove_surface_by_v_surf_div_v_escape(
    model: &mut StarModel,
    v_surf_div_v_escape: f64,
    bounds: RemoveSurfaceEscBounds,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_v_surf_div_v_escape(
        model,
        v_surf_div_v_escape,
        bounds.min_q,
        bounds.max_q,
        search_dir,
        extras,
    )
}

/// Removes hydrogen envelope down to `X <= h1_fraction`
/// (`star_remove_surface_at_he_core_boundary` in
/// `star/public/star_lib.f90:2588-2594`).
///
/// # Errors
/// Propagates [`do_remove_surface_at_he_core_boundary`] errors.
pub fn star_remove_surface_at_he_core_boundary(
    model: &mut StarModel,
    h1_fraction: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_at_he_core_boundary(
        model,
        h1_fraction,
        search_dir,
        extras,
    )
}

/// Removes outer layers down to optical depth `tau >= optical_depth`
/// (`star_remove_surface_by_optical_depth` in
/// `star/public/star_lib.f90:2597-2603`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_optical_depth`] errors.
pub fn star_remove_surface_by_optical_depth(
    model: &mut StarModel,
    optical_depth: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_optical_depth(model, optical_depth, search_dir, extras)
}

/// Removes cell 1 when `rho(1) < density` (`star_remove_surface_by_density` in
/// `star/public/star_lib.f90:2606-2612`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_density`] errors.
pub fn star_remove_surface_by_density(
    model: &mut StarModel,
    density: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_density(model, density, search_dir, extras)
}

/// Removes outer layers down to pressure `Peos >= pressure`
/// (`star_remove_surface_by_pressure` in `star/public/star_lib.f90:2615-2621`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_pressure`] errors.
pub fn star_remove_surface_by_pressure(
    model: &mut StarModel,
    pressure: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_pressure(model, pressure, search_dir, extras)
}

/// Removes outer layers down to radius `r <= r_cm`
/// (`star_remove_surface_by_radius_cm` in `star/public/star_lib.f90:2624-2630`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_radius_cm`] errors.
pub fn star_remove_surface_by_radius_cm(
    model: &mut StarModel,
    r_cm: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_radius_cm(model, r_cm, search_dir, extras)
}

/// Removes outer layers down to mass fraction `q <= q_cut`
/// (`star_remove_surface_by_mass_fraction_q` in
/// `star/public/star_lib.f90:2633-2639`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_q`] errors.
pub fn star_remove_surface_by_mass_fraction_q(
    model: &mut StarModel,
    q: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_q(model, q, search_dir, extras)
}

/// Removes outer layers down to total mass `m <= m_cut` (`g`)
/// (`star_remove_surface_by_mass_gm` in `star/public/star_lib.f90:2642-2648`).
///
/// # Errors
/// Propagates [`do_remove_surface_by_mass_gm`] errors.
pub fn star_remove_surface_by_mass_gm(
    model: &mut StarModel,
    m: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_surface_by_mass_gm(model, m, search_dir, extras)
}

/// Removes the innermost cell if `log10(Peos(nz)) > logp_limit`
/// (`star_limit_center_logP` in `star/public/star_lib.f90:2651-2657`).
///
/// # Errors
/// Propagates [`do_limit_center_log_p`] errors.
pub fn star_limit_center_logp(
    model: &mut StarModel,
    logp_limit: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_limit_center_log_p(model, logp_limit, extras)
}

/// Removes an innermost low-density zone cluster (`logRho < logrho_limit`)
/// within `q <= 0.01` (`star_remove_center_by_logRho` in
/// `star/public/star_lib.f90:2660-2666`).
///
/// # Errors
/// Propagates [`do_remove_center_by_log_rho`] errors.
pub fn star_remove_center_by_logrho(
    model: &mut StarModel,
    logrho_limit: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    do_remove_center_by_log_rho(model, logrho_limit, extras)
}

/// Applies `cnt` 3-point smoothing passes over 0-based inclusive cells
/// `klo..=khi` (`smooth_abundances_in_section` in
/// `star/public/star_lib.f90:2677-2688`).
///
/// # Errors
/// Propagates [`smooth_abundances`] errors.
pub fn smooth_abundances_in_section(
    model: &mut StarModel,
    cnt: usize,
    klo: usize,
    khi: usize,
) -> Result<(), StarError> {
    smooth_abundances(model, cnt, klo, khi)
}

/// Mass-conserving boxcar abundance mixing over `[min_mass, max_mass]` ($M_\odot$)
/// (`smooth_xa_by_boxcar_mass` in `star/public/star_lib.f90:2691-2704`).
///
/// # Errors
/// Propagates [`do_boxcar_mixing`] errors.
pub fn smooth_xa_by_boxcar_mass(
    model: &mut StarModel,
    min_mass: f64,
    max_mass: f64,
    boxcar_mass: f64,
    number_iterations: usize,
) -> Result<(), StarError> {
    do_boxcar_mixing(model, min_mass, max_mass, boxcar_mass, number_iterations)
}

/// Stub upstream call `star_create_RSP2_model` (`star/public/star_lib.f90:3168-3173`),
/// matching `create_RSP2_model` (`star/private/init.f90:1026-1028`), which
/// unconditionally halts with `mesa_error('need to add build_rsp2_model')`.
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `mesa_error`.
pub fn star_create_rsp2_model(_model: &StarModel) -> Result<(), StarError> {
    Err(StarError::InvalidInput(String::from(
        "star_create_RSP2_model: need to add build_rsp2_model \
         (star/private/init.f90:1026-1028; #169, #1324)",
    )))
}

/// Reads the formatted `&controls` namelist entry `name` from `model`
/// (`star_get_control_namelist` in `star/public/star_lib.f90:3282-3295`).
///
/// # Errors
/// Propagates [`get_control`] errors.
pub fn star_get_control_namelist(
    model: &StarModel,
    name: &str,
) -> Result<String, StarError> {
    get_control(model, name)
}

/// Sets `&controls` namelist entry `name = val` on `model`
/// (`star_set_control_namelist` in `star/public/star_lib.f90:3297-3310`).
///
/// # Errors
/// Propagates [`set_control`] errors.
pub fn star_set_control_namelist(
    model: &mut StarModel,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    set_control(model, name, val)
}

/// Reads the formatted `&star_job` namelist entry `name` from `model`
/// (`star_get_star_job_namelist` in `star/public/star_lib.f90:3313-3326`).
///
/// # Errors
/// Propagates [`get_star_job`] errors.
pub fn star_get_star_job_namelist(
    model: &StarModel,
    name: &str,
) -> Result<String, StarError> {
    get_star_job(model, name)
}

/// Sets `&star_job` namelist entry `name = val` on `model`
/// (`star_set_star_job_namelist` in `star/public/star_lib.f90:3328-3341`).
///
/// # Errors
/// Propagates [`set_star_job`] errors.
pub fn star_set_star_job_namelist(
    model: &mut StarModel,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    set_star_job(model, name, val)
}

/// Helper invoking `remove_surface_at_cell_k` directly when tests require a
/// no-op check at surface `k = 1` without touching `mesh/` signatures.
#[cfg(test)]
fn check_remove_surface_noop(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    use crate::mesh::remove_surface_cut::remove_surface_at_cell_k;
    remove_surface_at_cell_k(model, 1, None, extras)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::inlist::runner::DefaultStarExtras;
    use crate::io::model_io::write_mod_string;
    use spyres_chem::NuclideCatalog;
    use spyres_const::{M_SUN, SECYER};

    fn test_model(nz: usize) -> StarModel {
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").expect("h1");
        let he4 = cat.get_nuclide_index("he4").expect("he4");
        let c12 = cat.get_nuclide_index("c12").expect("c12");
        let o16 = cat.get_nuclide_index("o16").expect("o16");
        let si28 = cat.get_nuclide_index("si28").expect("si28");
        let ctrl = StarControls {
            u_flag: true,
            rti_flag: true,
            ..StarControls::default()
        };
        let mut m = StarModel::new(
            nz,
            vec![h1, he4, c12, o16, si28],
            StarJobControls::default(),
            ctrl,
        );
        m.model_number = 42;
        m.star_age = 1.25e6;
        m.mstar = 2.0 * M_SUN;
        m.xmstar = m.mstar;
        m.tau_base = 2.0 / 3.0;
        let dq = 1.0 / (nz as f64);
        for k in 0..nz {
            m.dq[k] = dq;
            m.q[k] = 1.0 - (k as f64) * dq;
            m.dm[k] = dq * m.mstar;
            m.m[k] = m.q[k] * m.mstar;
            m.m_grav[k] = m.m[k];
            m.cgrav[k] = spyres_const::STANDARD_CGRAV;
            m.r[k] = 7.0e10 * (1.0 - 0.8 * (k as f64) / (nz as f64));
            m.rmid[k] = m.r[k] * 0.99;
            m.t[k] = 1.0e5 * (1.0 + k as f64);
            m.ln_t[k] = spyres_math::log(m.t[k]);
            m.rho[k] = 1.0e-5 * (1.0 + (k as f64) * 100.0);
            m.lnd[k] = spyres_math::log(m.rho[k]);
            m.peos[k] = 1.0e10 * (1.0 + k as f64);
            m.ln_peos[k] = spyres_math::log(m.peos[k]);
            m.tau[k] = 1.0 + (k as f64) * 10.0;
            m.opacity[k] = 0.4;
            m.csound[k] = 1.0e7;
            m.lum[k] = 3.8e33;
            m.ye[k] = 0.8 - 0.01 * (k as f64);
            m.xh_mass[k] = 0.7 - 0.1 * (k as f64);
            m.u[k] = -1.0e6 * (k as f64);
            m.xa[k * 5] = 0.7;
            m.xa[k * 5 + 1] = 0.25;
            m.xa[k * 5 + 2] = 0.03;
            m.xa[k * 5 + 3] = 0.01;
            m.xa[k * 5 + 4] = 0.01;
        }
        m.set_dm_bar();
        m.pack_xh();
        m
    }

    #[test]
    fn namelist_and_model_file_queries_smoke() {
        let mut m = test_model(6);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("spyres_star_lib_{stamp}"));
        fs::create_dir_all(&dir).expect("mkdir");

        let sj_path = dir.join("star_job_dump.txt");
        let ctrl_path = dir.join("controls_dump.txt");
        let mod_path = dir.join("saved.mod");
        let xa_path = dir.join("uniform_xa.txt");

        write_star_job_id(&m, sj_path.to_str().unwrap())
            .expect("write_star_job");
        star_write_controls(&m, ctrl_path.to_str().unwrap())
            .expect("write_ctrls");
        assert!(doing_a_restart(ctrl_path.to_str().unwrap()));
        assert!(!doing_a_restart(
            dir.join("missing.photo").to_str().unwrap()
        ));

        let mod_txt = write_mod_string(&m).expect("write_mod_string");
        fs::write(&mod_path, mod_txt).expect("write mod");
        let mut mn = 0;
        let mut age = 0.0;
        star_number_from_saved_model(mod_path.to_str().unwrap(), &mut mn)
            .expect("model_number");
        star_age_from_saved_model(mod_path.to_str().unwrap(), &mut age)
            .expect("star_age");
        assert_eq!(mn, 42);
        assert!((age - 1.25e6).abs() < 1.0);

        star_set_control_namelist(&mut m, "initial_mass", "3.5d0")
            .expect("set control");
        assert!((m.controls.initial_mass - 3.5).abs() < 1.0e-12);
        assert!(star_get_control_namelist(&m, "initial_mass")
            .expect("get control")
            .starts_with("3.5"));

        star_set_star_job_namelist(&mut m, "pgstar_flag", ".true.")
            .expect("set star_job");
        assert_eq!(
            star_get_star_job_namelist(&m, "pgstar_flag")
                .expect("get star_job"),
            "T"
        );
        star_set_star_job_namelist(&mut m, "pgstar_flag", ".false.")
            .expect("reset star_job");

        fs::write(
            &xa_path,
            "h1 0.6d0\nhe4 0.3d0\nc12 0.05\no16 0.03\nsi28 0.02\n",
        )
        .expect("write xa");
        star_uniform_xa_from_file(&mut m, xa_path.to_str().unwrap())
            .expect("uniform xa from file");
        assert!((m.xa[0] - 0.6).abs() < 1.0e-12);

        for p in [&sj_path, &ctrl_path, &mod_path, &xa_path] {
            let _ = fs::remove_file(p);
        }
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn scalar_queries_profile_and_abundance_smoke() {
        let mut m = test_model(6);
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").unwrap();
        let he4 = cat.get_nuclide_index("he4").unwrap();
        let fe56 = cat.get_nuclide_index("fe56").unwrap();

        set_dir_for_logs_and_profiles(&mut m, "my_logs");
        assert_eq!(m.controls.output.log_directory, "my_logs");
        assert_eq!(star_get_history_column_id("model_number"), 1);
        assert_eq!(
            num_standard_history_columns(&[HistoryColumnSpec::Scalar(
                "star_age"
            )]),
            1
        );
        let pspecs = [
            ProfileColumnSpec::Scalar("zone"),
            ProfileColumnSpec::AddAbundances,
        ];
        assert_eq!(num_standard_profile_columns(&m, &pspecs), 6);
        let pdata =
            get_data_for_profile_columns(&m, &pspecs).expect("prof data");
        assert_eq!(pdata.names.len(), 6);
        assert_eq!(pdata.vals[0].len(), 6);
        assert!(pdata.is_int[0]);

        star_set_age(&mut m, 500.0);
        assert!((m.time_sec - 500.0 * SECYER).abs() < 1.0e-6);
        set_dt_next(&mut m, 1234.0);
        assert!((get_dt_next(&m) - 1234.0).abs() < 1.0e-12);
        assert_eq!(star_zones(&m), 6);
        assert_eq!(get_model_number(&m), 42);
        assert_eq!(get_result_reason(&m), 1);
        assert!(is_included_in_net(&m, h1).expect("h1 included"));
        assert!(!is_included_in_net(&m, fe56).expect("fe56 absent"));
        assert!(is_included_in_net(&m, 0).is_err());

        star_zero_alpha_rti(&mut m).expect("star_zero_alpha_rti");
        star_replace_element(&mut m, he4, h1).expect("replace");
        assert!((m.xa[0] - 0.95).abs() < 1.0e-12);
        star_set_abundance(&mut m, he4, 0.25).expect("set abundance");
        assert!((m.xa[1] - 0.25).abs() < 1.0e-12);
        uniform_mix_section(&mut m, 0, 3).expect("mix section");
        uniform_mix_envelope_down_to_t(&mut m, 2.5e5).expect("mix env");
        smooth_abundances_in_section(&mut m, 1, 1, 3).expect("smooth");
        smooth_xa_by_boxcar_mass(&mut m, 0.2, 1.8, 0.5, 1).expect("boxcar");
        assert!(star_interp_xa_to_pt(&m.xa, 5, 1, 2, 6, &m.dq, "ok").is_ok());
        assert!(eval_tau_at_r(&m, m.r[0]).is_ok());
        assert!(star_create_rsp2_model(&m).is_err());

        let mut jrot_state = JRotFlagState::default();
        let old_nvar = m.layout.nvar_hydro;
        star_set_j_rot_flag(&mut m, &mut jrot_state, true)
            .expect("enable j_rot");
        assert_eq!(m.layout.nvar_hydro, old_nvar + 1);
        star_set_j_rot_flag(&mut m, &mut jrot_state, false)
            .expect("disable j_rot");
        assert_eq!(m.layout.nvar_hydro, old_nvar);

        let mut extras = DefaultStarExtras;
        let _ =
            remesh_for_tdc_pulsation(&mut m, &TdcHydroRemeshConfig::default());
        check_remove_surface_noop(&mut m, &mut extras)
            .expect("surface k=1 noop");
    }

    #[test]
    fn relax_and_remove_shells_guard_smoke() {
        let mut m = test_model(6);
        let mut extras = DefaultStarExtras;
        let mut tsurf = TsurfFactorState::default();
        let mut opacity_state = OpacityFactorState {
            force_opacity_factor: 7.5,
        };
        let rc = m.r_center;
        let vc = m.v_center;
        let lc = m.l_center;
        let mstar = m.mstar;
        let r0 = m.r[0];
        let m0 = m.m[0];

        // Immediate tolerance exits & input validation guards (no slow evolve needed).
        star_relax_r_center(&mut m, rc, 0.1, 100.0, &mut extras)
            .expect("r_center noop");
        assert!(
            star_relax_r_center(&mut m, -1.0, 0.1, 100.0, &mut extras).is_err()
        );
        star_relax_v_center(&mut m, vc, 1.0, 100.0, &mut extras)
            .expect("v_center noop");
        assert!(
            star_relax_v_center(&mut m, -1.0, 1.0, 100.0, &mut extras).is_err()
        );
        star_relax_l_center(&mut m, lc, 0.1, 100.0, &mut extras)
            .expect("l_center noop");
        star_relax_dxdt_nuc_factor(&mut m, 1.0, 0.5, &mut extras)
            .expect("dxdt noop");
        star_relax_eps_nuc_factor(&mut m, 1.0, 0.5, &mut extras)
            .expect("eps_nuc noop");
        assert!(star_relax_opacity_max(&mut m, 1.0, 0.5, &mut extras).is_err());
        star_relax_max_surf_dq(&mut m, 1.0e-12, 0.5, &mut extras)
            .expect("max_surf_dq noop");
        assert!(star_relax_to_xaccrete(&mut m, 0, &mut extras).is_err());
        star_relax_opacity_factor(
            &mut m,
            &mut opacity_state,
            1.0,
            0.1,
            &mut extras,
        )
        .expect("op");
        assert_eq!(opacity_state.force_opacity_factor, 7.5);
        star_relax_tsurf_factor(&mut m, &mut tsurf, 1.0, 0.1, &mut extras)
            .expect("tsurf noop");
        star_relax_mass_change(&mut m, 2, 0.0, 0.0, 1.0, &mut extras)
            .expect("mass change noop");

        star_zero_inner_v_by_mass_gm(&mut m, 0.5 * mstar);
        assert_eq!(m.u[5], 0.0);
        assert!(star_remove_center_at_cell_k(&mut m, 99, &mut extras).is_err());
        // `r >= r(1)` sets `retry_message` and, with no bracketing shell,
        // passes the sNaN `q_r` on: nothing is removed (#1669, #1491).
        let nz_before = m.nz;
        star_remove_center_by_radius_cm(&mut m, r0 + 1.0, &mut extras)
            .expect("unbracketed r removes nothing");
        assert_eq!(m.nz, nz_before);
        assert!(star_remove_center_by_he4(&mut m, 0.0, &mut extras).is_ok());
        assert!(star_remove_center_by_c12_o16(&mut m, 0.0, &mut extras).is_ok());
        assert!(star_remove_center_by_si28(&mut m, 0.0, &mut extras).is_ok());
        assert!(star_remove_center_to_reduce_co56_ni56(
            &mut m,
            0.0,
            &mut extras
        )
        .is_err());
        assert!(star_remove_center_by_ye(&mut m, 0.0, &mut extras).is_err());
        assert!(star_remove_center_by_infall_kms(&mut m, 100.0, &mut extras)
            .is_ok());
        let mut m_no_vel = test_model(6);
        m_no_vel.controls.u_flag = false;
        assert!(star_remove_center_at_inner_max_abs_v(
            &mut m_no_vel,
            &mut extras
        )
        .is_err());
        assert!(star_remove_fe_core(&mut m, &mut extras).is_ok());
        assert!(star_remove_center_by_mass_gm(&mut m, 0.0, &mut extras).is_ok());
        assert!(star_limit_center_logp(&mut m, 100.0, &mut extras).is_ok());
        assert!(
            star_remove_center_by_logrho(&mut m, -100.0, &mut extras).is_ok()
        );
        assert!(star_create_rsp2_model(&m).is_err());
        assert!(star_remove_surface_by_v_surf_km_s(
            &mut m,
            1.0e3,
            None,
            &mut extras
        )
        .is_ok());
        m.u[0] = 1.0e9;
        // `u(2) < csound(2)` ends the scan at `k = 2`, and
        // `do_remove_surface(id, 1)` returns with `ierr = 0` at
        // `surface_k == 1` (`star/private/remove_shells.f90:836-846,
        // 1012-1015`).
        assert!(star_remove_surface_by_v_surf_div_cs(
            &mut m,
            1.0,
            None,
            &mut extras
        )
        .is_ok());
        assert!(
            star_remove_surface_by_density(&mut m, 0.0, None, &mut extras)
                .is_ok()
        );
        assert!(star_remove_surface_by_optical_depth(
            &mut m,
            0.0,
            None,
            &mut extras
        )
        .is_ok());
        assert!(star_remove_surface_by_pressure(
            &mut m,
            0.0,
            None,
            &mut extras
        )
        .is_ok());
        assert!(star_remove_surface_by_radius_cm(
            &mut m,
            r0,
            None,
            &mut extras
        )
        .is_ok());
        assert!(star_remove_surface_by_mass_fraction_q(
            &mut m,
            1.0,
            None,
            &mut extras
        )
        .is_ok());
        assert!(
            star_remove_surface_by_mass_gm(&mut m, m0, None, &mut extras)
                .is_ok()
        );
        assert!(star_remove_surface_at_he_core_boundary(
            &mut m,
            1.0,
            None,
            &mut extras
        )
        .is_ok());
        assert!(star_remove_surface_by_v_surf_div_v_escape(
            &mut m,
            1.0e6,
            RemoveSurfaceEscBounds::default(),
            None,
            &mut extras
        )
        .is_ok());
    }
}
