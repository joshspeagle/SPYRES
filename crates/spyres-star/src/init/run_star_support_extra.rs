// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` `run_star_support` routines
//! (`star/job/run_star_support.f90`).
//!
//! Covers all 10 previously unmapped routines in `star/job/run_star_support.f90`:
//! - `relax_Tsurf_factor` (`star/job/run_star_support.f90:1095-1114`)
//! - `stop_is_requested` (`star/job/run_star_support.f90:1137-1148`)
//! - `read_masses` (`star/job/run_star_support.f90:1313-1318`)
//! - `read_items` and `read_items::do_read_items`
//!   (`star/job/run_star_support.f90:1321-1417`)
//! - `create_merger_model` (`star/job/run_star_support.f90:1708-1801`)
//! - `do_remove_initial_surface` (`star/job/run_star_support.f90:3333-3455`)
//! - `do_remove_surface` (`star/job/run_star_support.f90:3458-3564`)
//! - `resolve_inlist_fname` (`star/job/run_star_support.f90:3567-3609`)
//! - `multiply_tolerances` (`star/job/run_star_support.f90:3635-3677`)

use std::path::Path;

use spyres_const::{M_SUN, R_SUN};
use spyres_math::{exp10, safe_log10};
use spyres_utils::{Token, Tokenizer};

use crate::controls::StarError;
use crate::init::load_model::{finish_load_model, load_saved_mod};
use crate::init::relax_comp::CompositionProfile;
use crate::init::relax_mass_comp::{do_relax_composition, do_relax_mass_scale};
use crate::init::remove_shells_extra::{
    do_remove_surface_at_he_core_boundary, do_remove_surface_by_density,
    do_remove_surface_by_mass_gm, do_remove_surface_by_optical_depth,
    do_remove_surface_by_pressure, do_remove_surface_by_q,
    do_remove_surface_by_radius_cm, do_remove_surface_by_v_surf_div_cs,
    do_remove_surface_by_v_surf_div_v_escape, do_remove_surface_by_v_surf_km_s,
};
use crate::init::zams::parse_fortran_f64;
use crate::inlist::runner::StarExtras;
use crate::mesh::remove_surface_cut::remove_surface_at_cell_k;
use crate::state::model::StarModel;

/// Unwired `&star_job` surface-removal thresholds (`star/job/run_star_support.f90:3333-3564`),
/// held locally in `init/` until wired into [`crate::controls::StarJobControls`]
/// in PR-b.
#[derive(Debug, Clone, Copy, Default)]
pub struct RemoveSurfaceJobControls {
    /// Remove surface down to outer He core boundary (`H1 <= threshold`).
    pub at_he_core_boundary: f64,
    /// Remove surface down to optical depth `tau >= threshold`.
    pub by_optical_depth: f64,
    /// Remove outermost cell when `rho(1) < threshold`.
    pub by_density: f64,
    /// Remove surface down to `Peos >= threshold`.
    pub by_pressure: f64,
    /// Remove surface down to radius `r <= threshold` (cm).
    pub by_radius_cm: f64,
    /// Remove surface down to fractional mass `q <= threshold`.
    pub by_mass_fraction_q: f64,
    /// Remove surface down to mass coordinate `m <= threshold` (g).
    pub by_mass_gm: f64,
    /// Remove surface down to radius in solar radii `Rsun`.
    pub by_radius_rsun: f64,
    /// Remove surface down to mass in solar masses `Msun`.
    pub by_mass_msun: f64,
    /// Remove up to 3 outer cells with `v >= threshold km s^-1`.
    pub by_v_surf_km_s: f64,
    /// Remove up to 30 outer cells with `v >= cs * threshold`.
    pub by_v_surf_div_cs: f64,
    /// Remove outer cells down to `v >= v_esc * threshold`.
    pub by_v_surf_div_v_escape: f64,
    /// Minimum `q` allowed for `v / v_escape` scan.
    pub min_q_for_v_surf_div_v_escape: f64,
    /// Maximum `q` allowed for `v / v_escape` scan.
    pub max_q_for_v_surf_div_v_escape: f64,
    /// Explicit 1-based cell index `remove_[initial_]surface_at_cell_k`.
    pub at_cell_k: usize,
}

// ===========================================================================
// 1. relax_Tsurf_factor (star/job/run_star_support.f90:1095-1114)
// ===========================================================================

/// Advances `tsurf_factor` one step toward `relax_to_this_tsurf_factor` by at
/// most `dlogtsurf_factor` dex (`relax_Tsurf_factor`,
/// `star/job/run_star_support.f90:1095-1114`).
pub fn relax_tsurf_factor(
    tsurf_factor: &mut f64,
    relax_to_this_tsurf_factor: f64,
    dlogtsurf_factor: f64,
) {
    let next = if relax_to_this_tsurf_factor < *tsurf_factor {
        let n = exp10(safe_log10(*tsurf_factor) - dlogtsurf_factor);
        if n < relax_to_this_tsurf_factor {
            relax_to_this_tsurf_factor
        } else {
            n
        }
    } else {
        let n = exp10(safe_log10(*tsurf_factor) + dlogtsurf_factor);
        if n > relax_to_this_tsurf_factor {
            relax_to_this_tsurf_factor
        } else {
            n
        }
    };
    *tsurf_factor = next;
}

// ===========================================================================
// 2. stop_is_requested (star/job/run_star_support.f90:1137-1148)
// ===========================================================================

/// Returns `true` every 100th model if `stop_if_this_file_exists` is non-empty
/// and exists on disk (`stop_is_requested`,
/// `star/job/run_star_support.f90:1137-1148`).
pub fn stop_is_requested(
    model_number: usize,
    stop_if_this_file_exists: &str,
) -> bool {
    if !model_number.is_multiple_of(100) {
        return false;
    }
    let trimmed = stop_if_this_file_exists.trim();
    if trimmed.is_empty() {
        return false;
    }
    Path::new(trimmed).exists()
}

// ===========================================================================
// 3-5. read_masses, read_items, read_items::do_read_items
//      (star/job/run_star_support.f90:1313-1417)
// ===========================================================================

/// Parses the parenthesized item list `name ( x1, x2, ... )` from `tok`
/// (`read_items::do_read_items`, `star/job/run_star_support.f90:1382-1414`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on missing parentheses, invalid floats,
/// or unexpected delimiter tokens.
pub fn do_read_items(
    tok: &mut Tokenizer<'_>,
    filename_label: &str,
) -> Result<Vec<f64>, StarError> {
    if !matches!(tok.next_token(), Token::LeftParen) {
        return Err(StarError::InvalidInput(format!(
            "error in reading file {filename_label}: expected '(' \
             (star/job/run_star_support.f90:1386-1389)"
        )));
    }
    let mut items = Vec::new();
    loop {
        let Token::Name(raw) = tok.next_token() else {
            return Err(StarError::InvalidInput(format!(
                "error in reading file {filename_label}: expected number \
                 (star/job/run_star_support.f90:1391-1394)"
            )));
        };
        let val = parse_fortran_f64(&raw).map_err(|_| {
            StarError::InvalidInput(format!(
                "error in reading file {filename_label}: bad float '{raw}' \
                 (star/job/run_star_support.f90:1395-1398)"
            ))
        })?;
        items.push(val);
        match tok.next_token() {
            Token::RightParen => break,
            Token::Comma => {}
            other => {
                return Err(StarError::InvalidInput(format!(
                    "error in reading file {filename_label}: expected ',' or ')' \
                     got {other:?} (star/job/run_star_support.f90:1408-1412)"
                )));
            }
        }
    }
    Ok(items)
}

/// Parses `name ( v1, v2, ... )` from string contents (`read_items`,
/// `star/job/run_star_support.f90:1321-1417`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `name` mismatches or parsing fails.
pub fn read_items_str(
    contents: &str,
    filename_label: &str,
    name: &str,
) -> Result<Vec<f64>, StarError> {
    let mut tok = Tokenizer::new(contents);
    match tok.next_token() {
        Token::Name(ident) if ident == name => {
            do_read_items(&mut tok, filename_label)
        }
        Token::Eof => Ok(Vec::new()),
        _ => Err(StarError::InvalidInput(format!(
            "error in reading file {filename_label} \
             (star/job/run_star_support.f90:1350-1368)"
        ))),
    }
}

/// Opens `filename` and reads a parenthesized list named `name` (`read_items`,
/// `star/job/run_star_support.f90:1321-1417`).
///
/// # Errors
/// Returns [`StarError::IoError`] if `filename` cannot be read or propagates
/// errors from [`read_items_str`].
pub fn read_items(filename: &Path, name: &str) -> Result<Vec<f64>, StarError> {
    let text = std::fs::read_to_string(filename).map_err(|e| {
        StarError::IoError(format!(
            "failed to open file {}: {e} \
             (star/job/run_star_support.f90:1341-1345)",
            filename.display()
        ))
    })?;
    read_items_str(&text, &filename.display().to_string(), name)
}

/// Reads the `masses ( ... )` list from `filename` (`read_masses`,
/// `star/job/run_star_support.f90:1313-1318`).
///
/// # Errors
/// Propagates errors from [`read_items`].
pub fn read_masses(filename: &Path) -> Result<Vec<f64>, StarError> {
    read_items(filename, "masses")
}

// ===========================================================================
// 6. create_merger_model (star/job/run_star_support.f90:1708-1801)
// ===========================================================================

/// Entropy-sorts `model` and `model_aux`, disables rotation, relaxes
/// composition to the entropy-sorted profile, and relaxes stellar mass to
/// `(mstar + mstar_aux) / Msun` (`create_merger_model`,
/// `star/job/run_star_support.f90:1755-1800`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on mismatched species, short arrays,
/// or non-comparable (`NaN`) entropy values, or propagates errors from
/// `do_relax_composition` / `do_relax_mass_scale`.
pub fn create_merger_model_from_models(
    model: &mut StarModel,
    model_aux: &StarModel,
    num_steps_to_relax_composition: usize,
    dlgm_per_step: f64,
    change_mass_years_for_dt: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let species = model.species;
    if species == 0 || model_aux.species != species {
        return Err(StarError::InvalidInput(format!(
            "create_merger_model: species mismatch {} vs {} \
             (star/job/run_star_support.f90:1765-1774; #169, #1430)",
            species, model_aux.species
        )));
    }
    let nz1 = model.nz;
    let nz2 = model_aux.nz;
    if model.entropy.len() < nz1
        || model.dm.len() < nz1
        || model.xa.len() < nz1 * species
        || model_aux.entropy.len() < nz2
        || model_aux.dm.len() < nz2
        || model_aux.xa.len() < nz2 * species
    {
        return Err(StarError::InvalidInput(String::from(
            "create_merger_model: short entropy/dm/xa arrays \
             (star/job/run_star_support.f90:1761-1776; #169, #1430)",
        )));
    }

    let total_mass = model.mstar + model_aux.mstar;
    let n_pts = nz1 + nz2;
    let mut xq = vec![0.0; n_pts];
    let mut xa = vec![0.0; n_pts * species];
    let mut partial_mass = 0.0;
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < nz1 || j < nz2 {
        let out_idx = i + j;
        if j >= nz2 || (i < nz1 && model.entropy[i] >= model_aux.entropy[j]) {
            partial_mass += model.dm[i];
            xa[out_idx * species..(out_idx + 1) * species]
                .copy_from_slice(&model.xa[i * species..(i + 1) * species]);
            i += 1;
        } else if i >= nz1
            || (j < nz2 && model_aux.entropy[j] > model.entropy[i])
        {
            partial_mass += model_aux.dm[j];
            xa[out_idx * species..(out_idx + 1) * species]
                .copy_from_slice(&model_aux.xa[j * species..(j + 1) * species]);
            j += 1;
        } else {
            return Err(StarError::InvalidInput(String::from(
                "create_merger_model: non-comparable (NaN) entropy stalls \
                 upstream merge loop (star/job/run_star_support.f90:1761-1776; \
                 #169, #1430)",
            )));
        }
        xq[out_idx] = partial_mass / total_mass;
    }

    // Turn off rotation before relaxing (`star_set_rotation_flag(id, .false.)`,
    // `star/private/set_flags.f90:759-773`).
    if model.controls.rotation_flag {
        model.controls.rotation_flag = false;
        let nz = model.nz;
        for val in model.omega.iter_mut().take(nz) {
            *val = 0.0;
        }
        for val in model.j_rot.iter_mut().take(nz) {
            *val = 0.0;
        }
        for val in model.aux.rotmix.d_omega.iter_mut().take(nz) {
            *val = 0.0;
        }
        for val in model.aux.am_nu_rot.iter_mut().take(nz) {
            *val = 0.0;
        }
        model.controls.w_div_wc_flag = false;
    }

    let profile = CompositionProfile {
        num_pts: n_pts,
        species,
        xq,
        xa,
    };
    do_relax_composition(
        model,
        num_steps_to_relax_composition,
        &profile,
        extras,
    )?;
    do_relax_mass_scale(
        model,
        total_mass / M_SUN,
        dlgm_per_step,
        change_mass_years_for_dt,
        extras,
    )
}

/// Loads `saved_model_1` and `saved_model_2`, checks pre-MS / initial-model
/// mutual exclusion, and executes `create_merger_model_from_models`
/// (`create_merger_model`, `star/job/run_star_support.f90:1708-1801`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on conflicting job flags or propagates
/// errors from `load_saved_mod`, `finish_load_model`, or
/// [`create_merger_model_from_models`].
pub fn create_merger_model(
    model: &mut StarModel,
    case_dir: &Path,
    saved_model_1: &str,
    saved_model_2: &str,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.job.create_pre_ms_model {
        return Err(StarError::InvalidInput(String::from(
            "you have both load_saved_model and create_pre_main_sequence_model \
             set true (star/job/run_star_support.f90:1722-1727)",
        )));
    }
    if model.job.create_initial_model {
        return Err(StarError::InvalidInput(String::from(
            "you have both load_saved_model and create_initial_model set true \
             (star/job/run_star_support.f90:1728-1732)",
        )));
    }
    let loaded1 = load_saved_mod(
        case_dir,
        saved_model_1,
        model.controls.clone(),
        model.job.clone(),
    )?;
    *model = loaded1;
    finish_load_model(model, extras)?;

    let mut aux = load_saved_mod(
        case_dir,
        saved_model_2,
        model.controls.clone(),
        model.job.clone(),
    )?;
    finish_load_model(&mut aux, extras)?;

    let steps = model.job.num_steps_to_relax_composition;
    let dlgm = model.job.dlgm_per_step;
    let years = model.job.change_mass_years_for_dt;
    create_merger_model_from_models(model, &aux, steps, dlgm, years, extras)
}

// ===========================================================================
// 7-8. do_remove_initial_surface, do_remove_surface
//      (star/job/run_star_support.f90:3333-3564)
// ===========================================================================

fn within_surface_bounds(
    threshold: f64,
    center: f64,
    surface: Option<&f64>,
    scale: f64,
    array_name: &str,
    site: &str,
) -> Result<bool, StarError> {
    if threshold > center / scale {
        let &surf = surface.ok_or_else(|| {
            StarError::InvalidInput(format!(
                "apply_remove_surface_actions: empty {array_name} array reads \
                 {array_name}(1) out of bounds ({site}; #169, #1431)"
            ))
        })?;
        return Ok(threshold < surf / scale);
    }
    Ok(false)
}

fn apply_remove_surface_actions(
    model: &mut StarModel,
    cfg: &RemoveSurfaceJobControls,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if cfg.at_he_core_boundary > 0.0 {
        do_remove_surface_at_he_core_boundary(
            model,
            cfg.at_he_core_boundary,
            search_dir,
            extras,
        )?;
    }
    if cfg.by_optical_depth > 0.0 {
        do_remove_surface_by_optical_depth(
            model,
            cfg.by_optical_depth,
            search_dir,
            extras,
        )?;
    }
    if cfg.by_density > 0.0 {
        do_remove_surface_by_density(
            model,
            cfg.by_density,
            search_dir,
            extras,
        )?;
    }
    if cfg.by_pressure > 0.0 {
        do_remove_surface_by_pressure(
            model,
            cfg.by_pressure,
            search_dir,
            extras,
        )?;
    }
    if within_surface_bounds(
        cfg.by_radius_cm,
        model.r_center,
        model.r.first(),
        1.0,
        "r",
        "star/job/run_star_support.f90:3376,3496",
    )? {
        do_remove_surface_by_radius_cm(
            model,
            cfg.by_radius_cm,
            search_dir,
            extras,
        )?;
    }
    if cfg.by_mass_fraction_q > 0.0 && cfg.by_mass_fraction_q < 1.0 {
        do_remove_surface_by_q(
            model,
            cfg.by_mass_fraction_q,
            search_dir,
            extras,
        )?;
    }
    if within_surface_bounds(
        cfg.by_mass_gm,
        model.m_center,
        model.m.first(),
        1.0,
        "m",
        "star/job/run_star_support.f90:3395,3513",
    )? {
        do_remove_surface_by_mass_gm(
            model,
            cfg.by_mass_gm,
            search_dir,
            extras,
        )?;
    }
    if within_surface_bounds(
        cfg.by_radius_rsun,
        model.r_center,
        model.r.first(),
        R_SUN,
        "r",
        "star/job/run_star_support.f90:3404,3522",
    )? {
        do_remove_surface_by_radius_cm(
            model,
            cfg.by_radius_rsun * R_SUN,
            search_dir,
            extras,
        )?;
    }
    if within_surface_bounds(
        cfg.by_mass_msun,
        model.m_center,
        model.m.first(),
        M_SUN,
        "m",
        "star/job/run_star_support.f90:3414,3531",
    )? {
        do_remove_surface_by_mass_gm(
            model,
            cfg.by_mass_msun * M_SUN,
            search_dir,
            extras,
        )?;
    }
    if cfg.by_v_surf_km_s > 0.0 {
        do_remove_surface_by_v_surf_km_s(
            model,
            cfg.by_v_surf_km_s,
            search_dir,
            extras,
        )?;
    }
    if cfg.by_v_surf_div_cs > 0.0 {
        do_remove_surface_by_v_surf_div_cs(
            model,
            cfg.by_v_surf_div_cs,
            search_dir,
            extras,
        )?;
    }
    if cfg.by_v_surf_div_v_escape > 0.0 {
        do_remove_surface_by_v_surf_div_v_escape(
            model,
            cfg.by_v_surf_div_v_escape,
            cfg.min_q_for_v_surf_div_v_escape,
            cfg.max_q_for_v_surf_div_v_escape,
            search_dir,
            extras,
        )?;
    }
    if cfg.at_cell_k > 0 && cfg.at_cell_k <= model.nz {
        remove_surface_at_cell_k(model, cfg.at_cell_k, search_dir, extras)?;
    }
    Ok(())
}

/// Applies initial surface removal options when not restarting
/// (`do_remove_initial_surface`, `star/job/run_star_support.f90:3333-3455`).
///
/// # Errors
/// Propagates any surface removal error when `!restart`.
pub fn do_remove_initial_surface(
    model: &mut StarModel,
    cfg: &RemoveSurfaceJobControls,
    restart: bool,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if restart {
        return Ok(());
    }
    apply_remove_surface_actions(model, cfg, search_dir, extras)
}

/// Applies per-step surface removal options (`do_remove_surface`,
/// `star/job/run_star_support.f90:3458-3564`).
///
/// # Errors
/// Propagates any surface removal error.
pub fn do_remove_surface(
    model: &mut StarModel,
    cfg: &RemoveSurfaceJobControls,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    apply_remove_surface_actions(model, cfg, search_dir, extras)
}

// ===========================================================================
// 9. resolve_inlist_fname (star/job/run_star_support.f90:3567-3609)
// ===========================================================================

/// Pure inner resolver for `resolve_inlist_fname`
/// (`star/job/run_star_support.f90:3567-3609`): selects `cli_arg1` first, else
/// `env_mesa_inlist`, else `inlist_opt`, else `"inlist"`.
pub fn resolve_inlist_fname_with(
    mesa_inlist_resolved: bool,
    cli_arg1: Option<&str>,
    env_mesa_inlist: Option<&str>,
    inlist_opt: Option<&str>,
) -> String {
    let mut inlist_out = String::new();
    if !mesa_inlist_resolved {
        if let Some(arg1) = cli_arg1 {
            if !arg1.is_empty() {
                inlist_out = arg1.to_string();
            }
        } else if let Some(env_val) = env_mesa_inlist {
            if !env_val.is_empty() {
                inlist_out = env_val.to_string();
            }
        }
    }
    if inlist_out.is_empty() {
        if let Some(opt) = inlist_opt {
            inlist_out = opt.to_string();
        } else {
            inlist_out = String::from("inlist");
        }
    }
    inlist_out
}

/// Resolves the MESA inlist path using process arguments and `MESA_INLIST`
/// (`resolve_inlist_fname`, `star/job/run_star_support.f90:3567-3609`).
pub fn resolve_inlist_fname(
    mesa_inlist_resolved: bool,
    inlist_opt: Option<&str>,
) -> String {
    let cli_arg1 = std::env::args().nth(1);
    let env_val = std::env::var("MESA_INLIST").ok();
    resolve_inlist_fname_with(
        mesa_inlist_resolved,
        cli_arg1.as_deref(),
        env_val.as_deref(),
        inlist_opt,
    )
}

// ===========================================================================
// 10. multiply_tolerances (star/job/run_star_support.f90:3635-3677)
// ===========================================================================

/// Scales `mesh_delta_coeff`, `time_delta_coeff`, and `max_model_number` by
/// an explicit `MESA_TEST_SUITE_RESOLUTION_FACTOR` value string
/// (`multiply_tolerances`, `star/job/run_star_support.f90:3635-3677`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `factor_str` is non-empty and fails
/// float parsing (`#169`).
pub fn multiply_tolerances_with_factor(
    model: &mut StarModel,
    factor_str: Option<&str>,
) -> Result<(), StarError> {
    let Some(raw) = factor_str else {
        return Ok(());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let factor = parse_fortran_f64(trimmed).map_err(|_| {
        StarError::InvalidInput(format!(
            "multiply_tolerances: invalid MESA_TEST_SUITE_RESOLUTION_FACTOR \
             '{trimmed}' (#169)"
        ))
    })?;
    model.controls.mesh_delta_coeff *= factor;
    model.controls.ts_stop.time_delta_coeff *= factor;
    if let Some(max_mod) = model.controls.max_model_number {
        let scaled = ((max_mod as f64) / factor / factor) as isize;
        model.controls.max_model_number = usize::try_from(scaled).ok();
    }
    Ok(())
}

/// Applies `MESA_TEST_SUITE_RESOLUTION_FACTOR` from the environment to `model`
/// (`multiply_tolerances`, `star/job/run_star_support.f90:3635-3677`).
///
/// # Errors
/// Propagates errors from [`multiply_tolerances_with_factor`].
pub fn multiply_tolerances(model: &mut StarModel) -> Result<(), StarError> {
    let raw = std::env::var("MESA_TEST_SUITE_RESOLUTION_FACTOR").ok();
    multiply_tolerances_with_factor(model, raw.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::zams::load_zams_model;
    use crate::inlist::runner::DefaultStarExtras;

    #[test]
    fn tsurf_stop_read_items_resolve_and_multiply_smoke() {
        let mut ts = 1.0;
        relax_tsurf_factor(&mut ts, 2.0, 0.1);
        assert!((ts - exp10(0.1)).abs() < 1.0e-14);
        relax_tsurf_factor(&mut ts, 1.0, 0.5);
        assert_eq!(ts, 1.0);

        assert!(!stop_is_requested(101, "/tmp/anything"));
        assert!(!stop_is_requested(100, "   "));

        let parsed = read_items_str("masses ( 1.0d0, 2.5e0 )", "mem", "masses")
            .expect("read_items_str");
        assert_eq!(parsed, vec![1.0, 2.5]);
        let dir = std::env::temp_dir()
            .join(format!("spyres_run_support_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mass_file = dir.join("masses.txt");
        std::fs::write(&mass_file, "masses ( 0.8d0, 1.2d0, 3.0 )\n")
            .expect("write masses");
        assert_eq!(read_masses(&mass_file).unwrap(), vec![0.8, 1.2, 3.0]);
        let _ = std::fs::remove_file(&mass_file);
        let _ = std::fs::remove_dir(&dir);

        assert_eq!(
            resolve_inlist_fname_with(false, Some("cli_inlist"), None, None),
            "cli_inlist"
        );
        assert_eq!(
            resolve_inlist_fname_with(
                false,
                None,
                Some("env_inlist"),
                Some("opt")
            ),
            "env_inlist"
        );
        assert_eq!(
            resolve_inlist_fname_with(true, Some("cli"), None, None),
            "inlist"
        );

        let mut model = load_zams_model(
            StarControls {
                zbase: 0.02,
                max_model_number: Some(100),
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        multiply_tolerances_with_factor(&mut model, Some("2.0d0"))
            .expect("multiply_tolerances");
        assert_eq!(model.controls.mesh_delta_coeff, 2.0);
        assert_eq!(model.controls.ts_stop.time_delta_coeff, 2.0);
        assert_eq!(model.controls.max_model_number, Some(25));

        let mut extras = DefaultStarExtras;
        let cfg = RemoveSurfaceJobControls::default();
        do_remove_initial_surface(&mut model, &cfg, true, None, &mut extras)
            .expect("restart skips initial surface removal");
        do_remove_surface(&mut model, &cfg, None, &mut extras)
            .expect("zero config is noop");

        let mut aux = model.clone();
        aux.species = 0;
        assert!(create_merger_model_from_models(
            &mut model,
            &aux,
            5,
            1.0e-3,
            1.0,
            &mut extras
        )
        .is_err());
    }

    #[test]
    fn merger_rejects_nan_entropy_clears_rotation_and_surface_bounds_check() {
        let mut model = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        let mut aux = model.clone();
        aux.entropy[0] = f64::NAN;
        let mut extras = DefaultStarExtras;
        let err = create_merger_model_from_models(
            &mut model,
            &aux,
            5,
            1.0e-3,
            1.0,
            &mut extras,
        )
        .unwrap_err();
        assert!(err.to_string().contains("non-comparable (NaN) entropy"));

        // Removing the invented `total_mass` guard passes zero `mstar` into
        // the entropy merge without throwing `"non-positive total_mass"`.
        let mut zero_a = model.clone();
        zero_a.mstar = 0.0;
        zero_a.controls.rotation_flag = true;
        zero_a.controls.w_div_wc_flag = true;
        zero_a.controls.d_omega_flag = true;
        zero_a.controls.am_nu_rot_flag = true;
        zero_a.omega = vec![1.0e-4; zero_a.nz];
        zero_a.j_rot = vec![1.0e15; zero_a.nz];
        zero_a.aux.rotmix.d_omega = vec![1.0e8; zero_a.nz];
        zero_a.aux.am_nu_rot = vec![1.0e8; zero_a.nz];
        let mut zero_b = model.clone();
        zero_b.mstar = 0.0;
        let zero_err = create_merger_model_from_models(
            &mut zero_a,
            &zero_b,
            0,
            1.0e-3,
            1.0,
            &mut extras,
        )
        .unwrap_err();
        assert!(
            !zero_err.to_string().contains("non-positive total_mass"),
            "unexpected invented total_mass guard: {zero_err}"
        );
        assert!(!zero_a.controls.rotation_flag);
        assert!(!zero_a.controls.w_div_wc_flag);
        assert!(zero_a.controls.d_omega_flag);
        assert!(zero_a.controls.am_nu_rot_flag);
        assert!(zero_a.omega.iter().all(|&x| x == 0.0));
        assert!(zero_a.j_rot.iter().all(|&x| x == 0.0));
        assert!(zero_a.aux.rotmix.d_omega.iter().all(|&x| x == 0.0));
        assert!(zero_a.aux.am_nu_rot.iter().all(|&x| x == 0.0));

        // Empty `r`/`m` allows default no-op surface removal, while active
        // `by_radius_cm` fails loudly instead of reading `r(1)` OOB.
        model.nz = 0;
        model.r.clear();
        model.m.clear();
        do_remove_surface(
            &mut model,
            &RemoveSurfaceJobControls::default(),
            None,
            &mut extras,
        )
        .expect("default remove_surface is noop even with empty arrays");
        let oob_err = do_remove_surface(
            &mut model,
            &RemoveSurfaceJobControls {
                by_radius_cm: 1.0,
                ..RemoveSurfaceJobControls::default()
            },
            None,
            &mut extras,
        )
        .unwrap_err();
        assert!(oob_err.to_string().contains("#169"));
    }
}
