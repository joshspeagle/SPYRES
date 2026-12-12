// SPDX-License-Identifier: GPL-3.0-or-later
//! Strict schema-validated namelist parser for `&astero_search_controls`
//! (`astero/private/astero_run_support.f90`).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use spyres_schema::{
    is_include_key, parse_namelist_file, section_include_prefix,
    upstream_section_keys, ControlValue, NamelistAssignment, NamelistBlock,
};
use spyres_star::{InlistBundle, InlistLoadOptions, StarError};

use crate::inlist::controls::AsteroSearchControls;
use crate::inlist::inventory::{
    validate_astero_sections_with_pgstar, ASTERO_SEARCH_CONTROLS_UNUSED,
};

fn expect_bool(sec: &str, a: &NamelistAssignment) -> Result<bool, StarError> {
    if a.subscript.is_some() {
        return Err(StarError::InvalidInput(format!(
            "unexpected subscript on scalar '&{sec}::{}' at line {}",
            a.name, a.line_number
        )));
    }
    match a.value {
        ControlValue::Logical(b) => Ok(b),
        ref other => Err(StarError::InvalidInput(format!(
            "expected boolean for '&{sec}::{}' at line {}, found {other:?}",
            a.name, a.line_number
        ))),
    }
}

fn expect_f64(sec: &str, a: &NamelistAssignment) -> Result<f64, StarError> {
    match a.value {
        ControlValue::Float(x) if x.is_finite() => Ok(x),
        ControlValue::Integer(i) => Ok(i as f64),
        ref other => Err(StarError::InvalidInput(format!(
            "expected finite real number for '&{sec}::{}' at line {}, found {other:?}",
            a.name, a.line_number
        ))),
    }
}

fn expect_i64(sec: &str, a: &NamelistAssignment) -> Result<i64, StarError> {
    match a.value {
        ControlValue::Integer(i) => Ok(i),
        ref other => Err(StarError::InvalidInput(format!(
            "expected integer for '&{sec}::{}' at line {}, found {other:?}",
            a.name, a.line_number
        ))),
    }
}

fn expect_str(sec: &str, a: &NamelistAssignment) -> Result<String, StarError> {
    match &a.value {
        ControlValue::String(s) => Ok(s.trim().to_string()),
        other => Err(StarError::InvalidInput(format!(
            "expected string for '&{sec}::{}' at line {}, found {other:?}",
            a.name, a.line_number
        ))),
    }
}

const MAX_INCLUDE_LEVEL: usize = 10;

fn resolve_extra_astero_includes(
    case_dir: &Path,
    blocks: &[NamelistBlock],
    level: usize,
    out_assigns: &mut HashMap<String, Vec<NamelistAssignment>>,
    pgstar_active: bool,
) -> Result<(), StarError> {
    #[derive(Default)]
    struct Inc {
        read: Option<bool>,
        name: Option<String>,
    }

    if level >= MAX_INCLUDE_LEVEL {
        return Err(StarError::InvalidInput(format!(
            "ERROR: too many levels of nested extra astero_search_controls inlist files (level {level} >= {MAX_INCLUDE_LEVEL}; astero/public/astero_def.f90:862-866)"
        )));
    }

    let mut per_sec: HashMap<String, HashMap<usize, Inc>> = HashMap::new();
    for block in blocks {
        let sec = block.name.to_ascii_lowercase();
        let entry = out_assigns.entry(sec.clone()).or_default();
        let prefix = section_include_prefix(&sec);
        let read_key = format!("read_extra_{prefix}_inlist");
        let name_key = format!("extra_{prefix}_inlist_name");
        for a in &block.assignments {
            entry.push(a.clone());
            let low = a.name.to_ascii_lowercase();
            if low == read_key || low == name_key {
                if let Some(sub) = a.subscript.as_deref() {
                    for slot in parse_subscript_tokens(sub)? {
                        let range: Vec<usize> = match slot {
                            None => (1..=5).collect(),
                            Some(idx @ 1..=5) => vec![idx],
                            Some(idx) => {
                                return Err(StarError::InvalidInput(format!(
                                    "'&{sec}::{low}({idx})' index must be in 1..=5"
                                )));
                            }
                        };
                        for idx in range {
                            let inc = per_sec
                                .entry(sec.clone())
                                .or_default()
                                .entry(idx)
                                .or_default();
                            if low == read_key {
                                inc.read = Some(expect_bool(
                                    &sec,
                                    &NamelistAssignment {
                                        subscript: None,
                                        ..a.clone()
                                    },
                                )?);
                            } else {
                                inc.name = Some(expect_str(&sec, a)?);
                            }
                        }
                    }
                }
            }
        }
    }

    // `read1_astero_search_inlist` (`astero/public/astero_def.f90:895-905`):
    // copy include flags/filenames locally before recursing in slot order 1..=5.
    for (sec, slots) in per_sec {
        if sec == "astero_pgstar_controls" && !pgstar_active {
            continue;
        }
        for idx in 1..=5 {
            let Some(inc) = slots.get(&idx) else {
                continue;
            };
            if inc.read == Some(true) {
                let Some(fname) =
                    inc.name.as_deref().map(str::trim).filter(|s| {
                        !s.is_empty() && !s.eq_ignore_ascii_case("undefined")
                    })
                else {
                    return Err(StarError::InvalidInput(format!(
                        "&{sec} include flag at index {idx} is .true. without a valid filename"
                    )));
                };
                let inc_path = case_dir.join(fname);
                if !inc_path.is_file() {
                    return Err(StarError::IoError(format!(
                        "missing '&{sec}' extra inlist file '{}'",
                        inc_path.display()
                    )));
                }
                let extra_blocks =
                    parse_namelist_file(&inc_path).map_err(|e| {
                        StarError::IoError(format!(
                            "failed parsing extra inlist '{}' for '&{sec}': {e}",
                            inc_path.display()
                        ))
                    })?;
                let filtered: Vec<NamelistBlock> = extra_blocks
                    .into_iter()
                    .filter(|b| b.name.eq_ignore_ascii_case(&sec))
                    .collect();
                resolve_extra_astero_includes(
                    case_dir,
                    &filtered,
                    level + 1,
                    out_assigns,
                    pgstar_active,
                )?;
            }
        }
    }
    Ok(())
}

/// Parses `&astero_search_controls` (and validates `&astero_pgstar_controls`)
/// from `case_dir` with strict defaults (`allow_unsupported_controls = false`).
pub fn parse_astero_search_controls(
    case_dir: &Path,
) -> Result<AsteroSearchControls, StarError> {
    parse_astero_search_controls_with_options(
        case_dir,
        InlistLoadOptions::default(),
    )
}

/// Parses `&astero_search_controls` from an explicit inlist `filename` relative
/// to `case_dir`, matching `read_astero_search_controls(filename, ierr)`
/// (`astero/public/astero_def.f90:842-849`).
///
/// # Errors
/// Returns [`StarError`] when the file is missing, fails namelist parsing,
/// exceeds `level >= 10` include nesting, or contains unknown/invalid controls.
pub fn parse_astero_search_controls_from_file(
    case_dir: &Path,
    filename: &str,
    options: InlistLoadOptions,
) -> Result<AsteroSearchControls, StarError> {
    let trimmed = filename.trim();
    if trimmed == "inlist_astero_search_controls" {
        return parse_astero_search_controls_with_options(case_dir, options);
    }
    let target_path = if Path::new(trimmed).is_absolute() {
        Path::new(trimmed).to_path_buf()
    } else {
        case_dir.join(trimmed)
    };
    if !target_path.is_file() {
        return Err(StarError::IoError(format!(
            "Failed to open astero search inlist file '{}'",
            target_path.display()
        )));
    }
    let blocks = parse_namelist_file(&target_path).map_err(|e| {
        StarError::IoError(format!(
            "Failed while trying to read astero search inlist file '{}': {e}",
            target_path.display()
        ))
    })?;
    let mut section_assigns: HashMap<String, Vec<NamelistAssignment>> =
        HashMap::new();
    resolve_extra_astero_includes(
        case_dir,
        &blocks,
        1,
        &mut section_assigns,
        false,
    )?;
    build_controls_from_assignments(&section_assigns, options, false)
}

/// Parses `&astero_search_controls` (and validates `&astero_pgstar_controls`)
/// from `case_dir` with explicit [`InlistLoadOptions`].
pub fn parse_astero_search_controls_with_options(
    case_dir: &Path,
    options: InlistLoadOptions,
) -> Result<AsteroSearchControls, StarError> {
    let ast_path = case_dir.join("inlist_astero_search_controls");
    let main_inlist = case_dir.join("inlist");
    let mut section_assigns: HashMap<String, Vec<NamelistAssignment>> =
        HashMap::new();

    let pgstar_active = if main_inlist.is_file() {
        let main_sections =
            InlistBundle::load_sections_in_case_dir(case_dir, "inlist")?;
        match main_sections.get("star_job") {
            Some(s) => {
                s.try_get_bool("star_job", "pgstar_flag")?.unwrap_or(false)
            }
            None => false,
        }
    } else {
        false
    };

    if ast_path.is_file() {
        let blocks = parse_namelist_file(&ast_path).map_err(|e| {
            StarError::IoError(format!(
                "failed parsing '{}': {e}",
                ast_path.display()
            ))
        })?;
        resolve_extra_astero_includes(
            case_dir,
            &blocks,
            1,
            &mut section_assigns,
            pgstar_active,
        )?;
    }

    if main_inlist.is_file() {
        let main_blocks = parse_namelist_file(&main_inlist).map_err(|e| {
            StarError::IoError(format!(
                "failed parsing '{}': {e}",
                main_inlist.display()
            ))
        })?;
        let ast_blocks: Vec<NamelistBlock> = main_blocks
            .into_iter()
            .filter(|b| {
                let low = b.name.to_ascii_lowercase();
                low == "astero_search_controls"
                    || low == "astero_pgstar_controls"
            })
            .collect();
        resolve_extra_astero_includes(
            case_dir,
            &ast_blocks,
            1,
            &mut section_assigns,
            pgstar_active,
        )?;
    }

    if !ast_path.is_file()
        && !section_assigns.contains_key("astero_search_controls")
    {
        return Err(StarError::IoError(format!(
            "missing '{}' (and no &astero_search_controls in '{}')",
            ast_path.display(),
            main_inlist.display()
        )));
    }

    build_controls_from_assignments(&section_assigns, options, pgstar_active)
}

fn build_controls_from_assignments(
    section_assigns: &HashMap<String, Vec<NamelistAssignment>>,
    options: InlistLoadOptions,
    pgstar_active: bool,
) -> Result<AsteroSearchControls, StarError> {
    let key_sets: HashMap<String, Vec<String>> = section_assigns
        .iter()
        .map(|(sec, assigns)| {
            let uniq: BTreeSet<String> = assigns
                .iter()
                .map(|a| a.name.to_ascii_lowercase())
                .collect();
            (sec.clone(), uniq.into_iter().collect())
        })
        .collect();
    let report = validate_astero_sections_with_pgstar(&key_sets, pgstar_active);
    report
        .into_result(options.allow_unsupported_controls)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;

    let mut ctrl = AsteroSearchControls::default();
    if let Some(assigns) = section_assigns.get("astero_search_controls") {
        for a in assigns {
            apply_assignment(a, &mut ctrl)?;
        }
    }
    // `read1_astero_search_inlist` (`astero/public/astero_def.f90:897-899`):
    // reset include flags and filenames to defaults once consumed.
    ctrl.read_extra_astero_search_inlist = [false; 5];
    ctrl.extra_astero_search_inlist_name =
        std::array::from_fn(|_| String::from("undefined"));
    finalize_controls(&mut ctrl)?;
    Ok(ctrl)
}

fn parse_subscript_tokens(sub: &str) -> Result<Vec<Option<usize>>, StarError> {
    let mut parts = Vec::new();
    for raw in sub.split(',') {
        let t = raw.trim();
        if t == ":" {
            parts.push(None);
        } else {
            let idx = t.parse::<usize>().map_err(|e| {
                StarError::InvalidInput(format!(
                    "invalid astero namelist subscript '{sub}': {e}"
                ))
            })?;
            parts.push(Some(idx));
        }
    }
    Ok(parts)
}

fn apply_include_assignment(
    key: &str,
    a: &NamelistAssignment,
    c: &mut AsteroSearchControls,
) -> Result<(), StarError> {
    let sec = "astero_search_controls";
    if key == "read_extra_astero_search_inlist" {
        let b = match a.value {
            ControlValue::Logical(v) => v,
            ref other => {
                return Err(StarError::InvalidInput(format!(
                    "expected boolean for '&{sec}::{key}' at line {}, found {other:?}",
                    a.line_number
                )));
            }
        };
        match a.subscript.as_deref() {
            None => c.read_extra_astero_search_inlist = [b; 5],
            Some(sub) => {
                for slot in parse_subscript_tokens(sub)? {
                    match slot {
                        None => c.read_extra_astero_search_inlist = [b; 5],
                        Some(1..=5) => {
                            let idx = slot.unwrap_or(1) - 1;
                            c.read_extra_astero_search_inlist[idx] = b;
                        }
                        Some(idx) => {
                            return Err(StarError::InvalidInput(format!(
                                "'&{sec}::{key}({idx})' index must be in 1..=5"
                            )));
                        }
                    }
                }
            }
        }
        return Ok(());
    }
    if key == "extra_astero_search_inlist_name" {
        let s = expect_str(sec, a)?;
        match a.subscript.as_deref() {
            None => c.extra_astero_search_inlist_name.fill(s),
            Some(sub) => {
                for slot in parse_subscript_tokens(sub)? {
                    match slot {
                        None => {
                            c.extra_astero_search_inlist_name.fill(s.clone());
                        }
                        Some(1..=5) => {
                            let idx = slot.unwrap_or(1) - 1;
                            c.extra_astero_search_inlist_name[idx]
                                .clone_from(&s);
                        }
                        Some(idx) => {
                            return Err(StarError::InvalidInput(format!(
                                "'&{sec}::{key}({idx})' index must be in 1..=5"
                            )));
                        }
                    }
                }
            }
        }
        return Ok(());
    }
    Ok(())
}

fn apply_assignment(
    a: &NamelistAssignment,
    c: &mut AsteroSearchControls,
) -> Result<(), StarError> {
    let key = a.name.to_ascii_lowercase();
    let sec = "astero_search_controls";
    if is_include_key(sec, &key) {
        return apply_include_assignment(&key, a, c);
    }
    if ASTERO_SEARCH_CONTROLS_UNUSED.contains(&key.as_str()) {
        return Ok(());
    }
    if let Some(sub) = a.subscript.as_deref() {
        let dims = parse_subscript_tokens(sub)?;
        return apply_indexed_assignment(&key, &dims, a, c);
    }

    match key.as_str() {
        "chi2_seismo_fraction" => {
            c.weights.chi2_seismo_fraction = expect_f64(sec, a)?;
        }
        "trace_chi2_seismo_delta_nu_info" => {
            c.trace_chi2_seismo_delta_nu_info = expect_bool(sec, a)?;
        }
        "trace_chi2_seismo_nu_max_info" => {
            c.trace_chi2_seismo_nu_max_info = expect_bool(sec, a)?;
        }
        "trace_chi2_seismo_ratios_info" => {
            c.trace_chi2_seismo_ratios_info = expect_bool(sec, a)?;
        }
        "trace_chi2_seismo_frequencies_info" => {
            c.trace_chi2_seismo_frequencies_info = expect_bool(sec, a)?;
        }
        "trace_chi2_spectro_info" => {
            c.trace_chi2_spectro_info = expect_bool(sec, a)?;
        }
        "trace_time_in_oscillation_code" => {
            c.trace_time_in_oscillation_code = expect_bool(sec, a)?;
        }
        "trace_limits" => {
            c.trace_limits = expect_bool(sec, a)?;
        }
        "chi2_seismo_delta_nu_fraction" => {
            c.weights.chi2_seismo_delta_nu_fraction = expect_f64(sec, a)?;
        }
        "chi2_seismo_nu_max_fraction" => {
            c.weights.chi2_seismo_nu_max_fraction = expect_f64(sec, a)?;
        }
        "chi2_seismo_r_010_fraction" => {
            c.weights.chi2_seismo_r_010_fraction = expect_f64(sec, a)?;
        }
        "chi2_seismo_r_02_fraction" => {
            c.weights.chi2_seismo_r_02_fraction = expect_f64(sec, a)?;
        }
        "normalize_chi2_seismo_frequencies" => {
            c.weights.normalize_chi2_seismo_frequencies = expect_bool(sec, a)?;
        }
        "normalize_chi2_seismo_r_010" => {
            c.weights.normalize_chi2_seismo_r_010 = expect_bool(sec, a)?;
        }
        "normalize_chi2_seismo_r_02" => {
            c.weights.normalize_chi2_seismo_r_02 = expect_bool(sec, a)?;
        }
        "normalize_chi2_spectro" => {
            c.weights.normalize_chi2_spectro = expect_bool(sec, a)?;
        }
        "z_div_x_solar" => c.z_div_x_solar = expect_f64(sec, a)?,
        "delta_nu" => c.delta_nu = expect_f64(sec, a)?,
        "delta_nu_sigma" => c.delta_nu_sigma = expect_f64(sec, a)?,
        "sigmas_coeff_for_delta_nu_limit" => {
            c.sigmas_coeff_for_delta_nu_limit = expect_f64(sec, a)?;
        }
        "nu_max" => c.nu_max = expect_f64(sec, a)?,
        "nu_max_sigma" => c.nu_max_sigma = expect_f64(sec, a)?,
        "oscillation_code" => c.oscillation_code = expect_str(sec, a)?,
        "nu_lower_factor" => c.nu_lower_factor = expect_f64(sec, a)?,
        "nu_upper_factor" => c.nu_upper_factor = expect_f64(sec, a)?,
        "gyre_input_file" => c.gyre_input_file = expect_str(sec, a)?,
        "gyre_non_ad" => c.gyre_non_ad = expect_bool(sec, a)?,
        "add_atmosphere" => c.add_atmosphere = expect_bool(sec, a)?,
        "keep_surface_point" => c.keep_surface_point = expect_bool(sec, a)?,
        "add_center_point" => c.add_center_point = expect_bool(sec, a)?,
        "do_redistribute_mesh" => {
            c.do_redistribute_mesh = expect_bool(sec, a)?;
        }
        "adipls_irotkr" => {
            c.adipls_irotkr =
                i32::try_from(expect_i64(sec, a)?).map_err(|_| {
                    StarError::InvalidInput(format!("overflow '&{sec}::{key}'"))
                })?;
        }
        "adipls_nprtkr" => {
            c.adipls_nprtkr =
                i32::try_from(expect_i64(sec, a)?).map_err(|_| {
                    StarError::InvalidInput(format!("overflow '&{sec}::{key}'"))
                })?;
        }
        "adipls_igm1kr" => {
            c.adipls_igm1kr =
                i32::try_from(expect_i64(sec, a)?).map_err(|_| {
                    StarError::InvalidInput(format!("overflow '&{sec}::{key}'"))
                })?;
        }
        "adipls_npgmkr" => {
            c.adipls_npgmkr =
                i32::try_from(expect_i64(sec, a)?).map_err(|_| {
                    StarError::InvalidInput(format!("overflow '&{sec}::{key}'"))
                })?;
        }
        "correction_scheme" => c.correction_scheme = expect_str(sec, a)?,
        "correction_b" => c.correction_b = expect_f64(sec, a)?,
        "correction_factor" => c.correction_factor = expect_f64(sec, a)?,
        "surf_coef1_name" => c.surf_coef1_name = expect_str(sec, a)?,
        "surf_coef2_name" => c.surf_coef2_name = expect_str(sec, a)?,
        "save_next_best_at_higher_frequency" => {
            c.save_next_best_at_higher_frequency = expect_bool(sec, a)?;
        }
        "save_next_best_at_lower_frequency" => {
            c.save_next_best_at_lower_frequency = expect_bool(sec, a)?;
        }
        "search_type" => c.search_type = expect_str(sec, a)?,
        "include_age_in_chi2_spectro" => {
            c.include_age_in_chi2_spectro = expect_bool(sec, a)?;
        }
        "eval_chi2_at_target_age_only" => {
            c.eval_chi2_at_target_age_only = expect_bool(sec, a)?;
        }
        "age_target" => c.age_target = expect_f64(sec, a)?,
        "age_sigma" => c.age_sigma = expect_f64(sec, a)?,
        "num_smaller_steps_before_age_target" => {
            let v = expect_i64(sec, a)?;
            if v < 0 {
                return Err(StarError::InvalidInput(format!(
                    "negative '&{sec}::{key}' = {v}"
                )));
            }
            c.num_smaller_steps_before_age_target = v as usize;
        }
        "dt_for_smaller_steps_before_age_target" => {
            c.dt_for_smaller_steps_before_age_target = expect_f64(sec, a)?;
        }
        "min_age_for_chi2" => {
            let x = expect_f64(sec, a)?;
            c.min_age_for_chi2 = (x > 0.0).then_some(x);
        }
        "max_age_for_chi2" => {
            let x = expect_f64(sec, a)?;
            c.max_age_for_chi2 = (x > 0.0).then_some(x);
        }
        "min_age_limit" => c.min_age_limit = expect_f64(sec, a)?,
        "lnuc_div_l_limit" => c.lnuc_div_l_limit = expect_f64(sec, a)?,
        "chi2_spectroscopic_limit" => {
            c.chi2_spectroscopic_limit = expect_f64(sec, a)?;
        }
        "chi2_delta_nu_limit" => c.chi2_delta_nu_limit = expect_f64(sec, a)?,
        "chi2_radial_limit" => c.chi2_radial_limit = expect_f64(sec, a)?,
        "chi2_search_limit1" => c.chi2_search_limit1 = expect_f64(sec, a)?,
        "chi2_search_limit2" => c.chi2_search_limit2 = expect_f64(sec, a)?,
        "chi2_relative_increase_limit" => {
            c.chi2_relative_increase_limit = expect_f64(sec, a)?;
        }
        "limit_num_chi2_too_big" => {
            let v = expect_i64(sec, a)?;
            if v < 0 {
                return Err(StarError::InvalidInput(format!(
                    "negative '&{sec}::{key}' = {v}"
                )));
            }
            c.limit_num_chi2_too_big = v as usize;
        }
        "y_depends_on_z" => c.y_depends_on_z = expect_bool(sec, a)?,
        "y0" => c.y0 = expect_f64(sec, a)?,
        "dydz" => c.dydz = expect_f64(sec, a)?,
        "f0_ov_div_f_ov" => c.f0_ov_div_f_ov = expect_f64(sec, a)?,
        "y_frac_he3" => c.y_frac_he3 = expect_f64(sec, a)?,
        "simplex_itermax" => {
            let v = expect_i64(sec, a)?;
            if v <= 0 {
                return Err(StarError::InvalidInput(format!(
                    "non-positive '&{sec}::{key}' = {v}"
                )));
            }
            c.simplex_itermax = v as usize;
        }
        "simplex_fcn_calls_max" => {
            let v = expect_i64(sec, a)?;
            if v <= 0 {
                return Err(StarError::InvalidInput(format!(
                    "non-positive '&{sec}::{key}' = {v}"
                )));
            }
            c.simplex_fcn_calls_max = v as usize;
        }
        "simplex_x_atol" => c.simplex_x_atol = expect_f64(sec, a)?,
        "simplex_x_rtol" => c.simplex_x_rtol = expect_f64(sec, a)?,
        "simplex_chi2_tol" => c.simplex_chi2_tol = expect_f64(sec, a)?,
        "simplex_centroid_weight_power" => {
            c.simplex_centroid_weight_power = expect_f64(sec, a)?;
        }
        "simplex_enforce_bounds" => {
            c.simplex_enforce_bounds = expect_bool(sec, a)?;
        }
        "simplex_adaptive_random_search" => {
            c.simplex_adaptive_random_search = expect_bool(sec, a)?;
        }
        "simplex_seed" => {
            let v = expect_i64(sec, a)?;
            c.simplex_seed = v as i32;
        }
        "simplex_alpha" => c.simplex_alpha = expect_f64(sec, a)?,
        "simplex_beta" => c.simplex_beta = expect_f64(sec, a)?,
        "simplex_gamma" => c.simplex_gamma = expect_f64(sec, a)?,
        "simplex_delta" => c.simplex_delta = expect_f64(sec, a)?,
        "restart_simplex_from_file" => {
            c.restart_simplex_from_file = expect_bool(sec, a)?;
        }
        "simplex_output_filename" => {
            c.simplex_output_filename = expect_str(sec, a)?;
        }
        "restart_scan_grid_from_file" => {
            c.restart_scan_grid_from_file = expect_bool(sec, a)?;
        }
        "bobyqa_rhoend" => c.bobyqa_rho_end = expect_f64(sec, a)?,
        "bobyqa_output_filename" => {
            c.bobyqa_output_filename = expect_str(sec, a)?;
        }
        "newuoa_rhoend" => c.newuoa_rho_end = expect_f64(sec, a)?,
        "newuoa_output_filename" => {
            c.newuoa_output_filename = expect_str(sec, a)?;
        }
        "astero_results_directory" => {
            c.astero_results_directory = expect_str(sec, a)?;
        }
        "scan_grid_output_filename" => {
            c.scan_grid_output_filename = expect_str(sec, a)?;
        }
        "filename_for_parameters" => {
            c.filename_for_parameters = expect_str(sec, a)?;
        }
        "max_num_from_file" => {
            c.max_num_from_file = expect_i64(sec, a)? as isize;
        }
        "from_file_output_filename" => {
            c.from_file_output_filename = expect_str(sec, a)?;
        }
        "max_yrs_dt_when_cold" => {
            c.max_yrs_dt_when_cold = expect_f64(sec, a)?;
        }
        "max_yrs_dt_when_warm" => {
            c.max_yrs_dt_when_warm = expect_f64(sec, a)?;
        }
        "max_yrs_dt_when_hot" => c.max_yrs_dt_when_hot = expect_f64(sec, a)?,
        "chi2_limit_for_small_timesteps" => {
            c.chi2_limit_for_small_timesteps = expect_f64(sec, a)?;
        }
        "max_yrs_dt_chi2_small_limit" => {
            c.max_yrs_dt_chi2_small_limit = expect_f64(sec, a)?;
        }
        "chi2_limit_for_smaller_timesteps" => {
            c.chi2_limit_for_smaller_timesteps = expect_f64(sec, a)?;
        }
        "max_yrs_dt_chi2_smaller_limit" => {
            c.max_yrs_dt_chi2_smaller_limit = expect_f64(sec, a)?;
        }
        "chi2_limit_for_smallest_timesteps" => {
            c.chi2_limit_for_smallest_timesteps = expect_f64(sec, a)?;
        }
        "max_yrs_dt_chi2_smallest_limit" => {
            c.max_yrs_dt_chi2_smallest_limit = expect_f64(sec, a)?;
        }
        "avg_age_sigma_limit" => c.avg_age_sigma_limit = expect_f64(sec, a)?,
        "avg_model_number_sigma_limit" => {
            c.avg_model_number_sigma_limit = expect_f64(sec, a)?;
        }
        "min_num_samples_for_avg" | "max_num_samples_for_avg" => {
            let v = expect_i64(sec, a)?;
            if v < 0 {
                return Err(StarError::InvalidInput(format!(
                    "negative '&{sec}::{key}' = {v}"
                )));
            }
            if key == "min_num_samples_for_avg" {
                c.min_num_samples_for_avg = v as usize;
            } else {
                c.max_num_samples_for_avg = v as usize;
            }
        }
        "astero_results_dbl_format" => {
            c.astero_results_dbl_format = expect_str(sec, a)?;
        }
        "astero_results_int_format" => {
            c.astero_results_int_format = expect_str(sec, a)?;
        }
        "astero_results_txt_format" => {
            c.astero_results_txt_format = expect_str(sec, a)?;
        }
        "write_best_model_data_for_each_sample" => {
            c.write_best_model_data_for_each_sample = expect_bool(sec, a)?;
        }
        "num_digits" | "model_num_digits" => {
            let v = expect_i64(sec, a)?;
            if v < 0 {
                return Err(StarError::InvalidInput(format!(
                    "negative '&{sec}::{key}' = {v}"
                )));
            }
            if key == "num_digits" {
                c.num_digits = v as usize;
            } else {
                c.model_num_digits = v as usize;
            }
        }
        "sample_results_prefix" => {
            c.sample_results_prefix = expect_str(sec, a)?;
        }
        "sample_results_postfix" => {
            c.sample_results_postfix = expect_str(sec, a)?;
        }
        "write_fgong_for_each_model" => {
            c.write_fgong_for_each_model = expect_bool(sec, a)?;
        }
        "fgong_prefix" => c.fgong_prefix = expect_str(sec, a)?,
        "fgong_postfix" => c.fgong_postfix = expect_str(sec, a)?,
        "write_fgong_for_best_model" => {
            c.write_fgong_for_best_model = expect_bool(sec, a)?;
        }
        "best_model_fgong_filename" => {
            c.best_model_fgong_filename = expect_str(sec, a)?;
        }
        "write_gyre_for_each_model" => {
            c.write_gyre_for_each_model = expect_bool(sec, a)?;
        }
        "gyre_prefix" => c.gyre_prefix = expect_str(sec, a)?,
        "gyre_postfix" => c.gyre_postfix = expect_str(sec, a)?,
        "max_num_gyre_points" => {
            c.max_num_gyre_points = expect_i64(sec, a)? as isize;
        }
        "write_gyre_for_best_model" => {
            c.write_gyre_for_best_model = expect_bool(sec, a)?;
        }
        "best_model_gyre_filename" => {
            c.best_model_gyre_filename = expect_str(sec, a)?;
        }
        "write_profile_for_best_model" => {
            c.write_profile_for_best_model = expect_bool(sec, a)?;
        }
        "best_model_profile_filename" => {
            c.best_model_profile_filename = expect_str(sec, a)?;
        }
        "save_model_for_best_model" => {
            c.save_model_for_best_model = expect_bool(sec, a)?;
        }
        "best_model_save_model_filename" => {
            c.best_model_save_model_filename = expect_str(sec, a)?;
        }
        "save_info_for_last_model" => {
            c.save_info_for_last_model = expect_bool(sec, a)?;
        }
        "last_model_save_info_filename" => {
            c.last_model_save_info_filename = expect_str(sec, a)?;
        }
        "save_controls" => c.save_controls = expect_bool(sec, a)?,
        "save_controls_filename" => {
            c.save_controls_filename = expect_str(sec, a)?;
        }
        "save_mode_model_number" => {
            c.save_mode_model_number = expect_i64(sec, a)? as isize;
        }
        "save_mode_filename" => c.save_mode_filename = expect_str(sec, a)?,
        "el_to_save" => {
            c.el_to_save =
                i32::try_from(expect_i64(sec, a)?).map_err(|_| {
                    StarError::InvalidInput(format!("overflow '&{sec}::{key}'"))
                })?;
        }
        "em_to_save" => {
            c.em_to_save =
                i32::try_from(expect_i64(sec, a)?).map_err(|_| {
                    StarError::InvalidInput(format!("overflow '&{sec}::{key}'"))
                })?;
        }
        "order_to_save" => {
            c.order_to_save =
                i32::try_from(expect_i64(sec, a)?).map_err(|_| {
                    StarError::InvalidInput(format!("overflow '&{sec}::{key}'"))
                })?;
        }
        other => {
            // Upstream control skipped only when `allow_unsupported_controls = true`.
            if upstream_section_keys(sec).is_some_and(|s| s.contains(other)) {
                return Ok(());
            }
            return Err(StarError::InvalidInput(format!(
                "unknown scalar control '&{sec}::{other}' at line {}",
                a.line_number
            )));
        }
    }
    Ok(())
}

fn apply_indexed_assignment(
    key: &str,
    dims: &[Option<usize>],
    a: &NamelistAssignment,
    c: &mut AsteroSearchControls,
) -> Result<(), StarError> {
    let sec = "astero_search_controls";
    if key == "nl" && dims.len() == 1 {
        let Some(el) = dims[0] else {
            let v = expect_i64(sec, a)?;
            if v < 0 {
                return Err(StarError::InvalidInput(format!(
                    "negative '&{sec}::nl(:)' = {v}"
                )));
            }
            c.nl = [v as usize; 4];
            return Ok(());
        };
        if el >= 4 {
            return Err(StarError::InvalidInput(format!(
                "'&{sec}::nl({el})' degree must be in 0..=3"
            )));
        }
        let v = expect_i64(sec, a)?;
        if v < 0 {
            return Err(StarError::InvalidInput(format!(
                "negative '&{sec}::nl({el})' = {v}"
            )));
        }
        c.nl[el] = v as usize;
        return Ok(());
    }
    if key == "iscan_factor" && dims.len() == 1 {
        let v = expect_f64(sec, a)?;
        let Some(el) = dims[0] else {
            c.iscan_factor = [v; 4];
            return Ok(());
        };
        if el >= 4 {
            return Err(StarError::InvalidInput(format!(
                "'&{sec}::iscan_factor({el})' degree must be in 0..=3"
            )));
        }
        c.iscan_factor[el] = v;
        return Ok(());
    }
    if (key == "freq_target" || key == "freq_sigma") && dims.len() == 2 {
        let v = expect_f64(sec, a)?;
        let Some(el) = dims[0] else {
            return Err(StarError::InvalidInput(format!(
                "unsupported degree wildcard on '&{sec}::{key}' at line {}",
                a.line_number
            )));
        };
        if el >= 4 {
            return Err(StarError::InvalidInput(format!(
                "'&{sec}::{key}({el},...)' degree must be in 0..=3"
            )));
        }
        let vec = if key == "freq_target" {
            &mut c.freq_target[el]
        } else {
            &mut c.freq_sigma[el]
        };
        match dims[1] {
            None => {
                vec.fill(v);
            }
            Some(0) => {
                return Err(StarError::InvalidInput(format!(
                    "'&{sec}::{key}({el},0)' mode index must be >= 1"
                )));
            }
            Some(pos) => {
                if vec.len() < pos {
                    vec.resize(pos, 0.0);
                }
                vec[pos - 1] = v;
            }
        }
        return Ok(());
    }
    if key == "l0_n_obs" && dims.len() == 1 {
        let v = expect_f64(sec, a)?;
        match dims[0] {
            None => c.l0_n_obs.fill(v),
            Some(0) => {
                return Err(StarError::InvalidInput(format!(
                    "'&{sec}::l0_n_obs(0)' index must be >= 1"
                )));
            }
            Some(pos) => {
                if c.l0_n_obs.len() < pos {
                    c.l0_n_obs.resize(pos, -1.0);
                }
                c.l0_n_obs[pos - 1] = v;
            }
        }
        return Ok(());
    }
    if dims.len() == 1 {
        let slot_range: Vec<usize> = match dims[0] {
            None => (0..10).collect(),
            Some(0) => {
                return Err(StarError::InvalidInput(format!(
                    "'&{sec}::{key}(0)' index must be >= 1"
                )));
            }
            Some(idx) if idx <= 10 => vec![idx - 1],
            Some(idx) => {
                return Err(StarError::InvalidInput(format!(
                    "'&{sec}::{key}({idx})' exceeds supported slot count (1..=10)"
                )));
            }
        };
        for i in slot_range {
            match key {
                "constraint_name" => {
                    c.constraint_names[i] = expect_str(sec, a)?;
                }
                "constraint_target" => {
                    c.indexed_constraints[i].target = expect_f64(sec, a)?;
                }
                "constraint_sigma" => {
                    c.indexed_constraints[i].sigma = expect_f64(sec, a)?;
                }
                "include_constraint_in_chi2_spectro" => {
                    c.indexed_constraints[i].include = match a.value {
                        ControlValue::Logical(b) => b,
                        ref other => {
                            return Err(StarError::InvalidInput(format!(
                                "expected boolean for '&{sec}::{key}' at line {}, found {other:?}",
                                a.line_number
                            )));
                        }
                    };
                }
                "sigmas_coeff_for_constraint_limit" => {
                    c.indexed_constraints[i].sigmas_coeff = expect_f64(sec, a)?;
                }
                "param_name" => c.param_names[i] = expect_str(sec, a)?,
                "vary_param" => {
                    c.indexed_params[i].vary = match a.value {
                        ControlValue::Logical(b) => b,
                        ref other => {
                            return Err(StarError::InvalidInput(format!(
                                "expected boolean for '&{sec}::{key}' at line {}, found {other:?}",
                                a.line_number
                            )));
                        }
                    };
                }
                "first_param" => {
                    c.indexed_params[i].first = expect_f64(sec, a)?;
                }
                "min_param" => c.indexed_params[i].min = expect_f64(sec, a)?,
                "max_param" => c.indexed_params[i].max = expect_f64(sec, a)?,
                "delta_param" => {
                    c.indexed_params[i].delta = expect_f64(sec, a)?;
                }
                "file_column_for_param" => {
                    c.indexed_file_cols[i] = expect_i64(sec, a)? as isize;
                }
                other => {
                    if upstream_section_keys(sec)
                        .is_some_and(|s| s.contains(other))
                    {
                        return Ok(());
                    }
                    return Err(StarError::InvalidInput(format!(
                        "unknown indexed control '&{sec}::{other}' at line {}",
                        a.line_number
                    )));
                }
            }
        }
        return Ok(());
    }
    if upstream_section_keys(sec).is_some_and(|s| s.contains(key)) {
        return Ok(());
    }
    Err(StarError::InvalidInput(format!(
        "unsupported subscript shape for '&{sec}::{key}' at line {}",
        a.line_number
    )))
}

fn finalize_controls(c: &mut AsteroSearchControls) -> Result<(), StarError> {
    if !matches!(
        c.search_type.trim().to_ascii_lowercase().as_str(),
        "use_first_values"
            | "scan_grid"
            | "simplex"
            | "newuoa"
            | "bobyqa"
            | "from_file"
    ) {
        return Err(StarError::InvalidInput(format!(
            "unrecognized '&astero_search_controls::search_type' option '{}'",
            c.search_type
        )));
    }
    if !matches!(
        c.oscillation_code.trim().to_ascii_lowercase().as_str(),
        "adipls" | "gyre"
    ) {
        return Err(StarError::InvalidInput(format!(
            "unrecognized '&astero_search_controls::oscillation_code' option '{}'",
            c.oscillation_code
        )));
    }
    if !matches!(
        c.correction_scheme.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "kjeldsen" | "cubic" | "combined" | "power_law" | "sonoi"
    ) {
        return Err(StarError::InvalidInput(format!(
            "unrecognized '&astero_search_controls::correction_scheme' option '{}'",
            c.correction_scheme
        )));
    }
    for (fname, val) in [
        ("astero_results_dbl_format", &c.astero_results_dbl_format),
        ("astero_results_int_format", &c.astero_results_int_format),
        ("astero_results_txt_format", &c.astero_results_txt_format),
    ] {
        let t = val.trim();
        if t.is_empty() || !t.starts_with('(') || !t.ends_with(')') {
            return Err(StarError::InvalidInput(format!(
                "invalid Fortran format string for '&astero_search_controls::{fname}': '{val}'"
            )));
        }
    }

    for i in 0..10 {
        // Constraint names are not mapped here: each named constraint's value
        // comes from the case's `set_constraint_value`
        // (`astero/private/extras_support.f90:204-209`), which fails loudly
        // on a name it cannot evaluate.
        let (ps, col) = (c.indexed_params[i], c.indexed_file_cols[i]);
        let pname = c.param_names[i].trim().to_ascii_lowercase();
        match pname.as_str() {
            "" => {}
            "initial_mass" | "mass" => {
                c.mass = ps;
                c.file_column_for_mass = col;
            }
            "initial_y" | "y" => {
                c.y = ps;
                c.file_column_for_y = col;
            }
            "initial_feh" | "feh" => {
                c.feh_param = ps;
                c.file_column_for_feh = col;
            }
            "alpha" => {
                c.alpha = ps;
                c.file_column_for_alpha = col;
            }
            "f_ov" => {
                c.f_ov = ps;
                c.file_column_for_f_ov = col;
            }
            "my_param1" | "semiconv" => {
                c.my_param[0] = ps;
                c.file_column_for_my_param[0] = col;
                c.has_custom_param[0] = true;
            }
            "my_param2" | "thermohal" => {
                c.my_param[1] = ps;
                c.file_column_for_my_param[1] = col;
                c.has_custom_param[1] = true;
            }
            "my_param3" | "diffusion" => {
                c.my_param[2] = ps;
                c.file_column_for_my_param[2] = col;
                c.has_custom_param[2] = true;
            }
            other => {
                return Err(StarError::InvalidInput(format!(
                    "unrecognized/unsupported '&astero_search_controls::param_name({})' = '{}'",
                    i + 1,
                    other
                )));
            }
        }
    }
    for l in 0..4 {
        let n = c.nl[l]
            .max(c.freq_target[l].len())
            .max(c.freq_sigma[l].len());
        c.freq_target[l].resize(n, 0.0);
        c.freq_sigma[l].resize(n, 0.0);
        let pos = c.freq_target[l].iter().take_while(|&&f| f > 0.0).count();
        c.nl[l] = pos.max(c.nl[l]);
        c.freq_target[l].truncate(c.nl[l]);
        c.freq_sigma[l].truncate(c.nl[l]);
    }
    Ok(())
}
