// SPDX-License-Identifier: GPL-3.0-or-later
//! Namelist writing, validation, and single-key accessors corresponding to
//! `star/private/star_job_ctrls_io.f90` (MESA `26.4.1`).
//!
//! Covers the five `&star_job` IO routines:
//! - [`check_star_job_controls`] (`star_job_ctrls_io.f90:1134-1158`)
//! - [`set_star_job_controls_for_writing`] (`star_job_ctrls_io.f90:1161-1664`)
//! - [`do_write_star_job`] (`star_job_ctrls_io.f90:1667-1690`)
//! - [`get_star_job`] (`star_job_ctrls_io.f90:1693-1736`)
//! - [`set_star_job`] (`star_job_ctrls_io.f90:1738-1760`)
//!
//! This module is unwired in this PR so existing inlist paths,
//! [`StarJobControls`], and `.defaults` parity invariants stay untouched.
//! Fields not yet carried by [`StarJobControls`] or [`Rsp2Controls`] live in
//! [`StarJobUnwiredState`], initialized to MESA `26.4.1` defaults.

use std::io::Write;
use std::path::Path;

use spyres_schema::{parse_namelist_text, ControlValue, NamelistAssignment};

use crate::controls::{StarError, StarJobControls};
use crate::rsp::config::Rsp2Controls;

#[inline]
pub(super) fn format_fortran_logical(val: bool) -> &'static str {
    if val {
        "T"
    } else {
        "F"
    }
}

#[inline]
pub(super) fn format_fortran_real(val: f64) -> String {
    if val.is_nan() {
        return String::from("NaN");
    }
    if val.is_infinite() {
        return if val.is_sign_positive() {
            String::from("Infinity")
        } else {
            String::from("-Infinity")
        };
    }
    if val == 0.0 {
        return if val.is_sign_negative() {
            String::from("-0.0")
        } else {
            String::from("0.0")
        };
    }
    let s = val.to_string();
    if s.contains(['.', 'e', 'E']) {
        s
    } else {
        format!("{s}.0")
    }
}

#[inline]
pub(super) fn format_fortran_str(val: &str) -> String {
    let escaped = val.replace('"', "\"\"");
    format!("\"{escaped}\"")
}

#[inline]
pub(super) fn push_scalar_kv(out: &mut String, upper_key: &str, val: &str) {
    out.push(' ');
    out.push_str(upper_key);
    out.push('=');
    out.push_str(val);
    out.push_str(",\n");
}

pub(super) fn push_array_kv<T>(
    out: &mut String,
    upper_key: &str,
    items: &[T],
    fmt: impl Fn(&T) -> String,
) {
    out.push(' ');
    out.push_str(upper_key);
    out.push('=');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&fmt(item));
    }
    out.push_str(",\n");
}

/// Scans serialized namelist output line-by-line matching upstream
/// `get_star_job` / `get_control` (`star_job_ctrls_io.f90:1716-1732`,
/// `ctrls_io.f90:4228-4244`).
///
/// Reproduces upstream's `character(len=512)` line clamp, substring
/// search `index(trim(str), trim(StrUpCase(name)) // '=')`, comma/quote
/// stripping, and missing-key error check.
pub(super) fn scan_namelist_control(
    namelist_text: &str,
    name: &str,
) -> Result<String, StarError> {
    let upper_name = format!("{}=", name.trim_end().to_ascii_uppercase());
    let mut val = String::new();
    let mut found = false;
    for raw_line in namelist_text.lines() {
        let mut end = raw_line.len().min(512);
        while end > 0 && !raw_line.is_char_boundary(end) {
            end -= 1;
        }
        let trimmed = raw_line[..end].trim_end();
        if let Some(ind) = trimmed.find(&upper_name) {
            let start = ind + upper_name.len();
            let stop = trimmed.len().saturating_sub(1);
            if start <= stop {
                val = trimmed[start..stop].replace('"', " ");
            }
            found = true;
            break;
        }
    }
    if val.trim_end().is_empty() && !found {
        return Err(StarError::InvalidInput(format!(
            "control {name:?} not found in serialized namelist"
        )));
    }
    Ok(val)
}

pub(super) fn parse_single_namelist_input(
    section: &str,
    name: &str,
    val: &str,
) -> Result<Vec<NamelistAssignment>, StarError> {
    let tmp = format!("&{section} {}={} /", name.trim_end(), val.trim_end());
    let blocks = parse_namelist_text(&tmp)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    let [block] = blocks.as_slice() else {
        return Err(StarError::InvalidInput(format!(
            "expected single &{section} namelist block for {name:?}"
        )));
    };
    if block.assignments.is_empty() {
        return Err(StarError::InvalidInput(format!(
            "no assignments parsed for &{section}::{name}"
        )));
    }
    Ok(block.assignments.clone())
}

pub(super) fn reject_scalar_subscript(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<(), StarError> {
    if let Some(ref sub) = assign.subscript {
        return Err(StarError::InvalidInput(format!(
            "scalar control '&{section}::{}' cannot be indexed ({sub})",
            assign.name
        )));
    }
    Ok(())
}

pub(super) fn resolve_array_index(
    sub: Option<&str>,
    section: &str,
    key: &str,
    bound: usize,
) -> Result<usize, StarError> {
    let idx = if let Some(s) = sub {
        s.trim().parse::<usize>().map_err(|_| {
            StarError::InvalidInput(format!(
                "invalid subscript '({s})' for '&{section}::{key}'"
            ))
        })?
    } else {
        1
    };
    if idx == 0 || idx > bound {
        return Err(StarError::InvalidInput(format!(
            "subscript '({idx})' out of 1-based bounds (1..={bound}) for '&{section}::{key}'"
        )));
    }
    Ok(idx - 1)
}

pub(super) fn assign_expect_bool(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<bool, StarError> {
    match &assign.value {
        ControlValue::Logical(b) => Ok(*b),
        other => Err(StarError::InvalidInput(format!(
            "expected logical for '&{section}::{}', found {other:?}",
            assign.name
        ))),
    }
}

pub(super) fn assign_expect_i64(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<i64, StarError> {
    match &assign.value {
        ControlValue::Integer(i) => Ok(*i),
        other => Err(StarError::InvalidInput(format!(
            "expected integer for '&{section}::{}', found {other:?}",
            assign.name
        ))),
    }
}

pub(super) fn assign_expect_isize(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<isize, StarError> {
    let v = assign_expect_i64(assign, section)?;
    isize::try_from(v).map_err(|_| {
        StarError::InvalidInput(format!(
            "integer overflow for '&{section}::{}': {v}",
            assign.name
        ))
    })
}

pub(super) fn assign_expect_usize(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<usize, StarError> {
    let v = assign_expect_i64(assign, section)?;
    usize::try_from(v).map_err(|_| {
        StarError::InvalidInput(format!(
            "expected non-negative integer for '&{section}::{}', got {v}",
            assign.name
        ))
    })
}

pub(super) fn assign_expect_i32(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<i32, StarError> {
    let v = assign_expect_i64(assign, section)?;
    i32::try_from(v).map_err(|_| {
        StarError::InvalidInput(format!(
            "32-bit integer overflow for '&{section}::{}': {v}",
            assign.name
        ))
    })
}

pub(super) fn assign_expect_f64(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<f64, StarError> {
    match &assign.value {
        ControlValue::Float(f) if f.is_finite() => Ok(*f),
        ControlValue::Float(f) => Err(StarError::InvalidInput(format!(
            "non-finite float {f} for '&{section}::{}'",
            assign.name
        ))),
        ControlValue::Integer(i) => Ok(*i as f64),
        other => Err(StarError::InvalidInput(format!(
            "expected real for '&{section}::{}', found {other:?}",
            assign.name
        ))),
    }
}

pub(super) fn assign_expect_str(
    assign: &NamelistAssignment,
    section: &str,
) -> Result<String, StarError> {
    match &assign.value {
        ControlValue::String(s) => Ok(s.clone()),
        other => Err(StarError::InvalidInput(format!(
            "expected string for '&{section}::{}', found {other:?}",
            assign.name
        ))),
    }
}

pub(super) fn vec_set_slot<T: Clone>(
    vec: &mut Vec<T>,
    idx: usize,
    val: T,
    default_slot: impl Fn(usize) -> T,
) {
    while vec.len() <= idx {
        let slot = vec.len();
        vec.push(default_slot(slot));
    }
    vec[idx] = val;
}

pub(super) fn copy_vec_padded<T: Clone>(
    src: &[T],
    dst: &mut Vec<T>,
    len: usize,
    default_slot: impl Fn(usize) -> T,
) {
    if dst.len() != len {
        dst.resize_with(len, || default_slot(0));
    }
    let copy_len = src.len().min(len);
    dst[..copy_len].clone_from_slice(&src[..copy_len]);
    for (i, slot) in dst.iter_mut().enumerate().skip(copy_len) {
        *slot = default_slot(i);
    }
}

/// Unwired `&star_job` state fields from `star_job_controls.inc` and
/// `star/private/star_job_ctrls_io.f90` not yet carried by
/// [`StarJobControls`] or [`Rsp2Controls`].
#[derive(Debug, Clone, PartialEq)]
pub struct StarJobUnwiredState {
    /// MESA `&star_job` field `eosDT_cache_dir` (`star_job_controls.inc:5`).
    pub eosdt_cache_dir: String,
    /// MESA `&star_job` field `ionization_cache_dir` (`star_job_controls.inc:5`).
    pub ionization_cache_dir: String,
    /// MESA `&star_job` field `kap_cache_dir` (`star_job_controls.inc:5`).
    pub kap_cache_dir: String,
    /// MESA `&star_job` field `rates_cache_dir` (`star_job_controls.inc:5`).
    pub rates_cache_dir: String,
    /// MESA `&star_job` field `pause_before_terminate` (`star_job_controls.inc:11`).
    pub pause_before_terminate: bool,
    /// MESA `&star_job` field `show_log_description_at_start` (`star_job_controls.inc:15`).
    pub show_log_description_at_start: bool,
    /// MESA `&star_job` field `list_net_reactions` (`star_job_controls.inc:15`).
    pub list_net_reactions: bool,
    /// MESA `&star_job` field `show_net_reactions_info` (`star_job_controls.inc:16`).
    pub show_net_reactions_info: bool,
    /// MESA `&star_job` field `show_net_species_info` (`star_job_controls.inc:16`).
    pub show_net_species_info: bool,
    /// MESA `&star_job` field `first_model_for_timing` (`star_job_controls.inc:18`).
    pub first_model_for_timing: i64,
    /// MESA `&star_job` field `steps_before_start_timing` (`star_job_controls.inc:18`).
    pub steps_before_start_timing: i64,
    /// MESA `&star_job` field `show_eqns_and_vars_names` (`star_job_controls.inc:20`).
    pub show_eqns_and_vars_names: bool,
    /// MESA `&star_job` field `disable_pgstar_during_relax_flag` (`star_job_controls.inc:22`).
    pub disable_pgstar_during_relax_flag: bool,
    /// MESA `&star_job` field `clear_initial_pgstar_history` (`star_job_controls.inc:22`).
    pub clear_initial_pgstar_history: bool,
    /// MESA `&star_job` field `clear_pgstar_history` (`star_job_controls.inc:22`).
    pub clear_pgstar_history: bool,
    /// MESA `&star_job` field `save_pgstar_files_when_terminate` (`star_job_controls.inc:22`).
    pub save_pgstar_files_when_terminate: bool,
    /// MESA `&star_job` field `load_saved_photo` (`star_job_controls.inc:16`).
    pub load_saved_photo: bool,
    /// MESA `&star_job` field `saved_photo_name` (`star_job_controls.inc:17`).
    pub saved_photo_name: String,
    /// MESA `&star_job` field `show_retry_counts_when_terminate` (`star_job_controls.inc:30`).
    pub show_retry_counts_when_terminate: bool,
    /// MESA `&star_job` field `show_timestep_limit_counts_when_terminate` (`star_job_controls.inc:30`).
    pub show_timestep_limit_counts_when_terminate: bool,
    /// MESA `&star_job` field `save_star_job_namelist` (`star_job_controls.inc:51`).
    pub save_star_job_namelist: bool,
    /// MESA `&star_job` field `star_job_namelist_name` (`star_data/private/star_job_controls.inc:52`).
    pub star_job_namelist_name: String,
    /// MESA `&star_job` field `echo_at_start` (`star_job_controls.inc:54`).
    pub echo_at_start: String,
    /// MESA `&star_job` field `echo_at_end` (`star_job_controls.inc:54`).
    pub echo_at_end: String,
    /// MESA `&star_job` field `create_merger_model` (`star_job_controls.inc:23`).
    pub create_merger_model: bool,
    /// MESA `&star_job` field `saved_model_for_merger_1` (`star_job_controls.inc:24`).
    pub saved_model_for_merger_1: String,
    /// MESA `&star_job` field `saved_model_for_merger_2` (`star_job_controls.inc:25`).
    pub saved_model_for_merger_2: String,
    /// MESA `&star_job` field `set_max_dt_to_frac_lifetime` (`star_job_controls.inc:59`).
    pub set_max_dt_to_frac_lifetime: bool,
    /// MESA `&star_job` field `max_frac_of_lifetime_per_step` (`star_job_controls.inc:60`).
    pub max_frac_of_lifetime_per_step: f64,
    /// MESA `&star_job` field `relax_initial_R_center` (`star_job_controls.inc:78`).
    pub relax_initial_r_center: bool,
    /// MESA `&star_job` field `dlgR_per_step` (`star_job_controls.inc:80`).
    pub dlgr_per_step: f64,
    /// MESA `&star_job` field `relax_R_center_dt` (`star_job_controls.inc:80`).
    pub relax_r_center_dt: f64,
    /// MESA `&star_job` field `relax_v_center` (`star_job_controls.inc:85`).
    pub relax_v_center: bool,
    /// MESA `&star_job` field `relax_initial_v_center` (`star_job_controls.inc:85`).
    pub relax_initial_v_center: bool,
    /// MESA `&star_job` field `dv_per_step` (`star_job_controls.inc:87`).
    pub dv_per_step: f64,
    /// MESA `&star_job` field `relax_v_center_dt` (`star_job_controls.inc:87`).
    pub relax_v_center_dt: f64,
    /// MESA `&star_job` field `zero_alpha_RTI` (`star_job_controls.inc:82`).
    pub zero_alpha_rti: bool,
    /// MESA `&star_job` field `zero_initial_alpha_RTI` (`star_job_controls.inc:82`).
    pub zero_initial_alpha_rti: bool,
    /// MESA `&star_job` field `relax_initial_L_center` (`star_job_controls.inc:90`).
    pub relax_initial_l_center: bool,
    /// MESA `&star_job` field `dlgL_per_step` (`star_job_controls.inc:92`).
    pub dlgl_per_step: f64,
    /// MESA `&star_job` field `relax_L_center_dt` (`star_job_controls.inc:92`).
    pub relax_l_center_dt: f64,
    /// MESA `&star_job` field `remove_center_at_cell_k` (`star_job_controls.inc:94`).
    pub remove_center_at_cell_k: i64,
    /// MESA `&star_job` field `remove_center_by_temperature` (`star_job_controls.inc:95`).
    pub remove_center_by_temperature: f64,
    /// MESA `&star_job` field `remove_center_by_mass_fraction_q` (`star_job_controls.inc:96`).
    pub remove_center_by_mass_fraction_q: f64,
    /// MESA `&star_job` field `remove_center_by_delta_mass_gm` (`star_job_controls.inc:97`).
    pub remove_center_by_delta_mass_gm: f64,
    /// MESA `&star_job` field `remove_center_by_delta_mass_Msun` (`star_job_controls.inc:98`).
    pub remove_center_by_delta_mass_msun: f64,
    /// MESA `&star_job` field `remove_center_by_mass_gm` (`star_job_controls.inc:99`).
    pub remove_center_by_mass_gm: f64,
    /// MESA `&star_job` field `remove_center_by_mass_Msun` (`star_job_controls.inc:100`).
    pub remove_center_by_mass_msun: f64,
    /// MESA `&star_job` field `remove_center_by_radius_cm` (`star_job_controls.inc:101`).
    pub remove_center_by_radius_cm: f64,
    /// MESA `&star_job` field `remove_center_by_radius_Rsun` (`star_job_controls.inc:102`).
    pub remove_center_by_radius_rsun: f64,
    /// MESA `&star_job` field `remove_center_by_he4` (`star_job_controls.inc:103`).
    pub remove_center_by_he4: f64,
    /// MESA `&star_job` field `remove_center_by_c12_o16` (`star_job_controls.inc:104`).
    pub remove_center_by_c12_o16: f64,
    /// MESA `&star_job` field `remove_center_by_si28` (`star_job_controls.inc:105`).
    pub remove_center_by_si28: f64,
    /// MESA `&star_job` field `remove_center_to_reduce_co56_ni56` (`star_job_controls.inc:106`).
    pub remove_center_to_reduce_co56_ni56: f64,
    /// MESA `&star_job` field `remove_center_by_ye` (`star_job_controls.inc:107`).
    pub remove_center_by_ye: f64,
    /// MESA `&star_job` field `remove_center_by_infall_kms` (`star_job_controls.inc:109`).
    pub remove_center_by_infall_kms: f64,
    /// MESA `&star_job` field `remove_center_at_inner_max_abs_v` (`star_job_controls.inc:111`).
    pub remove_center_at_inner_max_abs_v: bool,
    /// MESA `&star_job` field `remove_fe_core` (`star_job_controls.inc:111`).
    pub remove_fe_core: bool,
    /// MESA `&star_job` field `limit_center_logP_at_each_step` (`star_job_controls.inc:116`).
    pub limit_center_logp_at_each_step: f64,
    /// MESA `&star_job` field `remove_center_logRho_limit` (`star_job_controls.inc:110`).
    pub remove_center_logrho_limit: f64,
    /// MESA `&star_job` field `remove_initial_center_at_cell_k` (`star_job_controls.inc:94`).
    pub remove_initial_center_at_cell_k: i64,
    /// MESA `&star_job` field `remove_initial_center_by_mass_fraction_q` (`star_job_controls.inc:96`).
    pub remove_initial_center_by_mass_fraction_q: f64,
    /// MESA `&star_job` field `remove_initial_center_by_delta_mass_gm` (`star_job_controls.inc:97`).
    pub remove_initial_center_by_delta_mass_gm: f64,
    /// MESA `&star_job` field `remove_initial_center_by_delta_mass_Msun` (`star_job_controls.inc:98`).
    pub remove_initial_center_by_delta_mass_msun: f64,
    /// MESA `&star_job` field `remove_initial_center_by_mass_gm` (`star_job_controls.inc:99`).
    pub remove_initial_center_by_mass_gm: f64,
    /// MESA `&star_job` field `remove_initial_center_by_mass_Msun` (`star_job_controls.inc:100`).
    pub remove_initial_center_by_mass_msun: f64,
    /// MESA `&star_job` field `remove_initial_center_by_radius_cm` (`star_job_controls.inc:101`).
    pub remove_initial_center_by_radius_cm: f64,
    /// MESA `&star_job` field `remove_initial_center_by_radius_Rsun` (`star_job_controls.inc:102`).
    pub remove_initial_center_by_radius_rsun: f64,
    /// MESA `&star_job` field `remove_initial_center_by_he4` (`star_job_controls.inc:103`).
    pub remove_initial_center_by_he4: f64,
    /// MESA `&star_job` field `remove_initial_center_by_c12_o16` (`star_job_controls.inc:104`).
    pub remove_initial_center_by_c12_o16: f64,
    /// MESA `&star_job` field `remove_initial_center_by_si28` (`star_job_controls.inc:105`).
    pub remove_initial_center_by_si28: f64,
    /// MESA `&star_job` field `remove_initial_center_to_reduce_co56_ni56` (`star_job_controls.inc:106`).
    pub remove_initial_center_to_reduce_co56_ni56: f64,
    /// MESA `&star_job` field `remove_initial_center_by_ye` (`star_job_controls.inc:107`).
    pub remove_initial_center_by_ye: f64,
    /// MESA `&star_job` field `remove_initial_center_by_infall_kms` (`star_job_controls.inc:109`).
    pub remove_initial_center_by_infall_kms: f64,
    /// MESA `&star_job` field `remove_initial_center_at_inner_max_abs_v` (`star_job_controls.inc:111`).
    pub remove_initial_center_at_inner_max_abs_v: bool,
    /// MESA `&star_job` field `remove_initial_fe_core` (`star_job_controls.inc:111`).
    pub remove_initial_fe_core: bool,
    /// MESA `&star_job` field `zero_initial_inner_v_by_mass_Msun` (`star_job_controls.inc:134`).
    pub zero_initial_inner_v_by_mass_msun: f64,
    /// MESA `&star_job` field `zero_inner_v_by_mass_Msun` (`star_job_controls.inc:134`).
    pub zero_inner_v_by_mass_msun: f64,
    /// MESA `&star_job` field `remove_surface_at_cell_k` (`star_job_controls.inc:120`).
    pub remove_surface_at_cell_k: i64,
    /// MESA `&star_job` field `remove_surface_at_he_core_boundary` (`star_job_controls.inc:121`).
    pub remove_surface_at_he_core_boundary: f64,
    /// MESA `&star_job` field `remove_surface_by_optical_depth` (`star_job_controls.inc:122`).
    pub remove_surface_by_optical_depth: f64,
    /// MESA `&star_job` field `remove_surface_by_density` (`star_job_controls.inc:123`).
    pub remove_surface_by_density: f64,
    /// MESA `&star_job` field `remove_surface_by_pressure` (`star_job_controls.inc:124`).
    pub remove_surface_by_pressure: f64,
    /// MESA `&star_job` field `remove_surface_by_mass_fraction_q` (`star_job_controls.inc:125`).
    pub remove_surface_by_mass_fraction_q: f64,
    /// MESA `&star_job` field `remove_surface_by_mass_gm` (`star_job_controls.inc:126`).
    pub remove_surface_by_mass_gm: f64,
    /// MESA `&star_job` field `remove_surface_by_radius_cm` (`star_job_controls.inc:127`).
    pub remove_surface_by_radius_cm: f64,
    /// MESA `&star_job` field `remove_surface_by_mass_Msun` (`star_job_controls.inc:128`).
    pub remove_surface_by_mass_msun: f64,
    /// MESA `&star_job` field `remove_surface_by_radius_Rsun` (`star_job_controls.inc:129`).
    pub remove_surface_by_radius_rsun: f64,
    /// MESA `&star_job` field `remove_surface_by_v_surf_km_s` (`star_job_controls.inc:130`).
    pub remove_surface_by_v_surf_km_s: f64,
    /// MESA `&star_job` field `remove_surface_by_v_surf_div_cs` (`star_job_controls.inc:132`).
    pub remove_surface_by_v_surf_div_cs: f64,
    /// MESA `&star_job` field `remove_surface_by_v_surf_div_v_escape` (`star_job_controls.inc:131`).
    pub remove_surface_by_v_surf_div_v_escape: f64,
    /// MESA `&star_job` field `min_q_for_remove_surface_by_v_surf_div_v_escape` (`star_job_controls.inc:117`).
    pub min_q_for_remove_surface_by_v_surf_div_v_escape: f64,
    /// MESA `&star_job` field `max_q_for_remove_surface_by_v_surf_div_v_escape` (`star_job_controls.inc:117`).
    pub max_q_for_remove_surface_by_v_surf_div_v_escape: f64,
    /// MESA `&star_job` field `remove_initial_surface_at_cell_k` (`star_job_controls.inc:120`).
    pub remove_initial_surface_at_cell_k: i64,
    /// MESA `&star_job` field `remove_initial_surface_at_he_core_boundary` (`star_job_controls.inc:121`).
    pub remove_initial_surface_at_he_core_boundary: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_optical_depth` (`star_job_controls.inc:122`).
    pub remove_initial_surface_by_optical_depth: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_density` (`star_job_controls.inc:123`).
    pub remove_initial_surface_by_density: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_pressure` (`star_job_controls.inc:124`).
    pub remove_initial_surface_by_pressure: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_mass_fraction_q` (`star_job_controls.inc:125`).
    pub remove_initial_surface_by_mass_fraction_q: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_mass_gm` (`star_job_controls.inc:126`).
    pub remove_initial_surface_by_mass_gm: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_radius_cm` (`star_job_controls.inc:127`).
    pub remove_initial_surface_by_radius_cm: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_mass_Msun` (`star_job_controls.inc:128`).
    pub remove_initial_surface_by_mass_msun: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_radius_Rsun` (`star_job_controls.inc:129`).
    pub remove_initial_surface_by_radius_rsun: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_v_surf_km_s` (`star_job_controls.inc:130`).
    pub remove_initial_surface_by_v_surf_km_s: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_v_surf_div_cs` (`star_job_controls.inc:132`).
    pub remove_initial_surface_by_v_surf_div_cs: f64,
    /// MESA `&star_job` field `remove_initial_surface_by_v_surf_div_v_escape` (`star_job_controls.inc:131`).
    pub remove_initial_surface_by_v_surf_div_v_escape: f64,
    /// MESA `&star_job` field `report_mass_not_fe56` (`star_job_controls.inc:137`).
    pub report_mass_not_fe56: bool,
    /// MESA `&star_job` field `relax_dxdt_nuc_factor` (`star_job_controls.inc:139`).
    pub relax_dxdt_nuc_factor: bool,
    /// MESA `&star_job` field `relax_initial_dxdt_nuc_factor` (`star_job_controls.inc:139`).
    pub relax_initial_dxdt_nuc_factor: bool,
    /// MESA `&star_job` field `new_dxdt_nuc_factor` (`star_job_controls.inc:140`).
    pub new_dxdt_nuc_factor: f64,
    /// MESA `&star_job` field `dxdt_nuc_factor_multiplier` (`star_job_controls.inc:141`).
    pub dxdt_nuc_factor_multiplier: f64,
    /// MESA `&star_job` field `relax_eps_nuc_factor` (`star_job_controls.inc:143`).
    pub relax_eps_nuc_factor: bool,
    /// MESA `&star_job` field `relax_initial_eps_nuc_factor` (`star_job_controls.inc:143`).
    pub relax_initial_eps_nuc_factor: bool,
    /// MESA `&star_job` field `new_eps_nuc_factor` (`star_job_controls.inc:144`).
    pub new_eps_nuc_factor: f64,
    /// MESA `&star_job` field `eps_nuc_factor_multiplier` (`star_job_controls.inc:145`).
    pub eps_nuc_factor_multiplier: f64,
    /// MESA `&star_job` field `relax_opacity_max` (`star_job_controls.inc:147`).
    pub relax_opacity_max: bool,
    /// MESA `&star_job` field `relax_initial_opacity_max` (`star_job_controls.inc:147`).
    pub relax_initial_opacity_max: bool,
    /// MESA `&star_job` field `new_opacity_max` (`star_job_controls.inc:148`).
    pub new_opacity_max: f64,
    /// MESA `&star_job` field `opacity_max_multiplier` (`star_job_controls.inc:149`).
    pub opacity_max_multiplier: f64,
    /// MESA `&star_job` field `relax_max_surf_dq` (`star_job_controls.inc:151`).
    pub relax_max_surf_dq: bool,
    /// MESA `&star_job` field `relax_initial_max_surf_dq` (`star_job_controls.inc:151`).
    pub relax_initial_max_surf_dq: bool,
    /// MESA `&star_job` field `new_max_surf_dq` (`star_job_controls.inc:152`).
    pub new_max_surf_dq: f64,
    /// MESA `&star_job` field `max_surf_dq_multiplier` (`star_job_controls.inc:153`).
    pub max_surf_dq_multiplier: f64,
    /// MESA `&star_job` field `relax_to_this_opacity_factor` (`star_job_controls.inc:156`).
    pub relax_to_this_opacity_factor: f64,
    /// MESA `&star_job` field `d_opacity_factor` (`star_job_controls.inc:156`).
    pub d_opacity_factor: f64,
    /// MESA `&star_job` field `relax_opacity_factor` (`star_job_controls.inc:155`).
    pub relax_opacity_factor: bool,
    /// MESA `&star_job` field `relax_initial_opacity_factor` (`star_job_controls.inc:155`).
    pub relax_initial_opacity_factor: bool,
    /// MESA `&star_job` field `relax_Tsurf_factor` (`star_job_controls.inc:168`).
    pub relax_tsurf_factor: bool,
    /// MESA `&star_job` field `relax_initial_Tsurf_factor` (`star_job_controls.inc:168`).
    pub relax_initial_tsurf_factor: bool,
    /// MESA `&star_job` field `set_Tsurf_factor` (`star_job_controls.inc:169`).
    pub set_tsurf_factor: bool,
    /// MESA `&star_job` field `set_initial_Tsurf_factor` (`star_job_controls.inc:169`).
    pub set_initial_tsurf_factor: bool,
    /// MESA `&star_job` field `relax_to_this_Tsurf_factor` (`star_job_controls.inc:170`).
    pub relax_to_this_tsurf_factor: f64,
    /// MESA `&star_job` field `set_to_this_Tsurf_factor` (`star_job_controls.inc:170`).
    pub set_to_this_tsurf_factor: f64,
    /// MESA `&star_job` field `dlogTsurf_factor` (`star_job_controls.inc:171`).
    pub dlogtsurf_factor: f64,
    /// MESA `&star_job` field `relax_mass_change` (`star_job_controls.inc:179`).
    pub relax_mass_change: bool,
    /// MESA `&star_job` field `relax_initial_mass_change` (`star_job_controls.inc:179`).
    pub relax_initial_mass_change: bool,
    /// MESA `&star_job` field `relax_mass_change_min_steps` (`star_job_controls.inc:180`).
    pub relax_mass_change_min_steps: i64,
    /// MESA `&star_job` field `relax_mass_change_max_yrs_dt` (`star_job_controls.inc:181`).
    pub relax_mass_change_max_yrs_dt: f64,
    /// MESA `&star_job` field `relax_mass_change_init_mdot` (`star_job_controls.inc:181`).
    pub relax_mass_change_init_mdot: f64,
    /// MESA `&star_job` field `relax_mass_change_final_mdot` (`star_job_controls.inc:181`).
    pub relax_mass_change_final_mdot: f64,
    /// MESA `&star_job` field `change_RTI_flag` (`star_job_controls.inc:184`).
    pub change_rti_flag: bool,
    /// MESA `&star_job` field `change_initial_RSP_flag` (`star_job_controls.inc:186`).
    pub change_initial_rsp_flag: bool,
    /// MESA `&star_job` field `change_initial_RSP2_flag` (`star_job_controls.inc:1`).
    pub change_initial_rsp2_flag: bool,
    /// MESA `&star_job` field `change_j_rot_flag` (`star_job_controls.inc:8`).
    pub change_j_rot_flag: bool,
    /// MESA `&star_job` field `change_initial_j_rot_flag` (`star_job_controls.inc:8`).
    pub change_initial_j_rot_flag: bool,
    /// MESA `&star_job` field `new_j_rot_flag` (`star_job_controls.inc:8`).
    pub new_j_rot_flag: bool,
    /// MESA `&star_job` field `change_initial_v_flag` (`star_job_controls.inc:187`).
    pub change_initial_v_flag: bool,
    /// MESA `&star_job` field `change_initial_D_omega_flag` (`star_job_controls.inc:188`).
    pub change_initial_d_omega_flag: bool,
    /// MESA `&star_job` field `change_initial_am_nu_rot_flag` (`star_job_controls.inc:189`).
    pub change_initial_am_nu_rot_flag: bool,
    /// MESA `&star_job` field `change_initial_u_flag` (`star_job_controls.inc:192`).
    pub change_initial_u_flag: bool,
    /// MESA `&star_job` field `change_reconstruction_flag` (`star_job_controls.inc:193`).
    pub change_reconstruction_flag: bool,
    /// MESA `&star_job` field `change_initial_reconstruction_flag` (`star_job_controls.inc:193`).
    pub change_initial_reconstruction_flag: bool,
    /// MESA `&star_job` field `new_reconstruction_flag` (`star_job_controls.inc:193`).
    pub new_reconstruction_flag: bool,
    /// MESA `&star_job` field `center_ye_limit_for_v_flag` (`star_job_controls.inc:191`).
    pub center_ye_limit_for_v_flag: f64,
    /// MESA `&star_job` field `change_initial_rotation_flag` (`star_job_controls.inc:196`).
    pub change_initial_rotation_flag: bool,
    /// MESA `&star_job` field `use_w_div_wc_flag_with_rotation` (`star_job_controls.inc:5`).
    pub use_w_div_wc_flag_with_rotation: bool,
    /// MESA `&star_job` field `use_j_rot_flag_with_rotation` (`star_job_controls.inc:5`).
    pub use_j_rot_flag_with_rotation: bool,
    /// MESA `&star_job` field `relax_angular_momentum_filename` (`star_job_controls.inc:255`).
    pub relax_angular_momentum_filename: String,
    /// MESA `&star_job` field `report_cell_for_xm` (`star_job_controls.inc:242`).
    pub report_cell_for_xm: f64,
    /// MESA `&star_job` field `set_to_xa_for_accretion` (`star_job_controls.inc:243`).
    pub set_to_xa_for_accretion: bool,
    /// MESA `&star_job` field `set_initial_to_xa_for_accretion` (`star_job_controls.inc:243`).
    pub set_initial_to_xa_for_accretion: bool,
    /// MESA `&star_job` field `set_nzlo` (`star_job_controls.inc:244`).
    pub set_nzlo: i64,
    /// MESA `&star_job` field `set_nzhi` (`star_job_controls.inc:244`).
    pub set_nzhi: i64,
    /// MESA `&star_job` field `stop_if_this_file_exists` (`star_job_controls.inc:271`).
    pub stop_if_this_file_exists: String,
    /// MESA `&star_job` field `change_initial_net` (`star_job_controls.inc:291`).
    pub change_initial_net: bool,
    /// MESA `&star_job` field `change_small_net` (`star_job_controls.inc:292`).
    pub change_small_net: bool,
    /// MESA `&star_job` field `change_initial_small_net` (`star_job_controls.inc:292`).
    pub change_initial_small_net: bool,
    /// MESA `&star_job` field `new_small_net_name` (`star_job_controls.inc:294`).
    pub new_small_net_name: String,
    /// MESA `&star_job` field `set_uniform_xa_from_file` (`star_job_controls.inc:297`).
    pub set_uniform_xa_from_file: bool,
    /// MESA `&star_job` field `set_uniform_initial_xa_from_file` (`star_job_controls.inc:297`).
    pub set_uniform_initial_xa_from_file: bool,
    /// MESA `&star_job` field `file_for_uniform_xa` (`star_job_controls.inc:298`).
    pub file_for_uniform_xa: String,
    /// MESA `&star_job` field `mix_section` (`star_job_controls.inc:300`).
    pub mix_section: bool,
    /// MESA `&star_job` field `mix_initial_section` (`star_job_controls.inc:300`).
    pub mix_initial_section: bool,
    /// MESA `&star_job` field `mix_section_nzlo` (`star_job_controls.inc:301`).
    pub mix_section_nzlo: i64,
    /// MESA `&star_job` field `mix_section_nzhi` (`star_job_controls.inc:301`).
    pub mix_section_nzhi: i64,
    /// MESA `&star_job` field `T9_weaklib_full_off` (`star_job_controls.inc:304`).
    pub t9_weaklib_full_off: f64,
    /// MESA `&star_job` field `T9_weaklib_full_on` (`star_job_controls.inc:304`).
    pub t9_weaklib_full_on: f64,
    /// MESA `&star_job` field `weaklib_blend_hi_Z` (`star_job_controls.inc:303`).
    pub weaklib_blend_hi_z: i64,
    /// MESA `&star_job` field `T9_weaklib_full_off_hi_Z` (`star_job_controls.inc:304`).
    pub t9_weaklib_full_off_hi_z: f64,
    /// MESA `&star_job` field `T9_weaklib_full_on_hi_Z` (`star_job_controls.inc:304`).
    pub t9_weaklib_full_on_hi_z: f64,
    /// MESA `&star_job` field `mix_envelope_down_to_T` (`star_job_controls.inc:314`).
    pub mix_envelope_down_to_t: f64,
    /// MESA `&star_job` field `mix_initial_envelope_down_to_T` (`star_job_controls.inc:314`).
    pub mix_initial_envelope_down_to_t: f64,
    /// MESA `&star_job` field `profile_model_number` (`star_job_controls.inc:329`).
    pub profile_model_number: i64,
    /// MESA `&star_job` field `report_retries` (`star_job_controls.inc:331`).
    pub report_retries: bool,
    /// MESA `&star_job` field `net_reaction_filename` (`star_job_controls.inc:333`).
    pub net_reaction_filename: String,
    /// MESA `&star_job` field `jina_reaclib_filename` (`star_job_controls.inc:333`).
    pub jina_reaclib_filename: String,
    /// MESA `&star_job` field `jina_reaclib_min_T9` (`star_job_controls.inc:334`).
    pub jina_reaclib_min_t9: f64,
    /// MESA `&star_job` field `read_extra_star_job_inlist` (`star_job_controls.inc:338`).
    pub read_extra_star_job_inlist: Vec<bool>,
    /// MESA `&star_job` field `extra_star_job_inlist_name` (`star_job_controls.inc:339`).
    pub extra_star_job_inlist_name: Vec<String>,
    /// MESA `&star_job` field `set_abundance_nzlo` (`star_job_controls.inc:231`).
    pub set_abundance_nzlo: i64,
    /// MESA `&star_job` field `set_abundance_nzhi` (`star_job_controls.inc:231`).
    pub set_abundance_nzhi: i64,
    /// MESA `&star_job` field `set_abundance` (`star_job_controls.inc:228`).
    pub set_abundance: bool,
    /// MESA `&star_job` field `set_initial_abundance` (`star_job_controls.inc:228`).
    pub set_initial_abundance: bool,
    /// MESA `&star_job` field `chem_name` (`star_job_controls.inc:229`).
    pub chem_name: String,
    /// MESA `&star_job` field `new_frac` (`star_job_controls.inc:230`).
    pub new_frac: f64,
    /// MESA `&star_job` field `replace_element` (`star_job_controls.inc:233`).
    pub replace_element: bool,
    /// MESA `&star_job` field `replace_initial_element` (`star_job_controls.inc:233`).
    pub replace_initial_element: bool,
    /// MESA `&star_job` field `chem_name1` (`star_job_controls.inc:234`).
    pub chem_name1: String,
    /// MESA `&star_job` field `chem_name2` (`star_job_controls.inc:234`).
    pub chem_name2: String,
    /// MESA `&star_job` field `replace_element_nzlo` (`star_job_controls.inc:235`).
    pub replace_element_nzlo: i64,
    /// MESA `&star_job` field `replace_element_nzhi` (`star_job_controls.inc:235`).
    pub replace_element_nzhi: i64,
    /// MESA `&star_job` field `do_special_test` (`star_job_controls.inc:361`).
    pub do_special_test: bool,
    /// MESA `&star_job` field `save_pulse_data_for_model_number` (`star_job_controls.inc:341`).
    pub save_pulse_data_for_model_number: i64,
    /// MESA `&star_job` field `chem_isotopes_filename` (`star_job_controls.inc:345`).
    pub chem_isotopes_filename: String,
    /// MESA `&star_job` field `ionization_file_prefix` (`star_job_controls.inc:347`).
    pub ionization_file_prefix: String,
    /// MESA `&star_job` field `ionization_Z1_suffix` (`star_job_controls.inc:347`).
    pub ionization_z1_suffix: String,
    /// MESA `&star_job` field `extras_lipar` (`star_job_controls.inc:349`).
    pub extras_lipar: i64,
    /// MESA `&star_job` field `extras_lrpar` (`star_job_controls.inc:349`).
    pub extras_lrpar: i64,
    /// MESA `&star_job` field `extras_lcpar` (`star_job_controls.inc:349`).
    pub extras_lcpar: i64,
    /// MESA `&star_job` field `extras_llpar` (`star_job_controls.inc:349`).
    pub extras_llpar: i64,
    /// MESA `&star_job` field `extras_ipar` (`star_job_controls.inc:350`).
    pub extras_ipar: Vec<i64>,
    /// MESA `&star_job` field `extras_rpar` (`star_job_controls.inc:351`).
    pub extras_rpar: Vec<f64>,
    /// MESA `&star_job` field `extras_cpar` (`star_job_controls.inc:352`).
    pub extras_cpar: Vec<String>,
    /// MESA `&star_job` field `extras_lpar` (`star_job_controls.inc:353`).
    pub extras_lpar: Vec<bool>,
    /// MESA `&star_job` field `warn_run_star_extras` (`star_job_controls.inc:363`).
    pub warn_run_star_extras: bool,
    /// MESA `&star_job` field `report_garbage_collection` (`star_job_controls.inc:366`).
    pub report_garbage_collection: bool,
    /// MESA `&star_job` field `num_steps_for_garbage_collection` (`star_job_controls.inc:367`).
    pub num_steps_for_garbage_collection: i64,
}

impl Default for StarJobUnwiredState {
    fn default() -> Self {
        Self {
            eosdt_cache_dir: String::new(),
            ionization_cache_dir: String::new(),
            kap_cache_dir: String::new(),
            rates_cache_dir: String::new(),
            pause_before_terminate: false,
            show_log_description_at_start: true,
            list_net_reactions: false,
            show_net_reactions_info: false,
            show_net_species_info: false,
            first_model_for_timing: -1,
            steps_before_start_timing: -1,
            show_eqns_and_vars_names: false,
            disable_pgstar_during_relax_flag: true,
            clear_initial_pgstar_history: true,
            clear_pgstar_history: false,
            save_pgstar_files_when_terminate: false,
            load_saved_photo: false,
            saved_photo_name: String::from("undefined"),
            show_retry_counts_when_terminate: true,
            show_timestep_limit_counts_when_terminate: true,
            save_star_job_namelist: false,
            star_job_namelist_name: String::new(),
            echo_at_start: String::new(),
            echo_at_end: String::new(),
            create_merger_model: false,
            saved_model_for_merger_1: String::from("undefined"),
            saved_model_for_merger_2: String::from("undefined"),
            set_max_dt_to_frac_lifetime: false,
            max_frac_of_lifetime_per_step: -1.0,
            relax_initial_r_center: false,
            dlgr_per_step: 3e-3,
            relax_r_center_dt: 3.1558149984e1,
            relax_v_center: false,
            relax_initial_v_center: false,
            dv_per_step: 0.0,
            relax_v_center_dt: 0.0,
            zero_alpha_rti: false,
            zero_initial_alpha_rti: false,
            relax_initial_l_center: false,
            dlgl_per_step: 5e-2,
            relax_l_center_dt: 3.1558149984e1,
            remove_center_at_cell_k: 0,
            remove_center_by_temperature: 0.0,
            remove_center_by_mass_fraction_q: 0.0,
            remove_center_by_delta_mass_gm: 0.0,
            remove_center_by_delta_mass_msun: 0.0,
            remove_center_by_mass_gm: 0.0,
            remove_center_by_mass_msun: 0.0,
            remove_center_by_radius_cm: 0.0,
            remove_center_by_radius_rsun: 0.0,
            remove_center_by_he4: 0.0,
            remove_center_by_c12_o16: 0.0,
            remove_center_by_si28: 0.0,
            remove_center_to_reduce_co56_ni56: 0.0,
            remove_center_by_ye: 0.0,
            remove_center_by_infall_kms: 0.0,
            remove_center_at_inner_max_abs_v: false,
            remove_fe_core: false,
            limit_center_logp_at_each_step: -1e99,
            remove_center_logrho_limit: -1e99,
            remove_initial_center_at_cell_k: 0,
            remove_initial_center_by_mass_fraction_q: 0.0,
            remove_initial_center_by_delta_mass_gm: 0.0,
            remove_initial_center_by_delta_mass_msun: 0.0,
            remove_initial_center_by_mass_gm: 0.0,
            remove_initial_center_by_mass_msun: 0.0,
            remove_initial_center_by_radius_cm: 0.0,
            remove_initial_center_by_radius_rsun: 0.0,
            remove_initial_center_by_he4: 0.0,
            remove_initial_center_by_c12_o16: 0.0,
            remove_initial_center_by_si28: 0.0,
            remove_initial_center_to_reduce_co56_ni56: 0.0,
            remove_initial_center_by_ye: 0.0,
            remove_initial_center_by_infall_kms: 0.0,
            remove_initial_center_at_inner_max_abs_v: false,
            remove_initial_fe_core: false,
            zero_initial_inner_v_by_mass_msun: 0.0,
            zero_inner_v_by_mass_msun: 0.0,
            remove_surface_at_cell_k: 0,
            remove_surface_at_he_core_boundary: 0.0,
            remove_surface_by_optical_depth: 0.0,
            remove_surface_by_density: 0.0,
            remove_surface_by_pressure: 0.0,
            remove_surface_by_mass_fraction_q: 0.0,
            remove_surface_by_mass_gm: 0.0,
            remove_surface_by_radius_cm: 0.0,
            remove_surface_by_mass_msun: 0.0,
            remove_surface_by_radius_rsun: 0.0,
            remove_surface_by_v_surf_km_s: 0.0,
            remove_surface_by_v_surf_div_cs: 0.0,
            remove_surface_by_v_surf_div_v_escape: 0.0,
            min_q_for_remove_surface_by_v_surf_div_v_escape: 0e0,
            max_q_for_remove_surface_by_v_surf_div_v_escape: 1e0,
            remove_initial_surface_at_cell_k: 0,
            remove_initial_surface_at_he_core_boundary: 0.0,
            remove_initial_surface_by_optical_depth: 0.0,
            remove_initial_surface_by_density: 0.0,
            remove_initial_surface_by_pressure: 0.0,
            remove_initial_surface_by_mass_fraction_q: 0.0,
            remove_initial_surface_by_mass_gm: 0.0,
            remove_initial_surface_by_radius_cm: 0.0,
            remove_initial_surface_by_mass_msun: 0.0,
            remove_initial_surface_by_radius_rsun: 0.0,
            remove_initial_surface_by_v_surf_km_s: 0.0,
            remove_initial_surface_by_v_surf_div_cs: 0.0,
            remove_initial_surface_by_v_surf_div_v_escape: 0.0,
            report_mass_not_fe56: false,
            relax_dxdt_nuc_factor: false,
            relax_initial_dxdt_nuc_factor: false,
            new_dxdt_nuc_factor: 0.0,
            dxdt_nuc_factor_multiplier: 0.0,
            relax_eps_nuc_factor: false,
            relax_initial_eps_nuc_factor: false,
            new_eps_nuc_factor: 0.0,
            eps_nuc_factor_multiplier: 0.0,
            relax_opacity_max: false,
            relax_initial_opacity_max: false,
            new_opacity_max: 0.0,
            opacity_max_multiplier: 0.0,
            relax_max_surf_dq: false,
            relax_initial_max_surf_dq: false,
            new_max_surf_dq: 0.0,
            max_surf_dq_multiplier: 0.0,
            relax_to_this_opacity_factor: -1.0,
            d_opacity_factor: 0.1e0,
            relax_opacity_factor: false,
            relax_initial_opacity_factor: false,
            relax_tsurf_factor: false,
            relax_initial_tsurf_factor: false,
            set_tsurf_factor: false,
            set_initial_tsurf_factor: false,
            relax_to_this_tsurf_factor: -1.0,
            set_to_this_tsurf_factor: -1.0,
            dlogtsurf_factor: 0.1e0,
            relax_mass_change: false,
            relax_initial_mass_change: false,
            relax_mass_change_min_steps: 10,
            relax_mass_change_max_yrs_dt: 10.0,
            relax_mass_change_init_mdot: 0.0,
            relax_mass_change_final_mdot: 0.0,
            change_rti_flag: false,
            change_initial_rsp_flag: false,
            change_initial_rsp2_flag: false,
            change_j_rot_flag: false,
            change_initial_j_rot_flag: false,
            new_j_rot_flag: false,
            change_initial_v_flag: false,
            change_initial_d_omega_flag: false,
            change_initial_am_nu_rot_flag: false,
            change_initial_u_flag: false,
            change_reconstruction_flag: false,
            change_initial_reconstruction_flag: false,
            new_reconstruction_flag: false,
            center_ye_limit_for_v_flag: 0.45e0,
            change_initial_rotation_flag: false,
            use_w_div_wc_flag_with_rotation: false,
            use_j_rot_flag_with_rotation: false,
            relax_angular_momentum_filename: String::new(),
            report_cell_for_xm: -1.0,
            set_to_xa_for_accretion: false,
            set_initial_to_xa_for_accretion: false,
            set_nzlo: -1,
            set_nzhi: -1,
            stop_if_this_file_exists: String::from("stop_if_this_file_exists"),
            change_initial_net: false,
            change_small_net: false,
            change_initial_small_net: false,
            new_small_net_name: String::new(),
            set_uniform_xa_from_file: false,
            set_uniform_initial_xa_from_file: false,
            file_for_uniform_xa: String::new(),
            mix_section: false,
            mix_initial_section: false,
            mix_section_nzlo: -1,
            mix_section_nzhi: -1,
            t9_weaklib_full_off: 0.01e0,
            t9_weaklib_full_on: 0.02e0,
            weaklib_blend_hi_z: 26,
            t9_weaklib_full_off_hi_z: 0.063e0,
            t9_weaklib_full_on_hi_z: 0.073e0,
            mix_envelope_down_to_t: 0.0,
            mix_initial_envelope_down_to_t: 0.0,
            profile_model_number: -1111,
            report_retries: false,
            net_reaction_filename: String::from("reactions.list"),
            jina_reaclib_filename: String::new(),
            jina_reaclib_min_t9: -1.0,
            read_extra_star_job_inlist: vec![false; 5],
            extra_star_job_inlist_name: vec![String::from("undefined"); 5],
            set_abundance_nzlo: -1,
            set_abundance_nzhi: -1,
            set_abundance: false,
            set_initial_abundance: false,
            chem_name: String::from("he3"),
            new_frac: 0.0,
            replace_element: false,
            replace_initial_element: false,
            chem_name1: String::from("he3"),
            chem_name2: String::from("he4"),
            replace_element_nzlo: -1,
            replace_element_nzhi: -1,
            do_special_test: false,
            save_pulse_data_for_model_number: -111,
            chem_isotopes_filename: String::from("isotopes.data"),
            ionization_file_prefix: String::from("ion"),
            ionization_z1_suffix: String::new(),
            extras_lipar: 0,
            extras_lrpar: 0,
            extras_lcpar: 0,
            extras_llpar: 0,
            extras_ipar: vec![0; 20],
            extras_rpar: vec![0e0; 20],
            extras_cpar: vec![String::new(); 20],
            extras_lpar: vec![false; 20],
            warn_run_star_extras: true,
            report_garbage_collection: false,
            num_steps_for_garbage_collection: 0,
        }
    }
}

/// Module-level Fortran namelist staging buffer corresponding to
/// `namelist /star_job/` in `star/private/star_job_ctrls_io.f90`.
#[derive(Debug, Clone, PartialEq)]
pub struct StarJobNamelistBuffer {
    /// Namelist buffer entry `mesa_dir` (`star_job_ctrls_io.f90:5`).
    pub mesa_dir: String,
    /// Namelist buffer entry `eosDT_cache_dir` (`star_job_ctrls_io.f90:5`).
    pub eosdt_cache_dir: String,
    /// Namelist buffer entry `ionization_cache_dir` (`star_job_ctrls_io.f90:5`).
    pub ionization_cache_dir: String,
    /// Namelist buffer entry `kap_cache_dir` (`star_job_ctrls_io.f90:5`).
    pub kap_cache_dir: String,
    /// Namelist buffer entry `rates_cache_dir` (`star_job_ctrls_io.f90:5`).
    pub rates_cache_dir: String,
    /// Namelist buffer entry `pause_before_terminate` (`star_job_ctrls_io.f90:11`).
    pub pause_before_terminate: bool,
    /// Namelist buffer entry `profile_columns_file` (`star_job_ctrls_io.f90:13`).
    pub profile_columns_file: String,
    /// Namelist buffer entry `history_columns_file` (`star_job_ctrls_io.f90:13`).
    pub history_columns_file: String,
    /// Namelist buffer entry `show_log_description_at_start` (`star_job_ctrls_io.f90:15`).
    pub show_log_description_at_start: bool,
    /// Namelist buffer entry `list_net_reactions` (`star_job_ctrls_io.f90:15`).
    pub list_net_reactions: bool,
    /// Namelist buffer entry `show_net_reactions_info` (`star_job_ctrls_io.f90:16`).
    pub show_net_reactions_info: bool,
    /// Namelist buffer entry `show_net_species_info` (`star_job_ctrls_io.f90:16`).
    pub show_net_species_info: bool,
    /// Namelist buffer entry `first_model_for_timing` (`star_job_ctrls_io.f90:18`).
    pub first_model_for_timing: i64,
    /// Namelist buffer entry `steps_before_start_timing` (`star_job_ctrls_io.f90:18`).
    pub steps_before_start_timing: i64,
    /// Namelist buffer entry `show_eqns_and_vars_names` (`star_job_ctrls_io.f90:20`).
    pub show_eqns_and_vars_names: bool,
    /// Namelist buffer entry `pgstar_flag` (`star_job_ctrls_io.f90:22`).
    pub pgstar_flag: bool,
    /// Namelist buffer entry `disable_pgstar_during_relax_flag` (`star_job_ctrls_io.f90:22`).
    pub disable_pgstar_during_relax_flag: bool,
    /// Namelist buffer entry `clear_initial_pgstar_history` (`star_job_ctrls_io.f90:22`).
    pub clear_initial_pgstar_history: bool,
    /// Namelist buffer entry `clear_pgstar_history` (`star_job_ctrls_io.f90:22`).
    pub clear_pgstar_history: bool,
    /// Namelist buffer entry `save_pgstar_files_when_terminate` (`star_job_ctrls_io.f90:22`).
    pub save_pgstar_files_when_terminate: bool,
    /// Namelist buffer entry `save_photo_when_terminate` (`star_job_ctrls_io.f90:26`).
    pub save_photo_when_terminate: bool,
    /// Namelist buffer entry `load_saved_photo` (`star_job_ctrls_io.f90:16`).
    pub load_saved_photo: bool,
    /// Namelist buffer entry `saved_photo_name` (`star_job_ctrls_io.f90:17`).
    pub saved_photo_name: String,
    /// Namelist buffer entry `save_photo_filename` (`star_job_ctrls_io.f90:20`).
    pub save_photo_filename: String,
    /// Namelist buffer entry `save_photo_number` (`star_job_ctrls_io.f90:19`).
    pub save_photo_number: i64,
    /// Namelist buffer entry `write_profile_when_terminate` (`star_job_ctrls_io.f90:27`).
    pub write_profile_when_terminate: bool,
    /// Namelist buffer entry `show_retry_counts_when_terminate` (`star_job_ctrls_io.f90:30`).
    pub show_retry_counts_when_terminate: bool,
    /// Namelist buffer entry `show_timestep_limit_counts_when_terminate` (`star_job_ctrls_io.f90:30`).
    pub show_timestep_limit_counts_when_terminate: bool,
    /// Namelist buffer entry `filename_for_profile_when_terminate` (`star_job_ctrls_io.f90:28`).
    pub filename_for_profile_when_terminate: String,
    /// Namelist buffer entry `create_pre_main_sequence_model` (`star_job_ctrls_io.f90:33`).
    pub create_pre_main_sequence_model: bool,
    /// Namelist buffer entry `pre_ms_relax_to_start_radiative_core` (`star_job_ctrls_io.f90:33`).
    pub pre_ms_relax_to_start_radiative_core: bool,
    /// Namelist buffer entry `pre_ms_relax_num_steps` (`star_job_ctrls_io.f90:35`).
    pub pre_ms_relax_num_steps: i64,
    /// Namelist buffer entry `pre_ms_min_steps_before_check_radiative_core` (`star_job_ctrls_io.f90:35`).
    pub pre_ms_min_steps_before_check_radiative_core: i64,
    /// Namelist buffer entry `pre_ms_check_radiative_core_start` (`star_job_ctrls_io.f90:38`).
    pub pre_ms_check_radiative_core_start: f64,
    /// Namelist buffer entry `pre_ms_check_radiative_core_stop` (`star_job_ctrls_io.f90:38`).
    pub pre_ms_check_radiative_core_stop: f64,
    /// Namelist buffer entry `pre_ms_check_radiative_core_Lnuc_div_L_limit` (`star_job_ctrls_io.f90:34`).
    pub pre_ms_check_radiative_core_lnuc_div_l_limit: f64,
    /// Namelist buffer entry `pre_ms_check_radiative_core_min_mass` (`star_job_ctrls_io.f90:34`).
    pub pre_ms_check_radiative_core_min_mass: f64,
    /// Namelist buffer entry `pre_ms_T_c` (`star_job_ctrls_io.f90:36`).
    pub pre_ms_t_c: f64,
    /// Namelist buffer entry `pre_ms_guess_rho_c` (`star_job_ctrls_io.f90:36`).
    pub pre_ms_guess_rho_c: f64,
    /// Namelist buffer entry `pre_ms_d_log10_P` (`star_job_ctrls_io.f90:36`).
    pub pre_ms_d_log10_p: f64,
    /// Namelist buffer entry `pre_ms_logT_surf_limit` (`star_job_ctrls_io.f90:37`).
    pub pre_ms_logt_surf_limit: f64,
    /// Namelist buffer entry `pre_ms_logP_surf_limit` (`star_job_ctrls_io.f90:37`).
    pub pre_ms_logp_surf_limit: f64,
    /// Namelist buffer entry `create_initial_model` (`star_job_ctrls_io.f90:40`).
    pub create_initial_model: bool,
    /// Namelist buffer entry `initial_model_relax_num_steps` (`star_job_ctrls_io.f90:41`).
    pub initial_model_relax_num_steps: i64,
    /// Namelist buffer entry `radius_in_cm_for_create_initial_model` (`star_job_ctrls_io.f90:42`).
    pub radius_in_cm_for_create_initial_model: f64,
    /// Namelist buffer entry `mass_in_gm_for_create_initial_model` (`star_job_ctrls_io.f90:42`).
    pub mass_in_gm_for_create_initial_model: f64,
    /// Namelist buffer entry `center_logP_1st_try_for_create_initial_model` (`star_job_ctrls_io.f90:42`).
    pub center_logp_1st_try_for_create_initial_model: f64,
    /// Namelist buffer entry `entropy_1st_try_for_create_initial_model` (`star_job_ctrls_io.f90:42`).
    pub entropy_1st_try_for_create_initial_model: f64,
    /// Namelist buffer entry `abs_e01_tolerance_for_create_initial_model` (`star_job_ctrls_io.f90:42`).
    pub abs_e01_tolerance_for_create_initial_model: f64,
    /// Namelist buffer entry `abs_e02_tolerance_for_create_initial_model` (`star_job_ctrls_io.f90:42`).
    pub abs_e02_tolerance_for_create_initial_model: f64,
    /// Namelist buffer entry `max_tries_for_create_initial_model` (`star_job_ctrls_io.f90:41`).
    pub max_tries_for_create_initial_model: i64,
    /// Namelist buffer entry `initial_model_eps` (`star_job_ctrls_io.f90:49`).
    pub initial_model_eps: f64,
    /// Namelist buffer entry `save_star_job_namelist` (`star_job_ctrls_io.f90:51`).
    pub save_star_job_namelist: bool,
    /// Namelist buffer entry `star_job_namelist_name` (`star_job_ctrls_io.f90:541`).
    pub star_job_namelist_name: String,
    /// Namelist buffer entry `echo_at_start` (`star_job_ctrls_io.f90:54`).
    pub echo_at_start: String,
    /// Namelist buffer entry `echo_at_end` (`star_job_ctrls_io.f90:54`).
    pub echo_at_end: String,
    /// Namelist buffer entry `load_saved_model` (`star_job_ctrls_io.f90:56`).
    pub load_saved_model: bool,
    /// Namelist buffer entry `load_model_filename` (`star_job_ctrls_io.f90:57`).
    pub load_model_filename: String,
    /// Namelist buffer entry `create_merger_model` (`star_job_ctrls_io.f90:23`).
    pub create_merger_model: bool,
    /// Namelist buffer entry `saved_model_for_merger_1` (`star_job_ctrls_io.f90:24`).
    pub saved_model_for_merger_1: String,
    /// Namelist buffer entry `saved_model_for_merger_2` (`star_job_ctrls_io.f90:25`).
    pub saved_model_for_merger_2: String,
    /// Namelist buffer entry `set_max_dt_to_frac_lifetime` (`star_job_ctrls_io.f90:59`).
    pub set_max_dt_to_frac_lifetime: bool,
    /// Namelist buffer entry `max_frac_of_lifetime_per_step` (`star_job_ctrls_io.f90:60`).
    pub max_frac_of_lifetime_per_step: f64,
    /// Namelist buffer entry `astero_just_call_my_extras_check_model` (`star_job_ctrls_io.f90:62`).
    pub astero_just_call_my_extras_check_model: bool,
    /// Namelist buffer entry `relax_mass` (`star_job_ctrls_io.f90:64`).
    pub relax_mass: bool,
    /// Namelist buffer entry `relax_initial_mass` (`star_job_ctrls_io.f90:64`).
    pub relax_initial_mass: bool,
    /// Namelist buffer entry `new_mass` (`star_job_ctrls_io.f90:65`).
    pub new_mass: f64,
    /// Namelist buffer entry `lg_max_abs_mdot` (`star_job_ctrls_io.f90:66`).
    pub lg_max_abs_mdot: f64,
    /// Namelist buffer entry `relax_mass_to_remove_H_env` (`star_job_ctrls_io.f90:71`).
    pub relax_mass_to_remove_h_env: bool,
    /// Namelist buffer entry `relax_initial_mass_to_remove_H_env` (`star_job_ctrls_io.f90:71`).
    pub relax_initial_mass_to_remove_h_env: bool,
    /// Namelist buffer entry `extra_mass_retained_by_remove_H_env` (`star_job_ctrls_io.f90:72`).
    pub extra_mass_retained_by_remove_h_env: f64,
    /// Namelist buffer entry `relax_mass_scale` (`star_job_ctrls_io.f90:67`).
    pub relax_mass_scale: bool,
    /// Namelist buffer entry `relax_initial_mass_scale` (`star_job_ctrls_io.f90:67`).
    pub relax_initial_mass_scale: bool,
    /// Namelist buffer entry `dlgm_per_step` (`star_job_ctrls_io.f90:68`).
    pub dlgm_per_step: f64,
    /// Namelist buffer entry `relax_M_center_dt` (`star_job_ctrls_io.f90:68`).
    pub relax_m_center_dt: f64,
    /// Namelist buffer entry `change_mass_years_for_dt` (`star_job_ctrls_io.f90:68`).
    pub change_mass_years_for_dt: f64,
    /// Namelist buffer entry `relax_M_center` (`star_job_ctrls_io.f90:69`).
    pub relax_m_center: bool,
    /// Namelist buffer entry `relax_initial_M_center` (`star_job_ctrls_io.f90:69`).
    pub relax_initial_m_center: bool,
    /// Namelist buffer entry `relax_core` (`star_job_ctrls_io.f90:74`).
    pub relax_core: bool,
    /// Namelist buffer entry `relax_initial_core` (`star_job_ctrls_io.f90:74`).
    pub relax_initial_core: bool,
    /// Namelist buffer entry `new_core_mass` (`star_job_ctrls_io.f90:75`).
    pub new_core_mass: f64,
    /// Namelist buffer entry `dlg_core_mass_per_step` (`star_job_ctrls_io.f90:75`).
    pub dlg_core_mass_per_step: f64,
    /// Namelist buffer entry `relax_core_years_for_dt` (`star_job_ctrls_io.f90:75`).
    pub relax_core_years_for_dt: f64,
    /// Namelist buffer entry `core_avg_rho` (`star_job_ctrls_io.f90:75`).
    pub core_avg_rho: f64,
    /// Namelist buffer entry `core_avg_eps` (`star_job_ctrls_io.f90:75`).
    pub core_avg_eps: f64,
    /// Namelist buffer entry `relax_R_center` (`star_job_ctrls_io.f90:78`).
    pub relax_r_center: bool,
    /// Namelist buffer entry `relax_initial_R_center` (`star_job_ctrls_io.f90:78`).
    pub relax_initial_r_center: bool,
    /// Namelist buffer entry `new_R_center` (`star_job_ctrls_io.f90:79`).
    pub new_r_center: f64,
    /// Namelist buffer entry `dlgR_per_step` (`star_job_ctrls_io.f90:80`).
    pub dlgr_per_step: f64,
    /// Namelist buffer entry `relax_R_center_dt` (`star_job_ctrls_io.f90:80`).
    pub relax_r_center_dt: f64,
    /// Namelist buffer entry `set_v_center` (`star_job_ctrls_io.f90:84`).
    pub set_v_center: bool,
    /// Namelist buffer entry `set_initial_v_center` (`star_job_ctrls_io.f90:84`).
    pub set_initial_v_center: bool,
    /// Namelist buffer entry `relax_v_center` (`star_job_ctrls_io.f90:85`).
    pub relax_v_center: bool,
    /// Namelist buffer entry `relax_initial_v_center` (`star_job_ctrls_io.f90:85`).
    pub relax_initial_v_center: bool,
    /// Namelist buffer entry `new_v_center` (`star_job_ctrls_io.f90:86`).
    pub new_v_center: f64,
    /// Namelist buffer entry `dv_per_step` (`star_job_ctrls_io.f90:87`).
    pub dv_per_step: f64,
    /// Namelist buffer entry `relax_v_center_dt` (`star_job_ctrls_io.f90:87`).
    pub relax_v_center_dt: f64,
    /// Namelist buffer entry `zero_alpha_RTI` (`star_job_ctrls_io.f90:82`).
    pub zero_alpha_rti: bool,
    /// Namelist buffer entry `zero_initial_alpha_RTI` (`star_job_ctrls_io.f90:82`).
    pub zero_initial_alpha_rti: bool,
    /// Namelist buffer entry `set_L_center` (`star_job_ctrls_io.f90:89`).
    pub set_l_center: bool,
    /// Namelist buffer entry `set_initial_L_center` (`star_job_ctrls_io.f90:89`).
    pub set_initial_l_center: bool,
    /// Namelist buffer entry `relax_L_center` (`star_job_ctrls_io.f90:90`).
    pub relax_l_center: bool,
    /// Namelist buffer entry `relax_initial_L_center` (`star_job_ctrls_io.f90:90`).
    pub relax_initial_l_center: bool,
    /// Namelist buffer entry `new_L_center` (`star_job_ctrls_io.f90:91`).
    pub new_l_center: f64,
    /// Namelist buffer entry `dlgL_per_step` (`star_job_ctrls_io.f90:92`).
    pub dlgl_per_step: f64,
    /// Namelist buffer entry `relax_L_center_dt` (`star_job_ctrls_io.f90:92`).
    pub relax_l_center_dt: f64,
    /// Namelist buffer entry `remove_center_at_cell_k` (`star_job_ctrls_io.f90:94`).
    pub remove_center_at_cell_k: i64,
    /// Namelist buffer entry `remove_center_by_temperature` (`star_job_ctrls_io.f90:95`).
    pub remove_center_by_temperature: f64,
    /// Namelist buffer entry `remove_center_by_mass_fraction_q` (`star_job_ctrls_io.f90:96`).
    pub remove_center_by_mass_fraction_q: f64,
    /// Namelist buffer entry `remove_center_by_delta_mass_gm` (`star_job_ctrls_io.f90:97`).
    pub remove_center_by_delta_mass_gm: f64,
    /// Namelist buffer entry `remove_center_by_delta_mass_Msun` (`star_job_ctrls_io.f90:98`).
    pub remove_center_by_delta_mass_msun: f64,
    /// Namelist buffer entry `remove_center_by_mass_gm` (`star_job_ctrls_io.f90:99`).
    pub remove_center_by_mass_gm: f64,
    /// Namelist buffer entry `remove_center_by_mass_Msun` (`star_job_ctrls_io.f90:100`).
    pub remove_center_by_mass_msun: f64,
    /// Namelist buffer entry `remove_center_by_radius_cm` (`star_job_ctrls_io.f90:101`).
    pub remove_center_by_radius_cm: f64,
    /// Namelist buffer entry `remove_center_by_radius_Rsun` (`star_job_ctrls_io.f90:102`).
    pub remove_center_by_radius_rsun: f64,
    /// Namelist buffer entry `remove_center_by_he4` (`star_job_ctrls_io.f90:103`).
    pub remove_center_by_he4: f64,
    /// Namelist buffer entry `remove_center_by_c12_o16` (`star_job_ctrls_io.f90:104`).
    pub remove_center_by_c12_o16: f64,
    /// Namelist buffer entry `remove_center_by_si28` (`star_job_ctrls_io.f90:105`).
    pub remove_center_by_si28: f64,
    /// Namelist buffer entry `remove_center_to_reduce_co56_ni56` (`star_job_ctrls_io.f90:106`).
    pub remove_center_to_reduce_co56_ni56: f64,
    /// Namelist buffer entry `remove_center_by_ye` (`star_job_ctrls_io.f90:107`).
    pub remove_center_by_ye: f64,
    /// Namelist buffer entry `remove_center_by_entropy` (`star_job_ctrls_io.f90:108`).
    pub remove_center_by_entropy: f64,
    /// Namelist buffer entry `remove_center_by_infall_kms` (`star_job_ctrls_io.f90:109`).
    pub remove_center_by_infall_kms: f64,
    /// Namelist buffer entry `remove_center_at_inner_max_abs_v` (`star_job_ctrls_io.f90:111`).
    pub remove_center_at_inner_max_abs_v: bool,
    /// Namelist buffer entry `remove_fe_core` (`star_job_ctrls_io.f90:111`).
    pub remove_fe_core: bool,
    /// Namelist buffer entry `remove_fallback_at_each_step` (`star_job_ctrls_io.f90:111`).
    pub remove_fallback_at_each_step: bool,
    /// Namelist buffer entry `fallback_check_total_energy` (`star_job_ctrls_io.f90:111`).
    pub fallback_check_total_energy: bool,
    /// Namelist buffer entry `remove_fallback_speed_limit` (`star_job_ctrls_io.f90:110`).
    pub remove_fallback_speed_limit: f64,
    /// Namelist buffer entry `remove_center_set_zero_v_center` (`star_job_ctrls_io.f90:111`).
    pub remove_center_set_zero_v_center: bool,
    /// Namelist buffer entry `limit_center_logP_at_each_step` (`star_job_ctrls_io.f90:116`).
    pub limit_center_logp_at_each_step: f64,
    /// Namelist buffer entry `remove_center_adjust_L_center` (`star_job_ctrls_io.f90:111`).
    pub remove_center_adjust_l_center: bool,
    /// Namelist buffer entry `remove_center_logRho_limit` (`star_job_ctrls_io.f90:110`).
    pub remove_center_logrho_limit: f64,
    /// Namelist buffer entry `remove_initial_center_at_cell_k` (`star_job_ctrls_io.f90:94`).
    pub remove_initial_center_at_cell_k: i64,
    /// Namelist buffer entry `remove_initial_center_by_temperature` (`star_job_ctrls_io.f90:95`).
    pub remove_initial_center_by_temperature: f64,
    /// Namelist buffer entry `remove_initial_center_by_mass_fraction_q` (`star_job_ctrls_io.f90:96`).
    pub remove_initial_center_by_mass_fraction_q: f64,
    /// Namelist buffer entry `remove_initial_center_by_delta_mass_gm` (`star_job_ctrls_io.f90:97`).
    pub remove_initial_center_by_delta_mass_gm: f64,
    /// Namelist buffer entry `remove_initial_center_by_delta_mass_Msun` (`star_job_ctrls_io.f90:98`).
    pub remove_initial_center_by_delta_mass_msun: f64,
    /// Namelist buffer entry `remove_initial_center_by_mass_gm` (`star_job_ctrls_io.f90:99`).
    pub remove_initial_center_by_mass_gm: f64,
    /// Namelist buffer entry `remove_initial_center_by_mass_Msun` (`star_job_ctrls_io.f90:100`).
    pub remove_initial_center_by_mass_msun: f64,
    /// Namelist buffer entry `remove_initial_center_by_radius_cm` (`star_job_ctrls_io.f90:101`).
    pub remove_initial_center_by_radius_cm: f64,
    /// Namelist buffer entry `remove_initial_center_by_radius_Rsun` (`star_job_ctrls_io.f90:102`).
    pub remove_initial_center_by_radius_rsun: f64,
    /// Namelist buffer entry `remove_initial_center_by_he4` (`star_job_ctrls_io.f90:103`).
    pub remove_initial_center_by_he4: f64,
    /// Namelist buffer entry `remove_initial_center_by_c12_o16` (`star_job_ctrls_io.f90:104`).
    pub remove_initial_center_by_c12_o16: f64,
    /// Namelist buffer entry `remove_initial_center_by_si28` (`star_job_ctrls_io.f90:105`).
    pub remove_initial_center_by_si28: f64,
    /// Namelist buffer entry `remove_initial_center_to_reduce_co56_ni56` (`star_job_ctrls_io.f90:106`).
    pub remove_initial_center_to_reduce_co56_ni56: f64,
    /// Namelist buffer entry `remove_initial_center_by_ye` (`star_job_ctrls_io.f90:107`).
    pub remove_initial_center_by_ye: f64,
    /// Namelist buffer entry `remove_initial_center_by_entropy` (`star_job_ctrls_io.f90:108`).
    pub remove_initial_center_by_entropy: f64,
    /// Namelist buffer entry `remove_initial_center_by_infall_kms` (`star_job_ctrls_io.f90:109`).
    pub remove_initial_center_by_infall_kms: f64,
    /// Namelist buffer entry `remove_initial_center_at_inner_max_abs_v` (`star_job_ctrls_io.f90:111`).
    pub remove_initial_center_at_inner_max_abs_v: bool,
    /// Namelist buffer entry `remove_initial_fe_core` (`star_job_ctrls_io.f90:111`).
    pub remove_initial_fe_core: bool,
    /// Namelist buffer entry `zero_initial_inner_v_by_mass_Msun` (`star_job_ctrls_io.f90:134`).
    pub zero_initial_inner_v_by_mass_msun: f64,
    /// Namelist buffer entry `zero_inner_v_by_mass_Msun` (`star_job_ctrls_io.f90:134`).
    pub zero_inner_v_by_mass_msun: f64,
    /// Namelist buffer entry `remove_surface_at_cell_k` (`star_job_ctrls_io.f90:120`).
    pub remove_surface_at_cell_k: i64,
    /// Namelist buffer entry `remove_surface_at_he_core_boundary` (`star_job_ctrls_io.f90:121`).
    pub remove_surface_at_he_core_boundary: f64,
    /// Namelist buffer entry `remove_surface_by_optical_depth` (`star_job_ctrls_io.f90:122`).
    pub remove_surface_by_optical_depth: f64,
    /// Namelist buffer entry `remove_surface_by_density` (`star_job_ctrls_io.f90:123`).
    pub remove_surface_by_density: f64,
    /// Namelist buffer entry `remove_surface_by_pressure` (`star_job_ctrls_io.f90:124`).
    pub remove_surface_by_pressure: f64,
    /// Namelist buffer entry `remove_surface_by_mass_fraction_q` (`star_job_ctrls_io.f90:125`).
    pub remove_surface_by_mass_fraction_q: f64,
    /// Namelist buffer entry `remove_surface_by_mass_gm` (`star_job_ctrls_io.f90:126`).
    pub remove_surface_by_mass_gm: f64,
    /// Namelist buffer entry `remove_surface_by_radius_cm` (`star_job_ctrls_io.f90:127`).
    pub remove_surface_by_radius_cm: f64,
    /// Namelist buffer entry `remove_surface_by_mass_Msun` (`star_job_ctrls_io.f90:128`).
    pub remove_surface_by_mass_msun: f64,
    /// Namelist buffer entry `remove_surface_by_radius_Rsun` (`star_job_ctrls_io.f90:129`).
    pub remove_surface_by_radius_rsun: f64,
    /// Namelist buffer entry `remove_surface_by_v_surf_km_s` (`star_job_ctrls_io.f90:130`).
    pub remove_surface_by_v_surf_km_s: f64,
    /// Namelist buffer entry `remove_surface_by_v_surf_div_cs` (`star_job_ctrls_io.f90:132`).
    pub remove_surface_by_v_surf_div_cs: f64,
    /// Namelist buffer entry `remove_surface_by_v_surf_div_v_escape` (`star_job_ctrls_io.f90:131`).
    pub remove_surface_by_v_surf_div_v_escape: f64,
    /// Namelist buffer entry `min_q_for_remove_surface_by_v_surf_div_v_escape` (`star_job_ctrls_io.f90:117`).
    pub min_q_for_remove_surface_by_v_surf_div_v_escape: f64,
    /// Namelist buffer entry `max_q_for_remove_surface_by_v_surf_div_v_escape` (`star_job_ctrls_io.f90:117`).
    pub max_q_for_remove_surface_by_v_surf_div_v_escape: f64,
    /// Namelist buffer entry `remove_surface_do_jrot` (`star_job_ctrls_io.f90:10`).
    pub remove_surface_do_jrot: bool,
    /// Namelist buffer entry `remove_surface_do_entropy` (`star_job_ctrls_io.f90:10`).
    pub remove_surface_do_entropy: bool,
    /// Namelist buffer entry `remove_surface_turn_off_energy_sources_and_sinks` (`star_job_ctrls_io.f90:10`).
    pub remove_surface_turn_off_energy_sources_and_sinks: bool,
    /// Namelist buffer entry `remove_surface_by_relax_to_star_cut` (`star_job_ctrls_io.f90:10`).
    pub remove_surface_by_relax_to_star_cut: bool,
    /// Namelist buffer entry `remove_initial_surface_at_cell_k` (`star_job_ctrls_io.f90:120`).
    pub remove_initial_surface_at_cell_k: i64,
    /// Namelist buffer entry `remove_initial_surface_at_he_core_boundary` (`star_job_ctrls_io.f90:121`).
    pub remove_initial_surface_at_he_core_boundary: f64,
    /// Namelist buffer entry `remove_initial_surface_by_optical_depth` (`star_job_ctrls_io.f90:122`).
    pub remove_initial_surface_by_optical_depth: f64,
    /// Namelist buffer entry `remove_initial_surface_by_density` (`star_job_ctrls_io.f90:123`).
    pub remove_initial_surface_by_density: f64,
    /// Namelist buffer entry `remove_initial_surface_by_pressure` (`star_job_ctrls_io.f90:124`).
    pub remove_initial_surface_by_pressure: f64,
    /// Namelist buffer entry `remove_initial_surface_by_mass_fraction_q` (`star_job_ctrls_io.f90:125`).
    pub remove_initial_surface_by_mass_fraction_q: f64,
    /// Namelist buffer entry `remove_initial_surface_by_mass_gm` (`star_job_ctrls_io.f90:126`).
    pub remove_initial_surface_by_mass_gm: f64,
    /// Namelist buffer entry `remove_initial_surface_by_radius_cm` (`star_job_ctrls_io.f90:127`).
    pub remove_initial_surface_by_radius_cm: f64,
    /// Namelist buffer entry `remove_initial_surface_by_mass_Msun` (`star_job_ctrls_io.f90:128`).
    pub remove_initial_surface_by_mass_msun: f64,
    /// Namelist buffer entry `remove_initial_surface_by_radius_Rsun` (`star_job_ctrls_io.f90:129`).
    pub remove_initial_surface_by_radius_rsun: f64,
    /// Namelist buffer entry `remove_initial_surface_by_v_surf_km_s` (`star_job_ctrls_io.f90:130`).
    pub remove_initial_surface_by_v_surf_km_s: f64,
    /// Namelist buffer entry `remove_initial_surface_by_v_surf_div_cs` (`star_job_ctrls_io.f90:132`).
    pub remove_initial_surface_by_v_surf_div_cs: f64,
    /// Namelist buffer entry `remove_initial_surface_by_v_surf_div_v_escape` (`star_job_ctrls_io.f90:131`).
    pub remove_initial_surface_by_v_surf_div_v_escape: f64,
    /// Namelist buffer entry `report_mass_not_fe56` (`star_job_ctrls_io.f90:137`).
    pub report_mass_not_fe56: bool,
    /// Namelist buffer entry `relax_dxdt_nuc_factor` (`star_job_ctrls_io.f90:139`).
    pub relax_dxdt_nuc_factor: bool,
    /// Namelist buffer entry `relax_initial_dxdt_nuc_factor` (`star_job_ctrls_io.f90:139`).
    pub relax_initial_dxdt_nuc_factor: bool,
    /// Namelist buffer entry `new_dxdt_nuc_factor` (`star_job_ctrls_io.f90:140`).
    pub new_dxdt_nuc_factor: f64,
    /// Namelist buffer entry `dxdt_nuc_factor_multiplier` (`star_job_ctrls_io.f90:141`).
    pub dxdt_nuc_factor_multiplier: f64,
    /// Namelist buffer entry `relax_eps_nuc_factor` (`star_job_ctrls_io.f90:143`).
    pub relax_eps_nuc_factor: bool,
    /// Namelist buffer entry `relax_initial_eps_nuc_factor` (`star_job_ctrls_io.f90:143`).
    pub relax_initial_eps_nuc_factor: bool,
    /// Namelist buffer entry `new_eps_nuc_factor` (`star_job_ctrls_io.f90:144`).
    pub new_eps_nuc_factor: f64,
    /// Namelist buffer entry `eps_nuc_factor_multiplier` (`star_job_ctrls_io.f90:145`).
    pub eps_nuc_factor_multiplier: f64,
    /// Namelist buffer entry `relax_opacity_max` (`star_job_ctrls_io.f90:147`).
    pub relax_opacity_max: bool,
    /// Namelist buffer entry `relax_initial_opacity_max` (`star_job_ctrls_io.f90:147`).
    pub relax_initial_opacity_max: bool,
    /// Namelist buffer entry `new_opacity_max` (`star_job_ctrls_io.f90:148`).
    pub new_opacity_max: f64,
    /// Namelist buffer entry `opacity_max_multiplier` (`star_job_ctrls_io.f90:149`).
    pub opacity_max_multiplier: f64,
    /// Namelist buffer entry `relax_max_surf_dq` (`star_job_ctrls_io.f90:151`).
    pub relax_max_surf_dq: bool,
    /// Namelist buffer entry `relax_initial_max_surf_dq` (`star_job_ctrls_io.f90:151`).
    pub relax_initial_max_surf_dq: bool,
    /// Namelist buffer entry `new_max_surf_dq` (`star_job_ctrls_io.f90:152`).
    pub new_max_surf_dq: f64,
    /// Namelist buffer entry `max_surf_dq_multiplier` (`star_job_ctrls_io.f90:153`).
    pub max_surf_dq_multiplier: f64,
    /// Namelist buffer entry `relax_tau_factor` (`star_job_ctrls_io.f90:158`).
    pub relax_tau_factor: bool,
    /// Namelist buffer entry `relax_initial_tau_factor` (`star_job_ctrls_io.f90:158`).
    pub relax_initial_tau_factor: bool,
    /// Namelist buffer entry `set_tau_factor` (`star_job_ctrls_io.f90:159`).
    pub set_tau_factor: bool,
    /// Namelist buffer entry `set_initial_tau_factor` (`star_job_ctrls_io.f90:159`).
    pub set_initial_tau_factor: bool,
    /// Namelist buffer entry `relax_to_this_tau_factor` (`star_job_ctrls_io.f90:160`).
    pub relax_to_this_tau_factor: f64,
    /// Namelist buffer entry `set_to_this_tau_factor` (`star_job_ctrls_io.f90:160`).
    pub set_to_this_tau_factor: f64,
    /// Namelist buffer entry `dlogtau_factor` (`star_job_ctrls_io.f90:161`).
    pub dlogtau_factor: f64,
    /// Namelist buffer entry `set_tau_factor_after_core_He_burn` (`star_job_ctrls_io.f90:161`).
    pub set_tau_factor_after_core_he_burn: f64,
    /// Namelist buffer entry `set_tau_factor_after_core_C_burn` (`star_job_ctrls_io.f90:161`).
    pub set_tau_factor_after_core_c_burn: f64,
    /// Namelist buffer entry `relax_tau_factor_after_core_He_burn` (`star_job_ctrls_io.f90:161`).
    pub relax_tau_factor_after_core_he_burn: f64,
    /// Namelist buffer entry `relax_tau_factor_after_core_C_burn` (`star_job_ctrls_io.f90:161`).
    pub relax_tau_factor_after_core_c_burn: f64,
    /// Namelist buffer entry `relax_to_this_opacity_factor` (`star_job_ctrls_io.f90:156`).
    pub relax_to_this_opacity_factor: f64,
    /// Namelist buffer entry `d_opacity_factor` (`star_job_ctrls_io.f90:156`).
    pub d_opacity_factor: f64,
    /// Namelist buffer entry `relax_opacity_factor` (`star_job_ctrls_io.f90:155`).
    pub relax_opacity_factor: bool,
    /// Namelist buffer entry `relax_initial_opacity_factor` (`star_job_ctrls_io.f90:155`).
    pub relax_initial_opacity_factor: bool,
    /// Namelist buffer entry `adjust_tau_factor_to_surf_density` (`star_job_ctrls_io.f90:165`).
    pub adjust_tau_factor_to_surf_density: bool,
    /// Namelist buffer entry `base_for_adjust_tau_factor_to_surf_density` (`star_job_ctrls_io.f90:166`).
    pub base_for_adjust_tau_factor_to_surf_density: f64,
    /// Namelist buffer entry `relax_Tsurf_factor` (`star_job_ctrls_io.f90:168`).
    pub relax_tsurf_factor: bool,
    /// Namelist buffer entry `relax_initial_Tsurf_factor` (`star_job_ctrls_io.f90:168`).
    pub relax_initial_tsurf_factor: bool,
    /// Namelist buffer entry `set_Tsurf_factor` (`star_job_ctrls_io.f90:169`).
    pub set_tsurf_factor: bool,
    /// Namelist buffer entry `set_initial_Tsurf_factor` (`star_job_ctrls_io.f90:169`).
    pub set_initial_tsurf_factor: bool,
    /// Namelist buffer entry `relax_to_this_Tsurf_factor` (`star_job_ctrls_io.f90:170`).
    pub relax_to_this_tsurf_factor: f64,
    /// Namelist buffer entry `set_to_this_Tsurf_factor` (`star_job_ctrls_io.f90:170`).
    pub set_to_this_tsurf_factor: f64,
    /// Namelist buffer entry `dlogTsurf_factor` (`star_job_ctrls_io.f90:171`).
    pub dlogtsurf_factor: f64,
    /// Namelist buffer entry `relax_irradiation` (`star_job_ctrls_io.f90:173`).
    pub relax_irradiation: bool,
    /// Namelist buffer entry `relax_initial_irradiation` (`star_job_ctrls_io.f90:173`).
    pub relax_initial_irradiation: bool,
    /// Namelist buffer entry `set_irradiation` (`star_job_ctrls_io.f90:174`).
    pub set_irradiation: bool,
    /// Namelist buffer entry `set_initial_irradiation` (`star_job_ctrls_io.f90:174`).
    pub set_initial_irradiation: bool,
    /// Namelist buffer entry `relax_irradiation_min_steps` (`star_job_ctrls_io.f90:175`).
    pub relax_irradiation_min_steps: i64,
    /// Namelist buffer entry `relax_to_this_irrad_flux` (`star_job_ctrls_io.f90:176`).
    pub relax_to_this_irrad_flux: f64,
    /// Namelist buffer entry `set_to_this_irrad_flux` (`star_job_ctrls_io.f90:176`).
    pub set_to_this_irrad_flux: f64,
    /// Namelist buffer entry `irrad_col_depth` (`star_job_ctrls_io.f90:176`).
    pub irrad_col_depth: f64,
    /// Namelist buffer entry `relax_irradiation_max_yrs_dt` (`star_job_ctrls_io.f90:176`).
    pub relax_irradiation_max_yrs_dt: f64,
    /// Namelist buffer entry `relax_mass_change` (`star_job_ctrls_io.f90:179`).
    pub relax_mass_change: bool,
    /// Namelist buffer entry `relax_initial_mass_change` (`star_job_ctrls_io.f90:179`).
    pub relax_initial_mass_change: bool,
    /// Namelist buffer entry `relax_mass_change_min_steps` (`star_job_ctrls_io.f90:180`).
    pub relax_mass_change_min_steps: i64,
    /// Namelist buffer entry `relax_mass_change_max_yrs_dt` (`star_job_ctrls_io.f90:181`).
    pub relax_mass_change_max_yrs_dt: f64,
    /// Namelist buffer entry `relax_mass_change_init_mdot` (`star_job_ctrls_io.f90:181`).
    pub relax_mass_change_init_mdot: f64,
    /// Namelist buffer entry `relax_mass_change_final_mdot` (`star_job_ctrls_io.f90:181`).
    pub relax_mass_change_final_mdot: f64,
    /// Namelist buffer entry `change_RTI_flag` (`star_job_ctrls_io.f90:184`).
    pub change_rti_flag: bool,
    /// Namelist buffer entry `change_initial_RTI_flag` (`star_job_ctrls_io.f90:184`).
    pub change_initial_rti_flag: bool,
    /// Namelist buffer entry `new_RTI_flag` (`star_job_ctrls_io.f90:184`).
    pub new_rti_flag: bool,
    /// Namelist buffer entry `change_RSP_flag` (`star_job_ctrls_io.f90:186`).
    pub change_rsp_flag: bool,
    /// Namelist buffer entry `change_initial_RSP_flag` (`star_job_ctrls_io.f90:186`).
    pub change_initial_rsp_flag: bool,
    /// Namelist buffer entry `new_RSP_flag` (`star_job_ctrls_io.f90:186`).
    pub new_rsp_flag: bool,
    /// Namelist buffer entry `change_RSP2_flag` (`star_job_ctrls_io.f90:1`).
    pub change_rsp2_flag: bool,
    /// Namelist buffer entry `change_initial_RSP2_flag` (`star_job_ctrls_io.f90:1`).
    pub change_initial_rsp2_flag: bool,
    /// Namelist buffer entry `change_RSP2_flag_at_model_number` (`star_job_ctrls_io.f90:2`).
    pub change_rsp2_flag_at_model_number: i64,
    /// Namelist buffer entry `new_RSP2_flag` (`star_job_ctrls_io.f90:1`).
    pub new_rsp2_flag: bool,
    /// Namelist buffer entry `create_RSP2_model` (`star_job_ctrls_io.f90:3`).
    pub create_rsp2_model: bool,
    /// Namelist buffer entry `change_w_div_wc_flag` (`star_job_ctrls_io.f90:6`).
    pub change_w_div_wc_flag: bool,
    /// Namelist buffer entry `change_initial_w_div_wc_flag` (`star_job_ctrls_io.f90:6`).
    pub change_initial_w_div_wc_flag: bool,
    /// Namelist buffer entry `new_w_div_wc_flag` (`star_job_ctrls_io.f90:6`).
    pub new_w_div_wc_flag: bool,
    /// Namelist buffer entry `change_j_rot_flag` (`star_job_ctrls_io.f90:8`).
    pub change_j_rot_flag: bool,
    /// Namelist buffer entry `change_initial_j_rot_flag` (`star_job_ctrls_io.f90:8`).
    pub change_initial_j_rot_flag: bool,
    /// Namelist buffer entry `new_j_rot_flag` (`star_job_ctrls_io.f90:8`).
    pub new_j_rot_flag: bool,
    /// Namelist buffer entry `create_RSP_model` (`star_job_ctrls_io.f90:185`).
    pub create_rsp_model: bool,
    /// Namelist buffer entry `change_v_flag` (`star_job_ctrls_io.f90:187`).
    pub change_v_flag: bool,
    /// Namelist buffer entry `change_initial_v_flag` (`star_job_ctrls_io.f90:187`).
    pub change_initial_v_flag: bool,
    /// Namelist buffer entry `new_v_flag` (`star_job_ctrls_io.f90:187`).
    pub new_v_flag: bool,
    /// Namelist buffer entry `change_D_omega_flag` (`star_job_ctrls_io.f90:188`).
    pub change_d_omega_flag: bool,
    /// Namelist buffer entry `change_initial_D_omega_flag` (`star_job_ctrls_io.f90:188`).
    pub change_initial_d_omega_flag: bool,
    /// Namelist buffer entry `new_D_omega_flag` (`star_job_ctrls_io.f90:188`).
    pub new_d_omega_flag: bool,
    /// Namelist buffer entry `change_am_nu_rot_flag` (`star_job_ctrls_io.f90:189`).
    pub change_am_nu_rot_flag: bool,
    /// Namelist buffer entry `change_initial_am_nu_rot_flag` (`star_job_ctrls_io.f90:189`).
    pub change_initial_am_nu_rot_flag: bool,
    /// Namelist buffer entry `new_am_nu_rot_flag` (`star_job_ctrls_io.f90:189`).
    pub new_am_nu_rot_flag: bool,
    /// Namelist buffer entry `use_D_omega_for_am_nu_rot` (`star_job_ctrls_io.f90:189`).
    pub use_d_omega_for_am_nu_rot: bool,
    /// Namelist buffer entry `change_u_flag` (`star_job_ctrls_io.f90:192`).
    pub change_u_flag: bool,
    /// Namelist buffer entry `change_initial_u_flag` (`star_job_ctrls_io.f90:192`).
    pub change_initial_u_flag: bool,
    /// Namelist buffer entry `new_u_flag` (`star_job_ctrls_io.f90:192`).
    pub new_u_flag: bool,
    /// Namelist buffer entry `change_reconstruction_flag` (`star_job_ctrls_io.f90:193`).
    pub change_reconstruction_flag: bool,
    /// Namelist buffer entry `change_initial_reconstruction_flag` (`star_job_ctrls_io.f90:193`).
    pub change_initial_reconstruction_flag: bool,
    /// Namelist buffer entry `new_reconstruction_flag` (`star_job_ctrls_io.f90:193`).
    pub new_reconstruction_flag: bool,
    /// Namelist buffer entry `center_ye_limit_for_v_flag` (`star_job_ctrls_io.f90:191`).
    pub center_ye_limit_for_v_flag: f64,
    /// Namelist buffer entry `change_rotation_flag` (`star_job_ctrls_io.f90:196`).
    pub change_rotation_flag: bool,
    /// Namelist buffer entry `change_initial_rotation_flag` (`star_job_ctrls_io.f90:196`).
    pub change_initial_rotation_flag: bool,
    /// Namelist buffer entry `new_rotation_flag` (`star_job_ctrls_io.f90:196`).
    pub new_rotation_flag: bool,
    /// Namelist buffer entry `use_w_div_wc_flag_with_rotation` (`star_job_ctrls_io.f90:5`).
    pub use_w_div_wc_flag_with_rotation: bool,
    /// Namelist buffer entry `use_j_rot_flag_with_rotation` (`star_job_ctrls_io.f90:5`).
    pub use_j_rot_flag_with_rotation: bool,
    /// Namelist buffer entry `set_omega` (`star_job_ctrls_io.f90:198`).
    pub set_omega: bool,
    /// Namelist buffer entry `set_initial_omega` (`star_job_ctrls_io.f90:198`).
    pub set_initial_omega: bool,
    /// Namelist buffer entry `set_omega_step_limit` (`star_job_ctrls_io.f90:199`).
    pub set_omega_step_limit: i64,
    /// Namelist buffer entry `set_near_zams_omega_steps` (`star_job_ctrls_io.f90:199`).
    pub set_near_zams_omega_steps: i64,
    /// Namelist buffer entry `new_omega` (`star_job_ctrls_io.f90:200`).
    pub new_omega: f64,
    /// Namelist buffer entry `set_omega_div_omega_crit` (`star_job_ctrls_io.f90:202`).
    pub set_omega_div_omega_crit: bool,
    /// Namelist buffer entry `set_initial_omega_div_omega_crit` (`star_job_ctrls_io.f90:202`).
    pub set_initial_omega_div_omega_crit: bool,
    /// Namelist buffer entry `set_omega_div_omega_crit_step_limit` (`star_job_ctrls_io.f90:203`).
    pub set_omega_div_omega_crit_step_limit: i64,
    /// Namelist buffer entry `set_near_zams_omega_div_omega_crit_steps` (`star_job_ctrls_io.f90:203`).
    pub set_near_zams_omega_div_omega_crit_steps: i64,
    /// Namelist buffer entry `new_omega_div_omega_crit` (`star_job_ctrls_io.f90:204`).
    pub new_omega_div_omega_crit: f64,
    /// Namelist buffer entry `set_surface_rotation_v` (`star_job_ctrls_io.f90:206`).
    pub set_surface_rotation_v: bool,
    /// Namelist buffer entry `set_initial_surface_rotation_v` (`star_job_ctrls_io.f90:206`).
    pub set_initial_surface_rotation_v: bool,
    /// Namelist buffer entry `set_surf_rotation_v_step_limit` (`star_job_ctrls_io.f90:207`).
    pub set_surf_rotation_v_step_limit: i64,
    /// Namelist buffer entry `set_near_zams_surface_rotation_v_steps` (`star_job_ctrls_io.f90:207`).
    pub set_near_zams_surface_rotation_v_steps: i64,
    /// Namelist buffer entry `new_surface_rotation_v` (`star_job_ctrls_io.f90:208`).
    pub new_surface_rotation_v: f64,
    /// Namelist buffer entry `relax_omega` (`star_job_ctrls_io.f90:210`).
    pub relax_omega: bool,
    /// Namelist buffer entry `relax_initial_omega` (`star_job_ctrls_io.f90:210`).
    pub relax_initial_omega: bool,
    /// Namelist buffer entry `near_zams_relax_omega` (`star_job_ctrls_io.f90:210`).
    pub near_zams_relax_omega: bool,
    /// Namelist buffer entry `relax_omega_div_omega_crit` (`star_job_ctrls_io.f90:210`).
    pub relax_omega_div_omega_crit: bool,
    /// Namelist buffer entry `relax_initial_omega_div_omega_crit` (`star_job_ctrls_io.f90:210`).
    pub relax_initial_omega_div_omega_crit: bool,
    /// Namelist buffer entry `near_zams_relax_omega_div_omega_crit` (`star_job_ctrls_io.f90:210`).
    pub near_zams_relax_omega_div_omega_crit: bool,
    /// Namelist buffer entry `relax_surface_rotation_v` (`star_job_ctrls_io.f90:210`).
    pub relax_surface_rotation_v: bool,
    /// Namelist buffer entry `relax_initial_surface_rotation_v` (`star_job_ctrls_io.f90:210`).
    pub relax_initial_surface_rotation_v: bool,
    /// Namelist buffer entry `near_zams_relax_initial_surface_rotation_v` (`star_job_ctrls_io.f90:210`).
    pub near_zams_relax_initial_surface_rotation_v: bool,
    /// Namelist buffer entry `num_steps_to_relax_rotation` (`star_job_ctrls_io.f90:220`).
    pub num_steps_to_relax_rotation: i64,
    /// Namelist buffer entry `relax_omega_max_yrs_dt` (`star_job_ctrls_io.f90:221`).
    pub relax_omega_max_yrs_dt: f64,
    /// Namelist buffer entry `set_uniform_initial_composition` (`star_job_ctrls_io.f90:223`).
    pub set_uniform_initial_composition: bool,
    /// Namelist buffer entry `initial_h1` (`star_job_ctrls_io.f90:224`).
    pub initial_h1: f64,
    /// Namelist buffer entry `initial_h2` (`star_job_ctrls_io.f90:224`).
    pub initial_h2: f64,
    /// Namelist buffer entry `initial_he3` (`star_job_ctrls_io.f90:224`).
    pub initial_he3: f64,
    /// Namelist buffer entry `initial_he4` (`star_job_ctrls_io.f90:224`).
    pub initial_he4: f64,
    /// Namelist buffer entry `initial_zfracs` (`star_job_ctrls_io.f90:225`).
    pub initial_zfracs: i64,
    /// Namelist buffer entry `dump_missing_metals_into_heaviest` (`star_job_ctrls_io.f90:226`).
    pub dump_missing_metals_into_heaviest: bool,
    /// Namelist buffer entry `relax_initial_composition` (`star_job_ctrls_io.f90:237`).
    pub relax_initial_composition: bool,
    /// Namelist buffer entry `relax_initial_to_xaccrete` (`star_job_ctrls_io.f90:237`).
    pub relax_initial_to_xaccrete: bool,
    /// Namelist buffer entry `relax_composition_filename` (`star_job_ctrls_io.f90:238`).
    pub relax_composition_filename: String,
    /// Namelist buffer entry `num_steps_to_relax_composition` (`star_job_ctrls_io.f90:239`).
    pub num_steps_to_relax_composition: i64,
    /// Namelist buffer entry `timescale_for_relax_composition` (`star_job_ctrls_io.f90:240`).
    pub timescale_for_relax_composition: f64,
    /// Namelist buffer entry `relax_initial_angular_momentum` (`star_job_ctrls_io.f90:254`).
    pub relax_initial_angular_momentum: bool,
    /// Namelist buffer entry `max_steps_to_relax_angular_momentum` (`star_job_ctrls_io.f90:256`).
    pub max_steps_to_relax_angular_momentum: i64,
    /// Namelist buffer entry `timescale_for_relax_angular_momentum` (`star_job_ctrls_io.f90:257`).
    pub timescale_for_relax_angular_momentum: f64,
    /// Namelist buffer entry `max_dt_for_relax_angular_momentum` (`star_job_ctrls_io.f90:258`).
    pub max_dt_for_relax_angular_momentum: f64,
    /// Namelist buffer entry `relax_angular_momentum_constant_omega_center` (`star_job_ctrls_io.f90:260`).
    pub relax_angular_momentum_constant_omega_center: bool,
    /// Namelist buffer entry `num_timescales_for_relax_angular_momentum` (`star_job_ctrls_io.f90:259`).
    pub num_timescales_for_relax_angular_momentum: f64,
    /// Namelist buffer entry `relax_angular_momentum_filename` (`star_job_ctrls_io.f90:255`).
    pub relax_angular_momentum_filename: String,
    /// Namelist buffer entry `relax_initial_entropy` (`star_job_ctrls_io.f90:262`).
    pub relax_initial_entropy: bool,
    /// Namelist buffer entry `max_steps_to_relax_entropy` (`star_job_ctrls_io.f90:263`).
    pub max_steps_to_relax_entropy: i64,
    /// Namelist buffer entry `timescale_for_relax_entropy` (`star_job_ctrls_io.f90:264`).
    pub timescale_for_relax_entropy: f64,
    /// Namelist buffer entry `max_dt_for_relax_entropy` (`star_job_ctrls_io.f90:265`).
    pub max_dt_for_relax_entropy: f64,
    /// Namelist buffer entry `num_timescales_for_relax_entropy` (`star_job_ctrls_io.f90:266`).
    pub num_timescales_for_relax_entropy: f64,
    /// Namelist buffer entry `relax_entropy_filename` (`star_job_ctrls_io.f90:267`).
    pub relax_entropy_filename: String,
    /// Namelist buffer entry `get_entropy_for_relax_from_eos` (`star_job_ctrls_io.f90:268`).
    pub get_entropy_for_relax_from_eos: String,
    /// Namelist buffer entry `report_cell_for_xm` (`star_job_ctrls_io.f90:242`).
    pub report_cell_for_xm: f64,
    /// Namelist buffer entry `set_to_xa_for_accretion` (`star_job_ctrls_io.f90:243`).
    pub set_to_xa_for_accretion: bool,
    /// Namelist buffer entry `set_initial_to_xa_for_accretion` (`star_job_ctrls_io.f90:243`).
    pub set_initial_to_xa_for_accretion: bool,
    /// Namelist buffer entry `set_nzlo` (`star_job_ctrls_io.f90:244`).
    pub set_nzlo: i64,
    /// Namelist buffer entry `set_nzhi` (`star_job_ctrls_io.f90:244`).
    pub set_nzhi: i64,
    /// Namelist buffer entry `change_Y` (`star_job_ctrls_io.f90:246`).
    pub change_y: bool,
    /// Namelist buffer entry `change_initial_Y` (`star_job_ctrls_io.f90:246`).
    pub change_initial_y: bool,
    /// Namelist buffer entry `relax_Y` (`star_job_ctrls_io.f90:247`).
    pub relax_y: bool,
    /// Namelist buffer entry `relax_initial_Y` (`star_job_ctrls_io.f90:247`).
    pub relax_initial_y: bool,
    /// Namelist buffer entry `relax_Y_minq` (`star_job_ctrls_io.f90:248`).
    pub relax_y_minq: f64,
    /// Namelist buffer entry `relax_Y_maxq` (`star_job_ctrls_io.f90:248`).
    pub relax_y_maxq: f64,
    /// Namelist buffer entry `new_Y` (`star_job_ctrls_io.f90:248`).
    pub new_y: f64,
    /// Namelist buffer entry `change_Z` (`star_job_ctrls_io.f90:250`).
    pub change_z: bool,
    /// Namelist buffer entry `change_initial_Z` (`star_job_ctrls_io.f90:250`).
    pub change_initial_z: bool,
    /// Namelist buffer entry `relax_Z` (`star_job_ctrls_io.f90:251`).
    pub relax_z: bool,
    /// Namelist buffer entry `relax_initial_Z` (`star_job_ctrls_io.f90:251`).
    pub relax_initial_z: bool,
    /// Namelist buffer entry `relax_Z_minq` (`star_job_ctrls_io.f90:252`).
    pub relax_z_minq: f64,
    /// Namelist buffer entry `relax_Z_maxq` (`star_job_ctrls_io.f90:252`).
    pub relax_z_maxq: f64,
    /// Namelist buffer entry `new_Z` (`star_job_ctrls_io.f90:252`).
    pub new_z: f64,
    /// Namelist buffer entry `steps_to_take_before_terminate` (`star_job_ctrls_io.f90:270`).
    pub steps_to_take_before_terminate: i64,
    /// Namelist buffer entry `stop_if_this_file_exists` (`star_job_ctrls_io.f90:271`).
    pub stop_if_this_file_exists: String,
    /// Namelist buffer entry `set_initial_age` (`star_job_ctrls_io.f90:273`).
    pub set_initial_age: bool,
    /// Namelist buffer entry `initial_age` (`star_job_ctrls_io.f90:274`).
    pub initial_age: f64,
    /// Namelist buffer entry `set_initial_model_number` (`star_job_ctrls_io.f90:276`).
    pub set_initial_model_number: bool,
    /// Namelist buffer entry `initial_model_number` (`star_job_ctrls_io.f90:277`).
    pub initial_model_number: i64,
    /// Namelist buffer entry `set_initial_number_retries` (`star_job_ctrls_io.f90:279`).
    pub set_initial_number_retries: bool,
    /// Namelist buffer entry `initial_number_retries` (`star_job_ctrls_io.f90:280`).
    pub initial_number_retries: i64,
    /// Namelist buffer entry `set_initial_dt` (`star_job_ctrls_io.f90:282`).
    pub set_initial_dt: bool,
    /// Namelist buffer entry `limit_initial_dt` (`star_job_ctrls_io.f90:282`).
    pub limit_initial_dt: bool,
    /// Namelist buffer entry `years_for_initial_dt` (`star_job_ctrls_io.f90:283`).
    pub years_for_initial_dt: f64,
    /// Namelist buffer entry `seconds_for_initial_dt` (`star_job_ctrls_io.f90:283`).
    pub seconds_for_initial_dt: f64,
    /// Namelist buffer entry `set_initial_cumulative_energy_error` (`star_job_ctrls_io.f90:285`).
    pub set_initial_cumulative_energy_error: bool,
    /// Namelist buffer entry `set_cumulative_energy_error` (`star_job_ctrls_io.f90:285`).
    pub set_cumulative_energy_error: bool,
    /// Namelist buffer entry `set_cumulative_energy_error_at_step` (`star_job_ctrls_io.f90:287`).
    pub set_cumulative_energy_error_at_step: i64,
    /// Namelist buffer entry `set_cumulative_energy_error_each_step_if_age_less_than` (`star_job_ctrls_io.f90:288`).
    pub set_cumulative_energy_error_each_step_if_age_less_than: f64,
    /// Namelist buffer entry `set_cumulative_energy_error_each_relax` (`star_job_ctrls_io.f90:285`).
    pub set_cumulative_energy_error_each_relax: bool,
    /// Namelist buffer entry `new_cumulative_energy_error` (`star_job_ctrls_io.f90:288`).
    pub new_cumulative_energy_error: f64,
    /// Namelist buffer entry `change_net` (`star_job_ctrls_io.f90:291`).
    pub change_net: bool,
    /// Namelist buffer entry `change_initial_net` (`star_job_ctrls_io.f90:291`).
    pub change_initial_net: bool,
    /// Namelist buffer entry `new_net_name` (`star_job_ctrls_io.f90:294`).
    pub new_net_name: String,
    /// Namelist buffer entry `change_small_net` (`star_job_ctrls_io.f90:292`).
    pub change_small_net: bool,
    /// Namelist buffer entry `change_initial_small_net` (`star_job_ctrls_io.f90:292`).
    pub change_initial_small_net: bool,
    /// Namelist buffer entry `new_small_net_name` (`star_job_ctrls_io.f90:294`).
    pub new_small_net_name: String,
    /// Namelist buffer entry `h_he_net` (`star_job_ctrls_io.f90:294`).
    pub h_he_net: String,
    /// Namelist buffer entry `co_net` (`star_job_ctrls_io.f90:294`).
    pub co_net: String,
    /// Namelist buffer entry `adv_net` (`star_job_ctrls_io.f90:294`).
    pub adv_net: String,
    /// Namelist buffer entry `adjust_abundances_for_new_isos` (`star_job_ctrls_io.f90:293`).
    pub adjust_abundances_for_new_isos: bool,
    /// Namelist buffer entry `set_uniform_xa_from_file` (`star_job_ctrls_io.f90:297`).
    pub set_uniform_xa_from_file: bool,
    /// Namelist buffer entry `set_uniform_initial_xa_from_file` (`star_job_ctrls_io.f90:297`).
    pub set_uniform_initial_xa_from_file: bool,
    /// Namelist buffer entry `file_for_uniform_xa` (`star_job_ctrls_io.f90:298`).
    pub file_for_uniform_xa: String,
    /// Namelist buffer entry `mix_section` (`star_job_ctrls_io.f90:300`).
    pub mix_section: bool,
    /// Namelist buffer entry `mix_initial_section` (`star_job_ctrls_io.f90:300`).
    pub mix_initial_section: bool,
    /// Namelist buffer entry `mix_section_nzlo` (`star_job_ctrls_io.f90:301`).
    pub mix_section_nzlo: i64,
    /// Namelist buffer entry `mix_section_nzhi` (`star_job_ctrls_io.f90:301`).
    pub mix_section_nzhi: i64,
    /// Namelist buffer entry `T9_weaklib_full_off` (`star_job_ctrls_io.f90:304`).
    pub t9_weaklib_full_off: f64,
    /// Namelist buffer entry `T9_weaklib_full_on` (`star_job_ctrls_io.f90:304`).
    pub t9_weaklib_full_on: f64,
    /// Namelist buffer entry `weaklib_blend_hi_Z` (`star_job_ctrls_io.f90:303`).
    pub weaklib_blend_hi_z: i64,
    /// Namelist buffer entry `T9_weaklib_full_off_hi_Z` (`star_job_ctrls_io.f90:304`).
    pub t9_weaklib_full_off_hi_z: f64,
    /// Namelist buffer entry `T9_weaklib_full_on_hi_Z` (`star_job_ctrls_io.f90:304`).
    pub t9_weaklib_full_on_hi_z: f64,
    /// Namelist buffer entry `use_suzuki_weak_rates` (`star_job_ctrls_io.f90:308`).
    pub use_suzuki_weak_rates: bool,
    /// Namelist buffer entry `use_3a_fl87` (`star_job_ctrls_io.f90:308`).
    pub use_3a_fl87: bool,
    /// Namelist buffer entry `use_special_weak_rates` (`star_job_ctrls_io.f90:310`).
    pub use_special_weak_rates: bool,
    /// Namelist buffer entry `special_weak_states_file` (`star_job_ctrls_io.f90:311`).
    pub special_weak_states_file: String,
    /// Namelist buffer entry `special_weak_transitions_file` (`star_job_ctrls_io.f90:311`).
    pub special_weak_transitions_file: String,
    /// Namelist buffer entry `ion_coulomb_corrections` (`star_job_ctrls_io.f90:312`).
    pub ion_coulomb_corrections: String,
    /// Namelist buffer entry `electron_coulomb_corrections` (`star_job_ctrls_io.f90:312`).
    pub electron_coulomb_corrections: String,
    /// Namelist buffer entry `mix_envelope_down_to_T` (`star_job_ctrls_io.f90:314`).
    pub mix_envelope_down_to_t: f64,
    /// Namelist buffer entry `mix_initial_envelope_down_to_T` (`star_job_ctrls_io.f90:314`).
    pub mix_initial_envelope_down_to_t: f64,
    /// Namelist buffer entry `auto_extend_net` (`star_job_ctrls_io.f90:316`).
    pub auto_extend_net: bool,
    /// Namelist buffer entry `enable_adaptive_network` (`star_job_ctrls_io.f90:318`).
    pub enable_adaptive_network: bool,
    /// Namelist buffer entry `min_x_for_keep` (`star_job_ctrls_io.f90:319`).
    pub min_x_for_keep: f64,
    /// Namelist buffer entry `min_x_for_n` (`star_job_ctrls_io.f90:319`).
    pub min_x_for_n: f64,
    /// Namelist buffer entry `min_x_for_add` (`star_job_ctrls_io.f90:319`).
    pub min_x_for_add: f64,
    /// Namelist buffer entry `max_Z_for_add` (`star_job_ctrls_io.f90:319`).
    pub max_z_for_add: f64,
    /// Namelist buffer entry `max_N_for_add` (`star_job_ctrls_io.f90:319`).
    pub max_n_for_add: f64,
    /// Namelist buffer entry `max_A_for_add` (`star_job_ctrls_io.f90:319`).
    pub max_a_for_add: f64,
    /// Namelist buffer entry `save_model_number` (`star_job_ctrls_io.f90:322`).
    pub save_model_number: i64,
    /// Namelist buffer entry `save_model_filename` (`star_job_ctrls_io.f90:323`).
    pub save_model_filename: String,
    /// Namelist buffer entry `save_model_when_terminate` (`star_job_ctrls_io.f90:324`).
    pub save_model_when_terminate: bool,
    /// Namelist buffer entry `required_termination_code_string` (`star_job_ctrls_io.f90:326`).
    pub required_termination_code_string: Vec<String>,
    /// Namelist buffer entry `profile_starting_model` (`star_job_ctrls_io.f90:328`).
    pub profile_starting_model: bool,
    /// Namelist buffer entry `profile_model_number` (`star_job_ctrls_io.f90:329`).
    pub profile_model_number: i64,
    /// Namelist buffer entry `report_retries` (`star_job_ctrls_io.f90:331`).
    pub report_retries: bool,
    /// Namelist buffer entry `net_reaction_filename` (`star_job_ctrls_io.f90:333`).
    pub net_reaction_filename: String,
    /// Namelist buffer entry `jina_reaclib_filename` (`star_job_ctrls_io.f90:333`).
    pub jina_reaclib_filename: String,
    /// Namelist buffer entry `jina_reaclib_min_T9` (`star_job_ctrls_io.f90:334`).
    pub jina_reaclib_min_t9: f64,
    /// Namelist buffer entry `rate_tables_dir` (`star_job_ctrls_io.f90:336`).
    pub rate_tables_dir: String,
    /// Namelist buffer entry `rate_cache_suffix` (`star_job_ctrls_io.f90:336`).
    pub rate_cache_suffix: String,
    /// Namelist buffer entry `read_extra_star_job_inlist` (`star_job_ctrls_io.f90:338`).
    pub read_extra_star_job_inlist: Vec<bool>,
    /// Namelist buffer entry `extra_star_job_inlist_name` (`star_job_ctrls_io.f90:339`).
    pub extra_star_job_inlist_name: Vec<String>,
    /// Namelist buffer entry `set_abundance_nzlo` (`star_job_ctrls_io.f90:231`).
    pub set_abundance_nzlo: i64,
    /// Namelist buffer entry `set_abundance_nzhi` (`star_job_ctrls_io.f90:231`).
    pub set_abundance_nzhi: i64,
    /// Namelist buffer entry `set_abundance` (`star_job_ctrls_io.f90:228`).
    pub set_abundance: bool,
    /// Namelist buffer entry `set_initial_abundance` (`star_job_ctrls_io.f90:228`).
    pub set_initial_abundance: bool,
    /// Namelist buffer entry `chem_name` (`star_job_ctrls_io.f90:229`).
    pub chem_name: String,
    /// Namelist buffer entry `new_frac` (`star_job_ctrls_io.f90:230`).
    pub new_frac: f64,
    /// Namelist buffer entry `replace_element` (`star_job_ctrls_io.f90:233`).
    pub replace_element: bool,
    /// Namelist buffer entry `replace_initial_element` (`star_job_ctrls_io.f90:233`).
    pub replace_initial_element: bool,
    /// Namelist buffer entry `chem_name1` (`star_job_ctrls_io.f90:234`).
    pub chem_name1: String,
    /// Namelist buffer entry `chem_name2` (`star_job_ctrls_io.f90:234`).
    pub chem_name2: String,
    /// Namelist buffer entry `replace_element_nzlo` (`star_job_ctrls_io.f90:235`).
    pub replace_element_nzlo: i64,
    /// Namelist buffer entry `replace_element_nzhi` (`star_job_ctrls_io.f90:235`).
    pub replace_element_nzhi: i64,
    /// Namelist buffer entry `do_special_test` (`star_job_ctrls_io.f90:361`).
    pub do_special_test: bool,
    /// Namelist buffer entry `save_pulse_data_for_model_number` (`star_job_ctrls_io.f90:341`).
    pub save_pulse_data_for_model_number: i64,
    /// Namelist buffer entry `save_pulse_data_when_terminate` (`star_job_ctrls_io.f90:342`).
    pub save_pulse_data_when_terminate: bool,
    /// Namelist buffer entry `save_pulse_data_filename` (`star_job_ctrls_io.f90:343`).
    pub save_pulse_data_filename: String,
    /// Namelist buffer entry `chem_isotopes_filename` (`star_job_ctrls_io.f90:345`).
    pub chem_isotopes_filename: String,
    /// Namelist buffer entry `ionization_file_prefix` (`star_job_ctrls_io.f90:347`).
    pub ionization_file_prefix: String,
    /// Namelist buffer entry `ionization_Z1_suffix` (`star_job_ctrls_io.f90:347`).
    pub ionization_z1_suffix: String,
    /// Namelist buffer entry `extras_lipar` (`star_job_ctrls_io.f90:349`).
    pub extras_lipar: i64,
    /// Namelist buffer entry `extras_lrpar` (`star_job_ctrls_io.f90:349`).
    pub extras_lrpar: i64,
    /// Namelist buffer entry `extras_lcpar` (`star_job_ctrls_io.f90:349`).
    pub extras_lcpar: i64,
    /// Namelist buffer entry `extras_llpar` (`star_job_ctrls_io.f90:349`).
    pub extras_llpar: i64,
    /// Namelist buffer entry `extras_ipar` (`star_job_ctrls_io.f90:350`).
    pub extras_ipar: Vec<i64>,
    /// Namelist buffer entry `extras_rpar` (`star_job_ctrls_io.f90:351`).
    pub extras_rpar: Vec<f64>,
    /// Namelist buffer entry `extras_cpar` (`star_job_ctrls_io.f90:352`).
    pub extras_cpar: Vec<String>,
    /// Namelist buffer entry `extras_lpar` (`star_job_ctrls_io.f90:353`).
    pub extras_lpar: Vec<bool>,
    /// Namelist buffer entry `num_special_rate_factors` (`star_job_ctrls_io.f90:355`).
    pub num_special_rate_factors: i64,
    /// Namelist buffer entry `special_rate_factor` (`star_job_ctrls_io.f90:356`).
    pub special_rate_factor: Vec<f64>,
    /// Namelist buffer entry `filename_of_special_rate` (`star_job_ctrls_io.f90:359`).
    pub filename_of_special_rate: Vec<String>,
    /// Namelist buffer entry `reaction_for_special_factor` (`star_job_ctrls_io.f90:357`).
    pub reaction_for_special_factor: Vec<String>,
    /// Namelist buffer entry `warn_run_star_extras` (`star_job_ctrls_io.f90:363`).
    pub warn_run_star_extras: bool,
    /// Namelist buffer entry `report_garbage_collection` (`star_job_ctrls_io.f90:366`).
    pub report_garbage_collection: bool,
    /// Namelist buffer entry `num_steps_for_garbage_collection` (`star_job_ctrls_io.f90:367`).
    pub num_steps_for_garbage_collection: i64,
}

impl Default for StarJobNamelistBuffer {
    fn default() -> Self {
        Self {
            mesa_dir: String::new(),
            eosdt_cache_dir: String::new(),
            ionization_cache_dir: String::new(),
            kap_cache_dir: String::new(),
            rates_cache_dir: String::new(),
            pause_before_terminate: false,
            profile_columns_file: String::new(),
            history_columns_file: String::new(),
            show_log_description_at_start: true,
            list_net_reactions: false,
            show_net_reactions_info: false,
            show_net_species_info: false,
            first_model_for_timing: -1,
            steps_before_start_timing: -1,
            show_eqns_and_vars_names: false,
            pgstar_flag: false,
            disable_pgstar_during_relax_flag: true,
            clear_initial_pgstar_history: true,
            clear_pgstar_history: false,
            save_pgstar_files_when_terminate: false,
            save_photo_when_terminate: true,
            load_saved_photo: false,
            saved_photo_name: String::from("undefined"),
            save_photo_filename: String::new(),
            save_photo_number: -1,
            write_profile_when_terminate: false,
            show_retry_counts_when_terminate: true,
            show_timestep_limit_counts_when_terminate: true,
            filename_for_profile_when_terminate: String::new(),
            create_pre_main_sequence_model: false,
            pre_ms_relax_to_start_radiative_core: true,
            pre_ms_relax_num_steps: 300,
            pre_ms_min_steps_before_check_radiative_core: 50,
            pre_ms_check_radiative_core_start: 1e-6,
            pre_ms_check_radiative_core_stop: 1e-3,
            pre_ms_check_radiative_core_lnuc_div_l_limit: 0.1e0,
            pre_ms_check_radiative_core_min_mass: 0.3e0,
            pre_ms_t_c: 3e5,
            pre_ms_guess_rho_c: 0.0,
            pre_ms_d_log10_p: 0.0,
            pre_ms_logt_surf_limit: 3.7e0,
            pre_ms_logp_surf_limit: 3.5e0,
            create_initial_model: false,
            initial_model_relax_num_steps: 10,
            radius_in_cm_for_create_initial_model: 0.0,
            mass_in_gm_for_create_initial_model: 0.0,
            center_logp_1st_try_for_create_initial_model: 10.9e0,
            entropy_1st_try_for_create_initial_model: 11.5e0,
            abs_e01_tolerance_for_create_initial_model: 1e-4,
            abs_e02_tolerance_for_create_initial_model: 1e-4,
            max_tries_for_create_initial_model: 100,
            initial_model_eps: 0.05e0,
            save_star_job_namelist: false,
            star_job_namelist_name: String::new(),
            echo_at_start: String::new(),
            echo_at_end: String::new(),
            load_saved_model: false,
            load_model_filename: String::from("undefined"),
            create_merger_model: false,
            saved_model_for_merger_1: String::from("undefined"),
            saved_model_for_merger_2: String::from("undefined"),
            set_max_dt_to_frac_lifetime: false,
            max_frac_of_lifetime_per_step: -1.0,
            astero_just_call_my_extras_check_model: false,
            relax_mass: false,
            relax_initial_mass: false,
            new_mass: -1.0,
            lg_max_abs_mdot: -100.0,
            relax_mass_to_remove_h_env: false,
            relax_initial_mass_to_remove_h_env: false,
            extra_mass_retained_by_remove_h_env: 5e-3,
            relax_mass_scale: false,
            relax_initial_mass_scale: false,
            dlgm_per_step: 1e-3,
            relax_m_center_dt: 3.1558149984e1,
            change_mass_years_for_dt: 1.0,
            relax_m_center: false,
            relax_initial_m_center: false,
            relax_core: false,
            relax_initial_core: false,
            new_core_mass: 0.0,
            dlg_core_mass_per_step: 1e-3,
            relax_core_years_for_dt: 1.0,
            core_avg_rho: 10.0,
            core_avg_eps: 1e-6,
            relax_r_center: false,
            relax_initial_r_center: false,
            new_r_center: 0.0,
            dlgr_per_step: 3e-3,
            relax_r_center_dt: 3.1558149984e1,
            set_v_center: false,
            set_initial_v_center: false,
            relax_v_center: false,
            relax_initial_v_center: false,
            new_v_center: 0.0,
            dv_per_step: 0.0,
            relax_v_center_dt: 0.0,
            zero_alpha_rti: false,
            zero_initial_alpha_rti: false,
            set_l_center: false,
            set_initial_l_center: false,
            relax_l_center: false,
            relax_initial_l_center: false,
            new_l_center: 0.0,
            dlgl_per_step: 5e-2,
            relax_l_center_dt: 3.1558149984e1,
            remove_center_at_cell_k: 0,
            remove_center_by_temperature: 0.0,
            remove_center_by_mass_fraction_q: 0.0,
            remove_center_by_delta_mass_gm: 0.0,
            remove_center_by_delta_mass_msun: 0.0,
            remove_center_by_mass_gm: 0.0,
            remove_center_by_mass_msun: 0.0,
            remove_center_by_radius_cm: 0.0,
            remove_center_by_radius_rsun: 0.0,
            remove_center_by_he4: 0.0,
            remove_center_by_c12_o16: 0.0,
            remove_center_by_si28: 0.0,
            remove_center_to_reduce_co56_ni56: 0.0,
            remove_center_by_ye: 0.0,
            remove_center_by_entropy: 0.0,
            remove_center_by_infall_kms: 0.0,
            remove_center_at_inner_max_abs_v: false,
            remove_fe_core: false,
            remove_fallback_at_each_step: false,
            fallback_check_total_energy: false,
            remove_fallback_speed_limit: 0.1e0,
            remove_center_set_zero_v_center: false,
            limit_center_logp_at_each_step: -1e99,
            remove_center_adjust_l_center: true,
            remove_center_logrho_limit: -1e99,
            remove_initial_center_at_cell_k: 0,
            remove_initial_center_by_temperature: 0.0,
            remove_initial_center_by_mass_fraction_q: 0.0,
            remove_initial_center_by_delta_mass_gm: 0.0,
            remove_initial_center_by_delta_mass_msun: 0.0,
            remove_initial_center_by_mass_gm: 0.0,
            remove_initial_center_by_mass_msun: 0.0,
            remove_initial_center_by_radius_cm: 0.0,
            remove_initial_center_by_radius_rsun: 0.0,
            remove_initial_center_by_he4: 0.0,
            remove_initial_center_by_c12_o16: 0.0,
            remove_initial_center_by_si28: 0.0,
            remove_initial_center_to_reduce_co56_ni56: 0.0,
            remove_initial_center_by_ye: 0.0,
            remove_initial_center_by_entropy: 0.0,
            remove_initial_center_by_infall_kms: 0.0,
            remove_initial_center_at_inner_max_abs_v: false,
            remove_initial_fe_core: false,
            zero_initial_inner_v_by_mass_msun: 0.0,
            zero_inner_v_by_mass_msun: 0.0,
            remove_surface_at_cell_k: 0,
            remove_surface_at_he_core_boundary: 0.0,
            remove_surface_by_optical_depth: 0.0,
            remove_surface_by_density: 0.0,
            remove_surface_by_pressure: 0.0,
            remove_surface_by_mass_fraction_q: 0.0,
            remove_surface_by_mass_gm: 0.0,
            remove_surface_by_radius_cm: 0.0,
            remove_surface_by_mass_msun: 0.0,
            remove_surface_by_radius_rsun: 0.0,
            remove_surface_by_v_surf_km_s: 0.0,
            remove_surface_by_v_surf_div_cs: 0.0,
            remove_surface_by_v_surf_div_v_escape: 0.0,
            min_q_for_remove_surface_by_v_surf_div_v_escape: 0e0,
            max_q_for_remove_surface_by_v_surf_div_v_escape: 1e0,
            remove_surface_do_jrot: false,
            remove_surface_do_entropy: true,
            remove_surface_turn_off_energy_sources_and_sinks: true,
            remove_surface_by_relax_to_star_cut: false,
            remove_initial_surface_at_cell_k: 0,
            remove_initial_surface_at_he_core_boundary: 0.0,
            remove_initial_surface_by_optical_depth: 0.0,
            remove_initial_surface_by_density: 0.0,
            remove_initial_surface_by_pressure: 0.0,
            remove_initial_surface_by_mass_fraction_q: 0.0,
            remove_initial_surface_by_mass_gm: 0.0,
            remove_initial_surface_by_radius_cm: 0.0,
            remove_initial_surface_by_mass_msun: 0.0,
            remove_initial_surface_by_radius_rsun: 0.0,
            remove_initial_surface_by_v_surf_km_s: 0.0,
            remove_initial_surface_by_v_surf_div_cs: 0.0,
            remove_initial_surface_by_v_surf_div_v_escape: 0.0,
            report_mass_not_fe56: false,
            relax_dxdt_nuc_factor: false,
            relax_initial_dxdt_nuc_factor: false,
            new_dxdt_nuc_factor: 0.0,
            dxdt_nuc_factor_multiplier: 0.0,
            relax_eps_nuc_factor: false,
            relax_initial_eps_nuc_factor: false,
            new_eps_nuc_factor: 0.0,
            eps_nuc_factor_multiplier: 0.0,
            relax_opacity_max: false,
            relax_initial_opacity_max: false,
            new_opacity_max: 0.0,
            opacity_max_multiplier: 0.0,
            relax_max_surf_dq: false,
            relax_initial_max_surf_dq: false,
            new_max_surf_dq: 0.0,
            max_surf_dq_multiplier: 0.0,
            relax_tau_factor: false,
            relax_initial_tau_factor: false,
            set_tau_factor: false,
            set_initial_tau_factor: false,
            relax_to_this_tau_factor: -1.0,
            set_to_this_tau_factor: -1.0,
            dlogtau_factor: 0.1e0,
            set_tau_factor_after_core_he_burn: -1.0,
            set_tau_factor_after_core_c_burn: -1.0,
            relax_tau_factor_after_core_he_burn: -1.0,
            relax_tau_factor_after_core_c_burn: -1.0,
            relax_to_this_opacity_factor: -1.0,
            d_opacity_factor: 0.1e0,
            relax_opacity_factor: false,
            relax_initial_opacity_factor: false,
            adjust_tau_factor_to_surf_density: false,
            base_for_adjust_tau_factor_to_surf_density: 0e0,
            relax_tsurf_factor: false,
            relax_initial_tsurf_factor: false,
            set_tsurf_factor: false,
            set_initial_tsurf_factor: false,
            relax_to_this_tsurf_factor: -1.0,
            set_to_this_tsurf_factor: -1.0,
            dlogtsurf_factor: 0.1e0,
            relax_irradiation: false,
            relax_initial_irradiation: false,
            set_irradiation: false,
            set_initial_irradiation: false,
            relax_irradiation_min_steps: 0,
            relax_to_this_irrad_flux: 0.0,
            set_to_this_irrad_flux: 0.0,
            irrad_col_depth: -1.0,
            relax_irradiation_max_yrs_dt: -1.0,
            relax_mass_change: false,
            relax_initial_mass_change: false,
            relax_mass_change_min_steps: 10,
            relax_mass_change_max_yrs_dt: 10.0,
            relax_mass_change_init_mdot: 0.0,
            relax_mass_change_final_mdot: 0.0,
            change_rti_flag: false,
            change_initial_rti_flag: false,
            new_rti_flag: false,
            change_rsp_flag: false,
            change_initial_rsp_flag: false,
            new_rsp_flag: false,
            change_rsp2_flag: false,
            change_initial_rsp2_flag: false,
            change_rsp2_flag_at_model_number: -111,
            new_rsp2_flag: false,
            create_rsp2_model: false,
            change_w_div_wc_flag: false,
            change_initial_w_div_wc_flag: false,
            new_w_div_wc_flag: false,
            change_j_rot_flag: false,
            change_initial_j_rot_flag: false,
            new_j_rot_flag: false,
            create_rsp_model: false,
            change_v_flag: false,
            change_initial_v_flag: false,
            new_v_flag: false,
            change_d_omega_flag: false,
            change_initial_d_omega_flag: false,
            new_d_omega_flag: false,
            change_am_nu_rot_flag: false,
            change_initial_am_nu_rot_flag: false,
            new_am_nu_rot_flag: false,
            use_d_omega_for_am_nu_rot: true,
            change_u_flag: false,
            change_initial_u_flag: false,
            new_u_flag: false,
            change_reconstruction_flag: false,
            change_initial_reconstruction_flag: false,
            new_reconstruction_flag: false,
            center_ye_limit_for_v_flag: 0.45e0,
            change_rotation_flag: false,
            change_initial_rotation_flag: false,
            new_rotation_flag: false,
            use_w_div_wc_flag_with_rotation: false,
            use_j_rot_flag_with_rotation: false,
            set_omega: false,
            set_initial_omega: false,
            set_omega_step_limit: -1,
            set_near_zams_omega_steps: -1,
            new_omega: 0.0,
            set_omega_div_omega_crit: false,
            set_initial_omega_div_omega_crit: false,
            set_omega_div_omega_crit_step_limit: -1,
            set_near_zams_omega_div_omega_crit_steps: -1,
            new_omega_div_omega_crit: 0.0,
            set_surface_rotation_v: false,
            set_initial_surface_rotation_v: false,
            set_surf_rotation_v_step_limit: -1,
            set_near_zams_surface_rotation_v_steps: -1,
            new_surface_rotation_v: 0.0,
            relax_omega: false,
            relax_initial_omega: false,
            near_zams_relax_omega: false,
            relax_omega_div_omega_crit: false,
            relax_initial_omega_div_omega_crit: false,
            near_zams_relax_omega_div_omega_crit: false,
            relax_surface_rotation_v: false,
            relax_initial_surface_rotation_v: false,
            near_zams_relax_initial_surface_rotation_v: false,
            num_steps_to_relax_rotation: 100,
            relax_omega_max_yrs_dt: 1e9,
            set_uniform_initial_composition: false,
            initial_h1: -1.0,
            initial_h2: -1.0,
            initial_he3: -1.0,
            initial_he4: -1.0,
            initial_zfracs: 3,
            dump_missing_metals_into_heaviest: true,
            relax_initial_composition: false,
            relax_initial_to_xaccrete: false,
            relax_composition_filename: String::new(),
            num_steps_to_relax_composition: 100,
            timescale_for_relax_composition: -1e0,
            relax_initial_angular_momentum: false,
            max_steps_to_relax_angular_momentum: 1000,
            timescale_for_relax_angular_momentum: 1e-10,
            max_dt_for_relax_angular_momentum: 1e-9,
            relax_angular_momentum_constant_omega_center: true,
            num_timescales_for_relax_angular_momentum: 1000.0,
            relax_angular_momentum_filename: String::new(),
            relax_initial_entropy: false,
            max_steps_to_relax_entropy: 1000,
            timescale_for_relax_entropy: 1e-9,
            max_dt_for_relax_entropy: 1e-9,
            num_timescales_for_relax_entropy: 100.0,
            relax_entropy_filename: String::new(),
            get_entropy_for_relax_from_eos: String::new(),
            report_cell_for_xm: -1.0,
            set_to_xa_for_accretion: false,
            set_initial_to_xa_for_accretion: false,
            set_nzlo: -1,
            set_nzhi: -1,
            change_y: false,
            change_initial_y: false,
            relax_y: false,
            relax_initial_y: false,
            relax_y_minq: 0e0,
            relax_y_maxq: 1e0,
            new_y: -1.0,
            change_z: false,
            change_initial_z: false,
            relax_z: false,
            relax_initial_z: false,
            relax_z_minq: 0e0,
            relax_z_maxq: 1e0,
            new_z: -1.0,
            steps_to_take_before_terminate: -1,
            stop_if_this_file_exists: String::from("stop_if_this_file_exists"),
            set_initial_age: false,
            initial_age: 0.0,
            set_initial_model_number: false,
            initial_model_number: 0,
            set_initial_number_retries: true,
            initial_number_retries: 0,
            set_initial_dt: false,
            limit_initial_dt: false,
            years_for_initial_dt: -1.0,
            seconds_for_initial_dt: -1.0,
            set_initial_cumulative_energy_error: false,
            set_cumulative_energy_error: false,
            set_cumulative_energy_error_at_step: -1,
            set_cumulative_energy_error_each_step_if_age_less_than: -1e99,
            set_cumulative_energy_error_each_relax: true,
            new_cumulative_energy_error: 0e0,
            change_net: false,
            change_initial_net: false,
            new_net_name: String::new(),
            change_small_net: false,
            change_initial_small_net: false,
            new_small_net_name: String::new(),
            h_he_net: String::from("basic.net"),
            co_net: String::from("co_burn.net"),
            adv_net: String::from("approx21.net"),
            adjust_abundances_for_new_isos: true,
            set_uniform_xa_from_file: false,
            set_uniform_initial_xa_from_file: false,
            file_for_uniform_xa: String::new(),
            mix_section: false,
            mix_initial_section: false,
            mix_section_nzlo: -1,
            mix_section_nzhi: -1,
            t9_weaklib_full_off: 0.01e0,
            t9_weaklib_full_on: 0.02e0,
            weaklib_blend_hi_z: 26,
            t9_weaklib_full_off_hi_z: 0.063e0,
            t9_weaklib_full_on_hi_z: 0.073e0,
            use_suzuki_weak_rates: false,
            use_3a_fl87: false,
            use_special_weak_rates: false,
            special_weak_states_file: String::from("special_weak_rates.states"),
            special_weak_transitions_file: String::from(
                "special_weak_rates.transitions",
            ),
            ion_coulomb_corrections: String::from("none"),
            electron_coulomb_corrections: String::from("none"),
            mix_envelope_down_to_t: 0.0,
            mix_initial_envelope_down_to_t: 0.0,
            auto_extend_net: true,
            enable_adaptive_network: false,
            min_x_for_keep: 1e-5,
            min_x_for_n: 1e-4,
            min_x_for_add: 1e-4,
            max_z_for_add: 999.0,
            max_n_for_add: 999.0,
            max_a_for_add: 999.0,
            save_model_number: -111,
            save_model_filename: String::from("undefined"),
            save_model_when_terminate: false,
            required_termination_code_string: vec![String::new(); 9],
            profile_starting_model: false,
            profile_model_number: -1111,
            report_retries: false,
            net_reaction_filename: String::from("reactions.list"),
            jina_reaclib_filename: String::new(),
            jina_reaclib_min_t9: -1.0,
            rate_tables_dir: String::from("rate_tables"),
            rate_cache_suffix: String::new(),
            read_extra_star_job_inlist: vec![false; 5],
            extra_star_job_inlist_name: vec![String::from("undefined"); 5],
            set_abundance_nzlo: -1,
            set_abundance_nzhi: -1,
            set_abundance: false,
            set_initial_abundance: false,
            chem_name: String::from("he3"),
            new_frac: 0.0,
            replace_element: false,
            replace_initial_element: false,
            chem_name1: String::from("he3"),
            chem_name2: String::from("he4"),
            replace_element_nzlo: -1,
            replace_element_nzhi: -1,
            do_special_test: false,
            save_pulse_data_for_model_number: -111,
            save_pulse_data_when_terminate: false,
            save_pulse_data_filename: String::from("undefined"),
            chem_isotopes_filename: String::from("isotopes.data"),
            ionization_file_prefix: String::from("ion"),
            ionization_z1_suffix: String::new(),
            extras_lipar: 0,
            extras_lrpar: 0,
            extras_lcpar: 0,
            extras_llpar: 0,
            extras_ipar: vec![0; 20],
            extras_rpar: vec![0e0; 20],
            extras_cpar: vec![String::new(); 20],
            extras_lpar: vec![false; 20],
            num_special_rate_factors: 0,
            special_rate_factor: vec![1.0; 500],
            filename_of_special_rate: vec![String::new(); 500],
            reaction_for_special_factor: vec![String::new(); 500],
            warn_run_star_extras: true,
            report_garbage_collection: false,
            num_steps_for_garbage_collection: 0,
        }
    }
}

/// Validates `&star_job` output filename invariants corresponding to
/// `check_star_job_controls` (`star/private/star_job_ctrls_io.f90:1134-1158`).
///
/// Reproduces the upstream error check at `star_job_ctrls_io.f90:1149-1156`
/// where empty `save_model_filename` when `save_model_when_terminate = .true.`
/// emits the upstream typo message naming `filename_for_profile_when_terminate`.
pub fn check_star_job_controls(job: &StarJobControls) -> Result<(), StarError> {
    if job.write_profile_when_terminate
        && job
            .filename_for_profile_when_terminate
            .trim_end()
            .is_empty()
    {
        return Err(StarError::InvalidInput(String::from(
            "when write_profile_when_terminate = .true., filename_for_profile_when_terminate must be non empty",
        )));
    }
    if job.save_model_when_terminate
        && job.save_model_filename.trim_end().is_empty()
    {
        return Err(StarError::InvalidInput(String::from(
            "when save_model_when_terminate = .true., filename_for_profile_when_terminate must be non empty",
        )));
    }
    Ok(())
}

/// Copies live [`StarJobControls`], [`Rsp2Controls`], and [`StarJobUnwiredState`]
/// values into [`StarJobNamelistBuffer`] in upstream order
/// (`set_star_job_controls_for_writing`, `star/private/star_job_ctrls_io.f90:1161-1664`).
pub fn set_star_job_controls_for_writing(
    job: &StarJobControls,
    rsp2: &Rsp2Controls,
    unwired: &StarJobUnwiredState,
    nml: &mut StarJobNamelistBuffer,
) {
    nml.mesa_dir.clone_from(&job.mesa_dir); // star_job_ctrls_io.f90:1167
    nml.eosdt_cache_dir.clone_from(&unwired.eosdt_cache_dir); // star_job_ctrls_io.f90:1168
    nml.ionization_cache_dir
        .clone_from(&unwired.ionization_cache_dir); // star_job_ctrls_io.f90:1169
    nml.kap_cache_dir.clone_from(&unwired.kap_cache_dir); // star_job_ctrls_io.f90:1170
    nml.rates_cache_dir.clone_from(&unwired.rates_cache_dir); // star_job_ctrls_io.f90:1171
    nml.pause_before_terminate = unwired.pause_before_terminate; // star_job_ctrls_io.f90:1172
    nml.profile_columns_file
        .clone_from(&job.profile_columns_file); // star_job_ctrls_io.f90:1173
    nml.history_columns_file
        .clone_from(&job.history_columns_file); // star_job_ctrls_io.f90:1174
    nml.show_log_description_at_start = unwired.show_log_description_at_start; // star_job_ctrls_io.f90:1175
    nml.list_net_reactions = unwired.list_net_reactions; // star_job_ctrls_io.f90:1176
    nml.show_net_reactions_info = unwired.show_net_reactions_info; // star_job_ctrls_io.f90:1177
    nml.show_net_species_info = unwired.show_net_species_info; // star_job_ctrls_io.f90:1178
    nml.first_model_for_timing = unwired.first_model_for_timing; // star_job_ctrls_io.f90:1179
    nml.steps_before_start_timing = unwired.steps_before_start_timing; // star_job_ctrls_io.f90:1180
    nml.show_eqns_and_vars_names = unwired.show_eqns_and_vars_names; // star_job_ctrls_io.f90:1181
    nml.pgstar_flag = job.pgstar_flag; // star_job_ctrls_io.f90:1182
    nml.disable_pgstar_during_relax_flag =
        unwired.disable_pgstar_during_relax_flag; // star_job_ctrls_io.f90:1183
    nml.clear_initial_pgstar_history = unwired.clear_initial_pgstar_history; // star_job_ctrls_io.f90:1184
    nml.clear_pgstar_history = unwired.clear_pgstar_history; // star_job_ctrls_io.f90:1185
    nml.save_pgstar_files_when_terminate =
        unwired.save_pgstar_files_when_terminate; // star_job_ctrls_io.f90:1186
    nml.save_photo_when_terminate = job.save_photo_when_terminate; // star_job_ctrls_io.f90:1187
    nml.load_saved_photo = unwired.load_saved_photo; // star_job_ctrls_io.f90:1188
    nml.saved_photo_name.clone_from(&unwired.saved_photo_name); // star_job_ctrls_io.f90:1189
    nml.save_photo_filename.clone_from(&job.save_photo_filename); // star_job_ctrls_io.f90:1190
    nml.save_photo_number = job.save_photo_number as i64; // star_job_ctrls_io.f90:1191
    nml.write_profile_when_terminate = job.write_profile_when_terminate; // star_job_ctrls_io.f90:1192
    nml.show_retry_counts_when_terminate =
        unwired.show_retry_counts_when_terminate; // star_job_ctrls_io.f90:1193
    nml.show_timestep_limit_counts_when_terminate =
        unwired.show_timestep_limit_counts_when_terminate; // star_job_ctrls_io.f90:1194
    nml.filename_for_profile_when_terminate
        .clone_from(&job.filename_for_profile_when_terminate); // star_job_ctrls_io.f90:1195
    nml.create_pre_main_sequence_model = job.create_pre_ms_model; // star_job_ctrls_io.f90:1196
    nml.pre_ms_relax_to_start_radiative_core =
        job.pre_ms_relax_to_start_radiative_core; // star_job_ctrls_io.f90:1197
    nml.pre_ms_relax_num_steps = job.pre_ms_relax_num_steps as i64; // star_job_ctrls_io.f90:1198
    nml.pre_ms_min_steps_before_check_radiative_core =
        job.pre_ms_min_steps_before_check_radiative_core as i64; // star_job_ctrls_io.f90:1199
    nml.pre_ms_check_radiative_core_start =
        job.pre_ms_check_radiative_core_start; // star_job_ctrls_io.f90:1200
    nml.pre_ms_check_radiative_core_stop = job.pre_ms_check_radiative_core_stop; // star_job_ctrls_io.f90:1201
    nml.pre_ms_check_radiative_core_lnuc_div_l_limit =
        job.pre_ms_check_radiative_core_lnuc_div_l_limit; // star_job_ctrls_io.f90:1202
    nml.pre_ms_check_radiative_core_min_mass =
        job.pre_ms_check_radiative_core_min_mass; // star_job_ctrls_io.f90:1203
    nml.pre_ms_t_c = job.pre_ms_t_c; // star_job_ctrls_io.f90:1204
    nml.pre_ms_guess_rho_c = job.pre_ms_guess_rho_c; // star_job_ctrls_io.f90:1205
    nml.pre_ms_d_log10_p = job.pre_ms_d_log10_p; // star_job_ctrls_io.f90:1206
    nml.pre_ms_logt_surf_limit = job.pre_ms_log_t_surf_limit; // star_job_ctrls_io.f90:1207
    nml.pre_ms_logp_surf_limit = job.pre_ms_log_p_surf_limit; // star_job_ctrls_io.f90:1208
    nml.create_initial_model = job.create_initial_model; // star_job_ctrls_io.f90:1209
    nml.initial_model_relax_num_steps =
        job.initial_model_relax_num_steps as i64; // star_job_ctrls_io.f90:1210
    nml.radius_in_cm_for_create_initial_model =
        job.radius_in_cm_for_create_initial_model; // star_job_ctrls_io.f90:1211
    nml.mass_in_gm_for_create_initial_model =
        job.mass_in_gm_for_create_initial_model; // star_job_ctrls_io.f90:1212
    nml.center_logp_1st_try_for_create_initial_model =
        job.center_log_p_1st_try_for_create_initial_model; // star_job_ctrls_io.f90:1214
    nml.entropy_1st_try_for_create_initial_model =
        job.entropy_1st_try_for_create_initial_model; // star_job_ctrls_io.f90:1215
    nml.abs_e01_tolerance_for_create_initial_model =
        job.abs_e01_tolerance_for_create_initial_model; // star_job_ctrls_io.f90:1216
    nml.abs_e02_tolerance_for_create_initial_model =
        job.abs_e02_tolerance_for_create_initial_model; // star_job_ctrls_io.f90:1217
    nml.max_tries_for_create_initial_model =
        job.max_tries_for_create_initial_model as i64; // star_job_ctrls_io.f90:1218
    nml.initial_model_eps = job.initial_model_eps; // star_job_ctrls_io.f90:1220
    nml.save_star_job_namelist = unwired.save_star_job_namelist; // star_job_ctrls_io.f90:1221
    nml.star_job_namelist_name
        .clone_from(&unwired.star_job_namelist_name); // star_job_ctrls_io.f90:1222
    nml.echo_at_start.clone_from(&unwired.echo_at_start); // star_job_ctrls_io.f90:1223
    nml.echo_at_end.clone_from(&unwired.echo_at_end); // star_job_ctrls_io.f90:1224
    nml.load_saved_model = job.load_saved_model; // star_job_ctrls_io.f90:1225
    nml.load_model_filename.clone_from(&job.saved_model_name); // star_job_ctrls_io.f90:1226
    nml.create_merger_model = unwired.create_merger_model; // star_job_ctrls_io.f90:1227
    nml.saved_model_for_merger_1
        .clone_from(&unwired.saved_model_for_merger_1); // star_job_ctrls_io.f90:1228
    nml.saved_model_for_merger_2
        .clone_from(&unwired.saved_model_for_merger_2); // star_job_ctrls_io.f90:1229
    nml.set_max_dt_to_frac_lifetime = unwired.set_max_dt_to_frac_lifetime; // star_job_ctrls_io.f90:1230
    nml.max_frac_of_lifetime_per_step = unwired.max_frac_of_lifetime_per_step; // star_job_ctrls_io.f90:1231
    nml.astero_just_call_my_extras_check_model =
        job.astero_just_call_my_extras_check_model; // star_job_ctrls_io.f90:1232
    nml.relax_mass = job.relax_mass; // star_job_ctrls_io.f90:1233
    nml.relax_initial_mass = job.relax_initial_mass; // star_job_ctrls_io.f90:1234
    nml.new_mass = job.new_mass; // star_job_ctrls_io.f90:1235
    nml.lg_max_abs_mdot = job.lg_max_abs_mdot; // star_job_ctrls_io.f90:1236
    nml.relax_mass_to_remove_h_env = job.relax_mass_to_remove_h_env; // star_job_ctrls_io.f90:1237
    nml.relax_initial_mass_to_remove_h_env =
        job.relax_initial_mass_to_remove_h_env; // star_job_ctrls_io.f90:1238
    nml.extra_mass_retained_by_remove_h_env =
        job.extra_mass_retained_by_remove_h_env; // star_job_ctrls_io.f90:1239
    nml.relax_mass_scale = job.relax_mass_scale; // star_job_ctrls_io.f90:1240
    nml.relax_initial_mass_scale = job.relax_initial_mass_scale; // star_job_ctrls_io.f90:1241
    nml.dlgm_per_step = job.dlgm_per_step; // star_job_ctrls_io.f90:1242
    nml.relax_m_center_dt = job.relax_m_center_dt; // star_job_ctrls_io.f90:1244
    nml.change_mass_years_for_dt = job.change_mass_years_for_dt; // star_job_ctrls_io.f90:1245
    nml.relax_m_center = job.relax_m_center; // star_job_ctrls_io.f90:1246
    nml.relax_initial_m_center = job.relax_initial_m_center; // star_job_ctrls_io.f90:1247
    nml.relax_core = job.relax_core; // star_job_ctrls_io.f90:1248
    nml.relax_initial_core = job.relax_initial_core; // star_job_ctrls_io.f90:1249
    nml.new_core_mass = job.new_core_mass; // star_job_ctrls_io.f90:1250
    nml.dlg_core_mass_per_step = job.dlg_core_mass_per_step; // star_job_ctrls_io.f90:1251
    nml.relax_core_years_for_dt = job.relax_core_years_for_dt; // star_job_ctrls_io.f90:1252
    nml.core_avg_rho = job.core_avg_rho; // star_job_ctrls_io.f90:1253
    nml.core_avg_eps = job.core_avg_eps; // star_job_ctrls_io.f90:1254
    nml.relax_r_center = job.relax_r_center; // star_job_ctrls_io.f90:1256
    nml.relax_initial_r_center = unwired.relax_initial_r_center; // star_job_ctrls_io.f90:1257
    nml.new_r_center = job.new_r_center; // star_job_ctrls_io.f90:1258
    nml.dlgr_per_step = unwired.dlgr_per_step; // star_job_ctrls_io.f90:1259
    nml.relax_r_center_dt = unwired.relax_r_center_dt; // star_job_ctrls_io.f90:1260
    nml.set_v_center = job.set_v_center; // star_job_ctrls_io.f90:1262
    nml.set_initial_v_center = job.set_initial_v_center; // star_job_ctrls_io.f90:1263
    nml.relax_v_center = unwired.relax_v_center; // star_job_ctrls_io.f90:1265
    nml.relax_initial_v_center = unwired.relax_initial_v_center; // star_job_ctrls_io.f90:1266
    nml.new_v_center = job.new_v_center; // star_job_ctrls_io.f90:1267
    nml.dv_per_step = unwired.dv_per_step; // star_job_ctrls_io.f90:1268
    nml.relax_v_center_dt = unwired.relax_v_center_dt; // star_job_ctrls_io.f90:1269
    nml.zero_alpha_rti = unwired.zero_alpha_rti; // star_job_ctrls_io.f90:1271
    nml.zero_initial_alpha_rti = unwired.zero_initial_alpha_rti; // star_job_ctrls_io.f90:1272
    nml.set_l_center = job.set_l_center; // star_job_ctrls_io.f90:1274
    nml.set_initial_l_center = job.set_initial_l_center; // star_job_ctrls_io.f90:1275
    nml.relax_l_center = job.relax_l_center; // star_job_ctrls_io.f90:1276
    nml.relax_initial_l_center = unwired.relax_initial_l_center; // star_job_ctrls_io.f90:1277
    nml.new_l_center = job.new_l_center; // star_job_ctrls_io.f90:1278
    nml.dlgl_per_step = unwired.dlgl_per_step; // star_job_ctrls_io.f90:1279
    nml.relax_l_center_dt = unwired.relax_l_center_dt; // star_job_ctrls_io.f90:1280
    nml.remove_center_at_cell_k = unwired.remove_center_at_cell_k; // star_job_ctrls_io.f90:1282
    nml.remove_center_by_temperature = unwired.remove_center_by_temperature; // star_job_ctrls_io.f90:1283
    nml.remove_center_by_mass_fraction_q =
        unwired.remove_center_by_mass_fraction_q; // star_job_ctrls_io.f90:1284
    nml.remove_center_by_delta_mass_gm = unwired.remove_center_by_delta_mass_gm; // star_job_ctrls_io.f90:1285
    nml.remove_center_by_delta_mass_msun =
        unwired.remove_center_by_delta_mass_msun; // star_job_ctrls_io.f90:1286
    nml.remove_center_by_mass_gm = unwired.remove_center_by_mass_gm; // star_job_ctrls_io.f90:1287
    nml.remove_center_by_mass_msun = unwired.remove_center_by_mass_msun; // star_job_ctrls_io.f90:1288
    nml.remove_center_by_radius_rsun = unwired.remove_center_by_radius_rsun; // star_job_ctrls_io.f90:1289
    nml.remove_center_by_radius_cm = unwired.remove_center_by_radius_cm; // star_job_ctrls_io.f90:1290
    nml.remove_center_by_he4 = unwired.remove_center_by_he4; // star_job_ctrls_io.f90:1291
    nml.remove_center_by_c12_o16 = unwired.remove_center_by_c12_o16; // star_job_ctrls_io.f90:1292
    nml.remove_center_by_si28 = unwired.remove_center_by_si28; // star_job_ctrls_io.f90:1293
    nml.remove_center_to_reduce_co56_ni56 =
        unwired.remove_center_to_reduce_co56_ni56; // star_job_ctrls_io.f90:1294
    nml.remove_center_by_ye = unwired.remove_center_by_ye; // star_job_ctrls_io.f90:1295
    nml.remove_center_by_entropy = job.remove_center_by_entropy; // star_job_ctrls_io.f90:1296
    nml.remove_center_by_infall_kms = unwired.remove_center_by_infall_kms; // star_job_ctrls_io.f90:1297
    nml.remove_center_at_inner_max_abs_v =
        unwired.remove_center_at_inner_max_abs_v; // star_job_ctrls_io.f90:1298
    nml.remove_fe_core = unwired.remove_fe_core; // star_job_ctrls_io.f90:1299
    nml.remove_fallback_at_each_step = job.remove_fallback_at_each_step; // star_job_ctrls_io.f90:1300
    nml.fallback_check_total_energy = job.fallback_check_total_energy; // star_job_ctrls_io.f90:1301
    nml.remove_fallback_speed_limit = job.remove_fallback_speed_limit; // star_job_ctrls_io.f90:1302
    nml.remove_center_set_zero_v_center = job.remove_center_set_zero_v_center; // star_job_ctrls_io.f90:1303
    nml.limit_center_logp_at_each_step = unwired.limit_center_logp_at_each_step; // star_job_ctrls_io.f90:1304
    nml.remove_center_adjust_l_center = job.remove_center_adjust_l_center; // star_job_ctrls_io.f90:1305
    nml.remove_center_logrho_limit = unwired.remove_center_logrho_limit; // star_job_ctrls_io.f90:1306
    nml.remove_initial_center_at_cell_k =
        unwired.remove_initial_center_at_cell_k; // star_job_ctrls_io.f90:1308
    nml.remove_initial_center_by_temperature =
        job.remove_initial_center_by_temperature; // star_job_ctrls_io.f90:1309
    nml.remove_initial_center_by_mass_fraction_q =
        unwired.remove_initial_center_by_mass_fraction_q; // star_job_ctrls_io.f90:1310
    nml.remove_initial_center_by_delta_mass_gm =
        unwired.remove_initial_center_by_delta_mass_gm; // star_job_ctrls_io.f90:1311
    nml.remove_initial_center_by_delta_mass_msun =
        unwired.remove_initial_center_by_delta_mass_msun; // star_job_ctrls_io.f90:1312
    nml.remove_initial_center_by_mass_gm =
        unwired.remove_initial_center_by_mass_gm; // star_job_ctrls_io.f90:1313
    nml.remove_initial_center_by_mass_msun =
        unwired.remove_initial_center_by_mass_msun; // star_job_ctrls_io.f90:1314
    nml.remove_initial_center_by_radius_rsun =
        unwired.remove_initial_center_by_radius_rsun; // star_job_ctrls_io.f90:1315
    nml.remove_initial_center_by_radius_cm =
        unwired.remove_initial_center_by_radius_cm; // star_job_ctrls_io.f90:1316
    nml.remove_initial_center_by_he4 = unwired.remove_initial_center_by_he4; // star_job_ctrls_io.f90:1317
    nml.remove_initial_center_by_c12_o16 =
        unwired.remove_initial_center_by_c12_o16; // star_job_ctrls_io.f90:1318
    nml.remove_initial_center_by_si28 = unwired.remove_initial_center_by_si28; // star_job_ctrls_io.f90:1319
    nml.remove_initial_center_to_reduce_co56_ni56 =
        unwired.remove_initial_center_to_reduce_co56_ni56; // star_job_ctrls_io.f90:1320
    nml.remove_initial_center_by_ye = unwired.remove_initial_center_by_ye; // star_job_ctrls_io.f90:1321
    nml.remove_initial_center_by_entropy = job.remove_initial_center_by_entropy; // star_job_ctrls_io.f90:1322
    nml.remove_initial_center_by_infall_kms =
        unwired.remove_initial_center_by_infall_kms; // star_job_ctrls_io.f90:1323
    nml.remove_initial_center_at_inner_max_abs_v =
        unwired.remove_initial_center_at_inner_max_abs_v; // star_job_ctrls_io.f90:1324
    nml.remove_initial_fe_core = unwired.remove_initial_fe_core; // star_job_ctrls_io.f90:1325
    nml.zero_initial_inner_v_by_mass_msun =
        unwired.zero_initial_inner_v_by_mass_msun; // star_job_ctrls_io.f90:1327
    nml.zero_inner_v_by_mass_msun = unwired.zero_inner_v_by_mass_msun; // star_job_ctrls_io.f90:1328
    nml.remove_surface_at_cell_k = unwired.remove_surface_at_cell_k; // star_job_ctrls_io.f90:1330
    nml.remove_surface_at_he_core_boundary =
        unwired.remove_surface_at_he_core_boundary; // star_job_ctrls_io.f90:1331
    nml.remove_surface_by_optical_depth =
        unwired.remove_surface_by_optical_depth; // star_job_ctrls_io.f90:1332
    nml.remove_surface_by_density = unwired.remove_surface_by_density; // star_job_ctrls_io.f90:1333
    nml.remove_surface_by_pressure = unwired.remove_surface_by_pressure; // star_job_ctrls_io.f90:1334
    nml.remove_surface_by_mass_fraction_q =
        unwired.remove_surface_by_mass_fraction_q; // star_job_ctrls_io.f90:1335
    nml.remove_surface_by_mass_gm = unwired.remove_surface_by_mass_gm; // star_job_ctrls_io.f90:1336
    nml.remove_surface_by_radius_cm = unwired.remove_surface_by_radius_cm; // star_job_ctrls_io.f90:1337
    nml.remove_surface_by_mass_msun = unwired.remove_surface_by_mass_msun; // star_job_ctrls_io.f90:1338
    nml.remove_surface_by_radius_rsun = unwired.remove_surface_by_radius_rsun; // star_job_ctrls_io.f90:1339
    nml.remove_surface_by_v_surf_km_s = unwired.remove_surface_by_v_surf_km_s; // star_job_ctrls_io.f90:1340
    nml.remove_surface_by_v_surf_div_cs =
        unwired.remove_surface_by_v_surf_div_cs; // star_job_ctrls_io.f90:1341
    nml.remove_surface_by_v_surf_div_v_escape =
        unwired.remove_surface_by_v_surf_div_v_escape; // star_job_ctrls_io.f90:1342
    nml.min_q_for_remove_surface_by_v_surf_div_v_escape =
        unwired.min_q_for_remove_surface_by_v_surf_div_v_escape; // star_job_ctrls_io.f90:1343
    nml.max_q_for_remove_surface_by_v_surf_div_v_escape =
        unwired.max_q_for_remove_surface_by_v_surf_div_v_escape; // star_job_ctrls_io.f90:1344
    nml.remove_surface_do_jrot = job.remove_surface_do_jrot; // star_job_ctrls_io.f90:1346
    nml.remove_surface_do_entropy = job.remove_surface_do_entropy; // star_job_ctrls_io.f90:1347
    nml.remove_surface_turn_off_energy_sources_and_sinks =
        job.remove_surface_turn_off_energy_sources_and_sinks; // star_job_ctrls_io.f90:1348
    nml.remove_surface_by_relax_to_star_cut =
        job.remove_surface_by_relax_to_star_cut; // star_job_ctrls_io.f90:1349
    nml.remove_initial_surface_at_cell_k =
        unwired.remove_initial_surface_at_cell_k; // star_job_ctrls_io.f90:1351
    nml.remove_initial_surface_at_he_core_boundary =
        unwired.remove_initial_surface_at_he_core_boundary; // star_job_ctrls_io.f90:1352
    nml.remove_initial_surface_by_optical_depth =
        unwired.remove_initial_surface_by_optical_depth; // star_job_ctrls_io.f90:1353
    nml.remove_initial_surface_by_density =
        unwired.remove_initial_surface_by_density; // star_job_ctrls_io.f90:1354
    nml.remove_initial_surface_by_pressure =
        unwired.remove_initial_surface_by_pressure; // star_job_ctrls_io.f90:1355
    nml.remove_initial_surface_by_mass_fraction_q =
        unwired.remove_initial_surface_by_mass_fraction_q; // star_job_ctrls_io.f90:1356
    nml.remove_initial_surface_by_mass_gm =
        unwired.remove_initial_surface_by_mass_gm; // star_job_ctrls_io.f90:1357
    nml.remove_initial_surface_by_radius_cm =
        unwired.remove_initial_surface_by_radius_cm; // star_job_ctrls_io.f90:1358
    nml.remove_initial_surface_by_mass_msun =
        unwired.remove_initial_surface_by_mass_msun; // star_job_ctrls_io.f90:1359
    nml.remove_initial_surface_by_radius_rsun =
        unwired.remove_initial_surface_by_radius_rsun; // star_job_ctrls_io.f90:1360
    nml.remove_initial_surface_by_v_surf_km_s =
        unwired.remove_initial_surface_by_v_surf_km_s; // star_job_ctrls_io.f90:1361
    nml.remove_initial_surface_by_v_surf_div_cs =
        unwired.remove_initial_surface_by_v_surf_div_cs; // star_job_ctrls_io.f90:1362
    nml.remove_initial_surface_by_v_surf_div_v_escape =
        unwired.remove_initial_surface_by_v_surf_div_v_escape; // star_job_ctrls_io.f90:1363
    nml.report_mass_not_fe56 = unwired.report_mass_not_fe56; // star_job_ctrls_io.f90:1365
    nml.relax_dxdt_nuc_factor = unwired.relax_dxdt_nuc_factor; // star_job_ctrls_io.f90:1366
    nml.relax_initial_dxdt_nuc_factor = unwired.relax_initial_dxdt_nuc_factor; // star_job_ctrls_io.f90:1367
    nml.new_dxdt_nuc_factor = unwired.new_dxdt_nuc_factor; // star_job_ctrls_io.f90:1368
    nml.dxdt_nuc_factor_multiplier = unwired.dxdt_nuc_factor_multiplier; // star_job_ctrls_io.f90:1369
    nml.relax_eps_nuc_factor = unwired.relax_eps_nuc_factor; // star_job_ctrls_io.f90:1370
    nml.relax_initial_eps_nuc_factor = unwired.relax_initial_eps_nuc_factor; // star_job_ctrls_io.f90:1371
    nml.new_eps_nuc_factor = unwired.new_eps_nuc_factor; // star_job_ctrls_io.f90:1372
    nml.eps_nuc_factor_multiplier = unwired.eps_nuc_factor_multiplier; // star_job_ctrls_io.f90:1373
    nml.relax_opacity_max = unwired.relax_opacity_max; // star_job_ctrls_io.f90:1374
    nml.relax_initial_opacity_max = unwired.relax_initial_opacity_max; // star_job_ctrls_io.f90:1375
    nml.new_opacity_max = unwired.new_opacity_max; // star_job_ctrls_io.f90:1376
    nml.opacity_max_multiplier = unwired.opacity_max_multiplier; // star_job_ctrls_io.f90:1377
    nml.relax_max_surf_dq = unwired.relax_max_surf_dq; // star_job_ctrls_io.f90:1378
    nml.relax_initial_max_surf_dq = unwired.relax_initial_max_surf_dq; // star_job_ctrls_io.f90:1379
    nml.new_max_surf_dq = unwired.new_max_surf_dq; // star_job_ctrls_io.f90:1380
    nml.max_surf_dq_multiplier = unwired.max_surf_dq_multiplier; // star_job_ctrls_io.f90:1381
    nml.relax_tau_factor = job.relax_tau_factor; // star_job_ctrls_io.f90:1383
    nml.relax_initial_tau_factor = job.relax_initial_tau_factor; // star_job_ctrls_io.f90:1384
    nml.set_tau_factor = job.set_tau_factor; // star_job_ctrls_io.f90:1385
    nml.set_initial_tau_factor = job.set_initial_tau_factor; // star_job_ctrls_io.f90:1386
    nml.relax_to_this_tau_factor = job.relax_to_this_tau_factor; // star_job_ctrls_io.f90:1387
    nml.set_to_this_tau_factor = job.set_to_this_tau_factor; // star_job_ctrls_io.f90:1388
    nml.dlogtau_factor = job.dlogtau_factor; // star_job_ctrls_io.f90:1389
    nml.set_tau_factor_after_core_he_burn =
        job.set_tau_factor_after_core_he_burn; // star_job_ctrls_io.f90:1390
    nml.set_tau_factor_after_core_c_burn = job.set_tau_factor_after_core_c_burn; // star_job_ctrls_io.f90:1391
    nml.relax_tau_factor_after_core_he_burn =
        job.relax_tau_factor_after_core_he_burn; // star_job_ctrls_io.f90:1392
    nml.relax_tau_factor_after_core_c_burn =
        job.relax_tau_factor_after_core_c_burn; // star_job_ctrls_io.f90:1393
    nml.adjust_tau_factor_to_surf_density =
        job.adjust_tau_factor_to_surf_density; // star_job_ctrls_io.f90:1395
    nml.base_for_adjust_tau_factor_to_surf_density =
        job.base_for_adjust_tau_factor_to_surf_density; // star_job_ctrls_io.f90:1396
    nml.relax_to_this_opacity_factor = unwired.relax_to_this_opacity_factor; // star_job_ctrls_io.f90:1398
    nml.d_opacity_factor = unwired.d_opacity_factor; // star_job_ctrls_io.f90:1399
    nml.relax_opacity_factor = unwired.relax_opacity_factor; // star_job_ctrls_io.f90:1400
    nml.relax_initial_opacity_factor = unwired.relax_initial_opacity_factor; // star_job_ctrls_io.f90:1401
    nml.relax_tsurf_factor = unwired.relax_tsurf_factor; // star_job_ctrls_io.f90:1403
    nml.relax_initial_tsurf_factor = unwired.relax_initial_tsurf_factor; // star_job_ctrls_io.f90:1404
    nml.set_tsurf_factor = unwired.set_tsurf_factor; // star_job_ctrls_io.f90:1405
    nml.set_initial_tsurf_factor = unwired.set_initial_tsurf_factor; // star_job_ctrls_io.f90:1406
    nml.relax_to_this_tsurf_factor = unwired.relax_to_this_tsurf_factor; // star_job_ctrls_io.f90:1407
    nml.set_to_this_tsurf_factor = unwired.set_to_this_tsurf_factor; // star_job_ctrls_io.f90:1408
    nml.dlogtsurf_factor = unwired.dlogtsurf_factor; // star_job_ctrls_io.f90:1409
    nml.relax_irradiation = job.relax_irradiation; // star_job_ctrls_io.f90:1411
    nml.relax_initial_irradiation = job.relax_initial_irradiation; // star_job_ctrls_io.f90:1412
    nml.set_irradiation = job.set_irradiation; // star_job_ctrls_io.f90:1413
    nml.set_initial_irradiation = job.set_initial_irradiation; // star_job_ctrls_io.f90:1414
    nml.relax_irradiation_min_steps = job.relax_irradiation_min_steps; // star_job_ctrls_io.f90:1415
    nml.relax_to_this_irrad_flux = job.new_irradiation_flux; // star_job_ctrls_io.f90:1416
    nml.set_to_this_irrad_flux = job.set_to_this_irrad_flux; // star_job_ctrls_io.f90:1417
    nml.irrad_col_depth = job.column_depth_for_irradiation; // star_job_ctrls_io.f90:1418
    nml.relax_irradiation_max_yrs_dt = job.relax_irradiation_max_yrs_dt; // star_job_ctrls_io.f90:1419
    nml.relax_mass_change = unwired.relax_mass_change; // star_job_ctrls_io.f90:1420
    nml.relax_initial_mass_change = unwired.relax_initial_mass_change; // star_job_ctrls_io.f90:1421
    nml.relax_mass_change_min_steps = unwired.relax_mass_change_min_steps; // star_job_ctrls_io.f90:1422
    nml.relax_mass_change_max_yrs_dt = unwired.relax_mass_change_max_yrs_dt; // star_job_ctrls_io.f90:1423
    nml.relax_mass_change_init_mdot = unwired.relax_mass_change_init_mdot; // star_job_ctrls_io.f90:1424
    nml.relax_mass_change_final_mdot = unwired.relax_mass_change_final_mdot; // star_job_ctrls_io.f90:1425
    nml.change_rti_flag = unwired.change_rti_flag; // star_job_ctrls_io.f90:1426
    nml.change_initial_rti_flag = job.change_initial_rti_flag; // star_job_ctrls_io.f90:1427
    nml.new_rti_flag = job.new_rti_flag; // star_job_ctrls_io.f90:1428
    nml.change_rsp_flag = rsp2.change_rsp_flag; // star_job_ctrls_io.f90:1429
    nml.change_initial_rsp_flag = unwired.change_initial_rsp_flag; // star_job_ctrls_io.f90:1430
    nml.new_rsp_flag = rsp2.new_rsp_flag; // star_job_ctrls_io.f90:1431
    nml.change_rsp2_flag = rsp2.change_rsp2_flag; // star_job_ctrls_io.f90:1432
    nml.change_initial_rsp2_flag = unwired.change_initial_rsp2_flag; // star_job_ctrls_io.f90:1433
    nml.change_rsp2_flag_at_model_number =
        rsp2.change_rsp2_flag_at_model_number as i64; // star_job_ctrls_io.f90:1434
    nml.new_rsp2_flag = rsp2.new_rsp2_flag; // star_job_ctrls_io.f90:1435
    nml.create_rsp2_model = rsp2.create_rsp2_model; // star_job_ctrls_io.f90:1436
    nml.change_w_div_wc_flag = job.change_w_div_wc_flag; // star_job_ctrls_io.f90:1437
    nml.change_initial_w_div_wc_flag = job.change_initial_w_div_wc_flag; // star_job_ctrls_io.f90:1438
    nml.new_w_div_wc_flag = job.new_w_div_wc_flag; // star_job_ctrls_io.f90:1439
    nml.change_j_rot_flag = unwired.change_j_rot_flag; // star_job_ctrls_io.f90:1440
    nml.change_initial_j_rot_flag = unwired.change_initial_j_rot_flag; // star_job_ctrls_io.f90:1441
    nml.new_j_rot_flag = unwired.new_j_rot_flag; // star_job_ctrls_io.f90:1442
    nml.create_rsp_model = job.create_rsp_model; // star_job_ctrls_io.f90:1444
    nml.change_v_flag = job.change_v_flag; // star_job_ctrls_io.f90:1445
    nml.change_initial_v_flag = unwired.change_initial_v_flag; // star_job_ctrls_io.f90:1446
    nml.new_v_flag = job.new_v_flag; // star_job_ctrls_io.f90:1447
    nml.change_d_omega_flag = job.change_d_omega_flag; // star_job_ctrls_io.f90:1448
    nml.change_initial_d_omega_flag = unwired.change_initial_d_omega_flag; // star_job_ctrls_io.f90:1449
    nml.new_d_omega_flag = job.new_d_omega_flag; // star_job_ctrls_io.f90:1450
    nml.change_am_nu_rot_flag = job.change_am_nu_rot_flag; // star_job_ctrls_io.f90:1451
    nml.change_initial_am_nu_rot_flag = unwired.change_initial_am_nu_rot_flag; // star_job_ctrls_io.f90:1452
    nml.new_am_nu_rot_flag = job.new_am_nu_rot_flag; // star_job_ctrls_io.f90:1453
    nml.use_d_omega_for_am_nu_rot = job.use_d_omega_for_am_nu_rot; // star_job_ctrls_io.f90:1454
    nml.change_u_flag = job.change_u_flag; // star_job_ctrls_io.f90:1456
    nml.change_initial_u_flag = unwired.change_initial_u_flag; // star_job_ctrls_io.f90:1457
    nml.new_u_flag = job.new_u_flag; // star_job_ctrls_io.f90:1458
    nml.change_reconstruction_flag = unwired.change_reconstruction_flag; // star_job_ctrls_io.f90:1460
    nml.change_initial_reconstruction_flag =
        unwired.change_initial_reconstruction_flag; // star_job_ctrls_io.f90:1461
    nml.new_reconstruction_flag = unwired.new_reconstruction_flag; // star_job_ctrls_io.f90:1462
    nml.center_ye_limit_for_v_flag = unwired.center_ye_limit_for_v_flag; // star_job_ctrls_io.f90:1464
    nml.change_rotation_flag = job.change_rotation_flag; // star_job_ctrls_io.f90:1465
    nml.change_initial_rotation_flag = unwired.change_initial_rotation_flag; // star_job_ctrls_io.f90:1466
    nml.new_rotation_flag = job.new_rotation_flag; // star_job_ctrls_io.f90:1467
    nml.use_w_div_wc_flag_with_rotation =
        unwired.use_w_div_wc_flag_with_rotation; // star_job_ctrls_io.f90:1468
    nml.use_j_rot_flag_with_rotation = unwired.use_j_rot_flag_with_rotation; // star_job_ctrls_io.f90:1469
    nml.set_omega = job.set_omega; // star_job_ctrls_io.f90:1470
    nml.set_initial_omega = job.set_initial_omega; // star_job_ctrls_io.f90:1471
    nml.set_omega_step_limit = job.set_omega_step_limit as i64; // star_job_ctrls_io.f90:1472
    nml.set_near_zams_omega_steps = job.set_near_zams_omega_steps as i64; // star_job_ctrls_io.f90:1473
    nml.new_omega = job.new_omega; // star_job_ctrls_io.f90:1474
    nml.set_omega_div_omega_crit = job.set_omega_div_omega_crit; // star_job_ctrls_io.f90:1475
    nml.set_initial_omega_div_omega_crit = job.set_initial_omega_div_omega_crit; // star_job_ctrls_io.f90:1476
    nml.set_omega_div_omega_crit_step_limit =
        job.set_omega_div_omega_crit_step_limit as i64; // star_job_ctrls_io.f90:1477
    nml.set_near_zams_omega_div_omega_crit_steps =
        job.set_near_zams_omega_div_omega_crit_steps as i64; // star_job_ctrls_io.f90:1478
    nml.new_omega_div_omega_crit = job.new_omega_div_omega_crit; // star_job_ctrls_io.f90:1479
    nml.set_surface_rotation_v = job.set_surface_rotation_v; // star_job_ctrls_io.f90:1480
    nml.set_initial_surface_rotation_v = job.set_initial_surface_rotation_v; // star_job_ctrls_io.f90:1481
    nml.set_surf_rotation_v_step_limit =
        job.set_surf_rotation_v_step_limit as i64; // star_job_ctrls_io.f90:1482
    nml.set_near_zams_surface_rotation_v_steps =
        job.set_near_zams_surface_rotation_v_steps as i64; // star_job_ctrls_io.f90:1483
    nml.new_surface_rotation_v = job.new_surface_rotation_v; // star_job_ctrls_io.f90:1484
    nml.relax_omega = job.relax_omega; // star_job_ctrls_io.f90:1485
    nml.relax_initial_omega = job.relax_initial_omega; // star_job_ctrls_io.f90:1486
    nml.near_zams_relax_omega = job.near_zams_relax_omega; // star_job_ctrls_io.f90:1487
    nml.relax_omega_div_omega_crit = job.relax_omega_div_omega_crit; // star_job_ctrls_io.f90:1488
    nml.relax_initial_omega_div_omega_crit =
        job.relax_initial_omega_div_omega_crit; // star_job_ctrls_io.f90:1489
    nml.near_zams_relax_omega_div_omega_crit =
        job.near_zams_relax_omega_div_omega_crit; // star_job_ctrls_io.f90:1490
    nml.relax_surface_rotation_v = job.relax_surface_rotation_v; // star_job_ctrls_io.f90:1491
    nml.relax_initial_surface_rotation_v = job.relax_initial_surface_rotation_v; // star_job_ctrls_io.f90:1492
    nml.near_zams_relax_initial_surface_rotation_v =
        job.near_zams_relax_initial_surface_rotation_v; // star_job_ctrls_io.f90:1493
    nml.num_steps_to_relax_rotation = job.num_steps_to_relax_rotation as i64; // star_job_ctrls_io.f90:1494
    nml.relax_omega_max_yrs_dt = job.relax_omega_max_yrs_dt; // star_job_ctrls_io.f90:1495
    nml.set_uniform_initial_composition = job.set_uniform_initial_composition; // star_job_ctrls_io.f90:1496
    nml.initial_h1 = job.initial_h1; // star_job_ctrls_io.f90:1497
    nml.initial_h2 = job.initial_h2; // star_job_ctrls_io.f90:1498
    nml.initial_he3 = job.initial_he3; // star_job_ctrls_io.f90:1499
    nml.initial_he4 = job.initial_he4; // star_job_ctrls_io.f90:1500
    nml.initial_zfracs = job.initial_zfracs as i64; // star_job_ctrls_io.f90:1501
    nml.dump_missing_metals_into_heaviest =
        job.dump_missing_metals_into_heaviest; // star_job_ctrls_io.f90:1502
    nml.relax_initial_composition = job.relax_initial_composition; // star_job_ctrls_io.f90:1503
    nml.relax_initial_to_xaccrete = job.relax_initial_to_xaccrete; // star_job_ctrls_io.f90:1504
    nml.relax_composition_filename
        .clone_from(&job.relax_composition_filename); // star_job_ctrls_io.f90:1505
    nml.num_steps_to_relax_composition =
        job.num_steps_to_relax_composition as i64; // star_job_ctrls_io.f90:1506
    nml.timescale_for_relax_composition = job.timescale_for_relax_composition; // star_job_ctrls_io.f90:1507
    nml.relax_initial_angular_momentum = job.relax_initial_angular_momentum; // star_job_ctrls_io.f90:1508
    nml.max_steps_to_relax_angular_momentum =
        job.max_steps_to_relax_angular_momentum as i64; // star_job_ctrls_io.f90:1509
    nml.timescale_for_relax_angular_momentum =
        job.timescale_for_relax_angular_momentum; // star_job_ctrls_io.f90:1510
    nml.max_dt_for_relax_angular_momentum =
        job.max_dt_for_relax_angular_momentum; // star_job_ctrls_io.f90:1511
    nml.num_timescales_for_relax_angular_momentum =
        job.num_timescales_for_relax_angular_momentum; // star_job_ctrls_io.f90:1512
    nml.relax_angular_momentum_filename
        .clone_from(&unwired.relax_angular_momentum_filename); // star_job_ctrls_io.f90:1513
    nml.relax_angular_momentum_constant_omega_center =
        job.relax_angular_momentum_constant_omega_center; // star_job_ctrls_io.f90:1514
    nml.relax_initial_entropy = job.relax_initial_entropy; // star_job_ctrls_io.f90:1515
    nml.max_steps_to_relax_entropy = job.max_steps_to_relax_entropy as i64; // star_job_ctrls_io.f90:1516
    nml.timescale_for_relax_entropy = job.timescale_for_relax_entropy; // star_job_ctrls_io.f90:1517
    nml.max_dt_for_relax_entropy = job.max_dt_for_relax_entropy; // star_job_ctrls_io.f90:1518
    nml.num_timescales_for_relax_entropy = job.num_timescales_for_relax_entropy; // star_job_ctrls_io.f90:1519
    nml.relax_entropy_filename
        .clone_from(&job.relax_entropy_filename); // star_job_ctrls_io.f90:1520
    nml.get_entropy_for_relax_from_eos
        .clone_from(&job.get_entropy_for_relax_from_eos); // star_job_ctrls_io.f90:1521
    nml.report_cell_for_xm = unwired.report_cell_for_xm; // star_job_ctrls_io.f90:1522
    nml.set_to_xa_for_accretion = unwired.set_to_xa_for_accretion; // star_job_ctrls_io.f90:1523
    nml.set_initial_to_xa_for_accretion =
        unwired.set_initial_to_xa_for_accretion; // star_job_ctrls_io.f90:1524
    nml.set_nzlo = unwired.set_nzlo; // star_job_ctrls_io.f90:1525
    nml.set_nzhi = unwired.set_nzhi; // star_job_ctrls_io.f90:1526
    nml.change_y = job.change_y; // star_job_ctrls_io.f90:1527
    nml.change_initial_y = job.change_initial_y; // star_job_ctrls_io.f90:1528
    nml.relax_y = job.relax_y; // star_job_ctrls_io.f90:1529
    nml.relax_initial_y = job.relax_initial_y; // star_job_ctrls_io.f90:1530
    nml.relax_y_minq = job.relax_y_minq; // star_job_ctrls_io.f90:1531
    nml.relax_y_maxq = job.relax_y_maxq; // star_job_ctrls_io.f90:1532
    nml.new_y = job.new_y; // star_job_ctrls_io.f90:1533
    nml.change_z = job.change_z; // star_job_ctrls_io.f90:1534
    nml.change_initial_z = job.change_initial_z; // star_job_ctrls_io.f90:1535
    nml.relax_z = job.relax_z; // star_job_ctrls_io.f90:1536
    nml.relax_initial_z = job.relax_initial_z; // star_job_ctrls_io.f90:1537
    nml.relax_z_minq = job.relax_z_minq; // star_job_ctrls_io.f90:1538
    nml.relax_z_maxq = job.relax_z_maxq; // star_job_ctrls_io.f90:1539
    nml.new_z = job.new_z; // star_job_ctrls_io.f90:1540
    nml.steps_to_take_before_terminate =
        job.steps_to_take_before_terminate as i64; // star_job_ctrls_io.f90:1541
    nml.stop_if_this_file_exists
        .clone_from(&unwired.stop_if_this_file_exists); // star_job_ctrls_io.f90:1542
    nml.set_initial_age = job.set_initial_age; // star_job_ctrls_io.f90:1543
    nml.initial_age = job.initial_age; // star_job_ctrls_io.f90:1544
    nml.set_initial_model_number = job.set_initial_model_number; // star_job_ctrls_io.f90:1545
    nml.initial_model_number = job.initial_model_number as i64; // star_job_ctrls_io.f90:1546
    nml.set_initial_number_retries = job.set_initial_number_retries; // star_job_ctrls_io.f90:1547
    nml.initial_number_retries = job.initial_number_retries as i64; // star_job_ctrls_io.f90:1548
    nml.set_initial_dt = job.set_initial_dt; // star_job_ctrls_io.f90:1549
    nml.limit_initial_dt = job.limit_initial_dt; // star_job_ctrls_io.f90:1550
    nml.years_for_initial_dt = job.years_for_initial_dt; // star_job_ctrls_io.f90:1551
    nml.seconds_for_initial_dt = job.seconds_for_initial_dt; // star_job_ctrls_io.f90:1552
    nml.set_initial_cumulative_energy_error =
        job.set_initial_cumulative_energy_error; // star_job_ctrls_io.f90:1554
    nml.set_cumulative_energy_error = job.set_cumulative_energy_error; // star_job_ctrls_io.f90:1555
    nml.set_cumulative_energy_error_at_step =
        job.set_cumulative_energy_error_at_step; // star_job_ctrls_io.f90:1556
    nml.set_cumulative_energy_error_each_step_if_age_less_than =
        job.set_cumulative_energy_error_each_step_if_age_less_than; // star_job_ctrls_io.f90:1557
    nml.new_cumulative_energy_error = job.new_cumulative_energy_error; // star_job_ctrls_io.f90:1558
    nml.set_cumulative_energy_error_each_relax =
        job.set_cumulative_energy_error_each_relax; // star_job_ctrls_io.f90:1559
    nml.change_net = job.change_net; // star_job_ctrls_io.f90:1561
    nml.change_initial_net = unwired.change_initial_net; // star_job_ctrls_io.f90:1562
    nml.new_net_name.clone_from(&job.new_net_name); // star_job_ctrls_io.f90:1563
    nml.change_small_net = unwired.change_small_net; // star_job_ctrls_io.f90:1564
    nml.change_initial_small_net = unwired.change_initial_small_net; // star_job_ctrls_io.f90:1565
    nml.new_small_net_name
        .clone_from(&unwired.new_small_net_name); // star_job_ctrls_io.f90:1566
    nml.h_he_net.clone_from(&job.h_he_net); // star_job_ctrls_io.f90:1568
    nml.co_net.clone_from(&job.co_net); // star_job_ctrls_io.f90:1569
    nml.adv_net.clone_from(&job.adv_net); // star_job_ctrls_io.f90:1570
    nml.adjust_abundances_for_new_isos = job.adjust_abundances_for_new_isos; // star_job_ctrls_io.f90:1571
    nml.set_uniform_xa_from_file = unwired.set_uniform_xa_from_file; // star_job_ctrls_io.f90:1572
    nml.set_uniform_initial_xa_from_file =
        unwired.set_uniform_initial_xa_from_file; // star_job_ctrls_io.f90:1573
    nml.file_for_uniform_xa
        .clone_from(&unwired.file_for_uniform_xa); // star_job_ctrls_io.f90:1574
    nml.mix_section = unwired.mix_section; // star_job_ctrls_io.f90:1576
    nml.mix_initial_section = unwired.mix_initial_section; // star_job_ctrls_io.f90:1577
    nml.mix_section_nzlo = unwired.mix_section_nzlo; // star_job_ctrls_io.f90:1578
    nml.mix_section_nzhi = unwired.mix_section_nzhi; // star_job_ctrls_io.f90:1579
    nml.t9_weaklib_full_off = unwired.t9_weaklib_full_off; // star_job_ctrls_io.f90:1581
    nml.t9_weaklib_full_on = unwired.t9_weaklib_full_on; // star_job_ctrls_io.f90:1582
    nml.weaklib_blend_hi_z = unwired.weaklib_blend_hi_z; // star_job_ctrls_io.f90:1583
    nml.t9_weaklib_full_off_hi_z = unwired.t9_weaklib_full_off_hi_z; // star_job_ctrls_io.f90:1584
    nml.t9_weaklib_full_on_hi_z = unwired.t9_weaklib_full_on_hi_z; // star_job_ctrls_io.f90:1585
    nml.use_suzuki_weak_rates = job.use_suzuki_weak_rates; // star_job_ctrls_io.f90:1587
    nml.use_3a_fl87 = job.use_3a_fl87; // star_job_ctrls_io.f90:1588
    nml.use_special_weak_rates = job.use_special_weak_rates; // star_job_ctrls_io.f90:1590
    nml.special_weak_states_file
        .clone_from(&job.special_weak_states_file); // star_job_ctrls_io.f90:1591
    nml.special_weak_transitions_file
        .clone_from(&job.special_weak_transitions_file); // star_job_ctrls_io.f90:1592
    nml.ion_coulomb_corrections
        .clone_from(&job.ion_coulomb_corrections); // star_job_ctrls_io.f90:1593
    nml.electron_coulomb_corrections
        .clone_from(&job.electron_coulomb_corrections); // star_job_ctrls_io.f90:1594
    nml.mix_envelope_down_to_t = unwired.mix_envelope_down_to_t; // star_job_ctrls_io.f90:1596
    nml.mix_initial_envelope_down_to_t = unwired.mix_initial_envelope_down_to_t; // star_job_ctrls_io.f90:1597
    nml.auto_extend_net = job.auto_extend_net; // star_job_ctrls_io.f90:1598
    nml.enable_adaptive_network = job.enable_adaptive_network; // star_job_ctrls_io.f90:1600
    nml.min_x_for_keep = job.min_x_for_keep; // star_job_ctrls_io.f90:1601
    nml.min_x_for_n = job.min_x_for_n; // star_job_ctrls_io.f90:1602
    nml.min_x_for_add = job.min_x_for_add; // star_job_ctrls_io.f90:1603
    nml.max_z_for_add = job.max_z_for_add; // star_job_ctrls_io.f90:1604
    nml.max_n_for_add = job.max_n_for_add; // star_job_ctrls_io.f90:1605
    nml.max_a_for_add = job.max_a_for_add; // star_job_ctrls_io.f90:1606
    nml.save_model_number = job.save_model_number as i64; // star_job_ctrls_io.f90:1608
    nml.save_model_filename.clone_from(&job.save_model_filename); // star_job_ctrls_io.f90:1609
    nml.save_model_when_terminate = job.save_model_when_terminate; // star_job_ctrls_io.f90:1610
    copy_vec_padded(
        &job.required_termination_code_string,
        &mut nml.required_termination_code_string,
        9,
        |_| String::new(),
    ); // star_job_ctrls_io.f90:1611
    nml.profile_starting_model = job.profile_starting_model; // star_job_ctrls_io.f90:1612
    nml.profile_model_number = unwired.profile_model_number; // star_job_ctrls_io.f90:1613
    nml.report_retries = unwired.report_retries; // star_job_ctrls_io.f90:1614
    nml.net_reaction_filename
        .clone_from(&unwired.net_reaction_filename); // star_job_ctrls_io.f90:1616
    nml.jina_reaclib_filename
        .clone_from(&unwired.jina_reaclib_filename); // star_job_ctrls_io.f90:1617
    nml.jina_reaclib_min_t9 = unwired.jina_reaclib_min_t9; // star_job_ctrls_io.f90:1618
    nml.rate_tables_dir.clone_from(&job.rate_tables_dir); // star_job_ctrls_io.f90:1619
    nml.rate_cache_suffix.clone_from(&job.rate_cache_suffix); // star_job_ctrls_io.f90:1620
    nml.read_extra_star_job_inlist
        .clone_from(&unwired.read_extra_star_job_inlist); // star_job_ctrls_io.f90:1621
    nml.extra_star_job_inlist_name
        .clone_from(&unwired.extra_star_job_inlist_name); // star_job_ctrls_io.f90:1622
    nml.set_abundance_nzlo = unwired.set_abundance_nzlo; // star_job_ctrls_io.f90:1623
    nml.set_abundance_nzhi = unwired.set_abundance_nzhi; // star_job_ctrls_io.f90:1624
    nml.set_abundance = unwired.set_abundance; // star_job_ctrls_io.f90:1625
    nml.set_initial_abundance = unwired.set_initial_abundance; // star_job_ctrls_io.f90:1626
    nml.chem_name.clone_from(&unwired.chem_name); // star_job_ctrls_io.f90:1627
    nml.new_frac = unwired.new_frac; // star_job_ctrls_io.f90:1628
    nml.set_abundance_nzlo = unwired.set_abundance_nzlo; // star_job_ctrls_io.f90:1629
    nml.set_abundance_nzhi = unwired.set_abundance_nzhi; // star_job_ctrls_io.f90:1630
    nml.replace_element = unwired.replace_element; // star_job_ctrls_io.f90:1631
    nml.replace_initial_element = unwired.replace_initial_element; // star_job_ctrls_io.f90:1632
    nml.chem_name1.clone_from(&unwired.chem_name1); // star_job_ctrls_io.f90:1633
    nml.chem_name2.clone_from(&unwired.chem_name2); // star_job_ctrls_io.f90:1634
    nml.replace_element_nzlo = unwired.replace_element_nzlo; // star_job_ctrls_io.f90:1635
    nml.replace_element_nzhi = unwired.replace_element_nzhi; // star_job_ctrls_io.f90:1636
    nml.do_special_test = unwired.do_special_test; // star_job_ctrls_io.f90:1637
    nml.save_pulse_data_for_model_number =
        unwired.save_pulse_data_for_model_number; // star_job_ctrls_io.f90:1639
    nml.save_pulse_data_when_terminate = job.save_pulse_data_when_terminate; // star_job_ctrls_io.f90:1640
    nml.save_pulse_data_filename
        .clone_from(&job.save_pulse_data_filename); // star_job_ctrls_io.f90:1641
    nml.chem_isotopes_filename
        .clone_from(&unwired.chem_isotopes_filename); // star_job_ctrls_io.f90:1643
    nml.ionization_file_prefix
        .clone_from(&unwired.ionization_file_prefix); // star_job_ctrls_io.f90:1644
    nml.ionization_z1_suffix
        .clone_from(&unwired.ionization_z1_suffix); // star_job_ctrls_io.f90:1645
    nml.extras_lipar = unwired.extras_lipar; // star_job_ctrls_io.f90:1646
    nml.extras_lrpar = unwired.extras_lrpar; // star_job_ctrls_io.f90:1647
    nml.extras_lcpar = unwired.extras_lcpar; // star_job_ctrls_io.f90:1648
    nml.extras_llpar = unwired.extras_llpar; // star_job_ctrls_io.f90:1649
    nml.extras_ipar.clone_from(&unwired.extras_ipar); // star_job_ctrls_io.f90:1650
    nml.extras_rpar.clone_from(&unwired.extras_rpar); // star_job_ctrls_io.f90:1651
    nml.extras_cpar.clone_from(&unwired.extras_cpar); // star_job_ctrls_io.f90:1652
    nml.extras_lpar.clone_from(&unwired.extras_lpar); // star_job_ctrls_io.f90:1653
    nml.num_special_rate_factors = job.num_special_rate_factors as i64; // star_job_ctrls_io.f90:1654
    copy_vec_padded(
        &job.special_rate_factor,
        &mut nml.special_rate_factor,
        500,
        |_| 1.0,
    ); // star_job_ctrls_io.f90:1655
    copy_vec_padded(
        &job.filename_of_special_rate,
        &mut nml.filename_of_special_rate,
        500,
        |_| String::new(),
    ); // star_job_ctrls_io.f90:1656
    copy_vec_padded(
        &job.reaction_for_special_factor,
        &mut nml.reaction_for_special_factor,
        500,
        |_| String::new(),
    ); // star_job_ctrls_io.f90:1658
    nml.warn_run_star_extras = unwired.warn_run_star_extras; // star_job_ctrls_io.f90:1660
    nml.report_garbage_collection = unwired.report_garbage_collection; // star_job_ctrls_io.f90:1661
    nml.num_steps_for_garbage_collection =
        unwired.num_steps_for_garbage_collection; // star_job_ctrls_io.f90:1662
}

/// Formats [`StarJobNamelistBuffer`] in Fortran `&STAR_JOB` namelist format
/// matching `namelist /star_job/` declaration order
/// (`star/private/star_job_ctrls_io.f90:522-662`).
///
/// Preserves the two duplicated namelist entries `set_abundance_nzlo` and
/// `set_abundance_nzhi` emitted twice by `write(io, nml=star_job)` in gfortran.
pub fn format_star_job_namelist(nml: &StarJobNamelistBuffer) -> String {
    let mut out = String::from("&STAR_JOB\n");
    push_scalar_kv(&mut out, "MESA_DIR", &format_fortran_str(&nml.mesa_dir));
    push_scalar_kv(
        &mut out,
        "EOSDT_CACHE_DIR",
        &format_fortran_str(&nml.eosdt_cache_dir),
    );
    push_scalar_kv(
        &mut out,
        "IONIZATION_CACHE_DIR",
        &format_fortran_str(&nml.ionization_cache_dir),
    );
    push_scalar_kv(
        &mut out,
        "KAP_CACHE_DIR",
        &format_fortran_str(&nml.kap_cache_dir),
    );
    push_scalar_kv(
        &mut out,
        "RATES_CACHE_DIR",
        &format_fortran_str(&nml.rates_cache_dir),
    );
    push_scalar_kv(
        &mut out,
        "PAUSE_BEFORE_TERMINATE",
        format_fortran_logical(nml.pause_before_terminate),
    );
    push_scalar_kv(
        &mut out,
        "PROFILE_COLUMNS_FILE",
        &format_fortran_str(&nml.profile_columns_file),
    );
    push_scalar_kv(
        &mut out,
        "HISTORY_COLUMNS_FILE",
        &format_fortran_str(&nml.history_columns_file),
    );
    push_scalar_kv(
        &mut out,
        "SHOW_LOG_DESCRIPTION_AT_START",
        format_fortran_logical(nml.show_log_description_at_start),
    );
    push_scalar_kv(
        &mut out,
        "LIST_NET_REACTIONS",
        format_fortran_logical(nml.list_net_reactions),
    );
    push_scalar_kv(
        &mut out,
        "SHOW_NET_REACTIONS_INFO",
        format_fortran_logical(nml.show_net_reactions_info),
    );
    push_scalar_kv(
        &mut out,
        "SHOW_NET_SPECIES_INFO",
        format_fortran_logical(nml.show_net_species_info),
    );
    push_scalar_kv(
        &mut out,
        "FIRST_MODEL_FOR_TIMING",
        &nml.first_model_for_timing.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "STEPS_BEFORE_START_TIMING",
        &nml.steps_before_start_timing.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SHOW_EQNS_AND_VARS_NAMES",
        format_fortran_logical(nml.show_eqns_and_vars_names),
    );
    push_scalar_kv(
        &mut out,
        "PGSTAR_FLAG",
        format_fortran_logical(nml.pgstar_flag),
    );
    push_scalar_kv(
        &mut out,
        "DISABLE_PGSTAR_DURING_RELAX_FLAG",
        format_fortran_logical(nml.disable_pgstar_during_relax_flag),
    );
    push_scalar_kv(
        &mut out,
        "CLEAR_INITIAL_PGSTAR_HISTORY",
        format_fortran_logical(nml.clear_initial_pgstar_history),
    );
    push_scalar_kv(
        &mut out,
        "CLEAR_PGSTAR_HISTORY",
        format_fortran_logical(nml.clear_pgstar_history),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_PGSTAR_FILES_WHEN_TERMINATE",
        format_fortran_logical(nml.save_pgstar_files_when_terminate),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_PHOTO_WHEN_TERMINATE",
        format_fortran_logical(nml.save_photo_when_terminate),
    );
    push_scalar_kv(
        &mut out,
        "LOAD_SAVED_PHOTO",
        format_fortran_logical(nml.load_saved_photo),
    );
    push_scalar_kv(
        &mut out,
        "SAVED_PHOTO_NAME",
        &format_fortran_str(&nml.saved_photo_name),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_PHOTO_FILENAME",
        &format_fortran_str(&nml.save_photo_filename),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_PHOTO_NUMBER",
        &nml.save_photo_number.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "WRITE_PROFILE_WHEN_TERMINATE",
        format_fortran_logical(nml.write_profile_when_terminate),
    );
    push_scalar_kv(
        &mut out,
        "SHOW_RETRY_COUNTS_WHEN_TERMINATE",
        format_fortran_logical(nml.show_retry_counts_when_terminate),
    );
    push_scalar_kv(
        &mut out,
        "SHOW_TIMESTEP_LIMIT_COUNTS_WHEN_TERMINATE",
        format_fortran_logical(nml.show_timestep_limit_counts_when_terminate),
    );
    push_scalar_kv(
        &mut out,
        "FILENAME_FOR_PROFILE_WHEN_TERMINATE",
        &format_fortran_str(&nml.filename_for_profile_when_terminate),
    );
    push_scalar_kv(
        &mut out,
        "CREATE_PRE_MAIN_SEQUENCE_MODEL",
        format_fortran_logical(nml.create_pre_main_sequence_model),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_RELAX_TO_START_RADIATIVE_CORE",
        format_fortran_logical(nml.pre_ms_relax_to_start_radiative_core),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_RELAX_NUM_STEPS",
        &nml.pre_ms_relax_num_steps.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_MIN_STEPS_BEFORE_CHECK_RADIATIVE_CORE",
        &nml.pre_ms_min_steps_before_check_radiative_core.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_CHECK_RADIATIVE_CORE_START",
        &format_fortran_real(nml.pre_ms_check_radiative_core_start),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_CHECK_RADIATIVE_CORE_STOP",
        &format_fortran_real(nml.pre_ms_check_radiative_core_stop),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_CHECK_RADIATIVE_CORE_LNUC_DIV_L_LIMIT",
        &format_fortran_real(nml.pre_ms_check_radiative_core_lnuc_div_l_limit),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_CHECK_RADIATIVE_CORE_MIN_MASS",
        &format_fortran_real(nml.pre_ms_check_radiative_core_min_mass),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_T_C",
        &format_fortran_real(nml.pre_ms_t_c),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_GUESS_RHO_C",
        &format_fortran_real(nml.pre_ms_guess_rho_c),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_D_LOG10_P",
        &format_fortran_real(nml.pre_ms_d_log10_p),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_LOGT_SURF_LIMIT",
        &format_fortran_real(nml.pre_ms_logt_surf_limit),
    );
    push_scalar_kv(
        &mut out,
        "PRE_MS_LOGP_SURF_LIMIT",
        &format_fortran_real(nml.pre_ms_logp_surf_limit),
    );
    push_scalar_kv(
        &mut out,
        "CREATE_INITIAL_MODEL",
        format_fortran_logical(nml.create_initial_model),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_MODEL_RELAX_NUM_STEPS",
        &nml.initial_model_relax_num_steps.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "RADIUS_IN_CM_FOR_CREATE_INITIAL_MODEL",
        &format_fortran_real(nml.radius_in_cm_for_create_initial_model),
    );
    push_scalar_kv(
        &mut out,
        "MASS_IN_GM_FOR_CREATE_INITIAL_MODEL",
        &format_fortran_real(nml.mass_in_gm_for_create_initial_model),
    );
    push_scalar_kv(
        &mut out,
        "CENTER_LOGP_1ST_TRY_FOR_CREATE_INITIAL_MODEL",
        &format_fortran_real(nml.center_logp_1st_try_for_create_initial_model),
    );
    push_scalar_kv(
        &mut out,
        "ENTROPY_1ST_TRY_FOR_CREATE_INITIAL_MODEL",
        &format_fortran_real(nml.entropy_1st_try_for_create_initial_model),
    );
    push_scalar_kv(
        &mut out,
        "ABS_E01_TOLERANCE_FOR_CREATE_INITIAL_MODEL",
        &format_fortran_real(nml.abs_e01_tolerance_for_create_initial_model),
    );
    push_scalar_kv(
        &mut out,
        "ABS_E02_TOLERANCE_FOR_CREATE_INITIAL_MODEL",
        &format_fortran_real(nml.abs_e02_tolerance_for_create_initial_model),
    );
    push_scalar_kv(
        &mut out,
        "MAX_TRIES_FOR_CREATE_INITIAL_MODEL",
        &nml.max_tries_for_create_initial_model.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_MODEL_EPS",
        &format_fortran_real(nml.initial_model_eps),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_STAR_JOB_NAMELIST",
        format_fortran_logical(nml.save_star_job_namelist),
    );
    push_scalar_kv(
        &mut out,
        "STAR_JOB_NAMELIST_NAME",
        &format_fortran_str(&nml.star_job_namelist_name),
    );
    push_scalar_kv(
        &mut out,
        "ECHO_AT_START",
        &format_fortran_str(&nml.echo_at_start),
    );
    push_scalar_kv(
        &mut out,
        "ECHO_AT_END",
        &format_fortran_str(&nml.echo_at_end),
    );
    push_scalar_kv(
        &mut out,
        "LOAD_SAVED_MODEL",
        format_fortran_logical(nml.load_saved_model),
    );
    push_scalar_kv(
        &mut out,
        "LOAD_MODEL_FILENAME",
        &format_fortran_str(&nml.load_model_filename),
    );
    push_scalar_kv(
        &mut out,
        "CREATE_MERGER_MODEL",
        format_fortran_logical(nml.create_merger_model),
    );
    push_scalar_kv(
        &mut out,
        "SAVED_MODEL_FOR_MERGER_1",
        &format_fortran_str(&nml.saved_model_for_merger_1),
    );
    push_scalar_kv(
        &mut out,
        "SAVED_MODEL_FOR_MERGER_2",
        &format_fortran_str(&nml.saved_model_for_merger_2),
    );
    push_scalar_kv(
        &mut out,
        "SET_MAX_DT_TO_FRAC_LIFETIME",
        format_fortran_logical(nml.set_max_dt_to_frac_lifetime),
    );
    push_scalar_kv(
        &mut out,
        "MAX_FRAC_OF_LIFETIME_PER_STEP",
        &format_fortran_real(nml.max_frac_of_lifetime_per_step),
    );
    push_scalar_kv(
        &mut out,
        "ASTERO_JUST_CALL_MY_EXTRAS_CHECK_MODEL",
        format_fortran_logical(nml.astero_just_call_my_extras_check_model),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS",
        format_fortran_logical(nml.relax_mass),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_MASS",
        format_fortran_logical(nml.relax_initial_mass),
    );
    push_scalar_kv(&mut out, "NEW_MASS", &format_fortran_real(nml.new_mass));
    push_scalar_kv(
        &mut out,
        "LG_MAX_ABS_MDOT",
        &format_fortran_real(nml.lg_max_abs_mdot),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS_TO_REMOVE_H_ENV",
        format_fortran_logical(nml.relax_mass_to_remove_h_env),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_MASS_TO_REMOVE_H_ENV",
        format_fortran_logical(nml.relax_initial_mass_to_remove_h_env),
    );
    push_scalar_kv(
        &mut out,
        "EXTRA_MASS_RETAINED_BY_REMOVE_H_ENV",
        &format_fortran_real(nml.extra_mass_retained_by_remove_h_env),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS_SCALE",
        format_fortran_logical(nml.relax_mass_scale),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_MASS_SCALE",
        format_fortran_logical(nml.relax_initial_mass_scale),
    );
    push_scalar_kv(
        &mut out,
        "DLGM_PER_STEP",
        &format_fortran_real(nml.dlgm_per_step),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_M_CENTER_DT",
        &format_fortran_real(nml.relax_m_center_dt),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_MASS_YEARS_FOR_DT",
        &format_fortran_real(nml.change_mass_years_for_dt),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_M_CENTER",
        format_fortran_logical(nml.relax_m_center),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_M_CENTER",
        format_fortran_logical(nml.relax_initial_m_center),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_CORE",
        format_fortran_logical(nml.relax_core),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_CORE",
        format_fortran_logical(nml.relax_initial_core),
    );
    push_scalar_kv(
        &mut out,
        "NEW_CORE_MASS",
        &format_fortran_real(nml.new_core_mass),
    );
    push_scalar_kv(
        &mut out,
        "DLG_CORE_MASS_PER_STEP",
        &format_fortran_real(nml.dlg_core_mass_per_step),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_CORE_YEARS_FOR_DT",
        &format_fortran_real(nml.relax_core_years_for_dt),
    );
    push_scalar_kv(
        &mut out,
        "CORE_AVG_RHO",
        &format_fortran_real(nml.core_avg_rho),
    );
    push_scalar_kv(
        &mut out,
        "CORE_AVG_EPS",
        &format_fortran_real(nml.core_avg_eps),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_R_CENTER",
        format_fortran_logical(nml.relax_r_center),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_R_CENTER",
        format_fortran_logical(nml.relax_initial_r_center),
    );
    push_scalar_kv(
        &mut out,
        "NEW_R_CENTER",
        &format_fortran_real(nml.new_r_center),
    );
    push_scalar_kv(
        &mut out,
        "DLGR_PER_STEP",
        &format_fortran_real(nml.dlgr_per_step),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_R_CENTER_DT",
        &format_fortran_real(nml.relax_r_center_dt),
    );
    push_scalar_kv(
        &mut out,
        "SET_V_CENTER",
        format_fortran_logical(nml.set_v_center),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_V_CENTER",
        format_fortran_logical(nml.set_initial_v_center),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_V_CENTER",
        format_fortran_logical(nml.relax_v_center),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_V_CENTER",
        format_fortran_logical(nml.relax_initial_v_center),
    );
    push_scalar_kv(
        &mut out,
        "NEW_V_CENTER",
        &format_fortran_real(nml.new_v_center),
    );
    push_scalar_kv(
        &mut out,
        "DV_PER_STEP",
        &format_fortran_real(nml.dv_per_step),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_V_CENTER_DT",
        &format_fortran_real(nml.relax_v_center_dt),
    );
    push_scalar_kv(
        &mut out,
        "ZERO_ALPHA_RTI",
        format_fortran_logical(nml.zero_alpha_rti),
    );
    push_scalar_kv(
        &mut out,
        "ZERO_INITIAL_ALPHA_RTI",
        format_fortran_logical(nml.zero_initial_alpha_rti),
    );
    push_scalar_kv(
        &mut out,
        "SET_L_CENTER",
        format_fortran_logical(nml.set_l_center),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_L_CENTER",
        format_fortran_logical(nml.set_initial_l_center),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_L_CENTER",
        format_fortran_logical(nml.relax_l_center),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_L_CENTER",
        format_fortran_logical(nml.relax_initial_l_center),
    );
    push_scalar_kv(
        &mut out,
        "NEW_L_CENTER",
        &format_fortran_real(nml.new_l_center),
    );
    push_scalar_kv(
        &mut out,
        "DLGL_PER_STEP",
        &format_fortran_real(nml.dlgl_per_step),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_L_CENTER_DT",
        &format_fortran_real(nml.relax_l_center_dt),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_AT_CELL_K",
        &nml.remove_center_at_cell_k.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_TEMPERATURE",
        &format_fortran_real(nml.remove_center_by_temperature),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_MASS_FRACTION_Q",
        &format_fortran_real(nml.remove_center_by_mass_fraction_q),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_DELTA_MASS_GM",
        &format_fortran_real(nml.remove_center_by_delta_mass_gm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_DELTA_MASS_MSUN",
        &format_fortran_real(nml.remove_center_by_delta_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_MASS_GM",
        &format_fortran_real(nml.remove_center_by_mass_gm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_MASS_MSUN",
        &format_fortran_real(nml.remove_center_by_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_RADIUS_CM",
        &format_fortran_real(nml.remove_center_by_radius_cm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_RADIUS_RSUN",
        &format_fortran_real(nml.remove_center_by_radius_rsun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_HE4",
        &format_fortran_real(nml.remove_center_by_he4),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_C12_O16",
        &format_fortran_real(nml.remove_center_by_c12_o16),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_SI28",
        &format_fortran_real(nml.remove_center_by_si28),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_TO_REDUCE_CO56_NI56",
        &format_fortran_real(nml.remove_center_to_reduce_co56_ni56),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_YE",
        &format_fortran_real(nml.remove_center_by_ye),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_ENTROPY",
        &format_fortran_real(nml.remove_center_by_entropy),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_BY_INFALL_KMS",
        &format_fortran_real(nml.remove_center_by_infall_kms),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_AT_INNER_MAX_ABS_V",
        format_fortran_logical(nml.remove_center_at_inner_max_abs_v),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_FE_CORE",
        format_fortran_logical(nml.remove_fe_core),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_FALLBACK_AT_EACH_STEP",
        format_fortran_logical(nml.remove_fallback_at_each_step),
    );
    push_scalar_kv(
        &mut out,
        "FALLBACK_CHECK_TOTAL_ENERGY",
        format_fortran_logical(nml.fallback_check_total_energy),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_FALLBACK_SPEED_LIMIT",
        &format_fortran_real(nml.remove_fallback_speed_limit),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_SET_ZERO_V_CENTER",
        format_fortran_logical(nml.remove_center_set_zero_v_center),
    );
    push_scalar_kv(
        &mut out,
        "LIMIT_CENTER_LOGP_AT_EACH_STEP",
        &format_fortran_real(nml.limit_center_logp_at_each_step),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_ADJUST_L_CENTER",
        format_fortran_logical(nml.remove_center_adjust_l_center),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_CENTER_LOGRHO_LIMIT",
        &format_fortran_real(nml.remove_center_logrho_limit),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_AT_CELL_K",
        &nml.remove_initial_center_at_cell_k.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_TEMPERATURE",
        &format_fortran_real(nml.remove_initial_center_by_temperature),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_MASS_FRACTION_Q",
        &format_fortran_real(nml.remove_initial_center_by_mass_fraction_q),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_DELTA_MASS_GM",
        &format_fortran_real(nml.remove_initial_center_by_delta_mass_gm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_DELTA_MASS_MSUN",
        &format_fortran_real(nml.remove_initial_center_by_delta_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_MASS_GM",
        &format_fortran_real(nml.remove_initial_center_by_mass_gm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_MASS_MSUN",
        &format_fortran_real(nml.remove_initial_center_by_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_RADIUS_CM",
        &format_fortran_real(nml.remove_initial_center_by_radius_cm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_RADIUS_RSUN",
        &format_fortran_real(nml.remove_initial_center_by_radius_rsun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_HE4",
        &format_fortran_real(nml.remove_initial_center_by_he4),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_C12_O16",
        &format_fortran_real(nml.remove_initial_center_by_c12_o16),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_SI28",
        &format_fortran_real(nml.remove_initial_center_by_si28),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_TO_REDUCE_CO56_NI56",
        &format_fortran_real(nml.remove_initial_center_to_reduce_co56_ni56),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_YE",
        &format_fortran_real(nml.remove_initial_center_by_ye),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_ENTROPY",
        &format_fortran_real(nml.remove_initial_center_by_entropy),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_BY_INFALL_KMS",
        &format_fortran_real(nml.remove_initial_center_by_infall_kms),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_CENTER_AT_INNER_MAX_ABS_V",
        format_fortran_logical(nml.remove_initial_center_at_inner_max_abs_v),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_FE_CORE",
        format_fortran_logical(nml.remove_initial_fe_core),
    );
    push_scalar_kv(
        &mut out,
        "ZERO_INITIAL_INNER_V_BY_MASS_MSUN",
        &format_fortran_real(nml.zero_initial_inner_v_by_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "ZERO_INNER_V_BY_MASS_MSUN",
        &format_fortran_real(nml.zero_inner_v_by_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_AT_CELL_K",
        &nml.remove_surface_at_cell_k.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_AT_HE_CORE_BOUNDARY",
        &format_fortran_real(nml.remove_surface_at_he_core_boundary),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_OPTICAL_DEPTH",
        &format_fortran_real(nml.remove_surface_by_optical_depth),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_DENSITY",
        &format_fortran_real(nml.remove_surface_by_density),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_PRESSURE",
        &format_fortran_real(nml.remove_surface_by_pressure),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_MASS_FRACTION_Q",
        &format_fortran_real(nml.remove_surface_by_mass_fraction_q),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_MASS_GM",
        &format_fortran_real(nml.remove_surface_by_mass_gm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_RADIUS_CM",
        &format_fortran_real(nml.remove_surface_by_radius_cm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_MASS_MSUN",
        &format_fortran_real(nml.remove_surface_by_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_RADIUS_RSUN",
        &format_fortran_real(nml.remove_surface_by_radius_rsun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_V_SURF_KM_S",
        &format_fortran_real(nml.remove_surface_by_v_surf_km_s),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_V_SURF_DIV_CS",
        &format_fortran_real(nml.remove_surface_by_v_surf_div_cs),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_V_SURF_DIV_V_ESCAPE",
        &format_fortran_real(nml.remove_surface_by_v_surf_div_v_escape),
    );
    push_scalar_kv(
        &mut out,
        "MIN_Q_FOR_REMOVE_SURFACE_BY_V_SURF_DIV_V_ESCAPE",
        &format_fortran_real(
            nml.min_q_for_remove_surface_by_v_surf_div_v_escape,
        ),
    );
    push_scalar_kv(
        &mut out,
        "MAX_Q_FOR_REMOVE_SURFACE_BY_V_SURF_DIV_V_ESCAPE",
        &format_fortran_real(
            nml.max_q_for_remove_surface_by_v_surf_div_v_escape,
        ),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_DO_JROT",
        format_fortran_logical(nml.remove_surface_do_jrot),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_DO_ENTROPY",
        format_fortran_logical(nml.remove_surface_do_entropy),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_TURN_OFF_ENERGY_SOURCES_AND_SINKS",
        format_fortran_logical(
            nml.remove_surface_turn_off_energy_sources_and_sinks,
        ),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_SURFACE_BY_RELAX_TO_STAR_CUT",
        format_fortran_logical(nml.remove_surface_by_relax_to_star_cut),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_AT_CELL_K",
        &nml.remove_initial_surface_at_cell_k.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_AT_HE_CORE_BOUNDARY",
        &format_fortran_real(nml.remove_initial_surface_at_he_core_boundary),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_OPTICAL_DEPTH",
        &format_fortran_real(nml.remove_initial_surface_by_optical_depth),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_DENSITY",
        &format_fortran_real(nml.remove_initial_surface_by_density),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_PRESSURE",
        &format_fortran_real(nml.remove_initial_surface_by_pressure),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_MASS_FRACTION_Q",
        &format_fortran_real(nml.remove_initial_surface_by_mass_fraction_q),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_MASS_GM",
        &format_fortran_real(nml.remove_initial_surface_by_mass_gm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_RADIUS_CM",
        &format_fortran_real(nml.remove_initial_surface_by_radius_cm),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_MASS_MSUN",
        &format_fortran_real(nml.remove_initial_surface_by_mass_msun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_RADIUS_RSUN",
        &format_fortran_real(nml.remove_initial_surface_by_radius_rsun),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_V_SURF_KM_S",
        &format_fortran_real(nml.remove_initial_surface_by_v_surf_km_s),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_V_SURF_DIV_CS",
        &format_fortran_real(nml.remove_initial_surface_by_v_surf_div_cs),
    );
    push_scalar_kv(
        &mut out,
        "REMOVE_INITIAL_SURFACE_BY_V_SURF_DIV_V_ESCAPE",
        &format_fortran_real(nml.remove_initial_surface_by_v_surf_div_v_escape),
    );
    push_scalar_kv(
        &mut out,
        "REPORT_MASS_NOT_FE56",
        format_fortran_logical(nml.report_mass_not_fe56),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_DXDT_NUC_FACTOR",
        format_fortran_logical(nml.relax_dxdt_nuc_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_DXDT_NUC_FACTOR",
        format_fortran_logical(nml.relax_initial_dxdt_nuc_factor),
    );
    push_scalar_kv(
        &mut out,
        "NEW_DXDT_NUC_FACTOR",
        &format_fortran_real(nml.new_dxdt_nuc_factor),
    );
    push_scalar_kv(
        &mut out,
        "DXDT_NUC_FACTOR_MULTIPLIER",
        &format_fortran_real(nml.dxdt_nuc_factor_multiplier),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_EPS_NUC_FACTOR",
        format_fortran_logical(nml.relax_eps_nuc_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_EPS_NUC_FACTOR",
        format_fortran_logical(nml.relax_initial_eps_nuc_factor),
    );
    push_scalar_kv(
        &mut out,
        "NEW_EPS_NUC_FACTOR",
        &format_fortran_real(nml.new_eps_nuc_factor),
    );
    push_scalar_kv(
        &mut out,
        "EPS_NUC_FACTOR_MULTIPLIER",
        &format_fortran_real(nml.eps_nuc_factor_multiplier),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_OPACITY_MAX",
        format_fortran_logical(nml.relax_opacity_max),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_OPACITY_MAX",
        format_fortran_logical(nml.relax_initial_opacity_max),
    );
    push_scalar_kv(
        &mut out,
        "NEW_OPACITY_MAX",
        &format_fortran_real(nml.new_opacity_max),
    );
    push_scalar_kv(
        &mut out,
        "OPACITY_MAX_MULTIPLIER",
        &format_fortran_real(nml.opacity_max_multiplier),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MAX_SURF_DQ",
        format_fortran_logical(nml.relax_max_surf_dq),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_MAX_SURF_DQ",
        format_fortran_logical(nml.relax_initial_max_surf_dq),
    );
    push_scalar_kv(
        &mut out,
        "NEW_MAX_SURF_DQ",
        &format_fortran_real(nml.new_max_surf_dq),
    );
    push_scalar_kv(
        &mut out,
        "MAX_SURF_DQ_MULTIPLIER",
        &format_fortran_real(nml.max_surf_dq_multiplier),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TAU_FACTOR",
        format_fortran_logical(nml.relax_tau_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_TAU_FACTOR",
        format_fortran_logical(nml.relax_initial_tau_factor),
    );
    push_scalar_kv(
        &mut out,
        "SET_TAU_FACTOR",
        format_fortran_logical(nml.set_tau_factor),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_TAU_FACTOR",
        format_fortran_logical(nml.set_initial_tau_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TO_THIS_TAU_FACTOR",
        &format_fortran_real(nml.relax_to_this_tau_factor),
    );
    push_scalar_kv(
        &mut out,
        "SET_TO_THIS_TAU_FACTOR",
        &format_fortran_real(nml.set_to_this_tau_factor),
    );
    push_scalar_kv(
        &mut out,
        "DLOGTAU_FACTOR",
        &format_fortran_real(nml.dlogtau_factor),
    );
    push_scalar_kv(
        &mut out,
        "SET_TAU_FACTOR_AFTER_CORE_HE_BURN",
        &format_fortran_real(nml.set_tau_factor_after_core_he_burn),
    );
    push_scalar_kv(
        &mut out,
        "SET_TAU_FACTOR_AFTER_CORE_C_BURN",
        &format_fortran_real(nml.set_tau_factor_after_core_c_burn),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TAU_FACTOR_AFTER_CORE_HE_BURN",
        &format_fortran_real(nml.relax_tau_factor_after_core_he_burn),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TAU_FACTOR_AFTER_CORE_C_BURN",
        &format_fortran_real(nml.relax_tau_factor_after_core_c_burn),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TO_THIS_OPACITY_FACTOR",
        &format_fortran_real(nml.relax_to_this_opacity_factor),
    );
    push_scalar_kv(
        &mut out,
        "D_OPACITY_FACTOR",
        &format_fortran_real(nml.d_opacity_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_OPACITY_FACTOR",
        format_fortran_logical(nml.relax_opacity_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_OPACITY_FACTOR",
        format_fortran_logical(nml.relax_initial_opacity_factor),
    );
    push_scalar_kv(
        &mut out,
        "ADJUST_TAU_FACTOR_TO_SURF_DENSITY",
        format_fortran_logical(nml.adjust_tau_factor_to_surf_density),
    );
    push_scalar_kv(
        &mut out,
        "BASE_FOR_ADJUST_TAU_FACTOR_TO_SURF_DENSITY",
        &format_fortran_real(nml.base_for_adjust_tau_factor_to_surf_density),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TSURF_FACTOR",
        format_fortran_logical(nml.relax_tsurf_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_TSURF_FACTOR",
        format_fortran_logical(nml.relax_initial_tsurf_factor),
    );
    push_scalar_kv(
        &mut out,
        "SET_TSURF_FACTOR",
        format_fortran_logical(nml.set_tsurf_factor),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_TSURF_FACTOR",
        format_fortran_logical(nml.set_initial_tsurf_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TO_THIS_TSURF_FACTOR",
        &format_fortran_real(nml.relax_to_this_tsurf_factor),
    );
    push_scalar_kv(
        &mut out,
        "SET_TO_THIS_TSURF_FACTOR",
        &format_fortran_real(nml.set_to_this_tsurf_factor),
    );
    push_scalar_kv(
        &mut out,
        "DLOGTSURF_FACTOR",
        &format_fortran_real(nml.dlogtsurf_factor),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_IRRADIATION",
        format_fortran_logical(nml.relax_irradiation),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_IRRADIATION",
        format_fortran_logical(nml.relax_initial_irradiation),
    );
    push_scalar_kv(
        &mut out,
        "SET_IRRADIATION",
        format_fortran_logical(nml.set_irradiation),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_IRRADIATION",
        format_fortran_logical(nml.set_initial_irradiation),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_IRRADIATION_MIN_STEPS",
        &nml.relax_irradiation_min_steps.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_TO_THIS_IRRAD_FLUX",
        &format_fortran_real(nml.relax_to_this_irrad_flux),
    );
    push_scalar_kv(
        &mut out,
        "SET_TO_THIS_IRRAD_FLUX",
        &format_fortran_real(nml.set_to_this_irrad_flux),
    );
    push_scalar_kv(
        &mut out,
        "IRRAD_COL_DEPTH",
        &format_fortran_real(nml.irrad_col_depth),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_IRRADIATION_MAX_YRS_DT",
        &format_fortran_real(nml.relax_irradiation_max_yrs_dt),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS_CHANGE",
        format_fortran_logical(nml.relax_mass_change),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_MASS_CHANGE",
        format_fortran_logical(nml.relax_initial_mass_change),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS_CHANGE_MIN_STEPS",
        &nml.relax_mass_change_min_steps.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS_CHANGE_MAX_YRS_DT",
        &format_fortran_real(nml.relax_mass_change_max_yrs_dt),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS_CHANGE_INIT_MDOT",
        &format_fortran_real(nml.relax_mass_change_init_mdot),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_MASS_CHANGE_FINAL_MDOT",
        &format_fortran_real(nml.relax_mass_change_final_mdot),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_RTI_FLAG",
        format_fortran_logical(nml.change_rti_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_RTI_FLAG",
        format_fortran_logical(nml.change_initial_rti_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_RTI_FLAG",
        format_fortran_logical(nml.new_rti_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_RSP_FLAG",
        format_fortran_logical(nml.change_rsp_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_RSP_FLAG",
        format_fortran_logical(nml.change_initial_rsp_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_RSP_FLAG",
        format_fortran_logical(nml.new_rsp_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_RSP2_FLAG",
        format_fortran_logical(nml.change_rsp2_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_RSP2_FLAG",
        format_fortran_logical(nml.change_initial_rsp2_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_RSP2_FLAG_AT_MODEL_NUMBER",
        &nml.change_rsp2_flag_at_model_number.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "NEW_RSP2_FLAG",
        format_fortran_logical(nml.new_rsp2_flag),
    );
    push_scalar_kv(
        &mut out,
        "CREATE_RSP2_MODEL",
        format_fortran_logical(nml.create_rsp2_model),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_W_DIV_WC_FLAG",
        format_fortran_logical(nml.change_w_div_wc_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_W_DIV_WC_FLAG",
        format_fortran_logical(nml.change_initial_w_div_wc_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_W_DIV_WC_FLAG",
        format_fortran_logical(nml.new_w_div_wc_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_J_ROT_FLAG",
        format_fortran_logical(nml.change_j_rot_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_J_ROT_FLAG",
        format_fortran_logical(nml.change_initial_j_rot_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_J_ROT_FLAG",
        format_fortran_logical(nml.new_j_rot_flag),
    );
    push_scalar_kv(
        &mut out,
        "CREATE_RSP_MODEL",
        format_fortran_logical(nml.create_rsp_model),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_V_FLAG",
        format_fortran_logical(nml.change_v_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_V_FLAG",
        format_fortran_logical(nml.change_initial_v_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_V_FLAG",
        format_fortran_logical(nml.new_v_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_D_OMEGA_FLAG",
        format_fortran_logical(nml.change_d_omega_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_D_OMEGA_FLAG",
        format_fortran_logical(nml.change_initial_d_omega_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_D_OMEGA_FLAG",
        format_fortran_logical(nml.new_d_omega_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_AM_NU_ROT_FLAG",
        format_fortran_logical(nml.change_am_nu_rot_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_AM_NU_ROT_FLAG",
        format_fortran_logical(nml.change_initial_am_nu_rot_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_AM_NU_ROT_FLAG",
        format_fortran_logical(nml.new_am_nu_rot_flag),
    );
    push_scalar_kv(
        &mut out,
        "USE_D_OMEGA_FOR_AM_NU_ROT",
        format_fortran_logical(nml.use_d_omega_for_am_nu_rot),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_U_FLAG",
        format_fortran_logical(nml.change_u_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_U_FLAG",
        format_fortran_logical(nml.change_initial_u_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_U_FLAG",
        format_fortran_logical(nml.new_u_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_RECONSTRUCTION_FLAG",
        format_fortran_logical(nml.change_reconstruction_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_RECONSTRUCTION_FLAG",
        format_fortran_logical(nml.change_initial_reconstruction_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_RECONSTRUCTION_FLAG",
        format_fortran_logical(nml.new_reconstruction_flag),
    );
    push_scalar_kv(
        &mut out,
        "CENTER_YE_LIMIT_FOR_V_FLAG",
        &format_fortran_real(nml.center_ye_limit_for_v_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_ROTATION_FLAG",
        format_fortran_logical(nml.change_rotation_flag),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_ROTATION_FLAG",
        format_fortran_logical(nml.change_initial_rotation_flag),
    );
    push_scalar_kv(
        &mut out,
        "NEW_ROTATION_FLAG",
        format_fortran_logical(nml.new_rotation_flag),
    );
    push_scalar_kv(
        &mut out,
        "USE_W_DIV_WC_FLAG_WITH_ROTATION",
        format_fortran_logical(nml.use_w_div_wc_flag_with_rotation),
    );
    push_scalar_kv(
        &mut out,
        "USE_J_ROT_FLAG_WITH_ROTATION",
        format_fortran_logical(nml.use_j_rot_flag_with_rotation),
    );
    push_scalar_kv(
        &mut out,
        "SET_OMEGA",
        format_fortran_logical(nml.set_omega),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_OMEGA",
        format_fortran_logical(nml.set_initial_omega),
    );
    push_scalar_kv(
        &mut out,
        "SET_OMEGA_STEP_LIMIT",
        &nml.set_omega_step_limit.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_NEAR_ZAMS_OMEGA_STEPS",
        &nml.set_near_zams_omega_steps.to_string(),
    );
    push_scalar_kv(&mut out, "NEW_OMEGA", &format_fortran_real(nml.new_omega));
    push_scalar_kv(
        &mut out,
        "SET_OMEGA_DIV_OMEGA_CRIT",
        format_fortran_logical(nml.set_omega_div_omega_crit),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_OMEGA_DIV_OMEGA_CRIT",
        format_fortran_logical(nml.set_initial_omega_div_omega_crit),
    );
    push_scalar_kv(
        &mut out,
        "SET_OMEGA_DIV_OMEGA_CRIT_STEP_LIMIT",
        &nml.set_omega_div_omega_crit_step_limit.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_NEAR_ZAMS_OMEGA_DIV_OMEGA_CRIT_STEPS",
        &nml.set_near_zams_omega_div_omega_crit_steps.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "NEW_OMEGA_DIV_OMEGA_CRIT",
        &format_fortran_real(nml.new_omega_div_omega_crit),
    );
    push_scalar_kv(
        &mut out,
        "SET_SURFACE_ROTATION_V",
        format_fortran_logical(nml.set_surface_rotation_v),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_SURFACE_ROTATION_V",
        format_fortran_logical(nml.set_initial_surface_rotation_v),
    );
    push_scalar_kv(
        &mut out,
        "SET_SURF_ROTATION_V_STEP_LIMIT",
        &nml.set_surf_rotation_v_step_limit.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_NEAR_ZAMS_SURFACE_ROTATION_V_STEPS",
        &nml.set_near_zams_surface_rotation_v_steps.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "NEW_SURFACE_ROTATION_V",
        &format_fortran_real(nml.new_surface_rotation_v),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_OMEGA",
        format_fortran_logical(nml.relax_omega),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_OMEGA",
        format_fortran_logical(nml.relax_initial_omega),
    );
    push_scalar_kv(
        &mut out,
        "NEAR_ZAMS_RELAX_OMEGA",
        format_fortran_logical(nml.near_zams_relax_omega),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_OMEGA_DIV_OMEGA_CRIT",
        format_fortran_logical(nml.relax_omega_div_omega_crit),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_OMEGA_DIV_OMEGA_CRIT",
        format_fortran_logical(nml.relax_initial_omega_div_omega_crit),
    );
    push_scalar_kv(
        &mut out,
        "NEAR_ZAMS_RELAX_OMEGA_DIV_OMEGA_CRIT",
        format_fortran_logical(nml.near_zams_relax_omega_div_omega_crit),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_SURFACE_ROTATION_V",
        format_fortran_logical(nml.relax_surface_rotation_v),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_SURFACE_ROTATION_V",
        format_fortran_logical(nml.relax_initial_surface_rotation_v),
    );
    push_scalar_kv(
        &mut out,
        "NEAR_ZAMS_RELAX_INITIAL_SURFACE_ROTATION_V",
        format_fortran_logical(nml.near_zams_relax_initial_surface_rotation_v),
    );
    push_scalar_kv(
        &mut out,
        "NUM_STEPS_TO_RELAX_ROTATION",
        &nml.num_steps_to_relax_rotation.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_OMEGA_MAX_YRS_DT",
        &format_fortran_real(nml.relax_omega_max_yrs_dt),
    );
    push_scalar_kv(
        &mut out,
        "SET_UNIFORM_INITIAL_COMPOSITION",
        format_fortran_logical(nml.set_uniform_initial_composition),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_H1",
        &format_fortran_real(nml.initial_h1),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_H2",
        &format_fortran_real(nml.initial_h2),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_HE3",
        &format_fortran_real(nml.initial_he3),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_HE4",
        &format_fortran_real(nml.initial_he4),
    );
    push_scalar_kv(&mut out, "INITIAL_ZFRACS", &nml.initial_zfracs.to_string());
    push_scalar_kv(
        &mut out,
        "DUMP_MISSING_METALS_INTO_HEAVIEST",
        format_fortran_logical(nml.dump_missing_metals_into_heaviest),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_COMPOSITION",
        format_fortran_logical(nml.relax_initial_composition),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_TO_XACCRETE",
        format_fortran_logical(nml.relax_initial_to_xaccrete),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_COMPOSITION_FILENAME",
        &format_fortran_str(&nml.relax_composition_filename),
    );
    push_scalar_kv(
        &mut out,
        "NUM_STEPS_TO_RELAX_COMPOSITION",
        &nml.num_steps_to_relax_composition.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "TIMESCALE_FOR_RELAX_COMPOSITION",
        &format_fortran_real(nml.timescale_for_relax_composition),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_ANGULAR_MOMENTUM",
        format_fortran_logical(nml.relax_initial_angular_momentum),
    );
    push_scalar_kv(
        &mut out,
        "MAX_STEPS_TO_RELAX_ANGULAR_MOMENTUM",
        &nml.max_steps_to_relax_angular_momentum.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "TIMESCALE_FOR_RELAX_ANGULAR_MOMENTUM",
        &format_fortran_real(nml.timescale_for_relax_angular_momentum),
    );
    push_scalar_kv(
        &mut out,
        "MAX_DT_FOR_RELAX_ANGULAR_MOMENTUM",
        &format_fortran_real(nml.max_dt_for_relax_angular_momentum),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_ANGULAR_MOMENTUM_CONSTANT_OMEGA_CENTER",
        format_fortran_logical(
            nml.relax_angular_momentum_constant_omega_center,
        ),
    );
    push_scalar_kv(
        &mut out,
        "NUM_TIMESCALES_FOR_RELAX_ANGULAR_MOMENTUM",
        &format_fortran_real(nml.num_timescales_for_relax_angular_momentum),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_ANGULAR_MOMENTUM_FILENAME",
        &format_fortran_str(&nml.relax_angular_momentum_filename),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_ENTROPY",
        format_fortran_logical(nml.relax_initial_entropy),
    );
    push_scalar_kv(
        &mut out,
        "MAX_STEPS_TO_RELAX_ENTROPY",
        &nml.max_steps_to_relax_entropy.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "TIMESCALE_FOR_RELAX_ENTROPY",
        &format_fortran_real(nml.timescale_for_relax_entropy),
    );
    push_scalar_kv(
        &mut out,
        "MAX_DT_FOR_RELAX_ENTROPY",
        &format_fortran_real(nml.max_dt_for_relax_entropy),
    );
    push_scalar_kv(
        &mut out,
        "NUM_TIMESCALES_FOR_RELAX_ENTROPY",
        &format_fortran_real(nml.num_timescales_for_relax_entropy),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_ENTROPY_FILENAME",
        &format_fortran_str(&nml.relax_entropy_filename),
    );
    push_scalar_kv(
        &mut out,
        "GET_ENTROPY_FOR_RELAX_FROM_EOS",
        &format_fortran_str(&nml.get_entropy_for_relax_from_eos),
    );
    push_scalar_kv(
        &mut out,
        "REPORT_CELL_FOR_XM",
        &format_fortran_real(nml.report_cell_for_xm),
    );
    push_scalar_kv(
        &mut out,
        "SET_TO_XA_FOR_ACCRETION",
        format_fortran_logical(nml.set_to_xa_for_accretion),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_TO_XA_FOR_ACCRETION",
        format_fortran_logical(nml.set_initial_to_xa_for_accretion),
    );
    push_scalar_kv(&mut out, "SET_NZLO", &nml.set_nzlo.to_string());
    push_scalar_kv(&mut out, "SET_NZHI", &nml.set_nzhi.to_string());
    push_scalar_kv(&mut out, "CHANGE_Y", format_fortran_logical(nml.change_y));
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_Y",
        format_fortran_logical(nml.change_initial_y),
    );
    push_scalar_kv(&mut out, "RELAX_Y", format_fortran_logical(nml.relax_y));
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_Y",
        format_fortran_logical(nml.relax_initial_y),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_Y_MINQ",
        &format_fortran_real(nml.relax_y_minq),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_Y_MAXQ",
        &format_fortran_real(nml.relax_y_maxq),
    );
    push_scalar_kv(&mut out, "NEW_Y", &format_fortran_real(nml.new_y));
    push_scalar_kv(&mut out, "CHANGE_Z", format_fortran_logical(nml.change_z));
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_Z",
        format_fortran_logical(nml.change_initial_z),
    );
    push_scalar_kv(&mut out, "RELAX_Z", format_fortran_logical(nml.relax_z));
    push_scalar_kv(
        &mut out,
        "RELAX_INITIAL_Z",
        format_fortran_logical(nml.relax_initial_z),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_Z_MINQ",
        &format_fortran_real(nml.relax_z_minq),
    );
    push_scalar_kv(
        &mut out,
        "RELAX_Z_MAXQ",
        &format_fortran_real(nml.relax_z_maxq),
    );
    push_scalar_kv(&mut out, "NEW_Z", &format_fortran_real(nml.new_z));
    push_scalar_kv(
        &mut out,
        "STEPS_TO_TAKE_BEFORE_TERMINATE",
        &nml.steps_to_take_before_terminate.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "STOP_IF_THIS_FILE_EXISTS",
        &format_fortran_str(&nml.stop_if_this_file_exists),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_AGE",
        format_fortran_logical(nml.set_initial_age),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_AGE",
        &format_fortran_real(nml.initial_age),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_MODEL_NUMBER",
        format_fortran_logical(nml.set_initial_model_number),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_MODEL_NUMBER",
        &nml.initial_model_number.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_NUMBER_RETRIES",
        format_fortran_logical(nml.set_initial_number_retries),
    );
    push_scalar_kv(
        &mut out,
        "INITIAL_NUMBER_RETRIES",
        &nml.initial_number_retries.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_DT",
        format_fortran_logical(nml.set_initial_dt),
    );
    push_scalar_kv(
        &mut out,
        "LIMIT_INITIAL_DT",
        format_fortran_logical(nml.limit_initial_dt),
    );
    push_scalar_kv(
        &mut out,
        "YEARS_FOR_INITIAL_DT",
        &format_fortran_real(nml.years_for_initial_dt),
    );
    push_scalar_kv(
        &mut out,
        "SECONDS_FOR_INITIAL_DT",
        &format_fortran_real(nml.seconds_for_initial_dt),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_CUMULATIVE_ENERGY_ERROR",
        format_fortran_logical(nml.set_initial_cumulative_energy_error),
    );
    push_scalar_kv(
        &mut out,
        "SET_CUMULATIVE_ENERGY_ERROR",
        format_fortran_logical(nml.set_cumulative_energy_error),
    );
    push_scalar_kv(
        &mut out,
        "SET_CUMULATIVE_ENERGY_ERROR_AT_STEP",
        &nml.set_cumulative_energy_error_at_step.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_CUMULATIVE_ENERGY_ERROR_EACH_STEP_IF_AGE_LESS_THAN",
        &format_fortran_real(
            nml.set_cumulative_energy_error_each_step_if_age_less_than,
        ),
    );
    push_scalar_kv(
        &mut out,
        "SET_CUMULATIVE_ENERGY_ERROR_EACH_RELAX",
        format_fortran_logical(nml.set_cumulative_energy_error_each_relax),
    );
    push_scalar_kv(
        &mut out,
        "NEW_CUMULATIVE_ENERGY_ERROR",
        &format_fortran_real(nml.new_cumulative_energy_error),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_NET",
        format_fortran_logical(nml.change_net),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_NET",
        format_fortran_logical(nml.change_initial_net),
    );
    push_scalar_kv(
        &mut out,
        "NEW_NET_NAME",
        &format_fortran_str(&nml.new_net_name),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_SMALL_NET",
        format_fortran_logical(nml.change_small_net),
    );
    push_scalar_kv(
        &mut out,
        "CHANGE_INITIAL_SMALL_NET",
        format_fortran_logical(nml.change_initial_small_net),
    );
    push_scalar_kv(
        &mut out,
        "NEW_SMALL_NET_NAME",
        &format_fortran_str(&nml.new_small_net_name),
    );
    push_scalar_kv(&mut out, "H_HE_NET", &format_fortran_str(&nml.h_he_net));
    push_scalar_kv(&mut out, "CO_NET", &format_fortran_str(&nml.co_net));
    push_scalar_kv(&mut out, "ADV_NET", &format_fortran_str(&nml.adv_net));
    push_scalar_kv(
        &mut out,
        "ADJUST_ABUNDANCES_FOR_NEW_ISOS",
        format_fortran_logical(nml.adjust_abundances_for_new_isos),
    );
    push_scalar_kv(
        &mut out,
        "SET_UNIFORM_XA_FROM_FILE",
        format_fortran_logical(nml.set_uniform_xa_from_file),
    );
    push_scalar_kv(
        &mut out,
        "SET_UNIFORM_INITIAL_XA_FROM_FILE",
        format_fortran_logical(nml.set_uniform_initial_xa_from_file),
    );
    push_scalar_kv(
        &mut out,
        "FILE_FOR_UNIFORM_XA",
        &format_fortran_str(&nml.file_for_uniform_xa),
    );
    push_scalar_kv(
        &mut out,
        "MIX_SECTION",
        format_fortran_logical(nml.mix_section),
    );
    push_scalar_kv(
        &mut out,
        "MIX_INITIAL_SECTION",
        format_fortran_logical(nml.mix_initial_section),
    );
    push_scalar_kv(
        &mut out,
        "MIX_SECTION_NZLO",
        &nml.mix_section_nzlo.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "MIX_SECTION_NZHI",
        &nml.mix_section_nzhi.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "T9_WEAKLIB_FULL_OFF",
        &format_fortran_real(nml.t9_weaklib_full_off),
    );
    push_scalar_kv(
        &mut out,
        "T9_WEAKLIB_FULL_ON",
        &format_fortran_real(nml.t9_weaklib_full_on),
    );
    push_scalar_kv(
        &mut out,
        "WEAKLIB_BLEND_HI_Z",
        &nml.weaklib_blend_hi_z.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "T9_WEAKLIB_FULL_OFF_HI_Z",
        &format_fortran_real(nml.t9_weaklib_full_off_hi_z),
    );
    push_scalar_kv(
        &mut out,
        "T9_WEAKLIB_FULL_ON_HI_Z",
        &format_fortran_real(nml.t9_weaklib_full_on_hi_z),
    );
    push_scalar_kv(
        &mut out,
        "USE_SUZUKI_WEAK_RATES",
        format_fortran_logical(nml.use_suzuki_weak_rates),
    );
    push_scalar_kv(
        &mut out,
        "USE_3A_FL87",
        format_fortran_logical(nml.use_3a_fl87),
    );
    push_scalar_kv(
        &mut out,
        "USE_SPECIAL_WEAK_RATES",
        format_fortran_logical(nml.use_special_weak_rates),
    );
    push_scalar_kv(
        &mut out,
        "SPECIAL_WEAK_STATES_FILE",
        &format_fortran_str(&nml.special_weak_states_file),
    );
    push_scalar_kv(
        &mut out,
        "SPECIAL_WEAK_TRANSITIONS_FILE",
        &format_fortran_str(&nml.special_weak_transitions_file),
    );
    push_scalar_kv(
        &mut out,
        "ION_COULOMB_CORRECTIONS",
        &format_fortran_str(&nml.ion_coulomb_corrections),
    );
    push_scalar_kv(
        &mut out,
        "ELECTRON_COULOMB_CORRECTIONS",
        &format_fortran_str(&nml.electron_coulomb_corrections),
    );
    push_scalar_kv(
        &mut out,
        "MIX_ENVELOPE_DOWN_TO_T",
        &format_fortran_real(nml.mix_envelope_down_to_t),
    );
    push_scalar_kv(
        &mut out,
        "MIX_INITIAL_ENVELOPE_DOWN_TO_T",
        &format_fortran_real(nml.mix_initial_envelope_down_to_t),
    );
    push_scalar_kv(
        &mut out,
        "AUTO_EXTEND_NET",
        format_fortran_logical(nml.auto_extend_net),
    );
    push_scalar_kv(
        &mut out,
        "ENABLE_ADAPTIVE_NETWORK",
        format_fortran_logical(nml.enable_adaptive_network),
    );
    push_scalar_kv(
        &mut out,
        "MIN_X_FOR_KEEP",
        &format_fortran_real(nml.min_x_for_keep),
    );
    push_scalar_kv(
        &mut out,
        "MIN_X_FOR_N",
        &format_fortran_real(nml.min_x_for_n),
    );
    push_scalar_kv(
        &mut out,
        "MIN_X_FOR_ADD",
        &format_fortran_real(nml.min_x_for_add),
    );
    push_scalar_kv(
        &mut out,
        "MAX_Z_FOR_ADD",
        &format_fortran_real(nml.max_z_for_add),
    );
    push_scalar_kv(
        &mut out,
        "MAX_N_FOR_ADD",
        &format_fortran_real(nml.max_n_for_add),
    );
    push_scalar_kv(
        &mut out,
        "MAX_A_FOR_ADD",
        &format_fortran_real(nml.max_a_for_add),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_MODEL_NUMBER",
        &nml.save_model_number.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_MODEL_FILENAME",
        &format_fortran_str(&nml.save_model_filename),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_MODEL_WHEN_TERMINATE",
        format_fortran_logical(nml.save_model_when_terminate),
    );
    push_array_kv(
        &mut out,
        "REQUIRED_TERMINATION_CODE_STRING",
        &nml.required_termination_code_string,
        |x| format_fortran_str(x),
    );
    push_scalar_kv(
        &mut out,
        "PROFILE_STARTING_MODEL",
        format_fortran_logical(nml.profile_starting_model),
    );
    push_scalar_kv(
        &mut out,
        "PROFILE_MODEL_NUMBER",
        &nml.profile_model_number.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "REPORT_RETRIES",
        format_fortran_logical(nml.report_retries),
    );
    push_scalar_kv(
        &mut out,
        "NET_REACTION_FILENAME",
        &format_fortran_str(&nml.net_reaction_filename),
    );
    push_scalar_kv(
        &mut out,
        "JINA_REACLIB_FILENAME",
        &format_fortran_str(&nml.jina_reaclib_filename),
    );
    push_scalar_kv(
        &mut out,
        "JINA_REACLIB_MIN_T9",
        &format_fortran_real(nml.jina_reaclib_min_t9),
    );
    push_scalar_kv(
        &mut out,
        "RATE_TABLES_DIR",
        &format_fortran_str(&nml.rate_tables_dir),
    );
    push_scalar_kv(
        &mut out,
        "RATE_CACHE_SUFFIX",
        &format_fortran_str(&nml.rate_cache_suffix),
    );
    push_array_kv(
        &mut out,
        "READ_EXTRA_STAR_JOB_INLIST",
        &nml.read_extra_star_job_inlist,
        |x| String::from(format_fortran_logical(*x)),
    );
    push_array_kv(
        &mut out,
        "EXTRA_STAR_JOB_INLIST_NAME",
        &nml.extra_star_job_inlist_name,
        |x| format_fortran_str(x),
    );
    push_scalar_kv(
        &mut out,
        "SET_ABUNDANCE_NZLO",
        &nml.set_abundance_nzlo.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_ABUNDANCE_NZHI",
        &nml.set_abundance_nzhi.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_ABUNDANCE",
        format_fortran_logical(nml.set_abundance),
    );
    push_scalar_kv(
        &mut out,
        "SET_INITIAL_ABUNDANCE",
        format_fortran_logical(nml.set_initial_abundance),
    );
    push_scalar_kv(&mut out, "CHEM_NAME", &format_fortran_str(&nml.chem_name));
    push_scalar_kv(&mut out, "NEW_FRAC", &format_fortran_real(nml.new_frac));
    push_scalar_kv(
        &mut out,
        "SET_ABUNDANCE_NZLO",
        &nml.set_abundance_nzlo.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SET_ABUNDANCE_NZHI",
        &nml.set_abundance_nzhi.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "REPLACE_ELEMENT",
        format_fortran_logical(nml.replace_element),
    );
    push_scalar_kv(
        &mut out,
        "REPLACE_INITIAL_ELEMENT",
        format_fortran_logical(nml.replace_initial_element),
    );
    push_scalar_kv(
        &mut out,
        "CHEM_NAME1",
        &format_fortran_str(&nml.chem_name1),
    );
    push_scalar_kv(
        &mut out,
        "CHEM_NAME2",
        &format_fortran_str(&nml.chem_name2),
    );
    push_scalar_kv(
        &mut out,
        "REPLACE_ELEMENT_NZLO",
        &nml.replace_element_nzlo.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "REPLACE_ELEMENT_NZHI",
        &nml.replace_element_nzhi.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "DO_SPECIAL_TEST",
        format_fortran_logical(nml.do_special_test),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_PULSE_DATA_FOR_MODEL_NUMBER",
        &nml.save_pulse_data_for_model_number.to_string(),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_PULSE_DATA_WHEN_TERMINATE",
        format_fortran_logical(nml.save_pulse_data_when_terminate),
    );
    push_scalar_kv(
        &mut out,
        "SAVE_PULSE_DATA_FILENAME",
        &format_fortran_str(&nml.save_pulse_data_filename),
    );
    push_scalar_kv(
        &mut out,
        "CHEM_ISOTOPES_FILENAME",
        &format_fortran_str(&nml.chem_isotopes_filename),
    );
    push_scalar_kv(
        &mut out,
        "IONIZATION_FILE_PREFIX",
        &format_fortran_str(&nml.ionization_file_prefix),
    );
    push_scalar_kv(
        &mut out,
        "IONIZATION_Z1_SUFFIX",
        &format_fortran_str(&nml.ionization_z1_suffix),
    );
    push_scalar_kv(&mut out, "EXTRAS_LIPAR", &nml.extras_lipar.to_string());
    push_scalar_kv(&mut out, "EXTRAS_LRPAR", &nml.extras_lrpar.to_string());
    push_scalar_kv(&mut out, "EXTRAS_LCPAR", &nml.extras_lcpar.to_string());
    push_scalar_kv(&mut out, "EXTRAS_LLPAR", &nml.extras_llpar.to_string());
    push_array_kv(&mut out, "EXTRAS_IPAR", &nml.extras_ipar, i64::to_string);
    push_array_kv(&mut out, "EXTRAS_RPAR", &nml.extras_rpar, |x| {
        format_fortran_real(*x)
    });
    push_array_kv(&mut out, "EXTRAS_CPAR", &nml.extras_cpar, |x| {
        format_fortran_str(x)
    });
    push_array_kv(&mut out, "EXTRAS_LPAR", &nml.extras_lpar, |x| {
        String::from(format_fortran_logical(*x))
    });
    push_scalar_kv(
        &mut out,
        "NUM_SPECIAL_RATE_FACTORS",
        &nml.num_special_rate_factors.to_string(),
    );
    push_array_kv(
        &mut out,
        "SPECIAL_RATE_FACTOR",
        &nml.special_rate_factor,
        |x| format_fortran_real(*x),
    );
    push_array_kv(
        &mut out,
        "FILENAME_OF_SPECIAL_RATE",
        &nml.filename_of_special_rate,
        |x| format_fortran_str(x),
    );
    push_array_kv(
        &mut out,
        "REACTION_FOR_SPECIAL_FACTOR",
        &nml.reaction_for_special_factor,
        |x| format_fortran_str(x),
    );
    push_scalar_kv(
        &mut out,
        "WARN_RUN_STAR_EXTRAS",
        format_fortran_logical(nml.warn_run_star_extras),
    );
    push_scalar_kv(
        &mut out,
        "REPORT_GARBAGE_COLLECTION",
        format_fortran_logical(nml.report_garbage_collection),
    );
    push_scalar_kv(
        &mut out,
        "NUM_STEPS_FOR_GARBAGE_COLLECTION",
        &nml.num_steps_for_garbage_collection.to_string(),
    );
    out.push_str(" /\n");
    out
}

/// Writes `&star_job` namelist values to `filename`, corresponding to
/// `do_write_star_job` (`star/private/star_job_ctrls_io.f90:1667-1690`).
pub fn do_write_star_job(
    job: &StarJobControls,
    rsp2: &Rsp2Controls,
    unwired: &StarJobUnwiredState,
    nml: &mut StarJobNamelistBuffer,
    filename: &Path,
) -> Result<(), StarError> {
    set_star_job_controls_for_writing(job, rsp2, unwired, nml);
    let fname_raw = filename.to_string_lossy();
    let fname = fname_raw.trim_end();
    let mut file = std::fs::File::create(fname).map_err(|e| {
        StarError::IoError(format!("failed to open \"{fname}\": {e}"))
    })?;
    let formatted = format_star_job_namelist(nml);
    file.write_all(formatted.as_bytes()).map_err(|e| {
        StarError::IoError(format!("failed to write \"{fname}\": {e}"))
    })?;
    Ok(())
}

/// Extracts the serialized `&star_job` namelist value matching `name`,
/// corresponding to `get_star_job` (`star/private/star_job_ctrls_io.f90:1693-1736`).
///
/// Reproduces upstream's `index(trim(str), trim(StrUpCase(name)) // '=')` scan
/// (including suffix matches against earlier controls such as `initial_age`
/// hitting `SET_INITIAL_AGE=`).
pub fn get_star_job(
    job: &StarJobControls,
    rsp2: &Rsp2Controls,
    unwired: &StarJobUnwiredState,
    nml: &mut StarJobNamelistBuffer,
    name: &str,
) -> Result<String, StarError> {
    set_star_job_controls_for_writing(job, rsp2, unwired, nml);
    let formatted = format_star_job_namelist(nml);
    scan_namelist_control(&formatted, name)
}

fn apply_star_job_assignment(
    job: &mut StarJobControls,
    rsp2: &mut Rsp2Controls,
    unwired: &mut StarJobUnwiredState,
    nml: &mut StarJobNamelistBuffer,
    assign: &NamelistAssignment,
) -> Result<(), StarError> {
    let key = assign.name.to_ascii_lowercase();
    match key.as_str() {
        "mesa_dir" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.mesa_dir.clone_from(&val);
            job.mesa_dir = val;
        }
        "eosdt_cache_dir" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.eosdt_cache_dir.clone_from(&val);
            unwired.eosdt_cache_dir = val;
        }
        "ionization_cache_dir" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.ionization_cache_dir.clone_from(&val);
            unwired.ionization_cache_dir = val;
        }
        "kap_cache_dir" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.kap_cache_dir.clone_from(&val);
            unwired.kap_cache_dir = val;
        }
        "rates_cache_dir" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.rates_cache_dir.clone_from(&val);
            unwired.rates_cache_dir = val;
        }
        "pause_before_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.pause_before_terminate = val;
            unwired.pause_before_terminate = val;
        }
        "profile_columns_file" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.profile_columns_file.clone_from(&val);
            job.profile_columns_file = val;
        }
        "history_columns_file" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.history_columns_file.clone_from(&val);
            job.history_columns_file = val;
        }
        "show_log_description_at_start" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.show_log_description_at_start = val;
            unwired.show_log_description_at_start = val;
        }
        "list_net_reactions" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.list_net_reactions = val;
            unwired.list_net_reactions = val;
        }
        "show_net_reactions_info" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.show_net_reactions_info = val;
            unwired.show_net_reactions_info = val;
        }
        "show_net_species_info" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.show_net_species_info = val;
            unwired.show_net_species_info = val;
        }
        "first_model_for_timing" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.first_model_for_timing = val;
            unwired.first_model_for_timing = val;
        }
        "steps_before_start_timing" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.steps_before_start_timing = val;
            unwired.steps_before_start_timing = val;
        }
        "show_eqns_and_vars_names" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.show_eqns_and_vars_names = val;
            unwired.show_eqns_and_vars_names = val;
        }
        "pgstar_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.pgstar_flag = val;
            job.pgstar_flag = val;
        }
        "disable_pgstar_during_relax_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.disable_pgstar_during_relax_flag = val;
            unwired.disable_pgstar_during_relax_flag = val;
        }
        "clear_initial_pgstar_history" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.clear_initial_pgstar_history = val;
            unwired.clear_initial_pgstar_history = val;
        }
        "clear_pgstar_history" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.clear_pgstar_history = val;
            unwired.clear_pgstar_history = val;
        }
        "save_pgstar_files_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.save_pgstar_files_when_terminate = val;
            unwired.save_pgstar_files_when_terminate = val;
        }
        "save_photo_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.save_photo_when_terminate = val;
            job.save_photo_when_terminate = val;
        }
        "load_saved_photo" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.load_saved_photo = val;
            unwired.load_saved_photo = val;
        }
        "saved_photo_name" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.saved_photo_name.clone_from(&val);
            unwired.saved_photo_name = val;
        }
        "save_photo_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.save_photo_filename.clone_from(&val);
            job.save_photo_filename = val;
        }
        "save_photo_number" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.save_photo_number = typed as i64;
            job.save_photo_number = typed;
        }
        "write_profile_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.write_profile_when_terminate = val;
            job.write_profile_when_terminate = val;
        }
        "show_retry_counts_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.show_retry_counts_when_terminate = val;
            unwired.show_retry_counts_when_terminate = val;
        }
        "show_timestep_limit_counts_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.show_timestep_limit_counts_when_terminate = val;
            unwired.show_timestep_limit_counts_when_terminate = val;
        }
        "filename_for_profile_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.filename_for_profile_when_terminate.clone_from(&val);
            job.filename_for_profile_when_terminate = val;
        }
        "create_pre_main_sequence_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.create_pre_main_sequence_model = val;
            job.create_pre_ms_model = val;
        }
        "pre_ms_relax_to_start_radiative_core" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.pre_ms_relax_to_start_radiative_core = val;
            job.pre_ms_relax_to_start_radiative_core = val;
        }
        "pre_ms_relax_num_steps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.pre_ms_relax_num_steps = typed as i64;
            job.pre_ms_relax_num_steps = typed;
        }
        "pre_ms_min_steps_before_check_radiative_core" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.pre_ms_min_steps_before_check_radiative_core = typed as i64;
            job.pre_ms_min_steps_before_check_radiative_core = typed;
        }
        "pre_ms_check_radiative_core_start" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_check_radiative_core_start = val;
            job.pre_ms_check_radiative_core_start = val;
        }
        "pre_ms_check_radiative_core_stop" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_check_radiative_core_stop = val;
            job.pre_ms_check_radiative_core_stop = val;
        }
        "pre_ms_check_radiative_core_lnuc_div_l_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_check_radiative_core_lnuc_div_l_limit = val;
            job.pre_ms_check_radiative_core_lnuc_div_l_limit = val;
        }
        "pre_ms_check_radiative_core_min_mass" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_check_radiative_core_min_mass = val;
            job.pre_ms_check_radiative_core_min_mass = val;
        }
        "pre_ms_t_c" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_t_c = val;
            job.pre_ms_t_c = val;
        }
        "pre_ms_guess_rho_c" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_guess_rho_c = val;
            job.pre_ms_guess_rho_c = val;
        }
        "pre_ms_d_log10_p" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_d_log10_p = val;
            job.pre_ms_d_log10_p = val;
        }
        "pre_ms_logt_surf_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_logt_surf_limit = val;
            job.pre_ms_log_t_surf_limit = val;
        }
        "pre_ms_logp_surf_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.pre_ms_logp_surf_limit = val;
            job.pre_ms_log_p_surf_limit = val;
        }
        "create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.create_initial_model = val;
            job.create_initial_model = val;
        }
        "initial_model_relax_num_steps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.initial_model_relax_num_steps = typed as i64;
            job.initial_model_relax_num_steps = typed;
        }
        "radius_in_cm_for_create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.radius_in_cm_for_create_initial_model = val;
            job.radius_in_cm_for_create_initial_model = val;
        }
        "mass_in_gm_for_create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.mass_in_gm_for_create_initial_model = val;
            job.mass_in_gm_for_create_initial_model = val;
        }
        "center_logp_1st_try_for_create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.center_logp_1st_try_for_create_initial_model = val;
            job.center_log_p_1st_try_for_create_initial_model = val;
        }
        "entropy_1st_try_for_create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.entropy_1st_try_for_create_initial_model = val;
            job.entropy_1st_try_for_create_initial_model = val;
        }
        "abs_e01_tolerance_for_create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.abs_e01_tolerance_for_create_initial_model = val;
            job.abs_e01_tolerance_for_create_initial_model = val;
        }
        "abs_e02_tolerance_for_create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.abs_e02_tolerance_for_create_initial_model = val;
            job.abs_e02_tolerance_for_create_initial_model = val;
        }
        "max_tries_for_create_initial_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.max_tries_for_create_initial_model = typed as i64;
            job.max_tries_for_create_initial_model = typed;
        }
        "initial_model_eps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.initial_model_eps = val;
            job.initial_model_eps = val;
        }
        "save_star_job_namelist" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.save_star_job_namelist = val;
            unwired.save_star_job_namelist = val;
        }
        "star_job_namelist_name" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.star_job_namelist_name.clone_from(&val);
            unwired.star_job_namelist_name = val;
        }
        "echo_at_start" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.echo_at_start.clone_from(&val);
            unwired.echo_at_start = val;
        }
        "echo_at_end" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.echo_at_end.clone_from(&val);
            unwired.echo_at_end = val;
        }
        "load_saved_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.load_saved_model = val;
            job.load_saved_model = val;
        }
        "load_model_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.load_model_filename.clone_from(&val);
            job.saved_model_name = val;
        }
        "create_merger_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.create_merger_model = val;
            unwired.create_merger_model = val;
        }
        "saved_model_for_merger_1" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.saved_model_for_merger_1.clone_from(&val);
            unwired.saved_model_for_merger_1 = val;
        }
        "saved_model_for_merger_2" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.saved_model_for_merger_2.clone_from(&val);
            unwired.saved_model_for_merger_2 = val;
        }
        "set_max_dt_to_frac_lifetime" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_max_dt_to_frac_lifetime = val;
            unwired.set_max_dt_to_frac_lifetime = val;
        }
        "max_frac_of_lifetime_per_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_frac_of_lifetime_per_step = val;
            unwired.max_frac_of_lifetime_per_step = val;
        }
        "astero_just_call_my_extras_check_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.astero_just_call_my_extras_check_model = val;
            job.astero_just_call_my_extras_check_model = val;
        }
        "relax_mass" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_mass = val;
            job.relax_mass = val;
        }
        "relax_initial_mass" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_mass = val;
            job.relax_initial_mass = val;
        }
        "new_mass" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_mass = val;
            job.new_mass = val;
        }
        "lg_max_abs_mdot" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.lg_max_abs_mdot = val;
            job.lg_max_abs_mdot = val;
        }
        "relax_mass_to_remove_h_env" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_mass_to_remove_h_env = val;
            job.relax_mass_to_remove_h_env = val;
        }
        "relax_initial_mass_to_remove_h_env" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_mass_to_remove_h_env = val;
            job.relax_initial_mass_to_remove_h_env = val;
        }
        "extra_mass_retained_by_remove_h_env" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.extra_mass_retained_by_remove_h_env = val;
            job.extra_mass_retained_by_remove_h_env = val;
        }
        "relax_mass_scale" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_mass_scale = val;
            job.relax_mass_scale = val;
        }
        "relax_initial_mass_scale" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_mass_scale = val;
            job.relax_initial_mass_scale = val;
        }
        "dlgm_per_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dlgm_per_step = val;
            job.dlgm_per_step = val;
        }
        "relax_m_center_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_m_center_dt = val;
            job.relax_m_center_dt = val;
        }
        "change_mass_years_for_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.change_mass_years_for_dt = val;
            job.change_mass_years_for_dt = val;
        }
        "relax_m_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_m_center = val;
            job.relax_m_center = val;
        }
        "relax_initial_m_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_m_center = val;
            job.relax_initial_m_center = val;
        }
        "relax_core" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_core = val;
            job.relax_core = val;
        }
        "relax_initial_core" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_core = val;
            job.relax_initial_core = val;
        }
        "new_core_mass" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_core_mass = val;
            job.new_core_mass = val;
        }
        "dlg_core_mass_per_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dlg_core_mass_per_step = val;
            job.dlg_core_mass_per_step = val;
        }
        "relax_core_years_for_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_core_years_for_dt = val;
            job.relax_core_years_for_dt = val;
        }
        "core_avg_rho" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.core_avg_rho = val;
            job.core_avg_rho = val;
        }
        "core_avg_eps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.core_avg_eps = val;
            job.core_avg_eps = val;
        }
        "relax_r_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_r_center = val;
            job.relax_r_center = val;
        }
        "relax_initial_r_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_r_center = val;
            unwired.relax_initial_r_center = val;
        }
        "new_r_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_r_center = val;
            job.new_r_center = val;
        }
        "dlgr_per_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dlgr_per_step = val;
            unwired.dlgr_per_step = val;
        }
        "relax_r_center_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_r_center_dt = val;
            unwired.relax_r_center_dt = val;
        }
        "set_v_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_v_center = val;
            job.set_v_center = val;
        }
        "set_initial_v_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_v_center = val;
            job.set_initial_v_center = val;
        }
        "relax_v_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_v_center = val;
            unwired.relax_v_center = val;
        }
        "relax_initial_v_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_v_center = val;
            unwired.relax_initial_v_center = val;
        }
        "new_v_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_v_center = val;
            job.new_v_center = val;
        }
        "dv_per_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dv_per_step = val;
            unwired.dv_per_step = val;
        }
        "relax_v_center_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_v_center_dt = val;
            unwired.relax_v_center_dt = val;
        }
        "zero_alpha_rti" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.zero_alpha_rti = val;
            unwired.zero_alpha_rti = val;
        }
        "zero_initial_alpha_rti" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.zero_initial_alpha_rti = val;
            unwired.zero_initial_alpha_rti = val;
        }
        "set_l_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_l_center = val;
            job.set_l_center = val;
        }
        "set_initial_l_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_l_center = val;
            job.set_initial_l_center = val;
        }
        "relax_l_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_l_center = val;
            job.relax_l_center = val;
        }
        "relax_initial_l_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_l_center = val;
            unwired.relax_initial_l_center = val;
        }
        "new_l_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_l_center = val;
            job.new_l_center = val;
        }
        "dlgl_per_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dlgl_per_step = val;
            unwired.dlgl_per_step = val;
        }
        "relax_l_center_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_l_center_dt = val;
            unwired.relax_l_center_dt = val;
        }
        "remove_center_at_cell_k" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.remove_center_at_cell_k = val;
            unwired.remove_center_at_cell_k = val;
        }
        "remove_center_by_temperature" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_temperature = val;
            unwired.remove_center_by_temperature = val;
        }
        "remove_center_by_mass_fraction_q" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_mass_fraction_q = val;
            unwired.remove_center_by_mass_fraction_q = val;
        }
        "remove_center_by_delta_mass_gm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_delta_mass_gm = val;
            unwired.remove_center_by_delta_mass_gm = val;
        }
        "remove_center_by_delta_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_delta_mass_msun = val;
            unwired.remove_center_by_delta_mass_msun = val;
        }
        "remove_center_by_mass_gm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_mass_gm = val;
            unwired.remove_center_by_mass_gm = val;
        }
        "remove_center_by_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_mass_msun = val;
            unwired.remove_center_by_mass_msun = val;
        }
        "remove_center_by_radius_cm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_radius_cm = val;
            unwired.remove_center_by_radius_cm = val;
        }
        "remove_center_by_radius_rsun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_radius_rsun = val;
            unwired.remove_center_by_radius_rsun = val;
        }
        "remove_center_by_he4" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_he4 = val;
            unwired.remove_center_by_he4 = val;
        }
        "remove_center_by_c12_o16" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_c12_o16 = val;
            unwired.remove_center_by_c12_o16 = val;
        }
        "remove_center_by_si28" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_si28 = val;
            unwired.remove_center_by_si28 = val;
        }
        "remove_center_to_reduce_co56_ni56" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_to_reduce_co56_ni56 = val;
            unwired.remove_center_to_reduce_co56_ni56 = val;
        }
        "remove_center_by_ye" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_ye = val;
            unwired.remove_center_by_ye = val;
        }
        "remove_center_by_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_entropy = val;
            job.remove_center_by_entropy = val;
        }
        "remove_center_by_infall_kms" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_by_infall_kms = val;
            unwired.remove_center_by_infall_kms = val;
        }
        "remove_center_at_inner_max_abs_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_center_at_inner_max_abs_v = val;
            unwired.remove_center_at_inner_max_abs_v = val;
        }
        "remove_fe_core" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_fe_core = val;
            unwired.remove_fe_core = val;
        }
        "remove_fallback_at_each_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_fallback_at_each_step = val;
            job.remove_fallback_at_each_step = val;
        }
        "fallback_check_total_energy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.fallback_check_total_energy = val;
            job.fallback_check_total_energy = val;
        }
        "remove_fallback_speed_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_fallback_speed_limit = val;
            job.remove_fallback_speed_limit = val;
        }
        "remove_center_set_zero_v_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_center_set_zero_v_center = val;
            job.remove_center_set_zero_v_center = val;
        }
        "limit_center_logp_at_each_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.limit_center_logp_at_each_step = val;
            unwired.limit_center_logp_at_each_step = val;
        }
        "remove_center_adjust_l_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_center_adjust_l_center = val;
            job.remove_center_adjust_l_center = val;
        }
        "remove_center_logrho_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_center_logrho_limit = val;
            unwired.remove_center_logrho_limit = val;
        }
        "remove_initial_center_at_cell_k" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.remove_initial_center_at_cell_k = val;
            unwired.remove_initial_center_at_cell_k = val;
        }
        "remove_initial_center_by_temperature" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_temperature = val;
            job.remove_initial_center_by_temperature = val;
        }
        "remove_initial_center_by_mass_fraction_q" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_mass_fraction_q = val;
            unwired.remove_initial_center_by_mass_fraction_q = val;
        }
        "remove_initial_center_by_delta_mass_gm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_delta_mass_gm = val;
            unwired.remove_initial_center_by_delta_mass_gm = val;
        }
        "remove_initial_center_by_delta_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_delta_mass_msun = val;
            unwired.remove_initial_center_by_delta_mass_msun = val;
        }
        "remove_initial_center_by_mass_gm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_mass_gm = val;
            unwired.remove_initial_center_by_mass_gm = val;
        }
        "remove_initial_center_by_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_mass_msun = val;
            unwired.remove_initial_center_by_mass_msun = val;
        }
        "remove_initial_center_by_radius_cm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_radius_cm = val;
            unwired.remove_initial_center_by_radius_cm = val;
        }
        "remove_initial_center_by_radius_rsun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_radius_rsun = val;
            unwired.remove_initial_center_by_radius_rsun = val;
        }
        "remove_initial_center_by_he4" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_he4 = val;
            unwired.remove_initial_center_by_he4 = val;
        }
        "remove_initial_center_by_c12_o16" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_c12_o16 = val;
            unwired.remove_initial_center_by_c12_o16 = val;
        }
        "remove_initial_center_by_si28" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_si28 = val;
            unwired.remove_initial_center_by_si28 = val;
        }
        "remove_initial_center_to_reduce_co56_ni56" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_to_reduce_co56_ni56 = val;
            unwired.remove_initial_center_to_reduce_co56_ni56 = val;
        }
        "remove_initial_center_by_ye" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_ye = val;
            unwired.remove_initial_center_by_ye = val;
        }
        "remove_initial_center_by_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_entropy = val;
            job.remove_initial_center_by_entropy = val;
        }
        "remove_initial_center_by_infall_kms" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_center_by_infall_kms = val;
            unwired.remove_initial_center_by_infall_kms = val;
        }
        "remove_initial_center_at_inner_max_abs_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_initial_center_at_inner_max_abs_v = val;
            unwired.remove_initial_center_at_inner_max_abs_v = val;
        }
        "remove_initial_fe_core" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_initial_fe_core = val;
            unwired.remove_initial_fe_core = val;
        }
        "zero_initial_inner_v_by_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.zero_initial_inner_v_by_mass_msun = val;
            unwired.zero_initial_inner_v_by_mass_msun = val;
        }
        "zero_inner_v_by_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.zero_inner_v_by_mass_msun = val;
            unwired.zero_inner_v_by_mass_msun = val;
        }
        "remove_surface_at_cell_k" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.remove_surface_at_cell_k = val;
            unwired.remove_surface_at_cell_k = val;
        }
        "remove_surface_at_he_core_boundary" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_at_he_core_boundary = val;
            unwired.remove_surface_at_he_core_boundary = val;
        }
        "remove_surface_by_optical_depth" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_optical_depth = val;
            unwired.remove_surface_by_optical_depth = val;
        }
        "remove_surface_by_density" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_density = val;
            unwired.remove_surface_by_density = val;
        }
        "remove_surface_by_pressure" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_pressure = val;
            unwired.remove_surface_by_pressure = val;
        }
        "remove_surface_by_mass_fraction_q" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_mass_fraction_q = val;
            unwired.remove_surface_by_mass_fraction_q = val;
        }
        "remove_surface_by_mass_gm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_mass_gm = val;
            unwired.remove_surface_by_mass_gm = val;
        }
        "remove_surface_by_radius_cm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_radius_cm = val;
            unwired.remove_surface_by_radius_cm = val;
        }
        "remove_surface_by_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_mass_msun = val;
            unwired.remove_surface_by_mass_msun = val;
        }
        "remove_surface_by_radius_rsun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_radius_rsun = val;
            unwired.remove_surface_by_radius_rsun = val;
        }
        "remove_surface_by_v_surf_km_s" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_v_surf_km_s = val;
            unwired.remove_surface_by_v_surf_km_s = val;
        }
        "remove_surface_by_v_surf_div_cs" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_v_surf_div_cs = val;
            unwired.remove_surface_by_v_surf_div_cs = val;
        }
        "remove_surface_by_v_surf_div_v_escape" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_surface_by_v_surf_div_v_escape = val;
            unwired.remove_surface_by_v_surf_div_v_escape = val;
        }
        "min_q_for_remove_surface_by_v_surf_div_v_escape" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.min_q_for_remove_surface_by_v_surf_div_v_escape = val;
            unwired.min_q_for_remove_surface_by_v_surf_div_v_escape = val;
        }
        "max_q_for_remove_surface_by_v_surf_div_v_escape" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_q_for_remove_surface_by_v_surf_div_v_escape = val;
            unwired.max_q_for_remove_surface_by_v_surf_div_v_escape = val;
        }
        "remove_surface_do_jrot" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_surface_do_jrot = val;
            job.remove_surface_do_jrot = val;
        }
        "remove_surface_do_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_surface_do_entropy = val;
            job.remove_surface_do_entropy = val;
        }
        "remove_surface_turn_off_energy_sources_and_sinks" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_surface_turn_off_energy_sources_and_sinks = val;
            job.remove_surface_turn_off_energy_sources_and_sinks = val;
        }
        "remove_surface_by_relax_to_star_cut" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.remove_surface_by_relax_to_star_cut = val;
            job.remove_surface_by_relax_to_star_cut = val;
        }
        "remove_initial_surface_at_cell_k" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.remove_initial_surface_at_cell_k = val;
            unwired.remove_initial_surface_at_cell_k = val;
        }
        "remove_initial_surface_at_he_core_boundary" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_at_he_core_boundary = val;
            unwired.remove_initial_surface_at_he_core_boundary = val;
        }
        "remove_initial_surface_by_optical_depth" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_optical_depth = val;
            unwired.remove_initial_surface_by_optical_depth = val;
        }
        "remove_initial_surface_by_density" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_density = val;
            unwired.remove_initial_surface_by_density = val;
        }
        "remove_initial_surface_by_pressure" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_pressure = val;
            unwired.remove_initial_surface_by_pressure = val;
        }
        "remove_initial_surface_by_mass_fraction_q" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_mass_fraction_q = val;
            unwired.remove_initial_surface_by_mass_fraction_q = val;
        }
        "remove_initial_surface_by_mass_gm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_mass_gm = val;
            unwired.remove_initial_surface_by_mass_gm = val;
        }
        "remove_initial_surface_by_radius_cm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_radius_cm = val;
            unwired.remove_initial_surface_by_radius_cm = val;
        }
        "remove_initial_surface_by_mass_msun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_mass_msun = val;
            unwired.remove_initial_surface_by_mass_msun = val;
        }
        "remove_initial_surface_by_radius_rsun" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_radius_rsun = val;
            unwired.remove_initial_surface_by_radius_rsun = val;
        }
        "remove_initial_surface_by_v_surf_km_s" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_v_surf_km_s = val;
            unwired.remove_initial_surface_by_v_surf_km_s = val;
        }
        "remove_initial_surface_by_v_surf_div_cs" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_v_surf_div_cs = val;
            unwired.remove_initial_surface_by_v_surf_div_cs = val;
        }
        "remove_initial_surface_by_v_surf_div_v_escape" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.remove_initial_surface_by_v_surf_div_v_escape = val;
            unwired.remove_initial_surface_by_v_surf_div_v_escape = val;
        }
        "report_mass_not_fe56" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.report_mass_not_fe56 = val;
            unwired.report_mass_not_fe56 = val;
        }
        "relax_dxdt_nuc_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_dxdt_nuc_factor = val;
            unwired.relax_dxdt_nuc_factor = val;
        }
        "relax_initial_dxdt_nuc_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_dxdt_nuc_factor = val;
            unwired.relax_initial_dxdt_nuc_factor = val;
        }
        "new_dxdt_nuc_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_dxdt_nuc_factor = val;
            unwired.new_dxdt_nuc_factor = val;
        }
        "dxdt_nuc_factor_multiplier" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dxdt_nuc_factor_multiplier = val;
            unwired.dxdt_nuc_factor_multiplier = val;
        }
        "relax_eps_nuc_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_eps_nuc_factor = val;
            unwired.relax_eps_nuc_factor = val;
        }
        "relax_initial_eps_nuc_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_eps_nuc_factor = val;
            unwired.relax_initial_eps_nuc_factor = val;
        }
        "new_eps_nuc_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_eps_nuc_factor = val;
            unwired.new_eps_nuc_factor = val;
        }
        "eps_nuc_factor_multiplier" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.eps_nuc_factor_multiplier = val;
            unwired.eps_nuc_factor_multiplier = val;
        }
        "relax_opacity_max" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_opacity_max = val;
            unwired.relax_opacity_max = val;
        }
        "relax_initial_opacity_max" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_opacity_max = val;
            unwired.relax_initial_opacity_max = val;
        }
        "new_opacity_max" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_opacity_max = val;
            unwired.new_opacity_max = val;
        }
        "opacity_max_multiplier" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.opacity_max_multiplier = val;
            unwired.opacity_max_multiplier = val;
        }
        "relax_max_surf_dq" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_max_surf_dq = val;
            unwired.relax_max_surf_dq = val;
        }
        "relax_initial_max_surf_dq" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_max_surf_dq = val;
            unwired.relax_initial_max_surf_dq = val;
        }
        "new_max_surf_dq" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_max_surf_dq = val;
            unwired.new_max_surf_dq = val;
        }
        "max_surf_dq_multiplier" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_surf_dq_multiplier = val;
            unwired.max_surf_dq_multiplier = val;
        }
        "relax_tau_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_tau_factor = val;
            job.relax_tau_factor = val;
        }
        "relax_initial_tau_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_tau_factor = val;
            job.relax_initial_tau_factor = val;
        }
        "set_tau_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_tau_factor = val;
            job.set_tau_factor = val;
        }
        "set_initial_tau_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_tau_factor = val;
            job.set_initial_tau_factor = val;
        }
        "relax_to_this_tau_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_to_this_tau_factor = val;
            job.relax_to_this_tau_factor = val;
        }
        "set_to_this_tau_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.set_to_this_tau_factor = val;
            job.set_to_this_tau_factor = val;
        }
        "dlogtau_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dlogtau_factor = val;
            job.dlogtau_factor = val;
        }
        "set_tau_factor_after_core_he_burn" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.set_tau_factor_after_core_he_burn = val;
            job.set_tau_factor_after_core_he_burn = val;
        }
        "set_tau_factor_after_core_c_burn" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.set_tau_factor_after_core_c_burn = val;
            job.set_tau_factor_after_core_c_burn = val;
        }
        "relax_tau_factor_after_core_he_burn" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_tau_factor_after_core_he_burn = val;
            job.relax_tau_factor_after_core_he_burn = val;
        }
        "relax_tau_factor_after_core_c_burn" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_tau_factor_after_core_c_burn = val;
            job.relax_tau_factor_after_core_c_burn = val;
        }
        "relax_to_this_opacity_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_to_this_opacity_factor = val;
            unwired.relax_to_this_opacity_factor = val;
        }
        "d_opacity_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.d_opacity_factor = val;
            unwired.d_opacity_factor = val;
        }
        "relax_opacity_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_opacity_factor = val;
            unwired.relax_opacity_factor = val;
        }
        "relax_initial_opacity_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_opacity_factor = val;
            unwired.relax_initial_opacity_factor = val;
        }
        "adjust_tau_factor_to_surf_density" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.adjust_tau_factor_to_surf_density = val;
            job.adjust_tau_factor_to_surf_density = val;
        }
        "base_for_adjust_tau_factor_to_surf_density" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.base_for_adjust_tau_factor_to_surf_density = val;
            job.base_for_adjust_tau_factor_to_surf_density = val;
        }
        "relax_tsurf_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_tsurf_factor = val;
            unwired.relax_tsurf_factor = val;
        }
        "relax_initial_tsurf_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_tsurf_factor = val;
            unwired.relax_initial_tsurf_factor = val;
        }
        "set_tsurf_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_tsurf_factor = val;
            unwired.set_tsurf_factor = val;
        }
        "set_initial_tsurf_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_tsurf_factor = val;
            unwired.set_initial_tsurf_factor = val;
        }
        "relax_to_this_tsurf_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_to_this_tsurf_factor = val;
            unwired.relax_to_this_tsurf_factor = val;
        }
        "set_to_this_tsurf_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.set_to_this_tsurf_factor = val;
            unwired.set_to_this_tsurf_factor = val;
        }
        "dlogtsurf_factor" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.dlogtsurf_factor = val;
            unwired.dlogtsurf_factor = val;
        }
        "relax_irradiation" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_irradiation = val;
            job.relax_irradiation = val;
        }
        "relax_initial_irradiation" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_irradiation = val;
            job.relax_initial_irradiation = val;
        }
        "set_irradiation" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_irradiation = val;
            job.set_irradiation = val;
        }
        "set_initial_irradiation" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_irradiation = val;
            job.set_initial_irradiation = val;
        }
        "relax_irradiation_min_steps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.relax_irradiation_min_steps = val;
            job.relax_irradiation_min_steps = val;
        }
        "relax_to_this_irrad_flux" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_to_this_irrad_flux = val;
            job.new_irradiation_flux = val;
        }
        "set_to_this_irrad_flux" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.set_to_this_irrad_flux = val;
            job.set_to_this_irrad_flux = val;
        }
        "irrad_col_depth" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.irrad_col_depth = val;
            job.column_depth_for_irradiation = val;
        }
        "relax_irradiation_max_yrs_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_irradiation_max_yrs_dt = val;
            job.relax_irradiation_max_yrs_dt = val;
        }
        "relax_mass_change" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_mass_change = val;
            unwired.relax_mass_change = val;
        }
        "relax_initial_mass_change" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_mass_change = val;
            unwired.relax_initial_mass_change = val;
        }
        "relax_mass_change_min_steps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.relax_mass_change_min_steps = val;
            unwired.relax_mass_change_min_steps = val;
        }
        "relax_mass_change_max_yrs_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_mass_change_max_yrs_dt = val;
            unwired.relax_mass_change_max_yrs_dt = val;
        }
        "relax_mass_change_init_mdot" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_mass_change_init_mdot = val;
            unwired.relax_mass_change_init_mdot = val;
        }
        "relax_mass_change_final_mdot" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_mass_change_final_mdot = val;
            unwired.relax_mass_change_final_mdot = val;
        }
        "change_rti_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_rti_flag = val;
            unwired.change_rti_flag = val;
        }
        "change_initial_rti_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_rti_flag = val;
            job.change_initial_rti_flag = val;
        }
        "new_rti_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_rti_flag = val;
            job.new_rti_flag = val;
        }
        "change_rsp_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_rsp_flag = val;
            rsp2.change_rsp_flag = val;
        }
        "change_initial_rsp_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_rsp_flag = val;
            unwired.change_initial_rsp_flag = val;
        }
        "new_rsp_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_rsp_flag = val;
            rsp2.new_rsp_flag = val;
        }
        "change_rsp2_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_rsp2_flag = val;
            rsp2.change_rsp2_flag = val;
        }
        "change_initial_rsp2_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_rsp2_flag = val;
            unwired.change_initial_rsp2_flag = val;
        }
        "change_rsp2_flag_at_model_number" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.change_rsp2_flag_at_model_number = typed as i64;
            rsp2.change_rsp2_flag_at_model_number = typed;
        }
        "new_rsp2_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_rsp2_flag = val;
            rsp2.new_rsp2_flag = val;
        }
        "create_rsp2_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.create_rsp2_model = val;
            rsp2.create_rsp2_model = val;
        }
        "change_w_div_wc_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_w_div_wc_flag = val;
            job.change_w_div_wc_flag = val;
        }
        "change_initial_w_div_wc_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_w_div_wc_flag = val;
            job.change_initial_w_div_wc_flag = val;
        }
        "new_w_div_wc_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_w_div_wc_flag = val;
            job.new_w_div_wc_flag = val;
        }
        "change_j_rot_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_j_rot_flag = val;
            unwired.change_j_rot_flag = val;
        }
        "change_initial_j_rot_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_j_rot_flag = val;
            unwired.change_initial_j_rot_flag = val;
        }
        "new_j_rot_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_j_rot_flag = val;
            unwired.new_j_rot_flag = val;
        }
        "create_rsp_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.create_rsp_model = val;
            job.create_rsp_model = val;
        }
        "change_v_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_v_flag = val;
            job.change_v_flag = val;
        }
        "change_initial_v_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_v_flag = val;
            unwired.change_initial_v_flag = val;
        }
        "new_v_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_v_flag = val;
            job.new_v_flag = val;
        }
        "change_d_omega_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_d_omega_flag = val;
            job.change_d_omega_flag = val;
        }
        "change_initial_d_omega_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_d_omega_flag = val;
            unwired.change_initial_d_omega_flag = val;
        }
        "new_d_omega_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_d_omega_flag = val;
            job.new_d_omega_flag = val;
        }
        "change_am_nu_rot_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_am_nu_rot_flag = val;
            job.change_am_nu_rot_flag = val;
        }
        "change_initial_am_nu_rot_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_am_nu_rot_flag = val;
            unwired.change_initial_am_nu_rot_flag = val;
        }
        "new_am_nu_rot_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_am_nu_rot_flag = val;
            job.new_am_nu_rot_flag = val;
        }
        "use_d_omega_for_am_nu_rot" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.use_d_omega_for_am_nu_rot = val;
            job.use_d_omega_for_am_nu_rot = val;
        }
        "change_u_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_u_flag = val;
            job.change_u_flag = val;
        }
        "change_initial_u_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_u_flag = val;
            unwired.change_initial_u_flag = val;
        }
        "new_u_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_u_flag = val;
            job.new_u_flag = val;
        }
        "change_reconstruction_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_reconstruction_flag = val;
            unwired.change_reconstruction_flag = val;
        }
        "change_initial_reconstruction_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_reconstruction_flag = val;
            unwired.change_initial_reconstruction_flag = val;
        }
        "new_reconstruction_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_reconstruction_flag = val;
            unwired.new_reconstruction_flag = val;
        }
        "center_ye_limit_for_v_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.center_ye_limit_for_v_flag = val;
            unwired.center_ye_limit_for_v_flag = val;
        }
        "change_rotation_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_rotation_flag = val;
            job.change_rotation_flag = val;
        }
        "change_initial_rotation_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_rotation_flag = val;
            unwired.change_initial_rotation_flag = val;
        }
        "new_rotation_flag" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.new_rotation_flag = val;
            job.new_rotation_flag = val;
        }
        "use_w_div_wc_flag_with_rotation" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.use_w_div_wc_flag_with_rotation = val;
            unwired.use_w_div_wc_flag_with_rotation = val;
        }
        "use_j_rot_flag_with_rotation" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.use_j_rot_flag_with_rotation = val;
            unwired.use_j_rot_flag_with_rotation = val;
        }
        "set_omega" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_omega = val;
            job.set_omega = val;
        }
        "set_initial_omega" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_omega = val;
            job.set_initial_omega = val;
        }
        "set_omega_step_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.set_omega_step_limit = typed as i64;
            job.set_omega_step_limit = typed;
        }
        "set_near_zams_omega_steps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.set_near_zams_omega_steps = typed as i64;
            job.set_near_zams_omega_steps = typed;
        }
        "new_omega" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_omega = val;
            job.new_omega = val;
        }
        "set_omega_div_omega_crit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_omega_div_omega_crit = val;
            job.set_omega_div_omega_crit = val;
        }
        "set_initial_omega_div_omega_crit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_omega_div_omega_crit = val;
            job.set_initial_omega_div_omega_crit = val;
        }
        "set_omega_div_omega_crit_step_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.set_omega_div_omega_crit_step_limit = typed as i64;
            job.set_omega_div_omega_crit_step_limit = typed;
        }
        "set_near_zams_omega_div_omega_crit_steps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.set_near_zams_omega_div_omega_crit_steps = typed as i64;
            job.set_near_zams_omega_div_omega_crit_steps = typed;
        }
        "new_omega_div_omega_crit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_omega_div_omega_crit = val;
            job.new_omega_div_omega_crit = val;
        }
        "set_surface_rotation_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_surface_rotation_v = val;
            job.set_surface_rotation_v = val;
        }
        "set_initial_surface_rotation_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_surface_rotation_v = val;
            job.set_initial_surface_rotation_v = val;
        }
        "set_surf_rotation_v_step_limit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.set_surf_rotation_v_step_limit = typed as i64;
            job.set_surf_rotation_v_step_limit = typed;
        }
        "set_near_zams_surface_rotation_v_steps" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.set_near_zams_surface_rotation_v_steps = typed as i64;
            job.set_near_zams_surface_rotation_v_steps = typed;
        }
        "new_surface_rotation_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_surface_rotation_v = val;
            job.new_surface_rotation_v = val;
        }
        "relax_omega" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_omega = val;
            job.relax_omega = val;
        }
        "relax_initial_omega" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_omega = val;
            job.relax_initial_omega = val;
        }
        "near_zams_relax_omega" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.near_zams_relax_omega = val;
            job.near_zams_relax_omega = val;
        }
        "relax_omega_div_omega_crit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_omega_div_omega_crit = val;
            job.relax_omega_div_omega_crit = val;
        }
        "relax_initial_omega_div_omega_crit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_omega_div_omega_crit = val;
            job.relax_initial_omega_div_omega_crit = val;
        }
        "near_zams_relax_omega_div_omega_crit" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.near_zams_relax_omega_div_omega_crit = val;
            job.near_zams_relax_omega_div_omega_crit = val;
        }
        "relax_surface_rotation_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_surface_rotation_v = val;
            job.relax_surface_rotation_v = val;
        }
        "relax_initial_surface_rotation_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_surface_rotation_v = val;
            job.relax_initial_surface_rotation_v = val;
        }
        "near_zams_relax_initial_surface_rotation_v" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.near_zams_relax_initial_surface_rotation_v = val;
            job.near_zams_relax_initial_surface_rotation_v = val;
        }
        "num_steps_to_relax_rotation" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.num_steps_to_relax_rotation = typed as i64;
            job.num_steps_to_relax_rotation = typed;
        }
        "relax_omega_max_yrs_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_omega_max_yrs_dt = val;
            job.relax_omega_max_yrs_dt = val;
        }
        "set_uniform_initial_composition" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_uniform_initial_composition = val;
            job.set_uniform_initial_composition = val;
        }
        "initial_h1" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.initial_h1 = val;
            job.initial_h1 = val;
        }
        "initial_h2" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.initial_h2 = val;
            job.initial_h2 = val;
        }
        "initial_he3" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.initial_he3 = val;
            job.initial_he3 = val;
        }
        "initial_he4" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.initial_he4 = val;
            job.initial_he4 = val;
        }
        "initial_zfracs" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_i32(assign, "star_job")?;
            nml.initial_zfracs = i64::from(typed);
            job.initial_zfracs = typed;
        }
        "dump_missing_metals_into_heaviest" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.dump_missing_metals_into_heaviest = val;
            job.dump_missing_metals_into_heaviest = val;
        }
        "relax_initial_composition" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_composition = val;
            job.relax_initial_composition = val;
        }
        "relax_initial_to_xaccrete" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_to_xaccrete = val;
            job.relax_initial_to_xaccrete = val;
        }
        "relax_composition_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.relax_composition_filename.clone_from(&val);
            job.relax_composition_filename = val;
        }
        "num_steps_to_relax_composition" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_usize(assign, "star_job")?;
            nml.num_steps_to_relax_composition = typed as i64;
            job.num_steps_to_relax_composition = typed;
        }
        "timescale_for_relax_composition" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.timescale_for_relax_composition = val;
            job.timescale_for_relax_composition = val;
        }
        "relax_initial_angular_momentum" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_angular_momentum = val;
            job.relax_initial_angular_momentum = val;
        }
        "max_steps_to_relax_angular_momentum" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_usize(assign, "star_job")?;
            nml.max_steps_to_relax_angular_momentum = typed as i64;
            job.max_steps_to_relax_angular_momentum = typed;
        }
        "timescale_for_relax_angular_momentum" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.timescale_for_relax_angular_momentum = val;
            job.timescale_for_relax_angular_momentum = val;
        }
        "max_dt_for_relax_angular_momentum" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_dt_for_relax_angular_momentum = val;
            job.max_dt_for_relax_angular_momentum = val;
        }
        "relax_angular_momentum_constant_omega_center" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_angular_momentum_constant_omega_center = val;
            job.relax_angular_momentum_constant_omega_center = val;
        }
        "num_timescales_for_relax_angular_momentum" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.num_timescales_for_relax_angular_momentum = val;
            job.num_timescales_for_relax_angular_momentum = val;
        }
        "relax_angular_momentum_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.relax_angular_momentum_filename.clone_from(&val);
            unwired.relax_angular_momentum_filename = val;
        }
        "relax_initial_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_entropy = val;
            job.relax_initial_entropy = val;
        }
        "max_steps_to_relax_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_usize(assign, "star_job")?;
            nml.max_steps_to_relax_entropy = typed as i64;
            job.max_steps_to_relax_entropy = typed;
        }
        "timescale_for_relax_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.timescale_for_relax_entropy = val;
            job.timescale_for_relax_entropy = val;
        }
        "max_dt_for_relax_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_dt_for_relax_entropy = val;
            job.max_dt_for_relax_entropy = val;
        }
        "num_timescales_for_relax_entropy" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.num_timescales_for_relax_entropy = val;
            job.num_timescales_for_relax_entropy = val;
        }
        "relax_entropy_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.relax_entropy_filename.clone_from(&val);
            job.relax_entropy_filename = val;
        }
        "get_entropy_for_relax_from_eos" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.get_entropy_for_relax_from_eos.clone_from(&val);
            job.get_entropy_for_relax_from_eos = val;
        }
        "report_cell_for_xm" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.report_cell_for_xm = val;
            unwired.report_cell_for_xm = val;
        }
        "set_to_xa_for_accretion" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_to_xa_for_accretion = val;
            unwired.set_to_xa_for_accretion = val;
        }
        "set_initial_to_xa_for_accretion" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_to_xa_for_accretion = val;
            unwired.set_initial_to_xa_for_accretion = val;
        }
        "set_nzlo" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.set_nzlo = val;
            unwired.set_nzlo = val;
        }
        "set_nzhi" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.set_nzhi = val;
            unwired.set_nzhi = val;
        }
        "change_y" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_y = val;
            job.change_y = val;
        }
        "change_initial_y" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_y = val;
            job.change_initial_y = val;
        }
        "relax_y" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_y = val;
            job.relax_y = val;
        }
        "relax_initial_y" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_y = val;
            job.relax_initial_y = val;
        }
        "relax_y_minq" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_y_minq = val;
            job.relax_y_minq = val;
        }
        "relax_y_maxq" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_y_maxq = val;
            job.relax_y_maxq = val;
        }
        "new_y" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_y = val;
            job.new_y = val;
        }
        "change_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_z = val;
            job.change_z = val;
        }
        "change_initial_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_z = val;
            job.change_initial_z = val;
        }
        "relax_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_z = val;
            job.relax_z = val;
        }
        "relax_initial_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.relax_initial_z = val;
            job.relax_initial_z = val;
        }
        "relax_z_minq" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_z_minq = val;
            job.relax_z_minq = val;
        }
        "relax_z_maxq" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.relax_z_maxq = val;
            job.relax_z_maxq = val;
        }
        "new_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_z = val;
            job.new_z = val;
        }
        "steps_to_take_before_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.steps_to_take_before_terminate = typed as i64;
            job.steps_to_take_before_terminate = typed;
        }
        "stop_if_this_file_exists" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.stop_if_this_file_exists.clone_from(&val);
            unwired.stop_if_this_file_exists = val;
        }
        "set_initial_age" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_age = val;
            job.set_initial_age = val;
        }
        "initial_age" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.initial_age = val;
            job.initial_age = val;
        }
        "set_initial_model_number" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_model_number = val;
            job.set_initial_model_number = val;
        }
        "initial_model_number" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_usize(assign, "star_job")?;
            nml.initial_model_number = typed as i64;
            job.initial_model_number = typed;
        }
        "set_initial_number_retries" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_number_retries = val;
            job.set_initial_number_retries = val;
        }
        "initial_number_retries" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_usize(assign, "star_job")?;
            nml.initial_number_retries = typed as i64;
            job.initial_number_retries = typed;
        }
        "set_initial_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_dt = val;
            job.set_initial_dt = val;
        }
        "limit_initial_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.limit_initial_dt = val;
            job.limit_initial_dt = val;
        }
        "years_for_initial_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.years_for_initial_dt = val;
            job.years_for_initial_dt = val;
        }
        "seconds_for_initial_dt" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.seconds_for_initial_dt = val;
            job.seconds_for_initial_dt = val;
        }
        "set_initial_cumulative_energy_error" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_cumulative_energy_error = val;
            job.set_initial_cumulative_energy_error = val;
        }
        "set_cumulative_energy_error" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_cumulative_energy_error = val;
            job.set_cumulative_energy_error = val;
        }
        "set_cumulative_energy_error_at_step" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.set_cumulative_energy_error_at_step = val;
            job.set_cumulative_energy_error_at_step = val;
        }
        "set_cumulative_energy_error_each_step_if_age_less_than" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.set_cumulative_energy_error_each_step_if_age_less_than = val;
            job.set_cumulative_energy_error_each_step_if_age_less_than = val;
        }
        "set_cumulative_energy_error_each_relax" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_cumulative_energy_error_each_relax = val;
            job.set_cumulative_energy_error_each_relax = val;
        }
        "new_cumulative_energy_error" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_cumulative_energy_error = val;
            job.new_cumulative_energy_error = val;
        }
        "change_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_net = val;
            job.change_net = val;
        }
        "change_initial_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_net = val;
            unwired.change_initial_net = val;
        }
        "new_net_name" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.new_net_name.clone_from(&val);
            job.new_net_name = val;
        }
        "change_small_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_small_net = val;
            unwired.change_small_net = val;
        }
        "change_initial_small_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.change_initial_small_net = val;
            unwired.change_initial_small_net = val;
        }
        "new_small_net_name" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.new_small_net_name.clone_from(&val);
            unwired.new_small_net_name = val;
        }
        "h_he_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.h_he_net.clone_from(&val);
            job.h_he_net = val;
        }
        "co_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.co_net.clone_from(&val);
            job.co_net = val;
        }
        "adv_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.adv_net.clone_from(&val);
            job.adv_net = val;
        }
        "adjust_abundances_for_new_isos" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.adjust_abundances_for_new_isos = val;
            job.adjust_abundances_for_new_isos = val;
        }
        "set_uniform_xa_from_file" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_uniform_xa_from_file = val;
            unwired.set_uniform_xa_from_file = val;
        }
        "set_uniform_initial_xa_from_file" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_uniform_initial_xa_from_file = val;
            unwired.set_uniform_initial_xa_from_file = val;
        }
        "file_for_uniform_xa" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.file_for_uniform_xa.clone_from(&val);
            unwired.file_for_uniform_xa = val;
        }
        "mix_section" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.mix_section = val;
            unwired.mix_section = val;
        }
        "mix_initial_section" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.mix_initial_section = val;
            unwired.mix_initial_section = val;
        }
        "mix_section_nzlo" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.mix_section_nzlo = val;
            unwired.mix_section_nzlo = val;
        }
        "mix_section_nzhi" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.mix_section_nzhi = val;
            unwired.mix_section_nzhi = val;
        }
        "t9_weaklib_full_off" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.t9_weaklib_full_off = val;
            unwired.t9_weaklib_full_off = val;
        }
        "t9_weaklib_full_on" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.t9_weaklib_full_on = val;
            unwired.t9_weaklib_full_on = val;
        }
        "weaklib_blend_hi_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.weaklib_blend_hi_z = val;
            unwired.weaklib_blend_hi_z = val;
        }
        "t9_weaklib_full_off_hi_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.t9_weaklib_full_off_hi_z = val;
            unwired.t9_weaklib_full_off_hi_z = val;
        }
        "t9_weaklib_full_on_hi_z" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.t9_weaklib_full_on_hi_z = val;
            unwired.t9_weaklib_full_on_hi_z = val;
        }
        "use_suzuki_weak_rates" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.use_suzuki_weak_rates = val;
            job.use_suzuki_weak_rates = val;
        }
        "use_3a_fl87" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.use_3a_fl87 = val;
            job.use_3a_fl87 = val;
        }
        "use_special_weak_rates" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.use_special_weak_rates = val;
            job.use_special_weak_rates = val;
        }
        "special_weak_states_file" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.special_weak_states_file.clone_from(&val);
            job.special_weak_states_file = val;
        }
        "special_weak_transitions_file" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.special_weak_transitions_file.clone_from(&val);
            job.special_weak_transitions_file = val;
        }
        "ion_coulomb_corrections" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.ion_coulomb_corrections.clone_from(&val);
            job.ion_coulomb_corrections = val;
        }
        "electron_coulomb_corrections" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.electron_coulomb_corrections.clone_from(&val);
            job.electron_coulomb_corrections = val;
        }
        "mix_envelope_down_to_t" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.mix_envelope_down_to_t = val;
            unwired.mix_envelope_down_to_t = val;
        }
        "mix_initial_envelope_down_to_t" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.mix_initial_envelope_down_to_t = val;
            unwired.mix_initial_envelope_down_to_t = val;
        }
        "auto_extend_net" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.auto_extend_net = val;
            job.auto_extend_net = val;
        }
        "enable_adaptive_network" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.enable_adaptive_network = val;
            job.enable_adaptive_network = val;
        }
        "min_x_for_keep" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.min_x_for_keep = val;
            job.min_x_for_keep = val;
        }
        "min_x_for_n" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.min_x_for_n = val;
            job.min_x_for_n = val;
        }
        "min_x_for_add" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.min_x_for_add = val;
            job.min_x_for_add = val;
        }
        "max_z_for_add" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_z_for_add = val;
            job.max_z_for_add = val;
        }
        "max_n_for_add" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_n_for_add = val;
            job.max_n_for_add = val;
        }
        "max_a_for_add" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.max_a_for_add = val;
            job.max_a_for_add = val;
        }
        "save_model_number" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_isize(assign, "star_job")?;
            nml.save_model_number = typed as i64;
            job.save_model_number = typed;
        }
        "save_model_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.save_model_filename.clone_from(&val);
            job.save_model_filename = val;
        }
        "save_model_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.save_model_when_terminate = val;
            job.save_model_when_terminate = val;
        }
        "required_termination_code_string" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "required_termination_code_string",
                9,
            )?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.required_termination_code_string[idx].clone_from(&val);
            vec_set_slot(
                &mut job.required_termination_code_string,
                idx,
                val,
                |_| String::new(),
            );
        }
        "profile_starting_model" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.profile_starting_model = val;
            job.profile_starting_model = val;
        }
        "profile_model_number" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.profile_model_number = val;
            unwired.profile_model_number = val;
        }
        "report_retries" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.report_retries = val;
            unwired.report_retries = val;
        }
        "net_reaction_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.net_reaction_filename.clone_from(&val);
            unwired.net_reaction_filename = val;
        }
        "jina_reaclib_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.jina_reaclib_filename.clone_from(&val);
            unwired.jina_reaclib_filename = val;
        }
        "jina_reaclib_min_t9" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.jina_reaclib_min_t9 = val;
            unwired.jina_reaclib_min_t9 = val;
        }
        "rate_tables_dir" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.rate_tables_dir.clone_from(&val);
            job.rate_tables_dir = val;
        }
        "rate_cache_suffix" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.rate_cache_suffix.clone_from(&val);
            job.rate_cache_suffix = val;
        }
        "read_extra_star_job_inlist" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "read_extra_star_job_inlist",
                5,
            )?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.read_extra_star_job_inlist[idx] = val;
            unwired.read_extra_star_job_inlist[idx] = val;
        }
        "extra_star_job_inlist_name" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "extra_star_job_inlist_name",
                5,
            )?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.extra_star_job_inlist_name[idx].clone_from(&val);
            unwired.extra_star_job_inlist_name[idx] = val;
        }
        "set_abundance_nzlo" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.set_abundance_nzlo = val;
            unwired.set_abundance_nzlo = val;
        }
        "set_abundance_nzhi" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.set_abundance_nzhi = val;
            unwired.set_abundance_nzhi = val;
        }
        "set_abundance" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_abundance = val;
            unwired.set_abundance = val;
        }
        "set_initial_abundance" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.set_initial_abundance = val;
            unwired.set_initial_abundance = val;
        }
        "chem_name" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.chem_name.clone_from(&val);
            unwired.chem_name = val;
        }
        "new_frac" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.new_frac = val;
            unwired.new_frac = val;
        }
        "replace_element" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.replace_element = val;
            unwired.replace_element = val;
        }
        "replace_initial_element" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.replace_initial_element = val;
            unwired.replace_initial_element = val;
        }
        "chem_name1" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.chem_name1.clone_from(&val);
            unwired.chem_name1 = val;
        }
        "chem_name2" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.chem_name2.clone_from(&val);
            unwired.chem_name2 = val;
        }
        "replace_element_nzlo" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.replace_element_nzlo = val;
            unwired.replace_element_nzlo = val;
        }
        "replace_element_nzhi" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.replace_element_nzhi = val;
            unwired.replace_element_nzhi = val;
        }
        "do_special_test" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.do_special_test = val;
            unwired.do_special_test = val;
        }
        "save_pulse_data_for_model_number" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.save_pulse_data_for_model_number = val;
            unwired.save_pulse_data_for_model_number = val;
        }
        "save_pulse_data_when_terminate" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.save_pulse_data_when_terminate = val;
            job.save_pulse_data_when_terminate = val;
        }
        "save_pulse_data_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.save_pulse_data_filename.clone_from(&val);
            job.save_pulse_data_filename = val;
        }
        "chem_isotopes_filename" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.chem_isotopes_filename.clone_from(&val);
            unwired.chem_isotopes_filename = val;
        }
        "ionization_file_prefix" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.ionization_file_prefix.clone_from(&val);
            unwired.ionization_file_prefix = val;
        }
        "ionization_z1_suffix" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.ionization_z1_suffix.clone_from(&val);
            unwired.ionization_z1_suffix = val;
        }
        "extras_lipar" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.extras_lipar = val;
            unwired.extras_lipar = val;
        }
        "extras_lrpar" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.extras_lrpar = val;
            unwired.extras_lrpar = val;
        }
        "extras_lcpar" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.extras_lcpar = val;
            unwired.extras_lcpar = val;
        }
        "extras_llpar" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.extras_llpar = val;
            unwired.extras_llpar = val;
        }
        "extras_ipar" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "extras_ipar",
                20,
            )?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.extras_ipar[idx] = val;
            unwired.extras_ipar[idx] = val;
        }
        "extras_rpar" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "extras_rpar",
                20,
            )?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.extras_rpar[idx] = val;
            unwired.extras_rpar[idx] = val;
        }
        "extras_cpar" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "extras_cpar",
                20,
            )?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.extras_cpar[idx].clone_from(&val);
            unwired.extras_cpar[idx] = val;
        }
        "extras_lpar" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "extras_lpar",
                20,
            )?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.extras_lpar[idx] = val;
            unwired.extras_lpar[idx] = val;
        }
        "num_special_rate_factors" => {
            reject_scalar_subscript(assign, "star_job")?;
            let typed = assign_expect_usize(assign, "star_job")?;
            nml.num_special_rate_factors = typed as i64;
            job.num_special_rate_factors = typed;
        }
        "special_rate_factor" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "special_rate_factor",
                500,
            )?;
            let val = assign_expect_f64(assign, "star_job")?;
            nml.special_rate_factor[idx] = val;
            vec_set_slot(&mut job.special_rate_factor, idx, val, |_| 1.0);
        }
        "filename_of_special_rate" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "filename_of_special_rate",
                500,
            )?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.filename_of_special_rate[idx].clone_from(&val);
            vec_set_slot(&mut job.filename_of_special_rate, idx, val, |_| {
                String::new()
            });
        }
        "reaction_for_special_factor" => {
            let idx = resolve_array_index(
                assign.subscript.as_deref(),
                "star_job",
                "reaction_for_special_factor",
                500,
            )?;
            let val = assign_expect_str(assign, "star_job")?;
            nml.reaction_for_special_factor[idx].clone_from(&val);
            vec_set_slot(
                &mut job.reaction_for_special_factor,
                idx,
                val,
                |_| String::new(),
            );
        }
        "warn_run_star_extras" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.warn_run_star_extras = val;
            unwired.warn_run_star_extras = val;
        }
        "report_garbage_collection" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_bool(assign, "star_job")?;
            nml.report_garbage_collection = val;
            unwired.report_garbage_collection = val;
        }
        "num_steps_for_garbage_collection" => {
            reject_scalar_subscript(assign, "star_job")?;
            let val = assign_expect_i64(assign, "star_job")?;
            nml.num_steps_for_garbage_collection = val;
            unwired.num_steps_for_garbage_collection = val;
        }
        _ => {
            return Err(StarError::InvalidInput(format!(
                "unknown &star_job control {key:?}"
            )));
        }
    }
    Ok(())
}

/// Parses `&star_job <name>=<val>/` and updates [`StarJobControls`],
/// [`Rsp2Controls`], [`StarJobUnwiredState`], and [`StarJobNamelistBuffer`],
/// corresponding to `set_star_job` (`star/private/star_job_ctrls_io.f90:1738-1760`).
pub fn set_star_job(
    job: &mut StarJobControls,
    rsp2: &mut Rsp2Controls,
    unwired: &mut StarJobUnwiredState,
    nml: &mut StarJobNamelistBuffer,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    set_star_job_controls_for_writing(job, rsp2, unwired, nml);
    let assignments = parse_single_namelist_input("star_job", name, val)?;
    for assign in &assignments {
        apply_star_job_assignment(job, rsp2, unwired, nml, assign)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_star_job_controls_validates_terminate_filenames() {
        let mut job = StarJobControls::default();
        assert!(check_star_job_controls(&job).is_ok());

        job.write_profile_when_terminate = true;
        job.filename_for_profile_when_terminate.clear();
        let err1 = check_star_job_controls(&job).unwrap_err();
        assert!(err1
            .to_string()
            .contains("filename_for_profile_when_terminate"));

        job.filename_for_profile_when_terminate = String::from("final.data");
        job.save_model_when_terminate = true;
        job.save_model_filename.clear();
        let err2 = check_star_job_controls(&job).unwrap_err();
        assert!(err2.to_string().contains("save_model_when_terminate"));

        job.save_model_filename = String::from("final.mod");
        assert!(check_star_job_controls(&job).is_ok());
    }

    #[test]
    fn set_get_and_write_star_job_roundtrip() {
        let mut job = StarJobControls::default();
        let mut rsp2 = Rsp2Controls::default();
        let mut unwired = StarJobUnwiredState::default();
        let mut nml = StarJobNamelistBuffer::default();

        set_star_job(
            &mut job,
            &mut rsp2,
            &mut unwired,
            &mut nml,
            "create_pre_main_sequence_model",
            ".true.",
        )
        .unwrap();
        assert!(job.create_pre_ms_model);
        assert_eq!(
            get_star_job(
                &job,
                &rsp2,
                &unwired,
                &mut nml,
                "create_pre_main_sequence_model"
            )
            .unwrap(),
            "T"
        );

        set_star_job(
            &mut job,
            &mut rsp2,
            &mut unwired,
            &mut nml,
            "new_net_name",
            "'pp_cno_extras.net'",
        )
        .unwrap();
        assert_eq!(job.new_net_name, "pp_cno_extras.net");
        let got_net =
            get_star_job(&job, &rsp2, &unwired, &mut nml, "new_net_name")
                .unwrap();
        assert_eq!(got_net.trim(), "pp_cno_extras.net");

        set_star_job(
            &mut job,
            &mut rsp2,
            &mut unwired,
            &mut nml,
            "change_RSP2_flag",
            ".true.",
        )
        .unwrap();
        assert!(rsp2.change_rsp2_flag);

        set_star_job(
            &mut job,
            &mut rsp2,
            &mut unwired,
            &mut nml,
            "special_rate_factor(3)",
            "2.5d0",
        )
        .unwrap();
        assert!((job.special_rate_factor[2] - 2.5).abs() < 1.0e-15);

        // Upstream suffix collision: INITIAL_AGE= hits SET_INITIAL_AGE= first.
        let suffix_hit =
            get_star_job(&job, &rsp2, &unwired, &mut nml, "initial_age")
                .unwrap();
        assert!(suffix_hit == "T" || suffix_hit == "F");

        let out_path = std::env::temp_dir().join(format!(
            "spyres_star_job_io_smoke_{}.nml",
            std::process::id()
        ));
        do_write_star_job(&job, &rsp2, &unwired, &mut nml, &out_path).unwrap();
        let written = std::fs::read_to_string(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        let blocks = parse_namelist_text(&written).unwrap();
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].name.eq_ignore_ascii_case("star_job"));
        assert!(do_write_star_job(
            &job,
            &rsp2,
            &unwired,
            &mut nml,
            Path::new("")
        )
        .is_err());
        assert!(set_star_job(
            &mut job,
            &mut rsp2,
            &mut unwired,
            &mut nml,
            "no_such_key",
            "1"
        )
        .is_err());
        assert!(get_star_job(&job, &rsp2, &unwired, &mut nml, "no_such_key")
            .is_err());
    }
}
