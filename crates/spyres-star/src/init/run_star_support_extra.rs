// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` `run_star_support` routines
//! (`star/job/run_star_support.f90`).
//!
//! Covers 8 of the 10 previously unmapped routines in `star/job/run_star_support.f90`:
//! - `relax_Tsurf_factor` (`star/job/run_star_support.f90:1095-1114`)
//! - `stop_is_requested` (`star/job/run_star_support.f90:1137-1148`)
//! - `read_masses` (`star/job/run_star_support.f90:1313-1318`)
//! - `read_items` and `read_items::do_read_items`
//!   (`star/job/run_star_support.f90:1321-1417`)
//! - `create_merger_model` (`star/job/run_star_support.f90:1708-1801`)
//! - `resolve_inlist_fname` (`star/job/run_star_support.f90:3567-3609`)
//! - `multiply_tolerances` (`star/job/run_star_support.f90:3635-3677`)
//! - `do_report_mass_not_fe56` and `do_report_cell_for_xm`
//!   (`star/job/run_star_support.f90:1418-1473`)
//!
//! `do_remove_initial_surface` and `do_remove_surface` are in
//! [`crate::init::job_init`], where they are called.

use std::path::Path;

use spyres_const::M_SUN;
use spyres_math::{exp10, safe_log10};
use spyres_utils::{Token, Tokenizer};

use crate::controls::StarError;
use crate::init::load_model::{finish_load_model, load_saved_mod};
use crate::init::relax_comp::CompositionProfile;
use crate::init::relax_mass_comp::{do_relax_composition, do_relax_mass_scale};
use crate::init::zams::parse_fortran_f64;
use crate::inlist::runner::StarExtras;
use crate::state::model::StarModel;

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

/// `stop_is_requested` (`star/job/run_star_support.f90:1137-1148`): `true`
/// on every 100th model when the file named by `stop_if_this_file_exists`
/// (`trim`, relative to the run directory `case_dir`) exists, after
/// upstream's `stopping because found file` line.
pub fn stop_is_requested(
    model_number: usize,
    stop_if_this_file_exists: &str,
    case_dir: &Path,
) -> bool {
    if !model_number.is_multiple_of(100) {
        return false;
    }
    let trimmed = stop_if_this_file_exists.trim_end();
    if trimmed.trim_start().is_empty() {
        return false;
    }
    if !case_dir.join(trimmed).exists() {
        return false;
    }
    println!(" stopping because found file {trimmed}");
    true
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

    // `call star_set_rotation_flag(id, .false., ierr)`
    // (`star/job/run_star_support.f90:1780-1784`).
    crate::init::job_flags::star_set_rotation_flag(model, false);
    println!(" Relaxing composition to merger composition");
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
    println!(" Relaxing star mass to total merger mass");
    do_relax_mass_scale(
        model,
        total_mass / M_SUN,
        dlgm_per_step,
        change_mass_years_for_dt,
        extras,
    )
}

/// The part of `create_merger_model` after the first star is read
/// (`star/job/run_star_support.f90:1735-1800`): reads `saved_model_2` into a
/// second star and runs [`create_merger_model_from_models`]. The caller has
/// read `saved_model_for_merger_1` into `model` through `star_read_model`
/// (`:1733-1734`).
///
/// Upstream's second star takes the run's `&controls` (`store_controls`,
/// `:1745-1746`) and a `&star_job` that is never read. The merger uses only
/// its `entropy`, `dm`, `xa` and `mstar`, which come from the file and the
/// `set_vars` of `finish_load_model`, so `model`'s `&star_job` stands in for
/// it.
///
/// # Errors
/// Propagates errors from `load_saved_mod`, `finish_load_model`, or
/// [`create_merger_model_from_models`].
pub fn create_merger_model(
    model: &mut StarModel,
    case_dir: &Path,
    saved_model_2: &str,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let mut aux = load_saved_mod(
        case_dir,
        saved_model_2,
        model.controls.get().clone(),
        model.job.get().clone(),
    )?;
    aux.set_initial_eos_kap(
        "stage_1",
        saved_model_2,
        model.eos_config.get(),
        model.kap_config.get().clone(),
    );
    finish_load_model(&mut aux, extras)?;

    let steps = model.job.num_steps_to_relax_composition;
    let dlgm = model.job.dlgm_per_step;
    let years = model.job.change_mass_years_for_dt;
    create_merger_model_from_models(model, &aux, steps, dlgm, years, extras)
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

// ===========================================================================
// 10. multiply_tolerances (star/job/run_star_support.f90:3635-3677)
// ===========================================================================

/// Parses an optional `MESA_TEST_SUITE_RESOLUTION_FACTOR` string into
/// `Option<f64>`, returning `Ok(None)` when unset or blank.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `factor_str` is non-empty and fails
/// float parsing (`#169`).
pub fn parse_resolution_factor(
    factor_str: Option<&str>,
) -> Result<Option<f64>, StarError> {
    let Some(raw) = factor_str else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let factor = parse_fortran_f64(trimmed).map_err(|_| {
        StarError::InvalidInput(format!(
            "multiply_tolerances: invalid MESA_TEST_SUITE_RESOLUTION_FACTOR \
             '{trimmed}' (#169)"
        ))
    })?;
    Ok(Some(factor))
}

/// Scales `mesh_delta_coeff`, `time_delta_coeff`, and `max_model_number` by
/// an explicit numeric resolution factor
/// (`multiply_tolerances`, `star/job/run_star_support.f90:3635-3677`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `factor` is `Some(f)` with non-finite `f`.
pub fn multiply_tolerances_with_f64(
    model: &mut StarModel,
    factor: Option<f64>,
) -> Result<(), StarError> {
    let Some(factor) = factor else {
        return Ok(());
    };
    if !factor.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "multiply_tolerances: invalid non-finite \
             MESA_TEST_SUITE_RESOLUTION_FACTOR '{factor}' (#169)"
        )));
    }
    // List-directed `write(*,*)` lines (`:3656-3675`).
    let ld_real = spyres_mtx::fortran_io::list_directed_real;
    let ld_int = |text: &str, i: i64| {
        crate::solver::progress::list_text_int(text, i)
    };
    for line in ["", "***"] {
        println!(" {line}");
    }
    println!(
        " MESA_TEST_SUITE_RESOLUTION_FACTOR set to{}",
        ld_real(factor)
    );
    for line in [
        "***",
        "Warning: This environment variable is for testing purposes",
        "          and should be set to 1 during normal MESA use.",
        "***",
        "Multiplying mesh_delta_coeff and time_delta_coeff by this factor,",
        "and max_model_number by its inverse twice:",
        "",
    ] {
        println!(" {line}");
    }
    let old_mesh = model.controls.mesh_delta_coeff;
    let new_mesh = old_mesh * factor;
    println!("    old mesh_delta_coeff = {}", ld_real(old_mesh));
    println!("    new mesh_delta_coeff = {}", ld_real(new_mesh));
    println!(" ");
    let old_time = model.controls.ts_stop.time_delta_coeff;
    let new_time = old_time * factor;
    println!("    old time_delta_coeff = {}", ld_real(old_time));
    println!("    new time_delta_coeff = {}", ld_real(new_time));
    println!(" ");
    // `max_model_number` is a default integer, `-1` (no limit) stored as
    // `None`; the real quotient is truncated toward zero on assignment, and
    // a result `>= 0` is a limit (`star/private/do_one_utils.f90:798`).
    let old = model.controls.max_model_number.map_or(-1_i64, |m| m as i64);
    println!("{}", ld_int("   old max_model_number = ", old));
    let scaled = (old as f64 / factor / factor) as i64;
    let next_max_model = usize::try_from(scaled).ok();
    println!("{}", ld_int("   new max_model_number = ", scaled));
    println!(" ");
    model.with_internal_controls_diff(
        "run_star_support:multiply_tolerances:l3660",
        "star/job/run_star_support.f90:3635-3677",
        |c| {
            c.mesh_delta_coeff = new_mesh;
            c.ts_stop.time_delta_coeff = new_time;
            c.max_model_number = next_max_model;
        },
    );
    Ok(())
}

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
    let factor = parse_resolution_factor(factor_str)?;
    multiply_tolerances_with_f64(model, factor)
}

// ===========================================================================
// 8. do_report_mass_not_fe56, do_report_cell_for_xm
//    (star/job/run_star_support.f90:1418-1473)
// ===========================================================================

/// `write(*,2) label, k, x`, format `(a55,i12,99(1pd26.16))`
/// (`include/formats:2`), with `k` 1-based.
fn line2(label: &str, k: usize, xs: &[f64]) {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let vals: String = xs.iter().map(|&x| d26_16(x)).collect();
    println!("{}{k:>12}{vals}", a55(label));
}

/// Formats `do_report_mass_not_fe56` output
/// (`star/job/run_star_support.f90:1418-1442`) without writing directly to
/// stdout. Returns an empty string when `fe56` is absent from the net.
pub(crate) fn format_report_mass_not_fe56(model: &StarModel) -> String {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    use std::fmt::Write as _;
    let fmt1 = |out: &mut String, label: &str, xs: &[f64]| {
        let vals: String = xs.iter().map(|&x| d26_16(x)).collect();
        let _ = writeln!(out, "{}{vals}", a55(label));
    };
    let fmt2 = |out: &mut String, label: &str, k: usize, xs: &[f64]| {
        let vals: String = xs.iter().map(|&x| d26_16(x)).collect();
        let _ = writeln!(out, "{}{k:>12}{vals}", a55(label));
    };
    // `fe56 = s% net_iso(ife56)`; `if (fe56 == 0) return`.
    let Ok((_, Some(fe56))) =
        crate::io::report::resolve_iso_slot(model, "fe56")
    else {
        return String::new();
    };
    let mut out = String::new();
    let species = model.species;
    let mut sumdq = 0.0;
    for k in 0..model.nz {
        sumdq += model.dq[k] * (1.0 - model.xa[k * species + fe56]);
    }
    fmt1(&mut out, "R", &[model.r[0]]);
    fmt1(
        &mut out,
        "g",
        &[model.cgrav[0] * model.mstar / (model.r[0] * model.r[0])],
    );
    fmt1(&mut out, "mass non fe56", &[model.xmstar * sumdq, sumdq]);
    fmt1(&mut out, "M_center (Msun)", &[model.m_center / M_SUN]);
    fmt1(&mut out, "xmstar (g)", &[model.xmstar]);
    for k in 0..model.nz {
        let row = &model.xa[k * species..(k + 1) * species];
        // `maxloc(s% xa(:,k), dim=1)`: the first index of the maximum.
        let mut jmax = 0;
        for (j, &x) in row.iter().enumerate() {
            if x > row[jmax] {
                jmax = j;
            }
        }
        if jmax == fe56 {
            fmt2(
                &mut out,
                "mass exterior to fe56 (g)",
                k + 1,
                &[(1.0 - model.q[k]) * model.xmstar],
            );
            fmt2(
                &mut out,
                "mass coord top of fe56 (g)",
                k + 1,
                &[model.q[k] * model.xmstar],
            );
            break;
        }
    }
    out
}

/// `do_report_mass_not_fe56` (`star/job/run_star_support.f90:1418-1442`):
/// the mass that is not `fe56`, a few surface values, and the outermost
/// cell where `fe56` is the most abundant species (`maxloc`, first maximum).
/// Nothing is printed when `fe56` is not in the net.
pub fn do_report_mass_not_fe56(model: &StarModel) {
    print!("{}", format_report_mass_not_fe56(model));
}

/// `do_report_cell_for_xm` (`star/job/run_star_support.f90:1445-1473`): the
/// outermost cell whose exterior mass reaches `report_cell_for_xm` grams.
pub fn do_report_cell_for_xm(model: &StarModel, report_cell_for_xm: f64) {
    use spyres_const::{AMU, KERG, LN10};
    let dq = report_cell_for_xm / model.xmstar;
    if dq > 1.0 {
        line2("report_cell_for_xm > xmstar", model.nz, &[]);
        return;
    }
    let mut sumdq = 0.0;
    for k in 0..model.nz {
        sumdq += model.dq[k];
        if sumdq >= dq {
            let kk = k + 1;
            println!();
            line2(
                "total mass in cells from 1 to k",
                kk,
                &[sumdq * model.xmstar],
            );
            line2("logT(k)", kk, &[model.ln_t[k] / LN10]);
            line2("logRho(k)", kk, &[model.lnd[k] / LN10]);
            line2(
                "entropy(k)",
                kk,
                &[spyres_math::exp(model.ln_s[k]) * AMU / KERG],
            );
            line2("xmstar*q(k)", kk, &[model.xmstar * model.q[k]]);
            line2("q(k)", kk, &[model.q[k]]);
            println!();
            return;
        }
    }
    line2(
        "total mass in cells from 1 to nz",
        model.nz,
        &[model.xmstar],
    );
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

        assert!(!stop_is_requested(101, "anything", Path::new(".")));
        assert!(!stop_is_requested(100, "   ", Path::new(".")));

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
        zero_a.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rotation_flag = true;
            ctl_mut.w_div_wc_flag = true;
            ctl_mut.d_omega_flag = true;
            ctl_mut.am_nu_rot_flag = true;
        }).unwrap();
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
    }

    #[test]
    fn do_report_mass_not_fe56_formats_normal_path_and_skips_missing_fe56() {
        use spyres_kap::op_mono::fortran_write::{a55, d26_16};

        let catalog = spyres_chem::NuclideCatalog::builtin_ref();
        let h1 = catalog.get_nuclide_index("h1").expect("h1 chem_id");
        let si28 = catalog.get_nuclide_index("si28").expect("si28 chem_id");
        let fe56 = catalog.get_nuclide_index("fe56").expect("fe56 chem_id");

        // Absent fe56 produces no output (`if (fe56 == 0) return`).
        let no_fe = StarModel::new(
            2,
            vec![h1, si28],
            StarJobControls::default(),
            StarControls::default(),
        );
        assert_eq!(format_report_mass_not_fe56(&no_fe), "");

        // Zone 0: h1 dominates. Zone 1: si28 ties fe56 (maxloc picks index 1,
        // so zone 1 is skipped). Zone 2: fe56 strictly dominates -> k = 3.
        let mut m = StarModel::new(
            3,
            vec![h1, si28, fe56],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.r = vec![2.0e10, 1.5e10, 1.0e10];
        m.cgrav = vec![6.6743e-8; 3];
        m.m_center = 0.5 * M_SUN;
        m.xmstar = 1.5 * M_SUN;
        m.mstar = m.m_center + m.xmstar;
        m.dq = vec![0.25, 0.25, 0.5];
        m.q = vec![1.0, 0.75, 0.5];
        m.xa = vec![
            0.75, 0.125, 0.125, // zone 0
            0.25, 0.375, 0.375, // zone 1 (tie: first index wins)
            0.125, 0.125, 0.75, // zone 2 (fe56 wins -> 1-based k = 3)
        ];

        let got = format_report_mass_not_fe56(&m);
        let lines: Vec<&str> = got.lines().collect();
        assert_eq!(lines.len(), 7, "expected 7 report lines, got:\n{got}");

        // Exact dyadic sum: 0.25*0.875 + 0.25*0.625 + 0.5*0.25 = 0.5.
        let sumdq = 0.5;
        assert_eq!(lines[0], format!("{}{}", a55("R"), d26_16(2.0e10)));
        assert_eq!(
            lines[1],
            format!(
                "{}{}",
                a55("g"),
                d26_16(6.6743e-8 * m.mstar / (2.0e10 * 2.0e10))
            )
        );
        assert_eq!(
            lines[2],
            format!(
                "{}{}{}",
                a55("mass non fe56"),
                d26_16(m.xmstar * sumdq),
                d26_16(sumdq)
            )
        );
        assert_eq!(
            lines[3],
            format!("{}{}", a55("M_center (Msun)"), d26_16(0.5))
        );
        assert_eq!(
            lines[4],
            format!("{}{}", a55("xmstar (g)"), d26_16(m.xmstar))
        );
        assert_eq!(
            lines[5],
            format!(
                "{}{:>12}{}",
                a55("mass exterior to fe56 (g)"),
                3,
                d26_16(0.5 * m.xmstar)
            )
        );
        assert_eq!(
            lines[6],
            format!(
                "{}{:>12}{}",
                a55("mass coord top of fe56 (g)"),
                3,
                d26_16(0.5 * m.xmstar)
            )
        );
    }
}
