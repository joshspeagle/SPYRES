// SPDX-License-Identifier: GPL-3.0-or-later
//! Automatic network extension `h_he_net` -> `co_net` -> `adv_net`
//! (`extend_net` in `star/job/run_star_support.f90:1804-1886`, called each
//! step from `before_step_loop` when `auto_extend_net` is set,
//! `star/job/run_star_support.f90:579-582`).

use std::path::Path;

use spyres_chem::nuclides::NuclideCatalog;
use spyres_const::LN10;

use crate::controls::StarError;
use crate::io::report::center_value;
use crate::state::model::StarModel;

/// `current_abundance_at_point(id, iso, k, ierr)`
/// (`star/public/star_lib.f90:1917-1943`) through `eval_current_abundance`
/// (`star/private/star_utils.f90:264-287`): the `dm`-weighted mass fraction
/// of `iso` over the single cell `k` (0-based here), or `0` when `iso` is
/// not in the net.
fn current_abundance_at_point(model: &StarModel, iso: &str, k: usize) -> f64 {
    let Some(cid) = NuclideCatalog::builtin_ref().get_nuclide_index(iso) else {
        return 0.0;
    };
    let Some(j) = model.net_iso.get(cid).copied().flatten() else {
        return 0.0;
    };
    let mut total_mass = 0.0_f64;
    let mut jmass = 0.0_f64;
    let cell_mass = model.dm[k];
    total_mass += cell_mass;
    jmass += cell_mass * model.xa[k * model.species + j];
    jmass / total_mass
}

/// `change_net` inside `extend_net` (`run_star_support.f90:1853-1883`):
/// `star_change_to_new_net` with `s% job% adjust_abundances_for_new_isos`,
/// then `s% dt_next = s% dt_next/5`.
fn change_net(
    model: &mut StarModel,
    net_name: &str,
    case_dir: &Path,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    let adjust = model.job.adjust_abundances_for_new_isos;
    if let Err(e) =
        crate::micro::micro::change_model_network_with_adjust_and_extras(
            model,
            net_name,
            Some(case_dir),
            adjust,
            extras,
        )
    {
        // `:1860-1864`.
        println!(" failed in star_change_to_new_net {}", net_name.trim_end());
        return Err(e);
    }
    if net_name.trim_end() != model.job.net_name.trim_end() {
        // `:1866-1871`.
        println!("    new net_name {}", net_name.trim_end());
        println!(" old s% net_name {}", model.job.net_name.trim_end());
        println!(" failed to change");
        return Err(StarError::InvalidInput(format!(
            "extend_net: failed to change net to {net_name} (star/job/run_star_support.f90:1866-1871)"
        )));
    }
    // `write(*,'(a)') ' new net = ' // trim(s% net_name)` (`:1873`).
    println!(" new net = {}", model.job.net_name.trim_end());
    model.dt_next /= 5.0;
    // `write(*,'(A)')` (`:1882`).
    println!();
    Ok(())
}

/// `star_set_profile_columns(s% id, s% job% profile_columns_file, .true.,
/// ierr)` after a net change (`star/job/run_star_support.f90:1824-1827,
/// 1843-1846`), with the `read` line written before it. The column list is
/// read again against the new net. With `report = .true.` an item it cannot
/// recognize is written (`star/private/profile.f90:192-193`) and `ierr = -1`
/// reaches `before_step_loop`, whose `failed('extend_net', ierr)` writes its
/// line (`run_star_support.f90:581, 1151-1156`) and stops the step.
fn reread_profile_columns(
    model: &StarModel,
    case_dir: &Path,
) -> Result<(), StarError> {
    let file = model.job.profile_columns_file.trim_end();
    if !file.is_empty() {
        println!(" read {file}");
    }
    if let Err(e) =
        crate::io::profile::columns::resolve_star_profile_columns(
            model,
            Some(case_dir),
        )
    {
        let msg = e.to_string();
        if let Some(rest) =
            msg.split("failed to recognize item for profile columns: ").nth(1)
        {
            let item = rest.split(" (star/").next().unwrap_or(rest);
            println!(" failed to recognize item for profile columns: {item}");
            println!(
                "{}",
                crate::solver::progress::list_text_int("extend_net ierr", -1)
            );
        }
        return Err(e);
    }
    Ok(())
}

/// Extends the network when the evolutionary stage needs it (`extend_net`,
/// `star/job/run_star_support.f90:1804-1886`). Returns whether the net
/// changed.
///
/// `s% log_max_temperature` and `s% log_center_density` are the `do_report`
/// values (`star/private/report.f90:173-174`), evaluated here from the
/// current model. After a change `profile_columns_file` is read again
/// against the new net (`star_set_profile_columns`,
/// `run_star_support.f90:1823-1827,1842-1846`).
///
/// # Errors
/// Propagates [`crate::micro::micro::change_model_network_with_adjust`] errors.
pub fn extend_net(
    model: &mut StarModel,
    case_dir: &Path,
) -> Result<bool, StarError> {
    extend_net_with_extras(
        model,
        case_dir,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
}

/// [`extend_net`] forwarding `extras` into
/// [`crate::micro::micro::change_model_network_with_adjust_and_extras`].
///
/// # Errors
/// Propagates [`crate::micro::micro::change_model_network_with_adjust_and_extras`] errors.
pub fn extend_net_with_extras(
    model: &mut StarModel,
    case_dir: &Path,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<bool, StarError> {
    // `tiny = 1d-10, small = 1d-2` (`run_star_support.f90:1809`).
    const TINY: f64 = 1.0e-10;
    const SMALL: f64 = 1.0e-2;

    // Fortran `==` on character values ignores trailing blanks only.
    let net_name = model.job.net_name.trim_end().to_string();
    if net_name == model.job.adv_net.trim_end() {
        return Ok(false);
    }

    let nz = model.nz;
    // `s% log_max_temperature` and `s% log_center_density` as `do_report`
    // sets them (`star/private/report.f90:173-174`).
    let log_max_temperature =
        crate::evolve::timestep::maxval_mesa(&model.ln_t[..nz]) / LN10;
    let log_center_density = center_value(model, &model.lnd)? / LN10;

    if net_name == model.job.co_net.trim_end() {
        if log_max_temperature > 9.0 || log_center_density > 9.0 {
            let adv = model.job.adv_net.clone();
            change_net(model, &adv, case_dir, extras)?;
            reread_profile_columns(model, case_dir)?;
            return Ok(true);
        }
        return Ok(false);
    }

    if net_name == model.job.h_he_net.trim_end() {
        let cntr_h = current_abundance_at_point(model, "h1", nz - 1);
        if cntr_h > TINY {
            return Ok(false);
        }
        let cntr_he = current_abundance_at_point(model, "he4", nz - 1);
        if cntr_he > SMALL {
            return Ok(false);
        }
        if log_max_temperature > 8.3 || log_center_density > 8.5 {
            let co = model.job.co_net.clone();
            change_net(model, &co, case_dir, extras)?;
            reread_profile_columns(model, case_dir)?;
            return Ok(true);
        }
    }
    Ok(false)
}
