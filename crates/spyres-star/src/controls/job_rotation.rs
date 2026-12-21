// SPDX-License-Identifier: GPL-3.0-or-later
//! What the run loop does after each accepted step, once
//! `star_finish_step` has returned `keep_going`
//! (`after_step_loop`, `star/job/run_star_support.f90:752-763`):
//! `adjust_tau_factor` (`:913-958`, with `relax_tau_factor` at `:1069-1092`),
//! then `do_rotation_near_zams` (`:994-1067`) when the star has reached the
//! ZAMS without rotation, then `do_rotation` (`:960-992`) when it rotates.

use spyres_const::{L_SUN, R_SUN};
use spyres_kap::op_mono::fortran_write::{a55, d26_16};
use spyres_math::{exp10, log10};

use crate::controls::StarError;
use crate::init::relax_driver::{do_relax_uniform_omega, RelaxOmegaKind};
use crate::inlist::runner::StarExtras;
use crate::state::model::StarModel;

/// The rotation and `tau_factor` tail of `after_step_loop`
/// (`star/job/run_star_support.f90:752-763`).
///
/// # Errors
/// Returns the [`StarError`] of a failed rotation relax or of an input the
/// port rejects.
pub(crate) fn after_step_rotation_and_tau(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    adjust_tau_factor(model);
    // `s% L_nuc_burn_total = s% power_nuc_burn` (`report.f90:112`) and
    // `s% L_phot = s% L(1)/Lsun` (`hydro_vars.f90:711`).
    let l_nuc_burn_total =
        crate::state::core_boundaries::compute_power_categories(model)?
            .power_nuc_burn;
    let l_phot = model.lum[0] / L_SUN;
    if l_nuc_burn_total / l_phot >= model.controls.lnuc_div_l_zams_limit
        && !model.controls.rotation_flag
    {
        do_rotation_near_zams(model, extras)?;
    }
    if model.controls.rotation_flag {
        do_rotation(model)?;
    }
    Ok(())
}

/// Central mass fraction `xa(j, nz)` of a nuclide, or `None` when it is not
/// in the network (`net_iso(i) == 0`).
fn center_xa(model: &StarModel, iso: &str) -> Option<f64> {
    let (_, slot) = crate::io::report::resolve_iso_slot(model, iso).ok()?;
    slot.map(|j| model.cell_xa(model.nz - 1)[j])
}

/// `after_He_burn` (`star/private/star_utils.f90:2690-2703`).
fn after_he_burn(model: &StarModel, he4_limit: f64) -> bool {
    const SMALL: f64 = 1.0e-4;
    let (Some(h1), Some(he4)) =
        (center_xa(model, "h1"), center_xa(model, "he4"))
    else {
        return false;
    };
    !(h1 > SMALL || he4 > he4_limit)
}

/// `after_C_burn` (`star/private/star_utils.f90:2706-2721`).
fn after_c_burn(model: &StarModel, c12_limit: f64) -> bool {
    const SMALL: f64 = 1.0e-4;
    let (Some(h1), Some(he4), Some(c12)) = (
        center_xa(model, "h1"),
        center_xa(model, "he4"),
        center_xa(model, "c12"),
    ) else {
        return false;
    };
    !(h1 > SMALL || he4 > SMALL || c12 > c12_limit)
}

/// `safe_log10` (`math/public/math_lib_crmath.f90`): `log10(max(1d-99, x))`.
fn safe_log10(x: f64) -> f64 {
    // MESA 26.4.1 object __math_lib_MOD_safe_log10_+0x2a: operand order per `maxsd`/`minsd` (#1301).
    log10(spyres_math::f_max_mesa(x, 1.0e-99))
}

/// `relax_tau_factor` (`star/job/run_star_support.f90:1069-1092`): one step
/// of `dlogtau_factor` toward `relax_to_this_tau_factor`.
fn relax_tau_factor(model: &mut StarModel) {
    let job = &model.job;
    let tau = model.controls.tau_factor;
    let target = job.relax_to_this_tau_factor;
    // `:1074-1077`: list-directed `write(*,*)` of a string and a logical,
    // then two format `1` lines (`include/formats`: `(a55,99(1pd26.16))`).
    println!(
        " relax_to_this_tau_factor < s% tau_factor {}",
        if target < tau { 'T' } else { 'F' }
    );
    println!("{}{}", a55("relax_to_this_tau_factor"), d26_16(target));
    println!("{}{}", a55("s% tau_factor"), d26_16(tau));
    let next = if target < tau {
        let next = exp10(safe_log10(tau) - job.dlogtau_factor);
        if next < target {
            target
        } else {
            next
        }
    } else {
        let next = exp10(safe_log10(tau) + job.dlogtau_factor);
        if next > target {
            target
        } else {
            next
        }
    };
    if next != tau {
        model.apply_star_job_controls_diff("star_job:relax_tau_factor", |c| {
            c.tau_factor = next;
        });
        // `:1088`.
        println!(
            "{}{}{}",
            a55("relax_tau_factor"),
            d26_16(next),
            d26_16(model.job.relax_to_this_tau_factor)
        );
        model.aux.need_to_setvars = true;
    }
}

/// `abs(a - b) > 1d-6*max(a, b)` as written at
/// `star/job/run_star_support.f90:925-926, 935-936, 945-946, 952-953`.
fn differs(a: f64, b: f64) -> bool {
    (a - b).abs() > 1.0e-6 * a.max(b)
}

/// `adjust_tau_factor` (`star/job/run_star_support.f90:913-958`).
fn adjust_tau_factor(model: &mut StarModel) {
    let job = model.job.clone();
    if job.adjust_tau_factor_to_surf_density
        && job.base_for_adjust_tau_factor_to_surf_density > 0.0
    {
        let next_tau =
            model.rho[0] / job.base_for_adjust_tau_factor_to_surf_density;
        model.apply_star_job_controls_diff("star_job:adjust_tau_factor", |c| {
            c.tau_factor = next_tau;
        });
        model.aux.need_to_setvars = true;
    }
    if job.set_tau_factor_after_core_he_burn > 0.0
        && differs(model.controls.tau_factor, job.set_to_this_tau_factor)
        && after_he_burn(model, job.set_tau_factor_after_core_he_burn)
    {
        model.apply_star_job_controls_diff("star_job:set_tau_factor", |c| {
            c.tau_factor = job.set_to_this_tau_factor;
        });
        // `:929`.
        println!(
            "{}{}",
            a55("set_tau_factor_after_core_He_burn"),
            d26_16(model.controls.tau_factor)
        );
        model.aux.need_to_setvars = true;
    }
    if job.set_tau_factor_after_core_c_burn > 0.0
        && differs(model.controls.tau_factor, job.set_to_this_tau_factor)
        && after_c_burn(model, job.set_tau_factor_after_core_c_burn)
    {
        model.apply_star_job_controls_diff("star_job:set_tau_factor", |c| {
            c.tau_factor = job.set_to_this_tau_factor;
        });
        // `:939`.
        println!(
            "{}{}",
            a55("set_tau_factor_after_core_C_burn"),
            d26_16(model.controls.tau_factor)
        );
        model.aux.need_to_setvars = true;
    }
    if job.relax_tau_factor_after_core_he_burn > 0.0
        && differs(model.controls.tau_factor, job.relax_to_this_tau_factor)
        && after_he_burn(model, job.relax_tau_factor_after_core_he_burn)
    {
        relax_tau_factor(model);
    }
    if job.relax_tau_factor_after_core_c_burn > 0.0
        && differs(model.controls.tau_factor, job.relax_to_this_tau_factor)
        && after_c_burn(model, job.relax_tau_factor_after_core_c_burn)
    {
        relax_tau_factor(model);
    }
}

/// `star_set_rotation_flag(id, .true.)` (`star/public/star_lib.f90:894-914`)
/// with `set_rotation_flag` (`star/private/set_flags.f90:748-804`).
pub(crate) fn set_rotation_flag_on(model: &mut StarModel) {
    if model.controls.rotation_flag {
        return;
    }
    set_flags_rotation_flag_on(model);
    // `if (rotation_flag .and. .not. previous_rotation_flag) call
    // set_rotation_info(s, .false., ierr)` (`star_lib.f90:911-913`).
    crate::hydro::rotation::set_rotation_info(model, false);
}

/// `set_rotation_flag(id, .true., ierr)` (`star/private/set_flags.f90:748-804`)
/// alone, without the `set_rotation_info` that `star_set_rotation_flag`
/// adds: switches rotation on with zero `omega`, `j_rot` and `am_nu_rot`.
/// The notes on [`set_rotation_flag_on`] about unported and unstored arrays
/// apply.
pub(crate) fn set_flags_rotation_flag_on(model: &mut StarModel) {
    if model.controls.rotation_flag {
        return;
    }
    let nz = model.nz;
    model.apply_star_job_controls_diff("star_job:set_rotation_flag", |c| {
        c.rotation_flag = true;
    });
    model.omega.resize(nz, 0.0);
    model.omega.fill(0.0);
    model.j_rot.resize(nz, 0.0);
    model.j_rot.fill(0.0);
    // `s% D_omega(1:s% nz) = 0` (`set_flags.f90:764`).
    model.aux.rotmix.d_omega.resize(nz, 0.0);
    model.aux.rotmix.d_omega.fill(0.0);
    model.aux.am_nu_rot.fill(0.0);
    // `set_flags.f90:774-782`.
    if model.job.use_w_div_wc_flag_with_rotation {
        crate::init::job_flags::set_w_div_wc_flag(model, true);
        if model.job.use_j_rot_flag_with_rotation {
            crate::init::job_flags::set_j_rot_flag(model, true);
        }
    }
    // `nu_ST`, `D_ST`, `D_DSI`, `D_SH`, `D_SSI`, `D_ES` and `D_GSF` are zeroed
    // (`set_flags.f90:784-790`). `prev_mesh_omega` and `prev_mesh_j_rot`
    // (`:792-793`) have no `StarModel` field.
    let rm = &mut model.aux.rotmix;
    for v in [
        &mut rm.nu_st,
        &mut rm.d_st,
        &mut rm.d_dsi,
        &mut rm.d_sh,
        &mut rm.d_ssi,
        &mut rm.d_es,
        &mut rm.d_gsf,
    ] {
        v.fill(0.0);
    }
}

/// One record of MESA's `formats` format `2`, `(a55,i12,99(1pd26.16))`
/// (`include/formats:2`); with no real item the record ends after the
/// integer.
fn fmt2(label: &str, i: isize, x: Option<f64>) -> String {
    let mut rec = format!("{}{i:>12}", a55(label));
    if let Some(x) = x {
        rec.push_str(&d26_16(x));
    }
    rec
}

/// `do_rotation_near_zams` (`star/job/run_star_support.f90:994-1067`): the
/// first branch that applies switches rotation on and either sets a step
/// limit for `do_rotation` or relaxes to a uniform $\Omega$.
fn do_rotation_near_zams(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let job = model.job.clone();
    let mn = isize::try_from(model.model_number).unwrap_or(isize::MAX);
    let relax = |model: &mut StarModel,
                 extras: &mut dyn StarExtras,
                 kind: RelaxOmegaKind,
                 target: f64|
     -> Result<(), StarError> {
        do_relax_uniform_omega(
            model,
            kind,
            target,
            job.num_steps_to_relax_rotation,
            job.relax_omega_max_yrs_dt,
            extras,
        )
    };
    if job.set_near_zams_surface_rotation_v_steps > 0
        && job.new_surface_rotation_v != 0.0
    {
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.new_rotation_flag = true;
        });
        set_rotation_flag_on(model);
        let lim = mn + job.set_near_zams_surface_rotation_v_steps - 1;
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.set_surf_rotation_v_step_limit = lim;
        });
        // `:1006-1007`.
        println!(
            "{}",
            fmt2(
                "near zams: set_surf_rotation_v_step_limit",
                model.job.set_surf_rotation_v_step_limit,
                None
            )
        );
    } else if job.set_near_zams_omega_steps > 0 && job.new_omega != 0.0 {
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.new_rotation_flag = true;
        });
        set_rotation_flag_on(model);
        let lim = mn + job.set_near_zams_omega_steps - 1;
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.set_omega_step_limit = lim;
        });
        // `:1017`.
        println!(
            "{}",
            fmt2(
                "near zams: set_omega_step_limit",
                model.job.set_omega_step_limit,
                None
            )
        );
    } else if job.set_near_zams_omega_div_omega_crit_steps > 0
        && job.new_omega_div_omega_crit != 0.0
    {
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.new_rotation_flag = true;
        });
        set_rotation_flag_on(model);
        let lim = mn + job.set_near_zams_omega_div_omega_crit_steps - 1;
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.set_omega_div_omega_crit_step_limit = lim;
        });
        // `:1026-1027`.
        println!(
            "{}",
            fmt2(
                "near zams: set_omega_div_omega_crit_step_limit",
                model.job.set_omega_div_omega_crit_step_limit,
                None
            )
        );
    } else if job.near_zams_relax_omega && job.new_omega != 0.0 {
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.new_rotation_flag = true;
        });
        set_rotation_flag_on(model);
        // `:1034`.
        println!("{}", fmt2("new_omega", mn, Some(job.new_omega)));
        relax(model, extras, RelaxOmegaKind::NewOmega, job.new_omega)?;
    } else if job.near_zams_relax_omega_div_omega_crit
        && job.new_omega_div_omega_crit != 0.0
    {
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.new_rotation_flag = true;
        });
        set_rotation_flag_on(model);
        // `:1045-1046`.
        println!(
            "{}",
            fmt2(
                "new_omega_div_omega_crit",
                mn,
                Some(job.new_omega_div_omega_crit)
            )
        );
        relax(
            model,
            extras,
            RelaxOmegaKind::NewOmegaDivOmegaCrit,
            job.new_omega_div_omega_crit,
        )?;
    } else if job.near_zams_relax_initial_surface_rotation_v
        && job.new_surface_rotation_v != 0.0
    {
        model.apply_star_job_job_diff("star_job:do_rotation_near_zams", |j| {
            j.new_rotation_flag = true;
        });
        set_rotation_flag_on(model);
        // `:1057-1058`.
        println!(
            "{}",
            fmt2(
                "new_surface_rotation_v",
                mn,
                Some(job.new_surface_rotation_v)
            )
        );
        relax(
            model,
            extras,
            RelaxOmegaKind::NewSurfaceRotationV,
            job.new_surface_rotation_v,
        )?;
    }
    Ok(())
}

/// `do_rotation` (`star/job/run_star_support.f90:960-992`): while
/// `model_number` is within a step limit set by `do_rotation_near_zams`, set
/// a uniform $\Omega$ (`star_set_uniform_omega`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `set_surf_rotation_v_step_limit`
/// reads [`crate::io::report::cached_photosphere_info`] before
/// `set_phot_info` has run.
fn do_rotation(model: &mut StarModel) -> Result<(), StarError> {
    let mn = isize::try_from(model.model_number).unwrap_or(isize::MAX);
    if mn <= model.job.set_surf_rotation_v_step_limit {
        let phot = crate::io::report::cached_photosphere_info(model)?;
        let w_new =
            model.job.new_surface_rotation_v * 1.0e5 / (phot.r_rsun * R_SUN);
        model.apply_star_job_job_diff("star_job:new_omega", |j| {
            j.new_omega = w_new;
        });
        // `:970-971`.
        println!(
            "{}",
            fmt2(
                "surface_rotation_v",
                mn,
                Some(model.job.new_surface_rotation_v)
            )
        );
        println!("{}", fmt2("omega", mn, Some(model.job.new_omega)));
        let w = model.job.new_omega;
        crate::init::relax::apply_uniform_rotation(model, w);
    } else if mn <= model.job.set_omega_step_limit {
        // `:976`.
        println!("{}", fmt2("omega", mn, Some(model.job.new_omega)));
        let w = model.job.new_omega;
        crate::init::relax::apply_uniform_rotation(model, w);
    } else if mn <= model.job.set_omega_div_omega_crit_step_limit {
        // `star_surface_omega_crit` (`star/public/star_lib.f90:2338-2350`,
        // `star/job/run_star_support.f90:982-983`).
        let omega_crit = crate::io::report::star_surface_omega_crit(model);
        let w_new = model.job.new_omega_div_omega_crit * omega_crit;
        model.apply_star_job_job_diff("star_job:new_omega", |j| {
            j.new_omega = w_new;
        });
        // `:984-986`.
        println!(
            "{}",
            fmt2(
                "omega_div_omega_crit",
                mn,
                Some(model.job.new_omega_div_omega_crit)
            )
        );
        println!("{}", fmt2("omega", mn, Some(model.job.new_omega)));
        let w = model.job.new_omega;
        crate::init::relax::apply_uniform_rotation(model, w);
    }
    Ok(())
}

#[cfg(test)]
#[path = "../unit_tests/inline/controls_job_rotation.rs"]
mod tests;
