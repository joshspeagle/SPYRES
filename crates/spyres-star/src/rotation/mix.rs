// SPDX-License-Identifier: GPL-3.0-or-later
//! `update_rotation_mixing_info` (`star/private/mix_info.f90:1561-1757`),
//! which combines the coefficients of `set_rotation_mixing_info`
//! ([`crate::rotation::mix_info`]) into `D_mix` and the angular-momentum
//! viscosities.

use spyres_autodiff::f_max_mesa;
use spyres_const::MixingType;

use crate::controls::StarError;
use crate::rotation::rotation::conserve_shell_j_rot_and_distortion;
use crate::state::model::StarModel;

/// `update_rotation_mixing_info` (`star/private/mix_info.f90:1561-1757`):
/// `set_rotation_mixing_info`, the rotational part of `D_mix`, and the
/// angular-momentum viscosities `am_nu_non_rot`, `am_nu_rot`, `am_nu_omega`
/// and `am_nu_j`. Returns `D_mix_rotation` (face 0 is not set upstream and
/// is returned as 0).
///
/// The `D_omega_flag` and `am_nu_rot_flag` branches (`:1622-1624`,
/// `:1648-1667`, `:1685-1702`, `set_am_nu_rot` at `:1796-1954`) are ported.
/// The `check` and `check_D_omega` passes (`:1593-1594, 1638, 1743-1793`)
/// set `ierr = -1` for a bad value and carry on (`mesa_error` with
/// `stop_for_bad_nums`); `other_am_mixing` (`:1736-1739`) then overwrites
/// `ierr`.
///
/// # Errors
/// Propagates [`crate::rotation::mix_info::set_rotation_mixing_info`] and
/// `other_am_mixing` errors, returns [`StarError::ConvergenceFailure`] for a
/// negative `am_nu_omega` or `am_nu_j` (`:1706-1724`), and
/// [`StarError::MicrophysicsError`] for a non-finite `D_mix` or `D_omega`
/// that the checks flagged.
pub fn update_rotation_mixing_info(
    model: &mut StarModel,
) -> Result<Vec<f64>, StarError> {
    let nz = model.nz;
    model.aux.am_nu_non_rot.resize(nz, 0.0);
    model.aux.am_nu_rot.resize(nz, 0.0);
    model.aux.am_nu_omega.resize(nz, 0.0);
    model.aux.am_nu_j.resize(nz, 0.0);
    if !model.controls.rotation_flag || nz == 0 {
        return Ok(vec![0.0; nz]);
    }
    // Upstream reads `s% D_mix_non_rotation(k)` as `set_mixing_info` stored
    // it (`star/private/mix_info.f90:281-283, 1635`); it is never rebuilt
    // from `D_mix`. Unset storage has no defined value upstream (#169).
    if model.aux.mixing.d_mix_non_rotation.len() != nz {
        return Err(StarError::InvalidInput(format!(
            "update_rotation_mixing_info: D_mix_non_rotation has {} entries \
             for nz = {nz}; read before set_mixing_info stored it \
             (star/private/mix_info.f90:281-283; undefined upstream, #169)",
            model.aux.mixing.d_mix_non_rotation.len()
        )));
    }

    crate::rotation::mix_info::set_rotation_mixing_info(model)?;
    let mut ierr_bad = false;
    check_bad(
        model,
        false,
        "after set_rotation_mixing_info",
        &mut ierr_bad,
    )?;
    if model.controls.d_omega_flag {
        check_bad(
            model,
            true,
            "check_D_omega after set_rotation_mixing_info",
            &mut ierr_bad,
        )?;
    }

    let mw = model.controls.mix_wind.clone();
    // Rotation part for mixing abundances (`:1597-1643`).
    let full_on = mw.d_mix_rotation_max_logt_full_on;
    let full_off = mw.d_mix_rotation_min_logt_full_off;
    let full_on_tau = mw.d_mix_rotation_min_tau_full_on;
    let full_off_tau = mw.d_mix_rotation_min_tau_full_off;
    let mut d_mix_rotation = vec![0.0_f64; nz];
    {
        let rm = &model.aux.rotmix;
        for k in 1..nz {
            let lgt = model.ln_t[k] / spyres_const::LN10;
            // Upstream first sets `f` from `lgT` (`:1604-1611`) and then
            // unconditionally overwrites it from `tau`, whose middle case
            // reuses the `lgT` formula (`star/private/mix_info.f90:1614-1621`);
            // only the second assignment takes effect (deferred upstream bug #496).
            let f = if model.tau[k] >= full_on_tau {
                1.0
            } else if model.tau[k] <= full_off_tau {
                0.0
            } else {
                (lgt - full_on) / (full_off - full_on)
            };
            d_mix_rotation[k] = if model.controls.d_omega_flag {
                f * mw.am_d_mix_factor * rm.d_omega[k]
            } else {
                f * mw.am_d_mix_factor
                    * (mw.d_dsi_factor * rm.d_dsi[k]
                        + mw.d_sh_factor * rm.d_sh[k]
                        + mw.d_ssi_factor * rm.d_ssi[k]
                        + mw.d_es_factor * rm.d_es[k]
                        + mw.d_gsf_factor * rm.d_gsf[k]
                        + mw.d_st_factor * rm.d_st[k])
            };
            model.d_mix[k] =
                model.aux.mixing.d_mix_non_rotation[k] + d_mix_rotation[k];
        }
    }
    model.aux.rotmix.d_mix_rotation.resize(nz, 0.0);
    model.aux.rotmix.d_mix_rotation[0] = 0.0;
    model.aux.rotmix.d_mix_rotation[1..nz]
        .copy_from_slice(&d_mix_rotation[1..nz]);
    check_bad(
        model,
        false,
        "after include rotation part for mixing abundances",
        &mut ierr_bad,
    )?;

    // `:1648-1667`: without `am_nu_rot_flag`, `D_omega_flag` with
    // `use_D_omega_for_am_nu_rot = .false.` needs every non-negative
    // `am_nu_*_factor` to equal its `D_*_factor`.
    if !model.controls.am_nu_rot_flag
        && model.controls.d_omega_flag
        && !model.job.use_d_omega_for_am_nu_rot
    {
        let pairs = [
            (mw.am_nu_dsi_factor, mw.d_dsi_factor),
            (mw.am_nu_sh_factor, mw.d_sh_factor),
            (mw.am_nu_ssi_factor, mw.d_ssi_factor),
            (mw.am_nu_es_factor, mw.d_es_factor),
            (mw.am_nu_gsf_factor, mw.d_gsf_factor),
            (mw.am_nu_st_factor, mw.d_st_factor),
        ];
        if pairs.iter().any(|&(a, d)| a >= 0.0 && a != d) {
            return Err(StarError::InvalidInput(String::from(
                "update_rotation_mixing_info: an am_nu factor >= 0 differs from the corresponding D_omega factor; set am_nu_rot_flag for smoothing like D_omega (star/private/mix_info.f90:1648-1667)",
            )));
        }
    }

    // `If am_nu_..._factor < -1, use the D_..._factor` (`:1662-1669`).
    let neg_or = |a: f64, d: f64| if a < 0.0 { d } else { a };
    let am_nu_dsi = neg_or(mw.am_nu_dsi_factor, mw.d_dsi_factor);
    let am_nu_sh = neg_or(mw.am_nu_sh_factor, mw.d_sh_factor);
    let am_nu_ssi = neg_or(mw.am_nu_ssi_factor, mw.d_ssi_factor);
    let am_nu_es = neg_or(mw.am_nu_es_factor, mw.d_es_factor);
    let am_nu_gsf = neg_or(mw.am_nu_gsf_factor, mw.d_gsf_factor);
    let am_nu_st = neg_or(mw.am_nu_st_factor, mw.d_st_factor);
    let am_nu_visc = neg_or(mw.am_nu_visc_factor, mw.d_visc_factor);

    // `:1673-1676`.
    let ye_center = model.ye.get(nz - 1).copied().unwrap_or(0.0);
    let set_min_am_nu_non_rot = mw.set_min_am_nu_non_rot
        && ye_center >= mw.min_center_ye_for_min_am_nu_non_rot
        && !mw.set_uniform_am_nu_non_rot;

    // `:1685-1688`.
    if model.controls.am_nu_rot_flag {
        set_am_nu_rot(
            model,
            [
                am_nu_visc, am_nu_dsi, am_nu_sh, am_nu_ssi, am_nu_es,
                am_nu_gsf, am_nu_st,
            ],
        )?;
    }

    // `:1690-1724`.
    let rm = &model.aux.rotmix;
    for k in 0..nz {
        model.aux.am_nu_non_rot[k] = if mw.set_uniform_am_nu_non_rot {
            mw.uniform_am_nu_non_rot
        } else {
            mw.am_nu_factor
                * mw.am_nu_non_rotation_factor
                * model.aux.mixing.d_mix_non_rotation[k]
        };
        if set_min_am_nu_non_rot {
            model.aux.am_nu_non_rot[k] =
                f_max_mesa(model.aux.am_nu_non_rot[k], mw.min_am_nu_non_rot);
        }
        if model.controls.am_nu_rot_flag {
            // Already set by `set_am_nu_rot` above.
        } else if model.controls.d_omega_flag
            && model.job.use_d_omega_for_am_nu_rot
        {
            model.aux.am_nu_rot[k] = mw.am_nu_factor * rm.d_omega[k];
        } else {
            model.aux.am_nu_rot[k] = mw.am_nu_factor
                * (am_nu_visc * rm.d_visc[k]
                    + am_nu_dsi * rm.d_dsi[k]
                    + am_nu_sh * rm.d_sh[k]
                    + am_nu_ssi * rm.d_ssi[k]
                    + am_nu_es * rm.d_es[k]
                    + am_nu_gsf * rm.d_gsf[k]
                    + am_nu_st * rm.nu_st[k]);
        }
        if model.aux.am_nu_rot[k] < 0.0 {
            model.aux.am_nu_rot[k] = 0.0;
        }
        model.aux.am_nu_omega[k] = mw.am_nu_omega_non_rot_factor
            * model.aux.am_nu_non_rot[k]
            + mw.am_nu_omega_rot_factor * model.aux.am_nu_rot[k];
        if model.aux.am_nu_omega[k] < 0.0 {
            return Err(StarError::ConvergenceFailure(format!(
                "update_rotation_mixing_info: am_nu_omega({}) < 0: {:e} (star/private/mix_info.f90:1706-1714)",
                k + 1,
                model.aux.am_nu_omega[k]
            )));
        }
        model.aux.am_nu_j[k] = mw.am_nu_j_non_rot_factor
            * model.aux.am_nu_non_rot[k]
            + mw.am_nu_j_rot_factor * model.aux.am_nu_rot[k];
        if model.aux.am_nu_j[k] < 0.0 {
            return Err(StarError::ConvergenceFailure(format!(
                "update_rotation_mixing_info: am_nu_j({}) < 0: {:e} (star/private/mix_info.f90:1716-1724)",
                k + 1,
                model.aux.am_nu_j[k]
            )));
        }
    }

    // `:1736-1739`; `null_other_am_mixing` only sets `ierr = 0`.
    if model.controls.use_other_am_mixing {
        if let Some(hook) = model.aux.other_am_mixing.clone() {
            hook.apply(model)?;
        }
        ierr_bad = false;
    }
    if ierr_bad {
        return Err(StarError::MicrophysicsError(String::from(
            "update_rotation_mixing_info: bad D_mix or D_omega \
             (star/private/mix_info.f90:1743-1793)",
        )));
    }

    Ok(d_mix_rotation)
}

/// `update_rotation_mixing_info::check` (`d_omega = false`) and
/// `check_D_omega` (`star/private/mix_info.f90:1743-1793`): a bad value at
/// faces `2..nz` (1-based) sets `ierr = -1` and continues, or stops with
/// `stop_for_bad_nums`.
fn check_bad(
    model: &StarModel,
    d_omega: bool,
    stage: &str,
    ierr_bad: &mut bool,
) -> Result<(), StarError> {
    let (name, arr) = if d_omega {
        ("D_omega", &model.aux.rotmix.d_omega)
    } else {
        ("D_mix", &model.d_mix)
    };
    for k in 1..model.nz {
        if spyres_utils::is_bad(arr[k]) {
            *ierr_bad = true;
            if model.controls.stop_for_bad_nums {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "set mixing info",
                    format_args!(
                        "{stage} mixing_type, {name} {} {} {}",
                        k + 1,
                        model.mixing_type[k].code(),
                        arr[k]
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// `set_am_nu_rot` (`star/private/mix_info.f90:1796-1954`) with the
/// effective factors `[visc, DSI, SH, SSI, ES, GSF, ST]` of the caller.
fn set_am_nu_rot(
    model: &mut StarModel,
    fac: [f64; 7],
) -> Result<(), StarError> {
    let nz = model.nz;
    let mw = &model.controls.mix_wind;
    let rm = &model.aux.rotmix;
    let am = &mut model.aux.am_nu_rot;
    let bad = |what: &str, k: usize, v: f64| {
        StarError::ConvergenceFailure(format!(
            "set_am_nu_rot: {what}({}) is bad: {v:e} (star/private/mix_info.f90:1830-1839, 1942-1952)",
            k + 1
        ))
    };
    if model.aux.doing_finish_load_model {
        am[..nz].fill(0.0);
    } else {
        let [visc, dsi, sh, ssi, es, gsf, st] = fac;
        for k in 0..nz {
            if model.q[k] <= mw.max_q_for_nu_omega_zero_in_convection_region
                && model.mixing_type[k] == MixingType::ConvectiveMixing
            {
                am[k] = 0.0;
                continue;
            }
            let am_nu_rot_source = mw.am_nu_factor
                * (visc * rm.d_visc[k]
                    + dsi * rm.d_dsi[k]
                    + sh * rm.d_sh[k]
                    + ssi * rm.d_ssi[k]
                    + es * rm.d_es[k]
                    + gsf * rm.d_gsf[k]
                    + st * rm.nu_st[k]);
            if !am_nu_rot_source.is_finite() {
                return Err(bad("am_nu_rot_source", k, am_nu_rot_source));
            }
            am[k] = am_nu_rot_source;
        }
        if mw.smooth_am_nu_rot > 0 {
            crate::rotation::mix_info::smooth_for_rotation(
                &mut am[..nz],
                mw.smooth_am_nu_rot,
            );
        }
        if mw.nu_omega_mixing_rate > 0.0 && model.dt > 0.0 {
            crate::rotation::mix_info::mix_rotational_coefficient(
                &mut am[..nz],
                &model.mixing_type,
                mw.nu_omega_mixing_rate,
                mw.nu_omega_mixing_across_convection_boundary,
                model.dt,
                crate::rotation::mix_info::MixVariant::AmNuRot,
            )?;
        }
    }
    for k in 0..nz {
        if !am[k].is_finite() {
            return Err(bad("am_nu_rot before return", k, am[k]));
        }
        if am[k] < 0.0 {
            am[k] = 0.0;
        }
    }
    Ok(())
}

/// Adds the rotational part to `D_mix` via [`update_rotation_mixing_info`]
/// and marks faces where it dominates as `RotationMixing`.
///
/// # Errors
/// Propagates [`update_rotation_mixing_info`] errors.
pub(crate) fn augment_d_mix_with_rotation(
    model: &mut StarModel,
) -> Result<(), StarError> {
    let nz = model.nz;
    model.aux.mixing.d_mix_non_rotation.resize(nz, 0.0);
    model
        .aux
        .mixing
        .d_mix_non_rotation
        .copy_from_slice(&model.d_mix[..nz]);
    let d_mix_rotation = update_rotation_mixing_info(model)?;
    for k in 0..nz {
        if model.d_mix[k] != 0.0
            && model.aux.mixing.d_mix_non_rotation[k] < d_mix_rotation[k]
        {
            model.mixing_type[k] = MixingType::RotationMixing;
        }
    }
    Ok(())
}

/// Restores shell `j_rot` and the distortion factors and, for `dt > 0`,
/// runs `solve_omega_mix` over `dt` (half of it with `premix_omega`).
///
/// # Errors
/// Propagates [`update_rotation_mixing_info`] and `do_solve_omega_mix`
/// errors, and returns [`StarError::ConvergenceFailure`] when
/// `do_solve_omega_mix` asks for a retry or termination
/// (`star/private/solve_omega_mix.f90:136, 153`), since no caller of this
/// helper can redo the step.
pub(crate) fn sync_post_henyey_rotation(
    model: &mut StarModel,
    dt: f64,
) -> Result<(), StarError> {
    let nz = model.nz;
    if !model.controls.rotation_flag || nz == 0 || model.j_rot.len() != nz {
        return Ok(());
    }
    conserve_shell_j_rot_and_distortion(model);
    if dt <= 0.0 || nz < 2 {
        return Ok(());
    }
    let mw = &model.controls.mix_wind;
    let d_mix_changed = model.aux.mixing.d_mix_non_rotation.len() != nz
        || (mw.am_d_mix_factor <= 0.0
            && mw.d_visc_factor <= 0.0
            && model.d_mix[..nz] != model.aux.mixing.d_mix_non_rotation[..nz]);
    let nu_unpopulated = model.aux.am_nu_omega.len() != nz
        || (model.aux.am_nu_omega.iter().all(|&v| v == 0.0)
            && model.aux.am_nu_j.iter().all(|&v| v == 0.0)
            && model.d_mix.iter().any(|&v| v > 0.0));
    if d_mix_changed || nu_unpopulated {
        model.aux.mixing.d_mix_non_rotation.resize(nz, 0.0);
        model
            .aux
            .mixing
            .d_mix_non_rotation
            .copy_from_slice(&model.d_mix[..nz]);
        update_rotation_mixing_info(model)?;
    }
    let dt_tr = if model.controls.mix_wind.premix_omega {
        0.5 * dt
    } else {
        dt
    };
    match crate::rotation::omega_mix::do_solve_omega_mix(model, dt_tr)? {
        crate::rotation::omega_mix::OmegaMixOutcome::KeepGoing => {}
        crate::rotation::omega_mix::OmegaMixOutcome::Retry(msg)
        | crate::rotation::omega_mix::OmegaMixOutcome::Terminate(msg) => {
            return Err(StarError::ConvergenceFailure(format!(
                "sync_post_henyey_rotation: solve_omega_mix failed: {msg}"
            )));
        }
    }
    crate::hydro::rotation::set_rotation_info(model, false);
    Ok(())
}
