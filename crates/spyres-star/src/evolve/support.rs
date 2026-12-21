// SPDX-License-Identifier: GPL-3.0-or-later
//! Pre-step operator-split physics hooks (`apply_step_pre_physics`),
//! domain total-energy integration (`eval_total_energy_integrals`), and
//! discrete energy-conservation residual accounting
//! (`update_step_energy_conservation`) corresponding to
//! `star/private/evolve.f90:605-665,1101-1373,1646-1681` and
//! `star/private/star_utils.f90:2452-2612`.

use spyres_const::{M_SUN, SECDAY, SECYER};
use spyres_turb::MltOption;
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::diffusion::element::{
    do_element_diffusion_step, finish_element_diffusion,
};
use crate::diffusion::phase_separation::do_phase_separation_step;
use crate::hydro::cell_energy::{
    cell_rsp2_eturb, cell_specific_ke, cell_specific_pe,
    cell_specific_rotational_energy, cell_specific_total_energy,
};
use crate::mesh::adjust::{do_adjust_mesh_for_step, MeshFunctionConfig};
use crate::mix::conv_premix::do_conv_premix;
use crate::state::model::StarModel;
use crate::state::primary_state::PrimaryStateBuffer;

/// Evaluates domain-integrated `(e_int, e_grav, e_kin, e_rot, e_turb, e_tot)`
/// over zero-based zones `klo..khi` with optional mass cap `delta_m`, optional
/// TDC turbulent energy inclusion, and optional per-cell profile recording
/// (`eval_deltaM_total_energy_integrals` and `eval_total_energy_profile` in
/// `star/private/star_utils.f90:2439-2560`).
#[must_use]
pub(crate) fn eval_energy_integrals_kernel(
    model: &StarModel,
    klo: usize,
    khi: usize,
    delta_m: Option<f64>,
    include_tdc_eturb: bool,
    save_profile: bool,
) -> (Vec<f64>, (f64, f64, f64, f64, f64, f64)) {
    let nz = model.nz;
    if khi > nz || klo >= khi {
        return (Vec::new(), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    }
    let mut profile = if save_profile {
        vec![0.0_f64; nz]
    } else {
        Vec::new()
    };
    let (
        mut total_internal_energy,
        mut total_gravitational_energy,
        mut total_radial_kinetic_energy,
        mut total_rotational_kinetic_energy,
        mut total_turbulent_energy,
    ) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    let tdc_turb = include_tdc_eturb
        && model.controls.mlt_option == MltOption::Tdc
        && model.controls.tdc_include_eturb_in_energy_equation;

    // Matches `star/private/star_utils.f90:2467-2514` verbatim (upstream tests
    // `sum_dm` against `deltaM` and clips `dm` if `sum_dm + dm > deltaM`
    // without incrementing `sum_dm`).
    let sum_dm = 0.0_f64;
    for k in klo..khi {
        let mut dm = model.dm[k];
        if let Some(cap) = delta_m {
            if sum_dm >= cap {
                break;
            }
            if sum_dm + dm > cap {
                dm = cap - sum_dm;
            }
        }
        let mut cell_total = 0.0_f64;
        let mut cell1 = dm * model.energy[k];
        cell_total += cell1;
        total_internal_energy += cell1;

        if model.controls.v_flag || model.controls.u_flag {
            cell1 = dm * cell_specific_ke(model, k);
            cell_total += cell1;
            total_radial_kinetic_energy += cell1;
        }

        cell1 = dm * cell_specific_pe(model, k);
        cell_total += cell1;
        total_gravitational_energy += cell1;

        if model.controls.rotation_flag {
            cell1 = dm * cell_specific_rotational_energy(model, k);
            total_rotational_kinetic_energy += cell1;
            if model.controls.include_rotation_in_total_energy {
                cell_total += cell1;
            }
        }

        if model.controls.rsp2_flag {
            cell1 = dm * cell_rsp2_eturb(model, k);
            cell_total += cell1;
            total_turbulent_energy += cell1;
        } else if tdc_turb {
            let vc_00 = model.mlt_vc[k];
            let tdc_eturb_cell = if k + 1 < nz {
                let vc_p1 = model.mlt_vc[k + 1];
                0.75 * (spyres_math::pow2(vc_00) + spyres_math::pow2(vc_p1))
            } else {
                0.75 * spyres_math::pow2(vc_00)
            };
            cell1 = dm * tdc_eturb_cell;
            cell_total += cell1;
            total_turbulent_energy += cell1;
        }

        if model.controls.rsp_flag {
            cell1 = dm * model.aux.rsp.et_rsp[k];
            cell_total += cell1;
            total_turbulent_energy += cell1;
        }

        if save_profile {
            profile[k] = cell_total;
        }
    }

    let mut sum_total = total_internal_energy
        + total_gravitational_energy
        + total_radial_kinetic_energy
        + total_turbulent_energy;
    if model.controls.include_rotation_in_total_energy {
        sum_total += total_rotational_kinetic_energy;
    }

    (
        profile,
        (
            total_internal_energy,
            total_gravitational_energy,
            total_radial_kinetic_energy,
            total_rotational_kinetic_energy,
            total_turbulent_energy,
            sum_total,
        ),
    )
}

/// Evaluates `eval_deltaM_total_energy_integrals`
/// (`star/private/star_utils.f90:2439-2522`) over zero-based zones
/// `klo..khi` up to mass `delta_m` ($\mathrm{g}$), returning
/// `(profile, (e_int, e_grav, e_kin, e_rot, e_turb, e_tot))` in $\mathrm{erg}$.
///
/// Uses [`crate::hydro::cell_energy::cell_specific_pe`] and
/// [`crate::hydro::cell_energy::cell_specific_ke`] (`real(qp)` arithmetic via
/// [`spyres_math::Quad`]) and matches upstream's exact addition order and
/// `include_rotation_in_total_energy`, `RSP2`, `TDC`, and `RSP` rules.
#[must_use]
pub fn eval_delta_m_total_energy_integrals(
    model: &StarModel,
    klo: usize,
    khi: usize,
    delta_m: f64,
    save_profile: bool,
) -> (Vec<f64>, (f64, f64, f64, f64, f64, f64)) {
    eval_energy_integrals_kernel(
        model,
        klo,
        khi,
        Some(delta_m),
        true,
        save_profile,
    )
}

/// Evaluates domain-integrated `(e_int, e_grav, e_kin, e_rot, e_turb, e_tot)`
/// in $\mathrm{erg}$ (`eval_total_energy_integrals` in
/// `star/private/star_utils.f90:2582-2599`).
#[must_use]
pub fn eval_total_energy_integrals(
    model: &StarModel,
) -> (f64, f64, f64, f64, f64, f64) {
    eval_delta_m_total_energy_integrals(model, 0, model.nz, model.mstar, false)
        .1
}

/// Accumulates per-step `error_in_energy_conservation` into
/// `cumulative_energy_error` (`star/private/evolve.f90:1359-1365`).
#[must_use]
pub(crate) fn next_cumulative_energy_error(
    model: &StarModel,
    err_e: f64,
) -> f64 {
    if model.controls.absolute_cumulative_energy_err {
        model.aux.step_hist.cumulative_energy_error_old + err_e.abs()
    } else {
        model.aux.step_hist.cumulative_energy_error_old + err_e
    }
}

/// Captures beginning-of-Phase-1 (post-remesh) total-energy integrals,
/// surface cell specific total energy, and initial-model energy integral,
/// while zeroing per-attempt energy accumulators
/// (`do_step_part1` in `star/private/evolve.f90:430-453`).
pub fn record_start_of_step_energy_integrals(model: &mut StarModel) {
    let (e_int, e_grav, e_kin, e_rot, e_turb, e_tot) =
        eval_total_energy_integrals(model);
    // `total_internal_energy_old` for the new mesh (`evolve.f90:420-431`),
    // read by `set_energy_eqn_scal` (`star_utils.f90:3693`).
    model.aux.total_internal_energy_start = Some(e_int);
    let surf_e = if model.nz > 0 {
        cell_specific_total_energy(model, 0)
    } else {
        0.0
    };
    model.aux.total_energy = e_tot;
    model.aux.non_epsnuc_energy_change_from_split_burn = 0.0;
    let sh = &mut model.aux.step_hist;
    sh.total_energy_old = e_tot;
    sh.surface_cell_specific_total_energy_old = surf_e;
    sh.record_initial_energy_integrals(
        e_int, e_grav, e_kin, e_rot, e_turb, e_tot,
    );
    sh.clear_adjust_mass_energy_fields();
    sh.work_outward_at_surface = 0.0;
    sh.work_inward_at_center = 0.0;
    sh.tot_e_equ_err = 0.0;
    sh.used_op_split_burn = false;
}

/// Applies pre-solver operator-split physics (`do_conv_premix`,
/// `do_phase_separation`, `do_element_diffusion`, uniform extra heating, and
/// `do_solve_omega_mix`) corresponding to `do_step_part2` and
/// `check_for_extra_heat` in `star/private/evolve.f90:605-665,1646-1681`.
///
/// # Errors
/// Returns [`StarError`] if refreshing hydrodynamic/microphysics state or
/// pre-step `premix_omega` transport fails.
pub fn apply_step_pre_physics(
    model: &mut StarModel,
    dt: f64,
) -> Result<(), StarError> {
    let mut extras = crate::inlist::runner::DefaultStarExtras;
    apply_step_pre_physics_with_extras(model, dt, &mut extras)
}

/// Populates `model.aux.extra_heat` from `extra_power_source`,
/// `other_energy`, `inject_uniform_extra_heat`, and targeted energy injection
/// (`inject_until_reach_model_with_total_energy`, `base_of_inject_extra_ergs_sec`,
/// `total_mass_for_inject_extra_ergs_sec`, `start_time_for_inject_extra_ergs_sec`,
/// `duration_for_inject_extra_ergs_sec`), matching `check_for_extra_heat`
/// (`star/private/evolve.f90:1645-1745`).
///
/// When `model.controls.use_other_energy` is set and `model.aux.relax_entropy`
/// is `None`, dispatches `extras.other_energy(model)` (default no-op per
/// `star/other/other_energy.f90:30-42`).
///
/// # Errors
/// Returns [`StarError`] if a custom `other_energy` hook returns a mismatched
/// profile length (`!= model.nz`) or if targeted energy injection yields
/// non-finite specific heating (for example zero duration or empty mass region).
pub fn apply_extra_heat_controls(
    model: &mut StarModel,
    dt: f64,
    extras: &dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    // `if (s% use_other_energy_implicit) return` (`star/private/evolve.f90:1641`).
    if model.controls.misc.use_other_energy_implicit {
        return Ok(());
    }
    let nz = model.nz;
    if model.aux.extra_heat.len() != nz {
        model.aux.extra_heat.resize(nz, 0.0);
        model.aux.d_extra_heat_dlnd.resize(nz, 0.0);
        model.aux.d_extra_heat_dlnt.resize(nz, 0.0);
    }
    let (extra_src, inject_heat, qmin, qmax) = {
        let mw = &model.controls.mix_wind;
        (
            mw.extra_power_source,
            mw.inject_uniform_extra_heat,
            mw.min_q_for_uniform_extra_heat,
            mw.max_q_for_uniform_extra_heat,
        )
    };
    // `s% extra_heat(k) = s% extra_power_source` (`:1645-1647`, `star_data/public/star_data_step_work.inc:286`) assigns a
    // real to the `auto_diff_real_star_order1` value, so the partials are 0.
    model.aux.extra_heat.fill(extra_src);
    model.aux.d_extra_heat_dlnd.fill(0.0);
    model.aux.d_extra_heat_dlnt.fill(0.0);

    // `use_other_energy` replaces uniform heating (`star/private/evolve.f90:1649-1656`);
    // entropy relax (`star/private/relax.f90:919-945`) overrides `other_energy`
    // while active, otherwise dispatch `extras.other_energy` (default no-op per
    // `star/other/other_energy.f90:30-42`).
    if model.controls.use_other_energy {
        if let Some(target) = model.aux.relax_entropy.clone() {
            target.apply_other_energy(model)?;
        } else if let Some(heat) = extras.other_energy(model) {
            if heat.len() != nz {
                return Err(StarError::InvalidInput(format!(
                    "other_energy returned {} values for nz = {nz}",
                    heat.len()
                )));
            }
            model.aux.extra_heat[..nz].copy_from_slice(&heat);
        }
    } else if inject_heat != 0.0 {
        let mut qp1 = 0.0_f64;
        for k in (0..nz).rev() {
            let q00 = model.q[k];
            if qp1 >= qmin && q00 <= qmax {
                model.aux.extra_heat[k] += inject_heat;
            } else {
                let q_top = spyres_autodiff::f_min_mesa(qmax, q00);
                let q_bot = spyres_autodiff::f_max_mesa(qp1, qmin);
                if q_top > q_bot {
                    model.aux.extra_heat[k] +=
                        inject_heat * (q_top - q_bot) / model.dq[k];
                }
            }
            qp1 = q00;
        }
        // `star/private/evolve.f90:1674`.
        model.aux.need_to_setvars = true;
    } else if model.controls.nonlocal_nico_decay_heat {
        // Move `eps_nuc` outward from `k1` to the first cell `k` where the
        // gamma-ray optical depth reaches `dtau_gamma_NiCo_decay_heat`
        // (`star/private/evolve.f90:1675-1689`).
        let kap_gamma = model.controls.nonlocal_nico_kap_gamma;
        let dtau_limit = model.controls.dtau_gamma_nico_decay_heat;
        for k1 in 0..nz {
            let mut tau_gamma_sum = 0.0_f64;
            for k in (0..=k1).rev() {
                tau_gamma_sum += kap_gamma * model.dm[k]
                    / (spyres_const::FOUR_PI * model.rmid[k] * model.rmid[k]);
                if tau_gamma_sum >= dtau_limit {
                    model.aux.extra_heat[k] +=
                        model.eps_nuc[k1] * model.dm[k1] / model.dm[k];
                    break;
                }
            }
        }
        model.aux.need_to_setvars = true;
    }

    let target_e = model
        .controls
        .mix_wind
        .inject_until_reach_model_with_total_energy;
    let total_mass_msun =
        model.controls.mix_wind.total_mass_for_inject_extra_ergs_sec;
    let e_init = model.aux.step_hist.total_energy_initial;
    if target_e <= e_init || dt <= 0.0 || total_mass_msun <= 0.0 {
        return Ok(());
    }

    let start_time =
        model.controls.mix_wind.start_time_for_inject_extra_ergs_sec;
    if model.time_sec < start_time {
        return Ok(());
    }

    let duration = model.controls.mix_wind.duration_for_inject_extra_ergs_sec;
    let end_time = if duration > 0.0 {
        start_time + duration
    } else if let Some(max_sec) =
        model.controls.max_age_in_seconds.filter(|&v| v > 0.0)
    {
        max_sec
    } else if model.controls.ts_stop.max_age_in_days > 0.0 {
        model.controls.ts_stop.max_age_in_days * SECDAY
    } else {
        model.controls.max_age * SECYER
    };
    if model.time_old_sec > end_time {
        return Ok(());
    }

    let target_injection_ergs = target_e - e_init;
    let target_injection_time = end_time - start_time;
    let inject_ergs_sec = target_injection_ergs / target_injection_time;
    model.with_internal_controls_diff(
        "evolve_support:inject_extra_ergs_sec",
        "star/private/evolve_support.f90",
        |c| c.mix_wind.inject_extra_ergs_sec = inject_ergs_sec,
    );

    let left_to_inject = target_e - model.aux.step_hist.total_energy_old;
    let base_msun = model.controls.mix_wind.base_of_inject_extra_ergs_sec;
    let xmstar = model.xmstar;
    let qmin_inj =
        spyres_autodiff::f_max_mesa(M_SUN * base_msun - model.m_center, 0.0)
            / xmstar;
    let qmax_inj = spyres_autodiff::f_min_mesa(
        qmin_inj + (M_SUN * total_mass_msun) / xmstar,
        1.0,
    );
    let qspan = qmax_inj - qmin_inj;
    let mut extra = inject_ergs_sec / (xmstar * qspan);
    if model.time_sec > end_time || model.time_old_sec < start_time {
        extra = extra
            * (spyres_autodiff::f_min_mesa(model.time_sec, end_time)
                - spyres_autodiff::f_max_mesa(start_time, model.time_old_sec))
            / dt;
    }
    if left_to_inject < extra * dt * xmstar * qspan {
        extra = left_to_inject / (dt * xmstar * qspan);
    }
    if is_bad(extra) {
        // `mesa_error` (`star/private/evolve.f90:1724-1729`).
        return Err(StarError::InvalidInput(format!(
            "check_for_extra_heat: bad extra heat ({extra}) at model {}",
            model.model_number
        )));
    }
    let mut qp1 = 0.0_f64;
    for k in (0..nz).rev() {
        let q00 = model.q[k];
        if qp1 >= qmin_inj && q00 <= qmax_inj {
            model.aux.extra_heat[k] += extra;
        } else {
            let qtop = spyres_autodiff::f_min_mesa(qmax_inj, q00);
            let qbot = spyres_autodiff::f_max_mesa(qp1, qmin_inj);
            if qtop > qbot {
                model.aux.extra_heat[k] += extra * (qtop - qbot) / model.dq[k];
            }
        }
        qp1 = q00;
    }
    Ok(())
}

/// Runs pre-step operator-split physics hooks with custom
/// [`crate::inlist::runner::StarExtras`] callbacks (`other_torque`, `other_torque_implicit`) forwarded into
/// `do_solve_omega_mix_with_extras` when `premix_omega` is enabled
/// (`star/private/evolve.f90:648-655`).
///
/// # Errors
/// Returns [`StarError`] if refreshing hydrodynamic/microphysics state or
/// pre-step `premix_omega` transport fails.
pub fn apply_step_pre_physics_with_extras(
    model: &mut StarModel,
    dt: f64,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    model.aux.mixing.okay_to_set_mixing_info = true;
    model.aux.phase_sep_mixing_mass = -1.0;
    // `gradT_excess_alpha_old` is copied once per step at `new_generation`
    // and `gradT_excess_alpha` is set in `set_start_of_step_info`, before
    // the mass change (`evolve.f90:409, 1790-1793`; `evolve_support.f90:
    // 104-105`), not here (#777). Copying `alpha_old = alpha` here on every
    // try made each retry age alpha again from the failed try's value
    // (`turb_info.f90:502-505` blends with `alpha_old`), where upstream
    // starts every try of a step from the same `alpha_old`.

    // Refresh hydro and mixing info before operator-split pre-physics
    // (`evolve.f90:569,606`): `set_vars_if_needed`.
    if model.aux.need_to_setvars {
        crate::hydro::vars::set_vars(model)?;
        // `star/private/hydro_vars.f90:653`.
        model.aux.need_to_setvars = false;
    } else {
        // `star/private/hydro_vars.f90:54`.
        model.run_counters.num_skipped_setvars += 1;
    }

    if model.controls.do_conv_premix {
        if model.aux.eps_pre_mix.len() != nz {
            model.aux.eps_pre_mix.resize(nz, 0.0);
        }
        model.aux.eps_pre_mix.copy_from_slice(&model.energy[..nz]);
        let saved_dt = model.dt;
        if dt > 0.0 {
            model.dt = dt;
        }
        let pm_res = do_conv_premix(model);
        model.dt = saved_dt;
        let _ = pm_res?;
        // `set_vars_if_needed` after `do_conv_premix` (`evolve.f90:613-616`)
        // reaches `set_hydro_vars`, which unpacks `xh` first
        // (`hydro_vars.f90:226`), discarding the premix trial `lnd`.
        // `do_conv_premix` sets `need_to_setvars` (`conv_premix.f90:176`).
        if model.aux.need_to_setvars {
            model.try_unpack_xh()?;
            crate::hydro::vars::set_vars(model)?;
            model.aux.need_to_setvars = false;
        } else {
            // `star/private/hydro_vars.f90:54`.
            model.run_counters.num_skipped_setvars += 1;
        }
        if dt > 0.0 {
            for k in 0..nz {
                model.aux.eps_pre_mix[k] =
                    (model.aux.eps_pre_mix[k] - model.energy[k]) / dt;
            }
        } else {
            model.aux.eps_pre_mix.fill(0.0);
        }
    } else {
        model.aux.eps_pre_mix.fill(0.0);
    }

    if model.controls.do_phase_separation {
        do_phase_separation_step(model, dt)?;
        // `set_vars_if_needed(s, dt, 'after phase separation')`
        // (`star/private/evolve.f90:622-627`). `phase_separation.f90:139,
        // 355-361` updates `lnd` under `fix_Pgas` without touching `xh` and
        // sets `need_to_setvars`; `set_vars` then unpacks `xh`
        // (`star/private/hydro_vars.f90:226`), restoring `lnd` before
        // `set_hydro_vars` and `do_element_diffusion` (#156).
        if model.aux.need_to_setvars {
            model.try_unpack_xh()?;
            crate::hydro::vars::set_vars(model)?;
            model.aux.need_to_setvars = false;
        } else {
            // `star/private/hydro_vars.f90:54`.
            model.run_counters.num_skipped_setvars += 1;
        }
    } else {
        model.aux.crystal_core_boundary_mass = -1.0;
        model.aux.phase_sep_mixing_mass = -1.0;
        model.aux.eps_phase_separation.fill(0.0);
    }

    // Lock mixing info before element diffusion and `do_struct_burn_mix`
    // (`star/private/evolve.f90:632`).
    model.aux.mixing.okay_to_set_mixing_info = false;

    if model.controls.do_element_diffusion {
        do_element_diffusion_step(model, dt)?;
        // `set_vars_if_needed(s, dt, 'after element diffusion')`
        // (`star/private/evolve.f90:637`, flag from `element_diffusion.f90:93`).
        if model.aux.need_to_setvars {
            crate::hydro::vars::set_vars(model)?;
            model.aux.need_to_setvars = false;
        } else {
            // `star/private/hydro_vars.f90:54`.
            model.run_counters.num_skipped_setvars += 1;
        }
        finish_element_diffusion(model, dt);
    } else {
        model.aux.step_hist.num_diffusion_solver_steps = 0;
        model.aux.step_hist.num_diffusion_solver_iters = 0;
        model.aux.eps_diffusion.fill(0.0);
        model.aux.eps_wd_sedimentation.fill(0.0);
    }

    // `star/private/evolve.f90:648-672`: `do_solve_omega_mix` over half the
    // step, `set_rotation_info`, `set_vars_if_needed`, then `other_pressure`
    // and `check_for_extra_heat`.
    apply_premix_omega_and_extra_heat_with_extras(model, dt, extras)
}

/// Runs the post-`RSP_flag` pre-solve tail of `implicit_mdot_loop`
/// (`star/private/evolve.f90:648-672`): half-step `do_solve_omega_mix` (when
/// `rotation_flag && premix_omega && !j_rot_flag && dt > 0.0`) followed by
/// [`other_pressure_and_extra_heat`].
///
/// # Errors
/// Returns [`StarError`] if omega mixing, rotation refresh, pressure/heat
/// hooks, or variable refresh fails.
pub(crate) fn apply_premix_omega_and_extra_heat_with_extras(
    model: &mut StarModel,
    dt: f64,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    if model.controls.rotation_flag
        && model.controls.mix_wind.premix_omega
        && !model.controls.j_rot_flag
        && dt > 0.0
    {
        match crate::rotation::omega_mix::do_solve_omega_mix_with_extras(
            model,
            0.5 * dt,
            extras,
        )? {
            crate::rotation::omega_mix::OmegaMixOutcome::KeepGoing => {}
            crate::rotation::omega_mix::OmegaMixOutcome::Retry(msg) => {
                return Err(StarError::ConvergenceFailure(msg));
            }
            crate::rotation::omega_mix::OmegaMixOutcome::Terminate(msg) => {
                return Err(StarError::Terminated {
                    model_number: model.model_number,
                    reason: msg,
                });
            }
        }
        crate::hydro::rotation::require_rotation_hooks(model)?;
        crate::hydro::rotation::set_rotation_info(model, false);
        set_vars_if_needed_here(model)?;
    }

    other_pressure_and_extra_heat(model, dt, extras)
}

/// `set_vars_if_needed` (`star/private/hydro_vars.f90:47-59`) at a site
/// where `set_vars` needs no step-specific set-up: `set_vars` when
/// `need_to_setvars`, which it clears (`:653`), and otherwise one more
/// skip counted (`:54`).
fn set_vars_if_needed_here(model: &mut StarModel) -> Result<(), StarError> {
    if model.aux.need_to_setvars {
        crate::hydro::vars::set_vars(model)?;
        // `star/private/hydro_vars.f90:653`.
        model.aux.need_to_setvars = false;
    } else {
        // `star/private/hydro_vars.f90:54`.
        model.run_counters.num_skipped_setvars += 1;
    }
    Ok(())
}

/// The end of the `implicit_mdot_loop` set-up before `do_struct_burn_mix`,
/// with or without `RSP_flag` (`star/private/evolve.f90:657-672`):
/// `other_pressure` under `use_other_pressure` and `set_vars_if_needed`,
/// `check_for_extra_heat` and `set_vars_if_needed`, then `set_cz_bdy_mass`
/// unless the step has new boundary info.
///
/// # Errors
/// Returns the [`StarError`] of `other_pressure`, `check_for_extra_heat` or
/// `set_vars`.
pub(crate) fn other_pressure_and_extra_heat(
    model: &mut StarModel,
    dt: f64,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    if model.controls.use_other_pressure {
        extras.other_pressure(model).map_err(|e| {
            StarError::ConvergenceFailure(format!(
                "other_pressure returned ierr: {e}"
            ))
        })?;
    }
    set_vars_if_needed_here(model)?;
    apply_extra_heat_controls(model, dt, extras)?;
    set_vars_if_needed_here(model)?;
    if !model.aux.mixing.have_new_cz_bdy_info {
        crate::mix::mix_info::set_cz_bdy_mass(model);
    }
    Ok(())
}

/// Evaluates end-of-step total-energy integrals and updates
/// `error_in_energy_conservation` and `cumulative_energy_error` for both
/// `dedt` and `eps_grav` energy formulations (`okay_energy_conservation` in
/// `star/private/evolve.f90:1101-1373`).
///
/// Computes the global total-energy balance:
/// $$\Delta E_{\mathrm{err}} = E_{\mathrm{end}} - \left(E_{\mathrm{old}} + S_{\mathrm{phase1}} + S_{\mathrm{phase2}}\right)$$
/// across Phase 1 operator-split updates (`adjust_mass`, `conv_premix`,
/// `phase_separation`, `element_diffusion`, `op_split_burn`) and Phase 2
/// solver sources, sinks, radiation, and surface/center mechanical work.
///
/// # Errors
/// The `ierr` of `calc_Ptot_ad_tw` in the surface work
/// ([`crate::hydro::energy::eval_surface_and_center_work`]).
pub fn update_step_energy_conservation(
    model: &mut StarModel,
    dt: f64,
) -> Result<(), StarError> {
    if model.controls.rsp_flag {
        return Ok(());
    }
    let (e_int, e_grav, e_kin, e_rot, e_turb, e_end) =
        eval_total_energy_integrals(model);
    finish_energy_conservation_with_totals(
        model, dt, e_int, e_grav, e_kin, e_rot, e_turb, e_end, None,
    )
}

/// Evaluates `RSP` end-of-step total-energy conservation accounting matching
/// `okay_energy_conservation` (`star/private/evolve.f90:1137-1373`) using the
/// integrated energy components and `total_radiation` already populated by
/// [`crate::rsp::driver::rsp_total_energy_integrals`].
///
/// # Errors
/// As [`update_step_energy_conservation`]; the `RSP` path evaluates no
/// surface work, so it does not fail in practice.
pub fn update_rsp_step_energy_conservation(
    model: &mut StarModel,
    dt: f64,
    e_end: f64,
    total_radiation: f64,
) -> Result<(), StarError> {
    let (e_int, e_grav, e_kin, e_turb) = (
        model.aux.rsp.ethe,
        model.aux.rsp.egrv,
        model.aux.rsp.ekin,
        model.aux.rsp.econ,
    );
    finish_energy_conservation_with_totals(
        model,
        dt,
        e_int,
        e_grav,
        e_kin,
        0.0,
        e_turb,
        e_end,
        Some(total_radiation),
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_energy_conservation_with_totals(
    model: &mut StarModel,
    dt: f64,
    e_int: f64,
    e_grav: f64,
    e_kin: f64,
    e_rot: f64,
    e_turb: f64,
    e_end: f64,
    rsp_total_radiation: Option<f64>,
) -> Result<(), StarError> {
    let nz = model.nz;

    model.aux.total_energy = e_end;
    model.aux.step_hist.total_internal_energy_end = e_int;
    model.aux.step_hist.total_gravitational_energy_end = e_grav;
    model.aux.step_hist.total_radial_kinetic_energy_end = e_kin;
    model.aux.step_hist.total_rotational_kinetic_energy_end = e_rot;
    model.aux.step_hist.total_turbulent_energy_end = e_turb;
    model.aux.step_hist.total_energy_end = e_end;

    // `dot_product(s% dm(1:nz), v(1:nz))` (`star/private/evolve.f90:1172-1268`).
    let dot_dm = |vals: &[f64]| -> f64 {
        let mut s = 0.0_f64;
        for k in 0..nz {
            s += model.dm[k] * vals[k];
        }
        s
    };

    // `evolve.f90:1173-1174`
    let mut virial = 0.0_f64;
    for k in 0..nz {
        virial += model.dm[k] * model.peos[k] / model.rho[k];
    }
    let virial_thm_p_avg = 3.0 * virial;

    // `evolve.f90:1176-1181`: zeroed with `u_flag` only when nonzero.
    let mut total_eps_grav = {
        let mut s = 0.0_f64;
        for k in 0..nz {
            s += model.dm[k] * model.eps_grav_ad[k].val;
        }
        dt * s
    };
    if model.controls.u_flag && total_eps_grav != 0.0 {
        total_eps_grav = 0.0;
    }

    // `evolve.f90:1220-1235`
    let using_op_split_burn = model.controls.op_split_burn;
    let total_nuclear_heating = if model.controls.eps_nuc_factor == 0.0
        || model.controls.nonlocal_nico_decay_heat
    {
        0.0
    } else if using_op_split_burn {
        let mut sum = 0.0_f64;
        for k in 0..nz {
            // `T_start(k) = T(k) = exp(lnT(k))` from the same `lnT`
            // (`star/private/hydro_vars.f90:724-726`).
            let t_start_k = spyres_math::exp(model.ln_t_start[k]);
            if t_start_k >= model.controls.op_split_burn_min_t {
                sum += dt * model.dm[k] * model.aux.burn_avg_epsnuc[k];
            } else {
                sum += dt * model.dm[k] * model.eps_nuc[k];
            }
        }
        sum
    } else {
        dt * dot_dm(&model.eps_nuc)
    };

    // `evolve.f90:1237-1245`
    let (total_non_nuc_neu_cooling, total_irradiation_heating) =
        if model.controls.rsp_flag {
            (0.0, 0.0)
        } else {
            let mut neu_sum = 0.0_f64;
            for k in 0..nz {
                neu_sum += (model.non_nuc_neu[k] + model.non_nuc_neu_start[k])
                    * model.dm[k];
            }
            (dt * 0.5 * neu_sum, dt * dot_dm(&model.aux.irradiation_heat))
        };

    // `evolve.f90:1247-1269`
    let total_wd_sedimentation_heating = if model.controls.do_element_diffusion
        && model.controls.diffusion.do_wd_sedimentation_heating
    {
        dt * dot_dm(&model.aux.eps_wd_sedimentation)
    } else {
        0.0
    };

    let total_energy_from_diffusion = if model.controls.do_element_diffusion
        && model.controls.diffusion.do_diffusion_heating
    {
        dt * dot_dm(&model.aux.eps_diffusion)
    } else {
        0.0
    };

    let total_energy_from_pre_mixing = if model.controls.do_conv_premix {
        dt * dot_dm(&model.aux.eps_pre_mix)
    } else {
        0.0
    };

    let total_energy_from_phase_separation =
        if model.controls.do_phase_separation {
            dt * dot_dm(&model.aux.eps_phase_separation)
        } else {
            0.0
        };

    // `evolve.f90:1271-1288`: when `RSP_flag` is true, `do_struct_burn_mix`
    // returns via `do_rsp_step` (`struct_burn_mix.f90:53-62`) without calling
    // `eval1_work` (`hydro_energy.f90:177, 644, 769, 872`), so `evolve.f90:62`
    // keeps `work_outward_at_surface = 0.0` and `work_inward_at_center = 0.0`.
    let phase2_total_energy_from_mdot = dt * dot_dm(&model.eps_mdot);
    let total_extra_heating = dt * dot_dm(&model.aux.extra_heat);
    let (work_surf, work_center) = if model.controls.rsp_flag {
        (0.0, 0.0)
    } else {
        crate::hydro::energy::eval_surface_and_center_work(model)?
    };
    let phase2_work = dt * (work_surf - work_center);

    // `evolve.f90:1278-1288`
    let total_radiation = rsp_total_radiation.unwrap_or_else(|| {
        let l_theta = crate::hydro::energy::eval_l_theta(model, 0);
        let l_start_0 = model.lum_start[0];
        let l_surf = l_theta * model.lum[0] + (1.0 - l_theta) * l_start_0;
        dt * (l_surf - model.l_center)
    });

    // `evolve.f90:1310-1336` (exact upstream term order, without algebraic
    // cancellation of Phase 1 / Phase 2 operator-split terms).
    let phase1_total_energy_from_mdot = model
        .aux
        .step_hist
        .energy_change_from_do_adjust_mass_and_calculate_eps_mdot
        + model.aux.step_hist.mdot_adiabatic_surface;

    let phase1_sources_and_sinks = phase1_total_energy_from_mdot
        + total_energy_from_pre_mixing
        + total_energy_from_phase_separation
        + total_wd_sedimentation_heating
        + total_energy_from_diffusion
        + model.aux.non_epsnuc_energy_change_from_split_burn;

    let phase2_sources_and_sinks = -total_energy_from_pre_mixing
        - total_energy_from_phase_separation
        - total_wd_sedimentation_heating
        - total_energy_from_diffusion
        + phase2_total_energy_from_mdot
        + total_nuclear_heating
        - total_non_nuc_neu_cooling
        + total_irradiation_heating
        + total_extra_heating
        - total_radiation
        - phase2_work;

    let total_energy_sources_and_sinks =
        phase1_sources_and_sinks + phase2_sources_and_sinks;

    // `evolve.f90:1356-1365`
    let error_in_energy_conservation = e_end
        - (model.aux.step_hist.total_energy_old
            + total_energy_sources_and_sinks);

    model.aux.cumulative_energy_error =
        next_cumulative_energy_error(model, error_in_energy_conservation);
    let sh = &mut model.aux.step_hist;
    sh.work_outward_at_surface = work_surf;
    sh.work_inward_at_center = work_center;
    sh.virial_thm_p_avg = virial_thm_p_avg;
    sh.total_eps_grav = total_eps_grav;
    sh.total_nuclear_heating = total_nuclear_heating;
    sh.total_non_nuc_neu_cooling = total_non_nuc_neu_cooling;
    sh.total_irradiation_heating = total_irradiation_heating;
    sh.total_wd_sedimentation_heating = total_wd_sedimentation_heating;
    sh.total_extra_heating = total_extra_heating;
    sh.total_energy_sources_and_sinks = total_energy_sources_and_sinks;
    sh.error_in_energy_conservation = error_in_energy_conservation;
    // `if (s% model_number == s% energy_conservation_dump_model_number
    // .and. .not. s% doing_relax)`: upstream writes the energy budget to the
    // terminal and stops with `mesa_error` (`star/private/evolve.f90:1380-1594`).
    // The terminal lines are not reproduced.
    if i64::try_from(model.model_number).is_ok_and(|n| {
        n == model.controls.misc.energy_conservation_dump_model_number
    }) && !model.aux.doing_relax
    {
        return Err(StarError::InvalidInput(format!(
            "mesa_error: okay_energy_conservation: \
             energy_conservation_dump_model_number = {} reached \
             (star/private/evolve.f90:1380-1543)",
            model.model_number
        )));
    }
    Ok(())
}

/// Evaluates enclosed nuclear luminosity by reaction category (`erg/s`) from
/// center outward (`set_luminosity_by_category` in `star/private/star_utils.f90:4112-4132`).
#[must_use]
pub fn eval_lum_by_category_erg_s(
    model: &StarModel,
) -> Vec<[f64; spyres_chem::NUM_CATEGORIES]> {
    let nz = model.nz;
    let mut out = vec![[0.0_f64; spyres_chem::NUM_CATEGORIES]; nz];
    let mut running = [0.0_f64; spyres_chem::NUM_CATEGORIES];
    for k in (0..nz).rev() {
        let dm_k = model.dm[k];
        for (c, &val) in model.aux.eps_nuc_categories[k].iter().enumerate() {
            running[c] += dm_k * val;
            // `is_bad(L_burn_by_category(j))` stops the run only with
            // `stop_for_bad_nums` (`star/private/star_utils.f90:4125-4128`).
            assert!(
                running[c].is_finite() || !model.controls.stop_for_bad_nums,
                "mesa_error: set_luminosity_by_category category {} at k = {} \
                 (star/private/star_utils.f90:4127)",
                c + 1,
                k + 1
            );
        }
        out[k] = running;
    }
    out
}

/// Snapshots start-of-step `lum_by_category_start` (`set_start_of_step_info`
/// in `star/private/evolve.f90:1748-1808`). `ye_start`, `eps_nuc_start` and
/// `mu_start` are written only by `save_start_values` inside
/// `do_struct_burn_mix` (`star/private/struct_burn_mix.f90:163, 309-311,
/// 323`).
pub fn snapshot_step_start_extras(model: &mut StarModel) {
    model.lum_by_category_start = eval_lum_by_category_erg_s(model);
}

/// Snapshots inner-boundary and elapsed-time `*_old` scalars (`new_generation`
/// in `star/private/evolve_support.f90:82-90`).
pub fn snapshot_step_old_extras(model: &mut StarModel) {
    // `s% time_old = s% time` (`star/private/evolve_support.f90:82`).
    model.time_old_sec = model.time_sec;
    model.m_center_old = model.m_center;
    // `star/private/evolve_support.f90:85`.
    model.xmstar_old = model.xmstar;
    model.r_center_old = model.r_center;
    model.l_center_old = model.l_center;
    model.v_center_old = model.v_center;
}

/// `set_vars_if_needed(s, s% dt_next, 'prepare_for_new_step', ierr)` at the
/// end of `prepare_for_new_step`, after the remesh and before
/// `new_generation` (`star/private/evolve.f90:1891`). Upstream sets
/// `need_to_setvars = .true.` at the start of every step
/// (`evolve.f90:319`), so the variables are set here on every first try:
/// in particular `s% rho = exp(lnd)` after `use_xh_to_set_rho_to_dm_div_dV`
/// has reset `lnd` (`star_utils.f90:606-632` stores only `xh`), which is the
/// density `update_radius` reads in `do_adjust_mass`
/// (`adjust_mass.f90:152`). On the first model of a run the remesh is
/// skipped (`evolve.f90:1882`), so nothing else refreshes it.
///
/// `set_vars` runs with `have_new_generation = .false.` (cleared at the
/// start of `do_step_part1`, `evolve.f90:377`), so it skips
/// `set_cz_bdy_mass` (`hydro_vars.f90:81`); `okay_to_set_mlt_vc` is still
/// `.false.` here (`evolve.f90:321`). Its `dt` argument is not used by the
/// variables it sets.
///
/// # Errors
///
/// Returns the [`StarError`] of [`set_hydro_vars`].
pub fn set_vars_for_new_step(model: &mut StarModel) -> Result<(), StarError> {
    if !model.aux.need_to_setvars {
        // `star/private/hydro_vars.f90:54`.
        model.run_counters.num_skipped_setvars += 1;
        return Ok(());
    }
    // `s% okay_to_set_mixing_info = .true.` at the start of the step
    // (`star/private/evolve.f90:320`); nothing clears it before this point.
    model.aux.mixing.okay_to_set_mixing_info = true;
    let prev_have_new_generation = model.aux.mixing.have_new_generation;
    model.aux.mixing.have_new_generation = false;
    let res = crate::hydro::vars::set_vars(model);
    model.aux.mixing.have_new_generation = prev_have_new_generation;
    res?;
    // `set_vars` ends with `need_to_setvars = .false.`
    // (`star/private/hydro_vars.f90:653`).
    model.aux.need_to_setvars = false;
    Ok(())
}

/// `set_vars_if_needed` at the start of `set_start_of_step_info`, on every
/// try (`star/private/evolve.f90:409, 1768-1771`). `new_generation` and
/// `set_current_to_old` have set `need_to_setvars = .true.` just before
/// (`star/private/evolve_support.f90:121, 238`), `have_new_generation` is
/// `.true.` (`evolve.f90:383`) and `okay_to_set_mixing_info` is `.true.`
/// (`evolve.f90:320`).
///
/// # Errors
///
/// Returns the [`StarError`] of [`set_hydro_vars`].
pub fn set_vars_for_new_try(model: &mut StarModel) -> Result<(), StarError> {
    if !model.aux.need_to_setvars {
        // `star/private/hydro_vars.f90:54`.
        model.run_counters.num_skipped_setvars += 1;
        return Ok(());
    }
    model.aux.mixing.okay_to_set_mixing_info = true;
    crate::hydro::vars::set_vars(model)?;
    // `star/private/hydro_vars.f90:653`.
    model.aux.need_to_setvars = false;
    Ok(())
}

/// `set_surf_avg_rotation_info` in `do_report` (`star/private/report.f90:211`):
/// with `rotation_flag` it starts with `set_rotation_info(s, .true., ierr)`
/// (`star/private/hydro_rotation.f90:617`), which refreshes `i_rot`,
/// `omega = j_rot/i_rot`, `fp_rot` and `ft_rot`, then stores the surface
/// averages ([`crate::io::report::set_surf_avg_rotation_info`]). With a tidal
/// deformation hook each call moves `i_rot` and `omega`, since the blend
/// reads the current `omega` (`hydro_rotation.f90:317-336`). `do_report` runs
/// in `finish_load_model` (`star/private/read_model.f90:198`), in
/// [`set_start_of_step_info`] (`star/private/evolve.f90:1774`) and at the
/// end of a converged step (`evolve.f90:720`).
pub(crate) fn do_report_rotation_info(model: &mut StarModel) {
    crate::io::report::set_surf_avg_rotation_info(model);
}

/// The age part of `do_report` (`star/private/report.f90:215-223`):
/// `s% star_age = s% time/secyer`, and `s% star_age = 0` when
/// `s% model_number <= 0`.
///
/// `time` (seconds, `model.time_sec`) is the primary clock and `star_age`
/// (years) is derived from it here and where a step advances the clock
/// (`star/private/evolve.f90:567-568`). A path that changes `time` alone,
/// such as a relax that zeroes it (`star/private/relax.f90:763, 1018`),
/// therefore moves `star_age` at the next `do_report`; a path that writes
/// `star_age` alone does not move `time`. `do_report` runs in
/// `finish_load_model` (`star/private/read_model.f90:198`), in
/// [`set_start_of_step_info`] (`star/private/evolve.f90:1774`) and at the
/// end of a converged step (`evolve.f90:721`).
pub fn do_report_age(model: &mut StarModel) {
    model.star_age = model.time_sec / SECYER;
    if model.model_number == 0 {
        model.star_age = 0.0;
    }
}

/// The two calls of `set_start_of_step_info` in a step
/// (`star/private/evolve.f90:1757-1800`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartOfStepCall {
    /// `set_start_of_step_info(s, 'before do_mesh')` in
    /// `prepare_for_new_step` (`star/private/evolve.f90:1884`), before
    /// `new_generation`, with `have_new_generation = .false.`
    /// (`evolve.f90:377`).
    BeforeDoMesh,
    /// `set_start_of_step_info(s, 'after prepare_for_new_try')` on every try
    /// (`star/private/evolve.f90:409`), after `set_current_to_old`.
    AfterPrepareForNewTry,
}

/// `set_start_of_step_info` (`star/private/evolve.f90:1757-1800`), in
/// upstream order.
///
/// Without RSP: `set_vars_if_needed` (`:1768-1769`), here
/// `set_vars_for_new_step` or `set_vars_for_new_try` for the
/// `have_new_generation` of each call; `edv = 0` (`:1771`);
/// `set_luminosity_by_category` (`:1772`); `total_angular_momentum`
/// (`:1773`), stored for `new_generation` to copy into
/// `total_angular_momentum_old` (`evolve_support.f90:93`); and `do_report`
/// (`:1774`). `SPYRES` evaluates the report values on demand from the
/// model arrays (`report_utils`, `eval_lum_by_category_erg_s`), so the only
/// parts of `do_report` run here are the ones that change model state: with
/// rotation on, `set_surf_avg_rotation_info` (`report.f90:211`) runs
/// `set_rotation_info(s, .true.)` (`hydro_rotation.f90:617`), refreshing
/// `i_rot`, `omega`, `fp_rot` and `ft_rot` (`do_report_rotation_info`,
/// issue #782); then `star_age` is derived from `time`
/// (`report.f90:215-223`, `do_report_age`); and `set_phot_info` sets
/// `s% Teff` (`report.f90:327`, [`crate::io::report::set_phot_info`]).
/// `do_report` does not set the `power_*` values
/// that `new_generation` copies (`evolve_support.f90:94-98`): those come
/// from `set_power_info` at the end of the previous step (`evolve.f90:715`,
/// `report.f90:54-136`).
///
/// Then `starting_T_center` and `prev_Ledd = eval_Ledd` (`:1784, 1787`).
/// `surf_r_equatorial`, `surf_csound` and `surf_rho` (`:1779-1786`) have
/// no counterpart: nothing in MESA 26.4.1 reads them.
///
/// Last, without RSP, `set_gradT_excess_alpha` (`:1790-1793`), on every
/// call: before `do_mesh` and on every try, before `set_mdot` (`:409,
/// 427`). Each try computes it from the step's `gradT_excess_alpha_old`.
///
/// # Errors
///
/// Returns the [`StarError`] of the `set_vars` call.
pub fn set_start_of_step_info(
    model: &mut StarModel,
    call: StartOfStepCall,
) -> Result<(), StarError> {
    if !model.controls.rsp_flag {
        match call {
            StartOfStepCall::BeforeDoMesh => set_vars_for_new_step(model)?,
            StartOfStepCall::AfterPrepareForNewTry => {
                set_vars_for_new_try(model)?;
            }
        }
        // `s% edv(1:s% species, 1:s% nz) = 0` (`evolve.f90:1771`).
        model.aux.edv.fill(0.0);
        // `evolve.f90:1773`.
        model.aux.step_hist.total_angular_momentum =
            Some(crate::hydro::rotation::total_angular_momentum(model));
        // `do_report` (`evolve.f90:1774`).
        do_report_rotation_info(model);
        do_report_age(model);
        crate::io::report::do_report_summaries(model)?;
        // `call set_phot_info(s)` (`report.f90:327`) sets `s% Teff`, which
        // `set_mdot` reads next (`evolve.f90:427`).
        crate::io::report::set_phot_info(model);
        // `get_core_info` (`star/private/report.f90:906`).
        crate::state::core_boundaries::store_report_core_info(model);
    }
    // `s% starting_T_center = s% T(nz)` (`evolve.f90:1784`): with `nz = 0`
    // MESA reads `T(0)`, outside the array (#1672).
    if model.nz == 0 {
        return Err(StarError::InvalidInput(String::from(
            "set_start_of_step_info: nz = 0 reads T(0) out of bounds \
             (star/private/evolve.f90:1784; #1672)",
        )));
    }
    model.aux.step_hist.starting_t_center = Some(model.t[model.nz - 1]);
    // `s% prev_Ledd = eval_Ledd(s,ierr)` (`evolve.f90:1787-1788`):
    // `eval_Ledd` returns its initial `0d0` with `ierr = -1` when
    // `get_dtau1` is bad (`star_utils.f90:1779-1782, 855-858`), and
    // `failed('eval_Ledd ierr')` sets `nonzero_ierr`.
    if model.cgrav[0] > 0.0 {
        let dtau1 = model.dm[0] * model.opacity[0]
            / (spyres_const::FOUR_PI * model.rmid[0] * model.rmid[0]);
        if is_bad(dtau1) {
            model.aux.step_hist.prev_ledd = Some(0.0);
            model.aux.step_hist.result_reason =
                crate::state::aux_hooks::ResultReason::NonzeroIerr;
            return Err(StarError::MicrophysicsError(format!(
                "set_start_of_step_info: eval_Ledd ierr (bad dtau1 {dtau1}) \
                 (star/private/evolve.f90:1787-1788)"
            )));
        }
    }
    model.aux.step_hist.prev_ledd =
        Some(crate::io::report::eval_ledd_erg_s(model));
    if !model.controls.rsp_flag {
        // `evolve.f90:1790-1793`.
        crate::mix::mix_info::set_gradt_excess_alpha(model)?;
    }
    Ok(())
}

/// Executes pre-step adaptive remeshing (`set_start_of_step_info(s,
/// 'before do_mesh')` and `do_mesh` in
/// `star/private/evolve.f90:1882-1889, 1961-1989`), returning
/// `(num_splits, num_merges, pre_remesh_snapshot)`.
///
/// # Errors
/// Returns [`StarError`] if microphysics or mesh adjustment fails.
pub fn remesh_star_before_step(
    model: &mut StarModel,
    dt_prev: f64,
) -> Result<(usize, usize, Option<PrimaryStateBuffer>), StarError> {
    // `start_time` / `update_time(..., s% time_remesh)` (`star/private/evolve.f90:1974, 1984`).
    let timing_start = model.aux.timing.start_time();
    let timed = remesh_star_before_step_timed_body(model, dt_prev);
    model.aux.timing.update_time(
        timing_start,
        crate::state::timing::TimeBucket::Remesh,
    );
    timed
}

/// The body of [`remesh_star_before_step`], between its timers.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn remesh_star_before_step_timed_body(
    model: &mut StarModel,
    dt_prev: f64,
) -> Result<(usize, usize, Option<PrimaryStateBuffer>), StarError> {
    let mw = &model.controls.mix_wind;
    // `restore_mesh_on_retry .and. model_number_for_last_retry >
    // model_number - num_steps_to_hold_mesh_after_retry`
    // (`star/private/evolve.f90:1971-1972`): with no retry yet the value is
    // `0`, so the first `num_steps_to_hold_mesh_after_retry` models hold
    // the mesh too.
    let hold_after_retry = mw.restore_mesh_on_retry
        && model.aux.step_hist.model_number_for_last_retry
            > model.model_number as i64
                - mw.num_steps_to_hold_mesh_after_retry as i64;
    // `remesh` itself returns when `s% dt < s% remesh_dt_limit`, after
    // zeroing its conservation diagnostics (`star/private/adjust_mesh.f90:
    // 78-102`, in `do_adjust_mesh_with`); `remesh_split_merge` has no such
    // check (#778), so `do_mesh` applies none.
    let _ = dt_prev;
    let allow_first =
        model.controls.rsp_flag || !model.doing_first_model_of_run;
    let use_split_merge_amr = mw.use_split_merge_amr;
    if !(model.controls.okay_to_remesh && allow_first) {
        return Ok((0, 0, None));
    }
    // `set_start_of_step_info(s, 'before do_mesh')`, called before `do_mesh`
    // checks its own conditions (`star/private/evolve.f90:1882-1885`). Two
    // of its values outlive the remesh: `new_generation` stores its
    // `total_angular_momentum` (`evolve.f90:1773`), on the mesh before
    // `do_mesh`, as `total_angular_momentum_old`
    // (`evolve_support.f90:93`), and its `set_gradT_excess_alpha`
    // (`evolve.f90:1790-1793`), which smooths against the
    // `gradT_excess_alpha_old` of the previous `new_generation`, as
    // `gradT_excess_alpha_old` (`evolve_support.f90:104`). The try's
    // `set_start_of_step_info` (`evolve.f90:409`) sets `edv`,
    // `starting_T_center` and `prev_Ledd` again before they are read.
    // A failure there is `failed('set_start_of_step_info ierr')` of
    // `prepare_for_new_step` (`evolve.f90:1885`).
    if let Err(e) = set_start_of_step_info(model, StartOfStepCall::BeforeDoMesh)
    {
        return Err(prepare_for_new_step_failed(
            model,
            "set_start_of_step_info ierr",
            e,
        ));
    }
    // `do_mesh` returns without remeshing while the mesh is held after a
    // retry, and otherwise sets `need_to_setvars = .true.` before remeshing
    // (`evolve.f90:1971-1973`).
    if hold_after_retry {
        return Ok((0, 0, None));
    }
    model.aux.need_to_setvars = true;
    if !model.controls.rsp_flag || use_split_merge_amr {
        let snap = PrimaryStateBuffer::from_model(model);
        let mesh_cfg = MeshFunctionConfig::from_controls(&model.controls);
        // `do_mesh` remeshes (`evolve.f90:1975-1983`); the variables are set
        // afterwards by `set_vars_if_needed` (`evolve.f90:1891`,
        // `set_vars_for_new_step`), and the old and start values are stored
        // later in the step.
        let (ns, nm) = match do_adjust_mesh_for_step(model, &mesh_cfg) {
            Ok(counts) => counts,
            Err(e) => return Err(do_mesh_failure(model, e)),
        };
        // With `restore_mesh_on_retry`, every retry of the step restores the
        // model stored before `do_mesh` (`prev_mesh_*`,
        // `star/private/evolve.f90:1859-1869, 2191-2208`), also when the
        // remesh changed the mesh without a split or merge.
        let keep = ns + nm > 0
            || (model.controls.mix_wind.restore_mesh_on_retry
                && !model.controls.rsp_flag);
        let pre_snap = keep.then_some(snap);
        Ok((ns, nm, pre_snap))
    } else {
        Ok((0, 0, None))
    }
}

/// `failed(str)` of `prepare_for_new_step` (`star/private/evolve.f90:
/// 1946-1956`): the step ends with `terminate`, `result_reason =
/// nonzero_ierr` and no termination code, not with a retry. Errors that
/// stop the run upstream are returned unchanged.
pub(crate) fn prepare_for_new_step_failed(
    model: &mut StarModel,
    what: &str,
    err: StarError,
) -> StarError {
    if !err.is_retriable() {
        return err;
    }
    model.aux.step_hist.result_reason =
        crate::state::aux_hooks::ResultReason::NonzeroIerr;
    // `if (s% report_ierr) write(*, *) 'prepare_for_new_step: ' // trim(str)`
    // (`:1954`).
    if model.controls.output.report_ierr {
        eprintln!("prepare_for_new_step: {what}: {err}");
    }
    StarError::Terminated {
        model_number: model.model_number,
        reason: String::new(),
    }
}

/// The `do_mesh` result of a failed remesh (`star/private/evolve.f90:
/// 1975-1983`), with `result_reason = adjust_mesh_failed`.
///
/// `remesh` returns `retry` only when `clean_up_fractions` fails
/// (`star/private/adjust_mesh.f90:109-116`); every other failure of
/// `remesh` (`:181-418`) or `remesh_split_merge`
/// (`adjust_mesh_split_merge.f90:56-75`) sets `t_adjust_mesh_failed` and
/// returns `terminate`, which `prepare_for_new_step` passes up
/// (`evolve.f90:1886-1887`). So a retriable error other than the
/// `clean_up_fractions` one becomes a termination with that code. Errors
/// that stop the run upstream (`mesa_error`, `stop_for_bad_nums`, explicit
/// undefined-behaviour errors) are returned unchanged.
pub(crate) fn do_mesh_failure(
    model: &mut StarModel,
    err: StarError,
) -> StarError {
    model.aux.step_hist.result_reason =
        crate::state::aux_hooks::ResultReason::AdjustMeshFailed;
    match err {
        StarError::MicrophysicsError(ref msg)
            if msg.starts_with(
                crate::mesh::remap::CLEAN_UP_FRACTIONS_REMESH_FAILED,
            ) =>
        {
            err
        }
        e if e.is_retriable() => StarError::Terminated {
            model_number: model.model_number,
            reason: format!("adjust_mesh_failed: {e}"),
        },
        e => e,
    }
}

/// Relaxes a rotating stellar model to a uniform angular velocity
/// `target_omega` ($\mathrm{rad\,s^{-1}}$) over `num_steps` relax steps:
/// `star_relax_uniform_omega` with `relax_to_new_omega`
/// (`do_relax_uniform_omega`, `star/private/relax.f90:1234-1391`), run on
/// `do_internal_evolve` without case extras.
///
/// # Errors
/// Returns [`StarError`] if `num_steps == 0` or a relax step fails.
pub fn relax_uniform_omega(
    model: &mut StarModel,
    target_omega: f64,
    num_steps: usize,
    max_yrs_dt: f64,
) -> Result<(), StarError> {
    crate::init::relax_driver::do_relax_uniform_omega(
        model,
        crate::init::relax_driver::RelaxOmegaKind::NewOmega,
        target_omega,
        isize::try_from(num_steps).unwrap_or(isize::MAX),
        max_yrs_dt,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
}
