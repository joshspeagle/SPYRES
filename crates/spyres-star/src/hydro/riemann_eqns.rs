// SPDX-License-Identifier: GPL-3.0-or-later
//! Cell-centered Lagrangian momentum conservation (`do1_dudt_eqn` and
//! `do_surf_Riemann_dudt_eqn`) and conservative HLLC mechanical work /
//! total-energy rate assembly (`eval1_work_u_flag_ad` and
//! `eval_u_flag_total_energy_rates_ad`) for `u_flag` hydrodynamics
//! (`star/private/hydro_riemann.f90:72-290` and
//! `star/private/hydro_energy.f90:582-847`).

use spyres_const::FOUR_PI;
use spyres_math::{f_add_mesa, f_div_mesa, f_max_mesa, f_mul_mesa};
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::hydro::eqns::HenyeySystem;
use crate::hydro::momentum::{eval_p_theta, get_area_info_opt_time_center};
use crate::hydro::riemann_ad::calc_ptot_cell_ad;
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1, I_V_00, I_V_M1, I_V_P1};

/// Evaluates the cell-centered Lagrangian momentum residual `do1_dudt_eqn`
/// (`star/private/hydro_riemann.f90:72-290`) for zone `k`: the outward
/// flux of cell `k == 0` uses `P_surf_ad` (`p_surf_opt`, or `0` when `None`,
/// as `do1_Riemann_momentum_eqn` passes, `:61-69`), and of every other cell
/// `P_face_ad(k)` (`setup_momentum_flux`, `:197-208`).
///
/// The `v_drag` block (`:139-158`) is inactive: `v_drag_factor` defaults to
/// `0` and is an unimplemented control that stops the run when an inlist
/// sets it (#147), so `drag_factor = 0`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `use_other_momentum`,
/// `use_other_momentum_implicit`, or `use_mass_corrections` is active
/// (`hydro_riemann.f90:100-105`), or if start-of-step/Riemann face arrays are
/// shorter than `nz`. Returns [`StarError::MicrophysicsError`] if the computed
/// residual is non-finite (`hydro_riemann.f90:174-176`).
pub fn try_do1_riemann_momentum_eqn(
    model: &StarModel,
    k: usize,
    p_surf_opt: Option<StarAdOrder1>,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if model.controls.use_other_momentum {
        return Err(StarError::InvalidInput(String::from(
            "Riemann dudt does not support use_other_momentum (star/private/hydro_riemann.f90:100-101)",
        )));
    }
    if model.controls.use_other_momentum_implicit {
        return Err(StarError::InvalidInput(String::from(
            "Riemann dudt does not support use_other_momentum_implicit (star/private/hydro_riemann.f90:102-103)",
        )));
    }
    if model.controls.use_mass_corrections {
        return Err(StarError::InvalidInput(String::from(
            "Riemann dudt does not support use_mass_corrections (star/private/hydro_riemann.f90:104-105)",
        )));
    }
    let nz = model.nz;
    if model.u_start.len() < nz
        || model.energy_start.len() < nz
        || model.aux.csound_start.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "try_do1_riemann_momentum_eqn: u_start, energy_start, and csound_start must cover nz zones",
        )));
    }
    if (k > 0 || k + 1 < nz) && model.aux.p_face_ad.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "try_do1_riemann_momentum_eqn: p_face_ad must cover nz zones",
        )));
    }
    let dt = model.dt;

    let (area_00, inv_r2_00) = get_area_info_opt_time_center(model, k);
    let (area_p1, inv_r2_p1) = if k + 1 < nz {
        let (a_p1, ir2_p1) = get_area_info_opt_time_center(model, k + 1);
        (a_p1.shift_p1(), ir2_p1.shift_p1())
    } else {
        (StarAdOrder1::ZERO, StarAdOrder1::ZERO)
    };

    let p_out = if k == 0 {
        p_surf_opt.unwrap_or(StarAdOrder1::ZERO)
    } else {
        model.aux.p_face_ad[k]
    };
    let flux_out = p_out * area_00;
    let flux_in = if k + 1 < nz {
        let p_in = model.aux.p_face_ad[k + 1].shift_p1();
        p_in * area_p1
    } else {
        StarAdOrder1::ZERO
    };

    let p_cell = calc_ptot_cell_ad(model, k, false, false)?;
    let geometry_source = if k + 1 == nz {
        p_cell * area_00
    } else {
        p_cell * (area_00 - area_p1)
    };

    let rot_grav = model.controls.rotation_flag
        && model.controls.use_gravity_rotation_correction;
    let dm_half = 0.5 * model.dm[k];
    // `setup_gravity_source` (`hydro_riemann.f90:235-249`): uses `s% m(k)` and
    // `s% m(k+1)` (`gsL = 0` at `k == nz`).
    let (gs_r, gs_l) = if rot_grav {
        // `get_G`: `G = cgrav*fp_rot(k)` with `fp_rot` an
        // `auto_diff_real_star_order1`, carrying its `lnR_00` partial (tidal
        // blend) and, with `w_div_wc_flag`, its `i_w_div_wc_00` partial; and
        // `Gp1 = shift_p1(Gp1)` (`hydro_riemann.f90:241-247, 305-314`).
        let fp_00 = crate::hydro::rotation::wrap_fp_rot_00(model, k);
        let gs_r = inv_r2_00 * (-model.cgrav[k] * fp_00 * model.m[k] * dm_half);
        let gs_l = if k + 1 < nz {
            let fp_p1 =
                crate::hydro::rotation::wrap_fp_rot_00(model, k + 1).shift_p1();
            inv_r2_p1 * (-model.cgrav[k + 1] * fp_p1 * model.m[k + 1] * dm_half)
        } else {
            StarAdOrder1::ZERO
        };
        (gs_r, gs_l)
    } else {
        let fp_00 = 1.0;
        let gs_r = inv_r2_00 * (-model.cgrav[k] * fp_00 * model.m[k] * dm_half);
        let gs_l = if k + 1 < nz {
            let fp_p1 = 1.0;
            inv_r2_p1 * (-model.cgrav[k + 1] * fp_p1 * model.m[k + 1] * dm_half)
        } else {
            StarAdOrder1::ZERO
        };
        (gs_r, gs_l)
    };
    let gravity_source = gs_l + gs_r;

    let diffusion_source = rti_diffusion_source(model, k);

    let dm_k = model.dm[k];
    let mut sum_ad = flux_in - flux_out
        + geometry_source
        + gravity_source
        + diffusion_source;
    // Turbulent eddy viscous force `Uq*dm` for TDC
    // (`star/private/hydro_riemann.f90:127-136`).
    if model.controls.mlt_option == spyres_turb::MltOption::Tdc
        && model.controls.tdc_alpha_m > 0.0
    {
        sum_ad =
            sum_ad + crate::hydro::tdc_hydro::compute_tdc_uq_dm_cell(model, k)?;
    }
    let mut dudt_expected = sum_ad / dm_k;

    // Drag (`star/private/hydro_riemann.f90:139-157`): `s% u(k)` and
    // `s% r(k)` are plain reals, so the term changes the value only.
    let misc = &model.controls.misc;
    let mut drag_factor = misc.v_drag_factor;
    let v_drag = misc.v_drag;
    let drag_fraction = if model.q[k] < misc.q_for_v_drag_full_off {
        0.0
    } else if model.q[k] > misc.q_for_v_drag_full_on {
        1.0
    } else {
        (model.q[k] - misc.q_for_v_drag_full_off)
            / (misc.q_for_v_drag_full_on - misc.q_for_v_drag_full_off)
    };
    drag_factor *= drag_fraction;
    if drag_factor > 0.0 {
        let u_k = model.u[k];
        if u_k > v_drag {
            dudt_expected = dudt_expected
                - drag_factor * spyres_math::pow2(u_k - v_drag) / model.r[k];
        } else if u_k < -v_drag {
            dudt_expected = dudt_expected
                + drag_factor * spyres_math::pow2(u_k + v_drag) / model.r[k];
        }
    }

    let u_start_k = model.u_start[k];
    // `dudt_actual_ad%val = s% dxh_u(k)/dt`,
    // `dudt_actual_ad%d1Array(i_v_00) = 1d0/dt` (`hydro_riemann.f90:166-168`):
    // the accumulated solver correction, not `u - u_start`, which rounds
    // differently once `u` has been corrected.
    let mut dudt_actual = StarAdOrder1::ZERO;
    // Indexed directly, as `dxh_v` is (`hydro_momentum.rs`): the solver sizes
    // `dxh_u` to `nz` at entry and `unpack_xh` after a remesh, so a short
    // vector is a caller error, not a value to default.
    dudt_actual.val = model.aux.dxh_u[k] / dt;
    dudt_actual.d1[I_V_00] = 1.0 / dt;

    let e_start_k = model.energy_start[k];
    let ie_plus_ke = f_add_mesa(
        e_start_k,
        f_mul_mesa(f_mul_mesa(0.5, u_start_k), u_start_k),
    );
    let cs_start_k = model.aux.csound_start[k];
    let mut scal = f_div_mesa(
        f_mul_mesa(dt, f_max_mesa(u_start_k.abs(), cs_start_k)),
        ie_plus_ke,
    );
    if k == 0 {
        scal = f_mul_mesa(scal, 1.0e-2);
    }

    let resid = (dudt_expected - dudt_actual) * scal;
    let i_equ = model.layout.i_dv_dt;
    sys.equ[k * sys.nvar + i_equ] = resid.val;
    if is_bad(resid.val) {
        return Err(StarError::MicrophysicsError(format!(
            "do1_dudt_eqn: bad residual ({}) at zone {k} (star/private/hydro_riemann.f90:174-176)",
            resid.val
        )));
    }
    sys.save_eqn_residual(&model.layout, k, i_equ, &resid);
    Ok(())
}

/// `do1_Riemann_momentum_eqn` (`star/private/hydro_riemann.f90:61-69`):
/// `do1_dudt_eqn` for cell `k` with `P_surf_ad = 0`.
///
/// # Errors
/// As [`try_do1_riemann_momentum_eqn`].
pub fn do1_riemann_momentum_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    try_do1_riemann_momentum_eqn(model, k, None, sys)
}

/// `do_surf_Riemann_dudt_eqn` (`star/private/hydro_riemann.f90:52-58`):
/// `do1_dudt_eqn` for the surface cell with the boundary pressure `P_surf_ad`.
///
/// # Errors
/// As [`try_do1_riemann_momentum_eqn`].
pub fn do_surf_riemann_dudt_eqn(
    model: &StarModel,
    p_surf: StarAdOrder1,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    try_do1_riemann_momentum_eqn(model, 0, Some(p_surf), sys)
}

/// Evaluates face mechanical power $W_f = A_f u_f P_{\mathrm{face},f}$ in
/// $\mathrm{erg\,s^{-1}}$ for the `u_flag` (Riemann) form, the `u_flag`
/// branch of `eval1_work` (`star/private/hydro_energy.f90:614-787`).
#[must_use]
pub fn eval1_work_u_flag_ad(model: &StarModel, f_idx: usize) -> StarAdOrder1 {
    if f_idx >= model.nz {
        let p_in = model.peos_start[model.nz - 1];
        // `star/private/hydro_energy.f90:643`:
        // `pi4*pow2(s% r_center)*s% Peos_start(nz)*s% v_center`.
        return StarAdOrder1::constant(
            FOUR_PI * spyres_math::pow2(model.r_center) * p_in * model.v_center,
        );
    }
    let using_v_tc = model.controls.using_velocity_time_centering;
    let (area_f, _) = get_area_info_opt_time_center(model, f_idx);

    let uf_ad = model.aux.u_face_ad[f_idx];
    let u_face_tc = if using_v_tc {
        let uf_s = model.aux.u_face_start[f_idx];
        (uf_ad + uf_s) * 0.5
    } else {
        uf_ad
    };

    let p_theta = if using_v_tc {
        eval_p_theta(model, f_idx)
    } else {
        1.0
    };
    let pf_ad = model.aux.p_face_ad[f_idx];
    let pf_s = model.aux.p_face_start[f_idx];
    let p_face_tc = pf_ad * p_theta + pf_s * (1.0 - p_theta);

    area_f * u_face_tc * p_face_tc
}

/// Evaluates the conservative total-energy rate sum
/// $dW/dm + de_K/dt + de_{\mathrm{pot}}/dt + de/dt$ for `u_flag` cell `k`
/// (`eval_dwork`, `get_dke_dt_dpe_dt`, and `setup_de_dt_and_friends` in
/// `star/private/hydro_energy.f90:582-847` and `star_utils.f90:2210-2383`).
///
/// # Errors
/// As [`crate::hydro::cell_energy::get_dke_dt_dpe_dt`].
pub fn eval_u_flag_total_energy_rates_ad(
    model: &StarModel,
    k: usize,
    dt: f64,
) -> Result<StarAdOrder1, StarError> {
    let de_dt = (model.ln_e_ad[k].exp() - model.energy_start[k]) / dt;
    let dke_dt = crate::hydro::work::eval_dke_dt_ad(model, k, dt)?;
    let dpe_dt = crate::hydro::work::eval_cell_dpe_dt_ad(model, k, dt)?;

    let work_00 = eval1_work_u_flag_ad(model, k);
    let work_p1 = if k + 1 < model.nz {
        eval1_work_u_flag_ad(model, k + 1).shift_p1()
    } else {
        eval1_work_u_flag_ad(model, model.nz)
    };
    let dwork_dm = (work_00 - work_p1) / model.dm[k];

    Ok(dwork_dm + dke_dt + dpe_dt + de_dt)
}

/// `setup_diffusion_source` (`star/private/hydro_riemann.f90:254-282`): the
/// RTI momentum diffusion source of cell `k`.
fn rti_diffusion_source(model: &StarModel, k: usize) -> StarAdOrder1 {
    let nz = model.nz;
    let u_00 = StarAdOrder1::variable(model.u[k], I_V_00);
    if model.controls.rti_flag && model.controls.dudt_rti_diffusion_factor > 0.0
    {
        let fac = model.controls.dudt_rti_diffusion_factor;
        let (sigp1, u_p1) = if k + 1 < nz {
            (
                fac * model.aux.sig_rti[k + 1],
                StarAdOrder1::variable(model.u[k + 1], I_V_P1),
            )
        } else {
            (0.0, StarAdOrder1::ZERO)
        };
        let (sig00, u_m1) = if k > 0 {
            (
                fac * model.aux.sig_rti[k],
                StarAdOrder1::variable(model.u[k - 1], I_V_M1),
            )
        } else {
            (0.0, StarAdOrder1::ZERO)
        };
        // `diffusion_source_ad = sig00*(u_m1 - u_00) - sigp1*(u_00 - u_p1)`.
        sig00 * (u_m1 - u_00) - sigp1 * (u_00 - u_p1)
    } else {
        StarAdOrder1::ZERO
    }
}

/// `s% dudt_RTI(k) = diffusion_source_ad%val/dm`, with `dm = s% dm(k)`
/// (`star/private/hydro_riemann.f90:283`), stored by the assembly loop.
#[must_use]
pub(crate) fn rti_dudt(model: &StarModel, k: usize) -> f64 {
    rti_diffusion_source(model, k).val / model.dm[k]
}
