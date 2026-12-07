// SPDX-License-Identifier: GPL-3.0-or-later
//! Face-centered hydrostatic/hydrodynamic momentum equation (`do1_momentum_eqn`)
//! and kinematic radius-velocity equation (`do1_radius_eqn`) with 3-cell
//! stencil [`StarAdOrder1`] automatic differentiation
//! (`star/private/hydro_momentum.f90`).
//!
//! Implements full line-by-line fidelity with upstream `hydro_momentum.f90`:
//! - **Rotational gravity correction (`expected_HSE_grav_term`,
//!   `hydro_momentum.f90:354-358`)**: Multiplies $g_{\mathrm{HSE},k} = -G_k m_{\mathrm{grav},k}/r_k^2$
//!   by $f_{P,\mathrm{rot},k}$ when `rotation_flag && use_gravity_rotation_correction`.
//! - **Baryonic mass correction (`hydro_momentum.f90:187-199`)**: Scales face
//!   control-volume mass $\Delta m_{\mathrm{face},k}$ by `mass_correction` when
//!   `use_mass_corrections` is active (`0.5 * dm[0] * mc[0]` at $k = 0$).
//! - **Non-HSE hydrodynamic terms (`expected_non_HSE_term`,
//!   `hydro_momentum.f90:374-461`)**:
//!   - `extra_grav[k]` extra face gravitational acceleration when
//!     `use_other_momentum || use_other_momentum_implicit`,
//!   - Lagrangian acceleration $-\mathrm{dxh\_v}_k/\Delta t$ (or
//!     $-2\,v_k/\Delta t$ below `velocity_logT_lower_bound`),
//!   - Velocity drag $-c_{\mathrm{drag}} v_k / \Delta t$ for $q_k > q_{\mathrm{drag,min}}$,
//!   - Turbulent viscosity $U_{q,k}$ (`uq_ad[k]`),
//!   - Artificial viscosity gradient $-(A_k / \Delta m_{\mathrm{face},k})(P_{\mathrm{vsc},k-1} - P_{\mathrm{vsc},k})$,
//!   - MLT turbulent pressure difference $-(A_k / \Delta m_{\mathrm{face},k})(P_{\mathrm{turb},k-1} - P_{\mathrm{turb},k})$,
//!   - Rayleigh-Taylor instability (`RTI`) momentum diffusion and source kick
//!     (`setup_RTI_terms`, `hydro_momentum.f90:250-284`).
//! - **Time-centered pressure $\theta_P$ and composition partials
//!   `dln_peos_dxa_for_partials` (`hydro_momentum.f90:312-343`)**.
//! - **Radius equation (`do1_radius_eqn`, `star/private/hydro_momentum.f90:545-601`)** with
//!   `force_zero_v` bounds (`velocity_q_upper_bound`, `velocity_tau_lower_bound`,
//!   `velocity_logt_lower_bound`, `max_dt_yrs_for_velocity_logt_lower_bound`) and
//!   optional velocity time-centering.

use spyres_const::{FOUR_PI, LN10, SECYER};
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::hydro::energy::eval_pvsc_cell_ad;
use crate::hydro::eqns::HenyeySystem;
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_LND_00, I_LNR_00, I_LNT_00, I_V_00, I_V_M1,
    I_V_P1,
};

/// Evaluates the pressure time-centering weight $\theta_P \in [0, 1]$ at cell
/// or face `k` (`hydro_momentum.f90:151-162`).
#[must_use]
#[inline]
pub fn eval_p_theta(model: &StarModel, k: usize) -> f64 {
    let logt = model.ln_t[k] / LN10;
    if model.controls.using_velocity_time_centering
        && model.controls.include_p_in_velocity_time_centering
        && logt
            <= model
                .controls
                .max_logt_for_include_p_and_l_in_velocity_time_centering
    {
        model.controls.p_theta_for_velocity_time_centering
    } else {
        1.0
    }
}

/// Returns `true` when an explicit outer-boundary momentum equation is active
/// at `k = 0` (`use_momentum_outer_bc`, `use_zero_pgas_outer_bc`, or
/// `use_fixed_psurf_outer_bc`).
#[must_use]
#[inline]
pub const fn has_surf_momentum_bc(c: &crate::controls::StarControls) -> bool {
    c.use_momentum_outer_bc
        || c.use_zero_pgas_outer_bc
        || c.use_fixed_psurf_outer_bc
}

/// Evaluates the outer-boundary surface pressure $P_{\mathrm{surf}}$ for
/// momentum outer boundary conditions (`use_zero_pgas_outer_bc`,
/// `use_fixed_psurf_outer_bc`, or `use_momentum_outer_bc`).
#[must_use]
pub fn eval_surf_momentum_bc_pressure_ad(model: &StarModel) -> StarAdOrder1 {
    if model.controls.use_zero_pgas_outer_bc {
        let t_s0 = spyres_math::exp(model.ln_t_start[0]);
        // `P_bc_ad = Radiation_Pressure(s% T_start(1))`
        // (`star/private/hydro_eqns.f90:761`, `eos/public/eos_lib.f90:91`:
        // `crad*T*T*T*T/3d0`).
        StarAdOrder1::constant(
            spyres_const::CRAD * t_s0 * t_s0 * t_s0 * t_s0 / 3.0,
        )
    } else if model.controls.use_fixed_psurf_outer_bc {
        StarAdOrder1::constant(model.controls.fixed_psurf)
    } else {
        // `P_bc_ad` from `get_PT_bc_ad` for `use_momentum_outer_BC`
        // (`star/private/hydro_eqns.f90:788-798`).
        crate::hydro::eqns::get_pt_bc_ad(model).p_bc
    }
}

/// `wrap_Peos_00` (`star/private/auto_diff_support.f90:562-570`): value
/// `Peos(k)` with partials `Peos*chiRho_for_partials` and
/// `Peos*chiT_for_partials` (`star/private/micro.f90:497-498`), which
/// `ln_peos_ad` carries as its `lnd_00` and `lnT_00` partials.
#[must_use]
#[inline]
pub fn wrap_peos_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let p = model.peos[k];
    let lp = &model.ln_peos_ad[k];
    StarAdOrder1::from_dlnd_dlnt_00(p, p * lp.d1[I_LND_00], p * lp.d1[I_LNT_00])
}

/// `wrap_Peos_m1` (`star/private/auto_diff_support.f90:550-560`) for face
/// `k >= 1`: cell `k - 1` in the `m1` slots.
#[must_use]
#[inline]
pub fn wrap_peos_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    let p = model.peos[k - 1];
    let lp = &model.ln_peos_ad[k - 1];
    StarAdOrder1::from_dlnd_dlnt_m1(p, p * lp.d1[I_LND_00], p * lp.d1[I_LNT_00])
}

/// `wrap_r_00` (`star/private/auto_diff_support.f90:923-930`): value `r(k)`
/// with partial `r(k)` on `lnR(k)`.
#[must_use]
#[inline]
pub fn wrap_r_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    let r = model.r[k];
    let mut out = StarAdOrder1::constant(r);
    out.d1[I_LNR_00] = r;
    out
}

/// `get_area_info_opt_time_center` (`star/private/star_utils.f90:3658-3675`):
/// face area and `1/r^2`, optionally time-centered with stored `r_start(k)`.
#[must_use]
pub fn get_area_info_opt_time_center_with_tc(
    model: &StarModel,
    k: usize,
    time_center: bool,
) -> (StarAdOrder1, StarAdOrder1) {
    // `r_00 = wrap_r_00(s, k)` (`star/private/star_utils.f90:3661`),
    // reading stored `s% r(k)` directly (`star/private/auto_diff_support.f90:923-930`).
    let r_00 = wrap_r_00(model, k);
    let r2_00 = r_00.pow2();
    if time_center {
        let r_start = model.aux.r_start[k];
        let area = FOUR_PI * (r2_00 + r_00 * r_start + r_start * r_start) / 3.0;
        let inv_r2 = 1.0 / (r_00 * r_start);
        (area, inv_r2)
    } else {
        let area = FOUR_PI * r2_00;
        let inv_r2 = 1.0 / r2_00;
        (area, inv_r2)
    }
}

/// `get_area_info_opt_time_center` (`star/private/star_utils.f90:3658-3675`):
/// face area and `1/r^2`, time-centered with `r_start(k)` when
/// `using_velocity_time_centering`.
#[must_use]
pub fn get_area_info_opt_time_center(
    model: &StarModel,
    k: usize,
) -> (StarAdOrder1, StarAdOrder1) {
    get_area_info_opt_time_center_with_tc(
        model,
        k,
        model.controls.using_velocity_time_centering,
    )
}

/// `expected_HSE_grav_term` (`star/private/hydro_momentum.f90:335-357`):
/// returns `(grav, area)` with `grav = -cgrav*m_grav*inv_R2[*fp_rot]`, where
/// `fp_rot` carries its `lnR_00` partial (`wrap_fp_rot_00`).
#[must_use]
pub fn expected_hse_grav_and_area(
    model: &StarModel,
    k: usize,
) -> (StarAdOrder1, StarAdOrder1) {
    let (area, inv_r2) = get_area_info_opt_time_center(model, k);
    let grav = if model.controls.rotation_flag
        && model.controls.use_gravity_rotation_correction
    {
        // `s% fp_rot(k)` is an `auto_diff_real_star_order1`
        // (`star/private/hydro_momentum.f90:352`): its `lnR_00` partial (tidal
        // blend) and, with `w_div_wc_flag`, its `i_w_div_wc_00` partial enter
        // the product.
        let fp = crate::hydro::rotation::wrap_fp_rot_00(model, k);
        -(model.cgrav[k] * model.m_grav[k] * inv_r2 * fp)
    } else {
        -(model.cgrav[k] * model.m_grav[k] * inv_r2)
    };
    (grav, area)
}

/// Evaluates total EOS pressure $P_{\mathrm{eos}}$ in cell `k` with optional
/// $\theta_P$ velocity time-centering (`hydro_momentum.f90:151-162`).
#[must_use]
pub fn eval_cell_peos_time_centered_ad(
    model: &StarModel,
    k: usize,
    shift_m1: bool,
) -> (StarAdOrder1, f64) {
    let p_theta = eval_p_theta(model, k);
    // `Peos_ad = wrap_peos_00(s, k)`; `Peos_ad = alfa*Peos_ad +
    // beta*s% Peos_start(k)` (`star/private/star_utils.f90:3400-3403`).
    let peos_ad = if shift_m1 {
        wrap_peos_m1(model, k + 1)
    } else {
        wrap_peos_00(model, k)
    };
    let peos_start = model.peos_start[k];
    (p_theta * peos_ad + (1.0 - p_theta) * peos_start, p_theta)
}

/// Evaluates face control-volume mass $\Delta m_{\mathrm{face},k}$ including
/// optional baryonic `mass_correction` (`hydro_momentum.f90:187-199`).
#[must_use]
pub fn eval_face_dm_bar(model: &StarModel, k: usize) -> f64 {
    if !model.controls.use_mass_corrections {
        return if k == 0 {
            0.5 * model.dm[0]
        } else {
            0.5 * (model.dm[k - 1] + model.dm[k])
        };
    }
    let mc_00 = model.aux.mass_correction[k];
    if k == 0 {
        0.5 * model.dm[0] * mc_00
    } else {
        let mc_m1 = model.aux.mass_correction[k - 1];
        0.5 * (model.dm[k - 1] * mc_m1 + model.dm[k] * mc_00)
    }
}

/// Evaluates the hydrostatic gravitational acceleration
/// $g_{\mathrm{HSE},k} = -f_{P,\mathrm{rot},k} G_k m_{\mathrm{grav},k} / r_k^2$
/// (`expected_HSE_grav_term` in `star/private/hydro_momentum.f90:348-360`).
#[must_use]
pub fn expected_hse_grav_term(
    model: &StarModel,
    k: usize,
    r2: StarAdOrder1,
) -> StarAdOrder1 {
    if model.controls.rotation_flag
        && model.controls.use_gravity_rotation_correction
    {
        if model.controls.w_div_wc_flag {
            let fp = crate::hydro::rotation::wrap_fp_rot_00(model, k);
            return -(model.cgrav[k] * model.m_grav[k] * fp) / r2;
        }
        let fp = model.aux.fp_rot[k];
        return -(model.cgrav[k] * model.m_grav[k] * fp) / r2;
    }
    -(model.cgrav[k] * model.m_grav[k] * 1.0) / r2
}

/// `setup_RTI_terms` (`star/private/hydro_momentum.f90:247-281`): `RTI`
/// momentum diffusion and density-kick terms at face `k`, in $\mathrm{cm\,s^{-2}}$.
#[must_use]
fn setup_rti_momentum_terms(
    model: &StarModel,
    k: usize,
    dm_div_a: StarAdOrder1,
) -> StarAdOrder1 {
    // `hydro_momentum.f90:255-256`: runs whenever `RTI_flag` and interior face.
    if !model.controls.rti_flag || k == 0 || k + 1 >= model.nz {
        return StarAdOrder1::ZERO;
    }
    let dvdt_diffusion = if model.controls.dudt_rti_diffusion_factor > 0.0 {
        let fac = model.controls.dudt_rti_diffusion_factor;
        let sigm1 = fac * model.aux.sigmid_rti[k - 1];
        let sig00 = fac * model.aux.sigmid_rti[k];
        // `wrap_v_{m1,00,p1}` (`star/private/auto_diff_support.f90:1052-1119`):
        // delegates to `wrap_u_face_{m1,00,p1}` when `u_flag` is set.
        let (v_m1, v_00, v_p1) = if model.controls.u_flag {
            (
                model.aux.u_face_ad[k - 1].shift_m1(),
                model.aux.u_face_ad[k],
                model.aux.u_face_ad[k + 1].shift_p1(),
            )
        } else {
            (
                StarAdOrder1::variable(model.v[k - 1], I_V_M1),
                StarAdOrder1::variable(model.v[k], I_V_00),
                StarAdOrder1::variable(model.v[k + 1], I_V_P1),
            )
        };
        (sig00 * (v_p1 - v_00) - sigm1 * (v_00 - v_m1)) / model.dm_bar[k]
    } else {
        StarAdOrder1::ZERO
    };
    let eta_k = model.aux.eta_rti[k];
    let dvdt_kick = if eta_k > 0.0
        && model.controls.dlnddt_rti_diffusion_factor > 0.0
        && model.dt > 0.0
    {
        let f = model.controls.dlnddt_rti_diffusion_factor * eta_k / dm_div_a;
        let rho_00 = wrap_d_00(model, k);
        let rho_m1 = wrap_d_m1(model, k);
        f * (rho_00 - rho_m1) / model.dt
    } else {
        StarAdOrder1::ZERO
    };
    dvdt_diffusion + dvdt_kick
}

/// `wrap_d_00` (`star/private/auto_diff_support.f90:268-276`).
#[must_use]
#[inline]
pub fn wrap_d_00(model: &StarModel, k: usize) -> StarAdOrder1 {
    StarAdOrder1::from_dlnd_dlnt_00(model.rho[k], model.rho[k], 0.0)
}

/// `wrap_d_m1` (`star/private/auto_diff_support.f90:257-266`): zero at the
/// surface face.
#[must_use]
#[inline]
pub fn wrap_d_m1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k == 0 {
        return StarAdOrder1::ZERO;
    }
    StarAdOrder1::from_dlnd_dlnt_m1(model.rho[k - 1], model.rho[k - 1], 0.0)
}

/// `wrap_d_p1` (`star/private/auto_diff_support.f90:278-286`): zero at the
/// innermost cell.
#[must_use]
#[inline]
pub fn wrap_d_p1(model: &StarModel, k: usize) -> StarAdOrder1 {
    if k + 1 >= model.nz {
        return StarAdOrder1::ZERO;
    }
    wrap_d_00(model, k + 1).shift_p1()
}

/// `other_ad = extra_ad - accel_ad + drag + Uq_ad` at face `k`
/// (`expected_non_HSE_term` in `star/private/hydro_momentum.f90:371-453`),
/// clearing `dvdt_drag[k] = 0` (`:400`) and recording `drag.val` (`:427`).
/// Artificial viscosity and `RSP2` turbulent pressure enter `Ptot`
/// ([`calc_ptot_ad_tw`]); MLT turbulent pressure and the `RTI` terms are
/// separate terms of the residual (`star/private/hydro_momentum.f90:113-128`).
pub fn expected_non_hse_term(model: &mut StarModel, k: usize) -> StarAdOrder1 {
    expected_non_hse_terms(model, k).other_ad
}

/// Output arguments of `expected_non_HSE_term`
/// (`star/private/hydro_momentum.f90:371-453`).
#[derive(Debug, Clone, Copy)]
pub struct NonHseTerms {
    /// `other_ad = extra_ad - accel_ad + drag + Uq_ad`.
    pub other_ad: StarAdOrder1,
    /// `accel_ad`, zero without `v_flag`.
    pub accel_ad: StarAdOrder1,
    /// `Uq_ad`, zero without `v_flag` or a turbulent-viscosity drag.
    pub uq_ad: StarAdOrder1,
}

/// [`expected_non_hse_term`] with `accel_ad` and `Uq_ad`.
pub fn expected_non_hse_terms(model: &mut StarModel, k: usize) -> NonHseTerms {
    let mut accel_out = StarAdOrder1::ZERO;
    let mut uq_out = StarAdOrder1::ZERO;
    if model.aux.dvdt_drag.len() < model.nz {
        model.aux.dvdt_drag.resize(model.nz, 0.0);
    }
    // `s% dvdt_drag(k) = 0d0` (`star/private/hydro_momentum.f90:400`).
    model.aux.dvdt_drag[k] = 0.0;

    // Upstream reads `extra_grav` only when `use_other_momentum` or
    // `use_other_momentum_implicit` is set (`hydro_momentum.f90:392-395`).
    let mut non_hse = if model.controls.use_other_momentum
        || model.controls.use_other_momentum_implicit
    {
        model.aux.extra_grav[k]
    } else {
        StarAdOrder1::ZERO
    };

    let dt = model.dt;
    // Upstream applies Lagrangian acceleration, drag, and `Uq_ad` whenever
    // `v_flag` is active (`star/private/hydro_momentum.f90:401-438`).
    if model.controls.v_flag {
        // `VarLayout.i_lnt` is always active (`1`) in `SPYRES`, so the
        // `i_lnT == 0` branch is unreachable; read `ln_t_old` without
        // fallback (`hydro_momentum.f90:402-408`, `#720`).
        let ln_t_old_k = model.ln_t_old[k];
        let local_v_flag =
            ln_t_old_k / LN10 >= model.controls.velocity_logt_lower_bound;
        let (accel, d_accel_dv) = if local_v_flag {
            // `hydro_momentum.f90:410-412`.
            (model.aux.dxh_v[k] / dt, 1.0 / dt)
        } else {
            // `hydro_momentum.f90:413-420`: assume `v_start = 0` and
            // constant acceleration over `dt`.
            (2.0 * model.v[k] / dt, 2.0 / dt)
        };
        let mut accel_ad = StarAdOrder1::ZERO;
        accel_ad.val = accel;
        accel_ad.d1[I_V_00] = d_accel_dv;
        accel_out = accel_ad;
        non_hse = non_hse - accel_ad;

        // `drag = -s% drag_coefficient*v_00/s% dt` (`hydro_momentum.f90:424-428`).
        let drag = eval_drag_accel_ad(model, k);
        model.aux.dvdt_drag[k] = drag.val;
        non_hse = non_hse + drag;

        if model.controls.rsp2_flag {
            let uq = model.aux.uq_ad[k];
            uq_out = uq;
            if uq.val != 0.0 || uq.d1.iter().any(|&d| d != 0.0) {
                non_hse = non_hse + uq;
            }
        } else if model.controls.tdc_alpha_m > 0.0
            && model.controls.mlt_option == spyres_turb::MltOption::Tdc
        {
            // `Uq_ad = compute_tdc_Uq_face(s, k, ierr)`
            // (`star/private/hydro_momentum.f90:433-436`).
            let uq = crate::hydro::tdc_hydro::compute_tdc_uq_face(model, k);
            uq_out = uq;
            non_hse = non_hse + uq;
        }
    }

    NonHseTerms {
        other_ad: non_hse,
        accel_ad: accel_out,
        uq_ad: uq_out,
    }
}

/// `d_Ptot_dxa(j)` of `calc_Ptot_ad_tw` for cell `cell` without
/// `skip_Peos`: `Peos(k)*dlnPeos_dxa_for_partials(j,k)` scaled by the
/// time-centering weight (`star/private/star_utils.f90:3404-3407`).
#[must_use]
pub fn d_ptot_dxa(model: &StarModel, cell: usize, j: usize) -> f64 {
    let d = model.peos[cell]
        * model.aux.dln_peos_dxa_for_partials[cell * model.species + j];
    eval_p_theta(model, cell) * d
}

/// `calc_Ptot_ad_tw` with `skip_mlt_Pturb = .true.`
/// (`star/private/star_utils.f90:3375-3438`, called from
/// `get_dPtot_face_info`, `hydro_momentum.f90:470-478`) for cell `cell`,
/// placed in the `m1` slots when `shift_m1`.
#[must_use]
pub fn calc_ptot_ad_tw(
    model: &StarModel,
    cell: usize,
    shift_m1: bool,
) -> StarAdOrder1 {
    let (peos_ad, _) = eval_cell_peos_time_centered_ad(model, cell, shift_m1);
    let mut pvsc_ad = StarAdOrder1::ZERO;
    if model.controls.use_pvsc_art_visc && model.controls.v_flag {
        pvsc_ad = eval_pvsc_cell_ad(model, cell);
        if shift_m1 {
            pvsc_ad = pvsc_ad.shift_m1();
        }
    }
    let mut ptrb_ad = StarAdOrder1::ZERO;
    if model.controls.rsp2_flag {
        ptrb_ad =
            crate::rsp::rsp2_ad::eval_rsp2_ptrb_cell_ad(model, cell, shift_m1);
    }
    peos_ad + pvsc_ad + ptrb_ad
}

/// Checks a single composition Jacobian contribution in `get1_momentum_eqn`
/// (`check_dequ` in `star/private/hydro_momentum.f90:315-329` with
/// `checking = .true.` at `:288`).
fn check_dequ_mom(
    model: &StarModel,
    k: usize,
    dequ: f64,
    label: &str,
) -> Result<(), StarError> {
    // `save_eqn_dxa_partials` unconditionally resets `ierr = 0` after
    // `check_dequ` (`star/private/hydro_momentum.f90:308-310` ->
    // `star/private/star_utils.f90:1594`), so non-`stop_for_bad_nums` stores
    // the partial and continues.
    if is_bad(dequ) && model.controls.stop_for_bad_nums {
        return Err(crate::solver::support::fatal_bad_num_error(
            "get1_momentum_eqn",
            format!("bad {label} at face {k}: {dequ}"),
        ));
    }
    Ok(())
}

/// Face total-pressure difference and inverse face-averaged total pressure
/// returned by [`get_dptot_face_info`] (`star/private/hydro_momentum.f90:457-542`).
pub(crate) struct DptotFaceInfo {
    pub dptot_ad: StarAdOrder1,
    pub iptotavg_ad: StarAdOrder1,
    pub alfa: f64,
    pub beta: f64,
    pub ptotavg: f64,
}

/// Evaluates `dPtot_ad` and `iPtotavg_ad` across face `k` (`get_dPtot_face_info`
/// in `star/private/hydro_momentum.f90:457-542`).
pub(crate) fn get_dptot_face_info(
    model: &StarModel,
    k: usize,
    p_surf_ad: Option<StarAdOrder1>,
) -> DptotFaceInfo {
    let ptot00_ad = calc_ptot_ad_tw(model, k, false);
    let ptotm1_ad = if k == 0 {
        p_surf_ad.unwrap_or_else(|| eval_surf_momentum_bc_pressure_ad(model))
    } else {
        calc_ptot_ad_tw(model, k - 1, true)
    };
    let dptot_ad = ptotm1_ad - ptot00_ad;
    let (alfa, beta) = if k == 0 {
        (1.0, 0.0)
    } else {
        model.get_face_weights(k)
    };
    let ptotavg_ad = if k == 0 {
        ptot00_ad
    } else {
        alfa * ptot00_ad + beta * ptotm1_ad
    };
    let iptotavg_ad = 1.0 / ptotavg_ad;
    DptotFaceInfo {
        dptot_ad,
        iptotavg_ad,
        alfa,
        beta,
        ptotavg: ptotavg_ad.val,
    }
}

fn try_get1_momentum_eqn(
    model: &mut StarModel,
    k: usize,
    p_surf_ad: Option<StarAdOrder1>,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if model.controls.v_flag && k >= model.ln_t_old.len() {
        return Err(StarError::InvalidInput(format!(
            "do1_momentum_eqn at face {k}: ln_t_old has len {} (star/private/hydro_momentum.f90:407)",
            model.ln_t_old.len()
        )));
    }
    // `get1_momentum_eqn` (`star/private/hydro_momentum.f90:79-331`).
    let dm_face = eval_face_dm_bar(model, k);
    // `setup_HSE`
    let (grav_ad, area_ad) = expected_hse_grav_and_area(model, k);
    let dm_div_a_ad = dm_face / area_ad;
    // `setup_non_HSE`
    let other_ad = expected_non_hse_term(model, k);
    // `setup_dPtot` (`get_dPtot_face_info`, `star/private/hydro_momentum.f90:457-542`)
    let dptot_info = get_dptot_face_info(model, k, p_surf_ad);
    // `setup_d_mlt_Pturb`
    let vc_old = model.aux.mlt_vc_old[k];
    let d_mlt_pturb_ad =
        if model.controls.mlt_pturb_factor > 0.0 && vc_old > 0.0 {
            let rho_00 = wrap_d_00(model, k);
            let rho_m1 = wrap_d_m1(model, k);
            model.controls.mlt_pturb_factor
                * spyres_math::pow2(vc_old)
                * (rho_m1 - rho_00)
                / 3.0
        } else {
            StarAdOrder1::ZERO
        };
    // `setup_RTI_terms`
    let rti_terms_ad = setup_rti_momentum_terms(model, k, dm_div_a_ad);

    let other_dm_div_a_ad = other_ad * dm_div_a_ad;
    let grav_dm_div_a_ad = grav_ad * dm_div_a_ad;
    let rti_terms_dm_div_a_ad = rti_terms_ad * dm_div_a_ad;
    let resid1_ad = other_dm_div_a_ad + grav_dm_div_a_ad
        - dptot_info.dptot_ad
        - d_mlt_pturb_ad
        + rti_terms_dm_div_a_ad;
    let resid = resid1_ad * dptot_info.iptotavg_ad;
    if is_bad(resid.val) {
        return Err(StarError::InvalidInput(format!(
            "mesa_error in get1_momentum_eqn at face {k}: non-finite residual ({}) (star/private/hydro_momentum.f90:156-160)",
            resid.val
        )));
    }

    let i_equ = model.layout.i_dv_dt;
    sys.save_eqn_residual(&model.layout, k, i_equ, &resid);

    // Composition partials: `get_dPtot_face_info` (`star/private/hydro_momentum.f90:485-530`,
    // `d_Ptot_dxa(j) = Peos(k)*dlnPeos_dxa_for_partials(j,k)` scaled by `P_theta`)
    // and `unpack_res18` (`star/private/hydro_momentum.f90:283-313`).
    if sys.nvar > model.layout.nvar_hydro && model.species > 0 {
        let sp = model.species;
        let resid1 = resid1_ad.val;
        let ptotavg = dptot_info.ptotavg;
        let iptotavg = dptot_info.iptotavg_ad.val;
        for j in 0..sp {
            let ivar = model.layout.chem_var_index(j);
            let d_ptot00_dxa00 = d_ptot_dxa(model, k, j);
            let d_dptot_dxa00 = -d_ptot00_dxa00;
            let d_ptotavg_dxa00 = if k == 0 {
                d_ptot00_dxa00
            } else {
                dptot_info.alfa * d_ptot00_dxa00
            };
            let d_iptotavg_dxa00 = -iptotavg * d_ptotavg_dxa00 / ptotavg;
            check_dequ_mom(model, k, d_dptot_dxa00, "d_dPtot_dxa00(j)")?;
            check_dequ_mom(model, k, d_iptotavg_dxa00, "d_iPtotavg_dxa00(j)")?;
            let d_residual_dxa00 =
                resid1 * d_iptotavg_dxa00 - iptotavg * d_dptot_dxa00;
            sys.add_partial(k, i_equ, k, ivar, d_residual_dxa00);
            if k > 0 {
                let d_ptotm1_dxam1 = d_ptot_dxa(model, k - 1, j);
                let d_dptot_dxam1 = d_ptotm1_dxam1;
                let d_ptotavg_dxam1 = dptot_info.beta * d_ptotm1_dxam1;
                let d_iptotavg_dxam1 = -iptotavg * d_ptotavg_dxam1 / ptotavg;
                check_dequ_mom(model, k, d_dptot_dxam1, "d_dPtot_dxam1(j)")?;
                check_dequ_mom(
                    model,
                    k,
                    d_iptotavg_dxam1,
                    "d_iPtotavg_dxam1(j)",
                )?;
                let d_residual_dxam1 =
                    resid1 * d_iptotavg_dxam1 - iptotavg * d_dptot_dxam1;
                sys.add_partial(k, i_equ, k - 1, ivar, d_residual_dxam1);
            }
        }
    }
    Ok(())
}

/// Surface momentum boundary equation with caller-supplied surface pressure
/// `p_surf_ad` (`do_surf_momentum_eqn` in `star/private/hydro_momentum.f90:38-55`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `v_flag` is enabled and `ln_t_old`
/// lacks face `0`, or when the residual or `check_dequ` triggers a fatal error.
pub fn try_do_surf_momentum_eqn(
    model: &mut StarModel,
    p_surf_ad: StarAdOrder1,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if model.nz == 0 {
        return Ok(());
    }
    try_get1_momentum_eqn(model, 0, Some(p_surf_ad), sys)
}

/// Fallible variant of [`do1_momentum_eqn`] checking `ln_t_old` bounds (`#720`)
/// and non-finite residuals (`star/private/hydro_momentum.f90:58-331`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `v_flag` is enabled and `ln_t_old`
/// lacks face `k`, or when the residual is non-finite (`mesa_error` at
/// `star/private/hydro_momentum.f90:156-160`).
pub fn try_do1_momentum_eqn(
    model: &mut StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if k == 0 && !has_surf_momentum_bc(&model.controls) {
        return Ok(());
    }
    try_get1_momentum_eqn(model, k, None, sys)
}

/// Hydrostatic / hydrodynamic momentum equation at face `k` (`do1_momentum_eqn`
/// in `star/private/hydro_momentum.f90:58-331`).
pub fn do1_momentum_eqn(
    model: &mut StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) {
    try_do1_momentum_eqn(model, k, sys).expect("do1_momentum_eqn");
}

/// Optional kinematic radius-velocity equation for face `k` (`do1_radius_eqn`
/// in `star/private/hydro_momentum.f90:545-601`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if neither `u_flag` nor `v_flag` is
/// set (`star/private/hydro_momentum.f90:559`) or if `layout.i_dlnr_dt` is
/// absent.
pub fn do1_radius_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if !(model.controls.u_flag || model.controls.v_flag) {
        return Err(StarError::InvalidInput(String::from(
            "must have either v or u for do1_radius_eqn",
        )));
    }
    let i_dlnr_dt = model.layout.i_dlnr_dt.ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do1_radius_eqn requires layout.i_dlnr_dt",
        ))
    })?;
    let logt = model.ln_t_start[k] / LN10;
    // `star/private/hydro_momentum.f90:561-564`.
    let force_zero_v = model.q[k] > model.controls.velocity_q_upper_bound
        || model.tau[k] < model.controls.velocity_tau_lower_bound
        || (logt < model.controls.velocity_logt_lower_bound
            && model.dt
                < SECYER
                    * model.controls.max_dt_yrs_for_velocity_logt_lower_bound);

    if force_zero_v {
        // `hydro_momentum.f90:565-575` calls `save_eqn_residual_info` and
        // returns before `s% equ(i_dlnR_dt, k) = resid_ad%val` (`:589`), leaving
        // `equ` zeroed while storing `lblk`/`dblk`/`ublk` (`star_utils.f90:1603-1713`,
        // upstream bug tracked in `#1258`).
        let vel_curr = if model.controls.u_flag {
            model.u[k]
        } else {
            model.v[k]
        };
        let v00 = StarAdOrder1::variable(vel_curr, I_V_00);
        let resid = v00 / model.aux.csound_start[k];
        sys.save_eqn_partials(&model.layout, k, i_dlnr_dt, &resid);
        return Ok(());
    }

    let vel_tc = model.controls.using_velocity_time_centering;
    // `wrap_opt_time_center_v_00` (`star/private/auto_diff_support.f90:1090-1101,1171-1185`).
    let v_ad = if model.controls.v_flag {
        let mut v_tc = if model.controls.u_flag {
            model.aux.u_face_ad[k]
        } else {
            StarAdOrder1::variable(model.v[k], I_V_00)
        };
        if vel_tc {
            v_tc = 0.5 * (v_tc + model.v_start[k]);
        }
        v_tc
    } else {
        let mut v_tc = model.aux.u_face_ad[k];
        if vel_tc {
            v_tc = 0.5 * (v_tc + model.aux.u_face_start[k]);
        }
        v_tc
    };
    // `dxh_lnR = wrap_dxh_lnR(s,k)` carries the Newton change of `lnR`
    // before `edit_lnR` (`auto_diff_support.f90:977-984`), and
    // `dr_div_r0_actual = expm1(dxh_lnR)`
    // (`star/private/hydro_momentum.f90:582-583`).
    let dxh_lnr = StarAdOrder1::variable(model.aux.dxh_lnr[k], I_LNR_00);
    let dr_div_r0_actual = dxh_lnr.expm1();
    // `dr_div_r0_expected = v00*s% dt/s% r_start(k)`
    // (`star/private/hydro_momentum.f90:585-586`).
    let r_start = model.aux.r_start[k];
    let dr_div_r0_expected = v_ad * model.dt / r_start;
    let resid = dr_div_r0_expected - dr_div_r0_actual;
    sys.save_eqn_residual(&model.layout, k, i_dlnr_dt, &resid);
    Ok(())
}

/// Evaluates `drag = -s% drag_coefficient * v_00 / s% dt` on cell face `k`
/// (`star/private/hydro_momentum.f90:400, 424-428`).
///
/// Uses [`StarAdOrder1`] division (`self * (1.0 / dt)`) to match upstream
/// `auto_diff_real_star_order1` `div_self_real` (`q0 = powm1(dt); q0 * x`).
#[must_use]
fn eval_drag_accel_ad(model: &StarModel, k: usize) -> StarAdOrder1 {
    let c = &model.controls;
    if c.v_flag && model.q[k] > c.min_q_for_drag && c.drag_coefficient > 0.0 {
        let v_00 = StarAdOrder1::variable(model.v[k], I_V_00);
        -(c.drag_coefficient * v_00 / model.dt)
    } else {
        StarAdOrder1::ZERO
    }
}

/// `s% dvdt_drag(k)` as the momentum equation of face `k` records it
/// (`star/private/hydro_momentum.f90:400,424-427`): `0` unless `v_flag`,
/// `q(k) > min_q_for_drag` and `drag_coefficient > 0`, then
/// `(-drag_coefficient*v_00/dt)%val` with `v_00 = s% v(k)`.
#[must_use]
pub fn dvdt_drag_value(model: &StarModel, k: usize) -> f64 {
    eval_drag_accel_ad(model, k).val
}

#[cfg(test)]
#[path = "../unit_tests/inline/hydro_momentum.rs"]
mod tests;
