// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled 1D Henyey stellar structure and composition residual equations and
//! analytical block-tridiagonal Jacobian assembly (`hydro_eqns.f90`,
//! `hydro_momentum.f90`, `hydro_temperature.f90`, `hydro_energy.f90`,
//! `hydro_chem_eqns.f90`, and `solver_support.f90`).
//!
//! Assembles the dimensionless residual vector `equ` of shape `(nz, nvar)` and
//! the scaled block-tridiagonal Jacobian `(lblk, dblk, ublk)` of shape
//! `(nz, nvar, nvar)` using 3-cell stencil forward-mode automatic
//! differentiation ([`StarAdOrder1`]).

use spyres_const::PI;
use spyres_math::{f_add_mesa, f_max_mesa, f_mul_mesa};
use spyres_utils::is_bad;

use crate::controls::{StarError, VarLayout};
pub use crate::hydro::energy::do1_energy_eqn;
use crate::hydro::eps_grav::eval_eps_grav;
pub use crate::hydro::momentum::{
    do1_momentum_eqn, do1_radius_eqn, eval_surf_momentum_bc_pressure_ad,
    has_surf_momentum_bc, try_do1_momentum_eqn, try_do_surf_momentum_eqn,
};
pub use crate::hydro::temperature::{
    do1_temperature_eqn, try_do1_temperature_eqn,
};
use crate::hydro::vars::set_hydro_vars;
use crate::solver::auto_diff_unwired::UnwrappedStarAd;
use crate::state::model::StarModel;
use crate::state::star_ad::{
    StarAdExt, StarAdOrder1, I_HP_00, I_HP_M1, I_HP_P1, I_JROT_00, I_JROT_M1,
    I_JROT_P1, I_LND_00, I_LND_M1, I_LND_P1, I_LNR_00, I_LNR_M1, I_LNR_P1,
    I_LNT_00, I_LNT_M1, I_LNT_P1, I_L_00, I_L_M1, I_L_P1, I_V_00, I_V_M1,
    I_V_P1, I_W_00, I_W_DIV_WC_00, I_W_DIV_WC_M1, I_W_DIV_WC_P1, I_W_M1,
    I_W_P1,
};

/// Assembled 1D Henyey residual vector and scaled block-tridiagonal Jacobian
/// $L_k \delta\tilde{x}_{k-1} + D_k \delta\tilde{x}_k
/// + U_k \delta\tilde{x}_{k+1} = -\mathrm{equ}_k$.
#[derive(Debug, Clone)]
pub struct HenyeySystem {
    /// Number of coupled variables per zone (`nvar_hydro` or `nvar_total`).
    pub nvar: usize,
    /// Number of Lagrangian zones (`nz`).
    pub nz: usize,
    /// Variable scaling factors `x_scale[k * nvar + j]` (`solver_support.f90:312`).
    pub x_scale: Vec<f64>,
    /// Residual vector `equ[k * nvar + i]` (`len = nz * nvar`).
    pub equ: Vec<f64>,
    /// Sub-diagonal Jacobian blocks `lblk[k * nvar * nvar + i * nvar + j]`.
    pub lblk: Vec<f64>,
    /// Diagonal Jacobian blocks `dblk[k * nvar * nvar + i * nvar + j]`.
    pub dblk: Vec<f64>,
    /// Super-diagonal Jacobian blocks `ublk[k * nvar * nvar + i * nvar + j]`.
    pub ublk: Vec<f64>,
}

impl HenyeySystem {
    /// Allocates a zero-initialized [`HenyeySystem`] for `(nz, nvar)` with
    /// `x_scale`.
    #[must_use]
    pub fn new(nz: usize, nvar: usize, x_scale: Vec<f64>) -> Self {
        let blk_len = nz * nvar * nvar;
        Self {
            nvar,
            nz,
            x_scale,
            equ: vec![0.0; nz * nvar],
            lblk: vec![0.0; blk_len],
            dblk: vec![0.0; blk_len],
            ublk: vec![0.0; blk_len],
        }
    }

    /// Accumulates a scalar partial derivative
    /// $\partial \mathrm{equ}_{k,\mathrm{equ}} / \partial x_{k_{\mathrm{var}}, j_{\mathrm{var}}}$
    /// scaled by `x_scale[k_var, j_var]` into `lblk`, `dblk`, or `ublk`.
    #[inline]
    pub fn add_partial(
        &mut self,
        k_equ: usize,
        i_equ: usize,
        k_var: usize,
        j_var: usize,
        deriv: f64,
    ) {
        // `e00`/`em1`/`ep1` drop partials below `1d-250`
        // (`star/private/star_utils.f90:3056, 3106, 3155`).
        if deriv.abs() < 1.0e-250 {
            return;
        }
        let nvar = self.nvar;
        let blk_sz = nvar * nvar;
        let scaled = f_mul_mesa(deriv, self.x_scale[k_var * nvar + j_var]);
        let idx = k_equ * blk_sz + i_equ * nvar + j_var;
        if k_var == k_equ {
            self.dblk[idx] = f_add_mesa(self.dblk[idx], scaled);
        } else if k_var + 1 == k_equ {
            self.lblk[idx] = f_add_mesa(self.lblk[idx], scaled);
        } else if k_equ + 1 == k_var {
            self.ublk[idx] = f_add_mesa(self.ublk[idx], scaled);
        }
    }

    /// Accumulates 3-cell stencil partials `(d_m1, d_00, d_p1)` for variable
    /// slot `j_var` at equation `(k, i_equ)`.
    #[inline]
    fn add_stencil_partials(
        &mut self,
        k: usize,
        i_equ: usize,
        j_var: usize,
        d_m1: f64,
        d_00: f64,
        d_p1: f64,
    ) {
        self.add_partial(k, i_equ, k, j_var, d_00);
        if k > 0 {
            self.add_partial(k, i_equ, k - 1, j_var, d_m1);
        }
        if k + 1 < self.nz {
            self.add_partial(k, i_equ, k + 1, j_var, d_p1);
        }
    }

    fn stencil_slots(
        layout: &VarLayout,
    ) -> [(Option<usize>, usize, usize, usize); 10] {
        [
            (Some(layout.i_lnd), I_LND_M1, I_LND_00, I_LND_P1),
            (Some(layout.i_lnt), I_LNT_M1, I_LNT_00, I_LNT_P1),
            (Some(layout.i_lnr), I_LNR_M1, I_LNR_00, I_LNR_P1),
            (Some(layout.i_lum), I_L_M1, I_L_00, I_L_P1),
            // `unpack1(s% i_v, dv_...)` and `unpack1(s% i_u, dv_...)` both
            // take the `v` lanes (`star/private/star_utils.f90:1652-1653`).
            (layout.i_v, I_V_M1, I_V_00, I_V_P1),
            (layout.i_u, I_V_M1, I_V_00, I_V_P1),
            (layout.i_w, I_W_M1, I_W_00, I_W_P1),
            (layout.i_hp, I_HP_M1, I_HP_00, I_HP_P1),
            // `unpack1(s% i_w_div_wc, ...)` (`star/private/star_utils.f90:1657`).
            (
                layout.i_w_div_wc,
                I_W_DIV_WC_M1,
                I_W_DIV_WC_00,
                I_W_DIV_WC_P1,
            ),
            // `unpack1(s% i_j_rot, ...)` (`star/private/star_utils.f90:1658`).
            (layout.i_j_rot, I_JROT_M1, I_JROT_00, I_JROT_P1),
        ]
    }

    /// Unpacks the 3-cell stencil [`StarAdOrder1`] partials into `lblk`, `dblk`,
    /// and `ublk` without writing `equ`
    /// (`save_eqn_residual_info` in `star/private/star_utils.f90:1603-1614`).
    pub fn save_eqn_partials(
        &mut self,
        layout: &VarLayout,
        k: usize,
        i_equ: usize,
        resid: &StarAdOrder1,
    ) {
        for (j_opt, m1_slot, d0_slot, p1_slot) in Self::stencil_slots(layout) {
            if let Some(j_var) = j_opt {
                self.add_stencil_partials(
                    k,
                    i_equ,
                    j_var,
                    resid.d1[m1_slot],
                    resid.d1[d0_slot],
                    resid.d1[p1_slot],
                );
            }
        }
    }

    /// Stores `equ[k, i_equ] = resid.val`, unpacks 3-cell stencil partials into
    /// `lblk`, `dblk`, and `ublk`, and enforces `store_partials` non-finite
    /// partial checks (`star/private/star_utils.f90:1672-1713`).
    pub(crate) fn save_eqn_residual_checked(
        &mut self,
        model: &StarModel,
        k: usize,
        i_equ: usize,
        resid: &StarAdOrder1,
        site: &str,
    ) -> Result<(), StarError> {
        self.save_eqn_residual(&model.layout, k, i_equ, resid);
        let mut first_bad: Option<String> = None;
        for (j_opt, m1_slot, d0_slot, p1_slot) in
            Self::stencil_slots(&model.layout)
        {
            let Some(j_var) = j_opt else { continue };
            for (active, dequ, kind) in [
                (k > 0, resid.d1[m1_slot], "d_dm1"),
                (true, resid.d1[d0_slot], "d_d00"),
                (k + 1 < self.nz, resid.d1[p1_slot], "d_dp1"),
            ] {
                if active && is_bad(dequ) {
                    let detail = format!(
                        "{site} {kind} col {j_var} at zone {k}: {dequ}"
                    );
                    if model.controls.stop_for_bad_nums {
                        return Err(
                            crate::solver::support::fatal_bad_num_error(
                                "store_partials",
                                detail,
                            ),
                        );
                    }
                    first_bad.get_or_insert(detail);
                }
            }
        }
        match first_bad {
            Some(detail) => Err(StarError::MicrophysicsError(format!(
                "store_partials: bad {detail}"
            ))),
            None => Ok(()),
        }
    }

    /// Stores `equ[k, i_equ] = resid.val` and unpacks the 3-cell stencil
    /// [`StarAdOrder1`] partials into `lblk`, `dblk`, and `ublk`.
    pub fn save_eqn_residual(
        &mut self,
        layout: &VarLayout,
        k: usize,
        i_equ: usize,
        resid: &StarAdOrder1,
    ) {
        self.equ[k * self.nvar + i_equ] = resid.val;
        self.save_eqn_partials(layout, k, i_equ, resid);
    }
}

/// Populates the per-zone variable scaling vector `x_scale` in place
/// (`set_xscale_info` in `star/private/solver_support.f90:42-86`).
pub fn compute_x_scale_into(
    model: &StarModel,
    include_chem: bool,
    x_scale: &mut Vec<f64>,
) {
    let nz = model.nz;
    let layout = &model.layout;
    let nvar = layout.nvar(include_chem);
    x_scale.clear();
    x_scale.resize(nz * nvar, 1.0);

    for k in 0..nz {
        let base = k * nvar;
        let lnd_s = model.lnd_start[k].abs();
        let lnt_s = model.ln_t_start[k].abs();
        let lnr_s = model.ln_r_start[k].abs();
        let lum_s = model.lum_start[k].abs();
        x_scale[base + layout.i_lnd] = f_max_mesa(lnd_s, 1.0);
        x_scale[base + layout.i_lnt] = f_max_mesa(lnt_s, 1.0);
        x_scale[base + layout.i_lnr] = f_max_mesa(lnr_s, 1.0);
        x_scale[base + layout.i_lum] = f_max_mesa(lum_s, 1.0);
        if let Some(iv) = layout.i_v {
            let v_s = model.v_start[k].abs();
            x_scale[base + iv] = f_max_mesa(v_s, 1.0);
        }
        if let Some(iu) = layout.i_u {
            let u_s = model.u_start[k].abs();
            x_scale[base + iu] = f_max_mesa(u_s, 1.0);
        }
        if let Some(iw) = layout.i_w {
            let w_s = model.aux.rsp.w_start[k].abs();
            x_scale[base + iw] = f_max_mesa(w_s, 1.0);
        }
        if let Some(ihp) = layout.i_hp {
            let hp = model
                .xh_start
                .get(k * layout.nvar_hydro + ihp)
                .copied()
                .unwrap_or_else(|| {
                    model.aux.rsp.hp_face.get(k).copied().unwrap_or(1.0)
                })
                .abs();
            x_scale[base + ihp] = f_max_mesa(hp, 1.0);
        }
        // `max(xscale_min, abs(xh_start(i_alpha_RTI,k)))`, with `xh_start`
        // unclamped (`star/private/solver_support.f90:58-64`).
        if let Some(ia) = layout.i_alpha_rti {
            let a_s = model.xh_start[k * layout.nvar_hydro + ia].abs();
            x_scale[base + ia] = f_max_mesa(a_s, 1.0);
        }
        // `x_scale = max(xscale_min, abs(xh_start))` with `xscale_min = 1`
        // (`star/private/solver_support.f90:58-64`).
        if let Some(iwc) = layout.i_w_div_wc {
            let w_s = model
                .xh_start
                .get(k * layout.nvar_hydro + iwc)
                .copied()
                .unwrap_or_else(|| model.aux.w_div_wc[k])
                .abs();
            x_scale[base + iwc] = f_max_mesa(w_s, 1.0);
        }
        // `if (i == s% i_j_rot) x_scale(i,k) =
        // 10d0*sqrt(s% cgrav(k)*s% m(k)*s% r_start(k))`
        // (`star/private/solver_support.f90:60-61`).
        if let Some(ij) = layout.i_j_rot {
            x_scale[base + ij] = 10.0
                * (model.cgrav[k] * model.m[k] * model.aux.r_start[k]).sqrt();
        }
        if include_chem {
            // `max(s% xa_scale, s% xa_start(j, k))` (`solver_support.f90:66`,
            // `solver_support.o:0xb3b0-0xb3be`: `movsd` + `maxsd` without `abs()`).
            let xa_min = model.controls.xa_scale;
            for j in 0..model.species {
                let ivar = layout.chem_var_index(j);
                let xa_s = model.xa_start[k * model.species + j];
                x_scale[base + ivar] = f_max_mesa(xa_s, xa_min);
            }
        }
    }
}

/// Computes the per-zone variable scaling vector `x_scale` (`set_xscale_info`
/// in `star/private/solver_support.f90:312-363`).
#[must_use]
pub fn compute_x_scale(model: &StarModel, include_chem: bool) -> Vec<f64> {
    let mut x_scale = Vec::new();
    compute_x_scale_into(model, include_chem, &mut x_scale);
    x_scale
}

/// Continuity / volume equation for cell `k` (`do1_density_eqn` in
/// `star/private/hydro_eqns.f90:550-641`):
/// $$\mathrm{equ}(\mathrm{i\_dlnd\_dt}, k) =
/// \ln R_k - \frac{1}{3}\ln\!\left(r_{k+1}^3 + \frac{3\,\Delta m_k}{4\pi \rho_k}\right).$$
///
/// # Errors
/// Returns [`StarError::ConvergenceFailure`] if the trial volume is
/// non-positive.
pub fn do1_density_eqn(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    // `do1_density_eqn` (`star/private/hydro_eqns.f90:566-583`).
    let lnr_00 = StarAdOrder1::variable(model.ln_r[k], I_LNR_00);
    let rho = crate::hydro::momentum::wrap_d_00(model, k);
    let dr3 = (model.dm[k] / rho) / (4.0 * PI / 3.0);
    // `wrap_r_p1`: `r(k+1)`, or `R_center` below the innermost cell.
    let r_p1 = if k + 1 < model.nz {
        let r = model.r[k + 1];
        let mut out = StarAdOrder1::constant(r);
        out.d1[I_LNR_P1] = r;
        out
    } else {
        StarAdOrder1::constant(model.r_center)
    };
    let rp13 = r_p1.pow3();
    let rp13_p_dr3 = rp13 + dr3;
    if rp13_p_dr3.val <= 0.0 || !rp13_p_dr3.val.is_finite() {
        return Err(StarError::ConvergenceFailure(format!(
            "non-positive inner volume at zone {k}: {}",
            rp13_p_dr3.val
        )));
    }
    let resid = lnr_00 - rp13_p_dr3.ln() / 3.0;
    sys.save_eqn_residual(&model.layout, k, model.layout.i_dlnd_dt, &resid);
    Ok(())
}

/// Outer-boundary pressure and temperature with partials, as `get_PT_bc_ad`
/// builds them (`star/private/hydro_eqns.f90:817-999`).
#[derive(Debug, Clone, Copy)]
pub struct SurfBcAd {
    /// `P_surf = exp(lnP_surf)`.
    pub p_surf: f64,
    /// `T_surf = exp(lnT_surf)`.
    pub t_surf: f64,
    /// `P_bc_ad`.
    pub p_bc: StarAdOrder1,
    /// `lnP_bc_ad`.
    pub ln_p_bc: StarAdOrder1,
    /// `T_bc_ad`.
    pub t_bc: StarAdOrder1,
    /// `lnT_bc_ad`.
    pub ln_t_bc: StarAdOrder1,
}

/// `get_PT_bc_ad` (`star/private/hydro_eqns.f90:817-999`): offsets
/// `P_surf` and `T_surf` ([`StarModel::surf_pt`], from `get_surf_PT`) to the
/// centre of cell 1 and chains the atmosphere partials into the cell-1
/// variables in upstream's order of operations.
#[must_use]
pub fn get_pt_bc_ad(model: &StarModel) -> SurfBcAd {
    // `star/private/hydro_eqns.f90:782-786`.
    let offset_p_to_cell_center = !model.controls.use_momentum_outer_bc;
    let offset_t_to_cell_center = !(model.controls.use_other_surface_pt
        || model.controls.rsp2_flag
        || model.controls.use_rsp_l_eqn_outer_bc);
    let sp = model.surf_pt;
    let r = model.r[0];

    // `hydro_eqns.f90:851-868`.
    let p_surf = spyres_math::exp(sp.ln_p);
    let t_surf = spyres_math::exp(sp.ln_t);
    let mut dp0 = 0.0;
    let mut dt0 = 0.0;
    if offset_p_to_cell_center {
        dp0 = model.cgrav[0] * model.m_grav[0] * model.dm[0]
            / (8.0 * PI * spyres_math::pow4(r));
    }
    let (t_1, peos_1, gradt_1) = (model.t[0], model.peos[0], model.gradt[0]);
    if offset_t_to_cell_center {
        dt0 = dp0 * gradt_1 * t_1 / peos_1;
    }
    let p_bc = p_surf + dp0;
    let t_bc = t_surf + dt0;
    let ln_p_bc = spyres_math::log(p_bc);
    let ln_t_bc = spyres_math::log(t_bc);

    // `hydro_eqns.f90:889-914`.
    let mut dp0_dlnr = 0.0;
    if offset_p_to_cell_center {
        dp0_dlnr = -4.0 * dp0;
    }
    let mut dt0_dlnr = 0.0;
    let mut dt0_dlnt = 0.0;
    let mut dt0_dlnd = 0.0;
    let mut dt0_dl = 0.0;
    if offset_t_to_cell_center {
        let g = &model.gradt_ad[0].d1;
        // `chiT_for_partials(1)` and `chiRho_for_partials(1)` are the
        // `lnT_00` and `lnd_00` partials of `ln_peos_ad`.
        let lp = &model.ln_peos_ad[0].d1;
        let d_gradt_dlnr = g[I_LNR_00];
        let d_gradt_dlnt00 = g[I_LNT_00];
        let d_gradt_dlnd00 = g[I_LND_00];
        let d_gradt_dl = g[I_L_00];
        dt0_dlnr = -4.0 * dt0 + dp0 * d_gradt_dlnr * t_1 / peos_1;
        let dpinv_dlnt = -lp[I_LNT_00] / peos_1;
        dt0_dlnt = dt0
            + dp0 * d_gradt_dlnt00 * t_1 / peos_1
            + dp0 * gradt_1 * t_1 * dpinv_dlnt;
        let dpinv_dlnd = -lp[I_LND_00] / peos_1;
        dt0_dlnd = dp0 * d_gradt_dlnd00 * t_1 / peos_1
            + dp0 * gradt_1 * t_1 * dpinv_dlnd;
        dt0_dl = dp0 * d_gradt_dl * t_1 / peos_1;
    }

    // `hydro_eqns.f90:916-923`.
    let dlnp_bc_dp0 = 1.0 / p_bc;
    let dlnt_bc_dt0 = 1.0 / t_bc;
    let dlnp_bc_dlnpsurf = p_surf / p_bc;
    let dlnt_bc_dlntsurf = t_surf / t_bc;
    let dlnkap_dlnd = model.d_opacity_dlnd[0] / model.opacity[0];
    let dlnkap_dlnt = model.d_opacity_dlnt[0] / model.opacity[0];

    // `hydro_eqns.f90:925-928`.
    let dlnp_bc_dlnd = dlnp_bc_dlnpsurf * sp.dlnp_dlnkap * dlnkap_dlnd;
    let dlnp_bc_dlnt = dlnp_bc_dlnpsurf * sp.dlnp_dlnkap * dlnkap_dlnt;
    let dlnp_bc_dl = dlnp_bc_dlnpsurf * sp.dlnp_dl;
    let dlnp_bc_dlnr = dlnp_bc_dlnpsurf * sp.dlnp_dlnr + dlnp_bc_dp0 * dp0_dlnr;

    // `hydro_eqns.f90:930-959`.
    let p_bc_ad = wrap_surf_bc(
        p_bc,
        p_bc * dlnp_bc_dlnd,
        p_bc * dlnp_bc_dlnt,
        p_bc * dlnp_bc_dlnr,
        p_bc * dlnp_bc_dl,
    );
    let ln_p_bc_ad = wrap_surf_bc(
        ln_p_bc,
        dlnp_bc_dlnd,
        dlnp_bc_dlnt,
        dlnp_bc_dlnr,
        dlnp_bc_dl,
    );

    // `hydro_eqns.f90:961-966`.
    let dlnt_bc_dlnt = dlnt_bc_dlntsurf * sp.dlnt_dlnkap * dlnkap_dlnt
        + dlnt_bc_dt0 * dt0_dlnt;
    let dlnt_bc_dlnd = dlnt_bc_dlntsurf * sp.dlnt_dlnkap * dlnkap_dlnd
        + dlnt_bc_dt0 * dt0_dlnd;
    let dlnt_bc_dl = dlnt_bc_dlntsurf * sp.dlnt_dl + dlnt_bc_dt0 * dt0_dl;
    let dlnt_bc_dlnr = dlnt_bc_dlntsurf * sp.dlnt_dlnr + dlnt_bc_dt0 * dt0_dlnr;

    // `hydro_eqns.f90:968-997`.
    let t_bc_ad = wrap_surf_bc(
        t_bc,
        t_bc * dlnt_bc_dlnd,
        t_bc * dlnt_bc_dlnt,
        t_bc * dlnt_bc_dlnr,
        t_bc * dlnt_bc_dl,
    );
    let ln_t_bc_ad = wrap_surf_bc(
        ln_t_bc,
        dlnt_bc_dlnd,
        dlnt_bc_dlnt,
        dlnt_bc_dlnr,
        dlnt_bc_dl,
    );
    SurfBcAd {
        p_surf,
        t_surf,
        p_bc: p_bc_ad,
        ln_p_bc: ln_p_bc_ad,
        t_bc: t_bc_ad,
        ln_t_bc: ln_t_bc_ad,
    }
}

/// `wrap(x, val, ...)` with only the `lnd_00`, `lnT_00`, `lnR_00` and `L_00`
/// partials nonzero, as `get_PT_bc_ad` calls it (`hydro_eqns.f90:933-997`).
pub fn wrap_surf_bc(
    val: f64,
    dlnd00: f64,
    dlnt00: f64,
    dlnr00: f64,
    dl00: f64,
) -> StarAdOrder1 {
    crate::state::star_ad::wrap(&UnwrappedStarAd {
        val,
        dlnd_00: dlnd00,
        dln_t_00: dlnt00,
        dln_r_00: dlnr00,
        d_l_00: dl00,
        ..UnwrappedStarAd::default()
    })
}

/// `max(1d0, x)` for an `auto_diff_real_star_order1` value
/// (`auto_diff/private/auto_diff_real_star_order1_module.f90:1181-1187`):
/// the value is `Max(x%val, 1)` and the derivatives are
/// `x%d1Array*Heaviside(x%val - 1)` with `Heaviside(0) = 0.5`
/// (`auto_diff/private/support_functions.f90:59-68`).
fn max_one_ad(x: StarAdOrder1) -> StarAdOrder1 {
    StarAdOrder1::max_real_self(1.0, x)
}

/// `set_momentum_BC` (`star/private/hydro_eqns.f90:1070-1081`): the surface
/// row is the Riemann `du/dt` equation when `u_flag` and the hydrostatic or
/// `dv/dt` momentum equation otherwise, both with the surface pressure of
/// the outer boundary condition in force
/// ([`eval_surf_momentum_bc_pressure_ad`]).
pub fn set_momentum_bc(
    model: &mut StarModel,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    let p_surf = eval_surf_momentum_bc_pressure_ad(model);
    if model.controls.u_flag {
        crate::hydro::riemann_ad::do_surf_riemann_dudt_eqn(model, p_surf, sys)?;
        // `do_surf_Riemann_dudt_eqn` calls `do1_dudt_eqn` -> `setup_diffusion_source`,
        // which writes `s% dudt_RTI(1) = diffusion_source_ad%val/dm` unconditionally
        // (`star/private/hydro_eqns.f90:1076-1077`,
        // `star/private/hydro_riemann.f90:57, 125, 283`).
        if model.aux.dudt_rti.len() < model.nz {
            model.aux.dudt_rti.resize(model.nz, 0.0);
        }
        model.aux.dudt_rti[0] = crate::hydro::riemann_eqns::rti_dudt(model, 0);
        Ok(())
    } else {
        try_do_surf_momentum_eqn(model, p_surf, sys)
    }
}

/// `set_compression_BC` (`star/private/hydro_eqns.f90:1084-1099`): the
/// gradient of compression vanishes, which fixes the density of cell 1.
pub fn set_compression_bc(
    model: &StarModel,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    // Upstream reads `dxh_lnd(2)` and `lnd(2)` unconditionally, which is
    // outside the arrays for a one-cell model (#169, deferred #697).
    if model.nz < 2 {
        return Err(StarError::InvalidInput(String::from(
            "use_compression_outer_BC needs at least two cells: upstream reads cell 2 (star/private/hydro_eqns.f90:1093-1095; #169)",
        )));
    }
    let rho_1 = crate::hydro::momentum::wrap_d_00(model, 0);
    let rho_2 = crate::hydro::momentum::wrap_d_p1(model, 0);
    // `wrap_dxh_lnd(s, k)` (`auto_diff_support.f90:350-357`): value
    // `dxh_lnd(k)`, unit derivative with respect to `lnd(k)`.
    let dlnd_1 = StarAdOrder1::variable(model.aux.dxh_lnd[0], I_LND_00);
    let dlnd_2 =
        StarAdOrder1::variable(model.aux.dxh_lnd[1], I_LND_00).shift_p1();
    let resid = (rho_2 * dlnd_1 - rho_1 * dlnd_2) / model.dt;
    sys.save_eqn_residual(&model.layout, 0, model.layout.i_dv_dt, &resid);
    Ok(())
}

/// `set_fixed_vsurf_outer_BC` (`star/private/hydro_eqns.f90:1102-1121`).
pub fn set_fixed_vsurf_outer_bc(
    model: &StarModel,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    // `do_du_dt` is tested before `do_dv_dt` (`hydro_eqns.f90:1108-1111`).
    let vsurf_val = if model.controls.u_flag {
        model.u[0]
    } else if model.controls.v_flag {
        model.v[0]
    } else {
        return Err(StarError::InvalidInput(String::from(
            "set_fixed_vsurf_outer_BC requires u_flag or v_flag true (star/private/hydro_eqns.f90:1113-1115)",
        )));
    };
    // Upstream sets `csound_start(k)` for every cell before the solve
    // (`star/private/micro.f90:85-87`) and reads `csound_start(1)` at
    // `hydro_eqns.f90:1117`; an empty array means SPYRES's step-start
    // bookkeeping did not record it.
    let Some(&cs_start) = model.aux.csound_start.first() else {
        return Err(StarError::InvalidInput(String::from(
            "use_fixed_vsurf_outer_BC needs csound_start(1), which upstream sets before the solve (star/private/micro.f90:85-87, hydro_eqns.f90:1117)",
        )));
    };
    let vsurf = StarAdOrder1::variable(vsurf_val, I_V_00);
    let resid = (vsurf - model.controls.fixed_vsurf) / cs_start;
    sys.save_eqn_residual(&model.layout, 0, model.layout.i_dv_dt, &resid);
    Ok(())
}

/// Surface pressure and temperature boundary condition equations at `k = 0`
/// (`PT_eqns_surf` in `star/private/hydro_eqns.f90:728-1067`).
///
/// The pressure row is chosen by upstream's `if` chain at `:758-770`:
/// `use_compression_outer_BC`, then `use_zero_Pgas_outer_BC`, then
/// `use_fixed_Psurf_outer_BC`, then `use_fixed_vsurf_outer_BC`, and
/// otherwise `need_P_surf`, which writes the momentum boundary equation for
/// `use_momentum_outer_BC` and `set_Psurf_BC` otherwise (`:790-796`). Exactly
/// one of these writes row `0` of the pressure or momentum equation, and the
/// zone loop in [`assemble_henyey_system`] never writes that row again.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `use_fixed_vsurf_outer_BC`
/// without `u_flag` or `v_flag` (`:1113-1115`), for
/// `use_compression_outer_BC` with fewer than two cells, and for `RSP2_flag`
/// without `RSP2_use_L_eqn_at_surface` (upstream then never sets
/// `equ(i_equL, 1)`; #169, deferred #698). Returns
/// [`StarError::MicrophysicsError`] for non-finite boundary values, where
/// upstream calls `mesa_error` (`:870-887`, `:1026-1031`).
pub fn do_surf_bc_eqns(
    model: &mut StarModel,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    if model.nz == 0 {
        return Ok(());
    }
    let mut need_p_surf = false;
    if model.controls.use_compression_outer_bc {
        set_compression_bc(model, sys)?;
    } else if model.controls.use_zero_pgas_outer_bc
        || model.controls.use_fixed_psurf_outer_bc
    {
        set_momentum_bc(model, sys)?;
    } else if model.controls.use_fixed_vsurf_outer_bc {
        set_fixed_vsurf_outer_bc(model, sys)?;
    } else {
        need_p_surf = true;
    }

    // `star/private/hydro_eqns.f90:773-779`; `do_equL` always holds because
    // the layout assigns `i_equ_l` within `nvar`.
    let need_t_surf =
        !(model.controls.rsp2_flag || model.controls.use_rsp_l_eqn_outer_bc);

    let bc = get_pt_bc_ad(model);
    // `star/private/hydro_eqns.f90:854-855`: record `s% P_surf` and
    // `s% T_surf` from the evaluated boundary (`#1848`).
    model.p_surf = bc.p_surf;
    model.t_surf = bc.t_surf;
    // `star/private/hydro_eqns.f90:870-887`.
    if is_bad(bc.p_bc.val) {
        return Err(StarError::MicrophysicsError(format!(
            "PT_eqns_surf: bad P_bc ({}) (star/private/hydro_eqns.f90:870-877)",
            bc.p_bc.val
        )));
    }
    if is_bad(bc.t_bc.val) {
        return Err(StarError::MicrophysicsError(format!(
            "PT_eqns_surf: bad T_bc ({}) (star/private/hydro_eqns.f90:879-887)",
            bc.t_bc.val
        )));
    }

    if need_p_surf {
        if model.controls.use_momentum_outer_bc {
            set_momentum_bc(model, sys)?;
        } else {
            // `set_Psurf_BC` (`hydro_eqns.f90:1045-1067`).
            let ln_p1 = model.ln_peos_ad[0];
            let resid = (bc.ln_p_bc - ln_p1) / max_one_ad(ln_p1);
            sys.save_eqn_residual(
                &model.layout,
                0,
                model.layout.i_dv_dt,
                &resid,
            );
        }
    }

    // With RSP2 the cell-1 `equL` row is the RSP2 luminosity equation only
    // when `RSP2_use_L_eqn_at_surface` (`hydro_eqns.f90:250-251`); otherwise
    // upstream never sets `equ(i_equL, 1)`.
    if model.controls.rsp2_flag && !model.controls.rsp2.use_l_eqn_at_surface {
        return Err(StarError::InvalidInput(String::from(
            "RSP2_flag with RSP2_use_L_eqn_at_surface = .false.: upstream never sets equ(i_equL,1) (star/private/hydro_eqns.f90:250-251, 773-779; #169)",
        )));
    }
    if need_t_surf {
        // `set_Tsurf_BC` non-RSP2 branch (`hydro_eqns.f90:1020-1024`).
        let lnt_1 = StarAdOrder1::variable(model.ln_t[0], I_LNT_00);
        let resid = (bc.ln_t_bc - lnt_1) / max_one_ad(lnt_1);
        if is_bad(resid.val) {
            return Err(StarError::MicrophysicsError(format!(
                "set_Tsurf_BC: bad residual ({}) (star/private/hydro_eqns.f90:1026-1031)",
                resid.val
            )));
        }
        sys.save_eqn_residual(&model.layout, 0, model.layout.i_equ_l, &resid);
    }
    Ok(())
}

/// Fallible coupled nuclear burning and diffusive mixing equations for cell
/// `k` (`do1_chem_eqns` in `star/private/hydro_chem_eqns.f90:50-222`).
///
/// Matches upstream `hydro_chem_eqns.f90:114, 157`: the residual gates `dxdt_nuc`
/// on `do_burn && !doing_op_split_burn` while the Jacobian gates `d_dxdt_nuc_*`
/// terms on `do_burn` alone (because `net.f90:160-164` leaves `d_dxdt_nuc_*`
/// untouched for `op_split_burn` zones).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `xa_sub_xa_start` or `xa_start` has a
/// length incompatible with `xa`, or if `stop_for_bad_nums` aborts fatally on a
/// non-finite residual (`star/private/hydro_chem_eqns.f90:137-151`).
pub fn try_do1_chem_eqns(
    model: &StarModel,
    k: usize,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    let dt = model.dt;
    let dm_k = model.dm[k];

    let t_start_k = spyres_math::exp(model.ln_t_start[k]);
    let doing_op_split_burn = model.controls.op_split_burn
        && t_start_k >= model.controls.op_split_burn_min_t;
    let active_burn_val = model.controls.do_burn && !doing_op_split_burn;

    let sig_00 = if model.controls.do_mix && k > 0 {
        model.sig[k]
    } else {
        0.0
    };
    let sig_p1 = if model.controls.do_mix && k + 1 < nz {
        model.sig[k + 1]
    } else {
        0.0
    };
    // `set_dxdt_mix` (`star/private/mix_info.f90:2318-2345`).
    let dflux00_dxm1 = if k > 0 { -sig_00 } else { 0.0 };
    let dflux00_dx00 = if k > 0 { sig_00 } else { 0.0 };
    let (dfluxp1_dx00, dfluxp1_dxp1) = if k + 1 < nz {
        (-sig_p1, sig_p1)
    } else {
        (0.0, 0.0)
    };
    let d_dxdt_mix_dx00 = (dfluxp1_dx00 - dflux00_dx00) / dm_k;
    let d_dxdt_mix_dxm1 = -dflux00_dxm1 / dm_k;
    let d_dxdt_mix_dxp1 = dfluxp1_dxp1 / dm_k;

    if !model.xa_sub_xa_start.is_empty()
        && model.xa_sub_xa_start.len() != model.xa.len()
    {
        return Err(StarError::InvalidInput(format!(
            "do1_chem_eqns: xa_sub_xa_start len {} != xa len {}",
            model.xa_sub_xa_start.len(),
            model.xa.len()
        )));
    }
    let has_dx = model.xa_sub_xa_start.len() == model.xa.len();
    if !has_dx && model.xa_start.len() != model.xa.len() {
        return Err(StarError::InvalidInput(format!(
            "do1_chem_eqns: xa_start len {} != xa len {}",
            model.xa_start.len(),
            model.xa.len()
        )));
    }

    for j in 0..species {
        let kj = k * species + j;
        let i_var = model.layout.chem_var_index(j);
        let i_equ = i_var;
        let nuc_base = k * species * species + j * species;
        let x_scale_kj = sys.x_scale[k * sys.nvar + i_var];
        let eqn_scale =
            f_max_mesa(x_scale_kj / dt, model.controls.min_chem_eqn_scale);

        let x_00 = model.xa[kj];
        let f_00 = if k > 0 {
            sig_00 * (model.xa[(k - 1) * species + j] - x_00)
        } else {
            0.0
        };
        let f_p1 = if k + 1 < nz {
            sig_p1 * (x_00 - model.xa[(k + 1) * species + j])
        } else {
            0.0
        };
        let dxdt_mix = (f_00 - f_p1) / dm_k;
        let dxdt_nuc = if active_burn_val {
            model.dxdt_nuc[kj]
        } else {
            0.0
        };
        let dxdt_actual = if has_dx {
            model.xa_sub_xa_start[kj]
        } else {
            model.xa[kj] - model.xa_start[kj]
        } / dt;
        let residual = (dxdt_mix + dxdt_nuc - dxdt_actual) / eqn_scale;
        sys.equ[k * sys.nvar + i_equ] = residual;
        if is_bad(residual) && model.controls.stop_for_bad_nums {
            return Err(crate::solver::support::fatal_bad_num_error(
                "do1_chem_eqns",
                format!(
                    "bad residual ({residual}) at zone {k}, species {j} \
                     (star/private/hydro_chem_eqns.f90:137-151)"
                ),
            ));
        }

        // Partials in upstream order (`star/private/hydro_chem_eqns.f90`,
        // `do1_chem_eqns`, where `checking = .false.` at `:72`):
        // `e00(i, i, -1d0/eqn_scale/dt)`, then the burning partials, then the
        // mixing partials.
        sys.add_partial(k, i_equ, k, i_var, -1.0 / eqn_scale / dt);

        if model.controls.do_burn {
            for m in 0..species {
                let d_nuc = model.d_dxdt_nuc_dx[nuc_base + m];
                let dequ = d_nuc / eqn_scale;
                sys.add_partial(
                    k,
                    i_equ,
                    k,
                    model.layout.chem_var_index(m),
                    dequ,
                );
            }
            let (d_nuc_dlnd, d_nuc_dlnt) =
                model.aux.micro_cache.chem_nuc_dlnd_dlnt(model, k, j);
            sys.add_partial(
                k,
                i_equ,
                k,
                model.layout.i_lnd,
                d_nuc_dlnd / eqn_scale,
            );
            sys.add_partial(
                k,
                i_equ,
                k,
                model.layout.i_lnt,
                d_nuc_dlnt / eqn_scale,
            );
        }

        if model.controls.do_mix {
            let dequ00 = d_dxdt_mix_dx00 / eqn_scale;
            sys.add_partial(k, i_equ, k, i_var, dequ00);
            if k > 0 {
                let dequm1 = d_dxdt_mix_dxm1 / eqn_scale;
                sys.add_partial(k, i_equ, k - 1, i_var, dequm1);
            }
            if k + 1 < nz {
                let dequp1 = d_dxdt_mix_dxp1 / eqn_scale;
                sys.add_partial(k, i_equ, k + 1, i_var, dequp1);
            }
        }
    }
    Ok(())
}

/// Coupled nuclear burning and diffusive mixing equations for cell `k`
/// (`do1_chem_eqns` in `star/private/hydro_chem_eqns.f90:50-222`).
///
/// Combines start-of-step Lagrangian diffusive mixing $\sigma_k$ across faces
/// `k` and `k + 1` (gated by `do_mix` and `mix_factor`) with the
/// reaction-network abundance rates $\dot{X}_{\mathrm{nuc},j,k}$ and their
/// partial derivatives with respect to $(\ln\rho_k, \ln T_k, X_{m,k})$.
pub fn do1_chem_eqns(model: &StarModel, k: usize, sys: &mut HenyeySystem) {
    try_do1_chem_eqns(model, k, sys).expect("do1_chem_eqns");
}

/// Rejects the switches that `eval_equations` stops on
/// (`star/private/hydro_eqns.f90:82-83`, `star/private/evolve.f90:328-331`):
/// `u_flag` with `use_mass_corrections`, and `u_flag` with `v_flag`.
/// `use_other_surface_PT` (`:785,838`) is honoured:
/// [`crate::hydro::brunt_surf::eval_surf_bc`] calls the installed
/// `other_surface_PT` hook and [`get_pt_bc_ad`] keeps `T_surf` at the outer
/// face.
fn check_unported_eval_equ_switches(
    model: &StarModel,
) -> Result<(), StarError> {
    let c = &model.controls;
    if c.u_flag && c.use_mass_corrections {
        return Err(StarError::InvalidInput(String::from(
            "use_mass_corrections dP not supported with u_flag true (star/private/hydro_eqns.f90:82-83)",
        )));
    }
    // `star/private/evolve.f90:328-331`.
    if c.u_flag && c.v_flag {
        return Err(StarError::InvalidInput(String::from(
            "must not have both u_flag and v_flag at the same time (star/private/evolve.f90:328-331)",
        )));
    }
    Ok(())
}

/// `call s% other_energy_implicit(s% id, ierr)`
/// (`star/private/hydro_eqns.f90:141-149`): the installed hook, or upstream's
/// `default_other_energy_implicit`, which does nothing
/// (`star/other/other_energy_implicit.f90:30-43`). A failure sets
/// `retry_message` when it is empty and is returned.
fn call_other_energy_implicit(model: &mut StarModel) -> Result<(), StarError> {
    let Some(hook) = model.aux.other_energy_implicit.clone() else {
        return Ok(());
    };
    hook.apply(model).inspect_err(|_| {
        if model.retry_message.trim().is_empty() {
            model.retry_message = String::from("other_energy_implicit failed");
        }
    })
}

/// `call s% other_momentum_implicit(s% id, ierr)`
/// (`star/private/hydro_eqns.f90:151-159`): the installed hook, or upstream's
/// `default_other_momentum_implicit`, which does nothing
/// (`star/other/other_momentum_implicit.f90:30-40`). A failure sets
/// `retry_message` when it is empty and is returned.
fn call_other_momentum_implicit(
    model: &mut StarModel,
) -> Result<(), StarError> {
    let Some(hook) = model.aux.other_momentum_implicit.clone() else {
        return Ok(());
    };
    hook.apply(model).inspect_err(|_| {
        if model.retry_message.trim().is_empty() {
            model.retry_message =
                String::from("other_momentum_implicit failed");
        }
    })
}

/// Checks that the start-of-step arrays the equations read for every zone
/// cover all `nz` zones: `lnd_start`, `ln_t_start`, `ln_r_start` (`s% r_start`),
/// `lum_start`, `mlt_vc_old`, `v_start` with `v_flag`, `u_start` with `u_flag`,
/// and with `RSP2_flag` the `w_start`, `Ptrb_start` (`ptrb_start`),
/// `csound_start`, `Lt_start` and `energy_start` arrays, and with an
/// `alpha_RTI` variable the arrays `do1_dalpha_RTI_dt_eqn` reads. Upstream allocates
/// all of them with the model (`star/private/alloc.f90`) and sets them at the
/// start of the step (`set_start_of_step_info` and `set_basic_vars`,
/// `star/private/hydro_vars.f90:719-744`; `mlt_vc_old` in `new_generation`,
/// `star/private/evolve_support.f90:58`), so a missing value has no upstream
/// counterpart. The equation routines index them directly; this is their
/// single check per evaluation, run by [`assemble_henyey_system`], at the
/// start of the solver and before the `RSP2` variables are set.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] naming the short array.
pub(crate) fn check_start_of_step_arrays(
    model: &StarModel,
) -> Result<(), StarError> {
    let nz = model.nz;
    let c = &model.controls;
    let rsp = &model.aux.rsp;
    let layout = &model.layout;
    let rti = layout.i_alpha_rti.is_some();
    let aux = &model.aux;
    let nvh = layout.nvar_hydro.max(1);
    let checks: [(&str, usize, bool); 28] = [
        ("lnd_start", model.lnd_start.len(), true),
        ("ln_t_start", model.ln_t_start.len(), true),
        ("ln_r_start", model.ln_r_start.len(), true),
        ("lum_start", model.lum_start.len(), true),
        ("peos_start", model.peos_start.len(), true),
        ("energy_start", model.energy_start.len(), true),
        ("non_nuc_neu_start", model.non_nuc_neu_start.len(), true),
        ("mlt_vc_old", model.aux.mlt_vc_old.len(), true),
        (
            "v_start",
            model.v_start.len(),
            c.v_flag || layout.i_v.is_some(),
        ),
        (
            "u_start",
            model.u_start.len(),
            c.u_flag || layout.i_u.is_some(),
        ),
        (
            "w_start",
            rsp.w_start.len(),
            c.rsp2_flag || layout.i_w.is_some(),
        ),
        ("ptrb_start", rsp.ptrb_start.len(), c.rsp2_flag),
        ("csound_start_rsp", rsp.csound_start_rsp.len(), c.rsp2_flag),
        ("lt_start", rsp.lt_start.len(), c.rsp2_flag),
        ("eq_ad", aux.eq_ad.len(), c.rsp2_flag),
        ("uq_ad", aux.uq_ad.len(), c.rsp2_flag && c.v_flag),
        ("w_div_wc", aux.w_div_wc.len(), layout.i_w_div_wc.is_some()),
        (
            "mass_correction",
            aux.mass_correction.len(),
            c.use_mass_corrections,
        ),
        // `do1_dalpha_RTI_dt_eqn` (`star/private/hydro_alpha_rti_eqns.f90:66-154`) and
        // stored start-of-step density/radius (`#1349`).
        (
            "rho_start",
            aux.rho_start.len(),
            rti || (c.using_velocity_time_centering
                && c.include_p_in_velocity_time_centering
                && c.mlt_pturb_factor > 0.0),
        ),
        (
            "r_start",
            aux.r_start.len(),
            rti || c.using_velocity_time_centering
                || layout.i_dlnr_dt.is_some(),
        ),
        ("csound_start", aux.csound_start.len(), rti),
        ("alpha_rti_start", aux.alpha_rti_start.len(), rti),
        ("dxh_alpha_rti", aux.dxh_alpha_rti.len(), rti),
        ("sig_rti", aux.sig_rti.len(), rti),
        ("dpdr_drhodr_info", aux.dpdr_drhodr_info.len(), rti),
        (
            "source_plus_alpha_rti",
            aux.source_plus_alpha_rti.len(),
            rti,
        ),
        (
            "source_minus_alpha_rti",
            aux.source_minus_alpha_rti.len(),
            rti,
        ),
        // `xh_start` is the solver's start (`solver_dx = xh - xh_start`,
        // `star/private/struct_burn_mix.f90:555-559`) and, for
        // `alpha_RTI`, sets `x_scale` (`star/private/solver_support.f90:58-64`).
        ("xh_start", model.xh_start.len() / nvh, true),
    ];
    for (name, len, needed) in checks {
        if needed && len < nz {
            return Err(StarError::InvalidInput(format!(
                "{name} has {len} entries for nz = {nz}; the equations read \
                 it at every zone"
            )));
        }
    }
    Ok(())
}

/// Assembles the coupled 1D Henyey residual vector and scaled block-tridiagonal
/// Jacobian blocks into `sys` from the current microphysical and [`StarAdOrder1`]
/// fields on `model` without re-running `set_hydro_vars` or `eval_eps_grav`.
///
/// # Errors
/// Returns [`StarError`] if the continuity volume equation encounters a
/// non-positive trial shell volume.
pub fn assemble_henyey_system(
    model: &mut StarModel,
    include_chem: bool,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    check_start_of_step_arrays(model)?;
    let nz = model.nz;
    let nvar = model.layout.nvar(include_chem);
    sys.nvar = nvar;
    sys.nz = nz;
    compute_x_scale_into(model, include_chem, &mut sys.x_scale);
    sys.equ.clear();
    sys.equ.resize(nz * nvar, 0.0);
    let blk_len = nz * nvar * nvar;
    sys.lblk.clear();
    sys.lblk.resize(blk_len, 0.0);
    sys.dblk.clear();
    sys.dblk.resize(blk_len, 0.0);
    sys.ublk.clear();
    sys.ublk.resize(blk_len, 0.0);

    check_unported_eval_equ_switches(model)?;
    crate::hydro::energy::capture_pvsc_start(model);

    model.aux.ergs_error.resize(nz, 0.0);
    model.aux.dvdt_drag.resize(nz, 0.0);
    model.aux.fdotv_drag_energy.resize(nz, 0.0);
    model.aux.dedt_rti.resize(nz, 0.0);
    model.aux.dudt_rti.resize(nz, 0.0);
    // `if (s% drag_coefficient > 0) s% dvdt_drag(1) = 0`: the surface face's
    // momentum row is the boundary condition (`hydro_eqns.f90:750-755`).
    if model.controls.drag_coefficient > 0.0 && nz > 0 {
        model.aux.dvdt_drag[0] = 0.0;
    }
    let mut tot_e_equ_err = 0.0_f64;
    for k in 0..nz {
        do1_density_eqn(model, k, sys)?;
        // Row `0` of the momentum equation is the surface boundary
        // condition written by `do_surf_bc_eqns` after this loop
        // (`star/private/hydro_eqns.f90:176`: `if (k > 1)`).
        if k > 0 {
            if model.controls.u_flag {
                crate::hydro::riemann_ad::do1_riemann_momentum_eqn(
                    model, k, sys,
                )?;
            } else {
                try_do1_momentum_eqn(model, k, sys)?;
            }
        }
        if !model.controls.rsp2_flag {
            crate::hydro::temperature::store_flux_limit_record(model, k);
            try_do1_temperature_eqn(model, k, sys)?;
        }
        // `dedt`, `dL_dm`, ... are stored as far as the call got, as
        // `get1_energy_eqn` does (`hydro_energy.f90:86-99, 462-465`).
        let mut stores = crate::hydro::energy::EnergyEqnStores::default();
        let ergs_res = crate::hydro::energy::do1_energy_eqn_stored(
            model,
            k,
            include_chem,
            sys,
            &mut stores,
        );
        stores.store(model, k);
        let ergs_k = ergs_res?;
        model.aux.ergs_error[k] = ergs_k;
        model.aux.fdotv_drag_energy[k] =
            crate::hydro::energy::fdotv_drag_energy_value(model, k);
        tot_e_equ_err += ergs_k;
        // `s% dedt_RTI(k) = diffusion_eps_ad%val` in `setup_RTI_diffusion`
        // (`star/private/hydro_energy.f90:351`) and
        // `s% dudt_RTI(k) = diffusion_source_ad%val/dm` in `do1_dudt_eqn`
        // (`star/private/hydro_eqns.f90:176-178`,
        // `star/private/hydro_riemann.f90:283`) execute unconditionally wrt
        // `RTI_flag`, zeroing the arrays when RTI diffusion is inactive.
        model.aux.dedt_rti[k] =
            crate::hydro::energy::setup_rti_diffusion(model, k).val;
        if k > 0 && model.controls.u_flag {
            model.aux.dudt_rti[k] =
                crate::hydro::riemann_eqns::rti_dudt(model, k);
        }
        if model.layout.i_dlnr_dt.is_some() {
            do1_radius_eqn(model, k, sys)?;
        }
        // `do_alpha_RTI = (i_alpha_RTI > 0 .and. i_alpha_RTI <= nvar)`
        // (`star/private/hydro_eqns.f90:107, 202-208`).
        if model.layout.i_alpha_rti.is_some() {
            crate::hydro::rti::do1_dalpha_rti_dt_eqn(model, k, sys)?;
        }
        // `if (do_w_div_wc) call do1_w_div_wc_eqn(s, k, nvar, op_err)`
        // (`star/private/hydro_eqns.f90:108, 210-216`).
        if model.layout.i_equ_w_div_wc.is_some() {
            crate::hydro::rotation::do1_w_div_wc_eqn(model, k, sys);
        }
        // `if (do_j_rot) call do1_dj_rot_dt_eqn(s, k, nvar, op_err)`
        // (`star/private/hydro_eqns.f90:109, 218-224`).
        if let (Some(ij), Some(ieq)) =
            (model.layout.i_j_rot, model.layout.i_dj_rot_dt)
        {
            if ij < sys.nvar {
                let ctx =
                    crate::hydro::solver_support_unwired::DjRotDtContext {
                        i_dj_rot_dt: ieq,
                        i_j_rot: ij,
                        j_flux: &model.aux.j_flux,
                        j_rot_start: &model.aux.j_rot_start,
                        total_abs_angular_momentum: model
                            .aux
                            .total_abs_angular_momentum,
                    };
                crate::hydro::solver_support_unwired::do1_dj_rot_dt_eqn(
                    model, k, sys, &ctx,
                );
            }
        }
        if include_chem {
            try_do1_chem_eqns(model, k, sys)?;
        }
    }
    model.aux.step_hist.tot_e_equ_err = tot_e_equ_err;
    if model.controls.rsp2_flag {
        crate::rsp::rsp2_ad::eval_and_save_rsp2_eqns(model, sys)?;
    }
    // `PT_eqns_surf` runs after the cell loop, only when every cell equation
    // succeeded and the surface cell is in the evaluated range
    // (`star/private/hydro_eqns.f90:279-285`: `ierr == 0 .and. nzlo == 1`);
    // a cell error returns above, and this assembly always covers every
    // cell. Its `get_PT_bc_ad` calls `set_Teff_info_for_eqns` and so
    // `get_surf_PT` on every evaluation of the equations (`:770, 838`), with
    // the current `xa`, `opacity`, `L` and `r`. Values cached from the last
    // `set_vars` miss changes made after it, such as `relax_composition`'s
    // `adjust_model` (`star/private/relax.f90:4064-4066, 434-511`). The cell
    // equations read none of the values it writes, and it writes rows the
    // cell equations do not, so the order changes nothing on a successful
    // evaluation.
    crate::hydro::brunt_surf::eval_surf_bc(model)?;
    do_surf_bc_eqns(model, sys)?;
    Ok(())
}

/// Evaluates microphysics (`set_hydro_vars`), gravitational energy generation
/// (`eval_eps_grav`), and all coupled 1D Henyey residual equations and scaled
/// block-tridiagonal Jacobian blocks in place into `sys` (`eval_equations` in
/// `star/private/hydro_eqns.f90:91-265`).
///
/// # Errors
/// Returns [`StarError`] if microphysics or volume equation evaluation fails.
pub fn eval_henyey_equations_into(
    model: &mut StarModel,
    include_chem: bool,
    sys: &mut HenyeySystem,
) -> Result<(), StarError> {
    // `eval_equations` skips `set_solver_vars` before the first iteration
    // (`star/private/solver_support.f90:108-118`); every later evaluation
    // sets the variables, so the flag is restored here.
    // The net is evaluated with its full Jacobian whether or not abundances
    // are solved for: upstream calls `net_get` with `just_dxdt = .false.`
    // (`star/private/net.f90:245-246`). With `just_dxdt` the net returns
    // before `d_eps_nuc_dT` and `d_eps_nuc_dRho` are formed
    // (`net/private/net_eval.f90:384-397`), which drops them from the
    // structure-only energy equation (`do_chem = .false.`, as while relaxing).
    check_unported_eval_equ_switches(model)?;
    if model.aux.need_to_setvars {
        set_hydro_vars(model, false, false)?;
    }
    model.aux.need_to_setvars = true;
    // `star/private/hydro_eqns.f90:85-92`: update Riemann face states before
    // assembling `u_flag` momentum and energy equations.
    if model.controls.u_flag {
        crate::hydro::riemann_ad::do_uface_and_pface(model)?;
    }
    // `star/private/hydro_eqns.f90:131-137`: revise EOS composition partials
    // for PC/Skye/ideal zones before assembling energy and momentum equations.
    if model.controls.misc.fix_d_eos_dxa_partials {
        crate::micro::micro::fix_d_eos_dxa_partials(model)?;
    }
    // `star/private/hydro_eqns.f90:141-149`.
    if model.controls.misc.use_other_energy_implicit {
        call_other_energy_implicit(model)?;
    }
    // `star/private/hydro_eqns.f90:151-159`.
    if model.controls.use_other_momentum_implicit {
        call_other_momentum_implicit(model)?;
    }
    // `star/private/hydro_eqns.f90:227-230` and
    // `star/private/hydro_energy.f90:394-416`: evaluate `eps_grav` only when
    // the energy equation uses the `eps_grav` form; zero it otherwise.
    let uses_eps_grav = crate::hydro::energy::eps_grav_form(model);
    if uses_eps_grav {
        eval_eps_grav(model)?;
    } else {
        model.eps_grav_ad.fill(StarAdOrder1::ZERO);
        model.aux.d_eps_grav_dx.fill(0.0);
    }
    assemble_henyey_system(model, include_chem, sys)
}

/// Evaluates microphysics (`set_hydro_vars`), gravitational energy generation
/// (`eval_eps_grav`), and returns a newly allocated [`HenyeySystem`].
///
/// # Errors
/// Returns [`StarError`] if microphysics or volume equation evaluation fails.
pub fn eval_henyey_equations(
    model: &mut StarModel,
    include_chem: bool,
) -> Result<HenyeySystem, StarError> {
    let mut sys = HenyeySystem::new(0, 0, Vec::new());
    eval_henyey_equations_into(model, include_chem, &mut sys)?;
    Ok(sys)
}

#[cfg(test)]
#[path = "../unit_tests/inline/hydro_eqns.rs"]
mod tests;
