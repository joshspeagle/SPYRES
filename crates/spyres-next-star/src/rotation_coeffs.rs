// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotational mixing coefficients (`#2225`, rotation step 3): MESA
//! `26.4.1`'s `set_rotation_mixing_info`
//! (`star/private/rotation_mix_info.f90:47-1369`; Heger, Langer & Woosley
//! 2000; Spruit 2002, with S.-C. Yoon's 2003 changes) and the part of
//! `update_rotation_mixing_info` (`star/private/mix_info.f90:1561-1745`)
//! that turns them into the composition coefficient `D_mix` and the
//! angular-momentum viscosities `am_nu_*` read by [`crate::omega_mix`].
//!
//! Every array is per face, surface first (`0..nz`, MESA's `1..nz`); cell
//! quantities are interpolated to faces by mass as MESA does (`setup`,
//! `:476-532`). Diffusion coefficients and viscosities are in cm^2 s^-1.
//! The arithmetic follows MESA's order, with its `max`/`min` argument
//! order (which decides what a NaN operand gives) and the correctly
//! rounded `pow`, `log` and `log10` of `spyres-math` in place of MESA's
//! CRMATH.
//!
//! Refused, by name, where [`RotMixControls::check`] reads the settings:
//! `am_nu_rot_flag` (and with it `smooth_am_nu_rot`),
//! `set_uniform_am_nu_non_rot`, `set_min_am_nu_non_rot`, `use_other_am_mixing`,
//! and `D_omega_flag` without `use_D_omega_for_am_nu_rot`.

// Local names follow MESA's (`xmagq0`, `ris_1`, ...).
#![allow(clippy::similar_names)]

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{
    MixingType, BOLTZ_SIGMA, CLIGHT, CRAD, LN10, L_SUN, M_SUN, ONE_THIRD, PI,
    PI4, R_SUN,
};
use spyres_math::{log, log10, pow, pow2, pow3, pow4, pow5, pow6, pow7};

/// Critical Richardson number (`Ri_crit`, `rotation_mix_info.f90:35`).
const RI_CRIT: f64 = 0.25;
/// Critical Reynolds number (`R_crit`, `:36`).
const R_CRIT: f64 = 2500.0;

/// The controls `set_rotation_mixing_info` and the `am_nu` assembly read,
/// with MESA's names (`star/defaults/controls.defaults`).
#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs, clippy::struct_excessive_bools)]
pub struct RotMixControls {
    pub d_dsi_factor: f64,
    pub d_sh_factor: f64,
    pub d_ssi_factor: f64,
    pub d_es_factor: f64,
    pub d_gsf_factor: f64,
    pub d_st_factor: f64,
    pub d_visc_factor: f64,
    /// The raw `am_nu_*_factor` settings; negative means "use the matching
    /// `D_*_factor`" (`mix_info.f90:1680-1686`).
    pub am_nu_dsi_factor: f64,
    pub am_nu_sh_factor: f64,
    pub am_nu_ssi_factor: f64,
    pub am_nu_es_factor: f64,
    pub am_nu_gsf_factor: f64,
    pub am_nu_st_factor: f64,
    pub am_nu_visc_factor: f64,
    pub am_nu_factor: f64,
    pub am_nu_non_rotation_factor: f64,
    pub am_nu_omega_rot_factor: f64,
    pub am_nu_omega_non_rot_factor: f64,
    pub am_nu_j_rot_factor: f64,
    pub am_nu_j_non_rot_factor: f64,
    pub am_d_mix_factor: f64,
    pub am_gradmu_factor: f64,
    pub skip_rotation_in_convection_zones: bool,
    pub clip_d_limit: f64,
    pub st_angsml: f64,
    pub st_angsmt: f64,
    pub d_omega_flag: bool,
    pub use_d_omega_for_am_nu_rot: bool,
    pub d_omega_mixing_rate: f64,
    pub d_omega_mixing_across_convection_boundary: bool,
    pub max_q_for_d_omega_zero_in_convection_region: f64,
    pub d_mix_rotation_max_log_t_full_on: f64,
    pub d_mix_rotation_min_log_t_full_off: f64,
    pub d_mix_rotation_min_tau_full_on: f64,
    pub d_mix_rotation_min_tau_full_off: f64,
    pub stop_for_bad_nums: bool,
    /// `smooth_D_DSI`, `smooth_D_SH`, `smooth_D_SSI`, `smooth_D_ES`,
    /// `smooth_D_GSF`, `smooth_D_ST`, `smooth_nu_ST` and `smooth_D_omega`
    /// (default `0`, none): the half-width in faces of MESA's binomial
    /// smoothing of each coefficient after it is formed
    /// (`smooth_for_rotation`, `rotation_mix_info.f90:1126-1134`); a
    /// value `<= 0` leaves it.
    pub smooth: RotSmooth,
}

/// The half-widths of [`RotMixControls::smooth`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct RotSmooth {
    pub d_dsi: i64,
    pub d_sh: i64,
    pub d_ssi: i64,
    pub d_es: i64,
    pub d_gsf: i64,
    pub d_st: i64,
    pub nu_st: i64,
    pub d_omega: i64,
}

/// `smooth_for_rotation(s, v, width)` (`rotation_mix_info.f90:1126-1134`):
/// `weighted_smoothing` over `2 width + 1` faces with `preserve_sign =
/// .false.`, nothing for `width <= 0`.
fn smooth_for_rotation(v: &mut [f64], width: i64) {
    if let Ok(ns) = usize::try_from(width) {
        if ns > 0 {
            crate::ledoux::weighted_smoothing(v, ns);
        }
    }
}

impl Default for RotMixControls {
    /// MESA `26.4.1`'s defaults (`controls.defaults:3608-4247`,
    /// `star_job.defaults:1836`).
    fn default() -> Self {
        Self {
            d_dsi_factor: 0.0,
            d_sh_factor: 0.0,
            d_ssi_factor: 0.0,
            d_es_factor: 0.0,
            d_gsf_factor: 0.0,
            d_st_factor: 0.0,
            d_visc_factor: 0.0,
            am_nu_dsi_factor: -1.0,
            am_nu_sh_factor: -1.0,
            am_nu_ssi_factor: -1.0,
            am_nu_es_factor: -1.0,
            am_nu_gsf_factor: -1.0,
            am_nu_st_factor: -1.0,
            am_nu_visc_factor: 1.0,
            am_nu_factor: 1.0,
            am_nu_non_rotation_factor: 1.0,
            am_nu_omega_rot_factor: 1.0,
            am_nu_omega_non_rot_factor: 1.0,
            am_nu_j_rot_factor: 0.0,
            am_nu_j_non_rot_factor: 0.0,
            am_d_mix_factor: 0.0,
            am_gradmu_factor: 0.05,
            skip_rotation_in_convection_zones: false,
            clip_d_limit: 0.0,
            st_angsml: 1e-3,
            st_angsmt: 0.2,
            d_omega_flag: false,
            use_d_omega_for_am_nu_rot: true,
            d_omega_mixing_rate: 1.0,
            d_omega_mixing_across_convection_boundary: false,
            max_q_for_d_omega_zero_in_convection_region: 0.8,
            d_mix_rotation_max_log_t_full_on: 9.4,
            d_mix_rotation_min_log_t_full_off: 9.5,
            d_mix_rotation_min_tau_full_on: 0.0,
            d_mix_rotation_min_tau_full_off: 0.0,
            stop_for_bad_nums: false,
            smooth: RotSmooth::default(),
        }
    }
}

/// Per-face inputs, MESA's `s%` arrays at the call (`nz` each). Cell
/// arrays (`rho` .. `non_nuc_neu`, `dm`, `dq`, `rmid`) are per cell.
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct RotMixInput<'a> {
    pub r: &'a [f64],
    pub m: &'a [f64],
    pub q: &'a [f64],
    pub lum: &'a [f64],
    pub j_rot: &'a [f64],
    pub omega: &'a [f64],
    pub grad_t: &'a [f64],
    pub grada_face: &'a [f64],
    pub grav: &'a [f64],
    pub cgrav: &'a [f64],
    pub grad_density: &'a [f64],
    pub grad_temperature: &'a [f64],
    pub smoothed_brunt_b: &'a [f64],
    pub mixing_type: &'a [MixingType],
    pub tau: &'a [f64],
    pub ln_t: &'a [f64],
    pub rho: &'a [f64],
    pub t: &'a [f64],
    pub peos: &'a [f64],
    pub csound: &'a [f64],
    pub cp: &'a [f64],
    pub cv: &'a [f64],
    pub chi_rho: &'a [f64],
    pub chi_t: &'a [f64],
    pub abar: &'a [f64],
    pub zbar: &'a [f64],
    pub opacity: &'a [f64],
    pub gamma1: &'a [f64],
    pub eps_nuc: &'a [f64],
    pub eps_nuc_neu_total: &'a [f64],
    pub non_nuc_neu: &'a [f64],
    pub dm: &'a [f64],
    pub dq: &'a [f64],
    /// `D_mix` before rotation (`D_mix_non_rotation`, cm^2 s^-1).
    pub d_mix_non_rotation: &'a [f64],
    pub r_center: f64,
    pub dt: f64,
    /// `s% mstar_old` (g), for the ST time smoothing.
    pub mstar_old: f64,
}

/// What the ST time smoothing reads of the previous step
/// (`rotation_mix_info.f90:162-189`): `prev_mesh_dq`,
/// `prev_mesh_D_ST_start`, `prev_mesh_nu_ST_start` on the previous mesh,
/// and whether it applies (`prev_mesh_have_ST_start_info`, not
/// `doing_relax`, not `doing_first_model_of_run`).
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct StPrevious<'a> {
    pub dq: &'a [f64],
    pub d_st_start: &'a [f64],
    pub nu_st_start: &'a [f64],
    pub active: bool,
}

/// The outputs, MESA's `s%` arrays after `update_rotation_mixing_info`.
#[derive(Debug, Clone, Default)]
#[allow(missing_docs)]
pub struct RotMix {
    pub d_visc: Vec<f64>,
    pub d_dsi: Vec<f64>,
    pub d_sh: Vec<f64>,
    pub d_ssi: Vec<f64>,
    pub d_es: Vec<f64>,
    pub d_gsf: Vec<f64>,
    pub d_st: Vec<f64>,
    pub nu_st: Vec<f64>,
    pub dynamo_b_r: Vec<f64>,
    pub dynamo_b_phi: Vec<f64>,
    pub omega_shear: Vec<f64>,
    pub richardson_number: Vec<f64>,
    pub domega_dlnr: Vec<f64>,
    pub d_omega: Vec<f64>,
    pub d_mix_rotation: Vec<f64>,
    /// `D_mix_non_rotation + D_mix_rotation` from face 2 on; face 1 keeps
    /// `D_mix_non_rotation` (`mix_info.f90:1597-1631`).
    pub d_mix: Vec<f64>,
    pub am_nu_non_rot: Vec<f64>,
    pub am_nu_rot: Vec<f64>,
    pub am_nu_omega: Vec<f64>,
    pub am_nu_j: Vec<f64>,
}

impl RotMixControls {
    /// Refuses the settings not ported, by name.
    ///
    /// # Errors
    /// The first refused setting.
    pub fn check(&self, unported: &[(&str, bool)]) -> Result<(), String> {
        if self.d_omega_flag && !self.use_d_omega_for_am_nu_rot {
            return Err("rotation mixing: D_omega_flag without \
                        use_D_omega_for_am_nu_rot is not ported \
                        (mix_info.f90:1660-1676)"
                .into());
        }
        for (name, on) in unported {
            if *on {
                return Err(format!("rotation mixing: {name} is not ported"));
            }
        }
        Ok(())
    }
}

/// MESA's `sign(a, b)`: `|a|` with the sign of `b`, `-0.0` positive.
fn fsign(a: f64, b: f64) -> f64 {
    if b < 0.0 {
        -a.abs()
    } else {
        a.abs()
    }
}

fn is_bad(x: f64) -> bool {
    !x.is_finite()
}

fn zero_if_convective(mt: &[MixingType], dc: &mut [f64]) {
    for (d, t) in dc.iter_mut().zip(mt) {
        if *t == MixingType::ConvectiveMixing {
            *d = 0.0;
        }
    }
}

fn zero_if_tiny(limit: f64, dc: &mut [f64]) {
    for d in dc.iter_mut() {
        if *d < limit {
            *d = 0.0;
        }
    }
}

/// Face quantities of `setup` (`rotation_mix_info.f90:431-724`).
struct Setup {
    csound: Vec<f64>,
    rho: Vec<f64>,
    t: Vec<f64>,
    cp: Vec<f64>,
    cv: Vec<f64>,
    abar: Vec<f64>,
    zbar: Vec<f64>,
    opacity: Vec<f64>,
    delta: Vec<f64>,
    gradt_sub_grada: Vec<f64>,
    scale_height: Vec<f64>,
    dr: Vec<f64>,
    drho_dr: Vec<f64>,
    drho_dr_ad: Vec<f64>,
    dr2omega: Vec<f64>,
    h_t: Vec<f64>,
    hj: Vec<f64>,
    dlnr_domega: Vec<f64>,
    t_dyn: Vec<f64>,
    ri_mu: Vec<f64>,
    ri_t: Vec<f64>,
    ve0: Vec<f64>,
    ve_mu: Vec<f64>,
    n2: Vec<f64>,
    n2_mu: Vec<f64>,
    kap_cond: Option<Vec<f64>>,
}

/// `setup`, also writing `D_visc`, `domega_dlnR`, `omega_shear` and
/// `richardson_number` into `out`.
#[allow(clippy::too_many_lines)]
fn setup(
    x: &RotMixInput,
    c: &RotMixControls,
    kap_cond: &dyn Fn(f64, f64, f64) -> Result<f64, String>,
    out: &mut RotMix,
) -> Result<Setup, String> {
    let nz = x.r.len();
    let f_mu = c.am_gradmu_factor;
    let (r, m, omega) = (x.r, x.m, x.omega);
    let z = || vec![0.0_f64; nz];
    let (mut eps_nuc, mut csound, mut rho, mut t, mut p) =
        (z(), z(), z(), z(), z());
    let (mut cp, mut cv, mut chi_rho, mut abar, mut zbar, mut opacity) =
        (z(), z(), z(), z(), z(), z());
    let (mut gamma1, mut mu_alt, mut delta, mut l_neu) = (z(), z(), z(), z());
    // Interpolate by mass to the faces (`:476-532`).
    let mut enu00 = x.eps_nuc_neu_total[0] + x.non_nuc_neu[0];
    let mut eps_nuc00 = x.eps_nuc[0];
    eps_nuc[0] = eps_nuc00;
    csound[0] = x.csound[0];
    rho[0] = x.rho[0];
    t[0] = x.t[0];
    p[0] = x.peos[0];
    cp[0] = x.cp[0];
    cv[0] = x.cv[0];
    chi_rho[0] = x.chi_rho[0];
    abar[0] = x.abar[0];
    zbar[0] = x.zbar[0];
    opacity[0] = x.opacity[0];
    gamma1[0] = x.gamma1[0];
    mu_alt[0] = x.abar[0] / (1.0 + x.zbar[0]);
    delta[0] = x.chi_t[0] / x.chi_rho[0];
    l_neu[0] = enu00 * x.dm[0];
    let lerp = |a: &[f64], k: usize, alfa: f64, beta: f64| {
        alfa * a[k] + beta * a[k - 1]
    };
    for k in 1..nz {
        let alfa = x.dq[k - 1] / (x.dq[k - 1] + x.dq[k]);
        let beta = 1.0 - alfa;
        enu00 = x.eps_nuc_neu_total[k] + x.non_nuc_neu[k];
        let eps_nucm1 = eps_nuc00;
        eps_nuc00 = x.eps_nuc[k];
        eps_nuc[k] = alfa * eps_nuc00 + beta * eps_nucm1;
        csound[k] = lerp(x.csound, k, alfa, beta);
        rho[k] = lerp(x.rho, k, alfa, beta);
        t[k] = lerp(x.t, k, alfa, beta);
        p[k] = lerp(x.peos, k, alfa, beta);
        cp[k] = lerp(x.cp, k, alfa, beta);
        cv[k] = lerp(x.cv, k, alfa, beta);
        chi_rho[k] = lerp(x.chi_rho, k, alfa, beta);
        abar[k] = lerp(x.abar, k, alfa, beta);
        zbar[k] = lerp(x.zbar, k, alfa, beta);
        opacity[k] = lerp(x.opacity, k, alfa, beta);
        gamma1[k] = lerp(x.gamma1, k, alfa, beta);
        mu_alt[k] = alfa * x.abar[k] / (1.0 + x.zbar[k])
            + beta * x.abar[k - 1] / (1.0 + x.zbar[k - 1]);
        delta[k] = alfa * x.chi_t[k] / x.chi_rho[k]
            + beta * x.chi_t[k - 1] / x.chi_rho[k - 1];
        l_neu[k] = enu00 * x.dm[k] + l_neu[k - 1];
    }
    let (mut gradt_sub_grada, mut scale_height) = (z(), z());
    for i in 0..nz {
        let g = x.grad_t[i] - x.grada_face[i];
        gradt_sub_grada[i] = fsign(f_max_mesa(g.abs(), 1e-99), g);
        scale_height[i] = p[i] * r[i] * r[i] / (x.cgrav[i] * m[i] * rho[i]);
        let scale_height2 = (p[i] / x.cgrav[i]).sqrt() / rho[i];
        if scale_height2 < scale_height[i] {
            scale_height[i] = scale_height2;
        }
    }
    // Differences at the faces (`:546-571`).
    let (mut d_rho, mut dr, mut d_pressure, mut d_j_rot, mut domega) =
        (z(), z(), z(), z(), z());
    for i in 1..nz - 1 {
        d_rho[i] = rho[i - 1] - rho[i];
        dr[i] = f_max_mesa(0.5 * (r[i - 1] - r[i + 1]), 1.0);
        d_pressure[i] = f_min_mesa(p[i - 1] - p[i], -1e-10);
        d_j_rot[i] = x.j_rot[i - 1] - x.j_rot[i];
        domega[i] = 0.5 * (omega[i - 1] - omega[i + 1]);
    }
    dr[0] = f_max_mesa(r[0] - r[1], 1.0);
    dr[nz - 1] = r[nz - 1] - x.r_center;
    let (mut drho_dr, mut drho_dr_ad, mut dr2omega, mut domega_dlnr) =
        (z(), z(), z(), z());
    let (mut h_t, mut hj) = (z(), z());
    for i in 1..nz - 1 {
        drho_dr[i] = d_rho[i] / dr[i];
        drho_dr_ad[i] = rho[i] * d_pressure[i] / (p[i] * gamma1[i] * dr[i]);
        // d(r^2 omega)^2/dr using i = (2/3) r^2 (`:577`).
        dr2omega[i] = 4.5 * x.j_rot[i] * d_j_rot[i] / dr[i];
        domega_dlnr[i] = domega[i] * r[i] / dr[i];
        h_t[i] = if x.grad_t[i] > 1e-20 {
            scale_height[i] / x.grad_t[i]
        } else {
            scale_height[i]
        };
        hj[i] = if d_j_rot[i].abs() > 0.0 {
            x.j_rot[i] * dr[i] / d_j_rot[i]
        } else {
            0.0
        };
    }
    h_t[0] = h_t[1];
    h_t[nz - 1] = h_t[nz - 2];
    hj[0] = hj[1];
    hj[nz - 1] = hj[nz - 2];
    let (mut n2, mut n2_mu) = (z(), z());
    for i in 0..nz {
        let (dlnrho_dlnp, dlnt_dlnp) =
            (x.grad_density[i], x.grad_temperature[i]);
        n2[i] =
            -(x.grav[i] * (1.0 / gamma1[i] - dlnrho_dlnp) / scale_height[i]);
        n2_mu[i] = -(x.grav[i] / scale_height[i]
            * (1.0 / chi_rho[i] - delta[i] * dlnt_dlnp - dlnrho_dlnp));
    }
    // Safe inverse of domega/dlnR (`:628-632`) and the shear (`:634-639`).
    let mut dlnr_domega = z();
    for i in 1..nz - 1 {
        dlnr_domega[i] = fsign(
            1.0 / f_max_mesa(domega_dlnr[i].abs(), 1e-30),
            domega_dlnr[i],
        );
    }
    for k in 1..nz - 1 {
        let v = (omega[k - 1] - omega[k + 1]) / (r[k - 1] - r[k + 1])
            * (r[k] / omega[k]);
        out.omega_shear[k] = f_max_mesa(f_min_mesa(v.abs(), 1e30), 1e-30);
    }
    // Timescales (`:642-646`).
    let (mut t_dyn, mut t_kh) = (z(), z());
    for i in 0..nz {
        t_dyn[i] = (r[i] * r[i] * r[i] / (x.cgrav[i] * m[i])).sqrt();
        t_kh[i] = x.cgrav[i] * m[i] * m[i]
            / (r[i] * f_max_mesa(x.lum[i] + l_neu[i], 1.0));
    }
    // Richardson numbers (Heger 2000, Eq. 20; `:649-662`).
    let (mut ri_t, mut ri_mu) = (z(), z());
    for i in 1..nz - 1 {
        let ri0 = (rho[i] * delta[i] / p[i]) * pow2(dlnr_domega[i] * x.grav[i]);
        ri_t[i] = ri0 * f_max_mesa(-gradt_sub_grada[i], 0.0);
        ri_mu[i] = ri0 * f_mu * x.smoothed_brunt_b[i];
    }
    for i in 0..nz {
        out.richardson_number[i] =
            if n2[i] < 0.0 { 1.0 } else { ri_t[i] + ri_mu[i] };
    }
    // Kinematic shear viscosity (`:665-692`).
    for i in 0..nz {
        let rho6 = rho[i] * 1e-6;
        let gamma =
            0.2275 * zbar[i] * zbar[i] * pow(rho6 / abar[i], ONE_THIRD) * 1e8
                / t[i];
        let mu_e = abar[i] / zbar[i];
        let rm23 = pow(rho6 / mu_e, 2.0 / 3.0);
        let ctmp = 1.0 + 1.018 * rm23;
        let xi2 = (PI / 3.0).sqrt() * log(zbar[i]) / 3.0
            + 2.0 * log(1.32 + 2.33 / gamma.sqrt())
            - 0.475 * (1.0 + 2.036 * rm23) / ctmp
            + 0.276 * rm23 / ctmp;
        let ctmp = -0.016_321_227
            + 1.019_885_0 * pow(gamma, -1.921_797_0)
            + 0.024_113_535 * pow(gamma, 0.499_990_98);
        let mut dynvisc = 5.53e3 * zbar[i] * pow(rho6, 5.0 / 6.0) * ctmp
            / pow(abar[i], ONE_THIRD);
        dynvisc +=
            4.0 * CRAD * pow4(t[i]) / (15.0 * CLIGHT * opacity[i] * rho[i]);
        dynvisc += 1.893e6 * pow(rm23, 2.5) / (zbar[i] * ctmp * xi2);
        out.d_visc[i] = dynvisc / rho[i];
    }
    // Velocities for ES and GSF (Heger 2000, Eqs. 35-36; `:695-711`).
    let (mut ve0, mut ve_mu) = (z(), z());
    let mut kc = None;
    if c.d_es_factor > 0.0 || c.d_gsf_factor > 0.0 {
        for i in 0..nz {
            let bracket_term = 2.0
                * r[i]
                * r[i]
                * (eps_nuc[i] / f_max_mesa(x.lum[i].abs(), 1e-3 * L_SUN)
                    - 1.0 / f_max_mesa(m[i], 1e-3 * M_SUN))
                - 3.0 / (PI4 * rho[i] * f_max_mesa(r[i], 1e-3 * R_SUN));
            if gradt_sub_grada[i].abs() < 1e-50 {
                ve0[i] = 1e99;
                ve_mu[i] = 1e99;
            } else {
                let denom =
                    -gradt_sub_grada[i] * delta[i] * pow2(x.cgrav[i] * m[i]);
                if denom.abs() < 1e-50 || is_bad(denom) {
                    if c.stop_for_bad_nums {
                        return Err(format!(
                            "rotation mixing: denom({}) = {denom:e} \
                             (rotation_mix_info.f90:669-675)",
                            i + 1
                        ));
                    }
                    ve0[i] = 1e99;
                } else {
                    ve0[i] = x.grada_face[i]
                        * omega[i]
                        * omega[i]
                        * r[i]
                        * r[i]
                        * r[i]
                        * x.lum[i]
                        * bracket_term
                        / denom;
                }
                ve_mu[i] = (scale_height[i] / t_kh[i])
                    * (f_mu * x.smoothed_brunt_b[i])
                    / gradt_sub_grada[i];
            }
            for (v, what) in [(&mut ve0[i], "ve0"), (&mut ve_mu[i], "ve_mu")] {
                if is_bad(*v) {
                    if c.stop_for_bad_nums {
                        return Err(format!(
                            "rotation mixing: {what}({}) = {:e} \
                             (rotation_mix_info.f90:681-694)",
                            i + 1,
                            *v
                        ));
                    }
                    *v = 1e99;
                }
            }
        }
        // Conductive opacities for ST (`:713-721`).
        if c.d_st_factor > 0.0 || c.am_nu_factor > 0.0 {
            let mut k = z();
            for i in 0..nz {
                k[i] = kap_cond(zbar[i], log10(rho[i]), log10(t[i]))?;
            }
            kc = Some(k);
        }
    }
    out.domega_dlnr.copy_from_slice(&domega_dlnr);
    Ok(Setup {
        csound,
        rho,
        t,
        cp,
        cv,
        abar,
        zbar,
        opacity,
        delta,
        gradt_sub_grada,
        scale_height,
        dr,
        drho_dr,
        drho_dr_ad,
        dr2omega,
        h_t,
        hj,
        dlnr_domega,
        t_dyn,
        ri_mu,
        ri_t,
        ve0,
        ve_mu,
        n2,
        n2_mu,
        kap_cond: kc,
    })
}

/// MESA's unstable-block walk from the centre outwards (`:741-754` and the
/// same loop in each `set_D_*`): `body(ktop, kbot)` for every block of at
/// least two faces, 0-based inclusive.
fn for_each_block(unstable: &[bool], mut body: impl FnMut(usize, usize)) {
    let nz = unstable.len();
    let mut kbot = nz; // 1-based
    for i in (1..nz).rev() {
        let (ui, uip1) = (unstable[i - 1], unstable[i]);
        if ui && !uip1 {
            kbot = i;
        }
        if uip1 && (i == 1 || !ui) && kbot > 1 {
            let ktop = if ui { i } else { i + 1 };
            if ktop >= kbot {
                continue;
            }
            body(ktop - 1, kbot - 1);
        }
    }
}

/// `set_D_DSI` (`:727-781`).
fn set_d_dsi(
    x: &RotMixInput,
    st: &Setup,
    out: &mut RotMix,
) -> Result<(), String> {
    let unstable: Vec<bool> = (0..x.r.len())
        .map(|i| {
            out.richardson_number[i] < RI_CRIT && st.gradt_sub_grada[i] < 0.0
        })
        .collect();
    let (r, d) = (x.r, &mut out.d_dsi);
    let mut err = None;
    for_each_block(&unstable, |ktop, kbot| {
        let height0 = r[ktop] - r[kbot];
        for k in ktop..=kbot {
            if !unstable[k] {
                err = Some(k);
            }
            let height = f_min_mesa(height0, st.scale_height[k]);
            let dd = height * height / st.t_dyn[k];
            d[k] = f_min_mesa(dd, st.scale_height[k] * st.csound[k]);
        }
    });
    match err {
        Some(k) => Err(format!(
            "set_D_DSI: face {} inside an unstable block is stable \
             (rotation_mix_info.f90:757-765)",
            k + 1
        )),
        None => Ok(()),
    }
}

/// `set_D_SH` (`:784-823`).
fn set_d_sh(x: &RotMixInput, st: &Setup, out: &mut RotMix) {
    let nz = x.r.len();
    let (r, grav, d) = (x.r, x.grav, &mut out.d_sh);
    let mut unstable = vec![false; nz];
    for i in 0..nz {
        let dd = grav[i] / st.rho[i] * (st.drho_dr_ad[i] - st.drho_dr[i])
            + st.dr2omega[i] / (r[i] * r[i] * r[i]);
        if dd < 0.0 {
            unstable[i] = true;
            d[i] = dd;
        } else {
            d[i] = 0.0;
        }
    }
    for_each_block(&unstable, |ktop, kbot| {
        let height0 = r[ktop] - r[kbot];
        for k in ktop..=kbot {
            let height = f_min_mesa(height0, st.scale_height[k]);
            let dd = pow2(height * d[k] * r[k] / grav[k]) / st.t_dyn[k];
            d[k] = f_min_mesa(st.scale_height[k] * st.csound[k], dd);
        }
    });
}

/// `set_D_SSI` (`:826-909`).
fn set_d_ssi(
    x: &RotMixInput,
    st: &Setup,
    out: &mut RotMix,
) -> Result<(), String> {
    let nz = x.r.len();
    let r = x.r;
    let (visc, dom) = (&out.d_visc, &out.domega_dlnr);
    let mut unstable = vec![false; nz];
    let (mut ris_1, mut ris_2) = (vec![0.0_f64; nz], vec![0.0_f64; nz]);
    for i in 0..nz {
        let radcon = 4.0 * CRAD * CLIGHT * st.t[i] * st.t[i] * st.t[i]
            / (3.0 * st.opacity[i] * st.rho[i]);
        let dynvisc = visc[i] * st.rho[i];
        let prandtl = dynvisc * st.cv[i] / radcon;
        ris_1[i] = 0.125 * R_CRIT * prandtl * st.ri_t[i];
        if ris_1[i] <= RI_CRIT {
            ris_2[i] = st.ri_mu[i];
            if ris_2[i] <= RI_CRIT {
                unstable[i] = true;
            }
        } else {
            ris_2[i] = 0.0;
        }
    }
    let d = &mut out.d_ssi;
    let (mut v, mut h) = (vec![0.0_f64; nz], vec![0.0_f64; nz]);
    let mut bad = None;
    for_each_block(&unstable, |ktop, kbot| {
        for k in ktop..=kbot {
            v[k] = (visc[k] / R_CRIT * dom[k].abs()).sqrt();
        }
        h[kbot] = v[kbot] * (r[kbot - 1] - r[kbot])
            / f_max_mesa((v[kbot - 1] - v[kbot]).abs(), 1e-99);
        for k in (ktop + 1..kbot).rev() {
            h[k] = v[k] * st.dr[k]
                / f_max_mesa(0.5 * (v[k + 1] - v[k - 1]).abs(), 1e-99);
        }
        h[ktop] = v[ktop] * (r[ktop] - r[ktop + 1])
            / f_max_mesa((v[ktop] - v[ktop + 1]).abs(), 1e-99);
        for k in ktop..=kbot {
            h[k] = f_min_mesa(h[k], st.scale_height[k]);
            v[k] = f_min_mesa(v[k], st.csound[k]);
            let dd = h[k]
                * v[k]
                * pow2(
                    1.0 - f_max_mesa(
                        f_max_mesa(ris_1[k], ris_2[k]) / RI_CRIT,
                        0.0,
                    ),
                );
            d[k] = f_min_mesa(st.scale_height[k] * st.csound[k], dd);
            if d[k] > 1e100 {
                bad = Some(k);
            }
        }
    });
    match bad {
        Some(k) => Err(format!(
            "set_D_SSI: D_SSI > 1e100 at face {} (rotation_mix_info.f90:894-901)",
            k + 1
        )),
        None => Ok(()),
    }
}

/// `set_D_ES` (`:912-967`).
fn set_d_es(x: &RotMixInput, st: &Setup, out: &mut RotMix) {
    let nz = x.r.len();
    let r = x.r;
    let mut unstable = vec![false; nz];
    let mut v = vec![0.0_f64; nz];
    for i in 0..nz {
        let vv = st.ve0[i].abs() - st.ve_mu[i].abs();
        if vv > 0.0 {
            unstable[i] = true;
            v[i] = vv;
        }
    }
    let d = &mut out.d_es;
    let mut h = vec![0.0_f64; nz];
    for_each_block(&unstable, |ktop, kbot| {
        let height0 = r[ktop] - r[kbot];
        h[kbot] = v[kbot] * (r[kbot - 1] - r[kbot])
            / f_max_mesa((v[kbot - 1] - v[kbot]).abs(), 1e-99);
        for k in (ktop + 1..kbot).rev() {
            h[k] = v[k] * st.dr[k]
                / f_max_mesa(0.5 * (v[k + 1] - v[k - 1]).abs(), 1e-99);
        }
        h[ktop] = v[ktop] * (r[ktop] - r[ktop + 1])
            / f_max_mesa((v[ktop] - v[ktop + 1]).abs(), 1e-99);
        for k in ktop..=kbot {
            h[k] = f_min_mesa(f_min_mesa(st.scale_height[k], height0), h[k]);
            v[k] = f_min_mesa(v[k], st.csound[k]);
            let dd = h[k] * v[k];
            d[k] = f_min_mesa(dd, st.scale_height[k] * st.csound[k]);
        }
    });
}

/// `set_D_GSF` (`:970-1107`).
fn set_d_gsf(
    x: &RotMixInput,
    st: &Setup,
    out: &mut RotMix,
) -> Result<(), String> {
    let nz = x.r.len();
    let (r, r_center) = (x.r, x.r_center);
    let mut unstable = vec![false; nz];
    let mut v = vec![0.0_f64; nz];
    for i in 0..nz {
        let vv = if st.hj[i].abs() > 0.0 {
            st.ve0[i] * 2.0 * st.h_t[i] * r[i]
                / (st.hj[i] * st.hj[i])
                / (1.0 + 2.0 * x.omega[i] * st.dlnr_domega[i])
        } else {
            0.0
        };
        if is_bad(vv) {
            return Err(format!(
                "set_D_GSF: bad v at face {} (rotation_mix_info.f90:985-994)",
                i + 1
            ));
        }
        let v_diff = vv.abs() - st.ve_mu[i].abs();
        if v_diff > 0.0 {
            unstable[i] = true;
            v[i] = v_diff;
        }
    }
    let d = &mut out.d_gsf;
    let mut h = vec![0.0_f64; nz];
    for_each_block(&unstable, |ktop, kbot| {
        let height0 = r[ktop] - r[kbot];
        // kbot >= 1 here (MESA's kbot > 1, `:1027`).
        h[kbot] = v[kbot] * (r[kbot - 1] - r[kbot])
            / f_max_mesa((v[kbot - 1] - v[kbot]).abs(), 1e-99);
        // `do k = max(2,kbot-1), min(nz-1,ktop+1), -1` in MESA's 1-based
        // faces (`:1035`).
        let k_hi = kbot.max(2) - 1;
        let k_lo = (ktop + 2).min(nz - 1) - 1;
        if k_hi >= k_lo {
            for k in (k_lo..=k_hi).rev() {
                h[k] = v[k] * st.dr[k]
                    / f_max_mesa(0.5 * (v[k + 1] - v[k - 1]).abs(), 1e-99);
            }
        }
        if ktop == nz - 1 {
            h[ktop] = v[ktop] * (r[ktop] - r_center)
                / f_max_mesa(v[ktop].abs(), 1e-99);
        } else {
            h[ktop] = v[ktop] * (r[ktop] - r[ktop + 1])
                / f_max_mesa((v[ktop] - v[ktop + 1]).abs(), 1e-99);
        }
        for k in ktop..=kbot {
            h[k] = f_min_mesa(f_min_mesa(st.scale_height[k], height0), h[k]);
            v[k] = f_min_mesa(v[k], st.csound[k]);
            let dd = h[k] * v[k];
            d[k] = f_min_mesa(dd, st.scale_height[k] * st.csound[k]);
        }
    });
    Ok(())
}

/// `calc_eta` (`star/private/magnetic_diffusion.f90:38-41`).
fn calc_eta(sig: f64) -> f64 {
    (CLIGHT * CLIGHT / (4.0 * PI)) / sig
}

/// `sige1` (`magnetic_diffusion.f90:88-100`).
fn sige1(z: f64, t: f64, xgamma: f64) -> f64 {
    let f = if t >= 4.2e5 { (4.2e5 / t).sqrt() } else { 1.0 };
    let xlambda = (3.0 * z * z * z).sqrt() * pow(xgamma, -1.5) * f + 1.0;
    let mut etan = 3.0e11 * z * log(xlambda) * pow(t, -1.5);
    etan /= 1.0 - 1.20487 * spyres_math::exp(-1.0576 * pow(z, 0.347_044));
    CLIGHT * CLIGHT / (PI4 * etan)
}

/// `sige2` (`magnetic_diffusion.f90:110-113`).
fn sige2(t: f64, rho: f64, kap_cond: f64) -> f64 {
    1.11e9 * t * t / (rho * kap_cond)
}

/// `sige3` (`magnetic_diffusion.f90:123-133`).
fn sige3(z: f64, t: f64, xgamma: f64) -> f64 {
    let rme = 8.5646e-23 * t * t * t * xgamma * xgamma * xgamma / pow5(z);
    let rm23 = pow(rme, 2.0 / 3.0);
    let ctmp = 1.0 + 1.018 * rm23;
    let xi = (PI / 3.0).sqrt() * log(z) / 3.0
        + 2.0 * log(1.32 + 2.33 / xgamma.sqrt()) / 3.0
        - 0.484 * rm23 / ctmp;
    8.630e21 * rme / (z * ctmp * xi)
}

/// `calc_sige` (`magnetic_diffusion.f90:53-85`): electrical conductivity
/// (s^-1) after S.-C. Yoon (2003).
fn calc_sige(abar: f64, zbar: f64, rho: f64, t: f64, kap_cond: f64) -> f64 {
    let gamma =
        0.2275 * pow2(zbar) * pow(rho * 1e-6 / abar, ONE_THIRD) * 1e8 / t;
    let xlg = log10(gamma);
    if xlg < -1.5 {
        sige1(zbar, t, gamma)
    } else if (-1.5..=0.0).contains(&xlg) {
        let xxx = (xlg + 0.75) * 4.0 / 3.0;
        let ffff = 0.25 * (2.0 - 3.0 * xxx + pow3(xxx));
        let xsig1 = sige1(zbar, t, gamma);
        let xsig2 = sige2(t, rho, kap_cond);
        (1.0 - ffff) * xsig2 + ffff * xsig1
    } else if xlg > 0.0 && xlg < 0.5 {
        sige2(t, rho, kap_cond)
    } else if (0.5..1.0).contains(&xlg) {
        let xxx = (xlg - 0.75) * 4.0;
        let ffff = 0.25 * (2.0 - 3.0 * xxx + pow3(xxx));
        let xsig2 = sige2(t, rho, kap_cond);
        let xsig3 = sige3(zbar, t, gamma);
        (1.0 - ffff) * xsig3 + ffff * xsig2
    } else {
        sige3(zbar, t, gamma)
    }
}

/// `set_ST` (`:1137-1346`): Spruit-Tayler diffusivity `D_ST` and viscosity
/// `nu_ST`. The `xmag*` intermediates keep their values from one face to
/// the next where a branch does not set them, as MESA's locals do.
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn set_st(x: &RotMixInput, st: &Setup, out: &mut RotMix) -> Result<(), String> {
    let nz = x.r.len();
    let Some(kap_cond) = st.kap_cond.as_ref() else {
        // kap_cond is filled only when D_ES_factor or D_GSF_factor > 0
        // (`:695, 712-720`); otherwise set_ST reads an unset array (#503).
        return Err("set_ST: kap_cond is unset upstream unless D_ES_factor \
                    or D_GSF_factor > 0 (rotation_mix_info.f90:695-720, \
                    1182; #503)"
            .into());
    };
    let (r, omega) = (x.r, x.omega);
    let (rho, t) = (&st.rho, &st.t);
    let (mut eta0, mut eta1, mut etam) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut q0, mut q1, mut qm) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut s0, mut s1, mut sm) = (0.0_f64, 0.0_f64, 0.0_f64);
    let bad = |what: &str, k: usize, lines: &str| {
        format!(
            "set_ST: bad {what} at face {} (rotation_mix_info.f90:{lines})",
            k + 1
        )
    };
    for k in 1..nz - 1 {
        let xkap = 16.0 * BOLTZ_SIGMA * t[k] * t[k] * t[k]
            / (3.0 * st.opacity[k] * rho[k] * rho[k] * st.cp[k]);
        let xsig = calc_sige(st.abar[k], st.zbar[k], rho[k], t[k], kap_cond[k]);
        let xeta = calc_eta(xsig);
        let xmagn = st.n2[k];
        let xmagnmu = st.n2_mu[k];
        let xmagnt = xmagn - xmagnmu;
        let xmagw = omega[k].abs();
        let (xmagdn, xmagtn, xmagrn) = (rho[k], t[k], r[k]);
        let dlnomega_dlnr = (omega[k - 1] - omega[k + 1])
            / (r[k - 1] - r[k + 1])
            * (r[k] / omega[k]);
        let xmagq = f_max_mesa(f_min_mesa(dlnomega_dlnr.abs(), 1e30), 1e-30);
        let xmager2w = xeta / (r[k] * r[k] * omega[k].abs());
        if xmagnmu > 0.0 {
            let xmagwn = xmagw / xmagnmu.sqrt();
            q0 = pow(xmagwn, -1.5) * pow(xmager2w, 0.25);
            s0 = xmagdn
                * xmagw
                * xmagw
                * xmagrn
                * xmagrn
                * pow3(xmagq)
                * pow4(xmagwn);
            if is_bad(s0) {
                return Err(bad("xmags0", k, "1206-1220"));
            }
            eta0 = pow4(xmagq) * pow6(xmagwn) * xmagrn * xmagrn * xmagw;
        }
        if xmagnt > 0.0 {
            let xmagnn = xmagnt;
            let xmagwn = xmagw / xmagnn.sqrt();
            let xmagkr2n = xkap / (xmagrn * xmagrn * xmagnn.sqrt());
            q1 = if xmagwn > 1e-42 {
                pow(xmager2w * xmagwn * pow3(xeta / xkap) / pow7(xmagwn), 0.25)
            } else {
                0.0
            };
            let s1a = xmagdn
                * pow2(xmagw * xmagrn)
                * xmagq
                * (xmagwn * xmagkr2n).sqrt();
            let s1b = xmagdn
                * pow2(xmagw)
                * pow2(xmagrn)
                * pow3(xmagq)
                * pow4(xmagwn);
            s1 = f_max_mesa(s1b, s1a);
            let eta1a =
                xmagrn * xmagrn * xmagw * xmagq * pow(xmagwn * xmagkr2n, 0.75);
            let eta1b = pow4(xmagq) * pow6(xmagwn) * pow2(xmagrn) * xmagw;
            eta1 = f_max_mesa(eta1b, eta1a);
        }
        if xmagnt > 0.0 && xmagnmu > 0.0 && s0 + s1 != 0.0 {
            sm = s0 * s1 / (s0 + s1);
            if is_bad(sm) {
                return Err(bad("xmagsm", k, "1252-1259"));
            }
            qm = q0 + q1;
            etam = eta0 * eta1 / (eta0 + eta1);
        } else if xmagnt <= 0.0 && xmagnmu > 0.0 {
            (sm, qm, etam) = (s0, q0, eta0);
        } else if xmagnt > 0.0 && xmagnmu <= 0.0 {
            (sm, qm, etam) = (s1, q1, eta1);
        } else if xmagnt <= 0.0 && xmagnmu <= 0.0 {
            (sm, qm, etam) = (0.0, 0.0, 0.0);
        }
        let mt = x.mixing_type[k];
        if xmagn < 0.0
            || (mt == MixingType::ConvectiveMixing && xmagn > 0.0)
            || mt == MixingType::OvershootMixing
        {
            (sm, qm, etam) = (0.0, 0.0, 0.0);
        }
        let xmagsf = 1.0 - f_min_mesa(qm / xmagq, 1.0);
        let xmags = xmagsf * sm;
        let mut xmagnu = xmags / (xmagw * xmagq * xmagdn);
        let xmagdif = xmagsf * etam;
        // Semiconvective regions (`:1307-1312`).
        if xmagnt <= 0.0 && xmagnmu > 0.0 && xmagn > 0.0 {
            xmagnu = (xmagnu
                * st.scale_height[k]
                * ONE_THIRD
                * pow(
                    x.grav[k]
                        * st.delta[k]
                        * st.scale_height[k]
                        * f_max_mesa(0.0, x.lum[k])
                        / (64.0
                            * PI
                            * xmagdn
                            * st.cp[k]
                            * xmagtn
                            * xmagrn
                            * xmagrn),
                    ONE_THIRD,
                ))
            .sqrt();
        }
        out.d_st[k] = f_min_mesa(xmagdif, xmagnu);
        out.nu_st[k] = xmagnu;
        if is_bad(out.d_st[k]) {
            return Err(bad("D_ST", k, "1319-1335"));
        }
    }
    out.d_st[0] = out.d_st[1];
    out.d_st[nz - 1] = out.d_st[nz - 2];
    out.nu_st[0] = out.nu_st[1];
    out.nu_st[nz - 1] = out.nu_st[nz - 2];
    Ok(())
}

/// The `i_ST` branch (`:151-209`): `set_ST`, the time smoothing against
/// the previous step, the dynamo fields and the clips.
fn do_st(
    x: &RotMixInput,
    c: &RotMixControls,
    st: &Setup,
    prev: &StPrevious,
    out: &mut RotMix,
) -> Result<(), String> {
    let nz = x.r.len();
    set_st(x, st, out)?;
    smooth_for_rotation(&mut out.d_st, c.smooth.d_st);
    smooth_for_rotation(&mut out.nu_st, c.smooth.nu_st);
    if prev.active && c.st_angsmt > 0.0 {
        let (angsml, angsmt, mstar_old) =
            (c.st_angsml, c.st_angsmt, x.mstar_old);
        let prev_nz = prev.dq.len();
        // k0 is MESA's 1-based index into the previous mesh.
        let (mut k0, mut prev_out_q, mut prev_q) = (1_usize, 0.0_f64, 1.0_f64);
        for k in 1..nz - 1 {
            if x.m[k] > mstar_old {
                continue;
            }
            while k0 < prev_nz {
                if x.m[k] / mstar_old > prev_q {
                    break;
                }
                prev_out_q += prev.dq[k0 - 1];
                prev_q = 1.0 - prev_out_q;
                k0 += 1;
            }
            if x.m[k] / mstar_old < prev_q {
                break;
            }
            if k0 < 2 {
                // prev_mesh_dq(k0-1) with k0 = 1 reads outside the array
                // (`:191-215`; #504).
                return Err("rotation mixing: ST time smoothing would read \
                            prev_mesh_dq(0) (rotation_mix_info.f90:191-215; \
                            #504)"
                    .into());
            }
            let prev_out_q_m1 = prev_out_q - prev.dq[k0 - 2];
            let prev_q_m1 = 1.0 - prev_out_q_m1;
            let alfa = (x.m[k] / mstar_old - prev_q) / (prev_q_m1 - prev_q);
            let d_old = (1.0 - alfa) * prev.d_st_start[k0 - 1]
                + alfa * prev.d_st_start[k0 - 2];
            let nu_old = (1.0 - alfa) * prev.nu_st_start[k0 - 1]
                + alfa * prev.nu_st_start[k0 - 2];
            let dgtau =
                angsml * (x.r[k] - x.r[k + 1]) * (x.r[k - 1] * x.r[k]) / x.dt;
            out.d_st[k] = f_max_mesa(
                f_min_mesa(
                    f_max_mesa(d_old * (1.0 + angsmt), d_old + dgtau),
                    out.d_st[k],
                ),
                d_old / (1.0 + angsmt),
            );
            out.nu_st[k] = f_max_mesa(
                f_min_mesa(
                    f_max_mesa(nu_old * (1.0 + angsmt), nu_old + dgtau),
                    out.nu_st[k],
                ),
                nu_old / (1.0 + angsmt),
            );
        }
    }
    // Dynamo fields (Heger et al. 2005, Eqs. 11-12; `:191-197`).
    for k in 0..nz {
        let q = out.omega_shear[k];
        out.dynamo_b_r[k] = pow(
            pow2(PI4 * st.rho[k] * out.nu_st[k] * q / x.r[k])
                * x.omega[k].abs()
                * out.nu_st[k],
            0.25,
        );
        out.dynamo_b_phi[k] = pow(
            pow2(PI4 * st.rho[k] * x.omega[k] * q * x.r[k])
                * x.omega[k].abs()
                * out.nu_st[k],
            0.25,
        );
    }
    if c.skip_rotation_in_convection_zones {
        for v in [
            &mut out.d_st,
            &mut out.nu_st,
            &mut out.dynamo_b_r,
            &mut out.dynamo_b_phi,
        ] {
            zero_if_convective(x.mixing_type, v);
        }
    }
    zero_if_tiny(c.clip_d_limit, &mut out.d_st);
    zero_if_tiny(c.clip_d_limit, &mut out.nu_st);
    Ok(())
}

/// `mix_D_omega` (`:334-428`): one backward-Euler step of diffusion of
/// `D_omega` between neighbouring faces at rate
/// `min(D_omega_mixing_rate, 1/dt)`, uncoupled where `D_omega` is zero or
/// (unless `D_omega_mixing_across_convection_boundary`) at a radiative face
/// beside a convective one. A non-finite correction leaves `D_omega` as it
/// was, as MESA returns there.
#[allow(clippy::if_same_then_else)] // MESA's two zero branches (`:353-361`)
fn mix_d_omega(
    v: &mut [f64],
    mt: &[MixingType],
    c: &RotMixControls,
    dt: f64,
) -> Result<(), String> {
    let nz = v.len();
    if dt == 0.0 {
        return Ok(());
    }
    let conv = |k: usize| mt[k] == MixingType::ConvectiveMixing;
    // Operand order as in the frozen engine's port of the same line.
    let rate = f_min_mesa(1.0 / dt, c.d_omega_mixing_rate);
    let mut sig = vec![0.0_f64; nz];
    for k in 1..nz - 1 {
        sig[k] = if v[k] == 0.0 || v[k + 1] == 0.0 {
            0.0
        } else if !c.d_omega_mixing_across_convection_boundary
            && !conv(k)
            && (conv(k - 1) || conv(k + 1))
        {
            0.0
        } else {
            rate * dt
        };
    }
    let (mut rhs, mut d, mut du, mut dl) =
        (vec![0.0; nz], vec![0.0; nz], vec![0.0; nz], vec![0.0; nz]);
    for k in 0..nz {
        let d_dt_in = if k + 1 < nz {
            sig[k] * (v[k + 1] - v[k])
        } else {
            -sig[k] * v[k]
        };
        let (d_dt_out, d_ddt_dm1, d_ddt_d00) = if k > 0 {
            (
                sig[k - 1] * (v[k] - v[k - 1]),
                sig[k - 1],
                -(sig[k - 1] + sig[k]),
            )
        } else {
            (0.0, 0.0, -sig[k])
        };
        rhs[k] = d_dt_in - d_dt_out;
        d[k] = 1.0 - d_ddt_d00;
        if k + 1 < nz {
            du[k] = -sig[k];
        }
        if k > 0 {
            dl[k - 1] = -d_ddt_dm1;
        }
    }
    let (mut bp, mut vp, mut xs) =
        (vec![0.0; nz], vec![0.0; nz], vec![0.0; nz]);
    bp[0] = d[0];
    vp[0] = rhs[0];
    for i in 1..nz {
        let m = dl[i - 1] / bp[i - 1];
        bp[i] = d[i] - m * du[i - 1];
        vp[i] = rhs[i] - m * vp[i - 1];
    }
    xs[nz - 1] = vp[nz - 1] / bp[nz - 1];
    for i in (0..nz - 1).rev() {
        xs[i] = (vp[i] - du[i] * xs[i + 1]) / bp[i];
    }
    if xs[1..].iter().any(|&a| is_bad(a)) {
        return Ok(());
    }
    for k in 1..nz {
        v[k] += xs[k];
        if is_bad(v[k]) {
            return Err(format!(
                "mix_D_omega: D_omega({}) = {} (rotation_mix_info.f90:418-424)",
                k + 1,
                v[k]
            ));
        }
        if v[k] < 0.0 {
            v[k] = 0.0;
        }
    }
    v[0] = 0.0;
    Ok(())
}

/// `D_omega` under `D_omega_flag` (`:255-328`), not while
/// `doing_finish_load_model` (the caller refuses that).
fn set_d_omega(
    x: &RotMixInput,
    c: &RotMixControls,
    out: &mut RotMix,
) -> Result<(), String> {
    if !c.d_omega_flag {
        return Ok(());
    }
    let nz = x.r.len();
    for k in 0..nz {
        if x.q[k] <= c.max_q_for_d_omega_zero_in_convection_region
            && x.mixing_type[k] == MixingType::ConvectiveMixing
        {
            out.d_omega[k] = 0.0;
            continue;
        }
        let src = c.d_dsi_factor * out.d_dsi[k]
            + c.d_sh_factor * out.d_sh[k]
            + c.d_ssi_factor * out.d_ssi[k]
            + c.d_es_factor * out.d_es[k]
            + c.d_gsf_factor * out.d_gsf[k]
            + c.d_st_factor * out.d_st[k];
        if is_bad(src) {
            return Err(format!(
                "D_omega_source({}) = {src} (rotation_mix_info.f90:274-289)",
                k + 1
            ));
        }
        out.d_omega[k] = src;
    }
    // `:298-306`; the smoothed values are finite where the sources were.
    smooth_for_rotation(&mut out.d_omega, c.smooth.d_omega);
    if c.d_omega_mixing_rate > 0.0 && x.dt > 0.0 {
        mix_d_omega(&mut out.d_omega, x.mixing_type, c, x.dt)?;
    }
    for (k, d) in out.d_omega.iter_mut().enumerate() {
        if is_bad(*d) {
            return Err(format!(
                "D_omega({}) = {} (rotation_mix_info.f90:320-326)",
                k + 1,
                *d
            ));
        }
        if *d < 0.0 {
            *d = 0.0;
        }
    }
    Ok(())
}

/// `set_rotation_mixing_info` and the `D_mix` and `am_nu` part of
/// `update_rotation_mixing_info` (`mix_info.f90:1586-1740`).
/// `kap_cond(zbar, log10 rho, log10 T)` is the electron-conduction opacity
/// (cm^2 g^-1, `kap_get_elect_cond_opacity`).
///
/// # Errors
/// MESA's `mesa_error` and `ierr` paths, named, and fewer than three faces.
pub fn rotation_mixing(
    x: &RotMixInput,
    c: &RotMixControls,
    prev: &StPrevious,
    kap_cond: &dyn Fn(f64, f64, f64) -> Result<f64, String>,
) -> Result<RotMix, String> {
    let nz = x.r.len();
    if nz < 3 {
        return Err(format!("rotation mixing: {nz} faces"));
    }
    let z = || vec![0.0; nz];
    let mut out = RotMix {
        d_visc: z(),
        d_dsi: z(),
        d_sh: z(),
        d_ssi: z(),
        d_es: z(),
        d_gsf: z(),
        d_st: z(),
        nu_st: z(),
        dynamo_b_r: z(),
        dynamo_b_phi: z(),
        omega_shear: z(),
        richardson_number: z(),
        domega_dlnr: z(),
        d_omega: z(),
        d_mix_rotation: z(),
        d_mix: z(),
        am_nu_non_rot: z(),
        am_nu_rot: z(),
        am_nu_omega: z(),
        am_nu_j: z(),
    };
    // MESA does not reset `richardson_number` and `domega_dlnR` when omega
    // is all zero (`:76-89`); they start from zero here, what MESA holds
    // for a star that has not yet spun.
    if !x.omega.iter().all(|&w| w == 0.0) {
        let st = setup(x, c, kap_cond, &mut out)?;
        let mt = x.mixing_type;
        let (clip, skip) =
            (c.clip_d_limit, c.skip_rotation_in_convection_zones);
        let sm = c.smooth;
        let finish = |d: &mut Vec<f64>, width: i64| {
            smooth_for_rotation(d, width);
            if skip {
                zero_if_convective(mt, d);
            }
            zero_if_tiny(clip, d);
        };
        if c.d_dsi_factor > 0.0 || c.am_nu_dsi_factor > 0.0 {
            set_d_dsi(x, &st, &mut out)?;
            finish(&mut out.d_dsi, sm.d_dsi);
        }
        if c.d_sh_factor > 0.0 || c.am_nu_sh_factor > 0.0 {
            set_d_sh(x, &st, &mut out);
            finish(&mut out.d_sh, sm.d_sh);
        }
        if c.d_ssi_factor > 0.0 || c.am_nu_ssi_factor > 0.0 {
            set_d_ssi(x, &st, &mut out)?;
            finish(&mut out.d_ssi, sm.d_ssi);
        }
        if c.d_es_factor > 0.0 || c.am_nu_es_factor > 0.0 {
            set_d_es(x, &st, &mut out);
            finish(&mut out.d_es, sm.d_es);
        }
        if c.d_gsf_factor > 0.0 || c.am_nu_gsf_factor > 0.0 {
            set_d_gsf(x, &st, &mut out)?;
            finish(&mut out.d_gsf, sm.d_gsf);
        }
        if c.d_st_factor > 0.0 || c.am_nu_st_factor > 0.0 {
            do_st(x, c, &st, prev, &mut out)?;
        }
        set_d_omega(x, c, &mut out)?;
    }
    assemble(x, c, &mut out);
    Ok(out)
}

/// `D_mix_rotation`, `D_mix` and the viscosities
/// (`mix_info.f90:1597-1740`).
fn assemble(x: &RotMixInput, c: &RotMixControls, out: &mut RotMix) {
    let nz = x.r.len();
    let (full_on, full_off) = (
        c.d_mix_rotation_max_log_t_full_on,
        c.d_mix_rotation_min_log_t_full_off,
    );
    let (full_on_tau, full_off_tau) = (
        c.d_mix_rotation_min_tau_full_on,
        c.d_mix_rotation_min_tau_full_off,
    );
    out.d_mix.copy_from_slice(x.d_mix_non_rotation);
    for k in 1..nz {
        let lg_t = x.ln_t[k] / LN10;
        // MESA's logT ramp is overwritten by its tau branch, which reuses
        // the logT ramp in between (`:1603-1623`).
        let f = if x.tau[k] >= full_on_tau {
            1.0
        } else if x.tau[k] <= full_off_tau {
            0.0
        } else {
            (lg_t - full_on) / (full_off - full_on)
        };
        out.d_mix_rotation[k] = if c.d_omega_flag {
            f * c.am_d_mix_factor * out.d_omega[k]
        } else {
            f * c.am_d_mix_factor
                * (c.d_dsi_factor * out.d_dsi[k]
                    + c.d_sh_factor * out.d_sh[k]
                    + c.d_ssi_factor * out.d_ssi[k]
                    + c.d_es_factor * out.d_es[k]
                    + c.d_gsf_factor * out.d_gsf[k]
                    + c.d_st_factor * out.d_st[k])
        };
        out.d_mix[k] = x.d_mix_non_rotation[k] + out.d_mix_rotation[k];
    }
    let resolve = |am: f64, d: f64| if am < 0.0 { d } else { am };
    let f_dsi = resolve(c.am_nu_dsi_factor, c.d_dsi_factor);
    let f_sh = resolve(c.am_nu_sh_factor, c.d_sh_factor);
    let f_ssi = resolve(c.am_nu_ssi_factor, c.d_ssi_factor);
    let f_es = resolve(c.am_nu_es_factor, c.d_es_factor);
    let f_gsf = resolve(c.am_nu_gsf_factor, c.d_gsf_factor);
    let f_st = resolve(c.am_nu_st_factor, c.d_st_factor);
    let f_visc = resolve(c.am_nu_visc_factor, c.d_visc_factor);
    for k in 0..nz {
        out.am_nu_non_rot[k] = c.am_nu_factor
            * c.am_nu_non_rotation_factor
            * x.d_mix_non_rotation[k];
        out.am_nu_rot[k] = if c.d_omega_flag && c.use_d_omega_for_am_nu_rot {
            c.am_nu_factor * out.d_omega[k]
        } else {
            c.am_nu_factor
                * (f_visc * out.d_visc[k]
                    + f_dsi * out.d_dsi[k]
                    + f_sh * out.d_sh[k]
                    + f_ssi * out.d_ssi[k]
                    + f_es * out.d_es[k]
                    + f_gsf * out.d_gsf[k]
                    + f_st * out.nu_st[k])
        };
        if out.am_nu_rot[k] < 0.0 {
            out.am_nu_rot[k] = 0.0;
        }
        out.am_nu_omega[k] = c.am_nu_omega_non_rot_factor
            * out.am_nu_non_rot[k]
            + c.am_nu_omega_rot_factor * out.am_nu_rot[k];
        out.am_nu_j[k] = c.am_nu_j_non_rot_factor * out.am_nu_non_rot[k]
            + c.am_nu_j_rot_factor * out.am_nu_rot[k];
    }
}
