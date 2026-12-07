// SPDX-License-Identifier: GPL-3.0-or-later
//! Supplemental reporting helpers from `star/private/report.f90`.
//!
//! Unwired Wave 1 (`star__io`) verbatim ports of:
//! - [`volume_at_q`] (`do_report::volume_at_q`, `report.f90:504-570`)
//! - [`get_mass_info`] (`report.f90:854-909`)
//! - [`get_info_at_surface`] (`report.f90:912-944`)
//! - [`get_mach1_location_info`] (`report.f90:947-1026`)
//! - [`clear_core_info`] (`report.f90:1193-1209`)

use spyres_chem::NuclideCatalog;
use spyres_const::{FOUR_THIRDS_PI, LN10, L_SUN, M_SUN, R_SUN};
use spyres_interp1d::interpolate_vector_pm;

use crate::controls::StarError;
use crate::io::report::eval_surf_avg_rotation_info;
use crate::io::report::summaries::{eval_shock_info, ShockInfo};
use crate::state::core_boundaries::{
    compute_core_masses, CoreBoundaryInfo, CoreMasses,
};
use crate::state::model::StarModel;

/// Integrated light- and intermediate-element masses, core masses, and shock
/// state produced by [`get_mass_info`] (`star/private/report.f90:854-909`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StarMassInfo {
    /// Total $^1\mathrm{H}$ mass in $M_\odot$ (`s% star_mass_h1`).
    pub star_mass_h1: f64,
    /// Total $^3\mathrm{He}$ mass in $M_\odot$ (`s% star_mass_he3`).
    pub star_mass_he3: f64,
    /// Total $^4\mathrm{He}$ mass in $M_\odot$ (`s% star_mass_he4`).
    pub star_mass_he4: f64,
    /// Total $^{12}\mathrm{C}$ mass in $M_\odot$ (`s% star_mass_c12`).
    pub star_mass_c12: f64,
    /// Total $^{14}\mathrm{N}$ mass in $M_\odot$ (`s% star_mass_n14`).
    pub star_mass_n14: f64,
    /// Total $^{16}\mathrm{O}$ mass in $M_\odot$ (`s% star_mass_o16`).
    pub star_mass_o16: f64,
    /// Total $^{20}\mathrm{Ne}$ mass in $M_\odot$ (`s% star_mass_ne20`).
    pub star_mass_ne20: f64,
    /// Composition core boundary masses and indices (`get_core_info`).
    pub core: CoreMasses,
    /// Mach-1 / shock location state (`get_shock_info`).
    pub shock: ShockInfo,
}

/// Surface boundary values returned by [`get_info_at_surface`]
/// (`star/private/report.f90:912-944`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SurfaceBoundaryInfo {
    /// Surface boundary time offset (`bdy_time`, fixed to `0.0` upstream).
    pub bdy_time: f64,
    /// Total stellar mass in $M_\odot$ (`bdy_m = s% star_mass`).
    pub bdy_m: f64,
    /// Surface radius in $R_\odot$ (`bdy_r = s% r(1)/Rsun`).
    pub bdy_r: f64,
    /// Surface $\log_{10}(T/\mathrm{K})$ (`bdy_lgT = s% lnT(1)/ln10`).
    pub bdy_lg_t: f64,
    /// Surface $\log_{10}(\rho/\mathrm{g\,cm^{-3}})$ (`bdy_lgRho = s% lnd(1)/ln10`).
    pub bdy_lg_rho: f64,
    /// Surface luminosity in $L_\odot$ (`bdy_L = s% L(1)/Lsun`).
    pub bdy_l: f64,
    /// Surface radial velocity in $\mathrm{cm\,s^{-1}}$ (`bdy_v`).
    pub bdy_v: f64,
    /// Surface-averaged angular velocity $\Omega_{\mathrm{surf}}$ (`bdy_omega`).
    pub bdy_omega: f64,
    /// Surface-averaged $\Omega / \Omega_{\mathrm{crit}}$ (`bdy_omega_div_omega_crit`).
    pub bdy_omega_div_omega_crit: f64,
}

/// Mach-1 shock location diagnostics produced by [`get_mach1_location_info`]
/// (`star/private/report.f90:947-1026`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Mach1LocationInfo {
    /// Enclosed mass at the Mach-1 front in $M_\odot$ (`mach1_mass`).
    pub mach1_mass: f64,
    /// Relative mass coordinate $q$ at the Mach-1 front (`mach1_q`).
    pub mach1_q: f64,
    /// Radius at the Mach-1 front in $R_\odot$ (`mach1_radius`).
    pub mach1_radius: f64,
    /// Radial velocity at the Mach-1 front in $\mathrm{cm\,s^{-1}}$ (`mach1_velocity`).
    pub mach1_velocity: f64,
    /// Sound speed at `mach1_k` in $\mathrm{cm\,s^{-1}}$ (`mach1_csound`).
    pub mach1_csound: f64,
    /// $\log_{10}(T/\mathrm{K})$ at `mach1_k` (`mach1_lgT`).
    pub mach1_lg_t: f64,
    /// $\log_{10}(\rho/\mathrm{g\,cm^{-3}})$ at `mach1_k` (`mach1_lgRho`).
    pub mach1_lg_rho: f64,
    /// $\log_{10}(P_{\mathrm{eos}}/\mathrm{dyn\,cm^{-2}})$ at `mach1_k` (`mach1_lgP`).
    pub mach1_lg_p: f64,
    /// First adiabatic exponent $\Gamma_1$ at `mach1_k` (`mach1_gamma1`).
    pub mach1_gamma1: f64,
    /// Specific entropy at `mach1_k` (`mach1_entropy`).
    pub mach1_entropy: f64,
    /// Optical depth at `mach1_k` (`mach1_tau`).
    pub mach1_tau: f64,
    /// 1-based cell index of the Mach-1 front (`mach1_k`, `0` when absent).
    pub mach1_k: usize,
}

/// Monotonic piecewise-cubic interpolation of enclosed volume $V(q)$ at relative
/// mass coordinate `q` (`do_report::volume_at_q`,
/// `star/private/report.f90:504-570`).
///
/// Reproduces the fallback formula `(v_old(2) + v_old(3)) / 2` without the
/// `four_thirds_pi` factor when piecewise-monotonic interpolation returns an
/// error (`report.f90:562-566`, `#169`, `#1327`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `q != 0.0` and `model.nz == 0` or the
/// `q`/`r`/`dq` arrays are shorter than `model.nz` (`#169`, `#1327`).
pub fn volume_at_q(model: &StarModel, q: f64) -> Result<f64, StarError> {
    if q == 0.0 {
        return Ok(0.0);
    }
    let nz = model.nz;
    if nz == 0
        || model.q.len() < nz
        || model.r.len() < nz
        || model.dq.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "volume_at_q: empty model or short q/r/dq arrays \
             (star/private/report.f90:516-556, #169, #1327)",
        )));
    }

    let q_nz = model.q[nz - 1];
    if q <= q_nz {
        let r_nz = model.r[nz - 1];
        return Ok((q / q_nz) * FOUR_THIRDS_PI * r_nz * r_nz * r_nz);
    }

    let mut k00 = 1_usize;
    for k_1based in (2..nz).rev() {
        if model.q[k_1based - 1] >= q {
            k00 = k_1based;
            break;
        }
    }
    if k00 == 1 {
        let r1 = model.r[0];
        return Ok(FOUR_THIRDS_PI * q * r1 * r1 * r1);
    }

    let mut x_old = [0.0_f64; 4];
    let mut v_old = [0.0_f64; 4];
    let qlo: f64 = if k00 + 1 == nz {
        let rc = model.r_center;
        v_old[0] = rc * rc * rc;
        0.0
    } else {
        let rp2 = model.r[k00 + 1];
        v_old[0] = rp2 * rp2 * rp2;
        model.q[k00 + 1]
    };

    x_old[1] = model.dq[k00];
    let rp1 = model.r[k00];
    v_old[1] = rp1 * rp1 * rp1;

    x_old[2] = x_old[1] + model.dq[k00 - 1];
    let r0 = model.r[k00 - 1];
    v_old[2] = r0 * r0 * r0;

    x_old[3] = x_old[2] + model.dq[k00 - 2];
    let rm1 = model.r[k00 - 2];
    v_old[3] = rm1 * rm1 * rm1;

    let x_new = [q - qlo];
    match interpolate_vector_pm(&x_old, &v_old, &x_new) {
        Ok(v_new) => Ok(FOUR_THIRDS_PI * v_new[0]),
        Err(_) => Ok(0.5 * (v_old[1] + v_old[2])),
    }
}

/// Integrates total masses of `h1`, `he3`, `he4`, `c12`, `n14`, `o16`, and
/// `ne20` (in $M_\odot$) from cell masses and evaluates core masses and shock
/// diagnostics (`get_mass_info`, `star/private/report.f90:854-909`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `cell_masses.len() < model.nz`,
/// `model.chem_id.len() < model.species`, or `model.xa` has fewer than
/// `model.nz * model.species` elements (`#169`).
pub fn get_mass_info(
    model: &StarModel,
    cell_masses: &[f64],
) -> Result<StarMassInfo, StarError> {
    let nz = model.nz;
    let species = model.species;
    if cell_masses.len() < nz
        || model.chem_id.len() < species
        || model.xa.len() < nz * species
    {
        return Err(StarError::InvalidInput(String::from(
            "get_mass_info: cell_masses, chem_id, or xa buffer shorter than \
             model dimensions (star/private/report.f90:877-896, #169)",
        )));
    }

    let catalog = NuclideCatalog::builtin_ref();
    let ih1 = catalog.get_nuclide_index("h1");
    let ihe3 = catalog.get_nuclide_index("he3");
    let ihe4 = catalog.get_nuclide_index("he4");
    let ic12 = catalog.get_nuclide_index("c12");
    let in14 = catalog.get_nuclide_index("n14");
    let io16 = catalog.get_nuclide_index("o16");
    let ine20 = catalog.get_nuclide_index("ne20");

    let mut star_mass_h1 = 0.0_f64;
    let mut star_mass_he3 = 0.0_f64;
    let mut star_mass_he4 = 0.0_f64;
    let mut star_mass_c12 = 0.0_f64;
    let mut star_mass_n14 = 0.0_f64;
    let mut star_mass_o16 = 0.0_f64;
    let mut star_mass_ne20 = 0.0_f64;

    for (k, &cell_mass) in cell_masses.iter().take(nz).enumerate() {
        let xa_k = model.cell_xa(k);
        for j in 0..species {
            let cid = Some(model.chem_id[j]);
            if cid == ih1 {
                star_mass_h1 += cell_mass * xa_k[j];
            } else if cid == ihe3 {
                star_mass_he3 += cell_mass * xa_k[j];
            } else if cid == ihe4 {
                star_mass_he4 += cell_mass * xa_k[j];
            } else if cid == ic12 {
                star_mass_c12 += cell_mass * xa_k[j];
            } else if cid == in14 {
                star_mass_n14 += cell_mass * xa_k[j];
            } else if cid == io16 {
                star_mass_o16 += cell_mass * xa_k[j];
            } else if cid == ine20 {
                star_mass_ne20 += cell_mass * xa_k[j];
            }
        }
    }

    Ok(StarMassInfo {
        star_mass_h1: star_mass_h1 / M_SUN,
        star_mass_he3: star_mass_he3 / M_SUN,
        star_mass_he4: star_mass_he4 / M_SUN,
        star_mass_c12: star_mass_c12 / M_SUN,
        star_mass_n14: star_mass_n14 / M_SUN,
        star_mass_o16: star_mass_o16 / M_SUN,
        star_mass_ne20: star_mass_ne20 / M_SUN,
        core: compute_core_masses(model),
        shock: eval_shock_info(model),
    })
}

/// Extracts surface thermodynamic, kinematic, and rotational boundary values
/// (`get_info_at_surface`, `star/private/report.f90:912-944`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.nz == 0` or required surface
/// arrays are empty (`#169`).
pub fn get_info_at_surface(
    model: &StarModel,
) -> Result<SurfaceBoundaryInfo, StarError> {
    if model.nz == 0
        || model.r.is_empty()
        || model.ln_t.is_empty()
        || model.lnd.is_empty()
        || model.lum.is_empty()
    {
        return Err(StarError::InvalidInput(String::from(
            "get_info_at_surface: empty model structure arrays \
             (star/private/report.f90:924-927, #169)",
        )));
    }

    let bdy_v = if model.controls.v_flag {
        *model.v.first().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "get_info_at_surface: v_flag set with empty v array \
                 (star/private/report.f90:928-929, #169)",
            ))
        })?
    } else if model.controls.u_flag {
        model
            .aux
            .u_face_ad
            .first()
            .ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "get_info_at_surface: u_flag set with empty u_face_ad \
                     (star/private/report.f90:930-931, #169)",
                ))
            })?
            .val
    } else {
        0.0
    };

    let (bdy_omega, bdy_omega_div_omega_crit) = if model.controls.rotation_flag
    {
        let surf_rot = eval_surf_avg_rotation_info(model);
        (surf_rot.omega, surf_rot.w_div_w_crit)
    } else {
        (0.0, 0.0)
    };

    Ok(SurfaceBoundaryInfo {
        bdy_time: 0.0,
        bdy_m: model.mstar / M_SUN,
        bdy_r: model.r[0] / R_SUN,
        bdy_lg_t: model.ln_t[0] / LN10,
        bdy_lg_rho: model.lnd[0] / LN10,
        bdy_l: model.lum[0] / L_SUN,
        bdy_v,
        bdy_omega,
        bdy_omega_div_omega_crit,
    })
}

/// Evaluates Mach-1 shock location quantities at 1-based zone `k_shock_1based`
/// and radius `r` in $\mathrm{cm}$ (`get_mach1_location_info`,
/// `star/private/report.f90:947-1026`).
///
/// Note: upstream takes an unused `dbg` boolean flag; `_dbg` is preserved for
/// signature parity.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.nz > 0` and structure arrays
/// needed at `k_shock_1based` are shorter than `model.nz` (`#169`).
pub fn get_mach1_location_info(
    model: &StarModel,
    _dbg: bool,
    k_shock_1based: usize,
    v: Option<&[f64]>,
    r: f64,
) -> Result<Mach1LocationInfo, StarError> {
    let nz = model.nz;
    if nz == 0 || model.r.is_empty() {
        return Ok(Mach1LocationInfo::default());
    }
    if r < model.r_center
        || r > model.r[0]
        || k_shock_1based < 1
        || k_shock_1based > nz
        || !(model.controls.v_flag || model.controls.u_flag)
    {
        return Ok(Mach1LocationInfo::default());
    }
    let Some(vel) = v else {
        return Ok(Mach1LocationInfo::default());
    };
    if vel.len() < nz
        || model.r.len() < nz
        || model.m.len() < nz
        || model.q.len() < nz
        || model.csound.len() < nz
        || model.ln_t.len() < nz
        || model.lnd.len() < nz
        || model.ln_peos.len() < nz
        || model.gamma1.len() < nz
        || model.entropy.len() < nz
        || model.tau.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "get_mach1_location_info: structure or velocity arrays shorter \
             than model.nz (star/private/report.f90:986-1025, #169)",
        )));
    }

    let k_idx = k_shock_1based - 1;
    let (mach1_mass, mach1_q, mach1_velocity) = if k_shock_1based < nz {
        let alfa = (r - model.r[k_idx]) / (model.r[k_idx + 1] - model.r[k_idx]);
        let beta = 1.0 - alfa;
        (
            (alfa * model.m[k_idx + 1] + beta * model.m[k_idx]) / M_SUN,
            alfa * model.q[k_idx + 1] + beta * model.q[k_idx],
            alfa * vel[k_idx + 1] + beta * vel[k_idx],
        )
    } else {
        (model.m[k_idx] / M_SUN, model.q[k_idx], vel[k_idx])
    };

    Ok(Mach1LocationInfo {
        mach1_mass,
        mach1_q,
        mach1_radius: r / R_SUN,
        mach1_velocity,
        mach1_csound: model.csound[k_idx],
        mach1_lg_t: model.ln_t[k_idx] / LN10,
        mach1_lg_rho: model.lnd[k_idx] / LN10,
        mach1_lg_p: model.ln_peos[k_idx] / LN10,
        mach1_gamma1: model.gamma1[k_idx],
        mach1_entropy: model.entropy[k_idx],
        mach1_tau: model.tau[k_idx],
        mach1_k: k_shock_1based,
    })
}

/// Resets all core-boundary fields to zero (`clear_core_info`,
/// `star/private/report.f90:1193-1209`).
pub fn clear_core_info(info: &mut CoreBoundaryInfo) {
    info.kbdy_1based = 0;
    info.mass_msun = 0.0;
    info.radius_rsun = 0.0;
    info.lg_t = 0.0;
    info.lg_rho = 0.0;
    info.lum_lsun = 0.0;
    info.vel_cms = 0.0;
    info.omega = 0.0;
    info.omega_div_omega_crit = 0.0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    fn sample_model() -> StarModel {
        let catalog = NuclideCatalog::builtin_ref();
        let h1_id = catalog.get_nuclide_index("h1").expect("h1");
        let he4_id = catalog.get_nuclide_index("he4").expect("he4");
        let mut model = StarModel::new(
            4,
            vec![h1_id, he4_id],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.q = vec![1.0, 0.75, 0.4, 0.1];
        model.dq = vec![0.25, 0.35, 0.3, 0.1];
        model.m = model.q.iter().map(|q| q * model.mstar).collect();
        model.r_center = 0.0;
        model.r = vec![4.0 * R_SUN, 3.0 * R_SUN, 2.0 * R_SUN, 1.0 * R_SUN];
        model.ln_t = vec![LN10 * 4.0, LN10 * 5.0, LN10 * 6.0, LN10 * 7.0];
        model.lnd = vec![LN10 * (-6.0), LN10 * (-3.0), 0.0, LN10 * 2.0];
        model.ln_peos = vec![LN10 * 5.0, LN10 * 9.0, LN10 * 13.0, LN10 * 17.0];
        model.lum = vec![2.0 * L_SUN, 1.5 * L_SUN, L_SUN, 0.1 * L_SUN];
        model.csound = vec![1.0e6, 2.0e6, 3.0e6, 4.0e6];
        model.gamma1 = vec![5.0 / 3.0; 4];
        model.entropy = vec![10.0, 9.0, 8.0, 7.0];
        model.tau = vec![2.0 / 3.0, 10.0, 100.0, 1000.0];
        model.xa = vec![0.7, 0.3, 0.7, 0.3, 0.2, 0.8, 0.0, 1.0];
        model.ln_s = vec![1.0; 4];
        model
    }

    #[test]
    fn volume_at_q_branches_match_upstream_formulas() {
        let model = sample_model();
        assert_eq!(volume_at_q(&model, 0.0).expect("q=0"), 0.0);

        let v_inner = volume_at_q(&model, 0.05).expect("inner");
        let r3 = model.r[3];
        assert!((v_inner - 0.5 * FOUR_THIRDS_PI * r3 * r3 * r3).abs() < 1.0);

        let v_mid = volume_at_q(&model, 0.55).expect("mid");
        assert!(
            v_mid > 0.0
                && v_mid < FOUR_THIRDS_PI * spyres_math::pow3(model.r[0])
        );

        let v_outer = volume_at_q(&model, 0.9).expect("outer k00=1");
        let r0 = model.r[0];
        assert!(
            (v_outer - FOUR_THIRDS_PI * 0.9 * r0 * r0 * r0).abs()
                < 1.0e-6 * v_outer
        );
    }

    #[test]
    fn mass_surface_mach1_and_clear_smoke() {
        let mut model = sample_model();
        let cell_masses: Vec<f64> =
            model.dq.iter().map(|dq| dq * model.mstar).collect();
        let mass_info =
            get_mass_info(&model, &cell_masses).expect("get_mass_info");
        let expected_h1 = 0.25 * 0.7 + 0.35 * 0.7 + 0.3 * 0.2;
        assert!((mass_info.star_mass_h1 - expected_h1).abs() < 1.0e-12);
        assert!(
            (mass_info.star_mass_h1 + mass_info.star_mass_he4 - 1.0).abs()
                < 1.0e-12
        );

        model.controls.v_flag = true;
        model.v = vec![1.0e5, 2.0e6, 1.0e6, 0.0];
        let surf = get_info_at_surface(&model).expect("surface");
        assert_eq!(surf.bdy_time, 0.0);
        assert!((surf.bdy_r - 4.0).abs() < 1.0e-12);
        assert!((surf.bdy_lg_t - 4.0).abs() < 1.0e-12);
        assert!((surf.bdy_v - 1.0e5).abs() < 1.0e-12);

        let v_copy = model.v.clone();
        let mach1 = get_mach1_location_info(
            &model,
            false,
            2,
            Some(&v_copy),
            2.5 * R_SUN,
        )
        .expect("mach1");
        assert_eq!(mach1.mach1_k, 2);
        assert!((mach1.mach1_radius - 2.5).abs() < 1.0e-12);
        assert!((mach1.mach1_q - 0.575).abs() < 1.0e-12);

        let zero_mach1 =
            get_mach1_location_info(&model, false, 0, Some(&v_copy), R_SUN)
                .expect("zero mach1");
        assert_eq!(zero_mach1.mach1_k, 0);

        let mut bdy = CoreBoundaryInfo {
            kbdy_1based: 3,
            mass_msun: 0.4,
            ..CoreBoundaryInfo::default()
        };
        clear_core_info(&mut bdy);
        assert_eq!(bdy, CoreBoundaryInfo::default());
    }
}
