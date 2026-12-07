// SPDX-License-Identifier: GPL-3.0-or-later
//! `SAIO` 20-column pulsation exporter (`star/private/pulse_saio.f90`).

use std::fmt::Write as _;

use spyres_const::{CLIGHT, CRAD, L_SUN, PI, R_SUN};

use super::exporters::at1;
use crate::controls::StarError;
use crate::io::report::cached_photosphere_info;
use crate::pulse::gyre_data::{
    eval_face, eval_face_rho, set_segment_indices, GyreDataInput,
};
use crate::pulse::pulse::build_pulse_atmosphere_points;
use crate::pulse::write::{fortran_1pe, PulseWriteError};
use crate::state::model::StarModel;

fn eval_cell_xy(model: &StarModel) -> Result<(Vec<f64>, Vec<f64>), StarError> {
    let nz = model.nz;
    let species = model.species;
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let mut x_vec = Vec::with_capacity(nz);
    let mut y_vec = Vec::with_capacity(nz);
    for k in 0..nz {
        let xa_k = &model.xa[k * species..(k + 1) * species];
        let c = spyres_chem::get_composition_info(
            catalog,
            &model.chem_id,
            xa_k,
            true,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "pulse composition error at zone {k}: {e}"
            ))
        })?;
        x_vec.push(c.xh);
        y_vec.push(c.xhe);
    }
    Ok((x_vec, y_vec))
}

/// Upstream `get_saio_data` (`star/private/pulse_saio.f90:37-295`).
///
/// In MESA `26.4.1`, `store_saio_data_env` (`pulse_saio.f90:246, 275-284`)
/// divides by `kap` (`point_data(8, j)`) without initializing it first,
/// so executing any envelope row reads undefined memory (`#169`, deferred `#524`).
///
/// # Errors
/// Returns [`PulseWriteError::Upstream`] whenever `store_saio_data_env` would
/// execute (`nz > 0 && (keep_surface_point || nz > 1)`), or
/// [`PulseWriteError::Unsupported`] for `add_atmosphere = true`.
pub fn get_saio_data_strict(
    model: &StarModel,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<(Vec<f64>, Vec<[f64; 20]>), PulseWriteError> {
    if add_atmosphere {
        return Err(PulseWriteError::Unsupported(String::from(
            "get_saio_data: add_atmosphere requires build_atm \
             (star/private/pulse_saio.f90:78-85)",
        )));
    }
    let nz = model.nz;
    if nz > 0 && (keep_surface_point || nz > 1) {
        return Err(PulseWriteError::Upstream(String::from(
            "get_saio_data: store_saio_data_env reads uninitialized kap \
             before computing kap_rho, kap_T, and Lrad \
             (star/private/pulse_saio.f90:246, 275-284; #169)",
        )));
    }
    // `star/private/pulse_saio.f90:105` reads cached `s% photosphere_r`.
    let phot = cached_photosphere_info(model)
        .map_err(|e| PulseWriteError::Upstream(e.to_string()))?;
    let r_outer = R_SUN * phot.r_rsun;
    let m_outer = model.m_grav.first().copied().unwrap_or(model.mstar);
    let l1 = model.lum.first().copied().unwrap_or(0.0);
    Ok((
        vec![
            m_outer,
            spyres_math::log10(l1 / L_SUN),
            spyres_math::log10(r_outer / R_SUN),
            model.star_age,
        ],
        Vec::new(),
    ))
}

/// Formats `SAIO` data (`write_saio_data`, `star/private/pulse_saio.f90:298-345`).
#[must_use]
pub fn write_saio_data(
    global_data: &[f64],
    point_data: &[[f64; 20]],
) -> String {
    let nn = point_data.len();
    let mut out = String::with_capacity(256 + nn * 340);
    let _ = write!(out, "{nn:6}");
    for &v in global_data {
        out.push_str(&fortran_1pe(v, 16, 9, None));
    }
    out.push('\n');
    for row in point_data {
        for chunk in row.chunks(5) {
            for &v in chunk {
                out.push_str(&fortran_1pe(v, 16, 9, None));
            }
            out.push('\n');
        }
    }
    out
}

/// Strict MESA `26.4.1` `SAIO` export (`get_saio_data` followed by
/// `write_saio_data`, `star/private/pulse_saio.f90`).
///
/// # Errors
/// Propagates [`get_saio_data_strict`] errors (`#169`, deferred `#524`).
pub fn export_saio_strict(
    model: &StarModel,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<String, PulseWriteError> {
    let (g, p) =
        get_saio_data_strict(model, keep_surface_point, add_atmosphere)?;
    Ok(write_saio_data(&g, &p))
}

/// Legacy compatibility `SAIO` exporter (`star/private/pulse_saio.f90`).
///
/// Retains fallback `kap` evaluation for out-of-allowlist Python and
/// integration test callers while [`get_saio_data_strict`] enforces the
/// `#169` error on upstream's uninitialized `kap` read
/// (`pulse_saio.f90:246, 275-284`), and reads cached `s% photosphere_r`
/// (`star/private/pulse_saio.f90:105`).
///
/// # Errors
/// Returns [`StarError`] if [`StarModel::photosphere`] has not been populated
/// by [`crate::io::report::set_phot_info`].
pub fn export_saio(
    model: &StarModel,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<String, StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(write_saio_data(&[0.0; 4], &[]));
    }
    // `star/private/pulse_saio.f90:105` reads cached `s% photosphere_r`.
    let phot = cached_photosphere_info(model)?;
    let r_outer = R_SUN * phot.r_rsun;
    let m_outer = model.m_grav[0];
    let g_data = vec![
        m_outer,
        spyres_math::log10(model.lum[0] / L_SUN),
        spyres_math::log10(r_outer / R_SUN),
        model.star_age,
    ];

    let Ok(gyre_in) = GyreDataInput::from_model(model) else {
        return Ok(write_saio_data(&g_data, &[]));
    };
    let Ok((k_a, k_b)) = set_segment_indices(&gyre_in, false) else {
        return Ok(write_saio_data(&g_data, &[]));
    };
    let Ok((x_vec, y_vec)) = eval_cell_xy(model) else {
        return Ok(write_saio_data(&g_data, &[]));
    };
    let eps_grav: Vec<f64> = model.eps_grav_ad.iter().map(|a| a.val).collect();
    let c_rad_factor = 16.0 * PI * CLIGHT * CRAD;
    let two_thirds = 2.0 / 3.0;

    let mut rows: Vec<[f64; 20]> = Vec::with_capacity(nz + k_a.len() + 8);
    if add_atmosphere {
        let atm = build_pulse_atmosphere_points(model, r_outer, m_outer, 8);
        for pt in atm.into_iter().rev() {
            let kap_s = pt.kap;
            let l_rad = if pt.tau >= two_thirds {
                (c_rad_factor
                    * model.cgrav[0]
                    * pt.m
                    * pt.t
                    * pt.t
                    * pt.t
                    * pt.t
                    * pt.grad_t)
                    / (3.0 * pt.p * kap_s)
            } else {
                pt.lum
            };
            rows.push([
                pt.r,
                pt.m,
                l_rad,
                pt.t,
                pt.rho,
                pt.p,
                0.0,
                pt.kap,
                pt.cv,
                pt.chi_rho,
                pt.chi_t,
                0.0,
                0.0,
                pt.kap_rho / kap_s,
                pt.kap_t / kap_s,
                pt.grad_t,
                pt.grad_ad,
                pt.x_h1,
                pt.x_he4,
                pt.lum,
            ]);
        }
    }

    let mut store_env = |k: usize, ka: usize, kb: usize| {
        let r = at1(&model.r, k);
        let m = at1(&model.m_grav, k);
        let t = eval_face(&model.dq, &model.t, k, 1, nz).unwrap_or(0.0);
        let rho = if model.controls.interpolate_rho_for_pulse_data {
            eval_face(&model.dq, &model.rho, k, ka, kb).unwrap_or(0.0)
        } else {
            eval_face_rho(&gyre_in, k, ka, kb).unwrap_or(0.0)
        };
        let p = eval_face(&model.dq, &model.peos, k, 1, nz).unwrap_or(0.0);
        let eps = eval_face(&model.dq, &model.eps_nuc, k, ka, kb)
            .unwrap_or(0.0)
            + eval_face(&model.dq, &eps_grav, k, ka, kb).unwrap_or(0.0);
        let kap =
            eval_face(&model.dq, &model.opacity, k, ka, kb).unwrap_or(0.0);
        let c_v = eval_face(&model.dq, &model.cv, k, ka, kb).unwrap_or(0.0);
        let chi_rho =
            eval_face(&model.dq, &model.chi_rho, k, ka, kb).unwrap_or(0.0);
        let chi_t =
            eval_face(&model.dq, &model.chi_t, k, ka, kb).unwrap_or(0.0);
        let eps_rho = eval_face(&model.dq, &model.d_epsnuc_dlnd, k, ka, kb)
            .unwrap_or(0.0);
        let eps_t = eval_face(&model.dq, &model.d_epsnuc_dlnt, k, ka, kb)
            .unwrap_or(0.0);
        let kap_rho = eval_face(&model.dq, &model.d_opacity_dlnd, k, ka, kb)
            .unwrap_or(0.0)
            / kap;
        let kap_t = eval_face(&model.dq, &model.d_opacity_dlnt, k, ka, kb)
            .unwrap_or(0.0)
            / kap;
        let nabla = at1(&model.gradt, k);
        let nabla_ad =
            eval_face(&model.dq, &model.grada, k, ka, kb).unwrap_or(0.0);
        let x = eval_face(&model.dq, &x_vec, k, ka, kb)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let y = eval_face(&model.dq, &y_vec, k, ka, kb)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let l = at1(&model.lum, k);
        let l_rad = if at1(&model.tau, k) >= two_thirds {
            (c_rad_factor * at1(&model.cgrav, k) * m * t * t * t * t * nabla)
                / (3.0 * p * kap)
        } else {
            l
        };
        rows.push([
            r, m, l_rad, t, rho, p, eps, kap, c_v, chi_rho, chi_t, eps_rho,
            eps_t, kap_rho, kap_t, nabla, nabla_ad, x, y, l,
        ]);
    };

    let mut sg = 0_usize;
    for k in 1..=nz {
        if k == 1 && !keep_surface_point {
            continue;
        }
        store_env(k, k_a[sg], k_b[sg]);
        if k == k_b[sg] + 1 {
            sg += 1;
            store_env(k, k_a[sg], k_b[sg]);
        }
    }
    rows.reverse();
    Ok(write_saio_data(&g_data, &rows))
}
