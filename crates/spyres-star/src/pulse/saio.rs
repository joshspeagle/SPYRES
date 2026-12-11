// SPDX-License-Identifier: GPL-3.0-or-later
//! `SAIO` 20-column pulsation exporter (`star/private/pulse_saio.f90`).

use std::fmt::Write as _;

use spyres_atm::{
    ATM_CHIRHO, ATM_CHIT, ATM_CV, ATM_DELTA_R, ATM_DLNKAP_DLND,
    ATM_DLNKAP_DLNT, ATM_GRADA, ATM_GRADT, ATM_KAP, ATM_LND, ATM_LNP, ATM_LNT,
    ATM_TAU,
};
use spyres_const::{CLIGHT, CRAD, L_SUN, PI, R_SUN};

use super::exporters::at1;
use crate::controls::StarError;
use crate::io::report::cached_photosphere_info;
use crate::pulse::fgong::build_atm_structure_parts;
use crate::pulse::gyre_data::{GyreDataError, GyreDataInput};
use crate::pulse::utils::{
    eval_face_opt, eval_face_rho_strict as eval_face_rho,
    eval_face_strict as eval_face,
    set_segment_indices_strict as set_segment_indices,
};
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

fn gyre_to_pulse_write_err(e: GyreDataError) -> PulseWriteError {
    match e {
        GyreDataError::Upstream(m) => PulseWriteError::Upstream(m.to_owned()),
        GyreDataError::Unported { what, at } => {
            PulseWriteError::Unsupported(format!("{what} ({at})"))
        }
    }
}

/// Populates one `SAIO` 20-column atmosphere row
/// (`get_saio_data::store_saio_data_atm`, `star/private/pulse_saio.f90:163-225`).
///
/// Reproduces MESA `26.4.1`'s `s%cgrav(k)` index in the radiative-luminosity
/// branch (`star/private/pulse_saio.f90:216`), returning [`PulseWriteError::Upstream`]
/// if `tau >= 2/3` and `k_1based > model.cgrav.len()` (`#169`).
///
/// # Errors
/// Returns [`PulseWriteError::Upstream`] if `eval_face` fails or `cgrav(k)` is
/// out of bounds.
pub fn store_saio_data_atm(
    model: &StarModel,
    atm_pt: &[f64; 19],
    k_1based: usize,
    k_a0: usize,
    k_b0: usize,
    x_vec: &[f64],
    y_vec: &[f64],
) -> Result<[f64; 20], PulseWriteError> {
    let r = model.r[0] + atm_pt[ATM_DELTA_R];
    let m = model.m_grav[0];
    let t = spyres_math::exp(atm_pt[ATM_LNT]);
    let rho = spyres_math::exp(atm_pt[ATM_LND]);
    let p = spyres_math::exp(atm_pt[ATM_LNP]);
    let kap = atm_pt[ATM_KAP];
    let c_v = atm_pt[ATM_CV];
    let chi_rho = atm_pt[ATM_CHIRHO];
    let chi_t = atm_pt[ATM_CHIT];
    let kap_rho = atm_pt[ATM_DLNKAP_DLND];
    let kap_t = atm_pt[ATM_DLNKAP_DLNT];
    let nabla = atm_pt[ATM_GRADT];
    let nabla_ad = atm_pt[ATM_GRADA];
    let x =
        eval_face_opt(&model.dq, x_vec, 1, k_a0, k_b0, Some(0.0), Some(1.0))
            .map_err(gyre_to_pulse_write_err)?;
    let y =
        eval_face_opt(&model.dq, y_vec, 1, k_a0, k_b0, Some(0.0), Some(1.0))
            .map_err(gyre_to_pulse_write_err)?;
    let l = model.lum[0];
    let l_rad = if atm_pt[ATM_TAU] >= 2.0 / 3.0 {
        let cgrav_k = *model.cgrav.get(k_1based - 1).ok_or_else(|| {
            PulseWriteError::Upstream(format!(
                "store_saio_data_atm: cgrav({k_1based}) out of bounds \
                 (star/private/pulse_saio.f90:216; #169)"
            ))
        })?;
        (16.0 * PI * CLIGHT * CRAD * cgrav_k * m * t * t * t * t * nabla)
            / (3.0 * p * kap)
    } else {
        l
    };
    Ok([
        r, m, l_rad, t, rho, p, 0.0, kap, c_v, chi_rho, chi_t, 0.0, 0.0,
        kap_rho, kap_t, nabla, nabla_ad, x, y, l,
    ])
}

/// `get_saio_data::store_saio_data_env` (`star/private/pulse_saio.f90:228-292`)
/// for envelope face `k` (1-based) of segment `[ka, kb]`.
///
/// Upstream never assigns `kap` (`point_data(8, j)`, `:246`) in this
/// routine: `kap_rho` and `kap_T` (`:275-276`) and `Lrad` (`:284`) divide by
/// the value `allocate(point_data(20,nn))` (`:115`) left there, which is
/// undefined. The values before that read (`:260-274`) are evaluated in
/// upstream order, and the read itself is the explicit error (`#169`,
/// deferred `#524`).
///
/// # Errors
/// Returns [`PulseWriteError::Upstream`] from any `eval_face` failure, and
/// always at the uninitialized `kap` read (`:275`).
#[allow(clippy::too_many_arguments)]
pub fn store_saio_data_env(
    model: &StarModel,
    gyre_in: &GyreDataInput<'_>,
    eps_grav: &[f64],
    k: usize,
    ka: usize,
    kb: usize,
) -> Result<[f64; 20], PulseWriteError> {
    let nz = model.nz;
    let e = gyre_to_pulse_write_err;
    // `star/private/pulse_saio.f90:260-274`.
    let _r = at1(&model.r, k);
    let _m = at1(&model.m_grav, k);
    let _t = eval_face(&model.dq, &model.t, k, 1, nz).map_err(e)?;
    let _rho = if model.controls.interpolate_rho_for_pulse_data {
        eval_face(&model.dq, &model.rho, k, ka, kb).map_err(e)?
    } else {
        eval_face_rho(gyre_in, k, ka, kb).map_err(e)?
    };
    let _p = eval_face(&model.dq, &model.peos, k, 1, nz).map_err(e)?;
    let _eps = eval_face(&model.dq, &model.eps_nuc, k, ka, kb).map_err(e)?
        + eval_face(&model.dq, eps_grav, k, ka, kb).map_err(e)?;
    let _c_v = eval_face(&model.dq, &model.cv, k, ka, kb).map_err(e)?;
    let _chi_rho =
        eval_face(&model.dq, &model.chi_rho, k, ka, kb).map_err(e)?;
    let _chi_t = eval_face(&model.dq, &model.chi_t, k, ka, kb).map_err(e)?;
    let _eps_rho =
        eval_face(&model.dq, &model.d_epsnuc_dlnd, k, ka, kb).map_err(e)?;
    let _eps_t =
        eval_face(&model.dq, &model.d_epsnuc_dlnt, k, ka, kb).map_err(e)?;
    Err(PulseWriteError::Upstream(String::from(
        "get_saio_data: store_saio_data_env reads uninitialized kap \
         before computing kap_rho, kap_T, and Lrad \
         (star/private/pulse_saio.f90:246, 275-284; #169)",
    )))
}

/// Upstream `get_saio_data` (`star/private/pulse_saio.f90:37-295`).
///
/// In MESA `26.4.1`, `store_saio_data_env` (`star/private/pulse_saio.f90:246, 275-284`)
/// divides by `kap` (`point_data(8, j)`) without initializing it first,
/// so executing any envelope row reads undefined memory (`#169`, deferred `#524`).
///
/// # Errors
/// Returns [`PulseWriteError::Upstream`] whenever `store_saio_data_env` would
/// execute (`nz > 0 && (keep_surface_point || nz > 1)`) or if `build_atm`
/// stops, and [`PulseWriteError::Unsupported`] for non-`T_tau` atmosphere
/// options.
pub fn get_saio_data_strict(
    model: &StarModel,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<(Vec<f64>, Vec<[f64; 20]>), PulseWriteError> {
    let nz = model.nz;
    let mut rows: Vec<[f64; 20]> = Vec::new();
    if add_atmosphere {
        let gyre_in = GyreDataInput::from_model(model)
            .map_err(gyre_to_pulse_write_err)?;
        let (k_a, k_b) = set_segment_indices(&gyre_in, false)
            .map_err(gyre_to_pulse_write_err)?;
        let atm_ctx = gyre_in.atm.as_ref().ok_or_else(|| {
            PulseWriteError::Upstream(String::from(
                "get_saio_data: add_atmosphere requires GyreAtmInput",
            ))
        })?;
        let atm = build_atm_structure_parts(&gyre_in, atm_ctx)
            .map_err(gyre_to_pulse_write_err)?;
        // `nn_atm = n_atm - 1` (`star/private/pulse_saio.f90:84`): with
        // `n_atm = 0`, `nn` is one short of the rows the envelope loop
        // stores and the last store writes past `point_data(:, nn)`,
        // undefined (`#169`).
        let n_atm = atm.points.len();
        if n_atm == 0 {
            return Err(PulseWriteError::Upstream(String::from(
                "get_saio_data: build_atm returned no points, so the envelope \
                 loop writes past point_data(:, nn) \
                 (star/private/pulse_saio.f90:84, 97, 134-150; #169)",
            )));
        }
        let (x_vec, y_vec) = eval_cell_xy(model)
            .map_err(|e| PulseWriteError::Upstream(e.to_string()))?;
        for (idx0, atm_pt) in atm.points[..n_atm - 1].iter().enumerate() {
            rows.push(store_saio_data_atm(
                model,
                atm_pt,
                idx0 + 1,
                k_a[0],
                k_b[0],
                &x_vec,
                &y_vec,
            )?);
        }
    }
    // Envelope (`star/private/pulse_saio.f90:132-150`): the first row
    // `store_saio_data_env` stores stops at its uninitialized `kap` read.
    if nz > 0 && (keep_surface_point || nz > 1) {
        let gyre_in = GyreDataInput::from_model(model)
            .map_err(gyre_to_pulse_write_err)?;
        let (k_a, k_b) = set_segment_indices(&gyre_in, false)
            .map_err(gyre_to_pulse_write_err)?;
        let eps_grav: Vec<f64> =
            model.eps_grav_ad.iter().map(|a| a.val).collect();
        let k = if keep_surface_point { 1 } else { 2 };
        rows.push(store_saio_data_env(
            model, &gyre_in, &eps_grav, k, k_a[0], k_b[0],
        )?);
    }
    rows.reverse();
    // `star/private/pulse_saio.f90:105` reads cached `s% photosphere_r`.
    let phot = cached_photosphere_info(model)
        .map_err(|e| PulseWriteError::Upstream(e.to_string()))?;
    let r_outer = R_SUN * phot.r_rsun;
    let (Some(&m_outer), Some(&l1)) = (model.m_grav.first(), model.lum.first())
    else {
        return Err(PulseWriteError::Upstream(String::from(
            "get_saio_data: m_grav(1) and L(1) read out of bounds with nz = 0 \
             (star/private/pulse_saio.f90:106-109; #169)",
        )));
    };
    Ok((
        vec![
            m_outer,
            spyres_math::log10(l1 / L_SUN),
            spyres_math::log10(r_outer / R_SUN),
            model.star_age,
        ],
        rows,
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

