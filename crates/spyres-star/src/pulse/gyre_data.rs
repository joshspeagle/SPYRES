// SPDX-License-Identifier: GPL-3.0-or-later
//! In-memory GYRE pulsation data: `star_get_pulse_data(id, 'GYRE', ...)`,
//! i.e. `get_gyre_data` (`star/private/pulse_gyre.f90:38-416`), with the
//! `pulse_utils` helpers it calls (`star/private/pulse_utils.f90`) and
//! `interp_val_to_pt` (`star/private/star_utils.f90:779-811`), transcribed
//! in upstream order of operations (#170, package G3b).
//!
//! The producer reads a [`GyreDataInput`] view of the star (MESA cell
//! index `k = 1..nz`, surface first, stored 0-based) and returns
//! `global_data(3)` and `point_data(n_cols, nn)` in GYRE order (centre to
//! surface), which is what MESA passes to GYRE's `set_model`.
//!
//! Schemas 101, 110, and 120 (`eps_grav` column), with or
//! without the central point, with or without the surface point, with or
//! without an attached `build_atm` atmosphere, interpolated or mass-conserving
//! face densities, and capped or uncapped composition double points.

use spyres_const::{FOUR_THIRDS, PI, RSUN};
use spyres_eos::EosConfig;

use crate::pulse::atm_unwired::store_point_data_atm_gyre;
use crate::pulse::fgong::{build_atm_structure_parts, PulseAtmInput};
pub(crate) use crate::pulse::utils::{
    eval_center_rho_strict as eval_center_rho,
    eval_center_strict as eval_center,
    eval_face_a_ast_strict as eval_face_a_ast,
    eval_face_rho_strict as eval_face_rho, eval_face_strict as eval_face,
    set_segment_indices_strict as set_segment_indices,
};
use crate::state::model::StarModel;

/// `interp_val_to_pt(v, k, sz, dq, str)` (`star/private/star_utils.f90:779-811`)
/// delegating to [`crate::pulse::utils::interp_val_to_pt_strict`].
#[allow(dead_code)]
fn interp_val_to_pt(
    v: &[f64],
    k: usize,
    sz: usize,
    dq: &[f64],
) -> Result<f64, GyreDataError> {
    crate::pulse::utils::interp_val_to_pt_strict(v, k, sz, dq)
}

/// [`interp_val_to_pt`] on 1-based sub-arrays (`star/private/star_utils.f90:779-811`).
pub(crate) fn interp_val_to_pt_slices(
    v: &[f64],
    k: usize,
    sz: usize,
    dq: &[f64],
) -> Result<f64, GyreDataError> {
    interp_val_to_pt(v, k, sz, dq)
}

/// Errors of [`get_gyre_data`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GyreDataError {
    /// An upstream `mesa_error` stop or `ierr /= 0` return.
    Upstream(&'static str),
    /// A branch that needs routines not ported yet.
    Unported {
        /// What the branch does.
        what: &'static str,
        /// Upstream location.
        at: &'static str,
    },
}

impl std::fmt::Display for GyreDataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Upstream(m) => write!(f, "get_gyre_data: {m}"),
            Self::Unported { what, at } => {
                write!(f, "get_gyre_data path not ported: {what} ({at})")
            }
        }
    }
}

impl std::error::Error for GyreDataError {}

/// Atmospheric metadata and surface composition required by `build_atm`
/// (`star/private/atm_support.f90:1001-1287`) when exporting pulse data
/// with `add_atmosphere = true`.
#[derive(Debug, Clone, Copy)]
pub struct GyreAtmInput<'a> {
    /// Atmosphere controls and opacity settings (`PulseAtmInput`).
    pub atm: PulseAtmInput<'a>,
    /// `s%species`.
    pub species: usize,
    /// `s%chem_id` (`[species]`).
    pub chem_id: &'a [usize],
    /// Surface cell mass fractions `s%xa(:, 1)` (`[species]`).
    pub xa_surf: &'a [f64],
    /// `s%eos_handle` settings.
    pub eos_config: &'a EosConfig,
    /// `s%Teff` (K).
    pub teff: f64,
}

/// The star state `get_gyre_data` reads, as MESA's `star_info` fields.
/// Every slice has length `nz`; element `k-1` is MESA cell or face `k`.
#[derive(Debug, Clone)]
pub struct GyreDataInput<'a> {
    /// `s%r` (cm, faces).
    pub r: &'a [f64],
    /// `s%m` (g, faces).
    pub m: &'a [f64],
    /// `s%m_grav` (g, faces).
    pub m_grav: &'a [f64],
    /// `s%dm` (g, cells).
    pub dm: &'a [f64],
    /// `s%dq` (cells).
    pub dq: &'a [f64],
    /// `s%rmid` (cm, cells).
    pub rmid: &'a [f64],
    /// `s%L` (erg/s, faces).
    pub l: &'a [f64],
    /// `s%Peos` (cells).
    pub peos: &'a [f64],
    /// `s%rho` (cells).
    pub rho: &'a [f64],
    /// `s%T` (cells).
    pub t: &'a [f64],
    /// `s%mu` (cells), used only for double points.
    pub mu: &'a [f64],
    /// `s%brunt_N2` (faces).
    pub brunt_n2: &'a [f64],
    /// `s%grav` (faces).
    pub grav: &'a [f64],
    /// `s%cgrav` (faces).
    pub cgrav: &'a [f64],
    /// `s%gamma1` (cells).
    pub gamma1: &'a [f64],
    /// `s%grada` (cells).
    pub grada: &'a [f64],
    /// `s%chiT` (cells).
    pub chi_t: &'a [f64],
    /// `s%chiRho` (cells).
    pub chi_rho: &'a [f64],
    /// `s%gradT` (faces).
    pub grad_t: &'a [f64],
    /// `s%opacity` (cells).
    pub opacity: &'a [f64],
    /// `s%d_opacity_dlnT` (cells).
    pub d_opacity_dlnt: &'a [f64],
    /// `s%d_opacity_dlnd` (cells).
    pub d_opacity_dlnd: &'a [f64],
    /// `s%eps_nuc` (cells).
    pub eps_nuc: &'a [f64],
    /// `s%d_epsnuc_dlnT` (cells).
    pub d_epsnuc_dlnt: &'a [f64],
    /// `s%d_epsnuc_dlnd` (cells).
    pub d_epsnuc_dlnd: &'a [f64],
    /// `s%omega` (faces).
    pub omega: &'a [f64],
    /// `s%photosphere_r` ($R_\odot$).
    pub photosphere_r: f64,
    /// `s%gyre_data_schema`.
    pub gyre_data_schema: i32,
    /// `s%rotation_flag`.
    pub rotation_flag: bool,
    /// `s%interpolate_rho_for_pulse_data`.
    pub interpolate_rho_for_pulse_data: bool,
    /// `s%add_double_points_to_pulse_data`.
    pub add_double_points_to_pulse_data: bool,
    /// `s%threshold_grad_mu_for_double_point`.
    pub threshold_grad_mu_for_double_point: f64,
    /// `s%max_number_of_double_points`.
    pub max_number_of_double_points: i32,
    /// `s%calculate_Brunt_N2`.
    pub calculate_brunt_n2: bool,
    /// `s%eps_grav_ad%val` (cells), required for `gyre_data_schema == 120`.
    pub eps_grav: Option<Vec<f64>>,
    /// Atmospheric controls and surface state for `add_atmosphere = true`.
    pub atm: Option<GyreAtmInput<'a>>,
}

/// 1-based view of a slice.
#[derive(Clone, Copy)]
struct V<'a>(&'a [f64]);

impl V<'_> {
    fn at(self, k: usize) -> f64 {
        self.0[k - 1]
    }
}

/// `get_gyre_data(id, add_center_point, keep_surface_point, add_atmosphere,
/// global_data, point_data, ierr)` (`star/private/pulse_gyre.f90:38-416`).
///
/// Returns `global_data = [M, R, L]` and the point data with
/// `point_data[j][c]` holding `point_data(c+1, j+1)` upstream, `j` from
/// the centre outwards.
///
/// # Errors
///
/// [`GyreDataError::Unported`] for non-`T_tau` atmosphere options or
/// `use_other_kap = .true.` in `build_atm`; [`GyreDataError::Upstream`] where
/// upstream stops or input dimensions are missing.
#[allow(clippy::too_many_lines)]
pub fn get_gyre_data(
    s: &GyreDataInput<'_>,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), GyreDataError> {
    let nz = s.r.len();
    let (k_a, k_b) = set_segment_indices(s, add_center_point)?;
    let n_sg = k_a.len();
    let atm_opt = if add_atmosphere {
        let ctx = s.atm.as_ref().ok_or(GyreDataError::Upstream(
            "get_gyre_data: add_atmosphere requires GyreAtmInput",
        ))?;
        Some(build_atm_structure_parts(s, ctx)?)
    } else {
        None
    };
    // `n_atm = s%atm_structure_num_pts`, `nn_atm = n_atm - 1`
    // (`star/private/pulse_gyre.f90:103-104`). With `n_atm = 0` upstream's
    // `nn` is one short and the `j /= nn+1` check stops (`:249`).
    let n_atm = atm_opt.as_ref().map_or(0, |a| a.points.len());
    if add_atmosphere && n_atm == 0 {
        return Err(GyreDataError::Upstream(
            "Invalid cell index in get_gyre_data",
        ));
    }
    let nn_atm = n_atm.saturating_sub(1);
    let n_env = nz;
    let nn_env = if keep_surface_point {
        n_env + n_sg - 1
    } else {
        n_env - 1 + n_sg - 1
    };
    let nn = if add_center_point {
        nn_env + nn_atm + 1
    } else {
        nn_env + nn_atm
    };
    let n_cols = match s.gyre_data_schema {
        101 | 110 => 18usize,
        120 => 19usize,
        _ => return Err(GyreDataError::Upstream("invalid gyre_data_schema")),
    };
    let eps_grav_slice: Option<&[f64]> = if n_cols == 19 {
        let eg = s.eps_grav.as_deref().ok_or(GyreDataError::Upstream(
            "get_gyre_data: gyre_data_schema 120 requires eps_grav",
        ))?;
        if eg.len() < nz {
            return Err(GyreDataError::Upstream(
                "get_gyre_data: eps_grav shorter than nz",
            ));
        }
        Some(eg)
    } else {
        None
    };
    let omega_col = n_cols - 1;
    let global_data =
        vec![V(s.m_grav).at(1), RSUN * s.photosphere_r, V(s.l).at(1)];

    // point_data(n_cols, nn) in storage order (surface first).
    let mut pd = vec![vec![0.0_f64; n_cols]; nn + 1];
    let (rr, m_grav, ll, dq) = (V(s.r), V(s.m_grav), V(s.l), s.dq);
    let mut j = 1usize;

    // Atmosphere (skip the base point to smooth the transition;
    // `star/private/pulse_gyre.f90:219-222`).
    if let Some(ref atm) = atm_opt {
        for atm_pt in &atm.points[..nn_atm] {
            let mut eg = 0.0_f64;
            let row = store_point_data_atm_gyre(
                s,
                atm_pt,
                eps_grav_slice.map(|_| &mut eg),
            );
            let p = &mut pd[j];
            p[..17].copy_from_slice(&row[..17]);
            if n_cols == 19 {
                p[17] = eg;
            }
            p[omega_col] = row[17];
            j += 1;
        }
    }

    // store_point_data_env (star/private/pulse_gyre.f90:317-362)
    let store_env = |j: usize,
                     k: usize,
                     k_a: usize,
                     k_b: usize,
                     pd: &mut [Vec<f64>]|
     -> Result<(), GyreDataError> {
        let p = &mut pd[j];
        p[0] = rr.at(k);
        p[1] = m_grav.at(k);
        p[2] = ll.at(k);
        p[3] = eval_face(dq, s.peos, k, 1, nz)?;
        p[5] = if s.interpolate_rho_for_pulse_data {
            eval_face(dq, s.rho, k, k_a, k_b)?
        } else {
            eval_face_rho(s, k, k_a, k_b)?
        };
        p[4] = eval_face(dq, s.t, k, 1, nz)?;
        p[7] = eval_face_a_ast(s, k, k_a, k_b)? * V(s.grav).at(k) / rr.at(k);
        p[8] = eval_face(dq, s.gamma1, k, k_a, k_b)?;
        p[9] = eval_face(dq, s.grada, k, k_a, k_b)?;
        p[10] = eval_face(dq, s.chi_t, k, k_a, k_b)?
            / eval_face(dq, s.chi_rho, k, k_a, k_b)?;
        p[6] = V(s.grad_t).at(k);
        p[11] = eval_face(dq, s.opacity, k, k_a, k_b)?;
        p[12] = eval_face(dq, s.d_opacity_dlnt, k, k_a, k_b)?;
        p[13] = eval_face(dq, s.d_opacity_dlnd, k, k_a, k_b)?;
        p[14] = eval_face(dq, s.eps_nuc, k, k_a, k_b)?;
        p[15] = eval_face(dq, s.d_epsnuc_dlnt, k, k_a, k_b)?;
        p[16] = eval_face(dq, s.d_epsnuc_dlnd, k, k_a, k_b)?;
        if let Some(eg) = eps_grav_slice {
            p[17] = eval_face(dq, eg, k, k_a, k_b)?;
        }
        if s.rotation_flag {
            p[omega_col] = V(s.omega).at(k);
        } else {
            // Upstream assigns the whole column (`Omega_rot = 0d0`).
            for q in pd.iter_mut() {
                q[omega_col] = 0.0;
            }
        }
        Ok(())
    };

    let mut sg = 0usize;
    for k in 1..=n_env {
        if k == 1 && !keep_surface_point {
            continue;
        }
        store_env(j, k, k_a[sg], k_b[sg], &mut pd)?;
        j += 1;
        if k == k_b[sg] + 1 {
            sg += 1;
            store_env(j, k, k_a[sg], k_b[sg], &mut pd)?;
            j += 1;
        }
    }

    // store_point_data_ctr (star/private/pulse_gyre.f90:365-414)
    if add_center_point {
        let (k_a, k_b) = (k_a[n_sg - 1], k_b[n_sg - 1]);
        let rmid = s.rmid;
        let p = &mut pd[j];
        p[0] = 0.0;
        p[1] = 0.0;
        p[2] = 0.0;
        p[3] = eval_center(rmid, s.peos, 1, nz)?;
        p[5] = if s.interpolate_rho_for_pulse_data {
            eval_center(rmid, s.rho, k_a, k_b)?
        } else {
            eval_center_rho(s, k_b)
        };
        // at the centre d2P/dr2 = -4 pi G rho^2/3
        let d2p_dr2_c = -(FOUR_THIRDS * PI * V(s.cgrav).at(nz) * (p[5] * p[5]));
        let rm = V(rmid).at(nz);
        p[3] = V(s.peos).at(nz) - 0.5 * d2p_dr2_c * (rm * rm);
        p[4] = eval_center(rmid, s.t, 1, nz)?;
        p[7] = 0.0;
        p[8] = eval_center(rmid, s.gamma1, k_a, k_b)?;
        p[9] = eval_center(rmid, s.grada, k_a, k_b)?;
        p[10] = eval_center(rmid, s.chi_t, k_a, k_b)?
            / eval_center(rmid, s.chi_rho, k_a, k_b)?;
        p[6] = eval_center(s.r, s.grad_t, k_a, k_b)?;
        p[11] = eval_center(rmid, s.opacity, k_a, k_b)?;
        p[12] = eval_center(rmid, s.d_opacity_dlnt, k_a, k_b)?;
        p[13] = eval_center(rmid, s.d_opacity_dlnd, k_a, k_b)?;
        p[14] = eval_center(rmid, s.eps_nuc, k_a, k_b)?;
        p[15] = eval_center(rmid, s.d_epsnuc_dlnt, k_a, k_b)?;
        p[16] = eval_center(rmid, s.d_epsnuc_dlnd, k_a, k_b)?;
        if let Some(eg) = eps_grav_slice {
            p[17] = eval_center(rmid, eg, k_a, k_b)?;
        }
        p[omega_col] = if s.rotation_flag {
            eval_center(s.r, s.omega, k_a, k_b)?
        } else {
            0.0
        };
        j += 1;
    }

    if j != nn + 1 {
        return Err(GyreDataError::Upstream(
            "Invalid cell index in get_gyre_data",
        ));
    }
    // point_data = point_data(:,nn:1:-1)
    let point_data: Vec<Vec<f64>> =
        (1..=nn).rev().map(|jj| pd[jj].clone()).collect();
    Ok((global_data, point_data))
}

impl<'a> GyreDataInput<'a> {
    /// The view of a [`StarModel`] that `get_gyre_data` reads, with cached
    /// `photosphere_r` from [`crate::io::report::cached_photosphere_info`]
    /// (`star/private/pulse_gyre.f90:205`, populated by `set_phot_info`).
    ///
    /// # Errors
    ///
    /// [`GyreDataError::Upstream`] if a model array is shorter than `nz` or if
    /// [`StarModel::photosphere`] has not been populated by `set_phot_info`.
    pub fn from_model(model: &'a StarModel) -> Result<Self, GyreDataError> {
        let nz = model.nz;
        let take = |v: &'a [f64]| -> Result<&'a [f64], GyreDataError> {
            v.get(..nz)
                .ok_or(GyreDataError::Upstream("model array shorter than nz"))
        };
        // `star/private/pulse_gyre.f90:205` reads cached `s% photosphere_r`.
        let photosphere_r = crate::io::report::cached_photosphere_info(model)
            .map_err(|_| {
                GyreDataError::Upstream(
                    "photosphere cache is empty; call set_phot_info before reading photosphere_r",
                )
            })?
            .r_rsun;
        let c = &model.controls;
        Ok(Self {
            r: take(&model.r)?,
            m: take(&model.m)?,
            m_grav: take(&model.m_grav)?,
            dm: take(&model.dm)?,
            dq: take(&model.dq)?,
            rmid: take(&model.rmid)?,
            l: take(&model.lum)?,
            peos: take(&model.peos)?,
            rho: take(&model.rho)?,
            t: take(&model.t)?,
            mu: take(&model.mu)?,
            brunt_n2: take(&model.brunt_n2)?,
            grav: take(&model.grav)?,
            cgrav: take(&model.cgrav)?,
            gamma1: take(&model.gamma1)?,
            grada: take(&model.grada)?,
            chi_t: take(&model.chi_t)?,
            chi_rho: take(&model.chi_rho)?,
            grad_t: take(&model.gradt)?,
            opacity: take(&model.opacity)?,
            d_opacity_dlnt: take(&model.d_opacity_dlnt)?,
            d_opacity_dlnd: take(&model.d_opacity_dlnd)?,
            eps_nuc: take(&model.eps_nuc)?,
            d_epsnuc_dlnt: take(&model.d_epsnuc_dlnt)?,
            d_epsnuc_dlnd: take(&model.d_epsnuc_dlnd)?,
            omega: take(&model.omega)?,
            photosphere_r,
            gyre_data_schema: c.gyre_data_schema,
            rotation_flag: c.rotation_flag,
            interpolate_rho_for_pulse_data: c.interpolate_rho_for_pulse_data,
            add_double_points_to_pulse_data: c.add_double_points_to_pulse_data,
            threshold_grad_mu_for_double_point: c
                .threshold_grad_mu_for_double_point,
            max_number_of_double_points: c.max_number_of_double_points,
            calculate_brunt_n2: c.calculate_brunt_n2,
            eps_grav: model
                .eps_grav_ad
                .get(..nz)
                .map(|ad| ad.iter().map(|a| a.val).collect()),
            atm: PulseAtmInput::from_model(model).map(|atm| GyreAtmInput {
                atm,
                species: model.species,
                chem_id: &model.chem_id,
                xa_surf: model.xa.get(..model.species).unwrap_or(&[]),
                eos_config: &model.eos_config,
                teff: model.teff,
            }),
        })
    }
}

/// `star_get_pulse_data(id, 'GYRE', add_center_point, keep_surface_point,
/// add_atmosphere, global_data, point_data, ierr)`
/// (`get_pulse_data`, `star/private/pulse.f90:89-147`, `GYRE` branch) on a
/// SPYRES model.
///
/// # Errors
///
/// As [`GyreDataInput::from_model`] and [`get_gyre_data`].
///
/// For `gyre_data_schema = 120` upstream first re-evaluates
/// `eval_eps_grav_and_partials` for every cell in place
/// (`star/private/pulse_gyre.f90:191-200`) and stores the faces of the new
/// `s% eps_grav_ad% val`. This function does the same on a copy of `model`,
/// so the returned data are upstream's; [`star_get_pulse_data_gyre_in_place`]
/// also keeps the re-evaluated `eps_grav_ad` on the caller's model, as
/// upstream does.
pub fn star_get_pulse_data_gyre(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), GyreDataError> {
    if model.controls.gyre_data_schema == 120 {
        let mut copy = model.clone();
        return star_get_pulse_data_gyre_in_place(
            &mut copy,
            add_center_point,
            keep_surface_point,
            add_atmosphere,
        );
    }
    let input = GyreDataInput::from_model(model)?;
    get_gyre_data(&input, add_center_point, keep_surface_point, add_atmosphere)
}

/// [`star_get_pulse_data_gyre`] keeping upstream's side effect on the star:
/// with `gyre_data_schema = 120` the `eps_grav_ad` of every cell is
/// re-evaluated in place by `eval_eps_grav_and_partials`
/// (`star/private/pulse_gyre.f90:191-200`, `star/private/eps_grav.f90:35-69`)
/// before the point data are stored.
///
/// # Errors
///
/// [`GyreDataError::Upstream`] when `eval_eps_grav_and_partials` fails
/// (`'failed in call to eval_eps_grav_and_partials'`, `:195-197`), and as
/// [`GyreDataInput::from_model`] and [`get_gyre_data`].
pub fn star_get_pulse_data_gyre_in_place(
    model: &mut StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), GyreDataError> {
    if model.controls.gyre_data_schema == 120 {
        crate::hydro::eps_grav::eval_eps_grav(model).map_err(|_| {
            GyreDataError::Upstream(
                "failed in call to eval_eps_grav_and_partials",
            )
        })?;
    }
    let input = GyreDataInput::from_model(model)?;
    get_gyre_data(&input, add_center_point, keep_surface_point, add_atmosphere)
}
