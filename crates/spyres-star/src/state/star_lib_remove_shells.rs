// SPDX-License-Identifier: GPL-3.0-or-later
//! Center and surface shell removal helpers from `star/private/remove_shells.f90`.

use std::path::Path;

use spyres_chem::NuclideCatalog;
use spyres_const::{LN10, M_SUN};

use crate::controls::StarError;
use crate::inlist::runner::StarExtras;
use crate::mesh::remove_center::{
    do_remove_center, do_remove_inner_fraction_q,
};
use crate::mesh::remove_surface_cut::remove_surface_at_cell_k;
use crate::state::core_boundaries::compute_core_masses;
use crate::state::model::StarModel;

/// Mass-fraction window `[min_q, max_q]` corresponding to `&star_job` defaults
/// `min_q_for_remove_surface_by_v_surf_div_v_escape` and
/// `max_q_for_remove_surface_by_v_surf_div_v_escape` (`star_job.defaults:2300-2301`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoveSurfaceEscBounds {
    /// Minimum mass coordinate `q` scanned (`0.0` default).
    pub min_q: f64,
    /// Maximum mass coordinate `q` scanned (`1.0` default).
    pub max_q: f64,
}

impl Default for RemoveSurfaceEscBounds {
    fn default() -> Self {
        Self {
            min_q: 0.0,
            max_q: 1.0,
        }
    }
}

fn net_slot_for_iso(
    model: &StarModel,
    iso_name: &str,
    caller: &str,
) -> Result<usize, StarError> {
    let cid = NuclideCatalog::builtin_ref()
        .get_nuclide_index(iso_name)
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "{caller}: unknown isotope '{iso_name}' (#169)"
            ))
        })?;
    model.net_iso.get(cid).copied().flatten().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "{caller}: no {iso_name} in current net"
        ))
    })
}

fn active_velocity(model: &StarModel) -> Option<&[f64]> {
    if model.controls.u_flag {
        Some(&model.u)
    } else if model.controls.v_flag {
        Some(&model.v)
    } else {
        None
    }
}

/// Removes inner core shells at 1-based cell `k_1based`
/// (`do_remove_center_at_cell_k` in `star/private/remove_shells.f90:62-72`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k_1based` is outside `1..=model.nz`
/// (`#169` upstream unguarded `q(k)` index) or excision fails.
pub fn do_remove_center_at_cell_k(
    model: &mut StarModel,
    k_1based: usize,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if k_1based == 0 || k_1based > model.nz || model.q.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "do_remove_center_at_cell_k: cell k={k_1based} out of bounds for \
             nz={} (star/private/remove_shells.f90:71; #169)",
            model.nz
        )));
    }
    do_remove_inner_fraction_q(model, model.q[k_1based - 1], extras)
}

/// Removes inner shells enclosed within radius `r_cm` (`cm`), interpolating `q`
/// volumetrically in $r^3$
/// (`do_remove_center_by_radius_cm` in
/// `star/private/remove_shells.f90:507-545`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.nz == 0`, `r_cm < r_center`,
/// or `r_cm >= r[0]` (upstream logs `ierr = -1` and falls through with
/// uninitialized `q_r`; `#169`, `#1324`).
pub fn do_remove_center_by_radius_cm(
    model: &mut StarModel,
    r_cm: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0
        || model.r.len() < nz
        || model.q.len() < nz
        || model.dq.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_radius_cm: empty or short mesh arrays (#169)",
        )));
    }
    let mut rp1 = model.r_center;
    if rp1 > r_cm {
        model.retry_message =
            String::from("error in remove center by radius: r < R_center");
        return Err(StarError::InvalidInput(format!(
            "do_remove_center_by_radius_cm: r={r_cm} < R_center={rp1} \
             (star/private/remove_shells.f90:521-543; #169)"
        )));
    }
    if model.r[0] <= r_cm {
        model.retry_message =
            String::from("error in remove center by radius: r >= R_surface");
        return Err(StarError::InvalidInput(format!(
            "do_remove_center_by_radius_cm: r={r_cm} >= R_surface={} \
             (star/private/remove_shells.f90:526-543; #169, #1324)",
            model.r[0]
        )));
    }
    if rp1 == r_cm {
        return Ok(());
    }
    let mut qp1 = 0.0_f64;
    for k in (0..nz).rev() {
        let r00 = model.r[k];
        if r00 > r_cm && r_cm >= rp1 {
            let q_r = qp1
                + model.dq[k] * (r_cm * r_cm * r_cm - rp1 * rp1 * rp1)
                    / (r00 * r00 * r00 - rp1 * rp1 * rp1);
            return do_remove_inner_fraction_q(model, q_r, extras);
        }
        rp1 = r00;
        qp1 = model.q[k];
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_radius_cm: no shell spans r={r_cm} \
         (star/private/remove_shells.f90:533-543; #169)"
    )))
}

/// Removes inner cells inward from the outermost zone with `xa(he4, k) >= x`
/// (`do_remove_center_by_he4` in `star/private/remove_shells.f90:96-121`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `he4` is absent from the net or no
/// zone satisfies `xa(he4, k) >= x`.
pub fn do_remove_center_by_he4(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    let sp = model.species;
    let he4 = net_slot_for_iso(model, "he4", "do_remove_center_by_he4")?;
    if model.xa.len() < nz * sp || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_he4: short xa or q arrays (#169)",
        )));
    }
    for k in 0..nz {
        if model.xa[k * sp + he4] >= x {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_he4: no zone reached he4 >= {x} \
         (star/private/remove_shells.f90:120)"
    )))
}

/// Removes inner cells inward from the outermost zone with `c12 + o16 >= x`
/// (`do_remove_center_by_c12_o16` in `star/private/remove_shells.f90:124-155`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `c12` or `o16` is absent from the net
/// or no zone satisfies `xa(c12) + xa(o16) >= x`.
pub fn do_remove_center_by_c12_o16(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    let sp = model.species;
    let c12 = net_slot_for_iso(model, "c12", "do_remove_center_by_c12_o16")?;
    let o16 = net_slot_for_iso(model, "o16", "do_remove_center_by_c12_o16")?;
    if model.xa.len() < nz * sp || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_c12_o16: short xa or q arrays (#169)",
        )));
    }
    for k in 0..nz {
        if model.xa[k * sp + c12] + model.xa[k * sp + o16] >= x {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_c12_o16: no zone reached c12+o16 >= {x} \
         (star/private/remove_shells.f90:154)"
    )))
}

/// Removes inner cells inward from the outermost zone with `xa(si28, k) >= x`
/// (`do_remove_center_by_si28` in `star/private/remove_shells.f90:158-183`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `si28` is absent from the net or no
/// zone satisfies `xa(si28, k) >= x`.
pub fn do_remove_center_by_si28(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    let sp = model.species;
    let si28 = net_slot_for_iso(model, "si28", "do_remove_center_by_si28")?;
    if model.xa.len() < nz * sp || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_si28: short xa or q arrays (#169)",
        )));
    }
    for k in 0..nz {
        if model.xa[k * sp + si28] >= x {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_si28: no zone reached si28 >= {x} \
         (star/private/remove_shells.f90:182)"
    )))
}

/// Removes inner zones so total `co56 + ni56` mass equals `x` ($M_\odot$) and
/// adjusts the new center cell
/// (`do_remove_center_to_reduce_co56_ni56` in
/// `star/private/remove_shells.f90:186-265`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `co56` or `ni56` is absent, total
/// `co56 + ni56` mass is `< x`, or after completing the adjustment to reflect
/// upstream's unconditional `call mesa_error` sentinel at `:255` (`#169`, `#1324`).
pub fn do_remove_center_to_reduce_co56_ni56(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    let sp = model.species;
    let co56 = net_slot_for_iso(
        model,
        "co56",
        "do_remove_center_to_reduce_co56_ni56",
    )?;
    let ni56 = net_slot_for_iso(
        model,
        "ni56",
        "do_remove_center_to_reduce_co56_ni56",
    )?;
    if model.dm.len() < nz || model.q.len() < nz || model.xa.len() < nz * sp {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_to_reduce_co56_ni56: short model arrays (#169)",
        )));
    }
    let mut mtotal = 0.0_f64;
    for k in 0..nz {
        let dm56 = model.dm[k]
            * (model.xa[k * sp + co56] + model.xa[k * sp + ni56])
            / M_SUN;
        if mtotal + dm56 >= x {
            if (mtotal + dm56 - x) < (x - mtotal) {
                if k + 1 < nz {
                    do_remove_inner_fraction_q(model, model.q[k + 1], extras)?;
                }
            } else {
                do_remove_inner_fraction_q(model, model.q[k], extras)?;
            }
            let nz_new = model.nz;
            let mut sum_m = 0.0_f64;
            for kk in 0..nz_new {
                sum_m += model.dm[kk]
                    * (model.xa[kk * sp + co56] + model.xa[kk * sp + ni56])
                    / M_SUN;
            }
            let dm56_adj = x - sum_m;
            let c_idx = (nz_new - 1) * sp;
            let x56_old = model.xa[c_idx + co56] + model.xa[c_idx + ni56];
            let dm56_old = model.dm[nz_new - 1] * x56_old / M_SUN;
            let alfa_co56 = if x56_old <= 0.0 {
                0.0
            } else {
                model.xa[c_idx + co56] / x56_old
            };
            let dm56_new = dm56_old + dm56_adj;
            let x56_new = dm56_new / (model.dm[nz_new - 1] / M_SUN);
            model.xa[c_idx + co56] = 0.0;
            model.xa[c_idx + ni56] = 0.0;
            let mut j_dom = 0_usize;
            for jj in 1..sp {
                if model.xa[c_idx + jj] > model.xa[c_idx + j_dom] {
                    j_dom = jj;
                }
            }
            model.xa[c_idx + co56] = x56_new * alfa_co56;
            model.xa[c_idx + ni56] = x56_new * (1.0 - alfa_co56);
            model.xa[c_idx + j_dom] -= x56_new - x56_old;
            return Err(StarError::InvalidInput(String::from(
                "do_remove_center_to_reduce_co56_ni56: upstream unconditionally \
                 calls mesa_error after center zone adjustment \
                 (star/private/remove_shells.f90:255; #169, #1324)",
            )));
        }
        mtotal += dm56;
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_to_reduce_co56_ni56: not enough Ni56+Co56 in model \
         ({mtotal} < {x}; star/private/remove_shells.f90:262-264)"
    )))
}

/// Removes inner cells inward from the outermost zone with `ye(k) <= ye`
/// (`do_remove_center_by_ye` in `star/private/remove_shells.f90:431-449`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if no zone has `ye(k) <= ye` or excision fails.
pub fn do_remove_center_by_ye(
    model: &mut StarModel,
    ye: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if model.ye.len() < nz || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_ye: short ye or q arrays (#169)",
        )));
    }
    for k in 0..nz {
        if model.ye[k] <= ye {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_ye: no zone reached ye <= {ye} \
         (star/private/remove_shells.f90:448)"
    )))
}

/// Removes inner cells whose inward velocity exceeds `|infall_kms|`
/// ($\mathrm{km\,s^{-1}}$)
/// (`do_remove_center_by_infall_kms` in
/// `star/private/remove_shells.f90:473-504`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if neither `u_flag` nor `v_flag` is
/// active or excision fails.
pub fn do_remove_center_by_infall_kms(
    model: &mut StarModel,
    infall_kms: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    let vel = active_velocity(model).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do_remove_center_by_infall_kms: must have u_flag or v_flag \
             (star/private/remove_shells.f90:493-496)",
        ))
    })?;
    if vel.len() < nz || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_infall_kms: velocity or q shorter than nz (#169)",
        )));
    }
    let v_infall = -infall_kms.abs() * 1.0e5;
    let mut k_infall: Option<usize> = None;
    for k in (0..nz).rev() {
        if vel[k] > v_infall {
            break;
        }
        k_infall = Some(k);
    }
    let Some(k_cut) = k_infall else {
        return Ok(());
    };
    do_remove_inner_fraction_q(model, model.q[k_cut], extras)
}

/// Removes inner cells down to the zone of minimum algebraic velocity `minloc(v)`
/// (`do_remove_center_at_inner_max_abs_v` in
/// `star/private/remove_shells.f90:548-574`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz == 0` or neither `u_flag` nor
/// `v_flag` is active (`mesa_error` at `remove_shells.f90:566`).
pub fn do_remove_center_at_inner_max_abs_v(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_at_inner_max_abs_v: nz == 0 (#169)",
        )));
    }
    let vel = active_velocity(model).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do_remove_center_at_inner_max_abs_v: no u or v active \
             (star/private/remove_shells.f90:566)",
        ))
    })?;
    if vel.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_at_inner_max_abs_v: velocity shorter than nz (#169)",
        )));
    }
    let mut k_max = 0_usize;
    let mut v_min = vel[0];
    for (k, &vk) in vel[..nz].iter().enumerate().skip(1) {
        if vk < v_min {
            v_min = vk;
            k_max = k;
        }
    }
    do_remove_center(model, k_max, extras)
}

/// Removes the iron core at `fe_core_k` when defined within `0..model.nz`
/// (`do_remove_fe_core` in `star/private/remove_shells.f90:577-588`).
///
/// # Errors
/// Propagates errors from [`do_remove_inner_fraction_q`].
pub fn do_remove_fe_core(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let cores = compute_core_masses(model);
    if let Some(k) = cores.fe_core_k {
        if k < model.nz && k < model.q.len() {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Ok(())
}

/// Removes inner shells enclosed below total mass coordinate `m` (`g`)
/// (`do_remove_center_by_mass_gm` in
/// `star/private/remove_shells.f90:591-606`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `xmstar <= 0.0` (`#169`) or `q_m`
/// exceeds `1.0`.
pub fn do_remove_center_by_mass_gm(
    model: &mut StarModel,
    m: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.xmstar <= 0.0 || !model.xmstar.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "do_remove_center_by_mass_gm: non-positive xmstar={} (#169)",
            model.xmstar
        )));
    }
    let q_m = (m - model.m_center) / model.xmstar;
    if q_m <= 0.0 {
        return Ok(());
    }
    do_remove_inner_fraction_q(model, q_m, extras)
}

/// Zeroes radial velocities (`u` and `v`, both in `xh` and state vectors) for
/// innermost zones with `m(k) <= m` (`g`)
/// (`do_zero_inner_v_by_mass_gm` in `star/private/remove_shells.f90:701-726`).
pub fn do_zero_inner_v_by_mass_gm(model: &mut StarModel, m: f64) {
    let nz = model.nz;
    let nvar = model.layout.nvar_hydro;
    let i_u = model.layout.i_u;
    let i_v = model.layout.i_v;
    for k in (0..nz.min(model.m.len())).rev() {
        if model.m[k] > m {
            break;
        }
        if let Some(iu) = i_u {
            if let Some(slot) = model.xh.get_mut(k * nvar + iu) {
                *slot = 0.0;
            }
            if let Some(uk) = model.u.get_mut(k) {
                *uk = 0.0;
            }
        }
        if let Some(iv) = i_v {
            if let Some(slot) = model.xh.get_mut(k * nvar + iv) {
                *slot = 0.0;
            }
            if let Some(vk) = model.v.get_mut(k) {
                *vk = 0.0;
            }
        }
    }
}

/// Removes outer surface zones exceeding `v_surf_km_s` ($\mathrm{km\,s^{-1}}$)
/// (`do_remove_surface_by_v_surf_km_s` in
/// `star/private/remove_shells.f90:787-817`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz < 3` when scanning zones `2..=3`
/// (`#169`, `#1324` upstream hardcoded upper loop bound reads OOB), or propagates
/// [`remove_surface_at_cell_k`] errors.
pub fn do_remove_surface_by_v_surf_km_s(
    model: &mut StarModel,
    v_surf_km_s: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let Some(vel) = active_velocity(model) else {
        return Ok(());
    };
    let nz = model.nz;
    if nz == 0 || vel.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_v_surf_km_s: empty velocity/mesh (#169)",
        )));
    }
    let v_max = 1.0e5 * v_surf_km_s;
    if vel[0] < v_max {
        return Ok(());
    }
    if nz < 3 || vel.len() < 3 {
        return Err(StarError::InvalidInput(format!(
            "do_remove_surface_by_v_surf_km_s: loop checks zones 2..=3 with \
             nz={nz} (star/private/remove_shells.f90:810-815; #169, #1324)"
        )));
    }
    let mut k_end = 4_usize;
    for k_1based in 2..=3 {
        if vel[k_1based - 1] < v_max {
            k_end = k_1based;
            break;
        }
    }
    remove_surface_at_cell_k(model, k_end - 1, search_dir, extras)
}

/// Removes outer surface zones exceeding `v_surf_div_cs` times local sound
/// speed (`do_remove_surface_by_v_surf_div_cs` in
/// `star/private/remove_shells.f90:820-850`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz < 30` when entering the
/// hardcoded `2..=30` loop (`star/private/remove_shells.f90:842-847`; `#169`, `#1324`),
/// or propagates [`remove_surface_at_cell_k`] errors.
pub fn do_remove_surface_by_v_surf_div_cs(
    model: &mut StarModel,
    v_surf_div_cs: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let Some(vel) = active_velocity(model) else {
        return Ok(());
    };
    let nz = model.nz;
    if nz == 0 || vel.is_empty() || model.csound.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_v_surf_div_cs: empty velocity/csound (#169)",
        )));
    }
    if vel[0] < model.csound[0] * v_surf_div_cs {
        return Ok(());
    }
    if nz < 30 || vel.len() < 30 || model.csound.len() < 30 {
        return Err(StarError::InvalidInput(format!(
            "do_remove_surface_by_v_surf_div_cs: hardcoded loop reads up to \
             zone 30 with nz={nz} (star/private/remove_shells.f90:842-847; #169, #1324)",
        )));
    }
    let mut k_end = 31_usize;
    for k_1based in 2..=30 {
        let idx = k_1based - 1;
        if vel[idx] < model.csound[idx] * v_surf_div_cs {
            k_end = k_1based;
            break;
        }
    }
    remove_surface_at_cell_k(model, k_end - 1, search_dir, extras)
}

/// Removes outer layers where velocity reaches or exceeds
/// `v_surf_div_v_escape * sqrt(2 G m / r)` within `bounds`
/// (`do_remove_surface_by_v_surf_div_v_escape` in
/// `star/private/remove_shells.f90:853-884`).
///
/// # Errors
/// Propagates [`remove_surface_at_cell_k`] or array-bound errors.
pub fn do_remove_surface_by_v_surf_div_v_escape(
    model: &mut StarModel,
    v_surf_div_v_escape: f64,
    bounds: RemoveSurfaceEscBounds,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let Some(vel) = active_velocity(model) else {
        return Ok(());
    };
    let nz = model.nz;
    if vel.len() < nz
        || model.q.len() < nz
        || model.cgrav.len() < nz
        || model.m.len() < nz
        || model.r.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_v_surf_div_v_escape: short mesh arrays (#169)",
        )));
    }
    let mut k_vesc: Option<usize> = None;
    for k in 1..nz {
        if model.q[k] > bounds.max_q {
            continue;
        }
        if model.q[k] < bounds.min_q {
            break;
        }
        let vesc = spyres_math::safe_sqrt(
            2.0 * model.cgrav[k] * model.m[k] / model.r[k],
        );
        if vel[k] >= vesc * v_surf_div_v_escape {
            k_vesc = Some(k + 1);
        }
    }
    let Some(k_cut_1based) = k_vesc else {
        return Ok(());
    };
    remove_surface_at_cell_k(model, k_cut_1based, search_dir, extras)
}

/// Removes hydrogen envelope down to the first shell where `X(k) <= h1_fraction`
/// (`do_remove_surface_at_he_core_boundary` in
/// `star/private/remove_shells.f90:743-762`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if no shell reaches `X(k) <= h1_fraction`
/// or arrays are empty/short, and propagates [`remove_surface_at_cell_k`].
pub fn do_remove_surface_at_he_core_boundary(
    model: &mut StarModel,
    h1_fraction: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.xh_mass.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_at_he_core_boundary: short xh_mass array (#169)",
        )));
    }
    if model.xh_mass[0] <= h1_fraction {
        return Ok(());
    }
    for k in 1..nz {
        if model.xh_mass[k] <= h1_fraction {
            // Upstream passes `k - 1` in 1-based indexing (`k` 0-based).
            return remove_surface_at_cell_k(model, k, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_at_he_core_boundary: no shell has X <= {h1_fraction} \
         (star/private/remove_shells.f90:761)"
    )))
}

/// Removes outer layers down to the first cell with `tau(k) >= optical_depth`
/// (`do_remove_surface_by_optical_depth` in
/// `star/private/remove_shells.f90:765-784`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if no cell reaches `optical_depth`, and
/// propagates [`remove_surface_at_cell_k`].
pub fn do_remove_surface_by_optical_depth(
    model: &mut StarModel,
    optical_depth: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.tau.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_optical_depth: short tau array (#169)",
        )));
    }
    if optical_depth <= model.tau[0] {
        return Ok(());
    }
    for k in 0..nz {
        if model.tau[k] >= optical_depth {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_optical_depth: no shell has tau >= {optical_depth} \
         (star/private/remove_shells.f90:783)"
    )))
}

/// Removes cell 1 (`surface_k = 2`) when surface density satisfies `rho(1) < density`
/// (`do_remove_surface_by_density` in `star/private/remove_shells.f90:909-926`).
///
/// # Errors
/// Propagates array-bound or [`remove_surface_at_cell_k`] errors.
pub fn do_remove_surface_by_density(
    model: &mut StarModel,
    density: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.rho.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_density: empty rho array (#169)",
        )));
    }
    if model.rho[0] < density {
        return remove_surface_at_cell_k(model, 2, search_dir, extras);
    }
    Ok(())
}

/// Removes outer layers down to the first cell with `Peos(k) >= pressure`
/// (`do_remove_surface_by_pressure` in `star/private/remove_shells.f90:887-906`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if no shell reaches `pressure`, and
/// propagates [`remove_surface_at_cell_k`].
pub fn do_remove_surface_by_pressure(
    model: &mut StarModel,
    pressure: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.peos.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_pressure: short peos array (#169)",
        )));
    }
    if pressure <= model.peos[0] {
        return Ok(());
    }
    for k in 0..nz {
        if model.peos[k] >= pressure {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_pressure: no shell has Peos >= {pressure} \
         (star/private/remove_shells.f90:905)"
    )))
}

/// Removes outer layers down to the first shell with `r(k) <= r_cm`
/// (`do_remove_surface_by_radius_cm` in `star/private/remove_shells.f90:929-948`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if no shell reaches `r_cm`, and
/// propagates [`remove_surface_at_cell_k`].
pub fn do_remove_surface_by_radius_cm(
    model: &mut StarModel,
    r_cm: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.r.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_radius_cm: short r array (#169)",
        )));
    }
    if r_cm >= model.r[0] {
        return Ok(());
    }
    for k in 0..nz {
        if model.r[k] <= r_cm {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_radius_cm: no shell has r <= {r_cm} \
         (star/private/remove_shells.f90:947)"
    )))
}

/// Removes outer layers down to the first shell with `q(k) <= q`
/// (`do_remove_surface_by_q` in `star/private/remove_shells.f90:974-993`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if no shell has `q(k) <= q`, and
/// propagates [`remove_surface_at_cell_k`].
pub fn do_remove_surface_by_q(
    model: &mut StarModel,
    q: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_q: short q array (#169)",
        )));
    }
    if q >= 1.0 {
        return Ok(());
    }
    for k in 0..nz {
        if model.q[k] <= q {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_q: no shell has q <= {q} \
         (star/private/remove_shells.f90:992)"
    )))
}

/// Removes outer layers down to the first shell with `m(k) <= m` (`g`)
/// (`do_remove_surface_by_mass_gm` in
/// `star/private/remove_shells.f90:951-971`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if no shell has `m(k) <= m`, and
/// propagates [`remove_surface_at_cell_k`].
pub fn do_remove_surface_by_mass_gm(
    model: &mut StarModel,
    m: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.m.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_mass_gm: short m array (#169)",
        )));
    }
    if m >= model.m[0] {
        return Ok(());
    }
    for k in 0..nz {
        if model.m[k] <= m {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_mass_gm: no shell has m <= {m} \
         (star/private/remove_shells.f90:970)"
    )))
}

/// Removes the innermost cell if `lnPeos(nz) > logP_limit * ln10`
/// (`do_limit_center_logP` in `star/private/remove_shells.f90:407-428`).
///
/// # Errors
/// Propagates array-bound or [`do_remove_inner_fraction_q`] errors.
pub fn do_limit_center_logp(
    model: &mut StarModel,
    logp_limit: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.ln_peos.len() < nz || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_limit_center_logP: empty or short ln_peos/q arrays (#169)",
        )));
    }
    let lnp_limit = logp_limit * LN10;
    let k = nz - 1;
    if model.ln_peos[k] > lnp_limit {
        return do_remove_inner_fraction_q(model, model.q[k], extras);
    }
    Ok(())
}

/// Removes an innermost low-density zone cluster (`rho < 10^logRho_limit`)
/// within `q <= 0.01` (`do_remove_center_by_logRho` in
/// `star/private/remove_shells.f90:370-404`).
///
/// # Errors
/// Propagates array-bound or [`do_remove_inner_fraction_q`] errors.
pub fn do_remove_center_by_logrho(
    model: &mut StarModel,
    logrho_limit: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.lnd.len() < nz || model.q.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_logRho: empty or short lnd/q arrays (#169)",
        )));
    }
    let lnd_limit = logrho_limit * LN10;
    let mut k0: Option<usize> = None;
    for k in (0..nz).rev() {
        if model.lnd[k] < lnd_limit {
            k0 = Some(k);
            break;
        }
        if model.q[k] > 0.01 {
            return Ok(());
        }
    }
    let Some(k_start) = k0 else {
        return Ok(());
    };
    for k in (0..=k_start).rev() {
        if model.lnd[k] < lnd_limit {
            continue;
        }
        return do_remove_inner_fraction_q(model, model.q[k], extras);
    }
    Ok(())
}
