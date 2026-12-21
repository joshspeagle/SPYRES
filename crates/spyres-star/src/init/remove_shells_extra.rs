// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` shell-removal helpers (`star/private/remove_shells.f90`).
//!
//! Covers all 24 previously unmapped routines in `star/private/remove_shells.f90`:
//! - Core / interior excision (`:62-606`, `:701-726`):
//!   `do_remove_center_at_cell_k`, `do_remove_center_by_he4`,
//!   `do_remove_center_by_c12_o16`, `do_remove_center_by_si28`,
//!   `do_remove_center_to_reduce_co56_ni56`, `do_remove_center_by_logRho`,
//!   `do_limit_center_logP`, `do_remove_center_by_ye`,
//!   `do_remove_center_by_infall_kms`, `do_remove_center_by_radius_cm`,
//!   `do_remove_center_at_inner_max_abs_v`, `do_remove_fe_core`,
//!   `do_remove_center_by_mass_gm`, `do_zero_inner_v_by_mass_gm`
//! - Surface excision wrappers (`:743-993`):
//!   `do_remove_surface_at_he_core_boundary`,
//!   `do_remove_surface_by_optical_depth`,
//!   `do_remove_surface_by_v_surf_km_s`, `do_remove_surface_by_v_surf_div_cs`,
//!   `do_remove_surface_by_v_surf_div_v_escape`,
//!   `do_remove_surface_by_pressure`, `do_remove_surface_by_density`,
//!   `do_remove_surface_by_radius_cm`, `do_remove_surface_by_mass_gm`,
//!   `do_remove_surface_by_q`

use std::path::Path;

use spyres_chem::NuclideCatalog;
use spyres_const::{LN10, M_SUN};

use crate::controls::StarError;
use crate::inlist::runner::StarExtras;
use crate::mesh::remove_center::{
    do_remove_center, do_remove_inner_fraction_q,
};
use crate::mesh::remove_surface_cut::remove_surface_at_cell_k;
use crate::state::model::StarModel;

/// 0-based slot of `iso_name` in the current net, `s% net_iso(i<iso>)` with
/// `net_iso <= 0` meaning absent (`star/private/remove_shells.f90:108, 136,
/// 142, 170, 202-203`). Upstream consults only `net_iso`.
fn net_slot_by_name(model: &StarModel, iso_name: &str) -> Option<usize> {
    let cid = NuclideCatalog::builtin_ref().get_nuclide_index(iso_name)?;
    model.net_iso.get(cid).copied().flatten()
}

fn check_xa_and_q(model: &StarModel, caller: &str) -> Result<(), StarError> {
    let expected = model.nz.checked_mul(model.species).ok_or_else(|| {
        StarError::InvalidInput(format!("{caller}: nz * species overflow"))
    })?;
    if model.xa.len() < expected || model.q.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "{caller}: model xa or q array shorter than nz ({})",
            model.nz
        )));
    }
    Ok(())
}

// ===========================================================================
// Center / interior excision (star/private/remove_shells.f90:62-606, 701-726)
// ===========================================================================

/// Removes center inward from 1-based cell `k` (`do_remove_center_at_cell_k`,
/// `star/private/remove_shells.f90:62-72`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k` is out of bounds `1..=nz`
/// (`#169`) or if `do_remove_inner_fraction_q` fails.
pub fn do_remove_center_at_cell_k(
    model: &mut StarModel,
    k_1based: usize,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if k_1based == 0 || k_1based > model.nz || model.q.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "do_remove_center_at_cell_k: invalid 1-based cell k={k_1based} for \
             nz={} (star/private/remove_shells.f90:62-72, #169)",
            model.nz
        )));
    }
    let q_cut = model.q[k_1based - 1];
    do_remove_inner_fraction_q(model, q_cut, extras)
}

/// Scans outward-to-inward for `xa(he4, k) >= x` and removes the interior
/// (`do_remove_center_by_he4`, `star/private/remove_shells.f90:96-121`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `he4` is not in the current net,
/// arrays are too short, no zone meets `xa(he4, k) >= x`, or core removal fails.
pub fn do_remove_center_by_he4(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let he4 = net_slot_by_name(model, "he4").ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do_remove_center_by_he4: no he4 in current net \
             (star/private/remove_shells.f90:108-113)",
        ))
    })?;
    check_xa_and_q(model, "do_remove_center_by_he4")?;
    let species = model.species;
    for k in 0..model.nz {
        if model.xa[k * species + he4] >= x {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_he4: no cell reached xa(he4) >= {x} \
         (star/private/remove_shells.f90:114-120)"
    )))
}

/// Scans outward-to-inward for `xa(c12, k) + xa(o16, k) >= x` and removes
/// the interior (`do_remove_center_by_c12_o16`,
/// `star/private/remove_shells.f90:124-155`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `c12` or `o16` is absent, arrays are
/// too short, or no cell reaches `x`.
pub fn do_remove_center_by_c12_o16(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let c12 = net_slot_by_name(model, "c12").ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do_remove_center_by_c12_o16: no c12 in current net \
             (star/private/remove_shells.f90:136-141)",
        ))
    })?;
    let o16 = net_slot_by_name(model, "o16").ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do_remove_center_by_c12_o16: no o16 in current net \
             (star/private/remove_shells.f90:142-147)",
        ))
    })?;
    check_xa_and_q(model, "do_remove_center_by_c12_o16")?;
    let species = model.species;
    for k in 0..model.nz {
        let row = k * species;
        if model.xa[row + c12] + model.xa[row + o16] >= x {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_c12_o16: no cell reached c12+o16 >= {x} \
         (star/private/remove_shells.f90:148-154)"
    )))
}

/// Scans outward-to-inward for `xa(si28, k) >= x` and removes the interior
/// (`do_remove_center_by_si28`, `star/private/remove_shells.f90:158-183`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `si28` is absent, arrays are too
/// short, or no cell reaches `x`.
pub fn do_remove_center_by_si28(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let si28 = net_slot_by_name(model, "si28").ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do_remove_center_by_si28: no si28 in current net \
             (star/private/remove_shells.f90:170-175)",
        ))
    })?;
    check_xa_and_q(model, "do_remove_center_by_si28")?;
    let species = model.species;
    for k in 0..model.nz {
        if model.xa[k * species + si28] >= x {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_si28: no cell reached si28 >= {x} \
         (star/private/remove_shells.f90:176-182)"
    )))
}

/// Excises inner cells to reduce total `co56 + ni56` mass toward `x` (Msun)
/// and adjusts the new innermost zone (`do_remove_center_to_reduce_co56_ni56`,
/// `star/private/remove_shells.f90:186-265`).
///
/// Note (`remove_shells.f90:255`): after modifying `xa` at the innermost cell,
/// upstream unconditionally invokes `mesa_error(..., 'do_remove_center_to_reduce_co56_ni56')`;
/// this port preserves that abort as an explicit `StarError::InvalidInput`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `co56` or `ni56` is absent, arrays
/// are short, insufficient `co56 + ni56` exists, or at `:255` after adjustment.
pub fn do_remove_center_to_reduce_co56_ni56(
    model: &mut StarModel,
    x: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let co56 = net_slot_by_name(model, "co56");
    let ni56 = net_slot_by_name(model, "ni56");
    let (Some(co56), Some(ni56)) = (co56, ni56) else {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_to_reduce_co56_ni56: must have both co56 and \
             ni56 in current net (star/private/remove_shells.f90:202-208)",
        )));
    };
    check_xa_and_q(model, "do_remove_center_to_reduce_co56_ni56")?;
    if model.dm.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_to_reduce_co56_ni56: model.dm shorter than nz",
        )));
    }
    let nz_init = model.nz;
    let species = model.species;
    let mut mtotal = 0.0;
    for k in 0..nz_init {
        let row = k * species;
        let dm56 =
            model.dm[k] * (model.xa[row + co56] + model.xa[row + ni56]) / M_SUN;
        if mtotal + dm56 >= x {
            if mtotal + dm56 - x < x - mtotal {
                if k + 1 < nz_init {
                    let q_next = model.q[k + 1];
                    do_remove_inner_fraction_q(model, q_next, extras)?;
                }
            } else {
                let q_cur = model.q[k];
                do_remove_inner_fraction_q(model, q_cur, extras)?;
            }
            let nz = model.nz;
            if nz == 0 || model.dm.len() < nz || model.xa.len() < nz * species {
                return Err(StarError::InvalidInput(String::from(
                    "do_remove_center_to_reduce_co56_ni56: invalid zone arrays \
                     after excision",
                )));
            }
            let mut mtotal_after = 0.0;
            for kk in 0..nz {
                let r = kk * species;
                mtotal_after +=
                    model.dm[kk] * (model.xa[r + co56] + model.xa[r + ni56]);
            }
            mtotal_after /= M_SUN;

            let dm56_adj = x - mtotal_after;
            let inner = (nz - 1) * species;
            let x56_old = model.xa[inner + co56] + model.xa[inner + ni56];
            let dm56_old = model.dm[nz - 1] * x56_old / M_SUN;
            let alfa_co56 = if x56_old <= 0.0 {
                0.0
            } else {
                model.xa[inner + co56] / x56_old
            };
            let dm56_new = dm56_old + dm56_adj;
            let x56_new = dm56_new / (model.dm[nz - 1] / M_SUN);

            model.xa[inner + co56] = 0.0;
            model.xa[inner + ni56] = 0.0;
            let mut j_max = 0_usize;
            for jj in 1..species {
                if model.xa[inner + jj] > model.xa[inner + j_max] {
                    j_max = jj;
                }
            }
            model.xa[inner + co56] = x56_new * alfa_co56;
            model.xa[inner + ni56] = x56_new * (1.0 - alfa_co56);
            model.xa[inner + j_max] -= x56_new - x56_old;
            return Err(StarError::InvalidInput(String::from(
                "do_remove_center_to_reduce_co56_ni56 debug stop \
                 (star/private/remove_shells.f90:255)",
            )));
        }
        mtotal += dm56;
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_to_reduce_co56_ni56: not enough Ni56+Co56 in model \
         ({mtotal} < {x}, star/private/remove_shells.f90:262-264)"
    )))
}

/// Scans inward-to-outward (`q <= 0.01`) for density falling below
/// `10^log_rho_limit` and cuts at the outermost underlying cell above limit
/// (`do_remove_center_by_logRho`, `star/private/remove_shells.f90:370-404`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `lnd` or `q` is shorter than `nz` or
/// core removal fails.
pub fn do_remove_center_by_log_rho(
    model: &mut StarModel,
    log_rho_limit: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.lnd.len() < model.nz || model.q.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_logRho: model arrays shorter than nz",
        )));
    }
    let lnd_limit = log_rho_limit * LN10;
    let mut k0: Option<usize> = None;
    for k in (0..model.nz).rev() {
        if model.lnd[k] < lnd_limit {
            k0 = Some(k);
            break;
        }
        if model.q[k] > 0.01 {
            return Ok(());
        }
    }
    let Some(k0) = k0 else {
        return Ok(());
    };
    for k in (0..=k0).rev() {
        if model.lnd[k] < lnd_limit {
            continue;
        }
        return do_remove_inner_fraction_q(model, model.q[k], extras);
    }
    Ok(())
}

/// Removes the innermost cell when central pressure exceeds `10^log_p_limit`
/// (`do_limit_center_logP`, `star/private/remove_shells.f90:407-428`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz == 0`, arrays are shorter than
/// `nz`, or core removal fails.
pub fn do_limit_center_log_p(
    model: &mut StarModel,
    log_p_limit: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0
        || model.ln_peos.len() < model.nz
        || model.q.len() < model.nz
    {
        return Err(StarError::InvalidInput(String::from(
            "do_limit_center_logP: invalid nz or short ln_peos/q arrays",
        )));
    }
    let ln_p_limit = log_p_limit * LN10;
    let k = model.nz - 1;
    if model.ln_peos[k] > ln_p_limit {
        do_remove_inner_fraction_q(model, model.q[k], extras)?;
    }
    Ok(())
}

/// Scans outward-to-inward for `ye(k) <= ye` and excises interior
/// (`do_remove_center_by_ye`, `star/private/remove_shells.f90:431-449`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if arrays are short, no cell satisfies
/// `ye(k) <= ye`, or core removal fails.
pub fn do_remove_center_by_ye(
    model: &mut StarModel,
    ye: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.ye.len() < model.nz || model.q.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_ye: model arrays shorter than nz",
        )));
    }
    for k in 0..model.nz {
        if model.ye[k] <= ye {
            return do_remove_inner_fraction_q(model, model.q[k], extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_center_by_ye: no cell reached ye <= {ye} \
         (star/private/remove_shells.f90:442-448)"
    )))
}

/// Scans outward from center for infall faster than `|infall_kms| km s^-1`
/// and excises interior (`do_remove_center_by_infall_kms`,
/// `star/private/remove_shells.f90:473-504`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if neither `v_flag` nor `u_flag` is
/// active, arrays are short, or core removal fails.
pub fn do_remove_center_by_infall_kms(
    model: &mut StarModel,
    infall_kms: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.q.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_infall_kms: model.q shorter than nz",
        )));
    }
    let v_slice = if model.controls.v_flag {
        if model.v.len() < model.nz {
            return Err(StarError::InvalidInput(String::from(
                "do_remove_center_by_infall_kms: model.v shorter than nz",
            )));
        }
        &model.v[..model.nz]
    } else if model.controls.u_flag {
        if model.u.len() < model.nz {
            return Err(StarError::InvalidInput(String::from(
                "do_remove_center_by_infall_kms: model.u shorter than nz",
            )));
        }
        &model.u[..model.nz]
    } else {
        return Err(StarError::InvalidInput(String::from(
            "must have v or u for do_remove_center_by_infall_kms \
             (star/private/remove_shells.f90:494-496)",
        )));
    };
    let v_infall = -infall_kms.abs() * 1.0e5;
    let mut k_infall: Option<usize> = None;
    for k in (0..model.nz).rev() {
        if v_slice[k] > v_infall {
            break;
        }
        k_infall = Some(k);
    }
    let Some(k_infall) = k_infall else {
        return Ok(());
    };
    do_remove_inner_fraction_q(model, model.q[k_infall], extras)
}

/// Interpolates `q(r)` spherically in $r^3$ at radius `r` (cm) and excises
/// interior (`do_remove_center_by_radius_cm`,
/// `star/private/remove_shells.f90:507-545`).
///
/// As upstream, `r < R_center` and `r >= r(1)` set `retry_message` but do
/// not return (`:521-530`). The search then brackets no shell and `q_r` keeps
/// the value `-finit-real=snan` gave it at entry: the reference object
/// stores `0x7FF4000000000000` into the `q_r` slot and passes that slot to
/// `do_remove_inner_fraction_q` (`remove_shells.o`, `#1491`). With a NaN `q`
/// no cell satisfies `q(k) <= q` (`:631-633`), so `do_remove_center` gets
/// `k = nz + 1` and returns (`:654`), and `get_star_ptr` (`:620`, `:649`)
/// has already overwritten the checks' `ierr = -1` with `0`. The call
/// therefore succeeds and removes nothing, leaving only `retry_message` set.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz == 0` or arrays are short.
pub fn do_remove_center_by_radius_cm(
    model: &mut StarModel,
    r: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0
        || model.r.len() < model.nz
        || model.q.len() < model.nz
        || model.dq.len() < model.nz
    {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_center_by_radius_cm: model arrays shorter than nz",
        )));
    }
    let mut rp1 = model.r_center;
    if rp1 > r {
        model.retry_message =
            String::from("error in remove center by radius: r < R_center");
    }
    if model.r[0] <= r {
        model.retry_message =
            String::from("error in remove center by radius: r >= R_surface");
    }
    if rp1 == r {
        return Ok(());
    }
    // `-finit-real=snan` initialisation of the local `q_r` (`#1491`); upstream
    // reaches the call below with it unset when neither range check returns
    // (`#1669`).
    let mut q_r = f64::from_bits(0x7FF4_0000_0000_0000);
    let mut qp1 = 0.0;
    for k in (0..model.nz).rev() {
        let r00 = model.r[k];
        if r00 > r && r >= rp1 {
            q_r = qp1
                + model.dq[k] * (r * r * r - rp1 * rp1 * rp1)
                    / (r00 * r00 * r00 - rp1 * rp1 * rp1);
            break;
        }
        rp1 = r00;
        qp1 = model.q[k];
    }
    do_remove_inner_fraction_q(model, q_r, extras)
}

/// Excises interior at the minimum velocity cell (`minloc(v)` -> `do_remove_center`,
/// `do_remove_center_at_inner_max_abs_v`,
/// `star/private/remove_shells.f90:548-574`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if neither `u_flag` nor `v_flag` is set,
/// velocity arrays are empty/short, or `do_remove_center` fails.
pub fn do_remove_center_at_inner_max_abs_v(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let v_slice = if model.controls.u_flag {
        if model.nz == 0 || model.u.len() < model.nz {
            return Err(StarError::InvalidInput(String::from(
                "do_remove_center_at_inner_max_abs_v: u array shorter than nz",
            )));
        }
        &model.u[..model.nz]
    } else if model.controls.v_flag {
        if model.nz == 0 || model.v.len() < model.nz {
            return Err(StarError::InvalidInput(String::from(
                "do_remove_center_at_inner_max_abs_v: v array shorter than nz",
            )));
        }
        &model.v[..model.nz]
    } else {
        return Err(StarError::InvalidInput(String::from(
            "no u or v for do_remove_center_at_inner_max_abs_v \
             (star/private/remove_shells.f90:566)",
        )));
    };
    // `k_max = minloc(v(1:nz), dim=1)` (`:569`): the first minimum, skipping
    // NaN entries, and the first cell when all are NaN.
    let mut k_max = 0_usize;
    let mut best: Option<f64> = None;
    for (k, &v) in v_slice.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|b| v < b) {
            best = Some(v);
            k_max = k;
        }
    }
    do_remove_center(model, k_max, extras)
}

/// Excises the iron core at an explicit optional 0-based `fe_core_k`
/// (`do_remove_fe_core`, `star/private/remove_shells.f90:577-588`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.q` is shorter than `nz` or
/// core removal fails.
pub fn do_remove_fe_core_at_k(
    model: &mut StarModel,
    fe_core_k: Option<usize>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let Some(k) = fe_core_k else {
        return Ok(());
    };
    if k >= model.nz {
        return Ok(());
    }
    if model.q.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_fe_core: model.q shorter than nz",
        )));
    }
    do_remove_inner_fraction_q(model, model.q[k], extras)
}

/// Excises the iron core at the stored `s% fe_core_k`, which `do_report`
/// last set (`get_core_info`, `star/private/report.f90:906, 1071-1120`)
/// (`do_remove_fe_core`, `star/private/remove_shells.f90:577-588`).
///
/// # Errors
/// Propagates errors from `do_remove_fe_core_at_k`.
pub fn do_remove_fe_core(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let fe_core_k = model.aux.step_hist.fe_core_k;
    do_remove_fe_core_at_k(model, fe_core_k, extras)
}

/// Excises inner cells interior to mass coordinate `m` in g
/// (`do_remove_center_by_mass_gm`, `star/private/remove_shells.f90:591-606`).
///
/// # Errors
/// Propagates errors from `do_remove_inner_fraction_q`.
pub fn do_remove_center_by_mass_gm(
    model: &mut StarModel,
    m: f64,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let q_m = (m - model.m_center) / model.xmstar;
    if q_m <= 0.0 {
        return Ok(());
    }
    do_remove_inner_fraction_q(model, q_m, extras)
}

/// Zeros velocity (`u` / `v` and packed `xh`) for inner zones with `m(k) <= m`
/// (`do_zero_inner_v_by_mass_gm`, `star/private/remove_shells.f90:701-726`).
pub fn do_zero_inner_v_by_mass_gm(model: &mut StarModel, m: f64) {
    let i_u = model.layout.i_u;
    let i_v = model.layout.i_v;
    let nvar = model.layout.nvar_hydro;
    for k in (0..model.nz).rev() {
        if k >= model.m.len() || model.m[k] > m {
            break;
        }
        if let Some(iu) = i_u {
            if let Some(slot) = model.xh.get_mut(k * nvar + iu) {
                *slot = 0.0;
            }
            if let Some(u_cell) = model.u.get_mut(k) {
                *u_cell = 0.0;
            }
        }
        if let Some(iv) = i_v {
            if let Some(slot) = model.xh.get_mut(k * nvar + iv) {
                *slot = 0.0;
            }
            if let Some(v_cell) = model.v.get_mut(k) {
                *v_cell = 0.0;
            }
        }
    }
}

// ===========================================================================
// Surface excision wrappers (star/private/remove_shells.f90:743-993)
// ===========================================================================

/// Removes surface layers down to the cell just outside where `X(k) <= h1_fraction`
/// (`do_remove_surface_at_he_core_boundary`,
/// `star/private/remove_shells.f90:743-762`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if arrays are short, no cell satisfies
/// `X(k) <= h1_fraction`, or surface removal fails.
pub fn do_remove_surface_at_he_core_boundary(
    model: &mut StarModel,
    h1_fraction: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.xh_mass.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_at_he_core_boundary: short xh_mass array",
        )));
    }
    if model.xh_mass[0] <= h1_fraction {
        return Ok(());
    }
    for k in 1..model.nz {
        if model.xh_mass[k] <= h1_fraction {
            // Upstream passes 1-based `k - 1`; for 0-based `k`, `k_1based - 1 == k`.
            return remove_surface_at_cell_k(model, k, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_at_he_core_boundary: no zone with X <= {h1_fraction}"
    )))
}

/// Removes surface layers down to `tau(k) >= optical_depth`
/// (`do_remove_surface_by_optical_depth`,
/// `star/private/remove_shells.f90:765-784`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if arrays are short, no zone satisfies
/// `tau >= optical_depth`, or surface removal fails.
pub fn do_remove_surface_by_optical_depth(
    model: &mut StarModel,
    optical_depth: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.tau.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_optical_depth: short tau array",
        )));
    }
    if optical_depth <= model.tau[0] {
        return Ok(());
    }
    for k in 0..model.nz {
        if model.tau[k] >= optical_depth {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_optical_depth: no zone with tau >= {optical_depth}"
    )))
}

/// Removes up to 3 outer cells while `v >= v_surf_km_s km s^-1`
/// (`do_remove_surface_by_v_surf_km_s`,
/// `star/private/remove_shells.f90:787-817`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if active velocity is short for `1..=3`
/// (`#169`) or `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_v_surf_km_s(
    model: &mut StarModel,
    v_surf_km_s: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let v_slice = if model.controls.u_flag {
        &model.u
    } else if model.controls.v_flag {
        &model.v
    } else {
        return Ok(());
    };
    if model.nz == 0 || v_slice.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_v_surf_km_s: velocity array shorter than nz",
        )));
    }
    let v_max = 1.0e5 * v_surf_km_s;
    if v_slice[0] < v_max {
        return Ok(());
    }
    let mut k_final_1based = 4_usize;
    for k_1based in 2..=3_usize {
        if k_1based > model.nz {
            return Err(StarError::InvalidInput(format!(
                "do_remove_surface_by_v_surf_km_s: nz={} < 3 (#169)",
                model.nz
            )));
        }
        if v_slice[k_1based - 1] < v_max {
            k_final_1based = k_1based;
            break;
        }
    }
    remove_surface_at_cell_k(model, k_final_1based - 1, search_dir, extras)
}

/// Removes up to 30 outer cells while `v >= csound * v_surf_div_cs`
/// (`do_remove_surface_by_v_surf_div_cs`,
/// `star/private/remove_shells.f90:820-850`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if velocity or `csound` is short for the
/// scanned cells (`#169`) or `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_v_surf_div_cs(
    model: &mut StarModel,
    v_surf_div_cs: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let v_slice = if model.controls.u_flag {
        &model.u
    } else if model.controls.v_flag {
        &model.v
    } else {
        return Ok(());
    };
    if model.nz == 0
        || v_slice.len() < model.nz
        || model.csound.len() < model.nz
    {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_v_surf_div_cs: array shorter than nz",
        )));
    }
    if v_slice[0] < model.csound[0] * v_surf_div_cs {
        return Ok(());
    }
    let mut k_final_1based = 31_usize;
    for k_1based in 2..=30_usize {
        if k_1based > model.nz {
            return Err(StarError::InvalidInput(format!(
                "do_remove_surface_by_v_surf_div_cs: nz={} < {k_1based} (#169)",
                model.nz
            )));
        }
        if v_slice[k_1based - 1] < model.csound[k_1based - 1] * v_surf_div_cs {
            k_final_1based = k_1based;
            break;
        }
    }
    remove_surface_at_cell_k(model, k_final_1based - 1, search_dir, extras)
}

/// Removes outer cells down to deepest zone in `[min_q, max_q]` where
/// `v >= sqrt(2 * cgrav * m / r) * v_surf_div_v_escape`
/// (`do_remove_surface_by_v_surf_div_v_escape`,
/// `star/private/remove_shells.f90:853-884`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if required mesh/velocity arrays are
/// short or `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_v_surf_div_v_escape(
    model: &mut StarModel,
    v_surf_div_v_escape: f64,
    min_q: f64,
    max_q: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    let v_slice = if model.controls.u_flag {
        &model.u
    } else if model.controls.v_flag {
        &model.v
    } else {
        return Ok(());
    };
    if v_slice.len() < model.nz
        || model.q.len() < model.nz
        || model.cgrav.len() < model.nz
        || model.m.len() < model.nz
        || model.r.len() < model.nz
    {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_v_surf_div_v_escape: array shorter than nz",
        )));
    }
    let mut k_vesc: Option<usize> = None;
    for k in 1..model.nz {
        if model.q[k] > max_q {
            continue;
        }
        if model.q[k] < min_q {
            break;
        }
        let vesc = (2.0 * model.cgrav[k] * model.m[k] / model.r[k]).sqrt();
        if v_slice[k] >= vesc * v_surf_div_v_escape {
            k_vesc = Some(k + 1);
        }
    }
    let Some(k_vesc_1based) = k_vesc else {
        return Ok(());
    };
    remove_surface_at_cell_k(model, k_vesc_1based, search_dir, extras)
}

/// Removes surface layers down to `Peos(k) >= pressure`
/// (`do_remove_surface_by_pressure`, `star/private/remove_shells.f90:887-906`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `peos` is empty/short, no zone hits
/// `pressure`, or `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_pressure(
    model: &mut StarModel,
    pressure: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.peos.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_pressure: short peos array",
        )));
    }
    if pressure <= model.peos[0] {
        return Ok(());
    }
    for k in 0..model.nz {
        if model.peos[k] >= pressure {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_pressure: no zone with Peos >= {pressure}"
    )))
}

/// Removes surface cell `1` (`k_remove = 2`) if `rho(1) < density`
/// (`do_remove_surface_by_density`, `star/private/remove_shells.f90:909-926`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `rho` is empty or
/// `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_density(
    model: &mut StarModel,
    density: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.rho.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_density: empty rho array",
        )));
    }
    if model.rho[0] < density {
        return remove_surface_at_cell_k(model, 2, search_dir, extras);
    }
    Ok(())
}

/// Removes surface layers down to `r(k) <= r` (`do_remove_surface_by_radius_cm`,
/// `star/private/remove_shells.f90:929-948`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `r` array is empty/short, no zone
/// satisfies `r(k) <= r`, or `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_radius_cm(
    model: &mut StarModel,
    r: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.r.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_radius_cm: short r array",
        )));
    }
    if r >= model.r[0] {
        return Ok(());
    }
    for k in 0..model.nz {
        if model.r[k] <= r {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_radius_cm: no zone with r <= {r}"
    )))
}

/// Removes surface layers down to `m(k) <= m` (`do_remove_surface_by_mass_gm`,
/// `star/private/remove_shells.f90:951-971`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `m` array is empty/short, no zone
/// satisfies `m(k) <= m`, or `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_mass_gm(
    model: &mut StarModel,
    m: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.m.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_mass_gm: short m array",
        )));
    }
    if m >= model.m[0] {
        return Ok(());
    }
    for k in 0..model.nz {
        if model.m[k] <= m {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_mass_gm: no zone with m <= {m}"
    )))
}

/// Removes surface layers down to `q(k) <= q` (`do_remove_surface_by_q`,
/// `star/private/remove_shells.f90:974-993`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `q` array is empty/short, no zone
/// satisfies `q(k) <= q`, or `remove_surface_at_cell_k` fails.
pub fn do_remove_surface_by_q(
    model: &mut StarModel,
    q: f64,
    search_dir: Option<&Path>,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if model.nz == 0 || model.q.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_remove_surface_by_q: short q array",
        )));
    }
    if q >= 1.0 {
        return Ok(());
    }
    for k in 0..model.nz {
        if model.q[k] <= q {
            return remove_surface_at_cell_k(model, k + 1, search_dir, extras);
        }
    }
    Err(StarError::InvalidInput(format!(
        "do_remove_surface_by_q: no zone with q <= {q}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::zams::load_zams_model;
    use crate::inlist::runner::DefaultStarExtras;

    fn zams_fixture() -> StarModel {
        let mut model = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        model.pack_xh();
        model
    }

    #[test]
    fn remove_center_shell_selectors_smoke() {
        let mut extras = DefaultStarExtras;
        let base = zams_fixture();
        let nz0 = base.nz;

        let mut m1 = base.clone();
        assert!(do_remove_center_at_cell_k(&mut m1, 0, &mut extras).is_err());
        do_remove_center_at_cell_k(&mut m1, nz0 - 1, &mut extras)
            .expect("cell k");
        assert!(m1.nz < nz0);

        let mut m2 = base.clone();
        let he4_slot = net_slot_by_name(&m2, "he4").expect("he4");
        let target_he4 = m2.xa[(nz0 - 2) * m2.species + he4_slot];
        do_remove_center_by_he4(&mut m2, target_he4, &mut extras).expect("he4");
        assert!(m2.nz < nz0);

        let mut m3 = base.clone();
        assert!(do_remove_center_by_c12_o16(&mut m3, 2.0, &mut extras).is_err());
        assert!(do_remove_center_by_si28(&mut m3, 0.5, &mut extras).is_err());
        assert!(do_remove_center_to_reduce_co56_ni56(
            &mut m3,
            0.1,
            &mut extras
        )
        .is_err());

        let mut m4 = base.clone();
        do_remove_center_by_log_rho(&mut m4, -50.0, &mut extras)
            .expect("log_rho noop");
        do_limit_center_log_p(&mut m4, 50.0, &mut extras).expect("logP noop");
        assert!(do_remove_center_by_ye(&mut m4, 0.01, &mut extras).is_err());
        assert!(do_remove_center_by_infall_kms(&mut m4, 100.0, &mut extras)
            .is_err());
        m4.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.v_flag = true;
        }).unwrap();
        m4.v = vec![0.0; m4.nz];
        do_remove_center_by_infall_kms(&mut m4, 100.0, &mut extras)
            .expect("no infall noop");

        let mut m5 = base.clone();
        let r_mid = m5.r[nz0 - 3];
        do_remove_center_by_radius_cm(&mut m5, r_mid, &mut extras)
            .expect("radius cut");
        assert!(m5.nz < nz0);

        // `r >= r(1)` sets `retry_message` without returning; no shell then
        // brackets `r`, `q_r` keeps its sNaN initial value, and the call
        // succeeds without removing anything (`#1491`).
        let mut m5b = base.clone();
        let r_out = 2.0 * m5b.r[0];
        do_remove_center_by_radius_cm(&mut m5b, r_out, &mut extras)
            .expect("unbracketed r removes nothing");
        assert_eq!(
            m5b.retry_message,
            "error in remove center by radius: r >= R_surface"
        );
        assert_eq!(m5b.nz, nz0);

        let mut m6 = base.clone();
        m6.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.v_flag = true;
        }).unwrap();
        m6.v = vec![10.0; m6.nz];
        // `minloc` skips the NaN in cell 1 (`remove_shells.f90:569`), cuts at
        // `nz0 - 3`, and then `finish_load_model` -> `do_report` rejects the
        // remaining NaN velocity at cell 1 (`star/private/report.f90:309-314`).
        m6.v[0] = f64::NAN;
        m6.v[nz0 - 3] = -5.0e7;
        assert!(matches!(
            do_remove_center_at_inner_max_abs_v(&mut m6, &mut extras),
            Err(StarError::MicrophysicsError(_))
        ));
        assert_eq!(m6.nz, nz0 - 3);

        // When the NaN lies inside the excised core, `minloc` still skips it
        // and `finish_load_model` -> `do_report` succeeds on the finite cells.
        let mut m6b = base.clone();
        m6b.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.v_flag = true;
        }).unwrap();
        m6b.v = vec![10.0; m6b.nz];
        m6b.v[nz0 - 1] = f64::NAN;
        m6b.v[nz0 - 3] = -5.0e7;
        do_remove_center_at_inner_max_abs_v(&mut m6b, &mut extras)
            .expect("minloc v cut with excised NaN");
        assert_eq!(m6b.nz, nz0 - 3);

        let mut m7 = base.clone();
        do_remove_fe_core(&mut m7, &mut extras).expect("fe core noop on zams");
        let mc = m7.m_center;
        do_remove_center_by_mass_gm(&mut m7, mc, &mut extras)
            .expect("mass noop");
        m7.set_v_flag(true).expect("enable v_flag");
        m7.v = vec![123.0; m7.nz];
        m7.pack_xh();
        let m_inner = m7.m[m7.nz - 2];
        do_zero_inner_v_by_mass_gm(&mut m7, m_inner);
        assert_eq!(m7.v[m7.nz - 1], 0.0);
        assert_eq!(m7.v[0], 123.0);
    }

    #[test]
    fn remove_surface_shell_wrappers_respect_noop_and_cut_dispatch() {
        let mut model = zams_fixture();
        let mut extras = DefaultStarExtras;
        // Upstream no-op early exits return `Ok(())` without needing relax_to_star_cut.
        do_remove_surface_at_he_core_boundary(
            &mut model,
            1.0,
            None,
            &mut extras,
        )
        .expect("X <= 1.0 noop");
        do_remove_surface_by_optical_depth(&mut model, 0.0, None, &mut extras)
            .expect("tau <= tau[0] noop");
        do_remove_surface_by_v_surf_km_s(&mut model, 1.0, None, &mut extras)
            .expect("no velocity flag noop");
        do_remove_surface_by_v_surf_div_cs(&mut model, 1.0, None, &mut extras)
            .expect("no velocity flag noop");
        do_remove_surface_by_v_surf_div_v_escape(
            &mut model,
            1.0,
            0.0,
            1.0,
            None,
            &mut extras,
        )
        .expect("no velocity flag noop");
        do_remove_surface_by_pressure(&mut model, 0.0, None, &mut extras)
            .expect("P <= Peos[0] noop");
        do_remove_surface_by_density(&mut model, 0.0, None, &mut extras)
            .expect("rho[0] >= 0 noop");
        let r2 = model.r[0] * 2.0;
        do_remove_surface_by_radius_cm(&mut model, r2, None, &mut extras)
            .expect("r >= r[0] noop");
        let m2 = model.m[0] * 2.0;
        do_remove_surface_by_mass_gm(&mut model, m2, None, &mut extras)
            .expect("m >= m[0] noop");
        do_remove_surface_by_q(&mut model, 1.0, None, &mut extras)
            .expect("q >= 1.0 noop");

        // `do_remove_surface` mesh-pruning path works without `relax_to_star_cut`.
        let nz_before = model.nz;
        let mstar_before = model.mstar;
        do_remove_surface_by_q(&mut model, 0.5, None, &mut extras)
            .expect("mesh-pruning surface cut at q <= 0.5");
        assert!(model.nz < nz_before);
        assert!(model.mstar < mstar_before);
    }
}
