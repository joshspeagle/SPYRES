// SPDX-License-Identifier: GPL-3.0-or-later
//! Center/surface averages, convection timescales, photospheric/rotational
//! diagnostics, asteroseismic summary scalars, and gravity-darkening splines.

use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;
use spyres_const::{CLIGHT, FOUR_PI, LN10, L_SUN, M_SUN, PI, R_SUN};
use spyres_interp2d::{interp_evbicub_db, interp_mkbicub_db, BicubicBc};
pub use spyres_math::safe_log10;

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Shared inner helper accumulating `dq`-weighted zone values over
/// `center_avg_value_dq` (`star/private/star_utils.f90:1210-1229`,
/// `star/private/report.f90:578-590`).
fn center_dq_weighted_avg(
    model: &StarModel,
    n: usize,
    mut dx_for_zone: impl FnMut(usize, f64) -> f64,
) -> Result<f64, StarError> {
    if n < model.nz {
        return Err(StarError::InvalidInput(format!(
            "center_value_by: input length {n} < model.nz ({}); upstream \
             reads past the array (#169)",
            model.nz
        )));
    }
    if model.dq.len() < model.nz {
        return Err(StarError::InvalidInput(format!(
            "center_value_by: dq length {} != model.nz ({})",
            model.dq.len(),
            model.nz
        )));
    }
    let target = model.controls.output.center_avg_value_dq;
    let mut sum_x = 0.0_f64;
    let mut sum_dq = 0.0_f64;
    for k in (0..model.nz).rev() {
        let dq = model.dq[k];
        let dx = dx_for_zone(k, dq);
        if sum_dq + dq >= target {
            // `star/private/star_utils.f90:1221`: x86 arithmetic NaN -> `0xFFF8000000000000`.
            sum_x = spyres_math::f_add_mesa(
                sum_x,
                spyres_math::f_div_mesa(
                    spyres_math::f_mul_mesa(
                        dx,
                        spyres_math::f_sub_mesa(target, sum_dq),
                    ),
                    dq,
                ),
            );
            sum_dq = target;
            break;
        }
        sum_x = spyres_math::f_add_mesa(sum_x, dx);
        sum_dq = spyres_math::f_add_mesa(sum_dq, dq);
    }
    // `star/private/star_utils.f90:1228`: x86 arithmetic NaN -> `0xFFF8000000000000`.
    Ok(spyres_math::f_div_mesa(sum_x, sum_dq))
}

/// Evaluates the central `dq`-weighted average of a zone closure `f(k)` over
/// `0..n` within `center_avg_value_dq` (`center_value` in
/// `star/private/star_utils.f90:1210-1229`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `n < model.nz` or
/// `model.dq.len() < model.nz` (reads past the arrays upstream, `#169`).
pub fn center_value_by(
    model: &StarModel,
    n: usize,
    mut f: impl FnMut(usize) -> f64,
) -> Result<f64, StarError> {
    center_dq_weighted_avg(model, n, |k, dq| f(k) * dq)
}

/// Evaluates `center_omega_div_omega_crit` matching
/// `star/private/report.f90:573-592` (`report.f90:192-199` for
/// `rotation_flag` gating, `dx = dq * s% omega(k) / omega_crit(s, k)`
/// left-to-right before `(sum_x / sum_dq).min(1.0)`, where IEEE-754
/// `NaN.min(1.0) == 1.0` matches `gfortran` `min(1d0, 0/0)`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.dq.len() != model.nz`.
pub fn eval_center_omega_div_omega_crit(
    model: &StarModel,
) -> Result<f64, StarError> {
    if !model.controls.rotation_flag {
        return Ok(0.0);
    }
    let avg = center_dq_weighted_avg(model, model.nz, |k, dq| {
        dq * model.omega[k] / eval_upstream_omega_crit(model, k)
    })?;
    Ok(avg.min(1.0))
}

/// Evaluates the central `dq`-weighted average of a zone array `p` over
/// `center_avg_value_dq` (`center_value` in
/// `star/private/star_utils.f90:1210-1229`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `p.len() < model.nz` or
/// `model.dq.len() < model.nz` (reads past the arrays upstream, `#169`).
pub fn center_value(model: &StarModel, p: &[f64]) -> Result<f64, StarError> {
    center_value_by(model, p.len(), |k| p[k])
}

/// Resolves a catalog `chem_id` (`cid`) to its 0-based active network species slot.
#[must_use]
#[inline]
pub fn iso_slot_for_chem_id(model: &StarModel, cid: usize) -> Option<usize> {
    model
        .net_iso
        .get(cid)
        .copied()
        .flatten()
        .or_else(|| model.chem_id.iter().position(|&id| id == cid))
}

/// Resolves a nuclide name (`"h1"`, `"he4"`, ...) to its 0-based active network
/// species slot (`None` if not in the active network, `Err` if not a valid nuclide).
pub fn resolve_iso_slot(
    model: &StarModel,
    iso_name: &str,
) -> Result<(usize, Option<usize>), String> {
    let cat = NuclideCatalog::builtin_ref();
    let trimmed = iso_name.trim();
    let Some(cid) = cat.get_nuclide_index(trimmed) else {
        return Err(format!("unknown nuclide name {trimmed:?}"));
    };
    Ok((cid, iso_slot_for_chem_id(model, cid)))
}

/// Central `dq`-weighted mass fraction of active species slot `j` over
/// `center_avg_value_dq` (`center_avg_x` in
/// `star/private/star_utils.f90:3632-3655`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `slot` is out of range
/// (`j >= model.species`), `model.xa.len() != model.nz * model.species`, or
/// `model.dq.len() != model.nz`.
pub fn center_avg_x_slot(
    model: &StarModel,
    slot: Option<usize>,
) -> Result<f64, StarError> {
    let Some(j) = slot else {
        return Ok(0.0);
    };
    if j >= model.species {
        return Err(StarError::InvalidInput(format!(
            "center_avg_x_slot: species slot {j} out of range (species = {})",
            model.species
        )));
    }
    let expected_xa = model.nz.saturating_mul(model.species);
    if model.xa.len() < expected_xa {
        return Err(StarError::InvalidInput(format!(
            "center_avg_x_slot: xa length {} != nz ({}) * species ({})",
            model.xa.len(),
            model.nz,
            model.species
        )));
    }
    center_value_by(model, model.nz, |k| model.cell_xa(k)[j])
}

/// Surface `dq`-weighted mass fraction of active species slot `j` over
/// `surface_avg_abundance_dq` (`surface_avg_x` in
/// `star/private/star_utils.f90:3611-3629`): `0` for a species not in the
/// net, else `sum_x/sum_dq` (`0/0` for `nz = 0`, as upstream).
///
/// # Panics
/// For a slot outside `xa`, where upstream reads past the array.
#[must_use]
pub fn surface_avg_x_slot(model: &StarModel, slot: Option<usize>) -> f64 {
    let Some(j) = slot else {
        return 0.0;
    };
    let target = model.controls.output.surface_avg_abundance_dq;
    let mut sum_x = 0.0;
    let mut sum_dq = 0.0;
    for k in 0..model.nz {
        sum_x += model.cell_xa(k)[j] * model.dq[k];
        sum_dq += model.dq[k];
        if sum_dq >= target {
            break;
        }
    }
    sum_x / sum_dq
}

/// Envelope-averaged mass fraction of active species slot `j`
/// (`star_avg_x` in `star/private/history.f90:3209-3217`).
#[must_use]
pub fn star_avg_x_slot(model: &StarModel, slot: Option<usize>) -> f64 {
    // `star/private/history.f90:3212-3215`: `j == 0` (not in the net) gives 0.
    let Some(j) = slot else {
        return 0.0;
    };
    // `dot_product(s% xa(j, 1:nz), s% dq(1:nz)) / sum(s% dq(1:nz))` (`:3216`),
    // both accumulated from `k = 1` in order.
    let mut dot = 0.0;
    for k in 0..model.nz {
        dot += model.cell_xa(k)[j] * model.dq[k];
    }
    let mut sum_dq = 0.0;
    for k in 0..model.nz {
        sum_dq += model.dq[k];
    }
    dot / sum_dq
}

/// Central `dq`-weighted mass fraction by nuclide name (`"h1"`, `"he4"`,
/// `"c12"`, ...).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `iso_name` is unknown or
/// [`center_avg_x_slot`] fails on invalid model array lengths.
pub fn center_avg_x_by_name(
    model: &StarModel,
    iso_name: &str,
) -> Result<f64, StarError> {
    let (_, slot) = resolve_iso_slot(model, iso_name).map_err(|msg| {
        StarError::InvalidInput(format!("center_avg_x_by_name: {msg}"))
    })?;
    center_avg_x_slot(model, slot)
}

/// Surface `dq`-weighted mass fraction by nuclide name.
#[must_use]
pub fn surface_avg_x_by_name(model: &StarModel, iso_name: &str) -> f64 {
    let slot = resolve_iso_slot(model, iso_name).ok().and_then(|(_, s)| s);
    surface_avg_x_slot(model, slot)
}

/// Adiabatic sound speed `eval_csound(s, k, ierr)`
/// (`star/private/star_utils.f90:368-381`), computed from current
/// `(gamma1, Peos, rho)` rather than the EOS-stored `model.csound`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.nz` or `cs2 < 0.0`
/// (`ierr = -1` in upstream `eval_csound`; callers such as history output at
/// `star/private/history.f90:330-334` abandon the row on error).
#[inline]
pub fn eval_csound_at(model: &StarModel, k: usize) -> Result<f64, StarError> {
    if k >= model.nz {
        return Err(StarError::InvalidInput(format!(
            "eval_csound_at: zone index {k} out of bounds for nz={}",
            model.nz
        )));
    }
    // `star/private/star_utils.f90:377, 383`: x86 arithmetic NaN -> `0xFFF8000000000000`.
    let cs2 = spyres_math::f_div_mesa(
        spyres_math::f_mul_mesa(model.gamma1[k], model.peos[k]),
        model.rho[k],
    );
    if cs2 < 0.0 {
        return Err(StarError::InvalidInput(format!(
            "eval_csound_at: negative cs2={cs2} at zone k={k}"
        )));
    }
    Ok(spyres_math::f_sqrt_mesa(cs2))
}

/// Face sound speed `s% csound_face(k)` (`star/private/micro.f90:91-101` for
/// standard evolution; `star/private/rsp_def.f90:850-854` overwrites internal
/// faces with the `0.5` midpoint average for `RSP`).
///
/// Upstream populates `s% csound_face` from `s% csound` before `copy_results`
/// and leaves `s% csound` unchanged between `copy_results` and history/profile
/// output, so recomputing from `model.csound` at read time matches
/// `s% csound_face`.
///
/// # Panics
/// Panics if `k >= model.nz` (`micro.f90:91-101` indexes valid faces
/// `1..=nz` -> `0..nz`).
#[must_use]
#[inline]
pub fn csound_face_at(model: &StarModel, k: usize) -> f64 {
    assert!(
        k < model.nz,
        "csound_face_at: face index {k} out of bounds for nz={}",
        model.nz
    );
    if k == 0 {
        model.csound[0]
    } else if model.controls.rsp_flag {
        0.5 * (model.csound[k] + model.csound[k - 1])
    } else {
        model.face_value_alfa_beta(&model.csound, k)
    }
}

/// Shellular equatorial and polar radii `(r_equatorial, r_polar)` in cm at
/// face `k`: `if_rot(s% r_equatorial, k, alt=s% r(k))` and the same for
/// `r_polar` (`star/private/profile_getval.f90:1503-1510`).
///
/// Upstream reads the stored arrays, but every reader runs after
/// `set_surf_avg_rotation_info` has called `set_rotation_info(s, .true.)`
/// (`star/private/report.f90:211`, `star/private/hydro_rotation.f90:617`),
/// so they hold the values for the current `r` and `w_div_w_crit_roche`;
/// this evaluates them as that call does
/// ([`crate::hydro::rotation::face_radii_as_set_rotation_info`]).
#[must_use]
#[inline]
pub fn equatorial_and_polar_r_cm(model: &StarModel, k: usize) -> (f64, f64) {
    if !model.controls.rotation_flag {
        let r = model.r[k];
        return (r, r);
    }
    let (r_polar, r_equatorial) =
        crate::hydro::rotation::face_radii_as_set_rotation_info(model, k);
    (r_equatorial, r_polar)
}

/// Local face Eddington luminosity `get_Ledd(s, k)` in $\mathrm{erg\,s^{-1}}$
/// (`star/private/star_utils.f90:2063-2075`, `0`-based `k`): face 2 for the
/// surface, `pi4*clight*cgrav(j)*m_grav(j)/kap_face` with the four-point
/// `interp_val_to_pt` opacity.
///
/// # Panics
/// When `interp_4_to_1` fails, where upstream stops with `mesa_error`
/// (`star_utils.f90:808`), and when face `j` is outside the arrays.
#[must_use]
pub fn get_ledd(model: &StarModel, k: usize) -> f64 {
    let j = if k == 0 { 1 } else { k };
    let nz = model.nz;
    let kap_face = match crate::pulse::gyre_data::interp_val_to_pt_slices(
        &model.opacity[..nz],
        j + 1,
        nz,
        &model.dq[..nz],
    ) {
        Ok(v) => v,
        Err(e) => panic!(
            "mesa_error: interp_val_to_pt in get_Ledd: {e} \
             (star/private/star_utils.f90:808)"
        ),
    };
    FOUR_PI * CLIGHT * model.cgrav[j] * model.m_grav[j] / kap_face
}

/// Local radiative-to-Eddington luminosity ratio `get_Lrad_div_Ledd(s, k)`
/// (`star/private/star_utils.f90:2118-2137`, `0`-based `k`); see
/// [`crate::mix::mix_info::eval_lrad_div_ledd`].
///
/// # Errors
/// Returns [`StarError::InvalidInput`] where upstream reads past the arrays
/// (`k >= nz`, or the surface face with `nz < 2`; undefined upstream, #169).
pub fn get_lrad_div_ledd(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    crate::mix::mix_info::eval_lrad_div_ledd(model, k)
}

/// [`get_lrad_div_ledd`] for callers that cannot return an error.
///
/// # Panics
/// With the #169 message of [`get_lrad_div_ledd`] where upstream reads past
/// the arrays; every such caller passes a face `k < nz` of a model with
/// `nz >= 2`.
pub(crate) fn lrad_div_ledd_in_range(model: &StarModel, k: usize) -> f64 {
    match get_lrad_div_ledd(model, k) {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}

/// Local critical angular velocity `omega_crit(s, k)` in $\mathrm{rad\,s^{-1}}$
/// (`star/private/star_utils.f90:2752-2774`, `0`-based `k`):
/// `sqrt(gamma_factor*cgrav*m_grav/pow3(rmid))` with
/// `gamma_factor = 1 - min(Lrad_div_Ledd, 0.9999)` and, with rotation, the
/// volume-centred equatorial radius of the cell.
///
/// The equatorial radii are the `r_equatorial` values `set_rotation_info`
/// stored (`star/private/hydro_rotation.f90:556-572`).
#[must_use]
pub fn eval_upstream_omega_crit(model: &StarModel, k: usize) -> f64 {
    let nz = model.nz;
    let rmid = if model.controls.rotation_flag {
        let r_eq0 = model.aux.r_equatorial[k];
        let r003 = r_eq0 * r_eq0 * r_eq0;
        let rp13 = if k + 1 < nz {
            let r_eq1 = model.aux.r_equatorial[k + 1];
            r_eq1 * r_eq1 * r_eq1
        } else {
            model.r_center * model.r_center * model.r_center
        };
        spyres_math::pow(0.5 * (r003 + rp13), 1.0 / 3.0)
    } else {
        model.rmid[k]
    };
    // `Ledd = pi4*clight*cgrav(k)*m_grav(k)/opacity(k)` (`star_utils.f90:2770`)
    // is assigned and never read.
    let lrad_div_ledd = lrad_div_ledd_in_range(model, k);
    // MESA 26.4.1 object __star_utils_MOD_omega_crit+0x15b: operand order per `maxsd`/`minsd` (#1301).
    let gamma_factor = 1.0 - spyres_math::f_min_mesa(lrad_div_ledd, 0.9999);
    (gamma_factor * model.cgrav[k] * model.m_grav[k] / spyres_math::pow3(rmid))
        .sqrt()
}

/// Local Brunt-based convective timescale `conv_time_scale(s, k_in)` in seconds
/// (`star/private/star_utils.f90:3700-3728`, `0`-based `k_in`, so
/// `k = max(2,k_in)` is `max(1, k_in)` here): `0` unless
/// `calculate_Brunt_B`, else `1/sqrt(abs(brunt_N2))` when `abs(brunt_B) > 0`.
#[must_use]
pub fn eval_conv_time_scale_zone(model: &StarModel, k_in: usize) -> f64 {
    if !model.controls.calculate_brunt_b {
        return 0.0;
    }
    let k = k_in.max(1);
    let brunt_b = model.brunt_b[k];
    let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
    let beta = 1.0 - alfa;
    let rho_face = alfa * model.rho[k] + beta * model.rho[k - 1];
    let peos_face = alfa * model.peos[k] + beta * model.peos[k - 1];
    let chit_face = alfa * model.chi_t[k] + beta * model.chi_t[k - 1];
    let chirho_face = alfa * model.chi_rho[k] + beta * model.chi_rho[k - 1];
    // Left-to-right `pow2(s% grav(k))*rho_face/Peos_face*chiT_face/chiRho_face`
    // (`star/private/star_utils.f90:3717`).
    let f = model.grav[k] * model.grav[k] * rho_face / peos_face * chit_face
        / chirho_face;
    let dlnp = model.ln_peos[k - 1] - model.ln_peos[k];
    let dlnt = model.ln_t[k - 1] - model.ln_t[k];
    let grada_face = alfa * model.grada[k] + beta * model.grada[k - 1];
    // `safe_div_val(s, dlnT, dlnP)` (`star_utils.f90:3721`).
    let gradt_actual =
        crate::state::star_utils_face::safe_div_val(dlnt, dlnp, None);
    let brunt_n2 = f * (brunt_b - (gradt_actual - grada_face));
    if brunt_b.abs() > 0.0 {
        1.0 / brunt_n2.abs().sqrt()
    } else {
        0.0
    }
}

/// Domain-filtered `(min_conv_time_scale, max_conv_time_scale)` in seconds
/// (`set_conv_time_scales` in `star/private/star_utils.f90:3731-3751`).
#[must_use]
pub fn eval_conv_time_scales(model: &StarModel) -> (f64, f64) {
    let nz = model.nz;
    let ts = &model.controls.output;
    let mut min_tau = 1.0e99_f64;
    let mut max_tau = 0.0_f64;
    for k in 0..nz {
        let x_k = model.xh_mass[k];
        if x_k > ts.max_x_for_conv_timescale {
            continue;
        }
        if x_k < ts.min_x_for_conv_timescale {
            continue;
        }
        if model.q[k] > ts.max_q_for_conv_timescale {
            continue;
        }
        if model.q[k] < ts.min_q_for_conv_timescale {
            break;
        }
        let tau = eval_conv_time_scale_zone(model, k);
        if tau < min_tau {
            min_tau = tau;
        }
        if tau > max_tau {
            max_tau = tau;
        }
    }
    if max_tau == 0.0 {
        max_tau = 1.0e99;
    }
    if min_tau == 1.0e99 {
        min_tau = 0.0;
    }
    (min_tau, max_tau)
}

/// Optical-depth-weighted Eddington luminosity `eval_Ledd` in $\mathrm{erg\,s^{-1}}$
/// (`star/private/star_utils.f90:1771-1796`), transcribed in upstream's
/// operation order: `dtau1 = get_dtau1` (`:855`), and for each cell
/// `dq(k)*pi4*clight*cgrav(1)*m_grav(1)/opacity(k)` evaluated left to right
/// (`:1786, 1792-1793`), with no guards on `opacity`, `rmid` or `dqsum`
/// beyond upstream's `cgrav(1) <= 0` return (`:1780`).
#[must_use]
pub fn eval_ledd_erg_s(model: &StarModel) -> f64 {
    let nz = model.nz;
    if model.cgrav[0] <= 0.0 {
        return 0.0;
    }
    // `dtau1 = get_dtau1(s, ierr); if (ierr /= 0) return` with
    // `eval_Ledd = 0` (`star_utils.f90:1779-1782`); `get_dtau1` stops with
    // `mesa_error` when `report_ierr` (`:866`).
    let Ok(dtau1) = crate::micro::micro::get_dtau1(model) else {
        assert!(
            !model.controls.output.report_ierr,
            "mesa_error: get_dtau1 (star/private/star_utils.f90:866)"
        );
        return 0.0;
    };
    let mut dtau = dtau1;
    let mut tau = model.controls.tau_factor * model.tau_base;
    let surf_avg_tau = model.controls.output.surf_avg_tau;
    let (cgrav1, m_grav1) = (model.cgrav[0], model.m_grav[0]);
    let mut dqsum = model.dq[0];
    let mut ledd_sum =
        model.dq[0] * FOUR_PI * CLIGHT * cgrav1 * m_grav1 / model.opacity[0];
    for k in 1..nz {
        tau += dtau;
        if tau > surf_avg_tau {
            break;
        }
        dtau = model.dm[k] * model.opacity[k]
            / (FOUR_PI * model.rmid[k] * model.rmid[k]);
        dqsum += model.dq[k];
        ledd_sum += model.dq[k] * FOUR_PI * CLIGHT * cgrav1 * m_grav1
            / model.opacity[k];
    }
    ledd_sum / dqsum
}

/// Photosphere summary matching `get_phot_info` + `set_phot_info`
/// (`star/private/star_utils.f90:1094-1207`).
#[derive(
    Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct PhotosphereInfo {
    /// Photospheric radius in cm (`r` of `get_phot_info`, before the
    /// division by `Rsun` in `set_phot_info`).
    pub r_cm: f64,
    /// Photospheric luminosity in erg/s (`L` of `get_phot_info`, before the
    /// division by `Lsun` in `set_phot_info`).
    pub l_erg: f64,
    /// Photospheric radius in $R_\odot$ (`photosphere_r`).
    pub r_rsun: f64,
    /// Photospheric enclosed mass in $M_\odot$ (`photosphere_m`).
    pub m_msun: f64,
    /// Photospheric radial velocity in $\mathrm{cm\,s^{-1}}$ (`photosphere_v`).
    pub v_cm_s: f64,
    /// Photospheric luminosity in $L_\odot$ (`photosphere_L`).
    pub l_lsun: f64,
    /// Photospheric gas temperature in $\mathrm{K}$ (`photosphere_T`).
    pub t_phot: f64,
    /// Photospheric black-body temperature in $\mathrm{K}$ (`photosphere_black_body_T`).
    pub black_body_t: f64,
    /// Photospheric sound speed in $\mathrm{cm\,s^{-1}}$ (`photosphere_csound`).
    pub csound: f64,
    /// Photospheric opacity in $\mathrm{cm^2\,g^{-1}}$ (`photosphere_opacity`).
    pub opacity: f64,
    /// Photospheric $\log_{10} g$ (`photosphere_logg`).
    pub logg: f64,
    /// Photospheric column density in $\mathrm{g\,cm^{-2}}$
    /// (`photosphere_column_density`). `None` when `tau_factor >= 1`:
    /// upstream returns before setting `ysum` and leaves it undefined
    /// (`star/private/star_utils.f90:1155-1158`, deferred `#467`).
    pub column_density: Option<f64>,
    /// 1-based cell index of photosphere (`photosphere_cell_k`).
    pub cell_k_1based: usize,
}

/// Evaluates [`PhotosphereInfo`] reproducing `get_phot_info` and `set_phot_info`
/// (`star/private/star_utils.f90:1094-1207`, including upstream's exact `tau_factor < 1`
/// branch at lines `1186-1189`).
#[must_use]
pub fn eval_photosphere_info(model: &StarModel) -> PhotosphereInfo {
    let nz = model.nz;
    let mut r = model.r[0];
    let mut m = model.m[0];
    let mut v = if model.controls.u_flag {
        model.u[0]
    } else if model.controls.v_flag {
        model.v[0]
    } else {
        0.0
    };
    // `max(1d0, ...)`: every `max` here compiles to `maxsd` with `1d0` as
    // destination (`__star_utils_MOD_get_phot_info+0x150, +0x4ef, +0x7cb`).
    let mut l_erg = spyres_math::f_max_mesa(1.0, model.lum[0]);
    let mut t_phot = model.t[0];
    let mut cs = model.csound[0];
    let mut kap = model.opacity[0];
    let mut logg = safe_log10(model.cgrav[0] * m / (r * r));
    let mut k_phot_0 = 0_usize;
    // `ysum` is set only on the `tau_factor < 1` path (`#467`).
    let mut ysum = None;

    // `star/private/star_utils.f90:1155-1206`; with `nz = 1` the search loop
    // is empty and the photosphere falls back to the centre, as upstream.
    if model.controls.tau_factor < 1.0 {
        let tau_phot = model.tau_base;
        let mut tau00 = model.controls.tau_factor * model.tau_base;
        let mut found = false;
        let mut ysum_acc = 0.0;
        for k in 0..(nz - 1) {
            let dtau = model.dm[k] * model.opacity[k]
                / (FOUR_PI * model.rmid[k] * model.rmid[k]);
            let taup1 = tau00 + dtau;
            ysum_acc += model.rho[k] * (model.r[k] - model.r[k + 1]);
            if taup1 >= tau_phot && dtau > 0.0 {
                // Each interpolation is `a + (b - a)*(tau_phot - tau00)/dtau`,
                // evaluated left to right as upstream writes it
                // (`star/private/star_utils.f90:1174-1184`).
                let tface_0 = if k == 0 {
                    model.t_surf
                } else {
                    0.5 * (model.t[k] + model.t[k - 1])
                };
                let tface_1 = 0.5 * (model.t[k] + model.t[k + 1]);
                t_phot =
                    tface_0 + (tface_1 - tface_0) * (tau_phot - tau00) / dtau;
                let r003 = model.r[k] * model.r[k] * model.r[k];
                let rp13 = model.r[k + 1] * model.r[k + 1] * model.r[k + 1];
                let r3 = r003 + (rp13 - r003) * (tau_phot - tau00) / dtau;
                r = spyres_math::pow(r3, 1.0 / 3.0);
                m = model.m[k] - model.dm[k] * (tau_phot - tau00) / dtau;
                if model.controls.u_flag {
                    v = model.v_center;
                } else if model.controls.v_flag {
                    v = model.v[k]
                        + (model.v[k + 1] - model.v[k]) * (tau_phot - tau00)
                            / dtau;
                }
                // Reproduces `star/private/star_utils.f90:1186-1189` verbatim
                // (surface `L` and surface `cgrav`; `#182` under `#169`).
                l_erg = spyres_math::f_max_mesa(1.0, model.lum[0]);
                logg = safe_log10(model.cgrav[0] * m / (r * r));
                k_phot_0 = k;
                cs = model.csound[k_phot_0];
                kap = model.opacity[k_phot_0];
                found = true;
                break;
            }
            tau00 = taup1;
        }
        ysum = Some(ysum_acc);
        if !found {
            k_phot_0 = nz - 1;
            r = model.r_center;
            m = model.m_center;
            v = model.v_center;
            t_phot = model.t[k_phot_0];
            l_erg = spyres_math::f_max_mesa(1.0, model.l_center);
            cs = model.csound[k_phot_0];
            kap = model.opacity[k_phot_0];
            logg = safe_log10(model.cgrav[k_phot_0] * m / (r * r));
        }
    }

    // `atm_black_body_T(photosphere_L, photosphere_r)`
    // (`star/private/star_utils.f90:1104-1105`).
    let bb_t = spyres_atm::atm_black_body_t(l_erg, r);
    PhotosphereInfo {
        r_cm: r,
        l_erg,
        r_rsun: r / R_SUN,
        m_msun: m / M_SUN,
        v_cm_s: v,
        l_lsun: l_erg / L_SUN,
        t_phot,
        black_body_t: bb_t,
        csound: cs,
        opacity: kap,
        logg,
        column_density: ysum,
        cell_k_1based: k_phot_0 + 1,
    }
}

/// `set_phot_info` (`star/private/star_utils.f90:1094-1125`): computes the
/// photosphere scalars from the current mesh, stores `Teff` in
/// [`StarModel::teff`], `L_phot` in [`StarModel::aux`]`step_hist.l_phot`,
/// and the full [`PhotosphereInfo`] snapshot in [`StarModel::photosphere`],
/// and returns `Teff`.
///
/// Upstream calls it from `set_Teff_info_for_eqns` on every evaluation of the
/// equations (`star/private/hydro_vars.f90:418, 467`), from `remesh_for_RSP2`
/// (`star/private/hydro_rsp2_support.f90:62, 135`), from `do_report`
/// (`star/private/report.f90:327`, reached via `evolve.f90:721`,
/// `evolve.f90:1774` when `.not. RSP_flag`, `read_model.f90:198`, and
/// `init.f90:1046`), and from `prepare_for_new_step` after `set_vars_if_needed`
/// (`star/private/evolve.f90:1893`); `set_vars` and `do_adjust_mass` do not
/// call it, so callers reading cached `s% photosphere_*` via
/// [`cached_photosphere_info`] retain the last `set_phot_info` snapshot.
///
/// Upstream `set_basic_vars` also writes `s% L_phot = s% L(1)/Lsun`
/// (`star/private/hydro_vars.f90:711`), which `do_report` overwrites via
/// `set_phot_info` immediately after. Here `set_phot_info` is the single
/// writer so `job_init.rs` (`set_hydro_vars` after `finish_load_model`'s
/// `set_phot_info`) preserves the photosphere luminosity before
/// `save_old_values()`. No reader observes an uninitialized gap along step or
/// load paths: `finish_load_model` (`load_model.rs`), `set_start_of_step_info`
/// (`evolve/support.rs`), `prepare_for_new_step` (`evolve/evolve.rs`, before
/// `save_old_values()`), and `do_step_part2` (before `timestep_controller` /
/// `check_delta_hr`) all invoke `set_phot_info` immediately after `set_vars`.
/// Direct model builders that skip `finish_load_model` keep `l_phot = 0.0`
/// until step 1's `prepare_for_new_step`, matching `check_delta_HR` skipping on
/// `L_phot <= 0` (`star/private/timestep.f90:1997-1998`).
///
/// `L_surf = L(1)/Lsun` and `log_surface_luminosity` (`:1118-1120`) are not
/// stored: their readers evaluate them from `L(1)`.
///
/// # Panics
/// When `L(1)` or `L(1)/Lsun` is NaN or infinite, where upstream stops with
/// `mesa_error` (`star/private/star_utils.f90:1112-1124`).
pub fn set_phot_info(model: &mut StarModel) -> f64 {
    let info = eval_photosphere_info(model);
    model.teff = info.black_body_t;
    model.aux.step_hist.l_phot = info.l_lsun;
    model.photosphere = Some(info);
    let luminosity = model.lum[0];
    assert!(
        luminosity.is_finite() && (luminosity / L_SUN).is_finite(),
        "mesa_error: set_phot_info L(1) = {luminosity} \
         (star/private/star_utils.f90:1115, 1123)"
    );
    info.black_body_t
}

/// Returns the cached [`PhotosphereInfo`] stored by the last
/// [`set_phot_info`] call (`s% photosphere_r`, `s% photosphere_L`, etc.).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if [`StarModel::photosphere`] has not
/// been populated by a preceding [`set_phot_info`] call.
pub fn cached_photosphere_info(
    model: &StarModel,
) -> Result<PhotosphereInfo, StarError> {
    model.photosphere.ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "photosphere cache is empty; call set_phot_info before reading \
             cached photosphere info",
        ))
    })
}

/// Surface optical-depth-averaged rotation diagnostics matching
/// `set_surf_avg_rotation_info` (`star/private/hydro_rotation.f90:588-739`).
/// The stored copy is `model.aux.surf_avg_rot` (`s% *_avg_surf`).
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct SurfAvgRotationInfo {
    /// Optical-depth-averaged $\Omega_{\mathrm{surf}}$ in $\mathrm{rad\,s^{-1}}$ (`omega_avg_surf`).
    pub omega: f64,
    /// Optical-depth-averaged $\Omega_{\mathrm{crit,surf}}$ in $\mathrm{rad\,s^{-1}}$ (`omega_crit_avg_surf`).
    pub omega_crit: f64,
    /// Optical-depth-averaged $|\Omega / \Omega_{\mathrm{crit}}|$ (`w_div_w_crit_avg_surf`).
    pub w_div_w_crit: f64,
    /// Optical-depth-averaged $j_{\mathrm{rot,surf}}$ in $\mathrm{cm^2\,s^{-1}}$ (`j_rot_avg_surf`).
    pub j_rot: f64,
    /// Optical-depth-averaged $v_{\mathrm{rot,surf}}$ in $\mathrm{cm\,s^{-1}}$ (`v_rot_avg_surf`).
    pub v_rot_cm_s: f64,
    /// Optical-depth-averaged $v_{\mathrm{crit,surf}}$ in $\mathrm{cm\,s^{-1}}$ (`v_crit_avg_surf`).
    pub v_crit_cm_s: f64,
    /// Optical-depth-averaged $|v_{\mathrm{rot}} / v_{\mathrm{crit}}|$ (`v_div_v_crit_avg_surf`).
    pub v_div_v_crit: f64,
    /// Optical-depth-averaged $L_{\mathrm{rad}} / L_{\mathrm{Edd}}$ (`Lrad_div_Ledd_avg_surf`).
    pub lrad_div_ledd: f64,
    /// Optical-depth-averaged opacity (`opacity_avg_surf`; reproduces upstream double `kap_sum` at `hydro_rotation.f90:707,722`).
    pub opacity: f64,
    /// Optical-depth-averaged $\log_{10} T$ (`logT_avg_surf`).
    pub log_t: f64,
    /// Optical-depth-averaged $\log_{10} \rho$ (`logRho_avg_surf`).
    pub log_rho: f64,
}

/// Surface-averaged critical angular velocity $\Omega_{\mathrm{crit,surf}}$
/// in $\mathrm{rad\,s^{-1}}$ (`star_surface_omega_crit` in
/// `star/public/star_lib.f90:2338-2350`).
///
/// Upstream calls `set_surf_avg_rotation_info`, which first runs
/// `set_rotation_info(s, .true., ierr)` (`hydro_rotation.f90:617`) and so
/// refreshes `i_rot`, `omega = j_rot/i_rot`, `fp_rot` and `ft_rot` on the
/// model before averaging, and returns `omega_crit_avg_surf`.
pub fn star_surface_omega_crit(model: &mut StarModel) -> f64 {
    set_surf_avg_rotation_info(model);
    model.aux.surf_avg_rot.omega_crit
}

/// `set_surf_avg_rotation_info` (`star/private/hydro_rotation.f90:588-739`):
/// zeroes the stored `s% *_avg_surf` without `rotation_flag` (`:601-613`),
/// else runs `set_rotation_info(s, .true., ierr)` (`:617`, its `ierr` only
/// reported) and stores [`eval_surf_avg_rotation_info`] in
/// `model.aux.surf_avg_rot`. Upstream calls it in `do_report`
/// (`star/private/report.f90:211`), in the implicit-wind loop
/// (`star/private/evolve.f90:847`), in `relax_uniform_omega`
/// (`star/private/relax.f90:1361`) and in `star_surface_omega_crit`
/// (`star/public/star_lib.f90:2348`); every other reader takes the stored
/// values.
pub fn set_surf_avg_rotation_info(model: &mut StarModel) {
    if !model.controls.rotation_flag {
        model.aux.surf_avg_rot = SurfAvgRotationInfo::default();
        return;
    }
    crate::hydro::rotation::set_rotation_info(model, true);
    model.aux.surf_avg_rot = eval_surf_avg_rotation_info(model);
}

/// Evaluates [`SurfAvgRotationInfo`] matching `set_surf_avg_rotation_info`
/// (`star/private/hydro_rotation.f90:588-739`).
#[must_use]
pub fn eval_surf_avg_rotation_info(model: &StarModel) -> SurfAvgRotationInfo {
    if !model.controls.rotation_flag || model.nz < 2 {
        return SurfAvgRotationInfo::default();
    }
    let tau_min = model.controls.output.surf_avg_tau_min;
    let tau_max = model.controls.output.surf_avg_tau;

    let mut tau = model.controls.tau_factor * model.tau_base;
    let mut dmsum = 0.0;
    let mut lrad_div_ledd_sum = 0.0;
    for k in 0..(model.nz - 1) {
        let kap = model.opacity[k];
        let rmid = model.rmid[k];
        let mut dm = model.dm[k];
        let dtau = dm * kap / (FOUR_PI * rmid * rmid);
        if tau + dtau <= tau_min {
            tau += dtau;
            continue;
        }
        dm = partial_tau_dm(dm, tau, dtau, tau_min, tau_max);
        // `star/private/hydro_rotation.f90:653, 655`: left-folded sums (`0xFFF8000000000000`).
        dmsum = spyres_math::f_add_mesa(dmsum, dm);
        lrad_div_ledd_sum = spyres_math::f_add_mesa(
            lrad_div_ledd_sum,
            spyres_math::f_mul_mesa(dm, lrad_div_ledd_in_range(model, k)),
        );
        tau += dtau;
        if tau >= tau_max {
            break;
        }
    }
    // `star/private/hydro_rotation.f90:660`: x86 arithmetic NaN -> `0xFFF8000000000000`.
    let lrad_div_ledd = spyres_math::f_div_mesa(lrad_div_ledd_sum, dmsum);
    // Matches `hydro_rotation.o:2072` (`minsd 0x0(%rip)[=0.9999d0], %xmm5[=lrad_div_ledd]`)
    // and `:661` (`1d0 - min(...)`).
    let gamma_factor = spyres_math::f_sub_mesa(
        1.0,
        spyres_autodiff::f_min_mesa(lrad_div_ledd, 0.9999),
    );

    tau = model.controls.tau_factor * model.tau_base;
    dmsum = 0.0;
    let (
        mut j_rot_sum,
        mut omega_sum,
        mut omega_crit_sum,
        mut w_div_wc_sum,
        mut v_rot_sum,
        mut v_crit_sum,
        mut v_div_vc_sum,
        mut kap_sum,
        mut log_t_sum,
        mut log_rho_sum,
    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    for k in 0..(model.nz - 1) {
        let kap = model.opacity[k];
        let (re_k, _) = equatorial_and_polar_r_cm(model, k);
        let (re_kp1, _) = equatorial_and_polar_r_cm(model, k + 1);
        let rmid = 0.5 * (re_k + re_kp1);
        let mut dm = model.dm[k];
        let dtau = dm * kap / (FOUR_PI * rmid * rmid);
        if tau + dtau <= tau_min {
            tau += dtau;
            continue;
        }
        dm = partial_tau_dm(dm, tau, dtau, tau_min, tau_max);
        // `star/private/hydro_rotation.f90:701-708`: midpoints and accumulators.
        dmsum = spyres_math::f_add_mesa(dmsum, dm);
        let cgrav = spyres_math::f_mul_mesa(
            0.5,
            spyres_math::f_add_mesa(model.cgrav[k], model.cgrav[k + 1]),
        );
        let mmid = spyres_math::f_mul_mesa(
            0.5,
            spyres_math::f_add_mesa(model.m_grav[k], model.m_grav[k + 1]),
        );
        let omega = spyres_math::f_mul_mesa(
            0.5,
            spyres_math::f_add_mesa(model.omega[k], model.omega[k + 1]),
        );
        let j_rot = spyres_math::f_mul_mesa(
            0.5,
            spyres_math::f_add_mesa(model.j_rot[k], model.j_rot[k + 1]),
        );

        // Reproduces `hydro_rotation.f90:707` AND `:722` verbatim (`kap_sum`
        // accumulated twice; `#181` under `#169`).
        kap_sum =
            spyres_math::f_add_mesa(kap_sum, spyres_math::f_mul_mesa(dm, kap));
        j_rot_sum = spyres_math::f_add_mesa(
            j_rot_sum,
            spyres_math::f_mul_mesa(dm, j_rot),
        );

        // `star/private/hydro_rotation.f90:710-722`: x86 arithmetic NaN -> `0xFFF8000000000000`.
        let omega_crit = spyres_math::f_sqrt_mesa(spyres_math::f_div_mesa(
            spyres_math::f_mul_mesa(
                spyres_math::f_mul_mesa(gamma_factor, cgrav),
                mmid,
            ),
            spyres_math::pow3(rmid),
        ));
        w_div_wc_sum = spyres_math::f_add_mesa(
            w_div_wc_sum,
            spyres_math::f_mul_mesa(
                dm,
                spyres_math::f_div_mesa(omega, omega_crit).abs(),
            ),
        );
        let v_rot = spyres_math::f_mul_mesa(omega, rmid);
        let v_crit = spyres_math::f_mul_mesa(omega_crit, rmid);
        omega_sum = spyres_math::f_add_mesa(
            omega_sum,
            spyres_math::f_mul_mesa(dm, omega),
        );
        omega_crit_sum = spyres_math::f_add_mesa(
            omega_crit_sum,
            spyres_math::f_mul_mesa(dm, omega_crit),
        );
        v_rot_sum = spyres_math::f_add_mesa(
            v_rot_sum,
            spyres_math::f_mul_mesa(dm, v_rot),
        );
        v_crit_sum = spyres_math::f_add_mesa(
            v_crit_sum,
            spyres_math::f_mul_mesa(dm, v_crit),
        );
        v_div_vc_sum = spyres_math::f_add_mesa(
            v_div_vc_sum,
            spyres_math::f_mul_mesa(
                dm,
                spyres_math::f_div_mesa(v_rot, v_crit).abs(),
            ),
        );
        // `star/private/hydro_rotation.f90:720-722`: left-folded log/kap sums (`0xFFF8000000000000`).
        log_t_sum = spyres_math::f_add_mesa(
            log_t_sum,
            spyres_math::f_div_mesa(
                spyres_math::f_mul_mesa(dm, model.ln_t[k]),
                LN10,
            ),
        );
        log_rho_sum = spyres_math::f_add_mesa(
            log_rho_sum,
            spyres_math::f_div_mesa(
                spyres_math::f_mul_mesa(dm, model.lnd[k]),
                LN10,
            ),
        );
        kap_sum =
            spyres_math::f_add_mesa(kap_sum, spyres_math::f_mul_mesa(dm, kap));
        tau += dtau;
        if tau >= tau_max {
            break;
        }
    }
    // `star/private/hydro_rotation.f90:728-737`: x86 arithmetic NaN -> `0xFFF8000000000000`.
    SurfAvgRotationInfo {
        omega: spyres_math::f_div_mesa(omega_sum, dmsum),
        omega_crit: spyres_math::f_div_mesa(omega_crit_sum, dmsum),
        w_div_w_crit: spyres_math::f_div_mesa(w_div_wc_sum, dmsum),
        j_rot: spyres_math::f_div_mesa(j_rot_sum, dmsum),
        v_rot_cm_s: spyres_math::f_div_mesa(v_rot_sum, dmsum),
        v_crit_cm_s: spyres_math::f_div_mesa(v_crit_sum, dmsum),
        v_div_v_crit: spyres_math::f_div_mesa(v_div_vc_sum, dmsum),
        lrad_div_ledd,
        opacity: spyres_math::f_div_mesa(kap_sum, dmsum),
        log_t: spyres_math::f_div_mesa(log_t_sum, dmsum),
        log_rho: spyres_math::f_div_mesa(log_rho_sum, dmsum),
    }
}

/// Partial-cell mass weight for the surface optical-depth averaging window
/// (`star/private/hydro_rotation.f90:645-652, 693-699`).
#[inline]
fn partial_tau_dm(
    dm: f64,
    tau: f64,
    dtau: f64,
    tau_min: f64,
    tau_max: f64,
) -> f64 {
    if tau < tau_max {
        if tau < tau_min {
            dm * (tau + dtau - tau_min) / dtau
        } else if tau + dtau > tau_max {
            dm * (tau_max - tau) / dtau
        } else {
            dm
        }
    } else {
        dm
    }
}

/// Evaluates asteroseismic summary scalars `(acoustic_radius_s, delta_nu_uhz, nu_max_uhz, delta_pg_s)`
/// matching `report.f90:329-364` and `get_delta_Pg_bildsten2012` (`star_utils.f90:959-1021`).
#[must_use]
pub fn eval_astero_report_scalars(
    model: &StarModel,
    phot: &PhotosphereInfo,
) -> (f64, f64, f64, f64) {
    let nz = model.nz;
    if nz == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let dr_div_cs: Vec<f64> = (0..nz)
        .map(|k| {
            let dr = if k + 1 == nz {
                model.r[k] - model.r_center
            } else {
                model.r[k] - model.r[k + 1]
            };
            dr / model.csound[k].max(1.0e-99)
        })
        .collect();
    let r_phot_cm = phot.r_rsun * R_SUN;
    let mut acoustic_r = 0.0;
    if r_phot_cm >= model.r[0] {
        acoustic_r = dr_div_cs.iter().sum::<f64>()
            + (r_phot_cm - model.r[0]) / model.csound[0].max(1.0e-99);
    } else {
        for k in 1..nz {
            if r_phot_cm > model.r[k] {
                acoustic_r = dr_div_cs[k..nz].iter().sum::<f64>()
                    + (r_phot_cm - model.r[k])
                        / model.csound[k - 1].max(1.0e-99);
                break;
            }
        }
    }
    let star_mass = model.mstar / M_SUN;
    let o = &model.controls.output;
    let teff_phot = phot.black_body_t;
    let delta_nu = if !o.get_delta_nu_from_scaled_solar {
        if acoustic_r > 0.0 {
            1.0e6 / (2.0 * acoustic_r)
        } else {
            0.0
        }
    } else if phot.l_lsun > 0.0 && o.astero_teff_sun > 0.0 {
        o.delta_nu_sun
            * star_mass.max(0.0).sqrt()
            * spyres_math::pow3(teff_phot / o.astero_teff_sun)
            / spyres_math::pow(phot.l_lsun, 0.75)
    } else {
        0.0
    };
    let nu_max = if phot.r_rsun > 0.0 && o.astero_teff_sun > 0.0 {
        o.nu_max_sun * star_mass
            / (phot.r_rsun
                * phot.r_rsun
                * (teff_phot.max(0.0) / o.astero_teff_sun).sqrt().max(1.0e-99))
    } else {
        0.0
    };

    let nu_for_delta_pg = if model.controls.output.delta_pg_mode_freq > 0.0 {
        model.controls.output.delta_pg_mode_freq
    } else {
        nu_max
    };
    let delta_pg = if model.controls.output.delta_pg_traditional {
        get_delta_pg_traditional(model)
    } else {
        get_delta_pg_bildsten2012(model, nu_for_delta_pg)
    };
    (acoustic_r, delta_nu, nu_max, delta_pg)
}

/// Evaluates the traditional asymptotic g-mode period spacing `delta_Pg`
/// ($\Pi_0 = \sqrt{2}\pi^2 / \int_{N^2>0} (N / r)\,\mathrm{d}r$, seconds) from
/// `brunt_n2` (`star/private/star_utils.f90:919-957`).
#[must_use]
pub fn get_delta_pg_traditional(model: &StarModel) -> f64 {
    let nz = model.nz;
    if !model.controls.calculate_brunt_n2 || nz < 2 {
        return 0.0;
    }
    let mut integral = 0.0;
    for k in 1..nz {
        let n2 = model.brunt_n2[k];
        let r = model.r[k];
        let dr = model.rmid[k - 1] - model.rmid[k];
        if n2 > 0.0 {
            integral += n2.sqrt() * dr / r;
        }
    }
    if integral == 0.0 {
        return 0.0;
    }
    let dp = 2.0_f64.sqrt() * PI * PI / integral;
    if dp.is_finite() {
        dp
    } else {
        0.0
    }
}

/// Evaluates Bildsten (2012) asymptotic g-mode period spacing `delta_Pg`
/// (seconds) at dipole mode frequency `nu_max_uhz` ($\mu\mathrm{Hz}$)
/// (`star/private/star_utils.f90:960-1021`).
#[must_use]
pub fn get_delta_pg_bildsten2012(model: &StarModel, nu_max_uhz: f64) -> f64 {
    let nz = model.nz;
    if !model.controls.calculate_brunt_n2 || nz < 2 {
        return 0.0;
    }
    let omega2 = spyres_math::pow2(2.0 * PI * nu_max_uhz / 1.0e6);
    let l2 = 2.0_f64;
    let mut integral = 0.0;
    let mut i_integral = 0.0;
    for k in 1..nz {
        let n2 = model.brunt_n2[k];
        let r = model.r[k];
        let cs_f = csound_face_at(model, k);
        let cs2 = cs_f * cs_f;
        let sl2 = l2 * cs2 / (r * r);
        let dr = model.rmid[k - 1] - model.rmid[k];
        if omega2 >= sl2 {
            continue;
        }
        if n2 > omega2 {
            integral += n2.sqrt() * dr / r;
        } else {
            if integral == 0.0 {
                continue;
            }
            let kr2 = (1.0 - n2 / omega2) * (1.0 - sl2 / omega2) * omega2 / cs2;
            i_integral += (-kr2).sqrt() * dr;
            if i_integral > 0.5 {
                break;
            }
        }
    }
    if integral == 0.0 {
        return 0.0;
    }
    let dp = 2.0_f64.sqrt() * PI * PI / integral;
    if dp.is_finite() {
        dp
    } else {
        0.0
    }
}

/// Tabulated `omega / omega_Kep` grid (`star/private/gravity_darkening.f90:43-149`,
/// `data/star_data/gravity_darkening_coefficients.data`, SHA-256
/// `6c051e3f1eec1c871680a9df53b16ab7b5c40f1158432ae26b89bada255b08d5`).
const GD_OMEGA_GRID: [f64; 21] = [
    0.00000000, 0.05000000, 0.10000000, 0.15000000, 0.20000000, 0.25000000,
    0.30000000, 0.35000000, 0.40000000, 0.45000000, 0.50000000, 0.55000000,
    0.60000000, 0.65000000, 0.70000000, 0.75000000, 0.80000000, 0.85000000,
    0.90000000, 0.95000000, 1.00000000,
];

/// Tabulated inclination grid in radians (`star/private/gravity_darkening.f90:43-149`,
/// `data/star_data/gravity_darkening_coefficients.data`, SHA-256
/// `6c051e3f1eec1c871680a9df53b16ab7b5c40f1158432ae26b89bada255b08d5`).
const GD_INCLINATION_GRID: [f64; 21] = [
    0.00000000, 0.07853982, 0.15707963, 0.23561945, 0.31415927, 0.39269908,
    0.47123890, 0.54977871, 0.62831853, 0.70685835, 0.78539816, 0.86393798,
    0.94247780, 1.02101761, 1.09955743, 1.17809725, 1.25663706, 1.33517688,
    1.41371669, 1.49225651, 1.57079633,
];

/// Row-major `C_T(omega, inclination)` table (`21 x 21`,
/// `star/private/gravity_darkening.f90:43-149`,
/// `data/star_data/gravity_darkening_coefficients.data`, SHA-256
/// `6c051e3f1eec1c871680a9df53b16ab7b5c40f1158432ae26b89bada255b08d5`).
const GD_C_T_VALUES: [f64; 441] = [
    1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000,
    1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000,
    1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000,
    1.00000000, 1.00000000, 1.00000000, 1.00020914, 1.00020722, 1.00020150,
    1.00019213, 1.00017933, 1.00016341, 1.00014477, 1.00012386, 1.00010119,
    1.00007733, 1.00005284, 1.00002834, 1.00000443, 0.99998170, 0.99996070,
    0.99994196, 0.99992593, 0.99991302, 0.99990354, 0.99989772, 0.99989571,
    1.00083385, 1.00082623, 1.00080356, 1.00076637, 1.00071556, 1.00065234,
    1.00057823, 1.00049501, 1.00040470, 1.00030950, 1.00021172, 1.00011376,
    1.00001804, 0.99992692, 0.99984268, 0.99976741, 0.99970299, 0.99965105,
    0.99961289, 0.99958948, 0.99958139, 1.00186576, 1.00184887, 1.00179859,
    1.00171607, 1.00160321, 1.00146262, 1.00129757, 1.00111194, 1.00091012,
    1.00069695, 1.00047757, 1.00025736, 1.00004174, 0.99983611, 0.99964564,
    0.99947519, 0.99932911, 0.99921119, 0.99912448, 0.99907124, 0.99905284,
    1.00329018, 1.00326077, 1.00317320, 1.00302937, 1.00283238, 1.00258658,
    1.00229744, 1.00197148, 1.00161620, 1.00123992, 1.00085162, 1.00046074,
    1.00007696, 0.99970999, 0.99936925, 0.99906364, 0.99880124, 0.99858907,
    0.99843287, 0.99833687, 0.99830371, 1.00508493, 1.00504023, 1.00490706,
    1.00468806, 1.00438764, 1.00401195, 1.00356884, 1.00306784, 1.00252000,
    1.00193776, 1.00133478, 1.00072563, 1.00012548, 0.99954969, 0.99901342,
    0.99853108, 0.99811595, 0.99777962, 0.99753164, 0.99737910, 0.99732638,
    1.00721889, 1.00715672, 1.00697138, 1.00666613, 1.00624652, 1.00572036,
    1.00509779, 1.00439130, 1.00361568, 1.00278790, 1.00192694, 1.00105342,
    1.00018920, 0.99935677, 0.99857861, 0.99787643, 0.99727037, 0.99677822,
    0.99641471, 0.99619084, 0.99611344, 1.00965018, 1.00956909, 1.00932709,
    1.00892786, 1.00837767, 1.00768557, 1.00686351, 1.00592658, 1.00489311,
    1.00378468, 1.00262599, 1.00144449, 1.00026990, 0.99913334, 0.99806643,
    0.99710011, 0.99626339, 0.99558218, 0.99507802, 0.99476713, 0.99465960,
    1.01232416, 1.01222350, 1.01192282, 1.01142579, 1.01073882, 1.00987139,
    1.00883646, 1.00765095, 1.00633613, 1.00491786, 1.00342668, 1.00189748,
    1.00036888, 0.99888222, 0.99748018, 0.99620513, 0.99509725, 0.99419273,
    0.99352188, 0.99310764, 0.99296428, 1.01517127, 1.01505135, 1.01469273,
    1.01409853, 1.01327449, 1.01222945, 1.01097618, 1.00953220, 1.00792068,
    1.00617105, 1.00431942, 1.00240844, 1.00048664, 0.99860713, 0.99682571,
    0.99519856, 0.99377956, 0.99261759, 0.99175390, 0.99121980, 0.99103487,
    1.01810491, 1.01796706, 1.01755423, 1.01686844, 1.01591369, 1.01469687,
    1.01322896, 1.01152646, 1.00961286, 1.00751998, 1.00528886, 1.00296997,
    1.00062255, 0.99831302, 0.99611243, 0.99409325, 0.99232572, 0.99087401,
    0.98979254, 0.98912278, 0.98889074, 1.02101938, 1.02086599, 1.02040596,
    1.01963947, 1.01856768, 1.01719397, 1.01552564, 1.01357605, 1.01136696,
    1.00893086, 1.00631263, 1.00357032, 1.00077455, 0.99800649, 0.99535454,
    0.99290997, 0.99076197, 0.98899251, 0.98767143, 0.98685210, 0.98656805,
    1.02378793, 1.02362253, 1.02312567, 1.02229502, 1.02112776, 1.01962207,
    1.01777938, 1.01560737, 1.01312352, 1.01035868, 1.00736004, 1.00419266,
    1.00093904, 0.99769648, 0.99457268, 0.99167997, 0.98912882, 0.98702124,
    0.98544440, 0.98446508, 0.98412530, 1.02626085, 1.02608811, 1.02556825,
    1.02469586, 1.02346308, 1.02186122, 1.01988350, 1.01752898, 1.01480765,
    1.01174583, 1.00839100, 1.00481448, 1.00111100, 0.99739525, 0.99379588,
    0.99044804, 0.98748519, 0.98503092, 0.98319107, 0.98204689, 0.98164957,
    1.02826333, 1.02808905, 1.02756346, 1.02667776, 1.02541824, 1.02376787,
    1.02170926, 1.01922956, 1.01632734, 1.01302079, 1.00935523, 1.00540732,
    1.00128450, 0.99711989, 0.99306419, 0.98927622, 0.98591309, 0.98312041,
    0.98102309, 0.97971715, 0.97926323, 1.02959218, 1.02942323, 1.02891260,
    1.02804807, 1.02680983, 1.02517150, 1.02310289, 1.02057549, 1.01757173,
    1.01409705, 1.01019169, 1.00593703, 1.00145389, 0.99689462, 0.99243214,
    0.98824841, 0.98452316, 0.98142298, 0.97909093, 0.97763713, 0.97713122,
    1.03000953, 1.02985383, 1.02938212, 1.02857937, 1.02742017, 1.02586874,
    1.02388039, 1.02140697, 1.01840850, 1.01487160, 1.01082821, 1.00636452,
    1.00161603, 0.99675457, 0.99197385, 0.98747642, 0.98346158, 0.98011388,
    0.97759192, 0.97601796, 0.97546943, 1.02922841, 1.02909487, 1.02868929,
    1.02799514, 1.02698334, 1.02561018, 1.02381625, 1.02152940, 1.01867846,
    1.01522206, 1.01118064, 1.00664736, 1.00177443, 0.99675209, 0.99179115,
    0.98710952, 0.98292055, 0.97942145, 0.97678182, 0.97513256, 0.97455669,
    1.02687509, 1.02677360, 1.02646470, 1.02593281, 1.02514898, 1.02406631,
    1.02261370, 1.02069126, 1.01818140, 1.01499834, 1.01114961, 1.00674212,
    1.00194702, 0.99696925, 0.99202969, 0.98735347, 0.98315961, 0.97965024,
    0.97699917, 0.97534069, 0.97476005, 1.02236518, 1.02230694, 1.02212957,
    1.02182227, 1.02136343, 1.02071413, 1.01980521, 1.01851101, 1.01662985,
    1.01399216, 1.01060538, 1.00660609, 1.00218383, 0.99754962, 0.99292340,
    0.98852593, 0.98457052, 0.98125345, 0.97874334, 0.97717045, 0.97661749,
    1.01397932, 1.01397930, 1.01397929, 1.01397927, 1.01397926, 1.01397924,
    1.01397923, 1.01394991, 1.01327918, 1.01166668, 1.00923544, 1.00616622,
    1.00265406, 0.99889900, 0.99510226, 0.99146221, 0.98816850, 0.98539452,
    0.98328850, 0.98196465, 0.98149538,
];

/// Row-major `C_L(omega, inclination)` table (`21 x 21`,
/// `star/private/gravity_darkening.f90:43-149`,
/// `data/star_data/gravity_darkening_coefficients.data`, SHA-256
/// `6c051e3f1eec1c871680a9df53b16ab7b5c40f1158432ae26b89bada255b08d5`).
const GD_C_L_VALUES: [f64; 441] = [
    1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000,
    1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000,
    1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000,
    1.00000000, 1.00000000, 1.00000000, 1.00166901, 1.00165436, 1.00160856,
    1.00153348, 1.00143099, 1.00130355, 1.00115439, 1.00098708, 1.00080581,
    1.00061500, 1.00041938, 1.00022369, 1.00003283, 0.99985145, 0.99968403,
    0.99953465, 0.99940703, 0.99930427, 0.99922891, 0.99918280, 0.99916725,
    1.00668483, 1.00662393, 1.00644061, 1.00614003, 1.00572963, 1.00521952,
    1.00462220, 1.00395240, 1.00322658, 1.00246258, 1.00167924, 1.00089578,
    1.00013152, 0.99940521, 0.99873478, 0.99813667, 0.99762562, 0.99721419,
    0.99691249, 0.99672792, 0.99666519, 1.01505267, 1.01491465, 1.01450191,
    1.01382528, 1.01290138, 1.01175292, 1.01040812, 1.00890003, 1.00726575,
    1.00554551, 1.00378158, 1.00201741, 1.00029636, 0.99866085, 0.99715108,
    0.99580421, 0.99465338, 0.99372688, 0.99304749, 0.99263187, 0.99249041,
    1.02678098, 1.02653499, 1.02580086, 1.02459732, 1.02295391, 1.02091095,
    1.01851860, 1.01583563, 1.01292802, 1.00986729, 1.00672873, 1.00358969,
    1.00052738, 0.99761724, 0.99493093, 0.99253453, 0.99048698, 0.98883862,
    0.98762992, 0.98689054, 0.98663875, 1.04187405, 1.04148914, 1.04034172,
    1.03846048, 1.03589151, 1.03269765, 1.02895727, 1.02476215, 1.02021544,
    1.01542903, 1.01052087, 1.00561190, 1.00082314, 0.99627263, 0.99207241,
    0.98832584, 0.98512500, 0.98254841, 0.98065924, 0.97950365, 0.97911004,
    1.06032426, 1.05976972, 1.05811740, 1.05540823, 1.05170819, 1.04710758,
    1.04171896, 1.03567454, 1.02912294, 1.02222562, 1.01515283, 1.00807925,
    1.00117963, 0.99462424, 0.98857460, 0.98317946, 0.97857112, 0.97486226,
    0.97214331, 0.97048035, 0.96991386, 1.08210183, 1.08134720, 1.07909952,
    1.07541370, 1.07037893, 1.06411757, 1.05678237, 1.04855314, 1.03963238,
    1.03024051, 1.02061006, 1.01097982, 1.00158842, 0.99266812, 0.98443885,
    0.97710258, 0.97083847, 0.96579871, 0.96210509, 0.95984645, 0.95907702,
    1.10714220, 1.10615786, 1.10322624, 1.09841806, 1.09184868, 1.08367665,
    1.07410063, 1.06335511, 1.05170506, 1.03943943, 1.02686356, 1.01429098,
    1.00203474, 0.99039895, 0.97967050, 0.97011190, 0.96195500, 0.95539584,
    0.95059073, 0.94765329, 0.94665267, 1.13533093, 1.13408832, 1.13038756,
    1.12431653, 1.11601907, 1.10569366, 1.09359010, 1.08000450, 1.06527290,
    1.04976292, 1.03386371, 1.01797498, 1.00249516, 0.98780980, 0.97428101,
    0.96223807, 0.95196994, 0.94371945, 0.93767907, 0.93398808, 0.93273090,
    1.16648638, 1.16495873, 1.16040883, 1.15294242, 1.14273354, 1.13002346,
    1.11511768, 1.09838063, 1.08022823, 1.06111747, 1.04153341, 1.02197418,
    1.00293492, 0.98489230, 0.96829076, 0.95353099, 0.94096147, 0.93087248,
    0.92349240, 0.91898538, 0.91745054, 1.20034074, 1.19850383, 1.19303220,
    1.18404950, 1.17176059, 1.15645136, 1.13848663, 1.11830531, 1.09641230,
    1.07336580, 1.04976015, 1.02620538, 1.00330541, 0.98163707, 0.96173254,
    0.94406610, 0.92904520, 0.91700536, 0.90820792, 0.90283935, 0.90101155,
    1.23651993, 1.23435305, 1.22789727, 1.21729337, 1.20277635, 1.18467693,
    1.16342150, 1.13952907, 1.11360301, 1.08631597, 1.05838716, 1.03055402,
    1.00354157, 0.97803466, 0.95465604, 0.93395179, 0.91638379, 0.90232692,
    0.89206969, 0.88581600, 0.88368746, 1.27452333, 1.27201044, 1.26452150,
    1.25221273, 1.23534681, 1.21429739, 1.18955289, 1.16171687, 1.13150148,
    1.09970957, 1.06720415, 1.03486784, 1.00355968, 0.97407776, 0.94713348,
    0.92333775, 0.90319707, 0.88711561, 0.87540002, 0.86826482, 0.86583705,
    1.31370368, 1.31083451, 1.30228065, 1.28821060, 1.26891011, 1.24479116,
    1.21640180, 1.18443329, 1.14971780, 1.11320837, 1.07593622, 1.03895054,
    1.00325621, 0.96976484, 0.93926727, 0.91242480, 0.88977286, 0.87173034,
    0.85861029, 0.85062926, 0.84791462, 1.35324650, 1.35001810, 1.34038896,
    1.32453523, 1.30275856, 1.27550091, 1.24336344, 1.20712577, 1.16775367,
    1.12637782, 1.08423111, 1.04255510, 1.00250844, 0.96510683, 0.93120026,
    0.90147681, 0.87647876, 0.85662162, 0.84221102, 0.83345618, 0.83047929,
    1.39214431, 1.38856261, 1.37787396, 1.36025593, 1.33601586, 1.30561198,
    1.26968578, 1.22910180, 1.18497717, 1.13866233, 1.09164136, 1.04537724,
    1.00117899, 0.96013904, 0.92313101, 0.89083631, 0.86377693, 0.84234475,
    0.82682384, 0.81740685, 0.81420568, 1.42914908, 1.42523074, 1.41353023,
    1.39421881, 1.36759507, 1.33411264, 1.29442989, 1.24948519, 1.20057364,
    1.14933962, 1.09759577, 1.04704988, 0.99912794, 0.95494298, 0.91533906,
    0.88094986, 0.85224823, 0.82958280, 0.81320348, 0.80327851, 0.79990523,
    1.46264409, 1.45841937, 1.44579500, 1.42492643, 1.39608445, 1.35968639,
    1.31636486, 1.26710235, 1.21342180, 1.15741691, 1.10134722, 1.04714036,
    0.99624102, 0.94968964, 0.90823529, 0.87242241, 0.84264926, 0.81920590,
    0.80229882, 0.79206643, 0.78858875, 1.49016476, 1.48568343, 1.47228141,
    1.45008692, 1.41931816, 1.38030909, 1.33358385, 1.28008026, 1.22168197,
    1.16134388, 1.10185570, 1.04515005, 0.99249604, 0.94474900, 0.90250435,
    0.86618730, 0.83610589, 0.81248356, 0.79547899, 0.78519857, 0.78170389,
    1.50404837, 1.49941196, 1.48553117, 1.46249159, 1.43043526, 1.38955982,
    1.34011728, 1.28249582, 1.22006730, 1.15743945, 1.09705843, 1.04036511,
    0.98827414, 0.94139579, 0.90015278, 0.86484606, 0.83569343, 0.81285286,
    0.79643664, 0.78652019, 0.78314733,
];

struct GravityDarkeningSplines {
    c_t: Vec<[f64; 4]>,
    c_l: Vec<[f64; 4]>,
    ilinx: bool,
    iliny: bool,
}

static GD_SPLINES: OnceLock<GravityDarkeningSplines> = OnceLock::new();

fn gravity_darkening_splines() -> &'static GravityDarkeningSplines {
    GD_SPLINES.get_or_init(|| {
        let (c_t, ilinx, iliny) = interp_mkbicub_db(
            &GD_OMEGA_GRID,
            &GD_INCLINATION_GRID,
            &GD_C_T_VALUES,
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
        )
        .expect(
            "gravity darkening C_T bicubic spline construction must succeed",
        );
        let (c_l, _, _) = interp_mkbicub_db(
            &GD_OMEGA_GRID,
            &GD_INCLINATION_GRID,
            &GD_C_L_VALUES,
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
        )
        .expect(
            "gravity darkening C_L bicubic spline construction must succeed",
        );
        GravityDarkeningSplines {
            c_t,
            c_l,
            ilinx,
            iliny,
        }
    })
}

fn eval_gd_coeff(omega: f64, inclination: f64, coeffs: &[[f64; 4]]) -> f64 {
    let splines = gravity_darkening_splines();
    let safe_omega = spyres_autodiff::f_min_mesa(
        spyres_autodiff::f_max_mesa(omega, 0.0),
        1.0,
    );
    let safe_incl = spyres_autodiff::f_min_mesa(
        spyres_autodiff::f_max_mesa(inclination, 0.0),
        0.5 * PI,
    );
    interp_evbicub_db(
        safe_omega,
        safe_incl,
        &GD_OMEGA_GRID,
        &GD_INCLINATION_GRID,
        splines.ilinx,
        splines.iliny,
        coeffs,
    )
    .map_or(1.0, |ev| ev.f)
}

/// Returns the embedded upstream `gravity_darkening_coefficients.data` grids and
/// `(C_T, C_L)` tables (`star/private/gravity_darkening.f90:43-149`).
#[must_use]
pub const fn gravity_darkening_table() -> (
    &'static [f64; 21],
    &'static [f64; 21],
    &'static [f64; 441],
    &'static [f64; 441],
) {
    (
        &GD_OMEGA_GRID,
        &GD_INCLINATION_GRID,
        &GD_C_T_VALUES,
        &GD_C_L_VALUES,
    )
}

/// Evaluates the gravity-darkening effective temperature scaling coefficient
/// `gravity_darkening_Teff_coeff(omega, inclination)`
/// (`star/private/gravity_darkening.f90:136-140`).
#[must_use]
pub fn gravity_darkening_teff_coeff(omega: f64, inclination: f64) -> f64 {
    eval_gd_coeff(omega, inclination, &gravity_darkening_splines().c_t)
}

/// Evaluates the gravity-darkening luminosity scaling coefficient
/// `gravity_darkening_L_coeff(omega, inclination)`
/// (`star/private/gravity_darkening.f90:143-147`).
#[must_use]
pub fn gravity_darkening_l_coeff(omega: f64, inclination: f64) -> f64 {
    eval_gd_coeff(omega, inclination, &gravity_darkening_splines().c_l)
}

/// Evaluates surface Keplerian rotation ratio
/// $\Omega_0 \sqrt{r_{\mathrm{eq},0}^3 / (G_0 M_0)}$ used by gravity-darkening
/// history columns (`star/private/history.f90:2903`).
#[must_use]
pub fn eval_surface_w_div_w_kep(model: &StarModel) -> f64 {
    if !model.controls.rotation_flag
        || model.nz == 0
        || model.cgrav[0] <= 0.0
        || model.m[0] <= 0.0
    {
        return 0.0;
    }
    let (r_eq, _) = equatorial_and_polar_r_cm(model, 0);
    let r_eq3 = spyres_math::pow3(r_eq);
    model.omega[0] * (r_eq3 / (model.cgrav[0] * model.m[0])).max(0.0).sqrt()
}
