// SPDX-License-Identifier: GPL-3.0-or-later
//! Supplemental profile specification, column, and integral helpers from
//! `star/private/profile_getval.f90` and `star/private/profile.f90`.
//!
//! Verbatim Wave 1 (`star__io`) ports from `star/private/profile_getval.f90`,
//! `star/private/star_utils.f90`, `star/private/auto_diff_support.f90`, and
//! `star/private/profile.f90`:
//! - [`do1_profile_spec`] (`star/private/profile_getval.f90:65-216`)
//! - [`get_profile_id`] (`star/private/profile_getval.f90:219-246`)
//! - [`get_profile_val`] (`star/private/profile_getval.f90:249-260`)
//! - [`do1_rate`] (`do1_profile_spec::do1_rate`, `profile_getval.f90:197-213`)
//! - [`get_l_vel`] (`getval_for_profile::get_L_vel`,
//!   `profile_getval.f90:2261-2272`)
//! - [`get_k_r_integral`] (`getval_for_profile::get_k_r_integral`,
//!   `profile_getval.f90:2275-2356`)
//! - [`get_brunt_n_div_r_integral`]
//!   (`getval_for_profile::get_brunt_N_div_r_integral`,
//!   `profile_getval.f90:2359-2376`)
//! - [`get_dlogx_dlogp`] (`getval_for_profile::get_dlogX_dlogP`,
//!   `profile_getval.f90:2379-2399`)
//! - [`get_dlog_eps_dlogp`] (`getval_for_profile::get_dlog_eps_dlogP`,
//!   `profile_getval.f90:2402-2419`)
//! - [`do_get_num_standard_profile_columns`] (`profile.f90:297-321`)
//! - [`do_get_data_for_profile_columns`] (`profile.f90:324-336`)

use spyres_chem::{category_name, NuclideCatalog, NUM_CATEGORIES};
use spyres_const::{CLIGHT, CRAD, FOUR_PI, LN10, ONE_THIRD, PI};
use spyres_ionization::eval_typical_charge;
use spyres_net::types::NetGeneralInfo;

use crate::controls::StarError;
use crate::io::history::MesaCellValue;
use crate::io::profile::columns::{
    do1_profile_spec_text, NuclideProfileProp, ProfileColumnSpec,
    RateProfileKind,
};
use crate::io::profile::eval::{
    eval_profile_scalar, ProfileEvalExtras, ProfilePrefixCache,
};
use crate::io::report::{
    csound_face_at, iso_slot_for_chem_id, safe_log10, StepReportContext,
};
use crate::io::star_profile_def::{
    do_get_profile_id, profile_column_names_init, PROFILE_COLUMNS,
};
use crate::pulse::gyre_data::interp_val_to_pt_slices;
use crate::state::model::StarModel;
use crate::state::star_ad::StarAdOrder1;

/// Profile column spec stride separating category/species/rate namespaces
/// (`idel`, `star/private/profile_getval.f90:39`).
pub const IDEL: usize = 10_000;
/// `add_abundances` directive ID (`profile_getval.f90:40`).
pub const ADD_ABUNDANCES: usize = IDEL;
/// `add_log_abundances` directive ID (`profile_getval.f90:41`).
pub const ADD_LOG_ABUNDANCES: usize = ADD_ABUNDANCES + 1;
/// Base offset for burning category columns (`profile_getval.f90:42`).
pub const CATEGORY_OFFSET: usize = ADD_LOG_ABUNDANCES + 1;
/// Base offset for linear isotope mass-fraction columns (`profile_getval.f90:43`).
pub const ABUNDANCE_OFFSET: usize = CATEGORY_OFFSET + IDEL;
/// Base offset for $\log_{10} X_i$ columns (`profile_getval.f90:44`).
pub const LOG_ABUNDANCE_OFFSET: usize = ABUNDANCE_OFFSET + IDEL;
/// Base offset for $\dot{X}_i$ columns (`profile_getval.f90:45`).
pub const XADOT_OFFSET: usize = LOG_ABUNDANCE_OFFSET + IDEL;
/// Base offset for previous-step $X_i$ columns (`profile_getval.f90:46`).
pub const XAPREV_OFFSET: usize = XADOT_OFFSET + IDEL;
/// Base offset for ionization columns (`profile_getval.f90:47`).
pub const IONIZATION_OFFSET: usize = XAPREV_OFFSET + IDEL;
/// Base offset for typical charge columns (`profile_getval.f90:48`).
pub const TYPICAL_CHARGE_OFFSET: usize = IONIZATION_OFFSET + IDEL;
/// Base offset for electron-degeneracy / drift velocity columns (`profile_getval.f90:49`).
pub const EDV_OFFSET: usize = TYPICAL_CHARGE_OFFSET + IDEL;
/// Base offset for extra diffusion factor columns (`profile_getval.f90:50`).
pub const EXTRA_DIFFUSION_FACTOR_OFFSET: usize = EDV_OFFSET + IDEL;
/// Base offset for radiative levitation velocity columns (`profile_getval.f90:51`).
pub const V_RAD_OFFSET: usize = EXTRA_DIFFUSION_FACTOR_OFFSET + IDEL;
/// Base offset for $\log_{10} g_{\mathrm{rad},i}$ columns (`profile_getval.f90:52`).
pub const LOG_G_RAD_OFFSET: usize = V_RAD_OFFSET + IDEL;
/// Base offset for $\log_{10}$ concentration columns (`profile_getval.f90:53`).
pub const LOG_CONCENTRATION_OFFSET: usize = LOG_G_RAD_OFFSET + IDEL;
/// Base offset for diffusion $\Delta X_i$ columns (`profile_getval.f90:54`).
pub const DIFFUSION_DX_OFFSET: usize = LOG_CONCENTRATION_OFFSET + IDEL;
/// Base offset for diffusion coefficient $D_i$ columns (`profile_getval.f90:55`).
pub const DIFFUSION_D_OFFSET: usize = DIFFUSION_DX_OFFSET + IDEL;
/// Base offset for unscreened reaction rate columns (`profile_getval.f90:56`).
pub const RAW_RATE_OFFSET: usize = DIFFUSION_D_OFFSET + IDEL;
/// Base offset for screened reaction rate columns (`profile_getval.f90:57`).
pub const SCREENED_RATE_OFFSET: usize = RAW_RATE_OFFSET + IDEL;
/// Base offset for reaction energy-rate columns (`profile_getval.f90:58`).
pub const EPS_NUC_RATE_OFFSET: usize = SCREENED_RATE_OFFSET + IDEL;
/// Base offset for reaction neutrino-loss columns (`profile_getval.f90:59`).
pub const EPS_NEU_RATE_OFFSET: usize = EPS_NUC_RATE_OFFSET + IDEL;
/// Base offset for extra user profile columns (`profile_getval.f90:60`).
pub const EXTRA_OFFSET: usize = EPS_NEU_RATE_OFFSET + IDEL;
/// Exclusive upper bound on profile column spec IDs (`profile_getval.f90:61`).
pub const MAX_PROFILE_OFFSET: usize = EXTRA_OFFSET + IDEL;

/// In-memory profile column table returned by
/// [`do_get_data_for_profile_columns`] (`star/private/profile.f90:324-336`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileColumnData {
    /// Ordered column header names (`names(num_profile_columns)`).
    pub names: Vec<String>,
    /// Column-major numerical data (`vals[col][row]`, length `n_rows` per column).
    pub vals: Vec<Vec<f64>>,
    /// True when the column values originate from an integer scalar (`is_int`).
    pub is_int: Vec<bool>,
    /// Number of radial output rows sampled across `0..model.nz`.
    pub n_rows: usize,
}

/// Resolves a reaction name into a profile rate specification `offset + id`
/// where `id` is the 1-based reaction index in `net`
/// (`do1_profile_spec::do1_rate`, `star/private/profile_getval.f90:197-213`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `rate_name` is not active in `net`
/// (`#169`, `#1327`).
pub fn do1_rate(
    net: &NetGeneralInfo,
    offset: usize,
    rate_name: &str,
) -> Result<usize, StarError> {
    match net.reaction_index_by_name(rate_name) {
        Some(id) if id > 0 => Ok(offset + id),
        _ => Err(StarError::InvalidInput(format!(
            "bad rate name: {} (star/private/profile_getval.f90:197-213)",
            rate_name.trim()
        ))),
    }
}

/// Estimates convective velocity scale `(L / (4*pi*r^2*rho_face))^(1/3)` at
/// 1-based zone `k_1based` in $\mathrm{cm\,s^{-1}}$
/// (`getval_for_profile::get_L_vel`, `star/private/profile_getval.f90:2261-2272`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k_1based` is out of `1..=model.nz`,
/// `model.nz < 2`, `rho`/`dq`/`lum`/`r` are shorter than `model.nz`, or face
/// density interpolation fails (`#169`, `#1327`).
pub fn get_l_vel(model: &StarModel, k_1based: usize) -> Result<f64, StarError> {
    let nz = model.nz;
    if nz < 2
        || k_1based < 1
        || k_1based > nz
        || model.rho.len() < nz
        || model.dq.len() < nz
        || model.lum.len() < nz
        || model.r.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "get_L_vel: invalid zone index or short arrays \
             (star/private/profile_getval.f90:2261-2272, #169, #1327)",
        )));
    }

    let j = if k_1based == 1 { 2 } else { k_1based };
    let rho_face =
        interp_val_to_pt_slices(&model.rho[..nz], j, nz, &model.dq[..nz])
            .map_err(|_| {
                StarError::InvalidInput(String::from(
                    "get_L_vel: interp_val_to_pt failed \
                     (star/private/profile_getval.f90:2270)",
                ))
            })?;

    let k_0 = k_1based - 1;
    let r = model.r[k_0];
    let l_pos = spyres_autodiff::f_max_mesa(1.0, model.lum[k_0]);
    Ok(spyres_math::pow(
        l_pos / (FOUR_PI * r * r * rho_face),
        ONE_THIRD,
    ))
}

/// Evaluates normalized radial evanescent-zone wavenumber integral
/// $\int_{r_{\mathrm{in}}}^{r_k} |k_r|\,\mathrm{d}r / \int_{r_{\mathrm{in}}}^{r_{\mathrm{out}}} |k_r|\,\mathrm{d}r$
/// at 1-based zone `k_in_1based` for spherical harmonic degree `el` and
/// $\nu = \nu_{\max}\cdot\mathrm{nu\_factor}$ (`nu_max` in $\mu\mathrm{Hz}$)
/// (`getval_for_profile::get_k_r_integral`,
/// `star/private/profile_getval.f90:2275-2356`).
///
/// Reproduces MESA `26.4.1`'s `kr2 = (1 - n2/omega2)*(1 - Sl2/omega2)/cs2`
/// expression verbatim (`profile_getval.f90:2343`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k_in_1based` is out of
/// `1..=model.nz`, structure arrays are shorter than `model.nz`, or the
/// normalized integral is non-finite (`profile_getval.f90:2351-2354`, `#169`).
pub fn get_k_r_integral(
    model: &StarModel,
    k_in_1based: usize,
    el: i32,
    nu_max: f64,
    nu_factor: f64,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if nz == 0
        || k_in_1based < 1
        || k_in_1based > nz
        || model.r.len() < nz
        || model.csound.len() < nz
        || model.brunt_n2.len() < nz
        || model.rmid.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "get_k_r_integral: invalid k_in or short structure arrays \
             (star/private/profile_getval.f90:2275-2355, #169)",
        )));
    }
    if k_in_1based == 1 {
        return Ok(1.0);
    }

    let l2 = f64::from(el) * f64::from(el + 1);
    let omega2 = spyres_math::pow2(1.0e-6 * 2.0 * PI * nu_max * nu_factor);

    let mut k1 = 0_usize;
    for k_1 in 2..=nz {
        let k_0 = k_1 - 1;
        let r2 = model.r[k_0] * model.r[k_0];
        let cs_f = csound_face_at(model, k_0);
        let cs2 = cs_f * cs_f;
        let sl2 = l2 * cs2 / r2;
        if sl2 <= omega2 {
            k1 = k_1;
            break;
        }
    }
    if k1 == 0 {
        return Ok(0.0);
    }

    let mut k_outer = 0_usize;
    for k_1 in (k1 + 1)..=nz {
        let k_0 = k_1 - 1;
        let r2 = model.r[k_0] * model.r[k_0];
        let cs_f = csound_face_at(model, k_0);
        let cs2 = cs_f * cs_f;
        let sl2 = l2 * cs2 / r2;
        if sl2 > omega2 {
            k_outer = k_1;
            break;
        }
    }
    if k_outer == 0 {
        return Ok(0.0);
    }
    if k_in_1based <= k_outer {
        return Ok(1.0);
    }

    let mut k_inner = 0_usize;
    for k_1 in (k_outer + 1)..=nz {
        let k_0 = k_1 - 1;
        if model.brunt_n2[k_0] >= omega2 {
            k_inner = k_1;
            break;
        }
    }
    if k_inner == 0 {
        return Ok(0.0);
    }
    if k_in_1based > k_inner {
        return Ok(1.0);
    }

    let mut integral = 0.0_f64;
    let mut integral_for_k = 0.0_f64;
    for k_1 in (k_outer..=k_inner).rev() {
        let k_0 = k_1 - 1;
        let r2 = model.r[k_0] * model.r[k_0];
        let cs_f = csound_face_at(model, k_0);
        let cs2 = cs_f * cs_f;
        let n2 = model.brunt_n2[k_0];
        let sl2 = l2 * cs2 / r2;
        let kr2 = (1.0 - n2 / omega2) * (1.0 - sl2 / omega2) / cs2;
        let dr = model.rmid[k_0 - 1] - model.rmid[k_0];
        if kr2 < 0.0 && omega2 < sl2 {
            integral += (-kr2).sqrt() * dr;
        }
        if k_1 == k_in_1based {
            integral_for_k = integral;
        }
    }
    if integral < 1.0e-99 {
        return Ok(0.0);
    }
    let res = integral_for_k / integral;
    if !res.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "get_k_r_integral: non-finite result at k_in={k_in_1based} \
             (star/private/profile_getval.f90:2351-2354)"
        )));
    }
    Ok(res)
}

/// Evaluates the normalized asymptotic g-mode buoyancy radius integral
/// $\int_{r_{\mathrm{c}}}^{r_k} (N/r)\,\mathrm{d}r / \int_{r_{\mathrm{c}}}^{R_*} (N/r)\,\mathrm{d}r$
/// at 1-based zone `k_in_1based`
/// (`getval_for_profile::get_brunt_N_div_r_integral`,
/// `star/private/profile_getval.f90:2359-2376`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k_in_1based` is out of
/// `1..=model.nz` or structure arrays are shorter than `model.nz` (`#169`).
pub fn get_brunt_n_div_r_integral(
    model: &StarModel,
    k_in_1based: usize,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if nz == 0
        || k_in_1based < 1
        || k_in_1based > nz
        || model.rmid.len() < nz
        || model.brunt_n2.len() < nz
        || model.r.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "get_brunt_N_div_r_integral: invalid k_in or short arrays \
             (star/private/profile_getval.f90:2359-2376, #169)",
        )));
    }
    if k_in_1based == 1 {
        return Ok(1.0);
    }

    let mut integral = 0.0_f64;
    let mut integral_for_k = 0.0_f64;
    for k_1 in (2..=nz).rev() {
        let k_0 = k_1 - 1;
        let dr = model.rmid[k_0 - 1] - model.rmid[k_0];
        if model.brunt_n2[k_0] > 0.0 {
            integral += model.brunt_n2[k_0].sqrt() * dr / model.r[k_0];
        }
        if k_1 == k_in_1based {
            integral_for_k = integral;
        }
    }
    if integral < 1.0e-99 {
        return Ok(0.0);
    }
    Ok(integral_for_k / integral)
}

/// Evaluates $\mathrm{d}\log_{10} X_j / \mathrm{d}\log_{10} P_{\mathrm{eos}}$
/// at 1-based zone `k_1based` for nuclide `chem_id` (`getval_for_profile::get_dlogX_dlogP`,
/// `star/private/profile_getval.f90:2379-2399`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k_1based` is out of `1..=model.nz`,
/// `model.nz < 2`, or `xa`/`ln_peos` are shorter than `model.nz` (`#169`, `#1327`).
pub fn get_dlogx_dlogp(
    model: &StarModel,
    chem_id: usize,
    k_1based: usize,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if nz < 2
        || k_1based < 1
        || k_1based > nz
        || model.ln_peos.len() < nz
        || model.xa.len() < nz * model.species
    {
        return Err(StarError::InvalidInput(String::from(
            "get_dlogX_dlogP: invalid k or short structure arrays \
             (star/private/profile_getval.f90:2379-2399, #169, #1327)",
        )));
    }

    let Some(i) = iso_slot_for_chem_id(model, chem_id) else {
        return Ok(0.0);
    };
    let ii_0 = if k_1based > 1 { k_1based - 1 } else { 1 };
    let x00 = model.cell_xa(ii_0)[i];
    let xm1 = model.cell_xa(ii_0 - 1)[i];
    if x00 < 1.0e-20 || xm1 < 1.0e-20 {
        return Ok(0.0);
    }
    let dlog_p = (model.ln_peos[ii_0] - model.ln_peos[ii_0 - 1]) / LN10;
    if dlog_p <= 0.0 {
        return Ok(0.0);
    }
    let dlog_x = spyres_math::log10(x00 / xm1);
    Ok(dlog_x / dlog_p)
}

/// Evaluates $\mathrm{d}\log_{10}\epsilon_{\mathrm{cat}} / \mathrm{d}\log_{10} P_{\mathrm{eos}}$
/// for 1-based reaction category `cat_1based` at 1-based zone `k_1based`
/// (`getval_for_profile::get_dlog_eps_dlogP`,
/// `star/private/profile_getval.f90:2402-2419`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `cat_1based` is outside
/// `1..=NUM_CATEGORIES`, `k_1based` is out of `1..=model.nz`, `model.nz < 2`,
/// or `eps_nuc_categories`/`ln_peos` are shorter than `model.nz` (`#169`, `#1327`).
pub fn get_dlog_eps_dlogp(
    model: &StarModel,
    cat_1based: usize,
    k_1based: usize,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if !(1..=NUM_CATEGORIES).contains(&cat_1based)
        || nz < 2
        || k_1based < 1
        || k_1based > nz
        || model.ln_peos.len() < nz
        || model.aux.eps_nuc_categories.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "get_dlog_eps_dlogP: invalid category/zone or short arrays \
             (star/private/profile_getval.f90:2402-2419, #169, #1327)",
        )));
    }

    let ii_0 = if k_1based > 1 { k_1based - 1 } else { 1 };
    let eps = model.aux.eps_nuc_categories[ii_0][cat_1based - 1];
    let epsm1 = model.aux.eps_nuc_categories[ii_0 - 1][cat_1based - 1];
    if eps < 1.0e-3 || epsm1 < 1.0e-3 {
        return Ok(0.0);
    }
    let dlog_p = (model.ln_peos[ii_0] - model.ln_peos[ii_0 - 1]) / LN10;
    if dlog_p <= 0.0 {
        return Ok(0.0);
    }
    let dlog_eps = spyres_math::log10(eps / epsm1);
    Ok(dlog_eps / dlog_p)
}

/// Counts the total number of expanded standard profile columns implied by
/// encoded integer spec IDs (`do_get_num_standard_profile_columns`,
/// `star/private/profile.f90:297-321`).
#[must_use]
pub fn do_get_num_standard_profile_columns(
    profile_column_spec: Option<&[usize]>,
    species: usize,
    num_reactions: usize,
) -> usize {
    let Some(specs) = profile_column_spec else {
        return 0;
    };
    let mut numcols = 0_usize;
    for &spec_id in specs {
        if spec_id == ADD_ABUNDANCES || spec_id == ADD_LOG_ABUNDANCES {
            numcols += species;
        } else if spec_id == RAW_RATE_OFFSET
            || spec_id == SCREENED_RATE_OFFSET
            || spec_id == EPS_NUC_RATE_OFFSET
            || spec_id == EPS_NEU_RATE_OFFSET
        {
            numcols += num_reactions;
        } else {
            numcols += 1;
        }
    }
    numcols
}

/// Evaluates profile column headers, column-major data arrays, and integer
/// flags without writing to disk (`do_get_data_for_profile_columns`,
/// `star/private/profile.f90:324-336` and `do_profile_info(..., write_flag =
/// .false., ...)` at `profile.f90:607-659`).
///
/// # Errors
/// Returns [`StarError`] if `model.nz == 0`, [`StepReportContext::compute_checked`]
/// rejects the model state.
pub fn do_get_data_for_profile_columns(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    extra_cols: &[(&str, &[f64])],
) -> Result<ProfileColumnData, StarError> {
    do_get_data_for_profile_columns_with_extras(
        model,
        specs,
        extra_cols,
        &ProfileEvalExtras::default(),
    )
}

/// Expanded header names and integer-flag metadata for [`ProfileColumnSpec`] items
/// (`do_profile_info::do_col` pass 2, `star/private/profile.f90:814-883`).
pub(crate) struct ExpandedProfileLayout {
    pub(crate) names: Vec<String>,
    pub(crate) is_int: Vec<bool>,
    pub(crate) spec_slots: Vec<Option<usize>>,
}

/// Expands header names, integer-column flags, and pre-resolved nuclide slots for
/// `specs` (`do_profile_info::do_col` pass 2, `star/private/profile.f90:814-883`).
pub(crate) fn build_expanded_profile_layout(
    model: &StarModel,
    ctx: &StepReportContext,
    prefixes: &ProfilePrefixCache,
    specs: &[ProfileColumnSpec],
    extras: &ProfileEvalExtras<'_>,
) -> Result<ExpandedProfileLayout, StarError> {
    let mut names = Vec::new();
    let mut is_int = Vec::new();
    let mut spec_slots = Vec::with_capacity(specs.len());
    for sp in specs {
        match sp {
            ProfileColumnSpec::Scalar(name) => {
                names.push((*name).to_owned());
                let sample =
                    eval_profile_scalar(name, model, ctx, prefixes, 0)?;
                is_int.push(matches!(sample, MesaCellValue::Int(_)));
                spec_slots.push(None);
            }
            ProfileColumnSpec::AddAbundances => {
                for iso in &model.iso_names {
                    names.push(iso.clone());
                    is_int.push(false);
                }
                spec_slots.push(None);
            }
            ProfileColumnSpec::AddLogAbundances => {
                for iso in &model.iso_names {
                    names.push(format!("log_{iso}"));
                    is_int.push(false);
                }
                spec_slots.push(None);
            }
            ProfileColumnSpec::Nuclide(cid, iso) => {
                names.push(iso.clone());
                is_int.push(false);
                spec_slots.push(iso_slot_for_chem_id(model, *cid));
            }
            ProfileColumnSpec::LogNuclide(cid, iso) => {
                names.push(format!("log_{iso}"));
                is_int.push(false);
                spec_slots.push(iso_slot_for_chem_id(model, *cid));
            }
            ProfileColumnSpec::CategoryEps(cid) => {
                names.push(
                    category_name(*cid)
                        .ok_or_else(|| {
                            StarError::InvalidInput(format!(
                                "profile category column {cid} has no name \
                                 (star/private/profile.f90:814-883)"
                            ))
                        })?
                        .to_owned(),
                );
                is_int.push(false);
                spec_slots.push(None);
            }
            ProfileColumnSpec::NuclideProp(prop, cid, iso) => {
                names.push(format!("{}{iso}", prop.header_prefix()));
                is_int.push(false);
                spec_slots.push(iso_slot_for_chem_id(model, *cid));
            }
            ProfileColumnSpec::RateProp(kind, rname) => {
                names.push(format!("{}{rname}", kind.header_prefix()));
                is_int.push(false);
                let idx0 = extras
                    .net
                    .and_then(|g| g.reaction_index_by_name(rname))
                    .map(|id1| id1 - 1);
                spec_slots.push(idx0);
            }
            ProfileColumnSpec::AddRates(kind) => {
                if let Some(g) = extras.net {
                    for rxn in g.reactions.iter().take(g.num_reactions) {
                        names.push(format!(
                            "{}{}",
                            kind.header_prefix(),
                            rxn.name.trim()
                        ));
                        is_int.push(false);
                    }
                }
                spec_slots.push(None);
            }
            ProfileColumnSpec::Extra(slot_1based) => {
                let raw_name = if extras.profile_extra_names.is_empty() {
                    model
                        .aux
                        .profile_extra_name
                        .get(slot_1based - 1)
                        .map(String::as_str)
                } else {
                    extras.profile_extra_names.get(slot_1based - 1).copied()
                };
                let col_name = raw_name
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map_or_else(
                        // `s% profile_extra_name(i) = 'profile_extra_'//i`
                        // (`star/private/init.f90:396-405`), read at
                        // `profile.f90:815-817`.
                        || format!("profile_extra_{slot_1based}"),
                        ToOwned::to_owned,
                    );
                names.push(col_name);
                is_int.push(false);
                spec_slots.push(None);
            }
        }
    }
    Ok(ExpandedProfileLayout {
        names,
        is_int,
        spec_slots,
    })
}

/// Evaluates [`NuclideProfileProp`] for zone `k` (`getval_for_profile`,
/// `star/private/profile_getval.f90:324-369`).
pub(crate) fn eval_nuclide_prop(
    model: &StarModel,
    prop: NuclideProfileProp,
    cid: usize,
    slot: Option<usize>,
    k: usize,
) -> Result<f64, StarError> {
    let species = model.species;
    // `s% <array>(ii, k)` for species slot `ii`; zero when the isotope is not
    // in the net (`ii == 0`), as upstream leaves `val = 0`.
    let at = |arr: &[f64], array: &str| -> Result<f64, StarError> {
        let Some(j) = slot else { return Ok(0.0) };
        arr.get(k * species + j).copied().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "profile {prop:?} column: zone {} of `{array}` was never set \
                 in SPYRES (star/private/profile_getval.f90:324-369, #169, \
                 #1616)",
                k + 1
            ))
        })
    };
    let diffusion = model.controls.do_element_diffusion;
    let val = match prop {
        NuclideProfileProp::Xadot => match slot {
            Some(j) => model.cell_xa(k)[j] - at(&model.xa_start, "xa_start")?,
            None => 0.0,
        },
        NuclideProfileProp::Xaprev => at(&model.xa_start, "xa_start")?,
        NuclideProfileProp::Ionization => {
            let catalog = NuclideCatalog::builtin_ref();
            eval_typical_charge(
                catalog,
                cid,
                model.abar[k],
                spyres_math::exp(model.lnfree_e[k]),
                model.t[k],
                model.ln_t[k] / LN10,
                model.rho[k],
                model.lnd[k] / LN10,
            )
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "ionization eval_typical_charge failed: {e} \
                     (star/private/profile_getval.f90:356-361)"
                ))
            })?
        }
        _ if !diffusion && prop != NuclideProfileProp::LogConcentration => 0.0,
        NuclideProfileProp::TypicalCharge => {
            at(&model.aux.typical_charge, "typical_charge")?
        }
        NuclideProfileProp::Edv => at(&model.aux.edv, "edv")?,
        NuclideProfileProp::ExtraDiffusionFactor => at(
            &model.aux.extra_diffusion_factor,
            "extra_diffusion_factor",
        )?,
        NuclideProfileProp::VRad => at(&model.aux.v_rad, "v_rad")?,
        NuclideProfileProp::LogGRad => {
            if slot.is_some() {
                safe_log10(at(&model.aux.g_rad, "g_rad")?)
            } else {
                0.0
            }
        }
        NuclideProfileProp::LogConcentration => {
            slot.map_or(0.0, |j| get_log_concentration(model, j, k))
        }
        NuclideProfileProp::DiffusionDx => {
            at(&model.aux.diffusion_dx, "diffusion_dX")?
        }
        NuclideProfileProp::DiffusionD => {
            at(&model.aux.diffusion_d_self, "diffusion_D_self")?
        }
    };
    Ok(val)
}

/// `s% <rate>(i, k) * s% dm(k)` for 0-based net reaction `rxn_idx_0based`
/// at zone `k` (`star/private/profile_getval.f90:312-323`), reading the
/// arrays `save_rates` stored (`star/private/net.f90:790-811`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the net has not stored rates
/// for that reaction and zone.
pub(crate) fn eval_rate_prop(
    model: &StarModel,
    kind: RateProfileKind,
    rxn_idx_0based: usize,
    k: usize,
) -> Result<f64, StarError> {
    use crate::state::zone_rates::ZoneRateKind;
    let zk = match kind {
        RateProfileKind::Raw => ZoneRateKind::Raw,
        RateProfileKind::Screened => ZoneRateKind::Screened,
        RateProfileKind::EpsNuc => ZoneRateKind::EpsNuc,
        RateProfileKind::EpsNeu => ZoneRateKind::EpsNeu,
    };
    let v = model.zone_rates.get(zk, rxn_idx_0based, k).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "rate column: reaction {} at zone {} has no rate stored by \
             save_rates (star/private/net.f90:790-811)",
            rxn_idx_0based + 1,
            k + 1
        ))
    })?;
    Ok(v * model.dm[k])
}

/// Evaluates a single non-bulk [`ProfileColumnSpec`] cell at zero-based zone `k`,
/// appending one or more [`MesaCellValue`] entries to `out`
/// (`do_profile_info::do_col` pass 3, `star/private/profile.f90:884-898`).
pub(crate) fn eval_profile_spec_cell(
    sp: &ProfileColumnSpec,
    slot: Option<usize>,
    model: &StarModel,
    ctx: &StepReportContext,
    prefixes: &ProfilePrefixCache,
    k: usize,
    extras: &ProfileEvalExtras<'_>,
    mut emit: impl FnMut(MesaCellValue),
) -> Result<(), StarError> {
    match sp {
        ProfileColumnSpec::Scalar(name) => {
            emit(eval_profile_scalar(name, model, ctx, prefixes, k)?);
        }
        ProfileColumnSpec::AddAbundances => {
            for &x in model.cell_xa(k) {
                emit(MesaCellValue::Float(x));
            }
        }
        ProfileColumnSpec::AddLogAbundances => {
            for &x in model.cell_xa(k) {
                emit(MesaCellValue::Float(safe_log10(x)));
            }
        }
        ProfileColumnSpec::Nuclide(_, _) => {
            let v = slot.map_or(0.0, |j| model.cell_xa(k)[j]);
            emit(MesaCellValue::Float(v));
        }
        ProfileColumnSpec::LogNuclide(_, _) => {
            let v = slot.map_or(-99.0, |j| safe_log10(model.cell_xa(k)[j]));
            emit(MesaCellValue::Float(v));
        }
        ProfileColumnSpec::CategoryEps(cid) => {
            let v = eps_nuc_category_at(model, *cid, k)?;
            emit(MesaCellValue::Float(v));
        }
        ProfileColumnSpec::NuclideProp(prop, cid, _) => {
            let v = eval_nuclide_prop(model, *prop, *cid, slot, k)?;
            emit(MesaCellValue::Float(v));
        }
        ProfileColumnSpec::RateProp(kind, rname) => {
            // `s% <rate>(s% net_reaction(id), k)`; a reaction not in the net
            // reads `net_reaction(0)` (`profile_getval.f90:312-323`, #169).
            let idx = slot.ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "profile rate column `{rname}`: reaction not in the \
                     run's net (star/private/profile_getval.f90:312-323, \
                     #169)"
                ))
            })?;
            let v = eval_rate_prop(model, *kind, idx, k)?;
            emit(MesaCellValue::Float(v));
        }
        ProfileColumnSpec::AddRates(kind) => {
            let g = extras.net.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "add_*_rates profile columns need the run's net \
                     (star/private/profile.f90:640-650)",
                ))
            })?;
            for r in 0..g.num_reactions {
                emit(MesaCellValue::Float(eval_rate_prop(model, *kind, r, k)?));
            }
        }
        ProfileColumnSpec::Extra(slot_1based) => {
            emit(MesaCellValue::Float(profile_extra_at(
                model,
                extras,
                *slot_1based,
                k,
            )?));
        }
    }
    Ok(())
}

/// [`do_get_data_for_profile_columns`] accepting caller-provided
/// [`ProfileEvalExtras`] for net reaction rates, transient partials, and
/// numbered `profile_extra` columns (`star/private/profile.f90:324-336`).
///
/// # Errors
/// Returns [`StarError`] if `model.nz == 0`, [`StepReportContext::compute_checked`]
/// rejects the model state.
#[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
pub fn do_get_data_for_profile_columns_with_extras(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    extra_cols: &[(&str, &[f64])],
    extras: &ProfileEvalExtras<'_>,
) -> Result<ProfileColumnData, StarError> {
    let model_net = net_for_rate_columns(model, specs, extras)?;
    let extras = &ProfileEvalExtras {
        net: model_net.as_deref().or(extras.net),
        ..*extras
    };
    let nz = model.nz;
    if nz == 0 {
        return Err(StarError::InvalidInput(String::from(
            "do_get_data_for_profile_columns: empty model (nz = 0) \
             (star/private/profile.f90:324-336, #169)",
        )));
    }

    let ctx = StepReportContext::compute_checked(model)?;
    let prefixes = ProfilePrefixCache::build(model, &ctx, specs)?;
    let max_zones = model.controls.output.max_num_profile_zones;
    let n_rows = if max_zones > 1 {
        nz.min(max_zones as usize)
    } else {
        nz
    };

    let layout =
        build_expanded_profile_layout(model, &ctx, &prefixes, specs, extras)?;
    let mut names = layout.names;
    let mut is_int = layout.is_int;
    for (name, _) in extra_cols {
        names.push(name.trim().to_owned());
        is_int.push(false);
    }

    let mut vals: Vec<Vec<f64>> = vec![Vec::with_capacity(n_rows); names.len()];

    for row_idx in 0..n_rows {
        let kk = if n_rows > 1 && n_rows < nz {
            ((0.5
                + ((nz - 1) as f64) * (row_idx as f64) / ((n_rows - 1) as f64))
                .floor() as usize)
                .min(nz - 1)
        } else {
            row_idx
        };

        let mut col = 0_usize;
        for (sp, &slot) in specs.iter().zip(&layout.spec_slots) {
            eval_profile_spec_cell(
                sp,
                slot,
                model,
                &ctx,
                &prefixes,
                kk,
                extras,
                |cell| {
                    let v = match cell {
                        MesaCellValue::Int(i) => i as f64,
                        MesaCellValue::Float(x) => x,
                    };
                    vals[col].push(v);
                    col += 1;
                },
            )?;
        }
        for (_, extra_vals) in extra_cols {
            let v = extra_vals
                .get(kk)
                .copied()
                .ok_or_else(|| extra_col_unset(kk))?;
            vals[col].push(v);
            col += 1;
        }
    }

    Ok(ProfileColumnData {
        names,
        vals,
        is_int,
        n_rows,
    })
}

/// The run's net when `specs` hold rate columns and the caller gave none
/// (`s% net_handle`, read by `star/private/profile_getval.f90:312-323` and
/// `profile.f90:640-650`).
///
/// # Errors
/// As [`crate::micro::micro::resolve_model_net`].
pub(crate) fn net_for_rate_columns(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    extras: &ProfileEvalExtras<'_>,
) -> Result<Option<std::sync::Arc<NetGeneralInfo>>, StarError> {
    let has_rates = specs.iter().any(|s| {
        matches!(
            s,
            ProfileColumnSpec::RateProp(..) | ProfileColumnSpec::AddRates(_)
        )
    });
    if has_rates && extras.net.is_none() {
        crate::micro::micro::resolve_model_net(model).map(Some)
    } else {
        Ok(None)
    }
}

/// `s% eps_nuc_categories(i, k)` for 1-based category `cid` at zero-based
/// zone `k` (`star/private/profile_getval.f90:382-384`).
fn eps_nuc_category_at(
    model: &StarModel,
    cid: usize,
    k: usize,
) -> Result<f64, StarError> {
    model
        .aux
        .eps_nuc_categories
        .get(k)
        .and_then(|c| c.get(cid.wrapping_sub(1)).copied())
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "profile category column {cid}: zone {} of \
                 eps_nuc_categories was never set in SPYRES \
                 (star/private/profile_getval.f90:382-384, #169, #1616)",
                k + 1
            ))
        })
}

/// `s% profile_extra(k, i)` (`star/private/profile_getval.f90:308-310`).
/// Caller-supplied `extras.profile_extra` takes precedence when non-empty;
/// otherwise reads `model.aux.profile_extra`. Unset slots return an explicit
/// error (`#169`, `#2009`).
fn profile_extra_at(
    model: &StarModel,
    extras: &ProfileEvalExtras<'_>,
    slot_1based: usize,
    k: usize,
) -> Result<f64, StarError> {
    let idx = slot_1based.wrapping_sub(1);
    let slot = if extras.profile_extra.is_empty() {
        model.aux.profile_extra.get(idx).map(Vec::as_slice)
    } else {
        extras.profile_extra.get(idx).copied()
    };
    slot.and_then(|col| col.get(k).copied()).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "profile column `extra {slot_1based}`: s% \
             profile_extra(k,{slot_1based}) was never set at zone {} \
             (star/private/profile_getval.f90:308-310, #169)",
            k + 1
        ))
    })
}

/// Error for a `data_for_extra_profile_columns` column shorter than the
/// zones written (`star/private/profile.f90:899-905`).
fn extra_col_unset(k: usize) -> StarError {
    StarError::InvalidInput(format!(
        "extra profile column has no value at zone {} \
         (star/private/profile.f90:899-905, #169)",
        k + 1
    ))
}

/// Error for a rotation array SPYRES has not filled at zone `k`.
fn rot_unset(k: usize) -> StarError {
    StarError::InvalidInput(format!(
        "if_rot: zone {} of a rotation array was never set in SPYRES \
         (star/private/profile_getval.f90:2433-2462, #169, #1616)",
        k + 1
    ))
}

/// Rotational accessor returning `arr[k]` when `rotation_flag`, else `alt`
/// (`getval_for_profile::if_rot`, `star/private/profile_getval.f90:2433-2446`).
///
/// # Errors
/// [`StarError::InvalidInput`] when `rotation_flag` is set and SPYRES never
/// filled `arr` at zone `k`.
pub fn if_rot(
    model: &StarModel,
    arr: &[f64],
    k: usize,
    alt: f64,
) -> Result<f64, StarError> {
    if model.controls.rotation_flag {
        arr.get(k).copied().ok_or_else(|| rot_unset(k))
    } else {
        Ok(alt)
    }
}

/// Rotational AD accessor unwrapping `arr[k].val` when `rotation_flag`, else `alt`
/// (`getval_for_profile::if_rot_ad`, `star/private/profile_getval.f90:2449-2462`).
///
/// # Errors
/// As [`if_rot`].
pub fn if_rot_ad(
    model: &StarModel,
    arr: &[StarAdOrder1],
    k: usize,
    alt: f64,
) -> Result<f64, StarError> {
    if model.controls.rotation_flag {
        arr.get(k).map(|v| v.val).ok_or_else(|| rot_unset(k))
    } else {
        Ok(alt)
    }
}

/// Angular-momentum diffusivity temperature taper factor `am_nu_factor`
/// (`getval_for_profile`, `star/private/profile_getval.f90:285-299`).
#[must_use]
pub fn am_nu_factor_at(model: &StarModel, k: usize) -> f64 {
    if !model.controls.rotation_flag {
        return 1.0;
    }
    let mw = &model.controls.mix_wind;
    let full_on = mw.d_mix_rotation_max_logt_full_on;
    let full_off = mw.d_mix_rotation_min_logt_full_off;
    let log_t = model.ln_t[k] / LN10;
    let f = if log_t <= full_on {
        1.0
    } else if log_t >= full_off {
        0.0
    } else {
        (log_t - full_on) / (full_off - full_on)
    };
    f * mw.am_nu_factor
}

/// Face convective luminosity $L_{\mathrm{conv},k}$ in $\mathrm{erg\,s^{-1}}$
/// (`get_Lconv`, `star/private/star_utils.f90:2085-2097`).
#[must_use]
pub fn get_lconv(model: &StarModel, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    // `RspState::resize` and `MixingState::resize` size both arrays to `nz`
    // with the zones, as `alloc.f90` does upstream.
    if model.controls.rsp2_flag || model.controls.rsp_flag {
        model.aux.rsp.lc_rsp[k]
    } else {
        model.aux.mixing.l_conv[k]
    }
}

/// Face radiative luminosity $L_{\mathrm{rad},k} = L_k - L_{\mathrm{conv},k}$
/// in $\mathrm{erg\,s^{-1}}$ (`get_Lrad`, `star/private/star_utils.f90:2078-2082`).
#[must_use]
pub fn get_lrad(model: &StarModel, k: usize) -> f64 {
    model.lum[k] - get_lconv(model, k)
}

/// Advective radiative luminosity $4\pi r_{\mathrm{mid},k}^2 v_k a T_k^4$
/// in $\mathrm{erg\,s^{-1}}$ (`get_Ladv`, `star/private/star_utils.f90:2100-2115`).
#[must_use]
pub fn get_ladv(model: &StarModel, k: usize) -> f64 {
    let t = model.t[k];
    let erad = CRAD * t * t * t * t;
    let v = if model.controls.u_flag {
        model.u[k]
    } else if model.controls.v_flag {
        model.v[k]
    } else {
        0.0
    };
    let r = model.rmid[k];
    FOUR_PI * r * r * v * erad
}

/// Mass-interpolated density at face `k` (`get_rho_face_val`,
/// `star/private/star_utils.f90:3799-3809`).
#[must_use]
pub fn get_rho_face_val(model: &StarModel, k: usize) -> f64 {
    if k == 0 {
        return model.rho[0];
    }
    let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
    let beta = 1.0 - alfa;
    alfa * model.rho[k] + beta * model.rho[k - 1]
}

/// Local atmosphere-equivalent optical depth `tau_eff(s, k)`
/// (`tau_eff`, `star/private/star_utils.f90:1750-1768`).
#[must_use]
pub fn tau_eff(model: &StarModel, k: usize) -> f64 {
    if k == 0 {
        return model.tau[0];
    }
    if model.cgrav[k] <= 0.0 {
        return 0.0;
    }
    let peos = (model.dq[k - 1] * model.peos[k]
        + model.dq[k] * model.peos[k - 1])
        / (model.dq[k - 1] + model.dq[k]);
    let g = model.cgrav[k] * model.m_grav[k] / (model.r[k] * model.r[k]);
    let pextra_factor = model.controls.pextra_factor;
    model.opacity[k]
        * (peos / g
            - pextra_factor * (model.lum[k] / model.m_grav[k])
                / (6.0 * PI * CLIGHT * model.cgrav[k]))
}

/// Hydrostatic relaxation timescale $|v - v_{\mathrm{start}}| / g$ in seconds
/// (`QHSE_time_scale`, `star/private/star_utils.f90:3754-3766`).
#[must_use]
pub fn qhse_time_scale(model: &StarModel, k: usize) -> f64 {
    let abs_dv = if model.controls.v_flag {
        (model.v[k] - model.v_start[k]).abs()
    } else if model.controls.u_flag {
        (model.aux.u_face_ad[k].val - model.aux.u_face_start[k]).abs()
    } else {
        0.0
    };
    abs_dv / (model.cgrav[k] * model.m_grav[k] / spyres_math::pow2(model.r[k]))
}

/// Nuclear heating timescale $C_P T / \max(10^{-10}, |\epsilon_{\mathrm{nuc}}|)$
/// in seconds (`eps_nuc_time_scale`, `star/private/star_utils.f90:3769-3773`).
#[must_use]
pub fn eps_nuc_time_scale(model: &StarModel, k: usize) -> f64 {
    model.cp[k] * model.t[k]
        / spyres_autodiff::f_max_mesa(model.eps_nuc[k].abs(), 1.0e-10)
}

/// Radiative thermal diffusion timescale $H_P^2 / \chi_{\mathrm{rad}}$ in
/// seconds (`cooling_time_scale`, `star/private/star_utils.f90:3776-3782`).
#[must_use]
pub fn cooling_time_scale(model: &StarModel, k: usize) -> f64 {
    let t = model.t[k];
    let thermal_conductivity =
        (4.0 * CRAD * CLIGHT * spyres_math::pow3(t))
            / (3.0 * model.opacity[k] * model.rho[k] * model.cp[k]);
    spyres_math::pow2(model.scale_height[k]) / thermal_conductivity
}

/// Turbulent velocity scale $w_k$ in $\mathrm{cm\,s^{-1}}$
/// (`get_w`, `star/private/auto_diff_support.f90:415-419`).
#[must_use]
pub fn get_w(model: &StarModel, k: usize) -> f64 {
    if model.layout.i_w.is_some() {
        return model.aux.rsp.w[k];
    }
    spyres_autodiff::f_max_mesa(0.0, get_etrb(model, k)).sqrt()
}

/// Specific turbulent kinetic energy $e_{\mathrm{trb},k} = w_k^2$
/// (`get_etrb`, `star/private/auto_diff_support.f90:390-394`).
#[must_use]
pub fn get_etrb(model: &StarModel, k: usize) -> f64 {
    // Both arrays are sized to `nz` with the zones (`HydroAux::resize`).
    if model.layout.i_w.is_some() {
        spyres_math::pow2(model.aux.rsp.w[k])
    } else {
        model.aux.etrb[k]
    }
}

/// Electron-normalized logarithmic concentration $\log_{10} C_{j,k}$ for
/// 0-based species slot `j_0based` (`get_log_concentration`,
/// `star/private/star_utils.f90:2659-2678`).
#[must_use]
pub fn get_log_concentration(
    model: &StarModel,
    j_0based: usize,
    k_0based: usize,
) -> f64 {
    if model.chem_id[j_0based] == 0 {
        return -1.0e99;
    }
    let cat = NuclideCatalog::builtin_ref();
    let xa = model.cell_xa(k_0based);
    let mut tmp = 0.0;
    for (i, &cid) in model.chem_id.iter().enumerate() {
        if let Some(entry) = cat.get_by_id(cid) {
            tmp += (entry.z as f64) * xa[i] / (entry.z_plus_n as f64);
        }
    }
    let cid = model.chem_id[j_0based];
    let Some(entry) = cat.get_by_id(cid) else {
        return -1.0e99;
    };
    let c = (xa[j_0based] / (entry.z_plus_n as f64)) / tmp;
    safe_log10(c)
}

/// Upstream integer code of a [`ProfileColumnSpec`] returned by
/// `do1_profile_spec` (`star/private/profile_getval.f90:40-62`).
fn profile_spec_code(
    spec: &ProfileColumnSpec,
    net: &NetGeneralInfo,
) -> Result<usize, StarError> {
    Ok(match spec {
        ProfileColumnSpec::Scalar(name) => {
            do_get_profile_id(&profile_column_names_init()?, name)
        }
        ProfileColumnSpec::AddAbundances => ADD_ABUNDANCES,
        ProfileColumnSpec::AddLogAbundances => ADD_LOG_ABUNDANCES,
        ProfileColumnSpec::Nuclide(cid, _) => ABUNDANCE_OFFSET + cid,
        ProfileColumnSpec::LogNuclide(cid, _) => LOG_ABUNDANCE_OFFSET + cid,
        ProfileColumnSpec::CategoryEps(c) => CATEGORY_OFFSET + c,
        ProfileColumnSpec::NuclideProp(prop, cid, _) => {
            let offset = match prop {
                NuclideProfileProp::Xadot => XADOT_OFFSET,
                NuclideProfileProp::Xaprev => XAPREV_OFFSET,
                NuclideProfileProp::Ionization => IONIZATION_OFFSET,
                NuclideProfileProp::TypicalCharge => TYPICAL_CHARGE_OFFSET,
                NuclideProfileProp::Edv => EDV_OFFSET,
                NuclideProfileProp::ExtraDiffusionFactor => {
                    EXTRA_DIFFUSION_FACTOR_OFFSET
                }
                NuclideProfileProp::VRad => V_RAD_OFFSET,
                NuclideProfileProp::LogGRad => LOG_G_RAD_OFFSET,
                NuclideProfileProp::LogConcentration => {
                    LOG_CONCENTRATION_OFFSET
                }
                NuclideProfileProp::DiffusionDx => DIFFUSION_DX_OFFSET,
                NuclideProfileProp::DiffusionD => DIFFUSION_D_OFFSET,
            };
            offset + cid
        }
        ProfileColumnSpec::RateProp(kind, rate) => {
            do1_rate(net, rate_offset(*kind), rate)?
        }
        ProfileColumnSpec::AddRates(kind) => rate_offset(*kind),
        ProfileColumnSpec::Extra(n) => EXTRA_OFFSET + n,
    })
}

const fn rate_offset(kind: RateProfileKind) -> usize {
    match kind {
        RateProfileKind::Raw => RAW_RATE_OFFSET,
        RateProfileKind::Screened => SCREENED_RATE_OFFSET,
        RateProfileKind::EpsNuc => EPS_NUC_RATE_OFFSET,
        RateProfileKind::EpsNeu => EPS_NEU_RATE_OFFSET,
    }
}

/// `do1_profile_spec` (`star/private/profile_getval.f90:65-216`) on the
/// tokens `toks` (joined with blanks and read with upstream's `token`):
/// the upstream integer spec and the number of tokens used.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the first token is not a name
/// and for every item upstream rejects (unknown names, bad nuclide or rate
/// names, a bad `extra` number).
pub fn do1_profile_spec(
    toks: &[&str],
    net: &NetGeneralInfo,
) -> Result<(usize, usize), StarError> {
    let text = toks.join(" ");
    let Some(res) = do1_profile_spec_text(&text, net) else {
        return Err(StarError::InvalidInput(format!(
            "do1_profile_spec: {text:?} does not start with a name \
             (star/private/profile_getval.f90:232-235)"
        )));
    };
    let (spec, used) = res?;
    Ok((profile_spec_code(&spec, net)?, used))
}

/// Resolves a profile column name to its upstream integer spec, checking
/// `do1_profile_spec` and then `extra_profile_col_names`
/// (`get_profile_id` in `star/private/profile_getval.f90:219-246`). `name`
/// is read with upstream's `token`, so it may hold an item and its argument
/// (`"xadot h1"`).
#[must_use]
pub fn get_profile_id(
    name: &str,
    net: &NetGeneralInfo,
    extra_col_names: &[&str],
) -> Option<usize> {
    // `t /= name_token` gives `spec = -1` (`:232-235`).
    let res = do1_profile_spec_text(name, net)?;
    if let Ok((spec, _)) = res {
        if let Ok(code) = profile_spec_code(&spec, net) {
            return Some(code);
        }
    }
    extra_col_names
        .iter()
        .position(|&col_name| col_name == name)
        .map(|idx| idx + 1 + MAX_PROFILE_OFFSET)
}

/// Evaluates an encoded upstream profile spec ID (`get_profile_val` and
/// `getval_for_profile` in `star/private/profile_getval.f90:249-385`) at
/// 1-based zone `k_1based`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k_1based` is outside `1..=model.nz`,
/// `spec_id` is out of range, or [`StepReportContext::compute_checked`] fails.
pub fn get_profile_val(
    model: &StarModel,
    spec_id: usize,
    k_1based: usize,
    extras: &ProfileEvalExtras<'_>,
    extra_col_vals: &[&[f64]],
) -> Result<f64, StarError> {
    if model.nz == 0 || k_1based == 0 || k_1based > model.nz {
        return Err(StarError::InvalidInput(format!(
            "get_profile_val: invalid zone {k_1based} for nz={}",
            model.nz
        )));
    }
    let k = k_1based - 1;
    if spec_id > MAX_PROFILE_OFFSET {
        let extra_idx = spec_id - MAX_PROFILE_OFFSET - 1;
        // `s% extra_profile_col_vals(k, id - max_profile_offset)`
        // (`star/private/profile_getval.f90:254-256`).
        return extra_col_vals
            .get(extra_idx)
            .and_then(|col| col.get(k).copied())
            .ok_or_else(|| extra_col_unset(k));
    }

    let ctx = StepReportContext::compute_checked(model)?;
    let dummy_specs: [ProfileColumnSpec; 0] = [];
    let spec_obj: ProfileColumnSpec = if spec_id > EXTRA_OFFSET {
        ProfileColumnSpec::Extra(spec_id - EXTRA_OFFSET)
    } else if spec_id > EPS_NEU_RATE_OFFSET {
        let idx = spec_id - EPS_NEU_RATE_OFFSET - 1;
        return eval_rate_prop(model, RateProfileKind::EpsNeu, idx, k);
    } else if spec_id > EPS_NUC_RATE_OFFSET {
        let idx = spec_id - EPS_NUC_RATE_OFFSET - 1;
        return eval_rate_prop(model, RateProfileKind::EpsNuc, idx, k);
    } else if spec_id > SCREENED_RATE_OFFSET {
        let idx = spec_id - SCREENED_RATE_OFFSET - 1;
        return eval_rate_prop(model, RateProfileKind::Screened, idx, k);
    } else if spec_id > RAW_RATE_OFFSET {
        let idx = spec_id - RAW_RATE_OFFSET - 1;
        return eval_rate_prop(model, RateProfileKind::Raw, idx, k);
    } else if spec_id > DIFFUSION_D_OFFSET {
        let cid = spec_id - DIFFUSION_D_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::DiffusionD,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > DIFFUSION_DX_OFFSET {
        let cid = spec_id - DIFFUSION_DX_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::DiffusionDx,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > LOG_CONCENTRATION_OFFSET {
        let cid = spec_id - LOG_CONCENTRATION_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::LogConcentration,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > LOG_G_RAD_OFFSET {
        let cid = spec_id - LOG_G_RAD_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::LogGRad,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > V_RAD_OFFSET {
        let cid = spec_id - V_RAD_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::VRad,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > EXTRA_DIFFUSION_FACTOR_OFFSET {
        let cid = spec_id - EXTRA_DIFFUSION_FACTOR_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::ExtraDiffusionFactor,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > EDV_OFFSET {
        let cid = spec_id - EDV_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::Edv,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > TYPICAL_CHARGE_OFFSET {
        let cid = spec_id - TYPICAL_CHARGE_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::TypicalCharge,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > IONIZATION_OFFSET {
        let cid = spec_id - IONIZATION_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::Ionization,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > XAPREV_OFFSET {
        let cid = spec_id - XAPREV_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::Xaprev,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > XADOT_OFFSET {
        let cid = spec_id - XADOT_OFFSET;
        return eval_nuclide_prop(
            model,
            NuclideProfileProp::Xadot,
            cid,
            iso_slot_for_chem_id(model, cid),
            k,
        );
    } else if spec_id > LOG_ABUNDANCE_OFFSET {
        let cid = spec_id - LOG_ABUNDANCE_OFFSET;
        return Ok(iso_slot_for_chem_id(model, cid)
            .map_or(-99.0, |j| safe_log10(model.cell_xa(k)[j])));
    } else if spec_id > ABUNDANCE_OFFSET {
        let cid = spec_id - ABUNDANCE_OFFSET;
        return Ok(iso_slot_for_chem_id(model, cid)
            .map_or(0.0, |j| model.cell_xa(k)[j]));
    } else if spec_id > CATEGORY_OFFSET {
        let cat = spec_id - CATEGORY_OFFSET;
        return eps_nuc_category_at(model, cat, k);
    } else {
        let name = PROFILE_COLUMNS
            .iter()
            .find_map(|&(id, n)| (id == spec_id).then_some(n))
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "get_profile_val: unknown spec id {spec_id} \
                     (star/private/profile_getval.f90:2246-2251)"
                ))
            })?;
        ProfileColumnSpec::Scalar(name)
    };

    let spec_arr = [spec_obj];
    let prefixes = if matches!(spec_arr[0], ProfileColumnSpec::Scalar(_)) {
        ProfilePrefixCache::build(model, &ctx, &spec_arr)?
    } else {
        ProfilePrefixCache::build(model, &ctx, &dummy_specs)?
    };
    let mut out = 0.0;
    eval_profile_spec_cell(
        &spec_arr[0],
        None,
        model,
        &ctx,
        &prefixes,
        k,
        extras,
        |cell| {
            out = match cell {
                MesaCellValue::Int(i) => i as f64,
                MesaCellValue::Float(x) => x,
            };
        },
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::micro::micro::global_basic_net;
    use spyres_chem::NuclideCatalog;
    use spyres_const::{L_SUN, R_SUN};

    fn profile_model() -> StarModel {
        let catalog = NuclideCatalog::builtin_ref();
        let h1_id = catalog.get_nuclide_index("h1").expect("h1");
        let he4_id = catalog.get_nuclide_index("he4").expect("he4");
        let mut model = StarModel::new(
            6,
            vec![h1_id, he4_id],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.dq = vec![0.1, 0.15, 0.2, 0.2, 0.2, 0.15];
        model.q = vec![1.0, 0.9, 0.75, 0.55, 0.35, 0.15];
        model.m = model.q.iter().map(|q| q * model.mstar).collect();
        model.r = vec![
            6.0 * R_SUN,
            5.0 * R_SUN,
            4.0 * R_SUN,
            3.0 * R_SUN,
            2.0 * R_SUN,
            1.0 * R_SUN,
        ];
        model.rmid = vec![
            5.5 * R_SUN,
            4.5 * R_SUN,
            3.5 * R_SUN,
            2.5 * R_SUN,
            1.5 * R_SUN,
            0.5 * R_SUN,
        ];
        model.rho = vec![1.0e-7, 1.0e-3, 0.1, 1.0, 10.0, 100.0];
        model.lnd =
            model.rho.iter().map(|rho| spyres_math::log(*rho)).collect();
        model.ln_t = vec![10.0, 12.0, 14.0, 15.0, 16.0, 16.5];
        model.ln_peos = vec![10.0, 14.0, 18.0, 22.0, 26.0, 30.0];
        model.lum = vec![L_SUN; 6];
        model.csound = vec![1.0e6, 1.0e6, 2.0e6, 1.0e7, 2.0e7, 3.0e7];
        model.brunt_n2 = vec![0.0, 0.0, 1.0e-7, 1.0e-6, 1.0e-4, 1.0e-3];
        model.gamma1 = vec![5.0 / 3.0; 6];
        model.ln_s = vec![1.0; 6];
        model.entropy = vec![10.0; 6];
        model.xa =
            vec![0.7, 0.3, 0.6, 0.4, 0.5, 0.5, 0.4, 0.6, 0.2, 0.8, 0.1, 0.9];
        model.aux.eps_nuc_categories = vec![[0.0; NUM_CATEGORIES]; 6];
        for (k, cats) in model.aux.eps_nuc_categories.iter_mut().enumerate() {
            cats[0] =
                spyres_math::powi(10.0, i32::try_from(k).expect("k fits i32"));
        }
        crate::io::report::do_report_summaries(&mut model)
            .expect("do_report_summaries");
        model
    }

    #[test]
    fn do1_rate_and_standard_column_counts() {
        let net = global_basic_net();
        let rxn3 = net.reactions[2].name.trim();
        assert_eq!(
            do1_rate(net, RAW_RATE_OFFSET, rxn3).expect("rate"),
            RAW_RATE_OFFSET + 3
        );
        assert!(do1_rate(net, RAW_RATE_OFFSET, "missing_rate").is_err());

        assert_eq!(do_get_num_standard_profile_columns(None, 8, 12), 0);
        let specs = [
            1_usize,
            ADD_ABUNDANCES,
            RAW_RATE_OFFSET,
            EPS_NEU_RATE_OFFSET,
        ];
        assert_eq!(
            do_get_num_standard_profile_columns(Some(&specs), 8, 12),
            1 + 8 + 12 + 12
        );
    }

    #[test]
    fn profile_integrals_and_log_derivatives_smoke() {
        let model = profile_model();
        let l_vel = get_l_vel(&model, 1).expect("get_l_vel");
        assert!(l_vel > 0.0 && l_vel.is_finite());

        assert_eq!(
            get_k_r_integral(&model, 1, 1, 3000.0, 1.0).expect("k=1"),
            1.0
        );
        let kr = get_k_r_integral(&model, 4, 1, 100.0, 1.0).expect("kr");
        assert!((0.0..=1.0).contains(&kr));

        assert_eq!(
            get_brunt_n_div_r_integral(&model, 1).expect("n_div_r k=1"),
            1.0
        );
        let nr = get_brunt_n_div_r_integral(&model, 4).expect("n_div_r");
        assert!((0.0..=1.0).contains(&nr));

        let h1_id = model.chem_id[0];
        let dlog_x = get_dlogx_dlogp(&model, h1_id, 3).expect("dlogX");
        assert!(dlog_x < 0.0);

        let dlog_eps = get_dlog_eps_dlogp(&model, 1, 3).expect("dlog_eps");
        assert!(dlog_eps > 0.0);
    }

    #[test]
    fn data_for_profile_columns_evaluates_names_and_is_int() {
        let model = profile_model();
        let specs = [
            ProfileColumnSpec::Scalar("zone"),
            ProfileColumnSpec::Scalar("mass"),
            ProfileColumnSpec::AddAbundances,
            ProfileColumnSpec::CategoryEps(1),
        ];
        let data = do_get_data_for_profile_columns(&model, &specs, &[])
            .expect("profile data");
        assert_eq!(data.n_rows, 6);
        assert_eq!(data.names, vec!["zone", "mass", "h1", "he4", "pp"]);
        assert_eq!(data.is_int, vec![true, false, false, false, false]);
        assert_eq!(data.vals[0], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn do1_profile_spec_get_profile_id_val_and_writer_helpers() {
        use crate::io::log_reader::read_profiles_info;
        use crate::io::profile::{
            parse_star_profile_columns_with_net, ProfilesIndex,
        };

        let mut model = profile_model();
        let net = global_basic_net();
        let rxn_name = net.reactions[0].name.trim();
        let rxn_len = net.num_reactions;
        model.lnfree_e = vec![0.0; 6];
        model.abar = vec![1.3; 6];
        model.t = vec![1.0e6; 6];
        model.ln_t = vec![spyres_math::log(1.0e6); 6];
        model.lnd = vec![0.0; 6];
        model.lum = vec![L_SUN; 6];
        model.aux.mixing.l_conv = vec![0.25 * L_SUN; 6];
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.do_element_diffusion = true;
        }).unwrap();
        model.aux.diffusion_d_self = vec![4.5_f64; 6 * model.species];
        model.xa_start = vec![0.6; 6 * model.species];
        for k in 0..6 {
            model.xa[k * model.species] = 0.7;
            model.xa[k * model.species + 1] = 0.3;
        }
        model.zone_rates.ensure(6, rxn_len);
        let st = model.zone_rates.stride();
        for k in 0..6 {
            model.zone_rates.data[k * st..k * st + rxn_len].fill(2.5);
        }
        let extra0 = vec![42.0_f64; 6];
        let extras = ProfileEvalExtras {
            profile_extra: &[&extra0],
            profile_extra_names: &["my_extra"],
            net: Some(net),
        };

        let (id_xadot, used_xadot) =
            do1_profile_spec(&["xadot", "h1"], net).expect("xadot");
        assert_eq!(used_xadot, 2);
        let id_extra =
            get_profile_id("extra 1", net, &["custom_c"]).expect("extra id");
        let id_custom =
            get_profile_id("custom_c", net, &["custom_c"]).expect("custom id");
        assert!(id_custom > MAX_PROFILE_OFFSET);
        let custom_vals = vec![99.5_f64; 6];

        let val_xadot =
            get_profile_val(&model, id_xadot, 2, &extras, &[&custom_vals])
                .expect("xadot val");
        assert!((val_xadot - 0.1).abs() <= 1.0e-14);
        assert_eq!(
            get_profile_val(&model, id_extra, 2, &extras, &[&custom_vals])
                .expect("extra val"),
            42.0
        );
        assert_eq!(
            get_profile_val(&model, id_custom, 2, &extras, &[&custom_vals])
                .expect("custom val"),
            99.5
        );

        let list = format!(
            "zone mass xadot h1 diffusion_D h1 ionization h1 raw_rate {rxn_name} extra 1 add_raw_rates"
        );
        let specs = parse_star_profile_columns_with_net(&list, None, Some(net))
            .expect("multi-token parse");
        let data = do_get_data_for_profile_columns_with_extras(
            &model,
            &specs,
            &[],
            &extras,
        )
        .expect("eval extended profile");
        assert!(data.names.iter().any(|n| n == "xadot_h1"));
        assert!(data.names.iter().any(|n| n == "diffusion_D_h1"));
        assert!(data.names.iter().any(|n| n == "my_extra"));
        assert!(data
            .names
            .iter()
            .any(|n| n == &format!("raw_rate_{rxn_name}")));

        assert_eq!(get_lconv(&model, 0), 0.0);
        assert_eq!(get_lrad(&model, 0), L_SUN);

        // `max_num_profile_models == 0` -> `pick_model_profile_number` fails;
        // `read_profiles_info` truncates at `max_num_mods`.
        let mut idx = ProfilesIndex::default();
        assert!(idx.pick_model_profile_number(0).is_err());
        let dir =
            std::env::temp_dir().join("spyres_mp_star_io_profile_idx_test");
        let _ = std::fs::create_dir_all(&dir);
        model.model_number = 3;
        idx.save_profile(&model, &specs[..2], &dir, 1)
            .expect("save profile");
        let index_path = dir.join("profiles.index");
        let reloaded = read_profiles_info(&index_path, 1);
        assert_eq!(reloaded.entries.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A later run sharing `LOGS` continues the earlier run's
    /// `profiles.index` (`do_save_profiles`, `star/private/profile.f90:972-
    /// 997`): `star/make_o_ne_wd` part 01 leaves models 1010 and 1099 as
    /// profiles 1 and 2, so part 02's first save at model 1100 keeps both
    /// (`make_room_for_profile_info`, `:1095-1110`) and takes profile 3,
    /// as MESA 26.4.1's stored part 02 `profiles.index` records.
    #[test]
    fn save_profile_reading_index_with_earlier_run_index_continues_numbering() {
        use crate::io::log_reader::read_profiles_info;
        use crate::io::profile::ProfilesIndex;

        let mut model = profile_model();
        let specs = [
            ProfileColumnSpec::Scalar("zone"),
            ProfileColumnSpec::Scalar("mass"),
        ];
        let dir = std::env::temp_dir()
            .join("spyres_profiles_index_continuation_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("log dir");
        let index_path = dir.join("profiles.index");
        std::fs::write(
            &index_path,
            "           2 models.    lines hold model number, priority, and \
             profile number.\n        1010           2           1\n        \
             1099           3           2\n",
        )
        .expect("part 01 index");
        model.model_number = 1100;
        let ctx = StepReportContext::compute_checked(&model).expect("ctx");
        // A fresh in-memory index, as at the start of part 02.
        let mut idx = ProfilesIndex::default();
        let path = idx
            .save_profile_reading_index(
                &model,
                &specs,
                &ctx,
                &dir,
                2,
                &[],
                &[],
                &ProfileEvalExtras::default(),
            )
            .expect("save profile");
        assert_eq!(path, dir.join("profile3.data"));
        let reloaded = read_profiles_info(&index_path, 100);
        let rows: Vec<(usize, i32, usize)> = reloaded
            .entries
            .iter()
            .map(|e| (e.model_number, e.priority, e.profile_number))
            .collect();
        assert_eq!(rows, vec![(1010, 2, 1), (1099, 3, 2), (1100, 2, 3)]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
