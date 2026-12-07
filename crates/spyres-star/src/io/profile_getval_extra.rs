// SPDX-License-Identifier: GPL-3.0-or-later
//! Supplemental profile specification, column, and integral helpers from
//! `star/private/profile_getval.f90` and `star/private/profile.f90`.
//!
//! Unwired Wave 1 (`star__io`) verbatim ports of:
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

use spyres_chem::{category_name, NUM_CATEGORIES};
use spyres_const::{FOUR_PI, LN10, ONE_THIRD, PI};
use spyres_net::types::NetGeneralInfo;

use crate::controls::StarError;
use crate::io::history::MesaCellValue;
use crate::io::profile::columns::ProfileColumnSpec;
use crate::io::profile::eval::{eval_profile_scalar, ProfilePrefixCache};
use crate::io::report::{
    csound_face_at, iso_slot_for_chem_id, safe_log10, StepReportContext,
};
use crate::pulse::gyre_data::interp_val_to_pt_slices;
use crate::state::model::StarModel;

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
    let l_pos = model.lum[k_0].max(1.0);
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
/// rejects the model state, or a `kap_frac_*` column encounters an uninitialized
/// cell (`#907`).
#[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
pub fn do_get_data_for_profile_columns(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    extra_cols: &[(&str, &[f64])],
) -> Result<ProfileColumnData, StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Err(StarError::InvalidInput(String::from(
            "do_get_data_for_profile_columns: empty model (nz = 0) \
             (star/private/profile.f90:324-336, #169)",
        )));
    }

    let ctx = StepReportContext::compute_checked(model)?;
    let prefixes = ProfilePrefixCache::build(model, &ctx, specs);
    let max_zones = model.controls.output.max_num_profile_zones;
    let n_rows = if max_zones > 1 {
        nz.min(max_zones as usize)
    } else {
        nz
    };

    let mut names = Vec::new();
    let mut is_int = Vec::new();
    let mut spec_slots = Vec::with_capacity(specs.len());
    for sp in specs {
        match sp {
            ProfileColumnSpec::Scalar(name) => {
                names.push((*name).to_owned());
                let sample =
                    eval_profile_scalar(name, model, &ctx, &prefixes, 0);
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
                names.push(category_name(*cid).unwrap_or("unknown").to_owned());
                is_int.push(false);
                spec_slots.push(None);
            }
        }
    }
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
        for (sp, &slot) in specs.iter().zip(&spec_slots) {
            match sp {
                ProfileColumnSpec::Scalar(name) => {
                    crate::micro::op_mono::check_kap_frac_column(
                        name, model, kk,
                    )?;
                    let v = match eval_profile_scalar(
                        name, model, &ctx, &prefixes, kk,
                    ) {
                        MesaCellValue::Int(i) => i as f64,
                        MesaCellValue::Float(x) => x,
                    };
                    vals[col].push(v);
                    col += 1;
                }
                ProfileColumnSpec::AddAbundances => {
                    for &x in model.cell_xa(kk) {
                        vals[col].push(x);
                        col += 1;
                    }
                }
                ProfileColumnSpec::AddLogAbundances => {
                    for &x in model.cell_xa(kk) {
                        vals[col].push(safe_log10(x));
                        col += 1;
                    }
                }
                ProfileColumnSpec::Nuclide(_, _) => {
                    let v = slot.map_or(0.0, |j| model.cell_xa(kk)[j]);
                    vals[col].push(v);
                    col += 1;
                }
                ProfileColumnSpec::LogNuclide(_, _) => {
                    let v = slot
                        .map_or(-99.0, |j| safe_log10(model.cell_xa(kk)[j]));
                    vals[col].push(v);
                    col += 1;
                }
                ProfileColumnSpec::CategoryEps(cid) => {
                    let v = model
                        .aux
                        .eps_nuc_categories
                        .get(kk)
                        .map_or(0.0, |c| c[cid - 1]);
                    vals[col].push(v);
                    col += 1;
                }
            }
        }
        for (_, extra_vals) in extra_cols {
            let v = extra_vals.get(kk).copied().unwrap_or(f64::NAN);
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
}
