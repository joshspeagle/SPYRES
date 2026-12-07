// SPDX-License-Identifier: GPL-3.0-or-later
//! Supplemental history integrals, apsidal constant, and reaction-rate spec
//! helpers from `star/private/history.f90` and `star/private/history_specs.f90`.
//!
//! Verbatim Wave 1 (`star__io`) ports from `star/private/history.f90` and
//! `star/private/history_specs.f90`:
//! - [`get_int_k_r_dr`] (`star/private/history.f90:3086-3182`)
//! - [`apsidal_constant`] (`star/private/history.f90:3185-3206`)
//! - [`add_history_columns`] (`star/private/history_specs.f90:72-497`)
//! - [`insert_spec`] (`add_history_columns::insert_spec`,
//!   `star/private/history_specs.f90:426-440`)
//! - [`do_abundances`] (`add_history_columns::do_abundances`,
//!   `star/private/history_specs.f90:443-454`)
//! - [`do_rate`] (`add_history_columns::do_rate`,
//!   `star/private/history_specs.f90:471-488`)
//! - [`do1_history_spec`] (`star/private/history_specs.f90:500-711`)
//! - [`do1`] (`do1_history_spec::do1`,
//!   `star/private/history_specs.f90:613-640`)
//! - [`do1_nuclide`] (`do1_history_spec::do1_nuclide`,
//!   `star/private/history_specs.f90:644-657`)
//! - [`do1_rates_category`] (`do1_history_spec::do1_rates_category`,
//!   `star/private/history_specs.f90:660-673`)
//! - [`do1_color`] (`do1_history_spec::do1_color`,
//!   `star/private/history_specs.f90:675-690`)
//! - [`do1_rate`] (`do1_history_spec::do1_rate`,
//!   `star/private/history_specs.f90:692-708`)
//! - [`set_history_columns`] (`star/private/history_specs.f90:714-781`)

use std::fs;
use std::path::{Path, PathBuf};

use spyres_chem::{category_id, NuclideCatalog};
use spyres_colors::ColorsContext;
use spyres_const::{FOUR_PI, PI};
use spyres_net::types::NetGeneralInfo;
use spyres_schema::strip_fortran_comment;

use crate::controls::StarError;
use crate::io::history::DEFAULT_STAR_HISTORY_COLUMNS_TEXT;
use crate::io::report::{
    csound_face_at, parse_quoted_include_arg, resolve_iso_slot,
};
use crate::io::star_history_def::{
    do_get_history_id, history_column_names_init, HistoryColumnRegistry,
};
use crate::state::model::StarModel;

/// History column spec stride separating category/species/rate namespaces
/// (`idel`, `star/private/history_specs.f90:33`).
pub const IDEL: usize = 10_000;
/// Base offset for central isotope abundances (`history_specs.f90:35`).
pub const CENTER_XA_OFFSET: usize = IDEL;
/// Base offset for surface isotope abundances (`history_specs.f90:36`).
pub const SURFACE_XA_OFFSET: usize = CENTER_XA_OFFSET + IDEL;
/// Base offset for average isotope abundances (`history_specs.f90:37`).
pub const AVERAGE_XA_OFFSET: usize = SURFACE_XA_OFFSET + IDEL;
/// Base offset for nuclear burning categories (`history_specs.f90:38`).
pub const CATEGORY_OFFSET: usize = AVERAGE_XA_OFFSET + IDEL;
/// Base offset for total isotope masses (`history_specs.f90:39`).
pub const TOTAL_MASS_OFFSET: usize = CATEGORY_OFFSET + IDEL;
/// Base offset for $\log_{10}$ total isotope masses (`history_specs.f90:40`).
pub const LOG_TOTAL_MASS_OFFSET: usize = TOTAL_MASS_OFFSET + IDEL;
/// Base offset for $\log_{10}$ average isotope abundances (`history_specs.f90:41`).
pub const LOG_AVERAGE_XA_OFFSET: usize = LOG_TOTAL_MASS_OFFSET + IDEL;
/// Base offset for $\log_{10}$ central isotope abundances (`history_specs.f90:42`).
pub const LOG_CENTER_XA_OFFSET: usize = LOG_AVERAGE_XA_OFFSET + IDEL;
/// Base offset for $\log_{10}$ surface isotope abundances (`history_specs.f90:43`).
pub const LOG_SURFACE_XA_OFFSET: usize = LOG_CENTER_XA_OFFSET + IDEL;
/// Base offset for convective-zone maximum abundances (`history_specs.f90:44`).
pub const CZ_MAX_OFFSET: usize = LOG_SURFACE_XA_OFFSET + IDEL;
/// Base offset for top-CZ maximum abundances (`history_specs.f90:45`).
pub const CZ_TOP_MAX_OFFSET: usize = CZ_MAX_OFFSET + IDEL;
/// Base offset for maximum $\epsilon_{\mathrm{nuc}}$ abundances (`history_specs.f90:46`).
pub const MAX_EPS_NUC_OFFSET: usize = CZ_TOP_MAX_OFFSET + IDEL;
/// Base offset for central $\log_{10} \epsilon_{\mathrm{burn}}$ (`history_specs.f90:47`).
pub const C_LOG_EPS_BURN_OFFSET: usize = MAX_EPS_NUC_OFFSET + IDEL;
/// Base offset for bolometric correction filters (`history_specs.f90:49`).
pub const BC_OFFSET: usize = C_LOG_EPS_BURN_OFFSET + IDEL;
/// Base offset for absolute magnitude filters (`history_specs.f90:50`).
pub const ABS_MAG_OFFSET: usize = BC_OFFSET + IDEL;
/// Base offset for photometric band luminosities (`history_specs.f90:51`).
pub const LUM_BAND_OFFSET: usize = ABS_MAG_OFFSET + IDEL;
/// Base offset for $\log_{10}$ photometric band luminosities (`history_specs.f90:52`).
pub const LOG_LUM_BAND_OFFSET: usize = LUM_BAND_OFFSET + IDEL;
/// Base offset for unscreened reaction rate history columns (`history_specs.f90:54`).
pub const RAW_RATE_OFFSET: usize = LOG_LUM_BAND_OFFSET + IDEL;
/// Base offset for screened reaction rate history columns (`history_specs.f90:55`).
pub const SCREENED_RATE_OFFSET: usize = RAW_RATE_OFFSET + IDEL;
/// Base offset for reaction energy-rate history columns (`history_specs.f90:56`).
pub const EPS_NUC_RATE_OFFSET: usize = SCREENED_RATE_OFFSET + IDEL;
/// Base offset for reaction neutrino-loss history columns (`history_specs.f90:57`).
pub const EPS_NEU_RATE_OFFSET: usize = EPS_NUC_RATE_OFFSET + IDEL;
/// Boundary offset separating scalar/species/rate columns from region columns
/// (`history_specs.f90:59`).
pub const START_OF_SPECIAL_CASES: usize = EPS_NEU_RATE_OFFSET + IDEL;
/// Base offset for mixing region type/mass columns (`star/private/history_specs.f90:63`).
pub const MIXING_OFFSET: usize = START_OF_SPECIAL_CASES;
/// Base offset for mixing region relative-radius columns (`star/private/history_specs.f90:64`).
pub const MIX_RELR_OFFSET: usize = MIXING_OFFSET + IDEL;
/// Base offset for burning region type/mass columns (`star/private/history_specs.f90:65`).
pub const BURNING_OFFSET: usize = MIX_RELR_OFFSET + IDEL;
/// Base offset for burning region relative-radius columns (`star/private/history_specs.f90:66`).
pub const BURN_RELR_OFFSET: usize = BURNING_OFFSET + IDEL;
/// Maximum `include` nesting depth in `add_history_columns` (`max_level = 20`,
/// `star/private/history_specs.f90:91`).
pub const MAX_HISTORY_INCLUDE_LEVEL: usize = 20;

/// Integrates the evanescent-region wavenumber $\int_{r_{\mathrm{in}}}^{r_{\mathrm{out}}} |k_r|\,\mathrm{d}r$
/// for spherical harmonic degree `el` at frequency $\nu = \nu_{\max}\cdot\mathrm{nu\_factor}$
/// (`nu_max` in $\mu\mathrm{Hz}$) (`get_int_k_r_dr`,
/// `star/private/history.f90:3086-3182`).
///
/// Reproduces upstream's thermal-Brunt inner turning point (`brunt_N2 -
/// brunt_N2_composition_term >= omega2`), `* omega2` factor in `kr2`
/// (`history.f90:3154`), `n2 < omega2 .and. omega2 < Sl2` integrand gate, and
/// unused `xa(h1, k)` read guard (`#169`, `#1327`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if structure arrays are shorter than
/// `model.nz`, if `h1` is absent when the evanescent-region loop executes (`#169`, `#1327`),
/// or if the resulting integral is non-finite (`history.f90:3166-3180`).
pub fn get_int_k_r_dr(
    model: &StarModel,
    el: i32,
    nu_max: f64,
    nu_factor: f64,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if model.r.len() < nz
        || model.csound.len() < nz
        || model.brunt_n2.len() < nz
        || model.aux.brunt_n2_composition_term.len() < nz
        || model.rmid.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "get_int_k_r_dr: structure arrays shorter than model.nz \
             (star/private/history.f90:3115-3157, #169)",
        )));
    }
    if nz == 0 {
        return Ok(0.0);
    }

    let l2 = f64::from(el) * f64::from(el + 1);
    let omega2 = spyres_math::pow2(1.0e-6 * 2.0 * PI * nu_max * nu_factor);

    let mut k1 = 0_usize;
    for k_1 in 1..=nz {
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

    let mut k_inner = 0_usize;
    for k_1 in (k_outer + 1)..=nz {
        let k_0 = k_1 - 1;
        if (model.brunt_n2[k_0] - model.aux.brunt_n2_composition_term[k_0])
            >= omega2
        {
            k_inner = k_1;
            break;
        }
    }
    if k_inner == 0 {
        return Ok(0.0);
    }

    let mut integral = 0.0_f64;
    if k_inner > k_outer {
        let (_, h1_slot) =
            resolve_iso_slot(model, "h1").map_err(StarError::InvalidInput)?;
        let h1 = h1_slot.ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "get_int_k_r_dr: h1 nuclide missing from model net \
                 (star/private/history.f90:3112, 3152, #169, #1327)",
            ))
        })?;
        for k_1 in (k_outer..k_inner).rev() {
            let k_0 = k_1 - 1;
            let r2 = model.r[k_0] * model.r[k_0];
            let cs_f = csound_face_at(model, k_0);
            let cs2 = cs_f * cs_f;
            let n2 = model.brunt_n2[k_0];
            let sl2 = l2 * cs2 / r2;
            let _xh1 = model.cell_xa(k_0)[h1];
            let dr = model.rmid[k_0 - 1] - model.rmid[k_0];
            kr2_accum(n2, sl2, omega2, cs2, dr, &mut integral);
        }
    }

    if integral == 0.0 {
        return Ok(0.0);
    }
    if !integral.is_finite() {
        return Err(StarError::InvalidInput(String::from(
            "get_int_k_r_dr: non-finite integral \
             (star/private/history.f90:3166-3180)",
        )));
    }
    Ok(integral)
}

#[inline]
fn kr2_accum(
    n2: f64,
    sl2: f64,
    omega2: f64,
    cs2: f64,
    dr: f64,
    integral: &mut f64,
) {
    let kr2 = (1.0 - n2 / omega2) * (1.0 - sl2 / omega2) * omega2 / cs2;
    if kr2 < 0.0 && n2 < omega2 && omega2 < sl2 {
        *integral += (-kr2).sqrt() * dr;
    }
}

/// Integrates Radau's differential equation from center to surface to obtain the
/// apsidal motion constant $k_j$ of harmonic order `j`
/// (`apsidal_constant`, `star/private/history.f90:3185-3206`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `rmid`, `m`, `r`, or `rho` are
/// shorter than `model.nz` (`#169`).
pub fn apsidal_constant(model: &StarModel, j: i32) -> Result<f64, StarError> {
    let nz = model.nz;
    if model.rmid.len() < nz
        || model.m.len() < nz
        || model.r.len() < nz
        || model.rho.len() < nz
    {
        return Err(StarError::InvalidInput(String::from(
            "apsidal_constant: structure arrays shorter than model.nz \
             (star/private/history.f90:3192-3202, #169)",
        )));
    }

    let j_f = f64::from(j);
    let jj1 = f64::from(j * (j + 1));
    let mut y = f64::from(j - 2);
    for k_1 in (1..=nz).rev() {
        let k_0 = k_1 - 1;
        let fprmid3 = FOUR_PI * spyres_math::powi(model.rmid[k_0], 3);
        let rho_bar = 3.0 * model.m[k_0] / fprmid3;
        let dr_div_r = if k_1 == nz {
            model.r[k_0] / model.rmid[k_0]
        } else {
            (model.r[k_0] - model.r[k_0 + 1]) / model.rmid[k_0]
        };
        let dy = dr_div_r
            * (jj1
                - (6.0 * model.rho[k_0] / rho_bar) * (y + 1.0)
                - y * (y - 1.0));
        y += dy;
    }
    Ok((j_f + 1.0 - y) / (2.0 * (j_f + y)))
}

/// Expands all active network reaction rates under `offset` and `prefix`,
/// appending deduplicated `(offset + k, prefix // reaction_name)` pairs into
/// `specs` (`add_history_columns::do_rate`,
/// `star/private/history_specs.f90:471-488`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `net.reactions.len() < num_reactions`
/// (`#169`).
pub fn do_rate(
    net: &NetGeneralInfo,
    num_reactions: usize,
    offset: usize,
    prefix: &str,
    specs: &mut Vec<(usize, String)>,
) -> Result<(), StarError> {
    if net.reactions.len() < num_reactions {
        return Err(StarError::InvalidInput(format!(
            "do_rate: net.reactions ({}) shorter than num_reactions ({num_reactions}) \
             (star/private/history_specs.f90:482-487, #169)",
            net.reactions.len()
        )));
    }
    let trimmed_prefix = prefix.trim();
    for (idx_0, rxn) in net.reactions.iter().take(num_reactions).enumerate() {
        let k_1 = idx_0 + 1;
        let spec_id = offset + k_1;
        if !specs.iter().any(|(existing, _)| *existing == spec_id) {
            let col_name = format!("{trimmed_prefix}{}", rxn.name.trim());
            specs.push((spec_id, col_name));
        }
    }
    Ok(())
}

/// Deduplicating insert of a numeric history column spec ID into `specs`
/// (`add_history_columns::insert_spec`, `star/private/history_specs.f90:426-440`).
pub fn insert_spec(spec_id: usize, specs: &mut Vec<usize>) {
    if !specs.contains(&spec_id) {
        specs.push(spec_id);
    }
}

/// Inserts abundance-class spec IDs `offset + chem_id(k)` for every species in
/// `chem_id` (`add_history_columns::do_abundances`,
/// `star/private/history_specs.f90:443-454`).
pub fn do_abundances(chem_id: &[usize], offset: usize, specs: &mut Vec<usize>) {
    for &cid in chem_id {
        insert_spec(offset + cid, specs);
    }
}

/// Matches a `do1` prefix keyword either as `tok == name` (consuming the next
/// token) or underscore-joined `name_arg` (splitting on the last `'_'`), then
/// applies `handler(offset, arg)` (`do1_history_spec::do1`,
/// `star/private/history_specs.f90:613-640`).
///
/// # Errors
/// Propagates errors from `handler` when `tok` matches `name` and no valid
/// argument follows or `handler` rejects the argument.
pub fn do1<F>(
    tok: &str,
    toks: &mut std::str::SplitWhitespace<'_>,
    name: &str,
    offset: usize,
    mut handler: F,
) -> Option<Result<usize, StarError>>
where
    F: FnMut(usize, &str) -> Result<usize, StarError>,
{
    if tok == name {
        let Some(arg) = toks.next() else {
            return Some(Err(StarError::InvalidInput(format!(
                "missing argument after {name:?} \
                 (star/private/history_specs.f90:623-626)"
            ))));
        };
        return Some(handler(offset, arg));
    }
    if tok.len() > name.len()
        && tok.starts_with(name)
        && tok.as_bytes()[name.len()] == b'_'
    {
        if let Some(pos) = tok.rfind('_') {
            let arg = &tok[pos + 1..];
            return Some(handler(offset, arg));
        }
    }
    None
}

/// Resolves a nuclide name into `offset + chem_id` (`do1_history_spec::do1_nuclide`,
/// `star/private/history_specs.f90:644-657`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `iso_name` is unknown in `chem_isos`.
pub fn do1_nuclide(offset: usize, iso_name: &str) -> Result<usize, StarError> {
    let trimmed = iso_name.trim();
    match NuclideCatalog::builtin_ref().get_nuclide_index(trimmed) {
        Some(id) if id > 0 => Ok(offset + id),
        _ => Err(StarError::InvalidInput(format!(
            "bad iso name: {trimmed} (star/private/history_specs.f90:644-657)"
        ))),
    }
}

/// Resolves a reaction category name into `offset + cat_id`
/// (`do1_history_spec::do1_rates_category`,
/// `star/private/history_specs.f90:660-673`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `cat_name` is unknown in `rates_def`.
pub fn do1_rates_category(
    offset: usize,
    cat_name: &str,
) -> Result<usize, StarError> {
    let trimmed = cat_name.trim();
    let id = category_id(trimmed);
    if id > 0 {
        Ok(offset + id)
    } else {
        Err(StarError::InvalidInput(format!(
            "bad rates category name: {trimmed} \
             (star/private/history_specs.f90:660-673)"
        )))
    }
}

/// Resolves a photometric filter name via `ColorsContext` into `offset + id`
/// (`do1_history_spec::do1_color`, `star/private/history_specs.f90:675-690`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `colors` is `None` or has no matching
/// loaded filter name (`id <= 0` / `'bad filter name'`).
pub fn do1_color(
    offset: usize,
    filter_name: &str,
    colors: Option<&ColorsContext>,
) -> Result<usize, StarError> {
    let trimmed = filter_name.trim();
    let Some(ctx) = colors else {
        return Err(StarError::InvalidInput(format!(
            "bad filter name: {trimmed} (no ColorsContext loaded; \
             star/private/history_specs.f90:675-690)"
        )));
    };
    if let Some(idx_0) = ctx
        .filters
        .iter()
        .position(|f| f.name.eq_ignore_ascii_case(trimmed))
    {
        Ok(offset + idx_0 + 1)
    } else {
        Err(StarError::InvalidInput(format!(
            "bad filter name: {trimmed} \
             (star/private/history_specs.f90:684-689)"
        )))
    }
}

/// Resolves a single history token (consuming any argument token via `toks`)
/// into `(spec_id, is_special_case)` (`do1_history_spec`,
/// `star/private/history_specs.f90:500-608`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the token or its argument is unknown.
#[allow(clippy::too_many_lines)]
pub fn do1_history_spec(
    tok: &str,
    toks: &mut std::str::SplitWhitespace<'_>,
    reg: &HistoryColumnRegistry,
    net: &NetGeneralInfo,
    colors: Option<&ColorsContext>,
) -> Result<(usize, bool), StarError> {
    let id = do_get_history_id(reg, tok);
    if id > 0 {
        let special_case = matches!(
            tok.to_ascii_lowercase().as_str(),
            "mixing_regions"
                | "mix_relr_regions"
                | "burning_regions"
                | "burn_relr_regions"
        );
        return Ok((id, special_case));
    }

    let cat_id = category_id(tok);
    if cat_id > 0 {
        return Ok((CATEGORY_OFFSET + cat_id, false));
    }

    let rate_cases = [
        ("raw_rate", RAW_RATE_OFFSET),
        ("screened_rate", SCREENED_RATE_OFFSET),
        ("eps_nuc_rate", EPS_NUC_RATE_OFFSET),
        ("eps_neu_rate", EPS_NEU_RATE_OFFSET),
    ];
    for (kw, off) in rate_cases {
        if let Some(res) =
            do1(tok, toks, kw, off, |o, arg| do1_rate(net, o, arg))
        {
            return res.map(|s| (s, false));
        }
    }

    let color_cases = [
        ("abs_mag", ABS_MAG_OFFSET),
        ("bc", BC_OFFSET),
        ("lum_band", LUM_BAND_OFFSET),
        ("log_lum_band", LOG_LUM_BAND_OFFSET),
    ];
    for (kw, off) in color_cases {
        if let Some(res) =
            do1(tok, toks, kw, off, |o, arg| do1_color(o, arg, colors))
        {
            return res.map(|s| (s, false));
        }
    }

    let nuclide_cases = [
        ("center", CENTER_XA_OFFSET),
        ("surface", SURFACE_XA_OFFSET),
        ("average", AVERAGE_XA_OFFSET),
        ("total_mass", TOTAL_MASS_OFFSET),
        ("log_total_mass", LOG_TOTAL_MASS_OFFSET),
        ("log_average", LOG_AVERAGE_XA_OFFSET),
        ("log_center", LOG_CENTER_XA_OFFSET),
        ("log_surface", LOG_SURFACE_XA_OFFSET),
        ("max_eps_nuc_log_xa", MAX_EPS_NUC_OFFSET),
        ("cz_top_log_xa", CZ_TOP_MAX_OFFSET),
        ("cz_log_xa", CZ_MAX_OFFSET),
    ];
    for (kw, off) in nuclide_cases {
        if let Some(res) = do1(tok, toks, kw, off, do1_nuclide) {
            return res.map(|s| (s, false));
        }
    }

    if let Some(res) = do1(
        tok,
        toks,
        "c_log_eps_burn",
        C_LOG_EPS_BURN_OFFSET,
        do1_rates_category,
    ) {
        return res.map(|s| (s, false));
    }

    Err(StarError::InvalidInput(format!(
        "bad history list name: {tok} (star/private/history_specs.f90:500-608)"
    )))
}

/// Recursively parses `history_columns_file` (or `base_dir/history_columns.list`,
/// falling back to `DEFAULT_STAR_HISTORY_COLUMNS_TEXT`) into encoded upstream
/// spec IDs (`add_history_columns` in `star/private/history_specs.f90:72-497`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on nesting depth past `20`, malformed
/// `include`/region counts, unknown specs, or invalid reactions/nuclides/filters;
/// returns [`StarError::IoError`] if an explicitly requested file cannot be read.
pub fn add_history_columns(
    history_columns_file: &str,
    base_dir: Option<&Path>,
    chem_id: &[usize],
    net: &NetGeneralInfo,
    num_reactions: usize,
    colors: Option<&ColorsContext>,
    specs: &mut Vec<usize>,
) -> Result<(), StarError> {
    let reg = history_column_names_init()?;
    add_history_columns_level(
        1,
        history_columns_file,
        base_dir,
        &reg,
        chem_id,
        net,
        num_reactions,
        colors,
        specs,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn add_history_columns_level(
    level: usize,
    history_columns_file: &str,
    base_dir: Option<&Path>,
    reg: &HistoryColumnRegistry,
    chem_id: &[usize],
    net: &NetGeneralInfo,
    num_reactions: usize,
    colors: Option<&ColorsContext>,
    specs: &mut Vec<usize>,
) -> Result<(), StarError> {
    if level > MAX_HISTORY_INCLUDE_LEVEL {
        return Err(StarError::InvalidInput(format!(
            "too many levels of nesting for log column files: {level} \
             (star/private/history_specs.f90:97-101)"
        )));
    }
    let trimmed = history_columns_file.trim();
    let (resolved_base, contents): (Option<PathBuf>, String) = if trimmed
        .is_empty()
    {
        if level == 1 {
            if let Some(d) = base_dir {
                let local = d.join("history_columns.list");
                if local.exists() {
                    let txt = fs::read_to_string(&local).map_err(|e| {
                        StarError::IoError(format!(
                            "failed to open {}: {e}",
                            local.display()
                        ))
                    })?;
                    (Some(d.to_path_buf()), txt)
                } else {
                    (
                        Some(d.to_path_buf()),
                        DEFAULT_STAR_HISTORY_COLUMNS_TEXT.to_owned(),
                    )
                }
            } else {
                (None, DEFAULT_STAR_HISTORY_COLUMNS_TEXT.to_owned())
            }
        } else {
            (
                base_dir.map(Path::to_path_buf),
                DEFAULT_STAR_HISTORY_COLUMNS_TEXT.to_owned(),
            )
        }
    } else {
        let p = match base_dir {
            Some(d) => d.join(trimmed),
            None => PathBuf::from(trimmed),
        };
        let txt = fs::read_to_string(&p).map_err(|e| {
            StarError::IoError(format!(
                "failed to open {trimmed}: {e} (star/private/history_specs.f90:124-128)"
            ))
        })?;
        (
            p.parent()
                .map(Path::to_path_buf)
                .or_else(|| base_dir.map(Path::to_path_buf)),
            txt,
        )
    };

    let h_mixing_regions = do_get_history_id(reg, "mixing_regions");
    let h_mix_relr_regions = do_get_history_id(reg, "mix_relr_regions");
    let h_burning_regions = do_get_history_id(reg, "burning_regions");
    let h_burn_relr_regions = do_get_history_id(reg, "burn_relr_regions");

    for (idx, raw_line) in contents.lines().enumerate() {
        let line_no = idx + 1;
        let (code, _) = strip_fortran_comment(raw_line);
        if code.is_empty() {
            continue;
        }
        if let Some(rest) = code.strip_prefix("include") {
            if rest.is_empty()
                || rest.starts_with(char::is_whitespace)
                || rest.starts_with(['\'', '"'])
            {
                let Some(inc_target) = parse_quoted_include_arg(rest) else {
                    return Err(StarError::InvalidInput(format!(
                        "history_columns.list line {line_no}: malformed include directive {code:?}"
                    )));
                };
                add_history_columns_level(
                    level + 1,
                    inc_target,
                    resolved_base.as_deref(),
                    reg,
                    chem_id,
                    net,
                    num_reactions,
                    colors,
                    specs,
                )?;
                continue;
            }
        }

        let mut toks = code.split_whitespace();
        while let Some(tok) = toks.next() {
            match tok {
                "add_center_abundances" => {
                    do_abundances(chem_id, CENTER_XA_OFFSET, specs);
                    continue;
                }
                "add_surface_abundances" => {
                    do_abundances(chem_id, SURFACE_XA_OFFSET, specs);
                    continue;
                }
                "add_average_abundances" => {
                    do_abundances(chem_id, AVERAGE_XA_OFFSET, specs);
                    continue;
                }
                "add_log_center_abundances" => {
                    do_abundances(chem_id, LOG_CENTER_XA_OFFSET, specs);
                    continue;
                }
                "add_log_surface_abundances" => {
                    do_abundances(chem_id, LOG_SURFACE_XA_OFFSET, specs);
                    continue;
                }
                "add_log_average_abundances" => {
                    do_abundances(chem_id, LOG_AVERAGE_XA_OFFSET, specs);
                    continue;
                }
                "add_total_mass" => {
                    do_abundances(chem_id, TOTAL_MASS_OFFSET, specs);
                    continue;
                }
                "add_log_total_mass" => {
                    do_abundances(chem_id, LOG_TOTAL_MASS_OFFSET, specs);
                    continue;
                }
                "add_bc" | "add_abs_mag" | "add_lum_band"
                | "add_log_lum_band" => {
                    // Upstream `do_colors` is an empty stub (`star/private/history_specs.f90:456-469`).
                    continue;
                }
                "add_raw_rates" | "add_screened_rates"
                | "add_eps_nuc_rates" | "add_eps_neu_rates" => {
                    let (off, pfx) = match tok {
                        "add_raw_rates" => (RAW_RATE_OFFSET, "raw_rate_"),
                        "add_screened_rates" => {
                            (SCREENED_RATE_OFFSET, "screened_rate_")
                        }
                        "add_eps_nuc_rates" => {
                            (EPS_NUC_RATE_OFFSET, "eps_nuc_rate_")
                        }
                        _ => (EPS_NEU_RATE_OFFSET, "eps_neu_rate_"),
                    };
                    let mut pairs = Vec::new();
                    do_rate(net, num_reactions, off, pfx, &mut pairs)?;
                    for (id, _) in pairs {
                        insert_spec(id, specs);
                    }
                    continue;
                }
                _ => {}
            }

            let (nxt_spec, special_case) =
                do1_history_spec(tok, &mut toks, reg, net, colors)?;
            if !special_case {
                insert_spec(nxt_spec, specs);
                continue;
            }
            let cnt_tok = toks.next().ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "history_columns.list line {line_no}: missing count after {tok:?}"
                ))
            })?;
            let cnt: usize = cnt_tok.parse().map_err(|_| {
                StarError::InvalidInput(format!(
                    "bad integer count for {tok}: {cnt_tok} \
                     (star/private/history_specs.f90:320-383)"
                ))
            })?;
            if cnt == 0 || cnt > 1000 {
                return Err(StarError::InvalidInput(format!(
                    "bad integer count for {tok}: {cnt} \
                     (star/private/history_specs.f90:326-375)"
                )));
            }
            let reg_offset = if nxt_spec == h_mixing_regions {
                MIXING_OFFSET
            } else if nxt_spec == h_mix_relr_regions {
                MIX_RELR_OFFSET
            } else if nxt_spec == h_burning_regions {
                BURNING_OFFSET
            } else if nxt_spec == h_burn_relr_regions {
                BURN_RELR_OFFSET
            } else {
                return Err(StarError::InvalidInput(format!(
                    "confusion in history specs for id {nxt_spec}"
                )));
            };
            for ii in 1..=(2 * cnt) {
                insert_spec(reg_offset + ii, specs);
            }
        }
    }
    Ok(())
}

/// Resolves updated history column spec IDs from `history_columns_file` and,
/// when `old_specs` is present and `log_dir/star_history_name` already exists,
/// verifies the column count and ordered spec IDs are unchanged
/// (`set_history_columns` in `star/private/history_specs.f90:714-781`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if parsing fails or an existing history
/// file disagrees with `old_specs`; returns [`StarError::IoError`] if opening
/// `history_columns_file` fails.
#[allow(clippy::too_many_arguments)]
pub fn set_history_columns(
    old_specs: Option<&[usize]>,
    log_dir: &Path,
    star_history_name: &str,
    history_columns_file: &str,
    base_dir: Option<&Path>,
    chem_id: &[usize],
    net: &NetGeneralInfo,
    num_reactions: usize,
    colors: Option<&ColorsContext>,
) -> Result<Vec<usize>, StarError> {
    let mut new_specs = Vec::new();
    add_history_columns(
        history_columns_file,
        base_dir,
        chem_id,
        net,
        num_reactions,
        colors,
        &mut new_specs,
    )?;
    if let Some(old) = old_specs {
        let hist_path = log_dir.join(star_history_name.trim());
        if hist_path.exists() && new_specs != old {
            return Err(StarError::InvalidInput(format!(
                "ERROR: cannot change history columns when have an existing history file {} \
                 (old size {}, new size {}) (star/private/history_specs.f90:754-778)",
                hist_path.display(),
                old.len(),
                new_specs.len()
            )));
        }
    }
    Ok(new_specs)
}

/// Resolves a single reaction name into a history rate specification
/// `offset + id` where `id` is the 1-based reaction index in `net`
/// (`do1_history_spec::do1_rate`, `star/private/history_specs.f90:692-708`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `rate_name` is not present in `net`.
pub fn do1_rate(
    net: &NetGeneralInfo,
    offset: usize,
    rate_name: &str,
) -> Result<usize, StarError> {
    match net.reaction_index_by_name(rate_name) {
        Some(id) if id > 0 => Ok(offset + id),
        _ => Err(StarError::InvalidInput(format!(
            "bad reaction name: {} (star/private/history_specs.f90:692-708)",
            rate_name.trim()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::micro::micro::global_basic_net;
    use spyres_chem::NuclideCatalog;
    use spyres_const::{FOUR_THIRDS_PI, R_SUN};

    #[test]
    fn history_integrals_and_apsidal_constant_smoke() {
        let h1_id = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let mut model = StarModel::new(
            6,
            vec![h1_id],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.dq = vec![1.0 / 6.0; 6];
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
        model.rho = vec![1.0; 6];
        model.m = model
            .rmid
            .iter()
            .map(|r| FOUR_THIRDS_PI * r * r * r)
            .collect();
        model.csound = vec![1.0e6, 2.0e6, 1.0e7, 2.0e7, 3.0e7, 4.0e7];
        model.brunt_n2 = vec![0.0, 0.0, 0.0, 1.0e-7, 1.0e-5, 1.0e-4];
        model.aux.brunt_n2_composition_term = vec![0.0; 6];
        model.xa = vec![0.7; 6];

        let int_kr = get_int_k_r_dr(&model, 1, 1.0, 1.0).expect("int_kr");
        assert!(int_kr > 0.0 && int_kr.is_finite());

        // Constant-density sphere has k2 = 3/4 = 0.75 in continuous limit.
        let k2 = apsidal_constant(&model, 2).expect("k2");
        assert!((k2 - 0.75).abs() < 0.05);
    }

    #[test]
    fn history_rate_specs_smoke() {
        let net = global_basic_net();
        let mut specs = Vec::new();
        do_rate(net, 2, RAW_RATE_OFFSET, "raw_rate_", &mut specs)
            .expect("do_rate");
        assert_eq!(
            specs,
            vec![
                (
                    RAW_RATE_OFFSET + 1,
                    format!("raw_rate_{}", net.reactions[0].name.trim()),
                ),
                (
                    RAW_RATE_OFFSET + 2,
                    format!("raw_rate_{}", net.reactions[1].name.trim()),
                ),
            ]
        );
        // Deduplicates on second insert with same spec IDs.
        do_rate(net, 2, RAW_RATE_OFFSET, "raw_rate_", &mut specs)
            .expect("dedup");
        assert_eq!(specs.len(), 2);

        let rxn2 = net.reactions[1].name.trim();
        assert_eq!(
            do1_rate(net, EPS_NUC_RATE_OFFSET, rxn2).expect("id"),
            EPS_NUC_RATE_OFFSET + 2
        );
        assert!(do1_rate(net, RAW_RATE_OFFSET, "missing_reaction").is_err());
    }

    #[test]
    fn history_specs_set_add_and_existing_file_guard() {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let c12 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("c12")
            .expect("c12");
        let net = global_basic_net();
        let rxn0 = net.reactions[0].name.trim();
        let reg = history_column_names_init().expect("registry");

        // Exercise `do1` underscore vs space-separated forms, `do1_nuclide`,
        // `do1_rates_category`, and `do1_color`.
        let list_txt = format!(
            "model_number star_age center h1 center_c12 total_mass_h1 \
             c_log_eps_burn pp raw_rate {rxn0} add_center_abundances \
             add_raw_rates mixing_regions 2\n"
        );
        let dir =
            std::env::temp_dir().join("spyres_mp_star_io_hist_specs_test");
        let _ = std::fs::create_dir_all(&dir);
        let col_file = dir.join("my_hist_cols.list");
        std::fs::write(&col_file, &list_txt).expect("write list");

        let mut line_toks = "center h1".split_whitespace();
        let tok0 = line_toks.next().expect("tok0");
        let (spec0, special0) =
            do1_history_spec(tok0, &mut line_toks, &reg, net, None)
                .expect("center h1");
        assert!(!special0);
        assert_eq!(spec0, CENTER_XA_OFFSET + h1);
        assert!(do1_color(BC_OFFSET, "V", None).is_err());
        assert_eq!(
            do1_rates_category(C_LOG_EPS_BURN_OFFSET, "pp").expect("pp"),
            C_LOG_EPS_BURN_OFFSET + 1
        );

        let specs = set_history_columns(
            None,
            &dir,
            "history.data",
            col_file.to_str().expect("utf8 path"),
            None,
            &[h1, c12],
            net,
            net.num_reactions.min(2),
            None,
        )
        .expect("set_history_columns initial");
        assert!(specs.contains(&(CENTER_XA_OFFSET + h1)));
        assert!(specs.contains(&(CENTER_XA_OFFSET + c12)));
        assert!(specs.contains(&(TOTAL_MASS_OFFSET + h1)));
        assert!(specs.contains(&(RAW_RATE_OFFSET + 1)));
        assert!(specs.contains(&(MIXING_OFFSET + 4)));

        // Existing `history.data` allows identical specs and rejects changed specs.
        let hist_path = dir.join("history.data");
        std::fs::write(&hist_path, "existing log\n").expect("write hist");
        let same = set_history_columns(
            Some(&specs),
            &dir,
            "history.data",
            col_file.to_str().expect("utf8 path"),
            None,
            &[h1, c12],
            net,
            net.num_reactions.min(2),
            None,
        )
        .expect("identical specs allowed");
        assert_eq!(same, specs);

        let col_file2 = dir.join("my_hist_cols2.list");
        std::fs::write(&col_file2, "model_number\nnum_zones\n")
            .expect("write changed list");
        let err = set_history_columns(
            Some(&specs),
            &dir,
            "history.data",
            col_file2.to_str().expect("utf8 path"),
            None,
            &[h1, c12],
            net,
            net.num_reactions.min(2),
            None,
        );
        assert!(err.is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
