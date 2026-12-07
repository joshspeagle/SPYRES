// SPDX-License-Identifier: GPL-3.0-or-later
//! Supplemental history integrals, apsidal constant, and reaction-rate spec
//! helpers from `star/private/history.f90` and `star/private/history_specs.f90`.
//!
//! Unwired Wave 1 (`star__io`) verbatim ports of:
//! - [`get_int_k_r_dr`] (`star/private/history.f90:3086-3182`)
//! - [`apsidal_constant`] (`star/private/history.f90:3185-3206`)
//! - [`do_rate`] (`add_history_columns::do_rate`,
//!   `star/private/history_specs.f90:471-488`)
//! - [`do1_rate`] (`do1_history_spec::do1_rate`,
//!   `star/private/history_specs.f90:692-708`)

use spyres_const::{FOUR_PI, PI};
use spyres_net::types::NetGeneralInfo;

use crate::controls::StarError;
use crate::io::report::{csound_face_at, resolve_iso_slot};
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
}
