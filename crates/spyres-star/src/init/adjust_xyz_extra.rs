// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` composition-adjustment routines
//! (`star/private/adjust_xyz.f90`).
//!
//! Covers all 8 previously unmapped routines in `star/private/adjust_xyz.f90`:
//! - `get_ag89_composition` (`star/private/adjust_xyz.f90:631-644`)
//! - `read_xa` (`star/private/adjust_xyz.f90:716-812`)
//! - `set_uniform_xa_from_file` and `::doit`
//!   (`star/private/adjust_xyz.f90:815-834`)
//! - `do_replace` (`star/private/adjust_xyz.f90:1356-1378`)
//! - `do_uniform_mix_section` (`star/private/adjust_xyz.f90:1381-1405`)
//! - `do_uniform_mix_envelope_down_to_T`
//!   (`star/private/adjust_xyz.f90:1408-1423`)
//! - `do_set_abundance` (`star/private/adjust_xyz.f90:1426-1466`)

use std::path::Path;

use spyres_chem::{chem_xsol, NuclideCatalog};
use spyres_utils::{Token, Tokenizer};

use crate::controls::StarError;
use crate::init::zams::parse_fortran_f64;
use crate::state::model::StarModel;

fn resolve_chem_slot(model: &StarModel, chem_id: usize) -> Option<usize> {
    if let Some(slot) = model.net_iso.get(chem_id).copied().flatten() {
        if slot < model.species {
            return Some(slot);
        }
    }
    model.chem_id.iter().position(|&cid| cid == chem_id)
}

/// Checks a 1-based inclusive cell range before an upstream `do k=nzlo,nzhi`
/// loop. An empty range (`nzlo > nzhi`) is upstream's zero-trip loop and
/// returns `Ok(false)`; a non-empty range outside `1..=nz` would read past the
/// arrays upstream and is an explicit error (`#169`).
fn validate_range_1based(
    model: &StarModel,
    nzlo_1based: usize,
    nzhi_1based: usize,
    caller: &str,
) -> Result<bool, StarError> {
    if nzlo_1based > nzhi_1based {
        return Ok(false);
    }
    if nzlo_1based == 0 || nzhi_1based > model.nz {
        return Err(StarError::InvalidInput(format!(
            "{caller}: invalid 1-based cell range [{nzlo_1based}, {nzhi_1based}] \
             for nz={} (#169)",
            model.nz
        )));
    }
    let expected = model.nz.checked_mul(model.species).ok_or_else(|| {
        StarError::InvalidInput(format!("{caller}: nz * species overflow"))
    })?;
    if model.xa.len() < expected {
        return Err(StarError::InvalidInput(format!(
            "{caller}: model.xa length {} < nz * species ({expected})",
            model.xa.len()
        )));
    }
    Ok(true)
}

/// Computes the Anders & Grevesse (1989) solar composition for `model.chem_id`,
/// placing `1 - sum(xa)` closure onto `mg24` (`get_ag89_composition`,
/// `star/private/adjust_xyz.f90:631-644`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `chem_id` is shorter than `species`,
/// an isotope ID is unknown, or `mg24` is absent from the network (`#169`).
pub fn get_ag89_composition(model: &StarModel) -> Result<Vec<f64>, StarError> {
    let species = model.species;
    if model.chem_id.len() < species {
        return Err(StarError::InvalidInput(format!(
            "get_ag89_composition: chem_id length {} < species ({species})",
            model.chem_id.len()
        )));
    }
    let catalog = NuclideCatalog::builtin_ref();
    let mut xa = vec![0.0; species];
    for i in 0..species {
        let name = catalog
            .get_by_id(model.chem_id[i])
            .map(|entry| entry.name.as_str())
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "get_ag89_composition: unknown chem_id {} (#169)",
                    model.chem_id[i]
                ))
            })?;
        xa[i] = chem_xsol(name);
    }
    let mg24_cid = catalog.get_nuclide_index("mg24").ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "get_ag89_composition: mg24 not in NuclideCatalog",
        ))
    })?;
    let mg24 = resolve_chem_slot(model, mg24_cid).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "get_ag89_composition: mg24 absent from current net \
             (star/private/adjust_xyz.f90:642-643, #169)",
        ))
    })?;
    let sum_xa: f64 = xa.iter().sum();
    xa[mg24] += 1.0 - sum_xa;
    Ok(xa)
}

/// Parses an `(iso_name, mass_fraction)` list from text and validates against
/// `model.net_iso` (`read_xa`, `star/private/adjust_xyz.f90:716-812`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for unknown isotope names, isotopes not
/// in `model`'s network, malformed values, values outside `[0, 1]`, or when
/// `|sum(xa) - 1| > 1e-6`.
pub fn parse_xa_str(
    model: &StarModel,
    filename: &str,
    contents: &str,
) -> Result<Vec<f64>, StarError> {
    let species = model.species;
    let catalog = NuclideCatalog::builtin_ref();
    let mut xa = vec![0.0; species];
    let mut tok = Tokenizer::new(contents);
    loop {
        match tok.next_token() {
            Token::Name(iso_name) => {
                let Some(cid) = catalog.get_nuclide_index(iso_name.trim())
                else {
                    return Err(StarError::InvalidInput(format!(
                        "reading {filename}: unknown chem name {iso_name} \
                         (star/private/adjust_xyz.f90:748-755)"
                    )));
                };
                let Some(j) = resolve_chem_slot(model, cid) else {
                    return Err(StarError::InvalidInput(format!(
                        "reading {filename}: iso {iso_name} not in current net \
                         (star/private/adjust_xyz.f90:756-763)"
                    )));
                };
                let Token::Name(val_str) = tok.next_token() else {
                    return Err(StarError::InvalidInput(format!(
                        "reading {filename}: failed in reading abundance value \
                         for {iso_name} (star/private/adjust_xyz.f90:764-772)"
                    )));
                };
                let val = parse_fortran_f64(&val_str).map_err(|_| {
                    StarError::InvalidInput(format!(
                        "reading {filename}: invalid abundance value {val_str} \
                         for {iso_name}"
                    ))
                })?;
                if !val.is_finite() || val > 1.0 || val < 0.0 {
                    return Err(StarError::InvalidInput(format!(
                        "reading {filename}: invalid abundance value {val} \
                         for {iso_name} (star/private/adjust_xyz.f90:776-783)"
                    )));
                }
                xa[j] = val;
            }
            Token::Eof => break,
            other => {
                return Err(StarError::InvalidInput(format!(
                    "error in reading abundance file {filename}: unexpected \
                     token {other:?} (star/private/adjust_xyz.f90:786-791)"
                )));
            }
        }
    }
    let sum_xa: f64 = xa.iter().sum();
    if (sum_xa - 1.0).abs() > 1.0e-6 {
        return Err(StarError::InvalidInput(format!(
            "reading {filename}: abundances fail to add to 1.0 (sum - 1 = {}) \
             (star/private/adjust_xyz.f90:797-802)",
            sum_xa - 1.0
        )));
    }
    for x in &mut xa {
        *x /= sum_xa;
    }
    Ok(xa)
}

/// Reads a uniform abundance specification file (`read_xa`,
/// `star/private/adjust_xyz.f90:716-812`).
///
/// # Errors
/// Returns [`StarError::IoError`] if reading fails or propagates validation
/// errors from [`parse_xa_str`].
pub fn read_xa(
    model: &StarModel,
    filename: &Path,
) -> Result<Vec<f64>, StarError> {
    let text = std::fs::read_to_string(filename).map_err(|e| {
        StarError::IoError(format!(
            "failed to open abundance specification file \"{}\": {e} \
             (star/private/adjust_xyz.f90:735-739)",
            filename.display()
        ))
    })?;
    parse_xa_str(model, &filename.display().to_string(), &text)
}

/// Inner helper implementing `set_uniform_xa_from_file::doit`
/// (`star/private/adjust_xyz.f90:826-832`): reads `xa` and applies it uniformly
/// across all zones through [`set_uniform_composition`].
///
/// # Errors
/// Propagates errors from [`read_xa`] or [`set_uniform_composition`].
pub fn set_uniform_xa_from_file_doit(
    model: &mut StarModel,
    file_for_uniform_xa: &Path,
) -> Result<(), StarError> {
    let xa = read_xa(model, file_for_uniform_xa)?;
    set_uniform_composition(model, &xa)
}

/// Sets every zone's mass fractions to `xa` (`set_uniform_composition`,
/// `star/private/adjust_xyz.f90:837-846`), through [`set_composition`] over
/// zones `1..=nz`.
///
/// # Errors
/// Propagates errors from [`set_composition`].
pub fn set_uniform_composition(
    model: &mut StarModel,
    xa: &[f64],
) -> Result<(), StarError> {
    let nz = model.nz;
    set_composition(model, 1, nz, xa)
}

/// Sets the mass fractions of 1-based zones `nzlo..=nzhi` to `xa_new`
/// (`len = species`) and flags `need_to_setvars` (`set_composition`,
/// `star/private/adjust_xyz.f90:849-888`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] and sets `model.retry_message` to
/// upstream's text when `xa_new.len() != species`, when `nzlo < 1` or
/// `nzhi > nz`, or when `|1 - sum(xa_new)| > 1e-6`
/// (`adjust_xyz.f90:861-878`). Also errors if `model.xa` is shorter than
/// `nz * species`.
pub fn set_composition(
    model: &mut StarModel,
    nzlo: usize,
    nzhi: usize,
    xa_new: &[f64],
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    let fail = |model: &mut StarModel, msg: &str| {
        model.retry_message = String::from(msg);
        Err(StarError::InvalidInput(format!(
            "{msg} (star/private/adjust_xyz.f90:861-878)"
        )))
    };
    if xa_new.len() != species {
        return fail(
            model,
            "set_composition requires number of species to match current model",
        );
    }
    if nzlo < 1 || nzhi > nz {
        return fail(
            model,
            "set_composition requires nzlo and nzhi to be within 1 to current num zones",
        );
    }
    if (1.0 - xa_new.iter().sum::<f64>()).abs() > 1.0e-6 {
        return fail(
            model,
            "set_composition requires new mass fractions to add to 1",
        );
    }
    if model.xa.len() < nz * species {
        return Err(StarError::InvalidInput(format!(
            "set_composition: xa length {} < nz * species",
            model.xa.len()
        )));
    }
    for k in nzlo..=nzhi {
        let row = (k - 1) * species;
        model.xa[row..row + species].copy_from_slice(xa_new);
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Sets every zone to the standard mixture built from `h1`, `h2`, `he3`, `he4`
/// (mass fractions) and the solar metal scale `which_zfracs`
/// (`set_standard_composition`, `star/private/adjust_xyz.f90:891-907`):
/// `get_xa_for_standard_metals` (`adjust_xyz.f90:991-1093`) followed by
/// [`set_uniform_composition`].
///
/// # Errors
/// Propagates errors from `get_xa_for_standard_metals` or
/// [`set_uniform_composition`].
#[allow(clippy::too_many_arguments)]
pub fn set_standard_composition(
    model: &mut StarModel,
    h1: f64,
    h2: f64,
    he3: f64,
    he4: f64,
    which_zfracs: i32,
    dump_missing_into_heaviest: bool,
) -> Result<(), StarError> {
    let xa = crate::mesh::accretion_xa::standard_metals_xa(
        &model.chem_id,
        &model.controls.mix_wind,
        h1,
        h2,
        he3,
        he4,
        which_zfracs,
        dump_missing_into_heaviest,
    )?;
    set_uniform_composition(model, &xa)
}

/// Sets uniform composition across the entire model from `file_for_uniform_xa`
/// (`set_uniform_xa_from_file`, `star/private/adjust_xyz.f90:815-834`).
///
/// # Errors
/// Propagates errors from [`set_uniform_xa_from_file_doit`].
pub fn set_uniform_xa_from_file(
    model: &mut StarModel,
    file_for_uniform_xa: &Path,
) -> Result<(), StarError> {
    set_uniform_xa_from_file_doit(model, file_for_uniform_xa)
}

/// Replaces isotope `id1` with `id2` over 1-based inclusive zones
/// `nzlo_1based..=nzhi_1based` (`do_replace`,
/// `star/private/adjust_xyz.f90:1356-1378`).
///
/// An empty range only sets `need_to_setvars`, as upstream's zero-trip loop
/// does.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for a non-empty range if either isotope
/// is missing from the net (upstream would index `xa(0, k)`) or
/// `[nzlo_1based, nzhi_1based]` is out of bounds (`#169`).
pub fn do_replace(
    model: &mut StarModel,
    id1: usize,
    id2: usize,
    nzlo_1based: usize,
    nzhi_1based: usize,
) -> Result<(), StarError> {
    if !validate_range_1based(model, nzlo_1based, nzhi_1based, "do_replace")? {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    let species1 = resolve_chem_slot(model, id1).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "do_replace: chem_id {id1} absent from net (#169)"
        ))
    })?;
    let species2 = resolve_chem_slot(model, id2).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "do_replace: chem_id {id2} absent from net (#169)"
        ))
    })?;
    let species = model.species;
    for k in (nzlo_1based - 1)..nzhi_1based {
        let row = k * species;
        model.xa[row + species2] += model.xa[row + species1];
        model.xa[row + species1] = 0.0;
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Homogenizes mass fractions over 1-based zones clamped to `[1, nz]` weighted
/// by `dq` and renormalizes (`do_uniform_mix_section`,
/// `star/private/adjust_xyz.f90:1381-1405`).
///
/// An empty clamped range writes nothing and only sets `need_to_setvars`, as
/// upstream's zero-trip loops do.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `dq`/`xa` arrays are shorter than
/// `nz * species`.
pub fn do_uniform_mix_section(
    model: &mut StarModel,
    nzlo_in_1based: usize,
    nzhi_in_1based: usize,
) -> Result<(), StarError> {
    let nzlo = nzlo_in_1based.max(1);
    let nzhi = nzhi_in_1based.min(model.nz);
    if nzlo > nzhi {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    if model.dq.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_uniform_mix_section: dq shorter than nz",
        )));
    }
    validate_range_1based(model, nzlo, nzhi, "do_uniform_mix_section")?;
    let species = model.species;
    let lo0 = nzlo - 1;
    let dqsum: f64 = model.dq[lo0..nzhi].iter().sum();
    let mut newxa = vec![0.0; species];
    for j in 0..species {
        let mut dot = 0.0;
        for k in lo0..nzhi {
            dot += model.dq[k] * model.xa[k * species + j];
        }
        newxa[j] = dot / dqsum;
    }
    let xsum: f64 = newxa.iter().sum();
    for x in &mut newxa {
        *x /= xsum;
    }
    for k in lo0..nzhi {
        let row = k * species;
        model.xa[row..row + species].copy_from_slice(&newxa);
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Uniformly mixes the envelope inward until `model.t[k] > t_limit`
/// (`do_uniform_mix_envelope_down_to_T`,
/// `star/private/adjust_xyz.f90:1408-1423`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `t` is empty/short or
/// [`do_uniform_mix_section`] fails.
pub fn do_uniform_mix_envelope_down_to_t(
    model: &mut StarModel,
    t_limit: f64,
) -> Result<(), StarError> {
    if model.nz == 0 || model.t.len() < model.nz {
        return Err(StarError::InvalidInput(String::from(
            "do_uniform_mix_envelope_down_to_T: t array shorter than nz",
        )));
    }
    if model.t[0] > t_limit {
        return Ok(());
    }
    let mut kmix = model.nz;
    for k in 1..model.nz {
        if model.t[k] > t_limit {
            kmix = k; // 1-based `k_1based - 1` when 0-based `k = k_1based - 1`
            break;
        }
    }
    do_uniform_mix_section(model, 1, kmix)
}

/// Sets species `chem_id` uniformly to `new_frac` across 1-based cells
/// `nzlo_1based..=nzhi_1based`, rescaling all other species to preserve sum 1
/// (`do_set_abundance`, `star/private/adjust_xyz.f90:1426-1466`).
///
/// The isotope is looked up before the section is visited, so a missing
/// isotope is an error even for an empty section (`nzlo_1based >
/// nzhi_1based`), which otherwise changes nothing but sets
/// `need_to_setvars`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `chem_id` is not in the net
/// (upstream's `ierr = -1`, after printing
/// `do_set_abundance: failed to find requested iso in current net`) or a
/// non-empty `[nzlo_1based, nzhi_1based]` is out of bounds (`#169`).
pub fn do_set_abundance(
    model: &mut StarModel,
    chem_id: usize,
    new_frac: f64,
    nzlo_1based: usize,
    nzhi_1based: usize,
) -> Result<(), StarError> {
    let Some(j) = resolve_chem_slot(model, chem_id) else {
        println!(
            " do_set_abundance: failed to find requested iso in current net"
        );
        return Err(StarError::InvalidInput(String::from(
            "do_set_abundance: failed to find requested iso in current net \
             (star/private/adjust_xyz.f90:1441-1445)",
        )));
    };
    if !validate_range_1based(
        model,
        nzlo_1based,
        nzhi_1based,
        "do_set_abundance",
    )? {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    let species = model.species;
    for k in (nzlo_1based - 1)..nzhi_1based {
        let row = k * species;
        let old_frac = model.xa[row + j];
        model.xa[row + j] = new_frac;
        if 1.0 - old_frac > 1.0e-10 {
            let rescale = (1.0 - new_frac) / (1.0 - old_frac);
            for i in 0..species {
                if i == j {
                    continue;
                }
                model.xa[row + i] *= rescale;
            }
        } else {
            let rescale = (1.0 - new_frac) / ((species - 1) as f64);
            for i in 0..species {
                if i == j {
                    continue;
                }
                model.xa[row + i] = rescale;
            }
        }
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::zams::load_zams_model;

    fn zams_fixture() -> StarModel {
        load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load")
    }

    #[test]
    fn ag89_read_xa_and_uniform_xa_from_file_smoke() {
        let mut model = zams_fixture();
        let ag89 = get_ag89_composition(&model).expect("ag89 on basic.net");
        let ag89_sum: f64 = ag89.iter().sum();
        assert!((ag89_sum - 1.0).abs() < 1.0e-15);

        let dir = std::env::temp_dir()
            .join(format!("spyres_adjust_xyz_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let xa_file = dir.join("uniform_xa.txt");
        std::fs::write(&xa_file, "h1 0.70d0\nhe4 0.28d0\nc12 0.02d0\n")
            .expect("write uniform_xa");

        set_uniform_xa_from_file(&mut model, &xa_file)
            .expect("set_uniform_xa_from_file");
        assert!(model.aux.need_to_setvars);
        let h1 = model.chem_id[0];
        let h1_slot = resolve_chem_slot(&model, h1).unwrap();
        assert!((model.xa[h1_slot] - 0.70).abs() < 1.0e-15);

        let _ = std::fs::remove_file(&xa_file);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn replace_mix_section_envelope_and_set_abundance_smoke() {
        let mut model = zams_fixture();
        let h1_id = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let he4_id = NuclideCatalog::builtin_ref()
            .get_nuclide_index("he4")
            .expect("he4");
        let h1_slot = resolve_chem_slot(&model, h1_id).unwrap();
        let he4_slot = resolve_chem_slot(&model, he4_id).unwrap();
        let orig_sum = model.xa[h1_slot] + model.xa[he4_slot];

        do_replace(&mut model, h1_id, he4_id, 1, 2).expect("do_replace");
        assert_eq!(model.xa[h1_slot], 0.0);
        assert!((model.xa[he4_slot] - orig_sum).abs() < 1.0e-15);

        do_uniform_mix_section(&mut model, 1, 3).expect("mix section");
        assert!(
            (model.xa[he4_slot] - model.xa[2 * model.species + he4_slot]).abs()
                < 1.0e-15
        );

        let t_cut = model.t[1];
        do_uniform_mix_envelope_down_to_t(&mut model, t_cut)
            .expect("mix env to T");

        do_set_abundance(&mut model, he4_id, 0.5, 1, 2).expect("set_abundance");
        assert!((model.xa[he4_slot] - 0.5).abs() < 1.0e-15);
        let cell0_sum: f64 = model.xa[..model.species].iter().sum();
        assert!((cell0_sum - 1.0).abs() < 1.0e-14);
    }
}
