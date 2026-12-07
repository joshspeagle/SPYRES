// SPDX-License-Identifier: GPL-3.0-or-later
//! Composition modification helpers from `star/private/adjust_xyz.f90`
//! (`set_uniform_xa_from_file`, `do_replace`, `do_set_abundance`,
//! `do_uniform_mix_section`, `do_uniform_mix_envelope_down_to_T`).

use std::fs;

use spyres_chem::NuclideCatalog;

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Reads a uniform mass-fraction table (`iso value` pairs, ignoring `!`
/// comments) from `file_for_uniform_xa` and applies it to every cell of
/// `model` (`read_xa` + `set_uniform_xa_from_file` in
/// `star/private/adjust_xyz.f90:716-846`).
///
/// # Errors
/// Returns [`StarError::IoError`] if the file cannot be read, or
/// [`StarError::InvalidInput`] if an isotope is unknown or absent from the net,
/// a mass fraction is outside `[0, 1]`, or the sum differs from `1` by more
/// than `1e-6`.
pub fn set_uniform_xa_from_file(
    model: &mut StarModel,
    file_for_uniform_xa: &str,
) -> Result<(), StarError> {
    let content =
        fs::read_to_string(file_for_uniform_xa.trim()).map_err(|e| {
            StarError::IoError(format!(
                "failed to open abundance specification file '{}': {e} \
             (star/private/adjust_xyz.f90:735-739)",
                file_for_uniform_xa.trim()
            ))
        })?;
    let species = model.species;
    if species == 0 {
        return Err(StarError::InvalidInput(String::from(
            "set_uniform_xa_from_file: model has 0 species (#169)",
        )));
    }
    let cat = NuclideCatalog::builtin_ref();
    let mut xa = vec![0.0_f64; species];
    let mut tokens: Vec<String> = Vec::new();
    for line in content.lines() {
        let code = line.split('!').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        for tok in code.split_whitespace() {
            tokens.push(tok.to_owned());
        }
    }
    let mut idx = 0_usize;
    while idx < tokens.len() {
        let iso = &tokens[idx];
        let cid = cat.get_nuclide_index(iso).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "reading {}: unknown chem name '{iso}' \
                 (star/private/adjust_xyz.f90:748-754)",
                file_for_uniform_xa.trim()
            ))
        })?;
        let j = model.net_iso.get(cid).copied().flatten().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "reading {}: iso '{iso}' not in current net \
                     (star/private/adjust_xyz.f90:756-762)",
                file_for_uniform_xa.trim()
            ))
        })?;
        let val_str = tokens.get(idx + 1).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "reading {}: missing abundance value for '{iso}' \
                 (star/private/adjust_xyz.f90:764-771)",
                file_for_uniform_xa.trim()
            ))
        })?;
        let normalized = val_str.replace(['d', 'D'], "e");
        let val: f64 = normalized.parse().map_err(|_| {
            StarError::InvalidInput(format!(
                "reading {}: invalid abundance value '{val_str}' for '{iso}' \
                 (star/private/adjust_xyz.f90:775-782)",
                file_for_uniform_xa.trim()
            ))
        })?;
        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
            return Err(StarError::InvalidInput(format!(
                "reading {}: invalid abundance {val} for '{iso}' \
                 (star/private/adjust_xyz.f90:776-782)",
                file_for_uniform_xa.trim()
            )));
        }
        xa[j] = val;
        idx += 2;
    }

    let sum_xa: f64 = xa.iter().sum();
    if (sum_xa - 1.0).abs() > 1.0e-6 {
        return Err(StarError::InvalidInput(format!(
            "reading {}: abundances fail to add to 1.0 (sum - 1 = {}) \
             (star/private/adjust_xyz.f90:797-801)",
            file_for_uniform_xa.trim(),
            sum_xa - 1.0
        )));
    }
    for x in &mut xa {
        *x /= sum_xa;
    }
    for k in 0..model.nz {
        model.cell_xa_mut(k).copy_from_slice(&xa);
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Replaces nuclide `id1` with `id2` (`chem_id` catalog indices) in 0-based
/// inclusive zones `klo..=khi`
/// (`do_replace` in `star/private/adjust_xyz.f90:1356-1378`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `id1` or `id2` is out of bounds or
/// absent from `model.net_iso` (upstream omits zero check and indexes
/// `xa(0, k)` OOB; `#169`, `#1324`), or if `klo..=khi` exceeds `model.nz`.
pub fn do_replace(
    model: &mut StarModel,
    id1: usize,
    id2: usize,
    klo: usize,
    khi: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    let s1 = model.net_iso.get(id1).copied().flatten().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "do_replace: chem_id {id1} not in current net \
                 (star/private/adjust_xyz.f90:1368-1373; #169, #1324)"
        ))
    })?;
    let s2 = model.net_iso.get(id2).copied().flatten().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "do_replace: chem_id {id2} not in current net \
                 (star/private/adjust_xyz.f90:1369-1373; #169, #1324)"
        ))
    })?;
    if klo <= khi && (khi >= nz || model.xa.len() < nz * species) {
        return Err(StarError::InvalidInput(format!(
            "do_replace: invalid section {klo}..={khi} for nz={nz} (#169)"
        )));
    }
    if klo <= khi {
        for k in klo..=khi {
            let sum = model.xa[k * species + s1] + model.xa[k * species + s2];
            model.xa[k * species + s2] = sum;
            model.xa[k * species + s1] = 0.0;
        }
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Sets species `chem_id` to `new_frac` across 0-based inclusive cells
/// `klo..=khi`, rescaling all remaining species to preserve sum `1`
/// (`do_set_abundance` in `star/private/adjust_xyz.f90:1426-1466`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `chem_id` is absent from the net or
/// `klo..=khi` exceeds `model.nz`.
pub fn do_set_abundance(
    model: &mut StarModel,
    chem_id: usize,
    new_frac: f64,
    klo: usize,
    khi: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    let j = model
        .net_iso
        .get(chem_id)
        .copied()
        .flatten()
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "do_set_abundance: failed to find chem_id {chem_id} in current \
                 net (star/private/adjust_xyz.f90:1440-1445)"
            ))
        })?;
    if klo <= khi && (khi >= nz || model.xa.len() < nz * species) {
        return Err(StarError::InvalidInput(format!(
            "do_set_abundance: invalid section {klo}..={khi} for nz={nz} (#169)"
        )));
    }
    if klo <= khi {
        for k in klo..=khi {
            let base = k * species;
            let old_frac = model.xa[base + j];
            model.xa[base + j] = new_frac;
            if 1.0 - old_frac > 1.0e-10 {
                let rescale = (1.0 - new_frac) / (1.0 - old_frac);
                for i in 0..species {
                    if i == j {
                        continue;
                    }
                    model.xa[base + i] *= rescale;
                }
            } else {
                // Upstream computes `(1-new_frac)/(species-1)`
                // (`star/private/adjust_xyz.f90:1457`) and skips `i == j`
                // (`1459`), leaving `rescale` unused when `species == 1`.
                let rescale = (1.0 - new_frac) / ((species - 1) as f64);
                for i in 0..species {
                    if i == j {
                        continue;
                    }
                    model.xa[base + i] = rescale;
                }
            }
        }
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Uniformly mixes `model.xa` in 0-based inclusive cells `klo_in..=khi_in`
/// weighted by `dq`, renormalizing to unit sum
/// (`do_uniform_mix_section` in `star/private/adjust_xyz.f90:1381-1405`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if a non-empty section cannot index
/// `model.dq` or `model.xa` (`#169`).
pub fn do_uniform_mix_section(
    model: &mut StarModel,
    klo_in: usize,
    khi_in: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if nz == 0 || klo_in > khi_in {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    let nzlo = klo_in;
    let nzhi = khi_in.min(nz - 1);
    if nzlo > nzhi {
        model.aux.need_to_setvars = true;
        return Ok(());
    }
    if model.dq.len() < nz || model.xa.len() < nz * species {
        return Err(StarError::InvalidInput(String::from(
            "do_uniform_mix_section: short model arrays (#169)",
        )));
    }
    let dqsum: f64 = model.dq[nzlo..=nzhi].iter().sum();
    let mut newxa = vec![0.0_f64; species];
    for j in 0..species {
        let mut dot = 0.0_f64;
        for k in nzlo..=nzhi {
            dot += model.dq[k] * model.xa[k * species + j];
        }
        newxa[j] = dot / dqsum;
    }
    let xsum: f64 = newxa.iter().sum();
    for x in &mut newxa {
        *x /= xsum;
    }
    for k in nzlo..=nzhi {
        model.cell_xa_mut(k).copy_from_slice(&newxa);
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Uniformly mixes envelope abundances from the surface (`0`) down to the last
/// zone with `T(k) <= temp_k`
/// (`do_uniform_mix_envelope_down_to_T` in
/// `star/private/adjust_xyz.f90:1408-1423`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.nz == 0` (`#169`) or mixing fails.
pub fn do_uniform_mix_envelope_down_to_t(
    model: &mut StarModel,
    temp_k: f64,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || model.t.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "do_uniform_mix_envelope_down_to_T: model.t empty or short (#169)",
        )));
    }
    if model.t[0] > temp_k {
        return Ok(());
    }
    let mut kmix = nz - 1;
    for k in 1..nz {
        if model.t[k] > temp_k {
            kmix = k - 1;
            break;
        }
    }
    do_uniform_mix_section(model, 0, kmix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use spyres_chem::NuclideCatalog;

    #[test]
    fn do_set_abundance_single_species_succeeds() {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let mut m = StarModel::new(
            2,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.xa.fill(0.5);
        do_set_abundance(&mut m, h1, 1.0, 0, 1)
            .expect("single-species set_abundance matches upstream loop");
        assert_eq!(m.xa, vec![1.0, 1.0]);
    }

    #[test]
    fn do_uniform_mix_section_empty_ranges_and_zero_totals_match_upstream() {
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").expect("h1");
        let he4 = cat.get_nuclide_index("he4").expect("he4");

        let mut empty = StarModel::new(
            0,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        empty.aux.need_to_setvars = false;
        do_uniform_mix_section(&mut empty, 0, 0)
            .expect("nz == 0 matches upstream early return");
        assert!(empty.aux.need_to_setvars);

        let mut inverted = StarModel::new(
            2,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        inverted.xa.fill(0.25);
        inverted.aux.need_to_setvars = false;
        do_uniform_mix_section(&mut inverted, 1, 0)
            .expect("klo > khi matches upstream no-op");
        assert!(inverted.aux.need_to_setvars);
        assert_eq!(inverted.xa, vec![0.25; 4]);

        let mut zero_dq = StarModel::new(
            2,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        zero_dq.dq.fill(0.0);
        zero_dq.xa.fill(0.5);
        do_uniform_mix_section(&mut zero_dq, 0, 1).expect(
            "zero dqsum propagates IEEE NaN rather than inventing error",
        );
        assert!(zero_dq.xa.iter().all(|v| v.is_nan()));

        let mut zero_x = StarModel::new(
            2,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        zero_x.dq.fill(0.5);
        zero_x.xa.fill(0.0);
        do_uniform_mix_section(&mut zero_x, 0, 1).expect(
            "zero xsum propagates IEEE NaN rather than inventing error",
        );
        assert!(zero_x.xa.iter().all(|v| v.is_nan()));
    }
}
