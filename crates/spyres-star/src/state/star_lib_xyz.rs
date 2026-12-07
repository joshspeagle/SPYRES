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
/// Returns [`StarError::InvalidInput`] if `chem_id` is absent from the net,
/// `klo..=khi` exceeds `model.nz`, or `species <= 1` when `1 - old_frac <=
/// 1e-10` (division by `species - 1 = 0` at `adjust_xyz.f90:1457`; `#169`, `#1324`).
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
                if species <= 1 {
                    return Err(StarError::InvalidInput(String::from(
                        "do_set_abundance: species <= 1 when old_frac >= 1 - \
                         1e-10 (star/private/adjust_xyz.f90:1457; #169, #1324)",
                    )));
                }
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
/// Returns [`StarError::InvalidInput`] if `model.nz == 0`, clamped bounds are
/// empty, or `dqsum` / `xsum` is zero (`#169`).
pub fn do_uniform_mix_section(
    model: &mut StarModel,
    klo_in: usize,
    khi_in: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if nz == 0
        || species == 0
        || model.dq.len() < nz
        || model.xa.len() < nz * species
    {
        return Err(StarError::InvalidInput(String::from(
            "do_uniform_mix_section: empty or short model arrays (#169)",
        )));
    }
    let nzlo = klo_in;
    let nzhi = khi_in.min(nz - 1);
    if nzlo > nzhi {
        return Err(StarError::InvalidInput(format!(
            "do_uniform_mix_section: empty section {nzlo}..={nzhi} (#169)"
        )));
    }
    let dqsum: f64 = model.dq[nzlo..=nzhi].iter().sum();
    if dqsum == 0.0 || !dqsum.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "do_uniform_mix_section: non-positive dqsum={dqsum} (#169)"
        )));
    }
    let mut newxa = vec![0.0_f64; species];
    for j in 0..species {
        let mut dot = 0.0_f64;
        for k in nzlo..=nzhi {
            dot += model.dq[k] * model.xa[k * species + j];
        }
        newxa[j] = dot / dqsum;
    }
    let xsum: f64 = newxa.iter().sum();
    if xsum == 0.0 || !xsum.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "do_uniform_mix_section: non-positive xsum={xsum} (#169)"
        )));
    }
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
